"""
PPO-style trainer for Uni-NaVid ObjectNav RL fine-tuning.

Algorithm: PPO-Clip with Generalized Advantage Estimation (GAE).

Why PPO over GRPO?
  - GRPO (DeepSeek-R1 style) was designed for *single-turn* reasoning:
    sample K completions, rank by reward, update.  It lacks GAE and assumes
    the reward is fully observable after one completion — not ideal for a
    sequential navigation task where rewards are dense and per-step.
  - PPO with GAE explicitly models the temporal credit-assignment problem
    (which step contributed to which outcome) — critical for navigation.
  - The value network in PPO provides a learned baseline that further
    reduces variance compared to REINFORCE/GRPO's sample-mean baseline.

Implementation notes
--------------------
  * Rollout collection: run N full episodes, store (obs, action, logprob,
    reward, done) tuples.
  * Advantage: GAE-lambda with a learned value baseline.
  * Policy update: PPO-Clip over the stored rollouts with mini-batching.
  * Entropy bonus on action token entropy to encourage exploration.
  * Gradient accumulation for large effective batch sizes on limited VRAM.
"""

from __future__ import annotations

import glob
import json
import os
import math
import time
import logging
import shutil
from collections import defaultdict
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import imageio.v2 as imageio
import torch
import torch.nn.functional as F
from concurrent.futures import ThreadPoolExecutor
from torch.optim import AdamW
from transformers import get_cosine_schedule_with_warmup

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Rollout buffer
# ---------------------------------------------------------------------------

@dataclass
class Transition:
    obs: Dict[str, Any]
    action_id: int
    log_prob: float              # rollout-time log-prob (kept for debugging)
    reward: float
    done: bool
    reward_info: Dict[str, float] = field(default_factory=dict)
    chunk_seq_words: List[str] = field(default_factory=list)
    # e.g. ["forward", "left", "right"] — full action chunk generated
    chunk_idx: int = 0
    # position of action_id within chunk_seq_words


class RolloutBuffer:
    """Stores one epoch of experience from N episodes."""

    def __init__(self) -> None:
        self.transitions: List[Transition] = []

    def add(self, t: Transition) -> None:
        self.transitions.append(t)

    def clear(self) -> None:
        self.transitions.clear()

    def __len__(self) -> int:
        return len(self.transitions)

    def compute_returns_and_advantages(
        self,
        values: np.ndarray,     # shape (T,) – V(s) estimates from critic
        gamma: float = 0.99,
        gae_lambda: float = 0.95,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Compute GAE advantages and discounted returns.

        Parameters
        ----------
        values : np.ndarray (T+1,) – include bootstrap value for last state.
        gamma : float
        gae_lambda : float

        Returns
        -------
        returns : np.ndarray (T,)
        advantages : np.ndarray (T,)
        """
        T = len(self.transitions)
        advantages = np.zeros(T, dtype=np.float32)
        gae = 0.0
        for t in reversed(range(T)):
            reward = self.transitions[t].reward
            done = float(self.transitions[t].done)
            delta = reward + gamma * values[t + 1] * (1.0 - done) - values[t]
            gae = delta + gamma * gae_lambda * (1.0 - done) * gae
            advantages[t] = gae
        returns = advantages + values[:T]
        return returns, advantages


# ---------------------------------------------------------------------------
# PPO Trainer
# ---------------------------------------------------------------------------

class PPONavTrainer:
    """PPO trainer for Uni-NaVid RL fine-tuning.

    Parameters
    ----------
    policy : UniNaVIDRLPolicy
        The policy + value head model.
    env_factory : callable
        ``env_factory()`` → NavRLEnv.  Called once at startup.
    lr : float
        Learning rate (applied to all trainable params).
    clip_eps : float
        PPO clip epsilon.
    entropy_coef : float
        Coefficient for the entropy bonus.
    value_coef : float
        Coefficient for the value loss.
    gamma : float
        Discount factor.
    gae_lambda : float
    max_grad_norm : float
        Gradient clipping.
    ppo_epochs : int
        Number of SGD passes over each collected rollout.
    rollout_steps : int
        Total transitions to collect before each PPO update.
    mini_batch_size : int
        Number of transitions per gradient update.
    grad_accum_steps : int
        Accumulate gradients over this many mini-batches before stepping.
    total_updates : int
        Total number of outer PPO update iterations.
    save_dir : str
        Directory to periodically checkpoint weights.
    save_interval : int
        Save every N PPO updates.
    save_limit : int
        Max number of saved update_XXXXX checkpoints (0 = unlimited).
    log_interval : int
        Print logs every N PPO updates.
    video_save_dir : str or None
        If set, per-episode MP4 videos are written here.  ``None`` disables.
    video_save_interval : int
        Record every N completed episodes (1 = every episode).
    video_fps : int
        Frame rate of the recorded video.
    video_frame_width : int
        Total frame width in pixels (RGB panel + map panel side-by-side).
    video_frame_height : int
        Total frame height in pixels.
    """

    def __init__(
        self,
        policy,                          # UniNaVIDRLPolicy
        env_factory,                     # callable → NavRLEnv
        num_envs: int = 1,               # parallel environments (one per GPU)
        lr: float = 3e-5,
        clip_eps: float = 0.2,
        entropy_coef: float = 0.01,
        value_coef: float = 0.5,
        gamma: float = 0.99,
        gae_lambda: float = 0.95,
        max_grad_norm: float = 1.0,
        ppo_epochs: int = 4,
        rollout_steps: int = 256,
        mini_batch_size: int = 4,
        grad_accum_steps: int = 4,
        total_updates: int = 1000,
        target_kl: Optional[float] = None,
        save_dir: str = "rl_checkpoints",
        save_interval: int = 1,
        save_limit: int = 0,
        log_interval: int = 1,
        warmup_steps: int = 20,
        video_save_dir: Optional[str] = None,
        video_save_interval: int = 1,
        video_fps: int = 5,
        video_frame_width: int = 960,
        video_frame_height: int = 480,
    ) -> None:
        self.policy = policy
        # Create num_envs independent environments
        self.num_envs = num_envs
        self.envs = [env_factory() for _ in range(num_envs)]
        self.obs_list: list = [None] * num_envs  # current obs for each env
        self.clip_eps = clip_eps
        self.entropy_coef = entropy_coef
        self.value_coef = value_coef
        self.gamma = gamma
        self.gae_lambda = gae_lambda
        self.max_grad_norm = max_grad_norm
        self.ppo_epochs = ppo_epochs
        self.rollout_steps = rollout_steps
        self.mini_batch_size = mini_batch_size
        self.grad_accum_steps = grad_accum_steps
        self.total_updates = total_updates
        self.target_kl = target_kl
        self.save_dir = save_dir
        self.save_interval = save_interval
        self.save_limit = int(save_limit) if save_limit else 0
        self.log_interval = log_interval
        os.makedirs(save_dir, exist_ok=True)

        # Video recording
        self._video_save_dir: Optional[str] = video_save_dir
        self._video_save_interval: int = max(1, video_save_interval)
        self._video_fps: int = video_fps
        self._video_frame_width: int = video_frame_width
        self._video_frame_height: int = video_frame_height
        if video_save_dir:
            os.makedirs(video_save_dir, exist_ok=True)

        trainable = [p for p in policy.parameters() if p.requires_grad]
        self.optimizer = AdamW(trainable, lr=lr, weight_decay=0.0)
        total_opt_steps = total_updates * ppo_epochs * max(
            1, rollout_steps // (mini_batch_size * grad_accum_steps)
        )
        self._warmup_steps = warmup_steps
        self._total_opt_steps = total_opt_steps
        self._opt_step_count = 0
        
        # Transformers' get_cosine_schedule_with_warmup handles both warmup and decay
        self.scheduler = get_cosine_schedule_with_warmup(
            self.optimizer,
            num_warmup_steps=warmup_steps,
            num_training_steps=total_opt_steps,
        )

        self.buffer = RolloutBuffer()
        self._global_step = 0
        self._episode_count = 0
        self._episode_rewards: List[float] = []
        self._episode_successes: List[float] = []
        self._episode_spls: List[float] = []
        self._update_metrics: List[Dict[str, Any]] = []
        self._start_update_idx: int = 0   # overwritten by _auto_resume

    # ------------------------------------------------------------------
    # Checkpoint / resume helpers
    # ------------------------------------------------------------------

    def _find_latest_checkpoint(self) -> Optional[str]:
        """Return the path to the latest update_NNNNN checkpoint directory, or None."""
        pattern = os.path.join(self.save_dir, "update_*")
        dirs = sorted(glob.glob(pattern))
        # Filter to directories that contain trainer_state.json
        valid = [d for d in dirs if os.path.isfile(os.path.join(d, "trainer_state.json"))]
        return valid[-1] if valid else None

    def _save_trainer_state(self, ckpt_dir: str) -> None:
        """Save training progress and optimizer/scheduler state alongside policy."""
        state = {
            "update_idx": self._start_update_idx,   # next update to run after resume
            "global_step": self._global_step,
            "episode_count": self._episode_count,
            "episode_rewards": self._episode_rewards[-500:],   # keep last 500
            "episode_successes": self._episode_successes[-500:],
            "episode_spls": self._episode_spls[-500:],
            "opt_step_count": self._opt_step_count,  # for scheduler state recovery
            # Per-update metrics history; enables post-hoc analysis without
            # retaining huge training.log files.
            "update_metrics": self._update_metrics,
        }
        with open(os.path.join(ckpt_dir, "trainer_state.json"), "w") as f:
            json.dump(state, f, indent=2)
        torch.save(self.optimizer.state_dict(),
                   os.path.join(ckpt_dir, "optimizer.pt"))
        torch.save(self.scheduler.state_dict(),
                   os.path.join(ckpt_dir, "scheduler.pt"))

    def _auto_resume(self) -> None:
        """If a checkpoint exists in save_dir, load it and restore all state."""
        ckpt = self._find_latest_checkpoint()
        if ckpt is None:
            return
        logger.info("[PPO] Resuming from checkpoint: %s", ckpt)
        # Load policy weights
        self.policy.load_policy(ckpt)
        # Sync to inference models
        self.policy.sync_inference_models()
        # Restore trainer state
        with open(os.path.join(ckpt, "trainer_state.json")) as f:
            state = json.load(f)
        self._start_update_idx = state["update_idx"]
        self._global_step = state["global_step"]
        self._episode_count = state["episode_count"]
        self._episode_rewards = state.get("episode_rewards", [])
        self._episode_successes = state.get("episode_successes", [])
        self._episode_spls = state.get("episode_spls", [])
        self._update_metrics = state.get("update_metrics", [])
        self._opt_step_count = state.get("opt_step_count", self._warmup_steps + 1)
        # Restore optimizer
        opt_path = os.path.join(ckpt, "optimizer.pt")
        if os.path.exists(opt_path):
            self.optimizer.load_state_dict(
                torch.load(opt_path, map_location=self.policy.device_str)
            )
        # Restore scheduler (transformers scheduler is fully compatible)
        sch_path = os.path.join(ckpt, "scheduler.pt")
        if os.path.exists(sch_path):
            self.scheduler.load_state_dict(
                torch.load(sch_path, map_location=self.policy.device_str)
            )
        logger.info(
            "[PPO] Resumed: update=%d  global_step=%d  episodes=%d",
            self._start_update_idx, self._global_step, self._episode_count,
        )

    def _prune_checkpoints(self) -> None:
        """Remove old update_XXXXX checkpoints beyond save_limit (FIFO)."""
        if self.save_limit <= 0:
            return
        pattern = os.path.join(self.save_dir, "update_*")
        dirs = [d for d in glob.glob(pattern) if os.path.isdir(d)]
        items = []
        for d in dirs:
            base = os.path.basename(d)
            if not base.startswith("update_"):
                continue
            try:
                idx = int(base.split("_", 1)[1])
            except (ValueError, IndexError):
                continue
            if not os.path.isfile(os.path.join(d, "trainer_state.json")):
                continue
            items.append((idx, d))
        items.sort(key=lambda x: x[0])
        excess = len(items) - self.save_limit
        if excess <= 0:
            return
        for _, d in items[:excess]:
            try:
                shutil.rmtree(d)
                logger.info("[PPO] Pruned old checkpoint: %s", d)
            except Exception as exc:
                logger.warning("[PPO] Failed to prune %s: %s", d, exc)

    # ------------------------------------------------------------------
    # Main training loop
    # ------------------------------------------------------------------

    def train(self) -> None:
        """Full PPO training loop."""
        # Auto-resume from the latest checkpoint if one exists.
        self._auto_resume()

        # Reset all envs
        self.obs_list = [env.reset() for env in self.envs]
        # Debug: log observation summary + dump first RGB frame per env.
        debug_dir = os.path.join(self.save_dir, "obs_debug")
        os.makedirs(debug_dir, exist_ok=True)
        for i, obs in enumerate(self.obs_list):
            if not isinstance(obs, dict):
                logger.info("[debug] env%d obs type=%s", i, type(obs))
                continue
            rgb = obs.get("rgb")
            instr = obs.get("instruction", "")
            instr_len = len(instr) if isinstance(instr, str) else -1
            rgb_shape = getattr(rgb, "shape", None) if rgb is not None else None
            rgb_dtype = getattr(rgb, "dtype", None) if rgb is not None else None
            logger.info(
                "[debug] env%d obs keys=%s instruction_len=%d rgb_shape=%s rgb_dtype=%s",
                i,
                sorted(obs.keys()),
                instr_len,
                rgb_shape,
                rgb_dtype,
            )
            if rgb is not None:
                out_path = os.path.join(debug_dir, f"env{i}_first_frame.png")
                try:
                    imageio.imwrite(out_path, rgb)
                    logger.info("[debug] saved env%d first frame -> %s", i, out_path)
                except Exception as exc:
                    logger.exception("[debug] failed to save env%d first frame: %s", i, exc)
        
        for i in range(self.num_envs):
            # Ensure rollout model caches and histories are clean before step 0.
            self.policy.reset_pending(env_id=i)
            self._maybe_start_recording(env_idx=i)
        ep_rewards = [0.0] * self.num_envs
        ep_breakdowns: list = [defaultdict(float) for _ in range(self.num_envs)]

        for update_idx in range(self._start_update_idx, self.total_updates):
            t0 = time.time()
            # ---- Rollout collection phase --------------------------------
            self.buffer.clear()
            env_buffers = [RolloutBuffer() for _ in range(self.num_envs)]
            self.policy.eval()   # keep BN/Dropout in eval during rollout

            ep_rewards_this_update: List[float] = []
            ep_successes_this_update: List[float] = []
            ep_spls_this_update: List[float] = []

            steps_collected = 0
            while steps_collected < self.rollout_steps:
                # Sync global step to reward calculators (via subprocess-safe method)
                for env in self.envs:
                    try:
                        env.set_global_step(self._global_step)
                    except Exception:
                        pass  # best-effort; not critical if unsupported

                # Get actions — parallel if models live on different GPUs
                multi_gpu = len(set(self.policy._rollout_devices)) > 1
                if multi_gpu and self.num_envs > 1:
                    with ThreadPoolExecutor(max_workers=self.num_envs) as ex:
                        actions = list(ex.map(
                            lambda i: self.policy.act(self.obs_list[i], env_id=i),
                            range(self.num_envs),
                        ))
                else:
                    actions = [
                        self.policy.act(self.obs_list[i], env_id=i)
                        for i in range(self.num_envs)
                    ]

                # Step all envs in parallel (CPU-bound Habitat simulation)
                def _step(args):
                    i, (action_id, *_) = args
                    return self.envs[i].step(action_id)

                with ThreadPoolExecutor(max_workers=self.num_envs) as ex:
                    results = list(ex.map(_step, enumerate(actions)))

                # Process transitions
                for i, ((action_id, log_prob, chunk_words, chunk_idx),
                         (next_obs, reward, done, info)) in enumerate(
                             zip(actions, results)):
                    env_buffers[i].add(
                        Transition(
                            obs=self.obs_list[i],
                            action_id=action_id,
                            log_prob=log_prob,
                            reward=reward,
                            done=done,
                            reward_info={k: v for k, v in info.items()
                                         if k.startswith("r_")},
                            chunk_seq_words=chunk_words,
                            chunk_idx=chunk_idx,
                        )
                    )
                    ep_rewards[i] += reward
                    for k, v in info.items():
                        if k.startswith("r_"):
                            ep_breakdowns[i][k] += float(v)

                    action_name = {0:"stop",1:"forward",2:"left",3:"right"}.get(action_id, "?")
                    breakdown_str = "  ".join(
                        f"{k}={v:+.4f}" for k, v in sorted(info.items())
                        if k.startswith("r_") and not (k == "r_success" and v == 0.0)
                    )
                    print(
                        f"  [step {self._global_step:6d}|e{i}] ep={self._episode_count:4d}  "
                        f"act={action_name:<7s}  r={reward:+.4f}  |  {breakdown_str}"
                    )

                    if done:
                        saved = self.envs[i].stop_recording()
                        if saved:
                            logger.info("[video] saved → %s", saved)

                        success = bool(info.get("success", False))
                        spl = float(info.get("spl", 0.0))
                        _col = info.get("collisions", {})
                        collision_count = (
                            int(_col.get("count", 0)) if isinstance(_col, dict) else 0
                        )
                        bdstr = "  ".join(
                            f"{k}={v:+.4f}" for k, v in sorted(ep_breakdowns[i].items())
                        )
                        print(
                            f"\n{'='*70}\n"
                            f"[Episode {self._episode_count:4d}|env{i}]  "
                            f"steps={info.get('step','?'):>3}  "
                            f"total_reward={ep_rewards[i]:+.3f}  "
                            f"success={str(success):<5}  "
                            f"SPL={spl:.4f}  "
                            f"collisions={collision_count}\n"
                            f"  reward breakdown: {bdstr}\n"
                            f"{'='*70}\n"
                        )
                        ep_rewards_this_update.append(ep_rewards[i])
                        ep_successes_this_update.append(float(success))
                        ep_spls_this_update.append(spl)
                        ep_rewards[i] = 0.0
                        ep_breakdowns[i] = defaultdict(float)
                        self._episode_count += 1
                        self.obs_list[i] = self.envs[i].reset()
                        self.policy.reset_pending(env_id=i)
                        self._maybe_start_recording(env_idx=i)
                    else:
                        self.obs_list[i] = next_obs

                steps_collected += self.num_envs
                self._global_step += self.num_envs

            # ---- Estimate values for GAE (per-environment) --------------
            merged_transitions: List[Transition] = []
            returns_chunks: List[np.ndarray] = []
            advantage_chunks: List[np.ndarray] = []
            value_pred_chunks: List[np.ndarray] = []

            for env_idx, env_buffer in enumerate(env_buffers):
                if len(env_buffer) == 0:
                    continue

                values = self._batch_values(
                    env_buffer.transitions,
                    bootstrap_obs=self.obs_list[env_idx],
                )
                env_returns, env_advantages = env_buffer.compute_returns_and_advantages(
                    values, self.gamma, self.gae_lambda
                )

                merged_transitions.extend(env_buffer.transitions)
                returns_chunks.append(env_returns.astype(np.float32, copy=False))
                advantage_chunks.append(env_advantages.astype(np.float32, copy=False))
                value_pred_chunks.append(values[:-1].astype(np.float32, copy=False))

            # Flatten back to 1D arrays/lists for unchanged PPO minibatch code.
            self.buffer.transitions = merged_transitions
            if returns_chunks:
                returns = np.concatenate(returns_chunks, axis=0)
                advantages = np.concatenate(advantage_chunks, axis=0)
                value_preds = np.concatenate(value_pred_chunks, axis=0)
            else:
                returns = np.zeros(0, dtype=np.float32)
                advantages = np.zeros(0, dtype=np.float32)
                value_preds = np.zeros(0, dtype=np.float32)

            # Critic quality metric on the rollout batch before PPO updates.
            # explained_variance = 1 - Var(returns - value_preds) / Var(returns)
            # Can be negative when value predictions are worse than predicting
            # a constant mean return.
            if len(returns) > 0:
                ret_var = float(np.var(returns))
                if ret_var < 1e-8:
                    explained_variance = float("nan")
                else:
                    explained_variance = float(
                        1.0 - np.var(returns - value_preds) / (ret_var + 1e-8)
                    )
            else:
                explained_variance = float("nan")

            # Normalize advantages
            adv_mean, adv_std = advantages.mean(), advantages.std() + 1e-8
            advantages = (advantages - adv_mean) / adv_std

            # Recompute old log-probs using the SAME scoring path as new
            # log-probs (forward_with_grad / _forward_single), before any
            # optimizer step of this PPO update. This removes mismatch between
            # rollout-time lp extraction and update-time lp extraction.
            old_logprobs = self._compute_aligned_old_logprobs(self.buffer.transitions)

            # ---- PPO update phase ---------------------------------------
            self.policy.train()
            policy_losses, value_losses, entropies = [], [], []
            approx_kls, clip_fracs = [], []

            for epoch in range(self.ppo_epochs):
                if self.target_kl is not None and len(approx_kls) > 0:
                    # Early stopping based on KL divergence matching standard PPO practice
                    mean_kl = float(np.mean(approx_kls))
                    if mean_kl > 1.5 * self.target_kl:
                        logger.info(f"[PPO] Early stopping at epoch {epoch} due to reaching max kl: {mean_kl:.4f} > 1.5 * {self.target_kl}")
                        break

                indices = np.random.permutation(len(self.buffer))
                num_mb = math.ceil(len(indices) / self.mini_batch_size)
                self.optimizer.zero_grad()
                accum_count = 0

                for mb_start in range(0, len(indices), self.mini_batch_size):
                    mb_idx = indices[mb_start: mb_start + self.mini_batch_size]
                    mb_transitions = [self.buffer.transitions[i] for i in mb_idx]

                    missing_hist = [
                        i for i, t in enumerate(mb_transitions)
                        if not isinstance(t.obs, dict)
                        or "_rgb_history" not in t.obs
                    ]
                    if missing_hist:
                        raise RuntimeError(
                            "[PPO] Missing _rgb_history field in transitions "
                            f"at update={update_idx + 1}, mb_start={mb_start}, "
                            f"mb_indices={missing_hist}. "
                            "Every transition must carry an explicit _rgb_history "
                            "(single frame or multi-frame sequence)."
                        )

                    empty_hist = [
                        i for i, t in enumerate(mb_transitions)
                        if t.chunk_idx > 0 and len(t.obs.get("_rgb_history", [])) == 0
                    ]
                    if empty_hist:
                        raise RuntimeError(
                            "[PPO] Empty _rgb_history for chunk_idx>0 transitions "
                            f"at update={update_idx + 1}, mb_start={mb_start}, "
                            f"mb_indices={empty_hist}. "
                            "Chunked actions must reuse the behavior-observation "
                            "snapshot used during rollout."
                        )

                    obs_batch = [t.obs for t in mb_transitions]
                    action_batch = torch.tensor(
                        [t.action_id for t in mb_transitions],
                        dtype=torch.long, device=self.policy.device_str
                    )
                    old_lp = torch.tensor(
                        old_logprobs[mb_idx],
                        dtype=torch.float32, device=self.policy.device_str
                    )
                    ret_batch = torch.tensor(
                        returns[mb_idx], dtype=torch.float32,
                        device=self.policy.device_str
                    )
                    adv_batch = torch.tensor(
                        advantages[mb_idx], dtype=torch.float32,
                        device=self.policy.device_str
                    )

                    fwd = self.policy.forward_with_grad(
                        obs_batch, action_batch,
                        chunk_seq_words_batch=[t.chunk_seq_words for t in mb_transitions],
                        chunk_idx_batch=[t.chunk_idx for t in mb_transitions],
                        return_value=True,
                    )
                    new_lp = fwd["logprobs"]       # (B,)
                    ent = fwd["entropy"]            # (B,)
                    vals = fwd.get("values")        # (B,) or None

                    def _raise_nonfinite(name: str, tensor: torch.Tensor) -> None:
                        nan_cnt = int(torch.isnan(tensor).sum().item())
                        inf_cnt = int(torch.isinf(tensor).sum().item())
                        chunk_idxs = [int(t.chunk_idx) for t in mb_transitions]
                        hist_lens = [
                            len(t.obs.get("_rgb_history", []))
                            if isinstance(t.obs, dict) and t.obs.get("_rgb_history") is not None
                            else 0
                            for t in mb_transitions
                        ]
                        raise RuntimeError(
                            f"[PPO] Non-finite {name} at update={update_idx + 1}, "
                            f"mb_start={mb_start}: nan={nan_cnt}, inf={inf_cnt}, "
                            f"shape={tuple(tensor.shape)} | chunk_idx={chunk_idxs}, "
                            f"rgb_hist_len={hist_lens}"
                        )

                    if not torch.isfinite(old_lp).all():
                        _raise_nonfinite("old_logprob", old_lp)
                    if not torch.isfinite(new_lp).all():
                        _raise_nonfinite("new_logprob", new_lp)
                    if not torch.isfinite(ent).all():
                        _raise_nonfinite("entropy", ent)
                    if vals is not None and not torch.isfinite(vals).all():
                        _raise_nonfinite("value", vals)

                    # PPO-Clip policy loss
                    ratio = torch.exp(new_lp - old_lp)
                    if not torch.isfinite(ratio).all():
                        _raise_nonfinite("ratio", ratio)

                    # PPO diagnostics (Schulman-style approximate KL + clip frac)
                    with torch.no_grad():
                        # Unbiased KL estimator is: 0.5 * (new_lp - old_lp)**2
                        # The traditional (old_lp - new_lp).mean() is highly variant and often negative.
                        log_ratio = new_lp - old_lp
                        approx_kl_mb = 0.5 * (log_ratio ** 2).mean()
                        clip_frac_mb = ((ratio - 1.0).abs() > self.clip_eps).float().mean()
                        approx_kls.append(float(approx_kl_mb.item()))
                        clip_fracs.append(float(clip_frac_mb.item()))

                    surr1 = ratio * adv_batch
                    surr2 = torch.clamp(ratio, 1.0 - self.clip_eps,
                                        1.0 + self.clip_eps) * adv_batch
                    policy_loss = -torch.min(surr1, surr2).mean()

                    # Value loss
                    value_loss = torch.tensor(0.0, device=self.policy.device_str)
                    if vals is not None:
                        value_loss = F.mse_loss(vals, ret_batch)

                    # Entropy bonus
                    entropy_loss = -ent.mean()

                    loss = (
                        policy_loss
                        + self.value_coef * value_loss
                        + self.entropy_coef * entropy_loss
                    ) / self.grad_accum_steps

                    if not torch.isfinite(policy_loss):
                        _raise_nonfinite("policy_loss", policy_loss.reshape(1))
                    if not torch.isfinite(value_loss):
                        _raise_nonfinite("value_loss", value_loss.reshape(1))
                    if not torch.isfinite(entropy_loss):
                        _raise_nonfinite("entropy_loss", entropy_loss.reshape(1))
                    if not torch.isfinite(loss):
                        _raise_nonfinite("total_loss", loss.reshape(1))

                    loss.backward()

                    policy_losses.append(policy_loss.item())
                    value_losses.append(value_loss.item() if vals is not None else 0.0)
                    entropies.append(ent.mean().item())

                    accum_count += 1
                    if accum_count % self.grad_accum_steps == 0 or \
                            mb_start + self.mini_batch_size >= len(indices):
                        torch.nn.utils.clip_grad_norm_(
                            [p for p in self.policy.parameters() if p.requires_grad],
                            self.max_grad_norm,
                        )

                        bad_grad_name = None
                        for name, param in self.policy.named_parameters():
                            if not param.requires_grad or param.grad is None:
                                continue
                            if not torch.isfinite(param.grad).all():
                                bad_grad_name = name
                                break
                        if bad_grad_name is not None:
                            raise RuntimeError(
                                "[PPO] Non-finite gradient detected at "
                                f"update={update_idx + 1}, mb_start={mb_start}, "
                                f"param={bad_grad_name}"
                            )

                        self.optimizer.step()

                        bad_param_name = None
                        for name, param in self.policy.named_parameters():
                            if not param.requires_grad:
                                continue
                            if not torch.isfinite(param).all():
                                bad_param_name = name
                                break
                        if bad_param_name is not None:
                            raise RuntimeError(
                                "[PPO] Non-finite parameter detected right after optimizer "
                                f"step at update={update_idx + 1}, mb_start={mb_start}, "
                                f"param={bad_param_name}"
                            )

                        self._opt_step_count += 1
                        self.scheduler.step()  # Now includes warmup + cosine decay
                        self.optimizer.zero_grad()
                        accum_count = 0

            # After PPO update: sync LoRA weights to inference models on GPU 1+2
            self.policy.sync_inference_models()
            # Switch all rollout models back to eval mode (run_type already
            # reset per-env, but policy.train() may have flipped flags)
            self.policy.eval()

            # ---- Logging ------------------------------------------------
            if ep_rewards_this_update:
                self._episode_rewards.extend(ep_rewards_this_update)
                self._episode_successes.extend(ep_successes_this_update)
                self._episode_spls.extend(ep_spls_this_update)

            recent_r   = self._episode_rewards[-20:]
            recent_sr  = self._episode_successes[-20:]
            recent_spl = self._episode_spls[-20:]
            elapsed = time.time() - t0
            mean_ploss = float(np.mean(policy_losses)) if policy_losses else 0.0
            mean_vloss = float(np.mean(value_losses)) if value_losses else 0.0
            mean_ent   = float(np.mean(entropies)) if entropies else 0.0
            mean_kl    = float(np.mean(approx_kls)) if approx_kls else float("nan")
            mean_clipf = float(np.mean(clip_fracs)) if clip_fracs else float("nan")
            cur_lr = float(self.scheduler.get_last_lr()[0]) if self.scheduler else 0.0

            # Persist this update's summary so logs are optional for analysis.
            self._update_metrics.append({
                "update": int(update_idx + 1),
                "total_updates": int(self.total_updates),
                "time_sec": float(elapsed),
                "global_step": int(self._global_step),
                "episodes": int(self._episode_count),
                "recent_episodes": int(len(recent_r)),
                "recent_successes": int(sum(recent_sr)) if recent_sr else 0,
                "mean_reward": float(np.mean(recent_r)) if recent_r else 0.0,
                "success_rate": float(np.mean(recent_sr)) if recent_sr else 0.0,
                "mean_SPL": float(np.mean(recent_spl)) if recent_spl else 0.0,
                "policy_loss": mean_ploss,
                "value_loss": mean_vloss,
                "entropy": mean_ent,
                "approx_kl": mean_kl,
                "clip_frac": mean_clipf,
                "explained_variance": float(explained_variance),
                "lr": cur_lr,
            })

            if (update_idx + 1) % self.log_interval == 0:
                log_msg = (
                    f"\n{'#'*70}\n"
                    f"[PPO update {update_idx+1:4d}/{self.total_updates}]  "
                    f"time={elapsed:.1f}s  "
                    f"global_step={self._global_step}  "
                    f"episodes={self._episode_count}\n"
                    f"  Episode stats (last {len(recent_r)}):\n"
                    f"    mean_reward  = {np.mean(recent_r) if recent_r else 0.0:+.4f}\n"
                    f"    success_rate = {np.mean(recent_sr) if recent_sr else 0.0:.4f}  "
                    f"({int(sum(recent_sr))}/{len(recent_sr)} episodes)\n"
                    f"    mean_SPL     = {np.mean(recent_spl) if recent_spl else 0.0:.4f}\n"
                    f"  Loss (this update):\n"
                    f"    policy_loss  = {mean_ploss:.6f}\n"
                    f"    value_loss   = {mean_vloss:.6f}\n"
                    f"    entropy      = {mean_ent:.6f}\n"
                    f"    approx_kl    = {mean_kl:.6f}\n"
                    f"    clip_frac    = {mean_clipf:.6f}\n"
                    f"    explained_variance = {explained_variance:.6f}\n"
                    f"    lr           = {cur_lr:.2e}\n"
                    f"{'#'*70}\n"
                )
                print(log_msg)
                logger.info(log_msg)

            if (update_idx + 1) % self.save_interval == 0:
                logger.info(f"[PPO] Saving checkpoint at update {update_idx + 1} (save_interval={self.save_interval})")
                ckpt_dir = os.path.join(self.save_dir, f"update_{update_idx + 1:05d}")
                logger.info(f"[PPO] Creating checkpoint dir: {ckpt_dir}")
                self.policy.save_policy(ckpt_dir)
                # Save trainer state (progress + optimizer + scheduler) so
                # training can be resumed later with --resume.
                self._start_update_idx = update_idx + 1
                self._save_trainer_state(ckpt_dir)
                logger.info("[PPO] Checkpoint saved → %s", ckpt_dir)
                self._prune_checkpoints()

        # Final save
        final_dir = os.path.join(self.save_dir, "final")
        self.policy.save_policy(final_dir)
        self._start_update_idx = self.total_updates
        self._save_trainer_state(final_dir)
        logger.info("[PPO] Training complete.")

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    # ------------------------------------------------------------------
    # Video helpers
    # ------------------------------------------------------------------

    def _maybe_start_recording(self, env_idx: int = 0) -> None:
        """Start an EpisodeVideoRecorder for env_idx=0 if the interval criterion
        is met.  Only env 0 is recorded to avoid storage overhead."""
        if not self._video_save_dir:
            return
        if env_idx != 0:  # only record the primary environment
            return
        if self._episode_count % self._video_save_interval != 0:
            return
        ep_id = getattr(self.envs[0], "_episode_id", str(self._episode_count))
        filename = f"ep{self._episode_count:05d}_{ep_id}.mp4"
        out_path = os.path.join(self._video_save_dir, filename)
        self.envs[0].start_recording(
            out_path,
            fps=self._video_fps,
            frame_width=self._video_frame_width,
            frame_height=self._video_frame_height,
        )
        logger.info(
            "[video] recording episode %d (id=%s) → %s",
            self._episode_count, ep_id, out_path,
        )

    def _batch_values(
        self,
        transitions: List[Transition],
        bootstrap_obs: Dict,
    ) -> np.ndarray:
        """Compute V(s) for all transitions + bootstrap value; shape (T+1,)."""
        values = np.zeros(len(transitions) + 1, dtype=np.float32)
        with torch.no_grad():
            for i, t in enumerate(transitions):
                _, _, v = self.policy._forward_single(
                    t.obs, t.action_id, return_value=True,
                    chunk_seq_words=t.chunk_seq_words,
                    chunk_idx=t.chunk_idx,
                )
                if v is not None:
                    values[i] = float(v.item())
            # Bootstrap value for the step after the last collected transition
            _, _, v_boot = self.policy._forward_single(
                bootstrap_obs, 0, return_value=True
            )
            if v_boot is not None:
                values[-1] = float(v_boot.item())
        return values

    def _compute_aligned_old_logprobs(
        self,
        transitions: List[Transition],
    ) -> np.ndarray:
        """Compute old log-probs with the same scorer used for new log-probs.

        We evaluate every stored transition once (before PPO SGD starts) via
        policy.forward_with_grad(..., return_value=False) under no_grad mode.
        This guarantees old/new log-probs are defined by the same constrained
        token log-prob computation and context handling.
        """
        if not transitions:
            return np.zeros(0, dtype=np.float32)

        old_lp = np.zeros(len(transitions), dtype=np.float32)
        batch_size = max(1, self.mini_batch_size)

        # Keep module mode unchanged after this helper.
        was_training = self.policy.training
        self.policy.train()  # match update-time module mode as closely as possible
        try:
            with torch.no_grad():
                for start in range(0, len(transitions), batch_size):
                    end = min(start + batch_size, len(transitions))
                    chunk = transitions[start:end]

                    obs_batch = [t.obs for t in chunk]
                    action_batch = torch.tensor(
                        [t.action_id for t in chunk],
                        dtype=torch.long,
                        device=self.policy.device_str,
                    )

                    fwd = self.policy.forward_with_grad(
                        obs_batch,
                        action_batch,
                        chunk_seq_words_batch=[t.chunk_seq_words for t in chunk],
                        chunk_idx_batch=[t.chunk_idx for t in chunk],
                        return_value=False,
                    )
                    lp = fwd["logprobs"].detach().float().cpu().numpy()
                    old_lp[start:end] = lp
        finally:
            self.policy.train(mode=was_training)

        return old_lp
