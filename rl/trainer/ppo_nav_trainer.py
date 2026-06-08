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
import importlib.util
import json
import os
import math
import time
import logging
import shutil
import sys
import types
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

import numpy as np
import imageio.v2 as imageio
import torch
import torch.nn.functional as F
from concurrent.futures import ThreadPoolExecutor
from torch.optim import AdamW
from transformers import get_cosine_schedule_with_warmup

_TRAINER_ROOT = Path(__file__).resolve().parents[3]
for _p in (
    _TRAINER_ROOT / "habitat-lab" / "habitat-lab",
    _TRAINER_ROOT / "habitat-lab" / "habitat-baselines",
):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

try:
    from gym import spaces as gym_spaces
except ImportError:
    class _Space:
        pass

    class _Box(_Space):
        def __init__(self, low, high, shape, dtype):
            self.low = low
            self.high = high
            self.shape = tuple(shape)
            self.dtype = np.dtype(dtype)

    class _Discrete(_Space):
        def __init__(self, n):
            self.n = int(n)
            self.shape = ()

    class _Dict(_Space):
        def __init__(self, spaces_dict):
            self.spaces = dict(spaces_dict)

    _gym_mod = types.ModuleType("gym")
    _gym_mod.spaces = types.SimpleNamespace(
        Space=_Space, Box=_Box, Discrete=_Discrete, Dict=_Dict
    )
    sys.modules.setdefault("gym", _gym_mod)
    gym_spaces = _gym_mod.spaces

from habitat_baselines.common.rollout_storage import RolloutStorage
from habitat_baselines.rl.ppo.ppo_trainer import PPOTrainer as HabitatPPOTrainer
from trainer.obs_pool import EpisodeObsPool, ObsRef

logger = logging.getLogger(__name__)


def _load_deepspeed_config(config_path: str, *, micro_batch_size: int, grad_accum_steps: int, grad_clip: float) -> Dict[str, Any]:
    with open(config_path, "r", encoding="utf-8") as f:
        ds_config = json.load(f)
    ds_config["train_micro_batch_size_per_gpu"] = int(micro_batch_size)
    ds_config["gradient_accumulation_steps"] = int(grad_accum_steps)
    ds_config["train_batch_size"] = int(micro_batch_size * grad_accum_steps)
    ds_config["gradient_clipping"] = float(grad_clip)
    return ds_config


# ---------------------------------------------------------------------------
# Rollout buffer
# ---------------------------------------------------------------------------

@dataclass
class Transition:
    obs_ref: ObsRef
    action_ids: List[int]
    log_prob: float              # rollout-time behavior log-prob from generate path
    reward: float
    done: bool
    value_pred: float
    rollout_env_id: int = 0
    log_prob_source: str = "unknown"
    reward_info: Dict[str, float] = field(default_factory=dict)
    chunk_seq_words: List[str] = field(default_factory=list)
    executed_action_count: int = 0


@dataclass
class ActiveChunk:
    obs_ref: ObsRef
    value_pred: float
    rollout_env_id: int
    log_prob_source: str
    chunk_seq_words: List[str]
    action_ids: List[int] = field(default_factory=list)
    log_prob: float = 0.0
    reward: float = 0.0
    reward_info: Dict[str, float] = field(default_factory=dict)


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

class PPONavTrainer(HabitatPPOTrainer):
    """PPO trainer for Uni-NaVid RL fine-tuning.

    Parameters
    ----------
    policy : UniNaVIDRLPolicy
        The policy + value head model.
    env_factory : callable
        ``env_factory()`` → NavRLEnv.  Called once at startup.
    lr : float
        Backbone learning rate.
    value_head_lr_mult : float
        Value-head LR multiplier relative to backbone LR.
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
    hf_export_on_train_end : bool
        If True, export a HuggingFace-compatible model directory after training.
    hf_export_dir : str or None
        Export directory. If None, defaults to save_dir/final_hf_pretrained.
    """

    def __init__(
        self,
        policy,                          # UniNaVIDRLPolicy
        env_factory,                     # callable → NavRLEnv
        eval_env_factory=None,           # callable → NavRLEnv for post-update eval
        num_envs: int = 1,               # parallel environments (one per GPU)
        lr: float = 3e-5,
        value_head_lr_mult: float = 10.0,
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
        eval_episodes_per_update: int = 1,
        use_deepspeed: bool = False,
        deepspeed_config: Optional[str] = None,
        hf_export_on_train_end: bool = False,
        hf_export_dir: Optional[str] = None,
        dataset_tag: Optional[str] = None,
        used_episodes_json_path: Optional[str] = None,
        initial_used_episode_keys: Optional[List[str]] = None,
    ) -> None:
        self.policy = policy
        self.num_envs = num_envs
        self.envs = [env_factory() for _ in range(num_envs)]
        logger.info("[PPO] Rollout collection uses SubprocessNavEnv list (%d envs).", self.num_envs)
        self.eval_env = (eval_env_factory or env_factory)()
        self._eval_env_id = self.num_envs
        self.eval_episodes_per_update = max(0, int(eval_episodes_per_update))
        self.obs_list: list = [None] * self.num_envs  # current obs for each env
        self.obs_refs: List[ObsRef] = []
        self._env_episode_ids: List[int] = [0] * self.num_envs
        self.obs_pool = EpisodeObsPool.get_instance()
        self.obs_pool.reset()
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

        self.base_lr = float(lr)
        self.value_head_lr_mult = float(value_head_lr_mult)
        self.value_head_lr = self.base_lr * self.value_head_lr_mult

        named_trainable = [
            (name, param)
            for name, param in policy.named_parameters()
            if param.requires_grad
        ]
        if not named_trainable:
            raise ValueError("No trainable parameters found for optimizer.")

        backbone_params = [
            param for name, param in named_trainable if not name.startswith("value_head.")
        ]
        value_head_params = [
            param for name, param in named_trainable if name.startswith("value_head.")
        ]

        param_groups: List[Dict[str, Any]] = []
        if backbone_params:
            param_groups.append({"params": backbone_params, "lr": self.base_lr})
        if value_head_params:
            param_groups.append({"params": value_head_params, "lr": self.value_head_lr})
        self.deepspeed_enabled = False
        self.deepspeed_engine = None
        self._deepspeed_config_path = deepspeed_config
        if use_deepspeed and importlib.util.find_spec("deepspeed") is not None:
            import deepspeed  # type: ignore

            ds_config = _load_deepspeed_config(
                deepspeed_config or str(_TRAINER_ROOT / "Uni-NaVid" / "scripts" / "zero2.json"),
                micro_batch_size=self.mini_batch_size,
                grad_accum_steps=self.grad_accum_steps,
                grad_clip=self.max_grad_norm,
            )
            engine, optimizer, _, _ = deepspeed.initialize(
                model=self.policy,
                model_parameters=param_groups,
                config=ds_config,
            )
            self.deepspeed_enabled = True
            self.deepspeed_engine = engine
            self.policy = engine.module
            self.optimizer = optimizer
        else:
            self.optimizer = AdamW(param_groups, weight_decay=0.0)
        print(
            "[PPO] Optimizer LR groups: "
            f"backbone={len(backbone_params)} params @ {self.base_lr:.2e}, "
            f"value_head={len(value_head_params)} params @ {self.value_head_lr:.2e} "
            f"(x{self.value_head_lr_mult:.1f})",
            flush=True,
        )
        print(
            f"[PPO] DeepSpeed enabled={int(self.deepspeed_enabled)}",
            flush=True,
        )

        if not value_head_params:
            print(
                "[PPO][WARN] No trainable value_head parameters detected; "
                "differential LR is not applied to value head.",
                flush=True,
            )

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
        self._rollout_obs_key = "policy_dummy"
        self._rollout_observation_space = gym_spaces.Dict({
            self._rollout_obs_key: gym_spaces.Box(
                low=0.0, high=1.0, shape=(1,), dtype=np.float32
            )
        })
        self._rollout_action_space = gym_spaces.Discrete(4)
        self.rollout_storage: Optional[RolloutStorage] = None
        self._hf_export_on_train_end = bool(hf_export_on_train_end)
        self._hf_export_dir = hf_export_dir
        self._global_step = 0
        self._episode_count = 0
        self._episode_rewards: List[float] = []
        self._episode_successes: List[float] = []
        self._episode_spls: List[float] = []
        self._eval_episode_rewards: List[float] = []
        self._eval_episode_successes: List[float] = []
        self._eval_episode_spls: List[float] = []
        self._update_metrics: List[Dict[str, Any]] = []
        self._start_update_idx: int = 0   # overwritten by _auto_resume
        self._dataset_tag: Optional[str] = str(dataset_tag) if dataset_tag else None
        self._used_episodes_json_path: Optional[str] = used_episodes_json_path
        self._used_episode_keys: Set[str] = set(initial_used_episode_keys or [])
        self._used_episode_keys_dirty: bool = False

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
            "eval_episode_rewards": self._eval_episode_rewards[-500:],
            "eval_episode_successes": self._eval_episode_successes[-500:],
            "eval_episode_spls": self._eval_episode_spls[-500:],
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
        self._eval_episode_rewards = state.get("eval_episode_rewards", [])
        self._eval_episode_successes = state.get("eval_episode_successes", [])
        self._eval_episode_spls = state.get("eval_episode_spls", [])
        self._update_metrics = state.get("update_metrics", [])
        self._opt_step_count = state.get("opt_step_count", self._warmup_steps + 1)
        # Restore optimizer
        opt_path = os.path.join(ckpt, "optimizer.pt")
        optimizer_loaded = False
        if os.path.exists(opt_path):
            try:
                self.optimizer.load_state_dict(
                    torch.load(opt_path, map_location=self.policy.device_str)
                )
                optimizer_loaded = True
            except ValueError as exc:
                logger.warning(
                    "[PPO] Optimizer state not loaded (likely param-group mismatch): %s. "
                    "Continuing with fresh optimizer state.",
                    exc,
                )
        # Restore scheduler (transformers scheduler is fully compatible)
        sch_path = os.path.join(ckpt, "scheduler.pt")
        if os.path.exists(sch_path):
            try:
                if optimizer_loaded:
                    self.scheduler.load_state_dict(
                        torch.load(sch_path, map_location=self.policy.device_str)
                    )
                else:
                    logger.warning(
                        "[PPO] Scheduler state not loaded because optimizer state was skipped."
                    )
            except Exception as exc:
                logger.warning("[PPO] Failed to load scheduler state: %s", exc)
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

    def _episode_key_for_env(self, env_idx: int) -> Optional[str]:
        if env_idx < 0 or env_idx >= len(self.envs):
            return None
        env = self.envs[env_idx]
        episode_id = getattr(env, "_episode_id", None)
        if episode_id is None:
            return None
        scene_id = getattr(env, "_scene_id", "unknown_scene")
        return f"{scene_id}::{episode_id}"

    def _mark_episode_used(self, env_idx: int) -> None:
        key = self._episode_key_for_env(env_idx)
        if not key:
            return
        if key in self._used_episode_keys:
            return
        self._used_episode_keys.add(key)
        self._used_episode_keys_dirty = True

    def _reset_rollout_envs(self) -> List[Any]:
        return [env.reset() for env in self.envs]

    def _reset_rollout_env_at(self, env_idx: int) -> Any:
        return self.envs[env_idx].reset()

    def _set_global_step_on_rollout_envs(self) -> None:
        for env in self.envs:
            try:
                env.set_global_step(self._global_step)
            except Exception:
                pass

    def _step_rollout_envs(self, action_ids: List[int]) -> List[Tuple[Any, float, bool, Dict]]:
        def _step(args):
            i, action_id = args
            return self.envs[i].step(action_id)

        with ThreadPoolExecutor(max_workers=self.num_envs) as ex:
            return list(ex.map(_step, enumerate(action_ids)))

    def _collect_rollout_actions(self) -> List[Tuple[int, float, List[str], int]]:
        """Collect actions without concurrent generate() calls on one model copy."""
        rollout_models = getattr(self.policy, "_rollout_models", [None])
        num_rollout_models = max(1, len(rollout_models))

        model_to_envs: Dict[int, List[int]] = defaultdict(list)
        for env_id in range(self.num_envs):
            rollout_idx = min(env_id, num_rollout_models - 1)
            model_to_envs[rollout_idx].append(env_id)

        def _act_group(env_ids: List[int]) -> List[Tuple[int, Tuple[int, float, List[str], int]]]:
            return [
                (env_id, self.policy.act(self.obs_list[env_id], env_id=env_id))
                for env_id in env_ids
            ]

        actions: List[Optional[Tuple[int, float, List[str], int]]] = [None] * self.num_envs
        if len(model_to_envs) > 1:
            # Multiple envs can map to the same rollout model when num_envs is
            # larger than the number of model copies.  Only parallelize across
            # distinct model instances; generation/cache state is not safe to
            # share between concurrent calls on one model.
            with ThreadPoolExecutor(max_workers=len(model_to_envs)) as ex:
                for group_results in ex.map(_act_group, model_to_envs.values()):
                    for env_id, action in group_results:
                        actions[env_id] = action
        else:
            for env_id, action in _act_group(list(range(self.num_envs))):
                actions[env_id] = action

        if any(action is None for action in actions):
            raise RuntimeError("Failed to collect rollout actions for all envs.")
        return [action for action in actions if action is not None]

    def _save_used_episode_keys(self) -> None:
        if not self._dataset_tag or not self._used_episodes_json_path:
            return
        if not self._used_episode_keys_dirty and os.path.exists(self._used_episodes_json_path):
            return

        manifest: Dict[str, Any] = {}
        if os.path.exists(self._used_episodes_json_path):
            try:
                with open(self._used_episodes_json_path, "r", encoding="utf-8") as f:
                    loaded = json.load(f)
                if isinstance(loaded, dict):
                    manifest = loaded
            except Exception as exc:
                logger.warning(
                    "[PPO] Failed to read used episodes file %s: %s",
                    self._used_episodes_json_path,
                    exc,
                )

        datasets = manifest.get("datasets")
        if not isinstance(datasets, dict):
            datasets = {}
            manifest["datasets"] = datasets

        datasets[self._dataset_tag] = {
            "used_episode_keys": sorted(self._used_episode_keys),
            "count": len(self._used_episode_keys),
            "updated_at_unix": int(time.time()),
        }

        out_dir = os.path.dirname(self._used_episodes_json_path)
        if out_dir:
            os.makedirs(out_dir, exist_ok=True)
        tmp_path = self._used_episodes_json_path + ".tmp"
        with open(tmp_path, "w", encoding="utf-8") as f:
            json.dump(manifest, f, indent=2)
        os.replace(tmp_path, self._used_episodes_json_path)
        self._used_episode_keys_dirty = False

    def _rollout_horizon(self) -> int:
        return max(1, math.ceil(self.rollout_steps / self.num_envs))

    def _dummy_observation_batch(self) -> Dict[str, torch.Tensor]:
        return {
            self._rollout_obs_key: torch.zeros(
                (self.num_envs, 1), dtype=torch.float32
            )
        }

    def _build_rollout_storage(self) -> RolloutStorage:
        storage = RolloutStorage(
            numsteps=self._rollout_horizon(),
            num_envs=self.num_envs,
            observation_space=self._rollout_observation_space,
            action_space=self._rollout_action_space,
            recurrent_hidden_state_size=1,
            num_recurrent_layers=1,
            is_double_buffered=False,
        )
        storage.insert_first_observations(self._dummy_observation_batch())
        return storage

    def _predict_values_for_obs_batch(self, obs_refs: List[ObsRef]) -> np.ndarray:
        if not obs_refs:
            return np.zeros(0, dtype=np.float32)

        obs_batch = self.obs_pool.get_obs_batch(obs_refs, use_behavior_history=False)
        action_batch = torch.zeros(
            len(obs_batch), dtype=torch.long, device=self.policy.device_str
        )
        with torch.no_grad():
            fwd = self.policy.forward_with_grad(
                obs_batch,
                action_batch,
                chunk_seq_words_batch=None,
                chunk_idx_batch=None,
                return_value=True,
                verbose=False,
            )
        values = fwd.get("values")
        if values is None:
            return np.zeros(len(obs_batch), dtype=np.float32)
        return values.detach().float().cpu().numpy().astype(np.float32, copy=False)

    def _flatten_rollout_storage(self, key: str, current_steps: int) -> np.ndarray:
        if self.rollout_storage is None:
            raise RuntimeError("[PPO] RolloutStorage is not initialized")
        tensor = self.rollout_storage.buffers[key][:current_steps]
        return tensor.reshape(-1).detach().cpu().numpy().astype(np.float32, copy=False)

    def _format_bytes(self, num_bytes: int) -> str:
        units = ["B", "KiB", "MiB", "GiB", "TiB"]
        value = float(max(0, int(num_bytes)))
        unit_idx = 0
        while value >= 1024.0 and unit_idx < len(units) - 1:
            value /= 1024.0
            unit_idx += 1
        return f"{value:.2f}{units[unit_idx]}"

    def _count_action_words(self, chunk_seq_words: List[str]) -> int:
        return sum(1 for word in chunk_seq_words if word != "<eos>")

    def _finalize_active_chunk(
        self,
        active_chunk: ActiveChunk,
        *,
        done: bool,
    ) -> Transition:
        return Transition(
            obs_ref=active_chunk.obs_ref,
            action_ids=list(active_chunk.action_ids),
            log_prob=float(active_chunk.log_prob),
            reward=float(active_chunk.reward),
            done=bool(done),
            value_pred=float(active_chunk.value_pred),
            rollout_env_id=int(active_chunk.rollout_env_id),
            log_prob_source=str(active_chunk.log_prob_source),
            reward_info=dict(active_chunk.reward_info),
            chunk_seq_words=list(active_chunk.chunk_seq_words),
            executed_action_count=int(len(active_chunk.action_ids)),
        )

    def _compute_chunk_returns_and_advantages(
        self,
        transitions: List[Transition],
        bootstrap_values_by_env: Dict[int, float],
    ) -> Tuple[np.ndarray, np.ndarray]:
        if not transitions:
            return (
                np.zeros(0, dtype=np.float32),
                np.zeros(0, dtype=np.float32),
            )

        returns = np.zeros(len(transitions), dtype=np.float32)
        advantages = np.zeros(len(transitions), dtype=np.float32)
        transition_indices_by_env: Dict[int, List[int]] = defaultdict(list)
        for idx, transition in enumerate(transitions):
            transition_indices_by_env[int(transition.rollout_env_id)].append(idx)

        for env_id, indices in transition_indices_by_env.items():
            gae = 0.0
            next_value = float(bootstrap_values_by_env.get(int(env_id), 0.0))
            for idx in reversed(indices):
                transition = transitions[idx]
                done = float(transition.done)
                delta = (
                    float(transition.reward)
                    + self.gamma * next_value * (1.0 - done)
                    - float(transition.value_pred)
                )
                gae = delta + self.gamma * self.gae_lambda * (1.0 - done) * gae
                advantages[idx] = gae
                returns[idx] = gae + float(transition.value_pred)
                next_value = float(transition.value_pred)

        return returns, advantages

    def _log_obs_pool_stats(
        self,
        *,
        stage: str,
        update_idx: Optional[int] = None,
    ) -> None:
        stats = self.obs_pool.get_stats()
        prefix = f"[ObsPool][{stage}]"
        if update_idx is not None:
            prefix += f"[update {update_idx}]"

        logger.info(
            "%s envs=%d episodes=%d obs=%d frames=%d approx_rgb_mem=%s",
            prefix,
            stats["active_envs"],
            stats["active_episodes"],
            stats["total_obs"],
            stats["total_frames"],
            self._format_bytes(stats["total_frame_bytes"]),
        )

        episode_summaries = [
            (
                f"env{item['env_id']}:ep{item['episode_id']}"
                f"(obs={item['obs_count']},frames={item['frame_count']},"
                f"mem={self._format_bytes(item['frame_bytes'])})"
            )
            for item in stats["per_episode"]
        ]
        if episode_summaries:
            logger.info("%s active episodes -> %s", prefix, " | ".join(episode_summaries))
        else:
            logger.info("%s active episodes -> none", prefix)

    def _log_trainable_modules_and_lrs(self) -> None:
        """Log all trainable modules and their effective learning rates."""
        param_to_lr: Dict[int, float] = {}
        for group in self.optimizer.param_groups:
            group_lr = float(group.get("lr", 0.0))
            for param in group.get("params", []):
                param_to_lr[id(param)] = group_lr

        module_stats: Dict[str, Dict[str, Any]] = {}
        unmapped: List[str] = []
        total_trainable_params = 0

        for name, param in self.policy.named_parameters():
            if not param.requires_grad:
                continue
            lr = param_to_lr.get(id(param), None)
            if lr is None:
                unmapped.append(name)
                continue

            module_name = name.rsplit(".", 1)[0] if "." in name else name
            stat = module_stats.setdefault(
                module_name,
                {"lrs": set(), "numel": 0, "param_count": 0},
            )
            stat["lrs"].add(lr)
            stat["numel"] += int(param.numel())
            stat["param_count"] += 1
            total_trainable_params += int(param.numel())

        print("[PPO] ===== Trainable modules + learning rates =====", flush=True)
        print(
            f"[PPO] Trainable modules: {len(module_stats)}, "
            f"trainable params: {total_trainable_params}",
            flush=True,
        )

        for module_name in sorted(module_stats.keys()):
            stat = module_stats[module_name]
            lrs_sorted = sorted(stat["lrs"])
            if len(lrs_sorted) == 1:
                lr_repr = f"{lrs_sorted[0]:.2e}"
            else:
                lr_repr = ",".join(f"{lr:.2e}" for lr in lrs_sorted)
            print(
                f"[PPO][LR] {module_name} | lr={lr_repr} | "
                f"params={stat['numel']} tensors={stat['param_count']}",
                flush=True,
            )

        if unmapped:
            print(
                f"[PPO][WARN] {len(unmapped)} trainable parameters were not found "
                "in optimizer groups.",
                flush=True,
            )
            for name in unmapped:
                print(f"[PPO][LR][unmapped] {name}", flush=True)
        print("[PPO] =============================================", flush=True)

    # ------------------------------------------------------------------
    # Main training loop
    # ------------------------------------------------------------------

    def train(self) -> None:
        """Full PPO training loop."""
        self._auto_resume()
        self._log_trainable_modules_and_lrs()

        self.obs_pool.reset()
        self.obs_list = self._reset_rollout_envs()
        self._env_episode_ids = [0] * self.num_envs
        self.obs_refs = [
            self.obs_pool.add_obs(
                env_id=i,
                episode_id=self._env_episode_ids[i],
                obs=obs,
            )
            for i, obs in enumerate(self.obs_list)
        ]
        self._log_obs_pool_stats(stage="init")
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
            self.policy.reset_pending(env_id=i)
            self._maybe_start_recording(env_idx=i)
        ep_rewards = [0.0] * self.num_envs
        ep_breakdowns: list = [defaultdict(float) for _ in range(self.num_envs)]

        for update_idx in range(self._start_update_idx, self.total_updates):
            t0 = time.time()
            # ---- Rollout collection phase --------------------------------
            self.buffer.clear()
            self.rollout_storage = None
            self.policy.eval()   # keep BN/Dropout in eval during rollout

            ep_rewards_this_update: List[float] = []
            ep_successes_this_update: List[float] = []
            ep_spls_this_update: List[float] = []
            update_total_reward = 0.0

            steps_collected = 0
            rollout_transitions: List[Transition] = []
            completed_episode_ids: Dict[int, set] = defaultdict(set)
            active_chunks: List[Optional[ActiveChunk]] = [None] * self.num_envs
            while steps_collected < self.rollout_steps:
                # Sync global step to reward calculators (via subprocess-safe method)
                self._set_global_step_on_rollout_envs()

                actions = self._collect_rollout_actions()

                chunk_start_env_ids = [
                    i for i, (_, _, _, chunk_idx) in enumerate(actions)
                    if int(chunk_idx) == 0
                ]
                chunk_start_values_by_env: Dict[int, float] = {}
                if chunk_start_env_ids:
                    chunk_start_values = self._predict_values_for_obs_batch(
                        [self.obs_refs[i] for i in chunk_start_env_ids]
                    )
                    chunk_start_values_by_env = {
                        env_id: float(value)
                        for env_id, value in zip(chunk_start_env_ids, chunk_start_values)
                    }

                # Step all envs in parallel through SubprocessNavEnv workers.
                action_ids = [int(action_id) for action_id, *_ in actions]
                results = self._step_rollout_envs(action_ids)

                # Process transitions in the same step-major order as RolloutStorage.
                for i, ((action_id, log_prob, chunk_words, chunk_idx),
                        (next_obs, reward, done, info)) in enumerate(zip(actions, results)):
                    if int(chunk_idx) == 0:
                        if active_chunks[i] is not None:
                            raise RuntimeError(
                                f"[PPO] Encountered new chunk for env {i} before finalizing the previous chunk."
                            )
                        active_chunks[i] = ActiveChunk(
                            obs_ref=self.obs_refs[i],
                            value_pred=float(chunk_start_values_by_env[i]),
                            rollout_env_id=i,
                            log_prob_source=str(self.obs_list[i].get("_logprob_source", "unknown")),
                            chunk_seq_words=list(chunk_words),
                            reward_info={},
                        )

                    active_chunk = active_chunks[i]
                    if active_chunk is None:
                        raise RuntimeError(
                            f"[PPO] Missing active chunk for env {i} at global_step={self._global_step}."
                        )

                    active_chunk.action_ids.append(int(action_id))
                    active_chunk.log_prob += float(log_prob)
                    active_chunk.reward += float(reward)
                    ep_rewards[i] += reward
                    update_total_reward += float(reward)
                    for k, v in info.items():
                        if k.startswith("r_"):
                            active_chunk.reward_info[k] = (
                                float(active_chunk.reward_info.get(k, 0.0)) + float(v)
                            )
                            ep_breakdowns[i][k] += float(v)

                    action_name = {0: "stop", 1: "forward", 2: "left", 3: "right"}.get(action_id, "?")
                    breakdown_str = "  ".join(
                        f"{k}={v:+.4f}" for k, v in sorted(info.items())
                        if k.startswith("r_") and not (k == "r_success" and v == 0.0)
                    )
                    diag_str = (
                        f"value_max={float(info.get('value_max', 0.0)):.4f}  "
                        f"frontier_mode={info.get('frontier_mode', 'none')}  "
                        f"frontier_std={float(info.get('frontier_std_value', 0.0)):.4f}  "
                        f"max_to_mean={float(info.get('frontier_max_to_mean', 1.0)):.4f}  "
                        f"target_mode={info.get('target_detection_mode', 'id')}  "
                        f"target_det={int(bool(info.get('target_detected', False)))}  "
                        f"target_src={info.get('target_detected_source', 'none')}  "
                        f"target_px={int(info.get('target_visible_pixels', 0))}  "
                        f"target_phase={int(bool(info.get('target_phase_active', False)))}"
                    )
                    sampling_cfg = self.obs_list[i].get("_sampling_config", {})
                    sampling_str = (
                        f"do_sample={int(bool(sampling_cfg.get('do_sample', False)))}  "
                        f"temperature={float(sampling_cfg.get('temperature', 1.0)):.3f}  "
                        f"top_k={sampling_cfg.get('top_k', 'None')}  "
                        f"top_p={sampling_cfg.get('top_p', 'None')}  "
                        f"repetition_penalty={sampling_cfg.get('repetition_penalty', 'None')}"
                    )
                    logprob_str = f"logprob={float(log_prob):+.4f}"
                    print(
                        f"  [step {self._global_step:6d}|e{i}] ep={self._episode_count:4d}  "
                        f"act={action_name:<7s}  r={reward:+.4f}  |  {diag_str}  |  {sampling_str}  |  {logprob_str}  |  {breakdown_str}"
                    )

                    chunk_complete = (
                        len(active_chunk.action_ids)
                        >= self._count_action_words(active_chunk.chunk_seq_words)
                    )

                    if done:
                        self._mark_episode_used(i)
                        rollout_transitions.append(
                            self._finalize_active_chunk(active_chunk, done=True)
                        )
                        active_chunks[i] = None
                        saved = self.envs[i].stop_recording()
                        if saved:
                            logger.info("[video] saved → %s", saved)

                        success = bool(info.get("success", False))
                        spl = float(info.get("spl", 0.0))
                        _col = info.get("collisions", {})
                        collision_count = int(_col.get("count", 0)) if isinstance(_col, dict) else 0
                        bdstr = "  ".join(
                            f"{k}={v:+.4f}" for k, v in sorted(ep_breakdowns[i].items())
                        )
                        print(
                            f"\n{'=' * 70}\n"
                            f"[Episode {self._episode_count:4d}|env{i}]  "
                            f"steps={info.get('step', '?'):>3}  "
                            f"total_reward={ep_rewards[i]:+.3f}  "
                            f"success={str(success):<5}  "
                            f"SPL={spl:.4f}  "
                            f"collisions={collision_count}\n"
                            f"  reward breakdown: {bdstr}\n"
                            f"{'=' * 70}\n"
                        )
                        ep_rewards_this_update.append(ep_rewards[i])
                        ep_successes_this_update.append(float(success))
                        ep_spls_this_update.append(spl)
                        ep_rewards[i] = 0.0
                        ep_breakdowns[i] = defaultdict(float)
                        self._episode_count += 1
                        completed_episode_ids[i].add(self._env_episode_ids[i])
                        self._env_episode_ids[i] += 1
                        self.obs_list[i] = self._reset_rollout_env_at(i)
                        self.obs_refs[i] = self.obs_pool.add_obs(
                            env_id=i,
                            episode_id=self._env_episode_ids[i],
                            obs=self.obs_list[i],
                        )
                        self.policy.reset_pending(env_id=i)
                        self._maybe_start_recording(env_idx=i)
                    else:
                        self.obs_list[i] = next_obs
                        self.obs_refs[i] = self.obs_pool.add_obs(
                            env_id=i,
                            episode_id=self._env_episode_ids[i],
                            obs=next_obs,
                        )
                        if chunk_complete:
                            rollout_transitions.append(
                                self._finalize_active_chunk(active_chunk, done=False)
                            )
                            active_chunks[i] = None

                steps_collected += self.num_envs
                self._global_step += self.num_envs

            for i, active_chunk in enumerate(active_chunks):
                if active_chunk is None:
                    continue
                rollout_transitions.append(
                    self._finalize_active_chunk(active_chunk, done=False)
                )
                self.policy.clear_pending_chunk(env_id=i)
                active_chunks[i] = None

            bootstrap_values_arr = self._predict_values_for_obs_batch(self.obs_refs)
            bootstrap_values_by_env = {
                env_id: float(value)
                for env_id, value in enumerate(bootstrap_values_arr)
            }
            self.obs_pool.finalize_transition_histories(rollout_transitions)
            self.buffer.transitions = rollout_transitions
            self._log_obs_pool_stats(stage="post_rollout", update_idx=update_idx + 1)
            returns, advantages = self._compute_chunk_returns_and_advantages(
                self.buffer.transitions,
                bootstrap_values_by_env,
            )
            value_preds = np.asarray(
                [float(t.value_pred) for t in self.buffer.transitions],
                dtype=np.float32,
            )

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

            # Use the rollout-time behavior log-probs directly as PPO old_logprobs.
            # These were recovered from generate().scores under the actual
            # logits_processor / temperature sampling path used to execute actions.
            old_logprobs = np.asarray(
                [float(t.log_prob) for t in self.buffer.transitions],
                dtype=np.float32,
            )

            # ---- PPO update phase ---------------------------------------
            self.policy.train()
            policy_losses, value_values, entropies = [], [], []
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
                if self.deepspeed_enabled:
                    self.deepspeed_engine.zero_grad()
                else:
                    self.optimizer.zero_grad()
                accum_count = 0

                for mb_start in range(0, len(indices), self.mini_batch_size):
                    mb_idx = indices[mb_start: mb_start + self.mini_batch_size]
                    mb_transitions = [self.buffer.transitions[i] for i in mb_idx]
                    obs_batch = self.obs_pool.get_obs_batch(
                        [t.obs_ref for t in mb_transitions],
                        use_behavior_history=True,
                    )

                    missing_hist = [
                        i for i, obs in enumerate(obs_batch)
                        if not isinstance(obs, dict)
                        or "_rgb_history" not in obs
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
                        i for i, (t, obs) in enumerate(zip(mb_transitions, obs_batch))
                        if t.executed_action_count > 0 and len(obs.get("_rgb_history", [])) == 0
                    ]
                    if empty_hist:
                        raise RuntimeError(
                            "[PPO] Empty _rgb_history for chunk transitions "
                            f"at update={update_idx + 1}, mb_start={mb_start}, "
                            f"mb_indices={empty_hist}. "
                            "Chunked actions must reuse the rollout observation snapshot."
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

                    fwd = self.policy.forward_chunks_with_grad(
                        obs_batch,
                        chunk_seq_words_batch=[t.chunk_seq_words for t in mb_transitions],
                        executed_action_counts=[t.executed_action_count for t in mb_transitions],
                        return_value=True,
                        verbose=False,
                    )
                    new_lp = fwd["logprobs"]       # (B,)
                    ent = fwd["entropy"]            # (B,)
                    vals = fwd.get("values")        # (B,) or None

                    def _raise_nonfinite(name: str, tensor: torch.Tensor) -> None:
                        nan_cnt = int(torch.isnan(tensor).sum().item())
                        inf_cnt = int(torch.isinf(tensor).sum().item())
                        chunk_sizes = [int(t.executed_action_count) for t in mb_transitions]
                        hist_lens = [
                            len(obs.get("_rgb_history", []))
                            if isinstance(obs, dict) and obs.get("_rgb_history") is not None
                            else 0
                            for obs in obs_batch
                        ]
                        raise RuntimeError(
                            f"[PPO] Non-finite {name} at update={update_idx + 1}, "
                            f"mb_start={mb_start}: nan={nan_cnt}, inf={inf_cnt}, "
                            f"shape={tuple(tensor.shape)} | chunk_size={chunk_sizes}, "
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
                        delta_vals = log_ratio.detach().float().cpu()
                        sample_vals = ", ".join(
                            f"{float(v):+.4f}" for v in delta_vals[: min(4, delta_vals.numel())]
                        )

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

                    if self.deepspeed_enabled:
                        self.deepspeed_engine.backward(loss)
                    else:
                        loss.backward()

                    policy_losses.append(policy_loss.item())
                    value_values.append(vals.mean().item() if vals is not None else 0.0)
                    entropies.append(ent.mean().item())

                    accum_count += 1
                    if self.deepspeed_enabled:
                        is_boundary = self.deepspeed_engine.is_gradient_accumulation_boundary()
                        self.deepspeed_engine.step()
                        if is_boundary:
                            self._opt_step_count += 1
                            self.scheduler.step()
                        accum_count = 0
                        continue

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
            self.obs_pool.clear_episodes(completed_episode_ids)
            self._log_obs_pool_stats(stage="post_clear", update_idx=update_idx + 1)

            eval_rewards: List[float] = []
            eval_successes: List[float] = []
            eval_spls: List[float] = []
            eval_steps: List[int] = []
            for _ in range(self.eval_episodes_per_update):
                eval_metrics = self._run_eval_episode(update_idx + 1)
                eval_rewards.append(float(eval_metrics["reward"]))
                eval_successes.append(float(eval_metrics["success"]))
                eval_spls.append(float(eval_metrics["spl"]))
                eval_steps.append(int(eval_metrics["steps"]))

            if eval_rewards:
                self._eval_episode_rewards.extend(eval_rewards)
                self._eval_episode_successes.extend(eval_successes)
                self._eval_episode_spls.extend(eval_spls)

            eval_reward_mean = float(np.mean(eval_rewards)) if eval_rewards else 0.0
            eval_success_mean = float(np.mean(eval_successes)) if eval_successes else 0.0
            eval_spl_mean = float(np.mean(eval_spls)) if eval_spls else 0.0
            eval_steps_mean = float(np.mean(eval_steps)) if eval_steps else 0.0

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
            mean_v = float(np.mean(value_values)) if value_values else 0.0
            mean_ent   = float(np.mean(entropies)) if entropies else 0.0
            mean_kl    = float(np.mean(approx_kls)) if approx_kls else float("nan")
            mean_clipf = float(np.mean(clip_fracs)) if clip_fracs else float("nan")
            lr_groups = (
                self.scheduler.get_last_lr()
                if self.scheduler
                else [pg["lr"] for pg in self.optimizer.param_groups]
            )
            cur_lr_backbone = float(lr_groups[0]) if lr_groups else 0.0
            cur_lr_value_head = (
                float(lr_groups[1]) if len(lr_groups) > 1 else cur_lr_backbone
            )
            if cur_lr_backbone > 0.0:
                lr_ratio = cur_lr_value_head / cur_lr_backbone
            elif cur_lr_value_head == 0.0:
                lr_ratio = self.value_head_lr_mult
            else:
                lr_ratio = float("nan")

            print(
                f"[PPO][LR][update {update_idx + 1:4d}/{self.total_updates}] "
                f"backbone={cur_lr_backbone:.2e} "
                f"value_head={cur_lr_value_head:.2e} "
                f"ratio={lr_ratio:.2f}",
                flush=True,
            )

            # Persist this update's summary so logs are optional for analysis.
            self._update_metrics.append({
                "update": int(update_idx + 1),
                "total_updates": int(self.total_updates),
                "time_sec": float(elapsed),
                "global_step": int(self._global_step),
                "episodes": int(self._episode_count),
                "update_total_reward": float(update_total_reward),
                "recent_episodes": int(len(recent_r)),
                "recent_successes": int(sum(recent_sr)) if recent_sr else 0,
                "mean_reward": float(np.mean(recent_r)) if recent_r else 0.0,
                "success_rate": float(np.mean(recent_sr)) if recent_sr else 0.0,
                "mean_SPL": float(np.mean(recent_spl)) if recent_spl else 0.0,
                "eval_reward": eval_reward_mean,
                "eval_success_rate": eval_success_mean,
                "eval_SPL": eval_spl_mean,
                "eval_steps": eval_steps_mean,
                "policy_loss": mean_ploss,
                "V": mean_v,
                "entropy": mean_ent,
                "approx_kl": mean_kl,
                "clip_frac": mean_clipf,
                "explained_variance": float(explained_variance),
                "lr": cur_lr_backbone,
                "lr_backbone": cur_lr_backbone,
                "lr_value_head": cur_lr_value_head,
                "lr_ratio": float(lr_ratio),
            })

            if (update_idx + 1) % self.log_interval == 0:
                log_msg = (
                    f"\n{'#'*70}\n"
                    f"[PPO update {update_idx+1:4d}/{self.total_updates}]  "
                    f"time={elapsed:.1f}s  "
                    f"global_step={self._global_step}  "
                    f"episodes={self._episode_count}\n"
                    f"  Episode stats (last {len(recent_r)}):\n"
                    f"    SR  = {np.mean(recent_sr) if recent_sr else 0.0:.4f}  "
                    f"({int(sum(recent_sr))}/{len(recent_sr)} episodes)\n"
                    f"    SPL = {np.mean(recent_spl) if recent_spl else 0.0:.4f}\n"
                    f"  Eval (after update):\n"
                    f"    eval_reward  = {eval_reward_mean:+.4f}\n"
                    f"    eval_success = {eval_success_mean:.4f}\n"
                    f"    eval_SPL     = {eval_spl_mean:.4f}\n"
                    f"    eval_steps   = {eval_steps_mean:.1f}\n"
                    f"  Loss (this update):\n"
                    f"    total_reward = {update_total_reward:+.6f}\n"
                    f"    policy_loss  = {mean_ploss:.6f}\n"
                    f"    V            = {mean_v:.6f}\n"
                    f"    entropy      = {mean_ent:.6f}\n"
                    f"    approx_kl    = {mean_kl:.6f}\n"
                    f"    clip_frac    = {mean_clipf:.6f}\n"
                    f"    explained_variance = {explained_variance:.6f}\n"
                    f"    lr(backbone) = {cur_lr_backbone:.2e}\n"
                    f"    lr(value_hd) = {cur_lr_value_head:.2e}\n"
                    f"{'#'*70}\n"
                )
                print(log_msg)

            if (update_idx + 1) % self.save_interval == 0:
                logger.info(f"[PPO] Saving checkpoint at update {update_idx + 1} (save_interval={self.save_interval})")
                ckpt_dir = os.path.join(self.save_dir, f"update_{update_idx + 1:05d}")
                logger.info(f"[PPO] Creating checkpoint dir: {ckpt_dir}")
                self.policy.save_policy(ckpt_dir)
                # Save trainer state (progress + optimizer + scheduler) so
                # training can be resumed later with --resume.
                self._start_update_idx = update_idx + 1
                self._save_trainer_state(ckpt_dir)
                self._save_used_episode_keys()
                logger.info("[PPO] Checkpoint saved → %s", ckpt_dir)
                self._prune_checkpoints()

        # Final save
        final_dir = os.path.join(self.save_dir, "final")
        self.policy.save_policy(final_dir)
        self._start_update_idx = self.total_updates
        self._save_trainer_state(final_dir)
        self._save_used_episode_keys()

        if self._hf_export_on_train_end:
            export_dir = self._hf_export_dir or os.path.join(self.save_dir, "final_hf_pretrained")
            logger.info("[PPO] Exporting HF-compatible model to %s", export_dir)
            self.policy.export_hf_pretrained(export_dir)

        logger.info("[PPO] Training complete.")

    def _run_eval_episode(self, update_num: int) -> Dict[str, float]:
        """Run one complete evaluation episode using the current policy."""
        self.policy.reset_pending(env_id=self._eval_env_id)
        try:
            self.eval_env.set_global_step(self._global_step)
        except Exception:
            pass

        obs = self.eval_env.reset()
        done = False
        total_reward = 0.0
        steps = 0
        info: Dict[str, Any] = {}

        while not done:
            action_id, _, _, _ = self.policy.act(obs, env_id=self._eval_env_id)
            obs, reward, done, info = self.eval_env.step(action_id)
            total_reward += float(reward)
            steps += 1
            try:
                self.eval_env.set_global_step(self._global_step)
            except Exception:
                pass

        self.policy.reset_pending(env_id=self._eval_env_id)
        metrics = {
            "reward": float(total_reward),
            "success": float(bool(info.get("success", False))),
            "spl": float(info.get("spl", 0.0)),
            "steps": float(steps),
        }
        logger.info(
            "[Eval][update %d] reward=%+.4f success=%.0f spl=%.4f steps=%d",
            update_num,
            metrics["reward"],
            metrics["success"],
            metrics["spl"],
            int(metrics["steps"]),
        )
        return metrics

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
        bootstrap_obs_ref: ObsRef,
    ) -> np.ndarray:
        """Compute V(s) for all transitions + bootstrap value; shape (T+1,)."""
        values = np.zeros(len(transitions) + 1, dtype=np.float32)
        for i, transition in enumerate(transitions):
            values[i] = float(transition.value_pred)
        bootstrap_values = self._predict_values_for_obs_batch([bootstrap_obs_ref])
        if bootstrap_values.size > 0:
            values[-1] = float(bootstrap_values[0])
        return values
