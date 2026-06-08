from __future__ import annotations

import importlib.util
import json
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


class ScalarValueHead(nn.Module):
    """Simple scalar head reused for reward and cost critics."""

    def __init__(self, hidden_size: int) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(hidden_size, hidden_size),
            nn.GELU(),
            nn.Linear(hidden_size, 1),
        )

    def forward(self, state_embed: torch.Tensor) -> torch.Tensor:
        return self.net(state_embed).squeeze(-1)


@dataclass
class PPOConstrainedConfig:
    gamma: float = 0.99
    gae_lambda: float = 0.95
    clip_eps: float = 0.1
    entropy_coef: float = 1.0e-2
    value_coef: float = 0.5
    cost_value_coef: float = 0.5
    max_grad_norm: float = 1.0
    lr: float = 1.0e-6
    value_lr: float = 1.0e-4
    lambda_lr: float = 0.01
    d_step: float = 50.0
    d_esdf: float = 0.05
    use_deepspeed: bool = False
    deepspeed_config: Optional[str] = None
    micro_batch_size_per_gpu: int = 1
    gradient_accumulation_steps: int = 1


@dataclass
class PPOLagrangianBatch:
    obs_batch: List[Dict[str, Any]]
    action_ids: torch.Tensor
    old_logprobs: torch.Tensor
    rewards: torch.Tensor
    costs_step: torch.Tensor
    costs_esdf: torch.Tensor
    dones: torch.Tensor
    returns_reward: torch.Tensor
    returns_cost_step: torch.Tensor
    returns_cost_esdf: torch.Tensor
    advantages_reward: torch.Tensor
    advantages_cost_step: torch.Tensor
    advantages_cost_esdf: torch.Tensor
    chunk_seq_words_batch: Optional[List[Optional[List[str]]]] = None
    chunk_idx_batch: Optional[List[int]] = None
    episode_ids: Optional[List[int]] = None


class PPOConstrainedTrainModule(nn.Module):
    def __init__(
        self,
        policy: nn.Module,
        reward_value_head: nn.Module,
        cost_step_value_head: nn.Module,
        cost_esdf_value_head: nn.Module,
    ) -> None:
        super().__init__()
        self.policy = policy
        self.reward_value_head = reward_value_head
        self.cost_step_value_head = cost_step_value_head
        self.cost_esdf_value_head = cost_esdf_value_head


def _load_deepspeed_config(config_path: str, *, micro_batch_size: int, grad_accum_steps: int, grad_clip: float) -> Dict[str, Any]:
    with open(config_path, "r", encoding="utf-8") as f:
        ds_config = json.load(f)
    ds_config["train_micro_batch_size_per_gpu"] = int(micro_batch_size)
    ds_config["gradient_accumulation_steps"] = int(grad_accum_steps)
    ds_config["train_batch_size"] = int(micro_batch_size * grad_accum_steps)
    ds_config["gradient_clipping"] = float(grad_clip)
    return ds_config


def compute_gae(
    signal: torch.Tensor,
    values: torch.Tensor,
    dones: torch.Tensor,
    gamma: float,
    gae_lambda: float,
    bootstrap_value: float = 0.0,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Generic GAE for reward or any cost channel."""
    T = int(signal.shape[0])
    advantages = torch.zeros_like(signal)
    gae = torch.zeros((), dtype=signal.dtype, device=signal.device)
    next_value = torch.as_tensor(bootstrap_value, dtype=signal.dtype, device=signal.device)
    for t in reversed(range(T)):
        mask = 1.0 - dones[t]
        delta = signal[t] + gamma * next_value * mask - values[t]
        gae = delta + gamma * gae_lambda * mask * gae
        advantages[t] = gae
        next_value = values[t]
    returns = advantages + values
    return returns, advantages


class PPOLagrangianUpdater:
    """Stage 2 Online PPO-Lagrangian core updater.

    Total advantage:
        A_total = A_R - lambda_step * A_C_step - lambda_esdf * A_C_esdf

    Each constraint keeps its own critic and its own Lagrange multiplier.
    """

    def __init__(self, policy: nn.Module, config: Optional[PPOConstrainedConfig] = None) -> None:
        self.policy = policy
        self.config = config or PPOConstrainedConfig()
        hidden_size = int(getattr(policy, "hidden_size"))

        self.reward_value_head = ScalarValueHead(hidden_size).to(policy.device_str, dtype=torch.float32)
        self.cost_step_value_head = ScalarValueHead(hidden_size).to(policy.device_str, dtype=torch.float32)
        self.cost_esdf_value_head = ScalarValueHead(hidden_size).to(policy.device_str, dtype=torch.float32)
        self.train_module = PPOConstrainedTrainModule(
            policy,
            self.reward_value_head,
            self.cost_step_value_head,
            self.cost_esdf_value_head,
        )

        actor_params = [p for p in self.policy.parameters() if p.requires_grad]
        param_groups = [
            {"params": actor_params, "lr": self.config.lr},
            {"params": self.reward_value_head.parameters(), "lr": self.config.value_lr},
            {"params": self.cost_step_value_head.parameters(), "lr": self.config.value_lr},
            {"params": self.cost_esdf_value_head.parameters(), "lr": self.config.value_lr},
        ]
        self.deepspeed_enabled = False
        self.deepspeed_engine = None
        if (
            self.config.use_deepspeed
            and self.config.deepspeed_config
            and importlib.util.find_spec("deepspeed") is not None
        ):
            import deepspeed  # type: ignore

            ds_config = _load_deepspeed_config(
                self.config.deepspeed_config,
                micro_batch_size=self.config.micro_batch_size_per_gpu,
                grad_accum_steps=self.config.gradient_accumulation_steps,
                grad_clip=self.config.max_grad_norm,
            )
            engine, optimizer, _, _ = deepspeed.initialize(
                model=self.train_module,
                model_parameters=param_groups,
                config=ds_config,
            )
            self.deepspeed_enabled = True
            self.deepspeed_engine = engine
            self.train_module = engine.module
            self.policy = self.train_module.policy
            self.reward_value_head = self.train_module.reward_value_head
            self.cost_step_value_head = self.train_module.cost_step_value_head
            self.cost_esdf_value_head = self.train_module.cost_esdf_value_head
            self.optimizer = optimizer
        else:
            self.optimizer = torch.optim.AdamW(param_groups)

        self.lambda_step = torch.nn.Parameter(torch.zeros((), device=policy.device_str), requires_grad=False)
        self.lambda_esdf = torch.nn.Parameter(torch.zeros((), device=policy.device_str), requires_grad=False)

    def evaluate_batch(self, batch: PPOLagrangianBatch) -> Dict[str, torch.Tensor]:
        device = self.policy.device_str
        action_ids = batch.action_ids.to(device=device, dtype=torch.long)
        actor_out = self.policy.forward_with_grad(
            batch.obs_batch,
            action_ids,
            chunk_seq_words_batch=batch.chunk_seq_words_batch,
            chunk_idx_batch=batch.chunk_idx_batch,
            return_value=False,
        )
        state_embed = self.policy.encode_observations_with_grad(batch.obs_batch).float()
        return {
            "logprobs": actor_out["logprobs"],
            "entropy": actor_out["entropy"],
            "value_reward": self.reward_value_head(state_embed),
            "value_cost_step": self.cost_step_value_head(state_embed),
            "value_cost_esdf": self.cost_esdf_value_head(state_embed),
        }

    def compute_rollout_advantages(
        self,
        rewards: torch.Tensor,
        costs_step: torch.Tensor,
        costs_esdf: torch.Tensor,
        dones: torch.Tensor,
        value_reward: torch.Tensor,
        value_cost_step: torch.Tensor,
        value_cost_esdf: torch.Tensor,
        bootstrap_reward: float = 0.0,
        bootstrap_cost_step: float = 0.0,
        bootstrap_cost_esdf: float = 0.0,
    ) -> Dict[str, torch.Tensor]:
        """Compute reward/cost returns and advantages with separate GAE tracks."""
        returns_reward, advantages_reward = compute_gae(
            rewards,
            value_reward,
            dones,
            gamma=self.config.gamma,
            gae_lambda=self.config.gae_lambda,
            bootstrap_value=bootstrap_reward,
        )
        returns_cost_step, advantages_cost_step = compute_gae(
            costs_step,
            value_cost_step,
            dones,
            gamma=self.config.gamma,
            gae_lambda=self.config.gae_lambda,
            bootstrap_value=bootstrap_cost_step,
        )
        returns_cost_esdf, advantages_cost_esdf = compute_gae(
            costs_esdf,
            value_cost_esdf,
            dones,
            gamma=self.config.gamma,
            gae_lambda=self.config.gae_lambda,
            bootstrap_value=bootstrap_cost_esdf,
        )
        return {
            "returns_reward": returns_reward,
            "advantages_reward": advantages_reward,
            "returns_cost_step": returns_cost_step,
            "advantages_cost_step": advantages_cost_step,
            "returns_cost_esdf": returns_cost_esdf,
            "advantages_cost_esdf": advantages_cost_esdf,
        }

    def update(self, batch: PPOLagrangianBatch) -> Dict[str, float]:
        device = self.policy.device_str
        eval_out = self.evaluate_batch(batch)

        old_logprobs = batch.old_logprobs.to(device=device, dtype=torch.float32)
        adv_r = batch.advantages_reward.to(device=device, dtype=torch.float32)
        adv_c_step = batch.advantages_cost_step.to(device=device, dtype=torch.float32)
        adv_c_esdf = batch.advantages_cost_esdf.to(device=device, dtype=torch.float32)
        ret_r = batch.returns_reward.to(device=device, dtype=torch.float32)
        ret_c_step = batch.returns_cost_step.to(device=device, dtype=torch.float32)
        ret_c_esdf = batch.returns_cost_esdf.to(device=device, dtype=torch.float32)

        total_adv = adv_r - self.lambda_step.detach() * adv_c_step - self.lambda_esdf.detach() * adv_c_esdf
        total_adv = (total_adv - total_adv.mean()) / total_adv.std().clamp_min(1e-6)

        ratio = torch.exp(eval_out["logprobs"] - old_logprobs)
        unclipped = ratio * total_adv
        clipped = torch.clamp(ratio, 1.0 - self.config.clip_eps, 1.0 + self.config.clip_eps) * total_adv
        actor_loss = -torch.min(unclipped, clipped).mean()

        value_reward_loss = F.mse_loss(eval_out["value_reward"], ret_r)
        value_cost_step_loss = F.mse_loss(eval_out["value_cost_step"], ret_c_step)
        value_cost_esdf_loss = F.mse_loss(eval_out["value_cost_esdf"], ret_c_esdf)
        entropy_bonus = eval_out["entropy"].mean()

        total_loss = (
            actor_loss
            + self.config.value_coef * value_reward_loss
            + self.config.cost_value_coef * (value_cost_step_loss + value_cost_esdf_loss)
            - self.config.entropy_coef * entropy_bonus
        )

        if self.deepspeed_enabled:
            self.deepspeed_engine.zero_grad()
            self.deepspeed_engine.backward(total_loss)
            self.deepspeed_engine.step()
        else:
            self.optimizer.zero_grad(set_to_none=True)
            total_loss.backward()
            torch.nn.utils.clip_grad_norm_(self.policy.parameters(), self.config.max_grad_norm)
            self.optimizer.step()

        J_step, J_esdf = self._summarize_constraint_statistics(batch)
        self._update_lagrange_multipliers(J_step=J_step, J_esdf=J_esdf)

        return {
            "loss_total": float(total_loss.item()),
            "loss_actor": float(actor_loss.item()),
            "loss_value_reward": float(value_reward_loss.item()),
            "loss_value_cost_step": float(value_cost_step_loss.item()),
            "loss_value_cost_esdf": float(value_cost_esdf_loss.item()),
            "entropy": float(entropy_bonus.item()),
            "lambda_step": float(self.lambda_step.item()),
            "lambda_esdf": float(self.lambda_esdf.item()),
            "J_step": float(J_step),
            "J_esdf": float(J_esdf),
        }

    def _summarize_constraint_statistics(self, batch: PPOLagrangianBatch) -> Tuple[float, float]:
        costs_step = batch.costs_step.detach().float().cpu()
        costs_esdf = batch.costs_esdf.detach().float().cpu()

        J_esdf = float(costs_esdf.mean().item()) if costs_esdf.numel() > 0 else 0.0
        if batch.episode_ids is None or len(batch.episode_ids) == 0:
            return float(costs_step.mean().item()), J_esdf

        done_mask = batch.dones.detach().bool().cpu()
        episode_totals: Dict[int, float] = {}
        completed_totals: List[float] = []
        for idx, episode_id in enumerate(batch.episode_ids):
            episode_totals.setdefault(int(episode_id), 0.0)
            episode_totals[int(episode_id)] += float(costs_step[idx].item())
            if bool(done_mask[idx].item()):
                completed_totals.append(episode_totals[int(episode_id)])
                episode_totals[int(episode_id)] = 0.0

        J_step = float(sum(completed_totals) / len(completed_totals)) if completed_totals else float(costs_step.mean().item())
        return J_step, J_esdf

    def _update_lagrange_multipliers(self, J_step: float, J_esdf: float) -> None:
        with torch.no_grad():
            self.lambda_step.add_(self.config.lambda_lr * (J_step - self.config.d_step))
            self.lambda_esdf.add_(self.config.lambda_lr * (J_esdf - self.config.d_esdf))
            self.lambda_step.clamp_(min=0.0)
            self.lambda_esdf.clamp_(min=0.0)
