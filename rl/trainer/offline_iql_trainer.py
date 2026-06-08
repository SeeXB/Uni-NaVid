from __future__ import annotations

import json
import os
from dataclasses import dataclass
from typing import Any, Dict, List, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F


class StateValueHead(nn.Module):
    """V(s) head for IQL expectile regression."""

    def __init__(self, hidden_size: int) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(hidden_size, hidden_size),
            nn.GELU(),
            nn.Linear(hidden_size, 1),
        )

    def forward(self, state_embed: torch.Tensor) -> torch.Tensor:
        state_embed = state_embed.to(dtype=self.net[0].weight.dtype)
        return self.net(state_embed).squeeze(-1)


class DiscreteQHead(nn.Module):
    """Q(s, a) head over the 4 discrete navigation actions."""

    def __init__(self, hidden_size: int, num_actions: int = 4) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(hidden_size, hidden_size),
            nn.GELU(),
            nn.Linear(hidden_size, num_actions),
        )

    def forward(self, state_embed: torch.Tensor) -> torch.Tensor:
        state_embed = state_embed.to(dtype=self.net[0].weight.dtype)
        return self.net(state_embed)

    def gather(self, state_embed: torch.Tensor, action_ids: torch.Tensor) -> torch.Tensor:
        q_all = self.forward(state_embed)
        return q_all.gather(-1, action_ids.long().unsqueeze(-1)).squeeze(-1)


@dataclass
class OfflineIQLConfig:
    gamma: float = 0.99
    expectile: float = 0.7
    beta: float = 3.0
    max_adv_weight: float = 100.0
    critic_lr: float = 1.0e-4
    actor_lr: float = 1.0e-6
    target_tau: float = 0.005
    num_actions: int = 256
    use_deepspeed: bool = False
    deepspeed_config: Optional[str] = None
    micro_batch_size_per_gpu: int = 1
    gradient_accumulation_steps: int = 1


@dataclass
class OfflineBatch:
    obs_batch: List[Dict[str, Any]]
    next_obs_batch: List[Dict[str, Any]]
    action_ids: torch.Tensor
    rewards: torch.Tensor
    dones: torch.Tensor
    discount_powers: Optional[torch.Tensor] = None
    chunk_seq_words_batch: Optional[List[Optional[List[str]]]] = None
    executed_action_counts: Optional[List[int]] = None


class OfflineTrainModule(nn.Module):
    def __init__(self, policy: nn.Module, v_head: nn.Module, q_head: nn.Module) -> None:
        super().__init__()
        self.policy = policy
        self.v_head = v_head
        self.q_head = q_head


def expectile_loss(diff: torch.Tensor, expectile: float) -> torch.Tensor:
    """IQL expectile loss for V(s) fitting.

    diff = Q(s, a) - V(s)
    """
    weight = torch.where(diff > 0, expectile, 1.0 - expectile)
    return (weight * diff.pow(2)).mean()


def soft_update_module(target: nn.Module, source: nn.Module, tau: float) -> None:
    with torch.no_grad():
        for target_p, source_p in zip(target.parameters(), source.parameters()):
            target_p.data.lerp_(source_p.data, tau)


class OfflineIQLAWRTrainer:
    """Stage 1 Offline RL core loop: IQL critic preheating + AWR actor update.

    Design:
    - Actor: use the existing Uni-NaVid policy with LoRA trainable and backbone frozen.
    - Critic: attach V-head and Q-head on top of the policy's shared state embedding.
    - Losses:
      1. V_Loss: expectile regression on Q - V
      2. Q_Loss: Bellman target r + gamma * V(s')
      3. Actor_Loss: AWR / IQL policy extraction using exp(A / beta)
    """

    def __init__(self, policy: nn.Module, config: Optional[OfflineIQLConfig] = None) -> None:
        self.policy = policy
        self.config = config or OfflineIQLConfig()
        hidden_size = int(getattr(policy, "hidden_size"))
        head_dtype = getattr(policy, "dtype", torch.bfloat16)
        if head_dtype not in (torch.float16, torch.bfloat16):
            head_dtype = torch.bfloat16

        self.v_head = StateValueHead(hidden_size).to(policy.device_str, dtype=head_dtype)
        self.target_v_head = StateValueHead(hidden_size).to(policy.device_str, dtype=head_dtype)
        self.target_v_head.load_state_dict(self.v_head.state_dict())
        self.q_head = DiscreteQHead(hidden_size, self.config.num_actions).to(
            policy.device_str, dtype=head_dtype
        )
        self.train_module = OfflineTrainModule(self.policy, self.v_head, self.q_head)

        actor_params = [
            p
            for name, p in self.policy.named_parameters()
            if p.requires_grad and not name.startswith("value_head.")
        ]
        critic_params = list(self.v_head.parameters()) + list(self.q_head.parameters())
        self.deepspeed_enabled = False
        self.deepspeed_engine = None
        self.actor_optimizer = None
        self.critic_optimizer = None

        if self.config.use_deepspeed:
            try:
                import deepspeed  # type: ignore
            except ImportError:
                deepspeed = None
            if deepspeed is not None:
                ds_config = self._load_deepspeed_config()
                joint_param_groups = [
                    {"params": actor_params, "lr": self.config.actor_lr},
                    {"params": critic_params, "lr": self.config.critic_lr},
                ]
                joint_optimizer = torch.optim.AdamW(joint_param_groups)
                engine, optimizer, _, _ = deepspeed.initialize(
                    model=self.train_module,
                    model_parameters=joint_param_groups,
                    optimizer=joint_optimizer,
                    config=ds_config,
                )
                self.deepspeed_enabled = True
                self.deepspeed_engine = engine
                self.train_module = engine.module
                self.policy = self.train_module.policy
                self.v_head = self.train_module.v_head
                self.q_head = self.train_module.q_head
                self.actor_optimizer = optimizer
                self.critic_optimizer = optimizer
                print(
                    "is_boundary:",
                    self.deepspeed_engine.is_gradient_accumulation_boundary()
                )

        if not self.deepspeed_enabled:
            self.actor_optimizer = torch.optim.AdamW(actor_params, lr=self.config.actor_lr)
            self.critic_optimizer = torch.optim.AdamW(
                critic_params,
                lr=self.config.critic_lr,
            )

    def _load_deepspeed_config(self) -> Dict[str, Any]:
        config_path = self.config.deepspeed_config
        if not config_path:
            raise RuntimeError("[OfflineIQLAWRTrainer] DeepSpeed enabled but no config path provided.")
        with open(config_path, "r", encoding="utf-8") as f:
            ds_config = json.load(f)
        ds_config["train_micro_batch_size_per_gpu"] = int(self.config.micro_batch_size_per_gpu)
        ds_config["gradient_accumulation_steps"] = int(self.config.gradient_accumulation_steps)
        ds_config["train_batch_size"] = int(
            self.config.micro_batch_size_per_gpu * self.config.gradient_accumulation_steps
        )
        return ds_config

    def zero_grad(self) -> None:
        if self.deepspeed_enabled:
            self.deepspeed_engine.zero_grad()
        else:
            self.critic_optimizer.zero_grad(set_to_none=True)
            self.actor_optimizer.zero_grad(set_to_none=True)

    def backward_and_step(
        self,
        *,
        critic_loss: torch.Tensor,
        actor_loss: torch.Tensor,
        grad_accum_steps: int,
        micro_idx: int,
    ) -> None:
        if self.deepspeed_enabled:
            total_loss = critic_loss + actor_loss
            self.deepspeed_engine.backward(total_loss)
            self.deepspeed_engine.step()
            return

        critic_scaled = critic_loss / float(grad_accum_steps)
        actor_scaled = actor_loss / float(grad_accum_steps)
        critic_scaled.backward()
        actor_scaled.backward()
        if micro_idx == grad_accum_steps:
            self.critic_optimizer.step()
            self.actor_optimizer.step()
            self.actor_optimizer.zero_grad(set_to_none=True)
            self.critic_optimizer.zero_grad(set_to_none=True)

    def optimizer_state_dict(self) -> Dict[str, Any]:
        if self.deepspeed_enabled:
            return {"joint_optimizer": self.deepspeed_engine.optimizer.state_dict()}
        return {
            "actor_optimizer": self.actor_optimizer.state_dict(),
            "critic_optimizer": self.critic_optimizer.state_dict(),
        }

    def load_optimizer_state_dict(self, state: Dict[str, Any]) -> None:
        if self.deepspeed_enabled:
            if "joint_optimizer" in state:
                self.deepspeed_engine.optimizer.load_state_dict(state["joint_optimizer"])
            return
        if "actor_optimizer" in state:
            self.actor_optimizer.load_state_dict(state["actor_optimizer"])
        if "critic_optimizer" in state:
            self.critic_optimizer.load_state_dict(state["critic_optimizer"])

    def _encode_states(self, obs_batch: List[Dict[str, Any]]) -> torch.Tensor:
        return self.policy.encode_observations_with_grad(obs_batch)

    def compute_critic_losses(self, batch: OfflineBatch) -> Dict[str, torch.Tensor]:
        device = self.policy.device_str
        critic_dtype = self.v_head.net[0].weight.dtype
        action_ids = batch.action_ids.to(device=device, dtype=torch.long)
        rewards = batch.rewards.to(device=device, dtype=critic_dtype)
        dones = batch.dones.to(device=device, dtype=critic_dtype)
        discount_powers = batch.discount_powers.to(device=device, dtype=critic_dtype)

        # Critic heads are trained on top of frozen policy embeddings; do not
        # build a gradient graph through the full Uni-NaVid backbone here.
        with torch.no_grad():
            state_embed = self._encode_states(batch.obs_batch)
            next_state_embed = self._encode_states(batch.next_obs_batch)

        v_pred = self.v_head(state_embed)
        q_pred = self.q_head.gather(state_embed, action_ids)

        with torch.no_grad():
            target_v_next = self.target_v_head(next_state_embed)
            bellman_target = rewards + discount_powers * (1.0 - dones) * target_v_next

        # 1. Q-Loss: fit Bellman target.
        q_loss = F.mse_loss(q_pred, bellman_target)

        # 2. V-Loss: expectile regression to fit the upper envelope of dataset actions.
        with torch.no_grad():
            q_detached = q_pred.detach()
        v_loss = expectile_loss(q_detached - v_pred, self.config.expectile)

        return {
            "v_loss": v_loss,
            "q_loss": q_loss,
            "advantages": (q_detached - v_pred.detach()),
            "q_pred": q_pred.detach(),
            "v_pred": v_pred.detach(),
            "bellman_target": bellman_target.detach(),
        }

    def compute_actor_loss(self, batch: OfflineBatch) -> Dict[str, torch.Tensor]:
        device = self.policy.device_str
        action_ids = batch.action_ids.to(device=device, dtype=torch.long)

        # The AWR weights are treated as fixed targets for the actor update.
        with torch.no_grad():
            state_embed = self._encode_states(batch.obs_batch)
            v_pred = self.v_head(state_embed)
            q_pred = self.q_head.gather(state_embed, action_ids)
            advantages = q_pred - v_pred
            weights = torch.exp(advantages / self.config.beta).clamp(
                max=self.config.max_adv_weight
            )

        # 3. Actor-Loss: advantage-weighted behavior cloning.
        actor_out = self.policy.forward_chunks_with_grad(
            batch.obs_batch,
            chunk_seq_words_batch=batch.chunk_seq_words_batch,
            executed_action_counts=batch.executed_action_counts,
            return_value=False,
        )
        bc_nll = -actor_out["logprobs"]
        actor_loss = (weights * bc_nll).mean()

        return {
            "actor_loss": actor_loss,
            "advantages": advantages,
            "adv_weights": weights,
        }

    def compute_joint_losses(self, batch: OfflineBatch) -> Dict[str, torch.Tensor]:
        device = self.policy.device_str
        critic_dtype = self.v_head.net[0].weight.dtype
        action_ids = batch.action_ids.to(device=device, dtype=torch.long)
        rewards = batch.rewards.to(device=device, dtype=critic_dtype)
        dones = batch.dones.to(device=device, dtype=critic_dtype)
        discount_powers = batch.discount_powers.to(device=device, dtype=critic_dtype)

        # Shared frozen-state encoding for critic targets and AWR weights.
        with torch.no_grad():
            state_embed = self._encode_states(batch.obs_batch)
            next_state_embed = self._encode_states(batch.next_obs_batch)
            v_pred = self.v_head(state_embed)
            q_pred = self.q_head.gather(state_embed, action_ids)
            target_v_next = self.target_v_head(next_state_embed)
            bellman_target = rewards + discount_powers * (1.0 - dones) * target_v_next
            advantages = q_pred - v_pred
            adv_weights = torch.exp(advantages / self.config.beta).clamp(
                max=self.config.max_adv_weight
            )

        # Critic heads still learn from the frozen embeddings above.
        v_pred_train = self.v_head(state_embed)
        q_pred_train = self.q_head.gather(state_embed, action_ids)
        q_loss = F.mse_loss(q_pred_train, bellman_target)
        v_loss = expectile_loss(q_pred_train.detach() - v_pred_train, self.config.expectile)

        actor_out = self.policy.forward_chunks_with_grad(
            batch.obs_batch,
            chunk_seq_words_batch=batch.chunk_seq_words_batch,
            executed_action_counts=batch.executed_action_counts,
            return_value=False,
        )
        bc_nll = -actor_out["logprobs"]
        actor_loss = (adv_weights * bc_nll).mean()

        return {
            "v_loss": v_loss,
            "q_loss": q_loss,
            "actor_loss": actor_loss,
            "advantages": advantages,
            "adv_weights": adv_weights,
            "q_pred": q_pred_train.detach(),
            "v_pred": v_pred_train.detach(),
            "bellman_target": bellman_target.detach(),
        }

    def compute_losses(self, batch: OfflineBatch) -> Dict[str, torch.Tensor]:
        return self.compute_joint_losses(batch)

    def train_step(self, batch: OfflineBatch) -> Dict[str, float]:
        losses = self.compute_joint_losses(batch)

        self.critic_optimizer.zero_grad(set_to_none=True)
        self.actor_optimizer.zero_grad(set_to_none=True)
        (losses["v_loss"] + losses["q_loss"]).backward()
        losses["actor_loss"].backward()
        self.critic_optimizer.step()
        self.actor_optimizer.step()

        soft_update_module(self.target_v_head, self.v_head, self.config.target_tau)

        return {
            "loss_v": float(losses["v_loss"].item()),
            "loss_q": float(losses["q_loss"].item()),
            "loss_actor": float(losses["actor_loss"].item()),
            "adv_mean": float(losses["advantages"].mean().item()),
            "adv_weight_mean": float(losses["adv_weights"].mean().item()),
            "q_mean": float(losses["q_pred"].mean().item()),
            "v_mean": float(losses["v_pred"].mean().item()),
        }
