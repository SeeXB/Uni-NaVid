"""
Main entry-point for RL fine-tuning of Uni-NaVid on ObjectNav.

Usage
-----
conda activate navid_eval
cd /home/aozhou/shixiongbo/navid_ws/Uni-NaVid

python rl/train_rl.py \\
    --config rl/configs/rl_default.yaml \\
    --model-path /path/to/vlmn/checkpoint \\
    --model-base /path/to/base/llm         \\
    --save-dir rl_runs/exp1

# --habitat-config defaults to rl/configs/objectnav_hm3d.yaml

All hyper-parameters in rl_default.yaml can be overridden on the command
line using --set key=value (e.g. --set ppo.lr=1e-5).
"""

from __future__ import annotations

import argparse
import logging
import math
import os
import sys
from pathlib import Path
from typing import Any, Dict, Optional

import yaml

# ---- workspace paths -------------------------------------------------------
_RL_DIR = Path(__file__).resolve().parent           # navid_ws/Uni-NaVid/rl
_UNINAVID_DIR = _RL_DIR.parent                      # navid_ws/Uni-NaVid
_NAVID_WS = _UNINAVID_DIR.parent                    # navid_ws
# Add rl root so sub-packages (rewards, envs, maps, models, trainer, vlfm)
# are importable without a dotted prefix.
# vlfm is vendored at rl/vlfm/ – no need for external navid_ws/vlfm/ on path.
for _p in (_RL_DIR, _UNINAVID_DIR, _NAVID_WS):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import torch

# TF32 gives ~10% free speedup on Ampere/Hopper GPUs (A100/H100) with
# no meaningful precision loss for navigation training.
torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True

logging.basicConfig(
    level=logging.INFO,
    format="[%(asctime)s][%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
    stream=sys.stdout,
)
logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Config helpers
# ---------------------------------------------------------------------------

def load_config(path: str) -> Dict[str, Any]:
    with open(path, "r") as f:
        return yaml.safe_load(f) or {}


def merge_cli_overrides(cfg: Dict, overrides: list) -> Dict:
    """Apply --set key=value overrides to a nested config dict."""
    import json
    for item in (overrides or []):
        key, _, val = item.partition("=")
        keys = key.strip().split(".")
        node = cfg
        for k in keys[:-1]:
            node = node.setdefault(k, {})
        # 1. Try JSON (handles lists, dicts, null, booleans, numbers)
        try:
            val = json.loads(val)
            node[keys[-1]] = val
            continue
        except (ValueError, TypeError):
            pass
        # 2. Try numeric types
        for cast in (int, float):
            try:
                val = cast(val)
                break
            except (ValueError, TypeError):
                pass
        # 3. Boolean strings
        if val in ("true", "True"):
            val = True
        elif val in ("false", "False"):
            val = False
        node[keys[-1]] = val
    return cfg


# ---------------------------------------------------------------------------
# Habitat environment factory
# ---------------------------------------------------------------------------

def _shard_episodes(episodes: list, split_num: int, split_id: int) -> list:
    if split_num <= 1:
        return episodes
    if split_id < 0 or split_id >= split_num:
        raise ValueError(f"split_id {split_id} out of range for split_num {split_num}")
    total = len(episodes)
    if total == 0:
        return episodes
    # Deterministic sharding: sort by episode_id to match eval-style splitting.
    sorted_eps = sorted(episodes, key=lambda e: str(getattr(e, "episode_id", "")))
    shard_size = int(math.ceil(total / float(split_num)))
    start = shard_size * split_id
    end = min(start + shard_size, total)
    return sorted_eps[start:end]

def build_habitat_env(
    habitat_cfg_path: str,
    seed: int = 0,
    split_num: int = 1,
    split_id: int = 0,
    fixed_eval_episodes: int = 0,
):
    """Construct a Habitat Env from the given config yaml."""
    from habitat import Env
    from habitat.config.default import get_config
    from habitat.config import read_write

    cfg = get_config(habitat_cfg_path)
    with read_write(cfg):
        cfg.habitat.seed = seed
        # gpu_gpu=True requires habitat-sim compiled with CUDA GPU-to-GPU transfer,
        # which is not present in the stock 0.2.4 binary. Force it off so the sensor
        # init assertion ("Must build habitat sim with cuda for gpu2gpu-transfer")
        # is never triggered, regardless of what any default yaml sets it to.
        cfg.habitat.simulator.habitat_sim_v0.gpu_gpu = False

    if split_num > 1 or fixed_eval_episodes > 0:
        from habitat.datasets import make_dataset
        dataset_cfg = cfg.habitat.dataset
        dataset = make_dataset(id_dataset=dataset_cfg.type, config=dataset_cfg)
        episodes = list(getattr(dataset, "episodes", []))
        selected = episodes

        if split_num > 1:
            selected = _shard_episodes(selected, split_num, split_id)
            logger.info(
                "Env shard %d/%d: %d/%d episodes",
                split_id + 1,
                split_num,
                len(selected),
                len(episodes),
            )

        if fixed_eval_episodes > 0:
            selected = sorted(selected, key=lambda e: str(getattr(e, "episode_id", "")))
            if not selected:
                raise RuntimeError("No episodes available for fixed eval environment.")
            selected = selected[:fixed_eval_episodes]
            logger.info(
                "Fixed eval episodes: %d -> %s",
                len(selected),
                [getattr(ep, "episode_id", "unknown") for ep in selected],
            )

        dataset.episodes = selected
        return Env(config=cfg, dataset=dataset)

    return Env(config=cfg)


def build_map_manager(sensor_meta: Dict, text_prompt: str = "Seems like there is a target_object ahead.") -> "MapManager":  # type: ignore[name-defined]
    from map_manager import MapManager  # type: ignore
    return MapManager(sensor_meta, text_prompt=text_prompt)


def build_reward_calculator(cfg: Dict) -> "RewardCalculator":  # type: ignore[name-defined]
    from rewards.reward_calculator import RewardCalculator
    return RewardCalculator(**cfg.get("reward", {}))


class _NavEnvMaker:
    """Top-level picklable callable that builds a NavRLEnv.

    Must be a top-level class (not a closure) so that forkserver / pickle
    can serialize it for the subprocess worker.
    """
    def __init__(
        self,
        habitat_cfg_path: str,
        sensor_meta: Dict,
        reward_cfg: Dict,
        map_cfg: Dict,
        max_steps: int,
        map_patch_size: int,
        seed: int,
        split_num: int,
        split_id: int,
        fixed_eval_episodes: int,
    ):
        self.habitat_cfg_path = habitat_cfg_path
        self.sensor_meta      = sensor_meta
        self.reward_cfg       = reward_cfg
        self.map_cfg          = map_cfg
        self.max_steps        = max_steps
        self.map_patch_size   = map_patch_size
        self.seed             = seed
        self.split_num        = split_num
        self.split_id         = split_id
        self.fixed_eval_episodes = int(fixed_eval_episodes)

    def __call__(self):
        from envs.nav_rl_env import NavRLEnv
        from rewards.reward_calculator import RewardCalculator
        from map_manager import MapManager  # type: ignore

        hab_env = build_habitat_env(
            self.habitat_cfg_path,
            seed=self.seed,
            split_num=self.split_num,
            split_id=self.split_id,
            fixed_eval_episodes=self.fixed_eval_episodes,
        )
        text_prompt = self.map_cfg.get(
            "text_prompt", "Seems like there is a target_object ahead."
        )
        mm  = MapManager(self.sensor_meta, text_prompt=text_prompt)
        rc  = RewardCalculator(**self.reward_cfg)
        return NavRLEnv(
            habitat_env=hab_env,
            map_manager=mm,
            reward_calculator=rc,
            max_steps=self.max_steps,
            map_patch_size=self.map_patch_size,
        )


def build_env_factory(
    habitat_cfg_path: str,
    sensor_meta: Dict,
    reward_cfg: Dict,
    map_cfg: Dict,
    max_steps: int,
    map_patch_size: int,
    seed: int = 0,
    num_envs: int = 1,
    shard_episodes: bool = False,
    fixed_eval_episodes: int = 0,
):
    from envs.subprocess_env import SubprocessNavEnv

    # Counter so each factory() call gets a unique GPU for EGL rendering.
    # habitat-sim 0.2.x holds one global EGL context per OS process;
    # SubprocessNavEnv isolates each env in its own child process.
    _call_counter = [0]

    def factory():
        gpu_id   = _call_counter[0]
        _call_counter[0] += 1
        import torch
        num_gpus = max(1, torch.cuda.device_count())
        egl_gpu  = gpu_id % num_gpus
        split_num = max(1, num_envs) if shard_episodes else 1
        split_id = gpu_id if shard_episodes else 0
        maker = _NavEnvMaker(
            habitat_cfg_path=habitat_cfg_path,
            sensor_meta=sensor_meta,
            reward_cfg=reward_cfg,
            map_cfg=map_cfg,
            max_steps=max_steps,
            map_patch_size=map_patch_size,
            seed=seed,
            split_num=split_num,
            split_id=split_id,
            fixed_eval_episodes=fixed_eval_episodes,
        )
        return SubprocessNavEnv(maker, gpu_device_id=egl_gpu)

    return factory


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Uni-NaVid RL fine-tuning (PPO)")
    p.add_argument("--config", type=str, default=str(_RL_DIR / "configs" / "rl_default.yaml"))
    p.add_argument("--model-path", type=str, required=True,
                   help="Path to pretrained VLMN checkpoint")
    p.add_argument("--model-base", type=str, default=None,
                   help="Base LLM path (only for LoRA adapter checkpoints)")
    p.add_argument("--habitat-config", type=str,
                   default=str(_RL_DIR / "configs" / "objectnav_hm3d.yaml"),
                   help="Habitat config yaml (default: rl/configs/objectnav_hm3d.yaml)")
    p.add_argument("--save-dir", type=str, default="rl_runs/default")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--device", type=str, default="cuda")
    p.add_argument("--set", action="append", dest="overrides", default=[],
                   metavar="KEY=VALUE",
                   help="Override config values (e.g. --set ppo.lr=1e-5)")
    return p.parse_args()


def main() -> None:
    args = parse_args()

    # ---- Load + patch config ---
    cfg = load_config(args.config)
    cfg = merge_cli_overrides(cfg, args.overrides)

    # ---- Convenience accessors ---
    ppo_cfg = cfg.get("ppo", {})
    model_cfg = cfg.get("model", {})
    env_cfg = cfg.get("env", {})
    sensor_meta = cfg.get("sensor_meta", _default_sensor_meta())

    dtype_str = model_cfg.get("dtype", "float16")
    dtype = torch.float16 if dtype_str == "float16" else torch.bfloat16

    # ---- Build policy ---
    from models.rl_policy import UniNaVIDRLPolicy

    policy = UniNaVIDRLPolicy(
        model_path=args.model_path,
        model_base=args.model_base,
        conv_mode=model_cfg.get("conv_mode", "vicuna_v1"),
        finetune_mode=model_cfg.get("finetune_mode", "lora"),
        lora_rank=model_cfg.get("lora_rank", 16),
        lora_alpha=model_cfg.get("lora_alpha", 32.0),
        lora_dropout=model_cfg.get("lora_dropout", 0.05),
        lora_target_modules=model_cfg.get("lora_target_modules", None),
        num_unfreeze_layers=model_cfg.get("num_unfreeze_layers", 4),
        value_head_dropout=model_cfg.get("value_head_dropout", 0.0),
        sampling_temperature=model_cfg.get("sampling_temperature", 0.2),
        device=args.device,
        dtype=dtype,
        inference_devices=model_cfg.get("inference_devices", None),
    )

    # ---- Environment factory ---
    env_factory = build_env_factory(
        habitat_cfg_path=args.habitat_config,
        sensor_meta=sensor_meta,
        reward_cfg=cfg.get("reward", {}),
        map_cfg=cfg.get("map", {}),
        max_steps=env_cfg.get("max_steps", 500),
        map_patch_size=env_cfg.get("map_patch_size", 224),
        seed=args.seed,
        num_envs=env_cfg.get("num_envs", 1),
        shard_episodes=env_cfg.get("shard_episodes", False),
    )

    # ---- PPO Trainer ---
    from trainer.ppo_nav_trainer import PPONavTrainer

    eval_env_factory = build_env_factory(
        habitat_cfg_path=args.habitat_config,
        sensor_meta=sensor_meta,
        reward_cfg=cfg.get("reward", {}),
        map_cfg=cfg.get("map", {}),
        max_steps=env_cfg.get("max_steps", 500),
        map_patch_size=env_cfg.get("map_patch_size", 224),
        seed=args.seed,
        num_envs=1,
        shard_episodes=False,
        fixed_eval_episodes=ppo_cfg.get("eval_episodes_per_update", 1),
    )

    trainer = PPONavTrainer(
        policy=policy,
        env_factory=env_factory,
        eval_env_factory=eval_env_factory,
        num_envs=env_cfg.get("num_envs", 1),
        lr=ppo_cfg.get("lr", 3e-5),
        value_head_lr_mult=ppo_cfg.get("value_head_lr_mult", 10.0),
        clip_eps=ppo_cfg.get("clip_eps", 0.2),
        entropy_coef=ppo_cfg.get("entropy_coef", 0.01),
        value_coef=ppo_cfg.get("value_coef", 0.5),
        gamma=ppo_cfg.get("gamma", 0.99),
        gae_lambda=ppo_cfg.get("gae_lambda", 0.95),
        max_grad_norm=ppo_cfg.get("max_grad_norm", 1.0),
        ppo_epochs=ppo_cfg.get("ppo_epochs", 4),
        rollout_steps=ppo_cfg.get("rollout_steps", 256),
        mini_batch_size=ppo_cfg.get("mini_batch_size", 4),
        grad_accum_steps=ppo_cfg.get("grad_accum_steps", 4),
        total_updates=ppo_cfg.get("total_updates", 1000),
        target_kl=ppo_cfg.get("target_kl", None),
        save_dir=args.save_dir,
        save_interval=ppo_cfg.get("save_interval", 50),
        save_limit=ppo_cfg.get("save_limit", 0),
        log_interval=ppo_cfg.get("log_interval", 5),
        warmup_steps=ppo_cfg.get("warmup_steps", 20),
        # Video recording
        video_save_dir=cfg.get("video", {}).get("save_dir", None),
        video_save_interval=cfg.get("video", {}).get("save_interval", 10),
        video_fps=cfg.get("video", {}).get("fps", 5),
        video_frame_width=cfg.get("video", {}).get("frame_width", 960),
        video_frame_height=cfg.get("video", {}).get("frame_height", 480),
        eval_episodes_per_update=ppo_cfg.get("eval_episodes_per_update", 1),
    )

    logger.info("Starting PPO training …")
    trainer.train()


def _default_sensor_meta() -> Dict:
    return {
        "width": 640.0,
        "height": 480.0,
        "hfov": 79.0,
        "min_depth": 0.5,
        "max_depth": 5.0,
        "camera_height": 1.5,
        "agent_radius": 0.18,
        "normalize_depth": True,
    }


if __name__ == "__main__":
    main()
