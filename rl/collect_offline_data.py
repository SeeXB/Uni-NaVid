from __future__ import annotations

import argparse
import os
import re
from pathlib import Path
from typing import Any, Dict, List

import h5py
import imageio.v2 as imageio
import numpy as np
import torch

from envs.nav_rl_env import NavRLEnv
from models.rl_policy import EOS_CHUNK_TOKEN, ACTION_TEXT, UniNaVIDRLPolicy
from train_rl import (
    _dataset_tag_from_habitat_config,
    build_habitat_env,
    build_map_manager,
    build_reward_calculator,
    load_config,
    merge_cli_overrides,
)


WORD_TO_ID = {
    "stop": 0,
    "forward": 1,
    "left": 2,
    "right": 3,
    EOS_CHUNK_TOKEN: 4,
}


def _sanitize_token(text: str) -> str:
    return re.sub(r"[^0-9A-Za-z_-]+", "_", text)


def _scene_episode_key(scene_id: str, episode_id: str) -> str:
    scene_base = Path(scene_id).stem
    scene_base = scene_base.replace(".basis", "")
    return f"{_sanitize_token(scene_base)}_{_sanitize_token(episode_id)}"


def _existing_episode_count(offline_dir: str) -> int:
    actions_dir = os.path.join(offline_dir, "actions")
    if not os.path.isdir(actions_dir):
        return 0
    return len(list(Path(actions_dir).glob("*.hdf5")))


def _prepare_chunk_word_ids(step_chunk_words: List[List[str]]) -> np.ndarray:
    rows = []
    for chunk_words in step_chunk_words:
        normalized = list(chunk_words)
        if EOS_CHUNK_TOKEN not in normalized:
            normalized.append(EOS_CHUNK_TOKEN)
        if len(normalized) != 5:
            raise RuntimeError(
                f"Expected 4 action words plus optional eos, got {normalized}"
            )
        rows.append([WORD_TO_ID[word] for word in normalized])
    return np.asarray(rows, dtype=np.int64)


def collect_offline_episodes(
    *,
    cfg: Dict[str, Any],
    model_path: str,
    model_base: str | None,
    habitat_config: str,
    save_dir: str,
    target_episodes: int,
    device: str,
    seed: int,
) -> None:
    os.makedirs(save_dir, exist_ok=True)
    images_dir = os.path.join(save_dir, "images")
    actions_dir = os.path.join(save_dir, "actions")
    os.makedirs(images_dir, exist_ok=True)
    os.makedirs(actions_dir, exist_ok=True)

    model_cfg = cfg.get("model", {})
    sensor_meta = cfg.get("sensor_meta", {})
    env_cfg = cfg.get("env", {})
    reward_cfg = cfg.get("reward", {})
    dtype_str = model_cfg.get("dtype", "float16")
    dtype = torch.float16 if dtype_str == "float16" else torch.bfloat16

    policy = UniNaVIDRLPolicy(
        model_path=model_path,
        model_base=model_base,
        conv_mode=model_cfg.get("conv_mode", "vicuna_v1"),
        finetune_mode=model_cfg.get("finetune_mode", "lora"),
        lora_rank=model_cfg.get("lora_rank", 16),
        lora_alpha=model_cfg.get("lora_alpha", 32.0),
        lora_dropout=model_cfg.get("lora_dropout", 0.0),
        lora_target_modules=model_cfg.get("lora_target_modules", None),
        num_unfreeze_layers=model_cfg.get("num_unfreeze_layers", 4),
        value_head_dropout=model_cfg.get("value_head_dropout", 0.0),
        sampling_temperature=model_cfg.get("sampling_temperature", 0.2),
        device=device,
        dtype=dtype,
        inference_devices=None,
    )
    policy.eval()

    habitat_env = build_habitat_env(
        habitat_cfg_path=habitat_config,
        seed=seed,
        dataset_tag=_dataset_tag_from_habitat_config(habitat_config),
    )
    env = NavRLEnv(
        habitat_env=habitat_env,
        map_manager=build_map_manager(sensor_meta, cfg.get("map", {}).get("text_prompt", "")),
        reward_calculator=build_reward_calculator({"reward": reward_cfg}),
        max_steps=int(env_cfg.get("max_steps", 250)),
        map_patch_size=int(env_cfg.get("map_patch_size", 128)),
    )

    existing = _existing_episode_count(save_dir)
    episode_counter = existing
    try:
        while episode_counter < target_episodes:
            policy.reset_pending(env_id=0)
            obs = env.reset()
            instruction = str(obs.get("instruction", "Navigate to the target object."))
            scene_id = str(getattr(env, "_scene_id", "unknown_scene"))
            episode_id = str(getattr(env, "_episode_id", f"{episode_counter:06d}"))
            episode_key = _scene_episode_key(scene_id, episode_id)
            frame_dir = os.path.join(images_dir, episode_key)
            os.makedirs(frame_dir, exist_ok=True)

            actions: List[int] = []
            rewards: List[float] = []
            dones: List[float] = []
            chunk_idx: List[int] = []
            chunk_word_rows: List[List[str]] = []
            cost_step: List[float] = []
            cost_esdf: List[float] = []
            frame_paths: List[str] = []

            done = False
            step_idx = 0
            last_info: Dict[str, Any] = {}
            while not done:
                step_idx += 1
                frame_path = os.path.join(frame_dir, f"{step_idx:05d}.png")
                imageio.imwrite(frame_path, obs["rgb"])
                frame_paths.append(frame_path)

                action_id, _, chunk_words, local_chunk_idx = policy.act(obs, env_id=0)
                next_obs, reward, done, info = env.step(action_id)

                actions.append(int(action_id))
                rewards.append(float(reward))
                dones.append(float(done))
                chunk_idx.append(int(local_chunk_idx))
                normalized_chunk_words = list(chunk_words)
                if EOS_CHUNK_TOKEN not in normalized_chunk_words:
                    normalized_chunk_words.append(EOS_CHUNK_TOKEN)
                chunk_word_rows.append(normalized_chunk_words)
                cost_step.append(float(info.get("cost_step", 1.0)))
                cost_esdf.append(float(info.get("cost_esdf", 0.0)))
                last_info = dict(info)
                obs = next_obs

            padded_actions = list(actions)
            while len(padded_actions) % 4 != 0:
                padded_actions.append(0)

            policy.reset_pending(env_id=0)

            h5_path = os.path.join(actions_dir, f"{episode_key}.hdf5")
            with h5py.File(h5_path, "w") as f:
                f.attrs["scene_id"] = scene_id
                f.attrs["episode_id"] = episode_id
                f.attrs["episode_key"] = episode_key
                f.attrs["instruction"] = instruction
                f.attrs["frame_dir"] = frame_dir
                f.attrs["num_real_steps"] = len(actions)
                f.attrs["success"] = int(bool(last_info.get("success", False)))
                f.create_dataset("actions", data=np.asarray(actions, dtype=np.int64))
                f.create_dataset("actions_padded", data=np.asarray(padded_actions, dtype=np.int64))
                f.create_dataset("rewards", data=np.asarray(rewards, dtype=np.float32))
                f.create_dataset("dones", data=np.asarray(dones, dtype=np.float32))
                f.create_dataset("chunk_idx", data=np.asarray(chunk_idx, dtype=np.int64))
                f.create_dataset("chunk_word_ids", data=_prepare_chunk_word_ids(chunk_word_rows))
                f.create_dataset("cost_step", data=np.asarray(cost_step, dtype=np.float32))
                f.create_dataset("cost_esdf", data=np.asarray(cost_esdf, dtype=np.float32))
                string_dtype = h5py.string_dtype(encoding="utf-8")
                f.create_dataset("frame_paths", data=np.asarray(frame_paths, dtype=object), dtype=string_dtype)

            episode_counter += 1
            print(
                "[collect_offline] "
                f"{episode_counter}/{target_episodes} saved {episode_key} "
                f"steps={len(actions)} success={int(bool(last_info.get('success', False)))}"
            )
    finally:
        policy.reset_pending(env_id=0)
        env.close()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Collect offline Uni-NaVid trajectories.")
    parser.add_argument("--config", type=str, required=True)
    parser.add_argument("--model-path", type=str, required=True)
    parser.add_argument("--model-base", type=str, default=None)
    parser.add_argument("--habitat-config", type=str, required=True)
    parser.add_argument("--save-dir", type=str, required=True)
    parser.add_argument("--target-episodes", type=int, default=1000)
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--set", action="append", dest="overrides", default=[])
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    cfg = merge_cli_overrides(load_config(args.config), args.overrides)
    collect_offline_episodes(
        cfg=cfg,
        model_path=args.model_path,
        model_base=args.model_base,
        habitat_config=args.habitat_config,
        save_dir=args.save_dir,
        target_episodes=args.target_episodes,
        device=args.device,
        seed=args.seed,
    )


if __name__ == "__main__":
    main()
