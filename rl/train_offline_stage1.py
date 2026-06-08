from __future__ import annotations

import argparse
import gc
import importlib.util
import json
import os
import shutil
import socket
import subprocess
import sys
import time
from collections import defaultdict
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional

import torch
from torch.utils.data import DataLoader

from collect_offline_data import collect_offline_episodes
from envs.nav_rl_env import NavRLEnv
from models.rl_policy import UniNaVIDRLPolicy
from offline_dataset import OfflineNavEpisodeDataset, collate_offline_iql_batch
from trainer.offline_iql_trainer import (
    OfflineIQLAWRTrainer,
    OfflineIQLConfig,
    soft_update_module,
)
from train_rl import (
    _dataset_tag_from_habitat_config,
    build_habitat_env,
    build_map_manager,
    build_reward_calculator,
    load_config,
    merge_cli_overrides,
)

_RL_DIR = Path(__file__).resolve().parent
_UNINAVID_DIR = _RL_DIR.parent
_NAVID_WS = _UNINAVID_DIR.parent


def _count_hdf5(root: str) -> int:
    actions_dir = os.path.join(root, "actions")
    if not os.path.isdir(actions_dir):
        return 0
    return len(list(Path(actions_dir).glob("*.hdf5")))


def _infinite_loader(loader: DataLoader, loader_it: Iterator | None = None) -> Iterator:
    if loader_it is None:
        loader_it = iter(loader)
    while True:
        try:
            yield next(loader_it)
        except StopIteration:
            loader_it = iter(loader)


def _resolve_total_updates(
    *,
    dataset_size: int,
    batch_size: int,
    grad_accum_steps: int,
    total_epochs: float,
) -> tuple[int, int]:
    effective_batch = max(1, batch_size * grad_accum_steps)
    updates_per_epoch = max(1, dataset_size // effective_batch)
    total_updates = max(1, int(round(float(total_epochs) * updates_per_epoch)))
    return total_updates, updates_per_epoch


@contextmanager
def _temporary_blip2itm_server(log_path: str) -> Iterator[None]:
    host = os.environ.get("BLIP2ITM_HOST", "127.0.0.1")
    port = int(os.environ.get("BLIP2ITM_PORT", "12182"))
    timeout_sec = int(os.environ.get("BLIP2ITM_STARTUP_TIMEOUT_SEC", "90"))
    visible_devices = os.environ.get("BLIP2ITM_CUDA_VISIBLE_DEVICES", os.environ.get("CUDA_VISIBLE_DEVICES", "1"))

    env = os.environ.copy()
    vlfm_dir = str(_NAVID_WS / "vlfm")
    env["PYTHONPATH"] = vlfm_dir if not env.get("PYTHONPATH") else f"{vlfm_dir}:{env['PYTHONPATH']}"
    env["CUDA_VISIBLE_DEVICES"] = visible_devices

    os.makedirs(os.path.dirname(log_path), exist_ok=True)
    with open(log_path, "a", encoding="utf-8") as log_file:
        proc = subprocess.Popen(
            [sys.executable, "-m", "vlfm.vlm.blip2itm", "--port", str(port)],
            stdout=log_file,
            stderr=subprocess.STDOUT,
            env=env,
        )
        deadline = time.time() + timeout_sec
        try:
            while True:
                if proc.poll() is not None:
                    raise RuntimeError(
                        f"BLIP2ITM exited unexpectedly during startup. See {log_path}"
                    )
                with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
                    sock.settimeout(1.0)
                    if sock.connect_ex((host, port)) == 0:
                        break
                if time.time() >= deadline:
                    raise RuntimeError(
                        f"Timed out waiting for BLIP2ITM on {host}:{port}. See {log_path}"
                    )
                time.sleep(1.0)
            yield
        finally:
            if proc.poll() is None:
                proc.terminate()
                try:
                    proc.wait(timeout=10.0)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait(timeout=5.0)


def _save_stage1_checkpoint(
    *,
    save_dir: str,
    tag: str,
    policy: UniNaVIDRLPolicy,
    trainer: OfflineIQLAWRTrainer,
    step: int,
    best_eval_reward: float,
    trainer_state: Optional[Dict[str, Any]] = None,
) -> str:
    ckpt_dir = os.path.join(save_dir, tag)
    os.makedirs(ckpt_dir, exist_ok=True)
    policy.save_policy(ckpt_dir)
    torch.save(
        {
            "step": int(step),
            "best_eval_reward": float(best_eval_reward),
            "v_head": trainer.v_head.state_dict(),
            "target_v_head": trainer.target_v_head.state_dict(),
            "q_head": trainer.q_head.state_dict(),
            "optimizer_state": trainer.optimizer_state_dict(),
            "deepspeed_enabled": bool(trainer.deepspeed_enabled),
        },
        os.path.join(ckpt_dir, "offline_heads.pt"),
    )
    trainer_state_payload = {
        "step": int(step),
        "best_eval_reward": float(best_eval_reward),
    }
    if trainer_state:
        trainer_state_payload.update(trainer_state)
    with open(os.path.join(ckpt_dir, "trainer_state.json"), "w", encoding="utf-8") as f:
        json.dump(trainer_state_payload, f, ensure_ascii=True, indent=2)
    return ckpt_dir


def _prune_stage1_update_checkpoints(save_dir: str, save_limit: int) -> None:
    if save_limit <= 0:
        return
    update_dirs = sorted(
        [
            path for path in Path(save_dir).glob("update_*")
            if path.is_dir()
        ],
        key=lambda path: path.name,
    )
    if len(update_dirs) <= save_limit:
        return
    for stale_dir in update_dirs[:-save_limit]:
        shutil.rmtree(stale_dir, ignore_errors=True)


def _build_fixed_eval_env(
    *,
    cfg: Dict[str, Any],
    habitat_config: str,
    seed: int,
) -> NavRLEnv:
    env_cfg = cfg.get("env", {})
    sensor_meta = cfg.get("sensor_meta", {})
    reward_cfg = cfg.get("reward", {})
    return NavRLEnv(
        habitat_env=build_habitat_env(
            habitat_cfg_path=habitat_config,
            seed=seed,
            fixed_eval_episodes=1,
            dataset_tag=_dataset_tag_from_habitat_config(habitat_config),
        ),
        map_manager=build_map_manager(sensor_meta, cfg.get("map", {}).get("text_prompt", "")),
        reward_calculator=build_reward_calculator({"reward": reward_cfg}),
        max_steps=int(env_cfg.get("max_steps", 250)),
        map_patch_size=int(env_cfg.get("map_patch_size", 128)),
    )


def _resolve_resume_checkpoint(save_dir: str, resume_from: Optional[str]) -> Optional[str]:
    if resume_from in (None, "", "auto", "latest"):
        update_dirs = sorted(
            [path for path in Path(save_dir).glob("update_*") if path.is_dir()],
            key=lambda path: path.name,
        )
        if not update_dirs:
            return None
        return str(update_dirs[-1])

    resolved = resume_from
    if not os.path.isabs(resolved):
        resolved = os.path.join(save_dir, resolved)
    return resolved if os.path.isdir(resolved) else None


def _load_stage1_checkpoint(
    *,
    ckpt_dir: str,
    policy: UniNaVIDRLPolicy,
    trainer: OfflineIQLAWRTrainer,
) -> Dict[str, Any]:
    policy.load_policy(ckpt_dir)
    offline_heads_path = os.path.join(ckpt_dir, "offline_heads.pt")
    trainer_state_path = os.path.join(ckpt_dir, "trainer_state.json")
    if not os.path.exists(offline_heads_path):
        raise FileNotFoundError(f"Missing offline heads checkpoint: {offline_heads_path}")
    payload = torch.load(offline_heads_path, map_location=policy.device_str)
    trainer.v_head.load_state_dict(payload["v_head"])
    trainer.target_v_head.load_state_dict(payload["target_v_head"])
    trainer.q_head.load_state_dict(payload["q_head"])
    trainer.load_optimizer_state_dict(payload.get("optimizer_state", payload))

    state: Dict[str, Any] = {
        "step": int(payload.get("step", 0)),
        "best_eval_reward": float(payload.get("best_eval_reward", float("-inf"))),
    }
    if os.path.exists(trainer_state_path):
        with open(trainer_state_path, "r", encoding="utf-8") as f:
            state.update(json.load(f))
    return state


def _run_fixed_eval(
    *,
    policy: UniNaVIDRLPolicy,
    eval_env: NavRLEnv,
    global_step: int,
) -> Dict[str, float]:
    policy.reset_pending(env_id=0)
    eval_env.set_global_step(global_step)
    obs = eval_env.reset()
    total_reward = 0.0
    done = False
    info: Dict[str, Any] = {}
    steps = 0
    try:
        while not done:
            action_id, _, _, _ = policy.act(obs, env_id=0)
            obs, reward, done, info = eval_env.step(action_id)
            total_reward += float(reward)
            steps += 1
            eval_env.set_global_step(global_step)
    finally:
        policy.reset_pending(env_id=0)
    return {
        "reward": float(total_reward),
        "success": float(bool(info.get("success", False))),
        "spl": float(info.get("spl", 0.0)),
        "steps": float(steps),
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Stage 1 Offline RL for Uni-NaVid.")
    parser.add_argument("--config", type=str, required=True)
    parser.add_argument("--model-path", type=str, required=True)
    parser.add_argument("--model-base", type=str, default=None)
    parser.add_argument("--habitat-collect-config", type=str, required=True)
    parser.add_argument("--habitat-eval-config", type=str, required=True)
    parser.add_argument("--save-dir", type=str, required=True)
    parser.add_argument("--offline-data-dir", type=str, default=None)
    parser.add_argument("--resume-from", type=str, default=None)
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--set", action="append", dest="overrides", default=[])
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    cfg = merge_cli_overrides(load_config(args.config), args.overrides)
    os.makedirs(args.save_dir, exist_ok=True)

    offline_cfg = cfg.get("offline", {})
    collection_cfg = cfg.get("collection", {})
    offline_data_dir = os.path.abspath(
        args.offline_data_dir or collection_cfg.get("offline_data_dir", "/mnt/sda/shixiongbo/offline_data")
    )

    existing_episode_count = _count_hdf5(offline_data_dir)
    target_episodes = int(offline_cfg.get("target_episodes", 1000))
    if existing_episode_count < target_episodes:
        print(
            f"[stage1] offline data under {offline_data_dir}: "
            f"{existing_episode_count}/{target_episodes} episodes, starting collection."
        )
        with _temporary_blip2itm_server(os.path.join(args.save_dir, "blip2itm_collect.log")):
            collect_offline_episodes(
                cfg=cfg,
                model_path=args.model_path,
                model_base=args.model_base,
                habitat_config=args.habitat_collect_config,
                save_dir=offline_data_dir,
                target_episodes=target_episodes,
                device=args.device,
                seed=args.seed,
            )
    else:
        print(
            f"[stage1] found {existing_episode_count} offline episodes under {offline_data_dir}, "
            "skipping collection."
        )

    model_cfg = cfg.get("model", {})
    dtype_str = model_cfg.get("dtype", "float16")
    dtype = torch.float16 if dtype_str == "float16" else torch.bfloat16
    deepspeed_available = importlib.util.find_spec("deepspeed") is not None
    policy = UniNaVIDRLPolicy(
        model_path=args.model_path,
        model_base=args.model_base,
        conv_mode=model_cfg.get("conv_mode", "vicuna_v1"),
        finetune_mode=model_cfg.get("finetune_mode", "lora"),
        lora_rank=model_cfg.get("lora_rank", 16),
        lora_alpha=model_cfg.get("lora_alpha", 32.0),
        lora_dropout=model_cfg.get("lora_dropout", 0.0),
        lora_target_modules=model_cfg.get("lora_target_modules", None),
        num_unfreeze_layers=model_cfg.get("num_unfreeze_layers", 4),
        value_head_dropout=model_cfg.get("value_head_dropout", 0.0),
        sampling_temperature=model_cfg.get("sampling_temperature", 1.0),
        device=args.device,
        dtype=dtype,
        inference_devices=None,
    )

    dataset = OfflineNavEpisodeDataset(
        offline_data_dir,
        image_processor=policy.image_processor,
    )
    dataset.set_discount_gamma(float(offline_cfg.get("gamma", 0.99)))
    batch_size = int(offline_cfg.get("batch_size", 4))
    grad_accum_steps = int(offline_cfg.get("grad_accum_steps", 16))
    total_epochs = float(offline_cfg.get("total_epochs", 1))
    num_workers = int(offline_cfg.get("num_workers", 2))
    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        persistent_workers=num_workers > 0,
        multiprocessing_context="spawn" if num_workers > 0 else None,
        collate_fn=collate_offline_iql_batch,
        drop_last=True,
    )
    loader_it = iter(loader)
    loader_it = _infinite_loader(loader, loader_it)

    trainer = OfflineIQLAWRTrainer(
        policy=policy,
        config=OfflineIQLConfig(
            gamma=float(offline_cfg.get("gamma", 0.99)),
            expectile=float(offline_cfg.get("expectile", 0.7)),
            beta=float(offline_cfg.get("beta", 3.0)),
            max_adv_weight=float(offline_cfg.get("max_adv_weight", 100.0)),
            critic_lr=float(offline_cfg.get("critic_lr", 1.0e-4)),
            actor_lr=float(offline_cfg.get("actor_lr", 1.0e-6)),
            target_tau=float(offline_cfg.get("target_tau", 0.005)),
            num_actions=256,
            use_deepspeed=bool(offline_cfg.get("use_deepspeed", True)) and deepspeed_available,
            deepspeed_config=str(
                offline_cfg.get(
                    "deepspeed_config",
                    str(_UNINAVID_DIR / "scripts" / "zero2.json"),
                )
            ),
            micro_batch_size_per_gpu=int(offline_cfg.get("batch_size", 4)),
            gradient_accumulation_steps=int(offline_cfg.get("grad_accum_steps", 16)),
        ),
    )
    print(
        f"[stage1] deepspeed_available={int(deepspeed_available)} "
        f"deepspeed_enabled={int(trainer.deepspeed_enabled)}"
    )

    eval_interval = int(offline_cfg.get("eval_interval", 250))
    save_interval = int(offline_cfg.get("save_interval", 1000))
    save_limit = int(offline_cfg.get("save_limit", 2))
    total_updates, updates_per_epoch = _resolve_total_updates(
        dataset_size=len(dataset),
        batch_size=batch_size,
        grad_accum_steps=grad_accum_steps,
        total_epochs=total_epochs,
    )
    metrics_log_path = os.path.join(args.save_dir, "stage1_metrics.jsonl")
    best_eval_reward = float("-inf")
    start_update = 0
    running = defaultdict(list)
    trainer_state: Dict[str, Any] = {
        "updates_per_epoch": int(updates_per_epoch),
        "total_updates": int(total_updates),
        "target_epochs": float(total_epochs),
    }
    print(
        "[stage1] "
        f"dataset_chunks={len(dataset)} target_epochs={total_epochs:.3f} "
        f"updates_per_epoch={updates_per_epoch} total_updates={total_updates} "
        f"effective_batch_size={batch_size * grad_accum_steps}"
    )
    resume_ckpt_dir = _resolve_resume_checkpoint(args.save_dir, args.resume_from)
    if resume_ckpt_dir is not None:
        resume_state = _load_stage1_checkpoint(
            ckpt_dir=resume_ckpt_dir,
            policy=policy,
            trainer=trainer,
        )
        start_update = int(resume_state.get("step", 0))
        best_eval_reward = float(resume_state.get("best_eval_reward", float("-inf")))
        print(
            f"[stage1] resumed from {resume_ckpt_dir} "
            f"(step={start_update}, best_eval_reward={best_eval_reward:+.4f})"
        )

    for update in range(start_update + 1, total_updates + 1):
        trainer.zero_grad()
        critic_stats: Dict[str, List[float]] = defaultdict(list)
        actor_stats: Dict[str, List[float]] = defaultdict(list)
        for micro_idx in range(1, grad_accum_steps + 1):
            batch_meta = None
            batch = None
            losses = None
            critic_loss = None
            actor_loss = None
            try:
                batch_meta = next(loader_it)
                batch = dataset.materialize_batch(batch_meta)
                print(
                    f"[stage1][update {update}] micro_batch {micro_idx}/{grad_accum_steps}",
                    flush=True,
                )
                losses = trainer.compute_joint_losses(batch)
                critic_loss = losses["v_loss"] + losses["q_loss"]
                actor_loss = losses["actor_loss"]
                trainer.backward_and_step(
                    critic_loss=critic_loss,
                    actor_loss=actor_loss,
                    grad_accum_steps=grad_accum_steps,
                    micro_idx=micro_idx,
                )
                critic_stats["loss_v"].append(float(losses["v_loss"].item()))
                critic_stats["loss_q"].append(float(losses["q_loss"].item()))
                critic_stats["q_mean"].append(float(losses["q_pred"].mean().item()))
                critic_stats["v_mean"].append(float(losses["v_pred"].mean().item()))
                actor_stats["loss_actor"].append(float(losses["actor_loss"].item()))
                actor_stats["adv_mean"].append(float(losses["advantages"].mean().item()))
                actor_stats["adv_weight_mean"].append(float(losses["adv_weights"].mean().item()))
            finally:
                del batch_meta
                del batch
                del losses
                del critic_loss
                del actor_loss
        soft_update_module(trainer.target_v_head, trainer.v_head, trainer.config.target_tau)
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        stats = {
            "loss_v": sum(critic_stats["loss_v"]) / max(len(critic_stats["loss_v"]), 1),
            "loss_q": sum(critic_stats["loss_q"]) / max(len(critic_stats["loss_q"]), 1),
            "loss_actor": sum(actor_stats["loss_actor"]) / max(len(actor_stats["loss_actor"]), 1),
            "adv_mean": sum(actor_stats["adv_mean"]) / max(len(actor_stats["adv_mean"]), 1),
            "adv_weight_mean": sum(actor_stats["adv_weight_mean"]) / max(len(actor_stats["adv_weight_mean"]), 1),
            "q_mean": sum(critic_stats["q_mean"]) / max(len(critic_stats["q_mean"]), 1),
            "v_mean": sum(critic_stats["v_mean"]) / max(len(critic_stats["v_mean"]), 1),
            "effective_batch_size": float(
                batch_size * grad_accum_steps
            ),
        }
        for key, value in stats.items():
            running[key].append(float(value))

        if update % 1 == 0:
            summary = " ".join(
                f"{key}={sum(vals) / max(len(vals), 1):+.4f}"
                for key, vals in sorted(running.items())
            )
            print(f"[stage1][update {update}] {summary}")
            running.clear()
        trainer_state = {
            "loss_v": float(stats["loss_v"]),
            "loss_q": float(stats["loss_q"]),
            "loss_actor": float(stats["loss_actor"]),
            "adv_mean": float(stats["adv_mean"]),
            "adv_weight_mean": float(stats["adv_weight_mean"]),
            "q_mean": float(stats["q_mean"]),
            "v_mean": float(stats["v_mean"]),
            "effective_batch_size": float(stats["effective_batch_size"]),
            "updates_per_epoch": int(updates_per_epoch),
            "total_updates": int(total_updates),
            "target_epochs": float(total_epochs),
        }

        if update > 0 and update % eval_interval == 0:
            eval_env = _build_fixed_eval_env(
                cfg=cfg,
                habitat_config=args.habitat_eval_config,
                seed=args.seed,
            )
            try:
                with _temporary_blip2itm_server(os.path.join(args.save_dir, "blip2itm_eval.log")):
                    eval_metrics = _run_fixed_eval(
                        policy=policy,
                        eval_env=eval_env,
                        global_step=update,
                    )
            finally:
                eval_env.close()
                del eval_env
                gc.collect()
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
            record = {
                "update": update,
                "eval_reward": eval_metrics["reward"],
                "eval_success": eval_metrics["success"],
                "eval_spl": eval_metrics["spl"],
                "eval_steps": eval_metrics["steps"],
            }
            with open(metrics_log_path, "a", encoding="utf-8") as f:
                f.write(json.dumps(record, ensure_ascii=True) + "\n")
            print(
                "[stage1][eval] "
                f"update={update} reward={eval_metrics['reward']:+.4f} "
                f"success={eval_metrics['success']:.0f} spl={eval_metrics['spl']:.4f} "
                f"steps={int(eval_metrics['steps'])}"
            )
            if eval_metrics["reward"] > best_eval_reward:
                best_eval_reward = float(eval_metrics["reward"])
            trainer_state.update(
                {
                    "eval_reward": float(eval_metrics["reward"]),
                    "eval_success": float(eval_metrics["success"]),
                    "eval_spl": float(eval_metrics["spl"]),
                    "eval_steps": float(eval_metrics["steps"]),
                }
            )

        if update % save_interval == 0 or update == total_updates:
            _save_stage1_checkpoint(
                save_dir=args.save_dir,
                tag=f"update_{update:06d}",
                policy=policy,
                trainer=trainer,
                step=update,
                best_eval_reward=best_eval_reward,
                trainer_state=trainer_state,
            )
            _prune_stage1_update_checkpoints(args.save_dir, save_limit)

    final_dir = _save_stage1_checkpoint(
        save_dir=args.save_dir,
        tag="final",
        policy=policy,
        trainer=trainer,
        step=total_updates,
        best_eval_reward=best_eval_reward,
        trainer_state=trainer_state,
    )
    print(f"[stage1] finished offline training, final checkpoint at {final_dir}")


if __name__ == "__main__":
    main()
