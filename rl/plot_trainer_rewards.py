#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Sequence

import matplotlib.pyplot as plt
import numpy as np


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Plot episode reward curves from a trainer_state.json file."
    )
    parser.add_argument(
        "trainer_state",
        type=Path,
        help="Path to trainer_state.json",
    )
    parser.add_argument(
        "--window",
        type=int,
        default=20,
        help="Moving-average window size. Default: 20",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Output image path. Default: <trainer_state_dir>/reward_curve.png",
    )
    parser.add_argument(
        "--title",
        type=str,
        default=None,
        help="Optional plot title",
    )
    parser.add_argument(
        "--show",
        action="store_true",
        help="Display the plot window in addition to saving the figure",
    )
    return parser.parse_args()


def moving_average(values: Sequence[float], window: int) -> np.ndarray:
    arr = np.asarray(values, dtype=np.float32)
    if arr.size == 0:
        return arr

    window = max(1, min(int(window), arr.size))
    kernel = np.ones(window, dtype=np.float32) / float(window)
    return np.convolve(arr, kernel, mode="valid")


def load_rewards(trainer_state_path: Path) -> tuple[list[float], dict]:
    with trainer_state_path.open("r", encoding="utf-8") as f:
        data = json.load(f)

    rewards = data.get("episode_rewards")
    if not isinstance(rewards, list):
        raise ValueError(
            f"'episode_rewards' not found or is not a list in {trainer_state_path}"
        )

    return [float(x) for x in rewards], data


def main() -> None:
    args = parse_args()
    trainer_state_path = args.trainer_state.expanduser().resolve()
    rewards, state = load_rewards(trainer_state_path)

    if not rewards:
        raise ValueError(f"No rewards found in {trainer_state_path}")

    output_path = args.output
    if output_path is None:
        output_path = trainer_state_path.parent / "reward_curve.png"
    else:
        output_path = output_path.expanduser().resolve()

    raw_x = np.arange(1, len(rewards) + 1, dtype=np.int32)
    smooth_y = moving_average(rewards, args.window)
    smooth_x = np.arange(args.window, args.window + len(smooth_y), dtype=np.int32)
    if len(smooth_y) == len(rewards):
        smooth_x = raw_x

    title = args.title
    if title is None:
        update_idx = state.get("update_idx", "unknown")
        global_step = state.get("global_step", "unknown")
        title = f"Episode Rewards | update={update_idx}, global_step={global_step}"

    plt.figure(figsize=(10, 5))
    plt.plot(raw_x, rewards, color="tab:blue", alpha=0.28, linewidth=1.0, label="reward")
    plt.plot(
        smooth_x,
        smooth_y,
        color="tab:red",
        linewidth=2.0,
        label=f"moving avg (window={max(1, min(args.window, len(rewards)))})",
    )
    plt.axhline(0.0, color="gray", linestyle="--", linewidth=1.0, alpha=0.7)
    plt.xlabel("Episode")
    plt.ylabel("Reward")
    plt.title(title)
    plt.legend()
    plt.grid(True, alpha=0.25)
    plt.tight_layout()

    output_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(output_path, dpi=180)
    print(f"Saved reward curve to: {output_path}")

    if args.show:
        plt.show()
    else:
        plt.close()


if __name__ == "__main__":
    main()
