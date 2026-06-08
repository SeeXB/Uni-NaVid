from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Sequence

import h5py
import imageio.v2 as imageio
import numpy as np
import torch
from torch.utils.data import Dataset

from trainer.offline_iql_trainer import OfflineBatch


EOS_WORD_ID = 4
WORD_ID_TO_TEXT = {
    0: "stop",
    1: "forward",
    2: "left",
    3: "right",
    EOS_WORD_ID: "<eos>",
}

ACTION_WORD_TO_ID = {
    "stop": 0,
    "forward": 1,
    "left": 2,
    "right": 3,
}


@dataclass
class _EpisodeCache:
    episode_key: str
    instruction: str
    frame_dir: str
    num_real_steps: int
    actions: np.ndarray
    actions_padded: np.ndarray
    rewards: np.ndarray
    dones: np.ndarray
    chunk_idx: np.ndarray
    chunk_word_ids: np.ndarray
    costs_step: np.ndarray
    costs_esdf: np.ndarray


class OfflineNavEpisodeDataset(Dataset):
    """Per-chunk offline dataset aligned with Uni-NaVid's 4-action decoding.

    Each item corresponds to one 4-step chunk transition. Terminal chunks stay
    fixed-width: padded tail actions are treated as stop actions with zero
    reward/cost, so the offline RL target is always defined on a full chunk.
    """

    def __init__(self, offline_root: str, image_processor: Any | None = None) -> None:
        self.offline_root = os.path.abspath(offline_root)
        self.images_root = os.path.join(self.offline_root, "images")
        self.actions_root = os.path.join(self.offline_root, "actions")
        if not os.path.isdir(self.actions_root):
            raise FileNotFoundError(f"Missing actions directory: {self.actions_root}")

        self._episodes: List[_EpisodeCache] = []
        self._index: List[tuple[int, int, int]] = []
        self._runtime_cache: Dict[str, Dict[str, Any]] = {}
        for h5_path in sorted(Path(self.actions_root).glob("*.hdf5")):
            episode = self._load_episode(str(h5_path))
            ep_idx = len(self._episodes)
            self._episodes.append(episode)
            self._build_chunk_index_for_episode(ep_idx, episode)

        if not self._index:
            raise RuntimeError(f"No offline transitions found under {self.actions_root}")
        self.gamma: float = 0.99
        self.image_processor = image_processor

    def set_discount_gamma(self, gamma: float) -> None:
        self.gamma = float(gamma)

    def set_image_processor(self, image_processor: Any) -> None:
        self.image_processor = image_processor

    def _build_chunk_index_for_episode(self, ep_idx: int, episode: _EpisodeCache) -> None:
        num_padded_steps = int(len(episode.actions_padded))
        if num_padded_steps <= 0:
            return
        if num_padded_steps % 4 != 0:
            raise RuntimeError(
                f"Expected padded actions to be a multiple of 4 for {episode.episode_key}, "
                f"got {num_padded_steps}"
            )
        for chunk_start_idx in range(0, num_padded_steps, 4):
            chunk_end_idx = chunk_start_idx + 3
            self._index.append((ep_idx, chunk_start_idx, chunk_end_idx))

    def _load_episode(self, h5_path: str) -> _EpisodeCache:
        with h5py.File(h5_path, "r") as f:
            episode_key = str(f.attrs["episode_key"])
            instruction = str(f.attrs["instruction"])
            frame_dir = str(f.attrs["frame_dir"])
            num_real_steps = int(f.attrs.get("num_real_steps", int(f["actions"].shape[0])))
            actions = f["actions"][:].astype(np.int64)
            actions_padded = (
                f["actions_padded"][:].astype(np.int64)
                if "actions_padded" in f
                else actions.copy()
            )
            rewards = f["rewards"][:].astype(np.float32)
            dones = f["dones"][:].astype(np.float32)
            chunk_idx = f["chunk_idx"][:].astype(np.int64)
            chunk_word_ids = f["chunk_word_ids"][:].astype(np.int64)
            costs_step = (
                f["cost_step"][:].astype(np.float32)
                if "cost_step" in f
                else np.ones_like(rewards, dtype=np.float32)
            )
            costs_esdf = (
                f["cost_esdf"][:].astype(np.float32)
                if "cost_esdf" in f
                else np.zeros_like(rewards, dtype=np.float32)
            )

        return _EpisodeCache(
            episode_key=episode_key,
            instruction=instruction,
            frame_dir=frame_dir,
            num_real_steps=num_real_steps,
            actions=actions,
            actions_padded=actions_padded,
            rewards=rewards,
            dones=dones,
            chunk_idx=chunk_idx,
            chunk_word_ids=chunk_word_ids,
            costs_step=costs_step,
            costs_esdf=costs_esdf,
        )

    def __len__(self) -> int:
        return len(self._index)

    def _read_episode_frames(self, frame_dir: str) -> List[np.ndarray]:
        cached = self._runtime_cache.get(frame_dir)
        if cached is not None:
            return cached["frames"]
        frame_paths = sorted(Path(frame_dir).glob("*.png"))
        if not frame_paths:
            raise RuntimeError(f"No frames found in {frame_dir}")
        frames = [imageio.imread(path) for path in frame_paths]
        self._runtime_cache[frame_dir] = {"frames": frames}
        if len(self._runtime_cache) > 2:
            oldest_key = next(iter(self._runtime_cache.keys()))
            if oldest_key != frame_dir:
                self._runtime_cache.pop(oldest_key, None)
        return frames

    def _history_for_step(
        self,
        frames: Sequence[np.ndarray],
        chunk_idx: np.ndarray,
        step_idx: int,
    ) -> List[np.ndarray]:
        """Rebuild the behavior RGB history for one step only.

        During collection, the history used by steps inside a 4-action chunk is
        the snapshot captured at the chunk start. Rebuilding only the requested
        step avoids materializing/caching an O(T^2) list-of-lists for the whole
        episode, which was blowing up DataLoader worker memory.
        """
        history_end = step_idx
        while history_end > 0 and int(chunk_idx[history_end]) != 0:
            history_end -= 1
        return list(frames[: history_end + 1])

    def _preprocess_video(self, frames: Sequence[np.ndarray]) -> torch.Tensor:
        if self.image_processor is None:
            raise RuntimeError(
                "[OfflineNavEpisodeDataset] image_processor is not set before materialize_batch()."
            )
        video = np.asarray([np.asarray(frame) for frame in frames])
        return self.image_processor.preprocess(video, return_tensors="pt")["pixel_values"]

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        ep_idx, chunk_start_idx, chunk_end_idx = self._index[idx]
        episode = self._episodes[ep_idx]
        if chunk_end_idx >= len(episode.actions_padded):
            raise RuntimeError(
                f"Chunk end {chunk_end_idx} out of padded-step range for {episode.episode_key}"
            )

        real_chunk_end_idx = min(chunk_end_idx, int(episode.num_real_steps) - 1)
        real_step_count = max(0, real_chunk_end_idx - chunk_start_idx + 1)
        chunk_word_ids = episode.chunk_word_ids[chunk_start_idx].tolist()
        chunk_seq_words = [WORD_ID_TO_TEXT[int(word_id)] for word_id in chunk_word_ids]
        action_words = [word for word in chunk_seq_words if word != "<eos>"]
        if len(action_words) != 4:
            raise RuntimeError(
                "[OfflineNavEpisodeDataset] Expected the original Uni-NaVid chunk to "
                f"contain 4 actions, got {chunk_seq_words} for {episode.episode_key}"
            )
        chunk_action_id = 0
        for word in action_words:
            chunk_action_id = chunk_action_id * 4 + ACTION_WORD_TO_ID[word]

        real_rewards = episode.rewards[chunk_start_idx : chunk_start_idx + real_step_count]
        real_cost_step = episode.costs_step[chunk_start_idx : chunk_start_idx + real_step_count]
        real_cost_esdf = episode.costs_esdf[chunk_start_idx : chunk_start_idx + real_step_count]
        done_flag = (
            float(np.max(episode.dones[chunk_start_idx : chunk_start_idx + real_step_count]))
            if real_step_count > 0
            else 1.0
        )

        return {
            "episode_index": ep_idx,
            "chunk_start_index": chunk_start_idx,
            "chunk_end_index": chunk_end_idx,
            "action_id": int(chunk_action_id),
            "reward": float(sum((self.gamma ** i) * float(r) for i, r in enumerate(real_rewards))),
            "done": done_flag,
            "cost_step": float(np.sum(real_cost_step)),
            "cost_esdf": float(np.sum(real_cost_esdf)),
            "chunk_seq_words": chunk_seq_words,
            "executed_action_count": int(real_step_count),
            "discount_power": float(self.gamma ** real_step_count),
            "episode_key": episode.episode_key,
        }

    def materialize_batch(self, batch_meta: Dict[str, Any]) -> OfflineBatch:
        obs_batch: List[Dict[str, Any]] = []
        next_obs_batch: List[Dict[str, Any]] = []
        action_ids = torch.tensor(batch_meta["action_id"], dtype=torch.long)
        rewards = torch.tensor(batch_meta["reward"], dtype=torch.float32)
        dones = torch.tensor(batch_meta["done"], dtype=torch.float32)
        discount_powers = torch.tensor(batch_meta["discount_power"], dtype=torch.float32)

        executed_action_counts: List[int] = []
        for ep_idx, chunk_start_idx, chunk_end_idx, executed_action_count in zip(
            batch_meta["episode_index"],
            batch_meta["chunk_start_index"],
            batch_meta["chunk_end_index"],
            batch_meta["executed_action_count"],
        ):
            ep_idx = int(ep_idx)
            chunk_start_idx = int(chunk_start_idx)
            chunk_end_idx = int(chunk_end_idx)
            executed_action_count = int(executed_action_count)
            episode = self._episodes[ep_idx]
            frames = self._read_episode_frames(episode.frame_dir)
            if len(frames) != len(episode.actions):
                raise RuntimeError(
                    f"Frame/action length mismatch for {episode.episode_key}: "
                    f"{len(frames)} vs {len(episode.actions)}"
                )
            obs_history = self._history_for_step(frames, episode.chunk_idx, chunk_start_idx)
            obs_batch.append(
                {
                    "instruction": episode.instruction,
                    "images": self._preprocess_video(obs_history),
                    "_episode_key": episode.episode_key,
                    "_step_index": chunk_start_idx,
                }
            )

            next_step_idx = chunk_end_idx + 1
            if next_step_idx < len(frames):
                next_history = self._history_for_step(frames, episode.chunk_idx, next_step_idx)
                next_obs_batch.append(
                    {
                        "instruction": episode.instruction,
                        "images": self._preprocess_video(next_history),
                        "_episode_key": episode.episode_key,
                        "_step_index": next_step_idx,
                    }
                )
            else:
                final_real_idx = max(episode.num_real_steps - 1, 0)
                next_obs_batch.append(
                    {
                        "instruction": episode.instruction,
                        "images": self._preprocess_video(obs_history),
                        "_episode_key": episode.episode_key,
                        "_step_index": final_real_idx,
                    }
                )
            executed_action_counts.append(executed_action_count)

        return OfflineBatch(
            obs_batch=obs_batch,
            next_obs_batch=next_obs_batch,
            action_ids=action_ids,
            rewards=rewards,
            dones=dones,
            discount_powers=discount_powers,
            chunk_seq_words_batch=list(batch_meta["chunk_seq_words"]),
            executed_action_counts=executed_action_counts,
        )


def collate_offline_iql_batch(items: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    return {
        "episode_index": [int(item["episode_index"]) for item in items],
        "chunk_start_index": [int(item["chunk_start_index"]) for item in items],
        "chunk_end_index": [int(item["chunk_end_index"]) for item in items],
        "action_id": [int(item["action_id"]) for item in items],
        "reward": [float(item["reward"]) for item in items],
        "done": [float(item["done"]) for item in items],
        "cost_step": [float(item["cost_step"]) for item in items],
        "cost_esdf": [float(item["cost_esdf"]) for item in items],
        "chunk_seq_words": [list(item["chunk_seq_words"]) for item in items],
        "executed_action_count": [int(item["executed_action_count"]) for item in items],
        "discount_power": [float(item["discount_power"]) for item in items],
        "episode_key": [str(item["episode_key"]) for item in items],
    }
