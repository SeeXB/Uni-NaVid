from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, field
from typing import Any, Dict, Iterable, List, Optional


@dataclass(frozen=True)
class ObsRef:
    env_id: int
    episode_id: int
    obs_id: int


@dataclass
class _ObsEntry:
    obs: Dict[str, Any]
    frame_end_idx: Optional[int]
    behavior_frame_end_idx: Optional[int] = None


@dataclass
class _EpisodeStore:
    frames: List[Any] = field(default_factory=list)
    obs_entries: List[_ObsEntry] = field(default_factory=list)


class EpisodeObsPool:
    _instance: Optional["EpisodeObsPool"] = None

    def __init__(self) -> None:
        self._episodes: Dict[int, Dict[int, _EpisodeStore]] = defaultdict(dict)

    @classmethod
    def get_instance(cls) -> "EpisodeObsPool":
        if cls._instance is None:
            cls._instance = cls()
        return cls._instance

    def reset(self) -> None:
        self._episodes.clear()

    def add_obs(
        self,
        *,
        env_id: int,
        episode_id: int,
        obs: Dict[str, Any],
    ) -> ObsRef:
        episode = self._episodes[int(env_id)].setdefault(int(episode_id), _EpisodeStore())
        rgb = obs.get("rgb") if isinstance(obs, dict) else None
        frame_end_idx: Optional[int] = None
        if rgb is not None:
            episode.frames.append(rgb)
            frame_end_idx = len(episode.frames) - 1

        obs_id = len(episode.obs_entries)
        episode.obs_entries.append(
            _ObsEntry(
                obs=obs,
                frame_end_idx=frame_end_idx,
            )
        )
        return ObsRef(env_id=int(env_id), episode_id=int(episode_id), obs_id=obs_id)

    def finalize_transition_histories(self, transitions: Iterable[Any]) -> None:
        for transition in transitions:
            obs_ref = getattr(transition, "obs_ref", None)
            if obs_ref is None:
                raise RuntimeError("[EpisodeObsPool] Transition is missing obs_ref.")

            episode = self._get_episode(obs_ref)
            entry = self._get_entry(obs_ref)
            frame_end_idx = entry.frame_end_idx

            if frame_end_idx is None and entry.obs.get("_rgb_history") is None:
                raise RuntimeError(
                    "[EpisodeObsPool] Cannot finalize transition history for obs without rgb: "
                    f"env_id={obs_ref.env_id}, episode_id={obs_ref.episode_id}, obs_id={obs_ref.obs_id}"
                )

            entry.behavior_frame_end_idx = frame_end_idx
            if entry.obs.get("_rgb_history") is None and frame_end_idx is not None:
                entry.obs["_rgb_history"] = list(episode.frames[: frame_end_idx + 1])

    def get_obs(
        self,
        obs_ref: ObsRef,
        *,
        use_behavior_history: bool = False,
    ) -> Dict[str, Any]:
        episode = self._get_episode(obs_ref)
        entry = self._get_entry(obs_ref)

        history_end_idx = entry.frame_end_idx
        if use_behavior_history and entry.behavior_frame_end_idx is not None:
            history_end_idx = entry.behavior_frame_end_idx

        if history_end_idx is None:
            raise RuntimeError(
                "[EpisodeObsPool] Missing history for obs: "
                f"env_id={obs_ref.env_id}, episode_id={obs_ref.episode_id}, obs_id={obs_ref.obs_id}"
            )

        current_history = entry.obs.get("_rgb_history")
        expected_len = int(history_end_idx) + 1
        if current_history is None or len(current_history) != expected_len:
            entry.obs["_rgb_history"] = list(episode.frames[: expected_len])

        return dict(entry.obs)

    def get_obs_batch(
        self,
        obs_refs: Iterable[ObsRef],
        *,
        use_behavior_history: bool = False,
    ) -> List[Dict[str, Any]]:
        return [
            self.get_obs(obs_ref, use_behavior_history=use_behavior_history)
            for obs_ref in obs_refs
        ]

    def clear_episodes(self, completed_episode_ids: Dict[int, Iterable[int]]) -> None:
        for env_id, episode_ids in completed_episode_ids.items():
            env_store = self._episodes.get(int(env_id))
            if not env_store:
                continue
            for episode_id in episode_ids:
                env_store.pop(int(episode_id), None)
            if not env_store:
                self._episodes.pop(int(env_id), None)

    def get_stats(self) -> Dict[str, Any]:
        per_episode: List[Dict[str, int]] = []
        total_obs = 0
        total_frames = 0
        total_frame_bytes = 0

        for env_id in sorted(self._episodes.keys()):
            env_store = self._episodes[env_id]
            for episode_id in sorted(env_store.keys()):
                episode = env_store[episode_id]
                frame_count = len(episode.frames)
                obs_count = len(episode.obs_entries)
                frame_bytes = sum(
                    int(getattr(frame, "nbytes", 0))
                    for frame in episode.frames
                )
                per_episode.append(
                    {
                        "env_id": int(env_id),
                        "episode_id": int(episode_id),
                        "obs_count": int(obs_count),
                        "frame_count": int(frame_count),
                        "frame_bytes": int(frame_bytes),
                    }
                )
                total_obs += obs_count
                total_frames += frame_count
                total_frame_bytes += frame_bytes

        return {
            "active_envs": int(len(self._episodes)),
            "active_episodes": int(len(per_episode)),
            "total_obs": int(total_obs),
            "total_frames": int(total_frames),
            "total_frame_bytes": int(total_frame_bytes),
            "per_episode": per_episode,
        }

    def state_dict(self) -> Dict[str, Any]:
        episodes_state: Dict[int, Dict[int, Dict[str, Any]]] = {}
        for env_id, env_store in self._episodes.items():
            env_state: Dict[int, Dict[str, Any]] = {}
            for episode_id, episode in env_store.items():
                env_state[int(episode_id)] = {
                    "frames": list(episode.frames),
                    "obs_entries": [
                        {
                            "obs": {
                                k: v for k, v in entry.obs.items()
                                if k != "_rgb_history"
                            },
                            "frame_end_idx": entry.frame_end_idx,
                            "behavior_frame_end_idx": entry.behavior_frame_end_idx,
                        }
                        for entry in episode.obs_entries
                    ],
                }
            episodes_state[int(env_id)] = env_state
        return {"episodes": episodes_state}

    def load_state_dict(self, state: Dict[str, Any]) -> None:
        self.reset()
        episodes_state = state.get("episodes", {}) if isinstance(state, dict) else {}
        for env_id, env_store in episodes_state.items():
            env_bucket: Dict[int, _EpisodeStore] = {}
            for episode_id, episode_state in env_store.items():
                obs_entries = [
                    _ObsEntry(
                        obs=dict(item.get("obs", {})),
                        frame_end_idx=item.get("frame_end_idx"),
                        behavior_frame_end_idx=item.get("behavior_frame_end_idx"),
                    )
                    for item in episode_state.get("obs_entries", [])
                ]
                env_bucket[int(episode_id)] = _EpisodeStore(
                    frames=list(episode_state.get("frames", [])),
                    obs_entries=obs_entries,
                )
            self._episodes[int(env_id)] = env_bucket

    def _get_episode(self, obs_ref: ObsRef) -> _EpisodeStore:
        env_store = self._episodes.get(int(obs_ref.env_id))
        if env_store is None:
            raise KeyError(
                "[EpisodeObsPool] Unknown env_id for obs_ref: "
                f"{obs_ref}"
            )
        episode = env_store.get(int(obs_ref.episode_id))
        if episode is None:
            raise KeyError(
                "[EpisodeObsPool] Unknown episode_id for obs_ref: "
                f"{obs_ref}"
            )
        return episode

    def _get_entry(self, obs_ref: ObsRef) -> _ObsEntry:
        episode = self._get_episode(obs_ref)
        try:
            return episode.obs_entries[int(obs_ref.obs_id)]
        except IndexError as exc:
            raise KeyError(
                "[EpisodeObsPool] Unknown obs_id for obs_ref: "
                f"{obs_ref}"
            ) from exc
