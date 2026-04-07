"""
Habitat ObjectNav environment wrapper for RL training.

Wraps a Habitat Env episode into an OpenAI Gym-style interface compatible
with the PPO trainer.  Replaces the stand-alone VLMN_Agent inference loop
with a step-by-step interface that exposes gradient-friendly inputs.

Key differences from eval (agent_vlmn.py):
  * No torch.inference_mode() – gradients can flow through model.generate()
  * Pending action list is exposed so callers can issue one primitive action
    at a time and collect rewards after each.
  * The MapManager update, reward calculation and observation packaging are
    all done inside ``step()``.
"""

from __future__ import annotations

import os
import re
import sys
import math
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np
import torch

# ---- workspace path setup -----------------------------------------------
# File: navid_ws/Uni-NaVid/rl/envs/nav_rl_env.py
# parents[0]=envs  parents[1]=rl  parents[2]=Uni-NaVid  parents[3]=navid_ws
_RL_ROOT = Path(__file__).resolve().parents[1]        # navid_ws/Uni-NaVid/rl
_NAVID_WS_ROOT = Path(__file__).resolve().parents[3]  # navid_ws
# vlfm is vendored locally at rl/vlfm/ – no need for external navid_ws/vlfm/
for _p in (_RL_ROOT, _NAVID_WS_ROOT):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from map_manager import MapManager                                   # type: ignore
from rewards.reward_calculator import RewardCalculator
from utils.video_recorder import EpisodeVideoRecorder               # type: ignore


class NavRLEnv:
    """Single-episode RL environment for ObjectNav with Uni-NaVid.

    Parameters
    ----------
    habitat_env : habitat.Env
        An already-constructed and configured Habitat environment.
    map_manager : MapManager
        Shared MapManager instance for value/obstacle maps.
    reward_calculator : RewardCalculator
        Reward calculator instance.
    max_steps : int
        Episode truncation limit (default 500).
    map_patch_size : int
        Size of the square local map patch (pixels) passed to the policy.
    """

    # Habitat discrete action indices match extract_result() in agent_vlmn.py
    ACTION_STOP = 0
    ACTION_FORWARD = 1
    ACTION_LEFT = 2
    ACTION_RIGHT = 3

    def __init__(
        self,
        habitat_env,
        map_manager: MapManager,
        reward_calculator: RewardCalculator,
        max_steps: int = 500,
        map_patch_size: int = 224,
    ) -> None:
        self._env = habitat_env
        self._map_manager = map_manager
        self._reward_calc = reward_calculator
        self.max_steps = max_steps
        self.map_patch_size = map_patch_size

        self._episode_id: Optional[str] = None
        self._step_count: int = 0
        self._done: bool = True
        self._last_obs: Optional[Dict] = None
        self._last_info: Optional[Dict] = None
        self._recorder: Optional[EpisodeVideoRecorder] = None
        self._goal_text: Optional[str] = None
        self._target_goal_ids: Tuple[int, ...] = tuple()
        self._target_goal_labels: Tuple[str, ...] = tuple()
        self._target_match_ids: Tuple[int, ...] = tuple()
        self._target_detection_mode: str = "id"
        self._scene_semantic_name_cache: Dict[str, Dict[int, str]] = {}
        self._target_visible_min_pixels: int = max(
            1,
            int(getattr(self._reward_calc, "target_visible_min_pixels", 32)),
        )
        self._target_viewpoint_detect_distance: float = float(
            getattr(self._reward_calc, "target_viewpoint_detect_distance", 1.5)
        )

    # ------------------------------------------------------------------
    # Gym-like interface
    # ------------------------------------------------------------------

    def set_global_step(self, step: int) -> None:
        """Forward the training global step to the reward calculator (ESDF warmup)."""
        self._reward_calc.set_global_step(step)

    def reset(self) -> Dict[str, Any]:
        """Reset the environment and return the initial observation dict."""
        obs = self._env.reset()
        episode = self._env.current_episode
        self._episode_id = getattr(episode, "episode_id", "unknown")
        self._step_count = 0
        self._done = False

        # Extract target object and reset maps + reward
        goal = (
            getattr(episode, "object_category", None)
            or getattr(episode, "goal_name", None)
            or "target object"
        )
        # Match eval wording used in run_objectnav.py
        self._goal_text = f"Search for the {goal} and stop close to the {goal}."
        self._target_goal_ids = self._extract_target_goal_ids(episode)
        self._target_goal_labels = self._extract_target_goal_labels(episode)
        self._target_detection_mode, self._target_match_ids = self._resolve_target_detection_mode(episode)
        self._map_manager.reset(target_object=goal)
        self._reward_calc.reset()

        # Update maps with initial observation
        self._map_manager.update_from_observation(
            obs.get("rgb"),
            obs.get("depth"),
            obs.get("gps"),
            obs.get("compass"),
        )

        self._last_obs = obs
        self._last_info = self._augment_info_with_target_state(self._env.get_metrics(), obs)
        return self._build_policy_obs(obs)

    def step(self, action_id: int) -> Tuple[Dict[str, Any], float, bool, Dict]:
        """Execute one primitive Habitat action.

        Parameters
        ----------
        action_id : int
            One of ACTION_STOP (0), ACTION_FORWARD (1), ACTION_LEFT (2),
            ACTION_RIGHT (3).

        Returns
        -------
        obs_dict : dict
            Observation dict (same format as reset()).
        reward : float
            Scalar reward signal.
        done : bool
        info : dict
            Habitat metrics + reward breakdown.
        """
        assert not self._done, "Environment already done; call reset() first."

        raw_obs = self._env.step({"action": action_id})
        info = self._augment_info_with_target_state(self._env.get_metrics(), raw_obs)
        self._step_count += 1

        # Update maps
        self._map_manager.update_from_observation(
            raw_obs.get("rgb"),
            raw_obs.get("depth"),
            raw_obs.get("gps"),
            raw_obs.get("compass"),
        )

        # Determine termination
        success = bool(info.get("success", False))
        timeout = self._step_count >= self.max_steps
        stopped = action_id == self.ACTION_STOP
        self._done = success or stopped or timeout

        # ------------------------------------------------------------------
        # Reward — use the GLOBAL value map and obstacle map directly,
        # exactly as vlfm queries them (sort_waypoints on global ValueMap).
        # robot_xy is cached by map_manager after every update_from_observation.
        # ------------------------------------------------------------------
        agent_xy = self._map_manager.robot_xy
        reward, breakdown = self._reward_calc.compute(
            value_map=self._map_manager._value_map,
            obstacle_map=self._map_manager._obstacle_map,
            agent_xy=agent_xy,
            done=self._done,
            info=info,
        )

        info.update(breakdown)
        info["step"] = self._step_count

        self._last_obs = raw_obs
        self._last_info = info

        policy_obs = self._build_policy_obs(raw_obs)

        # --- video recording ------------------------------------------------
        if self._recorder is not None:
            # Pass global maps for visualization (not used by the policy model).
            vm_viz = self._map_manager._value_map._value_map[..., 0].astype(np.float32)
            om = self._map_manager._obstacle_map
            occ = om._map.astype(np.float32)
            exp = getattr(om, "explored_area", np.zeros_like(occ)).astype(np.float32)
            nav = getattr(om, "_navigable_map", np.zeros_like(occ)).astype(np.float32)
            om_viz = np.stack([occ, exp, nav], axis=0)  # (3, H, W)
            self._recorder.add_frame(
                raw_obs.get("rgb"),
                vm_viz,
                om_viz,
                info,
                action_id,
            )
        # --------------------------------------------------------------------

        return policy_obs, reward, self._done, info

    @property
    def done(self) -> bool:
        return self._done

    # ------------------------------------------------------------------
    # Observation packaging
    # ------------------------------------------------------------------

    def _build_policy_obs(self, raw_obs: Dict) -> Dict[str, Any]:
        """Build the dict the policy model expects.

        Uni-NaVid only uses RGB (+ accumulated video history tracked inside
        the policy via ``_rgb_history``).  No map tensors are passed to the
        model.  The map manager state is used exclusively by the reward
        calculator and the video recorder.
        """
        instruction = (
            raw_obs.get("instruction", {}).get("text", "")
            if isinstance(raw_obs.get("instruction"), dict)
            else str(raw_obs.get("instruction", ""))
        )
        if not instruction:
            instruction = self._goal_text or ""
        return {
            "rgb": raw_obs.get("rgb"),          # HxWx3 uint8
            "depth": raw_obs.get("depth"),      # HxW float32 (available if needed)
            "gps": raw_obs.get("gps"),
            "compass": raw_obs.get("compass"),
            "instruction": instruction,
        }

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    def _get_agent_xy(self, obs: Dict) -> np.ndarray:
        """Extract agent (x,y) from GPS, matching vlfm HabitatMixin convention.

        Note: map_manager.robot_xy is the preferred source after each
        update_from_observation().  This helper is kept for the rare case
        where a caller needs the xy from a raw obs dict directly.

        vlfm._cache_observations: x, y = gps; camera_position = [x, -y, h]
        So robot_xy = [x, -y] where (x, y) are the Habitat episodic GPS values.
        """
        gps = obs.get("gps")
        if gps is None:
            return np.zeros(2, dtype=np.float64)
        gps_arr = np.asarray(gps).flatten()
        x = float(gps_arr[0])
        y = float(gps_arr[1]) if gps_arr.size > 1 else 0.0
        return np.array([x, -y], dtype=np.float64)

    def _extract_target_goal_ids(self, episode: Any) -> Tuple[int, ...]:
        goal_ids = set()
        for goal in getattr(episode, "goals", []) or []:
            object_id = getattr(goal, "object_id", None)
            if object_id is None:
                continue
            try:
                goal_ids.add(int(object_id))
            except (TypeError, ValueError):
                continue
        return tuple(sorted(goal_ids))

    def _extract_target_goal_labels(self, episode: Any) -> Tuple[str, ...]:
        goal_labels = set()
        episode_category = self._normalize_target_name(getattr(episode, "object_category", None))
        if episode_category:
            goal_labels.add(episode_category)

        for goal in getattr(episode, "goals", []) or []:
            for raw_name in (
                getattr(goal, "object_name", None),
                getattr(goal, "object_category", None),
            ):
                norm_name = self._normalize_target_name(raw_name)
                if norm_name:
                    goal_labels.add(norm_name)
        return tuple(sorted(goal_labels))

    @staticmethod
    def _normalize_target_name(raw_name: Any) -> str:
        if raw_name is None:
            return ""
        name = str(raw_name).strip().strip('"').lower()
        if not name:
            return ""
        name = re.sub(r"[_-]+", " ", name)
        name = re.sub(r"\s+\d+$", "", name)
        name = re.sub(r"\s+", " ", name)
        return name.strip()

    @staticmethod
    def _get_scene_semantic_txt_path(scene_id: Any) -> Optional[Path]:
        if scene_id is None:
            return None
        scene_path = Path(str(scene_id))
        candidates = []
        name = scene_path.name
        if name.endswith('.basis.glb'):
            candidates.append(scene_path.with_name(name.replace('.basis.glb', '.semantic.txt')))
        if name.endswith('.glb'):
            candidates.append(scene_path.with_name(name[:-4] + '.semantic.txt'))
        candidates.append(scene_path.with_suffix('.semantic.txt'))
        for candidate in candidates:
            if candidate.exists():
                return candidate
        return None

    def _load_scene_semantic_name_map(self, episode: Any) -> Dict[int, str]:
        semantic_txt = self._get_scene_semantic_txt_path(getattr(episode, 'scene_id', None))
        if semantic_txt is None:
            return {}

        cache_key = str(semantic_txt)
        cached = self._scene_semantic_name_cache.get(cache_key)
        if cached is not None:
            return cached

        semantic_name_map: Dict[int, str] = {}
        try:
            with semantic_txt.open('r', encoding='utf-8') as f:
                for raw_line in f:
                    line = raw_line.strip()
                    if not line or line.startswith('HM3D Semantic Annotations'):
                        continue
                    parts = line.split(',', 3)
                    if len(parts) < 3:
                        continue
                    try:
                        object_id = int(parts[0])
                    except ValueError:
                        continue
                    semantic_name = self._normalize_target_name(parts[2].strip().strip('"'))
                    if semantic_name:
                        semantic_name_map[object_id] = semantic_name
        except OSError:
            semantic_name_map = {}

        self._scene_semantic_name_cache[cache_key] = semantic_name_map
        return semantic_name_map

    def _resolve_target_detection_mode(self, episode: Any) -> Tuple[str, Tuple[int, ...]]:
        goal_name_to_ids = defaultdict(set)
        for goal in getattr(episode, 'goals', []) or []:
            object_id = getattr(goal, 'object_id', None)
            if object_id is None:
                continue
            try:
                object_id_int = int(object_id)
            except (TypeError, ValueError):
                continue
            goal_name = self._normalize_target_name(getattr(goal, 'object_name', None))
            if goal_name:
                goal_name_to_ids[goal_name].add(object_id_int)

        repeated_name_has_multiple_ids = any(
            len(object_ids) > 1 for object_ids in goal_name_to_ids.values()
        )

        scene_semantic_name_map = self._load_scene_semantic_name_map(episode)
        name_matched_ids = tuple(
            sorted(
                object_id
                for object_id, semantic_name in scene_semantic_name_map.items()
                if semantic_name in set(self._target_goal_labels)
            )
        )

        if repeated_name_has_multiple_ids and len(name_matched_ids) > 0:
            return 'name', name_matched_ids
        if len(self._target_goal_ids) > 0:
            return 'id', self._target_goal_ids
        if len(name_matched_ids) > 0:
            return 'name', name_matched_ids
        return 'id', tuple()

    def _augment_info_with_target_state(self, info: Dict[str, Any], raw_obs: Dict[str, Any]) -> Dict[str, Any]:
        info_dict = dict(info)
        visible_pixels = 0
        semantic_target_detected = False
        distance_target_detected = False
        semantic_id_visible_pixels = 0
        semantic_name_visible_pixels = 0

        semantic = raw_obs.get("semantic", None)
        if semantic is not None:
            semantic_arr = np.asarray(semantic)
            if semantic_arr.ndim == 3 and semantic_arr.shape[-1] == 1:
                semantic_arr = semantic_arr[..., 0]
            semantic_arr = semantic_arr.astype(np.int64, copy=False)

            if len(self._target_goal_ids) > 0:
                semantic_id_visible_pixels = int(
                    np.isin(semantic_arr, np.asarray(self._target_goal_ids, dtype=np.int64)).sum()
                )
            if len(self._target_match_ids) > 0:
                semantic_name_visible_pixels = int(
                    np.isin(semantic_arr, np.asarray(self._target_match_ids, dtype=np.int64)).sum()
                )

            visible_pixels = (
                semantic_name_visible_pixels
                if self._target_detection_mode == 'name'
                else semantic_id_visible_pixels
            )
            semantic_target_detected = visible_pixels >= self._target_visible_min_pixels

        distance_to_goal = info_dict.get("distance_to_goal", None)
        try:
            distance_target_detected = (
                float(distance_to_goal) <= self._target_viewpoint_detect_distance
            )
        except (TypeError, ValueError):
            distance_target_detected = False

        target_detected = semantic_target_detected or distance_target_detected
        semantic_source = f'semantic_{self._target_detection_mode}'
        if semantic_target_detected and distance_target_detected:
            target_detected_source = f'{semantic_source}+distance'
        elif semantic_target_detected:
            target_detected_source = semantic_source
        elif distance_target_detected:
            target_detected_source = 'distance'
        else:
            target_detected_source = 'none'

        info_dict["target_detected"] = bool(target_detected)
        info_dict["target_detected_source"] = target_detected_source
        info_dict["target_detection_mode"] = self._target_detection_mode
        info_dict["semantic_target_detected"] = bool(semantic_target_detected)
        info_dict["distance_target_detected"] = bool(distance_target_detected)
        info_dict["target_visible_pixels"] = int(visible_pixels)
        info_dict["target_visible_pixels_by_id"] = int(semantic_id_visible_pixels)
        info_dict["target_visible_pixels_by_name"] = int(semantic_name_visible_pixels)
        info_dict["target_goal_count"] = int(len(self._target_goal_ids))
        info_dict["target_match_id_count"] = int(len(self._target_match_ids))
        return info_dict

    # ------------------------------------------------------------------
    # Video recording
    # ------------------------------------------------------------------

    def start_recording(self, output_path: str, fps: int = 5,
                        frame_width: int = 960, frame_height: int = 480) -> None:
        """Begin recording frames for the current episode."""
        if self._recorder is not None:
            # Discard any previous unflushed recorder
            self._recorder.close()
        self._recorder = EpisodeVideoRecorder(
            output_path, fps=fps, frame_width=frame_width, frame_height=frame_height
        )

    def stop_recording(self) -> str:
        """Flush all buffered frames through ffmpeg and return the saved path."""
        if self._recorder is None:
            return ""
        saved = self._recorder.close()
        self._recorder = None
        return saved

    def get_map_state(self) -> Dict[str, np.ndarray]:
        """Return the raw global map arrays (useful for logging/debugging)."""
        mm = self._map_manager
        om = mm._obstacle_map
        vm = mm._value_map
        state: Dict[str, np.ndarray] = {
            "occupancy": om._map.astype(np.float32),
            "explored": om.explored_area.astype(np.float32),
            "navigable": om._navigable_map.astype(np.float32),
            # ValueMap stores the scored data in ._value_map (H, W, C)
            "value": vm._value_map[..., 0].astype(np.float32),
        }
        return state
