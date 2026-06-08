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
import logging
import heapq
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

logger = logging.getLogger(__name__)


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
        self._scene_id: Optional[str] = None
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
        self._warned_frontier_euclidean_fallback: bool = False
        self._logged_frontier_geodesic_debug: bool = False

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
        self._scene_id = getattr(episode, "scene_id", "unknown")
        self._step_count = 0
        self._done = False
        self._warned_frontier_euclidean_fallback = False
        self._logged_frontier_geodesic_debug = False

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
        self._last_info = self._augment_info_with_frontier_state(self._last_info)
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

        prev_sim_agent_pos = self._get_sim_agent_position(self._resolve_sim())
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
        info = self._augment_info_with_frontier_state(info, prev_agent_pos=prev_sim_agent_pos)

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
        task_reward, costs, breakdown = self._reward_calc.compute(
            value_map=self._map_manager._value_map,
            obstacle_map=self._map_manager._obstacle_map,
            agent_xy=agent_xy,
            done=self._done,
            info=info,
        )

        info.update(costs)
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

        return policy_obs, task_reward, self._done, info

    @property
    def done(self) -> bool:
        return self._done

    def close(self) -> None:
        if self._recorder is not None:
            try:
                self._recorder.close()
            finally:
                self._recorder = None
        close_fn = getattr(self._env, "close", None)
        if callable(close_fn):
            close_fn()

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
        target_detected = semantic_target_detected
        semantic_source = f'semantic_{self._target_detection_mode}'
        if semantic_target_detected:
            target_detected_source = semantic_source
        else:
            target_detected_source = 'none'

        info_dict["target_detected"] = bool(target_detected)
        info_dict["target_detected_source"] = target_detected_source
        info_dict["target_detection_mode"] = self._target_detection_mode
        info_dict["semantic_target_detected"] = bool(semantic_target_detected)
        info_dict["distance_target_detected"] = False
        info_dict["target_visible_pixels"] = int(visible_pixels)
        info_dict["target_visible_pixels_by_id"] = int(semantic_id_visible_pixels)
        info_dict["target_visible_pixels_by_name"] = int(semantic_name_visible_pixels)
        info_dict["target_goal_count"] = int(len(self._target_goal_ids))
        info_dict["target_match_id_count"] = int(len(self._target_match_ids))
        info_dict["goal_geodesic_distance"] = distance_to_goal
        return info_dict

    def _compute_frontier_geodesic_distances(
        self,
        frontiers: np.ndarray,
        start_pos: Optional[np.ndarray] = None,
    ) -> Tuple[np.ndarray, str]:
        robot_xy_vec = self._resolve_frontier_start_xy(start_pos)
        robot_xy = robot_xy_vec.reshape(1, 2)
        euclidean = np.linalg.norm(frontiers - robot_xy, axis=1).astype(np.float32)

        grid_distances = self._compute_frontier_grid_distances(frontiers, robot_xy_vec)
        if grid_distances is not None and np.any(np.isfinite(grid_distances)):
            success_mask = np.isfinite(grid_distances)
            if np.all(success_mask):
                return grid_distances, "grid_geodesic"

            mixed = euclidean.copy()
            mixed[success_mask] = grid_distances[success_mask]
            if not self._warned_frontier_euclidean_fallback:
                scene_id = self._scene_id or "unknown_scene"
                episode_id = self._episode_id or "unknown_episode"
                logger.warning(
                    "[NavRLEnv] Frontier grid geodesic partially unavailable; using euclidean fallback for %d/%d frontiers "
                    "(scene=%s, episode=%s).",
                    int(np.count_nonzero(~success_mask)),
                    len(frontiers),
                    scene_id,
                    episode_id,
                )
                self._warned_frontier_euclidean_fallback = True
            return mixed, "mixed_grid_euclidean"

        if not self._warned_frontier_euclidean_fallback:
            scene_id = self._scene_id or "unknown_scene"
            episode_id = self._episode_id or "unknown_episode"
            logger.warning(
                "[NavRLEnv] Frontier grid geodesic unavailable; falling back to euclidean distance "
                "(scene=%s, episode=%s, frontier_count=%d).",
                scene_id,
                episode_id,
                len(frontiers),
            )
            self._warned_frontier_euclidean_fallback = True
        return euclidean, "euclidean"

    def _resolve_frontier_start_xy(self, start_pos: Optional[np.ndarray]) -> np.ndarray:
        if start_pos is None:
            return np.asarray(self._map_manager.robot_xy, dtype=np.float32).reshape(2)

        start = np.asarray(start_pos, dtype=np.float32).reshape(-1)
        if start.size >= 3:
            return np.asarray([start[0], -start[2]], dtype=np.float32)
        if start.size >= 2:
            return start[:2].astype(np.float32)
        return np.asarray(self._map_manager.robot_xy, dtype=np.float32).reshape(2)

    def _compute_frontier_grid_distances(
        self,
        frontiers: np.ndarray,
        start_xy: np.ndarray,
    ) -> Optional[np.ndarray]:
        obstacle_map = getattr(self._map_manager, "_obstacle_map", None)
        if obstacle_map is None:
            return None

        navigable = getattr(obstacle_map, "_navigable_map", None)
        explored = getattr(obstacle_map, "explored_area", None)
        if navigable is None or explored is None:
            return None

        traversable = np.logical_and(
            np.asarray(navigable, dtype=bool),
            np.asarray(explored, dtype=bool),
        )
        if traversable.ndim != 2 or not np.any(traversable):
            return None

        start_px = obstacle_map._xy_to_px(np.asarray(start_xy, dtype=np.float32).reshape(1, 2))[0]
        start_rc = self._px_to_row_col(start_px, traversable.shape)
        start_cell = self._snap_to_traversable_cell(traversable, start_rc)
        if start_cell is None:
            return None

        frontier_pxs = obstacle_map._xy_to_px(np.asarray(frontiers, dtype=np.float32).reshape(-1, 2))
        frontier_cells = [
            self._snap_to_traversable_cell(traversable, self._px_to_row_col(px, traversable.shape))
            for px in frontier_pxs
        ]
        if not any(cell is not None for cell in frontier_cells):
            return None

        pending_goals = {cell for cell in frontier_cells if cell is not None}
        distances = self._dijkstra_grid_distances(
            traversable=traversable,
            start_cell=start_cell,
            pending_goals=pending_goals,
            meters_per_cell=1.0 / float(obstacle_map.pixels_per_meter),
        )
        out = np.full((len(frontiers),), np.inf, dtype=np.float32)
        for idx, cell in enumerate(frontier_cells):
            if cell is None:
                continue
            dist = distances[cell]
            if np.isfinite(dist):
                out[idx] = np.float32(dist)
        return out

    def _px_to_row_col(self, px: np.ndarray, shape: Tuple[int, int]) -> Tuple[int, int]:
        col = int(np.clip(int(px[0]), 0, shape[1] - 1))
        row = int(np.clip(int(px[1]), 0, shape[0] - 1))
        return row, col

    def _snap_to_traversable_cell(
        self,
        traversable: np.ndarray,
        cell: Tuple[int, int],
        max_radius: int = 12,
    ) -> Optional[Tuple[int, int]]:
        row, col = cell
        h, w = traversable.shape
        if 0 <= row < h and 0 <= col < w and traversable[row, col]:
            return cell

        for radius in range(1, max_radius + 1):
            row_min = max(0, row - radius)
            row_max = min(h, row + radius + 1)
            col_min = max(0, col - radius)
            col_max = min(w, col + radius + 1)
            window = traversable[row_min:row_max, col_min:col_max]
            candidates = np.argwhere(window)
            if candidates.size == 0:
                continue
            candidates[:, 0] += row_min
            candidates[:, 1] += col_min
            deltas = candidates - np.asarray([[row, col]])
            best_idx = int(np.argmin(np.sum(deltas * deltas, axis=1)))
            best = candidates[best_idx]
            return int(best[0]), int(best[1])
        return None

    def _dijkstra_grid_distances(
        self,
        *,
        traversable: np.ndarray,
        start_cell: Tuple[int, int],
        pending_goals: set[Tuple[int, int]],
        meters_per_cell: float,
    ) -> np.ndarray:
        h, w = traversable.shape
        distances = np.full((h, w), np.inf, dtype=np.float32)
        start_row, start_col = start_cell
        distances[start_row, start_col] = 0.0
        heap: List[Tuple[float, int, int]] = [(0.0, start_row, start_col)]
        remaining = set(pending_goals)
        neighbor_offsets = (
            (-1, 0, meters_per_cell),
            (1, 0, meters_per_cell),
            (0, -1, meters_per_cell),
            (0, 1, meters_per_cell),
            (-1, -1, math.sqrt(2.0) * meters_per_cell),
            (-1, 1, math.sqrt(2.0) * meters_per_cell),
            (1, -1, math.sqrt(2.0) * meters_per_cell),
            (1, 1, math.sqrt(2.0) * meters_per_cell),
        )

        while heap and remaining:
            curr_dist, row, col = heapq.heappop(heap)
            if curr_dist > float(distances[row, col]):
                continue
            remaining.discard((row, col))

            for d_row, d_col, step_cost in neighbor_offsets:
                nxt_row = row + d_row
                nxt_col = col + d_col
                if nxt_row < 0 or nxt_row >= h or nxt_col < 0 or nxt_col >= w:
                    continue
                if not traversable[nxt_row, nxt_col]:
                    continue
                new_dist = curr_dist + step_cost
                if new_dist >= float(distances[nxt_row, nxt_col]):
                    continue
                distances[nxt_row, nxt_col] = new_dist
                heapq.heappush(heap, (new_dist, nxt_row, nxt_col))
        return distances

    def _resolve_sim(self) -> Optional[Any]:
        candidates = [
            self._env,
            getattr(self._env, "habitat_env", None),
            getattr(self._env, "_env", None),
        ]
        for candidate in candidates:
            if candidate is None:
                continue
            for attr_name in ("sim", "_sim"):
                sim = getattr(candidate, attr_name, None)
                if sim is not None:
                    return sim
        return None

    def _try_sim_geodesic_distances(
        self,
        sim: Any,
        frontiers: np.ndarray,
        start_pos: Optional[np.ndarray] = None,
    ) -> Optional[np.ndarray]:
        query_start_pos = start_pos
        if query_start_pos is None:
            query_start_pos = self._get_sim_agent_position(sim)
        if query_start_pos is None or query_start_pos.size < 3:
            return None

        goal_positions = self._frontiers_to_sim_positions(frontiers, query_start_pos)
        if goal_positions is None:
            return None

        distances = np.full((len(frontiers),), np.inf, dtype=np.float32)

        pathfinder = getattr(sim, "pathfinder", None)
        if pathfinder is None:
            pathfinder = getattr(sim, "_pathfinder", None)
        if pathfinder is None:
            return None

        try:
            import habitat_sim  # type: ignore
        except Exception:
            return None

        if not hasattr(pathfinder, "find_path"):
            return None

        start_query = self._maybe_snap_point(pathfinder, query_start_pos)
        if start_query is None:
            start_query = query_start_pos

        failed_indices: List[int] = []
        for idx, goal_pos in enumerate(goal_positions):
            goal_query = self._maybe_snap_point(pathfinder, goal_pos)
            if goal_query is None:
                goal_query = goal_pos
            try:
                shortest_path = habitat_sim.ShortestPath()
                shortest_path.requested_start = start_query
                shortest_path.requested_end = goal_query
                found = pathfinder.find_path(shortest_path)
            except Exception:
                failed_indices.append(idx)
                continue
            if found:
                dist = self._safe_distance(getattr(shortest_path, "geodesic_distance", None))
                if dist is not None:
                    distances[idx] = dist
                    continue
            failed_indices.append(idx)

        if failed_indices:
            self._log_frontier_geodesic_debug(
                pathfinder=pathfinder,
                start_pos=query_start_pos,
                frontiers=frontiers,
                goal_positions=goal_positions,
                sample_indices=failed_indices,
                success_count=int(np.count_nonzero(np.isfinite(distances))),
            )

        if np.any(np.isfinite(distances)):
            return distances
        return None

    def _get_sim_agent_position(self, sim: Any) -> Optional[np.ndarray]:
        get_agent_state = getattr(sim, "get_agent_state", None)
        if callable(get_agent_state):
            try:
                state = get_agent_state()
                pos = getattr(state, "position", None)
                if pos is not None:
                    return np.asarray(pos, dtype=np.float32).reshape(-1)
            except Exception:
                pass

        agents = getattr(sim, "agents", None)
        if agents:
            try:
                state = agents[0].state
                pos = getattr(state, "position", None)
                if pos is not None:
                    return np.asarray(pos, dtype=np.float32).reshape(-1)
            except Exception:
                pass

        return None

    def _frontiers_to_sim_positions(
        self,
        frontiers: np.ndarray,
        start_pos: np.ndarray,
    ) -> Optional[np.ndarray]:
        if frontiers.size == 0 or start_pos.size < 3:
            return None
        agent_height = float(start_pos[1])
        return np.stack(
            [
                frontiers[:, 0],
                np.full((len(frontiers),), agent_height, dtype=np.float32),
                -frontiers[:, 1],
            ],
            axis=1,
        ).astype(np.float32)

    def _log_frontier_geodesic_debug(
        self,
        *,
        pathfinder: Any,
        start_pos: np.ndarray,
        frontiers: np.ndarray,
        goal_positions: np.ndarray,
        sample_indices: Optional[List[int]] = None,
        success_count: Optional[int] = None,
    ) -> None:
        if self._logged_frontier_geodesic_debug:
            return

        self._logged_frontier_geodesic_debug = True

        start_snap = self._maybe_snap_point(pathfinder, start_pos)
        start_nav = self._maybe_is_navigable(pathfinder, start_pos)
        start_snap_nav = self._maybe_is_navigable(pathfinder, start_snap)
        start_island = self._maybe_get_island(pathfinder, start_pos)
        start_snap_island = self._maybe_get_island(pathfinder, start_snap)

        scene_id = self._scene_id or "unknown_scene"
        episode_id = self._episode_id or "unknown_episode"
        logger.warning(
            "[NavRLEnv][geodesic-debug] scene=%s episode=%s frontier_count=%d success_count=%s start=%s "
            "start_snap=%s start_nav=%s start_snap_nav=%s start_island=%s start_snap_island=%s",
            scene_id,
            episode_id,
            len(frontiers),
            "unknown" if success_count is None else success_count,
            self._fmt_vec(start_pos),
            self._fmt_vec(start_snap),
            start_nav,
            start_snap_nav,
            start_island,
            start_snap_island,
        )

        sample_source = sample_indices if sample_indices is not None and len(sample_indices) > 0 else list(range(len(frontiers)))
        for idx in sample_source[:3]:
            frontier_xy = frontiers[idx]
            goal_pos = goal_positions[idx]
            goal_snap = self._maybe_snap_point(pathfinder, goal_pos)
            goal_nav = self._maybe_is_navigable(pathfinder, goal_pos)
            goal_snap_nav = self._maybe_is_navigable(pathfinder, goal_snap)
            goal_island = self._maybe_get_island(pathfinder, goal_pos)
            goal_snap_island = self._maybe_get_island(pathfinder, goal_snap)
            direct_found, direct_dist = self._try_shortest_path(pathfinder, start_pos, goal_pos)
            snapped_found, snapped_dist = self._try_shortest_path(
                pathfinder,
                start_snap if start_snap is not None else start_pos,
                goal_snap if goal_snap is not None else goal_pos,
            )

            logger.warning(
                "[NavRLEnv][geodesic-debug][sample %d] frontier_xy=%s goal=%s goal_snap=%s "
                "goal_nav=%s goal_snap_nav=%s goal_island=%s goal_snap_island=%s "
                "direct_found=%s direct_dist=%s snapped_found=%s snapped_dist=%s",
                idx,
                self._fmt_vec(frontier_xy),
                self._fmt_vec(goal_pos),
                self._fmt_vec(goal_snap),
                goal_nav,
                goal_snap_nav,
                goal_island,
                goal_snap_island,
                direct_found,
                direct_dist,
                snapped_found,
                snapped_dist,
            )

    def _try_shortest_path(
        self,
        pathfinder: Any,
        start_pos: Optional[np.ndarray],
        goal_pos: Optional[np.ndarray],
    ) -> Tuple[Optional[bool], Optional[float]]:
        if start_pos is None or goal_pos is None:
            return None, None
        if not np.all(np.isfinite(np.asarray(start_pos))) or not np.all(np.isfinite(np.asarray(goal_pos))):
            return None, None
        try:
            import habitat_sim  # type: ignore
            shortest_path = habitat_sim.ShortestPath()
            shortest_path.requested_start = start_pos
            shortest_path.requested_end = goal_pos
            found = bool(pathfinder.find_path(shortest_path))
            distance = self._safe_distance(getattr(shortest_path, "geodesic_distance", None))
            return found, distance
        except Exception:
            return None, None

    def _maybe_snap_point(
        self,
        pathfinder: Any,
        point: Optional[np.ndarray],
    ) -> Optional[np.ndarray]:
        if point is None or not hasattr(pathfinder, "snap_point"):
            return None
        try:
            snapped = np.asarray(pathfinder.snap_point(point), dtype=np.float32).reshape(-1)
        except Exception:
            return None
        if snapped.size == 0 or not np.all(np.isfinite(snapped)):
            return None
        return snapped

    def _maybe_is_navigable(
        self,
        pathfinder: Any,
        point: Optional[np.ndarray],
    ) -> Optional[bool]:
        if point is None or not hasattr(pathfinder, "is_navigable"):
            return None
        try:
            return bool(pathfinder.is_navigable(point))
        except Exception:
            return None

    def _maybe_get_island(
        self,
        pathfinder: Any,
        point: Optional[np.ndarray],
    ) -> Optional[int]:
        if point is None or not hasattr(pathfinder, "get_island"):
            return None
        try:
            return int(pathfinder.get_island(point))
        except Exception:
            return None

    @staticmethod
    def _fmt_vec(value: Optional[np.ndarray]) -> str:
        if value is None:
            return "None"
        arr = np.asarray(value, dtype=np.float32).reshape(-1)
        if arr.size == 0 or not np.all(np.isfinite(arr)):
            return f"invalid({arr.tolist()})"
        return np.array2string(arr, precision=3, suppress_small=True)

    @staticmethod
    def _safe_distance(value: Any) -> Optional[float]:
        if isinstance(value, (list, tuple, np.ndarray)):
            arr = np.asarray(value, dtype=np.float32).reshape(-1)
            if arr.size != 1:
                return None
            value = float(arr[0])
        try:
            distance = float(value)
        except (TypeError, ValueError):
            return None
        if not np.isfinite(distance):
            return None
        return distance

    def _augment_info_with_frontier_state(
        self,
        info: Dict[str, Any],
        prev_agent_pos: Optional[np.ndarray] = None,
    ) -> Dict[str, Any]:
        info_dict = dict(info)
        raw_frontiers = getattr(self._map_manager._obstacle_map, "frontiers", None)
        if raw_frontiers is None:
            info_dict["frontier_geodesic_distances"] = []
            info_dict["frontier_prev_geodesic_distances"] = []
            info_dict["frontier_distance_type"] = "none"
            return info_dict

        frontiers = np.asarray(raw_frontiers, dtype=np.float32)
        if frontiers.size == 0:
            info_dict["frontier_geodesic_distances"] = []
            info_dict["frontier_prev_geodesic_distances"] = []
            info_dict["frontier_distance_type"] = "none"
            return info_dict

        frontiers = frontiers.reshape(-1, 2)
        distances, distance_type = self._compute_frontier_geodesic_distances(frontiers)
        prev_distances = np.asarray([], dtype=np.float32)
        if prev_agent_pos is not None:
            prev_distances, _ = self._compute_frontier_geodesic_distances(frontiers, start_pos=prev_agent_pos)
        info_dict["frontier_geodesic_distances"] = distances.astype(np.float32).tolist()
        info_dict["frontier_prev_geodesic_distances"] = prev_distances.astype(np.float32).tolist()
        info_dict["frontier_distance_type"] = distance_type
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
