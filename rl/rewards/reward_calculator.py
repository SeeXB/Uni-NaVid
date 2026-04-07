from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence, Tuple

import sys
from pathlib import Path

import numpy as np

_RL_ROOT = Path(__file__).resolve().parents[1]
if str(_RL_ROOT) not in sys.path:
    sys.path.insert(0, str(_RL_ROOT))

from maps.esdf_map_2d import ESDFMap2D  # type: ignore


class RewardCalculator:
    """Stateful per-episode reward calculator.

    Exploration reward follows an ApexNav-style frontier-selection rule:
    semantic guidance is used only when frontier semantic values are clearly
    separable; otherwise the agent is rewarded for moving toward the closest
    frontier. Once the target is detected, reward switches to a sticky target
    navigation phase and uses dense progress toward the target view points.
    """

    def __init__(
        self,
        # ---- frontier shaping ---------------------------------------
        frontier_w: float = 1.0,
        frontier_scale: float = 2.0,
        frontier_clip: float = 0.6,
        frontier_value_radius_m: float = 0.5,
        frontier_sigma_threshold: float = 0.015,
        frontier_max_to_mean_threshold: float = 1.10,
        frontier_max_to_mean_percentage: float = 0.90,

        # ---- target shaping -----------------------------------------
        target_w: float = 1.0,
        target_scale: float = 3.0,
        target_clip: float = 0.8,
        target_visible_min_pixels: int = 32,
        target_viewpoint_detect_distance: float = 1.5,

        # ---- ESDF (static weight) -----------------------------------
        esdf_safety_margin: float = 0.2,
        esdf_collision_penalty: float = -1.0,
        esdf_clearance_bonus: float = 0.0,
        esdf_weight: float = 0.15,
        esdf_map_resolution: float = 0.05,
        esdf_map_size: float = 20.0,
        esdf_inflation: float = 0.1,

        # ---- terminal -----------------------------------------------
        success_reward: float = 10.0,
        failure_penalty: float = -8.0,

        # ---- per-step cost ------------------------------------------
        step_penalty: float = -0.01,
        **legacy_kwargs: Any,
    ) -> None:
        self._validate_legacy_kwargs(legacy_kwargs)

        self.frontier_w = frontier_w
        self.frontier_scale = frontier_scale
        self.frontier_clip = frontier_clip
        self.frontier_value_radius_m = frontier_value_radius_m
        self.frontier_sigma_threshold = frontier_sigma_threshold
        self.frontier_max_to_mean_threshold = frontier_max_to_mean_threshold
        self.frontier_max_to_mean_percentage = frontier_max_to_mean_percentage

        self.target_w = target_w
        self.target_scale = target_scale
        self.target_clip = target_clip
        self.target_visible_min_pixels = int(target_visible_min_pixels)
        self.target_viewpoint_detect_distance = target_viewpoint_detect_distance

        self.esdf_safety_margin = esdf_safety_margin
        self.esdf_collision_penalty = esdf_collision_penalty
        self.esdf_clearance_bonus = esdf_clearance_bonus
        self.esdf_weight = esdf_weight
        self.success_reward = success_reward
        self.failure_penalty = failure_penalty
        self.step_penalty = step_penalty

        self._esdf = ESDFMap2D(
            resolution=esdf_map_resolution,
            map_size_x=esdf_map_size,
            map_size_y=esdf_map_size,
            inflation=esdf_inflation,
            signed=False,
        )

        self._prev_agent_xy: Optional[np.ndarray] = None
        self._prev_distance_to_goal: Optional[float] = None
        self._target_phase_active: bool = False

    # ------------------------------------------------------------------
    # Lifecycle
    # ------------------------------------------------------------------

    def reset(self) -> None:
        """Call at the start of every new episode."""
        self._prev_agent_xy = None
        self._prev_distance_to_goal = None
        self._target_phase_active = False
        self._esdf.reset()

    def set_global_step(self, step: int) -> None:
        """No-op. Kept for trainer API compatibility."""

    # ------------------------------------------------------------------
    # Main interface
    # ------------------------------------------------------------------

    def compute(
        self,
        *,
        value_map,
        obstacle_map,
        agent_xy: np.ndarray,
        done: bool,
        info: Dict[str, Any],
    ) -> Tuple[float, Dict[str, Any]]:
        """Compute the reward for one step."""
        agent_xy_arr = np.asarray(agent_xy, dtype=np.float64).reshape(2)
        self._esdf.update_from_obstacle_map(obstacle_map)

        best_frontier, frontier_meta = self.select_best_frontier(
            value_map=value_map,
            obstacle_map=obstacle_map,
            agent_xy=agent_xy_arr,
        )
        value_max = self._get_global_value_max(value_map)

        distance_to_goal = self._safe_float(info.get("distance_to_goal", None))
        target_detected = bool(info.get("target_detected", False))
        if target_detected:
            self._target_phase_active = True

        r_frontier = 0.0
        if not self._target_phase_active:
            r_frontier = self.frontier_w * self._frontier_reward(best_frontier, agent_xy_arr)

        r_target = 0.0
        if self._target_phase_active:
            r_target = self.target_w * self._target_reward(distance_to_goal)

        r_esdf = self._esdf_reward(agent_xy_arr)

        r_success = 0.0
        if done:
            success = bool(info.get("success", False))
            r_success = self.success_reward if success else self.failure_penalty

        r_step = self.step_penalty
        total = r_frontier + r_target + r_esdf + r_success + r_step

        if distance_to_goal is not None:
            self._prev_distance_to_goal = distance_to_goal
        self._prev_agent_xy = agent_xy_arr.copy()

        breakdown: Dict[str, Any] = {
            "r_frontier": r_frontier,
            "r_target": r_target,
            "r_esdf": r_esdf,
            "r_success": r_success,
            "r_step": r_step,
            "r_total": total,
            "value_max": value_max,
            "target_phase_active": self._target_phase_active,
            **frontier_meta,
        }
        return total, breakdown

    # ------------------------------------------------------------------
    # Frontier selection
    # ------------------------------------------------------------------

    def select_best_frontier(
        self,
        *,
        value_map,
        obstacle_map,
        agent_xy: np.ndarray,
    ) -> Tuple[Optional[np.ndarray], Dict[str, Any]]:
        """Select the current best frontier using ApexNav-style switching.

        When frontier semantic scores have both sufficiently large variance and
        max-to-mean ratio, we enter semantic-guided mode and keep only the high
        semantic subset. In this RL reward setting we approximate ApexNav's TSP
        first hop by choosing the nearest frontier inside that high-value subset.
        Otherwise we fall back to the closest frontier over all candidates.
        """
        meta: Dict[str, Any] = {
            "frontier_mode": "none",
            "frontier_count": 0,
            "semantic_frontier_count": 0,
            "frontier_mean_value": 0.0,
            "frontier_std_value": 0.0,
            "frontier_max_to_mean": 1.0,
            "best_frontier_value": 0.0,
            "best_frontier_dist": 0.0,
        }

        raw_frontiers = getattr(obstacle_map, "frontiers", None)
        if raw_frontiers is None:
            return None, meta

        frontiers = np.asarray(raw_frontiers, dtype=np.float32)
        if frontiers.size == 0:
            return None, meta

        frontiers = frontiers.reshape(-1, 2)
        meta["frontier_count"] = int(len(frontiers))

        sorted_frontiers, sorted_scores = self._sort_frontiers_by_value(value_map, frontiers)
        if len(sorted_frontiers) == 0:
            return None, meta

        mean_value = float(sorted_scores.mean()) if sorted_scores.size > 0 else 0.0
        std_value = float(sorted_scores.std()) if sorted_scores.size > 0 else 0.0
        max_value = float(sorted_scores.max()) if sorted_scores.size > 0 else 0.0
        max_to_mean = max_value / mean_value if mean_value > 1e-6 else 1.0

        meta["frontier_mean_value"] = mean_value
        meta["frontier_std_value"] = std_value
        meta["frontier_max_to_mean"] = max_to_mean

        semantic_mode = (
            mean_value > 1e-6
            and std_value > self.frontier_sigma_threshold
            and max_to_mean > self.frontier_max_to_mean_threshold
        )

        candidates = sorted_frontiers
        candidate_scores = sorted_scores
        mode = "geometry_prior"

        if semantic_mode:
            ratio_threshold = max(
                self.frontier_max_to_mean_threshold,
                self.frontier_max_to_mean_percentage * max_to_mean,
            )
            score_ratios = sorted_scores / max(mean_value, 1e-6)
            high_mask = score_ratios >= ratio_threshold
            if np.any(high_mask):
                candidates = sorted_frontiers[high_mask]
                candidate_scores = sorted_scores[high_mask]
                mode = "semantic_guided"

        meta["semantic_frontier_count"] = int(len(candidates)) if mode == "semantic_guided" else 0
        meta["frontier_mode"] = mode

        dists = np.linalg.norm(candidates - agent_xy.reshape(1, 2), axis=1)
        order = np.lexsort((-candidate_scores, dists))
        best_idx = int(order[0])

        best_frontier = candidates[best_idx].astype(np.float32)
        meta["best_frontier_value"] = float(candidate_scores[best_idx])
        meta["best_frontier_dist"] = float(dists[best_idx])
        return best_frontier, meta

    # ------------------------------------------------------------------
    # Reward components
    # ------------------------------------------------------------------

    def _frontier_reward(
        self,
        best_frontier: Optional[np.ndarray],
        agent_xy: np.ndarray,
    ) -> float:
        if best_frontier is None or self._prev_agent_xy is None:
            return 0.0

        prev_dist = float(np.linalg.norm(self._prev_agent_xy - best_frontier))
        curr_dist = float(np.linalg.norm(agent_xy - best_frontier))
        progress = prev_dist - curr_dist
        reward = self.frontier_scale * progress
        return float(np.clip(reward, -self.frontier_clip, self.frontier_clip))

    def _target_reward(self, distance_to_goal: Optional[float]) -> float:
        if distance_to_goal is None or self._prev_distance_to_goal is None:
            return 0.0

        progress = self._prev_distance_to_goal - distance_to_goal
        reward = self.target_scale * progress
        return float(np.clip(reward, -self.target_clip, self.target_clip))

    def _esdf_reward(self, agent_xy: np.ndarray) -> float:
        """Static ESDF collision penalty."""
        if self.esdf_weight < 1e-9:
            return 0.0

        xy = np.atleast_2d(agent_xy).astype(np.float64)
        dist = float(self._esdf.get_distance(xy)[0])

        if dist < self.esdf_safety_margin:
            severity = 1.0 - dist / max(self.esdf_safety_margin, 1e-6)
            return self.esdf_weight * self.esdf_collision_penalty * severity

        if self.esdf_clearance_bonus > 0.0 and dist > self.esdf_safety_margin * 2:
            return self.esdf_weight * self.esdf_clearance_bonus

        return 0.0

    # ------------------------------------------------------------------
    # Value-map helpers
    # ------------------------------------------------------------------

    def _sort_frontiers_by_value(
        self,
        value_map,
        frontiers: np.ndarray,
    ) -> Tuple[np.ndarray, np.ndarray]:
        try:
            raw = getattr(value_map, "_value_map", None)
            value_channels = 1
            if raw is not None:
                raw_arr = np.asarray(raw)
                if raw_arr.ndim == 3:
                    value_channels = int(raw_arr.shape[-1])

            if value_channels > 1:
                sorted_frontiers, sorted_values = value_map.sort_waypoints(
                    frontiers,
                    self.frontier_value_radius_m,
                    reduce_fn=self._reduce_values,
                )
            else:
                sorted_frontiers, sorted_values = value_map.sort_waypoints(
                    frontiers,
                    self.frontier_value_radius_m,
                )

            scores = np.asarray(
                [self._scalarize_value(v) for v in sorted_values],
                dtype=np.float32,
            )
            return np.asarray(sorted_frontiers, dtype=np.float32), scores
        except Exception:
            fallback_scores = np.zeros((len(frontiers),), dtype=np.float32)
            return np.asarray(frontiers, dtype=np.float32), fallback_scores

    @staticmethod
    def _reduce_values(values: Sequence[Any]) -> List[float]:
        return [RewardCalculator._scalarize_value(v) for v in values]

    @staticmethod
    def _scalarize_value(value: Any) -> float:
        if isinstance(value, np.ndarray):
            if value.size == 0:
                return 0.0
            return float(np.max(value))
        if isinstance(value, (tuple, list)):
            if len(value) == 0:
                return 0.0
            return float(max(float(v) for v in value))
        return float(value)

    def _get_global_value_max(self, value_map) -> float:
        raw = getattr(value_map, "_value_map", None)
        if raw is None:
            return 0.0

        try:
            if hasattr(raw, "detach"):
                raw = raw.detach().cpu().numpy()
            raw = np.asarray(raw, dtype=np.float32)
        except Exception:
            return 0.0

        if raw.ndim == 3:
            score_2d = np.nanmax(raw, axis=-1)
        elif raw.ndim == 2:
            score_2d = raw
        else:
            return 0.0

        if not np.any(np.isfinite(score_2d)):
            return 0.0

        conf_raw = getattr(value_map, "_map", None)
        if conf_raw is not None:
            try:
                if hasattr(conf_raw, "detach"):
                    conf_raw = conf_raw.detach().cpu().numpy()
                conf_raw = np.asarray(conf_raw, dtype=np.float32)
                observed_mask = conf_raw > 0.0
            except Exception:
                observed_mask = score_2d > 0.0
        else:
            observed_mask = score_2d > 0.0

        if not np.any(observed_mask):
            return 0.0

        vals = score_2d[observed_mask]
        vals = vals[np.isfinite(vals)]
        if vals.size == 0:
            return 0.0
        return float(np.clip(vals.max(), 0.0, 1.0))

    # ------------------------------------------------------------------
    # Misc helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _safe_float(value: Any) -> Optional[float]:
        try:
            out = float(value)
        except (TypeError, ValueError):
            return None
        if not np.isfinite(out):
            return None
        return out

    @staticmethod
    def _validate_legacy_kwargs(legacy_kwargs: Dict[str, Any]) -> None:
        known_legacy = {
            "value_w",
            "value_map_scale",
            "value_map_clip",
            "value_radius_m",
            "value_topk_ratio",
            "discovery_w",
            "discovery_scale",
            "discovery_clip",
            "discovery_conf_thresh",
            "discovery_topk_ratio",
            "discovery_min_new_cells",
        }
        unexpected = sorted(k for k in legacy_kwargs.keys() if k not in known_legacy)
        if unexpected:
            raise TypeError(f"Unexpected reward config keys: {unexpected}")
