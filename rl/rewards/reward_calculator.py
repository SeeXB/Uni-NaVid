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

    Exploration reward blends semantic frontier values with geometry-based
    frontier distances. When the semantic signal is sharp and separable, the
    selector leans toward semantic value; otherwise it falls back toward
    geometry. Frontier selection uses an ApexNav-style sticky rule to keep the
    previous frontier when it remains competitive. Once the target is detected,
    reward switches to a sticky target navigation phase and uses dense
    progress toward the target view points.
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
        frontier_softmax_temperature: float = 0.25,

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
        self.frontier_softmax_temperature = frontier_softmax_temperature
        self._frontier_stick_score_margin = 0.01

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
        self._prev_frontier_xy: Optional[np.ndarray] = None
        self._prev_frontier_score: Optional[float] = None
        self._target_phase_active: bool = False

    # ------------------------------------------------------------------
    # Lifecycle
    # ------------------------------------------------------------------

    def reset(self) -> None:
        """Call at the start of every new episode."""
        self._prev_agent_xy = None
        self._prev_distance_to_goal = None
        self._prev_frontier_xy = None
        self._prev_frontier_score = None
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
    ) -> Tuple[float, Dict[str, float], Dict[str, Any]]:
        """Compute one-step task reward, costs, and diagnostics.

        Returns
        -------
        task_reward : float
            Positive-reward channel consumed by the actor objective.
        costs : dict
            Non-negative cost channels for constrained RL.
        breakdown : dict
            Debug/diagnostic fields, including legacy reward-style keys to
            keep existing logging and visualization code working.
        """
        agent_xy_arr = np.asarray(agent_xy, dtype=np.float64).reshape(2)
        self._esdf.update_from_obstacle_map(obstacle_map)

        best_frontier, frontier_meta = self.select_best_frontier(
            value_map=value_map,
            obstacle_map=obstacle_map,
            agent_xy=agent_xy_arr,
            info=info,
        )
        value_max = self._get_global_value_max(value_map)

        distance_to_goal = self._safe_float(
            info.get("goal_geodesic_distance", info.get("distance_to_goal", None))
        )
        target_detected = bool(info.get("target_detected", False))
        if target_detected:
            self._target_phase_active = True

        r_frontier = 0.0
        frontier_distance = None
        prev_frontier_distance = None
        if best_frontier is not None:
            frontier_distance = self._safe_float(
                frontier_meta.get("best_frontier_progress_dist", frontier_meta.get("best_frontier_dist", None))
            )
            prev_frontier_distance = self._safe_float(frontier_meta.get("best_frontier_prev_progress_dist", None))
        if not self._target_phase_active and self.frontier_w > 0.0:
            r_frontier = self.frontier_w * self._frontier_reward(prev_frontier_distance, frontier_distance)

        r_target = 0.0
        if self._target_phase_active:
            r_target = self.target_w * self._target_reward(distance_to_goal)

        cost_step = 1.0
        cost_esdf = self._esdf_cost(agent_xy_arr)

        r_success = 0.0
        if done:
            success = bool(info.get("success", False))
            r_success = self.success_reward if success else self.failure_penalty

        task_reward = r_frontier + r_target + r_success
        costs: Dict[str, float] = {
            "cost_step": float(cost_step),
            "cost_esdf": float(cost_esdf),
        }

        if distance_to_goal is not None:
            self._prev_distance_to_goal = distance_to_goal
        self._prev_frontier_xy = None if best_frontier is None else np.asarray(best_frontier, dtype=np.float32).copy()
        self._prev_frontier_score = (
            self._safe_float(frontier_meta.get("best_frontier_blended_score", None))
            if best_frontier is not None else None
        )
        self._prev_agent_xy = agent_xy_arr.copy()

        breakdown: Dict[str, Any] = {
            "r_frontier": r_frontier,
            "r_target": r_target,
            "r_esdf": 0.0,
            "r_success": r_success,
            "r_step": 0.0,
            "r_total": task_reward,
            "task_reward": task_reward,
            "cost_step": float(cost_step),
            "cost_esdf": float(cost_esdf),
            "cost_total": float(cost_step + cost_esdf),
            "value_max": value_max,
            "target_phase_active": self._target_phase_active,
            **frontier_meta,
        }
        return task_reward, costs, breakdown

    # ------------------------------------------------------------------
    # Frontier selection
    # ------------------------------------------------------------------

    def select_best_frontier(
        self,
        *,
        value_map,
        obstacle_map,
        agent_xy: np.ndarray,
        info: Dict[str, Any],
    ) -> Tuple[Optional[np.ndarray], Dict[str, Any]]:
        """Select the current best frontier with soft semantic/geometry blending."""
        meta: Dict[str, Any] = {
            "frontier_mode": "none",
            "frontier_count": 0,
            "semantic_frontier_count": 0,
            "frontier_mean_value": 0.0,
            "frontier_std_value": 0.0,
            "frontier_max_to_mean": 1.0,
            "semantic_confidence": 0.0,
            "semantic_alpha_std": 0.0,
            "semantic_alpha_ratio": 0.0,
            "geometry_distance_type": "none",
            "best_frontier_value": 0.0,
            "best_frontier_dist": 0.0,
            "best_frontier_progress_dist": 0.0,
            "best_frontier_semantic_score": 0.0,
            "best_frontier_geometry_score": 0.0,
            "best_frontier_blended_score": 0.0,
            "frontier_sticky_kept": False,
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

        alpha_std = self._smooth_confidence(std_value, self.frontier_sigma_threshold)
        alpha_ratio = self._smooth_confidence(max_to_mean, self.frontier_max_to_mean_threshold)
        alpha = alpha_std * alpha_ratio if mean_value > 1e-6 else 0.0
        alpha = float(np.clip(alpha, 0.0, 1.0))

        meta["semantic_alpha_std"] = alpha_std
        meta["semantic_alpha_ratio"] = alpha_ratio
        meta["semantic_confidence"] = alpha

        ratio_threshold = max(
            self.frontier_max_to_mean_threshold,
            self.frontier_max_to_mean_percentage * max_to_mean,
        )
        score_ratios = sorted_scores / max(mean_value, 1e-6)
        high_mask = score_ratios >= ratio_threshold
        meta["semantic_frontier_count"] = int(np.count_nonzero(high_mask))

        if alpha >= 0.67:
            meta["frontier_mode"] = "semantic_guided"
        elif alpha <= 0.33:
            meta["frontier_mode"] = "geometry_prior"
        else:
            meta["frontier_mode"] = "blended"

        progress_dists, prev_progress_dists, distance_type = self._resolve_frontier_distances(
            raw_frontiers=frontiers,
            sorted_frontiers=sorted_frontiers,
            info=info,
            agent_xy=agent_xy,
        )
        meta["geometry_distance_type"] = distance_type

        semantic_scores = self._normalize_semantic_scores(sorted_scores)
        geometry_scores = self._normalize_geometry_scores(progress_dists)
        blended_scores = alpha * semantic_scores + (1.0 - alpha) * geometry_scores

        best_idx = self._select_frontier_index(
            frontiers=sorted_frontiers,
            blended_scores=blended_scores,
            progress_dists=progress_dists,
        )
        sticky_match_idx = self._find_closest_frontier_index(sorted_frontiers, self._prev_frontier_xy)
        if sticky_match_idx != -1 and sticky_match_idx == best_idx and self._prev_frontier_xy is not None:
            greedy_idx = int(np.lexsort((progress_dists, -blended_scores))[0])
            meta["frontier_sticky_kept"] = bool(greedy_idx != best_idx)

        best_frontier = sorted_frontiers[best_idx].astype(np.float32)
        meta["best_frontier_value"] = float(sorted_scores[best_idx])
        meta["best_frontier_dist"] = float(np.linalg.norm(best_frontier - agent_xy.reshape(2)))
        meta["best_frontier_progress_dist"] = float(progress_dists[best_idx])
        meta["best_frontier_prev_progress_dist"] = float(prev_progress_dists[best_idx])
        meta["best_frontier_semantic_score"] = float(semantic_scores[best_idx])
        meta["best_frontier_geometry_score"] = float(geometry_scores[best_idx])
        meta["best_frontier_blended_score"] = float(blended_scores[best_idx])
        return best_frontier, meta

    # ------------------------------------------------------------------
    # Reward components
    # ------------------------------------------------------------------

    def _frontier_reward(
        self,
        prev_frontier_distance: Optional[float],
        frontier_distance: Optional[float],
    ) -> float:
        if prev_frontier_distance is None or frontier_distance is None:
            return 0.0

        progress = float(prev_frontier_distance - frontier_distance)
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

    def _esdf_cost(self, agent_xy: np.ndarray) -> float:
        """Continuous non-negative ESDF safety cost severity for PPO-L."""
        if self.esdf_weight < 1e-9:
            return 0.0

        xy = np.atleast_2d(agent_xy).astype(np.float64)
        dist = float(self._esdf.get_distance(xy)[0])
        if dist >= self.esdf_safety_margin:
            return 0.0
        return float(1.0 - dist / max(self.esdf_safety_margin, 1e-6))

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

    def _resolve_frontier_distances(
        self,
        *,
        raw_frontiers: np.ndarray,
        sorted_frontiers: np.ndarray,
        info: Dict[str, Any],
        agent_xy: np.ndarray,
    ) -> Tuple[np.ndarray, np.ndarray, str]:
        raw_progress_dists = self._safe_frontier_distance_array(
            info.get("frontier_geodesic_distances", None),
            expected_len=len(raw_frontiers),
        )
        raw_prev_progress_dists = self._safe_frontier_distance_array(
            info.get("frontier_prev_geodesic_distances", None),
            expected_len=len(raw_frontiers),
        )
        if raw_progress_dists is not None:
            aligned = self._align_frontier_arrays(raw_frontiers, sorted_frontiers, raw_progress_dists)
            if raw_prev_progress_dists is not None:
                prev_aligned = self._align_frontier_arrays(raw_frontiers, sorted_frontiers, raw_prev_progress_dists)
            else:
                prev_agent_xy = (
                    np.asarray(self._prev_agent_xy, dtype=np.float32).reshape(1, 2)
                    if self._prev_agent_xy is not None else agent_xy.reshape(1, 2).astype(np.float32)
                )
                prev_aligned = np.linalg.norm(sorted_frontiers - prev_agent_xy, axis=1).astype(np.float32)
            return aligned, prev_aligned, str(info.get("frontier_distance_type", "geodesic"))

        euclidean = np.linalg.norm(sorted_frontiers - agent_xy.reshape(1, 2), axis=1).astype(np.float32)
        prev_agent_xy = (
            np.asarray(self._prev_agent_xy, dtype=np.float32).reshape(1, 2)
            if self._prev_agent_xy is not None else agent_xy.reshape(1, 2).astype(np.float32)
        )
        prev_euclidean = np.linalg.norm(sorted_frontiers - prev_agent_xy, axis=1).astype(np.float32)
        return euclidean, prev_euclidean, "euclidean"

    @staticmethod
    def _safe_frontier_distance_array(values: Any, expected_len: int) -> Optional[np.ndarray]:
        if values is None:
            return None
        try:
            arr = np.asarray(values, dtype=np.float32).reshape(-1)
        except Exception:
            return None
        if arr.size != expected_len:
            return None
        return arr

    def _align_frontier_arrays(
        self,
        raw_frontiers: np.ndarray,
        sorted_frontiers: np.ndarray,
        raw_values: np.ndarray,
    ) -> np.ndarray:
        aligned = np.zeros((len(sorted_frontiers),), dtype=np.float32)
        used = np.zeros((len(raw_frontiers),), dtype=bool)

        for idx, frontier in enumerate(sorted_frontiers):
            diffs = np.linalg.norm(raw_frontiers - frontier.reshape(1, 2), axis=1)
            diffs[used] = np.inf
            best_raw_idx = int(np.argmin(diffs))
            aligned[idx] = raw_values[best_raw_idx]
            used[best_raw_idx] = True

        return aligned

    def _find_closest_frontier_index(
        self,
        frontiers: np.ndarray,
        target_frontier: Optional[np.ndarray],
    ) -> int:
        if target_frontier is None or len(frontiers) == 0:
            return -1

        dists = np.linalg.norm(frontiers - np.asarray(target_frontier, dtype=np.float32).reshape(1, 2), axis=1)
        return int(np.argmin(dists))

    def _select_frontier_index(
        self,
        *,
        frontiers: np.ndarray,
        blended_scores: np.ndarray,
        progress_dists: np.ndarray,
    ) -> int:
        greedy_idx = int(np.lexsort((progress_dists, -blended_scores))[0])
        last_match_idx = self._find_closest_frontier_index(frontiers, self._prev_frontier_xy)
        if last_match_idx == -1 or self._prev_frontier_score is None:
            return greedy_idx

        matched_score = float(blended_scores[last_match_idx])
        if matched_score + self._frontier_stick_score_margin > float(self._prev_frontier_score):
            return last_match_idx
        return greedy_idx

    @staticmethod
    def _normalize_semantic_scores(scores: np.ndarray) -> np.ndarray:
        if scores.size == 0:
            return np.zeros((0,), dtype=np.float32)

        min_value = float(np.min(scores))
        max_value = float(np.max(scores))
        if max_value - min_value <= 1e-6:
            if max_value <= 1e-6:
                return np.zeros_like(scores, dtype=np.float32)
            return np.ones_like(scores, dtype=np.float32)
        return ((scores - min_value) / (max_value - min_value)).astype(np.float32)

    @staticmethod
    def _normalize_geometry_scores(distances: np.ndarray) -> np.ndarray:
        if distances.size == 0:
            return np.zeros((0,), dtype=np.float32)

        finite_mask = np.isfinite(distances)
        if not np.any(finite_mask):
            return np.zeros_like(distances, dtype=np.float32)

        finite = distances[finite_mask]
        min_value = float(np.min(finite))
        max_value = float(np.max(finite))
        scores = np.zeros_like(distances, dtype=np.float32)
        if max_value - min_value <= 1e-6:
            scores[finite_mask] = 1.0
            return scores

        scores[finite_mask] = 1.0 - ((finite - min_value) / (max_value - min_value))
        return scores

    def _smooth_confidence(self, value: float, threshold: float) -> float:
        if threshold <= 0.0:
            return 1.0 if value > 0.0 else 0.0

        temperature = max(abs(threshold) * self.frontier_softmax_temperature, 1e-6)
        scaled = (float(value) - float(threshold)) / temperature
        return float(1.0 / (1.0 + np.exp(-scaled)))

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
            "frontier_stick_radius_m",
            "frontier_hysteresis_bonus",
        }
        unexpected = sorted(k for k in legacy_kwargs.keys() if k not in known_legacy)
        if unexpected:
            raise TypeError(f"Unexpected reward config keys: {unexpected}")
