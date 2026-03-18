"""
Multi-signal reward calculator for RL-based ObjectNav training.

Four reward sources (each independently weighted and clipped):
  1. ValueMapReward    – potential-based shaping on BLIP2 cosine score
  2. ExplorationReward – encourages expanding the explored area
  3. ESDFReward        – penalises collisions; weight is warmed up over training
  4. SuccessReward     – sparse +/- on episode termination

All four are combined into a single scalar at each step.

Design notes
------------
1. **Value map reward** (potential-based shaping):
   Implements  R_value = Φ(s_t) − Φ(s_{t-1})
   where Φ(s) is the BLIP2 cosine score at the agent's current world position
   on the global ValueMap, queried via ``ValueMap.sort_waypoints([robot_xy], radius)``.
   This exactly mirrors how vlfm's ITMPolicyV2 reads the value map to score
   frontiers — except we score the agent's own position instead of frontier
   candidates.  Potential-based shaping properties are preserved:
   - Moving towards high-value regions  → Φ increases → positive reward
   - Staying in place                   → Φ ≈ constant → ~0 reward
   - Moving away from high-value regions → Φ decreases → negative reward

2. **Exploration reward** (progress + stagnation penalty):
   We count the explored-area pixels (ObstacleMap.explored_area) and reward
   expansion.  If no new area is discovered within a rolling window of W
   steps a stagnation penalty fires.  This prevents the agent circling.

3. **ESDF reward** (collision avoidance, dynamic weight):
   The ESDF penalty weight is warmed up over `esdf_warmup_steps` global steps:
     w(t) = esdf_weight_max * min(t / esdf_warmup_steps, 1.0)
   Early in training, the ESDF coefficient is near zero, allowing the
   exploration reward to dominate.  Mid/late training, the full collision
   penalty is active.  This resolves the exploration–avoidance conflict.

4. **Success reward** (terminal):
   +success_reward if habitat reports success, -failure_penalty otherwise
   on episode end (stopped early by the agent or max-steps exceeded without
   stopping near the goal).

5. **Per-step survival cost** (-step_penalty every step):
   Encourages the agent to find the target as fast as possible.
"""

from __future__ import annotations

from collections import deque
from typing import Any, Dict, Optional, Tuple

import sys
from pathlib import Path
import numpy as np

# File: navid_ws/Uni-NaVid/rl/rewards/reward_calculator.py
# parents[0]=rewards  parents[1]=rl  parents[2]=Uni-NaVid  parents[3]=navid_ws
# NOTE: "Uni-NaVid" contains a hyphen, so it cannot be used as a Python package
# name for dotted imports.  We add the rl/ parent directory directly instead.
_RL_ROOT = Path(__file__).resolve().parents[1]   # navid_ws/Uni-NaVid/rl
if str(_RL_ROOT) not in sys.path:
    sys.path.insert(0, str(_RL_ROOT))

from maps.esdf_map_2d import ESDFMap2D  # type: ignore


class RewardCalculator:
    """Stateful per-episode reward calculator.

    Call :meth:`reset` at the start of every new episode, then
    :meth:`compute` after every environment step.
    """

    def __init__(
        self,
        # ---- value map (potential-based shaping) ----
        value_map_scale: float = 5.0,
        value_map_clip: float = 1.0,
        value_confidence_threshold: float = 0.6,
        value_area_gain_scale: float = 1.0e-3,
        # ---- exploration --------
        exploration_scale: float = 0.5,          # reward per newly explored m²
        stagnation_penalty: float = -0.5,         # fired when stuck
        stagnation_window: int = 20,              # steps without progress
        explored_delta_threshold: float = 0.01,  # min fractional expansion
        exploration_progress_threshold_m2: float = 0.01,
        # ---- ESDF (dynamic weight) -------
        esdf_safety_margin: float = 0.2,         # metres; below this → penalty
        esdf_collision_penalty: float = -1.0,     # max penalty magnitude
        esdf_clearance_bonus: float = 0.0,        # optional far-from-wall bonus
        esdf_map_resolution: float = 0.05,
        esdf_map_size: float = 20.0,
        esdf_inflation: float = 0.1,
        esdf_warmup_steps: int = 5000,            # ramp-up duration (global steps)
        esdf_weight_max: float = 1.0,             # final ESDF weight multiplier
        # ---- success / task -----
        success_reward: float = 10.0,
        failure_penalty: float = -10.0,
        # ---- per-step survival cost ----
        step_penalty: float = -0.01,             # encourages efficient navigation
    ) -> None:
        # weights / scales
        self.value_map_scale = value_map_scale
        self.value_map_clip = value_map_clip
        self.value_confidence_threshold = value_confidence_threshold
        self.value_area_gain_scale = value_area_gain_scale
        self.exploration_scale = exploration_scale
        self.stagnation_penalty = stagnation_penalty
        self.stagnation_window = stagnation_window
        self.explored_delta_threshold = explored_delta_threshold
        self.exploration_progress_threshold_m2 = exploration_progress_threshold_m2
        self.esdf_safety_margin = esdf_safety_margin
        self.esdf_collision_penalty = esdf_collision_penalty
        self.esdf_clearance_bonus = esdf_clearance_bonus
        self.esdf_warmup_steps = esdf_warmup_steps
        self.esdf_weight_max = esdf_weight_max
        self.success_reward = success_reward
        self.failure_penalty = failure_penalty
        self.step_penalty = step_penalty

        # ESDF map (shared across steps)
        self._esdf = ESDFMap2D(
            resolution=esdf_map_resolution,
            map_size_x=esdf_map_size,
            map_size_y=esdf_map_size,
            inflation=esdf_inflation,
            signed=False,
        )

        # Episode state (reset per episode)
        self._prev_phi: float = 0.0          # kept for backward compatibility
        self._prev_high_value_pixels: int = 0
        self._is_first_step_in_episode: bool = True
        self._prev_explored_px: int = 0
        self._no_progress_count: int = 0
        self._steps_since_progress_queue: deque = deque(maxlen=stagnation_window)
        self._total_map_pixels: int = 1  # avoid division by zero before first update

        # Global step counter for ESDF warmup (call set_global_step() from trainer)
        self._global_step: int = 0

    # ------------------------------------------------------------------
    # Lifecycle
    # ------------------------------------------------------------------

    def reset(self) -> None:
        """Call at the start of every new episode."""
        self._prev_phi = 0.0
        self._prev_high_value_pixels = 0
        self._is_first_step_in_episode = True
        self._prev_explored_px = 0
        self._no_progress_count = 0
        self._steps_since_progress_queue.clear()
        self._total_map_pixels = 1
        self._esdf.reset()

    def set_global_step(self, step: int) -> None:
        """Notify the reward calculator of the current global training step.

        Must be called by the trainer before each ``compute()`` call so that
        the ESDF dynamic weight is up to date.
        """
        self._global_step = step

    @property
    def esdf_weight(self) -> float:
        """Current ESDF penalty weight ∈ [0, esdf_weight_max], warming up
        linearly over esdf_warmup_steps global steps.
        """
        if self.esdf_warmup_steps <= 0:
            return self.esdf_weight_max
        return self.esdf_weight_max * min(
            self._global_step / self.esdf_warmup_steps, 1.0
        )

    # ------------------------------------------------------------------
    # Main interface
    # ------------------------------------------------------------------

    def compute(
        self,
        *,
        value_map,                        # vlfm ValueMap instance (global map)
        obstacle_map,                     # vlfm ObstacleMap instance
        agent_xy: np.ndarray,             # (2,) world metres
        done: bool,
        info: Dict[str, Any],
    ) -> Tuple[float, Dict[str, float]]:
        """Compute the reward for one step.

        Parameters
        ----------
        value_map : ValueMap
            The global vlfm ValueMap.  Queried at agent position via
            ``sort_waypoints([agent_xy], radius=0.5)`` — exactly as vlfm
            scores frontiers in ITMPolicyV2._sort_frontiers_by_value.
        obstacle_map : ObstacleMap
            The vlfm ObstacleMap containing explored_area and _map.
        agent_xy : np.ndarray
            Current agent world position (x, y), shape (2,).
        done : bool
            Whether the episode has terminated this step.
        info : dict
            Habitat task metrics dict (expects "success": bool).

        Returns
        -------
        total_reward : float
        breakdown : dict
            Per-component reward for logging.
        """
        # ---------- 1. Update ESDF from current occupancy -----------------
        self._esdf.update_from_obstacle_map(obstacle_map)

        # ---------- 2. Value map reward -----------------------------------
        r_value = self._value_reward(value_map, agent_xy)

        # ---------- 3. Exploration reward ---------------------------------
        r_explore = self._exploration_reward(obstacle_map)

        # ---------- 4. ESDF reward ----------------------------------------
        r_esdf = self._esdf_reward(agent_xy)

        # ---------- 5. Success / failure (terminal) -----------------------
        r_success = 0.0
        if done:
            success = bool(info.get("success", False))
            r_success = self.success_reward if success else self.failure_penalty

        # ---------- 6. Per-step cost --------------------------------------
        r_step = self.step_penalty

        total = r_value + r_explore + r_esdf + r_success + r_step

        breakdown = {
            "r_value": r_value,
            "r_explore": r_explore,
            "r_esdf": r_esdf,
            "r_success": r_success,
            "r_step": r_step,
            "r_total": total,
            "esdf_weight": self.esdf_weight,   # log the current warmup coefficient
        }
        return total, breakdown

    # ------------------------------------------------------------------
    # Component helpers
    # ------------------------------------------------------------------

    def _value_reward(self, value_map, agent_xy: np.ndarray) -> float:
        """High-confidence area-gain reward on the global ValueMap.

        New logic (noise-robust): reward the growth of high-confidence area,
        not point-wise score deltas.

        Steps:
        1) Read the global value grid from ``value_map`` (prefer ``grid``, then
           common internal attributes such as ``_value_map``/``_map``).
        2) Count pixels with value > ``value_confidence_threshold``.
        3) Reward only positive increments in that pixel count.

        Notes:
        - No negative reward is applied here; movement cost is handled by
          ``step_penalty``.
        - ``agent_xy`` is intentionally unused in this area-based design.
        """
        _ = agent_xy

        raw_grid: Optional[Any] = None
        for attr in ("grid", "_value_map", "value_map", "map", "_map"):
            candidate = getattr(value_map, attr, None)
            if candidate is None:
                continue
            if callable(candidate):
                try:
                    candidate = candidate()
                except Exception:
                    continue
            raw_grid = candidate
            break

        if raw_grid is None:
            return 0.0

        try:
            if hasattr(raw_grid, "detach"):
                raw_grid = raw_grid.detach().cpu().numpy()
            grid = np.asarray(raw_grid, dtype=np.float32)
        except Exception:
            return 0.0

        if grid.size == 0:
            return 0.0

        # Convert to 2D score field if channels exist.
        score_grid = grid
        while score_grid.ndim > 2:
            if score_grid.shape[-1] <= 8:
                score_grid = np.nanmax(score_grid, axis=-1)
            elif score_grid.shape[0] <= 8:
                score_grid = np.nanmax(score_grid, axis=0)
            else:
                score_grid = np.nanmax(score_grid, axis=-1)

        valid_mask = np.isfinite(score_grid)
        if not np.any(valid_mask):
            return 0.0

        high_value_pixels = int(
            np.count_nonzero(valid_mask & (score_grid > self.value_confidence_threshold))
        )

        # Spawn-spike guard: on the first step of each episode, only
        # initialize state and do not issue value reward.
        if self._is_first_step_in_episode:
            self._prev_high_value_pixels = high_value_pixels
            self._is_first_step_in_episode = False
            return 0.0

        delta_pixels = high_value_pixels - self._prev_high_value_pixels
        self._prev_high_value_pixels = high_value_pixels

        if delta_pixels <= 0:
            return 0.0

        reward = float(delta_pixels) * self.value_area_gain_scale * self.value_map_scale
        return float(np.clip(reward, 0.0, self.value_map_clip))

    def _exploration_reward(self, obstacle_map) -> float:  # type: ignore[type-arg]
        """Reward expansion in absolute physical area (m²), with stagnation penalty.

        New logic:
        - Compute explored pixel increment ``delta_px`` from
          ``obstacle_map.explored_area``.
        - Convert to physical area: ``delta_m2 = delta_px / (pixels_per_meter**2)``.
        - Give positive reward only when ``delta_m2`` exceeds
          ``exploration_progress_threshold_m2``.
        - Keep the original one-shot stagnation penalty trigger when an entire
          window contains no progress.
        """
        explored: np.ndarray = getattr(obstacle_map, "explored_area", None)
        if explored is None:
            return 0.0

        cur_px = int(explored.sum())
        delta_px = cur_px - self._prev_explored_px
        self._prev_explored_px = cur_px

        ppm = float(getattr(obstacle_map, "pixels_per_meter", 20.0))
        ppm = max(ppm, 1e-6)
        delta_m2 = float(delta_px) / (ppm ** 2)

        if delta_m2 > self.exploration_progress_threshold_m2:
            reward = self.exploration_scale * delta_m2
            self._steps_since_progress_queue.append(True)
        else:
            reward = 0.0
            self._steps_since_progress_queue.append(False)

        # Stagnation penalty – fire once after full window with no progress
        if (
            len(self._steps_since_progress_queue) == self.stagnation_window
            and not any(self._steps_since_progress_queue)
        ):
            reward += self.stagnation_penalty
            # Reset the queue to avoid repeated penalties
            self._steps_since_progress_queue.clear()

        return float(reward)

    def _esdf_reward(self, agent_xy: np.ndarray) -> float:
        """Penalise proximity to obstacles.  Penalty is multiplied by the
        current warmup weight so that early training is exploration-friendly.
        """
        w = self.esdf_weight
        if w < 1e-6:
            return 0.0  # ESDF completely off during initial warmup

        xy = np.atleast_2d(agent_xy).astype(np.float64)
        dist = float(self._esdf.get_distance(xy)[0])

        if dist < self.esdf_safety_margin:
            # Linear ramp: full penalty at dist=0, zero at dist=margin
            severity = 1.0 - dist / max(self.esdf_safety_margin, 1e-6)
            return w * self.esdf_collision_penalty * severity

        if self.esdf_clearance_bonus > 0.0 and dist > self.esdf_safety_margin * 2:
            return w * self.esdf_clearance_bonus

        return 0.0
