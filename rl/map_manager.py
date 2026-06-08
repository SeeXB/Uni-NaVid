"""Map manager for Uni-NaVid RL training.

Follows the vlfm architecture (vlfm/run.py → HabitatITMPolicyV2 →
HabitatMixin._cache_observations() + BaseITMPolicy._update_value_map()).

The update logic is a direct extraction from:
  • vlfm/policy/habitat_policies.py  HabitatMixin._cache_observations()
  • vlfm/policy/itm_policy.py        BaseITMPolicy._update_value_map()

The vlfm files under rl/vlfm/ are kept completely unmodified.

Public API
----------
    mm = MapManager(sensor_meta, text_prompt)
    mm.reset("chair")
    mm.update_from_observation(rgb, depth, gps, compass)
    # Global map access — exactly as vlfm accesses them:
    mm._obstacle_map          # ObstacleMap instance
    mm._value_map             # ValueMap instance
    mm.robot_xy               # cached (x, y) in world metres
    mm.robot_heading          # cached yaw in radians
    # Query value at agent position (mirrors value_map.sort_waypoints):
    val = mm.get_value_at_position(mm.robot_xy, radius=0.5)
"""

from __future__ import annotations

import os
import sys
import warnings
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

# ── vendored vlfm is at rl/vlfm/ ─────────────────────────────────────────────
_RL_ROOT = Path(__file__).resolve().parent   # navid_ws/Uni-NaVid/rl
if str(_RL_ROOT) not in sys.path:
    sys.path.insert(0, str(_RL_ROOT))

try:
    from depth_camera_filtering import filter_depth as _filter_depth  # type: ignore
except Exception:
    _filter_depth = None   # falls back to passthrough below

from vlfm.mapping.obstacle_map import ObstacleMap
from vlfm.mapping.value_map import ValueMap
from vlfm.utils.geometry_utils import get_rotation_matrix, xyz_yaw_to_tf_matrix
from vlfm.vlm.blip2itm import BLIP2ITMClient

PROMPT_SEPARATOR = "|"


class _ZerosBLIP:
    """Stand-in when the BLIP2-ITM server is unavailable."""
    def cosine(self, image: np.ndarray, text: str) -> float:  # noqa: D102
        return 0.0


# ──────────────────────────────────────────────────────────────────────────────
class MapManager:
    """Maintains an ObstacleMap and a ValueMap for one ObjectNav episode.

    Sensor parameters mirror ``HabitatMixin.__init__()`` and ``VLFMConfig``.

    Parameters
    ----------
    sensor_meta : dict
        Keys:
          width           – image width in pixels        (default 640)
          height          – image height in pixels       (default 480)
          hfov            – horizontal FOV in degrees    (default 79)
          min_depth       – depth sensor min in metres   (default 0.5)
          max_depth       – depth sensor max in metres   (default 5.0)
          camera_height   – camera height above ground   (default 1.5 m)
          agent_radius    – robot radius in metres       (default 0.18)
          normalize_depth – Habitat returns [0,1] depth  (default True)
    text_prompt : str
        BLIP2-ITM query string.  Use "|" to separate multiple prompts
        (creates one ValueMap channel each), matching ITMPolicyV2 / V3.
        The substring "target_object" is replaced with the episode goal.
    blip2itm_port : int
        Port of the running BLIP2-ITM server (default env BLIP2ITM_PORT or 12182).
    use_max_confidence : bool
        Passed to ValueMap (default False, matching ITMPolicyV2).
    min_obstacle_height : float
        Passed to ObstacleMap (default 0.61 m, matching VLFMConfig).
    max_obstacle_height : float
        Passed to ObstacleMap (default 0.88 m).
    obstacle_area_threshold : float
        Passed to ObstacleMap `area_thresh` in m² (default 1.5).
    hole_area_thresh : int
        Passed to ObstacleMap (default 100000).
    """

    def __init__(
        self,
        sensor_meta: Dict,
        text_prompt: str = "Seems like there is a target_object ahead.",
        blip2itm_port: int = int(os.environ.get("BLIP2ITM_PORT", "12182")),
        use_max_confidence: bool = False,
        min_obstacle_height: float = 0.61,
        max_obstacle_height: float = 0.88,
        obstacle_area_threshold: float = 1.5,
        hole_area_thresh: int = 100000,
    ) -> None:
        # ── sensor intrinsics (mirror HabitatMixin.__init__) ─────────────────
        self._image_width: int  = int(sensor_meta.get("width", 640))
        self._min_depth: float  = float(sensor_meta.get("min_depth", 0.5))
        self._max_depth: float  = float(sensor_meta.get("max_depth", 5.0))
        self._camera_height: float = float(sensor_meta.get("camera_height", 0.88))
        self._normalize_depth: bool = bool(sensor_meta.get("normalize_depth", True))

        hfov_deg: float = float(sensor_meta.get("hfov", 79.0))
        self._camera_fov: float = float(np.deg2rad(hfov_deg))   # radians
        # fx = fy for square pixels – exact same formula as HabitatMixin
        self._fx = self._fy = self._image_width / (2.0 * np.tan(self._camera_fov / 2.0))

        # ── text prompts ─────────────────────────────────────────────────────
        self._text_prompt: str = text_prompt
        self._num_channels: int = len([p for p in text_prompt.split(PROMPT_SEPARATOR) if p.strip()])

        # ── BLIP2-ITM client (lazy – checked once at first update) ───────────
        self._blip2itm_port: int = blip2itm_port
        self._itm: Optional[object] = None   # BLIP2ITMClient or _ZerosBLIP

        # ── maps (same defaults as VLFMConfig / BaseObjectNavPolicy) ─────────
        self._obstacle_map = ObstacleMap(
            min_height=min_obstacle_height,
            max_height=max_obstacle_height,
            area_thresh=obstacle_area_threshold,
            agent_radius=float(sensor_meta.get("agent_radius", 0.18)),
            hole_area_thresh=hole_area_thresh,
        )
        self._value_map = ValueMap(
            value_channels=self._num_channels,
            use_max_confidence=use_max_confidence,
            obstacle_map=self._obstacle_map,   # sync explored area (ITMPolicyV2)
        )

        # ── episode state ────────────────────────────────────────────────────
        self._target_object: str = ""
        # cache robot pose each step (mirrors _observations_cache in HabitatMixin)
        self.robot_xy: np.ndarray = np.zeros(2, dtype=np.float64)
        self.robot_heading: float = 0.0

    # ──────────────────────────────────────────────────────────────────────────
    def reset(self, target_object: str = "target object") -> None:
        """Reset both maps for a new episode.

        Parameters
        ----------
        target_object : str
            Goal category, e.g. "chair". Fills "target_object" in prompts.
        """
        self._target_object = (target_object or "target object").strip() or "target object"
        self._obstacle_map.reset()
        self._value_map.reset()
        self.robot_xy = np.zeros(2, dtype=np.float64)
        self.robot_heading = 0.0

    # ──────────────────────────────────────────────────────────────────────────
    def update_from_observation(
        self,
        rgb: Optional[np.ndarray],
        depth: Optional[np.ndarray],
        gps: Optional[np.ndarray],
        compass,
    ) -> None:
        """Update ObstacleMap and ValueMap from one Habitat step.

        Mirrors exactly:
          HabitatMixin._cache_observations()  → ObstacleMap update
          BaseITMPolicy._update_value_map()   → ValueMap update

        Parameters
        ----------
        rgb     : (H, W, 3) uint8
        depth   : (H, W) or (H, W, 1) float32
                  Habitat returns values normalised to [0,1] by default.
        gps     : (2,) float32  [x, y] in metres (Habitat episodic GPS)
        compass : scalar float  camera yaw in radians
        """
        if rgb is None or depth is None or gps is None or compass is None:
            return

        # ── 1. depth preprocessing (HabitatMixin._cache_observations) ────────
        depth_arr = np.asarray(depth).reshape(
            np.asarray(depth).shape[0], np.asarray(depth).shape[1] if np.asarray(depth).ndim >= 2 else 1
        )
        depth_arr = np.asarray(depth)
        if depth_arr.ndim == 3:
            depth_arr = depth_arr[:, :, 0]            # (H,W,1) → (H,W)

        # filter_depth expects float [0,1]; HabitatMixin calls it on normalised depth
        if _filter_depth is not None:
            depth_arr = _filter_depth(depth_arr.reshape(depth_arr.shape[:2]), blur_type=None)
        else:
            # simple fallback: ensure (H,W) float32
            depth_arr = depth_arr.astype(np.float32)

        # ── 2. robot pose (HabitatMixin._cache_observations) ─────────────────
        gps_arr = np.asarray(gps).flatten()
        x, y = float(gps_arr[0]), float(gps_arr[1])
        camera_yaw = float(np.asarray(compass).ravel()[0])
        # Habitat GPS: west is negative → flip y (exact vlfm line)
        camera_position = np.array([x, -y, self._camera_height])
        robot_xy = camera_position[:2]
        tf_camera_to_episodic = xyz_yaw_to_tf_matrix(camera_position, camera_yaw)

        # ── 3. ObstacleMap (HabitatMixin._cache_observations) ─────────────────
        self._obstacle_map.update_map(
            depth_arr,
            tf_camera_to_episodic,
            self._min_depth,
            self._max_depth,
            self._fx,
            self._fy,
            self._camera_fov,
        )
        self._obstacle_map.update_agent_traj(robot_xy, camera_yaw)

        # ── 4. ValueMap (BaseITMPolicy._update_value_map) ────────────────────
        rgb_arr = np.asarray(rgb)
        itm = self._get_itm()
        target = self._target_object.replace("|", "/")
        cosines: List[float] = [
            itm.cosine(
                rgb_arr,
                p.strip().replace("target_object", target),
            )
            for p in self._text_prompt.split(PROMPT_SEPARATOR)
            if p.strip()
        ]
        self._value_map.update_map(
            np.array(cosines),
            depth_arr,
            tf_camera_to_episodic,
            self._min_depth,
            self._max_depth,
            self._camera_fov,
        )
        self._value_map.update_agent_traj(robot_xy, camera_yaw)

        # ── 5. Cache robot pose (mirrors _observations_cache["robot_xy","robot_heading"]) ──
        self.robot_xy = robot_xy.copy()
        self.robot_heading = camera_yaw

    # ──────────────────────────────────────────────────────────────────────────
    def get_local_patch(self, size: int = 128) -> Tuple[np.ndarray, np.ndarray]:
        """Return a (value_patch, obstacle_patch) pair centred on the robot.

        Matches exactly the original VLMN/map_manager.py ``get_local_patch()``:
          - A square grid of ``size × size`` pixels
          - Centred at ``robot_xy`` in world metres
          - Rotated to align with ``robot_heading`` (forward = up / row 0)
          - Sampled bi-linearly from the global ObstacleMap and ValueMap

        This is what the Uni-NaVid map projector was trained on.  The reward
        calculator continues to use the raw global maps via
        ``get_value_at_position()``.
        """
        if (
            self._value_map is None
            or self._obstacle_map is None
            or self.robot_xy is None
            or self.robot_heading is None
        ):
            zero = np.zeros((size, size), dtype=np.float32)
            return zero.copy(), np.stack([zero, zero, zero], axis=0)

        # ---- sample global maps onto the heading-aligned local grid ---------
        value_state = self._value_map._value_map[..., 0].astype(np.float32)  # (H, W)
        occ_state = self._obstacle_map._map.astype(np.float32)
        exp_state = getattr(self._obstacle_map, "explored_area", np.zeros_like(occ_state)).astype(np.float32)
        nav_state = getattr(self._obstacle_map, "_navigable_map", np.zeros_like(occ_state)).astype(np.float32)

        world_pts = self._local_world_grid(size)  # (size*size, 2)
        v_rows, v_cols = self._sample_pixels(self._value_map, world_pts, value_state.shape)
        o_rows, o_cols = self._sample_pixels(self._obstacle_map, world_pts, occ_state.shape)

        value_patch = np.nan_to_num(
            value_state[v_rows, v_cols].reshape(size, size), nan=0.0
        ).astype(np.float32)
        occ_patch = np.clip(occ_state[o_rows, o_cols].reshape(size, size), 0.0, 1.0).astype(np.float32)
        exp_patch = np.clip(exp_state[o_rows, o_cols].reshape(size, size), 0.0, 1.0).astype(np.float32)
        nav_patch = np.clip(nav_state[o_rows, o_cols].reshape(size, size), 0.0, 1.0).astype(np.float32)
        obstacle_patch = np.stack([occ_patch, exp_patch, nav_patch], axis=0)  # (3, size, size)
        return value_patch, obstacle_patch

    def _local_world_grid(self, size: int) -> np.ndarray:
        """(size*size, 2) world-frame points for a heading-aligned local patch."""
        ppm = self._obstacle_map.pixels_per_meter
        half = size // 2
        m_per_px = 1.0 / ppm
        forward = (half - np.arange(size)) * m_per_px   # row 0 = furthest forward
        left    = (half - np.arange(size)) * m_per_px
        fwd_grid  = np.repeat(forward[:, None], size, axis=1)   # (size, size)
        left_grid = np.repeat(left[None, :],    size, axis=0)
        local_coords = np.stack((fwd_grid, left_grid), axis=-1).reshape(-1, 2)  # (N,2)
        rotation = get_rotation_matrix(self.robot_heading)
        world_offsets = local_coords @ rotation.T
        return self.robot_xy.reshape(1, 2) + world_offsets  # (N, 2)

    @staticmethod
    def _sample_pixels(
        map_obj: Any,
        world_pts: np.ndarray,
        grid_shape: Tuple[int, int],
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Convert world points → (rows, cols) indices clamped to grid_shape."""
        cols_rows = map_obj._xy_to_px(world_pts)   # (N, 2): [col, row]
        rows = np.clip(cols_rows[:, 1], 0, grid_shape[0] - 1)
        cols = np.clip(cols_rows[:, 0], 0, grid_shape[1] - 1)
        return rows, cols

    # ──────────────────────────────────────────────────────────────────────────
    def get_value_at_position(
        self,
        robot_xy: np.ndarray,
        radius: float = 0.5,
    ) -> float:
        """Query the global value map at a world coordinate position.

        Mirrors exactly how ``BaseITMPolicy._sort_frontiers_by_value`` uses
        ``ValueMap.sort_waypoints``::

            sorted_pts, sorted_values = self._value_map.sort_waypoints(
                frontiers, 0.5
            )

        We pass a single-element waypoint array (the agent position) to get
        the value at that point with the specified pixel-radius average.

        Parameters
        ----------
        robot_xy : (2,) array  world metres [x, y]
        radius   : float       radius in metres for averaging (default 0.5)

        Returns
        -------
        float  – max-channel value ∈ [0, 1] at agent position
        """
        xy = np.array([robot_xy], dtype=np.float64)  # shape (1, 2)
        _, values = self._value_map.sort_waypoints(xy, radius)
        # values[0] is float if single-channel, tuple if multi-channel
        v = values[0]
        if isinstance(v, (tuple, list)):
            return float(max(v))
        return float(v)

    # ──────────────────────────────────────────────────────────────────────────
    # Helpers
    # ──────────────────────────────────────────────────────────────────────────

    def _get_itm(self):
        """Lazy-init BLIP2ITMClient; fall back to zeros if server is down."""
        if self._itm is None:
            if os.environ.get("DISABLE_VALUE_MAP", "").lower() in ("1", "true"):
                self._itm = _ZerosBLIP()
            else:
                try:
                    self._itm = BLIP2ITMClient(port=self._blip2itm_port)
                except Exception as exc:
                    warnings.warn(
                        f"BLIP2ITMClient init failed ({exc}); using zero cosines.",
                        RuntimeWarning,
                    )
                    self._itm = _ZerosBLIP()
        return self._itm
