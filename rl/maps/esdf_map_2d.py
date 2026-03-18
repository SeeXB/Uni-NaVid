"""
Pure-Python 2D Euclidean Signed Distance Field (ESDF) map.

No ROS required.  The algorithm mirrors the separable-pass approach used in
sdf_map2d.cpp but relies on scipy's distance_transform_edt for the heavy
lifting, which is identical in accuracy and significantly faster in Python.

Usage
-----
    esdf = ESDFMap2D(resolution=0.05, map_size_x=10.0, map_size_y=10.0)
    esdf.update(occupancy_grid)              # np.ndarray bool (H, W), True=occupied
    dist = esdf.get_distance(xy)             # meters, np.ndarray shape (N,)
    safe = esdf.is_safe(xy, margin=0.25)     # bool, np.ndarray shape (N,)
"""

from __future__ import annotations

from typing import Optional, Tuple

import numpy as np
from scipy.ndimage import distance_transform_edt


class ESDFMap2D:
    """2-D Euclidean Signed Distance Field built from a binary occupancy grid.

    Coordinate convention follows ObstacleMap / BaseMap:
      - origin is map_min = (-size_x/2, -size_y/2)
      - x grows rightward, y grows upward

    Parameters
    ----------
    resolution : float
        Metres per grid cell (default 0.05 m = 5 cm).
    map_size_x : float
        Map width in metres (default 10 m).
    map_size_y : float
        Map height in metres (default 10 m).
    inflation : float
        Extra inflation radius added on top of the raw SDF (metres).
        Equivalent to ``obstacles_inflation`` in sdf_map2d.cpp.
    signed : bool
        If True the returned distances inside obstacles are negative.
        Obstacle avoidance only needs the unsigned version, but having the
        signed version helps visualisation.
    """

    def __init__(
        self,
        resolution: float = 0.05,
        map_size_x: float = 10.0,
        map_size_y: float = 10.0,
        inflation: float = 0.0,
        signed: bool = False,
    ) -> None:
        self.resolution = float(resolution)
        self.inflation = float(inflation)
        self.signed = bool(signed)

        self._origin = np.array([-map_size_x / 2.0, -map_size_y / 2.0], dtype=np.float64)
        # number of cells along each axis
        self._nx = int(np.ceil(map_size_x / resolution))
        self._ny = int(np.ceil(map_size_y / resolution))

        # Distance buffer (metres).  Positive = free, negative = inside obstacle
        # (only when signed=True), 0 when unknown / uninitialized.
        self._dist: np.ndarray = np.zeros((self._ny, self._nx), dtype=np.float32)
        self._occupancy: Optional[np.ndarray] = None  # last ingested grid

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def reset(self) -> None:
        """Clear the distance field and cached occupancy."""
        self._dist.fill(0.0)
        self._occupancy = None

    def update(self, occupancy: np.ndarray) -> None:
        """Recompute the ESDF from *occupancy*.

        Parameters
        ----------
        occupancy : np.ndarray, shape (H, W), dtype bool or uint8
            True / 1 means occupied.  The grid must match the map dimensions
            set at construction time (i.e. shape == (ny, nx)).  If the shape
            is different the grid will be resized to fit using nearest-
            neighbour interpolation so that the caller can pass the raw
            ObstacleMap._map directly.
        """
        occ = np.asarray(occupancy, dtype=bool)

        # Resize if needed (e.g., ObstacleMap uses a different pixel/meter ratio)
        if occ.shape != (self._ny, self._nx):
            from scipy.ndimage import zoom  # lazy import
            zy = self._ny / occ.shape[0]
            zx = self._nx / occ.shape[1]
            occ = zoom(occ.astype(np.float32), (zy, zx), order=0) > 0.5

        self._occupancy = occ

        # --- unsigned EDT of FREE cells (distance to nearest obstacle) ----------
        # distance_transform_edt returns distance in *pixel* units when
        # sampling is not provided; we pass sampling=resolution to get metres.
        free_dist = distance_transform_edt(~occ, sampling=self.resolution).astype(np.float32)

        if self.inflation > 0.0:
            free_dist = free_dist - self.inflation  # shift inward

        if self.signed:
            # inside-obstacle distance (always >= 0, will be negated)
            occ_dist = distance_transform_edt(occ, sampling=self.resolution).astype(np.float32)
            self._dist = np.where(occ, -occ_dist, free_dist)
        else:
            self._dist = free_dist

    def update_from_obstacle_map(self, obstacle_map) -> None:  # type: ignore[type-arg]
        """Convenience wrapper: pull the occupancy from a vlfm ObstacleMap.

        Parameters
        ----------
        obstacle_map : ObstacleMap
            The obstacle map whose ``._map`` attribute contains the bool grid.
        """
        self.update(obstacle_map._map)

    # ------------------------------------------------------------------
    # Query
    # ------------------------------------------------------------------

    def _xy_to_idx(self, xy: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """Convert world (x, y) → grid (row, col).  Out-of-bounds → clipped."""
        col = np.rint((xy[:, 0] - self._origin[0]) / self.resolution).astype(int)
        row = np.rint((xy[:, 1] - self._origin[1]) / self.resolution).astype(int)
        row = np.clip(row, 0, self._ny - 1)
        col = np.clip(col, 0, self._nx - 1)
        return row, col

    def get_distance(self, xy: np.ndarray) -> np.ndarray:
        """Return the ESDF distance (metres) at each world point in *xy*.

        Parameters
        ----------
        xy : np.ndarray, shape (N, 2) or (2,)
            World coordinates in metres.

        Returns
        -------
        np.ndarray, shape (N,)
            Distance to nearest obstacle (positive = free, negative = inside
            obstacle when signed=True).
        """
        xy = np.atleast_2d(xy).astype(np.float64)
        row, col = self._xy_to_idx(xy)
        return self._dist[row, col]

    def is_safe(
        self,
        xy: np.ndarray,
        margin: float = 0.25,
    ) -> np.ndarray:
        """Return True if each point is at least *margin* metres from obstacles.

        Parameters
        ----------
        xy : np.ndarray, shape (N, 2) or (2,)
        margin : float
            Safety margin in metres.

        Returns
        -------
        np.ndarray of bool, shape (N,)
        """
        return self.get_distance(xy) >= margin

    def get_gradient(self, xy: np.ndarray) -> np.ndarray:
        """Bilinear-interpolated gradient of the SDF at *xy*.

        Returns the unit vector pointing away from the nearest obstacle.
        Useful for repulsive potential-field planning.

        Parameters
        ----------
        xy : np.ndarray, shape (N, 2) or (2,)

        Returns
        -------
        np.ndarray, shape (N, 2)
            Gradient direction (dx, dy) in world space.
        """
        xy = np.atleast_2d(xy).astype(np.float64)
        # Use central differences on the distance field
        col_f = (xy[:, 0] - self._origin[0]) / self.resolution
        row_f = (xy[:, 1] - self._origin[1]) / self.resolution

        row0 = np.clip(np.floor(row_f).astype(int), 0, self._ny - 1)
        row1 = np.clip(row0 + 1, 0, self._ny - 1)
        col0 = np.clip(np.floor(col_f).astype(int), 0, self._nx - 1)
        col1 = np.clip(col0 + 1, 0, self._nx - 1)

        dr = row_f - row0
        dc = col_f - col0

        # bilinear dist
        d00 = self._dist[row0, col0]
        d01 = self._dist[row0, col1]
        d10 = self._dist[row1, col0]
        d11 = self._dist[row1, col1]

        # gradient w.r.t. (col, row)
        grad_col = (1 - dr) * (d01 - d00) + dr * (d11 - d10)
        grad_row = (1 - dc) * (d10 - d00) + dc * (d11 - d01)

        # convert pixel gradient to world (x=col, y=row)
        grad_x = grad_col / self.resolution
        grad_y = grad_row / self.resolution
        grad = np.stack([grad_x, grad_y], axis=-1)
        return grad

    # ------------------------------------------------------------------
    # Visualisation
    # ------------------------------------------------------------------

    def visualize(self, clip_dist: float = 3.0) -> np.ndarray:
        """Return an HxWx3 uint8 image of the distance field (inferno colormap).

        Parameters
        ----------
        clip_dist : float
            Values above this distance are treated as the maximum (avoids
            large open areas dominating the colour range).
        """
        try:
            import cv2

            d = np.clip(self._dist, 0.0, clip_dist)
            d_norm = (d / clip_dist * 255).astype(np.uint8)
            colored = cv2.applyColorMap(d_norm, cv2.COLORMAP_INFERNO)
            return colored
        except ImportError:
            # Fallback: grayscale numpy array
            d = np.clip(self._dist, 0.0, clip_dist)
            gray = (d / clip_dist * 255).astype(np.uint8)
            return np.stack([gray, gray, gray], axis=-1)

    # ------------------------------------------------------------------
    # Properties
    # ------------------------------------------------------------------

    @property
    def distance_map(self) -> np.ndarray:
        """The raw distance field array, shape (ny, nx), float32."""
        return self._dist

    @property
    def shape(self) -> Tuple[int, int]:
        return (self._ny, self._nx)

    @property
    def origin(self) -> np.ndarray:
        """World coordinate of the (0, 0) grid cell."""
        return self._origin.copy()
