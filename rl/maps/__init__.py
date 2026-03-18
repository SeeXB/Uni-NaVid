# ---------------------------------------------------------------
# Unified map exports for Uni-NaVid RL
#
# VLFM maps are vendored under rl/vlfm/ (unmodified copy of
# navid_ws/vlfm/vlfm/).  rl/ is always on sys.path so
# `from vlfm.mapping.xxx import Xxx` resolves locally.
# ---------------------------------------------------------------
from __future__ import annotations
import sys
from pathlib import Path

# Ensure rl/ is on sys.path so local vlfm/ is found first
_RL_ROOT = Path(__file__).resolve().parents[1]
if str(_RL_ROOT) not in sys.path:
    sys.path.insert(0, str(_RL_ROOT))

# Our ESDF map (pure-Python, no ROS)
from .esdf_map_2d import ESDFMap2D  # noqa: E402

# VLFM-based raster maps (unmodified, do not edit)
from vlfm.mapping.base_map import BaseMap  # noqa: E402
from vlfm.mapping.obstacle_map import ObstacleMap  # noqa: E402
from vlfm.mapping.value_map import ValueMap  # noqa: E402
from vlfm.mapping.frontier_map import FrontierMap  # noqa: E402
from vlfm.mapping.traj_visualizer import TrajectoryVisualizer  # noqa: E402

__all__ = [
    # ESDF (custom)
    "ESDFMap2D",
    # VLFM maps (vendored, unmodified)
    "BaseMap",
    "ObstacleMap",
    "ValueMap",
    "FrontierMap",
    "TrajectoryVisualizer",
]
