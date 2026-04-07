"""
EpisodeVideoRecorder
====================
Captures per-step visualisation frames for one ObjectNav episode and
encodes them to an H.264 MP4 via ffmpeg (stdin pipe — no temp files).

Frame layout  (frame_width × frame_height, default 960 × 480):
┌──────────────────────┬──────────────────────┐
│                      │   value-map heatmap  │
│    RGB observation   │   (top  half)        │
│      (left half)     ├──────────────────────┤
│                      │   obstacle map       │
│                      │   (bottom half)      │
└──────────────────────┴──────────────────────┘
Text overlay (top-left): step / action / reward / success / target
"""
from __future__ import annotations

import io
import logging
import os
import subprocess
from typing import Dict, List, Optional

import cv2
import numpy as np

logger = logging.getLogger(__name__)


class EpisodeVideoRecorder:
    """
    Usage::

        rec = EpisodeVideoRecorder("/path/to/ep0001.mp4")
        for every step:
            rec.add_frame(rgb, value_patch, obstacle_patch, info)
        saved = rec.close()   # returns output path, or "" on failure
    """

    def __init__(
        self,
        output_path: str,
        fps: int = 5,
        frame_width: int = 960,
        frame_height: int = 480,
    ) -> None:
        os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)
        self.output_path = output_path
        self.fps = fps
        self.frame_width = frame_width
        self.frame_height = frame_height

        # Half-width for each panel
        self._panel_w = frame_width // 2
        self._panel_h = frame_height

        # Frames buffered as encoded bytes for ffmpeg stdin
        self._raw_frames: List[bytes] = []
        self._n_frames = 0

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def add_frame(
        self,
        rgb: np.ndarray,           # (H, W, 3) uint8
        value_patch: np.ndarray,   # (H, W) float32  — value map local patch
        obstacle_patch: np.ndarray,  # (3, H, W) float32  — [occ, explored, navigable]
        info: Optional[Dict] = None,
        action_id: Optional[int] = None,
    ) -> None:
        """Compose one visualisation frame and buffer it."""
        frame = self._compose_frame(rgb, value_patch, obstacle_patch, info, action_id)
        # Convert to raw bytes (RGB24)
        self._raw_frames.append(frame.tobytes())
        self._n_frames += 1

    def close(self) -> str:
        """
        Encode all buffered frames via ffmpeg and write to *output_path*.
        Returns the output path on success, empty string if no frames were
        recorded or if ffmpeg fails.
        """
        if self._n_frames == 0:
            logger.warning("[VideoRecorder] no frames recorded, skipping %s", self.output_path)
            return ""

        ffmpeg_cmd = [
            "ffmpeg", "-y",
            "-f", "rawvideo",
            "-pixel_format", "rgb24",
            "-video_size", f"{self.frame_width}x{self.frame_height}",
            "-framerate", str(self.fps),
            "-i", "pipe:0",
            "-c:v", "libx264",
            "-pix_fmt", "yuv420p",
            "-crf", "23",
            "-preset", "fast",
            "-loglevel", "error",
            self.output_path,
        ]

        try:
            proc = subprocess.Popen(
                ffmpeg_cmd,
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
            )
            raw = b"".join(self._raw_frames)
            _, stderr = proc.communicate(input=raw, timeout=120)
            if proc.returncode != 0:
                logger.error(
                    "[VideoRecorder] ffmpeg returned %d for %s\n%s",
                    proc.returncode,
                    self.output_path,
                    stderr.decode(errors="replace"),
                )
                return ""
            logger.info(
                "[VideoRecorder] saved %d-frame video (%d steps) → %s",
                self._n_frames,
                self._n_frames,
                self.output_path,
            )
            return self.output_path
        except FileNotFoundError:
            logger.error("[VideoRecorder] ffmpeg not found — install with: sudo apt install ffmpeg")
            return ""
        except subprocess.TimeoutExpired:
            proc.kill()
            logger.error("[VideoRecorder] ffmpeg timed out encoding %s", self.output_path)
            return ""
        finally:
            self._raw_frames.clear()

    # ------------------------------------------------------------------
    # Frame composition helpers
    # ------------------------------------------------------------------

    def _compose_frame(
        self,
        rgb: np.ndarray,
        value_patch: np.ndarray,
        obstacle_patch: np.ndarray,
        info: Optional[Dict],
        action_id: Optional[int],
    ) -> np.ndarray:
        """Return a (frame_height, frame_width, 3) uint8 RGB frame."""
        left = self._make_rgb_panel(rgb)
        right = self._make_map_panel(value_patch, obstacle_patch)
        frame = np.concatenate([left, right], axis=1)  # (H, W, 3)
        self._draw_overlay(frame, info, action_id)
        return frame

    def _make_rgb_panel(self, rgb: np.ndarray) -> np.ndarray:
        """Resize RGB obs to (panel_h, panel_w, 3)."""
        if rgb is None or rgb.size == 0:
            return np.zeros((self._panel_h, self._panel_w, 3), dtype=np.uint8)
        img = rgb.astype(np.uint8)
        img = cv2.resize(img, (self._panel_w, self._panel_h), interpolation=cv2.INTER_LINEAR)
        return img  # still RGB (no BGR conversion needed — we stay in RGB throughout)

    def _make_map_panel(
        self,
        value_patch: np.ndarray,
        obstacle_patch: np.ndarray,
    ) -> np.ndarray:
        """
        Build the right panel:
          top    half → value_patch colorised (JET heat-map)
          bottom half → obstacle map (occupancy + explored overlay)
        """
        half_h = self._panel_h // 2
        w = self._panel_w

        # ---- value map (top) ----------------------------------------
        top = self._colorise_value(value_patch, (w, half_h))

        # ---- obstacle map (bottom) ----------------------------------
        bot = self._colorise_obstacle(obstacle_patch, (w, self._panel_h - half_h))

        return np.concatenate([top, bot], axis=0)

    @staticmethod
    def _colorise_value(patch: np.ndarray, size_wh) -> np.ndarray:
        """Convert a float value patch to a colourised uint8 image (RGB)."""
        w, h = size_wh
        if patch is None or patch.size == 0:
            blank = np.zeros((h, w, 3), dtype=np.uint8)
            cv2.putText(blank, "value map N/A", (5, h // 2),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1)
            return blank

        p = np.array(patch, dtype=np.float32)
        if p.ndim == 3:
            # (H, W, C) — take max or mean over channels
            p = p.max(axis=-1)

        # Normalise to [0, 255]
        vmin, vmax = float(p.min()), float(p.max())
        if vmax > vmin:
            p = (p - vmin) / (vmax - vmin)
        else:
            p = np.zeros_like(p)
        p_uint8 = (p * 255).astype(np.uint8)

        # Apply JET colourmap (returns BGR)
        coloured_bgr = cv2.applyColorMap(p_uint8, cv2.COLORMAP_JET)
        coloured_rgb = cv2.cvtColor(coloured_bgr, cv2.COLOR_BGR2RGB)
        resized = cv2.resize(coloured_rgb, (w, h), interpolation=cv2.INTER_NEAREST)
        cv2.putText(resized, "value map", (4, 14),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1, cv2.LINE_AA)
        return resized

    @staticmethod
    def _colorise_obstacle(patch: np.ndarray, size_wh) -> np.ndarray:
        """
        obstacle_patch shape: (3, H, W) — channels:
            0: occupancy   (1 = occupied)
            1: explored    (1 = explored free)
            2: navigable   (1 = navigable)
        Renders a colour-coded bird's-eye map (RGB output).
        """
        w, h = size_wh
        if patch is None or patch.size == 0:
            blank = np.zeros((h, w, 3), dtype=np.uint8)
            cv2.putText(blank, "obstacle map N/A", (5, h // 2),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1)
            return blank

        p = np.array(patch, dtype=np.float32)
        if p.ndim == 2:
            p = p[np.newaxis]  # add channel dim

        C = p.shape[0]

        # Background: dark grey
        canvas = np.full((p.shape[1], p.shape[2], 3), 30, dtype=np.uint8)

        # Explored free → light blue
        if C > 1:
            explored_mask = (p[1] > 0.5)
            canvas[explored_mask] = [100, 149, 237]  # cornflower blue

        # Navigable → white
        if C > 2:
            nav_mask = (p[2] > 0.5)
            canvas[nav_mask] = [220, 220, 220]

        # Occupied → red
        occ_mask = (p[0] > 0.5)
        canvas[occ_mask] = [220, 60, 60]

        resized = cv2.resize(canvas, (w, h), interpolation=cv2.INTER_NEAREST)
        cv2.putText(resized, "obstacle map", (4, 14),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1, cv2.LINE_AA)
        return resized

    @staticmethod
    def _draw_overlay(frame: np.ndarray, info: Optional[Dict], action_id: Optional[int]) -> None:
        """Draw text overlay on the left RGB panel in-place."""
        if info is None:
            info = {}

        ACTION_NAMES = {0: "STOP", 1: "FWD", 2: "LEFT", 3: "RIGHT", 4: "LOOK_UP", 5: "LOOK_DN"}
        act_str = ACTION_NAMES.get(action_id, str(action_id)) if action_id is not None else "?"

        phase = "target" if info.get("target_phase_active") else "frontier"
        lines = [
            f"step={info.get('step', '?')}  act={act_str}",
            f"r={info.get('r_total', 0.0):.3f}  (fr={info.get('r_frontier', 0.0):.2f} "
            f"tg={info.get('r_target', 0.0):.2f} es={info.get('r_esdf', 0.0):.2f})",
            f"mode={info.get('frontier_mode', '-')}  phase={phase}  "
            f"tgt={info.get('target_detection_mode', 'id')}",
            f"dist={info.get('distance_to_goal', 0.0):.2f}m  "
            f"det={int(bool(info.get('target_detected', False)))}  "
            f"src={info.get('target_detected_source', 'none')}  "
            f"px={int(info.get('target_visible_pixels', 0))}",
        ]

        x, y0, dy = 6, 22, 18
        for i, line in enumerate(lines):
            y = y0 + i * dy
            # Shadow
            cv2.putText(frame, line, (x + 1, y + 1),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.42, (0, 0, 0), 2, cv2.LINE_AA)
            # Text
            cv2.putText(frame, line, (x, y),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.42, (240, 240, 60), 1, cv2.LINE_AA)
