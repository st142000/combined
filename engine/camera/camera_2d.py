"""
2D Camera Subsystem
Provides 2D orthographic camera with coordinate transformations, logical scaling, and auto-zoom.
"""

import math
from typing import Any, Optional, Tuple
import skia
from engine.camera.drift import CameraDrift, resolve_camera_drift_sample
from engine.core.rect import compute_viewport_fit

__all__ = ["Camera2D"]


class _CameraContext:
    """Context manager that concatenates a camera matrix onto a Skia canvas."""

    __slots__ = ("canvas", "matrix")

    def __init__(self, canvas: skia.Canvas, matrix: skia.Matrix):
        """Bind target canvas and 3x3 Skia transformation matrix."""
        self.canvas = canvas
        self.matrix = matrix

    def __enter__(self):
        """Save canvas state and concatenate the camera transform."""
        self.canvas.save()
        self.canvas.concat(self.matrix)
        return self.canvas

    def __exit__(self, exc_type, exc_val, exc_tb):
        """Restore the previous canvas state."""
        del exc_type, exc_val, exc_tb
        self.canvas.restore()


class Camera2D:
    """
    2D camera with position, zoom, rotation, and procedural handheld drift.

    zoom is auto-computed as screen_w / logical_w so that one logical pixel
    maps to exactly the right number of screen pixels at any resolution.

    World space  → all scene content (objects, diagrams, characters).
    Screen space → HUD, overlays, dialogue boxes (use raw screen coords directly).
    """

    def __init__(self,
                 x: float = 0,
                 y: float = 0,
                 screen_w: int = 1920,
                 screen_h: int = 1080,
                 logical_w: int = 1920,
                 logical_h: int = 1080,
                 rotation: float = 0.0):
        """Initialize the 2D camera viewport and base orthographic zoom."""
        self.x = float(x)
        self.y = float(y)
        self.rotation = float(rotation)
        self.screen_w  = int(screen_w)
        self.screen_h  = int(screen_h)
        self.logical_w = int(logical_w)
        self.logical_h = int(logical_h)

        # zoom = uniform aspect-preserving scale factor from logical → screen pixels
        # e.g.  1920×1080 scene on 960×540 DEV window → zoom = 0.5
        #        1920×1080 scene on 2560×1440 2K       → zoom = 1.3333
        self.base_zoom, _, _, _, _ = compute_viewport_fit(
            self.screen_w, self.screen_h, self.logical_w, self.logical_h
        )
        self.zoom: float = self.base_zoom

        # Procedural handheld camera drift
        self.time_sec: float = 0.0
        self.drift_enabled: bool = False
        self.drift: Optional[Any] = None
        self.drift_timeline: Optional[Any] = None

    @property
    def zoom_factor(self) -> float:
        """Relative magnification multiplier (1.0 = neutral 1080p framing)."""
        base = getattr(self, "base_zoom", self.screen_w / max(1.0, float(self.logical_w)))
        return self.zoom / max(1e-6, base)

    @zoom_factor.setter
    def zoom_factor(self, factor: float):
        """Set camera zoom relative to the baseline viewport magnification."""
        base = getattr(self, "base_zoom", self.screen_w / max(1.0, float(self.logical_w)))
        self.zoom = base * float(factor)

    def zoom_to(
        self,
        world_x: float,
        world_y: float,
        factor: float = 1.0,
        progress: float = 1.0,
        origin_x: float = 0.0,
        origin_y: float = 0.0,
        origin_factor: float = 1.0,
    ) -> None:
        """
        Studio-grade smooth camera zoom and pan towards a World Space target.
        Interpolates between origin and target based on progress (0.0 to 1.0).
        """
        p = max(0.0, min(1.0, float(progress)))
        self.x = origin_x + (world_x - origin_x) * p
        self.y = origin_y + (world_y - origin_y) * p
        self.zoom_factor = origin_factor + (factor - origin_factor) * p

    def enable_handheld_drift(
        self,
        enabled: bool = True,
        preset: str = "subtle",
        amplitude: float = 1.0,
        frequency: float = 1.0,
        roll_scale: float = 1.0,
        zoom_scale: float = 1.0,
        seed: int = 42,
        pause_gain: float = 0.75,
        timeline: Optional[Any] = None,
    ) -> "Camera2D":
        """
        Enables organic handheld / steadicam camera drift and lens breathing.
        Presets: 'subtle', 'handheld', 'cinematic', 'drone', 'wobble'.
        """
        self.drift_enabled = enabled
        if timeline is not None:
            self.drift_timeline = timeline
        if enabled:
            self.drift = CameraDrift(
                preset=preset,
                amplitude=amplitude,
                frequency=frequency,
                roll_scale=roll_scale,
                zoom_scale=zoom_scale,
                seed=seed,
                pause_gain=pause_gain,
            )
        return self

    def bind_timeline(self, timeline: Any) -> "Camera2D":
        """Binds a ``SceneTimeline`` so camera drift gently expands during narrator pauses."""
        self.drift_timeline = timeline
        return self

    def get_effective_pose(self, time_sec: Optional[float] = None) -> Tuple[float, float, float, float]:
        """Returns instantaneous effective (x, y, zoom, rotation_deg)."""
        if not self.drift_enabled or self.drift is None:
            return (self.x, self.y, self.zoom, self.rotation)

        t = self.time_sec if time_sec is None else float(time_sec)
        sample, _ = resolve_camera_drift_sample(self, t)
        eff_x = self.x + sample.dx
        eff_y = self.y + sample.dy
        eff_zoom = max(1e-6, self.zoom * max(1e-3, 1.0 + sample.dzoom))
        eff_rot = self.rotation + sample.droll
        return (eff_x, eff_y, eff_zoom, eff_rot)

    def get_matrix(self, time_sec: Optional[float] = None) -> skia.Matrix:
        """Computes Skia 3x3 transformation matrix mapping world to screen coords."""
        eff_x, eff_y, eff_zoom, eff_rot = self.get_effective_pose(time_sec)
        cx, cy = self.screen_w * 0.5, self.screen_h * 0.5

        m = skia.Matrix()
        m.postTranslate(-eff_x, -eff_y)
        m.postScale(eff_zoom, eff_zoom)
        if abs(eff_rot) > 0.001:
            m.postRotate(eff_rot)
        m.postTranslate(cx, cy)
        return m

    def apply(self, canvas: skia.Canvas, time_sec: Optional[float] = None):
        """Context manager to render through this 2D camera."""
        return _CameraContext(canvas, self.get_matrix(time_sec))

    def transform(self, wx: float, wy: float, time_sec: Optional[float] = None) -> Tuple[float, float]:
        """World (logical) coords → screen pixel coords."""
        eff_x, eff_y, eff_zoom, eff_rot = self.get_effective_pose(time_sec)
        if abs(eff_rot) > 0.001:
            # Full 2D affine rotation
            rad = math.radians(eff_rot)
            cos_r, sin_r = math.cos(rad), math.sin(rad)
            dx = (wx - eff_x) * eff_zoom
            dy = (wy - eff_y) * eff_zoom
            sx = dx * cos_r - dy * sin_r + self.screen_w * 0.5
            sy = dx * sin_r + dy * cos_r + self.screen_h * 0.5
            return sx, sy
        else:
            sx = (wx - eff_x) * eff_zoom + self.screen_w * 0.5
            sy = (wy - eff_y) * eff_zoom + self.screen_h * 0.5
            return sx, sy

    def inverse_transform(self, sx: float, sy: float, time_sec: Optional[float] = None) -> Tuple[float, float]:
        """Screen pixel coords → world (logical) coords."""
        eff_x, eff_y, eff_zoom, eff_rot = self.get_effective_pose(time_sec)
        safe_zoom = eff_zoom if abs(eff_zoom) > 1e-6 else (1e-6 if eff_zoom >= 0.0 else -1e-6)
        if abs(eff_rot) > 0.001:
            rad = math.radians(-eff_rot)
            cos_r, sin_r = math.cos(rad), math.sin(rad)
            dx = sx - self.screen_w * 0.5
            dy = sy - self.screen_h * 0.5
            rx = dx * cos_r - dy * sin_r
            ry = dx * sin_r + dy * cos_r
            wx = rx / safe_zoom + eff_x
            wy = ry / safe_zoom + eff_y
            return wx, wy
        else:
            wx = (sx - self.screen_w * 0.5) / safe_zoom + eff_x
            wy = (sy - self.screen_h * 0.5) / safe_zoom + eff_y
            return wx, wy

    def scale(self, logical_size: float) -> float:
        """Convert a logical size/radius/width to screen pixels."""
        return logical_size * self.zoom

