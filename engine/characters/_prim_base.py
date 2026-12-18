"""
Foundational articulated pivot and geometric primitive MObjects for characters.
"""

import math
from typing import Any, Optional, Tuple
import skia

from engine.nodes import Node
from engine.core.surface import Surface, _parse_color
from ._prim_face import _draw_realistic_eye_canvas


WHITE: Tuple[int, int, int] = (255, 255, 255)
FEATURE_COLOR: Tuple[int, int, int] = (30, 30, 30)
MOUTH_COLOR: Tuple[int, int, int] = (200, 50, 50)


class PivotObject(Node):
    """Base class for objects that rotate around a specific pivot point."""

    def __init__(self, pivot: Tuple[float, float] = (0, 0), **kwargs):
        """Initialize instance state."""
        super().__init__(**kwargs)
        self.pivot = pivot
        self._visual_rotation = 0.0

    @property
    def rotation(self) -> float:
        """Returns the visual rotation angle in degrees."""
        return self._visual_rotation

    @rotation.setter
    def rotation(self, val: float) -> None:
        """Sets the visual rotation angle in degrees."""
        self._visual_rotation = val


class PuppetSegment(PivotObject):
    """A body segment (limb) drawn as a rounded line segment with native Skia caps."""

    def __init__(self, length: float, thickness: float = 16, cap_radius: float = 8, pivot_offset: Tuple[float, float] = (0, 0), **kwargs):
        """Initialize instance state."""
        super().__init__(**kwargs)
        self.length = length
        self.thickness = thickness
        self.cap_radius = cap_radius
        self.pivot_offset = pivot_offset

    def draw(self, surface: Surface, camera=None) -> None:
        """Renders the rounded limb segment onto `surface`."""
        if not self.visible or self.opacity <= 0:
            return
        cx, cy, sc = self.resolve_screen_transform(surface, camera)
        rot_rad = math.radians(self.rotation)
        end_x, end_y = cx + self.length * sc * math.cos(rot_rad), cy + self.length * sc * math.sin(rot_rad)
        canvas = surface.canvas if hasattr(surface, "canvas") else surface
        paint = skia.Paint(
            Color=_parse_color(self.color, self.opacity / 255.0),
            Style=skia.Paint.kStroke_Style,
            StrokeWidth=max(1.0, float(round(self.thickness * sc))),
            StrokeCap=skia.Paint.kRound_Cap,
            AntiAlias=True,
        )
        canvas.drawLine(float(cx), float(cy), float(end_x), float(end_y), paint)


class PuppetCircle(Node):
    """A simple circle primitive rendered directly to the Skia canvas."""

    def __init__(self, radius: float, filled: bool = True, stroke_width: int = 0, config: Optional[Any] = None, **kwargs):
        """Initialize instance state."""
        self.config = config
        super().__init__(**kwargs)
        self.radius = radius
        self.filled = filled
        self.stroke_width = stroke_width

    def draw(self, surface: Surface, camera=None) -> None:
        """Renders the circle primitive onto `surface`."""
        if not self.visible or self.opacity <= 0:
            return
        cx, cy, sc = self.resolve_screen_transform(surface, camera)
        r = max(1.0, float(self.radius * sc))
        stroke_w = float(self.stroke_width * sc) if not self.filled and self.stroke_width > 0 else 0.0
        canvas = surface.canvas if hasattr(surface, "canvas") else surface
        paint = skia.Paint(
            Color=_parse_color(self.color, self.opacity / 255.0),
            Style=skia.Paint.kStroke_Style if stroke_w > 0 else skia.Paint.kFill_Style,
            StrokeWidth=max(1.0, stroke_w) if stroke_w > 0 else 0.0,
            AntiAlias=True,
        )
        canvas.drawCircle(float(cx), float(cy), r, paint)


class PuppetEllipse(Node):
    """An antialiased ellipse primitive supporting attached eye-pupil rendering."""

    def __init__(self, rx: float, ry: float, filled: bool = True, stroke_width: int = 0, is_left: bool = True, config: Optional[Any] = None, **kwargs):
        """Initialize instance state."""
        self.config = config
        super().__init__(**kwargs)
        self.rx = rx
        self.ry = ry
        self.filled = filled
        self.stroke_width = stroke_width
        self.is_left = is_left
        self.pupil: Optional[Any] = None
        self.expression = "NEUTRAL"

    @property
    def radius(self) -> float:
        """Returns the semi-major axis radius."""
        return max(self.rx, self.ry)

    @radius.setter
    def radius(self, val: float) -> None:
        """Sets both semi-axes uniformly to `val`."""
        self.rx = val
        self.ry = val

    def draw(self, surface: Surface, camera=None) -> None:
        """Renders the ellipse or realistic eye assembly if `self.pupil` is attached."""
        if not self.visible or self.opacity <= 0:
            return
        cx, cy, sc = self.resolve_screen_transform(surface, camera)
        prx, pry = max(1.0, self.rx * sc), max(1.0, self.ry * sc)
        if prx <= 0.5 or pry <= 0.5:
            return

        pupil_obj = getattr(self, "pupil", None)
        if pupil_obj and getattr(pupil_obj, "opacity", 255) > 0:
            px, py, pupil_sc = pupil_obj.resolve_screen_transform(surface, camera)
            cfg = getattr(self, "config", None)
            val = self.expression or (getattr(cfg, "expression", None) if cfg else None)
            expr = val.name if hasattr(val, "name") else (str(val).upper() if val else "NEUTRAL")
            ic = getattr(cfg, "eye_color", None) if cfg else None
            _draw_realistic_eye_canvas(
                getattr(surface, "canvas", surface), cx, cy, prx, pry,
                is_left=self.is_left, pupil_offset=(px - cx, py - cy), pupil_radius=max(0.4, pupil_obj.radius * pupil_sc),
                iris_color=(60, 42, 30) if ic is None else ic, expr=expr, opacity=int(self.opacity),
            )
            return

        w, h = int(round(prx)) * 2, int(round(pry)) * 2
        stroke_w = int(self.stroke_width * sc) if not self.filled and self.stroke_width > 0 else 0
        canvas = surface.canvas if hasattr(surface, "canvas") else surface
        canvas.save()
        canvas.translate(float(cx), float(cy))
        if abs(self.rotation) > 0.01:
            canvas.rotate(self.rotation)
        canvas.drawOval(skia.Rect.MakeXYWH(-w * 0.5, -h * 0.5, float(w), float(h)), skia.Paint(
            Color=_parse_color(self.color, self.opacity / 255.0),
            Style=skia.Paint.kStroke_Style if stroke_w > 0 else skia.Paint.kFill_Style,
            StrokeWidth=float(stroke_w) if stroke_w > 0 else 0.0,
            AntiAlias=True,
        ))
        canvas.restore()


__all__ = [
    "FEATURE_COLOR",
    "MOUTH_COLOR",
    "PivotObject",
    "PuppetCircle",
    "PuppetEllipse",
    "PuppetSegment",
    "WHITE",
]
