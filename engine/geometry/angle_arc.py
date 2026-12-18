"""Angle arc indicators and annotated force vectors (AngleArc, ForceLabel)."""

import math
from typing import Tuple

import skia

from engine.core.font import get_font
from engine.core.surface import Surface, _parse_color
from engine.nodes import Node
from engine.typesetting._spark_anim import draw_luminous_pulse_path
from engine.utils.opts import expose_opts_signature
from .arrows import Arrow, _init_formula_label, _draw_vector_text_label
from .two_d._geom_helpers import (
    compute_label_pos,
    resolve_interior_angle_radius,
    resolve_right_angle_size,
)

_ANGLE_ARC_OPT_DEFAULTS = {
    "label_font": None,
    "label_color": (255, 250, 230),
    "right_angle": False,
    "p1": None,
    "p2": None,
    "highlight_intensity": 0.0,
    "highlight_color": None,
}

_FORCE_LABEL_OPT_DEFAULTS = {
    "label_font": None,
    "label_offset": 20,
    "label_color": (255, 250, 230),
    "arrow": None,
    "text": None,
}


class AngleArc(Node):
    """Arc or right-angle square indicator between two rays at a vertex."""

    label_offset = None
    _formula = None
    progress = 1.0

    @property
    def scale_factor(self) -> float:
        """Unified scale alias matching Arrow and ForceLabel."""
        return float(self.scale)

    @scale_factor.setter
    def scale_factor(self, val: float) -> None:
        self.scale = float(val)

    def __init__(
        self,
        vertex=(0, 0),
        angle_start=0,
        angle_end=90,
        radius=40,
        color=(255, 215, 0),
        stroke=2,
        label=None,
        **kwargs,
    ):
        """Initialize an angle arc or right-angle square indicator at ``vertex``."""
        label_font = kwargs.pop("label_font", _ANGLE_ARC_OPT_DEFAULTS["label_font"])
        label_color = kwargs.pop("label_color", _ANGLE_ARC_OPT_DEFAULTS["label_color"])
        right_angle = kwargs.pop("right_angle", _ANGLE_ARC_OPT_DEFAULTS["right_angle"])
        p1 = kwargs.pop("p1", _ANGLE_ARC_OPT_DEFAULTS["p1"])
        p2 = kwargs.pop("p2", _ANGLE_ARC_OPT_DEFAULTS["p2"])
        hl_int = kwargs.pop("highlight_intensity", _ANGLE_ARC_OPT_DEFAULTS["highlight_intensity"])
        hl_col = kwargs.pop("highlight_color", _ANGLE_ARC_OPT_DEFAULTS["highlight_color"])
        if p1 is not None and p2 is not None:
            angle_start, angle_end = self._shortest_deg_span(
                math.degrees(math.atan2(-(p1[1] - vertex[1]), p1[0] - vertex[0])) % 360,
                math.degrees(math.atan2(-(p2[1] - vertex[1]), p2[0] - vertex[0])) % 360,
            )
        self.font_size = kwargs.pop('font_size', 26)
        self.label_offset = kwargs.pop('label_offset', kwargs.pop('buff', None))
        self.progress = float(kwargs.pop('progress', 1.0))
        kwargs.pop('logical', None)
        super().__init__(x=vertex[0], y=vertex[1], color=color, **kwargs)
        self.angle_start = float(angle_start)
        self.angle_end = float(angle_end)
        self._auto_radius = radius is None
        if radius is None:
            span = abs(self.angle_end - self.angle_start)
            self.radius = 28.0 if right_angle else 34.0
        else:
            self.radius = float(radius)
        self.stroke = float(stroke)
        self.label = label
        self.label_font = label_font
        self.label_color = label_color
        self.right_angle = right_angle
        self.highlight_intensity = max(0.0, float(hl_int))
        self.highlight_color = hl_col
        self._formula = _init_formula_label(self.label, self.label_font, self.font_size, self.label_color)

    expose_opts_signature(__init__, _ANGLE_ARC_OPT_DEFAULTS)

    def set_highlight(self, intensity: float, color=None) -> "AngleArc":
        """Sets synchronized highlight/pulse intensity and optional highlight RGB color."""
        self.highlight_intensity = max(0.0, float(intensity))
        if color is not None:
            self.highlight_color = color
        return self

    @staticmethod
    def _shortest_deg_span(a1: float, a2: float) -> Tuple[float, float]:
        """Internal helper to shortest deg span."""
        diff = (a2 - a1) % 360
        if diff <= 180:
            return a1, a1 + diff
        return a2, a2 + (360 - diff)

    @classmethod
    def from_vectors(cls, v1, v2, radius=None, **kwargs):
        """Constructs an AngleArc between two Arrow vectors along their interior angle."""
        a1 = math.degrees(v1.get_angle()) % 360
        a2 = math.degrees(v2.get_angle()) % 360
        start, end = cls._shortest_deg_span(a1, a2)
        is_right = kwargs.setdefault('right_angle', abs(abs(end - start) - 90.0) < 1e-4)
        v_scale = getattr(v1, 'scale_factor', getattr(v1, 'scale', 1.0))
        eff_scale = kwargs.pop('scale', v_scale)
        auto_rad = radius is None
        if auto_rad:
            l1 = math.hypot(v1._tip[0] - v1._tail[0], v1._tip[1] - v1._tail[1])
            l2 = math.hypot(v2._tip[0] - v2._tail[0], v2._tip[1] - v2._tail[1])
            min_leg = min(l1, l2)
            radius = resolve_right_angle_size(min_leg, 1.0) if is_right else resolve_interior_angle_radius(min_leg, abs(end - start), 1.0)
        arc = cls(vertex=v1._tail, angle_start=start, angle_end=end, radius=radius, scale=eff_scale, **kwargs)
        arc._auto_radius = auto_rad
        if hasattr(v1, 'join_tail'):
            v1.join_tail(v2)
        return arc

    @classmethod
    def from_points(cls, vertex, p1, p2, radius=None, **kwargs):
        """Constructs an AngleArc between `vertex` and ray points `p1`, `p2`."""
        auto_rad = radius is None
        if auto_rad:
            l1 = math.hypot(p1[0] - vertex[0], p1[1] - vertex[1])
            l2 = math.hypot(p2[0] - vertex[0], p2[1] - vertex[1])
            min_leg = min(l1, l2)
            a1 = math.degrees(math.atan2(-(p1[1] - vertex[1]), p1[0] - vertex[0])) % 360
            a2 = math.degrees(math.atan2(-(p2[1] - vertex[1]), p2[0] - vertex[0])) % 360
            start, end = cls._shortest_deg_span(a1, a2)
            is_right = bool(kwargs.get('right_angle', False))
            radius = resolve_right_angle_size(min_leg, 1.0) if is_right else resolve_interior_angle_radius(min_leg, abs(end - start), 1.0)
        arc = cls(vertex=vertex, p1=p1, p2=p2, radius=radius, **kwargs)
        arc._auto_radius = auto_rad
        return arc

    @property
    def angle_deg(self) -> float:
        """Angle deg."""
        return abs(self.angle_end - self.angle_start)

    @property
    def angle_rad(self) -> float:
        """Angle rad."""
        return math.radians(self.angle_deg)

    def update_from_vectors(self, v1, v2):
        """Dynamically updates vertex and angles to lie between two vectors."""
        self.x, self.y = v1._tail[0], v1._tail[1]
        a1 = math.degrees(v1.get_angle()) % 360
        a2 = math.degrees(v2.get_angle()) % 360
        self.angle_start, self.angle_end = self._shortest_deg_span(a1, a2)
        if getattr(self, "_auto_radius", False):
            l1 = math.hypot(v1._tip[0] - v1._tail[0], v1._tip[1] - v1._tail[1])
            l2 = math.hypot(v2._tip[0] - v2._tail[0], v2._tip[1] - v2._tail[1])
            min_leg = min(l1, l2)
            span = abs(self.angle_end - self.angle_start)
            self.radius = resolve_right_angle_size(min_leg, 1.0) if self.right_angle else resolve_interior_angle_radius(min_leg, span, 1.0)
        if hasattr(v1, 'join_tail'):
            v1.join_tail(v2)
        return self

    def get_start_point(self) -> Tuple[float, float]:
        """Return start point."""
        a0 = math.radians(self.angle_start)
        eff_r = self.radius * self.scale_factor
        return (self.x + eff_r * math.cos(a0), self.y - eff_r * math.sin(a0))

    def get_end_point(self) -> Tuple[float, float]:
        """Return end point."""
        a1 = math.radians(self.angle_end)
        eff_r = self.radius * self.scale_factor
        return (self.x + eff_r * math.cos(a1), self.y - eff_r * math.sin(a1))

    def get_midpoint(self) -> Tuple[float, float]:
        """Return midpoint."""
        mid = math.radians((self.angle_start + self.angle_end) / 2.0)
        eff_r = self.radius * self.scale_factor
        return (self.x + eff_r * math.cos(mid), self.y - eff_r * math.sin(mid))

    def _to_screen(self, lx, ly, camera, surface=None):
        """Internal helper to to screen."""
        sx, sy, _ = self.resolve_screen_transform(surface, camera, x=lx, y=ly, scale=1.0)
        return (float(sx), float(sy))

    def _build_arc_path(self, sx: float, sy: float, r_px: float, arc_span: Tuple[float, float, float]) -> skia.Path:
        """Constructs the Skia vector path for the circular arc or right-angle bracket."""
        a0, a1, p_arc = arc_span
        sk_path = skia.Path()
        if self.right_angle:
            dx1, dy1 = r_px * math.cos(a0), -r_px * math.sin(a0)
            dx2, dy2 = r_px * math.cos(a1), -r_px * math.sin(a1)
            p0 = (sx + dx1, sy + dy1)
            p1 = (sx + dx1 + dx2, sy + dy1 + dy2)
            p2 = (sx + dx2, sy + dy2)
            sk_path.moveTo(float(p0[0]), float(p0[1]))
            if p_arc <= 0.5:
                t = p_arc * 2.0
                sk_path.lineTo(float(p0[0] + (p1[0] - p0[0]) * t), float(p0[1] + (p1[1] - p0[1]) * t))
            elif p_arc < 0.999:
                t = (p_arc - 0.5) * 2.0
                sk_path.lineTo(float(p1[0]), float(p1[1]))
                sk_path.lineTo(float(p1[0] + (p2[0] - p1[0]) * t), float(p1[1] + (p2[1] - p1[1]) * t))
            else:
                sk_path.lineTo(float(p1[0]), float(p1[1]))
                sk_path.lineTo(float(p2[0]), float(p2[1]))
            return sk_path
        sk_rect = skia.Rect(float(sx - r_px), float(sy - r_px), float(sx + r_px), float(sy + r_px))
        sweep = float(self.angle_end - self.angle_start) * p_arc
        sk_path.addArc(sk_rect, float(-self.angle_start), float(-sweep))
        return sk_path

    def _draw_arc_stroke(
        self, sk_canvas, sx: float, sy: float, r_px: float, stroke: float,
        arc_span: Tuple[float, float, float], alpha: int, zoom: float = 1.0,
    ) -> None:
        """Internal helper to draw arc stroke and optional luminous synchronized pulse."""
        sk_path = self._build_arc_path(sx, sy, r_px, arc_span)
        hl_i = float(getattr(self, "highlight_intensity", 0.0))
        if hl_i > 0.01:
            hl_col = self.highlight_color or self.color
            if not self.right_angle:
                wedge = skia.Path()
                wedge.moveTo(float(sx), float(sy))
                sweep = float(self.angle_end - self.angle_start) * arc_span[2]
                wedge.arcTo(
                    skia.Rect(float(sx - r_px), float(sy - r_px), float(sx + r_px), float(sy + r_px)),
                    float(-self.angle_start), float(-sweep), False,
                )
                wedge.close()
                wedge_a = (alpha / 255.0) * min(0.28, 0.22 * min(1.5, hl_i))
                sk_canvas.drawPath(wedge, skia.Paint(Color=_parse_color(hl_col, wedge_a), Style=skia.Paint.kFill_Style, AntiAlias=True))
            draw_luminous_pulse_path(sk_canvas, sk_path, hl_col, hl_i, base_stroke=stroke, sc=zoom, alpha_01=alpha / 255.0)

        sk_paint = skia.Paint(
            Color=_parse_color(self.color, alpha / 255.0),
            Style=skia.Paint.kStroke_Style,
            StrokeWidth=stroke * (1.0 + 0.2 * min(1.0, hl_i)),
            AntiAlias=True,
            StrokeCap=skia.Paint.kSquare_Cap if self.right_angle else skia.Paint.kRound_Cap,
            StrokeJoin=skia.Paint.kMiter_Join if self.right_angle else skia.Paint.kRound_Join,
            StrokeMiter=14.0,
        )
        sk_canvas.drawPath(sk_path, sk_paint)

    def draw(self, surface: Surface, camera=None):
        """Renders the angle arc and label onto ``surface``."""
        if not self.visible or self.opacity <= 0:
            return
        alpha = max(0, min(255, int(self.opacity)))
        p_arc = max(0.0, min(1.0, float(self.progress)))
        if alpha <= 0 or p_arc <= 0.001:
            return

        sx, sy, zoom = self.resolve_screen_transform(surface, camera, x=self.x, y=self.y, scale=1.0)
        hl_i = float(getattr(self, "highlight_intensity", 0.0))
        eff_sc = float(self.scale) * zoom
        r_px = max(2.0, float(self.radius * eff_sc * (1.0 + 0.04 * min(1.0, hl_i))))
        stroke = max(1.0, float(self.stroke * eff_sc))
        a0, a1 = math.radians(self.angle_start), math.radians(self.angle_end)
        sk_canvas = surface.canvas if hasattr(surface, "canvas") else surface

        self._draw_arc_stroke(sk_canvas, sx, sy, r_px, stroke, (a0, a1, p_arc), alpha, zoom=eff_sc)

        if self._formula is not None:
            mid_a = (a0 + a1) / 2.0
            dx_a, dy_a = math.cos(mid_a), -math.sin(mid_a)
            self._formula.scale = eff_sc * (1.0 + 0.1 * min(1.0, hl_i))
            fw, fh = self._formula.get_width(), self._formula.get_height()
            gap = (self.label_offset * eff_sc) if self.label_offset is not None else None
            lx, ly = compute_label_pos(sx + r_px * dx_a, sy + r_px * dy_a, dx_a, dy_a, fw, fh, pt_r=stroke / 2.0, gap=gap, sc=eff_sc)
            self._formula.opacity = int(alpha * max(0.0, min(1.0, (p_arc - 0.4) / 0.6)))
            self._formula.x = lx - fw / 2.0
            self._formula.y = ly - fh / 2.0
            self._formula.draw(surface, camera=False)
        elif self.label:
            mid_a = (a0 + a1) / 2.0
            lx = sx + (r_px + 18 * eff_sc) * math.cos(mid_a)
            ly = sy - (r_px + 18 * eff_sc) * math.sin(mid_a)
            _draw_vector_text_label(
                surface, sk_canvas, self.label, lx, ly, self.label_font,
                max(12, int(round(20 * eff_sc))), self.label_color, alpha
            )


class ForceLabel(Node):
    """Arrow combined with a tip-aligned force label."""

    def __init__(
        self,
        tail=(0, 0),
        tip=(150, 0),
        color=(0, 200, 255),
        stroke=3,
        head_len=18,
        head_width=10,
        label="F",
        **kwargs,
    ):
        """Initialize an arrow together with a tip-aligned force label."""
        label_font = kwargs.pop("label_font", _FORCE_LABEL_OPT_DEFAULTS["label_font"])
        label_offset = kwargs.pop("label_offset", _FORCE_LABEL_OPT_DEFAULTS["label_offset"])
        label_color = kwargs.pop("label_color", _FORCE_LABEL_OPT_DEFAULTS["label_color"])
        arrow = kwargs.pop("arrow", _FORCE_LABEL_OPT_DEFAULTS["arrow"])
        text = kwargs.pop("text", _FORCE_LABEL_OPT_DEFAULTS["text"])
        if text is not None:
            label = text
        if arrow is not None:
            tail, tip = arrow.tail, arrow.tip
            color = getattr(arrow, 'color', color)
            stroke = getattr(arrow, 'stroke', stroke)
            head_len = getattr(arrow, 'head_len', head_len)
            head_width = getattr(arrow, 'head_width', head_width)
            existing_arrow = arrow
        else:
            existing_arrow = None

        self._tail = [float(tail[0]), float(tail[1])]
        self._tip = [float(tip[0]), float(tip[1])]
        self.progress = float(kwargs.pop('progress', 1.0))
        super().__init__(x=tail[0], y=tail[1], color=color, **kwargs)

        self._arrow = existing_arrow if existing_arrow is not None else Arrow(
            tail=tail, tip=tip, color=color, stroke=stroke, head_len=head_len, head_width=head_width
        )
        self.label = label
        self.label_font = label_font
        self.label_offset = label_offset
        self.label_color = label_color

    expose_opts_signature(__init__, _FORCE_LABEL_OPT_DEFAULTS)

    @property
    def scale_factor(self) -> float:
        """Scale factor."""
        return float(self.scale)

    @scale_factor.setter
    def scale_factor(self, val: float):
        """Scale factor."""
        self.scale = float(val)

    @property
    def tail(self) -> Tuple[float, float]:
        """Returns force vector tail coordinates ``(x, y)``."""
        return (float(self._tail[0]), float(self._tail[1]))

    @tail.setter
    def tail(self, val):
        """Sets force vector tail coordinates ``(x, y)``."""
        self._tail = [float(val[0]), float(val[1])]
        self._arrow.tail = val

    @property
    def tip(self) -> Tuple[float, float]:
        """Returns force vector tip coordinates ``(x, y)``."""
        return (float(self._tip[0]), float(self._tip[1]))

    @tip.setter
    def tip(self, val):
        """Sets force vector tip coordinates ``(x, y)``."""
        self._tip = [float(val[0]), float(val[1])]
        self._arrow.tip = val

    def set_tail(self, x, y):
        """Sets force vector tail coordinates to ``(x, y)``."""
        self.tail = (x, y)
        return self

    def set_tip(self, x, y):
        """Sets force vector tip coordinates to ``(x, y)``."""
        self.tip = (x, y)
        return self

    def set_highlight(self, intensity: float, color=None) -> "ForceLabel":
        """Sets synchronized highlight/pulse intensity on the underlying force arrow."""
        self._arrow.set_highlight(intensity, color=color)
        return self

    def shift(self, vector):
        """Translates force vector tail, tip, and origin by ``vector``."""
        dx, dy = float(vector[0]), float(vector[1])
        self._x += dx
        self._y += dy
        self._tail[0] += dx
        self._tail[1] += dy
        self._tip[0] += dx
        self._tip[1] += dy
        self._arrow.shift(vector)
        return self

    def draw(self, surface: Surface, camera=None):
        """Renders the angle arc and label onto ``surface``."""
        if not self.visible or self.opacity <= 0:
            return
        p = max(0.0, min(1.0, float(self.progress)))
        if p <= 0.001:
            return

        self._arrow.opacity = self.opacity
        self._arrow.scale = self.scale
        self._arrow.progress = p
        self._arrow.draw(surface, camera)

        if not self.label:
            return
        sk_canvas = surface.canvas if hasattr(surface, "canvas") else surface
        tx, ty = self._tip
        tail_x, tail_y = self._tail
        eff_tip_x = tail_x + (tx - tail_x) * p
        eff_tip_y = tail_y + (ty - tail_y) * p
        angle = math.atan2(ty - tail_y, tx - tail_x)
        tip_sx, tip_sy, eff_sc = self.resolve_screen_transform(surface, camera, x=eff_tip_x, y=eff_tip_y, scale=self.scale)
        lbl_fade = max(0.0, min(1.0, (p - 0.3) / 0.7)) if p < 0.999 else 1.0
        alpha = max(0, min(255, int(self.opacity * lbl_fade)))
        if alpha <= 0:
            return

        font = self.label_font
        if font is None or isinstance(font, str):
            font = get_font(font or "Inter_24pt-Bold.ttf", max(12, int(round(22 * eff_sc))))
        off = self.label_offset * eff_sc
        if hasattr(font, "measure"):
            lw_lbl, lh_lbl = font.measure(str(self.label))
            off += 0.5 * (abs(math.cos(angle)) * lw_lbl + abs(math.sin(angle)) * lh_lbl)
        lx = tip_sx + off * math.cos(angle)
        ly = tip_sy + off * math.sin(angle)
        _draw_vector_text_label(surface, sk_canvas, self.label, lx, ly, font, max(12, int(round(22 * eff_sc))), self.label_color, alpha)


__all__ = ["AngleArc", "ForceLabel"]
