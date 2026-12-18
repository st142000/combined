"""Directed arrow primitives and mitered vector geometry (Arrow, DoubleArrow)."""

import math
from typing import Optional, Tuple

import skia

from engine.core.font import get_font
from engine.core.surface import Surface, _parse_color
from engine.nodes import Node
from engine.typesetting import Formula
from engine.typesetting._spark_anim import draw_luminous_pulse_path
from .two_d._geom_helpers import _math_label, compute_label_pos


def compute_tail_miter(tail1, tip1, stroke1, tail2, tip2, stroke2):
    """
    Computes the exact 2D miter apex (M) and inner vertex (I) for two arrows
    sharing a common tail vertex in screen coordinates.
    """
    dx1, dy1 = float(tip1[0] - tail1[0]), float(tip1[1] - tail1[1])
    l1 = math.hypot(dx1, dy1)
    if l1 < 1e-4:
        return None
    u1 = (dx1 / l1, dy1 / l1)

    dx2, dy2 = float(tip2[0] - tail2[0]), float(tip2[1] - tail2[1])
    l2 = math.hypot(dx2, dy2)
    if l2 < 1e-4:
        return None
    u2 = (dx2 / l2, dy2 / l2)

    cross = u1[0] * u2[1] - u1[1] * u2[0]
    if abs(cross) < 1e-4:
        return None

    h1, h2 = stroke1 / 2.0, stroke2 / 2.0
    V = ((tail1[0] + tail2[0]) * 0.5, (tail1[1] + tail2[1]) * 0.5)

    if cross < 0:
        n1_out, n1_in = (-u1[1], u1[0]), (u1[1], -u1[0])
        n2_out, n2_in = (u2[1], -u2[0]), (-u2[1], u2[0])
    else:
        n1_out, n1_in = (u1[1], -u1[0]), (-u1[1], u1[0])
        n2_out, n2_in = (-u2[1], u2[0]), (u2[1], -u2[0])

    denom = u1[0] * u2[1] - u1[1] * u2[0]
    p1_out = (V[0] + h1 * n1_out[0], V[1] + h1 * n1_out[1])
    p2_out = (V[0] + h2 * n2_out[0], V[1] + h2 * n2_out[1])
    t_out = (u1[0] * (p1_out[1] - p2_out[1]) - u1[1] * (p1_out[0] - p2_out[0])) / denom
    M = (p2_out[0] + t_out * u2[0], p2_out[1] + t_out * u2[1])

    p1_in = (V[0] + h1 * n1_in[0], V[1] + h1 * n1_in[1])
    p2_in = (V[0] + h2 * n2_in[0], V[1] + h2 * n2_in[1])
    t_in = (u1[0] * (p1_in[1] - p2_in[1]) - u1[1] * (p1_in[0] - p2_in[0])) / denom
    I = (p2_in[0] + t_in * u2[0], p2_in[1] + t_in * u2[1])

    max_miter = max(stroke1, stroke2) * 5.0
    dist_m = math.hypot(M[0] - V[0], M[1] - V[1])
    if dist_m > max_miter and dist_m > 1e-6:
        scale_m = max_miter / dist_m
        M = (V[0] + (M[0] - V[0]) * scale_m, V[1] + (M[1] - V[1]) * scale_m)
    return (M, I)


def _build_double_tail_geometry(
    tail_s, notch_dist: float, head_len: float, head_width: float,
    cos_a: float, sin_a: float, hx: float, hy: float, overlap: float,
):
    """Builds the tail-end arrowhead polygon and shaft base points for double-headed arrows."""
    t_notch_x = tail_s[0] + notch_dist * cos_a
    t_notch_y = tail_s[1] + notch_dist * sin_a
    tp_nl = (t_notch_x - hx, t_notch_y - hy)
    tp_nr = (t_notch_x + hx, t_notch_y + hy)
    tp1 = (float(tail_s[0]), float(tail_s[1]))
    tp2 = (tail_s[0] + head_len * cos_a - head_width * sin_a, tail_s[1] + head_len * sin_a + head_width * cos_a)
    tp3 = (tail_s[0] + head_len * cos_a + head_width * sin_a, tail_s[1] + head_len * sin_a - head_width * cos_a)
    st_x, st_y = t_notch_x - overlap * cos_a, t_notch_y - overlap * sin_a
    return (tp1, tp2, tp_nr, tp_nl, tp3), (st_x + hx, st_y + hy), (st_x - hx, st_y - hy)


def _build_arrow_geometry(tail_s, tip_s, stroke, head_len, head_width, double=False, tail_miter=None):
    """Computes exact screen-space 2D geometry for an arrow shaft and head(s)."""
    dx, dy = float(tip_s[0] - tail_s[0]), float(tip_s[1] - tail_s[1])
    length = math.hypot(dx, dy)
    if length < 1e-4:
        return None

    max_hl = length * (0.28 if double else 0.42)
    if head_len > max_hl:
        ratio = max_hl / max(1e-4, head_len)
        head_len, head_width = max_hl, max(1.0, head_width * ratio)
    head_width = max(head_width, stroke * 0.75)

    angle = math.atan2(dy, dx)
    cos_a, sin_a = math.cos(angle), math.sin(angle)
    perp_angle = angle + math.pi / 2.0
    hx, hy = (stroke / 2.0) * math.cos(perp_angle), (stroke / 2.0) * math.sin(perp_angle)

    inset = head_len * 0.32
    notch_dist = head_len - inset
    notch_x, notch_y = tip_s[0] - notch_dist * cos_a, tip_s[1] - notch_dist * sin_a
    p_nl, p_nr = (notch_x - hx, notch_y - hy), (notch_x + hx, notch_y + hy)
    p1 = (float(tip_s[0]), float(tip_s[1]))
    p2 = (tip_s[0] - head_len * cos_a - head_width * sin_a, tip_s[1] - head_len * sin_a + head_width * cos_a)
    p3 = (tip_s[0] - head_len * cos_a + head_width * sin_a, tip_s[1] - head_len * sin_a - head_width * cos_a)

    overlap = min(1.5, inset * 0.35)
    shaft_tip_x, shaft_tip_y = notch_x + overlap * cos_a, notch_y + overlap * sin_a
    q2, q3 = (shaft_tip_x - hx, shaft_tip_y - hy), (shaft_tip_x + hx, shaft_tip_y + hy)

    if double:
        tail_head, q0, q1 = _build_double_tail_geometry(
            tail_s, notch_dist, head_len, head_width, cos_a, sin_a, hx, hy, overlap
        )
        has_shaft = (length > head_len * 1.5)
        extra_pts = list(tail_head)
    else:
        tail_head = None
        shaft_tail_x, shaft_tail_y = float(tail_s[0]), float(tail_s[1])
        has_shaft = (length > head_len * 0.75)
        if tail_miter is not None:
            M, I = tail_miter
            d_nr = (p_nr[0] - M[0]) ** 2 + (p_nr[1] - M[1]) ** 2
            d_nl = (p_nl[0] - M[0]) ** 2 + (p_nl[1] - M[1]) ** 2
            q0, q1 = (M, I) if d_nr <= d_nl else (I, M)
        else:
            q0, q1 = (shaft_tail_x + hx, shaft_tail_y + hy), (shaft_tail_x - hx, shaft_tail_y - hy)
        extra_pts = [(float(tail_s[0]), float(tail_s[1]))]

    return {
        'shaft_quad': (q0, q1, q2, q3),
        'has_shaft': has_shaft,
        'tip_head': (p1, p2, p_nr, p_nl, p3),
        'tail_head': tail_head,
        'all_pts': [q0, q1, q2, q3, p1, p2, p_nr, p_nl, p3, *extra_pts],
        'angle': angle,
    }


def _draw_arrow_head_poly(sk_canvas, head_pts, sk_paint: skia.Paint) -> None:
    """Draws a 5-point barbed arrowhead polygon onto a Skia canvas."""
    path = skia.Path()
    path.moveTo(float(head_pts[0][0]), float(head_pts[0][1]))
    for pt in head_pts[1:]:
        path.lineTo(float(pt[0]), float(pt[1]))
    path.close()
    sk_canvas.drawPath(path, sk_paint)


def _draw_arrow_geom_skia(
    sk_canvas,
    geom: dict,
    color,
    alpha_01: float,
    highlight_intensity: float = 0.0,
    highlight_color=None,
    stroke: float = 3.0,
    zoom: float = 1.0,
) -> None:
    """Draws a single arrow geometry dict onto a Skia canvas with optional luminous highlight."""
    paths = []
    if geom['has_shaft']:
        path_shaft = skia.Path()
        q0, q1, q2, q3 = geom['shaft_quad']
        path_shaft.moveTo(float(q0[0]), float(q0[1]))
        path_shaft.lineTo(float(q1[0]), float(q1[1]))
        path_shaft.lineTo(float(q2[0]), float(q2[1]))
        path_shaft.lineTo(float(q3[0]), float(q3[1]))
        path_shaft.close()
        paths.append(path_shaft)

    for head_key in ('tip_head', 'tail_head'):
        pts = geom.get(head_key)
        if pts:
            hp = skia.Path()
            hp.moveTo(float(pts[0][0]), float(pts[0][1]))
            for pt in pts[1:]:
                hp.lineTo(float(pt[0]), float(pt[1]))
            hp.close()
            paths.append(hp)

    hl_i = max(0.0, float(highlight_intensity))
    if hl_i > 0.01:
        hl_col = highlight_color or color
        for p_seg in paths:
            draw_luminous_pulse_path(
                sk_canvas, p_seg, hl_col, hl_i,
                base_stroke=max(1.5, stroke * 0.6), sc=zoom, alpha_01=alpha_01,
            )

    sk_paint = skia.Paint(Color=_parse_color(color, alpha_01), Style=skia.Paint.kFill_Style, AntiAlias=True)
    for p_seg in paths:
        sk_canvas.drawPath(p_seg, sk_paint)


def _init_formula_label(label, label_font, font_size: int, label_color):
    """Creates a cached Formula label when plain math label text is given without a custom font."""
    if not (label and label_font is None):
        return None
    try:
        if isinstance(label, Formula):
            return label
        return Formula(_math_label(str(label)), font_size=font_size, color=label_color)
    except (TypeError, ValueError, RuntimeError):
        return None


def _draw_vector_text_label(
    surface: Surface, sk_canvas, text: str, lx: float, ly: float,
    label_font, default_font_size_px: int, label_color, alpha: int
) -> None:
    """Shared vector/angle text label renderer for Arrow, AngleArc, and ForceLabel."""
    font = label_font
    if font is None or isinstance(font, str):
        font = get_font(font or "Inter_24pt-Bold.ttf", default_font_size_px)
    if hasattr(font, "draw_to_canvas"):
        font.draw_to_canvas(sk_canvas, str(text), pos=(lx, ly), color=label_color, anchor="center", alpha=alpha / 255.0)
    elif hasattr(font, "render"):
        lbl_res = font.render(str(text), fgcolor=label_color)
        lbl = lbl_res[0] if isinstance(lbl_res, tuple) else lbl_res
        if hasattr(lbl, "set_alpha"):
            lbl.set_alpha(alpha)
        surface.blit(lbl, (lx - lbl.get_width() * 0.5, ly - lbl.get_height() * 0.5))


from engine.utils.opts import expose_opts_signature

_ARROW_OPT_DEFAULTS = {
    "double": False,
    "label": None,
    "label_font": None,
    "label_color": (255, 250, 230),
    "highlight_intensity": 0.0,
    "highlight_color": None,
}


class Arrow(Node):
    """A directed arrow from `tail` to `tip` in logical world coordinates."""

    def __init__(
        self,
        tail=(0, 0),
        tip=(100, 0),
        color=(0, 200, 255),
        stroke=3,
        head_len=18,
        head_width=10,
        **kwargs,
    ):
        """Initialize a directed vector arrow from ``tail`` to ``tip``."""
        double = kwargs.pop("double", _ARROW_OPT_DEFAULTS["double"])
        label = kwargs.pop("label", _ARROW_OPT_DEFAULTS["label"])
        label_font = kwargs.pop("label_font", _ARROW_OPT_DEFAULTS["label_font"])
        label_color = kwargs.pop("label_color", _ARROW_OPT_DEFAULTS["label_color"])
        hl_int = kwargs.pop("highlight_intensity", _ARROW_OPT_DEFAULTS["highlight_intensity"])
        hl_col = kwargs.pop("highlight_color", _ARROW_OPT_DEFAULTS["highlight_color"])

        # Initialise _tail/_tip BEFORE super().__init__() because Node.__init__ may fire shift()
        self._tail = [float(tail[0]), float(tail[1])]
        self._tip = [float(tip[0]), float(tip[1])]
        self.font_size = kwargs.pop('font_size', 32)
        self.label_side = kwargs.pop('label_side', None)
        self.progress = float(kwargs.pop('progress', 1.0))
        kwargs.pop('logical', None)
        super().__init__(x=tail[0], y=tail[1], color=color, **kwargs)

        self.stroke = float(stroke)
        self.head_len = float(head_len)
        self.head_width = float(head_width)
        self.double = double
        self.label = label
        self.label_font = label_font
        self.label_color = label_color
        self.highlight_intensity = max(0.0, float(hl_int))
        self.highlight_color = hl_col
        self._tail_partner: Optional['Arrow'] = None
        self._formula = _init_formula_label(self.label, self.label_font, self.font_size, self.label_color)

    expose_opts_signature(__init__, _ARROW_OPT_DEFAULTS)

    def set_highlight(self, intensity: float, color=None) -> "Arrow":
        """Sets synchronized highlight/pulse intensity and optional highlight RGB color."""
        self.highlight_intensity = max(0.0, float(intensity))
        if color is not None:
            self.highlight_color = color
        return self

    def join_tail(self, other: 'Arrow') -> 'Arrow':
        """Links this arrow's tail with another arrow's tail to form a mitered vertex."""
        self._tail_partner = other
        if other is not None and getattr(other, '_tail_partner', None) is not self:
            other._tail_partner = self
        return self

    def shift(self, vector):
        """Translates arrow tail and tip by ``vector``."""
        dx, dy = float(vector[0]), float(vector[1])
        self._x += dx
        self._y += dy
        self._tail[0] += dx
        self._tail[1] += dy
        self._tip[0] += dx
        self._tip[1] += dy
        return self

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
        """Returns arrow tail coordinates ``(x, y)``."""
        return (float(self._tail[0]), float(self._tail[1]))

    @tail.setter
    def tail(self, val):
        """Sets arrow tail coordinates ``(x, y)``."""
        self._tail = [float(val[0]), float(val[1])]

    @property
    def tip(self) -> Tuple[float, float]:
        """Returns arrow tip coordinates ``(x, y)``."""
        return (float(self._tip[0]), float(self._tip[1]))

    @tip.setter
    def tip(self, val):
        """Sets arrow tip coordinates ``(x, y)``."""
        self._tip = [float(val[0]), float(val[1])]

    def set_tail(self, x, y):
        """Sets arrow tail coordinates to ``(x, y)``."""
        self._tail = [float(x), float(y)]
        return self

    def set_tip(self, x, y):
        """Sets arrow tip coordinates to ``(x, y)``."""
        self._tip = [float(x), float(y)]
        return self

    @classmethod
    def from_components(cls, dx, dy, tail=(0, 0), **kwargs):
        """Constructs a vector from (dx, dy) components starting at `tail`."""
        return cls(tail=tail, tip=(tail[0] + dx, tail[1] + dy), **kwargs)

    def rotate(self, angle_rad):
        """Rotates the vector around its tail by angle_rad (CCW in mathematical coordinates)."""
        dx = self._tip[0] - self._tail[0]
        dy = self._tip[1] - self._tail[1]
        nx = dx * math.cos(angle_rad) + dy * math.sin(angle_rad)
        ny = -dx * math.sin(angle_rad) + dy * math.cos(angle_rad)
        self.set_tip(self._tail[0] + nx, self._tail[1] + ny)
        return self

    def scale_mag(self, factor):
        """Scales the vector magnitude by `factor`."""
        dx = self._tip[0] - self._tail[0]
        dy = self._tip[1] - self._tail[1]
        self.set_tip(self._tail[0] + dx * factor, self._tail[1] + dy * factor)
        return self

    def add(self, other, **kwargs):
        """Returns a new Arrow representing self + other, placed at self's tail."""
        dx = (self._tip[0] - self._tail[0]) + (other._tip[0] - other._tail[0])
        dy = (self._tip[1] - self._tail[1]) + (other._tip[1] - other._tail[1])
        color = kwargs.pop('color', self.color)
        return self.__class__.from_components(dx, dy, tail=self._tail, color=color, **kwargs)

    def get_length(self):
        """Return length."""
        return math.hypot(self._tip[0] - self._tail[0], self._tip[1] - self._tail[1])

    @property
    def length(self) -> float:
        """Returns Euclidean length from tail to tip."""
        return self.get_length()

    def get_angle(self):
        """Returns mathematical angle in radians (-pi to pi), CCW from +X."""
        return math.atan2(-(self._tip[1] - self._tail[1]), self._tip[0] - self._tail[0])

    @property
    def angle(self) -> float:
        """Returns arrow orientation angle in radians."""
        return self.get_angle()

    def _to_screen(self, lx, ly, camera, surface=None):
        """Internal helper to to screen."""
        sx, sy, _ = self.resolve_screen_transform(surface, camera, x=lx, y=ly, scale=1.0)
        return (int(round(sx)), int(round(sy)))

    def _resolve_label_normal(self, surface: Surface, camera, angle: float) -> Tuple[float, float]:
        """Internal helper to resolve label normal."""
        dx_dir, dy_dir = math.cos(angle), math.sin(angle)
        n_right = (-dy_dir, dx_dir)
        n_left = (dy_dir, -dx_dir)
        side = self.label_side
        if side == 'left':
            return n_left
        if side == 'right':
            return n_right
        if self._tail_partner is not None:
            p = self._tail_partner
            p_tail_s = self._to_screen(p._tail[0], p._tail[1], camera, surface=surface)
            p_tip_s = self._to_screen(p._tip[0], p._tip[1], camera, surface=surface)
            if n_right[0] * (p_tip_s[0] - p_tail_s[0]) + n_right[1] * (p_tip_s[1] - p_tail_s[1]) > 0:
                return n_left
        return n_right

    def draw(self, surface: Surface, camera=None):
        """Renders the arrow body, tip heads, and label onto ``surface``."""
        if not self.visible or self.opacity <= 0:
            return
        _, _, zoom = self.resolve_screen_transform(surface, camera, x=self._tail[0], y=self._tail[1], scale=1.0)
        alpha = max(0, min(255, int(self.opacity)))
        p = max(0.0, min(1.0, float(self.progress)))
        if alpha <= 0 or p <= 0.001:
            return

        hl_i = float(getattr(self, "highlight_intensity", 0.0))
        eff_sc = float(self.scale) * zoom
        eff_tip = (
            self._tail[0] + (self._tip[0] - self._tail[0]) * p,
            self._tail[1] + (self._tip[1] - self._tail[1]) * p,
        )
        tail_s = self._to_screen(self._tail[0], self._tail[1], camera, surface=surface)
        tip_s = self._to_screen(eff_tip[0], eff_tip[1], camera, surface=surface)

        stroke = max(1.0, float(self.stroke * eff_sc * (1.0 + 0.18 * min(1.0, hl_i))))
        hl_px = max(2.0, float(self.head_len * eff_sc * (1.0 + 0.12 * min(1.0, hl_i))))
        hw_px = max(1.0, float(self.head_width * eff_sc * (1.0 + 0.12 * min(1.0, hl_i))))

        tail_miter = None
        if self._tail_partner is not None:
            partner = self._tail_partner
            p_tail_s = self._to_screen(partner._tail[0], partner._tail[1], camera, surface=surface)
            p_tip_s = self._to_screen(partner._tip[0], partner._tip[1], camera, surface=surface)
            p_stroke = max(1.0, float(partner.stroke * float(getattr(partner, 'scale', 1.0)) * zoom))
            if math.hypot(p_tail_s[0] - tail_s[0], p_tail_s[1] - tail_s[1]) < max(stroke, p_stroke) * 3.0:
                tail_miter = compute_tail_miter(tail_s, tip_s, stroke, p_tail_s, p_tip_s, p_stroke)

        geom = _build_arrow_geometry(tail_s, tip_s, stroke, hl_px, hw_px, double=self.double, tail_miter=tail_miter)
        if geom is None:
            return

        sk_canvas = surface.canvas if hasattr(surface, "canvas") else surface
        _draw_arrow_geom_skia(
            sk_canvas, geom, self.color, alpha / 255.0,
            highlight_intensity=hl_i, highlight_color=self.highlight_color, stroke=stroke, zoom=eff_sc,
        )

        if self._formula is not None or self.label:
            mid_x = (tail_s[0] + tip_s[0]) / 2.0
            mid_y = (tail_s[1] + tip_s[1]) / 2.0
            perp_x, perp_y = self._resolve_label_normal(surface, camera, geom['angle'])
            if self._formula is not None:
                self._formula.scale = eff_sc * (1.0 + 0.1 * min(1.0, hl_i))
                fw, fh = self._formula.get_width(), self._formula.get_height()
                lx, ly = compute_label_pos(mid_x, mid_y, perp_x, perp_y, fw, fh, pt_r=stroke / 2.0, sc=eff_sc)
                self._formula.opacity = alpha
                self._formula.x = lx - fw / 2.0
                self._formula.y = ly - fh / 2.0
                self._formula.draw(surface, camera=False)
            else:
                lx = mid_x + perp_x * 20 * eff_sc
                ly = mid_y + perp_y * 20 * eff_sc
                _draw_vector_text_label(
                    surface, sk_canvas, self.label, lx, ly, self.label_font,
                    max(12, int(round(20 * eff_sc))), self.label_color, alpha
                )


class DoubleArrow(Arrow):
    """Bidirectional directed arrow."""

    def __init__(
        self,
        tail=(0, 0),
        tip=(100, 0),
        color=(0, 200, 255),
        stroke=3,
        head_len=18,
        head_width=10,
        label=None,
        label_font=None,
        label_color=(255, 250, 230),
        **kwargs,
    ):
        """Initialize instance state."""
        kwargs.pop("double", None)
        super().__init__(
            tail=tail, tip=tip, color=color, stroke=stroke, head_len=head_len,
            head_width=head_width, double=True, label=label, label_font=label_font,
            label_color=label_color, **kwargs,
        )


__all__ = ["Arrow", "DoubleArrow", "compute_tail_miter"]
