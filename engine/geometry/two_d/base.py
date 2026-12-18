"""Base module."""
import math
from typing import Tuple, List, Optional, Callable, Union, Any

from engine.core import Surface
from engine.nodes import Node
from engine.utils.easing import Easing
from engine.utils.math import clamp as _clamp
from engine.utils.opts import expose_opts_signature, extract_opts
from ._geom_helpers import _Draw2DFrame, _alpha, compute_label_pos
from ._gl_fill import _Shape2DStyleMixin

# ─────────────────────────────────────────────────────────────────────────────
# Base shape class
# ─────────────────────────────────────────────────────────────────────────────

class _Shape2DBase(_Shape2DStyleMixin, Node):
    """
    Internal base class for all 2D shapes.
    Provides standard geometry properties and progressive drawing logic.
    """

    _formulas: Optional[dict] = None
    font_size: Optional[float] = None
    corner_font_size: Optional[float] = None
    vertex_font_size: Optional[float] = None
    side_font_size: Optional[float] = None
    radius: float = 0.0
    circumradius: float = 0.0
    outer_radius: float = 0.0
    show_vertices: bool = False
    show_center: bool = False
    show_radius: bool = False
    show_angle: bool = False
    angle_label: Optional[str] = None
    rotate_side_labels: bool = True
    def __init__(
        self,
        color: Optional[Union[Tuple[int, int, int], List[Tuple[int, int, int]]]] = None,
        fill: bool = False,
        fill_color: Optional[Union[Tuple[int, int, int], List[Tuple[int, int, int]], Tuple[Tuple[int, int, int], ...]]] = None,
        fill_opacity: float = 1.0,
        stroke_color: Optional[Tuple[int, int, int]] = None,
        stroke_opacity: float = 1.0,
        stroke_width: float = 3.0,
        **opts,
    ):
        """Initialize instance state."""
        self._init_visual_style(opts)
        progress_val = opts.pop("progress", 1.0)
        easing_val = opts.pop("easing", None)
        use_gl_val = opts.pop("use_gl", None)
        self.rotate_side_labels = bool(opts.pop("rotate_side_labels", True))
        super().__init__(**opts)

        base_fill = fill_color if fill_color is not None else color
        if base_fill is not None and isinstance(base_fill, (list, tuple)) and len(base_fill) > 0 and isinstance(base_fill[0], (list, tuple)):
            self.gradient = tuple(base_fill)
            self.fill_color = base_fill[0]
        else:
            self.fill_color = base_fill if base_fill is not None else (60, 120, 220)

        base_stroke = stroke_color if stroke_color is not None else color
        self.stroke_color = tuple(min(255, int(c * 1.5)) for c in self.fill_color) if base_stroke is None else base_stroke
        self.fill = bool(fill)
        self.fill_opacity = _clamp(fill_opacity)
        self.stroke_opacity = _clamp(stroke_opacity)
        self.stroke_width = stroke_width

        self.progress = _clamp(progress_val)
        self.use_gl = True if use_gl_val is None else bool(use_gl_val)
        self._easing_fn: Callable = Easing.smooth_step if easing_val is None else (
            easing_val if callable(easing_val) else Easing.get(str(easing_val))
        )

    def _init_visual_style(self, opts: dict) -> None:
        """Initializes background glow, gradient sheen, and dashed stroke attributes."""
        self.background_stroke_color = opts.pop("background_stroke_color", (0, 0, 0))
        self.background_stroke_opacity = _clamp(opts.pop("background_stroke_opacity", 0.0))
        self.background_stroke_width = opts.pop("background_stroke_width", 0.0)
        self.gradient = opts.pop("gradient", None)
        self.gradient_angle = opts.pop("gradient_angle", 90.0)
        self.sheen_factor = _clamp(opts.pop("sheen_factor", 0.0))
        self.sheen_direction = opts.pop("sheen_direction", (0, -1))
        self.dash_stroke = bool(opts.pop("dash_stroke", False))
        self.dash_length = opts.pop("dash_length", 16.0)
        self.dash_gap = opts.pop("dash_gap", 8.0)

    # ── Geometric Protocol & Invariants ──────────────────────────────

    def get_center(self) -> Tuple[float, float]:
        """Return the (x, y) center coordinates in World Space."""
        return (float(self.x), float(self.y))

    def get_bounding_box(self) -> Tuple[float, float, float, float]:
        """
        Return the axis-aligned bounding box (min_x, min_y, max_x, max_y) in World Space.
        Subclasses override with exact geometry when applicable.
        """
        w = getattr(self, 'width', 0.0)
        h = getattr(self, 'height', 0.0)
        r = self.radius or self.circumradius or self.outer_radius
        if w > 0 or h > 0:
            hw, hh = (w if w > 0 else r * 2.0) / 2.0, (h if h > 0 else r * 2.0) / 2.0
            return (self.x - hw, self.y - hh, self.x + hw, self.y + hh)
        if r > 0:
            return (self.x - r, self.y - r, self.x + r, self.y + r)
        return (self.x, self.y, self.x, self.y)

    def get_width(self) -> float:
        """Logical width of the shape bounding box."""
        b = self.get_bounding_box()
        return float(b[2] - b[0])

    def get_height(self) -> float:
        """Logical height of the shape bounding box."""
        b = self.get_bounding_box()
        return float(b[3] - b[1])

    def get_top(self) -> Tuple[float, float]:
        """Top edge center point in World Space."""
        b = self.get_bounding_box()
        return (float(self.x), float(b[1]))

    def get_bottom(self) -> Tuple[float, float]:
        """Bottom edge center point in World Space."""
        b = self.get_bounding_box()
        return (float(self.x), float(b[3]))

    def get_left(self) -> Tuple[float, float]:
        """Left edge center point in World Space."""
        b = self.get_bounding_box()
        return (float(b[0]), float(self.y))

    def get_right(self) -> Tuple[float, float]:
        """Right edge center point in World Space."""
        b = self.get_bounding_box()
        return (float(b[2]), float(self.y))

    def get_corner(self, direction: Any = "UR") -> Tuple[float, float]:
        """
        Corner coordinate extractor.
        Accepts: 'UL', 'UR', 'DL', 'DR', 'top_left', 'top_right', 'bottom_left', 'bottom_right',
        or a vector/tuple (dx, dy).
        """
        b = self.get_bounding_box()
        if isinstance(direction, (tuple, list)) and len(direction) >= 2:
            dx, dy = float(direction[0]), float(direction[1])
            # Coordinate convention: dy > 0 is UP, dy < 0 is DOWN, dx > 0 is RIGHT, dx < 0 is LEFT
            rx = float(b[2]) if dx >= 0 else float(b[0])
            ry = float(b[1]) if dy >= 0 else float(b[3])
            return (rx, ry)
        d = str(direction).upper().replace('_', '').replace('+', '')
        if d in ("UL", "TOPLEFT", "TL", "UPLEFT"):
            return (float(b[0]), float(b[1]))
        elif d in ("UR", "TOPRIGHT", "TR", "UPRIGHT"):
            return (float(b[2]), float(b[1]))
        elif d in ("DL", "BOTTOMLEFT", "BL", "DOWNLEFT"):
            return (float(b[0]), float(b[3]))
        elif d in ("DR", "BOTTOMRIGHT", "BR", "DOWNRIGHT"):
            return (float(b[2]), float(b[3]))
        return (float(self.x), float(self.y))

    def set_color(self, color: Tuple[int, int, int]):
        """Set both fill and stroke color simultaneously."""
        self.color = color
        self.fill_color = color
        self.stroke_color = color
        return self

    def set_stroke(
        self,
        color: Optional[Tuple[int, int, int]] = None,
        width: Optional[float] = None,
        opacity: Optional[float] = None,
        background: bool = False,
    ):
        """Stroke configurator with optional background stroke outline glow."""
        if background:
            if color is not None: self.background_stroke_color = color
            if width is not None: self.background_stroke_width = float(width)
            if opacity is not None: self.background_stroke_opacity = _clamp(opacity)
        else:
            if color is not None: self.stroke_color = color
            if width is not None: self.stroke_width = float(width)
            if opacity is not None: self.stroke_opacity = _clamp(opacity)
        return self

    def set_fill(
        self,
        color: Optional[Tuple[int, int, int]] = None,
        opacity: Optional[float] = None,
    ):
        """Fill configurator."""
        self.fill = True
        if color is not None: self.fill_color = color
        if opacity is not None: self.fill_opacity = _clamp(opacity)
        return self

    def set_sheen(
        self,
        sheen_factor: float = 0.0,
        direction: Tuple[float, float] = (0, -1),
    ):
        """Sheen configurator."""
        self.sheen_factor = _clamp(sheen_factor)
        self.sheen_direction = direction
        return self

    @staticmethod
    def _extract_surround_bounds(mobject: Any) -> Optional[Tuple[float, float, float, float]]:
        """Extract normalized ``(cx, cy, width, height)`` from any Node or bounding box."""
        if hasattr(mobject, "get_bounding_box"):
            b = mobject.get_bounding_box()
            if len(b) == 4:
                if b[2] < b[0] or b[3] < b[1] or hasattr(mobject, "scale_factor"):
                    bx0, by0 = float(b[0]), float(b[1])
                    bw, bh = max(1.0, float(b[2])), max(1.0, float(b[3]))
                    bx1, by1 = bx0 + bw, by0 + bh
                else:
                    bx0, by0, bx1, by1 = float(b[0]), float(b[1]), float(b[2]), float(b[3])
                    bw, bh = max(1.0, bx1 - bx0), max(1.0, by1 - by0)
            else:
                bx0, by0, bx1, by1 = 0.0, 0.0, 100.0, 100.0
                bw, bh = 100.0, 100.0
            return ((bx0 + bx1) / 2.0, (by0 + by1) / 2.0, bw, bh)
        if hasattr(mobject, "x") and hasattr(mobject, "y"):
            bw = max(1.0, float(getattr(mobject, "width", getattr(mobject, "radius", 40.0) * 2.0)))
            bh = max(1.0, float(getattr(mobject, "height", getattr(mobject, "radius", 40.0) * 2.0)))
            return (float(mobject.x), float(mobject.y), bw, bh)
        return None

    def surround(self, mobject: Any, buffer_factor: float = 1.2, buff: Optional[float] = None):
        """
        Positions and sizes this shape to snugly enclose another Node,
        mirroring SurroundingRectangle and surround() protocol.
        """
        bounds = self._extract_surround_bounds(mobject)
        if bounds is None:
            return self
        cx, cy, bw, bh = bounds

        self.x, self.y = float(cx), float(cy)
        if "radius" in self.__dict__:
            diag = math.hypot(bw, bh)
            self.radius = float(diag / 2.0 + buff) if buff is not None else float((diag / 2.0) * buffer_factor)
        elif "outer_radius" in self.__dict__:
            diag = math.hypot(bw, bh)
            self.outer_radius = float(diag / 2.0 + buff) if buff is not None else float((diag / 2.0) * buffer_factor)
        elif hasattr(self, "width") and hasattr(self, "height"):
            if buff is not None:
                self.width = float(bw + 2.0 * buff)
                self.height = float(bh + 2.0 * buff)
            else:
                self.width = float(bw * buffer_factor)
                self.height = float(bh * buffer_factor)
        elif "circumradius" in self.__dict__:
            diag = math.hypot(bw, bh)
            self.circumradius = float(diag / 2.0 + buff) if buff is not None else float((diag / 2.0) * buffer_factor)
        return self

    def point_from_proportion(self, alpha: float) -> Tuple[float, float]:
        """
        Returns a point along the shape's boundary at proportion alpha in [0, 1].
        Subclasses override with exact parametric closed forms.
        """
        ang = math.radians(self.rotation + 360.0 * _clamp(alpha))
        b = self.get_bounding_box()
        rx, ry = (b[2] - b[0]) / 2.0, (b[3] - b[1]) / 2.0
        return (self.x + rx * math.cos(ang), self.y - ry * math.sin(ang))

    def get_profile_points(self, n_samples: int = 48) -> List[Tuple[float, float]]:
        """Extracts closed 2D outline points ``[(x, y), ...]`` in logical world coordinates."""
        if hasattr(self, "get_vertices") and not hasattr(self, "rx") and not hasattr(self, "semi_a"):
            raw = [(float(p[0]), float(p[1])) for p in self.get_vertices()]
            if len(raw) >= 3:
                return raw
        n = max(6, int(n_samples))
        pts: List[Tuple[float, float]] = []
        for i in range(n):
            pt = self.point_from_proportion(i / float(n))
            xy = (float(pt[0]), float(pt[1]))
            if not pts or math.hypot(xy[0] - pts[-1][0], xy[1] - pts[-1][1]) > 1e-4:
                pts.append(xy)
        return pts

    def to_3d_extrusion(
        self,
        depth: float = 90.0,
        extrude_progress: float = 1.0,
        n_samples: int = 48,
        **opts: Any,
    ):
        """Promotes this 2D shape into a 3D extruded prism matching its 2D silhouette."""
        from engine.geometry.three_d.bridge import ExtrudedShape3D

        opts.setdefault("fill_color", tuple(int(c) for c in self.fill_color[:3]))
        opts.setdefault("edge_color", tuple(int(c) for c in self.stroke_color[:3]))
        opts.setdefault("opacity", int(self.opacity))
        return ExtrudedShape3D(
            self.get_profile_points(n_samples=n_samples),
            depth=depth,
            extrude_progress=extrude_progress,
            flip_y=True,
            **opts,
        )

    def to_3d_revolution(
        self,
        axis: str = "x",
        sweep_progress: float = 1.0,
        n_samples: int = 48,
        **opts: Any,
    ):
        """Revolves this 2D shape's cross-section outline around ``axis`` into 3D."""
        from engine.geometry.three_d.bridge import SolidOfRevolution3D

        pts = self.get_profile_points(n_samples=n_samples)
        is_y = str(axis).lower() == "y"
        if is_y:
            profile = [(-float(py), abs(float(px - self.x))) for px, py in pts]
            ax_offset = (0.0, 0.0)
            opts.setdefault("pos3d", (float(self.x), 0.0, 0.0))
        else:
            profile = [(float(px), abs(float(py - self.y))) for px, py in pts]
            ax_offset = (0.0, -float(self.y))
        profile.append(profile[0])
        opts.setdefault("fill_color", tuple(int(c) for c in self.fill_color[:3]))
        opts.setdefault("edge_color", tuple(int(c) for c in self.stroke_color[:3]))
        opts.setdefault("opacity", int(self.opacity))
        return SolidOfRevolution3D(
            profile=profile,
            axis=axis,
            sweep_progress=sweep_progress,
            profile_offset=ax_offset,
            **opts,
        )

    # ── helpers available to subclasses ────────────────────────────────────

    def _eased(self) -> float:
        """Return easing-adjusted progress."""
        ep = self._easing_fn(_clamp(self.progress))
        return ep

    def _fill_alpha(self) -> int:
        """Internal helper to fill alpha."""
        if not self.fill:
            return 0
        return _alpha(int(self.fill_opacity * 255), self.opacity / 255)

    def _stroke_alpha(self) -> int:
        """Internal helper to stroke alpha."""
        return _alpha(int(self.stroke_opacity * 255), self.opacity / 255)

    def _compute_draw_progress(self, ep_shape: float, border_fraction: float = 0.70) -> Tuple[float, float]:
        """
        Computes (stroke_prog, fill_prog) in [0.0, 1.0] for progressive
        DrawBorderThenFill animation.

        - If both stroke and fill are present:
            * 0.0 <= ep_shape <= border_fraction: stroke draws from 0 -> 1, fill is strictly 0.0.
            * border_fraction < ep_shape <= 1.0: stroke stays 1.0 (closed boundary),
              fill blooms smoothly from 0 -> 1 via smoothstep.
        - If only fill is present: fill fades in over [0.0, 1.0].
        - If only stroke is present: stroke draws over [0.0, 1.0].
        """
        has_fill = bool(self.fill and self.fill_color and self._fill_alpha() > 2)
        has_stroke = bool(self.stroke_color and self.stroke_width > 0 and self._stroke_alpha() > 2)

        if ep_shape >= 0.999:
            return 1.0, (1.0 if has_fill else 0.0)

        p = max(0.0, min(1.0, ep_shape))

        if has_fill and has_stroke:
            if p <= border_fraction:
                s_prog = min(1.0, p / border_fraction)
                f_prog = 0.0
            else:
                s_prog = 1.0
                u = (p - border_fraction) / (1.0 - border_fraction)
                u = max(0.0, min(1.0, u))
                f_prog = u * u * (3.0 - 2.0 * u)
            return s_prog, f_prog
        elif has_fill and not has_stroke:
            u = p
            f_prog = u * u * (3.0 - 2.0 * u)
            return 1.0, f_prog
        elif has_stroke:
            return p, 0.0
        else:
            return p, (p if has_fill else 0.0)

    def _interpolate_polyline(
        self, pts: List[Tuple[float, float]], progress: float
    ) -> List[Tuple[float, float]]:
        """Smoothly truncate a polyline to a specific length fraction [0, 1]."""
        p = _clamp(progress)
        if not pts or p <= 0: return []
        if p >= 1: return pts

        lengths = []
        total_len = 0.0
        for i in range(len(pts) - 1):
            l = math.hypot(pts[i+1][0] - pts[i][0], pts[i+1][1] - pts[i][1])
            lengths.append(l)
            total_len += l

        if total_len == 0: return pts

        target = total_len * p
        out = [pts[0]]
        cur = 0.0

        for i in range(len(pts) - 1):
            if cur + lengths[i] <= target:
                out.append(pts[i+1])
                cur += lengths[i]
            else:
                rem = target - cur
                frac = rem / lengths[i] if lengths[i] > 0 else 0
                nx = pts[i][0] + (pts[i+1][0] - pts[i][0]) * frac
                ny = pts[i][1] + (pts[i+1][1] - pts[i][1]) * frac
                out.append((nx, ny))
                break
        return out

    def _blit_formula(
        self,
        surface: Surface,
        key: str,
        x: float,
        y: float,
        sc: float,
        stroke_a: int,
        align_x: str = "center",
        align_y: str = "center",
        alpha_mult: float = 1.0,
        rotation: float = 0.0,
    ) -> Tuple[float, float]:
        """Renders pre-compiled Formula `key` at (x, y); supports `align_x`, `align_y`, `alpha_mult`, and `rotation`."""
        if not self._formulas or key not in self._formulas:
            return (0.0, 0.0)
        f = self._formulas[key]
        f.opacity = int(stroke_a * _clamp(float(alpha_mult)))
        if f.opacity <= 0:
            return (0.0, 0.0)
        f.scale = sc
        f.rotation = float(rotation)
        fw, fh = f.get_width(), f.get_height()
        min_x = f._bounding_box[0] * f.scale if f._symbols else 0.0
        min_y = f._bounding_box[1] * f.scale if f._symbols else 0.0
        fx = x - (fw * 0.5 if align_x == "center" else fw if align_x == "right" else 0.0) - min_x
        fy = y - (fh * 0.5 if align_y == "center" else fh if align_y == "bottom" else 0.0) - min_y
        f.x = fx
        f.y = fy
        f.draw(surface, camera=False)
        return (fw, fh)

    _PLACE_LABEL_DEFAULTS = {
        "pt_r": 0.0,
        "shape_size": None,
        "alpha_mult": 1.0,
        "offset_xy": None,
        "rotation": 0.0,
    }

    def _place_and_blit_formula(
        self,
        surface: Surface,
        key: str,
        anchor_x: float,
        anchor_y: float,
        nx: float,
        ny: float,
        sc: float,
        stroke_a: int,
        **opts: Any,
    ) -> Tuple[float, float]:
        """Measures formula `key`, computes outward label position, and blits it."""
        cfg = extract_opts(opts, self._PLACE_LABEL_DEFAULTS, "_place_and_blit_formula")
        rot_deg = float(cfg["rotation"])
        fw, fh = 0.0, 0.0
        if self._formulas and key in self._formulas:
            self._formulas[key].scale = sc
            fw, fh = self._formulas[key].get_width(), self._formulas[key].get_height()
        lx, ly = compute_label_pos(
            anchor_x, anchor_y, nx, ny, fw, fh,
            pt_r=float(cfg["pt_r"]), sc=sc, shape_size=cfg["shape_size"],
            rotation_deg=rot_deg,
        )
        if cfg["offset_xy"] is not None:
            lx += cfg["offset_xy"][0] * sc
            ly += cfg["offset_xy"][1] * sc
        return self._blit_formula(
            surface, key, lx, ly, sc, stroke_a,
            alpha_mult=float(cfg["alpha_mult"]), rotation=rot_deg,
        )

    expose_opts_signature(_place_and_blit_formula, _PLACE_LABEL_DEFAULTS)

    @staticmethod
    def _split_extras_progress(ep: float, has_extras: bool, shape_frac: float = 0.65, extras_start: float = 0.55) -> Tuple[float, float]:
        """Splits eased progress into primary shape phase and annotation reveal phase."""
        if not has_extras:
            return ep, 0.0
        ep_shape = min(1.0, ep / shape_frac)
        ep_extras = max(0.0, min(1.0, (ep - extras_start) / (1.0 - extras_start)))
        return ep_shape, ep_extras

    def _make_draw_frame(
        self, surface: Surface, cx: float, cy: float, sc: float, sw: float, ep_shape: float
    ) -> _Draw2DFrame:
        """Internal helper to make draw frame."""
        stroke_prog, fill_prog = self._compute_draw_progress(ep_shape)
        has_fill = bool(self.fill and self.fill_color and self._fill_alpha() > 2)
        return _Draw2DFrame(
            surface=surface,
            canvas=surface.canvas if hasattr(surface, "canvas") else surface,
            cx=cx, cy=cy, sc=sc, sw=sw,
            stroke_prog=stroke_prog, fill_prog=fill_prog, ep_shape=ep_shape, has_fill=has_fill,
            fill_a=int(self._fill_alpha() * fill_prog),
            stroke_a=int(self._stroke_alpha() * (min(1.0, stroke_prog * 10.0) if ep_shape < 0.999 else 1.0)),
        )


__all__ = ["_Shape2DBase"]
