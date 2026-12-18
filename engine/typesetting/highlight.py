"""
Google Skia Formula Engine — Formula Highlight.
Signed Distance Field (SDF) and vector-based highlighted bounding boxes for mathematical formulas.
"""

from typing import Any, Dict, List, Optional, TYPE_CHECKING, Tuple
import skia

from engine.core.surface import Surface
from engine.nodes import Node
from engine.utils.opts import expose_opts_signature, split_opts
from ._spark_anim import compute_pulse_envelope, draw_luminous_pulse_path, parse_hex_rgb

if TYPE_CHECKING:
    from engine.typesetting.formula import Formula

__all__ = ["FormulaHighlight", "FormulaTokenSync"]

_HIGHLIGHT_OPT_DEFAULTS: Dict[str, Any] = {
    "pixel_rect": None,
    "target_color": None,
    "color": (255, 200, 50),
    "fill_alpha": 55,
    "border": 2.0,
    "border_radius": 6.0,
    "padding": 6.0,
    "glow": True,
    "glow_radius": 12.0,
    "glow_alpha": 0.35,
    "pulse": 0.0,
    "auto_sync": True,
    "sync_reveal": True,
}


def _apply_bound_highlight(
    target: Any,
    intensity: float,
    default_color: Optional[Tuple[int, ...]] = None,
    opts: Optional[Dict[str, Any]] = None,
) -> None:
    """Propagates synchronized highlight state onto a bound geometry, graph, or 3D object."""
    if target is None:
        return
    kw = dict(opts) if opts else {}
    col = kw.pop("color", default_color)
    eff_i = max(0.0, float(intensity))
    on_sync = kw.pop("on_sync", None)
    if callable(on_sync):
        on_sync(target, eff_i, col)
        return
    if callable(target) and not hasattr(target, "set_highlight"):
        target(eff_i, col)
        return
    if hasattr(target, "set_highlight"):
        if col is not None and "color" not in kw:
            kw["color"] = col
        target.set_highlight(eff_i, **kw)
    elif hasattr(target, "highlight_intensity"):
        target.highlight_intensity = eff_i
        if col is not None and hasattr(target, "highlight_color"):
            target.highlight_color = col


class FormulaHighlight(Node):
    """
    Analytic highlighted bounding box for mathematical formulas.
    Renders subpixel-accurate rounded corners, translucent inner tint, and soft outer glow border.
    """

    def __init__(self, target: "Formula", **kwargs):
        """Initializes highlighted box geometry, tint color, border, and glow styling."""
        st, extra = split_opts(kwargs, _HIGHLIGHT_OPT_DEFAULTS, passthrough_keys=("x", "y", "pos", "opacity", "scale", "rotation"))
        super().__init__(**extra)
        self._target = target
        self.pixel_rect = st["pixel_rect"]
        self.target_color = st["target_color"]
        self.color = st["color"]
        self.fill_alpha = st["fill_alpha"]
        self.border = float(st["border"])
        self.border_radius = float(st["border_radius"])
        self.padding = float(st["padding"])
        self.glow = bool(st["glow"])
        self.glow_radius = float(st["glow_radius"])
        self.glow_alpha = float(st["glow_alpha"])
        self.pulse_intensity = max(0.0, float(st["pulse"]))
        self.auto_sync = bool(st["auto_sync"])
        self.sync_reveal = bool(st["sync_reveal"])
        self._bindings: List[Tuple[Any, Dict[str, Any]]] = []

    expose_opts_signature(__init__, _HIGHLIGHT_OPT_DEFAULTS)

    def bind(self, *targets: Any, **opts: Any) -> "FormulaHighlight":
        """Binds geometry, graph overlays, Riemann slabs, or 3D surfaces to this token highlight."""
        for target in targets:
            self._bindings.append((target, dict(opts)))
        return self

    def unbind_all(self) -> "FormulaHighlight":
        """Clears all geometry targets bound to this highlight."""
        self._bindings.clear()
        return self

    def _effective_intensity(self) -> float:
        """Computes synchronized highlight intensity from pulse, opacity, and token reveal."""
        base = self.pulse_intensity if self.pulse_intensity > 0.0 else (self.opacity / 255.0 if self.visible else 0.0)
        if not self.visible or self.opacity <= 0:
            base = 0.0
        else:
            base *= (self.opacity / 255.0) if self.pulse_intensity > 0.0 else 1.0
        if self.sync_reveal and self.target_color and hasattr(self._target, "get_token_reveal_progress"):
            if getattr(self._target, "symbol_progress", 1.0) < 0.999:
                base *= self._target.get_token_reveal_progress(self.target_color)
        return max(0.0, float(base))

    def set_pulse(self, intensity: float) -> "FormulaHighlight":
        """Sets pulse intensity (0..1+) and synchronizes bound geometry when ``auto_sync`` is True."""
        self.pulse_intensity = max(0.0, float(intensity))
        if self.auto_sync:
            self.sync()
        return self

    def pulse_at(self, t: float, period: float = 1.2, peak: float = 1.0) -> "FormulaHighlight":
        """Sets sinusoidal pulse intensity at time ``t`` and synchronizes bound geometry."""
        return self.set_pulse(compute_pulse_envelope(t, period=period, peak=peak))

    def sync(self, intensity: Optional[float] = None) -> "FormulaHighlight":
        """Pushes current illumination state to the target formula token and all bound objects."""
        eff = max(0.0, float(intensity)) if intensity is not None else self._effective_intensity()
        if self.target_color and hasattr(self._target, "set_token_pulse"):
            self._target.set_token_pulse(self.target_color, eff)
        hl_col = parse_hex_rgb(self.target_color) if self.target_color else None
        col = hl_col or tuple(self.color[:3])
        for target, opts in self._bindings:
            _apply_bound_highlight(target, eff, default_color=col, opts=opts)
        return self

    def _resolve_screen_box(self, surface: Surface, camera: Any) -> Optional[Tuple[float, float, float, float, float]]:
        """Computes screen-space ``(sx, sy, sw, sh, sc)`` for the target region or color bounds."""
        t = self._target
        if not t._symbols:
            return None
        cx, cy, sc = t.resolve_screen_transform(surface, camera)
        fw, fh = t._bounding_box[2] * sc, t._bounding_box[3] * sc
        fx = (cx - fw * 0.5) if getattr(t, "centered", False) else cx
        fy = (cy - fh * 0.5) if getattr(t, "centered", False) else cy
        if self.pixel_rect is not None:
            rx, ry, rw, rh = self.pixel_rect
        elif self.target_color is not None:
            bounds = t.get_bounds_of_color(self.target_color)
            if bounds is None:
                return None
            rx, ry, rw, rh = bounds
        else:
            return None
        pad = float(self.padding * sc)
        sx, sy, sw, sh = fx + rx * sc - pad, fy + ry * sc - pad, rw * sc + pad * 2.0, rh * sc + pad * 2.0
        return (sx, sy, sw, sh, sc) if (sw > 0 and sh > 0) else None

    def _draw_layers(self, canvas: skia.Canvas, box: Tuple[float, float, float, float, float]) -> None:
        """Draws glow halo, translucent inner tint, and inset border for ``box``."""
        sx, sy, sw, sh, sc = box
        pulse_val = self.pulse_intensity
        op = (self.opacity / 255.0) * (1.0 + 0.35 * min(1.0, pulse_val))
        if (
            self.sync_reveal
            and self.target_color
            and hasattr(self._target, "get_token_reveal_progress")
            and getattr(self._target, "symbol_progress", 1.0) < 0.999
        ):
            op *= max(0.0, min(1.0, self._target.get_token_reveal_progress(self.target_color)))
        op_clamped = max(0.0, min(1.0, op))
        if op_clamped <= 0.002:
            return
        b_rad = max(2.0, float(self.border_radius * sc))
        b_w = max(1.5, float(self.border * sc * (1.0 + 0.35 * min(1.0, pulse_val))))
        r, g, b = int(self.color[0]), int(self.color[1]), int(self.color[2])
        rrect = skia.RRect.MakeRectXY(skia.Rect.MakeXYWH(sx, sy, sw, sh), b_rad, b_rad)

        if self.glow and self.glow_radius > 0 and self.glow_alpha > 0:
            g_mult = 1.0 + 0.65 * min(1.5, pulse_val)
            glow_sigma = float(self.glow_radius * sc * 0.5 * g_mult)
            glow_alpha = min(1.0, self.glow_alpha * op_clamped * g_mult)
            glow_paint = skia.Paint(
                Color=skia.ColorSetARGB(int(glow_alpha * 255), r, g, b),
                Style=skia.Paint.kStroke_Style,
                StrokeWidth=float(b_w + glow_sigma),
                MaskFilter=skia.MaskFilter.MakeBlur(skia.kNormal_BlurStyle, glow_sigma),
                AntiAlias=True,
            )
            canvas.drawRRect(rrect, glow_paint)
        if pulse_val > 0.05:
            p_rrect = skia.Path()
            p_rrect.addRRect(rrect)
            draw_luminous_pulse_path(canvas, p_rrect, (r, g, b), pulse_val, base_stroke=b_w, sc=sc, alpha_01=op_clamped)
        if self.fill_alpha > 0:
            f_alpha = min(255, int(self.fill_alpha * op_clamped))
            fill_paint = skia.Paint(Color=skia.ColorSetARGB(f_alpha, r, g, b), Style=skia.Paint.kFill_Style, AntiAlias=True)
            canvas.drawRRect(rrect, fill_paint)
        if self.border > 0:
            border_paint = skia.Paint(
                Color=skia.ColorSetARGB(int(0.95 * op_clamped * 255), r, g, b),
                Style=skia.Paint.kStroke_Style, StrokeWidth=b_w, AntiAlias=True,
            )
            inset_r = skia.RRect.MakeRectXY(
                skia.Rect.MakeXYWH(sx, sy, sw, sh).makeInset(b_w * 0.5, b_w * 0.5),
                max(0.0, b_rad - b_w * 0.5), max(0.0, b_rad - b_w * 0.5),
            )
            canvas.drawRRect(inset_r, border_paint)

    def draw(self, surface: Surface, camera: Any = None) -> None:
        """Synchronizes bound geometry and draws the formula highlight overlay onto ``surface``."""
        if self.auto_sync:
            self.sync()
        if not self.visible or self.opacity <= 0:
            return
        box = self._resolve_screen_box(surface, camera)
        if box is not None:
            self._draw_layers(surface.canvas, box)


class FormulaTokenSync:
    """Stateless multi-token binder synchronizing ``Formula`` color tokens with geometry targets."""

    def __init__(self, formula: "Formula") -> None:
        self.formula = formula
        self._entries: Dict[str, List[Tuple[Any, Dict[str, Any]]]] = {}
        self._manual_pulses: Dict[str, float] = {}
        self._schedules: List[Tuple[str, float, float, float, float]] = []

    @staticmethod
    def _norm(hex_color: str) -> str:
        val = str(hex_color).strip().upper()
        return val if val.startswith("#") else f"#{val}"

    def bind(self, hex_color: str, *targets: Any, **opts: Any) -> "FormulaTokenSync":
        """Associates one or more geometry/graph/3D targets with ``hex_color``."""
        key = self._norm(hex_color)
        bucket = self._entries.setdefault(key, [])
        for target in targets:
            bucket.append((target, dict(opts)))
        return self

    def schedule_pulse(
        self,
        hex_color: str,
        t_start: float,
        t_end: float,
        period: float = 1.0,
        peak: float = 1.0,
    ) -> "FormulaTokenSync":
        """Registers a deterministic active pulse window ``[t_start, t_end]`` for ``hex_color``."""
        self._schedules.append((self._norm(hex_color), float(t_start), float(t_end), float(period), float(peak)))
        return self

    def set_pulse(self, hex_color: str, intensity: float) -> "FormulaTokenSync":
        """Sets an explicit pulse intensity (0..1+) for ``hex_color``."""
        self._manual_pulses[self._norm(hex_color)] = max(0.0, float(intensity))
        return self

    def _resolve_token_intensity(self, key: str, t: Optional[float], sync_reveal: bool) -> float:
        intensity = self._manual_pulses.get(key, 0.0)
        if sync_reveal and hasattr(self.formula, "get_token_reveal_progress"):
            if getattr(self.formula, "symbol_progress", 1.0) < 0.999:
                rev = self.formula.get_token_reveal_progress(key)
                if 0.05 < rev < 0.98:
                    intensity = max(intensity, math_sin_pulse(rev))
        if t is not None:
            t_val = float(t)
            for s_key, t0, t1, period, peak in self._schedules:
                if s_key == key and t0 <= t_val <= t1:
                    local_t = t_val - t0
                    span = max(1e-4, t1 - t0)
                    fade = min(1.0, local_t / min(0.25, span * 0.25), (t1 - t_val) / min(0.25, span * 0.25))
                    intensity = max(intensity, compute_pulse_envelope(local_t, period=period, peak=peak) * fade)
        return max(0.0, float(intensity))

    def apply(self, t: Optional[float] = None, sync_reveal: bool = True) -> "FormulaTokenSync":
        """Statelessly propagates resolved token intensities to ``formula`` and all bound targets."""
        all_keys = set(self._entries) | set(self._manual_pulses) | {s[0] for s in self._schedules}
        for key in all_keys:
            eff = self._resolve_token_intensity(key, t, sync_reveal)
            if hasattr(self.formula, "set_token_pulse"):
                self.formula.set_token_pulse(key, eff)
            bucket = self._entries.get(key)
            if bucket:
                col = parse_hex_rgb(key) or (255, 220, 80)
                for target, opts in bucket:
                    _apply_bound_highlight(target, eff, default_color=col, opts=opts)
        return self


def math_sin_pulse(p: float) -> float:
    """Smooth bell curve peaking at 1.0 mid-reveal."""
    return max(0.0, 4.0 * p * (1.0 - p))
