"""
Google Skia Typesetting Engine — Formula Mathematical Object.
High-performance Typst mathematical formula Node supporting subpixel vector rasterization,
multi-pass neon bloom halos, progressive handwriting animations, and color-targeted bounds.
"""

import io
from typing import Any, Dict, List, Optional, Tuple
import svgelements
import typst

from engine.core import Surface
from engine.nodes import Node
from engine.typesetting.compiler import compile_typst
from engine.utils.opts import expose_opts_signature, split_opts
from ._formula_cache import build_symbol_cache, draw_revealing_symbol
from ._formula_layout import balance_fraction_bars, extract_svg_symbols, sort_symbols_reading_order
from ._latex_rules import strip_enclosing_dollars
from ._spark_anim import _trim_skia_path

__all__ = ["Formula", "_trim_skia_path"]

_FORMULA_OPT_DEFAULTS: Dict[str, Any] = {
    "font_size": 48,
    "setup": "",
    "font": None,
    "color": (255, 255, 255),
    "animation_style": "spark_trace",
    "animation_speed": 1.0,
    "glow": False,
    "glow_color": None,
    "glow_radius": 8.0,
    "glow_alpha": 0.45,
    "neon": False,
    "centered": False,
}


class Formula(Node):
    """
    Hardware-accelerated mathematical formula renderer powered by Typst, Google Skia, and ModernGL.
    Supports native Bezier rasterization, Gaussian bloom halos, progressive handwriting animations,
    and color-targeted bounding box queries.
    """

    def __init__(self, expression: str = "", **kwargs):
        """Initializes Typst expression compilation, typography styles, and animation state."""
        st, extra = split_opts(kwargs, _FORMULA_OPT_DEFAULTS, passthrough_keys=("x", "y", "pos", "opacity", "scale", "rotation"))
        super().__init__(**extra)
        self._expression = ""
        self._font_size = st["font_size"]
        self._setup = st["setup"] or ""
        self._font = st["font"]
        self._color = tuple(st["color"])
        self.animation_style = st["animation_style"]
        self.animation_speed = st["animation_speed"]
        self.centered = bool(st["centered"])

        neon = bool(st["neon"])
        self.glow = bool(st["glow"] or neon)
        self.glow_color = st["glow_color"]
        self.glow_radius = float(12.0 if neon else st["glow_radius"])
        self.glow_alpha = float(0.60 if neon else st["glow_alpha"])
        self.neon = neon

        self.symbol_progress = 1.0
        self._symbols: List[Any] = []
        self._symbol_segs: List[Any] = []
        self._symbol_shifts: List[float] = []
        self._symbol_colors: List[Optional[str]] = []
        self._symbol_strokes: List[float] = []
        self._formula_min_x = 0.0
        self._formula_min_y = 0.0
        self._formula_scale = 1.0
        self._bounding_box = (0, 0, 0, 0)
        self._token_pulses: Dict[str, float] = {}

        self.expression = expression

    expose_opts_signature(__init__, _FORMULA_OPT_DEFAULTS)

    @property
    def expression(self) -> str:
        """Current Typst/LaTeX math expression string."""
        return self._expression

    @expression.setter
    def expression(self, value: str) -> None:
        """Updates expression string and recompiles vector geometry."""
        if value == self._expression:
            return
        self._expression = str(value)
        if hasattr(self, "_symbol_cache"):
            delattr(self, "_symbol_cache")
        if value:
            self._load_svg()
        else:
            self._symbols.clear()
            self._symbol_segs.clear()
            self._symbol_shifts.clear()
            self._symbol_colors.clear()
            self._symbol_strokes.clear()
            self._bounding_box = (0, 0, 0, 0)

    @property
    def setup(self) -> str:
        """Typst setup directives prepended before rendering."""
        return self._setup

    @setup.setter
    def setup(self, value: str) -> None:
        """Updates setup directives and recompiles formula geometry."""
        self._setup = str(value)
        if self._expression:
            self._load_svg()

    @property
    def font(self) -> Optional[str]:
        """Font family override for text inside the formula."""
        return self._font

    @font.setter
    def font(self, value: Optional[str]) -> None:
        """Updates font family override and recompiles if changed."""
        if self._font != value:
            self._font = value
            if hasattr(self, "_symbol_cache"):
                delattr(self, "_symbol_cache")
            if self._expression:
                self._load_svg()

    @property
    def color(self) -> tuple:
        """Default RGB foreground color tuple."""
        return self._color

    @color.setter
    def color(self, value) -> None:
        """Updates foreground color tuple."""
        self._color = tuple(value)

    @property
    def font_size(self) -> Any:
        """Logical font size in points."""
        return self._font_size

    @font_size.setter
    def font_size(self, value: Any) -> None:
        """Updates font size and invalidates cached glyph surfaces."""
        if value == self._font_size:
            return
        self._font_size = value
        if hasattr(self, "_symbol_cache"):
            delattr(self, "_symbol_cache")
        if self._expression:
            self._load_svg()

    def refresh(self) -> None:
        """Recompiles Typst SVG symbols from the current expression."""
        if hasattr(self, "_symbol_cache"):
            delattr(self, "_symbol_cache")
        if self._expression:
            self._load_svg()

    @property
    def width(self) -> int:
        """Logical pixel width of the compiled formula."""
        return self.get_width()

    @property
    def height(self) -> int:
        """Logical pixel height of the compiled formula."""
        return self.get_height()

    @property
    def progress(self) -> float:
        """Progressive reveal fraction alias for ``symbol_progress``."""
        return float(self.symbol_progress)

    @progress.setter
    def progress(self, value: float) -> None:
        self.symbol_progress = max(0.0, min(1.0, float(value)))

    def get_width(self, zoom: float = 1.0) -> int:
        """Returns scaled pixel width of the compiled formula."""
        return int(self._bounding_box[2] * self.scale * zoom) if self._symbols else 0

    def get_height(self, zoom: float = 1.0) -> int:
        """Returns scaled pixel height of the compiled formula."""
        return int(self._bounding_box[3] * self.scale * zoom) if self._symbols else 0

    def get_size(self, zoom: float = 1.0) -> Tuple[float, float]:
        """Returns exact floating-point ``(width, height)`` of the compiled formula."""
        if not self._symbols:
            return (0.0, 0.0)
        return (float(self._bounding_box[2] * self.scale * zoom), float(self._bounding_box[3] * self.scale * zoom))

    def get_optical_center_y(self, zoom: float = 1.0) -> float:
        """Returns visual vertical center offset from top edge, balancing descender tails vs main glyphs."""
        if not self._symbols:
            return 0.0
        _, h = self.get_size(zoom)
        box_mids = []
        for sym in self._symbols:
            ys = [p[1] for sub in sym for p in sub]
            if ys:
                box_mids.append((min(ys), max(ys)))
        if not box_mids:
            return h * 0.5
        max_sym_h = max(b - t for t, b in box_mids)
        main = [(t, b) for t, b in box_mids if (b - t) >= max_sym_h * 0.40] or box_mids
        # Blend full ink box midpoint (0.65) with main non-descender body midpoint (0.35)
        body_bots = sorted(b for _, b in main)
        main_top = min(t for t, _ in main)
        main_mid = (main_top + body_bots[len(body_bots) // 2]) * 0.5 * float(self.scale * zoom)
        return (h * 0.5) * 0.65 + main_mid * 0.35

    def place_centered(self, cx: float, cy: float, zoom: float = 1.0, optical: bool = True) -> None:
        """Positions formula so its horizontal center sits at ``cx`` and visual vertical center sits at ``cy``."""
        w, h = self.get_size(zoom)
        off_y = self.get_optical_center_y(zoom) if optical else (h * 0.5)
        self.x = float(cx) - w * 0.5
        self.y = float(cy) - off_y

    def get_baseline(self, zoom: float = 1.0) -> float:
        """Returns distance from bounding box top to typographical glyph baseline."""
        if not self._symbols:
            return float(self.get_height(zoom))
        box_ys = []
        for sym in self._symbols:
            pts_y = [p[1] for sub in sym for p in sub]
            if pts_y:
                box_ys.append((min(pts_y), max(pts_y), max(pts_y) - min(pts_y)))
        if not box_ys:
            return float(self.get_height(zoom))
        max_h = max(h for _, _, h in box_ys)
        main_glyphs = [b for b in box_ys if b[2] >= max_h * 0.45] or box_ys
        first_top = min(b[0] for b in main_glyphs)
        row_glyphs = [b for b in main_glyphs if b[0] <= first_top + max(4.0, max_h * 0.65)] or main_glyphs
        baselines = sorted(b[1] for b in row_glyphs)
        return float(baselines[len(baselines) // 2] * self.scale * zoom)

    def _load_svg(self) -> None:
        """Compiles formula expression to SVG, extracts symbols, balances fractions, and normalizes bounds."""
        if hasattr(self, "_symbol_cache"):
            delattr(self, "_symbol_cache")
        try:
            expr = strip_enclosing_dollars(self._expression)
            svg_str = compile_typst(expr, setup=self._setup, is_math=True, base_size_pt=10.0, font=self._font)
            svg = svgelements.SVG.parse(io.StringIO(svg_str))
            scale_factor = (self.font_size * getattr(self, "scale", 1.0)) / 10.0
            raw_symbols = extract_svg_symbols(svg, scale_factor)
            if not raw_symbols:
                self._symbols, self._symbol_segs, self._symbol_shifts = [], [], []
                self._symbol_colors, self._symbol_strokes = [], []
                self._bounding_box = (0, 0, 0, 0)
                return
            shifts = balance_fraction_bars(raw_symbols)
            flat_pts = [pt for item in raw_symbols for sub in item[0] for pt in sub]
            min_x = min(p[0] for p in flat_pts) if flat_pts else 0.0
            min_y = min(p[1] for p in flat_pts) if flat_pts else 0.0
            w = (max(p[0] for p in flat_pts) - min_x) if flat_pts else 0.0
            h = (max(p[1] for p in flat_pts) - min_y) if flat_pts else 0.0
            scale = self.font_size / 10.0

            syms, segs, sorted_shifts, cols, strokes = sort_symbols_reading_order(raw_symbols, shifts)
            self._symbols = [
                [[((x - min_x) * scale, (y - min_y) * scale) for (x, y) in sub] for sub in sym]
                for sym in syms
            ]
            self._symbol_segs = segs
            self._symbol_shifts = sorted_shifts
            self._symbol_colors = cols
            self._symbol_strokes = strokes
            self._formula_min_x, self._formula_min_y, self._formula_scale = min_x, min_y, scale
            self._bounding_box = (0, 0, w * scale, h * scale)
        except (typst.TypstError, ValueError, TypeError, AttributeError, RuntimeError) as exc:
            print(f"Formula Error: {exc}")
            self._symbols, self._symbol_segs, self._symbol_shifts = [], [], []
            self._symbol_colors, self._symbol_strokes = [], []
            self._bounding_box = (0, 0, 0, 0)

    @staticmethod
    def _normalize_hex_token(hex_color: Optional[str]) -> str:
        """Normalizes a hex color tag to uppercase ``#RRGGBB``."""
        if not hex_color:
            return ""
        val = str(hex_color).strip().upper()
        return val if val.startswith("#") else f"#{val}"

    def get_symbol_indices_of_color(self, hex_color: str) -> List[int]:
        """Returns sorted symbol indices whose compiled SVG tag matches ``hex_color``."""
        if not hasattr(self, "_symbol_colors"):
            return []
        target = self._normalize_hex_token(hex_color)
        if not target:
            return []
        return [
            i for i, col in enumerate(self._symbol_colors)
            if col and self._normalize_hex_token(col) == target
        ]

    def get_token_reveal_progress(self, hex_color: str) -> float:
        """Returns active local reveal progress (0..1) across symbols matching ``hex_color``."""
        indices = self.get_symbol_indices_of_color(hex_color)
        if not indices:
            return 0.0
        total_syms = len(self._symbols)
        overlap = max(0.1, 15.0 / max(0.01, self.animation_speed))
        target = self.symbol_progress * (total_syms + overlap)
        progs = [min(1.0, max(0.0, (target - i) / overlap)) for i in indices]
        return max(progs) if progs else 0.0

    def set_token_pulse(self, hex_color: str, intensity: float) -> "Formula":
        """Sets per-token luminous pulse intensity (0..1+) keyed by ``hex_color``."""
        key = self._normalize_hex_token(hex_color)
        if not key:
            return self
        val = max(0.0, float(intensity))
        if val <= 0.0:
            self._token_pulses.pop(key, None)
        else:
            self._token_pulses[key] = val
        return self

    def get_token_pulse(self, hex_color: Optional[str]) -> float:
        """Returns current pulse intensity for ``hex_color`` (0.0 if inactive)."""
        key = self._normalize_hex_token(hex_color)
        return float(self._token_pulses.get(key, 0.0)) if key else 0.0

    def clear_token_pulses(self) -> "Formula":
        """Clears all active per-token luminous pulses."""
        self._token_pulses.clear()
        return self

    def set_symbol_color(self, indices: Any, color: Any) -> "Formula":
        """Assigns an RGB tuple or ``#RRGGBB`` hex color to specific symbol indices while preserving pure Typst math font."""
        if isinstance(indices, int):
            idx_list = [indices]
        else:
            idx_list = [int(i) for i in indices]
        if isinstance(color, str):
            hex_val = self._normalize_hex_token(color).lower()
        else:
            r, g, b = int(color[0]), int(color[1]), int(color[2])
            hex_val = f"#{max(0, min(255, r)):02x}{max(0, min(255, g)):02x}{max(0, min(255, b)):02x}"
        for i in idx_list:
            if 0 <= i < len(self._symbol_colors):
                self._symbol_colors[i] = hex_val
        if hasattr(self, "_symbol_cache"):
            delattr(self, "_symbol_cache")
        return self

    def set_symbol_range(self, start: int, end: int, color: Any) -> "Formula":
        """Assigns ``color`` to half-open symbol index slice ``[start, end)``."""
        return self.set_symbol_color(range(int(start), int(end)), color)

    def get_bounds_of_color(self, hex_color: str) -> Optional[Tuple[float, float, float, float]]:
        """Returns the local bounding box ``(x, y, w, h)`` of all symbols matching ``hex_color``."""
        indices = self.get_symbol_indices_of_color(hex_color)
        if not indices:
            return None
        pts = [pt for i in indices for sub in self._symbols[i] for pt in sub]
        if not pts:
            return None
        min_x, max_x = min(p[0] for p in pts), max(p[0] for p in pts)
        min_y, max_y = min(p[1] for p in pts), max(p[1] for p in pts)
        return (float(min_x), float(min_y), float(max_x - min_x), float(max_y - min_y))

    def write(
        self,
        surface: Surface,
        frame: int,
        start_frame: int,
        duration_frames: int,
        camera: Any = None,
        animation_style: str = "spark_trace",
        cue_timeline: Any = None,
        cue_name: Optional[str] = None,
        cue_tokens: bool = False,
    ) -> None:
        """Updates progressive reveal progress for ``frame`` and draws onto ``surface``."""
        if cue_timeline is not None:
            from ._spark_anim import emit_spark_cue

            emit_spark_cue(
                cue_timeline,
                start_frame,
                duration_frames,
                name=cue_name or self._expression[:24] or "formula",
                token_colors=self._symbol_colors if cue_tokens else None,
                total_symbols=len(self._symbols),
                animation_speed=self.animation_speed,
            )
        if frame < start_frame:
            return
        self.symbol_progress = min(1.0, max(0.0, (frame - start_frame) / max(1, duration_frames)))
        self.animation_style = animation_style
        self.draw(surface, camera)

    def get_screen_rect(
        self,
        surface: Surface,
        camera: Any = None,
        padding: float = 12.0,
    ) -> Tuple[float, float, float, float]:
        """Returns screen-space ``(x, y, width, height)`` enveloping this formula."""
        cx, cy, sc = (
            (float(self.x), float(self.y), float(self.scale))
            if camera is False
            else self.resolve_screen_transform(surface, camera)
        )
        fw, fh = self._bounding_box[2] * sc, self._bounding_box[3] * sc
        if getattr(self, "centered", False):
            cx -= fw * 0.5
            cy -= fh * 0.5
        pad = float(padding * sc)
        return (float(cx - pad), float(cy - pad), float(fw + pad * 2.0), float(fh + pad * 2.0))

    def draw_scanner(
        self,
        surface: Surface,
        progress: float = 0.5,
        camera: Any = None,
        direction: str = "horizontal",
        palette: str = "cyan",
        target_tokens: Optional[Dict[str, str]] = None,
        padding: float = 14.0,
        time_sec: float = 0.0,
        **scanner_opts: Any,
    ) -> "Formula":
        """Sweeps a forensic document laser scanner across this formula/proof."""
        from engine.ui._scanner_doc import draw_document_scanner

        rect = self.get_screen_rect(surface, camera=camera, padding=padding)
        cx, cy, sc = (
            (float(self.x), float(self.y), float(self.scale))
            if camera is False
            else self.resolve_screen_transform(surface, camera)
        )
        fx = cx - (self._bounding_box[2] * sc) * 0.5 if getattr(self, "centered", False) else cx
        fy = cy - (self._bounding_box[3] * sc) * 0.5 if getattr(self, "centered", False) else cy
        if target_tokens and "target_brackets" not in scanner_opts:
            brackets = []
            for hex_col, label in target_tokens.items():
                bounds = self.get_bounds_of_color(hex_col)
                if bounds is None:
                    continue
                bx, by, bw, bh = bounds
                brackets.append({
                    "pos": (float(fx + (bx + bw * 0.5) * sc), float(fy + (by + bh * 0.5) * sc)),
                    "size": max(20.0 * sc, float(max(bw, bh) * sc * 1.35)),
                    "label": str(label),
                })
            scanner_opts["target_brackets"] = brackets

        draw_document_scanner(
            surface.canvas,
            rect=rect,
            progress=progress,
            direction=direction,
            palette=palette,
            time_sec=time_sec,
            **scanner_opts,
        )
        return self

    def draw_to_canvas(self, canvas: Any, pos: Tuple[float, float], camera: Any = None) -> None:
        """Draws this formula directly onto a raw ``skia.Canvas`` at top-left ``pos``."""
        if not self.visible or self.opacity <= 0 or not self._symbols or canvas is None:
            return
        import skia

        class _CanvasSurfaceProxy:
            def __init__(self, target_canvas: Any) -> None:
                self.canvas = target_canvas
                self._is_logical_scaled = True

            def blit(self, other: Any, xy: Tuple[float, float], alpha: float = 1.0) -> None:
                img = other.surface.makeImageSnapshot() if hasattr(other, "surface") else None
                if img is None:
                    return
                paint = skia.Paint(AntiAlias=True)
                paint.setAlpha(max(0, min(255, int(alpha * 255))))
                self.canvas.drawImage(img, float(xy[0]), float(xy[1]), paint=paint)

        orig_x, orig_y, orig_centered = self.x, self.y, self.centered
        self.x, self.y, self.centered = float(pos[0]), float(pos[1]), False
        try:
            self.draw(_CanvasSurfaceProxy(canvas), camera=False if camera is None else camera)  # type: ignore[arg-type]
        finally:
            self.x, self.y, self.centered = orig_x, orig_y, orig_centered

    def draw(self, surface: Surface, camera: Any = None) -> None:
        """Renders cached glyphs and active reveal strokes onto ``surface``."""
        if not self.visible or self.opacity <= 0 or not self._symbols:
            return
        cx, cy, sc = (
            (float(self.x), float(self.y), float(self.scale))
            if camera is False
            else self.resolve_screen_transform(surface, camera)
        )
        fw, fh = self._bounding_box[2] * sc, self._bounding_box[3] * sc
        if getattr(self, "centered", False):
            cx -= fw * 0.5
            cy -= fh * 0.5

        cache_key = (
            self.color, round(sc, 4), self.glow, self.glow_color,
            self.glow_radius, self.glow_alpha, self.font_size, self._font, self._expression, self._setup,
        )
        if not hasattr(self, "_symbol_cache") or getattr(self, "_last_cache_key", None) != cache_key:
            self._symbol_cache = build_symbol_cache(self, sc)
            self._last_cache_key = cache_key
            self._last_cache_sc = sc

        rot = float(getattr(self, "rotation", 0.0))
        canvas = getattr(surface, "canvas", None)
        did_rot = abs(rot) > 1e-4 and canvas is not None
        if did_rot:
            piv_x, piv_y = cx + fw * 0.5, cy + fh * 0.5
            canvas.save()
            canvas.translate(float(piv_x), float(piv_y))
            canvas.rotate(rot)
            canvas.translate(float(-piv_x), float(-piv_y))

        try:
            total_syms = len(self._symbols)
            overlap = max(0.1, 15.0 / max(0.01, self.animation_speed))
            target = self.symbol_progress * (total_syms + overlap)
            for i in range(total_syms):
                if i >= target:
                    break
                local_prog = min(1.0, (target - i) / overlap)
                cache_entry = self._symbol_cache[i] if i < len(self._symbol_cache) else None
                if local_prog > 0 and cache_entry:
                    sym_hex = self._symbol_colors[i] if i < len(self._symbol_colors) else None
                    pulse_val = self.get_token_pulse(sym_hex)
                    draw_revealing_symbol(self, surface, cache_entry, cx, cy, sc, local_prog, pulse_intensity=pulse_val)
        finally:
            if did_rot:
                canvas.restore()
