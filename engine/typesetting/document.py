"""
Google Skia Typesetting Engine — TypstDocument Rich Document Object.
Compiles and renders rich structured documents (headings, lists, syntax-highlighted code blocks,
multi-column text, callouts, and inline math) powered by Typst and Google Skia.
"""

import io
from typing import Any, Dict, List, Optional, Tuple
import skia
import svgelements
import typst

from engine.core import Surface
from engine.nodes import Node
from engine.typesetting.compiler import compile_typst
from engine.typesetting.parser import build_skia_path
from engine.utils.opts import expose_opts_signature, split_opts
from ._spark_anim import draw_revealing_stroke_path, measure_path_length

__all__ = ["TypstDocument"]

_DOC_OPT_DEFAULTS: Dict[str, Any] = {
    "width": 600,
    "font_size": 24,
    "color": (255, 255, 255),
    "setup": "",
    "font": None,
    "centered": False,
    "glow": False,
    "glow_color": None,
    "glow_radius": 8.0,
    "glow_alpha": 0.40,
    "animation_style": "spark_trace",
    "animation_speed": 1.0,
}


def _extract_svg_rgb(paint_obj: Any, fallback: Tuple[int, ...]) -> Optional[Tuple[int, ...]]:
    """Extracts an ``(r, g, b)`` color tuple from a svgelements paint attribute."""
    if paint_obj is None or str(paint_obj).lower() in ("none", ""):
        return None
    try:
        r, g, b = int(paint_obj.red), int(paint_obj.green), int(paint_obj.blue)
        return fallback if (r == 0 and g == 0 and b == 0) else (r, g, b)
    except (AttributeError, TypeError, ValueError):
        return fallback


def _build_document_element(
    elem: Any,
    p_obj: svgelements.Path,
    base_color: Tuple[int, ...],
    scale: float,
    origin: Tuple[float, float],
) -> Dict[str, Any]:
    """Builds one renderable element dict from an SVG shape and normalized path."""
    sk_path = build_skia_path(p_obj)
    fill_col = _extract_svg_rgb(getattr(elem, "fill", None), base_color)
    stroke_obj = getattr(elem, "stroke", None)
    has_stroke = stroke_obj is not None and str(stroke_obj).lower() not in ("none", "")
    stroke_col = None
    stroke_w = 1.0
    inv_scale = 1.0 / max(1e-4, float(scale))
    if has_stroke:
        stroke_col = _extract_svg_rgb(stroke_obj, base_color)
        try:
            s_val = getattr(elem, "stroke_width", 1.0)
            stroke_w = max(1.5 * inv_scale, float(s_val if s_val is not None else 1.0))
        except (TypeError, ValueError):
            stroke_w = 1.5 * inv_scale
    elif fill_col is None:
        stroke_col = base_color
        stroke_w = 1.5 * inv_scale

    b = sk_path.computeTightBounds()
    return {
        "path": sk_path,
        "fill": fill_col,
        "stroke": stroke_col,
        "stroke_w": stroke_w,
        "bounds": (b.left(), b.top(), b.width(), b.height()),
        "min_x": origin[0],
        "min_y": origin[1],
        "total_len": measure_path_length(sk_path),
    }


class TypstDocument(Node):
    """Hardware-accelerated rich document typesetter powered by Typst and Google Skia."""

    def __init__(self, content: str, **kwargs):
        """Initializes document layout width, styling, glow, and progressive animation options."""
        st, extra = split_opts(kwargs, _DOC_OPT_DEFAULTS, passthrough_keys=("x", "y", "pos", "opacity", "scale", "rotation"))
        super().__init__(**extra)
        self._content = content
        self._width = st["width"]
        self._font_size = st["font_size"]
        self._color = tuple(st["color"])
        self._setup = st["setup"] or ""
        self._font = st["font"]
        self.centered = bool(st["centered"])

        self.glow = bool(st["glow"])
        self.glow_color = st["glow_color"]
        self.glow_radius = float(st["glow_radius"])
        self.glow_alpha = float(st["glow_alpha"])
        self.animation_style = st["animation_style"]
        self.animation_speed = float(st["animation_speed"])

        self.progress = 1.0
        self._elements: List[Dict[str, Any]] = []
        self._bounding_box = (0, 0, 0, 0)
        self._doc_scale = 1.0

        if content:
            self._compile_and_load()

    expose_opts_signature(__init__, _DOC_OPT_DEFAULTS)

    @property
    def content(self) -> str:
        """Typst markup source string."""
        return self._content

    @content.setter
    def content(self, val: str) -> None:
        """Updates document markup and recompiles layout paths."""
        if self._content != val:
            self._content = val
            self._compile_and_load()

    @property
    def setup(self) -> str:
        """Typst preamble/setup directives."""
        return self._setup

    @setup.setter
    def setup(self, val: str) -> None:
        """Updates setup directives and recompiles layout paths."""
        if self._setup != val:
            self._setup = str(val)
            self._compile_and_load()

    @property
    def font_size(self) -> int:
        """Base font size in pixels."""
        return self._font_size

    @font_size.setter
    def font_size(self, val: int) -> None:
        """Updates font size and recompiles layout paths."""
        if self._font_size != val:
            self._font_size = val
            self._compile_and_load()

    @property
    def width(self) -> Optional[int]:
        """Target wrap column width in Typst points, or ``None`` for unconstrained."""
        return self._width

    @width.setter
    def width(self, val: Optional[int]) -> None:
        """Updates column width and recompiles layout paths."""
        if self._width != val:
            self._width = val
            self._compile_and_load()

    @property
    def color(self) -> tuple:
        """Default RGB foreground color tuple."""
        return self._color

    @color.setter
    def color(self, val: Any) -> None:
        """Updates foreground color tuple and rebuilds element colors."""
        new_col = tuple(val)
        if getattr(self, "_color", None) != new_col:
            self._color = new_col
            if getattr(self, "_content", ""):
                self._compile_and_load()

    @property
    def font(self) -> Optional[str]:
        """Font family override for the document."""
        return self._font

    @font.setter
    def font(self, val: Optional[str]) -> None:
        """Updates font family override and recompiles document."""
        if getattr(self, "_font", None) != val:
            self._font = val
            if getattr(self, "_content", ""):
                self._compile_and_load()

    def get_width(self, zoom: float = 1.0) -> int:
        """Returns scaled pixel width of the compiled document."""
        return int(self._bounding_box[2] * self.scale * zoom)

    def get_height(self, zoom: float = 1.0) -> int:
        """Returns scaled pixel height of the compiled document."""
        return int(self._bounding_box[3] * self.scale * zoom)

    @staticmethod
    def _extract_svg_paths(svg: svgelements.SVG) -> List[Tuple[Any, svgelements.Path]]:
        """Extracts non-empty SVG shape paths from parsed SVG output."""
        all_paths = []
        for elem in svg.elements():
            if not isinstance(elem, svgelements.Shape) or isinstance(elem, svgelements.SVG):
                continue
            try:
                p_obj = svgelements.Path(elem)
                if p_obj.d:
                    all_paths.append((elem, p_obj))
            except (ValueError, TypeError, AttributeError):
                continue
        return all_paths

    def _compile_and_load(self) -> None:
        """Compiles document markup to SVG via Typst and populates vector element descriptors."""
        try:
            width_str = f"{self._width}pt" if self._width else "auto"
            svg_str = compile_typst(self._content, setup=self._setup, font=self._font, is_math=False, base_size_pt=10.0, page_width=width_str)
            svg = svgelements.SVG.parse(io.StringIO(svg_str))
            scale = self._font_size / 10.0
            self._doc_scale = scale
            self._elements = []
            all_paths = self._extract_svg_paths(svg)
            if not all_paths:
                self._bounding_box = (0, 0, 0, 0)
                return

            bboxes = [p.bbox() for _, p in all_paths if p.bbox() is not None]
            if not bboxes:
                self._bounding_box = (0, 0, 0, 0)
                return
            min_x, min_y = min(b[0] for b in bboxes), min(b[1] for b in bboxes)
            max_x, max_y = max(b[2] for b in bboxes), max(b[3] for b in bboxes)
            self._bounding_box = (0, 0, (max_x - min_x) * scale, (max_y - min_y) * scale)
            for elem, p_obj in all_paths:
                self._elements.append(_build_document_element(elem, p_obj, self._color, scale, (min_x, min_y)))
        except (typst.TypstError, ValueError, TypeError, AttributeError, RuntimeError) as exc:
            print(f"TypstDocument Load Error: {exc}")
            self._elements = []
            self._bounding_box = (0, 0, 0, 0)

    def write(
        self,
        surface: Surface,
        frame: int,
        start_frame: int,
        duration_frames: int,
        camera: Any = None,
        animation_style: str = "spark_trace",
    ) -> None:
        """Advances progressive document reveal for ``frame`` and draws onto ``surface``."""
        if frame < start_frame:
            return
        self.progress = min(1.0, max(0.0, (frame - start_frame) / max(1, duration_frames)))
        self.animation_style = animation_style
        self.draw(surface, camera)

    def _draw_resting_element(self, canvas: skia.Canvas, item: Dict[str, Any], op: float) -> None:
        """Draws one fully revealed document element with optional glow, fill, and stroke."""
        sk_path = item["path"]
        if self.glow and self.glow_radius > 0 and self.glow_alpha > 0:
            inv_d = 1.0 / max(1e-4, float(self._doc_scale))
            g_col = self.glow_color if self.glow_color else (item["fill"] or self._color)
            sigma = float(self.glow_radius * 0.5 * inv_d)
            glow_paint = skia.Paint(
                Color=skia.ColorSetARGB(int(self.glow_alpha * op * 255), int(g_col[0]), int(g_col[1]), int(g_col[2])),
                Style=skia.Paint.kStroke_Style, StrokeWidth=sigma,
                MaskFilter=skia.MaskFilter.MakeBlur(skia.kNormal_BlurStyle, sigma), AntiAlias=True,
            )
            canvas.drawPath(sk_path, glow_paint)
        if item["fill"]:
            c = item["fill"]
            canvas.drawPath(sk_path, skia.Paint(Color=skia.ColorSetARGB(int(op * 255), int(c[0]), int(c[1]), int(c[2])), Style=skia.Paint.kFill_Style, AntiAlias=True))
        if item["stroke"]:
            c = item["stroke"]
            canvas.drawPath(sk_path, skia.Paint(
                Color=skia.ColorSetARGB(int(op * 255), int(c[0]), int(c[1]), int(c[2])),
                Style=skia.Paint.kStroke_Style, StrokeWidth=item["stroke_w"],
                StrokeCap=skia.Paint.kRound_Cap, StrokeJoin=skia.Paint.kRound_Join, AntiAlias=True,
            ))

    def _draw_revealing_element(self, canvas: skia.Canvas, item: Dict[str, Any], anim: str, op: float, local_prog: float) -> None:
        """Draws one actively revealing document element with stroke spark or fade."""
        sk_path = item["path"]
        inv_d = 1.0 / max(1e-4, float(self._doc_scale))
        surf_alpha = max(0, min(255, int(self.opacity * local_prog)))
        canvas.translate(0.0, float((1.0 - local_prog) * 15.0 * inv_d))
        if anim not in ("draw", "cinematic_draw", "spark_trace", "stroke", "write", "calligraphy"):
            if item["fill"]:
                c = item["fill"]
                canvas.drawPath(sk_path, skia.Paint(Color=skia.ColorSetARGB(surf_alpha, int(c[0]), int(c[1]), int(c[2])), Style=skia.Paint.kFill_Style, AntiAlias=True))
            if item["stroke"]:
                c = item["stroke"]
                canvas.drawPath(sk_path, skia.Paint(
                    Color=skia.ColorSetARGB(surf_alpha, int(c[0]), int(c[1]), int(c[2])),
                    Style=skia.Paint.kStroke_Style, StrokeWidth=item["stroke_w"],
                    StrokeCap=skia.Paint.kRound_Cap, StrokeJoin=skia.Paint.kRound_Join, AntiAlias=True,
                ))
            return

        fill_alpha = max(0, min(255, int(surf_alpha * local_prog)))
        if item["fill"] and fill_alpha > 0:
            c = item["fill"]
            canvas.drawPath(sk_path, skia.Paint(Color=skia.ColorSetARGB(fill_alpha, int(c[0]), int(c[1]), int(c[2])), Style=skia.Paint.kFill_Style, AntiAlias=True))

        total_len = item.get("total_len", 0.0)
        base_col = item["stroke"] or item["fill"] or self._color
        is_spark = anim in ("spark_trace", "stroke", "write", "calligraphy")
        if is_spark:
            trail_len = max(8.0 * inv_d, total_len * 0.25)
            target_d = (total_len + trail_len) * local_prog
            start_d = max(0.0, target_d - trail_len)
            spark_col = (min(255, int(base_col[0]) + 150), min(255, int(base_col[1]) + 150), min(255, int(base_col[2]) + 150))
            sw = max(2.0 * inv_d, float(item["stroke_w"] if item["stroke"] else (self._font_size * 0.045 * inv_d)))
            alpha_s = surf_alpha / 255.0
        else:
            target_d, start_d, spark_col = total_len * local_prog, 0.0, base_col
            sw = float(item["stroke_w"] if item["stroke"] else max(1.5, self._font_size * 0.035) * inv_d)
            alpha_s = (surf_alpha / 255.0) if anim == "cinematic_draw" else op

        draw_revealing_stroke_path(
            canvas, sk_path, total_len, anim,
            (start_d, target_d, spark_col, sw),
            (bool(self.glow and self.glow_radius > 0), self.glow_color or base_col, float(self.glow_radius * 0.6 * inv_d), float(self.glow_alpha)),
            alpha_s,
        )

    def draw(self, surface: Surface, camera: Any = None) -> None:
        """Draws the document elements onto ``surface`` at the resolved camera transform."""
        if not self.visible or self.opacity <= 0 or not self._elements:
            return
        cx, cy, sc = self.resolve_screen_transform(surface, camera)
        dw, dh = self._bounding_box[2] * sc, self._bounding_box[3] * sc
        fx = cx - dw * 0.5 if self.centered else cx
        fy = cy - dh * 0.5 if self.centered else cy
        eff_scale = self._doc_scale * sc
        op = max(0.0, min(1.0, self.opacity / 255.0))
        overlap = max(0.1, 15.0 / max(0.01, getattr(self, "animation_speed", 1.0)))
        target = self.progress * (len(self._elements) + overlap)
        anim = getattr(self, "animation_style", "spark_trace")
        rot = float(getattr(self, "rotation", 0.0))

        canvas = surface.canvas
        canvas.save()
        if abs(rot) > 1e-4:
            piv_x, piv_y = fx + dw * 0.5, fy + dh * 0.5
            canvas.translate(float(piv_x), float(piv_y))
            canvas.rotate(rot)
            canvas.translate(float(-piv_x), float(-piv_y))
        canvas.translate(float(fx), float(fy))
        canvas.scale(float(eff_scale), float(eff_scale))
        for i, item in enumerate(self._elements):
            if i >= target:
                break
            local_prog = min(1.0, (target - i) / overlap)
            if local_prog <= 0.0:
                continue
            canvas.save()
            canvas.translate(float(-item["min_x"]), float(-item["min_y"]))
            if local_prog >= 1.0:
                self._draw_resting_element(canvas, item, op)
            else:
                self._draw_revealing_element(canvas, item, anim, op, local_prog)
            canvas.restore()
        canvas.restore()

    def get_screen_rect(
        self,
        surface: Surface,
        camera: Any = None,
        padding: float = 12.0,
    ) -> Tuple[float, float, float, float]:
        """Returns screen-space ``(x, y, width, height)`` enveloping this document."""
        cx, cy, sc = self.resolve_screen_transform(surface, camera)
        dw, dh = self._bounding_box[2] * sc, self._bounding_box[3] * sc
        fx = cx - dw * 0.5 if self.centered else cx
        fy = cy - dh * 0.5 if self.centered else cy
        pad = float(padding * sc)
        return (float(fx - pad), float(fy - pad), float(dw + pad * 2.0), float(dh + pad * 2.0))

    def draw_scanner(
        self,
        surface: Surface,
        progress: float = 0.5,
        camera: Any = None,
        direction: str = "vertical",
        palette: str = "cyan",
        padding: float = 14.0,
        time_sec: float = 0.0,
        **scanner_opts: Any,
    ) -> "TypstDocument":
        """Sweeps a forensic document laser scanner across this rendered document/proof."""
        from engine.ui._scanner_doc import draw_document_scanner

        rect = self.get_screen_rect(surface, camera=camera, padding=padding)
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
