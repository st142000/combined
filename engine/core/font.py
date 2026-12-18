"""
Google Skia Typography & Font Engine.
Provides cached Typeface / Font management, subpixel text rasterization, multiline
layout, 9-point anchoring, curved path typography, and isolated surface text rendering.
"""

import math
from typing import Any, Dict, List, Optional, Tuple, Union
import skia

from engine.core._font_path import (
    _build_path_paints,
    _render_path_pass,
    _resolve_curved_path,
)
from engine.core._font_registry import (
    _FONT_CACHE,
    _MAX_FONT_CACHE_SIZE,
    RenderResult,
    _contains_devanagari,
    get_typeface,
    resolve_font_family_name,
)
from engine.core.rect import Rect
from engine.core._surface_glow import _norm_alpha
from engine.core.surface import Surface, _parse_color
from engine.utils.opts import expose_opts_signature, extract_opts

__all__ = [
    "RenderResult",
    "SkiaFont",
    "draw_text_on_path",
    "get_font",
    "get_typeface",
    "resolve_font_family_name",
]

_DRAW_CANVAS_OPT_DEFAULTS: Dict[str, Any] = {
    "shadow": False,
    "shadow_offset": (2, 2),
    "shadow_color": (0, 0, 0),
    "shadow_alpha": 0.5,
    "stroke_width": 0,
    "stroke_color": (0, 0, 0),
    "stroke_alpha": 1.0,
    "line_spacing": None,
}

_RENDER_OPT_DEFAULTS: Dict[str, Any] = {
    "align": "left",
    "shadow": False,
    "shadow_offset": (2, 2),
    "shadow_color": (0, 0, 0),
    "shadow_alpha": 0.5,
    "stroke_width": 0,
    "stroke_color": (0, 0, 0),
    "line_spacing": None,
}

_RENDER_TO_OPT_DEFAULTS: Dict[str, Any] = {
    "anchor": "topleft",
    "align": "left",
    "shadow": False,
    "shadow_offset": (2, 2),
    "stroke_width": 0,
    "stroke_color": (0, 0, 0),
    "line_spacing": None,
}

_DRAW_ON_PATH_OPT_DEFAULTS: Dict[str, Any] = {
    "alpha": 1.0,
    "letter_spacing": 0.0,
    "reverse": False,
    "progress": 1.0,
    "shadow": False,
    "shadow_offset": (2.0, 2.0),
    "shadow_color": (0, 0, 0),
    "shadow_alpha": 0.5,
    "shadow_blur": 0.0,
    "stroke_width": 0.0,
    "stroke_color": (0, 0, 0),
    "stroke_alpha": 1.0,
}

_TEXT_ON_PATH_OPT_DEFAULTS: Dict[str, Any] = {
    "v_offset": 0.0,
    "color": (255, 255, 255),
    "bold": False,
    "italic": False,
    **_DRAW_ON_PATH_OPT_DEFAULTS,
}


_INK_Y_CACHE: Dict[Tuple[int, str], Optional[Tuple[float, float]]] = {}
_MAX_INK_CACHE: int = 1024


def _measure_line_ink_y(skia_font: skia.Font, line_text: str) -> Optional[Tuple[float, float]]:
    """Returns tight visual ``(ink_top, ink_bot)`` relative to baseline 0 for ``line_text``."""
    if not line_text or not line_text.strip():
        return None
    key = (id(skia_font), line_text)
    cached = _INK_Y_CACHE.get(key, False)
    if cached is not False:
        return cached
    try:
        glyphs = skia_font.textToGlyphs(line_text)
        rects = skia_font.getBounds(glyphs)
        tops = [float(r.top()) for r in rects if r.width() > 0.0 or r.height() > 0.0]
        bots = [float(r.bottom()) for r in rects if r.width() > 0.0 or r.height() > 0.0]
        res = (min(tops), max(bots)) if tops and bots else None
    except (AttributeError, RuntimeError, TypeError, ValueError):
        res = None
    if len(_INK_Y_CACHE) >= _MAX_INK_CACHE:
        _INK_Y_CACHE.pop(next(iter(_INK_Y_CACHE)))
    _INK_Y_CACHE[key] = res
    return res


def _resolve_anchor_origin(
    x: float, y: float, total_w: float, total_h: float, f_ascent: float, anchor: str,
) -> Tuple[float, float]:
    """Compute top-left ``(bx, by)`` box corner from anchor point ``(x, y)``."""
    norm = anchor.lower().replace("_", "").replace("-", "")
    if norm in ("center", "midtop", "midbottom", "topcenter", "bottomcenter"):
        bx = x - total_w * 0.5
    elif "right" in norm:
        bx = x - total_w
    else:
        bx = x

    if norm in ("baseline", "alphabetic"):
        by = y + f_ascent
    elif "top" in norm:
        by = y
    elif norm in ("center", "midleft", "midright"):
        by = y - total_h * 0.5
    elif "bottom" in norm:
        by = y - total_h
    else:
        by = y
    return bx, by


def _build_canvas_paints(color: Any, alpha: float, opts: Dict[str, Any]) -> List[Tuple[skia.Paint, float, float]]:
    """Build shadow, stroke, and fill Skia paints for ``draw_to_canvas``."""
    paints: List[Tuple[skia.Paint, float, float]] = []
    if opts["shadow"]:
        s_col = _parse_color(opts["shadow_color"], max(0.0, min(1.0, opts["shadow_alpha"] * alpha)))
        off = opts["shadow_offset"]
        paints.append((skia.Paint(Color=s_col, AntiAlias=True), float(off[0]), float(off[1])))
    if opts["stroke_width"] > 0:
        st_col = _parse_color(opts["stroke_color"], max(0.0, min(1.0, opts["stroke_alpha"] * alpha)))
        st_paint = skia.Paint(
            Color=st_col, AntiAlias=True, Style=skia.Paint.kStroke_Style, StrokeWidth=float(opts["stroke_width"]),
        )
        paints.append((st_paint, 0.0, 0.0))
    paints.append((skia.Paint(Color=_parse_color(color, alpha), AntiAlias=True), 0.0, 0.0))
    return paints


class SkiaFont:
    """Studio typography wrapper around ``skia.Font`` with measurement and multiline anchoring."""

    def __init__(self, font_name: Optional[str] = None, size: int = 20, bold: bool = False, italic: bool = False):
        """Initialize a subpixel-antialiased ``SkiaFont`` with Devanagari fallback."""
        self.font_name = font_name
        self.size = max(4, int(round(size)))
        self.bold = bold
        self.italic = italic
        self.typeface = get_typeface(font_name, bold=bold, italic=italic)
        self.skia_font = skia.Font(self.typeface, self.size)
        self.skia_font.setSubpixel(True)
        self.skia_font.setEdging(skia.Font.Edging.kSubpixelAntiAlias)
        self._devanagari_font: Optional["SkiaFont"] = None
        fam_name = self.typeface.getFamilyName().lower() if self.typeface else ""
        self._is_devanagari_family = "devanagari" in fam_name

    def _get_devanagari_font(self) -> "SkiaFont":
        """Return lazily cached fallback font for Devanagari script glyphs."""
        if self._devanagari_font is None:
            self._devanagari_font = get_font("Noto Sans Devanagari", size=self.size, bold=self.bold, italic=self.italic)
        return self._devanagari_font

    def _effective_skia_font_for_text(self, text: str) -> skia.Font:
        """Select native or Devanagari-fallback ``skia.Font`` for ``text``."""
        if not self._is_devanagari_family and _contains_devanagari(text):
            return self._get_devanagari_font().skia_font
        return self.skia_font

    def measure(self, text: str, line_spacing: Optional[float] = None) -> Tuple[float, float]:
        """Return ``(width, height)`` of ``text`` in pixels supporting newlines and tabs."""
        lines = str(text).replace("\t", "    ").split("\n")
        if not lines:
            return (0.0, 0.0)
        max_w = max((self._effective_skia_font_for_text(ln).measureText(ln) for ln in lines), default=0.0)
        metrics = self.skia_font.getMetrics()
        single_h = -metrics.fAscent + metrics.fDescent
        if len(lines) == 1:
            return (max_w, single_h)
        eff_spacing = float(line_spacing) if line_spacing is not None else max(single_h + metrics.fLeading, self.size * 1.25)
        return (max_w, (len(lines) - 1) * eff_spacing + single_h)

    def text_size(self, text: str, line_spacing: Optional[float] = None) -> Tuple[int, int]:
        """Return ``(width, height)`` rounded to integers."""
        w, h = self.measure(str(text), line_spacing=line_spacing)
        return (int(round(w)), int(round(h)))

    def get_rect(self, text: str = "", line_spacing: Optional[float] = None) -> Rect:
        """Return ``Rect(0, 0, width, height)`` for measured ``text``."""
        w, h = self.measure(str(text), line_spacing=line_spacing)
        return Rect(0, 0, int(round(w)), int(round(h)))

    def get_height(self) -> int:
        """Return font height in pixels."""
        metrics = self.skia_font.getMetrics()
        return int(round(-metrics.fAscent + metrics.fDescent))

    def get_linesize(self) -> int:
        """Return default vertical line spacing in pixels."""
        metrics = self.skia_font.getMetrics()
        return int(round(max(-metrics.fAscent + metrics.fDescent + metrics.fLeading, self.size * 1.25)))

    def get_ascent(self) -> int:
        """Return positive ascender height in pixels."""
        return int(round(-self.skia_font.getMetrics().fAscent))

    def get_descent(self) -> int:
        """Return descender depth in pixels."""
        return int(round(self.skia_font.getMetrics().fDescent))

    def measure_ink_height(self, text: str, line_spacing: Optional[float] = None) -> float:
        """Returns tight vertical visual ink span (in pixels) of rendered glyphs across all lines."""
        lines = str(text).replace("\t", "    ").split("\n")
        if not lines:
            return 0.0
        metrics = self.skia_font.getMetrics()
        single_h = -metrics.fAscent + metrics.fDescent
        eff_spacing = float(line_spacing) if line_spacing is not None else max(single_h + metrics.fLeading, self.size * 1.25)
        spans = []
        for idx, ln in enumerate(lines):
            sf = self._effective_skia_font_for_text(ln)
            ink = _measure_line_ink_y(sf, ln)
            if ink is not None:
                spans.append((idx * eff_spacing + ink[0], idx * eff_spacing + ink[1]))
        if not spans:
            return float(self.measure(text, line_spacing=line_spacing)[1])
        return max(b for _, b in spans) - min(t for t, _ in spans)

    def draw_to_canvas(
        self,
        canvas: skia.Canvas,
        text: str,
        pos: Tuple[float, float],
        color: Any = (255, 255, 255),
        anchor: str = "topleft",
        align: str = "left",
        alpha: float = 1.0,
        **opts,
    ) -> Rect:
        """Draw multiline anchored text onto ``canvas`` with optional shadow and outline."""
        cfg = extract_opts(opts, _DRAW_CANVAS_OPT_DEFAULTS, "SkiaFont.draw_to_canvas")
        lines = str(text).replace("\t", "    ").split("\n")
        if not lines:
            return Rect(int(pos[0]), int(pos[1]), 0, 0)
        meas = []
        for ln in lines:
            line_sf = self._effective_skia_font_for_text(ln)
            meas.append((ln, line_sf, line_sf.measureText(ln)))
        total_w = max((w for _, _, w in meas), default=0.0)
        metrics = self.skia_font.getMetrics()
        single_h = -metrics.fAscent + metrics.fDescent
        eff_spacing = float(cfg["line_spacing"]) if cfg["line_spacing"] is not None else max(single_h + metrics.fLeading, self.size * 1.25)
        total_h = (len(lines) - 1) * eff_spacing + single_h
        bx, by = _resolve_anchor_origin(float(pos[0]), float(pos[1]), total_w, total_h, metrics.fAscent, anchor)

        norm_anc = anchor.lower().replace("_", "").replace("-", "")
        if norm_anc in ("center", "midleft", "midright"):
            ink_spans = []
            for idx, (ln, line_sf, _) in enumerate(meas):
                ink = _measure_line_ink_y(line_sf, ln)
                if ink is not None:
                    ink_spans.append((idx * eff_spacing + ink[0], idx * eff_spacing + ink[1]))
            if ink_spans:
                ink_top = min(t for t, _ in ink_spans)
                ink_bot = max(b for _, b in ink_spans)
                baseline_0 = float(pos[1]) - (ink_top + ink_bot) * 0.5
                by = baseline_0 + metrics.fAscent

        for paint, dx, dy in _build_canvas_paints(color, alpha, cfg):
            if skia.ColorGetA(paint.getColor()) == 0:
                continue
            for idx, (line_text, line_sf, line_w) in enumerate(meas):
                if not line_text:
                    continue
                lx = bx + ((total_w - line_w) * 0.5 if align == "center" else ((total_w - line_w) if align == "right" else 0.0))
                canvas.drawString(line_text, lx + dx, by - metrics.fAscent + idx * eff_spacing + dy, line_sf, paint)
        return Rect(int(bx), int(by), int(math.ceil(total_w)), int(math.ceil(total_h)))

    expose_opts_signature(draw_to_canvas, _DRAW_CANVAS_OPT_DEFAULTS)

    def render(
        self,
        text: str,
        fgcolor: Any = (255, 255, 255),
        bgcolor: Optional[Any] = None,
        **opts: Any,
    ) -> RenderResult:
        """Render ``text`` to an isolated ``Surface`` and return ``RenderResult(surface, rect)``."""
        cfg = extract_opts(opts, _RENDER_OPT_DEFAULTS, "SkiaFont.render")
        text_str = str(text)
        w, h = self.measure(text_str, line_spacing=cfg["line_spacing"])
        pad = max(4, int(math.ceil(cfg["stroke_width"])) + 2)
        if cfg["shadow"]:
            pad = max(pad, int(math.ceil(max(abs(cfg["shadow_offset"][0]), abs(cfg["shadow_offset"][1])))) + 4)
        surf_w, surf_h = max(1, int(math.ceil(w)) + pad * 2), max(1, int(math.ceil(h)) + pad * 2)
        surf = Surface(surf_w, surf_h, transparent=(bgcolor is None))
        if bgcolor is not None:
            surf.fill(bgcolor)
        self.draw_to_canvas(surf.canvas, text_str, (pad, pad), color=fgcolor, anchor="topleft", **cfg)
        return RenderResult(surf, Rect(0, 0, surf_w, surf_h))

    expose_opts_signature(render, _RENDER_OPT_DEFAULTS)

    def render_to(
        self,
        surface: Any,
        dest: Union[Tuple[float, float], Rect],
        text: str,
        fgcolor: Any = (255, 255, 255),
        **opts: Any,
    ) -> Rect:
        """Draw ``text`` directly onto ``surface`` at ``dest``."""
        cfg = extract_opts(opts, _RENDER_TO_OPT_DEFAULTS, "SkiaFont.render_to")
        canvas = surface.canvas if hasattr(surface, "canvas") else surface
        x = dest[0] if isinstance(dest, (tuple, list, Rect)) else 0
        y = dest[1] if isinstance(dest, (tuple, list, Rect)) else 0
        return self.draw_to_canvas(canvas, str(text), (x, y), color=fgcolor, **cfg)

    expose_opts_signature(render_to, _RENDER_TO_OPT_DEFAULTS)

    def draw_on_path(
        self,
        canvas: skia.Canvas,
        text: str,
        path: Union[skia.Path, List[Tuple[float, float]], Any],
        align: str = "left",
        offset: float = 0.0,
        v_offset: float = 0.0,
        color: Any = (255, 255, 255),
        **opts,
    ) -> float:
        """Draw curved typography along a vector path or polyline."""
        cfg = extract_opts(opts, _DRAW_ON_PATH_OPT_DEFAULTS, "SkiaFont.draw_on_path")
        p = max(0.0, min(1.0, float(cfg["progress"])))
        if p <= 0.001:
            return 0.0
        active_text = str(text)[: max(1, int(round(len(text) * p)))] if p < 0.999 else str(text)
        if not active_text:
            return 0.0
        resolved = _resolve_curved_path(path, bool(cfg["reverse"]))
        if resolved is None:
            return 0.0
        eff_path, path_len = resolved
        sf = self._effective_skia_font_for_text(active_text)
        spacing = float(cfg["letter_spacing"])
        char_widths = [sf.measureText(ch) for ch in active_text] if abs(spacing) > 0.001 else None
        total_w = (sum(char_widths) + max(0, len(active_text) - 1) * spacing) if char_widths is not None else sf.measureText(active_text)
        norm_align = align.lower().strip()
        start_h = (path_len - total_w) * 0.5 + float(offset) if norm_align in ("center", "middle") else ((path_len - total_w - float(offset)) if norm_align in ("right", "end") else float(offset))
        eff_a = _norm_alpha(cfg["alpha"])
        if eff_a <= 0.001:
            return total_w
        spec = (active_text, eff_path, sf, start_h, float(v_offset), spacing, char_widths)
        for item in _build_path_paints(color, eff_a, cfg):
            _render_path_pass(canvas, item, spec)
        return total_w

    expose_opts_signature(draw_on_path, _DRAW_ON_PATH_OPT_DEFAULTS)


def draw_text_on_path(
    canvas: skia.Canvas,
    text: str,
    path: Union[skia.Path, List[Tuple[float, float]], Any],
    font: Optional[Union[str, SkiaFont]] = "Inter",
    size: Union[int, float] = 24,
    align: str = "left",
    offset: float = 0.0,
    **opts,
) -> float:
    """Render curved typography directly along an arbitrary vector path."""
    cfg = extract_opts(opts, _TEXT_ON_PATH_OPT_DEFAULTS, "draw_text_on_path")
    bold, italic = bool(cfg.pop("bold")), bool(cfg.pop("italic"))
    v_offset, color = cfg.pop("v_offset"), cfg.pop("color")
    sk_font = font if isinstance(font, SkiaFont) else get_font(font, size=int(round(size)), bold=bold, italic=italic)
    return sk_font.draw_on_path(canvas=canvas, text=text, path=path, align=align, offset=offset, v_offset=v_offset, color=color, **cfg)


expose_opts_signature(draw_text_on_path, _TEXT_ON_PATH_OPT_DEFAULTS)


def get_font(font_name: Optional[str] = None, size: int = 20, bold: bool = False, italic: bool = False) -> SkiaFont:
    """Return bounded-cached ``SkiaFont`` matching requested family and weight."""
    key = (font_name, int(round(size)), bool(bold), bool(italic))
    if key in _FONT_CACHE:
        return _FONT_CACHE[key]
    font = SkiaFont(font_name, size, bold=bold, italic=italic)
    if len(_FONT_CACHE) >= _MAX_FONT_CACHE_SIZE:
        _FONT_CACHE.pop(next(iter(_FONT_CACHE)))
    _FONT_CACHE[key] = font
    return font
