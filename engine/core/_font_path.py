"""Curved-path typography helpers for ``SkiaFont.draw_on_path`` and ``draw_text_on_path``."""

import importlib
from typing import Any, Dict, List, Optional, Tuple
import skia

from engine.core.surface import _parse_color

__all__ = [
    "_build_path_paints",
    "_render_path_pass",
    "_resolve_curved_path",
]


def _resolve_curved_path(path: Any, reverse: bool) -> Optional[Tuple[skia.Path, float]]:
    """Resolve input waypoint sequence or ``skia.Path`` into a measured path and arc length."""
    if isinstance(path, skia.Path):
        base_path = path
    elif hasattr(path, "path") and isinstance(path.path, skia.Path):
        base_path = path.path
    elif isinstance(path, (list, tuple)) and path and isinstance(path[0], (list, tuple)):
        pf_mod = importlib.import_module("engine.geometry.path_follower")
        base_path = pf_mod.create_catmull_rom_path(path)
    else:
        return None
    if base_path.isEmpty():
        return None
    if reverse:
        eff_path = skia.Path()
        eff_path.reverseAddPath(base_path)
    else:
        eff_path = base_path
    path_len = skia.PathMeasure(eff_path, False).getLength()
    return (eff_path, path_len) if path_len > 0.001 else None


def _build_path_paints(
    color: Any,
    eff_a: float,
    opts: Dict[str, Any],
) -> List[Tuple[str, skia.Paint, float, float]]:
    """Construct shadow, stroke, and primary fill Skia paints for path text rendering."""
    paints: List[Tuple[str, skia.Paint, float, float]] = []
    shadow_alpha = float(opts["shadow_alpha"])
    if opts["shadow"] and shadow_alpha > 0.001:
        s_col = _parse_color(opts["shadow_color"], max(0.0, min(1.0, shadow_alpha * eff_a)))
        s_paint = skia.Paint(Color=s_col, AntiAlias=True)
        if opts["shadow_blur"] > 0.01:
            s_paint.setMaskFilter(skia.MaskFilter.MakeBlur(skia.kNormal_BlurStyle, float(opts["shadow_blur"])))
        off = opts["shadow_offset"]
        paints.append(("shadow", s_paint, float(off[0]), float(off[1])))
    stroke_width = float(opts["stroke_width"])
    stroke_alpha = float(opts["stroke_alpha"])
    if stroke_width > 0.001 and stroke_alpha > 0.001:
        st_col = _parse_color(opts["stroke_color"], max(0.0, min(1.0, stroke_alpha * eff_a)))
        st_paint = skia.Paint(
            Color=st_col, AntiAlias=True, Style=skia.Paint.kStroke_Style,
            StrokeWidth=stroke_width, StrokeCap=skia.Paint.kRound_Cap, StrokeJoin=skia.Paint.kRound_Join,
        )
        paints.append(("stroke", st_paint, 0.0, 0.0))
    fg_paint = skia.Paint(Color=_parse_color(color, eff_a), AntiAlias=True, Style=skia.Paint.kFill_Style)
    paints.append(("fill", fg_paint, 0.0, 0.0))
    return paints


def _render_path_pass(
    canvas: skia.Canvas,
    pass_item: Tuple[str, skia.Paint, float, float],
    text_spec: Tuple[str, skia.Path, skia.Font, float, float, float, Optional[List[float]]],
) -> None:
    """Draw a single shadow, stroke, or fill pass of glyphs along ``eff_path``."""
    pass_type, paint, dx, dy = pass_item
    if skia.ColorGetA(paint.getColor()) == 0:
        return
    active_text, eff_path, sf, start_h, v_offset, spacing, char_widths = text_spec
    if pass_type == "shadow":
        canvas.save()
        canvas.translate(dx, dy)
    if abs(spacing) > 0.001 and char_widths is not None:
        cur_h = start_h
        for ch, ch_w in zip(active_text, char_widths):
            mat = skia.Matrix()
            mat.setTranslate(cur_h, float(v_offset))
            canvas.drawTextOnPath(ch, eff_path, mat, sf, paint)
            cur_h += ch_w + spacing
    else:
        mat = skia.Matrix()
        mat.setTranslate(start_h, float(v_offset))
        canvas.drawTextOnPath(active_text, eff_path, mat, sf, paint)
    if pass_type == "shadow":
        canvas.restore()
