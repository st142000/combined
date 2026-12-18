"""Analytic SDF card rendering, glow/rim passes, and surface caching."""

import math
from typing import Tuple, Optional, Any, Union, Dict, Sequence
import skia

from engine.core.surface import Surface, _parse_color
from engine.shaders.grain import draw_film_grain
from engine.utils.opts import extract_opts


_CARD_SURFACE_CACHE: dict = {}
_MAX_CARD_CACHE_ENTRIES: int = 256


def resolve_skia_canvas(target: Any) -> skia.Canvas:
    """Extracts a `skia.Canvas` from a `Surface`, `GameScene`, or `skia.Canvas`."""
    if isinstance(target, skia.Canvas):
        return target
    if hasattr(target, "canvas") and isinstance(target.canvas, skia.Canvas):
        return target.canvas
    if hasattr(target, "screen") and hasattr(target.screen, "canvas"):
        return target.screen.canvas
    return target


def clear_card_cache() -> None:
    """Flushes the global SDF card surface cache."""
    _CARD_SURFACE_CACHE.clear()


def _compute_notch_rect(
    card_x: float,
    card_y: float,
    glow_pad: int,
    top_notch: Optional[Tuple[float, float]],
) -> Optional[skia.Rect]:
    """Internal helper to compute notch rect."""
    if top_notch is None:
        return None
    nx1 = card_x + float(top_notch[0])
    nx2 = card_x + float(top_notch[1])
    if nx2 - nx1 > 6.0:
        nx1 += 1.5
        nx2 -= 1.5
    notch_h = max(24.0, float(glow_pad) * 1.5)
    return skia.Rect.MakeLTRB(nx1, card_y - notch_h, nx2, card_y + notch_h)


def _draw_sdf_glow_passes(
    canvas: skia.Canvas,
    rrect: skia.RRect,
    g_col: Tuple[int, ...],
    glow_width: float,
    glow_alpha: float,
    glow_pad: int,
    notch_rect: Optional[skia.Rect],
) -> None:
    """Internal helper to draw sdf glow passes."""
    if glow_width <= 0.0 or glow_alpha <= 0.0:
        return
    eff_glow_w = min(float(glow_width), max(1.0, (float(glow_pad) - 2.0) / 2.15)) if glow_pad > 3 else float(glow_width)
    if notch_rect is not None:
        canvas.save()
        canvas.clipRect(notch_rect, skia.ClipOp.kDifference, doAntiAlias=True)

    outer_paint = skia.Paint(
        Color=_parse_color(g_col, glow_alpha * 0.75),
        Style=skia.Paint.kStroke_Style,
        StrokeWidth=float(eff_glow_w),
        AntiAlias=True,
        MaskFilter=skia.MaskFilter.MakeBlur(skia.kNormal_BlurStyle, eff_glow_w * 0.55),
    )
    canvas.drawRRect(rrect, outer_paint)

    core_w = max(2.0, eff_glow_w * 0.5)
    inner_paint = skia.Paint(
        Color=_parse_color(g_col, glow_alpha * 0.95),
        Style=skia.Paint.kStroke_Style,
        StrokeWidth=float(core_w),
        AntiAlias=True,
        MaskFilter=skia.MaskFilter.MakeBlur(skia.kNormal_BlurStyle, core_w * 0.35),
    )
    canvas.drawRRect(rrect, inner_paint)

    if notch_rect is not None:
        canvas.restore()


def _draw_sdf_drop_shadow(
    canvas: skia.Canvas,
    rrect: skia.RRect,
    style: dict,
    bg_a: float,
    notch_rect: Optional[skia.Rect],
) -> None:
    """Draws soft elevated ambient drop shadow beneath an SDF card."""
    sh_a = float(style["shadow_alpha"]) * bg_a
    sh_blur = float(style["shadow_blur"])
    if sh_a <= 0.004 or sh_blur <= 0.0:
        return
    dx, dy = float(style["shadow_offset"][0]), float(style["shadow_offset"][1])
    sh_rect = rrect.rect().makeOffset(dx, dy)
    rx, ry = rrect.getSimpleRadii().x(), rrect.getSimpleRadii().y()
    sh_rrect = skia.RRect.MakeRectXY(sh_rect, rx, ry)
    if notch_rect is not None:
        canvas.save()
        canvas.clipRect(notch_rect, skia.ClipOp.kDifference, doAntiAlias=True)
    sh_paint = skia.Paint(
        Color=_parse_color(style["shadow_color"], sh_a),
        Style=skia.Paint.kFill_Style,
        AntiAlias=True,
        MaskFilter=skia.MaskFilter.MakeBlur(skia.kNormal_BlurStyle, sh_blur * 0.5),
    )
    canvas.drawRRect(sh_rrect, sh_paint)
    if notch_rect is not None:
        canvas.restore()


def _draw_sdf_fill_and_rim(
    canvas: skia.Canvas,
    rect: skia.Rect,
    rrect: skia.RRect,
    geom: Tuple[float, float, float, float],
    style: dict,
    bg_a: float,
    notch_rect: Optional[skia.Rect],
) -> None:
    """Internal helper to draw frosted backdrop, gradient fill, inner blooms, micro-grain, and top rim."""
    card_x, card_y, width, height = geom

    blur_sigma = float(style["backdrop_blur"])
    if blur_sigma > 0.25 and bg_a > 0.02:
        canvas.save()
        canvas.clipRRect(rrect, doAntiAlias=True)
        blur_f = skia.ImageFilters.Blur(blur_sigma, blur_sigma, skia.TileMode.kClamp)
        layer_rec = skia.Canvas.SaveLayerRec(rect, None, blur_f, 0)
        canvas.saveLayer(layer_rec)
        canvas.restore()
        canvas.restore()

    fill_paint = skia.Paint(Color=_parse_color(style["bg_color"]), Style=skia.Paint.kFill_Style, AntiAlias=True)
    gradient = style["gradient"]
    if gradient and len(gradient) >= 2:
        ang_rad = math.radians(style["gradient_angle"])
        cx, cy = card_x + width * 0.5, card_y + height * 0.5
        dx, dy = math.cos(ang_rad) * width * 0.5, math.sin(ang_rad) * height * 0.5
        n_stops = len(gradient)
        cols = [_parse_color(c, bg_a) for c in gradient]
        pos = [float(i) / float(n_stops - 1) for i in range(n_stops)]
        fill_paint.setShader(skia.GradientShader.MakeLinear(
            [skia.Point(cx - dx, cy - dy), skia.Point(cx + dx, cy + dy)],
            cols,
            pos,
        ))
    canvas.drawRRect(rrect, fill_paint)

    blooms = style["inner_blooms"]
    noise_a = float(style["noise_alpha"])
    if (blooms or noise_a > 0.002) and bg_a > 0.02:
        canvas.save()
        canvas.clipRRect(rrect, doAntiAlias=True)
        if blooms:
            max_dim = max(float(width), float(height), 1.0)
            for item in blooms:
                (nx, ny), col, rad_ratio, b_alpha = item
                ba = float(b_alpha) * bg_a
                if ba <= 0.003:
                    continue
                bx = card_x + float(nx) * float(width)
                by = card_y + float(ny) * float(height)
                br = max(2.0, max_dim * float(rad_ratio))
                bp = skia.Paint(Style=skia.Paint.kFill_Style, AntiAlias=True, BlendMode=skia.BlendMode.kScreen)
                bp.setShader(skia.GradientShader.MakeRadial(
                    skia.Point(bx, by),
                    br,
                    [_parse_color(col, ba), _parse_color(col, 0.0)],
                    [0.0, 1.0],
                    skia.TileMode.kClamp,
                ))
                canvas.drawRect(rect, bp)
        if noise_a > 0.002:
            draw_film_grain(
                canvas,
                rect=rect,
                intensity=noise_a * bg_a * 0.5,
                blend_mode=skia.BlendMode.kSoftLight,
            )
        canvas.restore()

    if style["top_rim"] and bg_a > 0.1:
        rim_h = max(2.0, min(10.0, float(height) * 0.12))
        rim_rect = skia.Rect.MakeXYWH(card_x, card_y, float(width), rim_h)
        rim_paint = skia.Paint(Style=skia.Paint.kFill_Style, AntiAlias=True)
        rim_paint.setShader(skia.GradientShader.MakeLinear(
            [skia.Point(card_x + width * 0.5, card_y), skia.Point(card_x + width * 0.5, card_y + rim_h)],
            [skia.ColorSetARGB(int(45 * bg_a), 255, 255, 255), skia.ColorSetARGB(0, 255, 255, 255)],
        ))
        canvas.save()
        canvas.clipRRect(rrect, doAntiAlias=True)
        if notch_rect is not None:
            canvas.clipRect(notch_rect, skia.ClipOp.kDifference, doAntiAlias=True)
        canvas.drawRect(rim_rect, rim_paint)
        canvas.restore()


def _make_border_shader(
    rect: skia.Rect,
    style: dict,
    b_a: float,
) -> Optional[skia.Shader]:
    """Builds directional specular border gradient shader (cool top-left catchlight tapering into quiet shadow edges)."""
    b_grad = style["border_gradient"]
    if b_grad and len(b_grad) >= 2:
        stops_col = [_parse_color(c, b_a if len(c) <= 3 else (float(c[3]) / 255.0) * b_a) for c in b_grad]
    elif style["specular_border"]:
        base = style["border_color"][:3]
        # Blend toward refined cool glass-silver so structural cards avoid harsh neon outlines
        hi_silver = (232, 238, 250)
        lo_slate = (78, 88, 108)
        bright = tuple(min(255, int(base[i] * 0.25 + hi_silver[i] * 0.75)) for i in range(3))
        mid = tuple(int(base[i] * 0.18 + lo_slate[i] * 0.82) for i in range(3))
        tail = tuple(min(255, int(base[i] * 0.35 + hi_silver[i] * 0.65)) for i in range(3))
        stops_col = [
            _parse_color(bright, min(1.0, b_a * 0.85)),
            _parse_color(mid, b_a * 0.22),
            _parse_color(mid, b_a * 0.14),
            _parse_color(tail, b_a * 0.42),
        ]
    else:
        return None

    cx, cy = rect.centerX(), rect.centerY()
    hw, hh = rect.width() * 0.5, rect.height() * 0.5
    ang = math.radians(float(style["border_gradient_angle"]))
    dx, dy = math.cos(ang) * hw, math.sin(ang) * hh
    n = len(stops_col)
    positions = [float(i) / float(n - 1) for i in range(n)]
    return skia.GradientShader.MakeLinear(
        [skia.Point(cx - dx, cy - dy), skia.Point(cx + dx, cy + dy)],
        stops_col,
        positions,
    )


def _draw_sdf_border_and_sheen(
    canvas: skia.Canvas,
    rect: skia.Rect,
    rrect: skia.RRect,
    geom: Tuple[float, float, float, float, float],
    style: dict,
    b_a: float,
    bg_a: float,
    notch_rect: Optional[skia.Rect],
) -> None:
    """Internal helper to draw directional specular border, inner bevel, and top sheen."""
    card_x, card_y, width, height, corner_radius = geom
    border_width = float(style["border_width"])

    if style["inner_bevel"] and bg_a > 0.08:
        bev_w = max(0.85, min(1.5, border_width * 0.7))
        inset = border_width + bev_w * 0.5
        if width > inset * 2.5 and height > inset * 2.5:
            bev_r = max(0.0, corner_radius - inset)
            bev_rrect = skia.RRect.MakeRectXY(rect.makeInset(inset, inset), bev_r, bev_r)
            bev_paint = skia.Paint(Style=skia.Paint.kStroke_Style, StrokeWidth=bev_w, AntiAlias=True)
            bev_paint.setShader(skia.GradientShader.MakeLinear(
                [skia.Point(card_x, card_y), skia.Point(card_x, card_y + height * 0.42)],
                [skia.ColorSetARGB(int(68 * bg_a), 255, 255, 255), skia.ColorSetARGB(0, 255, 255, 255)],
                [0.0, 1.0],
            ))
            canvas.save()
            if notch_rect is not None:
                canvas.clipRect(notch_rect, skia.ClipOp.kDifference, doAntiAlias=True)
            canvas.drawRRect(bev_rrect, bev_paint)
            canvas.restore()

    if border_width > 0 and b_a > 0:
        half_bw = border_width * 0.5
        stroke_paint = skia.Paint(
            Color=_parse_color(style["border_color"]), Style=skia.Paint.kStroke_Style, StrokeWidth=border_width, AntiAlias=True,
        )
        border_shader = _make_border_shader(rect, style, b_a)
        if border_shader is not None:
            stroke_paint.setShader(border_shader)
        if corner_radius > 0 and (width > border_width * 2) and (height > border_width * 2):
            inset_r = max(0.0, corner_radius - half_bw)
            stroke_rrect = skia.RRect.MakeRectXY(rect.makeInset(half_bw, half_bw), inset_r, inset_r)
        else:
            stroke_rrect = rrect
        if notch_rect is not None:
            canvas.save()
            canvas.clipRect(notch_rect, skia.ClipOp.kDifference, doAntiAlias=True)
            canvas.drawRRect(stroke_rrect, stroke_paint)
            canvas.restore()
        else:
            canvas.drawRRect(stroke_rrect, stroke_paint)

    sheen_factor = float(style["sheen_factor"])
    if sheen_factor > 0.0 and bg_a > 0:
        sheen_h = height * 0.35
        sheen_rect = skia.Rect.MakeXYWH(card_x, card_y, float(width), float(sheen_h))
        sheen_paint = skia.Paint(Style=skia.Paint.kFill_Style, AntiAlias=True)
        sheen_paint.setShader(skia.GradientShader.MakeLinear(
            [skia.Point(card_x + width * 0.5, card_y), skia.Point(card_x + width * 0.5, card_y + sheen_h)],
            [skia.ColorSetARGB(int(sheen_factor * 50 * bg_a), 255, 255, 255), skia.ColorSetARGB(0, 255, 255, 255)],
        ))
        canvas.save()
        canvas.clipRRect(rrect, doAntiAlias=True)
        canvas.drawRect(sheen_rect, sheen_paint)
        canvas.restore()


_SDF_DRAW_DEFAULTS: Dict[str, Any] = {
    "bg_color": (15, 20, 30, 220),
    "border_color": (255, 255, 255, 255),
    "border_width": 1.0,
    "glow_pad": 30,
    "glow_color": None,
    "glow_alpha": 0.35,
    "glow_width": 0.0,
    "gradient": None,
    "gradient_angle": 90.0,
    "sheen_factor": 0.0,
    "top_rim": False,
    "top_notch": None,
    "shadow_alpha": 0.0,
    "shadow_blur": 26.0,
    "shadow_offset": (0.0, 14.0),
    "shadow_color": (0, 0, 0),
    "inner_blooms": None,
    "specular_border": False,
    "border_gradient": None,
    "border_gradient_angle": 135.0,
    "inner_bevel": False,
    "noise_alpha": 0.0,
    "backdrop_blur": 0.0,
}


def draw_sdf_card_to_canvas(
    canvas: Union[skia.Canvas, Surface, Any],
    x: float,
    y: float,
    width: float,
    height: float,
    corner_radius: float,
    **opts,
) -> None:
    """Renders an analytic SDF rounded card with optional drop shadow, outer glow, frosted backdrop, inner blooms, and specular rim."""
    st = extract_opts(opts, _SDF_DRAW_DEFAULTS, "draw_sdf_card_to_canvas")
    canvas = resolve_skia_canvas(canvas)
    glow_pad = int(st["glow_pad"])
    card_x, card_y = float(x + glow_pad), float(y + glow_pad)
    w_f, h_f, r_f = float(width), float(height), float(corner_radius)
    rect = skia.Rect.MakeXYWH(card_x, card_y, w_f, h_f)
    rrect = skia.RRect.MakeRectXY(rect, r_f, r_f)

    bg_color, border_color = st["bg_color"], st["border_color"]
    bg_a = (bg_color[3] / 255.0) if len(bg_color) > 3 else 1.0
    b_a = (border_color[3] / 255.0) if len(border_color) > 3 else 1.0
    g_col = (st["glow_color"] if st["glow_color"] else border_color)[:3]
    notch_rect = _compute_notch_rect(card_x, card_y, glow_pad, st["top_notch"])

    _draw_sdf_drop_shadow(canvas, rrect, st, bg_a, notch_rect)
    _draw_sdf_glow_passes(canvas, rrect, g_col, st["glow_width"], st["glow_alpha"], glow_pad, notch_rect)
    _draw_sdf_fill_and_rim(canvas, rect, rrect, (card_x, card_y, w_f, h_f), st, bg_a, notch_rect)
    _draw_sdf_border_and_sheen(canvas, rect, rrect, (card_x, card_y, w_f, h_f, r_f), st, b_a, bg_a, notch_rect)


def _norm_blooms_key(blooms: Optional[Sequence[Any]]) -> Optional[tuple]:
    """Returns hashable key for inner_blooms sequence."""
    if not blooms:
        return None
    out = []
    for (nx, ny), col, rad_ratio, alpha in blooms:
        out.append(((round(float(nx), 3), round(float(ny), 3)), tuple(int(c) for c in col[:3]), round(float(rad_ratio), 3), round(float(alpha), 3)))
    return tuple(out)


def _get_card_cache_key(params: dict) -> tuple:
    """Return card cache key."""
    g_col = params["glow_color"]
    grad = params["gradient"]
    notch = params["top_notch"]
    b_grad = params["border_gradient"]
    return (
        int(round(params["width"])),
        int(round(params["height"])),
        round(float(params["corner_radius"]), 2),
        tuple(params["bg_color"]),
        tuple(params["border_color"]),
        round(float(params["border_width"]), 2),
        int(params["glow_pad"]),
        tuple(g_col) if g_col else None,
        round(float(params["glow_alpha"]), 3),
        round(float(params["glow_width"]), 2),
        tuple(tuple(c) for c in grad) if grad else None,
        round(float(params["gradient_angle"]), 2),
        round(float(params["sheen_factor"]), 3),
        bool(params["top_rim"]),
        (round(float(notch[0]), 2), round(float(notch[1]), 2)) if notch else None,
        round(float(params["shadow_alpha"]), 3),
        round(float(params["shadow_blur"]), 2),
        (round(float(params["shadow_offset"][0]), 2), round(float(params["shadow_offset"][1]), 2)),
        tuple(params["shadow_color"][:3]),
        _norm_blooms_key(params["inner_blooms"]),
        bool(params["specular_border"]),
        tuple(tuple(c) for c in b_grad) if b_grad else None,
        round(float(params["border_gradient_angle"]), 2),
        bool(params["inner_bevel"]),
        round(float(params["noise_alpha"]), 3),
    )


def _allocate_sdf_surface(params: dict) -> Surface:
    """Internal helper to allocate sdf surface."""
    glow_pad = params["glow_pad"]
    surf = Surface(
        int(math.ceil(float(params["width"]) + glow_pad * 2)),
        int(math.ceil(float(params["height"]) + glow_pad * 2)),
        transparent=True,
    )
    style_keys = {k: params[k] for k in _SDF_DRAW_DEFAULTS}
    draw_sdf_card_to_canvas(surf.canvas, 0.0, 0.0, float(params["width"]), float(params["height"]), float(params["corner_radius"]), **style_keys)
    return surf


_RENDER_CARD_DEFAULTS: Dict[str, Any] = {
    **_SDF_DRAW_DEFAULTS,
    "border_color": (0, 200, 255, 255),
    "border_width": 1.5,
    "canvas": None,
    "pos": (0.0, 0.0),
    "copy": True,
    "cache": True,
}


def render_sdf_card(
    width: int,
    height: int,
    corner_radius: float,
    **opts,
) -> Optional[Surface]:
    """Renders or draws a cached high-fidelity SDF card surface or composites it onto a canvas."""
    st = extract_opts(opts, _RENDER_CARD_DEFAULTS, "render_sdf_card")
    canvas, pos, copy_surf, use_cache = st["canvas"], st["pos"], bool(st["copy"]), bool(st["cache"])
    params = {"width": width, "height": height, "corner_radius": corner_radius, **{k: st[k] for k in _SDF_DRAW_DEFAULTS}}

    if use_cache:
        cache_key = _get_card_cache_key(params)
        entry = _CARD_SURFACE_CACHE.get(cache_key)
        if entry is None:
            surf = _allocate_sdf_surface(params)
            img = surf.surface.makeImageSnapshot()
            if len(_CARD_SURFACE_CACHE) >= _MAX_CARD_CACHE_ENTRIES:
                _CARD_SURFACE_CACHE.pop(next(iter(_CARD_SURFACE_CACHE)))
            _CARD_SURFACE_CACHE[cache_key] = (surf, img)
            entry = (surf, img)
        cached_surf, cached_img = entry
        if canvas is not None:
            resolve_skia_canvas(canvas).drawImage(cached_img, float(pos[0]), float(pos[1]), skia.SamplingOptions())
            return None
        return cached_surf.copy() if copy_surf else cached_surf

    if canvas is not None:
        style_keys = {k: st[k] for k in _SDF_DRAW_DEFAULTS}
        draw_sdf_card_to_canvas(canvas, pos[0], pos[1], float(width), float(height), float(corner_radius), **style_keys)
        return None
    return _allocate_sdf_surface(params)


__all__ = [
    "clear_card_cache",
    "draw_sdf_card_to_canvas",
    "render_sdf_card",
    "resolve_skia_canvas",
]
