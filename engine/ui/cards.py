"""
Google Skia UI — Cards, Panels, Halos and Badges.
Provides position resolution, analytic SDF rounded cards, glassmorphic panels,
window headers, and indicator badges.
"""

from dataclasses import dataclass
from typing import Tuple, Optional, Any, Union, Sequence, Dict, List
import skia

from engine.core.font import get_font as _get_engine_font
from engine.core.rect import compute_viewport_fit
from engine.core.surface import Surface, _parse_color
from engine.core.font import SkiaFont
from ._cards_sdf import (
    clear_card_cache,
    draw_sdf_card_to_canvas,
    render_sdf_card,
    resolve_skia_canvas,
)


def resolve_ui_pos(
    scene: Any,
    pos: Optional[Tuple[float, float]],
    scale: Optional[float] = None,
    default_pos: Tuple[float, float] = (0.0, 0.0),
) -> Tuple[float, float]:
    """
    Resolves a UI screen position tuple cleanly across resolutions & aspect ratios:
    - If `pos` is None: returns `(default_pos[0], default_pos[1])` unchanged (already in target screen px).
    - If `pos[0]` or `pos[1]` is a `ScreenPoint` (`_is_screen_space=True`): returns physical pixels as-is.
    - Otherwise treats `pos` as canonical logical coordinates and maps via `scale` + `viewport_offset`.
    """
    if pos is None:
        return float(default_pos[0]), float(default_pos[1])

    px, py = pos[0], pos[1]
    if getattr(px, "_is_screen_space", False) or getattr(py, "_is_screen_space", False):
        return float(px), float(py)

    eff_sc = float(scale if scale is not None else getattr(scene, "scale", 1.0))
    vx, vy = getattr(scene, "viewport_offset", (0.0, 0.0))
    if (vx == 0.0 and vy == 0.0) and scene is not None and hasattr(scene, "screen") and hasattr(scene.screen, "get_size"):
        canvas = getattr(scene.screen, "canvas", None)
        is_log = getattr(scene.screen, "_is_logical_scaled", False) or (
            canvas is not None and getattr(canvas, "_is_logical_scaled", False)
        )
        if not is_log:
            sw, sh = scene.screen.get_size()
            cw = float(getattr(scene, "canonical_logical_w", 1080.0 if sh > sw else 1920.0))
            ch = float(getattr(scene, "canonical_logical_h", 1920.0 if sh > sw else 1080.0))
            _, vx, vy, _, _ = compute_viewport_fit(sw, sh, cw, ch)

    return float(vx) + float(px) * eff_sc, float(vy) + float(py) * eff_sc


def draw_badge(
    surf: Union[Surface, skia.Canvas, Any],
    x: int,
    y: int,
    r: int,
    color: tuple,
    alpha: int,
) -> None:
    """Draws a multi-layered indicator badge (soft halo, stroke ring, core dot) onto a surface or canvas."""
    if alpha <= 0 or r <= 0:
        return
    canvas = resolve_skia_canvas(surf)
    cr, cg, cb = int(color[0]), int(color[1]), int(color[2])
    alpha_f = alpha / 255.0

    canvas.drawCircle(
        float(x), float(y), float(r * 1.5),
        skia.Paint(Color=skia.ColorSetARGB(int(alpha_f * 0.22 * 255), cr, cg, cb), Style=skia.Paint.kFill_Style, AntiAlias=True),
    )
    canvas.drawCircle(
        float(x), float(y), float(r),
        skia.Paint(Color=skia.ColorSetARGB(int(alpha), cr, cg, cb), Style=skia.Paint.kStroke_Style, StrokeWidth=max(1.0, float(r) / 6.0), AntiAlias=True),
    )
    canvas.drawCircle(
        float(x), float(y), max(2.0, float(r) / 5.0),
        skia.Paint(Color=skia.ColorSetARGB(int(alpha), cr, cg, cb), Style=skia.Paint.kFill_Style, AntiAlias=True),
    )


def make_multi_gradient_shader(
    p1: Tuple[float, float],
    p2: Tuple[float, float],
    colors: Sequence[Tuple[int, ...]],
    alpha: float = 1.0,
    positions: Optional[Sequence[float]] = None,
) -> Optional[skia.Shader]:
    """Builds a smooth multi-stop Skia linear gradient shader across two or more RGB/RGBA stops."""
    if not colors or len(colors) < 2:
        return None
    n = len(colors)
    stops_pos = [float(p) for p in positions] if positions and len(positions) == n else [float(i) / float(n - 1) for i in range(n)]
    stops_col = [_parse_color(c, (float(c[3]) / 255.0 if len(c) > 3 else 1.0) * float(alpha)) for c in colors]
    return skia.GradientShader.MakeLinear(
        [skia.Point(float(p1[0]), float(p1[1])), skia.Point(float(p2[0]), float(p2[1]))],
        stops_col,
        stops_pos,
    )


def draw_faded_divider(
    target: Union[Surface, skia.Canvas, Any],
    x1: float,
    y: float,
    x2: float,
    color: Tuple[int, ...] = (255, 255, 255),
    alpha: float = 0.24,
    width: float = 1.25,
    glow_color: Optional[Tuple[int, ...]] = None,
) -> None:
    """Draws a crisp hairline divider that fades smoothly to transparent at both ends."""
    a = max(0.0, min(1.0, float(alpha)))
    if a <= 0.005 or abs(float(x2) - float(x1)) < 2.0:
        return
    canvas = resolve_skia_canvas(target)
    p1, p2 = (float(x1), float(y)), (float(x2), float(y))
    if glow_color is not None:
        g_paint = skia.Paint(
            Style=skia.Paint.kStroke_Style,
            StrokeWidth=max(2.0, float(width) * 2.8),
            AntiAlias=True,
            MaskFilter=skia.MaskFilter.MakeBlur(skia.kNormal_BlurStyle, max(1.5, float(width) * 1.4)),
        )
        g_paint.setShader(make_multi_gradient_shader(
            p1, p2,
            [(*glow_color[:3], 0), (*glow_color[:3], int(140 * a)), (*glow_color[:3], int(140 * a)), (*glow_color[:3], 0)],
            alpha=1.0,
            positions=[0.0, 0.22, 0.78, 1.0],
        ))
        canvas.drawLine(p1[0], p1[1], p2[0], p2[1], g_paint)

    paint = skia.Paint(Style=skia.Paint.kStroke_Style, StrokeWidth=max(0.75, float(width)), AntiAlias=True)
    paint.setShader(make_multi_gradient_shader(
        p1, p2,
        [(*color[:3], 0), (*color[:3], int(255 * a)), (*color[:3], int(255 * a)), (*color[:3], 0)],
        alpha=1.0,
        positions=[0.0, 0.20, 0.80, 1.0],
    ))
    canvas.drawLine(p1[0], p1[1], p2[0], p2[1], paint)


def draw_glass_panel(
    w: int,
    h: int,
    accent_color: tuple,
    alpha: int = 255,
    pad: int = 40,
    corner_radius: int = 16,
    scale: float = 1.0,
    top_rim: bool = False,
    *,
    specular_border: bool = True,
    inner_bevel: bool = True,
    inner_blooms: Optional[Any] = None,
    shadow_alpha: float = 0.38,
    noise_alpha: float = 0.035,
    gradient: Optional[Sequence[Tuple[int, ...]]] = None,
) -> Tuple[Surface, int]:
    """Renders a sleek, dark glassmorphism card with directional specular rim, inner blooms, and soft elevation shadow."""
    a_norm = alpha / 255.0
    eff_pad = max(4, int(round(pad * scale)))
    default_blooms = (
        ((0.18, 0.14), accent_color[:3], 0.78, 0.14),
        ((0.86, 0.88), accent_color[:3], 0.65, 0.08),
    )
    panel = render_sdf_card(
        width=w,
        height=h,
        corner_radius=float(corner_radius * scale),
        bg_color=(12, 16, 25, int(0.90 * alpha)),
        border_color=(*accent_color[:3], int(0.78 * alpha)),
        border_width=max(1.0, 1.6 * scale),
        glow_pad=eff_pad,
        glow_color=accent_color[:3],
        glow_alpha=a_norm * 0.20,
        glow_width=14.0 * scale,
        sheen_factor=0.06,
        gradient=gradient if gradient is not None else ((24, 32, 48), (14, 19, 30), (9, 13, 21)),
        gradient_angle=125.0,
        top_rim=top_rim,
        specular_border=specular_border,
        inner_bevel=inner_bevel,
        inner_blooms=inner_blooms if inner_blooms is not None else default_blooms,
        shadow_alpha=shadow_alpha * a_norm,
        shadow_blur=22.0 * scale,
        shadow_offset=(0.0, 10.0 * scale),
        noise_alpha=noise_alpha,
    )
    return panel, eff_pad


def _draw_panel_header_chrome(
    canvas: skia.Canvas,
    pad: int,
    panel_width: int,
    header_h: int,
    accent_color: tuple,
    draw_divider: bool,
    scale: float,
    corner_radius: int,
) -> None:
    """Internal helper to draw panel header chrome."""
    hdr_rad = float(corner_radius) * scale
    border_inset = max(1.0, 1.5 * scale)
    inner_rad = max(0.0, hdr_rad - border_inset)
    header_rrect = skia.RRect()
    header_rrect.setRectRadii(
        skia.Rect.MakeXYWH(
            float(pad) + border_inset,
            float(pad) + border_inset,
            max(1.0, float(panel_width) - border_inset * 2.0),
            max(1.0, float(header_h) - border_inset),
        ),
        [skia.Point(inner_rad, inner_rad), skia.Point(inner_rad, inner_rad), skia.Point(0, 0), skia.Point(0, 0)],
    )
    canvas.drawRRect(
        header_rrect,
        skia.Paint(Color=skia.ColorSetARGB(10, 255, 255, 255), Style=skia.Paint.kFill_Style, AntiAlias=True),
    )
    if draw_divider:
        div_x1, div_x2 = float(pad) + border_inset, float(pad + panel_width) - border_inset
        div_y = float(pad + header_h)
        stroke_w = max(0.75, 1.0 * scale)
        cr, cg, cb = int(accent_color[0]), int(accent_color[1]), int(accent_color[2])
        canvas.drawLine(div_x1, div_y, div_x2, div_y, skia.Paint(
            Color=skia.ColorSetARGB(130, cr, cg, cb), Style=skia.Paint.kStroke_Style, StrokeWidth=stroke_w, AntiAlias=True,
        ))
        canvas.drawLine(div_x1, div_y + float(scale), div_x2, div_y + float(scale), skia.Paint(
            Color=skia.ColorSetARGB(90, 0, 0, 0), Style=skia.Paint.kStroke_Style, StrokeWidth=stroke_w, AntiAlias=True,
        ))


def draw_panel_header(
    panel: Union[Surface, skia.Canvas, Any],
    pad: int,
    panel_width: int,
    title_text: str,
    title_font: SkiaFont,
    accent_color: tuple,
    header_h: int = 58,
    controls_side: str = "left",
    draw_divider: bool = True,
    scale: float = 1.0,
    corner_radius: int = 16,
) -> None:
    """Renders a modern window titlebar with macOS-style controls, centered/left title, and divider."""
    canvas = resolve_skia_canvas(panel)
    _draw_panel_header_chrome(canvas, pad, panel_width, header_h, accent_color, draw_divider, scale, corner_radius)

    circ_y = float(pad + header_h * 0.5)
    btn_r = 7.5 * scale
    traffic_buttons = [
        ((255, 95, 87), (226, 62, 54)),
        ((254, 188, 46), (222, 155, 23)),
        ((40, 200, 64), (30, 165, 48)),
    ]
    gap = 22.0 * scale
    btn_stroke = max(0.6, 0.85 * scale)
    inner_inset = 0.45 * scale
    start_cx = (float(pad) + 26.0 * scale) if controls_side == "left" else (float(pad + panel_width) - 80.0 * scale)
    for i, (fill_col, stroke_col) in enumerate(traffic_buttons):
        cx = start_cx + i * gap
        canvas.drawCircle(cx, circ_y, btn_r, skia.Paint(Color=_parse_color(stroke_col), AntiAlias=True, Style=skia.Paint.kStroke_Style, StrokeWidth=btn_stroke))
        canvas.drawCircle(cx, circ_y, btn_r - inner_inset, skia.Paint(Color=_parse_color(fill_col), AntiAlias=True, Style=skia.Paint.kFill_Style))

    title_cx = float(pad + panel_width * 0.5) if controls_side == "left" else (float(pad) + 24.0 * scale)
    anchor = "center" if controls_side == "left" else "midleft"
    title_font.draw_to_canvas(canvas, title_text, (title_cx, circ_y + 1.0 * scale), color=(0, 0, 0, 140), anchor=anchor)
    title_font.draw_to_canvas(canvas, title_text, (title_cx, circ_y), color=(205, 220, 240), anchor=anchor)


PANEL_TAXONOMY: Dict[str, Dict[str, Any]] = {
    "glass_card": {
        "gradient": ((26, 30, 42), (17, 20, 30), (12, 14, 22)),
        "bg_alpha": 230,
        "border_rgb": (196, 208, 232),
        "border_alpha": 148,
        "border_width": 1.25,
        "corner_radius": 24.0,
        "glow_alpha": 0.0,
        "glow_width": 0.0,
        "shadow_alpha": 0.52,
        "shadow_blur": 28.0,
        "shadow_offset_y": 14.0,
        "bloom_alpha": 0.10,
        "noise_alpha": 0.028,
        "sheen_factor": 0.04,
        "eyebrow_size": 20.0,
        "title_size": 30.0,
        "pad_x": 38.0,
    },
    "window_panel": {
        "gradient": ((28, 32, 46), (18, 21, 32), (12, 15, 23)),
        "bg_alpha": 234,
        "border_rgb": (205, 216, 238),
        "border_alpha": 156,
        "border_width": 1.35,
        "corner_radius": 20.0,
        "glow_alpha": 0.04,
        "glow_width": 10.0,
        "shadow_alpha": 0.56,
        "shadow_blur": 30.0,
        "shadow_offset_y": 15.0,
        "bloom_alpha": 0.11,
        "noise_alpha": 0.028,
        "sheen_factor": 0.05,
        "eyebrow_size": 19.0,
        "title_size": 28.0,
        "pad_x": 36.0,
    },
    "inset_row": {
        "gradient": ((30, 35, 48), (19, 22, 33)),
        "bg_alpha": 225,
        "border_rgb": (200, 212, 234),
        "border_alpha": 115,
        "border_width": 1.1,
        "corner_radius": 14.0,
        "glow_alpha": 0.0,
        "glow_width": 0.0,
        "shadow_alpha": 0.24,
        "shadow_blur": 14.0,
        "shadow_offset_y": 6.0,
        "bloom_alpha": 0.08,
        "noise_alpha": 0.0,
        "sheen_factor": 0.03,
        "eyebrow_size": 18.0,
        "title_size": 26.0,
        "pad_x": 24.0,
    },
    "callout_badge": {
        "gradient": ((24, 29, 44), (14, 17, 28)),
        "bg_alpha": 218,
        "border_rgb": (210, 222, 244),
        "border_alpha": 135,
        "border_width": 1.2,
        "corner_radius": 14.0,
        "glow_alpha": 0.05,
        "glow_width": 8.0,
        "shadow_alpha": 0.42,
        "shadow_blur": 20.0,
        "shadow_offset_y": 10.0,
        "bloom_alpha": 0.10,
        "noise_alpha": 0.02,
        "sheen_factor": 0.04,
        "eyebrow_size": 17.0,
        "title_size": 24.0,
        "pad_x": 24.0,
    },
}


@dataclass
class PanelLayout:
    """Computed geometric bounds inside a panel guaranteeing symmetric padding and exact single/multi-item centering."""

    panel_rect: Tuple[float, float, float, float]
    body_rect: Tuple[float, float, float, float]
    scale: float = 1.0

    @property
    def body_center_px(self) -> Tuple[float, float]:
        """Pixel-space ``(cx, cy)`` center of usable panel body."""
        bx, by, bw, bh = self.body_rect
        return (bx + bw * 0.5, by + bh * 0.5)

    @property
    def body_center_logical(self) -> Tuple[float, float]:
        """Canonical 1080p logical ``(cx, cy)`` center of usable panel body."""
        sc = max(0.01, float(self.scale))
        cx, cy = self.body_center_px
        return (cx / sc, cy / sc)

    @property
    def body_rect_logical(self) -> Tuple[float, float, float, float]:
        """Canonical 1080p logical ``(x, y, w, h)`` bounds of usable panel body."""
        sc = max(0.01, float(self.scale))
        bx, by, bw, bh = self.body_rect
        return (bx / sc, by / sc, bw / sc, bh / sc)

    def place_formula(
        self,
        formula: Any,
        *,
        align: str = "center",
        valign: str = "center",
        cy_logical: Optional[float] = None,
        pad_x_logical: float = 0.0,
        optical: bool = True,
    ) -> None:
        """Aligns ``formula`` inside ``body_rect_logical`` (centered optically when single-item)."""
        lx, ly, lw, lh = self.body_rect_logical
        fw, fh = formula.get_size() if hasattr(formula, "get_size") else (float(formula.get_width()), float(formula.get_height()))
        if align == "left":
            fx = lx + pad_x_logical
        elif align == "right":
            fx = lx + lw - pad_x_logical - fw
        else:
            fx = (lx + lw * 0.5) - fw * 0.5

        target_cy = cy_logical
        if target_cy is None:
            if valign == "top":
                target_cy = ly + fh * 0.5
            elif valign == "bottom":
                target_cy = ly + lh - fh * 0.5
            else:
                target_cy = ly + lh * 0.5

        off_y = formula.get_optical_center_y() if (optical and hasattr(formula, "get_optical_center_y")) else (fh * 0.5)
        formula.x = float(fx)
        formula.y = float(target_cy) - off_y

    def stack_centers_logical(
        self,
        item_heights_logical: Sequence[float],
        gap: float = 28.0,
        min_margin_y: float = 12.0,
    ) -> List[float]:
        """
        Distributes 1..N item heights symmetrically centered vertically inside ``body_rect_logical``.
        When ``len == 1``, always returns exact vertical center ``[body_cy_logical]``.
        """
        n = len(item_heights_logical)
        if n == 0:
            return []
        _, ly, _, lh = self.body_rect_logical
        if n == 1:
            return [ly + lh * 0.5]
        heights = [float(h) for h in item_heights_logical]
        total_item_h = sum(heights)
        avail_h = max(total_item_h, lh - float(min_margin_y) * 2.0)
        eff_gap = min(float(gap), max(4.0, (avail_h - total_item_h) / float(n - 1)))
        stack_h = total_item_h + eff_gap * float(n - 1)
        cur_top = ly + (lh - stack_h) * 0.5
        centers: List[float] = []
        for h in heights:
            centers.append(cur_top + h * 0.5)
            cur_top += h + eff_gap
        return centers


def draw_studio_panel(
    target: Union[Surface, skia.Canvas, Any],
    center: Tuple[float, float],
    size: Tuple[float, float],
    *,
    variant: str = "glass_card",
    accent: Tuple[int, int, int] = (90, 200, 250),
    secondary_accent: Optional[Tuple[int, int, int]] = None,
    title: Optional[str] = None,
    eyebrow: Optional[str] = None,
    header_align: str = "left",
    show_divider: bool = True,
    alpha: float = 1.0,
    scale: float = 1.0,
    corner_radius: Optional[float] = None,
    glow_alpha: Optional[float] = None,
    pad_y: Optional[float] = None,
    return_layout: bool = False,
) -> Union[float, PanelLayout]:
    """
    Draws a taxonomy-driven modern obsidian-slate studio panel centered at ``center`` (pixel coords)
    with neutral specular glass borders, subtle internal accent blooms, and crisp header hierarchy.
    Returns body top Y coordinate (px), or a ``PanelLayout`` object when ``return_layout=True``.
    """
    a = max(0.0, min(1.0, float(alpha)))
    sc = max(0.01, float(scale))
    spec = PANEL_TAXONOMY.get(variant, PANEL_TAXONOMY["glass_card"])
    cx_px, cy_px = float(center[0]), float(center[1])
    w_px, h_px = float(size[0]), float(size[1])
    x_px, y_px = cx_px - w_px * 0.5, cy_px - h_px * 0.5
    pad_in = float(spec["pad_x"]) * sc
    bot_pad = float(pad_y if pad_y is not None else (18.0 if variant in ("inset_row", "callout_badge") else 28.0)) * sc
    has_header = bool(eyebrow or title or variant == "window_panel")

    def _finish(body_top_px: float) -> Union[float, PanelLayout]:
        if not return_layout:
            return body_top_px
        top_bound = body_top_px if has_header else (y_px + bot_pad)
        bh = max(1.0, (y_px + h_px - bot_pad) - top_bound)
        return PanelLayout(
            panel_rect=(x_px, y_px, w_px, h_px),
            body_rect=(x_px + pad_in, top_bound, max(1.0, w_px - pad_in * 2.0), bh),
            scale=sc,
        )

    if a <= 0.01:
        return _finish(y_px + bot_pad)

    canvas = resolve_skia_canvas(target)
    pad_px = max(12, int(round(36.0 * sc)))
    rad_px = float(corner_radius if corner_radius is not None else spec["corner_radius"]) * sc
    b_alpha = float(spec["bloom_alpha"])
    blooms = [((0.15, 0.14), accent[:3], 0.78, b_alpha)]
    if secondary_accent is not None:
        blooms.append(((0.86, 0.86), secondary_accent[:3], 0.68, b_alpha * 0.72))

    eff_glow_a = float(glow_alpha if glow_alpha is not None else spec["glow_alpha"])
    card_surf = render_sdf_card(
        width=int(round(w_px)),
        height=int(round(h_px)),
        corner_radius=rad_px,
        bg_color=(*spec["gradient"][-1][:3], int(spec["bg_alpha"])),
        border_color=(*spec["border_rgb"][:3], int(spec["border_alpha"])),
        border_width=max(0.95, float(spec["border_width"]) * sc),
        glow_pad=pad_px,
        glow_color=accent[:3],
        glow_alpha=eff_glow_a,
        glow_width=float(spec["glow_width"]) * sc,
        gradient=spec["gradient"],
        gradient_angle=132.0,
        sheen_factor=float(spec["sheen_factor"]),
        top_rim=True,
        specular_border=True,
        border_gradient_angle=135.0,
        inner_bevel=True,
        inner_blooms=tuple(blooms),
        shadow_alpha=float(spec["shadow_alpha"]),
        shadow_blur=float(spec["shadow_blur"]) * sc,
        shadow_offset=(0.0, float(spec["shadow_offset_y"]) * sc),
        noise_alpha=float(spec["noise_alpha"]),
        copy=False,
        cache=True,
    )
    blit_paint = skia.Paint(Alphaf=a) if a < 0.998 else None
    cached_img = getattr(card_surf, "_studio_snapshot_img", None)
    if cached_img is None:
        cached_img = card_surf.surface.makeImageSnapshot()
        card_surf._studio_snapshot_img = cached_img
    canvas.drawImage(cached_img, float(x_px - pad_px), float(y_px - pad_px), skia.SamplingOptions(), blit_paint)

    cur_y = y_px + 28.0 * sc

    if variant == "window_panel":
        dot_y = y_px + 26.0 * sc
        dot_x0 = x_px + pad_in
        dot_r = max(3.0, 4.8 * sc)
        dot_cols = ((175, 165, 152), (112, 120, 138), (82, 90, 108))
        for i, dc in enumerate(dot_cols):
            canvas.drawCircle(dot_x0 + i * 16.0 * sc, dot_y, dot_r, skia.Paint(Color=_parse_color(dc, 0.75 * a), AntiAlias=True))
        if eyebrow or title:
            cur_y = y_px + 54.0 * sc
        else:
            cur_y = y_px + 48.0 * sc
            if show_divider:
                draw_faded_divider(canvas, x_px + 20.0 * sc, cur_y, x_px + w_px - 20.0 * sc, color=(215, 224, 240), alpha=0.14 * a, width=max(0.8, 1.0 * sc))
                cur_y += 16.0 * sc

    if eyebrow or title:
        tx = cx_px if header_align == "center" else (x_px + pad_in)
        anchor = "midtop" if header_align == "center" else "topleft"
        if eyebrow:
            f_eye = _get_engine_font("Inter_24pt-Bold.ttf", max(10, int(round(float(spec["eyebrow_size"]) * sc))))
            f_eye.draw_to_canvas(canvas, eyebrow.upper(), (tx, cur_y), color=accent[:3], anchor=anchor, alpha=0.88 * a)
            cur_y += float(spec["eyebrow_size"]) * 1.38 * sc
        if title:
            f_tit = _get_engine_font("Inter_24pt-Bold.ttf", max(12, int(round(float(spec["title_size"]) * sc))))
            f_tit.draw_to_canvas(canvas, title, (tx, cur_y), color=(244, 247, 255), anchor=anchor, alpha=0.96 * a)
            cur_y += float(spec["title_size"]) * 1.42 * sc
        if show_divider:
            cur_y += 6.0 * sc
            draw_faded_divider(canvas, x_px + pad_in * 0.7, cur_y, x_px + w_px - pad_in * 0.7, color=(215, 226, 244), alpha=0.18 * a, width=max(0.9, 1.1 * sc))
            cur_y += 14.0 * sc

    return _finish(cur_y)


__all__ = [
    "PANEL_TAXONOMY",
    "PanelLayout",
    "clear_card_cache",
    "draw_badge",
    "draw_faded_divider",
    "draw_glass_panel",
    "draw_panel_header",
    "draw_sdf_card_to_canvas",
    "draw_studio_panel",
    "make_multi_gradient_shader",
    "render_sdf_card",
    "resolve_skia_canvas",
    "resolve_ui_pos",
]
