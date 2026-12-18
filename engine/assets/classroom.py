"""
Engine Assets - Classroom & Environment Module
Provides academic lecture environment props such as custom blackboards
and 3D perspective stages with neon gridlines.
"""

from typing import Any, Dict, Optional
import skia

from engine.assets._opts import (
    draw_cached_picture,
    expose_opts_signature,
    extract_opts,
    get_or_record_picture,
    split_asset_opts,
)
from engine.assets._draw import draw_poly_to_canvas, make_skia_path
from engine.assets.base import (
    AssetBase,
    AssetBounds,
    _is_canvas_logical_scaled,
    _resolve_surface_and_canon_dims,
    compute_viewport_fit,
    resolve_asset_space,
)
from engine.core.rect import Rect
from engine.core.surface import Surface as Surface


_BLACKBOARD_DEFAULTS: Dict[str, Any] = {
    "frame_color": (55, 65, 75),
    "board_color": (25, 55, 45),
    "tray_top_color": (180, 175, 168),
    "tray_bottom_color": (55, 38, 22),
    "border_radius": 8.0,
    "pad": None,
    "tray_h": None,
}

_STAGE_DEFAULTS: Dict[str, Any] = {
    "stage_y_offset": 150.0,
    "depth_y": 220.0,
    "top_w": 500.0,
    "bot_w": 1200.0,
    "bottom_pad": 50.0,
    "side_wall_height": None,
    "floor_color": (26, 36, 56),
    "back_wall_color": (18, 24, 36),
    "side_wall_color": (12, 16, 26),
    "front_drop_color": (8, 12, 18),
    "border_color": (0, 150, 220, 120),
    "grid_color": (0, 200, 255, 80),
}


def _compute_blackboard_geom(
    w: float, h: float, sx: float, sy: float, eff_sc: float, res_sc: float,
    scale: float, camera: Any, cfg: Dict[str, Any],
) -> Dict[str, float]:
    """Computes scaled pixel dimensions and inner writing bounds for a blackboard."""
    pad, tray_h, border_radius = cfg["pad"], cfg["tray_h"], cfg["border_radius"]
    if camera is False:
        detail_sc = res_sc * float(scale)
        pad_eff = max(2.0, float(pad * detail_sc)) if pad is not None else max(4.0, float(12.0 * detail_sc))
        tray_h_eff = max(2.0, float(tray_h * detail_sc)) if tray_h is not None else max(4.0, float(14.0 * detail_sc))
        r = max(2.0, float(border_radius * detail_sc))
        total_w, total_h = float(w), float(h)
        w_px = max(10.0, total_w - pad_eff * 2.0)
        h_px = max(10.0, total_h - pad_eff - max(pad_eff, tray_h_eff))
        return {
            "total_w": total_w, "total_h": total_h, "w_px": w_px, "h_px": h_px,
            "pad_eff": pad_eff, "tray_h_eff": tray_h_eff, "r": r,
            "blit_x": sx, "blit_y": sy, "accent_sc": detail_sc,
        }

    w_px, h_px = float(w * eff_sc), float(h * eff_sc)
    pad_eff = float(pad * eff_sc) if pad is not None else max(4.0, float(12.0 * eff_sc))
    tray_h_eff = float(tray_h * eff_sc) if tray_h is not None else max(4.0, float(14.0 * eff_sc))
    r = max(2.0, float(border_radius * eff_sc))
    return {
        "total_w": w_px + pad_eff * 2.0,
        "total_h": h_px + pad_eff + max(pad_eff, tray_h_eff),
        "w_px": w_px, "h_px": h_px, "pad_eff": pad_eff, "tray_h_eff": tray_h_eff,
        "r": r, "blit_x": float(sx - pad_eff), "blit_y": float(sy - pad_eff), "accent_sc": eff_sc,
    }


def _record_blackboard_picture(canvas: skia.Canvas, geom: Dict[str, float], cfg: Dict[str, Any]) -> None:
    """Records the framed blackboard and chalk tray into a cached Skia picture canvas."""
    total_w, total_h, w_px, h_px = geom["total_w"], geom["total_h"], geom["w_px"], geom["h_px"]
    pad_eff, tray_h_eff, r, accent_sc = geom["pad_eff"], geom["tray_h_eff"], geom["r"], geom["accent_sc"]
    frame_c, board_c = cfg["frame_color"], cfg["board_color"]
    tray_top_c, tray_bot_c = cfg["tray_top_color"], cfg["tray_bottom_color"]

    canvas.drawRRect(
        skia.RRect.MakeRectXY(skia.Rect.MakeXYWH(0, 0, float(total_w), float(total_h)), float(r), float(r)),
        skia.Paint(Color=skia.ColorSetARGB(255, int(frame_c[0]), int(frame_c[1]), int(frame_c[2])), Style=skia.Paint.kFill_Style, AntiAlias=True),
    )
    inner_r = max(1.0, float(r - 2.0))
    canvas.drawRRect(
        skia.RRect.MakeRectXY(skia.Rect.MakeXYWH(float(pad_eff), float(pad_eff), float(w_px), float(h_px)), inner_r, inner_r),
        skia.Paint(Color=skia.ColorSetARGB(255, int(board_c[0]), int(board_c[1]), int(board_c[2])), Style=skia.Paint.kFill_Style, AntiAlias=True),
    )

    tray_y = float(pad_eff + h_px)
    groove_h = min(tray_h_eff * 0.45, max(2.0, float(4.0 * accent_sc)))
    p_top = skia.Paint(
        Color=skia.ColorSetARGB(int(255 * 0.28), int(tray_top_c[0]), int(tray_top_c[1]), int(tray_top_c[2])),
        Style=skia.Paint.kFill_Style, AntiAlias=True,
    )
    canvas.drawRRect(
        skia.RRect.MakeRectXY(skia.Rect.MakeXYWH(float(pad_eff + inner_r * 0.35), tray_y - groove_h, max(2.0, float(w_px) - inner_r * 0.7), groove_h), 1.0, 1.0),
        p_top,
    )

    tray_rrect = skia.RRect()
    tray_rrect.setRectRadii(
        skia.Rect.MakeXYWH(0.0, tray_y, float(total_w), float(max(2.0, total_h - tray_y))),
        [(0.0, 0.0), (0.0, 0.0), (float(r), float(r)), (float(r), float(r))],
    )
    canvas.drawRRect(
        tray_rrect,
        skia.Paint(Color=skia.ColorSetARGB(255, int(tray_bot_c[0]), int(tray_bot_c[1]), int(tray_bot_c[2])), Style=skia.Paint.kFill_Style, AntiAlias=True),
    )
    canvas.drawRect(skia.Rect.MakeXYWH(float(pad_eff), tray_y, float(w_px), max(1.0, float(1.5 * accent_sc))), p_top)


def draw_blackboard(
    x: float, y: float, w: float, h: float, alpha: int = 255,
    surface: Optional[Surface] = None, camera: Optional[Any] = None,
    scale: float = 1.0, scene: Optional[Any] = None, rotation: float = 0.0, **opts,
) -> Rect:
    """Renders a customizable academic blackboard asset and returns its inner writing area Rect."""
    cfg = extract_opts(opts, _BLACKBOARD_DEFAULTS, "draw_blackboard")
    surface, sx, sy, eff_sc, res_sc, _ = resolve_asset_space(x, y, scale=scale, surface=surface, camera=camera, scene=scene)
    if w <= 0.0 or h <= 0.0 or eff_sc <= 0.0:
        return Rect(float(sx), float(sy), 0.0, 0.0)
    g = _compute_blackboard_geom(w, h, sx, sy, eff_sc, res_sc, scale, camera, cfg)
    inner_rect = Rect(float(g["blit_x"] + g["pad_eff"]), float(g["blit_y"] + g["pad_eff"]), float(max(0.0, g["w_px"])), float(max(0.0, g["h_px"])))
    if surface is None or alpha <= 0:
        return inner_rect
    cache_key = (
        f"blackboard_{g['total_w']:.1f}_{g['total_h']:.1f}_{cfg['frame_color']}_{cfg['board_color']}_"
        f"{cfg['tray_top_color']}_{cfg['tray_bottom_color']}_{g['pad_eff']:.1f}_{g['tray_h_eff']:.1f}_"
        f"{g['r']:.1f}_{g['accent_sc']:.3f}"
    )
    pic = get_or_record_picture(cache_key, g["total_w"], g["total_h"], lambda c: _record_blackboard_picture(c, g, cfg))
    draw_cached_picture(surface, pic, g["blit_x"], g["blit_y"], alpha=alpha, rotation=rotation, pivot=(float(sx), float(sy)))
    return inner_rect


expose_opts_signature(draw_blackboard, _BLACKBOARD_DEFAULTS)


def _record_stage_picture(canvas: skia.Canvas, w: int, h: int, sc: float, cfg: Dict[str, Any]) -> None:
    """Records the 3D neon perspective stage walls, floor, border, and depth grid."""
    cx, cy = float(w) * 0.5, float(h) * 0.5
    stage_y = cy + int(cfg["stage_y_offset"] * sc)
    d_y, t_w, b_w = int(cfg["depth_y"] * sc), int(cfg["top_w"] * sc), int(cfg["bot_w"] * sc)
    bottom_edge_y = h + int(cfg["bottom_pad"] * sc)
    wall_h = stage_y
    side_w_h = int(cfg["side_wall_height"] * sc) if cfg["side_wall_height"] is not None else wall_h

    p_bl, p_br = (cx - t_w, stage_y), (cx + t_w, stage_y)
    p_fl, p_fr = (cx - b_w, stage_y + d_y), (cx + b_w, stage_y + d_y)
    p_bl_u, p_br_u = (cx - t_w, stage_y - wall_h), (cx + t_w, stage_y - wall_h)
    p_fl_u, p_fr_u = (cx - b_w, stage_y + d_y - side_w_h), (cx + b_w, stage_y + d_y - side_w_h)
    p_fl_d, p_fr_d = (cx - b_w, bottom_edge_y), (cx + b_w, bottom_edge_y)

    draw_poly_to_canvas(canvas, [p_bl, p_br, p_br_u, p_bl_u], fill_color=cfg["back_wall_color"])
    draw_poly_to_canvas(canvas, [p_fl, p_bl, p_bl_u, p_fl_u], fill_color=cfg["side_wall_color"])
    draw_poly_to_canvas(canvas, [p_br, p_fr, p_fr_u, p_br_u], fill_color=cfg["side_wall_color"])
    draw_poly_to_canvas(canvas, [p_bl, p_br, p_fr, p_fl], fill_color=cfg["floor_color"])
    draw_poly_to_canvas(canvas, [p_fl, p_fr, p_fr_d, p_fl_d], fill_color=cfg["front_drop_color"])

    bc = cfg["border_color"]
    b_paint = skia.Paint(
        Color=skia.ColorSetARGB(int(((bc[3] if len(bc) > 3 else 255) / 255.0) * 255), bc[0], bc[1], bc[2]),
        Style=skia.Paint.kStroke_Style, StrokeWidth=float(max(1, int(2 * sc))),
        StrokeCap=skia.Paint.kRound_Cap, StrokeJoin=skia.Paint.kRound_Join, AntiAlias=True,
    )
    for p1, p2 in (
        (p_bl, p_bl_u), (p_br, p_br_u), (p_bl_u, p_br_u), (p_bl, p_br),
        (p_fl, p_fl_u), (p_fl_u, p_bl_u), (p_bl, p_fl),
        (p_fr, p_fr_u), (p_fr_u, p_br_u), (p_br, p_fr),
        (p_fl, p_fr), (p_fl, p_fl_d), (p_fr, p_fr_d), (p_fl_d, p_fr_d),
    ):
        canvas.drawLine(float(p1[0]), float(p1[1]), float(p2[0]), float(p2[1]), b_paint)

    floor_clip = make_skia_path([p_bl, p_br, p_fr, p_fl], closed=True)
    gc = cfg["grid_color"]
    g_paint = skia.Paint(
        Color=skia.ColorSetARGB(int(((gc[3] if len(gc) > 3 else 255) / 255.0) * 255), gc[0], gc[1], gc[2]),
        Style=skia.Paint.kStroke_Style, StrokeWidth=float(max(1, int(2 * sc))), AntiAlias=True,
    )
    canvas.save()
    canvas.clipPath(floor_clip, doAntiAlias=True)
    for i in range(-5, 6):
        frac = i / 5.0
        canvas.drawLine(float(cx + int(frac * t_w)), float(stage_y), float(cx + int(frac * b_w)), float(stage_y + d_y), g_paint)
    for i in range(1, 6):
        frac = (i / 6.0) ** 1.3
        curr_y, curr_w = stage_y + int(d_y * frac), int(t_w + (b_w - t_w) * frac)
        canvas.drawLine(float(cx - curr_w), float(curr_y), float(cx + curr_w), float(curr_y), g_paint)
    canvas.restore()


def draw_perspective_stage(
    w: Optional[int] = None, h: Optional[int] = None, camera: Optional[Any] = None,
    surface: Optional[Surface] = None, scene: Optional[Any] = None,
    scale: Optional[float] = None, alpha: int = 255, **opts,
) -> None:
    """Renders a 3D perspective stage with a neon perspective floor grid."""
    cfg = extract_opts(opts, _STAGE_DEFAULTS, "draw_perspective_stage")
    surface, _, _, sc, _, _ = resolve_asset_space(
        0.0, 0.0, scale=(scale if scale is not None else 1.0), surface=surface, camera=camera, scene=scene
    )
    if surface is None or alpha <= 0 or sc <= 0.0:
        return
    if w is None or h is None:
        sw, sh, canon_w, canon_h = _resolve_surface_and_canon_dims(surface, scene)
        res_sc, _, _, _, _ = compute_viewport_fit(float(sw), float(sh), canon_w, canon_h)
        if _is_canvas_logical_scaled(surface, res_sc) and res_sc > 0.0:
            def_w, def_h = int(round(sw / res_sc)), int(round(sh / res_sc))
        else:
            def_w, def_h = int(sw), int(sh)
        w = int(w) if w is not None else def_w
        h = int(h) if h is not None else def_h
    else:
        w, h = int(w), int(h)
    if w <= 0 or h <= 0:
        return
    cache_key = (
        f"stage_{w}_{h}_{sc:.4f}_{cfg['stage_y_offset']}_{cfg['depth_y']}_{cfg['top_w']}_{cfg['bot_w']}_"
        f"{cfg['bottom_pad']}_{cfg['side_wall_height']}_{cfg['floor_color']}_{cfg['back_wall_color']}_"
        f"{cfg['side_wall_color']}_{cfg['front_drop_color']}_{cfg['border_color']}_{cfg['grid_color']}"
    )
    pic = get_or_record_picture(cache_key, float(w), float(h), lambda c: _record_stage_picture(c, int(w), int(h), sc, cfg))
    draw_cached_picture(surface, pic, 0.0, 0.0, alpha=alpha)


expose_opts_signature(draw_perspective_stage, _STAGE_DEFAULTS)


class Blackboard(AssetBase):
    """First-class Node academic blackboard asset exposing inner_rect for overlay content."""

    def __init__(self, x: float = 0.0, y: float = 0.0, w: float = 740.0, h: float = 760.0, scale: float = 1.0, **kwargs):
        """Initialize instance state."""
        cfg, mobj_kw = split_asset_opts(kwargs, _BLACKBOARD_DEFAULTS)
        super().__init__(x=x, y=y, scale=scale, **mobj_kw)
        self.w, self.h = float(w), float(h)
        self.frame_color = cfg["frame_color"]
        self.board_color = cfg["board_color"]
        self.tray_top_color = cfg["tray_top_color"]
        self.tray_bottom_color = cfg["tray_bottom_color"]
        self.border_radius = float(cfg["border_radius"])
        self.pad = float(cfg["pad"]) if cfg["pad"] is not None else None
        self.tray_h = float(cfg["tray_h"]) if cfg["tray_h"] is not None else None
        self.inner_rect: Optional[Rect] = None

    def get_bounds(self) -> AssetBounds:
        """Returns physical bounds anchored at the blackboard's top-left corner."""
        return AssetBounds(size=(self.w, self.h), offset=(0.0, 0.0), anchor="top_left", description="Academic lecture blackboard with wooden frame and chalk tray")

    def draw(self, surface: Surface, camera=None) -> None:
        """Renders the blackboard onto `surface` and updates `self.inner_rect`."""
        if not self.visible or self.opacity <= 0:
            return
        self.inner_rect = draw_blackboard(
            x=self.x, y=self.y, w=self.w, h=self.h, alpha=self.opacity, surface=surface, camera=camera, scale=self.scale,
            rotation=self.rotation, frame_color=self.frame_color, board_color=self.board_color, tray_top_color=self.tray_top_color,
            tray_bottom_color=self.tray_bottom_color, border_radius=self.border_radius, pad=self.pad, tray_h=self.tray_h,
        )


class PerspectiveStage(AssetBase):
    """First-class Node 3D perspective stage with neon gridlines."""

    def __init__(self, w: Optional[int] = None, h: Optional[int] = None, scale: float = 1.0, **kwargs):
        """Initialize instance state."""
        cfg, mobj_kw = split_asset_opts(kwargs, _STAGE_DEFAULTS)
        super().__init__(x=0, y=0, scale=scale, **mobj_kw)
        self.w, self.h = w, h
        self.stage_y_offset = cfg["stage_y_offset"]
        self.depth_y = cfg["depth_y"]
        self.top_w, self.bot_w, self.bottom_pad = cfg["top_w"], cfg["bot_w"], cfg["bottom_pad"]
        self.side_wall_height = cfg["side_wall_height"]
        self.floor_color = cfg["floor_color"]
        self.back_wall_color = cfg["back_wall_color"]
        self.side_wall_color = cfg["side_wall_color"]
        self.front_drop_color = cfg["front_drop_color"]
        self.border_color = cfg["border_color"]
        self.grid_color = cfg["grid_color"]

    def get_bounds(self) -> AssetBounds:
        """Returns physical bounds covering the perspective stage canvas."""
        return AssetBounds(size=(float(self.w or 1920), float(self.h or 1080)), offset=(0.0, 0.0), anchor="center", description="3D Neon perspective stage with depth grid")

    def draw(self, surface: Optional[Surface], camera=None) -> None:
        """Renders the 3D perspective stage onto `surface`."""
        if surface is None or not self.visible or self.opacity <= 0:
            return
        draw_perspective_stage(
            w=self.w, h=self.h, camera=camera, scale=self.scale, alpha=int(self.opacity), surface=surface,
            stage_y_offset=self.stage_y_offset, depth_y=self.depth_y, top_w=self.top_w, bot_w=self.bot_w,
            bottom_pad=self.bottom_pad, side_wall_height=self.side_wall_height, floor_color=self.floor_color,
            back_wall_color=self.back_wall_color, side_wall_color=self.side_wall_color,
            front_drop_color=self.front_drop_color, border_color=self.border_color, grid_color=self.grid_color,
        )


expose_opts_signature(Blackboard.__init__, _BLACKBOARD_DEFAULTS)
expose_opts_signature(PerspectiveStage.__init__, _STAGE_DEFAULTS)

__all__ = ["Blackboard", "PerspectiveStage", "draw_blackboard", "draw_perspective_stage"]
