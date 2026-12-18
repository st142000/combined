"""
Engine Assets - Aerospace Rocket Renderer & Rocket Component.
"""

import math
from typing import Any, Optional, Tuple
import skia

from engine.assets._opts import expose_opts_signature, extract_opts, split_asset_opts
from engine.assets._draw import draw_poly_to_canvas, make_skia_path
from engine.assets.base import AssetBase, AssetBounds, fillet_polyline, resolve_asset_space
from engine.core.surface import Surface as Surface


def _draw_rocket_plume(canvas: skia.Canvas, cx: float, nz_exit_y: float, exit_inner_w: float, frame: int, sc: float) -> None:
    """Draws the animated supersonic rocket exhaust plume with shock diamonds."""
    flicker = math.sin(frame * 0.8) * 0.4 + math.sin(frame * 2.1) * 0.3 + math.sin(frame * 3.7) * 0.3
    flame_len = float(76.0 * sc + flicker * 16.0 * sc)
    flame_root_w = float(exit_inner_w * 0.88)
    w_max, y_max = float(flame_root_w * 1.15), nz_exit_y + float(flame_len * 0.20)
    w_mid, y_mid = float(flame_root_w * 0.72), nz_exit_y + float(flame_len * 0.52)
    y_tip, y_root = nz_exit_y + flame_len, nz_exit_y - max(1.0, float(2.0 * sc))
    root_half = float(exit_inner_w * 0.82) * 0.5

    draw_poly_to_canvas(canvas, [
        (cx - root_half, y_root), (cx - w_max * 0.58, y_max), (cx - w_mid * 0.58, y_mid),
        (cx, y_tip + float(5.0 * sc)), (cx + w_mid * 0.58, y_mid), (cx + w_max * 0.58, y_max), (cx + root_half, y_root),
    ], fill_color=(255, 80, 10), fill_alpha=0.28)
    draw_poly_to_canvas(canvas, [
        (cx - root_half, y_root), (cx - w_max * 0.5, y_max), (cx - w_mid * 0.5, y_mid),
        (cx, y_tip), (cx + w_mid * 0.5, y_mid), (cx + w_max * 0.5, y_max), (cx + root_half, y_root),
    ], fill_color=(255, 125, 15))

    core_len, c_w_root, c_w_max = float(flame_len * 0.65), float(flame_root_w * 0.58), float(w_max * 0.58)
    c_y_max = nz_exit_y + float(core_len * 0.25)
    draw_poly_to_canvas(canvas, [
        (cx - c_w_root * 0.5, y_root), (cx - c_w_max * 0.5, c_y_max), (cx, nz_exit_y + core_len),
        (cx + c_w_max * 0.5, c_y_max), (cx + c_w_root * 0.5, y_root),
    ], fill_color=(255, 215, 60))

    plasma_len, p_w = float(flame_len * 0.35), float(flame_root_w * 0.32)
    draw_poly_to_canvas(canvas, [
        (cx - p_w * 0.5, y_root), (cx - p_w * 0.4, nz_exit_y + plasma_len * 0.5),
        (cx, nz_exit_y + plasma_len), (cx + p_w * 0.4, nz_exit_y + plasma_len * 0.5), (cx + p_w * 0.5, y_root),
    ], fill_color=(255, 250, 210))

    for d_ratio, d_rad in ((0.20, 2.2), (0.40, 1.8), (0.60, 1.4), (0.78, 1.0)):
        sd_y = nz_exit_y + float(flame_len * d_ratio)
        rx, ry = max(1.0, float(d_rad * 1.5 * sc)), max(1.0, float(d_rad * 0.8 * sc))
        draw_poly_to_canvas(canvas, [(cx, sd_y - ry), (cx + rx, sd_y), (cx, sd_y + ry), (cx - rx, sd_y)], fill_color=(255, 255, 245), fill_alpha=0.95)


def _draw_rocket_nozzle(canvas: skia.Canvas, cx: float, nz_y: float, nz_exit_y: float, w1: float, w2: float, inner_half: float, sc: float) -> None:
    """Draws the shaded rocket engine bell nozzle and exit lip highlights."""
    nozzle_h = nz_exit_y - nz_y
    draw_poly_to_canvas(canvas, [(cx - w1 * 0.5, nz_y), (cx + w1 * 0.5, nz_y), (cx + w2 * 0.5, nz_exit_y), (cx - w2 * 0.5, nz_exit_y)], fill_color=(48, 52, 62))
    draw_poly_to_canvas(canvas, [(cx, nz_y), (cx + w1 * 0.5, nz_y), (cx + w2 * 0.5, nz_exit_y), (cx, nz_exit_y)], fill_color=(32, 36, 44))

    lines = (
        (cx - w1 * 0.48, nz_y + nozzle_h * 0.45, cx + w1 * 0.48, nz_y + nozzle_h * 0.45, (165, 135, 75), 1.4),
        (cx - inner_half, nz_exit_y, cx + inner_half, nz_exit_y, (25, 28, 35), 1.2),
        (cx - w2 * 0.5, nz_exit_y, cx - inner_half, nz_exit_y, (85, 92, 105), 1.5),
        (cx + inner_half, nz_exit_y, cx + w2 * 0.5, nz_exit_y, (55, 60, 70), 1.5),
    )
    for x1, y1, x2, y2, col, sw in lines:
        canvas.drawLine(float(x1), float(y1), float(x2), float(y2), skia.Paint(
            Color=skia.ColorSetARGB(255, *col), StrokeWidth=float(max(1.0, float(sw * sc))), Style=skia.Paint.kStroke_Style, AntiAlias=True,
        ))


def _draw_rocket_fins(canvas: skia.Canvas, cx: float, w: int, collar_top_y: float, fin_color: Tuple[int, int, int], sc: float) -> float:
    """Draws symmetrical aerodynamic side fins, mounting brackets, and rivets."""
    fin_w, fin_h = float(18.0 * sc), float(52.0 * sc)
    fin_root_y2, fin_root_y1 = collar_top_y, collar_top_y - fin_h
    left_edge, right_edge = cx - w * 0.5, cx + w * 0.5
    left_root_x = left_edge + max(2.0, float(3.0 * sc))

    fl_pts = fillet_polyline([
        (left_root_x, fin_root_y1), (left_edge, fin_root_y1),
        (left_edge - int(fin_w * 0.36), fin_root_y1 + int(fin_h * 0.25)),
        (left_edge - int(fin_w * 1.05), fin_root_y1 + int(fin_h * 0.70)),
        (left_edge - int(fin_w * 0.72), collar_top_y),
        (left_edge - int(fin_w * 0.26), collar_top_y - int(fin_h * 0.05)),
        (left_edge, fin_root_y2), (left_root_x, fin_root_y2),
    ], {2: 14.0 * sc, 3: 12.0 * sc, 4: 6.0 * sc, 5: 9.0 * sc})

    fin_p1 = skia.Point(float(min(pt[0] for pt in fl_pts)), float(min(pt[1] for pt in fl_pts)))
    fin_p2 = skia.Point(float(max(pt[0] for pt in fl_pts)), fin_p1.fY)
    fl_path = make_skia_path(fl_pts, closed=True)

    p_fin_l = skia.Paint(Style=skia.Paint.kFill_Style, AntiAlias=True)
    p_fin_l.setShader(skia.GradientShader.MakeLinear([fin_p1, fin_p2], [
        skia.ColorSetARGB(255, min(255, int(fin_color[0] * 1.14)), min(255, int(fin_color[1] * 1.14 + 20)), min(255, int(fin_color[2] * 1.14 + 25))),
        skia.ColorSetARGB(255, int(fin_color[0] * 0.88), int(fin_color[1] * 0.88), int(fin_color[2] * 0.88)),
    ]))
    canvas.drawPath(fl_path, p_fin_l)

    canvas.save()
    canvas.translate(float(cx * 2), 0.0)
    canvas.scale(-1.0, 1.0)
    p_fin_r = skia.Paint(Style=skia.Paint.kFill_Style, AntiAlias=True)
    p_fin_r.setShader(skia.GradientShader.MakeLinear([fin_p1, fin_p2], [
        skia.ColorSetARGB(255, int(fin_color[0] * 0.74), int(fin_color[1] * 0.74), int(fin_color[2] * 0.74)),
        skia.ColorSetARGB(255, int(fin_color[0] * 0.60), int(fin_color[1] * 0.60), int(fin_color[2] * 0.60)),
    ]))
    canvas.drawPath(fl_path, p_fin_r)
    canvas.restore()

    bracket_w = float(max(1, int(1.4 * sc)))
    strip_y1, strip_y2 = float(fin_root_y1 + max(1, int(0.5 * sc))), float(fin_root_y2 - max(1, int(0.5 * sc)))
    canvas.drawLine(float(left_edge), strip_y1, float(left_edge), strip_y2, skia.Paint(Color=skia.ColorSetARGB(255, max(0, fin_color[0] - 65), max(0, fin_color[1] - 15), max(0, fin_color[2] - 15)), StrokeWidth=bracket_w, Style=skia.Paint.kStroke_Style, AntiAlias=True))
    canvas.drawLine(float(right_edge - 1), strip_y1, float(right_edge - 1), strip_y2, skia.Paint(Color=skia.ColorSetARGB(255, max(0, fin_color[0] - 95), max(0, fin_color[1] - 25), max(0, fin_color[2] - 25)), StrokeWidth=bracket_w, Style=skia.Paint.kStroke_Style, AntiAlias=True))

    p_riv_l = skia.Paint(Color=skia.ColorSetARGB(255, min(255, fin_color[0] + 35), min(255, fin_color[1] + 160), min(255, fin_color[2] + 160)), Style=skia.Paint.kFill_Style, AntiAlias=True)
    p_riv_r = skia.Paint(Color=skia.ColorSetARGB(255, max(0, fin_color[0] - 35), min(255, fin_color[1] + 100), min(255, fin_color[2] + 100)), Style=skia.Paint.kFill_Style, AntiAlias=True)
    for by in range(int(strip_y1 + int(4 * sc)), int(strip_y2 - int(3 * sc)), max(4, int(8 * sc))):
        canvas.drawRect(skia.Rect.MakeXYWH(float(left_edge), float(by), 1.0, 1.0), p_riv_l)
        canvas.drawRect(skia.Rect.MakeXYWH(float(right_edge - 1), float(by), 1.0, 1.0), p_riv_r)
    return fin_root_y1


def _draw_rocket_fuselage_and_dorsal(
    canvas: skia.Canvas, cx: float, cy: float, w: int, h: int, collar_h: float,
    fin_root_y1: float, body_color: Tuple[int, int, int], fin_color: Tuple[int, int, int], sc: float,
) -> int:
    """Draws the shaded cylindrical fuselage, panel seams, rivets, collar, and center dorsal fin."""
    collar_y = float(h - collar_h)
    collar_top_y = (cy - h * 0.5) + collar_y
    base_r, base_g, base_b = body_color[:3]
    fuse_x, fuse_y, fuse_w = float(cx - w * 0.5), float(cy - h * 0.5), float(w)

    fuse_paint = skia.Paint(Style=skia.Paint.kFill_Style, AntiAlias=True)
    fuse_paint.setShader(skia.GradientShader.MakeLinear(
        [skia.Point(fuse_x, 0.0), skia.Point(fuse_x + fuse_w, 0.0)],
        [
            skia.ColorSetARGB(255, int(base_r * f), int(base_g * f), int(base_b * f))
            if f <= 1.0 else skia.ColorSetARGB(255, int(min(255, base_r * f)), int(min(255, base_g * f)), int(min(255, base_b * f)))
            for f in (0.90, 1.00, 1.07, 1.00, 0.94, 0.70)
        ],
        [0.0, 0.12, 0.21, 0.30, 0.65, 1.0],
    ))
    canvas.drawRect(skia.Rect.MakeXYWH(fuse_x, fuse_y, fuse_w, collar_y), fuse_paint)

    panel_y_list = [int(collar_y * 0.22), int(collar_y * 0.48), int(collar_y * 0.74)]
    seam_w = float(max(1, int(1.2 * sc)))
    p_seam_d = skia.Paint(Color=skia.ColorSetARGB(255, max(0, int(base_r * 0.72)), max(0, int(base_g * 0.72)), max(0, int(base_b * 0.72))), StrokeWidth=seam_w, Style=skia.Paint.kStroke_Style, AntiAlias=True)
    p_seam_h = skia.Paint(Color=skia.ColorSetARGB(255, min(255, int(base_r * 1.06)), min(255, int(base_g * 1.06)), 255), StrokeWidth=1.0, Style=skia.Paint.kStroke_Style, AntiAlias=True)
    p_riv = skia.Paint(Color=skia.ColorSetARGB(255, 190, 195, 205), Style=skia.Paint.kFill_Style, AntiAlias=True)

    for py_rel in panel_y_list:
        py = fuse_y + py_rel
        canvas.drawLine(fuse_x, py, fuse_x + fuse_w - 1, py, p_seam_d)
        if py_rel + 1 < collar_y:
            canvas.drawLine(fuse_x, py + seam_w, fuse_x + fuse_w - 1, py + seam_w, p_seam_h)
        for rx in range(int(3 * sc), w - int(3 * sc), max(4, int(6 * sc))):
            canvas.drawRect(skia.Rect.MakeXYWH(fuse_x + rx, max(fuse_y, py - 1), 1.0, 1.0), p_riv)

    corner_r = float(max(2, int(3.5 * sc)))
    collar_rrect = skia.RRect()
    collar_rrect.setRectRadii(skia.Rect.MakeXYWH(fuse_x, fuse_y + collar_y, fuse_w, collar_h), [(0.0, 0.0), (0.0, 0.0), (corner_r, corner_r), (corner_r, corner_r)])
    canvas.drawRRect(collar_rrect, skia.Paint(Color=skia.ColorSetARGB(255, int(base_r * 0.38), int(base_g * 0.38), int(base_b * 0.40)), Style=skia.Paint.kFill_Style, AntiAlias=True))
    canvas.drawLine(fuse_x, fuse_y + collar_y, fuse_x + fuse_w - 1, fuse_y + collar_y, skia.Paint(Color=skia.ColorSetARGB(255, int(base_r * 0.28), int(base_g * 0.28), int(base_b * 0.30)), StrokeWidth=seam_w, Style=skia.Paint.kStroke_Style, AntiAlias=True))

    cf_max_w, cf_top_y = max(2, int(3.2 * sc)), fin_root_y1 + int(4 * sc)
    cf_l_pts, cf_r_pts = [(cx, cf_top_y)], [(cx, cf_top_y)]
    for i in range(1, 20):
        t = i / 20.0
        cur_w = cf_max_w * math.sin(t * math.pi * 0.85)
        y_pos = cf_top_y + (collar_top_y - cf_top_y) * t
        cf_l_pts.append((cx - cur_w, y_pos))
        cf_r_pts.append((cx + cur_w, y_pos))
    cf_l_pts.append((cx, collar_top_y))
    cf_r_pts.append((cx, collar_top_y))
    cf_lit = (min(255, int(fin_color[0] * 1.05)), min(255, int(fin_color[1] * 1.05)), min(255, int(fin_color[2] * 1.05)))
    draw_poly_to_canvas(canvas, cf_l_pts, fill_color=cf_lit)
    draw_poly_to_canvas(canvas, cf_r_pts, fill_color=(int(fin_color[0] * 0.68), int(fin_color[1] * 0.68), int(fin_color[2] * 0.68)))
    canvas.drawLine(float(cx), float(cf_top_y), float(cx), float(collar_top_y), skia.Paint(Color=skia.ColorSetARGB(255, min(255, cf_lit[0] + 30), min(255, cf_lit[1] + 30), min(255, cf_lit[2] + 30)), StrokeWidth=1.0, Style=skia.Paint.kStroke_Style, AntiAlias=True))
    return panel_y_list[0]


def _draw_rocket_nose_and_porthole(canvas: skia.Canvas, cx: float, cy: float, w: int, h: int, top_seam_y: int, fin_color: Tuple[int, int, int], window_color: Tuple[int, int, int], sc: float) -> None:
    """Draws the von Karman ogive nose cone and riveted recessed porthole window."""
    nose_h, cone_base_y, cone_r = float(68.0 * sc), cy - h * 0.5, w * 0.5
    cone_tip_y = cone_base_y - nose_h
    vk_l, vk_r = [], []
    for i in range(37):
        x_dist = nose_h * (i / 36.0)
        ratio = max(0.0, min(1.0, x_dist / nose_h))
        theta = math.acos(max(-1.0, min(1.0, 1.0 - 2.0 * ratio)))
        rad_val = min(float(cone_r), (cone_r / math.sqrt(math.pi)) * math.sqrt(max(0.0, theta - 0.5 * math.sin(2.0 * theta))))
        vk_l.append((cx - rad_val, cone_tip_y + x_dist))
        vk_r.append((cx + rad_val, cone_tip_y + x_dist))

    p_vk = skia.Paint(Style=skia.Paint.kFill_Style, AntiAlias=True)
    p_vk.setShader(skia.GradientShader.MakeLinear(
        [skia.Point(float(cx - cone_r), 0.0), skia.Point(float(cx + cone_r), 0.0)],
        [
            skia.ColorSetARGB(255, int(min(255, fin_color[0] * f)), int(min(255, fin_color[1] * f)), int(min(255, fin_color[2] * f)))
            for f in (0.90, 1.00, 1.08, 1.00, 0.94, 0.70)
        ],
        [0.0, 0.12, 0.21, 0.30, 0.65, 1.0],
    ))
    canvas.drawPath(make_skia_path(vk_l + list(reversed(vk_r)), closed=True), p_vk)

    window_r = max(2.0, float(6.5 * sc))
    window_y = (cy - h * 0.5) + top_seam_y
    outer_r = window_r + max(2, int(3.3 * sc))
    for rad, col in ((outer_r, (90, 95, 105)), (window_r + 1.8 * sc, (165, 172, 185)), (window_r, window_color[:3])):
        canvas.drawCircle(float(cx), float(window_y), float(rad), skia.Paint(Color=skia.ColorSetARGB(255, *col), Style=skia.Paint.kFill_Style, AntiAlias=True))
    canvas.drawCircle(float(cx - window_r * 0.32), float(window_y - window_r * 0.32), float(max(1.0, window_r * 0.42)), skia.Paint(Color=skia.ColorSetARGB(int(0.85 * 255), 230, 248, 255), Style=skia.Paint.kFill_Style, AntiAlias=True))

    p_win_rivet = skia.Paint(Color=skia.ColorSetARGB(255, 65, 70, 80), Style=skia.Paint.kFill_Style, AntiAlias=True)
    for deg in range(0, 360, 45):
        rad = math.radians(deg)
        riv_r = window_r + 2.4 * sc
        canvas.drawCircle(float(cx + math.cos(rad) * riv_r), float(window_y + math.sin(rad) * riv_r), float(max(1.0, 0.8 * sc)), p_win_rivet)


_ROCKET_STYLE_DEFAULTS = {
    "body_color": (235, 238, 245),
    "fin_color": (220, 45, 50),
    "window_color": (35, 135, 225),
}


def draw_rocket(
    x: float, y: float, scale: float = 1.0, frame: int = 0, alpha: int = 255,
    surface: Optional[Surface] = None, camera: Optional[Any] = None, show_flame: bool = True,
    scene: Optional[Any] = None, rotation: float = 0.0, **opts,
) -> None:
    """Renders a high-fidelity animated aerospace rocket asset."""
    cfg = extract_opts(opts, _ROCKET_STYLE_DEFAULTS, "draw_rocket")
    surface, x, y, sc, _, _ = resolve_asset_space(x, y, scale=scale, surface=surface, camera=camera, scene=scene)
    if surface is None or alpha <= 0 or sc <= 0.0:
        return
    w = int(34 * sc) + (1 if int(34 * sc) % 2 else 0)
    h = int(140 * sc) + (1 if int(140 * sc) % 2 else 0)
    if w < 2 or h < 2:
        return
    surf_w, surf_h = max(float(100.0 * sc), float(w * 3.5)), float(340.0 * sc)
    cx, cy = surf_w * 0.5, float(145.0 * sc)

    canvas = surface.canvas
    canvas.save()
    if abs(float(rotation)) > 1e-4:
        canvas.translate(float(x), float(y))
        canvas.rotate(float(rotation))
        canvas.translate(float(-cx), float(-cy))
    else:
        canvas.translate(float(x - cx), float(y - cy))
    if alpha < 255:
        canvas.saveLayerAlpha(skia.Rect.MakeWH(float(surf_w), float(surf_h)), max(0, min(255, int(alpha))))

    collar_h = max(3.0, float(8.0 * sc))
    collar_top_y = (cy - h * 0.5) + float(h - collar_h)
    nozzle_w1, nozzle_w2 = float(w * 0.52), float(w * 0.88)
    nz_y, nz_exit_y = cy + h * 0.5, cy + h * 0.5 + float(18.0 * sc)
    exit_inner_w = nozzle_w2 - max(1.0, float(1.8 * sc)) * 2.0

    if show_flame:
        _draw_rocket_plume(canvas, cx, nz_exit_y, exit_inner_w, frame, sc)
    _draw_rocket_nozzle(canvas, cx, nz_y, nz_exit_y, nozzle_w1, nozzle_w2, exit_inner_w * 0.5, sc)
    fin_root_y1 = _draw_rocket_fins(canvas, cx, w, collar_top_y, cfg["fin_color"], sc)
    top_seam_y = _draw_rocket_fuselage_and_dorsal(canvas, cx, cy, w, h, collar_h, fin_root_y1, cfg["body_color"], cfg["fin_color"], sc)
    _draw_rocket_nose_and_porthole(canvas, cx, cy, w, h, top_seam_y, cfg["fin_color"], cfg["window_color"], sc)

    if alpha < 255:
        canvas.restore()
    canvas.restore()


_MROCKET_DEFAULTS = {
    **_ROCKET_STYLE_DEFAULTS,
    "frame": 0,
    "show_flame": True,
}

expose_opts_signature(draw_rocket, _ROCKET_STYLE_DEFAULTS)


class Rocket(AssetBase):
    """First-class Node aerospace rocket asset with supersonic flame pulsation."""

    def __init__(self, x: float = 0.0, y: float = 0.0, scale: float = 1.0, **kwargs):
        """Initialize instance state."""
        cfg, mobj_kw = split_asset_opts(kwargs, _MROCKET_DEFAULTS)
        super().__init__(x=x, y=y, scale=scale, **mobj_kw)
        self.frame = int(cfg["frame"])
        self.body_color = cfg["body_color"]
        self.fin_color = cfg["fin_color"]
        self.window_color = cfg["window_color"]
        self.show_flame = bool(cfg["show_flame"])

    def update(self, dt: float) -> None:
        """Advances the exhaust plume flicker animation frame."""
        super().update(dt)
        self.frame += 1

    def get_bounds(self) -> AssetBounds:
        """Returns physical bounding specifications accounting for the exhaust plume state."""
        if self.show_flame:
            return AssetBounds(size=(72.0, 318.0), offset=(0.0, 21.0), anchor="center", description="Aerospace rocket with supersonic exhaust plume")
        return AssetBounds(size=(72.0, 226.0), offset=(0.0, -25.0), anchor="center", description="Aerospace rocket fuselage, fins, and engine nozzle")

    def draw(self, surface: Surface, camera=None) -> None:
        """Renders the rocket asset onto `surface`."""
        if not self.visible or self.opacity <= 0:
            return
        draw_rocket(
            x=self.x, y=self.y, scale=self.scale, frame=self.frame, alpha=self.opacity,
            body_color=self.body_color, fin_color=self.fin_color, window_color=self.window_color,
            surface=surface, camera=camera, show_flame=self.show_flame, rotation=self.rotation,
        )


expose_opts_signature(Rocket.__init__, _MROCKET_DEFAULTS)

__all__ = ["Rocket", "draw_rocket"]
