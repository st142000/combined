"""
Engine Assets - Sports Car Rotating BBS Wheels, draw_car, & Car Component.
"""

import math
from typing import Any, Dict, Optional
import skia

from engine.assets._car_body import record_car_body_picture
from engine.assets._opts import expose_opts_signature, extract_opts, get_or_record_picture, split_asset_opts
from engine.assets.base import AssetBase, AssetBounds, resolve_asset_space
from engine.core.surface import Surface as Surface


def _record_bbs_wheel_picture(w_can: skia.Canvas, wheel_r: int, geom: Dict[str, float], rot_step: int, sc: float) -> None:
    """Records a 12-spoke Y-split BBS alloy wheel with tire tread and lug nuts into `w_can`."""
    w_hw = float(wheel_r + 6)
    tire_r, tread_r = float(wheel_r), float(wheel_r - max(1, int(1.6 * sc)))
    rim_outer_r, rim_inner_r, hub_r, split_r = geom["rim_outer_r"], geom["rim_inner_r"], geom["hub_r"], geom["split_r"]

    w_can.drawCircle(w_hw, w_hw, tire_r, skia.Paint(Color=skia.ColorSetARGB(255, 20, 22, 26), Style=skia.Paint.kFill_Style, AntiAlias=True))
    p_tread = skia.Paint(Color=skia.ColorSetARGB(255, 60, 64, 72), StrokeWidth=float(max(1.0, 1.5 * sc)), Style=skia.Paint.kStroke_Style, AntiAlias=True)
    w_can.drawArc(skia.Rect.MakeXYWH(w_hw - tread_r, w_hw - tread_r, tread_r * 2.0, tread_r * 2.0), -140.0, 120.0, False, p_tread)
    w_can.drawCircle(w_hw, w_hw, float(rim_inner_r), skia.Paint(Color=skia.ColorSetARGB(255, 15, 16, 20), Style=skia.Paint.kFill_Style, AntiAlias=True))

    spoke_col = (250, 252, 255)
    p_spoke = skia.Paint(
        Color=skia.ColorSetARGB(255, *spoke_col), StrokeWidth=float(max(1.2, 2.2 * sc / 2.875)),
        StrokeCap=skia.Paint.kRound_Cap, Style=skia.Paint.kStroke_Style, AntiAlias=True,
    )
    fork_ang = math.radians(13.8)
    for i in range(12):
        rad = math.radians(rot_step + i * 30.0)
        x_root, y_root = w_hw + math.cos(rad) * (hub_r * 0.85), w_hw + math.sin(rad) * (hub_r * 0.85)
        x_sp, y_sp = w_hw + math.cos(rad) * split_r, w_hw + math.sin(rad) * split_r
        w_can.drawLine(float(x_root), float(y_root), float(x_sp), float(y_sp), p_spoke)
        for tip_rad in (rad - fork_ang, rad + fork_ang):
            w_can.drawLine(float(x_sp), float(y_sp), float(w_hw + math.cos(tip_rad) * (rim_inner_r + 0.5)), float(w_hw + math.sin(tip_rad) * (rim_inner_r + 0.5)), p_spoke)

    p_lip = skia.Paint(Color=skia.ColorSetARGB(255, 245, 248, 255), StrokeWidth=float(max(1.0, rim_outer_r - rim_inner_r)), Style=skia.Paint.kStroke_Style, AntiAlias=True)
    w_can.drawCircle(w_hw, w_hw, float((rim_inner_r + rim_outer_r) * 0.5), p_lip)
    w_can.drawCircle(w_hw, w_hw, float(hub_r * 1.1), skia.Paint(Color=skia.ColorSetARGB(255, *spoke_col), Style=skia.Paint.kFill_Style, AntiAlias=True))

    center_cap_r = float(hub_r * 0.55)
    w_can.drawCircle(w_hw, w_hw, center_cap_r, skia.Paint(Color=skia.ColorSetARGB(255, 75, 80, 88), Style=skia.Paint.kFill_Style, AntiAlias=True))
    w_can.drawCircle(w_hw, w_hw, center_cap_r, skia.Paint(Color=skia.ColorSetARGB(255, 190, 195, 205), StrokeWidth=1.0, Style=skia.Paint.kStroke_Style, AntiAlias=True))

    p_lug = skia.Paint(Color=skia.ColorSetARGB(255, 35, 38, 45), Style=skia.Paint.kFill_Style, AntiAlias=True)
    lug_r = float(max(1.0, 0.95 * sc / 2.875))
    for i in range(5):
        rad = math.radians(rot_step + i * 72.0)
        w_can.drawCircle(float(w_hw + math.cos(rad) * (hub_r * 0.85)), float(w_hw + math.sin(rad) * (hub_r * 0.85)), lug_r, p_lug)


_CAR_STYLE_DEFAULTS = {
    "body_color": (235, 62, 54),
    "window_color": (55, 80, 105),
}


def _compute_car_geom(cx: float, cy: float, sc: float) -> Dict[str, float]:
    """Computes wheel arch, hub, rocker, and rim geometry for a car canvas."""
    wheel_r = int(12.52 * sc)
    arch_r = wheel_r + max(1, int(1.1 * sc))
    rear_hub_x, front_hub_x, hub_y = cx - int(40.87 * sc), cx + int(42.26 * sc), cy + int(9.8 * sc)
    ground_y = hub_y + wheel_r
    rocker_y = ground_y - int(6.6 * sc)
    dy_rocker = rocker_y - hub_y
    return {
        "wheel_r": wheel_r, "rim_outer_r": int(wheel_r * 0.74), "rim_inner_r": int(wheel_r * 0.68),
        "hub_r": int(wheel_r * 0.20), "split_r": int(wheel_r * 0.44), "arch_r": arch_r,
        "rear_hub_x": rear_hub_x, "front_hub_x": front_hub_x, "hub_y": hub_y, "ground_y": ground_y,
        "rocker_y": rocker_y, "dx_arch": math.sqrt(max(0.1, arch_r ** 2 - dy_rocker ** 2)),
        "ang_sub": math.asin(max(-1.0, min(1.0, float(dy_rocker) / max(1e-6, float(arch_r))))),
    }


def draw_car(
    x: float, y: float, scale: float = 1.0, frame: int = 0, alpha: int = 255,
    surface: Optional[Surface] = None, camera: Optional[Any] = None, scene: Optional[Any] = None,
    rotation: float = 0.0, **opts,
) -> None:
    """Renders an animated aerodynamic sports coupe with filleted chassis and rotating wheels."""
    cfg = extract_opts(opts, _CAR_STYLE_DEFAULTS, "draw_car")
    surface, x, y, sc, _, _ = resolve_asset_space(x, y, scale=scale, surface=surface, camera=camera, scene=scene)
    if surface is None or alpha <= 0 or sc <= 0.0:
        return

    w = int(136 * sc) + (1 if int(136 * sc) % 2 else 0)
    h = int(50 * sc) + (1 if int(50 * sc) % 2 else 0)
    if w < 2 or h < 2:
        return
    surf_w, surf_h = int(w * 1.5), int(h * 2.5)
    cx, cy = surf_w * 0.5, surf_h * 0.5

    geom = _compute_car_geom(cx, cy, sc)
    wheel_r, arch_r = geom["wheel_r"], geom["arch_r"]
    rear_hub_x, front_hub_x, hub_y = geom["rear_hub_x"], geom["front_hub_x"], geom["hub_y"]

    body_col, win_col = cfg["body_color"], cfg["window_color"]
    body_pic = get_or_record_picture(
        f"sports_car_body_{w}_{h}_{sc:.4f}_{body_col}_{win_col}", float(surf_w), float(surf_h),
        lambda c: record_car_body_picture(c, cx, cy, w, sc, geom, body_col, win_col),
    )

    rot_step = int((frame * 10.0) % 360)
    w_canvas = (wheel_r + 6) * 2
    w_hw = float(w_canvas * 0.5)
    wheel_pic = get_or_record_picture(
        f"sports_car_wheel_{wheel_r}_{sc:.4f}_{rot_step}", float(w_canvas), float(w_canvas),
        lambda wc: _record_bbs_wheel_picture(wc, wheel_r, geom, rot_step, sc),
    )

    car_canvas = surface.canvas
    car_canvas.save()
    if abs(float(rotation)) > 1e-4:
        car_canvas.translate(float(x), float(y))
        car_canvas.rotate(float(rotation))
        car_canvas.translate(float(-cx), float(-cy))
    else:
        car_canvas.translate(float(x - cx), float(y - cy))
    if alpha < 255:
        car_canvas.saveLayerAlpha(skia.Rect.MakeWH(float(surf_w), float(surf_h)), max(0, min(255, int(alpha))))
    car_canvas.drawPicture(body_pic)

    p_well = skia.Paint(Color=skia.ColorSetARGB(255, 14, 16, 20), Style=skia.Paint.kFill_Style, AntiAlias=True)
    for hx in (front_hub_x, rear_hub_x):
        car_canvas.drawCircle(float(hx), float(hub_y), float(arch_r), p_well)
        car_canvas.save()
        car_canvas.translate(float(hx - w_hw), float(hub_y - w_hw))
        car_canvas.drawPicture(wheel_pic)
        car_canvas.restore()

    if alpha < 255:
        car_canvas.restore()
    car_canvas.restore()


_MCAR_DEFAULTS = {**_CAR_STYLE_DEFAULTS, "frame": 0}

expose_opts_signature(draw_car, _CAR_STYLE_DEFAULTS)


class Car(AssetBase):
    """First-class Node aerodynamic sports coupe asset with rotating alloy wheels."""

    def __init__(self, x: float = 0.0, y: float = 0.0, scale: float = 1.0, **kwargs):
        """Initialize instance state."""
        cfg, mobj_kw = split_asset_opts(kwargs, _MCAR_DEFAULTS)
        super().__init__(x=x, y=y, scale=scale, **mobj_kw)
        self.frame = int(cfg["frame"])
        self.body_color = cfg["body_color"]
        self.window_color = cfg["window_color"]

    def update(self, dt: float) -> None:
        """Advances the alloy wheel rotation frame counter."""
        super().update(dt)
        self.frame += 1

    def get_bounds(self) -> AssetBounds:
        """Returns physical bounding specifications for the coupe chassis."""
        return AssetBounds(size=(136.0, 50.0), offset=(0.0, 0.0), anchor="center", description="Aerodynamic sports coupe with rotating BBS alloy wheels")

    def draw(self, surface: Surface, camera=None) -> None:
        """Renders the sports coupe asset onto `surface`."""
        if not self.visible or self.opacity <= 0:
            return
        draw_car(x=self.x, y=self.y, scale=self.scale, frame=self.frame, alpha=self.opacity, body_color=self.body_color, window_color=self.window_color, surface=surface, camera=camera, rotation=self.rotation)


expose_opts_signature(Car.__init__, _MCAR_DEFAULTS)

__all__ = ["Car", "draw_car"]
