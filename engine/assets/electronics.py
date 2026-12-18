"""
Engine Assets - Electronics & Tech Hardware Module
Provides digital hardware assets such as workstation monitors with inner
coordinate rectangles for embedding dynamic content.
"""

from typing import Any, Dict, Optional, Tuple
import skia

from engine.assets._opts import (
    draw_cached_picture,
    expose_opts_signature,
    extract_opts,
    get_or_record_picture,
    split_asset_opts,
)
from engine.assets.base import AssetBase, AssetBounds, resolve_asset_space
from engine.core.rect import Rect
from engine.core.surface import Surface as Surface


_MONITOR_DEFAULTS: Dict[str, Any] = {
    "c_monitor": (218, 222, 230),
    "c_screen": (10, 14, 22),
    "pad": 14,
    "pad_bottom": None,
    "stand_w": None,
    "stand_h": None,
    "base_w": None,
    "base_h": None,
    "border_radius": 10,
    "c_bezel": None,
}


def _compute_monitor_geom(w: float, h: float, sc: float, cfg: Dict[str, Any]) -> Dict[str, float]:
    """Computes scaled display, stand, base, and shadow layout geometry for a monitor."""
    pad = cfg["pad"]
    pad_bottom = pad if cfg["pad_bottom"] is None else cfg["pad_bottom"]
    stand_w = float(w * 0.14) if cfg["stand_w"] is None else cfg["stand_w"]
    stand_h = float(h * 0.20) if cfg["stand_h"] is None else cfg["stand_h"]
    base_w = float(w * 0.44) if cfg["base_w"] is None else cfg["base_w"]
    base_h = max(8.0, float(h * 0.045)) if cfg["base_h"] is None else cfg["base_h"]

    w_px, h_px = float(w * sc), float(h * sc)
    stand_w_px, stand_h_px = float(stand_w * sc), float(stand_h * sc)
    base_w_px, base_h_px = float(base_w * sc), float(base_h * sc)
    pad_sc, pad_bottom_sc = float(pad * sc), float(pad_bottom * sc)
    b_rad_sc = float(max(4.0, cfg["border_radius"] * sc))

    base_depth_px, base_thick_px = float(max(12.0 * sc, base_h_px * 1.3)), float(max(2.0, 3.5 * sc))
    sh_w, sh_h = float(base_w_px * 1.35), float(max(10.0, 15.0 * sc))
    total_w = max(w_px, base_w_px, sh_w) + float(24.0 * sc)
    cx = total_w * 0.5
    stand_top = h_px - float(10.0 * sc)
    stand_bottom = stand_top + stand_h_px
    base_top = stand_bottom - float(2.0 * sc)
    base_bottom = base_top + base_depth_px

    return {
        "w_px": w_px, "h_px": h_px, "stand_w_px": stand_w_px, "stand_h_px": stand_h_px,
        "base_w_px": base_w_px, "base_h_px": base_h_px, "pad_sc": pad_sc, "pad_bottom_sc": pad_bottom_sc,
        "b_rad_sc": b_rad_sc, "base_depth_px": base_depth_px, "base_thick_px": base_thick_px,
        "r_top": float(max(2.0, 6.0 * sc)), "sh_w": sh_w, "sh_h": sh_h,
        "total_w": total_w, "total_h": base_bottom + base_thick_px + sh_h, "cx": cx,
        "screen_left": cx - w_px * 0.5, "screen_bottom": h_px,
        "stand_top": stand_top, "stand_bottom": stand_bottom, "stand_left": cx - stand_w_px * 0.5, "stand_right": cx + stand_w_px * 0.5,
        "base_top": base_top, "base_bottom": base_bottom, "base_left": cx - base_w_px * 0.5, "base_right": cx + base_w_px * 0.5,
    }


def _draw_monitor_shadow_and_stand(canvas: skia.Canvas, g: Dict[str, float], sc: float, bez_rgb: Tuple[int, int, int]) -> None:
    """Draws the desk drop shadow, contact shadow, hinge, and anodized neck stand."""
    bez_r, bez_g, bez_b = bez_rgb
    cx, sh_w, sh_h = g["cx"], g["sh_w"], g["sh_h"]
    sh_cy = g["base_bottom"] + g["base_thick_px"] + sh_h * 0.05
    if sh_w > 0.0:
        sh_paint = skia.Paint(AntiAlias=True)
        sh_paint.setShader(skia.GradientShader.MakeRadial(skia.Point(0.0, 0.0), float(sh_w * 0.5), [skia.ColorSetARGB(55, 0, 0, 0), skia.ColorSetARGB(0, 0, 0, 0)], [0.0, 1.0]))
        canvas.save()
        canvas.translate(float(cx), float(sh_cy))
        canvas.scale(1.0, float(sh_h) / float(sh_w))
        canvas.drawCircle(0, 0, float(sh_w * 0.5), sh_paint)
        canvas.restore()

    contact_y, contact_h = g["base_bottom"] + g["base_thick_px"] - 1.0, max(2.0, float(3.0 * sc))
    c_paint = skia.Paint(AntiAlias=True)
    c_paint.setShader(skia.GradientShader.MakeLinear([skia.Point(0, float(contact_y)), skia.Point(0, float(contact_y + contact_h))], [skia.ColorSetARGB(170, 0, 0, 0), skia.ColorSetARGB(0, 0, 0, 0)]))
    canvas.drawRect(skia.Rect.MakeXYWH(float(g["base_left"]), float(contact_y), float(g["base_w_px"]), float(contact_h)), c_paint)

    hinge_w, hinge_h, hinge_r = g["stand_w_px"] * 0.92, max(10.0, float(14.0 * sc)), max(2.0, float(3.0 * sc))
    canvas.drawRRect(
        skia.RRect.MakeRectXY(skia.Rect.MakeXYWH(float(cx - hinge_w * 0.5), float(g["screen_bottom"] - 12.0 * sc), float(hinge_w), float(hinge_h)), hinge_r, hinge_r),
        skia.Paint(Color=skia.ColorSetARGB(255, max(0, bez_r - 55), max(0, bez_g - 55), max(0, bez_b - 50)), Style=skia.Paint.kFill_Style, AntiAlias=True),
    )

    neck_paint = skia.Paint(Style=skia.Paint.kFill_Style, AntiAlias=True)
    neck_paint.setShader(skia.GradientShader.MakeLinear(
        [skia.Point(float(g["stand_left"]), 0), skia.Point(float(g["stand_right"]), 0)],
        [
            skia.ColorSetARGB(255, min(255, int(bez_r * 1.10)), min(255, int(bez_g * 1.10)), min(255, int(bez_b * 1.10))),
            skia.ColorSetARGB(255, min(255, int(bez_r * 1.05)), min(255, int(bez_g * 1.05)), min(255, int(bez_b * 1.05))),
            skia.ColorSetARGB(255, int(bez_r * 0.98), int(bez_g * 0.98), int(bez_b * 0.98)),
            skia.ColorSetARGB(255, max(0, int(bez_r * 0.86)), max(0, int(bez_g * 0.86)), max(0, int(bez_b * 0.86))),
        ],
        [0.0, 0.22, 0.65, 1.0],
    ))
    canvas.drawRect(skia.Rect.MakeXYWH(float(g["stand_left"]), float(g["stand_top"]), float(g["stand_w_px"]), float(g["stand_bottom"] - g["stand_top"])), neck_paint)

    line_sw = max(0.75, float(1.0 * sc))
    canvas.drawLine(float(g["stand_left"]), float(g["stand_top"]), float(g["stand_left"]), float(g["stand_bottom"]), skia.Paint(Color=skia.ColorSetARGB(180, 255, 255, 255), StrokeWidth=line_sw, Style=skia.Paint.kStroke_Style, AntiAlias=True))
    canvas.drawLine(float(g["stand_right"] - line_sw), float(g["stand_top"]), float(g["stand_right"] - line_sw), float(g["stand_bottom"]), skia.Paint(Color=skia.ColorSetARGB(190, max(0, bez_r - 55), max(0, bez_g - 55), max(0, bez_b - 50)), StrokeWidth=line_sw, Style=skia.Paint.kStroke_Style, AntiAlias=True))


def _draw_monitor_base_pedestal(canvas: skia.Canvas, g: Dict[str, float], sc: float, bez_rgb: Tuple[int, int, int]) -> None:
    """Draws the workstation monitor pedestal top deck and beveled front thickness."""
    bez_r, bez_g, bez_b = bez_rgb
    r_top, base_left, base_right, base_top, base_bottom = g["r_top"], g["base_left"], g["base_right"], g["base_top"], g["base_bottom"]
    base_rrect = skia.RRect()
    base_rrect.setRectRadii(skia.Rect.MakeXYWH(float(base_left), float(base_top), float(g["base_w_px"]), float(g["base_depth_px"])), [(r_top, r_top), (r_top, r_top), (0.0, 0.0), (0.0, 0.0)])
    p_base = skia.Paint(Style=skia.Paint.kFill_Style, AntiAlias=True)
    p_base.setShader(skia.GradientShader.MakeLinear(
        [skia.Point(0, float(base_top)), skia.Point(0, float(base_bottom))],
        [skia.ColorSetARGB(255, min(255, int(bez_r * 1.04)), min(255, int(bez_g * 1.04)), min(255, int(bez_b * 1.04))), skia.ColorSetARGB(255, int(bez_r * 0.94), int(bez_g * 0.94), int(bez_b * 0.94))],
        [0.0, 1.0],
    ))
    canvas.drawRRect(base_rrect, p_base)

    b_sw = max(0.75, float(1.0 * sc))
    adj_r = max(0.0, r_top - b_sw * 0.5)
    bx_l, bx_r, by_t, by_b = float(base_left + b_sw * 0.5), float(base_right - b_sw * 0.5), float(base_top + b_sw * 0.5), float(base_bottom)
    rim = skia.Path()
    rim.moveTo(bx_l, by_b)
    if adj_r > 0.1:
        rim.lineTo(bx_l, by_t + adj_r)
        rim.arcTo(skia.Rect.MakeXYWH(bx_l, by_t, adj_r * 2.0, adj_r * 2.0), 180.0, 90.0, False)
        rim.lineTo(bx_r - adj_r, by_t)
        rim.arcTo(skia.Rect.MakeXYWH(bx_r - adj_r * 2.0, by_t, adj_r * 2.0, adj_r * 2.0), 270.0, 90.0, False)
    else:
        rim.lineTo(bx_l, by_t)
        rim.lineTo(bx_r, by_t)
    rim.lineTo(bx_r, by_b)
    canvas.drawPath(rim, skia.Paint(Color=skia.ColorSetARGB(190, 255, 255, 255), Style=skia.Paint.kStroke_Style, StrokeWidth=b_sw, AntiAlias=True))

    face_y, line_sw = float(base_bottom), max(0.75, float(1.0 * sc))
    canvas.drawRect(skia.Rect.MakeXYWH(float(base_left), face_y, float(g["base_w_px"]), float(g["base_thick_px"])), skia.Paint(Color=skia.ColorSetARGB(255, max(0, bez_r - 28), max(0, bez_g - 28), max(0, bez_b - 25)), Style=skia.Paint.kFill_Style, AntiAlias=True))
    p_white = skia.Paint(Color=skia.ColorSetARGB(180, 255, 255, 255), StrokeWidth=line_sw, Style=skia.Paint.kStroke_Style, AntiAlias=True)
    p_dark = skia.Paint(Color=skia.ColorSetARGB(190, max(0, bez_r - 55), max(0, bez_g - 55), max(0, bez_b - 50)), StrokeWidth=line_sw, Style=skia.Paint.kStroke_Style, AntiAlias=True)
    canvas.drawLine(float(base_left), face_y, float(base_right), face_y, p_white)
    canvas.drawLine(float(base_left), face_y + float(g["base_thick_px"]) - line_sw * 0.5, float(base_right), face_y + float(g["base_thick_px"]) - line_sw * 0.5, p_dark)
    canvas.drawLine(float(g["stand_left"]), float(g["stand_bottom"]), float(g["stand_right"]), float(g["stand_bottom"]), skia.Paint(Color=skia.ColorSetARGB(200, max(0, bez_r - 50), max(0, bez_g - 50), max(0, bez_b - 45)), StrokeWidth=line_sw, Style=skia.Paint.kStroke_Style, AntiAlias=True))
    canvas.drawLine(float(g["stand_left"] + line_sw), float(g["stand_bottom"] - line_sw), float(g["stand_right"] - line_sw), float(g["stand_bottom"] - line_sw), skia.Paint(Color=skia.ColorSetARGB(140, 255, 255, 255), StrokeWidth=line_sw, Style=skia.Paint.kStroke_Style, AntiAlias=True))


def _draw_monitor_bezel_and_screen(canvas: skia.Canvas, g: Dict[str, float], sc: float, bez_rgb: Tuple[int, int, int], c_screen: Tuple[int, int, int]) -> None:
    """Draws the outer display chassis, top camera/sensors, and recessed inner LCD screen."""
    bez_r, bez_g, bez_b = bez_rgb
    cx, ao_h = g["cx"], float(10.0 * sc)
    p_ao = skia.Paint(Style=skia.Paint.kFill_Style, AntiAlias=True)
    p_ao.setShader(skia.GradientShader.MakeLinear([skia.Point(0, float(g["screen_bottom"])), skia.Point(0, float(g["screen_bottom"] + ao_h))], [skia.ColorSetARGB(85, 0, 0, 0), skia.ColorSetARGB(0, 0, 0, 0)]))
    canvas.drawRect(skia.Rect.MakeXYWH(float(cx - g["stand_w_px"] * 0.5), float(g["screen_bottom"]), float(g["stand_w_px"]), ao_h), p_ao)

    chassis_rect = skia.Rect.MakeXYWH(float(g["screen_left"]), 0.0, float(g["w_px"]), float(g["h_px"]))
    canvas.drawRRect(skia.RRect.MakeRectXY(chassis_rect, g["b_rad_sc"], g["b_rad_sc"]), skia.Paint(Color=skia.ColorSetARGB(255, bez_r, bez_g, bez_b), Style=skia.Paint.kFill_Style, AntiAlias=True))
    c_bw = max(1.5, 1.8 * sc)
    c_rad = max(0.0, g["b_rad_sc"] - c_bw * 0.5)
    canvas.drawRRect(skia.RRect.MakeRectXY(chassis_rect.makeInset(c_bw * 0.5, c_bw * 0.5), c_rad, c_rad), skia.Paint(Color=skia.ColorSetARGB(190, 255, 255, 255), Style=skia.Paint.kStroke_Style, StrokeWidth=c_bw, AntiAlias=True))

    cam_r, cam_y = float(max(2.0, 2.5 * sc)), float(g["pad_sc"] * 0.5)
    canvas.drawCircle(float(cx), cam_y, cam_r + 1.2, skia.Paint(Color=skia.ColorSetARGB(255, max(0, bez_r - 35), max(0, bez_g - 35), max(0, bez_b - 35)), Style=skia.Paint.kFill_Style, AntiAlias=True))
    canvas.drawCircle(float(cx), cam_y, cam_r, skia.Paint(Color=skia.ColorSetARGB(255, 12, 14, 20), Style=skia.Paint.kFill_Style, AntiAlias=True))
    canvas.drawCircle(float(cx - 0.5), cam_y - 0.5, max(0.8, cam_r * 0.40), skia.Paint(Color=skia.ColorSetARGB(230, 35, 110, 200), Style=skia.Paint.kFill_Style, AntiAlias=True))
    p_sub = skia.Paint(Color=skia.ColorSetARGB(255, max(0, bez_r - 45), max(0, bez_g - 45), max(0, bez_b - 42)), Style=skia.Paint.kFill_Style, AntiAlias=True)
    canvas.drawCircle(float(cx + 14.0 * sc), cam_y, float(max(0.9, 1.2 * sc)), p_sub)
    canvas.drawCircle(float(cx - 14.0 * sc), cam_y, float(max(0.7, 0.9 * sc)), p_sub)

    inner_x, inner_y = g["screen_left"] + g["pad_sc"], g["pad_sc"]
    inner_w, inner_h = max(0.0, g["w_px"] - g["pad_sc"] * 2.0), max(0.0, g["h_px"] - g["pad_sc"] - g["pad_bottom_sc"])
    ir = float(max(1.5, g["b_rad_sc"] * 0.35))
    canvas.drawRRect(skia.RRect.MakeRectXY(skia.Rect.MakeXYWH(float(inner_x - 1.0), float(inner_y - 1.0), float(inner_w + 2.0), float(inner_h + 2.0)), ir + 1.0, ir + 1.0), skia.Paint(Color=skia.ColorSetARGB(255, 28, 30, 36), Style=skia.Paint.kFill_Style, AntiAlias=True))
    canvas.drawRRect(skia.RRect.MakeRectXY(skia.Rect.MakeXYWH(float(inner_x), float(inner_y), float(inner_w), float(inner_h)), ir, ir), skia.Paint(Color=skia.ColorSetARGB(255, c_screen[0], c_screen[1], c_screen[2]), Style=skia.Paint.kFill_Style, AntiAlias=True))


def _record_monitor_picture(canvas: skia.Canvas, g: Dict[str, float], sc: float, bez_rgb: Tuple[int, int, int], c_screen: Tuple[int, int, int]) -> None:
    """Records all layered workstation monitor components into a cached Skia picture canvas."""
    _draw_monitor_shadow_and_stand(canvas, g, sc, bez_rgb)
    _draw_monitor_base_pedestal(canvas, g, sc, bez_rgb)
    _draw_monitor_bezel_and_screen(canvas, g, sc, bez_rgb, c_screen)


def draw_monitor(
    x: float, y: float, w: float = 320.0, h: float = 220.0, alpha: int = 255,
    surface: Optional[Surface] = None, camera: Optional[Any] = None,
    scale: float = 1.0, scene: Optional[Any] = None, rotation: float = 0.0, **opts,
) -> Rect:
    """Renders a studio workstation monitor asset and returns its inner screen Rect."""
    cfg = extract_opts(opts, _MONITOR_DEFAULTS, "draw_monitor")
    c_bezel = cfg["c_monitor"] if cfg["c_bezel"] is None else cfg["c_bezel"]
    surface, x, y, sc, _, _ = resolve_asset_space(x, y, scale=scale, surface=surface, camera=camera, scene=scene)
    if w <= 0.0 or h <= 0.0 or sc <= 0.0:
        return Rect(float(x), float(y), 0.0, 0.0)
    g = _compute_monitor_geom(w, h, sc, cfg)
    inner_rect = Rect(
        float(x - g["w_px"] * 0.5 + g["pad_sc"]),
        float(y - g["h_px"] * 0.5 + g["pad_sc"]),
        float(max(0.0, g["w_px"] - g["pad_sc"] * 2.0)),
        float(max(0.0, g["h_px"] - g["pad_sc"] - g["pad_bottom_sc"])),
    )
    if surface is None or alpha <= 0:
        return inner_rect
    cache_key = (
        f"monitor_pro_v8_{g['w_px']:.1f}_{g['h_px']:.1f}_{g['pad_sc']:.1f}_{g['pad_bottom_sc']:.1f}_{cfg['c_monitor']}_"
        f"{c_bezel}_{cfg['c_screen']}_{g['b_rad_sc']:.1f}_{g['stand_w_px']:.1f}_{g['stand_h_px']:.1f}_"
        f"{g['base_w_px']:.1f}_{g['base_h_px']:.1f}_{sc:.2f}"
    )
    bez_rgb = (int(c_bezel[0]), int(c_bezel[1]), int(c_bezel[2]))
    pic = get_or_record_picture(cache_key, g["total_w"], g["total_h"], lambda c: _record_monitor_picture(c, g, sc, bez_rgb, cfg["c_screen"]))
    draw_cached_picture(surface, pic, float(x - g["total_w"] * 0.5), float(y - g["h_px"] * 0.5), alpha=alpha, rotation=rotation, pivot=(float(x), float(y)))
    return inner_rect


expose_opts_signature(draw_monitor, _MONITOR_DEFAULTS)


class Monitor(AssetBase):
    """First-class Node computer workstation monitor exposing `inner_rect` for dynamic content."""

    def __init__(self, x: float = 0.0, y: float = 0.0, w: float = 320.0, h: float = 220.0, scale: float = 1.0, **kwargs):
        """Initialize instance state."""
        cfg, mobj_kw = split_asset_opts(kwargs, _MONITOR_DEFAULTS)
        super().__init__(x=x, y=y, scale=scale, **mobj_kw)
        self.w, self.h = w, h
        self.c_monitor, self.c_bezel, self.c_screen = cfg["c_monitor"], cfg["c_bezel"], cfg["c_screen"]
        self.pad, self.pad_bottom = cfg["pad"], cfg["pad_bottom"]
        self.stand_w, self.stand_h = cfg["stand_w"], cfg["stand_h"]
        self.base_w, self.base_h = cfg["base_w"], cfg["base_h"]
        self.border_radius = cfg["border_radius"]
        self.inner_rect: Optional[Rect] = None

    def get_bounds(self) -> AssetBounds:
        """Returns physical bounding specifications derived from the monitor's panel, stand, and base geometry."""
        g = _compute_monitor_geom(
            float(self.w), float(self.h), 1.0,
            {
                "pad": self.pad, "pad_bottom": self.pad_bottom, "stand_w": self.stand_w,
                "stand_h": self.stand_h, "base_w": self.base_w, "base_h": self.base_h,
                "border_radius": self.border_radius,
            },
        )
        return AssetBounds(
            size=(round(g["total_w"], 1), round(g["total_h"], 1)),
            offset=(0.0, round((g["total_h"] - g["h_px"]) * 0.5, 1)),
            anchor="center",
            description="Workstation monitor display (screen, stand, and base)",
        )

    def draw(self, surface: Surface, camera=None) -> None:
        """Renders the monitor onto `surface` and stores the inner LCD bounds in `self.inner_rect`."""
        if not self.visible or self.opacity <= 0:
            return
        self.inner_rect = draw_monitor(
            x=self.x, y=self.y, w=self.w, h=self.h, alpha=self.opacity, surface=surface, camera=camera, scale=self.scale,
            rotation=self.rotation, c_monitor=self.c_monitor, c_screen=self.c_screen, pad=self.pad, pad_bottom=self.pad_bottom,
            stand_w=self.stand_w, stand_h=self.stand_h, base_w=self.base_w, base_h=self.base_h,
            border_radius=self.border_radius, c_bezel=self.c_bezel,
        )


expose_opts_signature(Monitor.__init__, _MONITOR_DEFAULTS)

__all__ = ["Monitor", "draw_monitor"]
