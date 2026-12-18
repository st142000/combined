"""
Engine Assets - Sports Car Chassis Geometry, Shading & Trim Builders.
"""

import math
from typing import Dict, List, Optional, Tuple
import numpy as np
import skia

from engine.assets._draw import (
    draw_poly_to_canvas,
    draw_ribbon_to_canvas,
    draw_sdf_rect_to_canvas,
    make_skia_path,
)
from engine.assets.base import fillet_polyline


def _make_arc_pts(cx: float, cy: float, radius: float, start_rad: float, end_rad: float, steps: int = 22) -> List[Tuple[float, float]]:
    """Generates sampled arc vertices centered at `(cx, cy)` from `start_rad` to `end_rad`."""
    return [
        (cx + radius * math.cos(start_rad + (i / float(steps)) * (end_rad - start_rad)),
         cy - radius * math.sin(start_rad + (i / float(steps)) * (end_rad - start_rad)))
        for i in range(steps + 1)
    ]


def _eval_roof_v(u: float) -> float:
    """Evaluates the fastback roof spline height coordinate at horizontal offset `u`."""
    t = (u - (-58.0)) / (27.0 - (-58.0))
    a = 0.00620 + (0.00720 - 0.00620) * t
    return a * (u + 16.0) ** 2 - 24.0


def _generate_lens_poly(
    x_c: float, y_c: float, rad_a: float, rad_top: float, rad_bot: float,
    ang_rad: float, taper_factor: float = 0.12, num_steps: int = 48,
) -> List[Tuple[float, float]]:
    """Generates a tapered asymmetric headlamp lens polygon."""
    cos_a, sin_a = math.cos(ang_rad), math.sin(ang_rad)
    poly: List[Tuple[float, float]] = []
    for step_i in range(num_steps):
        phi = 2.0 * math.pi * step_i / float(num_steps)
        loc_u = rad_a * math.cos(phi)
        taper = 1.0 - taper_factor * (loc_u / rad_a)
        loc_v = (-rad_top if math.sin(phi) >= 0.0 else -rad_bot) * math.sin(phi) * taper
        poly.append((x_c + loc_u * cos_a - loc_v * sin_a, y_c + loc_u * sin_a + loc_v * cos_a))
    return poly


def _find_window_bp_intersection(
    window_pts: List[Tuple[float, float]], x_bp: float, cy_thresh: float, upper: bool,
) -> Tuple[Optional[Tuple[float, float]], int]:
    """Finds the upper or lower intersection point of the greenhouse polygon along B-pillar `x_bp`."""
    for i in range(len(window_pts)):
        p_curr, p_next = window_pts[i], window_pts[(i + 1) % len(window_pts)]
        cond = (p_curr[1] < cy_thresh and p_next[1] < cy_thresh) if upper else (p_curr[1] > cy_thresh and p_next[1] > cy_thresh)
        if not cond or p_curr[0] == p_next[0]:
            continue
        if (p_curr[0] <= x_bp <= p_next[0]) or (p_next[0] <= x_bp <= p_curr[0]):
            t = (x_bp - p_curr[0]) / (p_next[0] - p_curr[0])
            return (x_bp, p_curr[1] + t * (p_next[1] - p_curr[1])), i
    return None, -1


def _build_car_chassis_pts(cx: float, cy: float, sc: float, geom: Dict[str, float]) -> List[Tuple[float, float]]:
    """Constructs the filleted outer sports coupe chassis silhouette polyline."""
    front_hub_x, rear_hub_x, hub_y = geom["front_hub_x"], geom["rear_hub_x"], geom["hub_y"]
    arch_r, rocker_y, dx_arch, ang_sub = geom["arch_r"], geom["rocker_y"], geom["dx_arch"], geom["ang_sub"]

    front_arch_pts = _make_arc_pts(front_hub_x, hub_y, arch_r, -ang_sub, math.pi + ang_sub)
    rear_arch_pts = _make_arc_pts(rear_hub_x, hub_y, arch_r, -ang_sub, math.pi + ang_sub)
    rear_bumper_pts = [(cx - 64.80 * sc, rocker_y), (cx - 65.57 * sc, cy + 4.17 * sc), (cx - 65.00 * sc, cy - 4.52 * sc), (cx - 64.20 * sc, cy - 8.20 * sc)]

    num_deck = max(16, int(8 * sc))
    deck_pts = [
        (cx + (-64.20 + 6.20 * (i / float(num_deck))) * sc, cy + (-8.20 - 4.80 * ((i / float(num_deck)) ** 0.85)) * sc)
        for i in range(1, num_deck + 1)
    ]
    num_roof = max(160, int(80 * sc))
    roof_curve = [(cx + (-58.0 + 85.0 * (i / float(num_roof))) * sc, cy + _eval_roof_v(-58.0 + 85.0 * (i / float(num_roof))) * sc) for i in range(1, num_roof + 1)]

    num_cowl = max(24, int(12 * sc))
    v_27 = _eval_roof_v(27.0)
    cowl_pts = []
    for i in range(1, num_cowl + 1):
        t = i / float(num_cowl)
        v_c = (2 * t ** 3 - 3 * t ** 2 + 1) * v_27 + (t ** 3 - 2 * t ** 2 + t) * 6.6 + (-2 * t ** 3 + 3 * t ** 2) * (-9.6) + (t ** 3 - t ** 2) * 0.66
        cowl_pts.append((cx + (27.0 + 11.0 * t) * sc, cy + v_c * sc))

    front_body_pts = [
        (cx + 44.0 * sc, cy - 9.2 * sc), (cx + 50.0 * sc, cy - 8.0 * sc), (cx + 56.52 * sc, cy - 5.5 * sc),
        (cx + 63.48 * sc, cy - 1.0 * sc), (cx + 68.0 * sc, cy + 3.48 * sc), (cx + 67.3 * sc, cy + 11.48 * sc),
        (cx + 64.52 * sc, cy + 16.35 * sc), (cx + 55.48 * sc, rocker_y),
    ]
    raw_chassis = rear_bumper_pts + deck_pts + roof_curve + cowl_pts + front_body_pts + front_arch_pts + [
        (front_hub_x - dx_arch, rocker_y), (rear_hub_x + dx_arch, rocker_y),
    ] + rear_arch_pts
    idx = len(rear_bumper_pts) + len(deck_pts) + len(roof_curve) + len(cowl_pts)
    radii = {0: 1.2 * sc, 1: 2.0 * sc, 2: 1.8 * sc, 3: 1.5 * sc, idx: 6.0 * sc, idx + 1: 5.0 * sc, idx + 2: 4.0 * sc, idx + 3: 2.2 * sc, idx + 4: 2.0 * sc, idx + 5: 1.2 * sc, idx + 6: 1.2 * sc}
    return fillet_polyline(raw_chassis, radii)


def _draw_car_shadow_and_body(
    canvas: skia.Canvas, cx: float, w: int, ground_y: float,
    chassis_pts: List[Tuple[float, float]], body_color: Tuple[int, int, int], sc: float,
) -> skia.Path:
    """Draws the contact shadow and multi-lobe metallic shaded body clipped to the chassis."""
    shadow_w, shadow_h = int(w * 0.94), max(2, int(8.0 * sc))
    sh_cy = ground_y - 0.5 * sc + shadow_h * 0.5
    p_sh = skia.Paint(AntiAlias=True)
    p_sh.setShader(skia.GradientShader.MakeRadial(skia.Point(0.0, 0.0), float(shadow_w * 0.5), [skia.ColorSetARGB(90, 0, 0, 0), skia.ColorSetARGB(0, 0, 0, 0)], [0.0, 1.0]))
    canvas.save()
    canvas.translate(float(cx), float(sh_cy))
    canvas.scale(1.0, float(shadow_h) / float(shadow_w))
    canvas.drawCircle(0, 0, float(shadow_w * 0.5), p_sh)
    canvas.restore()

    min_x, max_x = min(pt[0] for pt in chassis_pts), max(pt[0] for pt in chassis_pts)
    min_y, max_y = min(pt[1] for pt in chassis_pts), max(pt[1] for pt in chassis_pts)
    bw, bh = int(math.ceil(max_x - min_x)) + 4, int(math.ceil(max_y - min_y)) + 4
    off_x, off_y = int(math.floor(min_x)) - 2, int(math.floor(min_y)) - 2

    grid_y, grid_x = np.mgrid[0:bh, 0:bw]
    u, v = grid_x.astype(np.float32) / float(max(1, bw - 1)), grid_y.astype(np.float32) / float(max(1, bh - 1))
    diffuse = 0.98 - 0.20 * v + 0.04 * (1.0 - np.abs(u - 0.5) * 1.1)
    roof_crest = np.exp(-((v - 0.10) ** 2 / 0.014 + (u - 0.40) ** 2 / 0.18)) * 0.18
    haunch = np.exp(-((v - 0.36) ** 2 / 0.010 + (u - 0.24) ** 2 / 0.06)) * 0.14
    hood = np.exp(-((v - 0.34) ** 2 / 0.010 + (u - 0.78) ** 2 / 0.05)) * 0.15
    total_light = (diffuse + roof_crest + haunch + hood) * np.clip(1.0 - 0.30 * np.maximum(0.0, (v - 0.70) / 0.30) ** 1.4, 0.70, 1.0)
    spec = roof_crest + haunch

    rgba_arr = np.dstack((
        np.clip(body_color[0] * total_light + spec * 35, 0, 255).astype(np.uint8),
        np.clip(body_color[1] * total_light + spec * 30, 0, 255).astype(np.uint8),
        np.clip(body_color[2] * total_light + spec * 30, 0, 255).astype(np.uint8),
        np.full((bh, bw), 255, dtype=np.uint8),
    ))
    chassis_path = make_skia_path(chassis_pts, closed=True)
    canvas.save()
    canvas.clipPath(chassis_path, doAntiAlias=True)
    canvas.drawImage(skia.Image.fromarray(rgba_arr, colorType=skia.ColorType.kRGBA_8888_ColorType), float(off_x), float(off_y))
    canvas.restore()
    return chassis_path


def _draw_car_greenhouse(
    canvas: skia.Canvas, cx: float, cy: float, sc: float, window_color: Tuple[int, int, int],
) -> Tuple[List[Tuple[float, float]], float]:
    """Draws the tinted fastback side glass, horizon reflection wave, and returns window geometry."""
    nx, ny = -0.4128 * 2.8, 0.9108 * 2.8
    front_x, belt_y = cx + (22.2 + nx) * sc, cy - 8.00 * sc
    window_pts = fillet_polyline([
        (cx - 37.0 * sc, cy - 14.0 * sc), (cx - 27.0 * sc, cy + (_eval_roof_v(-27.0) + 2.45) * sc),
        (cx - 14.5 * sc, cy + (_eval_roof_v(-14.5) + 2.45) * sc), (cx + (2.61 + nx) * sc, cy + (_eval_roof_v(2.61) + ny) * sc),
        (front_x, belt_y), (cx - 11.30 * sc, cy - 8.35 * sc), (cx - 30.43 * sc, cy - 10.09 * sc),
    ], {0: 1.5 * sc, 1: 8.0 * sc, 2: 14.0 * sc, 3: 5.5 * sc, 4: 2.2 * sc, 5: 4.0 * sc, 6: 4.5 * sc})
    window_path = make_skia_path(window_pts, closed=True)
    draw_poly_to_canvas(canvas, window_pts, fill_color=(24, 28, 36), stroke_color=(20, 22, 28), stroke_width=max(1.0, 0.75 * sc))

    upper_col = (min(255, int(window_color[0] * 1.36)), min(255, int(window_color[1] * 1.28)), min(255, int(window_color[2] * 1.22)))
    lower_col = (max(0, int(window_color[0] * 0.76)), max(0, int(window_color[1] * 0.72)), max(0, int(window_color[2] * 0.72)))
    wave_pts = [
        (cx - int(40 * sc), cy - int(11.0 * sc)), (cx - int(25 * sc), cy - int(11.5 * sc)),
        (cx - int(5 * sc), cy - int(12.8 * sc)), (cx + int(10 * sc), cy - int(13.8 * sc)),
        (cx + int(27 * sc), cy - int(10.0 * sc)), (cx + int(27 * sc), cy - int(6.0 * sc)), (cx - int(40 * sc), cy - int(6.0 * sc)),
    ]
    canvas.save()
    canvas.clipPath(window_path, doAntiAlias=True)
    canvas.drawPaint(skia.Paint(Color=skia.ColorSetARGB(255, *upper_col), Style=skia.Paint.kFill_Style, AntiAlias=True))
    draw_poly_to_canvas(canvas, wave_pts, fill_color=lower_col)
    canvas.restore()
    return window_pts, belt_y


def _draw_car_door_handle_mirror(
    canvas: skia.Canvas, chassis_path: skia.Path, window_pts: List[Tuple[float, float]],
    cx: float, cy: float, belt_y: float, rocker_y: float, body_color: Tuple[int, int, int], sc: float,
) -> None:
    """Draws the door shutlines, recessed flush door handle, and side mirror pod."""
    x_bp, seam_color, stroke_w = cx - 26.0 * sc, (20, 22, 28), max(1.0, 0.75 * sc)
    bp_roof_pt, bp_seg_idx = _find_window_bp_intersection(window_pts, x_bp, cy - 12 * sc, upper=True)
    if bp_roof_pt is None:
        bp_roof_pt = (x_bp, cy - 18.26 * sc)
    bp_belt_pt, _ = _find_window_bp_intersection(window_pts, x_bp, cy - 12 * sc, upper=False)
    if bp_belt_pt is None:
        bp_belt_pt = (x_bp, cy - int(9.8 * sc))

    door_sill_y = rocker_y - int(3.2 * sc)
    cowl_idx = max(range(len(window_pts)), key=lambda i: window_pts[i][0])
    win_top_idx = min(range(len(window_pts)), key=lambda i: window_pts[i][1] if window_pts[i][0] > cx else 99999)
    front_x = window_pts[cowl_idx][0]
    a_pillar_pts = [window_pts[i] for i in range(cowl_idx, win_top_idx - 1, -1)]
    roof_pts = [window_pts[i] for i in range(win_top_idx, bp_seg_idx, -1)] + [bp_roof_pt]

    raw_door = [
        (cx - int(22.8 * sc), door_sill_y), (cx - int(23.5 * sc), cy + int(9.5 * sc)),
        (cx - int(24.6 * sc), cy + int(5.0 * sc)), (cx - int(25.8 * sc), cy), (x_bp, cy - int(5.0 * sc)),
        bp_belt_pt, bp_roof_pt,
    ] + roof_pts[::-1][1:] + a_pillar_pts[::-1][1:] + [(front_x, cy - int(4.5 * sc)), (front_x, cy + int(2.0 * sc)), (front_x, door_sill_y)]
    door_path = make_skia_path(fillet_polyline(raw_door, {0: 3.5 * sc, len(raw_door) - 1: 2.5 * sc}), closed=True)
    canvas.save()
    canvas.clipPath(chassis_path, doAntiAlias=True)
    canvas.drawPath(door_path, skia.Paint(Color=skia.ColorSetARGB(255, *seam_color), Style=skia.Paint.kStroke_Style, StrokeWidth=float(stroke_w), AntiAlias=True))
    canvas.restore()

    hw, hh, hx, hy = int(7.0 * sc), max(2, int(2.0 * sc)), cx - int(17.56 * sc), cy - int(3.13 * sc)
    draw_sdf_rect_to_canvas(canvas, (hx - hw * 0.5 - 1.0, hy - hh * 0.5 - 1.0, hw + 2.0, hh + 2.0, hh * 0.5 + 1.0), fill_color=(max(0, body_color[0] - 50), max(0, body_color[1] - 25), max(0, body_color[2] - 25)))
    draw_sdf_rect_to_canvas(canvas, (hx - hw * 0.5, hy - hh * 0.5, float(hw), float(hh), hh * 0.5), fill_color=seam_color)

    mirr_cx, mirr_cy, mirr_a, mirr_b = front_x - 4.5 * sc, cy - 10.4 * sc, 4.8 * sc, 2.5 * sc
    c_th, s_th = math.cos(math.radians(24.0)), math.sin(math.radians(24.0))
    smooth_stem = fillet_polyline([(mirr_cx - 1.8 * sc, belt_y + 0.4 * sc), (mirr_cx - 1.0 * sc, mirr_cy + 1.8 * sc), (mirr_cx + 1.2 * sc, mirr_cy + 1.8 * sc), (mirr_cx + 2.0 * sc, belt_y + 0.4 * sc)], {1: 0.8 * sc, 2: 0.8 * sc})
    draw_poly_to_canvas(canvas, smooth_stem, fill_color=body_color)
    pod_pts = [
        (mirr_cx + (mirr_a * math.cos(2.0 * math.pi * i / 64.0)) * c_th - (mirr_b * math.sin(2.0 * math.pi * i / 64.0) * (1.0 - 0.10 * math.cos(2.0 * math.pi * i / 64.0))) * s_th,
         mirr_cy + (mirr_a * math.cos(2.0 * math.pi * i / 64.0)) * s_th + (mirr_b * math.sin(2.0 * math.pi * i / 64.0) * (1.0 - 0.10 * math.cos(2.0 * math.pi * i / 64.0))) * c_th)
        for i in range(64)
    ]
    draw_poly_to_canvas(canvas, pod_pts, fill_color=body_color, stroke_color=seam_color, stroke_width=stroke_w)


def _draw_car_headlight_and_intake(canvas: skia.Canvas, cx: float, cy: float, body_color: Tuple[int, int, int], sc: float) -> None:
    """Draws the crisp beveled headlight housing and front lower bumper air intake."""
    hl_x0, hl_y0, hl_theta = cx + int(57.5 * sc), cy - int(2.5 * sc), math.radians(24.5)
    hl_a, hl_b_top, hl_b_bot = 6.2 * sc, 1.05 * sc, 1.45 * sc
    draw_poly_to_canvas(canvas, _generate_lens_poly(hl_x0, hl_y0, hl_a + 0.40 * sc, hl_b_top + 0.32 * sc, hl_b_bot + 0.32 * sc, hl_theta), fill_color=(max(0, body_color[0] - 85), max(0, body_color[1] - 40), max(0, body_color[2] - 40)), fill_alpha=0.75)
    draw_poly_to_canvas(canvas, _generate_lens_poly(hl_x0, hl_y0, hl_a, hl_b_top, hl_b_bot, hl_theta), fill_color=(198, 208, 218))
    in_a, in_b_top, in_b_bot = hl_a - 0.25 * sc, hl_b_top - 0.20 * sc, hl_b_bot - 0.20 * sc
    draw_poly_to_canvas(canvas, _generate_lens_poly(hl_x0, hl_y0, in_a, in_b_top, in_b_bot, hl_theta), fill_color=(220, 230, 240))

    cos_hl, sin_hl = math.cos(hl_theta), math.sin(hl_theta)
    mid_arc = [
        (hl_x0 + (in_a * math.cos(math.pi * i / 24.0)) * cos_hl - (0.05 * in_b_bot * math.sin(math.pi * i / 24.0) * (1.0 - 0.12 * math.cos(math.pi * i / 24.0))) * sin_hl,
         hl_y0 + (in_a * math.cos(math.pi * i / 24.0)) * sin_hl + (0.05 * in_b_bot * math.sin(math.pi * i / 24.0) * (1.0 - 0.12 * math.cos(math.pi * i / 24.0))) * cos_hl)
        for i in range(25)
    ]
    lower_arc = [
        (hl_x0 + (in_a * math.cos(math.pi + math.pi * i / 24.0)) * cos_hl - (-in_b_bot * math.sin(math.pi + math.pi * i / 24.0) * (1.0 - 0.12 * math.cos(math.pi + math.pi * i / 24.0))) * sin_hl,
         hl_y0 + (in_a * math.cos(math.pi + math.pi * i / 24.0)) * sin_hl + (-in_b_bot * math.sin(math.pi + math.pi * i / 24.0) * (1.0 - 0.12 * math.cos(math.pi + math.pi * i / 24.0))) * cos_hl)
        for i in range(24, -1, -1)
    ]
    upper_arc = [
        (hl_x0 + (in_a * math.cos(math.pi * i / 24.0)) * cos_hl - (-in_b_top * math.sin(math.pi * i / 24.0) * (1.0 - 0.12 * math.cos(math.pi * i / 24.0))) * sin_hl,
         hl_y0 + (in_a * math.cos(math.pi * i / 24.0)) * sin_hl + (-in_b_top * math.sin(math.pi * i / 24.0) * (1.0 - 0.12 * math.cos(math.pi * i / 24.0))) * cos_hl)
        for i in range(25)
    ]
    draw_poly_to_canvas(canvas, mid_arc[::-1] + lower_arc, fill_color=(225, 234, 244))
    draw_poly_to_canvas(canvas, upper_arc + mid_arc[::-1], fill_color=(255, 255, 255), fill_alpha=0.98)
    draw_ribbon_to_canvas(canvas, mid_arc, thickness=max(1.0, 0.50 * sc), color=(180, 194, 210), alpha=0.60)

    intake_layers = (
        ([(cx + int(57.8 * sc), cy + int(13.6 * sc)), (cx + int(62.1 * sc), cy + int(7.4 * sc)), (cx + int(64.2 * sc), cy + int(7.8 * sc)), (cx + int(62.7 * sc), cy + int(13.6 * sc))], {0: 1.4 * sc, 1: 2.2 * sc, 2: 2.0 * sc, 3: 1.2 * sc}, (max(0, body_color[0] - 90), max(0, body_color[1] - 40), max(0, body_color[2] - 40)), 0.75),
        ([(cx + int(58.2 * sc), cy + int(13.3 * sc)), (cx + int(62.2 * sc), cy + int(7.8 * sc)), (cx + int(64.0 * sc), cy + int(8.2 * sc)), (cx + int(62.4 * sc), cy + int(13.3 * sc))], {0: 1.2 * sc, 1: 2.0 * sc, 2: 1.8 * sc, 3: 1.0 * sc}, (36, 40, 48), 1.0),
        ([(cx + int(58.5 * sc), cy + int(13.0 * sc)), (cx + int(62.3 * sc), cy + int(8.1 * sc)), (cx + int(63.7 * sc), cy + int(8.5 * sc)), (cx + int(62.2 * sc), cy + int(13.0 * sc))], {0: 1.0 * sc, 1: 1.6 * sc, 2: 1.5 * sc, 3: 0.8 * sc}, (18, 20, 24), 1.0),
    )
    for raw_pts, radii, col, fa in intake_layers:
        draw_poly_to_canvas(canvas, fillet_polyline(raw_pts, radii), fill_color=col, fill_alpha=fa)
    draw_poly_to_canvas(canvas, [(cx + int(58.5 * sc), cy + int(13.0 * sc)), (cx + int(62.3 * sc), cy + int(8.1 * sc)), (cx + int(61.3 * sc), cy + int(9.4 * sc)), (cx + int(59.7 * sc), cy + int(13.0 * sc))], fill_color=(56, 64, 76), fill_alpha=0.90)


def _draw_car_taillight(canvas: skia.Canvas, chassis_path: skia.Path, cx: float, cy: float, body_color: Tuple[int, int, int], sc: float) -> None:
    """Draws the multi-layered illuminated LED taillight blade clipped to the rear quarter panel."""
    canvas.save()
    canvas.clipPath(chassis_path, doAntiAlias=True)
    tl_specs = (
        ([(cx - 65.60 * sc, cy - 3.55 * sc), (cx - 65.00 * sc, cy - 7.90 * sc), (cx - 57.40 * sc, cy - 7.50 * sc), (cx - 52.80 * sc, cy - 6.15 * sc), (cx - 54.80 * sc, cy - 4.30 * sc), (cx - 59.50 * sc, cy - 3.80 * sc)], (1.2, 1.2, 2.8, 1.8, 2.0, 2.5), (max(0, body_color[0] - 85), max(0, body_color[1] - 40), max(0, body_color[2] - 40)), 0.70),
        ([(cx - 65.30 * sc, cy - 3.75 * sc), (cx - 64.70 * sc, cy - 7.65 * sc), (cx - 57.40 * sc, cy - 7.25 * sc), (cx - 53.20 * sc, cy - 6.15 * sc), (cx - 55.00 * sc, cy - 4.50 * sc), (cx - 59.50 * sc, cy - 4.00 * sc)], (1.0, 1.0, 2.2, 1.5, 1.8, 2.2), (28, 10, 16), 1.0),
        ([(cx - 65.05 * sc, cy - 3.95 * sc), (cx - 64.50 * sc, cy - 7.40 * sc), (cx - 57.40 * sc, cy - 7.05 * sc), (cx - 53.50 * sc, cy - 6.15 * sc), (cx - 55.20 * sc, cy - 4.70 * sc), (cx - 59.50 * sc, cy - 4.20 * sc)], (0.8, 0.8, 2.0, 1.2, 1.5, 1.8), (175, 18, 28), 1.0),
        ([(cx - 64.95 * sc, cy - 5.75 * sc), (cx - 64.45 * sc, cy - 7.30 * sc), (cx - 57.40 * sc, cy - 6.95 * sc), (cx - 53.70 * sc, cy - 6.15 * sc), (cx - 57.60 * sc, cy - 5.85 * sc), (cx - 64.80 * sc, cy - 5.85 * sc)], (0.6, 0.6, 1.6, 1.0, 1.2, 0.6), (235, 36, 52), 1.0),
        ([(cx - 64.70 * sc, cy - 6.00 * sc), (cx - 64.35 * sc, cy - 7.10 * sc), (cx - 57.50 * sc, cy - 6.78 * sc), (cx - 54.20 * sc, cy - 6.15 * sc), (cx - 57.60 * sc, cy - 6.15 * sc), (cx - 64.55 * sc, cy - 6.15 * sc)], (0.4, 0.4, 1.2, 0.8, 1.0, 0.4), (255, 115, 138), 0.94),
        ([(cx - 64.55 * sc, cy - 6.22 * sc), (cx - 64.35 * sc, cy - 6.85 * sc), (cx - 57.50 * sc, cy - 6.62 * sc), (cx - 54.80 * sc, cy - 6.15 * sc), (cx - 57.60 * sc, cy - 6.25 * sc), (cx - 64.45 * sc, cy - 6.25 * sc)], (0.25, 0.25, 0.8, 0.5, 0.6, 0.25), (255, 225, 235), 0.95),
        ([(cx - 64.90 * sc, cy - 4.10 * sc), (cx - 64.80 * sc, cy - 5.45 * sc), (cx - 56.80 * sc, cy - 5.55 * sc), (cx - 55.40 * sc, cy - 4.90 * sc), (cx - 59.50 * sc, cy - 4.35 * sc)], (0.6, 0.6, 1.0, 1.0, 1.4), (246, 226, 234), 0.45),
        ([(cx - 64.35 * sc, cy - 7.20 * sc), (cx - 64.20 * sc, cy - 7.35 * sc), (cx - 57.50 * sc, cy - 7.00 * sc), (cx - 54.10 * sc, cy - 6.15 * sc), (cx - 57.40 * sc, cy - 6.85 * sc)], (0.4, 0.4, 1.2, 0.6, 1.0), (255, 242, 246), 0.78),
    )
    for raw_pts, r_vals, col, fa in tl_specs:
        draw_poly_to_canvas(canvas, fillet_polyline(raw_pts, {i: rv * sc for i, rv in enumerate(r_vals)}), fill_color=col, fill_alpha=fa)
    canvas.restore()


def record_car_body_picture(
    canvas: skia.Canvas, cx: float, cy: float, w: int, sc: float,
    geom: Dict[str, float], body_color: Tuple[int, int, int], window_color: Tuple[int, int, int],
) -> None:
    """Records the complete static shaded car body into a Skia picture canvas."""
    chassis_pts = _build_car_chassis_pts(cx, cy, sc, geom)
    chassis_path = _draw_car_shadow_and_body(canvas, cx, w, geom["ground_y"], chassis_pts, body_color, sc)
    window_pts, belt_y = _draw_car_greenhouse(canvas, cx, cy, sc, window_color)
    _draw_car_door_handle_mirror(canvas, chassis_path, window_pts, cx, cy, belt_y, geom["rocker_y"], body_color, sc)
    _draw_car_headlight_and_intake(canvas, cx, cy, body_color, sc)
    _draw_car_taillight(canvas, chassis_path, cx, cy, body_color, sc)


__all__ = ["record_car_body_picture"]
