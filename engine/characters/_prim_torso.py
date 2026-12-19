"""
Character neck, trapezius shoulder geometry, arm clearance mask, and torso primitives.
"""

import math
from typing import Any, Optional, Tuple
import skia

from engine.nodes import Node
from engine.core.surface import Surface, _parse_color
from ._geom_math import _eval_face_shape_mod, get_face_points
from ._opts import clamp_u8
from .config import CharacterConfig
from .types import BodyType, FaceShape, ShirtStyle


# True anatomical human neck proportions expressed directly as fractions of actual rendered head size
# (`head_w = 0.446 * sf * head_scale * face_width`, `head_h = 0.482 * sf * head_scale * face_height`):
#   - `w_frac` (~0.34..0.42 of head_w): full, sturdy human neck thickness
#   - `h_frac` (~0.020..0.030 of head_h): compact, natural human chin-to-collar height (never a giraffe neck!)
#   - `w_col = w_mid / 0.835`: rest shirt collar opening (`2 * 0.432 * w_col = 1.035 * w_mid`) frames the neck cleanly
_NECK_HEAD_RATIOS = {
    "athlete":           (0.388, 0.025),
    "child":             (0.338, 0.020),
    "software_engineer": (0.415, 0.025),
    "gridnum_host":      (0.415, 0.025),
    "scientist":         (0.402, 0.026),
    "dev":               (0.415, 0.025),
    "student":           (0.392, 0.026),
    "woman_leader":      (0.368, 0.030),
    "punk":              (0.385, 0.026),
    "businessman":       (0.412, 0.026),
    "gentleman":         (0.402, 0.026),
}

_FACE_JAW_FLARE = {
    FaceShape.SQUARE: 1.090,
    FaceShape.ROUND: 1.084,
    FaceShape.OVAL: 1.080,
    FaceShape.DIAMOND: 1.070,
    FaceShape.HEART: 1.064,
}


def _resolve_neck_head_ratios(cid: str, body: Any, face: Any) -> Tuple[float, float]:
    """Resolves `(w_mid / head_w, vis_neck / head_h)` human neck ratios from character id, body, and face."""
    if cid in _NECK_HEAD_RATIOS:
        return _NECK_HEAD_RATIOS[cid]
    if body == BodyType.STOCKY:
        return _NECK_HEAD_RATIOS["athlete"]
    if body == BodyType.CHILD:
        return _NECK_HEAD_RATIOS["child"]
    if body == BodyType.TALL:
        return _NECK_HEAD_RATIOS["scientist"]
    if body == BodyType.SLIM:
        return _NECK_HEAD_RATIOS["punk"] if face == FaceShape.DIAMOND else _NECK_HEAD_RATIOS["student"]
    if face in (FaceShape.SQUARE, FaceShape.HEART):
        return _NECK_HEAD_RATIOS["businessman"]
    if face == FaceShape.DIAMOND:
        return _NECK_HEAD_RATIOS["punk"]
    return (0.402, 0.026)


def get_neck_specs(sf: float, config: Optional[CharacterConfig]) -> Tuple[float, float, float, float, float]:
    """Returns `(w_mid, w_jaw, w_col, w_bot, vis_neck)` human neck dimensions locked to rendered head size."""
    cid = getattr(config, "character_id", "") if config else ""
    body = getattr(config, "body_type", BodyType.AVERAGE) if config else BodyType.AVERAGE
    face = getattr(config, "face_shape", FaceShape.OVAL) if config else FaceShape.OVAL
    bp = config.get_body_params() if (config is not None and hasattr(config, "get_body_params")) else {}
    head_sc = max(0.70, min(1.35, float(bp.get("head_scale", getattr(config, "head_scale", 0.92) if config else 0.92))))
    face_w = max(0.75, min(1.30, float(getattr(config, "face_width", 1.0) if config else 1.0)))
    face_h = max(0.75, min(1.30, float(getattr(config, "face_height", 1.0) if config else 1.0)))
    hw = 0.446 * sf * head_sc * face_w
    hh = 0.482 * sf * head_sc * face_h
    w_frac, h_frac = _resolve_neck_head_ratios(cid, body, face)
    neck_w_mul = max(0.75, min(1.30, float(getattr(config, "neck_width", 1.0)) if config else 1.0))
    neck_l_mul = max(0.75, min(1.35, float(getattr(config, "neck_length", 1.0)) if config else 1.0))
    # Soften extreme face_width sliders so neck stays anatomical on ultra-wide or narrow faces
    w_mid = w_frac * hw * (0.65 + 0.35 / face_w) * neck_w_mul
    w_jaw = w_mid * _FACE_JAW_FLARE.get(face, 1.070)
    w_col = w_mid / 0.835
    w_bot = w_mid * 1.24
    vis_neck = h_frac * hh * neck_l_mul
    return w_mid, w_jaw, w_col, w_bot, vis_neck


def _resolve_jaw_insertion_y(
    face_shape: Any, head_w: float, head_h: float, chin_ly: float, half_w_target: float,
    config: Optional[CharacterConfig] = None,
) -> Tuple[float, float]:
    """Finds `(y_jaw_join, max_safe_half_w)` in neck-local Y where the neck edge meets the sculpted head outline."""
    shape_name = face_shape.value if hasattr(face_shape, "value") else str(face_shape or "oval").lower()
    hw = max(1e-4, 0.5 * head_w)
    hh = max(1e-4, 0.5 * head_h)
    jaw_w = float(getattr(config, "jaw_width", 1.0)) if config is not None else 1.0
    jaw_a = float(getattr(config, "jaw_angle", 0.5)) if config is not None else 0.5
    chin_l = float(getattr(config, "chin_length", 1.0)) if config is not None else 1.0
    cheek_f = float(getattr(config, "cheek_fullness", 1.0)) if config is not None else 1.0
    fore_h = float(getattr(config, "forehead_height", 1.0)) if config is not None else 1.0
    head_cy = chin_ly - hh
    best_dy = 1e9
    y_join = chin_ly - hh * 0.08
    jaw_safe_hw = hw * 0.62
    for i in range(65):
        # Scan lower right jawline from near chin center (pi/2) up toward gonial angle (0.14*pi)
        theta = (0.50 - 0.36 * (i / 64.0)) * math.pi
        ct, st = math.cos(theta), math.sin(theta)
        mod, y_term = _eval_face_shape_mod(
            shape_name, st, ct,
            jaw_width=jaw_w, chin_length=chin_l, cheek_fullness=cheek_f, forehead_height=fore_h,
            jaw_angle=jaw_a,
        )
        jx = hw * ct * mod
        jy = head_cy + hh * y_term
        d = abs(jx - half_w_target)
        if d < best_dy:
            best_dy = d
            y_join = jy
        if 0.40 <= st <= 0.72:
            jaw_safe_hw = max(jaw_safe_hw, jx * 0.78)
    return y_join, min(jaw_safe_hw, hw * 0.74)


class PuppetNeck(Node):
    """Anatomical puppet neck connecting head and torso with trapezius flare and chin shadow."""

    def __init__(self, scale_factor: float, config: CharacterConfig, head_w: float, head_h: float, torso_w: float, torso_h: float, **kwargs):
        """Initialize instance state."""
        super().__init__(**kwargs)
        self.scale_factor = scale_factor
        self.config = config
        self._head_w, self._head_h = head_w, head_h
        self._torso_w, self._torso_h = torso_w, torso_h
        self._z_index = -1
        self.is_back_view = False
        self.head_yaw: float = float(getattr(config, "head_yaw", 0.0) if config else 0.0)
        self.body_yaw: float = float(getattr(config, "body_yaw", 0.0) if config else 0.0)
        self.head_pitch: float = 0.0
        self.jaw_drop: float = 0.0
        self._head_offset_local: Optional[Tuple[float, float]] = None

    def draw(self, surface: Surface, camera=None) -> None:
        """Renders the C1-smooth anatomical neck contour, cylindrical shading, side lining, and under-jaw shadow."""
        if not self.visible or self.opacity <= 0:
            return
        cx, cy, sc = self.resolve_screen_transform(surface, camera)
        sf = self.scale_factor * sc
        cfg = self.config
        w_mid, w_jaw_raw, w_col, w_bot, vis_neck = get_neck_specs(sf, cfg)
        extend_up, extend_down = 0.13 * sf, 0.12 * sf
        total_h = extend_up + extend_down
        head_yaw = max(-1.0, min(1.0, float(getattr(self, "head_yaw", getattr(cfg, "head_yaw", 0.0) if cfg else 0.0))))
        body_yaw = max(-1.0, min(1.0, float(getattr(self, "body_yaw", getattr(cfg, "body_yaw", 0.0) if cfg else 0.0))))
        jaw_drop = max(0.0, min(1.0, float(getattr(self, "jaw_drop", 0.0))))
        # Anatomical cervical twist: collarbone base follows body_yaw while upper jaw/occiput follows head_yaw
        neck_yaw_mid = 0.55 * head_yaw + 0.45 * body_yaw
        yaw_rad = head_yaw * 0.48
        y_cos, y_sin = math.cos(yaw_rad), math.sin(yaw_rad)
        body_y_sin = math.sin(body_yaw * 0.52)
        # Anatomical 3D neck alignment: neck.pos sits at the exact 3D collar socket center; base foreshortens
        # with cos(body_yaw * 0.52) to stay strictly inside the rotated 3D shirt collar opening at every yaw angle!
        neck_base_shift_x = 0.0
        neck_occ_shift_x = y_sin * w_mid * 0.055
        yaw_foreshorten_top = max(0.78, 0.25 + 0.75 * math.cos(head_yaw * 0.48))
        yaw_foreshorten_bot = max(0.76, math.cos(body_yaw * 0.52))

        is_back = getattr(self, "is_back_view", False)
        skin_base = cfg.get_skin() if (cfg and hasattr(cfg, "get_skin")) else (255, 224, 189)
        neck_def = self.color if getattr(self, "color", None) is not None else (cfg.get_neck_color() if (cfg and hasattr(cfg, "get_neck_color")) else (205, 167, 129))
        line_col = cfg.get_skin_line_color() if (cfg and hasattr(cfg, "get_skin_line_color")) else tuple(max(0, int(c * 0.72)) for c in skin_base)
        # Front neck receives under-chin shade; back neck matches natural lit skin tone without a dark cutoff
        if is_back:
            color = tuple(int(round(skin_base[k] * 0.92 + neck_def[k] * 0.08)) for k in range(3))
        else:
            color = tuple(int(round(neck_def[k] * 0.65 + skin_base[k] * 0.35)) for k in range(3))
        chin_ly, torso_ly = -vis_neck / 2.0, vis_neck / 2.0
        face_shape = getattr(cfg, "face_shape", FaceShape.OVAL) if cfg else FaceShape.OVAL
        y_jaw_join, _ = _resolve_jaw_insertion_y(
            face_shape, self._head_w * sc, self._head_h * sc, chin_ly, 0.5 * w_jaw_raw, config=cfg,
        )

        def _smootherstep(u_val: float) -> float:
            u = max(0.0, min(1.0, u_val))
            return u * u * u * (10.0 - 15.0 * u + 6.0 * u * u)

        y_twist_bot = torso_ly + 0.032 * sf
        y_twist_top = chin_ly - 0.048 * sf

        def _neck_center_x(ly_val: float) -> float:
            if ly_val >= y_twist_bot:
                return neck_base_shift_x
            t_u = _smootherstep((y_twist_bot - ly_val) / max(1e-4, y_twist_bot - y_twist_top))
            return neck_base_shift_x * (1.0 - t_u) + neck_occ_shift_x * t_u

        is_scoop = (not is_back) and (getattr(cfg, "shirt_style", ShirtStyle.T_SHIRT) if cfg else ShirtStyle.T_SHIRT) in (
            ShirtStyle.T_SHIRT, ShirtStyle.TANK_TOP,
        )
        chin_top = min(y_jaw_join - vis_neck * 0.20, -0.042 * sf)
        # Keep neck walls smoothly columned from jaw insertion cleanly down into collar entry with C2 anatomical yaw taper
        y_comp_bot = extend_down
        y_comp_top = torso_ly + 0.014 * sf

        waist_sigma = max(0.024 * sf, vis_neck * 1.10)
        waist_cy = chin_ly * 0.15

        def _neck_half_w(ly_val: float) -> float:
            twist_t = _smootherstep((y_twist_bot - ly_val) / max(1e-4, y_twist_bot - y_twist_top)) if ly_val < y_twist_bot else 0.0
            hw_scale = yaw_foreshorten_bot * (1.0 - twist_t) + yaw_foreshorten_top * twist_t
            # Ultra-subtle C2 anatomical neck curvature (0.985x at mid-neck -> sturdy human column, never pinched!)
            taper_k = 1.0 - 0.015 * math.exp(-((ly_val - waist_cy) / waist_sigma) ** 2)
            base_w = w_mid * hw_scale * taper_k
            if ly_val >= y_comp_top:
                s_c = _smootherstep((ly_val - y_comp_top) / max(1e-4, y_comp_bot - y_comp_top))
                return 0.5 * (base_w + (w_bot * yaw_foreshorten_bot - base_w) * s_c)
            return 0.5 * base_w

        def _neck_edge_offsets(ly_val: float) -> Tuple[float, float]:
            """Returns `(dx_left, dx_right)` asymmetric 3D SCM/throat edge modulation under yaw."""
            t_up = _smootherstep((y_twist_bot - ly_val) / max(1e-4, y_twist_bot - y_twist_top)) if ly_val < y_twist_bot else 0.0
            eff_sin = body_y_sin * (1.0 - t_up) + y_sin * t_up
            if abs(eff_sin) <= 1e-4:
                return 0.0, 0.0
            # Near (occipital/SCM) side flares smoothly toward mastoid; far throat tucks subtly toward spine
            blend_e = 0.35 + 0.65 * t_up
            far_tuck = -eff_sin * w_mid * 0.028 * blend_e
            near_scm = -eff_sin * w_mid * 0.014 * blend_e
            if eff_sin < 0.0:
                return far_tuck, near_scm
            return near_scm, far_tuck

        left_pts, right_pts = [], []
        n_samp = 160
        for i in range(n_samp + 1):
            ly = -extend_up + (i / float(n_samp)) * total_h
            ncx = _neck_center_x(ly)
            nhw = _neck_half_w(ly)
            dx_l, dx_r = _neck_edge_offsets(ly)
            left_pts.append((ncx - nhw + dx_l, ly))
            right_pts.append((ncx + nhw + dx_r, ly))

        poly = left_pts + list(reversed(right_pts))
        path = skia.Path()
        path.moveTo(float(poly[0][0]), float(poly[0][1]))
        for p in poly[1:]:
            path.lineTo(float(p[0]), float(p[1]))
        path.close()

        canvas = surface.canvas if hasattr(surface, "canvas") else surface
        eff_a = self.opacity / 255.0
        canvas.save()
        canvas.translate(float(cx), float(cy))
        if abs(self.rotation) > 0.01:
            canvas.rotate(self.rotation)
        canvas.drawPath(path, skia.Paint(Color=_parse_color(color, eff_a), Style=skia.Paint.kFill_Style, AntiAlias=True))

        if vis_neck >= 0.0:
            canvas.save()
            canvas.clipPath(path, doAntiAlias=True)
            sh_side = tuple(max(0, int(round(line_col[k] * 0.80))) for k in range(3))
            ang_nk = math.radians(float(getattr(cfg, "light_angle", -42.0) if cfg else -42.0))
            vx_nk, vy_nk, vz_nk = math.cos(ang_nk) * 0.72, math.sin(ang_nk) * 0.68, 0.78
            inv_nk = 1.0 / max(1e-6, math.sqrt(vx_nk * vx_nk + vy_nk * vy_nk + vz_nk * vz_nk))
            lx_nk, lz_nk = vx_nk * inv_nk, vz_nk * inv_nk
            # Fixed studio key light keeps cylindrical neck highlight locked coherently with face dome & 3D suit
            hi_pos = max(0.30, min(0.70, 0.50 + lx_nk * (0.18 if is_back else 0.26)))
            side_a1 = int(round((14 if is_back else 28) * eff_a))
            side_a2 = int(round((18 if is_back else 34) * eff_a))
            mid_shift_x = 0.5 * (neck_base_shift_x + neck_occ_shift_x)
            cyl_neck = skia.GradientShader.MakeLinear(
                points=[skia.Point(float(mid_shift_x - w_col * 0.54), 0.0), skia.Point(float(mid_shift_x + w_col * 0.54), 0.0)],
                colors=[
                    _parse_color((*sh_side, side_a1)),
                    _parse_color((255, 248, 240, int(round((16 if is_back else 24) * eff_a)))),
                    _parse_color((*sh_side, side_a2)),
                ],
                positions=[0.0, hi_pos, 1.0],
            )
            canvas.drawPath(path, skia.Paint(Shader=cyl_neck, AntiAlias=True))
            if is_back:
                # Subtle hairline ambient shadow fading smoothly down the nape without a clipped rect edge
                nape_sh = skia.GradientShader.MakeLinear(
                    points=[skia.Point(0.0, float(chin_ly - vis_neck * 0.05)), skia.Point(0.0, float(chin_ly + vis_neck * 0.55))],
                    colors=[_parse_color((*sh_side, int(round(8 * eff_a)))), _parse_color((*sh_side, 0))],
                    positions=[0.0, 1.0],
                )
                canvas.drawPath(path, skia.Paint(Shader=nape_sh, AntiAlias=True))
            else:
                # Subtle suprasternal hollow ambient tint tracking rotated anterior throat notch
                hollow_x = float(body_y_sin * w_mid * 0.14)
                hollow_sh = skia.GradientShader.MakeRadial(
                    center=skia.Point(hollow_x, float(torso_ly + vis_neck * 0.08)),
                    radius=float(max(3.0, w_mid * 0.28)),
                    colors=[_parse_color((*sh_side, int(round(16 * eff_a)))), _parse_color((*sh_side, 0))],
                    positions=[0.0, 1.0],
                )
                canvas.drawCircle(hollow_x, float(torso_ly + vis_neck * 0.08), float(max(3.0, w_mid * 0.28)), skia.Paint(Shader=hollow_sh, AntiAlias=True))
                # True 3D cast submental & mandibular shadow projected directly from the rotated head/jawline silhouette
                head_w_px = float(self._head_w * sc)
                head_h_px = float(self._head_h * sc)
                jaw_rel = getattr(self, "_head_offset_local", None)
                if jaw_rel is not None:
                    h_cx_loc = float(jaw_rel[0]) * sc
                    h_cy_loc = float(jaw_rel[1]) * sc
                else:
                    _, chin_y_term = _eval_face_shape_mod(
                        face_shape.value if hasattr(face_shape, "value") else str(face_shape or "oval").lower(),
                        1.0,
                        0.0,
                        jaw_width=float(getattr(cfg, "jaw_width", 1.0) if cfg else 1.0),
                        chin_length=float(getattr(cfg, "chin_length", 1.0) if cfg else 1.0),
                        cheek_fullness=float(getattr(cfg, "cheek_fullness", 1.0) if cfg else 1.0),
                        forehead_height=float(getattr(cfg, "forehead_height", 1.0) if cfg else 1.0),
                    )
                    h_cx_loc = 0.0
                    h_cy_loc = chin_ly - head_h_px * 0.50 * max(0.85, float(chin_y_term))

                face_pts_sh = get_face_points(
                    face_shape, 0.0, 0.0, head_w_px, head_h_px,
                    jaw_drop=jaw_drop, yaw=head_yaw, config=cfg,
                )
                face_sh_path = skia.Path()
                face_sh_path.moveTo(float(face_pts_sh[0][0]), float(face_pts_sh[0][1]))
                for pt_f in face_pts_sh[1:]:
                    face_sh_path.lineTo(float(pt_f[0]), float(pt_f[1]))
                face_sh_path.close()

                head_yaw = max(-1.0, min(1.0, float(getattr(self, "head_yaw", getattr(cfg, "head_yaw", 0.0) if cfg else 0.0))))
                head_pitch = max(-0.5, min(0.5, float(getattr(self, "head_pitch", 0.0))))
                pitch_mul = 1.0 + 0.28 * head_pitch
                # C-infinity continuous directional cast shadow from jaw onto neck along (-lx/lz)
                cast_dx_scr = -(lx_nk / lz_nk) * sf * 0.011 * y_cos
                cast_dy_soft = max(2.8, sf * (0.023 + 0.009 * jaw_drop) * pitch_mul)
                cast_dy_tight = max(1.2, sf * (0.0080 + 0.0038 * jaw_drop) * pitch_mul)
                head_rel_rot = float(getattr(self, "_head_rel_rot", 0.0))
                tot_rad = math.radians(float(self.rotation) + head_rel_rot)
                tr_c, tr_s = math.cos(tot_rad), math.sin(tot_rad)
                # Inverse-rotate screen-space cast direction into tilted head coordinates so head tilts don't skew shadow side
                soft_dx = cast_dx_scr * tr_c + (cast_dy_soft * 0.62) * tr_s
                soft_dy = -cast_dx_scr * tr_s + (cast_dy_soft * 0.62) * tr_c
                tight_dx = (cast_dx_scr * 0.45) * tr_c + cast_dy_tight * tr_s
                tight_dy = -(cast_dx_scr * 0.45) * tr_s + cast_dy_tight * tr_c
                pitch_a_mul = max(0.75, min(1.25, 1.0 + 0.18 * head_pitch))

                # Rich warm under-chin umber shadow tone tuned to skin luminance
                r_s, g_s, b_s = int(skin_base[0]), int(skin_base[1]), int(skin_base[2])
                jaw_sh_rgb = (max(0, int(r_s * 0.66)), max(0, int(g_s * 0.52)), max(0, int(b_s * 0.44)))

                canvas.save()
                canvas.translate(float(h_cx_loc), float(h_cy_loc))
                if abs(head_rel_rot) > 0.05:
                    canvas.rotate(head_rel_rot)

                # Layer 1: Broad directional cast shadow descending smoothly down the neck beneath jaw & chin
                y_sh_top = float(chin_ly - h_cy_loc - sf * 0.025)
                y_sh_bot = float(chin_ly - h_cy_loc + cast_dy_soft + sf * 0.025)
                neck_cast_grad = skia.GradientShader.MakeLinear(
                    points=[skia.Point(0.0, y_sh_top), skia.Point(0.0, y_sh_bot)],
                    colors=[
                        _parse_color((*jaw_sh_rgb, clamp_u8(62 * pitch_a_mul * eff_a))),
                        _parse_color((*jaw_sh_rgb, clamp_u8(36 * pitch_a_mul * eff_a))),
                        _parse_color((*jaw_sh_rgb, 0)),
                    ],
                    positions=[0.0, 0.48, 1.0],
                )
                canvas.save()
                canvas.translate(float(soft_dx), float(soft_dy))
                canvas.drawPath(
                    face_sh_path,
                    skia.Paint(
                        Shader=neck_cast_grad,
                        MaskFilter=skia.MaskFilter.MakeBlur(skia.kNormal_BlurStyle, float(max(1.5, sf * 0.010))),
                        AntiAlias=True,
                    ),
                )
                canvas.restore()

                # Layer 2: Crisp ambient occlusion crease directly hugging the curved jawline & chin rim
                canvas.save()
                canvas.translate(float(tight_dx), float(tight_dy))
                canvas.drawPath(
                    face_sh_path,
                    skia.Paint(
                        Color=_parse_color((*jaw_sh_rgb, clamp_u8(64 * pitch_a_mul * eff_a))),
                        MaskFilter=skia.MaskFilter.MakeBlur(skia.kNormal_BlurStyle, float(max(0.75, sf * 0.0042))),
                        AntiAlias=True,
                    ),
                )
                canvas.restore()
                canvas.restore()
            canvas.restore()

            # Smooth tapered neck side contour lining (SKIN_TRIADS['line']) fading naturally above chin and into collar
            has_border = bool(getattr(cfg, "face_border", False)) if cfg else False
            custom_bc = getattr(cfg, "face_border_color", None) if cfg else None
            border_rgb = custom_bc[:3] if (has_border and custom_bc) else line_col[:3]
            sw_base = max(0.65, self._head_w * sc * 0.0074 * (getattr(cfg, "face_border_width", 1.0) if (has_border and cfg) else 0.90))
            peak_a = int(round((176 if has_border else (96 if is_back else 104)) * eff_a))
            y_line_top = chin_top - vis_neck * 0.25
            y_line_bot = torso_ly + (extend_down * 0.25 if is_scoop else 0.018 * sf)
            for side_pts in (left_pts, right_pts):
                vis_pts = [pt for pt in side_pts if y_line_top <= pt[1] <= y_line_bot]
                if len(vis_pts) < 4:
                    continue
                p_side = skia.Path()
                p_side.moveTo(float(vis_pts[0][0]), float(vis_pts[0][1]))
                for idx_s in range(1, len(vis_pts) - 1):
                    p_side.quadTo(
                        float(vis_pts[idx_s][0]), float(vis_pts[idx_s][1]),
                        float(0.5 * (vis_pts[idx_s][0] + vis_pts[idx_s + 1][0])),
                        float(0.5 * (vis_pts[idx_s][1] + vis_pts[idx_s + 1][1])),
                    )
                p_side.lineTo(float(vis_pts[-1][0]), float(vis_pts[-1][1]))
                bot_fade_a = int(round(peak_a * 0.30)) if is_scoop else 0
                side_grad = skia.GradientShader.MakeLinear(
                    points=[skia.Point(0.0, float(vis_pts[0][1])), skia.Point(0.0, float(vis_pts[-1][1]))],
                    colors=[
                        _parse_color((*border_rgb, 0)),
                        _parse_color((*border_rgb, peak_a)),
                        _parse_color((*border_rgb, int(round(peak_a * (0.95 if is_scoop else 0.72))))),
                        _parse_color((*border_rgb, bot_fade_a)),
                    ],
                    positions=[0.0, 0.20, 0.64, 1.0],
                )
                canvas.drawPath(
                    p_side,
                    skia.Paint(
                        Shader=side_grad,
                        Style=skia.Paint.kStroke_Style,
                        StrokeWidth=float(sw_base),
                        StrokeCap=skia.Paint.kRound_Cap,
                        StrokeJoin=skia.Paint.kRound_Join,
                        AntiAlias=True,
                    ),
                )
        canvas.restore()


_SHOULDER_CID_SPECS = {
    "athlete": (0.042, 0.22, 0.420, 0.92, 0.98, 0.05, 0.04, 0.024),
    "child": (0.025, 0.20, 0.398, 0.96, 1.00, 0.06, 0.0, 0.015),
    "woman_leader": (0.036, 0.20, 0.402, 0.91, 1.00, 0.05, 0.03, 0.025),
    "software_engineer": (0.036, 0.205, 0.410, 0.95, 1.00, 0.05, 0.03, 0.024),
    "scientist": (0.036, 0.205, 0.408, 0.93, 0.99, 0.05, 0.03, 0.025),
}


def _resolve_shoulder_ratios(cid: str, body: Any) -> Tuple[float, ...]:
    """Resolves dimensionless shoulder and torso ratios for an archetype."""
    if cid in _SHOULDER_CID_SPECS:
        return _SHOULDER_CID_SPECS[cid]
    if body == BodyType.STOCKY:
        return _SHOULDER_CID_SPECS["athlete"]
    if body == BodyType.CHILD:
        return _SHOULDER_CID_SPECS["child"]
    if body == BodyType.SLIM and cid != "punk":
        return _SHOULDER_CID_SPECS["woman_leader"]
    if body == BodyType.TALL:
        return _SHOULDER_CID_SPECS["scientist"]
    return (0.038, 0.21, 0.408, 0.93, 0.99, 0.05, 0.03, 0.025)


def _get_shoulder_specs(w: float, h: float, cr: float = 0.0, config: Optional[CharacterConfig] = None) -> Tuple[float, ...]:
    """Returns shared shoulder slope and torso silhouette ratios across renderers and kinematics."""
    cid = getattr(config, "character_id", "") if config else ""
    body = getattr(config, "body_type", None) if config else None
    sd, nh, sx, wr, hr, rb, tc, ha = _resolve_shoulder_ratios(cid, body)
    if config is not None:
        sh_mul = max(0.75, min(1.35, float(getattr(config, "shoulder_width", 1.0))))
        w_mul = max(0.70, min(1.35, float(getattr(config, "waist_width", 1.0))))
        h_mul = max(0.75, min(1.35, float(getattr(config, "hip_width", 1.0))))
        sx = sx * sh_mul
        if abs(w_mul - 1.0) > 1e-5 or abs(sh_mul - 1.0) > 1e-5:
            wr = max(0.62, min(1.22, wr * (w_mul / sh_mul)))
        if abs(h_mul - 1.0) > 1e-5 or abs(sh_mul - 1.0) > 1e-5:
            hr = max(0.68, min(1.25, hr * (h_mul / sh_mul)))
    return sd * h, nh * w, sx * w, wr, hr, max(cr, rb * w), tc, ha * h


def _side_shoulder_compression(
    slope_drop: float, h: float, sh_x: float, waist_x: float, comp: float,
) -> Tuple[float, float, float, float]:
    """Computes compressed `(sh_x_eff, y_sh_eff, upper_flank_x, trap_arch)` when an arm lifts."""
    c = max(0.0, min(1.0, float(comp)))
    y0 = -h * 0.5
    sh_x_eff = sh_x * (1.0 - 0.085 * c)
    y_sh_eff = y0 + slope_drop - (0.048 * h * c)
    # Upper-flank tuck pinches the armhole slightly while keeping lower waist intact
    upper_flank_x = sh_x_eff * (0.97 - 0.045 * c)
    trap_arch = 0.045 * c
    return sh_x_eff, y_sh_eff, upper_flank_x, trap_arch


def _append_torso_contour_sides(
    path: skia.Path, w: float, h: float, specs: Tuple[float, ...], is_hoodie: bool,
    sh_lift_l: float = 0.0, sh_lift_r: float = 0.0,
    spine_bend: float = 0.0, pelvis_tilt: float = 0.0,
    is_tailored: bool = False,
) -> None:
    """Populates symmetric or spline-bent/shoulder-compressed trapezius, chest flank, and hem curves."""
    slope_drop, neck_half, sh_x, waist_ratio, hem_ratio, r_bot, trap_curve, hem_arc = specs
    y0, y1 = -h * 0.5, h * 0.5
    waist_x = sh_x * waist_ratio
    sh_x_r, y_sh_r, up_x_r, arch_r = _side_shoulder_compression(slope_drop, h, sh_x, waist_x, sh_lift_r)
    sh_x_l, y_sh_l, up_x_l, arch_l = _side_shoulder_compression(slope_drop, h, sh_x, waist_x, sh_lift_l)
    sd_r, sd_l = y_sh_r - y0, y_sh_l - y0

    sb = max(-0.24, min(0.24, float(spine_bend)))
    wx_off = sb * w * 0.52
    hx_off = sb * w
    pt_dy = max(-h * 0.06, min(h * 0.06, sh_x * math.sin(math.radians(float(pelvis_tilt))) * 0.5))

    if is_hoodie:
        hip_x = sh_x * max(hem_ratio, 0.90)
        band_h = max(4.0, h * 0.095)
        y_seam, y_waist, band_x = y1 - band_h, y0 + h * 0.58, hip_x * 0.984
        r_bot = min(w * 0.030, band_h * 0.42, band_x * 0.35)
        hem_x = band_x
    elif is_tailored:
        hem_x = sh_x * hem_ratio
        y_waist = y0 + h * 0.62
        r_bot = min(w * 0.018, hem_x * 0.25, h * 0.06)
        hem_arc = min(hem_arc, h * 0.006)
        hip_x = y_seam = band_h = band_x = 0.0
    else:
        hem_x = sh_x * hem_ratio
        y_waist = y0 + h * 0.62
        r_bot = min(r_bot, hem_x * 0.4, h * 0.15)
        hip_x = y_seam = band_h = band_x = 0.0

    y1_r, y1_l = y1 + pt_dy, y1 - pt_dy
    y_bot_turn_r, y_bot_turn_l = y1_r - r_bot, y1_l - r_bot
    dx_trap_r = max(1e-4, sh_x_r - neck_half)
    dx_trap_l = max(1e-4, sh_x_l - neck_half)
    k = 0.55228475
    path.moveTo(-neck_half, y0)
    path.lineTo(neck_half, y0)
    if trap_curve > 0.01 or arch_r > 0.002:
        tc_r = trap_curve + arch_r
        path.cubicTo(
            neck_half + dx_trap_r * 0.35, y0 + sd_r * (0.15 - tc_r) - h * arch_r * 0.25,
            neck_half + dx_trap_r * 0.75, y0 + sd_r * (0.65 - arch_r * 1.4),
            sh_x_r, y_sh_r,
        )
    else:
        path.lineTo(sh_x_r, y_sh_r)

    if is_hoodie:
        sx_off = sb * w * 0.85
        path.cubicTo(up_x_r + wx_off * 0.35, y_sh_r + h * 0.17, waist_x * 1.02 + wx_off, y_waist - h * 0.11, waist_x + wx_off, y_waist)
        path.cubicTo(waist_x * 0.99 + wx_off, y_waist + h * 0.12, hip_x + sx_off, y_seam - h * 0.08 + pt_dy * 0.7, hip_x + sx_off, y_seam + pt_dy * 0.7)
        path.cubicTo(hip_x + sx_off, y_seam + band_h * 0.35 + pt_dy * 0.85, band_x + hx_off, y_seam + band_h * 0.55 + pt_dy, band_x + hx_off, y_bot_turn_r)
    else:
        path.cubicTo(up_x_r + wx_off * 0.35, y_sh_r + h * 0.18, waist_x * 1.02 + wx_off, y_waist - h * 0.12, waist_x + wx_off, y_waist)
        path.cubicTo(waist_x * 0.98 + wx_off, y_waist + h * 0.12, hem_x + hx_off, y_bot_turn_r - h * 0.06, hem_x + hx_off, y_bot_turn_r)

    path.cubicTo(hem_x + hx_off, y_bot_turn_r + k * r_bot, hem_x + hx_off - (1.0 - k) * r_bot, y1_r, hem_x + hx_off - r_bot, y1_r)
    if hem_arc > 0.5:
        path.quadTo(hx_off, y1 + hem_arc, -hem_x + hx_off + r_bot, y1_l)
    else:
        path.lineTo(-hem_x + hx_off + r_bot, y1_l)
    path.cubicTo(-hem_x + hx_off + (1.0 - k) * r_bot, y1_l, -hem_x + hx_off, y_bot_turn_l + k * r_bot, -hem_x + hx_off, y_bot_turn_l)

    if is_hoodie:
        sx_off = sb * w * 0.85
        path.cubicTo(-band_x + hx_off, y_seam + band_h * 0.55 - pt_dy, -hip_x + sx_off, y_seam + band_h * 0.35 - pt_dy * 0.85, -hip_x + sx_off, y_seam - pt_dy * 0.7)
        path.cubicTo(-hip_x + sx_off, y_seam - h * 0.08 - pt_dy * 0.7, -waist_x * 0.99 + wx_off, y_waist + h * 0.12, -waist_x + wx_off, y_waist)
        path.cubicTo(-waist_x * 1.02 + wx_off, y_waist - h * 0.11, -up_x_l + wx_off * 0.35, y_sh_l + h * 0.17, -sh_x_l, y_sh_l)
    else:
        path.cubicTo(-hem_x + hx_off, y_bot_turn_l - h * 0.06, -waist_x * 0.98 + wx_off, y_waist + h * 0.12, -waist_x + wx_off, y_waist)
        path.cubicTo(-waist_x * 1.02 + wx_off, y_waist - h * 0.12, -up_x_l + wx_off * 0.35, y_sh_l + h * 0.18, -sh_x_l, y_sh_l)

    if trap_curve > 0.01 or arch_l > 0.002:
        tc_l = trap_curve + arch_l
        path.cubicTo(
            -sh_x_l + dx_trap_l * 0.25, y0 + sd_l * (0.65 - arch_l * 1.4),
            -neck_half - dx_trap_l * 0.35, y0 + sd_l * (0.15 - tc_l) - h * arch_l * 0.25,
            -neck_half, y0,
        )
    else:
        path.lineTo(-neck_half, y0)
    path.close()


def get_torso_path(
    cx: float, cy: float, w: float, h: float, cr: float = 0.0, config: Optional[CharacterConfig] = None,
    sh_lift_l: float = 0.0, sh_lift_r: float = 0.0,
    spine_bend: float = 0.0, pelvis_tilt: float = 0.0,
) -> skia.Path:
    """Constructs a tailored garment/torso silhouette centered at `(cx, cy)`."""
    specs = _get_shoulder_specs(w, h, cr, config)
    style = getattr(config, "shirt_style", None) if config is not None else None
    is_hoodie = style == ShirtStyle.HOODIE
    is_tailored = style in (ShirtStyle.SUIT, ShirtStyle.DRESS_SHIRT)
    path = skia.Path()
    _append_torso_contour_sides(
        path, w, h, specs, is_hoodie=is_hoodie,
        sh_lift_l=sh_lift_l, sh_lift_r=sh_lift_r,
        spine_bend=spine_bend, pelvis_tilt=pelvis_tilt,
        is_tailored=is_tailored,
    )
    if cx != 0.0 or cy != 0.0:
        path.offset(cx, cy)
    return path


def get_shoulder_slope_y(dx: float, w: float, h: float, config: Optional[CharacterConfig] = None) -> float:
    """Returns downward vertical drop from `top_y` along the shoulder contour at horizontal offset `dx`."""
    slope_drop, neck_half, sh_x, _, _, _, trap_curve, _ = _get_shoulder_specs(w, h, 0.0, config)
    adx = abs(dx)
    if adx <= neck_half:
        return 0.0
    if adx >= sh_x:
        return slope_drop
    u = (adx - neck_half) / max(1e-4, sh_x - neck_half)
    return slope_drop * (u * 0.7 + u * u * 0.3) if trap_curve > 0.01 else slope_drop * u


def get_arm_clearance_mask(cx: float, cy: float, w: float, h: float, config: Optional[CharacterConfig] = None) -> skia.Path:
    """Builds a ceiling clearance clip path below the shoulder slope for behind-arm passes."""
    slope_drop, neck_half, sh_x, _, _, _, trap_curve, _ = _get_shoulder_specs(w, h, 0.0, config)
    y0, w_top_half = -h * 0.5, w * 0.5
    x_sh = sh_x
    r_sh = max(1.0, min(w * 0.045, w_top_half - x_sh) if w_top_half > x_sh else w * 0.045)
    x_outer = x_sh + r_sh
    y_sh = y0 + slope_drop
    dx_trap, k, big_pad = max(1e-4, x_sh - neck_half), 0.55228475, max(w * 5.0, h * 5.0)
    path = skia.Path()
    path.moveTo(-big_pad, big_pad)
    path.lineTo(big_pad, big_pad)
    path.lineTo(big_pad, y_sh + r_sh)
    path.lineTo(x_outer, y_sh + r_sh)
    path.cubicTo(x_outer, y_sh + (1.0 - k) * r_sh, x_sh + k * r_sh, y_sh, x_sh, y_sh)
    if trap_curve > 0.01:
        path.cubicTo(neck_half + dx_trap * 0.75, y0 + slope_drop * 0.65, neck_half + dx_trap * 0.35, y0 + slope_drop * (0.15 - trap_curve), neck_half, y0)
    else:
        path.lineTo(neck_half, y0)
    path.lineTo(-neck_half, y0)
    if trap_curve > 0.01:
        path.cubicTo(-neck_half - dx_trap * 0.35, y0 + slope_drop * (0.15 - trap_curve), -neck_half - dx_trap * 0.75, y0 + slope_drop * 0.65, -x_sh, y_sh)
    else:
        path.lineTo(-x_sh, y_sh)
    path.cubicTo(-x_sh - k * r_sh, y_sh, -x_outer, y_sh + (1.0 - k) * r_sh, -x_outer, y_sh + r_sh)
    path.lineTo(-big_pad, y_sh + r_sh)
    path.close()
    if cx != 0.0 or cy != 0.0:
        path.offset(cx, cy)
    return path


class PuppetTorso(Node):
    """Volumetric garment torso primitive with 2.5D studio key/rim cylindrical lighting."""

    def __init__(self, width: float, height: float, border_radius: float = 0.0, color: Tuple[int, int, int] = (50, 100, 200), config: Optional[CharacterConfig] = None, **kwargs):
        """Initialize instance state."""
        super().__init__(**kwargs)
        self.width, self.height, self.border_radius = width, height, border_radius
        self.color, self.config = color, config
        self.body_yaw: float = float(getattr(config, "body_yaw", 0.0) if config else 0.0)
        self.sh_lift_l: float = 0.0
        self.sh_lift_r: float = 0.0
        self.spine_bend: float = 0.0
        self.pelvis_tilt: float = 0.0

    def _effective_width(self) -> float:
        yaw = max(-1.0, min(1.0, float(getattr(self, "body_yaw", 0.0))))
        return self.width * math.cos(yaw * 0.52)

    def get_width(self) -> float:
        """Returns scaled logical torso width."""
        return self._effective_width() * self.scale

    def get_height(self) -> float:
        """Returns scaled logical torso height."""
        return self.height * self.scale

    def get_path(self, sc: float = 1.0) -> skia.Path:
        """Returns the centered torso `skia.Path` scaled by `sc`."""
        w, h = max(2.0, self._effective_width() * sc), max(2.0, self.height * sc)
        return get_torso_path(
            0.0, 0.0, w, h, max(0.0, min(self.border_radius * sc, w * 0.5, h * 0.5)),
            self.config, sh_lift_l=self.sh_lift_l, sh_lift_r=self.sh_lift_r,
            spine_bend=self.spine_bend, pelvis_tilt=self.pelvis_tilt,
        )

    def draw(self, surface: Surface, camera=None, render_pose: Optional[Tuple[float, float, float, float]] = None) -> None:
        """Renders the 2.5D shaded torso silhouette onto `surface`."""
        if not self.visible or self.opacity <= 0:
            return
        if render_pose is not None:
            cx, cy, sc, rot_deg = render_pose
        else:
            cx, cy, sc = self.resolve_screen_transform(surface, camera)
            rot_deg = self.rotation
        w, h = max(2.0, self._effective_width() * sc), max(2.0, self.height * sc)
        cr = max(0.0, min(self.border_radius * sc, w * 0.5, h * 0.5))
        path = get_torso_path(
            0.0, 0.0, w, h, cr, self.config, sh_lift_l=self.sh_lift_l, sh_lift_r=self.sh_lift_r,
            spine_bend=self.spine_bend, pelvis_tilt=self.pelvis_tilt,
        )
        canvas = surface.canvas if hasattr(surface, "canvas") else surface
        canvas.save()
        canvas.translate(float(cx), float(cy))
        if abs(rot_deg) > 0.01:
            canvas.rotate(rot_deg)
        eff_a = self.opacity / 255.0
        canvas.drawPath(path, skia.Paint(Color=_parse_color(self.color, eff_a), Style=skia.Paint.kFill_Style, AntiAlias=True))

        if eff_a > 0.01:
            canvas.save()
            canvas.clipPath(path, doAntiAlias=True)
            cfg = getattr(self, "config", None)
            use_25d = True if cfg is None else getattr(cfg, "enable_25d", True)
            depth = float(getattr(cfg, "depth_intensity", 1.0) if cfg else 1.0)
            flank_w, top_y, bot_y = w * 0.46, -h * 0.5, h * 0.5
            if use_25d and depth > 0.01:
                kx = math.cos(math.radians(float(getattr(cfg, "light_angle", -42.0) if cfg else -42.0)))
                lit_left = kx < 0.0
                # Smooth 5-stop cylindrical lighting across full [-w*0.54, +w*0.54] span without harsh edge stripes
                x_start = -w * 0.54 if lit_left else w * 0.54
                x_end = w * 0.54 if lit_left else -w * 0.54
                cyl_sh = skia.GradientShader.MakeLinear(
                    points=[skia.Point(float(x_start), 0.0), skia.Point(float(x_end), 0.0)],
                    colors=[
                        _parse_color((255, 250, 244, clamp_u8(14 * depth * eff_a))),
                        _parse_color((255, 250, 244, clamp_u8(22 * depth * eff_a))),
                        _parse_color((0, 0, 0, 0)),
                        _parse_color((8, 10, 22, clamp_u8(34 * depth * eff_a))),
                        _parse_color((140, 165, 200, clamp_u8(8 * depth * eff_a))),
                    ],
                    positions=[0.0, 0.24, 0.56, 0.88, 1.0],
                )
                canvas.drawPath(path, skia.Paint(Shader=cyl_sh, AntiAlias=True))
            else:
                for p_a, p_b, rect in (
                    ((-flank_w, 0.0), (-flank_w + w * 0.22, 0.0), skia.Rect.MakeLTRB(-w, -h, 0.0, h)),
                    ((flank_w, 0.0), (flank_w - w * 0.22, 0.0), skia.Rect.MakeLTRB(0.0, -h, w, h)),
                ):
                    canvas.drawRect(rect, skia.Paint(Shader=skia.GradientShader.MakeLinear(points=[skia.Point(*p_a), skia.Point(*p_b)], colors=[_parse_color((0, 0, 0, int(round(24 * eff_a)))), _parse_color((0, 0, 0, 0))], positions=[0.0, 1.0]), AntiAlias=True))

            # Soft elliptical neck/collar ambient shadow aligned with chest neck entry under body_yaw
            neck_rx = max(4.0, w * 0.24)
            neck_ry = max(4.0, h * 0.12)
            b_yaw = max(-1.0, min(1.0, float(getattr(self, "body_yaw", 0.0))))
            collar_ao_x = float(w * 0.108 * math.sin(b_yaw * 0.52))
            canvas.save()
            canvas.translate(collar_ao_x, float(top_y + neck_ry * 0.12))
            canvas.scale(1.0, float(neck_ry / neck_rx))
            neck_grad = skia.GradientShader.MakeRadial(
                center=skia.Point(0.0, 0.0),
                radius=float(neck_rx),
                colors=[_parse_color((8, 10, 22, clamp_u8(30 * depth * eff_a))), _parse_color((8, 10, 22, 0))],
                positions=[0.0, 1.0],
            )
            canvas.drawCircle(0.0, 0.0, float(neck_rx), skia.Paint(Shader=neck_grad, AntiAlias=True))
            canvas.restore()

            is_hoodie_style = cfg is not None and getattr(cfg, "shirt_style", None) == ShirtStyle.HOODIE
            if not is_hoodie_style:
                canvas.drawRect(skia.Rect.MakeLTRB(-w, bot_y - h * 0.09, w, bot_y + 20), skia.Paint(Shader=skia.GradientShader.MakeLinear(points=[skia.Point(0.0, bot_y - h * 0.07), skia.Point(0.0, bot_y + 10)], colors=[_parse_color((0, 0, 0, 0)), _parse_color((8, 10, 22, int(round(24 * eff_a))))], positions=[0.0, 1.0]), AntiAlias=True))

            # Render delicate deltoid/shoulder fabric compression folds when arms elevate
            specs_c = _get_shoulder_specs(w, h, cr, cfg)
            sh_xc = specs_c[2]
            y_sh_base = top_y + specs_c[0]
            for side_sign, comp_v in ((-1.0, float(getattr(self, "sh_lift_l", 0.0))), (1.0, float(getattr(self, "sh_lift_r", 0.0)))):
                c = max(0.0, min(1.0, comp_v))
                if c <= 0.05:
                    continue
                sh_e = sh_xc * (1.0 - 0.085 * c) * side_sign
                y_e = y_sh_base - 0.048 * h * c
                for f_idx, (dy0, dx1, dy1, a_mul) in enumerate((
                    (0.06 * h, -side_sign * w * 0.17, 0.11 * h, 38.0),
                    (0.13 * h, -side_sign * w * 0.12, 0.08 * h, 26.0),
                )):
                    fold_p = skia.Path()
                    fold_p.moveTo(float(sh_e * 0.96), float(y_e + dy0))
                    fold_p.quadTo(
                        float(sh_e * 0.96 + dx1 * 0.55), float(y_e + dy0 + dy1 * 0.65),
                        float(sh_e * 0.96 + dx1), float(y_e + dy0 + dy1 * 0.35),
                    )
                    f_a = clamp_u8(a_mul * c * depth * eff_a)
                    canvas.drawPath(
                        fold_p,
                        skia.Paint(
                            Color=_parse_color((8, 12, 24, f_a)),
                            Style=skia.Paint.kStroke_Style,
                            StrokeWidth=max(1.0, float(w * (0.011 - 0.003 * f_idx))),
                            StrokeCap=skia.Paint.kRound_Cap,
                            MaskFilter=skia.MaskFilter.MakeBlur(skia.kNormal_BlurStyle, max(0.6, float(w * 0.008))),
                            AntiAlias=True,
                        ),
                    )
            canvas.restore()
        canvas.restore()


__all__ = [
    "PuppetNeck",
    "PuppetTorso",
    "_get_shoulder_specs",
    "get_arm_clearance_mask",
    "get_neck_specs",
    "get_shoulder_slope_y",
    "get_torso_path",
]
