"""
Stylized sculpted vector hand and sleeve/cuff rendering for rigged 2D characters.
Facade re-exporting palm, cuff, and full-arm character renderers.
"""

import math
from typing import Any, Dict, Optional, Tuple
import skia

from engine.core.surface import Surface, _parse_color
from ._hands_palm import (
    _build_hand_path,
    _clamp_u8,
    _draw_sculpted_hand,
    _resolve_hand_scales,
    _resolve_thumb_roll,
    _resolve_thumb_sign,
    _shade_rgb,
)
from ._hands_sleeves import _draw_long_sleeve_cuff, _draw_short_sleeve_cap
from ._limb_mesh import render_deformable_limb
from .._opts import expose_opts_signature, extract_opts
from ..types import HandPose, ShirtStyle


_ARM_RENDER_DEFAULTS: Dict[str, Any] = {
    "shirt_style": ShirtStyle.T_SHIRT,
    "hand_pose": HandPose.RELAXED,
    "is_left": True,
    "opacity": 255,
    "use_gl": True,
    "is_back": False,
    "is_foreground": False,
    "line_color": None,
    "muscle": 1.0,
    "forearm_only": False,
    "wrist_angle": 0.0,
    "draw_arm": True,
    "draw_hand": True,
    "enable_25d": True,
    "light_angle": -42.0,
    "depth_intensity": 1.0,
    "forearm_scale": 1.0,
    "wrist_world_lock": False,
    "cuff_thick": None,
    "draw_cuff": None,
    "hand_open": None,
    "feather_wrist": False,
}

_CUFF_LIP_OFFSET: Dict[ShirtStyle, float] = {
    ShirtStyle.HOODIE: 0.095,
    ShirtStyle.DRESS_SHIRT: 0.070,
    ShirtStyle.SUIT: 0.050,
}


def _resolve_cuff_and_wrist(
    p2: Tuple[float, float],
    u1: Tuple[float, float],
    len1: float,
    sh_thick: float,
    shirt_style: ShirtStyle,
    f_scale: float = 1.0,
    cuff_thick_override: Optional[float] = None,
) -> Tuple[Tuple[float, float], Tuple[float, float], float, float, float]:
    """Computes exact `(cuff_p, hand_wrist, cuff_thick, wrist_r, lip_frac)` with zero wrist gap."""
    u1x, u1y = u1
    wrist_r = sh_thick * 0.39 * 0.5 * f_scale
    cuff_mul = 0.555 if shirt_style == ShirtStyle.SUIT else (0.525 if shirt_style == ShirtStyle.DRESS_SHIRT else 0.560)
    cuff_thick = float(cuff_thick_override) if cuff_thick_override is not None else (sh_thick * cuff_mul * f_scale)
    setback = min(len1 * 0.27, max(wrist_r * 2.25, sh_thick * 0.60)) if len1 > 1e-4 else 0.0
    cuff_p = (p2[0] - u1x * setback, p2[1] - u1y * setback)
    lip_frac = _CUFF_LIP_OFFSET.get(shirt_style, 0.100)
    # Place wrist crease past the cuff lip so the palm/thumb emerge cleanly after the strip
    # while proximal hand heel (-0.34 * hand_scale_r ≈ -0.153 * cuff_thick) tucks inside the cuff.
    cuff_exit = cuff_thick * (lip_frac + 0.045)
    hand_wrist = (cuff_p[0] + u1x * cuff_exit, cuff_p[1] + u1y * cuff_exit)
    return cuff_p, hand_wrist, cuff_thick, wrist_r, lip_frac


def _rotate_hand_basis(
    u1: Tuple[float, float], thumb_n: Tuple[float, float], tilt_deg: float, world_lock: bool = False,
) -> Tuple[Tuple[float, float], Tuple[float, float]]:
    """Tilts or world-locks the hand basis around the wrist without leg-hooking flips."""
    if world_lock:
        eff_deg = float(tilt_deg)
        if abs(eff_deg) <= 1e-3:
            return u1, thumb_n
        rad = math.radians(eff_deg)
        c, s = math.cos(rad), math.sin(rad)
        hu = (u1[0] * c - u1[1] * s, u1[0] * s + u1[1] * c)
        hn = (thumb_n[0] * c - thumb_n[1] * s, thumb_n[0] * s + thumb_n[1] * c)
        return hu, hn

    # Taper local wrist tilt smoothly to 0 when forearm hangs vertically down so resting hands never hook sideways
    up_weight = max(0.0, min(1.0, (abs(u1[0]) - 0.08) / 0.24)) if u1[1] > -0.35 else 1.0
    eff_deg = float(tilt_deg) * (up_weight * up_weight * (3.0 - 2.0 * up_weight))
    if abs(eff_deg) <= 1e-3:
        return u1, thumb_n
    # Rotate along screen-upward perpendicular (+up) rather than raw thumb_sign so sign flips never snap wrists
    up_n = (u1[1], -u1[0]) if u1[0] >= 0.0 else (-u1[1], u1[0])
    side_dot = 1.0 if (up_n[0] * thumb_n[0] + up_n[1] * thumb_n[1]) >= 0.0 else -1.0
    rad = math.radians(eff_deg)
    c, s = math.cos(rad), math.sin(rad)
    hu = (u1[0] * c + up_n[0] * s, u1[1] * c + up_n[1] * s)
    rot_perp = (up_n[0] * c - u1[0] * s, up_n[1] * c - u1[1] * s)
    hn = (rot_perp[0] * side_dot, rot_perp[1] * side_dot)
    return hu, hn


def _draw_cuff_overlay(
    canvas: Any,
    cuff_p: Tuple[float, float],
    u1: Tuple[float, float],
    thumb_n: Tuple[float, float],
    cuff_thick: float,
    wrist_r: float,
    lip_frac: float,
    sleeve_color: Tuple[int, int, int],
    shirt_style: ShirtStyle,
    eff_a: float,
) -> None:
    """Draws the sleeve cuff cast shadow onto the wrist followed by the cuff trim on top."""
    if canvas is None:
        return
    u1x, u1y = u1
    nx, ny = -u1y, u1x
    sh_len = cuff_thick * 0.13
    c_sh = (cuff_p[0] + u1x * (cuff_thick * lip_frac * 0.55), cuff_p[1] + u1y * (cuff_thick * lip_frac * 0.55))
    sh_p = skia.Path()
    sh_p.moveTo(c_sh[0] + nx * wrist_r, c_sh[1] + ny * wrist_r)
    sh_p.lineTo(c_sh[0] - nx * wrist_r, c_sh[1] - ny * wrist_r)
    sh_p.lineTo(c_sh[0] - nx * wrist_r + u1x * sh_len, c_sh[1] - ny * wrist_r + u1y * sh_len)
    sh_p.lineTo(c_sh[0] + nx * wrist_r + u1x * sh_len, c_sh[1] + ny * wrist_r + u1y * sh_len)
    sh_p.close()
    canvas.drawPath(
        sh_p,
        skia.Paint(
            Color=_parse_color((45, 18, 6, int(round(42 * eff_a)))),
            MaskFilter=skia.MaskFilter.MakeBlur(skia.kNormal_BlurStyle, max(0.8, cuff_thick * 0.06)),
            AntiAlias=True,
        ),
    )
    _draw_long_sleeve_cuff(canvas, cuff_p, u1, thumb_n, cuff_thick, sleeve_color, shirt_style, eff_a)


def _draw_wrist_bridge(
    canvas: Any,
    start_p: Tuple[float, float],
    end_p: Tuple[float, float],
    u1: Tuple[float, float],
    w_in: float,
    r_w: float,
    skin_color: Tuple[int, int, int],
    eff_a: float,
    feather_start: bool = False,
) -> None:
    """Draws skin wrist bridge (`start_p -> end_p`) with exact half-widths and zero overhang."""
    if canvas is None:
        return
    u1x, u1y = u1
    nx, ny = -u1y, u1x
    wx, wy = float(end_p[0]), float(end_p[1])
    path = skia.Path()
    path.moveTo(float(start_p[0] - nx * w_in), float(start_p[1] - ny * w_in))
    path.lineTo(float(wx - nx * r_w), float(wy - ny * r_w))
    path.arcTo(
        skia.Rect(float(wx - r_w), float(wy - r_w), float(wx + r_w), float(wy + r_w)),
        math.degrees(math.atan2(-ny, -nx)),
        180.0,
        False,
    )
    path.lineTo(float(start_p[0] + nx * w_in), float(start_p[1] + ny * w_in))
    path.close()
    if feather_start:
        paint = skia.Paint(
            Shader=skia.GradientShader.MakeLinear(
                points=[skia.Point(float(start_p[0]), float(start_p[1])), skia.Point(wx, wy)],
                colors=[_parse_color(skin_color, 0.0), _parse_color(skin_color, eff_a)],
                positions=[0.0, 1.0],
            ),
            AntiAlias=True,
        )
    else:
        paint = skia.Paint(Color=_parse_color(skin_color, eff_a), AntiAlias=True)
    canvas.drawPath(path, paint)


def _draw_sleeved_arm(
    surface: Surface, canvas: Any, pts: Tuple[Tuple[float, float], Tuple[float, float], Tuple[float, float]],
    u0: Tuple[float, float], u1: Tuple[float, float], len0: float, len1: float, sh_thick: float,
    colors: Tuple[Tuple[int, int, int], Tuple[int, int, int]],
    thumb_n: Tuple[float, float], sleeve_prof: Dict[str, Any], cfg: Dict[str, Any], eff_a: float,
) -> None:
    """Renders long-sleeved garment arm, wrist cuff shadow, cuff trim, and hand."""
    p0, p1, p2 = pts
    u0x, u0y = u0
    u1x, u1y = u1
    sleeve_color, skin_color = colors
    f_scale = max(0.92, min(1.10, float(cfg.get("forearm_scale", 1.0))))
    arm_span = float(len0 + len1)
    hand_scale_r = (0.72 * (arm_span * 0.0668) + 0.28 * (sh_thick * 0.252)) * f_scale if (len0 > 1e-3 and len1 > 1e-3) else (sh_thick * 0.252 * f_scale)
    shirt_style, opacity = cfg["shirt_style"], int(cfg["opacity"])
    enable_25d = bool(cfg.get("enable_25d", True))
    light_angle = float(cfg.get("light_angle", -42.0))
    depth_intensity = float(cfg.get("depth_intensity", 1.0))

    cuff_p, hand_wrist, cuff_thick, wrist_r, lip_frac = _resolve_cuff_and_wrist(
        p2, u1, len1, sh_thick, shirt_style, f_scale=f_scale, cuff_thick_override=cfg.get("cuff_thick"),
    )
    hand_u, hand_n = _rotate_hand_basis(
        u1, thumb_n, float(cfg.get("wrist_angle", 0.0)), world_lock=bool(cfg.get("wrist_world_lock", False)),
    )
    if cfg.get("draw_hand", True):
        _, eff_s_sc = _resolve_hand_scales(cfg["hand_pose"])
        r_w = hand_scale_r * 0.88 * eff_s_sc
        _draw_wrist_bridge(canvas, cuff_p, hand_wrist, u1, min(r_w, cuff_thick * 0.44), r_w, skin_color, eff_a)
        _draw_sculpted_hand(
            canvas, hand_wrist, hand_u, hand_n, hand_scale_r, skin_color, cfg["hand_pose"], eff_a,
            is_back=cfg["is_back"], cast_shadow=cfg["is_foreground"], line_color=cfg["line_color"],
            roll_rad=float(cfg.get("roll_rad", 0.0)), hand_open=cfg.get("hand_open"),
        )
    if not cfg.get("draw_arm", True):
        draw_cuff = cfg.get("draw_cuff", None)
        should_cuff = bool(draw_cuff) if draw_cuff is not None else (cfg.get("draw_hand", True) and (not cfg["is_back"]))
        if should_cuff:
            _draw_cuff_overlay(
                canvas, cuff_p, u1, thumb_n, cuff_thick, wrist_r, lip_frac, sleeve_color, shirt_style, eff_a,
            )
        return

    elb_mul = 0.75 if shirt_style in (ShirtStyle.SUIT, ShirtStyle.DRESS_SHIRT) else 0.79
    if cfg.get("forearm_only", False):
        elb_t = sh_thick * elb_mul * (0.5 + 0.5 * f_scale)
        pre_step = min(len0 * 0.48, elb_t * 0.52) if len0 > 1e-3 else elb_t * 0.35
        p_elbow_pre = (p1[0] - u0x * pre_step, p1[1] - u0y * pre_step)
        fore_prof = dict(sleeve_prof)
        fore_prof["skip_shoulder_rim"] = True
        render_deformable_limb(
            surface=surface, p0=p_elbow_pre, p1=p1, p2=cuff_p, thickness=elb_t * 1.03,
            elbow_thickness=elb_t, end_thickness=cuff_thick, color=sleeve_color,
            opacity=opacity, use_gl=cfg["use_gl"], shade_matte=True, top_ao=False,
            edge_alpha=18, flat_end=True, anatomical_profile=fore_prof,
            enable_25d=enable_25d, light_angle=light_angle, depth_intensity=depth_intensity,
            proximal_fade=True, elbow_crease=True,
        )
    else:
        prof = dict(sleeve_prof)
        if cfg.get("is_foreground", False):
            prof["skip_shoulder_rim"] = True
        render_deformable_limb(
            surface=surface, p0=p0, p1=p1, p2=cuff_p, thickness=sh_thick,
            elbow_thickness=sh_thick * elb_mul * (0.5 + 0.5 * f_scale), end_thickness=cuff_thick,
            color=sleeve_color, opacity=opacity, use_gl=cfg["use_gl"], shade_matte=True,
            top_ao=(not cfg["is_foreground"]) and enable_25d, edge_alpha=18, flat_end=True,
            anatomical_profile=prof, enable_25d=enable_25d, light_angle=light_angle,
            depth_intensity=depth_intensity, elbow_crease=True,
        )
    _draw_cuff_overlay(canvas, cuff_p, u1, thumb_n, cuff_thick, wrist_r, lip_frac, sleeve_color, shirt_style, eff_a)


def render_character_arm_and_hand(
    surface: Surface, p0: Tuple[float, float], p1: Tuple[float, float], p2: Tuple[float, float],
    thickness: float, sleeve_color: Tuple[int, int, int], skin_color: Tuple[int, int, int], **opts: Any,
) -> None:
    """Renders a complete character arm with contoured muscle/sleeve drape and sculpted hand."""
    cfg = extract_opts(opts, _ARM_RENDER_DEFAULTS, "render_character_arm_and_hand")
    opacity = int(cfg["opacity"])
    if opacity <= 0 or thickness <= 0:
        return

    canvas = surface.canvas if hasattr(surface, "canvas") else surface
    eff_a = max(0.0, min(1.0, opacity / 255.0))
    dx0, dy0 = float(p1[0] - p0[0]), float(p1[1] - p0[1])
    len0 = math.hypot(dx0, dy0)
    u0x, u0y = (dx0 / len0, dy0 / len0) if len0 > 1e-4 else (0.0, 1.0)
    dx1, dy1 = float(p2[0] - p1[0]), float(p2[1] - p1[1])
    len1 = math.hypot(dx1, dy1)
    u1x, u1y = (dx1 / len1, dy1 / len1) if len1 > 1e-4 else (u0x, u0y)

    thumb_sign, thumb_roll = _resolve_thumb_roll(u1x, u1y, is_left=cfg["is_left"])
    thumb_n = (thumb_sign * (-u1y), thumb_sign * u1x)
    # Continuous mirror-symmetric upper-arm normal so tricep/deltoid profile never flips mid-lift
    upper_sign = -1.0 if cfg["is_left"] else 1.0
    sh_thick = float(thickness)
    shirt_style, muscle = cfg["shirt_style"], float(cfg["muscle"])
    bicep_dir = (upper_sign * (-u0y), upper_sign * u0x)
    inward_dir = (1.0 if cfg["is_left"] else -1.0, 0.0)

    enable_25d = bool(cfg.get("enable_25d", True))
    light_angle = float(cfg.get("light_angle", -42.0))
    depth_intensity = float(cfg.get("depth_intensity", 1.0))
    f_scale = max(0.92, min(1.10, float(cfg.get("forearm_scale", 1.0))))

    if shirt_style in (ShirtStyle.TANK_TOP, ShirtStyle.T_SHIRT):
        wrist_thick = sh_thick * 0.39 * f_scale
        setback = min(len1 * 0.25, max(wrist_thick * 1.05, sh_thick * 0.56)) if len1 > 1e-4 else 0.0
        limb_end = (p2[0] - u1x * setback, p2[1] - u1y * setback)
        t0, t1 = (sh_thick * 0.96, sh_thick * 0.74) if shirt_style == ShirtStyle.TANK_TOP else (sh_thick * 0.94, sh_thick * 0.73)
        t1 = t1 * (0.5 + 0.5 * f_scale)
        skin_prof = {"muscle": muscle, "is_sleeve": False, "bicep_dir": bicep_dir, "inward_dir": inward_dir}
        if cfg.get("draw_arm", True):
            if cfg.get("forearm_only", False):
                pre_step = min(len0 * 0.45, t1 * 0.48) if len0 > 1e-3 else t1 * 0.35
                p_elbow_pre = (p1[0] - u0x * pre_step, p1[1] - u0y * pre_step)
                fore_prof = dict(skin_prof)
                fore_prof["skip_shoulder_rim"] = True
                render_deformable_limb(
                    surface=surface, p0=p_elbow_pre, p1=p1, p2=limb_end, thickness=t1 * 1.02,
                    elbow_thickness=t1, end_thickness=wrist_thick, color=skin_color,
                    opacity=opacity, use_gl=cfg["use_gl"], shade_matte=True, top_ao=False,
                    edge_alpha=12, anatomical_profile=fore_prof,
                    enable_25d=enable_25d, light_angle=light_angle, depth_intensity=depth_intensity,
                    proximal_fade=True,
                )
            else:
                if cfg.get("is_foreground", False):
                    skin_prof["skip_shoulder_rim"] = True
                render_deformable_limb(
                    surface=surface, p0=p0, p1=p1, p2=limb_end, thickness=t0, elbow_thickness=t1, end_thickness=wrist_thick,
                    color=skin_color, opacity=opacity, use_gl=cfg["use_gl"], shade_matte=True,
                    top_ao=(not cfg["is_foreground"]) and enable_25d, edge_alpha=12,
                    anatomical_profile=skin_prof,
                    enable_25d=enable_25d, light_angle=light_angle, depth_intensity=depth_intensity,
                )
        if cfg.get("draw_hand", True):
            hand_u, hand_n = _rotate_hand_basis(
                (u1x, u1y), thumb_n, float(cfg.get("wrist_angle", 0.0)), world_lock=bool(cfg.get("wrist_world_lock", False)),
            )
            hand_scale_r = (0.72 * ((len0 + len1) * 0.0668) + 0.28 * (sh_thick * 0.252)) * f_scale if (len0 > 1e-3 and len1 > 1e-3) else (sh_thick * 0.252 * f_scale)
            _draw_sculpted_hand(
                canvas, limb_end, hand_u, hand_n, hand_scale_r, skin_color, cfg["hand_pose"], eff_a,
                is_back=cfg["is_back"], cast_shadow=cfg["is_foreground"], line_color=cfg["line_color"],
                roll_rad=thumb_roll, hand_open=cfg.get("hand_open"), feather_wrist=bool(cfg.get("feather_wrist", False)),
            )
        if cfg.get("draw_arm", True) and shirt_style == ShirtStyle.T_SHIRT and not cfg.get("forearm_only", False):
            _draw_short_sleeve_cap(canvas, p0, p1, sh_thick, sleeve_color, eff_a, muscle=muscle)
        return

    cfg = dict(cfg)
    cfg["roll_rad"] = thumb_roll
    sleeve_muscle = muscle * (0.38 if shirt_style in (ShirtStyle.SUIT, ShirtStyle.DRESS_SHIRT) else 0.72)
    _draw_sleeved_arm(
        surface, canvas, (p0, p1, p2), (u0x, u0y), (u1x, u1y), len0, len1, sh_thick, (sleeve_color, skin_color), thumb_n,
        {"muscle": sleeve_muscle, "is_sleeve": True, "bicep_dir": bicep_dir, "inward_dir": inward_dir}, cfg, eff_a,
    )


expose_opts_signature(render_character_arm_and_hand, _ARM_RENDER_DEFAULTS)

__all__ = [
    "_build_hand_path",
    "_clamp_u8",
    "_draw_long_sleeve_cuff",
    "_draw_sculpted_hand",
    "_draw_short_sleeve_cap",
    "_resolve_cuff_and_wrist",
    "_resolve_thumb_sign",
    "_shade_rgb",
    "render_character_arm_and_hand",
]
