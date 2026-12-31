"""
Builds or updates connected watertight torso+arms+5-finger-hand 3D mesh,
atlas texture, Dual-Quaternion Skinning, XPBD solve, and 2-pass GL compositing
while keeping legs/feet, neck, head, face, hair, and 2D fallback crisp.
"""

import inspect
import math
from typing import Any, Dict, List, Optional, Tuple
import numpy as np
import skia

from engine.core.surface import Surface, _parse_color
from engine.geometry.three_d.gl_camera import GL3DCamera, GL3DLight
from engine.geometry.three_d.gl_material import GL3DMaterial
from engine.geometry.three_d.gl_mesh import GL3DMesh
from engine.geometry.three_d.gl_renderer import get_shared_gl3d_renderer
from engine.shaders import shared_gl_context
from .body import (
    BareBodyData,
    build_bare_anatomical_body,
    compute_body_skin_normals,
    deform_bare_body_3d,
)
from .garment import (
    GarmentShellData,
    UV_GARMENT_COLLAR,
    build_garment_shell,
    compute_body_occlusion_tri_mask,
)
from .head import (
    Head3DData,
    _BROW_ATLAS_H,
    _BROW_ATLAS_W,
    _LASH_ATLAS_H,
    _LASH_ATLAS_W,
    _EYE_ATLAS_SIZE,
    _HEAD_ATLAS_SIZE,
    _HEAD_NORM_SIZE,
    _HEAD_ROUGH_SIZE,
    build_anatomical_head_3d,
    build_head_3d_normal_map,
    build_head_3d_roughness_map,
    deform_head_3d,
    deform_head_3d_ears,
    deform_head_3d_eye_accessories,
    draw_eyeball_3d_atlas,
    draw_eyelash_3d_atlas,
    draw_eyebrow_3d_atlas,
    draw_head_3d_atlas,
)
from .hair import (
    Hair3DData,
    _HAIR_ATLAS_SIZE,
    _HAIR_NORM_SIZE,
    build_anatomical_hair_3d,
    build_hair_3d_normal_map,
    build_hair_3d_strand_data_map,
    deform_hair_3d,
    draw_hair_3d_atlas,
)
from .cloth_solver import (
    compute_cloth_cast_shadow_on_skin_numba,
    compute_garment_dynamic_ao_numba,
    compute_hem_cast_shadow_on_legs_numba,
    deform_layered_garment_3d,
    smooth_garment_normals_numba,
)
from .legs import (
    ConnectedLegsData,
    _LEGS_ATLAS_SIZE,
    build_connected_legs,
    deform_connected_legs,
    draw_legs_3d_atlas,
)
from .manifold import (
    BONE_INDEX,
    ConnectedTorsoArmsData,
    UV_HYB_ARM_L,
    UV_HYB_ARM_R,
    UV_HYB_TORSO_B,
    UV_HYB_TORSO_F,
    _arm_ring_frame,
    _hand_ring_frame,
    _compute_hand_ref_radius,
    build_connected_torso_arms,
)
from .skinning import (
    apply_hand_psd_numba,
    build_hand_ao_capsules,
    compute_hand_contact_ao_numba,
    compute_normals_numba,
    deform_connected_torso_arms,
    enforce_arm_volume_numba,
    enforce_armpit_smooth_numba,
    enforce_shoulder_arch_numba,
    evaluate_pose_dq_3d_ex,
    sculpt_arm_anatomy_numba,
    skin_dqs_numba,
    taubin_smooth_numba,
    xpbd_solve_numba,
)
from .skinning import _quat_rotate_vec
from ..two_d._clothing_casual import _draw_hoodie_back_drape, _draw_tank_v_chevrons
from .._geom_math import get_face_points
from ..two_d._clothing_neckwear import (
    draw_back_rounded_collar,
    draw_bowtie_overlay_3d,
    draw_collar_neck_bridge,
    draw_dress_neck_bridge,
    draw_open_vneck_bridge,
    should_bridge_collar_neck,
    should_bridge_dress_neck,
    should_bridge_open_vneck,
)
from .._opts import clamp_u8, hoodie_rib_palette, rgb_luminance, shade_rgba, tank_trim_palette
from ..palettes import derive_skin_triad
from ..registry import CharacterLayerContext, draw_registered_layers
from ..types import BodyType, HairStyle, ShirtStyle

_ATLAS_SIZE = 2048


def _apply_hybrid_torso_shading(
    canvas: skia.Canvas, q_rect: skia.Rect, ox: float, oy: float,
    tw_px: float, th_px: float, cfg: Any, is_back_q: bool,
    shirt_style: ShirtStyle = ShirtStyle.T_SHIRT,
) -> None:
    """Applies localized collar/hem depth without baking flat gradients across shoulder UV portals.

    3D surface normals (`2d_srgb` shader) handle all torso-to-arm cylindrical form shading seamlessly,
    so any baked texture shading must never cross or clip against the shoulder portal UV boundaries.
    """
    depth = (float(getattr(cfg, "depth_intensity", 1.0)) if cfg else 1.0) * 0.70
    if depth <= 0.01:
        return
    top_y = oy - th_px * 0.50
    bot_y = oy + th_px * 0.50

    # Soft elliptical under-chin / neck ambient occlusion confined strictly inside the collar zone
    if not is_back_q and shirt_style not in (ShirtStyle.SUIT, ShirtStyle.DRESS_SHIRT):
        neck_rx = max(6.0, tw_px * 0.21)
        neck_ry = max(6.0, th_px * 0.11)
        canvas.save()
        canvas.translate(float(ox), float(top_y + neck_ry * 0.15))
        canvas.scale(1.0, float(neck_ry / neck_rx))
        neck_grad = skia.GradientShader.MakeRadial(
            center=skia.Point(0.0, 0.0),
            radius=float(neck_rx),
            colors=[_parse_color((8, 10, 22, clamp_u8(28 * depth))), _parse_color((8, 10, 22, 0))],
            positions=[0.0, 1.0],
        )
        canvas.drawCircle(0.0, 0.0, float(neck_rx), skia.Paint(Shader=neck_grad, AntiAlias=True))
        canvas.restore()

    # Bottom hems rely on 3D surface normals (hoodies render their own knit ribbing); no flat dark hem gradient strip


def _fit_digit_nail_uv_frame(
    ren_verts: np.ndarray,
    ren_uvs: np.ndarray,
    ren_bids: np.ndarray,
    ren_bws: np.ndarray,
    rest_pose: Any,
    is_l: bool,
    v_c_arm_px: float,
    dname: str,
    base_frac: float,
    tip_frac: float,
    w_frac: float,
) -> Optional[Tuple[Tuple[float, float], Tuple[float, float], Tuple[float, float]]]:
    """Fits exact 3D-to-UV pixel affine basis `(ctr_px, v_ax_px, v_side_px)` on a digit's flat dorsal bed."""
    sfx = "_L" if is_l else "_R"
    b_pip = BONE_INDEX[("thumb" if dname == "thumb" else f"{dname}_pip") + sfx]
    b_tip = BONE_INDEX[f"{dname}_tip{sfx}"]
    p_pip = rest_pose.bone_heads[b_pip]
    p_dip = rest_pose.bone_heads[b_tip]
    d_dir = np.asarray(rest_pose.bone_dirs[b_tip], dtype=np.float64)
    d_dir /= max(1e-8, float(np.linalg.norm(d_dir)))

    frac_anchor, seg_span = (0.64, 0.38) if dname == "thumb" else (0.77, 0.31)
    d_len = float(np.linalg.norm(p_dip - p_pip)) / seg_span
    if d_len <= 1e-6:
        return None

    mask = ((ren_bids == b_tip) & (ren_bws > 0.85)).any(axis=1) & (ren_uvs[:, 1] * _ATLAS_SIZE > v_c_arm_px)
    if int(np.sum(mask)) < 8:
        return None

    pts_d = ren_verts[mask]
    uvs_d = ren_uvs[mask]
    fr_v = frac_anchor + np.dot(pts_d - p_dip, d_dir) / d_len
    zone = (fr_v >= base_frac - 0.04) & (fr_v <= tip_frac + 0.03)
    if int(np.sum(zone)) < 6:
        return None

    pts_z = pts_d[zone]
    uvs_z = uvs_d[zone]
    fr_z = fr_v[zone]
    perp = pts_z - (p_dip + ((fr_z - frac_anchor) * d_len)[:, None] * d_dir[None, :])
    perp -= np.dot(perp, d_dir)[:, None] * d_dir[None, :]
    dorsal_n = np.mean(perp, axis=0)
    dorsal_n -= d_dir * float(np.dot(dorsal_n, d_dir))
    dn_len = float(np.linalg.norm(dorsal_n))
    if dn_len <= 1e-6:
        return None
    dorsal_n /= dn_len

    side_n = np.cross(d_dir, dorsal_n)
    sn_len = float(np.linalg.norm(side_n))
    if sn_len <= 1e-6:
        return None
    side_n /= sn_len
    if side_n[2] < 0.0:
        side_n = -side_n

    d_dors = np.dot(perp, dorsal_n)
    d_lat = np.dot(perp, side_n)
    d_max = float(d_dors.max())
    if d_max <= 1e-6:
        return None
    half_rad = max(1e-5, float(np.percentile(np.abs(d_lat), 95)))
    crown = (d_dors >= 0.42 * d_max) & (np.abs(d_lat) <= 0.65 * half_rad)
    if int(np.sum(crown)) < 6:
        return None

    mid_f = 0.5 * (base_frac + tip_frac)
    A = np.column_stack([fr_z[crown] - mid_f, d_lat[crown] / half_rad, np.ones(int(np.sum(crown)))])
    B = uvs_z[crown] * _ATLAS_SIZE
    sol, _, _, _ = np.linalg.lstsq(A, B, rcond=None)

    half_f = 0.5 * (tip_frac - base_frac)
    ctr_px = (float(sol[2, 0]), float(sol[2, 1]))
    v_ax_px = (float(sol[0, 0] * half_f), float(sol[0, 1] * half_f))
    v_side_px = (float(sol[1, 0] * w_frac), float(sol[1, 1] * w_frac))
    return (ctr_px, v_ax_px, v_side_px)


def _draw_hybrid_atlas(
    atlas: Surface, rig: Any, hyb_data: ConnectedTorsoArmsData, cfg: Any,
) -> None:
    """Bakes rest-pose 2.5D torso front/back and A-pose arms into the 2048x2048 GL atlas."""
    canvas = atlas.canvas
    canvas.clear(skia.ColorSetARGB(0, 0, 0, 0))

    shirt_style = (cfg.effective_shirt_style() if hasattr(cfg, "effective_shirt_style") else getattr(cfg, "shirt_style", ShirtStyle.T_SHIRT)) if cfg else ShirtStyle.T_SHIRT
    shirt_col = (cfg.effective_outer_color() if hasattr(cfg, "effective_outer_color") else tuple(int(c) for c in getattr(cfg, "shirt_color", (65, 105, 225))[:3])) if cfg else (65, 105, 225)
    triad = derive_skin_triad(cfg.get_skin()) if (cfg and hasattr(cfg, "get_skin")) else {"limb": (255, 224, 189), "line": (160, 110, 80)}
    skin_col = cfg.get_limb_skin_color() if (cfg and hasattr(cfg, "get_limb_skin_color")) else triad["limb"]
    line_col = cfg.get_skin_line_color() if (cfg and hasattr(cfg, "get_skin_line_color")) else triad["line"]

    torso_part = rig.body_parts.get("torso")
    fill_base = getattr(torso_part, "color", shirt_col) if torso_part is not None else shirt_col
    fill_rgb = tuple(int(c) for c in fill_base[:3])
    sleeve_rgb = tuple(int(c) for c in (cfg.get_sleeve_color() if (cfg and hasattr(cfg, "get_sleeve_color")) else shirt_col)[:3])

    # ── 1 & 2. Torso Front & Back Quadrants ──
    tw_2d = max(1e-4, float(hyb_data.torso_w_2d))
    th_2d = max(1e-4, float(hyb_data.torso_h_2d))
    tor_uv_span = 0.84

    is_bare_body = bool(getattr(hyb_data, "is_bare_body", False))
    if is_bare_body:
        # Clean anatomical skin atlas for Phase-1 bare body inspection (subtle collarbone/sternum/shoulder warmth)
        for is_back_q, box in ((False, UV_HYB_TORSO_F), (True, UV_HYB_TORSO_B)):
            u0, v0, u1, v1 = box
            qx0 = max(0.0, u0 * _ATLAS_SIZE - 40.0)
            qy0 = max(0.0, v0 * _ATLAS_SIZE - 40.0)
            qx1 = min(float(_ATLAS_SIZE), u1 * _ATLAS_SIZE + 40.0)
            qy1 = min(float(_ATLAS_SIZE), v1 * _ATLAS_SIZE + 40.0)
            ox = 0.5 * (u0 + u1) * _ATLAS_SIZE
            oy = 0.5 * (v0 + v1) * _ATLAS_SIZE
            sc_torso = ((u1 - u0) * _ATLAS_SIZE * tor_uv_span) / max(tw_2d, th_2d)
            tw_px = tw_2d * sc_torso
            th_px = th_2d * sc_torso
            canvas.save()
            canvas.clipRect(skia.Rect(qx0, qy0, qx1, qy1))
            canvas.drawRect(skia.Rect(qx0, qy0, qx1, qy1), skia.Paint(Color=skia.ColorSetARGB(255, *skin_col[:3])))
            # Subtle anatomical warm skin shading: gentle collarbone/pectoral/spine cues without harsh lines
            warm_sh = (
                max(0, int(skin_col[0] * 0.72)),
                max(0, int(skin_col[1] * 0.64)),
                max(0, int(skin_col[2] * 0.58)),
            )
            if not is_back_q:
                # Seamless studio bare-skin neck-to-torso canvas (zero painted collarbone or neck-base crease lines!)
                # When `head_3d` is active, `head_atlas` owns the submental shadow above `y_dock` so bare chest/trapezius stays 100% seamless.
                if not (cfg is not None and bool(getattr(cfg, "head_3d", False))):
                    y_nk_top_px = oy - th_px * 0.63
                    y_nk_bot_px = oy - th_px * 0.53
                    chin_grad = skia.GradientShader.MakeLinear(
                        points=[skia.Point(float(ox), float(y_nk_top_px)), skia.Point(float(ox), float(y_nk_bot_px))],
                        colors=[
                            skia.ColorSetARGB(44, *warm_sh),
                            skia.ColorSetARGB(14, *warm_sh),
                            skia.ColorSetARGB(0, *warm_sh),
                        ],
                        positions=[0.0, 0.55, 1.0],
                    )
                    canvas.drawRect(
                        skia.Rect(float(ox - tw_px * 0.28), float(qy0), float(ox + tw_px * 0.28), float(y_nk_bot_px)),
                        skia.Paint(Shader=chin_grad, AntiAlias=True),
                    )
            else:
                # Subtle dorsal spine furrow
                canvas.drawLine(
                    float(ox), float(oy - th_px * 0.36), float(ox), float(oy + th_px * 0.36),
                    skia.Paint(
                        Color=skia.ColorSetARGB(28, *warm_sh),
                        Style=skia.Paint.kStroke_Style,
                        StrokeWidth=max(2.2, tw_px * 0.018),
                        MaskFilter=skia.MaskFilter.MakeBlur(skia.kNormal_BlurStyle, max(4.0, tw_px * 0.030)),
                        AntiAlias=True,
                    ),
                )
            canvas.restore()
    elif torso_part is not None:
        saved_state = (
            torso_part.visible,
            torso_part.rotation,
            getattr(torso_part, "body_yaw", 0.0),
            getattr(torso_part, "sh_lift_l", 0.0),
            getattr(torso_part, "sh_lift_r", 0.0),
            getattr(torso_part, "spine_bend", 0.0),
            getattr(torso_part, "pelvis_tilt", 0.0),
        )
        saved_rig_yaw = getattr(rig, "_body_yaw", 0.0)
        saved_rig_opacity = getattr(rig, "opacity", 255)
        try:
            torso_part.visible = True
            torso_part.rotation = 0.0
            torso_part.body_yaw = 0.0
            torso_part.sh_lift_l = 0.0
            torso_part.sh_lift_r = 0.0
            torso_part.spine_bend = 0.0
            torso_part.pelvis_tilt = 0.0
            rig._body_yaw = 0.0
            rig.opacity = 255

            for is_back_q, box in ((False, UV_HYB_TORSO_F), (True, UV_HYB_TORSO_B)):
                u0, v0, u1, v1 = box
                qx0 = max(0.0, u0 * _ATLAS_SIZE - 40.0)
                qy0 = max(0.0, v0 * _ATLAS_SIZE - 40.0)
                qx1 = min(float(_ATLAS_SIZE), u1 * _ATLAS_SIZE + 40.0)
                qy1 = min(float(_ATLAS_SIZE), v1 * _ATLAS_SIZE + 40.0)
                ox = 0.5 * (u0 + u1) * _ATLAS_SIZE
                oy = 0.5 * (v0 + v1) * _ATLAS_SIZE
                sc_torso = ((u1 - u0) * _ATLAS_SIZE * tor_uv_span) / max(tw_2d, th_2d)

                canvas.save()
                canvas.clipRect(skia.Rect(qx0, qy0, qx1, qy1))
                q_rect = skia.Rect(qx0, qy0, qx1, qy1)
                canvas.drawRect(
                    q_rect,
                    skia.Paint(Color=skia.ColorSetARGB(255, *fill_rgb)),
                )
                tw_px = tw_2d * sc_torso
                th_px = th_2d * sc_torso
                _apply_hybrid_torso_shading(canvas, q_rect, ox, oy, tw_px, th_px, cfg, is_back_q, shirt_style=shirt_style)
                if not is_back_q:
                    # Pad above top collar border before drawing shirt details so cap/mipmap filtering never bleeds coat color or clips tie/collar tops
                    top_edge_y = oy - th_px * 0.498
                    pad_col = None
                    pad_hw = tw_px * 0.14
                    if shirt_style in (ShirtStyle.T_SHIRT, ShirtStyle.TANK_TOP):
                        nk_def = cfg.get_neck_color() if (cfg and hasattr(cfg, "get_neck_color")) else skin_col
                        sk_face = cfg.get_skin() if (cfg and hasattr(cfg, "get_skin")) else skin_col
                        pad_col = tuple(int(round(nk_def[k] * 0.90 + sk_face[k] * 0.10)) for k in range(3))
                        pad_hw = tw_px * 0.18
                    elif shirt_style == ShirtStyle.SUIT:
                        has_open_custom = (
                            (cfg.is_open_blazer() if hasattr(cfg, "is_open_blazer") else bool(getattr(cfg, "open_suit_front", False)))
                            and not bool(getattr(cfg, "tie", False))
                            and not bool(getattr(cfg, "bowtie", False))
                        )
                        if has_open_custom:
                            pad_col = (cfg.get_neck_color() if (cfg and hasattr(cfg, "get_neck_color")) else skin_col)[:3]
                            # Keep pad strictly inside open blazer V-gorge so skin never spills above dark shoulders
                            pad_hw = tw_px * 0.105
                        else:
                            nk_def = cfg.get_neck_color() if (cfg and hasattr(cfg, "get_neck_color")) else skin_col
                            sk_face = cfg.get_skin() if (cfg and hasattr(cfg, "get_skin")) else skin_col
                            pad_col = tuple(int(round(nk_def[k] * 0.65 + sk_face[k] * 0.35)) for k in range(3))
                            pad_hw = tw_px * 0.115
                    elif shirt_style == ShirtStyle.DRESS_SHIRT:
                        nk_def = cfg.get_neck_color() if (cfg and hasattr(cfg, "get_neck_color")) else skin_col
                        sk_face = cfg.get_skin() if (cfg and hasattr(cfg, "get_skin")) else skin_col
                        pad_col = tuple(int(round(nk_def[k] * 0.65 + sk_face[k] * 0.35)) for k in range(3))
                        pad_hw = tw_px * 0.115
                    elif shirt_style == ShirtStyle.HOODIE:
                        pad_f = 0.94 if rgb_luminance(fill_rgb) > 180.0 else 0.92
                        pad_col = tuple(int(c) for c in shade_rgba(fill_rgb, pad_f)[:3])
                        pad_hw = tw_px * 0.16
                    if pad_col is not None and top_edge_y > qy0:
                        pad_bot = top_edge_y + (0.5 if shirt_style == ShirtStyle.HOODIE else 2.0)
                        canvas.drawRect(
                            skia.Rect(ox - pad_hw, qy0, ox + pad_hw, pad_bot),
                            skia.Paint(Color=skia.ColorSetARGB(255, *pad_col), AntiAlias=True),
                        )
                    # Bake crisp vector apparel details directly over uniform base so 3D normals handle all form shading cleanly
                    rig._draw_shirt_details(
                        atlas, ox, oy, float(sc_torso), body_yaw=0.0,
                        sh_lift_l=0.0, sh_lift_r=0.0, spine_bend=0.0, pelvis_tilt=0.0,
                        is_3d_atlas=True,
                    )
                else:
                    if shirt_style == ShirtStyle.HOODIE:
                        th_px = th_2d * sc_torso
                        band_top_b = oy + th_px * 0.405
                        bot_pad_b = min(float(_ATLAS_SIZE), qy1)
                        rect_back_band = skia.Rect(qx0, band_top_b, qx1, bot_pad_b)
                        rib_pal = hoodie_rib_palette(fill_rgb)
                        canvas.drawRect(
                            rect_back_band,
                            skia.Paint(
                                Shader=skia.GradientShader.MakeLinear(
                                    points=[skia.Point(0.0, float(band_top_b)), skia.Point(0.0, float(oy + th_px * 0.50))],
                                    colors=[skia.ColorSetARGB(255, *c) for c in rib_pal["stops"]],
                                    positions=[0.0, 0.38, 1.0],
                                ),
                                Style=skia.Paint.kFill_Style,
                                AntiAlias=True,
                            ),
                        )
                        # Smooth overhang crease shadow below back waistband seam (no vertical rib lines; plain upper back cloth)
                        canvas.drawLine(
                            float(qx0), float(band_top_b + max(1.0, tw_px * 0.008)),
                            float(qx1), float(band_top_b + max(1.0, tw_px * 0.008)),
                            skia.Paint(
                                Color=skia.ColorSetARGB(30, 8, 12, 26),
                                Style=skia.Paint.kStroke_Style,
                                StrokeWidth=max(1.2, tw_px * 0.012),
                                MaskFilter=skia.MaskFilter.MakeBlur(skia.kNormal_BlurStyle, max(1.0, tw_px * 0.014)),
                                AntiAlias=True,
                            ),
                        )
                        canvas.drawLine(float(qx0), float(band_top_b), float(qx1), float(band_top_b), skia.Paint(Color=skia.ColorSetARGB(128, *rib_pal["seam"]), Style=skia.Paint.kStroke_Style, StrokeWidth=max(1.0, tw_px * 0.005), AntiAlias=True))
                        canvas.drawLine(float(qx0), float(band_top_b + 1.0), float(qx1), float(band_top_b + 1.0), skia.Paint(Color=skia.ColorSetARGB(44, *rib_pal["hi"]), Style=skia.Paint.kStroke_Style, StrokeWidth=max(0.8, tw_px * 0.0045), AntiAlias=True))
                        _draw_hoodie_back_drape(
                            canvas, int(round(ox)), int(round(tw_px)), int(round(th_px)),
                            int(round(oy - th_px * 0.5)), fill_rgb, is_3d_atlas=True,
                        )
                    elif shirt_style in (ShirtStyle.T_SHIRT, ShirtStyle.TANK_TOP):
                        th_px = th_2d * sc_torso
                        cid_b = getattr(cfg, "character_id", "") if cfg else ""
                        body_b = getattr(cfg, "body_type", None) if cfg else None
                        if shirt_style == ShirtStyle.TANK_TOP:
                            b_cols = tank_trim_palette(cid_b, body_b, fill_rgb)
                        elif cid_b == "child" or str(body_b).endswith("CHILD"):
                            b_cols = ((235, 68, 48, 255), shade_rgba(fill_rgb, 0.72))
                        else:
                            b_cols = (shade_rgba(fill_rgb, 0.84), shade_rgba(fill_rgb, 0.72))
                        draw_back_rounded_collar(canvas, ox, oy, tw_px, th_px, cfg, b_cols, skin_col)

                    custom_torso_b = getattr(cfg, "custom_torso_layers", ()) if cfg else ()
                    if custom_torso_b:
                        ctx_b = CharacterLayerContext(
                            surface=atlas,
                            canvas=canvas,
                            cx=float(ox),
                            cy=float(oy),
                            width=float(tw_2d),
                            height=float(th_2d),
                            sc=float(sc_torso),
                            config=cfg,
                            opacity=255,
                            yaw=0.0,
                            is_back=True,
                            is_3d_atlas=True,
                        )
                        draw_registered_layers(tuple(custom_torso_b), ctx_b)
                canvas.restore()
        finally:
            (
                torso_part.visible,
                torso_part.rotation,
                torso_part.body_yaw,
                torso_part.sh_lift_l,
                torso_part.sh_lift_r,
                torso_part.spine_bend,
                torso_part.pelvis_tilt,
            ) = saved_state
            rig._body_yaw = saved_rig_yaw
            rig.opacity = saved_rig_opacity

    # ── 3 & 4. Left & Right Horizontal Rest Arms (Borderless Cylindrical PBR Albedo) ──
    rest = hyb_data.mesh.rest_pose
    m_hyb = hyb_data.mesh
    ren_verts_uv = m_hyb.sim_verts[m_hyb.render_sim_idx]
    ren_uvs_uv = m_hyb.render_uvs
    ren_bids_uv = m_hyb.bone_ids[m_hyb.render_sim_idx]
    ren_bws_uv = m_hyb.bone_weights[m_hyb.render_sim_idx]
    ul = float(rest.uarm_len)
    arm_end_dist = float(hyb_data.arm_end_dist)
    arm_thick_u = float(rest.arm_r) * 2.0
    long_sleeve = (not is_bare_body) and (shirt_style in (ShirtStyle.SUIT, ShirtStyle.DRESS_SHIRT, ShirtStyle.HOODIE))

    for is_l, box in ((True, UV_HYB_ARM_L), (False, UV_HYB_ARM_R)):
        au0, av0, au1, av1 = box
        qx0 = max(0.0, au0 * _ATLAS_SIZE - 40.0)
        qy0 = max(0.0, av0 * _ATLAS_SIZE - 40.0)
        qx1 = min(float(_ATLAS_SIZE), au1 * _ATLAS_SIZE + 40.0)
        qy1 = min(float(_ATLAS_SIZE), av1 * _ATLAS_SIZE + 40.0)

        u_len_uv = (au1 - au0) * float(hyb_data.arm_uv_span_frac)
        u_sh = (au1 - (au1 - au0) * float(hyb_data.arm_uv_sh_frac)) if is_l else (au0 + (au1 - au0) * float(hyb_data.arm_uv_sh_frac))
        sh_px = u_sh * _ATLAS_SIZE
        sh_py = 0.5 * (av0 + av1) * _ATLAS_SIZE
        sc_arm = (u_len_uv * _ATLAS_SIZE) / max(1e-4, arm_end_dist)
        sgn = -1.0 if is_l else 1.0
        half_w_px = arm_thick_u * sc_arm * 0.58

        canvas.save()
        canvas.clipRect(skia.Rect(qx0, qy0, qx1, qy1))
        if is_bare_body:
            canvas.drawRect(skia.Rect(qx0, qy0, qx1, qy1), skia.Paint(Color=skia.ColorSetARGB(255, *skin_col[:3])))
        elif shirt_style == ShirtStyle.TANK_TOP:
            cid_t = getattr(cfg, "character_id", "") if cfg else ""
            body_t = getattr(cfg, "body_type", None) if cfg else None
            trim_fill, trim_edge = tank_trim_palette(cid_t, body_t, fill_rgb)
            # Reserve [0.00..0.078] behind u_sh for the 360-deg 3D ribbed armhole trim ring wrapping each arm
            trim_split_u = (au1 - (au1 - au0) * 0.078) if is_l else (au0 + (au1 - au0) * 0.078)
            trim_split_px = trim_split_u * _ATLAS_SIZE
            skin_rect = skia.Rect(qx0, qy0, trim_split_px, qy1) if is_l else skia.Rect(trim_split_px, qy0, qx1, qy1)
            trim_rect = skia.Rect(trim_split_px, qy0, qx1, qy1) if is_l else skia.Rect(qx0, qy0, trim_split_px, qy1)
            canvas.drawRect(skin_rect, skia.Paint(Color=skia.ColorSetARGB(255, *skin_col[:3])))
            canvas.drawRect(trim_rect, skia.Paint(Color=_parse_color(trim_fill)))
            # Draw outer ribbed border inside the mapped trim band [0.014..0.068]
            seam_u = (au1 - (au1 - au0) * 0.065) if is_l else (au0 + (au1 - au0) * 0.065)
            seam_px = seam_u * _ATLAS_SIZE
            seam_w = max(1.2, (au1 - au0) * _ATLAS_SIZE * 0.004)
            canvas.drawLine(
                float(seam_px), float(qy0), float(seam_px), float(qy1),
                skia.Paint(Color=_parse_color((*trim_edge[:3], 130)), StrokeWidth=float(seam_w), AntiAlias=True),
            )
        elif long_sleeve:
            cuff_x = sh_px + sgn * (arm_end_dist * sc_arm)
            skin_rect = skia.Rect(qx0, qy0, cuff_x, qy1) if is_l else skia.Rect(cuff_x, qy0, qx1, qy1)
            slv_rect = skia.Rect(cuff_x, qy0, qx1, qy1) if is_l else skia.Rect(qx0, qy0, cuff_x, qy1)
            canvas.drawRect(skin_rect, skia.Paint(Color=skia.ColorSetARGB(255, *skin_col[:3])))
            canvas.drawRect(slv_rect, skia.Paint(Color=skia.ColorSetARGB(255, *sleeve_rgb)))

            band_w = max(10.0, half_w_px * 0.30)
            band_rect = (
                skia.Rect(cuff_x, qy0, cuff_x + band_w, qy1) if is_l
                else skia.Rect(cuff_x - band_w, qy0, cuff_x, qy1)
            )
            if shirt_style == ShirtStyle.DRESS_SHIRT:
                cuff_c = tuple(int(c) for c in shade_rgba(sleeve_rgb, 1.07, 6)[:3])
                canvas.drawRect(band_rect, skia.Paint(Color=skia.ColorSetARGB(255, *cuff_c)))
                seam_x = cuff_x + (band_w if is_l else -band_w)
                canvas.drawLine(
                    float(seam_x), float(qy0), float(seam_x), float(qy1),
                    skia.Paint(
                        Color=skia.ColorSetARGB(105, max(0, int(sleeve_rgb[0] * 0.65)), max(0, int(sleeve_rgb[1] * 0.65)), max(0, int(sleeve_rgb[2] * 0.65))),
                        StrokeWidth=max(1.5, half_w_px * 0.032), AntiAlias=True,
                    ),
                )
            elif shirt_style == ShirtStyle.HOODIE:
                rib = hoodie_rib_palette(sleeve_rgb)
                canvas.drawRect(band_rect, skia.Paint(Color=skia.ColorSetARGB(255, *rib["stops"][1])))
                seam_x = cuff_x + (band_w if is_l else -band_w)
                canvas.drawLine(
                    float(seam_x), float(qy0), float(seam_x), float(qy1),
                    skia.Paint(Color=skia.ColorSetARGB(120, *rib["seam"]), StrokeWidth=max(1.8, half_w_px * 0.036), AntiAlias=True),
                )
            if shirt_style == ShirtStyle.SUIT:
                # Plain tailored suit sleeve hem + crisp peeking white dress-shirt cuff on wrist
                bev_w = max(4.0, half_w_px * 0.09)
                bev_pts = [skia.Point(float(cuff_x + sgn * (-bev_w)), float(sh_py)), skia.Point(float(cuff_x), float(sh_py))]
                bev_grad = skia.GradientShader.MakeLinear(
                    points=bev_pts,
                    colors=[skia.ColorSetARGB(0, 8, 12, 24), skia.ColorSetARGB(34, 8, 12, 24)],
                    positions=[0.0, 1.0],
                )
                bev_rect = skia.Rect(cuff_x, qy0, cuff_x + bev_w, qy1) if is_l else skia.Rect(cuff_x - bev_w, qy0, cuff_x, qy1)
                canvas.drawRect(bev_rect, skia.Paint(Shader=bev_grad, AntiAlias=True))

                shirt_cuff_w = 0.0112 * _ATLAS_SIZE
                sc_rect = (
                    skia.Rect(cuff_x - shirt_cuff_w, qy0, cuff_x, qy1) if is_l
                    else skia.Rect(cuff_x, qy0, cuff_x + shirt_cuff_w, qy1)
                )
                sc_grad = skia.GradientShader.MakeLinear(
                    points=[skia.Point(float(cuff_x), float(sh_py)), skia.Point(float(cuff_x + sgn * shirt_cuff_w), float(sh_py))],
                    colors=[
                        skia.ColorSetARGB(255, 184, 192, 208),
                        skia.ColorSetARGB(255, 236, 240, 247),
                        skia.ColorSetARGB(255, 249, 251, 254),
                    ],
                    positions=[0.0, 0.24, 1.0],
                )
                canvas.drawRect(sc_rect, skia.Paint(Shader=sc_grad, AntiAlias=True))
        else:
            # T-shirt / Polo: open 3D short-sleeve overhang cuff (aligned strictly to 0.43 * ul)
            # with warm cast shadow falling onto bare upper bicep & double-needle tonal cotton hem stitch
            split_x = sh_px + sgn * (ul * 0.43 * sc_arm)
            canvas.drawRect(skia.Rect(qx0, qy0, qx1, qy1), skia.Paint(Color=skia.ColorSetARGB(255, *skin_col[:3])))
            # Soft warm anatomical cast shadow thrown by the hovering 3D sleeve cuff onto bare skin below
            sh_edge_w = max(5.5, half_w_px * 0.16)
            hem_sh_rect = skia.Rect(split_x - sh_edge_w, qy0, split_x, qy1) if is_l else skia.Rect(split_x, qy0, split_x + sh_edge_w, qy1)
            hem_grad = skia.GradientShader.MakeLinear(
                points=[skia.Point(float(split_x), float(sh_py)), skia.Point(float(split_x + sgn * sh_edge_w), float(sh_py))],
                colors=[
                    skia.ColorSetARGB(84, 42, 18, 10),
                    skia.ColorSetARGB(34, 46, 20, 10),
                    skia.ColorSetARGB(0, 46, 20, 10),
                ],
                positions=[0.0, 0.42, 1.0],
            )
            canvas.drawRect(hem_sh_rect, skia.Paint(Shader=hem_grad, AntiAlias=True))

            sh_rect = skia.Rect(split_x, qy0, qx1, qy1) if is_l else skia.Rect(qx0, qy0, split_x, qy1)
            canvas.drawRect(sh_rect, skia.Paint(Color=skia.ColorSetARGB(255, *sleeve_rgb)))

            # Subtle hem bevel darkening + double-needle tonal cotton topstitching just above the 3D cuff edge
            bev_w = max(3.5, half_w_px * 0.08)
            bev_rect = skia.Rect(split_x, qy0, split_x + bev_w, qy1) if is_l else skia.Rect(split_x - bev_w, qy0, split_x, qy1)
            bev_grad = skia.GradientShader.MakeLinear(
                points=[skia.Point(float(split_x - sgn * bev_w), float(sh_py)), skia.Point(float(split_x), float(sh_py))],
                colors=[skia.ColorSetARGB(0, 8, 14, 18), skia.ColorSetARGB(34, 8, 14, 18)],
                positions=[0.0, 1.0],
            )
            canvas.drawRect(bev_rect, skia.Paint(Shader=bev_grad, AntiAlias=True))

            st_col = (max(0, int(sleeve_rgb[0] * 0.66)), max(0, int(sleeve_rgb[1] * 0.66)), max(0, int(sleeve_rgb[2] * 0.66)))
            for st_off in (max(4.0, half_w_px * 0.09), max(6.0, half_w_px * 0.13)):
                stitch_x = split_x - sgn * st_off
                canvas.drawLine(
                    float(stitch_x), float(qy0), float(stitch_x), float(qy1),
                    skia.Paint(
                        Color=skia.ColorSetARGB(76, *st_col),
                        StrokeWidth=max(1.0, half_w_px * 0.017),
                        PathEffect=skia.DashPathEffect.Make([5.0, 3.5], 0.0),
                        AntiAlias=True,
                    ),
                )

        # Baked Dorsal / Palmar Hand Lookdev aligned strictly to u_cuff +/- 0.015 (wri_pos origin)
        u_hand_start_px = ((u_sh - u_len_uv - 0.015) if is_l else (u_sh + u_len_uv + 0.015)) * _ATLAS_SIZE
        u_out_px = (au0 + 0.010 if is_l else au1 - 0.010) * _ATLAS_SIZE
        dx_h = u_out_px - u_hand_start_px
        v_h_px = (av1 - av0) * _ATLAS_SIZE
        palmar_cy = (av0 + 0.25 * (av1 - av0)) * _ATLAS_SIZE
        dorsal_cy = (av0 + 0.75 * (av1 - av0)) * _ATLAS_SIZE
        u_px_span = 0.105 * v_h_px
        h_span_abs = max(12.0, abs(dx_h))

        def _hx(fu: float) -> float:
            return float(u_hand_start_px + dx_h * fu)

        def _hy(cy: float, u_f: float) -> float:
            return float(cy - u_f * u_px_span)

        def _soft_blob(cx: float, cy: float, rx: float, col_rgba: Tuple[int, int, int, int]) -> None:
            r = max(2.0, float(rx))
            canvas.drawCircle(
                float(cx), float(cy), r,
                skia.Paint(
                    Shader=skia.GradientShader.MakeRadial(
                        center=skia.Point(float(cx), float(cy)),
                        radius=r,
                        colors=[skia.ColorSetARGB(col_rgba[3], col_rgba[0], col_rgba[1], col_rgba[2]), skia.ColorSetARGB(0, col_rgba[0], col_rgba[1], col_rgba[2])],
                        positions=[0.0, 1.0],
                    ),
                    AntiAlias=True,
                ),
            )

        # Phase 121: Pixar warm rosy-peach capillary SSS blush & warm red-sienna web bounce (never muddy grey!)
        warm_r = min(255, int(skin_col[0] * 0.96 + 26))
        warm_g = max(0, int(skin_col[1] * 0.76))
        warm_b = max(0, int(skin_col[2] * 0.70))
        web_r = min(255, int(line_col[0] * 0.95 + 24))
        web_g = max(0, int(line_col[1] * 0.76))
        web_b = max(0, int(line_col[2] * 0.66))
        umber_r = max(0, int(skin_col[0] * 0.56))
        umber_g = max(0, int(skin_col[1] * 0.44))
        umber_b = max(0, int(skin_col[2] * 0.38))
        # Complexion-matched warm subsurface crease & shadow-bed tones anchored to character's own `line_col`
        lum_sk_h = (0.299 * skin_col[0] + 0.587 * skin_col[1] + 0.114 * skin_col[2]) / 255.0
        t_lum_h = max(0.0, min(1.0, (lum_sk_h - 0.20) / 0.74))
        # Gentle alpha compensation so deeper complexions retain equal perceptual softness & legibility
        crease_a_mul = 1.0 + 0.28 * (1.0 - t_lum_h)
        lc_r = max(0, min(255, int(round(line_col[0] * 0.93))))
        lc_g = max(0, min(255, int(round(line_col[1] * 0.88))))
        lc_b = max(0, min(255, int(round(line_col[2] * 0.84))))
        # Warmer, slightly lighter ambient shadow-bed tone so creases sit inside sculpted 3D skin troughs
        sh_cr_r = max(0, min(255, int(round(line_col[0] * 0.98 + skin_col[0] * 0.02))))
        sh_cr_g = max(0, min(255, int(round(line_col[1] * 0.94 + skin_col[1] * 0.04))))
        sh_cr_b = max(0, min(255, int(round(line_col[2] * 0.90 + skin_col[2] * 0.06))))

        # Seamless warm complexion-matched cuff-emergence shadow on bare wrist (both palmar & dorsal halves)
        if long_sleeve:
            cuff_edge_x = (cuff_x + sgn * (0.0112 * _ATLAS_SIZE)) if shirt_style == ShirtStyle.SUIT else cuff_x
            wri_sh_end_x = _hx(0.148)
            sh_x0, sh_x1 = min(cuff_edge_x, wri_sh_end_x), max(cuff_edge_x, wri_sh_end_x)
            if sh_x1 - sh_x0 > 1.0:
                cuff_ao_a0 = max(0, min(255, int(round(40 * crease_a_mul))))
                cuff_ao_a1 = max(0, min(255, int(round(20 * crease_a_mul))))
                cuff_ao_a2 = max(0, min(255, int(round(6 * crease_a_mul))))
                cuff_ao_grad = skia.GradientShader.MakeLinear(
                    points=[skia.Point(float(cuff_edge_x), float(sh_py)), skia.Point(float(wri_sh_end_x), float(sh_py))],
                    colors=[
                        skia.ColorSetARGB(cuff_ao_a0, sh_cr_r, sh_cr_g, sh_cr_b),
                        skia.ColorSetARGB(cuff_ao_a1, sh_cr_r, sh_cr_g, sh_cr_b),
                        skia.ColorSetARGB(cuff_ao_a2, sh_cr_r, sh_cr_g, sh_cr_b),
                        skia.ColorSetARGB(0, sh_cr_r, sh_cr_g, sh_cr_b),
                    ],
                    positions=[0.0, 0.36, 0.70, 1.0],
                )
                canvas.drawRect(
                    skia.Rect(float(sh_x0), float(qy0), float(sh_x1), float(qy1)),
                    skia.Paint(Shader=cuff_ao_grad, AntiAlias=True),
                )

        lit_r = min(255, int(skin_col[0] + (255 - skin_col[0]) * 0.28))
        lit_g = min(255, int(skin_col[1] + (248 - skin_col[1]) * 0.24))
        lit_b = min(255, int(skin_col[2] + (236 - skin_col[2]) * 0.20))

        def _soft_oval(cx: float, cy: float, rx: float, ry: float, col_rgba: Tuple[int, int, int, int]) -> None:
            rx_f, ry_f = max(2.0, float(rx)), max(2.0, float(ry))
            canvas.save()
            canvas.translate(float(cx), float(cy))
            canvas.scale(1.0, ry_f / rx_f)
            canvas.drawCircle(
                0.0, 0.0, rx_f,
                skia.Paint(
                    Shader=skia.GradientShader.MakeRadial(
                        center=skia.Point(0.0, 0.0),
                        radius=rx_f,
                        colors=[
                            skia.ColorSetARGB(col_rgba[3], col_rgba[0], col_rgba[1], col_rgba[2]),
                            skia.ColorSetARGB(0, col_rgba[0], col_rgba[1], col_rgba[2]),
                        ],
                        positions=[0.0, 1.0],
                    ),
                    AntiAlias=True,
                ),
            )
            canvas.restore()

        def _build_smooth_crease_path(pts_in: Tuple[Tuple[float, float], ...]) -> Any:
            """Phase 128: Builds a true C1 smooth spline path for any `len(pts_in) >= 2` (fixes 5-pt straight lines!)."""
            p_out = skia.Path()
            n_p = len(pts_in)
            if n_p == 0:
                return p_out
            p_out.moveTo(pts_in[0][0], pts_in[0][1])
            if n_p == 2:
                p_out.lineTo(pts_in[1][0], pts_in[1][1])
            elif n_p == 3:
                p_out.quadTo(pts_in[1][0], pts_in[1][1], pts_in[2][0], pts_in[2][1])
            elif n_p == 4:
                p_out.cubicTo(
                    pts_in[1][0], pts_in[1][1],
                    pts_in[2][0], pts_in[2][1],
                    pts_in[3][0], pts_in[3][1],
                )
            else:
                for k_pt in range(1, n_p - 2):
                    mx = 0.5 * (pts_in[k_pt][0] + pts_in[k_pt + 1][0])
                    my = 0.5 * (pts_in[k_pt][1] + pts_in[k_pt + 1][1])
                    p_out.quadTo(pts_in[k_pt][0], pts_in[k_pt][1], mx, my)
                p_out.quadTo(pts_in[-2][0], pts_in[-2][1], pts_in[-1][0], pts_in[-1][1])
            return p_out

        def _skin_crease_px(
            pts_px: Tuple[Tuple[float, float], ...],
            width_mul: float,
            core_alpha: int,
            valley_alpha: int = 0,
            lip_off_px: Tuple[float, float] = (0.0, 0.0),
            end_fade_mul: float = 1.0,
            fade_frac: float = 0.17,
        ) -> None:
            """Draws an organic dissolved skin fold: broad soft shadow trough + feathered inner crease + optional lit lip."""
            p = _build_smooth_crease_path(pts_px)
            p0, p1 = skia.Point(pts_px[0][0], pts_px[0][1]), skia.Point(pts_px[-1][0], pts_px[-1][1])
            w_core = max(0.85, h_span_abs * width_mul)
            eff_core_a = max(0, min(255, int(round(core_alpha * crease_a_mul))))
            end_a = max(0, min(255, int(round(eff_core_a * end_fade_mul))))
            ff = max(0.08, min(0.32, float(fade_frac)))

            # 1. Broad feathered ambient fold shadow so the crease dissolves smoothly into surrounding skin
            val_raw = valley_alpha if valley_alpha > 0 else int(round(core_alpha * 0.36))
            val_a = max(0, min(255, int(round(val_raw * crease_a_mul))))
            if val_a >= 3:
                val_end_a = max(0, min(255, int(round(val_a * end_fade_mul))))
                val_grad = skia.GradientShader.MakeLinear(
                    points=[p0, p1],
                    colors=[
                        skia.ColorSetARGB(0, sh_cr_r, sh_cr_g, sh_cr_b),
                        skia.ColorSetARGB(val_a, sh_cr_r, sh_cr_g, sh_cr_b),
                        skia.ColorSetARGB(val_end_a, sh_cr_r, sh_cr_g, sh_cr_b),
                        skia.ColorSetARGB(0, sh_cr_r, sh_cr_g, sh_cr_b),
                    ],
                    positions=[0.0, min(0.42, ff + 0.03), max(0.58, 1.0 - ff - 0.03), 1.0],
                )
                canvas.drawPath(
                    p,
                    skia.Paint(
                        Shader=val_grad,
                        Style=skia.Paint.kStroke_Style,
                        StrokeWidth=w_core * 2.95,
                        StrokeCap=skia.Paint.kRound_Cap,
                        MaskFilter=skia.MaskFilter.MakeBlur(skia.kNormal_BlurStyle, max(1.05, w_core * 1.10)),
                        AntiAlias=True,
                    ),
                )

            # 2. Delicate, softly feathered inner fold line (dissolves organically at tapered tips)
            core_grad = skia.GradientShader.MakeLinear(
                points=[p0, p1],
                colors=[
                    skia.ColorSetARGB(0, lc_r, lc_g, lc_b),
                    skia.ColorSetARGB(eff_core_a, lc_r, lc_g, lc_b),
                    skia.ColorSetARGB(end_a, lc_r, lc_g, lc_b),
                    skia.ColorSetARGB(0, lc_r, lc_g, lc_b),
                ],
                positions=[0.0, ff, 1.0 - ff, 1.0],
            )
            canvas.drawPath(
                p,
                skia.Paint(
                    Shader=core_grad,
                    Style=skia.Paint.kStroke_Style,
                    StrokeWidth=w_core,
                    StrokeCap=skia.Paint.kRound_Cap,
                    MaskFilter=skia.MaskFilter.MakeBlur(skia.kNormal_BlurStyle, max(0.40, w_core * 0.40)),
                    AntiAlias=True,
                ),
            )

            if abs(lip_off_px[0]) > 1e-3 or abs(lip_off_px[1]) > 1e-3:
                l_pts = [(px + lip_off_px[0], py + lip_off_px[1]) for px, py in pts_px]
                pl = _build_smooth_crease_path(l_pts)
                lip_a = max(6, int(round(core_alpha * 0.34)))
                lip_end_a = max(0, min(255, int(round(lip_a * end_fade_mul))))
                lip_grad = skia.GradientShader.MakeLinear(
                    points=[skia.Point(l_pts[0][0], l_pts[0][1]), skia.Point(l_pts[-1][0], l_pts[-1][1])],
                    colors=[
                        skia.ColorSetARGB(0, lit_r, lit_g, lit_b),
                        skia.ColorSetARGB(lip_a, lit_r, lit_g, lit_b),
                        skia.ColorSetARGB(lip_end_a, lit_r, lit_g, lit_b),
                        skia.ColorSetARGB(0, lit_r, lit_g, lit_b),
                    ],
                    positions=[0.0, ff, 1.0 - ff, 1.0],
                )
                canvas.drawPath(
                    pl,
                    skia.Paint(
                        Shader=lip_grad,
                        Style=skia.Paint.kStroke_Style,
                        StrokeWidth=w_core * 0.92,
                        StrokeCap=skia.Paint.kRound_Cap,
                        MaskFilter=skia.MaskFilter.MakeBlur(skia.kNormal_BlurStyle, max(0.35, w_core * 0.35)),
                        AntiAlias=True,
                    ),
                )

        def _skin_crease(
            pts_fu: Tuple[Tuple[float, float], ...],
            width_mul: float,
            core_alpha: int,
            valley_alpha: int = 0,
            lip_dfu: float = 0.0,
            lip_duf: float = 0.0,
        ) -> None:
            pts = tuple((_hx(fu), _hy(palmar_cy, uf)) for fu, uf in pts_fu)
            lip_px = (dx_h * lip_dfu, -u_px_span * lip_duf)
            _skin_crease_px(pts, width_mul, core_alpha, valley_alpha, lip_px)

        # Exact bone-to-atlas projector matching _arm_uv_hand() 1:1 (zero drift across archetypes)
        sfx_h = "L" if is_l else "R"
        uarm_b_h = BONE_INDEX[f"upper_arm_{sfx_h}"]
        hand_b_h = BONE_INDEX[f"hand_{sfx_h}"]
        wri_pos_h = rest.bone_heads[hand_b_h].astype(np.float64)
        ax_h, up_h, _ = _hand_ring_frame(rest.bone_dirs[uarm_b_h], is_l)
        hand_ar_h = _compute_hand_ref_radius(rest, float(rest.arm_r) * 1.04) if is_bare_body else _compute_hand_ref_radius(rest, float(rest.arm_r) / (1.03 if long_sleeve else 0.98) * 1.03)

        def _b_uv_px(p3d: np.ndarray, is_palmar: bool) -> Tuple[float, float]:
            rel = p3d.astype(np.float64) - wri_pos_h
            fu = max(0.0, min(1.0, float(np.dot(rel, ax_h)) / max(1e-4, 2.08 * hand_ar_h)))
            uf = float(np.dot(rel, up_h)) / max(1e-4, 0.540 * hand_ar_h)
            return (_hx(fu), _hy(palmar_cy if is_palmar else dorsal_cy, uf))

        def _b_fu_uf(bone_name: str) -> Tuple[float, float]:
            rel = rest.bone_heads[BONE_INDEX[bone_name]].astype(np.float64) - wri_pos_h
            fu = max(0.0, min(1.0, float(np.dot(rel, ax_h)) / max(1e-4, 2.08 * hand_ar_h)))
            uf = float(np.dot(rel, up_h)) / max(1e-4, 0.540 * hand_ar_h)
            return fu, uf

        # ── A. Matte Palmar Cushions & Bone-Anchored Flexion Creases ──
        t_cmc_fu, t_cmc_uf = _b_fu_uf(f"thumb_cmc_{sfx_h}")
        t_mcp_fu, t_mcp_uf = _b_fu_uf(f"thumb_{sfx_h}")
        t_ip_fu, t_ip_uf = _b_fu_uf(f"thumb_tip_{sfx_h}")
        idx_mcp_fu, idx_mcp_uf = _b_fu_uf(f"index_{sfx_h}")
        mid_mcp_fu, mid_mcp_uf = _b_fu_uf(f"middle_{sfx_h}")
        rng_mcp_fu, rng_mcp_uf = _b_fu_uf(f"ring_{sfx_h}")
        pnk_mcp_fu, pnk_mcp_uf = _b_fu_uf(f"pinky_{sfx_h}")

        # Anchor wrist landmarks directly to the real carpal heel (`base_ring`), never the cuff UV seam
        fu_wri_base = 0.082 if long_sleeve else 0.042

        # Sculpted volumetric palm anatomy: hollow central cup + carpal heel trough + fleshy thenar/hypothenar/MCP mounds
        # Central hollow of palm (soft warm ambient depression between muscle pads)
        _soft_oval(_hx(0.49 * mid_mcp_fu), _hy(palmar_cy, -0.02), h_span_abs * 0.140, u_px_span * 0.40, (sh_cr_r, sh_cr_g, sh_cr_b, 20))
        # Subtle carpal-tunnel heel valley separating thenar & hypothenar wrist pads
        _soft_oval(_hx(fu_wri_base + 0.032), _hy(palmar_cy, 0.02), h_span_abs * 0.068, u_px_span * 0.175, (sh_cr_r, sh_cr_g, sh_cr_b, 16))
        # Sculpted 1st-web (thumb-index) palmar saddle shadow nestled cleanly in the radial cleft
        _soft_oval(_hx(0.72 * idx_mcp_fu), _hy(palmar_cy, 1.02 * idx_mcp_uf), h_span_abs * 0.058, u_px_span * 0.135, (web_r, web_g, web_b, 13))
        # Plump thenar eminence (thumb muscle mound) & hypothenar pad (pinky heel mound)
        _soft_oval(_hx(0.42 * mid_mcp_fu), _hy(palmar_cy, 0.56), h_span_abs * 0.135, u_px_span * 0.33, (warm_r, warm_g, warm_b, 12))
        _soft_oval(_hx(0.40 * mid_mcp_fu), _hy(palmar_cy, 0.58), h_span_abs * 0.100, u_px_span * 0.25, (lit_r, lit_g, lit_b, 14))
        _soft_oval(_hx(0.38 * pnk_mcp_fu), _hy(palmar_cy, 0.78 * pnk_mcp_uf), h_span_abs * 0.115, u_px_span * 0.24, (warm_r, warm_g, warm_b, 11))
        _soft_oval(_hx(0.38 * pnk_mcp_fu), _hy(palmar_cy, 0.78 * pnk_mcp_uf), h_span_abs * 0.085, u_px_span * 0.18, (lit_r, lit_g, lit_b, 13))
        # Distal palmar cushions directly below finger bases (catch soft light above heart line)
        for fu_c, uf_c in (
            (0.90 * idx_mcp_fu, idx_mcp_uf * 0.94),
            (0.90 * mid_mcp_fu, mid_mcp_uf),
            (0.90 * rng_mcp_fu, rng_mcp_uf),
            (0.88 * pnk_mcp_fu, pnk_mcp_uf * 0.94),
        ):
            _soft_oval(_hx(fu_c), _hy(palmar_cy, uf_c), h_span_abs * 0.044, u_px_span * 0.155, (lit_r, lit_g, lit_b, 5))

        # 3 major anatomical palmar lines + realistic palmar & dorsal wrist anatomy
        # Phase 119: Smooth multi-point organic arcs & refined studio subtlety (zero angular drawn-on polylines!)
        # 1. Thenar crease (life line) sweeping gracefully around the teardrop thenar mound to the carpal heel valley
        _skin_crease(
            (
                (0.74 * idx_mcp_fu, 0.86 * idx_mcp_uf),
                (0.64 * mid_mcp_fu, 0.58),
                (0.50 * mid_mcp_fu, 0.34),
                (0.32 * mid_mcp_fu, 0.17),
                (fu_wri_base + 0.025, 0.05),
            ),
            width_mul=0.0040, core_alpha=40, valley_alpha=17,
        )
        # 2. Proximal transverse crease (head line) arcing gently across mid-palm hollow
        _skin_crease(
            (
                (0.75 * idx_mcp_fu, 0.85 * idx_mcp_uf),
                (0.70 * mid_mcp_fu, 0.42),
                (0.64 * mid_mcp_fu, 0.06),
                (0.57 * rng_mcp_fu, -0.28),
                (0.49 * pnk_mcp_fu, 0.74 * pnk_mcp_uf),
            ),
            width_mul=0.0038, core_alpha=38, valley_alpha=15,
        )
        # 3. Distal transverse crease (heart line) curving softly beneath distal palmar cushions
        _skin_crease(
            (
                (0.69 * pnk_mcp_fu, 0.92 * pnk_mcp_uf),
                (0.74 * rng_mcp_fu, -0.42),
                (0.79 * mid_mcp_fu, -0.06),
                (0.84 * mid_mcp_fu, 0.24),
                (0.88 * idx_mcp_fu, 0.52 * idx_mcp_uf),
            ),
            width_mul=0.0040, core_alpha=41, valley_alpha=17,
        )
        # 4. Palmar wrist flexion creases (anatomical distal rascette hugging palm heel + subtle proximal fold)
        _skin_crease(
            (
                (fu_wri_base + 0.010, 0.48),
                (fu_wri_base - 0.003, 0.02),
                (fu_wri_base + 0.010, -0.46),
            ),
            width_mul=0.0034, core_alpha=38, valley_alpha=15,
        )
        if not long_sleeve:
            _skin_crease(
                (
                    (fu_wri_base - 0.018, 0.38),
                    (fu_wri_base - 0.026, 0.01),
                    (fu_wri_base - 0.018, -0.36),
                ),
                width_mul=0.0028, core_alpha=24, valley_alpha=9,
            )

        # 5. Sculpted dorsal wrist anatomy: broad feathered carpal transition shadow, ulnar styloid & radial snuffbox hollow
        # Broad soft dorsal carpal-joint ambient trough (replaces any harsh single wire across back of wrist)
        p_dwri = skia.Path()
        p_dwri.moveTo(_hx(fu_wri_base + 0.024), _hy(dorsal_cy, 0.46))
        p_dwri.quadTo(_hx(fu_wri_base + 0.008), _hy(dorsal_cy, 0.00), _hx(fu_wri_base + 0.022), _hy(dorsal_cy, -0.48))
        dwri_a = max(0, min(255, int(round(16 * crease_a_mul))))
        dwri_grad = skia.GradientShader.MakeLinear(
            points=[
                skia.Point(_hx(fu_wri_base + 0.024), _hy(dorsal_cy, 0.46)),
                skia.Point(_hx(fu_wri_base + 0.022), _hy(dorsal_cy, -0.48)),
            ],
            colors=[
                skia.ColorSetARGB(0, sh_cr_r, sh_cr_g, sh_cr_b),
                skia.ColorSetARGB(dwri_a, sh_cr_r, sh_cr_g, sh_cr_b),
                skia.ColorSetARGB(dwri_a, sh_cr_r, sh_cr_g, sh_cr_b),
                skia.ColorSetARGB(0, sh_cr_r, sh_cr_g, sh_cr_b),
            ],
            positions=[0.0, 0.24, 0.76, 1.0],
        )
        w_dwri = max(2.2, h_span_abs * 0.019)
        canvas.drawPath(
            p_dwri,
            skia.Paint(
                Shader=dwri_grad,
                Style=skia.Paint.kStroke_Style,
                StrokeWidth=w_dwri,
                StrokeCap=skia.Paint.kRound_Cap,
                MaskFilter=skia.MaskFilter.MakeBlur(skia.kNormal_BlurStyle, max(1.6, w_dwri * 0.72)),
                AntiAlias=True,
            ),
        )
        # Ulnar styloid head (soft bony bump on pinky-side of back of wrist) + distal crescent trough
        _soft_oval(_hx(fu_wri_base + 0.016), _hy(dorsal_cy, -0.60), h_span_abs * 0.036, u_px_span * 0.135, (lit_r, lit_g, lit_b, 17))
        _soft_oval(_hx(fu_wri_base + 0.046), _hy(dorsal_cy, -0.48), h_span_abs * 0.044, u_px_span * 0.145, (sh_cr_r, sh_cr_g, sh_cr_b, 16))
        # Sculpted radial anatomical snuffbox hollow (triangular shadow pocket between wrist & thumb metacarpal)
        snuff_a1 = max(0, min(255, int(round(19 * crease_a_mul))))
        snuff_a2 = max(0, min(255, int(round(13 * crease_a_mul))))
        _soft_oval(_hx(fu_wri_base + 0.058), _hy(dorsal_cy, 0.64), h_span_abs * 0.056, u_px_span * 0.165, (sh_cr_r, sh_cr_g, sh_cr_b, snuff_a1))
        _soft_oval(_hx(fu_wri_base + 0.026), _hy(dorsal_cy, 0.48), h_span_abs * 0.042, u_px_span * 0.140, (sh_cr_r, sh_cr_g, sh_cr_b, snuff_a2))
        # Two whisper-faint, staggered dorsal wrist skin micro-folds (dissolved organic texture, never a single drawn line)
        _skin_crease_px(
            (
                (_hx(fu_wri_base + 0.020), _hy(dorsal_cy, 0.30)),
                (_hx(fu_wri_base + 0.013), _hy(dorsal_cy, -0.04)),
                (_hx(fu_wri_base + 0.020), _hy(dorsal_cy, -0.34)),
            ),
            width_mul=0.0024, core_alpha=11, valley_alpha=5,
        )
        _skin_crease_px(
            (
                (_hx(fu_wri_base + 0.006), _hy(dorsal_cy, 0.18)),
                (_hx(fu_wri_base + 0.001), _hy(dorsal_cy, -0.14)),
                (_hx(fu_wri_base + 0.007), _hy(dorsal_cy, -0.40)),
            ),
            width_mul=0.0020, core_alpha=8, valley_alpha=4,
        )

        # Phase 128: Exact Phase-127 8-gon thumb MCP & IP frames (50-deg cant, full palmar wrap, twin IP & nested dorsal arcs!)
        th_mcp_dir_h = np.asarray(rest.bone_dirs[BONE_INDEX[f"thumb_{sfx_h}"]], dtype=np.float64)
        th_mcp_dir_h /= max(1e-6, float(np.linalg.norm(th_mcp_dir_h)))
        th_dir_h = np.asarray(rest.bone_dirs[BONE_INDEX[f"thumb_tip_{sfx_h}"]], dtype=np.float64)
        th_dir_h /= max(1e-6, float(np.linalg.norm(th_dir_h)))
        fwd_h = np.array([0.0, 0.0, 1.0], dtype=np.float64)
        cant_h = math.radians(50.0)

        def _make_th_local_frame(d_ax_t: np.ndarray, cant_blend: float) -> Tuple[np.ndarray, np.ndarray]:
            f0 = fwd_h - d_ax_t * float(np.dot(fwd_h, d_ax_t))
            f0 /= max(1e-6, float(np.linalg.norm(f0)))
            u0 = -up_h + d_ax_t * float(np.dot(up_h, d_ax_t))
            u0 /= max(1e-6, float(np.linalg.norm(u0)))
            fc = f0 * math.cos(cant_h) + u0 * math.sin(cant_h)
            fc /= max(1e-6, float(np.linalg.norm(fc)))
            lf = f0 * (1.0 - cant_blend) + fc * cant_blend
            lf -= d_ax_t * float(np.dot(lf, d_ax_t))
            lf /= max(1e-6, float(np.linalg.norm(lf)))
            ls = np.cross(d_ax_t, lf)
            ls /= max(1e-6, float(np.linalg.norm(ls)))
            if float(np.dot(ls, up_h)) < 0.0:
                ls = -ls
            return lf, ls

        th_fwd_h, th_side_h = _make_th_local_frame(th_dir_h, 1.0)
        # Match manifold.py `_th_frame(0.32)` smoothstep cant onset (`(0.32-0.18)/0.42 = 0.333`)
        _cw_t = 0.333
        loc_fwd_mcp, loc_side_mcp = _make_th_local_frame(th_mcp_dir_h, _cw_t * _cw_t * (3.0 - 2.0 * _cw_t))
        p_mcp_3d = rest.bone_heads[BONE_INDEX[f"thumb_{sfx_h}"]].astype(np.float64)
        p_ip_3d = rest.bone_heads[BONE_INDEX[f"thumb_tip_{sfx_h}"]].astype(np.float64)
        r_th_base = 0.146 * hand_ar_h
        r_th_ip = r_th_base * 0.94

        p_tmcp_cl = p_mcp_3d + (p_ip_3d - p_mcp_3d) * 0.16 - loc_fwd_mcp * (0.12 * r_th_base)
        p_tmcp_palm = p_tmcp_cl + loc_fwd_mcp * (r_th_base * 1.04)
        p_tmcp_dors = p_tmcp_cl - loc_fwd_mcp * (r_th_base * 0.94)

        # Full-width palmar thumb MCP basal crease (wraps cleanly across full thumb width into the purlicue web!)
        _lip_tmcp = tuple(a - b for a, b in zip(_b_uv_px(p_tmcp_palm + th_mcp_dir_h * (r_th_base * 0.14), True), _b_uv_px(p_tmcp_palm, True)))
        _skin_crease_px(
            (
                _b_uv_px(p_tmcp_palm + loc_side_mcp * (r_th_base * 0.68) - th_mcp_dir_h * (r_th_base * 0.08), True),
                _b_uv_px(p_tmcp_palm + th_mcp_dir_h * (r_th_base * 0.06), True),
                _b_uv_px(p_tmcp_palm - loc_side_mcp * (r_th_base * 0.62) + th_mcp_dir_h * (r_th_base * 0.14), True),
            ),
            width_mul=0.0036, core_alpha=42, valley_alpha=17, lip_off_px=_lip_tmcp, fade_frac=0.15,
        )
        # Subtle proximal twin fold hugging the thenar dome transition
        p_tmcp_tw = p_tmcp_palm - th_mcp_dir_h * (r_th_base * 0.24)
        _skin_crease_px(
            (
                _b_uv_px(p_tmcp_tw + loc_side_mcp * (r_th_base * 0.56) - th_mcp_dir_h * (r_th_base * 0.06), True),
                _b_uv_px(p_tmcp_tw + th_mcp_dir_h * (r_th_base * 0.04), True),
                _b_uv_px(p_tmcp_tw - loc_side_mcp * (r_th_base * 0.46) + th_mcp_dir_h * (r_th_base * 0.10), True),
            ),
            width_mul=0.0028, core_alpha=24, valley_alpha=9, fade_frac=0.16,
        )

        # Dorsal thumb base: sculpted 1st dorsal interosseous cushion, paired EPL/EPB tendons with flank shadows & soft MCP dome
        # Plump 1st dorsal interosseous muscle mound between thumb & index metacarpals (catches studio light in Thinking/Crossed poses)
        _soft_oval(_hx(0.56 * idx_mcp_fu), _hy(dorsal_cy, 0.86 * idx_mcp_uf), h_span_abs * 0.068, u_px_span * 0.165, (warm_r, warm_g, warm_b, 9))
        _soft_oval(_hx(0.58 * idx_mcp_fu), _hy(dorsal_cy, 0.84 * idx_mcp_uf), h_span_abs * 0.052, u_px_span * 0.125, (lit_r, lit_g, lit_b, 5))

        # Soft dorsal thumb-index web cleft valley separating 1st & 2nd metacarpals
        p_dweb = skia.Path()
        p_dweb.moveTo(_hx(fu_wri_base + 0.165), _hy(dorsal_cy, 0.94))
        p_dweb.quadTo(_hx(0.74 * idx_mcp_fu), _hy(dorsal_cy, 1.08 * idx_mcp_uf), _hx(0.88 * idx_mcp_fu), _hy(dorsal_cy, 1.02 * idx_mcp_uf))
        dweb_grad = skia.GradientShader.MakeLinear(
            points=[
                skia.Point(_hx(fu_wri_base + 0.130), _hy(dorsal_cy, 0.94)),
                skia.Point(_hx(0.86 * idx_mcp_fu), _hy(dorsal_cy, 1.04 * idx_mcp_uf)),
            ],
            colors=[
                skia.ColorSetARGB(0, sh_cr_r, sh_cr_g, sh_cr_b),
                skia.ColorSetARGB(max(0, min(255, int(round(17 * crease_a_mul)))), sh_cr_r, sh_cr_g, sh_cr_b),
                skia.ColorSetARGB(max(0, min(255, int(round(13 * crease_a_mul)))), sh_cr_r, sh_cr_g, sh_cr_b),
                skia.ColorSetARGB(0, sh_cr_r, sh_cr_g, sh_cr_b),
            ],
            positions=[0.0, 0.30, 0.74, 1.0],
        )
        w_dweb = max(2.0, h_span_abs * 0.017)
        canvas.drawPath(
            p_dweb,
            skia.Paint(
                Shader=dweb_grad,
                Style=skia.Paint.kStroke_Style,
                StrokeWidth=w_dweb,
                StrokeCap=skia.Paint.kRound_Cap,
                MaskFilter=skia.MaskFilter.MakeBlur(skia.kNormal_BlurStyle, max(1.3, w_dweb * 0.65)),
                AntiAlias=True,
            ),
        )

        # Curved Extensor Pollicis Longus (EPL) tendon relief: soft flank shadow trough + curved highlight ridge
        dmcp_px = _b_uv_px(p_tmcp_dors, False)
        dmcp_rad_px = _b_uv_px(p_tmcp_dors + loc_side_mcp * (r_th_base * 0.44), False)
        epl_x0, epl_y0 = _hx(fu_wri_base + 0.018), _hy(dorsal_cy, 0.36)
        epl_cx, epl_cy = _hx(fu_wri_base + 0.095), _hy(dorsal_cy, 0.68)
        # 1) Soft recessed shadow trough hugging the ulnar flank of the EPL tendon (gives real 3D form, not a flat line)
        p_epl_sh = skia.Path()
        p_epl_sh.moveTo(epl_x0, _hy(dorsal_cy, 0.28))
        p_epl_sh.quadTo(epl_cx, _hy(dorsal_cy, 0.58), dmcp_px[0], dmcp_px[1] + u_px_span * 0.08)
        epl_sh_a = max(0, min(255, int(round(14 * crease_a_mul))))
        epl_sh_grad = skia.GradientShader.MakeLinear(
            points=[skia.Point(epl_x0, _hy(dorsal_cy, 0.28)), skia.Point(dmcp_px[0], dmcp_px[1] + u_px_span * 0.08)],
            colors=[
                skia.ColorSetARGB(0, sh_cr_r, sh_cr_g, sh_cr_b),
                skia.ColorSetARGB(epl_sh_a, sh_cr_r, sh_cr_g, sh_cr_b),
                skia.ColorSetARGB(max(0, int(round(epl_sh_a * 0.72))), sh_cr_r, sh_cr_g, sh_cr_b),
                skia.ColorSetARGB(0, sh_cr_r, sh_cr_g, sh_cr_b),
            ],
            positions=[0.0, 0.26, 0.74, 1.0],
        )
        w_epl_sh = max(1.8, h_span_abs * 0.014)
        canvas.drawPath(
            p_epl_sh,
            skia.Paint(
                Shader=epl_sh_grad,
                Style=skia.Paint.kStroke_Style,
                StrokeWidth=w_epl_sh,
                StrokeCap=skia.Paint.kRound_Cap,
                MaskFilter=skia.MaskFilter.MakeBlur(skia.kNormal_BlurStyle, max(1.2, w_epl_sh * 0.65)),
                AntiAlias=True,
            ),
        )
        # 2) Curved EPL dorsal highlight crest
        p_epl = skia.Path()
        p_epl.moveTo(epl_x0, epl_y0)
        p_epl.quadTo(epl_cx, epl_cy, dmcp_px[0], dmcp_px[1])
        epl_grad = skia.GradientShader.MakeLinear(
            points=[skia.Point(epl_x0, epl_y0), skia.Point(dmcp_px[0], dmcp_px[1])],
            colors=[
                skia.ColorSetARGB(0, lit_r, lit_g, lit_b),
                skia.ColorSetARGB(5, lit_r, lit_g, lit_b),
                skia.ColorSetARGB(4, lit_r, lit_g, lit_b),
                skia.ColorSetARGB(0, lit_r, lit_g, lit_b),
            ],
            positions=[0.0, 0.28, 0.76, 1.0],
        )
        w_epl = max(1.3, h_span_abs * 0.0085)
        canvas.drawPath(
            p_epl,
            skia.Paint(
                Shader=epl_grad,
                Style=skia.Paint.kStroke_Style,
                StrokeWidth=w_epl,
                StrokeCap=skia.Paint.kRound_Cap,
                MaskFilter=skia.MaskFilter.MakeBlur(skia.kNormal_BlurStyle, max(0.85, w_epl * 0.62)),
                AntiAlias=True,
            ),
        )
        # 3) Complementary radial EPB/APL tendon border framing the outer edge of the snuffbox hollow
        epb_x0, epb_y0 = _hx(fu_wri_base + 0.028), _hy(dorsal_cy, 0.68)
        p_epb = skia.Path()
        p_epb.moveTo(epb_x0, epb_y0)
        p_epb.quadTo(_hx(fu_wri_base + 0.095), _hy(dorsal_cy, 0.94), dmcp_rad_px[0], dmcp_rad_px[1])
        epb_grad = skia.GradientShader.MakeLinear(
            points=[skia.Point(epb_x0, epb_y0), skia.Point(dmcp_rad_px[0], dmcp_rad_px[1])],
            colors=[
                skia.ColorSetARGB(0, lit_r, lit_g, lit_b),
                skia.ColorSetARGB(5, lit_r, lit_g, lit_b),
                skia.ColorSetARGB(4, lit_r, lit_g, lit_b),
                skia.ColorSetARGB(0, lit_r, lit_g, lit_b),
            ],
            positions=[0.0, 0.28, 0.76, 1.0],
        )
        canvas.drawPath(
            p_epb,
            skia.Paint(
                Shader=epb_grad,
                Style=skia.Paint.kStroke_Style,
                StrokeWidth=w_epl * 0.92,
                StrokeCap=skia.Paint.kRound_Cap,
                MaskFilter=skia.MaskFilter.MakeBlur(skia.kNormal_BlurStyle, max(0.85, w_epl * 0.62)),
                AntiAlias=True,
            ),
        )
        # Dorsal thumb MCP knuckle warm subsurface glow, crown highlight & nested elliptical skin folds
        _soft_blob(dmcp_px[0], dmcp_px[1], h_span_abs * 0.052, (warm_r, warm_g, warm_b, 12))
        _soft_blob(dmcp_px[0], dmcp_px[1], h_span_abs * 0.038, (lit_r, lit_g, lit_b, 8))
        for d_ax_m, bow_m, hw_m, ca_m, va_m in (
            (-0.18, -0.07, 0.56, 15, 6),
            ( 0.04,  0.07, 0.62, 18, 7),
        ):
            p_dm_c = p_tmcp_dors + th_mcp_dir_h * (r_th_base * d_ax_m)
            _skin_crease_px(
                (
                    _b_uv_px(p_dm_c + loc_side_mcp * (r_th_base * hw_m), False),
                    _b_uv_px(p_dm_c + th_mcp_dir_h * (r_th_base * bow_m), False),
                    _b_uv_px(p_dm_c - loc_side_mcp * (r_th_base * hw_m), False),
                ),
                width_mul=0.0026, core_alpha=ca_m, valley_alpha=va_m, fade_frac=0.16,
            )

        # Palmar & dorsal thumb IP joint creases (+ warm vascular subsurface blush & fleshy distal thumb pad highlight)
        p_th_pad_px = _b_uv_px(p_ip_3d + th_dir_h * (0.24 * 0.72 * hand_ar_h) + th_fwd_h * (r_th_ip * 0.65), True)
        _soft_oval(p_th_pad_px[0], p_th_pad_px[1], h_span_abs * 0.050, u_px_span * 0.135, (warm_r, warm_g, warm_b, 12))
        _soft_oval(p_th_pad_px[0], p_th_pad_px[1], h_span_abs * 0.036, u_px_span * 0.105, (lit_r, lit_g, lit_b, 6))
        p_tip_palm_c = p_ip_3d + th_fwd_h * (r_th_ip - 0.13 * r_th_base)
        p_tip_dors_c = p_ip_3d - th_fwd_h * (r_th_ip * 0.86 + 0.13 * r_th_base)
        _lip_tip = tuple(a - b for a, b in zip(_b_uv_px(p_tip_palm_c + th_dir_h * (r_th_ip * 0.13), True), _b_uv_px(p_tip_palm_c, True)))
        # Full-width palmar thumb IP primary + crisp proximal twin with soft lit pillow ridge between!
        _skin_crease_px(
            (
                _b_uv_px(p_tip_palm_c - th_side_h * (r_th_ip * 0.82), True),
                _b_uv_px(p_tip_palm_c + th_dir_h * (r_th_ip * 0.09), True),
                _b_uv_px(p_tip_palm_c + th_side_h * (r_th_ip * 0.82), True),
            ),
            width_mul=0.0038, core_alpha=46, valley_alpha=18, lip_off_px=_lip_tip, fade_frac=0.14,
        )
        p_tip_twin = p_tip_palm_c - th_dir_h * (r_th_ip * 0.24)
        _skin_crease_px(
            (
                _b_uv_px(p_tip_twin - th_side_h * (r_th_ip * 0.72), True),
                _b_uv_px(p_tip_twin + th_dir_h * (r_th_ip * 0.05), True),
                _b_uv_px(p_tip_twin + th_side_h * (r_th_ip * 0.72), True),
            ),
            width_mul=0.0029, core_alpha=30, valley_alpha=11, fade_frac=0.15,
        )
        # Dorsal thumb IP knuckle SSS blush + bony crown highlight + 3 nested concentric curved folds!
        dip_th_px = _b_uv_px(p_tip_dors_c, False)
        _soft_blob(dip_th_px[0], dip_th_px[1], h_span_abs * 0.042, (warm_r, warm_g, warm_b, 14))
        _soft_blob(dip_th_px[0], dip_th_px[1], h_span_abs * 0.028, (lit_r, lit_g, lit_b, 9))
        for d_ax_i, bow_i, hw_i, ca_i, va_i in (
            (-0.22, -0.09, 0.54, 15, 6),
            ( 0.00,  0.03, 0.64, 18, 7),
            ( 0.20,  0.09, 0.52, 13, 5),
        ):
            p_di_c = p_tip_dors_c + th_dir_h * (r_th_ip * d_ax_i)
            _skin_crease_px(
                (
                    _b_uv_px(p_di_c - th_side_h * (r_th_ip * hw_i), False),
                    _b_uv_px(p_di_c + th_dir_h * (r_th_ip * bow_i), False),
                    _b_uv_px(p_di_c + th_side_h * (r_th_ip * hw_i), False),
                ),
                width_mul=0.0024, core_alpha=ca_i, valley_alpha=va_i, fade_frac=0.16,
            )

        # Phase 128: Full-width anatomically authentic palmar finger creases (MCP oblique/double, PIP twin+pillow,
        # DIP curved) & nested concentric oval dorsal PIP/DIP knuckle folds synced 1:1 to 8-gon finger widths!
        for dname, half_u_f, mcp_tilt in (
            ("index",  0.166, -0.009),
            ("middle", 0.172, -0.002),
            ("ring",   0.164,  0.002),
            ("pinky",  0.144,  0.010),
        ):
            fu_m, uf_m = _b_fu_uf(f"{dname}_{sfx_h}")
            fu_p, uf_p = _b_fu_uf(f"{dname}_pip_{sfx_h}")
            fu_d, uf_d = _b_fu_uf(f"{dname}_tip_{sfx_h}")
            fu_mc = fu_m + 0.19 * (fu_p - fu_m)
            # Soft fleshy phalanx pad highlights & warm vascular fingertip subsurface blush
            _soft_oval(_hx(0.50 * (fu_mc + fu_p)), _hy(palmar_cy, 0.5 * (uf_m + uf_p)), h_span_abs * 0.040, u_px_span * (half_u_f * 0.78), (lit_r, lit_g, lit_b, 6))
            _soft_oval(_hx(0.50 * (fu_p + fu_d)), _hy(palmar_cy, 0.5 * (uf_p + uf_d)), h_span_abs * 0.034, u_px_span * (half_u_f * 0.72), (lit_r, lit_g, lit_b, 6))
            _soft_oval(_hx(fu_d + 0.46 * (fu_d - fu_p)), _hy(palmar_cy, uf_d), h_span_abs * 0.044, u_px_span * (half_u_f * 0.86), (warm_r, warm_g, warm_b, 12))
            _soft_oval(_hx(fu_d + 0.46 * (fu_d - fu_p)), _hy(palmar_cy, uf_d), h_span_abs * 0.032, u_px_span * (half_u_f * 0.66), (lit_r, lit_g, lit_b, 6))

            # 1) Palmar MCP basal crease (single slightly oblique arc on Index/Pinky; close double fold on Middle/Ring!)
            hw_mc = half_u_f * 0.88
            _skin_crease(
                (
                    (fu_mc - mcp_tilt, uf_m - hw_mc),
                    (fu_mc + 0.005, uf_m),
                    (fu_mc + mcp_tilt, uf_m + hw_mc),
                ),
                width_mul=0.0036, core_alpha=44, valley_alpha=17, lip_dfu=0.005,
            )
            if dname in ("middle", "ring"):
                _skin_crease(
                    (
                        (fu_mc - 0.011 - mcp_tilt * 0.7, uf_m - hw_mc * 0.82),
                        (fu_mc - 0.007, uf_m),
                        (fu_mc - 0.011 + mcp_tilt * 0.7, uf_m + hw_mc * 0.82),
                    ),
                    width_mul=0.0028, core_alpha=28, valley_alpha=10,
                )

            # 2) Palmar PIP double parallel curved crease + soft lit skin pillow caught between the twin folds!
            hw_p = half_u_f * 0.87
            _soft_oval(_hx(fu_p - 0.002), _hy(palmar_cy, uf_p), h_span_abs * 0.009, u_px_span * (hw_p * 0.78), (lit_r, lit_g, lit_b, 8))
            _skin_crease(
                (
                    (fu_p + 0.004, uf_p - hw_p),
                    (fu_p + 0.010, uf_p),
                    (fu_p + 0.004, uf_p + hw_p),
                ),
                width_mul=0.0037, core_alpha=46, valley_alpha=18, lip_dfu=0.005,
            )
            _skin_crease(
                (
                    (fu_p - 0.009, uf_p - hw_p * 0.86),
                    (fu_p - 0.004, uf_p),
                    (fu_p - 0.009, uf_p + hw_p * 0.86),
                ),
                width_mul=0.0029, core_alpha=33, valley_alpha=12,
            )

            # 3) Palmar DIP curved crease (wrapping ~84% of tapered distal phalanx + whisper proximal echo on mid/ring)
            hw_d = half_u_f * 0.80
            _skin_crease(
                (
                    (fu_d - 0.001, uf_d - hw_d),
                    (fu_d + 0.005, uf_d),
                    (fu_d - 0.001, uf_d + hw_d),
                ),
                width_mul=0.0033, core_alpha=40, valley_alpha=15, lip_dfu=0.004,
            )
            if dname in ("middle", "ring"):
                _skin_crease(
                    (
                        (fu_d - 0.010, uf_d - hw_d * 0.68),
                        (fu_d - 0.006, uf_d),
                        (fu_d - 0.010, uf_d + hw_d * 0.68),
                    ),
                    width_mul=0.0024, core_alpha=18, valley_alpha=6,
                )

            # 4) Dorsal PIP/DIP knuckle SSS blush + bony crown highlight + 3/2 nested concentric elliptical skin folds!
            _soft_oval(_hx(fu_p), _hy(dorsal_cy, uf_p), h_span_abs * 0.036, u_px_span * (half_u_f * 0.84), (warm_r, warm_g, warm_b, 17))
            _soft_oval(_hx(fu_p), _hy(dorsal_cy, uf_p), h_span_abs * 0.022, u_px_span * (half_u_f * 0.56), (lit_r, lit_g, lit_b, 11))
            _soft_oval(_hx(fu_d), _hy(dorsal_cy, uf_d), h_span_abs * 0.028, u_px_span * (half_u_f * 0.72), (warm_r, warm_g, warm_b, 14))
            _soft_oval(_hx(fu_d), _hy(dorsal_cy, uf_d), h_span_abs * 0.018, u_px_span * (half_u_f * 0.48), (lit_r, lit_g, lit_b, 9))
            _soft_oval(_hx(fu_d + 0.36 * (fu_d - fu_p)), _hy(dorsal_cy, uf_d), h_span_abs * 0.032, u_px_span * (half_u_f * 0.76), (warm_r, warm_g, warm_b, 15))
            # 3 nested concentric elliptical arcs over dorsal PIP knuckle (concave proximal, central crest, convex distal)
            for df_end, df_mid, hw_k, ca_k, va_k in (
                (-0.006, -0.012, 0.54, 17, 7),
                (-0.001,  0.003, 0.63, 21, 8),
                ( 0.007,  0.013, 0.52, 16, 6),
            ):
                _skin_crease_px(
                    (
                        (_hx(fu_p + df_end), _hy(dorsal_cy, uf_p - half_u_f * hw_k)),
                        (_hx(fu_p + df_mid), _hy(dorsal_cy, uf_p)),
                        (_hx(fu_p + df_end), _hy(dorsal_cy, uf_p + half_u_f * hw_k)),
                    ),
                    width_mul=0.0023, core_alpha=ca_k, valley_alpha=va_k, fade_frac=0.16,
                )
            # 2 delicate nested curved arcs over dorsal DIP knuckle
            for df_end, df_mid, hw_k, ca_k, va_k in (
                (-0.004, -0.009, 0.50, 15, 5),
                ( 0.004,  0.008, 0.48, 14, 5),
            ):
                _skin_crease_px(
                    (
                        (_hx(fu_d + df_end), _hy(dorsal_cy, uf_d - half_u_f * hw_k)),
                        (_hx(fu_d + df_mid), _hy(dorsal_cy, uf_d)),
                        (_hx(fu_d + df_end), _hy(dorsal_cy, uf_d + half_u_f * hw_k)),
                    ),
                    width_mul=0.0020, core_alpha=ca_k, valley_alpha=va_k, fade_frac=0.16,
                )

        # ── B. Complexion-Matched Soft Web Clefts (Real 3D Contact AO Separates Fingers Dynamically) ──
        mcp_pairs = (
            ((idx_mcp_fu, idx_mcp_uf), (mid_mcp_fu, mid_mcp_uf)),
            ((mid_mcp_fu, mid_mcp_uf), (rng_mcp_fu, rng_mcp_uf)),
            ((rng_mcp_fu, rng_mcp_uf), (pnk_mcp_fu, pnk_mcp_uf)),
        )
        for cy_side, is_palmar_side in ((palmar_cy, True), (dorsal_cy, False)):
            wb_a = max(0, min(255, int(round((15 if is_palmar_side else 11) * crease_a_mul))))
            for (fa, ua), (fb, ub) in mcp_pairs:
                fu_wb = 0.5 * (fa + fb) - 0.025
                uf_wb = 0.5 * (ua + ub)
                # Warm red-sienna subsurface web bounce (eliminates muddy grey shadow slits!)
                _soft_oval(_hx(fu_wb), _hy(cy_side, uf_wb), h_span_abs * 0.032, u_px_span * 0.052, (web_r, web_g, web_b, wb_a))

        # ── C. Phase 121: Pixar Dorsal Extensor Tendons, Inter-Metacarpal Valleys & Warm SSS Knuckle Domes ──
        for (fa_d, ua_d), (fb_d, ub_d) in mcp_pairs:
            vx0, vy0 = _hx(0.14), _hy(dorsal_cy, 0.22 * (ua_d + ub_d))
            vx1, vy1 = _hx(0.5 * (fa_d + fb_d) - 0.03), _hy(dorsal_cy, 0.5 * (ua_d + ub_d))
            val_d_grad = skia.GradientShader.MakeLinear(
                points=[skia.Point(vx0, vy0), skia.Point(vx1, vy1)],
                colors=[
                    skia.ColorSetARGB(0, web_r, web_g, web_b),
                    skia.ColorSetARGB(18, web_r, web_g, web_b),
                    skia.ColorSetARGB(15, web_r, web_g, web_b),
                    skia.ColorSetARGB(0, web_r, web_g, web_b),
                ],
                positions=[0.0, 0.25, 0.78, 1.0],
            )
            w_vd = max(1.8, h_span_abs * 0.014)
            canvas.drawLine(
                vx0, vy0, vx1, vy1,
                skia.Paint(
                    Shader=val_d_grad,
                    Style=skia.Paint.kStroke_Style,
                    StrokeWidth=w_vd,
                    StrokeCap=skia.Paint.kRound_Cap,
                    MaskFilter=skia.MaskFilter.MakeBlur(skia.kNormal_BlurStyle, max(1.1, w_vd * 0.58)),
                    AntiAlias=True,
                ),
            )
        for fu_m, uf_m, uf_start in (
            (idx_mcp_fu, idx_mcp_uf,  0.14),
            (mid_mcp_fu, mid_mcp_uf,  0.04),
            (rng_mcp_fu, rng_mcp_uf, -0.05),
            (pnk_mcp_fu, pnk_mcp_uf, -0.14),
        ):
            tx0, ty0 = _hx(0.11), _hy(dorsal_cy, uf_start)
            tx1, ty1 = _hx(fu_m - 0.015), _hy(dorsal_cy, uf_m)
            td_grad = skia.GradientShader.MakeLinear(
                points=[skia.Point(tx0, ty0), skia.Point(tx1, ty1)],
                colors=[
                    skia.ColorSetARGB(0, lit_r, lit_g, lit_b),
                    skia.ColorSetARGB(26, lit_r, lit_g, lit_b),
                    skia.ColorSetARGB(21, lit_r, lit_g, lit_b),
                    skia.ColorSetARGB(0, lit_r, lit_g, lit_b),
                ],
                positions=[0.0, 0.25, 0.78, 1.0],
            )
            w_td = max(1.25, h_span_abs * 0.0074)
            canvas.drawLine(
                tx0, ty0, tx1, ty1,
                skia.Paint(
                    Shader=td_grad,
                    Style=skia.Paint.kStroke_Style,
                    StrokeWidth=w_td,
                    StrokeCap=skia.Paint.kRound_Cap,
                    MaskFilter=skia.MaskFilter.MakeBlur(skia.kNormal_BlurStyle, max(0.65, w_td * 0.50)),
                    AntiAlias=True,
                ),
            )
            _soft_blob(_hx(fu_m - 0.012), _hy(dorsal_cy, uf_m), h_span_abs * 0.062, (warm_r, warm_g, warm_b, 18))
            _soft_blob(_hx(fu_m - 0.012), _hy(dorsal_cy, uf_m), h_span_abs * 0.044, (lit_r, lit_g, lit_b, 11))

        # Biologically accurate universal nail palette across all complexions (pale -> light -> medium -> tan -> olive -> brown -> dark -> deep):
        # Translucent vascular rose-peach/rosy-taupe nail bed + pale milky lunula + natural warm keratin ivory free edge
        bed_prox_r = 142.0 + (242.0 - 142.0) * (t_lum_h ** 0.72)
        bed_prox_g = 104.0 + (192.0 - 104.0) * (t_lum_h ** 0.78)
        bed_prox_b =  94.0 + (180.0 -  94.0) * (t_lum_h ** 0.80)
        bed_mid_r  = 166.0 + (250.0 - 166.0) * (t_lum_h ** 0.70)
        bed_mid_g  = 128.0 + (214.0 - 128.0) * (t_lum_h ** 0.75)
        bed_mid_b  = 116.0 + (202.0 - 116.0) * (t_lum_h ** 0.78)
        tip_tgt_r  = 184.0 + (253.0 - 184.0) * (t_lum_h ** 0.76)
        tip_tgt_g  = 162.0 + (246.0 - 162.0) * (t_lum_h ** 0.76)
        tip_tgt_b  = 144.0 + (236.0 - 144.0) * (t_lum_h ** 0.76)

        nail_prox_r = max(0, min(255, int(round(bed_prox_r * 0.82 + skin_col[0] * 0.18))))
        nail_prox_g = max(0, min(255, int(round(bed_prox_g * 0.82 + skin_col[1] * 0.18))))
        nail_prox_b = max(0, min(255, int(round(bed_prox_b * 0.82 + skin_col[2] * 0.18))))
        nail_r      = max(0, min(255, int(round(bed_mid_r  * 0.85 + skin_col[0] * 0.15))))
        nail_g      = max(0, min(255, int(round(bed_mid_g  * 0.85 + skin_col[1] * 0.15))))
        nail_b      = max(0, min(255, int(round(bed_mid_b  * 0.85 + skin_col[2] * 0.15))))
        nail_tip_r  = max(0, min(255, int(round(tip_tgt_r  * 0.86 + skin_col[0] * 0.14))))
        nail_tip_g  = max(0, min(255, int(round(tip_tgt_g  * 0.86 + skin_col[1] * 0.14))))
        nail_tip_b  = max(0, min(255, int(round(tip_tgt_b  * 0.86 + skin_col[2] * 0.14))))
        lun_r = max(0, min(255, int(round(nail_r * 0.42 + tip_tgt_r * 0.58))))
        lun_g = max(0, min(255, int(round(nail_g * 0.42 + tip_tgt_g * 0.58))))
        lun_b = max(0, min(255, int(round(nail_b * 0.42 + tip_tgt_b * 0.58))))

        # Complexion-matched warm nail shadow tones anchored directly to `line_col` (same warm shade family as skin creases, never black!)
        sulc_r = max(20, min(215, int(round(line_col[0] * 0.95))))
        sulc_g = max(14, min(176, int(round(line_col[1] * 0.90))))
        sulc_b = max(10, min(154, int(round(line_col[2] * 0.86))))
        sulc_deep_r = max(16, min(195, int(round(line_col[0] * 0.84))))
        sulc_deep_g = max(11, min(156, int(round(line_col[1] * 0.77))))
        sulc_deep_b = max(8,  min(134, int(round(line_col[2] * 0.72))))
        nail_sh_mul = 1.0 + 0.24 * (1.0 - t_lum_h)

        def _na(base_a: float) -> int:
            return max(0, min(255, int(round(base_a * nail_sh_mul))))

        v_c_arm_px = (av0 + 0.50 * (av1 - av0)) * _ATLAS_SIZE
        # Realistic broad anatomical nail beds (~62-68% dorsal finger width, strictly distal to DIP joint & inside tip dome)
        digit_nail_beds = (
            ("index",  0.804, 0.954, 0.64),
            ("middle", 0.802, 0.956, 0.66),
            ("ring",   0.804, 0.954, 0.64),
            ("pinky",  0.808, 0.950, 0.62),
            ("thumb",  0.642, 0.916, 0.70),
        )
        fallback_specs = {
            "index":  (0.848,  0.778, 0.052, 0.215, 0.0),
            "middle": (0.902,  0.223, 0.056, 0.222, 0.0),
            "ring":   (0.828, -0.322, 0.052, 0.212, 0.0),
            "pinky":  (0.684, -0.818, 0.042, 0.184, 0.0),
            "thumb":  (0.346,  1.608, 0.056, 0.185, math.degrees(math.atan2(-u_px_span * 0.12, dx_h * 0.05))),
        }

        # Broad anatomical squoval nail contour (rounded cuticle U, parallel lateral walls, gently rounded tip)
        unit_nail = skia.Path()
        unit_nail.moveTo(-1.00, 0.00)
        unit_nail.cubicTo(-1.00, -0.58, -0.78, -0.94, -0.28, -0.96)
        unit_nail.cubicTo(0.24, -0.98, 0.62, -0.95, 0.84, -0.74)
        unit_nail.cubicTo(0.98, -0.54, 1.00, -0.26, 1.00, 0.00)
        unit_nail.cubicTo(1.00, 0.26, 0.98, 0.54, 0.84, 0.74)
        unit_nail.cubicTo(0.62, 0.95, 0.24, 0.98, -0.28, 0.96)
        unit_nail.cubicTo(-0.78, 0.94, -1.00, 0.58, -1.00, 0.00)
        unit_nail.close()

        # Deep recessed cuticle U & lateral nail-fold grooves
        unit_fold = skia.Path()
        unit_fold.moveTo(0.76, -0.82)
        unit_fold.cubicTo(0.48, -0.95, 0.10, -0.97, -0.28, -0.96)
        unit_fold.cubicTo(-0.78, -0.94, -1.00, -0.58, -1.00, 0.00)
        unit_fold.cubicTo(-1.00, 0.58, -0.78, 0.94, -0.28, 0.96)
        unit_fold.cubicTo(0.10, 0.97, 0.48, 0.95, 0.76, 0.82)

        # Raised outer eponychium & lateral skin-fold catchlight outside the recessed shadow pocket
        unit_eponychium = skia.Path()
        unit_eponychium.moveTo(0.64, -1.04)
        unit_eponychium.cubicTo(0.32, -1.14, -0.06, -1.14, -0.38, -1.14)
        unit_eponychium.cubicTo(-0.90, -1.10, -1.18, -0.66, -1.18, 0.00)
        unit_eponychium.cubicTo(-1.18, 0.66, -0.90, 1.10, -0.38, 1.14)
        unit_eponychium.cubicTo(-0.06, 1.14, 0.32, 1.14, 0.64, 1.04)

        # Delicate distal free-edge underside cast-shadow arc (sits just beyond the overhanging nail tip)
        unit_tip_shadow = skia.Path()
        unit_tip_shadow.moveTo(0.76, -0.82)
        unit_tip_shadow.cubicTo(0.96, -0.62, 1.06, -0.30, 1.06, 0.00)
        unit_tip_shadow.cubicTo(1.06, 0.30, 0.96, 0.62, 0.76, 0.82)

        _has_3d_hand_nails = bool(
            getattr(hyb_data, "nails_data", None) is not None
            and getattr(hyb_data.nails_data, "n_hand_nails", 0) > 0
        )
        for dname, base_f, tip_f, w_f in digit_nail_beds:
            frame = _fit_digit_nail_uv_frame(
                ren_verts_uv, ren_uvs_uv, ren_bids_uv, ren_bws_uv, rest,
                is_l, v_c_arm_px, dname, base_f, tip_f, w_f,
            )
            if frame is not None:
                (nx, ny), (vax_x, vax_y), (vsd_x, vsd_y) = frame
            else:
                fu_n, uf_n, nl_fu, nw_uf, ang_d = fallback_specs[dname]
                nx, ny = _hx(fu_n), _hy(dorsal_cy, uf_n)
                hw_fb = max(2.25, 0.5 * h_span_abs * nl_fu)
                hh_fb = max(1.75, 0.5 * u_px_span * nw_uf)
                sx_fb = -1.0 if (is_l and abs(ang_d) <= 1e-3) else 1.0
                rad_d = math.radians(ang_d)
                ca_d, sa_d = math.cos(rad_d), math.sin(rad_d)
                vax_x, vax_y = ca_d * hw_fb * sx_fb, sa_d * hw_fb * sx_fb
                vsd_x, vsd_y = -sa_d * hh_fb, ca_d * hh_fb

            def _uv_pt(u_n: float, v_n: float) -> skia.Point:
                return skia.Point(float(nx + vax_x * u_n + vsd_x * v_n), float(ny + vax_y * u_n + vsd_y * v_n))

            m_uv = skia.Matrix.MakeAll(vax_x, vsd_x, nx, vax_y, vsd_y, ny, 0.0, 0.0, 1.0)
            nail_path = skia.Path(unit_nail)
            nail_path.transform(m_uv)
            fold_path = skia.Path(unit_fold)
            fold_path.transform(m_uv)
            lip_path = skia.Path(unit_eponychium)
            lip_path.transform(m_uv)
            tip_sh_path = skia.Path(unit_tip_shadow)
            tip_sh_path.transform(m_uv)

            px_ax = math.hypot(vax_x, vax_y)
            px_sd = math.hypot(vsd_x, vsd_y)
            min_half = max(2.5, min(px_ax, px_sd))

            # 0. Warm fingertip blush + soft complexion-matched pocket AO + delicate distal overhang + pillowed cuticle lip
            _soft_blob(nx, ny, max(px_ax, px_sd) * 1.32, (warm_r, warm_g, warm_b, 14))
            # 0a. Soft hyponychium cast shadow directly beneath the overhanging distal free edge
            tip_sh_grad = skia.GradientShader.MakeLinear(
                points=[_uv_pt(0.76, 0.0), _uv_pt(1.08, 0.0)],
                colors=[
                    skia.ColorSetARGB(0, sulc_r, sulc_g, sulc_b),
                    skia.ColorSetARGB(_na(28), sulc_r, sulc_g, sulc_b),
                    skia.ColorSetARGB(_na(36), sulc_r, sulc_g, sulc_b),
                ],
                positions=[0.0, 0.55, 1.0],
            )
            canvas.drawPath(
                tip_sh_path,
                skia.Paint(
                    Shader=tip_sh_grad,
                    Style=skia.Paint.kStroke_Style,
                    StrokeWidth=max(1.15, min_half * 0.15),
                    StrokeCap=skia.Paint.kRound_Cap,
                    MaskFilter=skia.MaskFilter.MakeBlur(skia.kNormal_BlurStyle, max(0.50, min_half * 0.14)),
                    AntiAlias=True,
                ),
            )
            # 0b. Broad feathered outer ambient depression where skin curves gently into the nail pocket
            outer_shadow_grad = skia.GradientShader.MakeLinear(
                points=[_uv_pt(-1.10, 0.0), _uv_pt(0.76, 0.0)],
                colors=[
                    skia.ColorSetARGB(_na(46), sulc_r, sulc_g, sulc_b),
                    skia.ColorSetARGB(_na(24), sulc_r, sulc_g, sulc_b),
                    skia.ColorSetARGB(0, sulc_r, sulc_g, sulc_b),
                ],
                positions=[0.0, 0.60, 1.0],
            )
            canvas.drawPath(
                fold_path,
                skia.Paint(
                    Shader=outer_shadow_grad,
                    Style=skia.Paint.kStroke_Style,
                    StrokeWidth=max(1.85, min_half * 0.28),
                    StrokeCap=skia.Paint.kRound_Cap,
                    MaskFilter=skia.MaskFilter.MakeBlur(skia.kNormal_BlurStyle, max(0.75, min_half * 0.20)),
                    AntiAlias=True,
                ),
            )
            # 0c. Raised outer eponychium & paronychium skin-fold catchlight (3D pillowed cuticle lip)
            lip_grad = skia.GradientShader.MakeLinear(
                points=[_uv_pt(-1.18, 0.0), _uv_pt(0.66, 0.0)],
                colors=[
                    skia.ColorSetARGB(58, lit_r, lit_g, lit_b),
                    skia.ColorSetARGB(30, lit_r, lit_g, lit_b),
                    skia.ColorSetARGB(0, lit_r, lit_g, lit_b),
                ],
                positions=[0.0, 0.56, 1.0],
            )
            canvas.drawPath(
                lip_path,
                skia.Paint(
                    Shader=lip_grad,
                    Style=skia.Paint.kStroke_Style,
                    StrokeWidth=max(1.05, min_half * 0.15),
                    StrokeCap=skia.Paint.kRound_Cap,
                    MaskFilter=skia.MaskFilter.MakeBlur(skia.kNormal_BlurStyle, max(0.36, min_half * 0.07)),
                    AntiAlias=True,
                ),
            )

            if _has_3d_hand_nails:
                continue

            # 1. Translucent living rose-peach/taupe keratin nail plate blending softly into fingertip skin
            plate_grad = skia.GradientShader.MakeLinear(
                points=[_uv_pt(-1.0, 0.0), _uv_pt(1.0, 0.0)],
                colors=[
                    skia.ColorSetARGB(230, nail_prox_r, nail_prox_g, nail_prox_b),
                    skia.ColorSetARGB(240, nail_r, nail_g, nail_b),
                    skia.ColorSetARGB(246, nail_tip_r, nail_tip_g, nail_tip_b),
                ],
                positions=[0.0, 0.64, 1.0],
            )
            canvas.drawPath(nail_path, skia.Paint(Shader=plate_grad, AntiAlias=True))

            # 2. Clipped 3D plate curvature, warm cuticle overhang shadow, lunula, free-edge crescent & glossy sheen
            canvas.save()
            canvas.clipPath(nail_path, doAntiAlias=True)

            # 2a. Gentle transverse cylindrical curvature roll-off across the convex keratin shell
            cyl_grad = skia.GradientShader.MakeLinear(
                points=[_uv_pt(0.0, -1.00), _uv_pt(0.0, 1.00)],
                colors=[
                    skia.ColorSetARGB(_na(28), sulc_r, sulc_g, sulc_b),
                    skia.ColorSetARGB(_na(7), sulc_r, sulc_g, sulc_b),
                    skia.ColorSetARGB(0, sulc_r, sulc_g, sulc_b),
                    skia.ColorSetARGB(_na(7), sulc_r, sulc_g, sulc_b),
                    skia.ColorSetARGB(_na(28), sulc_r, sulc_g, sulc_b),
                ],
                positions=[0.0, 0.24, 0.50, 0.76, 1.0],
            )
            canvas.drawPath(nail_path, skia.Paint(Shader=cyl_grad, AntiAlias=True))

            # 2b. Soft warm proximal cuticle hood overhang shadow falling gently onto the nail base
            hood_grad = skia.GradientShader.MakeLinear(
                points=[_uv_pt(-1.02, 0.0), _uv_pt(-0.52, 0.0)],
                colors=[
                    skia.ColorSetARGB(_na(46), sulc_deep_r, sulc_deep_g, sulc_deep_b),
                    skia.ColorSetARGB(_na(16), sulc_r, sulc_g, sulc_b),
                    skia.ColorSetARGB(0, sulc_r, sulc_g, sulc_b),
                ],
                positions=[0.0, 0.46, 1.0],
            )
            canvas.drawPath(nail_path, skia.Paint(Shader=hood_grad, AntiAlias=True))

            # 2c. Soft internal recessed skin-fold bevel along cuticle & lateral nail walls
            pocket_grad = skia.GradientShader.MakeLinear(
                points=[_uv_pt(-1.0, 0.0), _uv_pt(0.74, 0.0)],
                colors=[
                    skia.ColorSetARGB(_na(40), sulc_deep_r, sulc_deep_g, sulc_deep_b),
                    skia.ColorSetARGB(_na(20), sulc_r, sulc_g, sulc_b),
                    skia.ColorSetARGB(0, sulc_r, sulc_g, sulc_b),
                ],
                positions=[0.0, 0.58, 1.0],
            )
            canvas.drawPath(
                fold_path,
                skia.Paint(
                    Shader=pocket_grad,
                    Style=skia.Paint.kStroke_Style,
                    StrokeWidth=max(1.30, min_half * 0.22),
                    StrokeCap=skia.Paint.kRound_Cap,
                    MaskFilter=skia.MaskFilter.MakeBlur(skia.kNormal_BlurStyle, max(0.50, min_half * 0.13)),
                    AntiAlias=True,
                ),
            )

            canvas.save()
            canvas.concat(m_uv)
            # Natural bright milky-white lunula at base
            lun_sigma = max(0.05, 0.42 / min_half)
            lun_specs = {
                "thumb":  (-1.08, 0.62, 0.54, 148),
                "index":  (-1.08, 0.50, 0.45, 112),
                "middle": (-1.08, 0.52, 0.47, 116),
                "ring":   (-1.08, 0.40, 0.39, 84),
                "pinky":  (-1.08, 0.32, 0.33, 62),
            }
            lx_0, lw_d, lry_d, la_d = lun_specs.get(dname, (-1.08, 0.46, 0.42, 88))
            if la_d > 0:
                canvas.drawOval(
                    skia.Rect.MakeXYWH(lx_0, -lry_d, lw_d, lry_d * 2.0),
                    skia.Paint(
                        Color=skia.ColorSetARGB(la_d, lun_r, lun_g, lun_b),
                        MaskFilter=skia.MaskFilter.MakeBlur(skia.kNormal_BlurStyle, lun_sigma),
                        AntiAlias=True,
                    ),
                )

            # Natural translucent keratin free-edge crescent (~16-18% distal smile tip) calibrated per skin tone
            w_edge_l = 0.02 + 0.07 * t_lum_h
            tip_edge_r = min(255, int(round(nail_tip_r * (1.0 - w_edge_l) + 246 * w_edge_l)))
            tip_edge_g = min(255, int(round(nail_tip_g * (1.0 - w_edge_l) + 238 * w_edge_l)))
            tip_edge_b = min(255, int(round(nail_tip_b * (1.0 - w_edge_l) + 228 * w_edge_l)))
            tip_mid_a = max(78, min(118, int(round(86 + 22 * t_lum_h))))
            tip_end_a = max(138, min(186, int(round(148 + 32 * t_lum_h))))
            tip_grad = skia.GradientShader.MakeLinear(
                points=[skia.Point(0.58, 0.0), skia.Point(1.0, 0.0)],
                colors=[
                    skia.ColorSetARGB(0, nail_r, nail_g, nail_b),
                    skia.ColorSetARGB(tip_mid_a, nail_tip_r, nail_tip_g, nail_tip_b),
                    skia.ColorSetARGB(tip_end_a, tip_edge_r, tip_edge_g, tip_edge_b),
                ],
                positions=[0.0, 0.36, 1.0],
            )
            smile_path = skia.Path()
            smile_path.moveTo(0.58, -1.00)
            smile_path.quadTo(0.80, 0.0, 0.58, 1.00)
            smile_path.lineTo(1.02, 1.00)
            smile_path.lineTo(1.02, -1.00)
            smile_path.close()
            canvas.drawPath(
                smile_path,
                skia.Paint(
                    Shader=tip_grad,
                    MaskFilter=skia.MaskFilter.MakeBlur(skia.kNormal_BlurStyle, max(0.025, 0.25 / min_half)),
                    AntiAlias=True,
                ),
            )
            hypo_path = skia.Path()
            hypo_path.moveTo(0.55, -0.92)
            hypo_path.quadTo(0.77, 0.0, 0.55, 0.92)
            canvas.drawPath(
                hypo_path,
                skia.Paint(
                    Color=skia.ColorSetARGB(42, warm_r, warm_g, warm_b),
                    Style=skia.Paint.kStroke_Style,
                    StrokeWidth=0.064,
                    StrokeCap=skia.Paint.kRound_Cap,
                    MaskFilter=skia.MaskFilter.MakeBlur(skia.kNormal_BlurStyle, max(0.035, 0.28 / min_half)),
                    AntiAlias=True,
                ),
            )

            # Longitudinal studio keratin sheen (keeps clean white nails feeling volumetric & glossy)
            canvas.save()
            canvas.translate(0.02, -0.24)
            canvas.scale(1.0, 0.16 / 0.66)
            canvas.drawCircle(
                0.0, 0.0, 0.66,
                skia.Paint(
                    Shader=skia.GradientShader.MakeRadial(
                        center=skia.Point(0.0, 0.0),
                        radius=0.66,
                        colors=[
                            skia.ColorSetARGB(88, 255, 250, 244),
                            skia.ColorSetARGB(36, 255, 248, 240),
                            skia.ColorSetARGB(0, 255, 248, 240),
                        ],
                        positions=[0.0, 0.42, 1.0],
                    ),
                    AntiAlias=True,
                ),
            )
            canvas.restore()

            canvas.save()
            canvas.translate(0.08, 0.42)
            canvas.scale(1.0, 0.12 / 0.44)
            canvas.drawCircle(
                0.0, 0.0, 0.44,
                skia.Paint(
                    Shader=skia.GradientShader.MakeRadial(
                        center=skia.Point(0.0, 0.0),
                        radius=0.44,
                        colors=[skia.ColorSetARGB(50, 255, 250, 244), skia.ColorSetARGB(0, 255, 250, 244)],
                        positions=[0.0, 1.0],
                    ),
                    AntiAlias=True,
                ),
            )
            canvas.restore()
            canvas.restore()
            canvas.restore()

            # 3. Delicate complexion-matched recessed cuticle U-groove & lateral nail folds (zero dark/black ink ring)
            sw_fold = max(0.82, min_half * 0.076)
            sulcus_grad = skia.GradientShader.MakeLinear(
                points=[_uv_pt(-1.04, 0.0), _uv_pt(0.74, 0.0)],
                colors=[
                    skia.ColorSetARGB(_na(96), sulc_deep_r, sulc_deep_g, sulc_deep_b),
                    skia.ColorSetARGB(_na(58), sulc_r, sulc_g, sulc_b),
                    skia.ColorSetARGB(0, sulc_r, sulc_g, sulc_b),
                ],
                positions=[0.0, 0.62, 1.0],
            )
            canvas.drawPath(
                fold_path,
                skia.Paint(
                    Shader=sulcus_grad,
                    Style=skia.Paint.kStroke_Style,
                    StrokeWidth=sw_fold,
                    StrokeCap=skia.Paint.kRound_Cap,
                    MaskFilter=skia.MaskFilter.MakeBlur(skia.kNormal_BlurStyle, max(0.32, sw_fold * 0.34)),
                    AntiAlias=True,
                ),
            )
            # Ultra-soft feathered lateral contact seam fading completely to 0 at the ivory free tip
            rim_grad = skia.GradientShader.MakeLinear(
                points=[_uv_pt(-1.00, 0.0), _uv_pt(0.92, 0.0)],
                colors=[
                    skia.ColorSetARGB(_na(18), sulc_r, sulc_g, sulc_b),
                    skia.ColorSetARGB(_na(10), sulc_r, sulc_g, sulc_b),
                    skia.ColorSetARGB(0, sulc_r, sulc_g, sulc_b),
                ],
                positions=[0.0, 0.58, 1.0],
            )
            canvas.drawPath(
                nail_path,
                skia.Paint(
                    Shader=rim_grad,
                    Style=skia.Paint.kStroke_Style,
                    StrokeWidth=max(0.55, min_half * 0.044),
                    MaskFilter=skia.MaskFilter.MakeBlur(skia.kNormal_BlurStyle, 0.24),
                    AntiAlias=True,
                ),
            )

        canvas.restore()




_BODY_NORM_SIZE: int = 1024
_BODY_ROUGH_SIZE: int = 1024


def _draw_segment_ridge_height(
    h_map: np.ndarray,
    x0: float,
    y0: float,
    x1: float,
    y1: float,
    sigma_px: float,
    amp: float,
) -> None:
    """Adds a smooth Gaussian-profiled ridge (`amp > 0`) or crease (`amp < 0`) along a 2D pixel segment."""
    H, W = h_map.shape
    pad = max(3, int(math.ceil(sigma_px * 3.0)))
    ix0 = max(0, int(math.floor(min(x0, x1))) - pad)
    ix1 = min(W, int(math.ceil(max(x0, x1))) + pad + 1)
    iy0 = max(0, int(math.floor(min(y0, y1))) - pad)
    iy1 = min(H, int(math.ceil(max(y0, y1))) + pad + 1)
    if ix1 <= ix0 or iy1 <= iy0:
        return
    xs = np.arange(ix0, ix1, dtype=np.float32)[None, :] + 0.5
    ys = np.arange(iy0, iy1, dtype=np.float32)[:, None] + 0.5
    dx = float(x1 - x0)
    dy = float(y1 - y0)
    l2 = max(1e-6, dx * dx + dy * dy)
    t = np.clip(((xs - x0) * dx + (ys - y0) * dy) / l2, 0.0, 1.0)
    px = x0 + t * dx
    py = y0 + t * dy
    d2 = (xs - px) ** 2 + (ys - py) ** 2
    end_env = np.maximum(0.0, np.sin(math.pi * t)) ** 0.55
    inv_2s2 = 0.5 / max(0.25, float(sigma_px) ** 2)
    h_map[iy0:iy1, ix0:ix1] += float(amp) * end_env * np.exp(-d2 * inv_2s2)


def _draw_oval_field(
    field: np.ndarray,
    cx: float,
    cy: float,
    rx: float,
    ry: float,
    amp: float,
) -> None:
    """Adds an anisotropic 2D Gaussian oval bump/dip into `field` in O(rx*ry) time."""
    H, W = field.shape
    rx_f = max(1.0, float(rx))
    ry_f = max(1.0, float(ry))
    ix0 = max(0, int(math.floor(cx - 2.8 * rx_f)))
    ix1 = min(W, int(math.ceil(cx + 2.8 * rx_f)) + 1)
    iy0 = max(0, int(math.floor(cy - 2.8 * ry_f)))
    iy1 = min(H, int(math.ceil(cy + 2.8 * ry_f)) + 1)
    if ix1 <= ix0 or iy1 <= iy0:
        return
    xs = (np.arange(ix0, ix1, dtype=np.float32)[None, :] + 0.5 - float(cx)) / rx_f
    ys = (np.arange(iy0, iy1, dtype=np.float32)[:, None] + 0.5 - float(cy)) / ry_f
    field[iy0:iy1, ix0:ix1] += float(amp) * np.exp(-0.5 * (xs * xs + ys * ys))


def _resolve_hand_uv_layout(body: Any, is_l: bool, size: int) -> Tuple[float, float, float, float, float, float, Any]:
    """Computes exact 1:1 hand UV pixel projection parameters matching `_arm_uv_hand()` on `BareBodyData`."""
    rest = body.mesh.rest_pose
    au0, av0, au1, av1 = UV_HYB_ARM_L if is_l else UV_HYB_ARM_R
    u_sh_frac = float(getattr(body, "arm_uv_sh_frac", 0.08))
    u_span_frac = float(getattr(body, "arm_uv_span_frac", 0.62))
    u_sh = (au1 - (au1 - au0) * u_sh_frac) if is_l else (au0 + (au1 - au0) * u_sh_frac)
    u_len_uv = (au1 - au0) * u_span_frac
    u_hand_start_px = ((u_sh - u_len_uv - 0.015) if is_l else (u_sh + u_len_uv + 0.015)) * float(size)
    u_out_px = ((au0 + 0.010) if is_l else (au1 - 0.010)) * float(size)
    dx_h = u_out_px - u_hand_start_px
    v_h_px = (av1 - av0) * float(size)
    palmar_cy = (av0 + 0.25 * (av1 - av0)) * float(size)
    dorsal_cy = (av0 + 0.75 * (av1 - av0)) * float(size)
    u_px_span = 0.105 * v_h_px

    sfx = "L" if is_l else "R"
    uarm_b = BONE_INDEX[f"upper_arm_{sfx}"]
    hand_b = BONE_INDEX[f"hand_{sfx}"]
    wri_pos = rest.bone_heads[hand_b].astype(np.float64)
    ax_h, up_h, _ = _hand_ring_frame(rest.bone_dirs[uarm_b], is_l)
    hand_ar = _compute_hand_ref_radius(rest, float(rest.arm_r) * 1.04)

    def _b_fu_uf(bone_name: str) -> Tuple[float, float]:
        rel = rest.bone_heads[BONE_INDEX[bone_name]].astype(np.float64) - wri_pos
        fu = max(0.0, min(1.0, float(np.dot(rel, ax_h)) / max(1e-4, 2.08 * hand_ar)))
        uf = float(np.dot(rel, up_h)) / max(1e-4, 0.540 * hand_ar)
        return fu, uf

    return u_hand_start_px, dx_h, palmar_cy, dorsal_cy, u_px_span, v_h_px, _b_fu_uf


def build_body_3d_normal_map(
    body: Any,
    cfg: Any = None,
    size: int = _BODY_NORM_SIZE,
) -> np.ndarray:
    """
    Phase 121: Synthesizes a deterministic `(size, size, 3)` uint8 tangent-space normal map aligned 1:1
    with `body_atlas` UVs (`(128, 128, 255)` strictly flat outside the hand patches).
    Sculpts Pixar-grade hand micro-relief: dorsal extensor tendon ridges, MCP/PIP/DIP knuckle domes &
    delicate concentric knuckle folds, ulnar styloid bump, palmar flexion creases, and fine skin micro-grain.
    """
    h_map = np.zeros((size, size), dtype=np.float32)

    for is_l in (True, False):
        sfx = "L" if is_l else "R"
        u_h0, dx_h, palmar_cy, dorsal_cy, u_px_span, _, _b_fu_uf = _resolve_hand_uv_layout(body, is_l, size)
        h_span = max(8.0, abs(dx_h))
        hx = lambda fu: u_h0 + dx_h * fu
        hy = lambda cy, uf: cy - uf * u_px_span

        idx_fu, idx_uf = _b_fu_uf(f"index_{sfx}")
        mid_fu, mid_uf = _b_fu_uf(f"middle_{sfx}")
        rng_fu, rng_uf = _b_fu_uf(f"ring_{sfx}")
        pnk_fu, pnk_uf = _b_fu_uf(f"pinky_{sfx}")

        # 1. Dorsal extensor digitorum tendon ridges & inter-metacarpal valleys
        for fu_m, uf_m, uf_0 in (
            (idx_fu, idx_uf, 0.14),
            (mid_fu, mid_uf, 0.04),
            (rng_fu, rng_uf, -0.05),
            (pnk_fu, pnk_uf, -0.14),
        ):
            _draw_segment_ridge_height(
                h_map, hx(0.10), hy(dorsal_cy, uf_0), hx(fu_m - 0.015), hy(dorsal_cy, uf_m),
                sigma_px=max(1.2, h_span * 0.010), amp=0.22,
            )
            _draw_oval_field(
                h_map, hx(fu_m - 0.010), hy(dorsal_cy, uf_m),
                rx=h_span * 0.036, ry=u_px_span * 0.095, amp=0.24,
            )

        for (fa, ua), (fb, ub) in (
            ((idx_fu, idx_uf), (mid_fu, mid_uf)),
            ((mid_fu, mid_uf), (rng_fu, rng_uf)),
            ((rng_fu, rng_uf), (pnk_fu, pnk_uf)),
        ):
            _draw_segment_ridge_height(
                h_map, hx(0.14), hy(dorsal_cy, 0.24 * (ua + ub)),
                hx(0.5 * (fa + fb) - 0.02), hy(dorsal_cy, 0.5 * (ua + ub)),
                sigma_px=max(1.5, h_span * 0.014), amp=-0.16,
            )

        # Ulnar styloid dorsal bony bump + radial snuffbox hollow
        _draw_oval_field(h_map, hx(0.062), hy(dorsal_cy, -0.60), rx=h_span * 0.032, ry=u_px_span * 0.11, amp=0.20)
        _draw_oval_field(h_map, hx(0.095), hy(dorsal_cy, 0.62), rx=h_span * 0.040, ry=u_px_span * 0.13, amp=-0.16)

        def _draw_quad_curve_height(
            p0_xy: Tuple[float, float], p1_xy: Tuple[float, float], p2_xy: Tuple[float, float],
            sigma_px: float, amp: float, n_seg: int = 4,
        ) -> None:
            pts_c = []
            for ki in range(n_seg + 1):
                tt = ki / float(n_seg)
                om = 1.0 - tt
                qx = om * om * p0_xy[0] + 2.0 * om * tt * p1_xy[0] + tt * tt * p2_xy[0]
                qy = om * om * p0_xy[1] + 2.0 * om * tt * p1_xy[1] + tt * tt * p2_xy[1]
                pts_c.append((qx, qy))
            for (xa, ya), (xb, yb) in zip(pts_c[:-1], pts_c[1:]):
                _draw_segment_ridge_height(h_map, xa, ya, xb, yb, sigma_px=sigma_px, amp=amp)

        # 2. Phase 128: Full-width curved palmar finger creases (true per-joint `uf_m/uf_p/uf_d`, twin PIP + lip ridge!)
        #    & concentric oval dorsal PIP/DIP knuckle micro-folds synced 1:1 with the albedo atlas!
        for dname, hw, mcp_tilt in (
            ("index",  0.166, -0.009),
            ("middle", 0.172, -0.002),
            ("ring",   0.164,  0.002),
            ("pinky",  0.144,  0.010),
        ):
            fu_m, uf_m = _b_fu_uf(f"{dname}_{sfx}")
            fu_p, uf_p = _b_fu_uf(f"{dname}_pip_{sfx}")
            fu_d, uf_d = _b_fu_uf(f"{dname}_tip_{sfx}")
            # 3 nested curved dorsal PIP knuckle micro-folds + subtle bony crown bump
            _draw_oval_field(h_map, hx(fu_p), hy(dorsal_cy, uf_p), rx=h_span * 0.018, ry=u_px_span * hw * 0.45, amp=0.06)
            for df_end, df_mid, hw_k, a_k in (
                (-0.006, -0.012, 0.54, -0.11),
                (-0.001,  0.003, 0.63, -0.15),
                ( 0.007,  0.013, 0.52, -0.10),
            ):
                _draw_quad_curve_height(
                    (hx(fu_p + df_end), hy(dorsal_cy, uf_p - hw * hw_k)),
                    (hx(fu_p + df_mid), hy(dorsal_cy, uf_p)),
                    (hx(fu_p + df_end), hy(dorsal_cy, uf_p + hw * hw_k)),
                    sigma_px=max(0.80, h_span * 0.0048), amp=a_k,
                )
            # 2 nested curved dorsal DIP knuckle micro-folds
            for df_end, df_mid, hw_k, a_k in ((-0.004, -0.009, 0.50, -0.09), (0.004, 0.008, 0.48, -0.09)):
                _draw_quad_curve_height(
                    (hx(fu_d + df_end), hy(dorsal_cy, uf_d - hw * hw_k)),
                    (hx(fu_d + df_mid), hy(dorsal_cy, uf_d)),
                    (hx(fu_d + df_end), hy(dorsal_cy, uf_d + hw * hw_k)),
                    sigma_px=max(0.75, h_span * 0.0044), amp=a_k,
                )
            # Full-width palmar MCP (aligned to `uf_m`), twin PIP + raised pillow (`uf_p`), & DIP (`uf_d`)!
            fu_mc = fu_m + 0.19 * (fu_p - fu_m)
            hw_mc = hw * 0.88
            _draw_quad_curve_height(
                (hx(fu_mc - mcp_tilt), hy(palmar_cy, uf_m - hw_mc)),
                (hx(fu_mc + 0.005), hy(palmar_cy, uf_m)),
                (hx(fu_mc + mcp_tilt), hy(palmar_cy, uf_m + hw_mc)),
                sigma_px=max(0.90, h_span * 0.0058), amp=-0.16,
            )
            if dname in ("middle", "ring"):
                _draw_quad_curve_height(
                    (hx(fu_mc - 0.011 - mcp_tilt * 0.7), hy(palmar_cy, uf_m - hw_mc * 0.82)),
                    (hx(fu_mc - 0.007), hy(palmar_cy, uf_m)),
                    (hx(fu_mc - 0.011 + mcp_tilt * 0.7), hy(palmar_cy, uf_m + hw_mc * 0.82)),
                    sigma_px=max(0.80, h_span * 0.0048), amp=-0.10,
                )
            hw_p = hw * 0.87
            _draw_oval_field(h_map, hx(fu_p - 0.002), hy(palmar_cy, uf_p), rx=h_span * 0.008, ry=u_px_span * hw_p * 0.72, amp=0.055)
            _draw_quad_curve_height(
                (hx(fu_p + 0.004), hy(palmar_cy, uf_p - hw_p)),
                (hx(fu_p + 0.010), hy(palmar_cy, uf_p)),
                (hx(fu_p + 0.004), hy(palmar_cy, uf_p + hw_p)),
                sigma_px=max(0.90, h_span * 0.0058), amp=-0.18,
            )
            _draw_quad_curve_height(
                (hx(fu_p - 0.009), hy(palmar_cy, uf_p - hw_p * 0.86)),
                (hx(fu_p - 0.004), hy(palmar_cy, uf_p)),
                (hx(fu_p - 0.009), hy(palmar_cy, uf_p + hw_p * 0.86)),
                sigma_px=max(0.82, h_span * 0.0050), amp=-0.12,
            )
            hw_d = hw * 0.80
            _draw_quad_curve_height(
                (hx(fu_d - 0.001), hy(palmar_cy, uf_d - hw_d)),
                (hx(fu_d + 0.005), hy(palmar_cy, uf_d)),
                (hx(fu_d - 0.001), hy(palmar_cy, uf_d + hw_d)),
                sigma_px=max(0.85, h_span * 0.0052), amp=-0.15,
            )

        # 2b. Phase 128: Full-width Thumb MCP & IP palmar + dorsal knuckle relief in normal map!
        rest_n = body.mesh.rest_pose
        wri_p_n = rest_n.bone_heads[BONE_INDEX[f"hand_{sfx}"]].astype(np.float64)
        ax_n, up_n, fwd_n = _hand_ring_frame(rest_n.bone_dirs[BONE_INDEX[f"upper_arm_{sfx}"]], is_l)
        hand_ar_n = _compute_hand_ref_radius(rest_n, float(rest_n.arm_r) * 1.04)
        def _pt3_uv(p3: np.ndarray, is_palm_n: bool) -> Tuple[float, float]:
            rel = p3 - wri_p_n
            fu_n = max(0.0, min(1.0, float(np.dot(rel, ax_n)) / max(1e-4, 2.08 * hand_ar_n)))
            uf_n = float(np.dot(rel, up_n)) / max(1e-4, 0.540 * hand_ar_n)
            return (hx(fu_n), hy(palmar_cy if is_palm_n else dorsal_cy, uf_n))
        cant_n = math.radians(50.0)
        def _th_fr_n(d_t: np.ndarray, cb: float) -> Tuple[np.ndarray, np.ndarray]:
            f0 = fwd_n - d_t * float(np.dot(fwd_n, d_t)); f0 /= max(1e-6, float(np.linalg.norm(f0)))
            u0 = -up_n + d_t * float(np.dot(up_n, d_t)); u0 /= max(1e-6, float(np.linalg.norm(u0)))
            fc = f0 * math.cos(cant_n) + u0 * math.sin(cant_n); fc /= max(1e-6, float(np.linalg.norm(fc)))
            lf = f0 * (1.0 - cb) + fc * cb; lf -= d_t * float(np.dot(lf, d_t)); lf /= max(1e-6, float(np.linalg.norm(lf)))
            ls = np.cross(d_t, lf); ls /= max(1e-6, float(np.linalg.norm(ls)))
            if float(np.dot(ls, up_n)) < 0.0: ls = -ls
            return lf, ls
        d_tmcp_n = rest_n.bone_dirs[BONE_INDEX[f"thumb_{sfx}"]].astype(np.float64); d_tmcp_n /= max(1e-6, float(np.linalg.norm(d_tmcp_n)))
        d_tip_n = rest_n.bone_dirs[BONE_INDEX[f"thumb_tip_{sfx}"]].astype(np.float64); d_tip_n /= max(1e-6, float(np.linalg.norm(d_tip_n)))
        p_tmcp_n = rest_n.bone_heads[BONE_INDEX[f"thumb_{sfx}"]].astype(np.float64)
        p_tip_n = rest_n.bone_heads[BONE_INDEX[f"thumb_tip_{sfx}"]].astype(np.float64)
        r_th_n = 0.146 * hand_ar_n; r_tip_n = r_th_n * 0.94
        lf_m, ls_m = _th_fr_n(d_tmcp_n, 0.26)
        lf_i, ls_i = _th_fr_n(d_tip_n, 1.0)
        p_mc_cl = p_tmcp_n + (p_tip_n - p_tmcp_n) * 0.16 - lf_m * (0.12 * r_th_n)
        p_mc_p = p_mc_cl + lf_m * (r_th_n * 1.04)
        p_mc_d = p_mc_cl - lf_m * (r_th_n * 0.94)
        _draw_quad_curve_height(
            _pt3_uv(p_mc_p + ls_m * (r_th_n * 0.68) - d_tmcp_n * (r_th_n * 0.08), True),
            _pt3_uv(p_mc_p + d_tmcp_n * (r_th_n * 0.06), True),
            _pt3_uv(p_mc_p - ls_m * (r_th_n * 0.62) + d_tmcp_n * (r_th_n * 0.14), True),
            sigma_px=max(0.90, h_span * 0.0056), amp=-0.15,
        )
        for d_am, bm, hwm, am in ((-0.18, -0.07, 0.56, -0.09), (0.04, 0.07, 0.62, -0.11)):
            pmc = p_mc_d + d_tmcp_n * (r_th_n * d_am)
            _draw_quad_curve_height(
                _pt3_uv(pmc + ls_m * (r_th_n * hwm), False),
                _pt3_uv(pmc + d_tmcp_n * (r_th_n * bm), False),
                _pt3_uv(pmc - ls_m * (r_th_n * hwm), False),
                sigma_px=max(0.80, h_span * 0.0046), amp=am,
            )
        p_ip_p = p_tip_n + lf_i * (r_tip_n - 0.13 * r_th_n)
        p_ip_d = p_tip_n - lf_i * (r_tip_n * 0.86 + 0.13 * r_th_n)
        _draw_quad_curve_height(
            _pt3_uv(p_ip_p - ls_i * (r_tip_n * 0.82), True),
            _pt3_uv(p_ip_p + d_tip_n * (r_tip_n * 0.09), True),
            _pt3_uv(p_ip_p + ls_i * (r_tip_n * 0.82), True),
            sigma_px=max(0.90, h_span * 0.0058), amp=-0.18,
        )
        p_ip_tw = p_ip_p - d_tip_n * (r_tip_n * 0.24)
        _draw_quad_curve_height(
            _pt3_uv(p_ip_tw - ls_i * (r_tip_n * 0.72), True),
            _pt3_uv(p_ip_tw + d_tip_n * (r_tip_n * 0.05), True),
            _pt3_uv(p_ip_tw + ls_i * (r_tip_n * 0.72), True),
            sigma_px=max(0.80, h_span * 0.0048), amp=-0.11,
        )
        for d_ai, bi, hwi, ai in ((-0.22, -0.09, 0.54, -0.10), (0.00, 0.03, 0.64, -0.13), (0.20, 0.09, 0.52, -0.09)):
            pic = p_ip_d + d_tip_n * (r_tip_n * d_ai)
            _draw_quad_curve_height(
                _pt3_uv(pic - ls_i * (r_tip_n * hwi), False),
                _pt3_uv(pic + d_tip_n * (r_tip_n * bi), False),
                _pt3_uv(pic + ls_i * (r_tip_n * hwi), False),
                sigma_px=max(0.78, h_span * 0.0046), amp=ai,
            )

        # 3. Smooth curved palmar major life/head/heart creases & plump thenar/hypothenar domes
        _draw_oval_field(h_map, hx(0.40 * mid_fu), hy(palmar_cy, 0.56), rx=h_span * 0.11, ry=u_px_span * 0.28, amp=0.18)
        _draw_oval_field(h_map, hx(0.38 * pnk_fu), hy(palmar_cy, 0.78 * pnk_uf), rx=h_span * 0.095, ry=u_px_span * 0.22, amp=0.14)
        for p0_f, p1_f, p2_f in (
            ((0.74 * idx_fu, 0.86 * idx_uf), (0.50 * mid_fu, 0.34), (0.068, 0.05)),
            ((0.75 * idx_fu, 0.85 * idx_uf), (0.64 * mid_fu, 0.06), (0.49 * pnk_fu, 0.74 * pnk_uf)),
            ((0.69 * pnk_fu, 0.92 * pnk_uf), (0.79 * mid_fu, -0.06), (0.88 * idx_fu, 0.52 * idx_uf)),
        ):
            _draw_quad_curve_height(
                (hx(p0_f[0]), hy(palmar_cy, p0_f[1])),
                (hx(p1_f[0]), hy(palmar_cy, p1_f[1])),
                (hx(p2_f[0]), hy(palmar_cy, p2_f[1])),
                sigma_px=max(1.05, h_span * 0.0070), amp=-0.16, n_seg=6,
            )

        # 4. Ultra-fine deterministic micro-skin grain strictly clipped inside each hand UV sub-rect
        au0, av0, au1, av1 = UV_HYB_ARM_L if is_l else UV_HYB_ARM_R
        x_lo = max(0, int(math.floor(min(u_h0, (au0 if is_l else au1) * size))))
        x_hi = min(size, int(math.ceil(max(u_h0, (au0 if is_l else au1) * size))))
        y_lo = max(0, int(math.floor(av0 * size)))
        y_hi = min(size, int(math.ceil(av1 * size)))
        if x_hi > x_lo and y_hi > y_lo:
            gx = np.arange(x_lo, x_hi, dtype=np.float32)[None, :] * 0.42
            gy = np.arange(y_lo, y_hi, dtype=np.float32)[:, None] * 0.42
            grain = (
                0.55 * np.sin(gx * 2.1 + np.cos(gy * 1.9)) * np.cos(gy * 2.3 - np.sin(gx * 1.7))
                + 0.45 * np.cos((gx * 3.5 - gy * 3.1) * 0.92)
            ) * 0.018
            h_map[y_lo:y_hi, x_lo:x_hi] += grain

    # Finite-difference tangent-space normals (strictly (128, 128, 255) wherever h_map == 0!)
    dh_dx = np.zeros_like(h_map)
    dh_dy = np.zeros_like(h_map)
    dh_dx[:, 1:-1] = 0.5 * (h_map[:, 2:] - h_map[:, :-2])
    dh_dy[1:-1, :] = 0.5 * (h_map[2:, :] - h_map[:-2, :])
    strength = 1.85
    nx = -dh_dx * strength
    ny = -dh_dy * strength
    nz = np.ones_like(h_map, dtype=np.float32)
    n_len = np.maximum(1e-6, np.sqrt(nx * nx + ny * ny + nz * nz))
    nx /= n_len
    ny /= n_len
    nz /= n_len
    rgb = np.stack([
        np.clip(np.round((nx * 0.5 + 0.5) * 255.0), 0.0, 255.0),
        np.clip(np.round((ny * 0.5 + 0.5) * 255.0), 0.0, 255.0),
        np.clip(np.round((nz * 0.5 + 0.5) * 255.0), 0.0, 255.0),
    ], axis=-1).astype(np.uint8)
    return np.ascontiguousarray(rgb)


def build_body_3d_roughness_map(
    body: Any,
    cfg: Any = None,
    size: int = _BODY_ROUGH_SIZE,
) -> np.ndarray:
    """
    Phase 121: Synthesizes a deterministic `(size, size, 3)` uint8 spatially varying PBR roughness map
    aligned 1:1 with `body_atlas` UVs (`0.64` exact baseline everywhere outside hands; taut bony satin sheen
    `~0.50..0.55` over dorsal knuckles, tendon crests & fingertips; velvety matte `~0.70..0.74` in palm hollow & webs).
    """
    rough = np.full((size, size), 0.64, dtype=np.float32)
    for is_l in (True, False):
        sfx = "L" if is_l else "R"
        u_h0, dx_h, palmar_cy, dorsal_cy, u_px_span, _, _b_fu_uf = _resolve_hand_uv_layout(body, is_l, size)
        h_span = max(8.0, abs(dx_h))
        hx = lambda fu: u_h0 + dx_h * fu
        hy = lambda cy, uf: cy - uf * u_px_span

        idx_fu, idx_uf = _b_fu_uf(f"index_{sfx}")
        mid_fu, mid_uf = _b_fu_uf(f"middle_{sfx}")
        rng_fu, rng_uf = _b_fu_uf(f"ring_{sfx}")
        pnk_fu, pnk_uf = _b_fu_uf(f"pinky_{sfx}")

        for fu_m, uf_m, uf_0 in (
            (idx_fu, idx_uf, 0.14),
            (mid_fu, mid_uf, 0.04),
            (rng_fu, rng_uf, -0.05),
            (pnk_fu, pnk_uf, -0.14),
        ):
            _draw_oval_field(rough, hx(fu_m - 0.012), hy(dorsal_cy, uf_m), rx=h_span * 0.042, ry=u_px_span * 0.11, amp=-0.11)
            _draw_segment_ridge_height(
                rough, hx(0.11), hy(dorsal_cy, uf_0), hx(fu_m - 0.015), hy(dorsal_cy, uf_m),
                sigma_px=max(1.4, h_span * 0.012), amp=-0.065,
            )
        _draw_oval_field(rough, hx(0.062), hy(dorsal_cy, -0.60), rx=h_span * 0.036, ry=u_px_span * 0.12, amp=-0.085)

        for dname, hw in (("index", 0.166), ("middle", 0.172), ("ring", 0.164), ("pinky", 0.144)):
            fu_m, uf_m = _b_fu_uf(f"{dname}_{sfx}")
            fu_p, uf_p = _b_fu_uf(f"{dname}_pip_{sfx}")
            fu_d, uf_d = _b_fu_uf(f"{dname}_tip_{sfx}")
            # Satin sheen on taut dorsal PIP/DIP knuckle crowns & fingertip pads; slightly matte inside palmar flexion folds
            _draw_oval_field(rough, hx(fu_p), hy(dorsal_cy, uf_p), rx=h_span * 0.028, ry=u_px_span * hw * 0.68, amp=-0.105)
            _draw_oval_field(rough, hx(fu_d), hy(dorsal_cy, uf_d), rx=h_span * 0.022, ry=u_px_span * hw * 0.60, amp=-0.090)
            _draw_oval_field(rough, hx(fu_d + 0.44 * (fu_d - fu_p)), hy(palmar_cy, uf_d), rx=h_span * 0.038, ry=u_px_span * hw * 0.72, amp=-0.065)
            fu_mc = fu_m + 0.19 * (fu_p - fu_m)
            for fc_r, uf_r, hw_r in ((fu_mc, uf_m, hw * 0.85), (fu_p, uf_p, hw * 0.85), (fu_d, uf_d, hw * 0.76)):
                _draw_segment_ridge_height(
                    rough, hx(fc_r), hy(palmar_cy, uf_r - hw_r),
                    hx(fc_r), hy(palmar_cy, uf_r + hw_r),
                    sigma_px=max(1.1, h_span * 0.008), amp=0.065,
                )
        # Thumb dorsal IP/MCP taut satin sheen & palmar thumb pad satin
        t_mcp_fu_r, t_mcp_uf_r = _b_fu_uf(f"thumb_{sfx}")
        t_ip_fu_r, t_ip_uf_r = _b_fu_uf(f"thumb_tip_{sfx}")
        _draw_oval_field(rough, hx(t_mcp_fu_r), hy(dorsal_cy, t_mcp_uf_r), rx=h_span * 0.032, ry=u_px_span * 0.11, amp=-0.085)
        _draw_oval_field(rough, hx(t_ip_fu_r), hy(dorsal_cy, t_ip_uf_r), rx=h_span * 0.026, ry=u_px_span * 0.095, amp=-0.095)
        _draw_oval_field(rough, hx(t_ip_fu_r + 0.08), hy(palmar_cy, t_ip_uf_r), rx=h_span * 0.036, ry=u_px_span * 0.105, amp=-0.060)

        _draw_oval_field(rough, hx(0.49 * mid_fu), hy(palmar_cy, -0.02), rx=h_span * 0.14, ry=u_px_span * 0.38, amp=0.075)
        for (fa, ua), (fb, ub) in (
            ((idx_fu, idx_uf), (mid_fu, mid_uf)),
            ((mid_fu, mid_uf), (rng_fu, rng_uf)),
            ((rng_fu, rng_uf), (pnk_fu, pnk_uf)),
        ):
            _draw_oval_field(rough, hx(0.5 * (fa + fb) - 0.02), hy(palmar_cy, 0.5 * (ua + ub)), rx=h_span * 0.032, ry=u_px_span * 0.055, amp=0.09)
            _draw_oval_field(rough, hx(0.5 * (fa + fb) - 0.02), hy(dorsal_cy, 0.5 * (ua + ub)), rx=h_span * 0.032, ry=u_px_span * 0.055, amp=0.07)

    r_u8 = np.clip(np.round(np.clip(rough, 0.44, 0.82) * 255.0), 0.0, 255.0).astype(np.uint8)
    rgb = np.stack([r_u8, r_u8, r_u8], axis=-1)
    return np.ascontiguousarray(rgb)


def _should_use_layered_garments(cfg: Any) -> bool:
    """Returns True when independent layered 3D cloth shells over bare anatomical body are active (Phase 2 & 3)."""
    if cfg is None or getattr(cfg, "bare_body_preview", False):
        return False
    if not getattr(cfg, "layered_garments", False):
        return False
    st = cfg.effective_shirt_style() if hasattr(cfg, "effective_shirt_style") else getattr(cfg, "shirt_style", ShirtStyle.T_SHIRT)
    return st in (
        ShirtStyle.T_SHIRT,
        ShirtStyle.TANK_TOP,
        ShirtStyle.SUIT,
        ShirtStyle.DRESS_SHIRT,
        ShirtStyle.HOODIE,
    )


def _draw_layered_garment_atlas(
    atlas: Surface,
    rig: Any,
    hyb_data: BareBodyData,
    garment: GarmentShellData,
    cfg: Any,
) -> None:
    """
    Bakes studio-tailored pure-cloth UV atlas for Phase-2 open-hemmed 3D garment shells (`T_SHIRT` & `TANK_TOP`):
      - Dedicated ribbed collar UV strip (`UV_GARMENT_COLLAR`) matching armhole trim or knit crew rib.
      - Subtle cotton-jersey fabric depth, pectoral/side-seam tailoring contour & curved double-needle waist hem.
      - Full preset signature details (athlete twin V-chevrons, punk lightning bolt, casual stitched pocket, child star).
    """
    canvas = atlas.canvas
    canvas.clear(skia.ColorSetARGB(0, 0, 0, 0))

    shirt_style = garment.shirt_style
    shirt_col = (cfg.effective_outer_color() if hasattr(cfg, "effective_outer_color") else tuple(int(c) for c in getattr(cfg, "shirt_color", (65, 105, 225))[:3])) if cfg else (65, 105, 225)
    torso_part = rig.body_parts.get("torso")
    fill_base = getattr(torso_part, "color", shirt_col) if torso_part is not None else shirt_col
    fill_rgb = tuple(int(c) for c in fill_base[:3])
    sleeve_rgb = tuple(int(c) for c in (cfg.get_sleeve_color() if (cfg and hasattr(cfg, "get_sleeve_color")) else shirt_col)[:3])
    cid = str(getattr(cfg, "character_id", "") or "").lower() if cfg else ""
    body_t = getattr(cfg, "body_type", BodyType.AVERAGE) if cfg else BodyType.AVERAGE
    sleeve_mode = str(getattr(garment, "sleeve_mode", "") or ("sleeveless" if not garment.has_sleeves else ("long" if getattr(garment, "is_long_sleeve", False) else "short")))
    is_tank = not garment.has_sleeves
    is_long_slv = bool(getattr(garment, "is_long_sleeve", False))
    is_full_wrist = (sleeve_mode == "long")
    is_rolled_cuff = (sleeve_mode == "rolled")
    is_suit = (shirt_style == ShirtStyle.SUIT)
    is_dress = (shirt_style == ShirtStyle.DRESS_SHIRT)
    is_hoodie = (shirt_style == ShirtStyle.HOODIE)
    is_tailored_torso = is_suit or is_dress or is_hoodie
    is_athlete = (shirt_style == ShirtStyle.TANK_TOP) and is_tank and (cid == "athlete" or body_t == BodyType.STOCKY)
    is_punk = (shirt_style == ShirtStyle.TANK_TOP) and is_tank and (cid == "punk")
    is_child = (shirt_style == ShirtStyle.T_SHIRT) and (cid == "child" or body_t == BodyType.CHILD)
    is_casual = (shirt_style == ShirtStyle.T_SHIRT) and (cid == "casual")

    tw_2d = max(1e-4, float(hyb_data.torso_w_2d))
    th_2d = max(1e-4, float(hyb_data.torso_h_2d))
    tor_uv_span = 0.84
    r_c, g_c, b_c = fill_rgb
    dark_cloth = rgb_luminance(fill_rgb) < 85.0
    sh_c = (max(0, int(r_c * 0.62)), max(0, int(g_c * 0.60)), max(0, int(b_c * 0.68)))
    hi_c = (min(255, int(r_c * 1.12 + 16)), min(255, int(g_c * 1.12 + 16)), min(255, int(b_c * 1.12 + 18)))

    # ── 0. Dedicated Ribbed Knit Collar Band (`UV_GARMENT_COLLAR`) — strictly isolated (+13 px dead-zone to torso!) ──
    cu0, cv0, cu1, cv1 = UV_GARMENT_COLLAR
    cx0, cy0 = max(0.0, cu0 * _ATLAS_SIZE - 16.0), max(0.0, cv0 * _ATLAS_SIZE - 4.0)
    cx1, cy1 = min(float(_ATLAS_SIZE), cu1 * _ATLAS_SIZE + 16.0), min(float(_ATLAS_SIZE), cv1 * _ATLAS_SIZE + 4.0)
    canvas.save()
    col_rect = skia.Rect(cx0, cy0, cx1, cy1)
    canvas.clipRect(col_rect)
    if (shirt_style == ShirtStyle.TANK_TOP) or (is_tank and not is_tailored_torso):
        col_fill, col_edge = tank_trim_palette(cid, body_t, fill_rgb)
    elif is_child:
        col_fill, col_edge = (232, 66, 46, 255), (192, 54, 38, 255)
    elif is_suit:
        # Crisp 360-deg white dress-shirt collar stand rising cleanly ABOVE & BEHIND the dark suit jacket collar!
        # (Delicate recessed seam shadow at `v=cv1` where the suit collar overlaps it; bright white crown & inner roll!)
        col_fill = (248, 250, 254, 255)
        col_edge = (206, 212, 224, 255)
    elif is_dress:
        col_fill = shade_rgba(fill_rgb, 1.01, 2)
        col_edge = shade_rgba(fill_rgb, 0.88)
    elif is_hoodie:
        col_fill = shade_rgba(fill_rgb, 0.94)
        col_edge = shade_rgba(fill_rgb, 0.84)
    else:
        col_fill = shade_rgba(fill_rgb, 0.97)
        col_edge = shade_rgba(fill_rgb, 0.94)
    col_seam = tuple(int(round(col_fill[k] * 0.84 + col_edge[k] * 0.16)) for k in range(3))
    col_soft = tuple(int(round(col_fill[k] * 0.93 + col_edge[k] * 0.07)) for k in range(3))
    col_hi = tuple(min(255, int(col_fill[k] + 8)) for k in range(3)) if (is_tank or is_suit) else col_fill[:3]
    col_grad = skia.GradientShader.MakeLinear(
        points=[skia.Point(0.0, float(cy0)), skia.Point(0.0, float(cy1))],
        colors=[
            _parse_color((*col_soft, 255)),
            _parse_color((*col_fill[:3], 255)),
            _parse_color((*col_hi, 255)),
            _parse_color((*col_seam, 255)),
        ],
        positions=[0.0, 0.32, 0.68, 1.0],
    )
    canvas.drawRect(col_rect, skia.Paint(Shader=col_grad, AntiAlias=True))
    canvas.restore()

    # ── 1 & 2. Front & Back Torso Cloth Quadrants (+13 px clean dead-zone from collar, +115 px from sleeves!) ──
    for is_back_q, box in ((False, UV_HYB_TORSO_F), (True, UV_HYB_TORSO_B)):
        u0, v0, u1, v1 = box
        qx0 = max(0.0, u0 * _ATLAS_SIZE - 24.0)
        qy0 = max(cy1 + 10.0, v0 * _ATLAS_SIZE - 24.0)
        qx1 = min(float(_ATLAS_SIZE), u1 * _ATLAS_SIZE + 24.0)
        qy1 = min(float(_ATLAS_SIZE), v1 * _ATLAS_SIZE + 24.0)
        ox = 0.5 * (u0 + u1) * _ATLAS_SIZE
        oy = 0.5 * (v0 + v1) * _ATLAS_SIZE
        sc_torso = ((u1 - u0) * _ATLAS_SIZE * tor_uv_span) / max(tw_2d, th_2d)
        tw_px = tw_2d * sc_torso
        th_px = th_2d * sc_torso
        top_y = oy - th_px * 0.50
        bot_y = oy + th_px * 0.50

        canvas.save()
        q_rect = skia.Rect(qx0, qy0, qx1, qy1)
        canvas.clipRect(q_rect)
        # Pure unified cotton base albedo matching sleeves 1:1 (real 3D PBR normals + dynamic AO handle all form shading!)
        canvas.drawRect(q_rect, skia.Paint(Color=skia.ColorSetARGB(255, *fill_rgb)))

        # Pure clean fabric canvas (zero painted grey vertical smudges, neck blotches, or collar shadows!)

        if is_tailored_torso:
            # Bake crisp vector apparel details (suit lapels/tie/collar wings/buttons/pockets, dress shirt placket,
            # hoodie waistband/pockets/drawstrings & back hood drape) regardless of sleeve length (`sleeveless`..`long`)!
            if not is_back_q and torso_part is not None and hasattr(rig, "_draw_shirt_details"):
                saved_st_g = (
                    torso_part.visible,
                    torso_part.rotation,
                    torso_part.body_yaw,
                    torso_part.sh_lift_l,
                    torso_part.sh_lift_r,
                    torso_part.spine_bend,
                    torso_part.pelvis_tilt,
                )
                saved_yaw_g = getattr(rig, "_body_yaw", 0.0)
                saved_op_g = getattr(rig, "opacity", 255)
                try:
                    torso_part.visible = True
                    torso_part.rotation = 0.0
                    torso_part.body_yaw = 0.0
                    torso_part.sh_lift_l = 0.0
                    torso_part.sh_lift_r = 0.0
                    torso_part.spine_bend = 0.0
                    torso_part.pelvis_tilt = 0.0
                    rig._body_yaw = 0.0
                    rig.opacity = 255
                    rig._draw_shirt_details(
                        atlas, ox, oy, float(sc_torso), body_yaw=0.0,
                        sh_lift_l=0.0, sh_lift_r=0.0, spine_bend=0.0, pelvis_tilt=0.0,
                        is_3d_atlas=True,
                    )
                finally:
                    (
                        torso_part.visible,
                        torso_part.rotation,
                        torso_part.body_yaw,
                        torso_part.sh_lift_l,
                        torso_part.sh_lift_r,
                        torso_part.spine_bend,
                        torso_part.pelvis_tilt,
                    ) = saved_st_g
                    rig._body_yaw = saved_yaw_g
                    rig.opacity = saved_op_g
            elif is_back_q and is_hoodie:
                band_top_b = oy + th_px * 0.405
                bot_pad_b = min(float(_ATLAS_SIZE), qy1)
                rect_back_band = skia.Rect(qx0, band_top_b, qx1, bot_pad_b)
                rib_pal = hoodie_rib_palette(fill_rgb)
                canvas.drawRect(
                    rect_back_band,
                    skia.Paint(
                        Shader=skia.GradientShader.MakeLinear(
                            points=[skia.Point(0.0, float(band_top_b)), skia.Point(0.0, float(oy + th_px * 0.50))],
                            colors=[skia.ColorSetARGB(255, *c) for c in rib_pal["stops"]],
                            positions=[0.0, 0.38, 1.0],
                        ),
                        Style=skia.Paint.kFill_Style,
                        AntiAlias=True,
                    ),
                )
                canvas.drawLine(float(qx0), float(band_top_b), float(qx1), float(band_top_b), skia.Paint(Color=skia.ColorSetARGB(128, *rib_pal["seam"]), Style=skia.Paint.kStroke_Style, StrokeWidth=max(1.0, tw_px * 0.005), AntiAlias=True))
                canvas.drawLine(float(qx0), float(band_top_b + 1.0), float(qx1), float(band_top_b + 1.0), skia.Paint(Color=skia.ColorSetARGB(44, *rib_pal["hi"]), Style=skia.Paint.kStroke_Style, StrokeWidth=max(0.8, tw_px * 0.0045), AntiAlias=True))
                _draw_hoodie_back_drape(
                    canvas, int(round(ox)), int(round(tw_px)), int(round(th_px)),
                    int(round(oy - th_px * 0.5)), fill_rgb, is_3d_atlas=True,
                )
        elif not is_back_q:
            if is_athlete:
                p_tank = {"itx": ox, "tw": tw_px, "th": th_px, "top_y": top_y + th_px * 0.036}
                _draw_tank_v_chevrons(
                    atlas, canvas, p_tank,
                    (
                        ((255, 255, 255, 255), (242, 244, 248, 255), (186, 192, 202, 145)),
                        ((255, 224, 72, 255), (245, 194, 34, 255), (188, 142, 20, 155)),
                    ),
                )
            elif is_punk:
                lt_cx, lt_cy = ox, top_y + th_px * 0.42
                lt_w, lt_h = tw_px * 0.25, th_px * 0.28
                l_pts = [
                    (lt_cx + lt_w * 0.22, lt_cy - lt_h * 0.50), (lt_cx - lt_w * 0.46, lt_cy - lt_h * 0.02),
                    (lt_cx - lt_w * 0.06, lt_cy - lt_h * 0.02), (lt_cx - lt_w * 0.22, lt_cy + lt_h * 0.50),
                    (lt_cx + lt_w * 0.46, lt_cy + lt_h * 0.02), (lt_cx + lt_w * 0.06, lt_cy + lt_h * 0.02),
                ]
                for scale_l, col_l in (
                    (1.0, (255, 30, 140, 255)),
                    (0.76, (255, 118, 198, 255)),
                    (0.50, (255, 235, 250, 255)),
                    (0.26, (255, 255, 255, 255)),
                ):
                    lp = skia.Path()
                    for k_l, (lx_p, ly_p) in enumerate(l_pts):
                        px_l = lt_cx + (lx_p - lt_cx) * scale_l
                        py_l = lt_cy + (ly_p - lt_cy) * scale_l
                        lp.moveTo(float(px_l), float(py_l)) if k_l == 0 else lp.lineTo(float(px_l), float(py_l))
                    lp.close()
                    canvas.drawPath(lp, skia.Paint(Color=_parse_color(col_l), AntiAlias=True))
            elif is_casual:
                # Positioned strictly inside `hyb_torso_front` (generous margin away from r5[2] sleeve portal!)
                # with a complete, uninterrupted closed top border & full tonal perimeter + top-hem stitch.
                pw = tw_px * 0.188
                ph = pw * 1.12
                px_k = ox + tw_px * 0.068
                py_k = top_y + th_px * 0.278
                fold_h = ph * 0.22
                tip_drop = ph * 0.15
                c_pock_hi = shade_rgba(fill_rgb, 1.05, 3)
                c_pock_lo = shade_rgba(fill_rgb, 0.96, 0)
                c_hem = shade_rgba(fill_rgb, 0.92)
                c_seam = shade_rgba(fill_rgb, 0.66, alpha=145)
                c_stitch = shade_rgba(fill_rgb, 0.60, alpha=120)
                sw_seam = max(1.2, tw_px * 0.0056)
                pock_pts = [
                    (px_k, py_k), (px_k + pw, py_k), (px_k + pw, py_k + ph - tip_drop),
                    (px_k + pw * 0.5, py_k + ph), (px_k, py_k + ph - tip_drop),
                ]
                pp = skia.Path()
                pp.moveTo(float(pock_pts[0][0]), float(pock_pts[0][1]))
                for pt_p in pock_pts[1:]:
                    pp.lineTo(float(pt_p[0]), float(pt_p[1]))
                pp.close()
                canvas.save()
                canvas.translate(max(0.8, pw * 0.015), max(1.8, ph * 0.048))
                canvas.drawPath(pp, skia.Paint(Color=_parse_color((8, 14, 20, 44)), MaskFilter=skia.MaskFilter.MakeBlur(skia.kNormal_BlurStyle, max(1.6, pw * 0.040)), AntiAlias=True))
                canvas.restore()
                p_grad = skia.GradientShader.MakeLinear(
                    points=[skia.Point(0.0, float(py_k)), skia.Point(0.0, float(py_k + ph))],
                    colors=[_parse_color(c_pock_hi), _parse_color(c_pock_lo)],
                    positions=[0.0, 1.0],
                )
                canvas.drawPath(pp, skia.Paint(Shader=p_grad, AntiAlias=True))
                canvas.drawRect(skia.Rect.MakeXYWH(float(px_k), float(py_k), float(pw), float(fold_h)), skia.Paint(Color=_parse_color(c_hem), AntiAlias=True))
                # Subtle inner lip highlight placed cleanly BELOW the top border so the top seam is 100% crisp & intact
                canvas.drawLine(
                    float(px_k + sw_seam * 1.4), float(py_k + sw_seam * 1.8),
                    float(px_k + pw - sw_seam * 1.4), float(py_k + sw_seam * 1.8),
                    skia.Paint(Color=_parse_color((255, 255, 255, 42)), Style=skia.Paint.kStroke_Style, StrokeWidth=max(0.8, sw_seam * 0.65), AntiAlias=True),
                )
                sp_p = skia.Paint(
                    Color=_parse_color(c_seam),
                    Style=skia.Paint.kStroke_Style,
                    StrokeWidth=sw_seam,
                    StrokeJoin=skia.Paint.kRound_Join,
                    StrokeCap=skia.Paint.kRound_Cap,
                    AntiAlias=True,
                )
                canvas.drawLine(float(px_k), float(py_k + fold_h), float(px_k + pw), float(py_k + fold_h), sp_p)
                # Closed 5-edge pocket perimeter drawn LAST over fills so top, sides & V-bottom are 100% complete!
                canvas.drawPath(pp, sp_p)
                ins = max(1.8, pw * 0.052)
                st_p = skia.Paint(
                    Color=_parse_color(c_stitch),
                    Style=skia.Paint.kStroke_Style,
                    StrokeWidth=max(0.95, sw_seam * 0.78),
                    PathEffect=skia.DashPathEffect.Make([max(3.0, pw * 0.055), max(2.2, pw * 0.040)], 0.0),
                    AntiAlias=True,
                )
                pp_st = skia.Path()
                pp_st.moveTo(float(px_k + ins), float(py_k + fold_h + ins * 0.45))
                pp_st.lineTo(float(px_k + ins), float(py_k + ph - tip_drop - ins * 0.5))
                pp_st.lineTo(float(px_k + pw * 0.5), float(py_k + ph - ins * 0.9))
                pp_st.lineTo(float(px_k + pw - ins), float(py_k + ph - tip_drop - ins * 0.5))
                pp_st.lineTo(float(px_k + pw - ins), float(py_k + fold_h + ins * 0.45))
                canvas.drawPath(pp_st, st_p)
                # Complete top folded-hem stitch line matching the perimeter topstitch
                canvas.drawLine(
                    float(px_k + ins * 0.7), float(py_k + fold_h - ins * 0.48),
                    float(px_k + pw - ins * 0.7), float(py_k + fold_h - ins * 0.48),
                    st_p,
                )
            elif is_child:
                star_cx, star_cy, star_r = ox, top_y + th_px * 0.38, tw_px * 0.19
                sp_star = skia.Path()
                for k_s in range(10):
                    ang_s = -math.pi / 2.0 + k_s * math.pi / 5.0
                    rad_s = star_r if k_s % 2 == 0 else star_r * 0.382
                    sx_p, sy_p = star_cx + math.cos(ang_s) * rad_s, star_cy + math.sin(ang_s) * rad_s
                    sp_star.moveTo(float(sx_p), float(sy_p)) if k_s == 0 else sp_star.lineTo(float(sx_p), float(sy_p))
                sp_star.close()
                canvas.drawPath(sp_star, skia.Paint(Color=skia.ColorSetARGB(255, 250, 206, 40), AntiAlias=True))
                canvas.drawPath(sp_star, skia.Paint(Color=skia.ColorSetARGB(220, 192, 134, 14), Style=skia.Paint.kStroke_Style, StrokeWidth=max(1.4, tw_px * 0.006), AntiAlias=True))

        # Clean lineless 3D rolled waist hem (zero painted grey/white horizontal stripes across the bottom!)
        if (not is_tailored_torso) and (not is_back_q) and cfg is not None:
            # Wire compositional DNA (`inner_top_pattern`, `necklace`, standalone neckwear, `custom_torso_layers`)
            # onto sleeveless & casual/short-sleeve layered 3D atlases too!
            from .._anatomy_specs import get_neck_specs
            from ..two_d.clothing import (
                _draw_chest_logo,
                _draw_compositional_inner_top,
                _draw_necklace,
                _draw_standalone_neckwear,
            )
            _, _, nk_cw_g, _, _ = get_neck_specs(float(hyb_data.mesh.rest_pose.scale_factor) * float(sc_torso), cfg)
            p_comp_g = {
                "cx": ox, "cy": oy, "torso_w": tw_2d, "torso_h": th_2d, "sc": float(sc_torso),
                "tw": int(round(tw_px)), "th": int(round(th_px)),
                "itx": int(round(ox)), "ity": int(round(oy)),
                "top_y": int(round(top_y)), "bot_y": int(round(bot_y)),
                "r": r_c, "g": g_c, "b": b_c, "cfg": cfg, "cid": cid, "body": body_t,
                "style": shirt_style, "neck_cur_w": nk_cw_g,
                "is_3d_atlas": True, "is_back": False,
                "is_necktie": bool(getattr(cfg, "tie", False)),
                "is_bowtie": bool(getattr(cfg, "bowtie", False)),
                "tie_col": getattr(cfg, "tie_color", (180, 30, 30)),
                "torso_path": None,
            }
            _draw_standalone_neckwear(atlas, p_comp_g)
            _draw_compositional_inner_top(canvas, p_comp_g)
            _draw_necklace(canvas, p_comp_g)
            custom_torso_g = getattr(cfg, "custom_torso_layers", ()) or ()
            if custom_torso_g:
                ctx_g = CharacterLayerContext(
                    surface=atlas, canvas=canvas, cx=float(ox), cy=float(oy),
                    width=float(tw_2d), height=float(th_2d), sc=float(sc_torso),
                    config=cfg, opacity=255, yaw=0.0, is_back=False, is_3d_atlas=True,
                )
                draw_registered_layers(tuple(custom_torso_g), ctx_g)
            if getattr(cfg, "chest_logo_path", None):
                _draw_chest_logo(canvas, p_comp_g)
        canvas.restore()

    # ── 3 & 4. Open Short Sleeves (`T_SHIRT`) or Flush Ribbed Armhole Binding (`TANK_TOP`) ──
    for is_l, box in ((True, UV_HYB_ARM_L), (False, UV_HYB_ARM_R)):
        au0, av0, au1, av1 = box
        qx0 = max(0.0, au0 * _ATLAS_SIZE - 24.0)
        qy0 = max(0.0, av0 * _ATLAS_SIZE - 24.0)
        qx1 = min(float(_ATLAS_SIZE), au1 * _ATLAS_SIZE + 24.0)
        qy1 = min(float(_ATLAS_SIZE), av1 * _ATLAS_SIZE + 24.0)
        canvas.save()
        q_rect = skia.Rect(qx0, qy0, qx1, qy1)
        canvas.clipRect(q_rect)

        if is_tank:
            # Plush rounded tubular armhole binding matching the collar band 1:1 (seam shadow -> bright crown -> inner roll!)
            trim_fill, trim_edge = tank_trim_palette(cid, body_t, fill_rgb)
            trim_seam = tuple(int(round(trim_fill[k] * 0.84 + trim_edge[k] * 0.16)) for k in range(3))
            trim_soft = tuple(int(round(trim_fill[k] * 0.93 + trim_edge[k] * 0.07)) for k in range(3))
            trim_hi = tuple(min(255, int(trim_fill[k] + 8)) for k in range(3))
            u_se = ((au1 - (au1 - au0) * 0.085) if is_l else (au0 + (au1 - au0) * 0.085)) * _ATLAS_SIZE
            u_in = ((au1 - (au1 - au0) * 0.015) if is_l else (au0 + (au1 - au0) * 0.015)) * _ATLAS_SIZE
            t_grad = skia.GradientShader.MakeLinear(
                points=[skia.Point(float(u_se), 0.0), skia.Point(float(u_in), 0.0)],
                colors=[
                    _parse_color((*trim_seam, 255)),
                    _parse_color((*trim_hi, 255)),
                    _parse_color((*trim_fill[:3], 255)),
                    _parse_color((*trim_soft, 255)),
                ],
                positions=[0.0, 0.32, 0.68, 1.0],
            )
            canvas.drawRect(q_rect, skia.Paint(Shader=t_grad, AntiAlias=True))
        elif is_long_slv:
            canvas.drawRect(q_rect, skia.Paint(Color=skia.ColorSetARGB(255, *sleeve_rgb)))
            u_sh_px = ((au1 - (au1 - au0) * 0.08) if is_l else (au0 + (au1 - au0) * 0.08)) * _ATLAS_SIZE
            u_sp_px = (au1 - au0) * 0.78 * _ATLAS_SIZE
            sgn_a = -1.0 if is_l else 1.0
            if is_suit and is_full_wrist:
                u_split_px = u_sh_px + sgn_a * (u_sp_px * 0.878)
                u_end_px = u_sh_px + sgn_a * (u_sp_px * 1.08)
                sc_rect = skia.Rect(float(min(u_split_px, u_end_px)), float(qy0), float(max(u_split_px, u_end_px)), float(qy1))
                sc_grad = skia.GradientShader.MakeLinear(
                    points=[skia.Point(float(u_split_px), 0.0), skia.Point(float(u_sh_px + sgn_a * u_sp_px), 0.0)],
                    colors=[
                        skia.ColorSetARGB(255, 198, 206, 220),
                        skia.ColorSetARGB(255, 240, 244, 250),
                        skia.ColorSetARGB(255, 250, 252, 255),
                    ],
                    positions=[0.0, 0.25, 1.0],
                )
                canvas.drawRect(sc_rect, skia.Paint(Shader=sc_grad, AntiAlias=True))
            elif is_dress and is_full_wrist:
                u_c0 = u_sh_px + sgn_a * (u_sp_px * 0.905)
                u_c1 = u_sh_px + sgn_a * (u_sp_px * 1.08)
                cuff_c = tuple(int(c) for c in shade_rgba(sleeve_rgb, 1.05, 5)[:3])
                canvas.drawRect(
                    skia.Rect(float(min(u_c0, u_c1)), float(qy0), float(max(u_c0, u_c1)), float(qy1)),
                    skia.Paint(Color=skia.ColorSetARGB(255, *cuff_c), AntiAlias=True),
                )
                canvas.drawLine(
                    float(u_c0), float(qy0), float(u_c0), float(qy1),
                    skia.Paint(
                        Color=skia.ColorSetARGB(100, max(0, int(sleeve_rgb[0] * 0.65)), max(0, int(sleeve_rgb[1] * 0.65)), max(0, int(sleeve_rgb[2] * 0.65))),
                        StrokeWidth=max(1.5, (av1 - av0) * _ATLAS_SIZE * 0.008), AntiAlias=True,
                    ),
                )
            elif is_hoodie and is_full_wrist:
                u_c0 = u_sh_px + sgn_a * (u_sp_px * 0.885)
                u_c1 = u_sh_px + sgn_a * (u_sp_px * 1.08)
                rib_h = hoodie_rib_palette(sleeve_rgb)
                canvas.drawRect(
                    skia.Rect(float(min(u_c0, u_c1)), float(qy0), float(max(u_c0, u_c1)), float(qy1)),
                    skia.Paint(Color=skia.ColorSetARGB(255, *rib_h["stops"][1]), AntiAlias=True),
                )
                canvas.drawLine(
                    float(u_c0), float(qy0), float(u_c0), float(qy1),
                    skia.Paint(Color=skia.ColorSetARGB(120, *rib_h["seam"]), StrokeWidth=max(1.8, (av1 - av0) * _ATLAS_SIZE * 0.009), AntiAlias=True),
                )
            elif is_rolled_cuff:
                u_c0 = u_sh_px + sgn_a * (u_sp_px * 0.855)
                u_c1 = u_sh_px + sgn_a * (u_sp_px * 1.08)
                roll_c = tuple(int(c) for c in shade_rgba(sleeve_rgb, 1.04, 4)[:3])
                canvas.drawRect(
                    skia.Rect(float(min(u_c0, u_c1)), float(qy0), float(max(u_c0, u_c1)), float(qy1)),
                    skia.Paint(Color=skia.ColorSetARGB(255, *roll_c), AntiAlias=True),
                )
                canvas.drawLine(
                    float(u_c0), float(qy0), float(u_c0), float(qy1),
                    skia.Paint(
                        Color=skia.ColorSetARGB(96, max(0, int(sleeve_rgb[0] * 0.60)), max(0, int(sleeve_rgb[1] * 0.60)), max(0, int(sleeve_rgb[2] * 0.60))),
                        StrokeWidth=max(1.6, (av1 - av0) * _ATLAS_SIZE * 0.009), AntiAlias=True,
                    ),
                )
        else:
            canvas.drawRect(q_rect, skia.Paint(Color=skia.ColorSetARGB(255, *sleeve_rgb)))
        canvas.restore()


def _release_hybrid_state(state: Dict[str, Any]) -> None:
    """Safely releases cached GPU meshes in `_state_hybrid_3d`."""
    for key in (
        "mesh_base_cloth",
        "mesh_base_skin",
        "mesh_garment_cloth",
        "mesh_garment_larm_low",
        "mesh_garment_rarm_low",
        "mesh_larm_cloth",
        "mesh_larm_skin",
        "mesh_rarm_cloth",
        "mesh_rarm_skin",
        "mesh_legs",
        "mesh_head_skin",
        "mesh_head_ears",
        "mesh_head_eyes",
        "mesh_head_eyelids",
        "mesh_head_eyelashes",
        "mesh_head_eye_wet",
        "mesh_head_brows",
        "mesh_head_mouth",
        "mesh_head_hair_cap",
        "mesh_head_hair_cards",
    ):
        mesh = state.get(key)
        if mesh is not None:
            mesh.release()


def _ensure_hybrid_state(rig: Any) -> Dict[str, Any]:
    """Builds or returns cached connected torso+arms mesh, UV atlas, and GL3DMesh split buffers."""
    cfg = getattr(rig, "config", None)
    sf = float(getattr(rig, "scale_factor", 100.0))
    cfg_key = rig._config_cache_key() if hasattr(rig, "_config_cache_key") else ()
    cfg_sig = (id(cfg), cfg_key, sf)
    state = getattr(rig, "_state_hybrid_3d", None)
    if state is not None and state.get("cfg_sig") == cfg_sig:
        return state
    if state is not None:
        _release_hybrid_state(state)

    use_layered = _should_use_layered_garments(cfg)
    garment: Optional[GarmentShellData] = None
    garment_atlas: Optional[Surface] = None
    use_head_3d = bool(getattr(cfg, "head_3d", False)) if cfg is not None else False
    if getattr(cfg, "bare_body_preview", False) or use_layered or use_head_3d:
        hyb = build_bare_anatomical_body(cfg, scale_factor=sf, subdiv_levels=2)
    else:
        hyb = build_connected_torso_arms(cfg, scale_factor=sf, subdiv_levels=2)
    atlas = Surface(_ATLAS_SIZE, _ATLAS_SIZE)
    _draw_hybrid_atlas(atlas, rig, hyb, cfg)
    if use_layered:
        garment = build_garment_shell(hyb, cfg, subdiv_levels=2)
        garment_atlas = Surface(_ATLAS_SIZE, _ATLAS_SIZE)
        _draw_layered_garment_atlas(garment_atlas, rig, hyb, garment, cfg)

    m_data = hyb.mesh
    ren_v = m_data.sim_verts[m_data.render_sim_idx]
    ren_n = m_data.sim_normals[m_data.render_sim_idx]
    shirt_rgb = tuple(int(c) for c in getattr(cfg, "shirt_color", (65, 105, 225))[:3]) if cfg else (65, 105, 225)
    dark_cloth = (
        getattr(cfg, "shirt_style", ShirtStyle.T_SHIRT) in (ShirtStyle.SUIT, ShirtStyle.HOODIE, ShirtStyle.DRESS_SHIRT)
        and rgb_luminance(shirt_rgb) < 95.0
    )
    mat = GL3DMaterial(
        color=(1.0, 1.0, 1.0, 1.0),
        albedo_texture=atlas,
        shading_mode="2d_srgb",
        cull_backfaces=False,
        roughness=0.74 if dark_cloth else 0.78,
        metallic=0.0,
        ambient=0.24 if dark_cloth else 0.26,
        wrap_diffuse=0.50 if dark_cloth else 0.56,
        sss_strength=0.12,
        specular_strength=0.07 if dark_cloth else 0.05,
        rim_strength=0.11 if dark_cloth else 0.10,
        rim_color=(0.55, 0.62, 0.78) if dark_cloth else (1.0, 0.98, 0.95),
        env_strength=0.05 if dark_cloth else 0.04,
    )
    body_norm_map_hyb = build_body_3d_normal_map(hyb, cfg) if (use_head_3d and bool(getattr(hyb, "is_bare_body", False))) else None
    body_rough_map_hyb = build_body_3d_roughness_map(hyb, cfg) if (use_head_3d and bool(getattr(hyb, "is_bare_body", False))) else None
    mat_skin = GL3DMaterial(
        color=(1.0, 1.0, 1.0, 1.0),
        albedo_texture=atlas,
        normal_texture=body_norm_map_hyb,
        normal_scale=0.45 if body_norm_map_hyb is not None else 1.0,
        roughness_texture=body_rough_map_hyb,
        shading_mode="studio_skin" if use_head_3d else "2d_srgb",
        cull_backfaces=False,
        roughness=1.0 if body_rough_map_hyb is not None else (0.64 if use_head_3d else 0.72),
        metallic=0.0,
        ambient=0.22 if use_head_3d else 0.23,
        wrap_diffuse=0.46 if use_head_3d else 0.52,
        sss_strength=0.34 if use_head_3d else 0.20,
        specular_strength=0.24 if use_head_3d else 0.035,
        rim_strength=0.095 if use_head_3d else 0.045,
        rim_color=(1.0, 0.96, 0.92) if use_head_3d else (1.0, 0.95, 0.90),
        env_strength=0.04 if use_head_3d else 0.02,
    )
    skin_tri = (
        hyb.tri_mask_skin
        if getattr(hyb, "tri_mask_skin", None) is not None
        else np.zeros((len(m_data.render_tris),), dtype=bool)
    )
    all_pass1_mask = hyb.tri_mask_base | hyb.tri_mask_larm_low | hyb.tri_mask_rarm_low

    # Single-surface neck ownership: when `head_3d` is active on BareBodyData, trim the redundant upper
    # neck cylinder above the clean `y_cut` ring so ONLY the body-conformal 3D cervical neck renders (ZERO double-tube clipping!).
    body_neck_rim_v_idx = np.zeros((0,), dtype=np.int32)
    base_skin_mask = all_pass1_mask & skin_tri
    if use_head_3d and (not bool(getattr(hyb, "has_welded_head", False))) and bool(getattr(hyb, "is_bare_body", False)) and hasattr(hyb, "body_region_id"):
        nk_span_b = max(1e-4, float(hyb.neck_top_y) - float(hyb.neck_base_y))
        neck_cut_y = float(hyb.neck_base_y) + 0.14 * nk_span_b
        r_reg = hyb.body_region_id[m_data.render_sim_idx]
        tri_reg = r_reg[m_data.render_tris[:, 0]]
        tri_cy = ren_v[m_data.render_tris, 1].mean(axis=1)
        upper_neck_tris = (tri_reg == 0) & (tri_cy > neck_cut_y)
        if np.any(upper_neck_tris):
            kept_body_v = np.unique(m_data.render_tris[base_skin_mask & (~upper_neck_tris)])
            dropped_nk_v = np.unique(m_data.render_tris[base_skin_mask & upper_neck_tris])
            body_neck_rim_v_idx = np.intersect1d(kept_body_v, dropped_nk_v, assume_unique=True).astype(np.int32)
            base_skin_mask = base_skin_mask & (~upper_neck_tris)

    def _build_compacted_submesh(
        tri_mask: np.ndarray,
        mesh_mat: GL3DMaterial,
    ) -> Tuple[Optional[GL3DMesh], np.ndarray]:
        sub_tris = m_data.render_tris[tri_mask][:, [0, 2, 1]]
        if len(sub_tris) == 0:
            return None, np.zeros((0,), dtype=np.int32)
        v_idx, inv = np.unique(sub_tris, return_inverse=True)
        v_idx = v_idx.astype(np.int32)
        remapped = inv.reshape(sub_tris.shape).astype(np.uint32)
        sub_mesh = GL3DMesh(
            ren_v[v_idx], ren_n[v_idx], m_data.render_colors[v_idx], remapped,
            uvs=m_data.render_uvs[v_idx], material=mesh_mat,
        )
        return sub_mesh, v_idx

    occ_body_tri = (
        compute_body_occlusion_tri_mask(hyb, garment=garment, has_legs=True)
        if bool(getattr(hyb, "is_bare_body", False))
        else np.zeros((len(m_data.render_tris),), dtype=bool)
    )
    mesh_base_cloth, base_cloth_v_idx = _build_compacted_submesh(all_pass1_mask & (~skin_tri), mat)
    mesh_base_skin, base_skin_v_idx = _build_compacted_submesh(base_skin_mask & (~occ_body_tri), mat_skin)
    mesh_larm_cloth, larm_cloth_v_idx = _build_compacted_submesh(hyb.tri_mask_larm_low & (~skin_tri), mat)
    mesh_larm_skin, larm_skin_v_idx = _build_compacted_submesh(hyb.tri_mask_larm_low & skin_tri & (~occ_body_tri), mat_skin)
    mesh_rarm_cloth, rarm_cloth_v_idx = _build_compacted_submesh(hyb.tri_mask_rarm_low & (~skin_tri), mat)
    mesh_rarm_skin, rarm_skin_v_idx = _build_compacted_submesh(hyb.tri_mask_rarm_low & skin_tri & (~occ_body_tri), mat_skin)

    mesh_garment_cloth: Optional[GL3DMesh] = None
    mesh_garment_larm_low: Optional[GL3DMesh] = None
    mesh_garment_rarm_low: Optional[GL3DMesh] = None
    garment_larm_v_idx = np.zeros((0,), dtype=np.int32)
    garment_rarm_v_idx = np.zeros((0,), dtype=np.int32)
    if garment is not None and garment_atlas is not None:
        gm_data = garment.mesh
        g_v0 = gm_data.sim_verts[gm_data.render_sim_idx]
        g_n0 = gm_data.sim_normals[gm_data.render_sim_idx]
        from .studio_renderer import build_studio_cloth_material_params
        mat_garment = GL3DMaterial(
            color=(1.0, 1.0, 1.0, 1.0),
            albedo_texture=garment_atlas,
            **build_studio_cloth_material_params(cfg, is_legs=False),
        )
        mesh_garment_cloth = GL3DMesh(
            g_v0, g_n0, gm_data.render_colors, gm_data.render_tris[:, [0, 2, 1]],
            uvs=gm_data.render_uvs, material=mat_garment,
        )
        if getattr(garment, "is_long_sleeve", False):
            def _build_garment_submesh(tri_m: Optional[np.ndarray]) -> Tuple[Optional[GL3DMesh], np.ndarray]:
                if tri_m is None or not np.any(tri_m):
                    return None, np.zeros((0,), dtype=np.int32)
                st_g = gm_data.render_tris[tri_m][:, [0, 2, 1]]
                vi_g, inv_g = np.unique(st_g, return_inverse=True)
                vi_g = vi_g.astype(np.int32)
                rem_g = inv_g.reshape(st_g.shape).astype(np.uint32)
                sm_g = GL3DMesh(
                    g_v0[vi_g], g_n0[vi_g], gm_data.render_colors[vi_g], rem_g,
                    uvs=gm_data.render_uvs[vi_g], material=mat_garment,
                )
                return sm_g, vi_g

            mesh_garment_larm_low, garment_larm_v_idx = _build_garment_submesh(garment.tri_mask_larm_low)
            mesh_garment_rarm_low, garment_rarm_v_idx = _build_garment_submesh(garment.tri_mask_rarm_low)

    legs_data = build_connected_legs(cfg, scale_factor=sf, subdiv_levels=2)
    legs_atlas = Surface(_LEGS_ATLAS_SIZE, _LEGS_ATLAS_SIZE)
    draw_legs_3d_atlas(legs_atlas, cfg)
    lm_data = legs_data.mesh
    leg_v0 = lm_data.sim_verts[lm_data.render_sim_idx]
    leg_n0 = lm_data.sim_normals[lm_data.render_sim_idx]
    pants_rgb = tuple(int(c) for c in getattr(cfg, "pants_color", (28, 32, 44))[:3]) if cfg else (28, 32, 44)
    dark_pants = rgb_luminance(pants_rgb) < 85.0
    from .studio_renderer import build_studio_cloth_material_params as _build_cloth_params
    mat_legs = GL3DMaterial(
        color=(1.0, 1.0, 1.0, 1.0),
        albedo_texture=legs_atlas,
        **_build_cloth_params(cfg, is_legs=True),
    )
    mesh_legs = GL3DMesh(
        leg_v0, leg_n0, lm_data.render_colors, lm_data.render_tris[:, [0, 2, 1]],
        uvs=lm_data.render_uvs, material=mat_legs,
    )

    head_3d: Optional[Head3DData] = None
    head_atlas: Optional[Surface] = None
    eye_atlas: Optional[Surface] = None
    brow_atlas: Optional[Surface] = None
    head_norm_map: Optional[np.ndarray] = None
    head_rough_map: Optional[np.ndarray] = None
    mesh_head_skin: Optional[GL3DMesh] = None
    mesh_head_ears: Optional[GL3DMesh] = None
    head_skin_v_idx = np.zeros((0,), dtype=np.int32)
    mesh_head_eyes: Optional[GL3DMesh] = None
    mesh_head_eyelids: Optional[GL3DMesh] = None
    mesh_head_eyelashes: Optional[GL3DMesh] = None
    mesh_head_eye_wet: Optional[GL3DMesh] = None
    mesh_head_brows: Optional[GL3DMesh] = None
    mesh_head_mouth: Optional[GL3DMesh] = None
    hair_3d: Optional[Hair3DData] = None
    hair_atlas: Optional[Surface] = None
    hair_norm_map: Optional[np.ndarray] = None
    mesh_head_hair_cap: Optional[GL3DMesh] = None
    mesh_head_hair_cards: Optional[GL3DMesh] = None
    if use_head_3d and bool(getattr(hyb, "is_bare_body", False)):
        head_3d = build_anatomical_head_3d(hyb, cfg, subdiv_levels=1)
        head_atlas = Surface(_HEAD_ATLAS_SIZE, _HEAD_ATLAS_SIZE)
        draw_head_3d_atlas(head_atlas, head_3d, cfg)
        eye_atlas = Surface(_EYE_ATLAS_SIZE, _EYE_ATLAS_SIZE)
        draw_eyeball_3d_atlas(eye_atlas, cfg)
        brow_atlas = Surface(_BROW_ATLAS_W, _BROW_ATLAS_H)
        draw_eyebrow_3d_atlas(brow_atlas, head_3d, cfg)
        lash_atlas = Surface(_LASH_ATLAS_W, _LASH_ATLAS_H)
        draw_eyelash_3d_atlas(lash_atlas, cfg)
        head_norm_map = build_head_3d_normal_map(head_3d, cfg, size=_HEAD_NORM_SIZE)
        head_rough_map = build_head_3d_roughness_map(head_3d, cfg, size=_HEAD_ROUGH_SIZE)

        mat_head_skin = GL3DMaterial(
            color=(1.0, 1.0, 1.0, 1.0),
            albedo_texture=head_atlas,
            normal_texture=head_norm_map,
            normal_scale=0.52,
            roughness_texture=head_rough_map,
            shading_mode="studio_skin",
            cull_backfaces=False,
            roughness=1.0,
            metallic=0.0,
            ambient=0.22,
            wrap_diffuse=0.46,
            sss_strength=0.34,
            specular_strength=0.24,
            rim_strength=0.095,
            rim_color=(1.0, 0.96, 0.92),
            env_strength=0.04,
        )
        if bool(getattr(head_3d, "is_welded", False)) and getattr(hyb, "tri_mask_head", None) is not None:
            # Share exact `ren_v` & `ren_n` vertices with `mesh_base_skin` along `ring_nk_base` (0.000u C0 & 0.000deg G1!)
            mesh_head_skin, head_skin_v_idx = _build_compacted_submesh(hyb.tri_mask_head, mat_head_skin)
            if head_3d.ear_mesh is not None:
                em = head_3d.ear_mesh
                ev_e0 = em.sim_verts[em.render_sim_idx]
                en_e0 = em.sim_normals[em.render_sim_idx]
                mesh_head_ears = GL3DMesh(
                    ev_e0, en_e0, em.render_colors, em.render_tris[:, [0, 2, 1]],
                    uvs=em.render_uvs, material=mat_head_skin,
                )
        else:
            hm = head_3d.skin_mesh
            hv0 = hm.sim_verts[hm.render_sim_idx]
            hn0 = hm.sim_normals[hm.render_sim_idx]
            mesh_head_skin = GL3DMesh(
                hv0, hn0, hm.render_colors, hm.render_tris[:, [0, 2, 1]],
                uvs=hm.render_uvs, material=mat_head_skin,
            )

        # Combine L & R glossy 3D eyeballs into one wet-cornea clearcoat Studio Skin PBR mesh
        n_el = len(head_3d.eye_verts_l)
        ev0 = np.vstack([head_3d.eye_verts_l, head_3d.eye_verts_r])
        en0 = np.vstack([head_3d.eye_norms_l, head_3d.eye_norms_r])
        euv0 = np.vstack([head_3d.eye_uvs_l, head_3d.eye_uvs_r])
        ec0 = np.vstack([head_3d.eye_colors_l, head_3d.eye_colors_r])
        et0 = np.vstack([head_3d.eye_tris_l, head_3d.eye_tris_r + np.uint32(n_el)])
        mat_eye = GL3DMaterial(
            color=(1.0, 1.0, 1.0, 1.0),
            albedo_texture=eye_atlas,
            shading_mode="studio_skin",
            cull_backfaces=False,
            roughness=0.030,
            metallic=0.0,
            ambient=0.42,
            wrap_diffuse=0.48,
            sss_strength=0.0,
            specular_strength=0.95,
            clearcoat=1.0,
            clearcoat_roughness=0.052,
            rim_strength=0.08,
            env_strength=0.34,
            cast_shadows=False,
            receive_shadows=False,
        )
        mesh_head_eyes = GL3DMesh(
            ev0, en0, ec0, et0[:, [0, 2, 1]],
            uvs=euv0, material=mat_eye,
        )

        mat_eyelid = GL3DMaterial(
            color=(1.0, 1.0, 1.0, 1.0),
            shading_mode="studio_skin",
            cull_backfaces=False,
            roughness=0.66,
            metallic=0.0,
            ambient=0.22,
            wrap_diffuse=0.46,
            sss_strength=0.34,
            specular_strength=0.22,
            rim_strength=0.095,
            rim_color=(1.0, 0.96, 0.92),
            env_strength=0.04,
            cast_shadows=False,
            receive_shadows=False,
        )
        # In welded head mode, split dark eyelashes (matte keratin, ZERO red skin SSS!) and
        # wet junctions (glossy clearcoat caruncle + tear meniscus) into dedicated physical materials!
        if (
            bool(getattr(head_3d, "is_welded", False))
            and head_3d.eyelash_verts is not None
            and head_3d.eyelash_tris is not None
            and len(head_3d.eyelash_verts) > 0
        ):
            mat_eyelash = GL3DMaterial(
                color=(1.0, 1.0, 1.0, 1.0),
                opacity=0.96,
                albedo_texture=lash_atlas,
                shading_mode="studio_skin",
                cull_backfaces=False,
                roughness=0.52,
                metallic=0.0,
                ambient=0.24,
                wrap_diffuse=0.42,
                sss_strength=0.0,
                specular_strength=0.04,
                rim_strength=0.0,
                env_strength=0.0,
                cast_shadows=False,
                receive_shadows=False,
            )
            mesh_head_eyelashes = GL3DMesh(
                head_3d.eyelash_verts, head_3d.eyelash_norms, head_3d.eyelash_colors,
                head_3d.eyelash_tris[:, [0, 2, 1]], uvs=head_3d.eyelash_uvs, material=mat_eyelash,
            )
            if (
                head_3d.eye_wet_verts is not None
                and head_3d.eye_wet_tris is not None
                and len(head_3d.eye_wet_verts) > 0
            ):
                mat_eye_wet = GL3DMaterial(
                    color=(1.0, 1.0, 1.0, 1.0),
                    opacity=0.88,
                    shading_mode="studio_skin",
                    cull_backfaces=False,
                    roughness=0.05,
                    metallic=0.0,
                    ambient=0.32,
                    wrap_diffuse=0.45,
                    sss_strength=0.0,
                    specular_strength=0.90,
                    clearcoat=1.0,
                    clearcoat_roughness=0.025,
                    rim_strength=0.08,
                    env_strength=0.30,
                    cast_shadows=False,
                    receive_shadows=False,
                )
                mesh_head_eye_wet = GL3DMesh(
                    head_3d.eye_wet_verts, head_3d.eye_wet_norms, head_3d.eye_wet_colors,
                    head_3d.eye_wet_tris[:, [0, 2, 1]], material=mat_eye_wet,
                )
        else:
            mesh_head_eyelids = GL3DMesh(
                head_3d.eyelid_verts, head_3d.eyelid_norms, head_3d.eyelid_colors,
                head_3d.eyelid_tris[:, [0, 2, 1]], material=mat_eyelid,
            )

        # Alpha-feathered multi-strand brow hairs rendered in translucent pass strictly over forehead depth buffer
        # CRITICAL: keep `opacity=0.96` (< 0.98) so `gl_renderer` routes `mesh_head_brows` to the
        # alpha-blended translucent pass (setting >= 0.98 triggers `u_alpha_pass=1` & discards all hair texels!).
        mat_brow = GL3DMaterial(
            color=(1.0, 1.0, 1.0, 1.0),
            albedo_texture=brow_atlas,
            shading_mode="studio_skin",
            cull_backfaces=False,
            opacity=0.96,
            roughness=0.52,
            metallic=0.0,
            ambient=0.24,
            wrap_diffuse=0.48,
            sss_strength=0.0,
            specular_strength=0.04,
            rim_strength=0.0,
            env_strength=0.0,
            cast_shadows=False,
            receive_shadows=False,
        )
        mesh_head_brows = GL3DMesh(
            head_3d.brow_verts, head_3d.brow_norms, head_3d.brow_colors,
            head_3d.brow_tris[:, [0, 2, 1]],
            uvs=head_3d.brow_uvs, material=mat_brow,
        )
        mat_mouth = GL3DMaterial(
            color=(1.0, 1.0, 1.0, 1.0),
            shading_mode="studio_skin",
            cull_backfaces=False,
            roughness=0.22,
            metallic=0.0,
            ambient=0.26,
            wrap_diffuse=0.46,
            sss_strength=0.08,
            specular_strength=0.34,
            clearcoat=0.16,
            clearcoat_roughness=0.18,
            rim_strength=0.0,
            env_strength=0.06,
            cast_shadows=False,
            receive_shadows=False,
        )
        mesh_head_mouth = GL3DMesh(
            head_3d.mouth_verts, head_3d.mouth_norms, head_3d.mouth_colors,
            head_3d.mouth_tris[:, [0, 2, 1]], material=mat_mouth,
        )

        # Phase 10A/10B Studio 3D Hair Assembly (opaque scalp under-cap + 2-pass Kajiya-Kay arched hair cards!)
        hair_3d = build_anatomical_hair_3d(head_3d, hyb.mesh.rest_pose, cfg)
        if hair_3d is not None:
            hair_atlas = Surface(_HAIR_ATLAS_SIZE, _HAIR_ATLAS_SIZE)
            draw_hair_3d_atlas(hair_atlas, cfg)
            hair_norm_map = build_hair_3d_normal_map(size=_HAIR_NORM_SIZE)
            hair_strand_map = build_hair_3d_strand_data_map(size=_HAIR_NORM_SIZE)
            mat_hair_cap = GL3DMaterial(
                color=(1.0, 1.0, 1.0, 1.0),
                albedo_texture=hair_atlas,
                normal_texture=hair_norm_map,
                normal_scale=0.46,
                roughness_texture=hair_strand_map,
                shading_mode="studio_hair",
                cull_backfaces=False,
                opacity=1.0,
                roughness=0.44,
                metallic=0.0,
                ambient=0.22,
                specular_strength=0.72,
                rim_strength=0.125,
                rim_color=(1.0, 0.97, 0.93),
                env_strength=0.05,
                cast_shadows=False,
                receive_shadows=False,
            )
            mesh_head_hair_cap = GL3DMesh(
                hair_3d.cap_verts, hair_3d.cap_norms, hair_3d.cap_colors,
                hair_3d.cap_tris[:, [0, 2, 1]],
                uvs=hair_3d.cap_uvs, material=mat_hair_cap,
            )
            if len(hair_3d.card_tris) > 0:
                mat_hair_cards = GL3DMaterial(
                    color=(1.0, 1.0, 1.0, 1.0),
                    albedo_texture=hair_atlas,
                    normal_texture=hair_norm_map,
                    normal_scale=0.36,
                    roughness_texture=hair_strand_map,
                    shading_mode="studio_hair",
                    cull_backfaces=False,
                    opacity=1.0,
                    roughness=0.38,
                    metallic=0.0,
                    ambient=0.22,
                    specular_strength=0.82,
                    rim_strength=0.105,
                    rim_color=(1.0, 0.97, 0.93),
                    env_strength=0.05,
                    cast_shadows=False,
                    receive_shadows=False,
                )
                mesh_head_hair_cards = GL3DMesh(
                    hair_3d.card_verts, hair_3d.card_norms, hair_3d.card_colors,
                    hair_3d.card_tris[:, [0, 2, 1]],
                    uvs=hair_3d.card_uvs, material=mat_hair_cards,
                )

    state = {
        "cfg_sig": cfg_sig,
        "hyb": hyb,
        "garment": garment,
        "legs": legs_data,
        "atlas": atlas,
        "garment_atlas": garment_atlas,
        "legs_atlas": legs_atlas,
        "mesh_base_cloth": mesh_base_cloth,
        "mesh_base_skin": mesh_base_skin,
        "mesh_garment_cloth": mesh_garment_cloth,
        "mesh_garment_larm_low": mesh_garment_larm_low,
        "mesh_garment_rarm_low": mesh_garment_rarm_low,
        "garment_larm_v_idx": garment_larm_v_idx,
        "garment_rarm_v_idx": garment_rarm_v_idx,
        "base_cloth_v_idx": base_cloth_v_idx,
        "base_skin_v_idx": base_skin_v_idx,
        "mesh_larm_cloth": mesh_larm_cloth,
        "mesh_larm_skin": mesh_larm_skin,
        "larm_cloth_v_idx": larm_cloth_v_idx,
        "larm_skin_v_idx": larm_skin_v_idx,
        "mesh_rarm_cloth": mesh_rarm_cloth,
        "mesh_rarm_skin": mesh_rarm_skin,
        "rarm_cloth_v_idx": rarm_cloth_v_idx,
        "rarm_skin_v_idx": rarm_skin_v_idx,
        "mesh_legs": mesh_legs,
        "head_3d": head_3d,
        "body_neck_rim_v_idx": body_neck_rim_v_idx,
        "head_atlas": head_atlas,
        "eye_atlas": eye_atlas,
        "brow_atlas": brow_atlas,
        "lash_atlas": lash_atlas,
        "head_norm_map": head_norm_map,
        "head_rough_map": head_rough_map,
        "mesh_head_skin": mesh_head_skin,
        "mesh_head_ears": mesh_head_ears,
        "head_skin_v_idx": head_skin_v_idx,
        "mesh_head_eyes": mesh_head_eyes,
        "mesh_head_eyelids": mesh_head_eyelids,
        "mesh_head_eyelashes": mesh_head_eyelashes,
        "mesh_head_eye_wet": mesh_head_eye_wet,
        "mesh_head_brows": mesh_head_brows,
        "mesh_head_mouth": mesh_head_mouth,
        "hair_3d": hair_3d,
        "hair_atlas": hair_atlas,
        "hair_norm_map": hair_norm_map,
        "mesh_head_hair_cap": mesh_head_hair_cap,
        "mesh_head_hair_cards": mesh_head_hair_cards,
    }
    rig._state_hybrid_3d = state
    return state


def _composite_gl_pass(
    renderer: Any,
    meshes: List[GL3DMesh],
    gl_cam: GL3DCamera,
    lights: List[GL3DLight],
    surface: Surface,
    tx_scr: float,
    ty_scr: float,
    ox: float,
    oy: float,
    ratio: float,
    opacity: int,
    blend_mode: Optional[Any] = None,
    shadows: bool = False,
) -> bool:
    """Renders `meshes` to offscreen FBO and composites aligned 1:1 with `surface`."""
    if not meshes:
        return True
    gl_surf = renderer.render(
        meshes,
        gl_cam,
        lights=lights,
        shadows=shadows,
        shadow_map_size=2048 if shadows else 1024,
        shadow_bias=0.0022,
    )
    if gl_surf is None or getattr(gl_surf, "image", None) is None:
        return False
    canvas = getattr(surface, "canvas", None)
    if canvas is None:
        return False

    canvas.save()
    canvas.translate(float(tx_scr), float(ty_scr))
    if abs(ratio - 1.0) > 1e-4:
        canvas.scale(float(ratio), float(ratio))
    paint = skia.Paint(AntiAlias=True)
    if opacity < 255:
        paint.setAlpha(max(0, min(255, int(opacity))))
    if blend_mode is not None:
        paint.setBlendMode(blend_mode)
    sampling = (
        skia.SamplingOptions(skia.FilterMode.kLinear, skia.MipmapMode.kLinear)
        if ratio < 0.45
        else skia.SamplingOptions(skia.FilterMode.kLinear)
    )
    canvas.drawImage(
        gl_surf.image,
        float(-ox),
        float(-oy),
        sampling,
        paint,
    )
    canvas.restore()
    return True


def _compute_hand_info(
    rig: Any,
    hyb: ConnectedTorsoArmsData,
    s_verts: np.ndarray,
    is_left: bool,
    tx_scr: float,
    ty_scr: float,
    px_per_unit: float,
) -> Optional[Dict[str, Any]]:
    """Extracts solved post-XPBD screen wrist/forearm anchors for Pass-2 head crossing checks."""
    w_idx = hyb.wrist_idx_L if is_left else hyb.wrist_idx_R
    f_idx = hyb.forearm_idx_L if is_left else hyb.forearm_idx_R
    if len(w_idx) == 0 or len(f_idx) == 0:
        return None
    w_3d = np.mean(s_verts[w_idx], axis=0)
    f_3d = np.mean(s_verts[f_idx], axis=0)
    return {
        "wx_s": float(tx_scr + w_3d[0] * px_per_unit),
        "wy_s": float(ty_scr - w_3d[1] * px_per_unit),
        "fx_s": float(tx_scr + f_3d[0] * px_per_unit),
        "fy_s": float(ty_scr - f_3d[1] * px_per_unit),
    }


_ARM_BONE_SETS: Tuple[Tuple[int, ...], Tuple[int, ...]] = (
    tuple(
        BONE_INDEX[k] for k in (
            "clavicle_L", "upper_arm_L", "lower_arm_L", "forearm_twist_L",
            "hand_L", "metacarpal_ulnar_L", "thumb_cmc_L", "thumb_L", "thumb_tip_L",
            "index_L", "index_pip_L", "index_tip_L",
            "middle_L", "middle_pip_L", "middle_tip_L",
            "ring_L", "ring_pip_L", "ring_tip_L",
            "pinky_L", "pinky_pip_L", "pinky_tip_L",
        )
    ),
    tuple(
        BONE_INDEX[k] for k in (
            "clavicle_R", "upper_arm_R", "lower_arm_R", "forearm_twist_R",
            "hand_R", "metacarpal_ulnar_R", "thumb_cmc_R", "thumb_R", "thumb_tip_R",
            "index_R", "index_pip_R", "index_tip_R",
            "middle_R", "middle_pip_R", "middle_tip_R",
            "ring_R", "ring_pip_R", "ring_tip_R",
            "pinky_R", "pinky_pip_R", "pinky_tip_R",
        )
    ),
)


def _apply_hand_body_contact_shadow(
    hyb: ConnectedTorsoArmsData,
    s_verts: np.ndarray,
    s_norms: np.ndarray,
    base_colors: np.ndarray,
    dyn_skin_cols: Optional[np.ndarray],
    cap_a: np.ndarray,
    cap_b: np.ndarray,
    p_orig: np.ndarray,
    p_ax: np.ndarray,
    p_dims: np.ndarray,
    light_rad: float,
) -> Tuple[Optional[np.ndarray], Optional[np.ndarray]]:
    """Applies soft 3D contact shadow under hands hovering closely over the torso or opposite arm."""
    m_data = hyb.mesh
    n_sim = s_verts.shape[0]
    non_self = getattr(hyb, "_non_self_arm_masks", None)
    if non_self is None:
        b0 = m_data.bone_ids[:, 0]
        non_self = (
            ~np.isin(b0, _ARM_BONE_SETS[0]),
            ~np.isin(b0, _ARM_BONE_SETS[1]),
        )
        try:
            setattr(hyb, "_non_self_arm_masks", non_self)
        except AttributeError:
            pass

    sh_occ = np.zeros(n_sim, dtype=np.float32)
    any_hit = False
    # Slight directional offset opposite studio key light in Y-up 3D space
    lx_off = -math.cos(light_rad) * 0.22
    ly_off = +math.sin(light_rad) * 0.22

    for sd in (0, 1):
        plen = float(p_dims[sd, 0])
        pw = float(p_dims[sd, 1])
        if plen < 1e-4 or pw < 1e-4:
            continue
        # 6 compact shadow spheres per hand (palm center, knuckle bar, and 4 mid-finger segments)
        c_pts = np.empty((6, 3), dtype=np.float32)
        c_rad = np.empty(6, dtype=np.float32)
        c_pts[0] = p_orig[sd] + p_ax[sd] * (0.46 * plen)
        c_rad[0] = 0.92 * pw
        c_pts[1] = p_orig[sd] + p_ax[sd] * (0.88 * plen)
        c_rad[1] = 0.84 * pw
        for f_k in range(4):
            si = (f_k + 1) * 3 + 1
            c_pts[2 + f_k] = 0.5 * (cap_a[sd, si] + cap_b[sd, si])
            c_rad[2 + f_k] = 0.44 * pw

        r_max = float(np.max(c_rad)) * 1.60
        z_max_d = float(np.max(c_rad)) * 3.10
        x_lo = float(np.min(c_pts[:, 0])) - r_max
        x_hi = float(np.max(c_pts[:, 0])) + r_max
        y_lo = float(np.min(c_pts[:, 1])) - r_max
        y_hi = float(np.max(c_pts[:, 1])) + r_max
        z_hi = float(np.max(c_pts[:, 2]))
        z_lo = float(np.min(c_pts[:, 2])) - z_max_d

        cand_mask = (
            non_self[sd]
            & (s_verts[:, 0] >= x_lo) & (s_verts[:, 0] <= x_hi)
            & (s_verts[:, 1] >= y_lo) & (s_verts[:, 1] <= y_hi)
            & (s_verts[:, 2] >= z_lo) & (s_verts[:, 2] <= z_hi)
            & (s_norms[:, 2] > 0.08)
        )
        c_idx = np.nonzero(cand_mask)[0]
        if c_idx.size == 0:
            continue

        cv = s_verts[c_idx]
        cn_z = np.clip(s_norms[c_idx, 2], 0.25, 1.0)
        local_occ = np.zeros(c_idx.size, dtype=np.float32)
        for j in range(6):
            r_j = float(c_rad[j])
            dz = float(c_pts[j, 2]) - cv[:, 2]
            z_span = 3.10 * r_j
            tz = np.clip(1.0 - dz / max(1e-4, z_span), 0.0, 1.0)
            tz = np.where((dz > 0.02 * r_j) & (dz < z_span), tz, 0.0)
            # Soft onset right behind hand so grazing contacts never hard-step
            tz *= np.clip((dz - 0.02 * r_j) / max(1e-4, 0.28 * r_j), 0.0, 1.0)
            dx = cv[:, 0] - (float(c_pts[j, 0]) + lx_off * dz)
            dy = cv[:, 1] - (float(c_pts[j, 1]) + ly_off * dz)
            r_xy = 1.55 * r_j
            t_xy = np.clip(1.0 - np.hypot(dx, dy) / max(1e-4, r_xy), 0.0, 1.0)
            occ_j = 0.22 * (t_xy * t_xy) * (tz * tz) * cn_z
            local_occ = np.maximum(local_occ, occ_j)

        hit = local_occ > 1e-3
        if np.any(hit):
            any_hit = True
            h_idx = c_idx[hit]
            sh_occ[h_idx] = np.maximum(sh_occ[h_idx], local_occ[hit])

    if not any_hit:
        return None, dyn_skin_cols

    ren_occ = sh_occ[m_data.render_sim_idx]
    cloth_cols = base_colors.copy()
    cloth_mul = 1.0 - ren_occ
    cloth_cols[:, 0] *= cloth_mul
    cloth_cols[:, 1] *= cloth_mul
    cloth_cols[:, 2] *= cloth_mul

    skin_cols = dyn_skin_cols.copy() if dyn_skin_cols is not None else base_colors.copy()
    skin_cols[:, 0] *= (1.0 - ren_occ * 0.54)
    skin_cols[:, 1] *= (1.0 - ren_occ * 0.74)
    skin_cols[:, 2] *= (1.0 - ren_occ * 0.84)
    return cloth_cols, skin_cols


def _draw_hand_head_contact_shadow(
    canvas: Any,
    rig: Any,
    head_part: Any,
    head_bounds: Tuple[float, float, float, float],
    eff_head_rot: float,
    cross_L: bool,
    cross_R: bool,
    cap_a: np.ndarray,
    cap_b: np.ndarray,
    cap_r: np.ndarray,
    p_orig: np.ndarray,
    p_ax: np.ndarray,
    p_dims: np.ndarray,
    tx_scr: float,
    ty_scr: float,
    px_per_unit: float,
    light_rad: float,
) -> None:
    """Draws a warm, complexion-matched feathered contact shadow from a head-crossing hand strictly inside the jaw/face silhouette."""
    if canvas is None or head_part is None or rig.opacity <= 0:
        return
    if not (cross_L or cross_R):
        return
    hx_c, hy_c, hw_c, hh_c = head_bounds
    if hw_c <= 2.0 or hh_c <= 2.0:
        return

    cfg = getattr(rig, "config", None)
    head_yaw = max(-1.0, min(1.0, float(getattr(head_part, "head_yaw", getattr(cfg, "head_yaw", 0.0) if cfg else 0.0))))
    jaw_drop = max(0.0, min(1.0, float(getattr(head_part, "jaw_drop", 0.0))))
    pts = get_face_points(head_part.face_shape, 0.0, 0.0, hw_c, hh_c, jaw_drop=jaw_drop, yaw=head_yaw, config=cfg)
    if len(pts) < 3:
        return

    head_path = skia.Path()
    head_path.moveTo(float(pts[0][0]), float(pts[0][1]))
    for pt in pts[1:]:
        head_path.lineTo(float(pt[0]), float(pt[1]))
    head_path.close()

    triad = derive_skin_triad(cfg.get_skin()) if (cfg and hasattr(cfg, "get_skin")) else {"line": (160, 110, 80)}
    line_col = cfg.get_skin_line_color() if (cfg and hasattr(cfg, "get_skin_line_color")) else triad["line"]
    sh_r = max(14, min(190, int(round(line_col[0] * 0.78))))
    sh_g = max(10, min(150, int(round(line_col[1] * 0.70))))
    sh_b = max(8,  min(130, int(round(line_col[2] * 0.64))))

    sh_dx = -math.cos(light_rad) * 3.6 * px_per_unit
    sh_dy = -math.sin(light_rad) * 3.6 * px_per_unit
    sh_alpha = max(0, min(255, int(round(34 * (rig.opacity / 255.0)))))
    if sh_alpha < 2:
        return

    def _to_scr(p3: np.ndarray) -> Tuple[float, float]:
        return (float(tx_scr + p3[0] * px_per_unit + sh_dx), float(ty_scr - p3[1] * px_per_unit + sh_dy))

    canvas.save()
    canvas.translate(float(hx_c), float(hy_c))
    if abs(eff_head_rot) > 0.01:
        canvas.rotate(float(eff_head_rot))
    canvas.clipPath(head_path, doAntiAlias=True)
    if abs(eff_head_rot) > 0.01:
        canvas.rotate(float(-eff_head_rot))
    canvas.translate(float(-hx_c), float(-hy_c))

    blur_sig = max(2.2, hw_c * 0.044)
    for sd, active in ((0, cross_L), (1, cross_R)):
        if not active:
            continue
        plen = float(p_dims[sd, 0])
        pw = float(p_dims[sd, 1])
        if plen < 1e-4 or pw < 1e-4:
            continue
        # Soft palm cushion shadow
        p0_s = _to_scr(p_orig[sd] + p_ax[sd] * (0.18 * plen))
        p1_s = _to_scr(p_orig[sd] + p_ax[sd] * (0.92 * plen))
        palm_sw = max(2.5, pw * 1.65 * px_per_unit)
        p_palm = skia.Path()
        p_palm.moveTo(p0_s[0], p0_s[1])
        p_palm.lineTo(p1_s[0], p1_s[1])
        canvas.drawPath(
            p_palm,
            skia.Paint(
                Color=skia.ColorSetARGB(sh_alpha, sh_r, sh_g, sh_b),
                Style=skia.Paint.kStroke_Style,
                StrokeWidth=float(palm_sw),
                StrokeCap=skia.Paint.kRound_Cap,
                MaskFilter=skia.MaskFilter.MakeBlur(skia.kNormal_BlurStyle, float(blur_sig)),
                AntiAlias=True,
            ),
        )
        # Thumb & extended index cast primary jawline contact shadow; curled middle finger casts softer secondary fill
        for d_idx, d_w in ((0, 0.85), (1, 0.85), (2, 0.42)):
            s0 = d_idx * 3
            a_s = _to_scr(cap_a[sd, s0])
            m_s = _to_scr(cap_b[sd, s0 + 1])
            b_s = _to_scr(cap_b[sd, s0 + 2])
            f_sw = max(1.8, float(cap_r[sd, s0 + 1]) * 1.90 * px_per_unit)
            p_dig = skia.Path()
            p_dig.moveTo(a_s[0], a_s[1])
            p_dig.quadTo(m_s[0], m_s[1], b_s[0], b_s[1])
            canvas.drawPath(
                p_dig,
                skia.Paint(
                    Color=skia.ColorSetARGB(int(round(sh_alpha * d_w)), sh_r, sh_g, sh_b),
                    Style=skia.Paint.kStroke_Style,
                    StrokeWidth=float(f_sw),
                    StrokeCap=skia.Paint.kRound_Cap,
                    MaskFilter=skia.MaskFilter.MakeBlur(skia.kNormal_BlurStyle, float(blur_sig * 0.84)),
                    AntiAlias=True,
                ),
            )
    canvas.restore()


def _is_arm_crossing_head(
    rig: Any,
    is_left: bool,
    is_front: bool,
    info: Optional[Dict[str, Any]],
    head_bounds: Tuple[float, float, float, float],
) -> bool:
    """Checks whether a front-layered forearm crosses in front of the face/chin (Pass 2 over head)."""
    if not is_front or info is None:
        return False
    if is_left and float(getattr(rig, "_thinking_weight", 0.0)) > 0.15:
        return True
    hx_s, hy_s, hw_s, hh_s = head_bounds
    wx_s, wy_s = info["wx_s"], info["wy_s"]
    fx_s, fy_s = info["fx_s"], info["fy_s"]
    # Overhead arms raised alongside head/ear stay behind face so the sleeve never splits mid-elbow
    if fy_s < hy_s + hh_s * 0.65:
        return False
    x_min, x_max = hx_s - hw_s * 0.68, hx_s + hw_s * 0.68
    y_min, y_max = hy_s - hh_s * 0.65, hy_s + hh_s * 0.72
    for px, py in ((wx_s, wy_s), (0.5 * (wx_s + fx_s), 0.5 * (wy_s + fy_s))):
        if x_min <= px <= x_max and y_min <= py <= y_max:
            return True
    return False


_GL_MESH_ACCEPTS_COLORS: Optional[bool] = None


def _update_gl_mesh_geom(
    mesh: Optional[GL3DMesh],
    v_idx: np.ndarray,
    ren_v: np.ndarray,
    ren_n: np.ndarray,
    ren_cols: Optional[np.ndarray] = None,
) -> None:
    """Updates deformed vertices/normals and optional per-frame vertex AO colors on a GL3DMesh."""
    global _GL_MESH_ACCEPTS_COLORS
    if mesh is None or len(v_idx) == 0:
        return
    if ren_cols is not None:
        if _GL_MESH_ACCEPTS_COLORS is None:
            _GL_MESH_ACCEPTS_COLORS = "colors" in inspect.signature(mesh.update_geometry).parameters
        if _GL_MESH_ACCEPTS_COLORS:
            mesh.update_geometry(verts=ren_v[v_idx], normals=ren_n[v_idx], colors=ren_cols[v_idx])
            return
    mesh.update_geometry(verts=ren_v[v_idx], normals=ren_n[v_idx])


def draw_character_3d(rig: Any, surface: Surface, camera: Any = None) -> bool:
    """Renders `rig` via Hybrid 2.5D + Connected Watertight Torso/Arms pipeline.

    Returns `True` on success, or `False` if ModernGL offscreen FBO is unavailable.
    """
    state = _ensure_hybrid_state(rig)
    hyb: ConnectedTorsoArmsData = state["hyb"]
    legs_data: ConnectedLegsData = state["legs"]
    m_data = hyb.mesh
    garment: Optional[GarmentShellData] = state.get("garment")
    mesh_base_cloth: Optional[GL3DMesh] = state["mesh_base_cloth"]
    mesh_base_skin: Optional[GL3DMesh] = state["mesh_base_skin"]
    mesh_garment_cloth: Optional[GL3DMesh] = state.get("mesh_garment_cloth")
    mesh_garment_larm_low: Optional[GL3DMesh] = state.get("mesh_garment_larm_low")
    mesh_garment_rarm_low: Optional[GL3DMesh] = state.get("mesh_garment_rarm_low")
    garment_larm_v_idx: np.ndarray = state.get("garment_larm_v_idx", np.zeros((0,), dtype=np.int32))
    garment_rarm_v_idx: np.ndarray = state.get("garment_rarm_v_idx", np.zeros((0,), dtype=np.int32))
    base_cloth_v_idx: np.ndarray = state["base_cloth_v_idx"]
    base_skin_v_idx: np.ndarray = state["base_skin_v_idx"]
    mesh_larm_cloth: Optional[GL3DMesh] = state["mesh_larm_cloth"]
    mesh_larm_skin: Optional[GL3DMesh] = state["mesh_larm_skin"]
    larm_cloth_v_idx: np.ndarray = state["larm_cloth_v_idx"]
    larm_skin_v_idx: np.ndarray = state["larm_skin_v_idx"]
    mesh_rarm_cloth: Optional[GL3DMesh] = state["mesh_rarm_cloth"]
    mesh_rarm_skin: Optional[GL3DMesh] = state["mesh_rarm_skin"]
    rarm_cloth_v_idx: np.ndarray = state["rarm_cloth_v_idx"]
    rarm_skin_v_idx: np.ndarray = state["rarm_skin_v_idx"]
    mesh_legs: GL3DMesh = state["mesh_legs"]
    head_3d: Optional[Head3DData] = state.get("head_3d")
    mesh_head_skin: Optional[GL3DMesh] = state.get("mesh_head_skin")
    mesh_head_ears: Optional[GL3DMesh] = state.get("mesh_head_ears")
    head_skin_v_idx: Optional[np.ndarray] = state.get("head_skin_v_idx")
    mesh_head_eyes: Optional[GL3DMesh] = state.get("mesh_head_eyes")
    mesh_head_eyelids: Optional[GL3DMesh] = state.get("mesh_head_eyelids")
    mesh_head_eyelashes: Optional[GL3DMesh] = state.get("mesh_head_eyelashes")
    mesh_head_eye_wet: Optional[GL3DMesh] = state.get("mesh_head_eye_wet")
    mesh_head_brows: Optional[GL3DMesh] = state.get("mesh_head_brows")
    mesh_head_mouth: Optional[GL3DMesh] = state.get("mesh_head_mouth")
    hair_3d: Optional[Hair3DData] = state.get("hair_3d")
    mesh_head_hair_cap: Optional[GL3DMesh] = state.get("mesh_head_hair_cap")
    mesh_head_hair_cards: Optional[GL3DMesh] = state.get("mesh_head_hair_cards")
    has_head_3d = (head_3d is not None and mesh_head_skin is not None)

    # Run Numba DQS + XPBD Soft-Tissue Physics on connected torso + arms (XPBD gated off distal hand)
    rp = m_data.rest_pose
    is_bare_hyb = bool(getattr(hyb, "is_bare_body", False))
    if is_bare_hyb:
        s_verts, posed_arm_pts, dq_r, dq_d, posed_quats, joint_flex_sin, thenar_opp = deform_bare_body_3d(
            hyb, rig, tilt_wrist_bone=True, apply_hand_psd=True,
        )
    else:
        s_verts, posed_arm_pts, dq_r, dq_d, posed_quats, joint_flex_sin, thenar_opp = deform_connected_torso_arms(
            hyb, rig, tilt_wrist_bone=True, apply_hand_psd=True,
        )
    s_norms = compute_body_skin_normals(s_verts, hyb) if is_bare_hyb else compute_normals_numba(s_verts, m_data.sim_tris)
    g_ren_v: Optional[np.ndarray] = None
    g_ren_n: Optional[np.ndarray] = None
    dyn_garment_cols: Optional[np.ndarray] = None
    if garment is not None and mesh_garment_cloth is not None:
        g_sim_v = deform_layered_garment_3d(
            garment, hyb, s_verts, s_norms, dq_r, dq_d, posed_quats, posed_arm_pts, n_xpbd_iters=6,
        )
        gm_data = garment.mesh
        g_sim_n = compute_normals_numba(g_sim_v, gm_data.sim_tris)
        if garment.has_sleeves:
            g_sim_n = smooth_garment_normals_numba(
                g_sim_n,
                garment.fair_offsets,
                garment.fair_nbrs,
                garment.fair_weight,
                n_iters=20 if len(g_sim_v) >= 3500 else 8,
            )
        g_ren_v = g_sim_v[gm_data.render_sim_idx]
        g_ren_n = g_sim_n[gm_data.render_sim_idx]
        sc_b_g = BONE_INDEX["spine_chest"]
        c_up_g = _quat_rotate_vec(posed_quats[sc_b_g], np.array([0.0, 1.0, 0.0], dtype=np.float32))
        c_fw_g = _quat_rotate_vec(posed_quats[sc_b_g], np.array([0.0, 0.0, 1.0], dtype=np.float32))
        t_pos_g = skin_dqs_numba(
            np.zeros((1, 3), dtype=np.float32),
            np.array([[sc_b_g, 0, 0, 0]], dtype=np.int32),
            np.array([[1.0, 0.0, 0.0, 0.0]], dtype=np.float32),
            dq_r, dq_d,
        )[0]
        l_rad_g = math.radians(float(getattr(rig.config, "light_angle", -42.0)))
        ld_raw = np.array([math.cos(l_rad_g) * 0.72, -math.sin(l_rad_g) * 0.68, 0.78], dtype=np.float32)
        ld_raw /= max(1e-5, float(np.linalg.norm(ld_raw)))
        dyn_garment_cols = compute_garment_dynamic_ao_numba(
            g_sim_v,
            g_sim_n,
            gm_data.render_colors,
            gm_data.render_sim_idx,
            gm_data.edge_pairs,
            gm_data.edge_rest_len,
            garment.region_tag,
            garment.is_lining,
            posed_arm_pts[0],
            posed_arm_pts[1],
            posed_arm_pts[6],
            posed_arm_pts[2],
            posed_arm_pts[3],
            posed_arm_pts[7],
            t_pos_g,
            c_up_g,
            c_fw_g,
            float(rp.arm_r),
            float(rp.torso_h),
            1 if garment.has_sleeves else 0,
            ld_raw,
            1 if getattr(garment, "is_long_sleeve", False) else 0,
        )

    light_ang = float(getattr(rig.config, "light_angle", -42.0))
    l_rad = math.radians(light_ang)
    dyn_cloth_cols: Optional[np.ndarray] = None
    dyn_skin_cols: Optional[np.ndarray] = None
    hand_caps: Optional[Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = None
    h_ao_idx = getattr(hyb, "hand_ao_vert_idx", None)
    if h_ao_idx is not None and len(h_ao_idx) > 0:
        cap_a, cap_b, cap_r, p_orig, p_ax, p_up, p_fwd, p_dims = build_hand_ao_capsules(
            rp, dq_r, dq_d, posed_quats,
        )
        hand_caps = (cap_a, cap_b, cap_r, p_orig, p_ax, p_dims)
        dyn_skin_cols = compute_hand_contact_ao_numba(
            s_verts,
            s_norms,
            m_data.render_colors,
            m_data.render_sim_idx,
            h_ao_idx,
            hyb.hand_ao_side,
            hyb.hand_ao_digit,
            hyb.hand_ao_base,
            hyb.hand_ao_flex_bone,
            hyb.hand_ao_flex_w,
            joint_flex_sin,
            cap_a,
            cap_b,
            cap_r,
            p_orig,
            p_ax,
            p_up,
            p_fwd,
            p_dims,
        )
        dyn_cloth_cols, dyn_skin_cols = _apply_hand_body_contact_shadow(
            hyb, s_verts, s_norms, m_data.render_colors, dyn_skin_cols,
            cap_a, cap_b, p_orig, p_ax, p_dims, l_rad,
        )
    # Studio inner-elbow crease AO for BOTH full sleeves (cloth fold) AND bare/short-sleeve arms (warm antecubital skin crease)
    if len(hyb.elb_idx) > 0:
        is_cloth_elbow = float(getattr(hyb, "arm_elbow_scale", 1.0)) < 0.60
        sim_occ = np.zeros(len(s_verts), dtype=np.float32)
        for sd_e, (p_sh_e, p_el_e, p_wr_e) in (
            (0, (posed_arm_pts[0], posed_arm_pts[1], posed_arm_pts[6])),
            (1, (posed_arm_pts[2], posed_arm_pts[3], posed_arm_pts[7])),
        ):
            u_e = p_el_e - p_sh_e
            l_e = p_wr_e - p_el_e
            u_n = float(np.linalg.norm(u_e))
            l_n = float(np.linalg.norm(l_e))
            if u_n < 1e-4 or l_n < 1e-4:
                continue
            u_e = u_e / u_n
            l_e = l_e / l_n
            b_e = math.acos(max(-0.92, min(1.0, float(np.dot(u_e, l_e)))))
            if b_e < 0.28:
                continue
            out_e = u_e - l_e
            o_n = float(np.linalg.norm(out_e))
            if o_n < 1e-4:
                continue
            out_e = out_e / o_n
            bend_s = max(0.0, min(1.0, (b_e - 0.28) / 1.35))
            bend_s = bend_s * bend_s * (3.0 - 2.0 * bend_s)
            m_sd = hyb.elb_side == sd_e
            if not np.any(m_sd):
                continue
            v_sd = hyb.elb_idx[m_sd]
            sr_sd = hyb.elb_s_rel[m_sd]
            s_sc_e = np.clip(sr_sd / 0.45, -1.0, 1.0)
            bell_e = 0.5 * (1.0 + np.cos(np.pi * s_sc_e))
            rel_e = s_verts[v_sd] - p_el_e
            # Project perpendicular to local arm axis
            loc_ax = np.where((sr_sd < 0.0)[:, None], u_e[None, :], l_e[None, :])
            r_perp = rel_e - np.sum(rel_e * loc_ax, axis=1, keepdims=True) * loc_ax
            o_perp = out_e[None, :] - np.sum(out_e[None, :] * loc_ax, axis=1, keepdims=True) * loc_ax
            rp_l = np.maximum(1e-5, np.linalg.norm(r_perp, axis=1))
            op_l = np.maximum(1e-5, np.linalg.norm(o_perp, axis=1))
            s_in_e = -np.sum(r_perp * o_perp, axis=1) / (rp_l * op_l)
            in_w = np.clip((s_in_e - 0.12) / 0.88, 0.0, 1.0)
            in_w = in_w * in_w * (3.0 - 2.0 * in_w)
            occ_amp = 0.20 if is_cloth_elbow else 0.15
            occ_pow = 2.0 if is_cloth_elbow else 2.2
            occ_e = occ_amp * bend_s * (bell_e ** occ_pow) * in_w
            sim_occ[v_sd] = np.maximum(sim_occ[v_sd], occ_e.astype(np.float32))
        # Soft inter-arm contact shadow when arms cross in front of chest (separates overlapping sleeves cleanly)
        p_shL, p_elL, p_wrL = posed_arm_pts[0], posed_arm_pts[1], posed_arm_pts[6]
        p_shR, p_elR, p_wrR = posed_arm_pts[2], posed_arm_pts[3], posed_arm_pts[7]
        faL_v = p_wrL - p_elL
        faR_v = p_wrR - p_elR
        faL_l = max(1e-4, float(np.linalg.norm(faL_v)))
        faR_l = max(1e-4, float(np.linalg.norm(faR_v)))
        if float(np.dot(faL_v / faL_l, faR_v / faR_l)) < -0.55 and float(p_wrL[2] - p_wrR[2]) > float(m_data.rest_pose.arm_r) * 0.40:
            r_arm_ao = float(m_data.rest_pose.arm_r)
            r_near = r_arm_ao * 0.72
            r_far = r_arm_ao * 2.15
            b0_sim = m_data.bone_ids[:, 0]
            under_mask = (b0_sim == BONE_INDEX["lower_arm_R"]) | (b0_sim == BONE_INDEX["forearm_twist_R"]) | (b0_sim == BONE_INDEX["upper_arm_R"])
            if np.any(under_mask):
                u_idx = np.nonzero(under_mask)[0]
                u_pts = s_verts[u_idx]
                # Project under-arm vertices onto over-arm forearm + hand segment
                p_tipL = p_wrL + (faL_v / faL_l) * (r_arm_ao * 1.45)
                seg_v = p_tipL - p_elL
                seg_l2 = max(1e-6, float(np.dot(seg_v, seg_v)))
                t_c = np.clip(np.sum((u_pts - p_elL[None, :]) * seg_v[None, :], axis=1) / seg_l2, 0.0, 1.0)
                c_pts = p_elL[None, :] + t_c[:, None] * seg_v[None, :]
                d_vec = c_pts - u_pts
                d_arm = np.linalg.norm(d_vec, axis=1)
                prox = np.clip((r_far - d_arm) / max(1e-4, r_far - r_near), 0.0, 1.0)
                prox = prox * prox * (3.0 - 2.0 * prox)
                # Only darken faces oriented toward the occluding over-arm
                u_nrm = s_norms[u_idx]
                nd_arm = np.clip(np.sum(u_nrm * d_vec, axis=1) / np.maximum(1e-4, d_arm), 0.0, 1.0)
                occ_cross = (0.34 if is_cloth_elbow else 0.26) * prox * (0.40 + 0.60 * nd_arm)
                sim_occ[u_idx] = np.maximum(sim_occ[u_idx], occ_cross.astype(np.float32))
            # Soft chest contact shadow cast behind both crossed forearms so crossed arms pop cleanly off the torso
            chest_mask = (b0_sim == BONE_INDEX["spine_chest"]) | (b0_sim == BONE_INDEX["spine_lower"])
            if np.any(chest_mask):
                c_idx = np.nonzero(chest_mask)[0]
                c_pts_t = s_verts[c_idx]
                c_nrm_t = s_norms[c_idx]
                r_ch_near = r_arm_ao * 0.85
                r_ch_far = r_arm_ao * 2.45
                for seg_a, seg_b in ((p_elL, p_wrL), (p_elR, p_wrR)):
                    sv_ab = seg_b - seg_a
                    sl2 = max(1e-6, float(np.dot(sv_ab, sv_ab)))
                    tc_t = np.clip(np.sum((c_pts_t - seg_a[None, :]) * sv_ab[None, :], axis=1) / sl2, 0.0, 1.0)
                    cp_t = seg_a[None, :] + tc_t[:, None] * sv_ab[None, :]
                    dv_t = cp_t - c_pts_t
                    da_t = np.linalg.norm(dv_t, axis=1)
                    pr_t = np.clip((r_ch_far - da_t) / max(1e-4, r_ch_far - r_ch_near), 0.0, 1.0)
                    pr_t = pr_t * pr_t * (3.0 - 2.0 * pr_t)
                    nd_t = np.clip(np.sum(c_nrm_t * dv_t, axis=1) / np.maximum(1e-4, da_t), 0.0, 1.0)
                    sim_occ[c_idx] = np.maximum(sim_occ[c_idx], (0.20 * pr_t * (0.25 + 0.75 * nd_t)).astype(np.float32))

        # Lineless studio arm-to-torso contact occlusion: softly separates hanging/adjacent arms from torso flanks without ink outlines
        b0_all = m_data.bone_ids[:, 0]
        torso_flank_mask = (b0_all == BONE_INDEX["spine_chest"]) | (b0_all == BONE_INDEX["spine_lower"])
        r_arm_c = float(m_data.rest_pose.arm_r)
        if np.any(torso_flank_mask):
            tf_idx = np.nonzero(torso_flank_mask)[0]
            tf_pts = s_verts[tf_idx]
            tf_nrm = s_norms[tf_idx]
            r_tf_near = r_arm_c * 0.88
            r_tf_far = r_arm_c * 1.95
            for p_sh_s, p_el_s, p_wr_s in ((p_shL, p_elL, p_wrL), (p_shR, p_elR, p_wrR)):
                # Measure proximity to lower half of upper arm + upper forearm (avoids darkening shoulder/armpit top)
                p_u_start = p_sh_s + (p_el_s - p_sh_s) * 0.35
                for seg_a, seg_b in ((p_u_start, p_el_s), (p_el_s, p_wr_s)):
                    sv_s = seg_b - seg_a
                    sl2_s = max(1e-6, float(np.dot(sv_s, sv_s)))
                    t_s = np.clip(np.sum((tf_pts - seg_a[None, :]) * sv_s[None, :], axis=1) / sl2_s, 0.0, 1.0)
                    cp_s = seg_a[None, :] + t_s[:, None] * sv_s[None, :]
                    dv_s = cp_s - tf_pts
                    d_s = np.linalg.norm(dv_s, axis=1)
                    pr_s = np.clip((r_tf_far - d_s) / max(1e-4, r_tf_far - r_tf_near), 0.0, 1.0)
                    pr_s = pr_s * pr_s * (3.0 - 2.0 * pr_s)
                    nd_s = np.clip(np.sum(tf_nrm * dv_s, axis=1) / np.maximum(1e-4, d_s), 0.0, 1.0)
                    sim_occ[tf_idx] = np.maximum(sim_occ[tf_idx], (0.19 * pr_s * nd_s).astype(np.float32))

        ren_occ_e = sim_occ[m_data.render_sim_idx]
        if float(np.max(ren_occ_e)) > 1e-4:
            # Apply cloth contact AO to cloth submesh AND warm skin contact AO to skin submesh cleanly
            if dyn_cloth_cols is None:
                dyn_cloth_cols = m_data.render_colors.copy()
            dyn_cloth_cols[:, 0] *= (1.0 - ren_occ_e * 0.96)
            dyn_cloth_cols[:, 1] *= (1.0 - ren_occ_e * 0.98)
            dyn_cloth_cols[:, 2] *= (1.0 - ren_occ_e * 1.00)
            if not is_cloth_elbow:
                if dyn_skin_cols is None:
                    dyn_skin_cols = m_data.render_colors.copy()
                # Warm anatomical peach-shadow tint inside bare antecubital elbow crease & crossed bare forearms
                dyn_skin_cols[:, 0] *= (1.0 - ren_occ_e * 0.82)
                dyn_skin_cols[:, 1] *= (1.0 - ren_occ_e * 1.00)
                dyn_skin_cols[:, 2] *= (1.0 - ren_occ_e * 1.12)

    ren_v = s_verts[m_data.render_sim_idx]
    ren_n = s_norms[m_data.render_sim_idx]
    leg_v, leg_n = deform_connected_legs(legs_data, rig, dq_r=dq_r, dq_d=dq_d, posed_quats=posed_quats)

    # Exact 2x supersampled orthographic FBO registered cleanly to Skia screen coordinates
    torso_part = rig.body_parts.get("torso")
    anchor_pos = torso_part.pos if torso_part is not None else (0.0, 0.0)
    _, _, sc = rig.resolve_screen_transform(surface, camera)
    tx_scr, ty_scr = rig.resolve_point(*anchor_pos, surface, camera)
    px_per_unit = max(0.05, float(sc))
    ss_ppu = px_per_unit * 2.0

    # Fixed rest-pose reach envelope stabilizes FBO size & center across arm gestures (zero shimmer)
    rest_env = getattr(hyb, "_rest_fbo_bounds", None)
    if rest_env is None:
        m_rest = m_data.sim_verts[m_data.render_sim_idx]
        l_rest = legs_data.mesh.sim_verts
        r_min = np.minimum(np.min(m_rest, axis=0), np.min(l_rest, axis=0))
        r_max = np.maximum(np.max(m_rest, axis=0), np.max(l_rest, axis=0))
        sh_x = max(
            abs(float(rp.bone_heads[BONE_INDEX["upper_arm_L"]][0])),
            abs(float(rp.bone_heads[BONE_INDEX["upper_arm_R"]][0])),
        )
        sh_y = float(rp.bone_heads[BONE_INDEX["upper_arm_L"]][1])
        arm_reach = float(rp.uarm_len + rp.larm_len + max(float(rp.arm_r) * 3.0, 0.14 * rp.torso_h))
        head_top_y = float(np.max(head_3d.skin_mesh.sim_verts[:, 1])) if has_head_3d else float(r_max[1])
        rest_env = (
            min(float(r_min[0]), -(sh_x + arm_reach)),
            max(float(r_max[0]), +(sh_x + arm_reach)),
            float(r_min[1]) - float(rp.arm_r) * 2.0,
            max(float(r_max[1]), head_top_y + float(rp.arm_r) * 1.5, sh_y + arm_reach),
        )
        try:
            setattr(hyb, "_rest_fbo_bounds", rest_env)
        except AttributeError:
            pass

    env_x0, env_x1, env_y0, env_y1 = rest_env
    if abs(float(getattr(rig, "rotation", 0.0))) > 1e-3:
        b_min = np.minimum(np.min(ren_v, axis=0), np.min(leg_v, axis=0))
        b_max = np.maximum(np.max(ren_v, axis=0), np.max(leg_v, axis=0))
        env_x0 = min(env_x0, float(b_min[0]))
        env_x1 = max(env_x1, float(b_max[0]))
        env_y0 = min(env_y0, float(b_min[1]))
        env_y1 = max(env_y1, float(b_max[1]))

    cx_u = 0.5 * (env_x0 + env_x1)
    cy_u = 0.5 * (env_y0 + env_y1)
    span_x = env_x1 - env_x0
    span_y = env_y1 - env_y0
    pad_u = max(18.0, float(rp.arm_r) * 2.5)
    raw_w = int(math.ceil((span_x + pad_u * 2.0) * ss_ppu))
    raw_h = int(math.ceil((span_y + pad_u * 2.0) * ss_ppu))
    fbo_w = max(128, min(2048, ((raw_w + 63) // 64) * 64))
    fbo_h = max(128, min(2048, ((raw_h + 63) // 64) * 64))

    renderer = get_shared_gl3d_renderer(fbo_w, fbo_h, require=False)
    if renderer is None or not renderer.is_active:
        return False

    scale_x = fbo_w / (span_x + pad_u * 2.0)
    scale_y = fbo_h / (span_y + pad_u * 2.0)
    eff_px_per_unit = min(ss_ppu, scale_x, scale_y)

    ortho_h = fbo_h / max(1e-5, eff_px_per_unit)
    z_cam = max(220.0, ortho_h * 2.5)
    gl_cam = GL3DCamera(
        pos=(cx_u, cy_u, z_cam),
        look_at=(cx_u, cy_u, 0.0),
        up=(0.0, 1.0, 0.0),
        fov=24.0,
        near=10.0,
        far=z_cam * 4.0,
        ortho_height=ortho_h,
    )

    if has_head_3d:
        # Centered overhead studio beauty-dish key + opposing eye-level fill so BOTH sides of the nose,
        # 3/4 views, and left/right profiles sculpt symmetrically with natural soft studio directionality
        lights = [
            GL3DLight(
                kind="directional",
                direction=(math.cos(l_rad) * 0.28, max(0.36, -math.sin(l_rad) * 0.64), 0.90),
                color=(1.0, 0.985, 0.965),
                intensity=0.68,
            ),
            GL3DLight(
                kind="directional",
                direction=(-0.34, 0.14, 0.92),
                color=(0.95, 0.97, 1.0),
                intensity=0.38,
            ),
        ]
    else:
        lights = [
            # Primary studio key
            GL3DLight(kind="directional", direction=(math.cos(l_rad) * 0.72, -math.sin(l_rad) * 0.68, 0.78), color=(1.0, 0.98, 0.96), intensity=0.68),
            # Soft lower-front bounce fill so downward armpit crevices never crush to black
            GL3DLight(kind="directional", direction=(-0.45, -0.35, 0.84), color=(0.94, 0.96, 1.0), intensity=0.38),
        ]
    ox = fbo_w * 0.5 - cx_u * eff_px_per_unit
    oy = fbo_h * 0.5 + cy_u * eff_px_per_unit
    ratio = px_per_unit / max(1e-5, eff_px_per_unit)

    # Hand anchors & crossing foreground logic
    hand_L = _compute_hand_info(rig, hyb, s_verts, True, tx_scr, ty_scr, px_per_unit)
    hand_R = _compute_hand_info(rig, hyb, s_verts, False, tx_scr, ty_scr, px_per_unit)

    is_back = rig._is_back_view()
    left_front = False if is_back else rig._is_arm_front(is_left=True)
    right_front = False if is_back else rig._is_arm_front(is_left=False)

    head_part = rig.body_parts.get("head")
    if head_part is not None:
        hx_s, hy_s = rig.resolve_point(*head_part.pos, surface, camera)
    else:
        hx_s, hy_s = tx_scr, ty_scr - m_data.rest_pose.torso_h * px_per_unit
    head_bounds = (
        float(hx_s),
        float(hy_s),
        float(getattr(rig, "_head_w", 68.0) * px_per_unit),
        float(getattr(rig, "_head_h", 76.0) * px_per_unit),
    )
    cross_L = False if is_back else _is_arm_crossing_head(rig, True, left_front, hand_L, head_bounds)
    cross_R = False if is_back else _is_arm_crossing_head(rig, False, right_front, hand_R, head_bounds)

    # Apply warm hovering cuff & collar cast shadows thrown by the 3D garment shell onto bare skin below
    if garment is not None and is_bare_hyb:
        sc_b_sh = BONE_INDEX["spine_chest"]
        c_up_sh = _quat_rotate_vec(posed_quats[sc_b_sh], np.array([0.0, 1.0, 0.0], dtype=np.float32))
        t_pos_sh = skin_dqs_numba(
            np.zeros((1, 3), dtype=np.float32),
            np.array([[sc_b_sh, 0, 0, 0]], dtype=np.int32),
            np.array([[1.0, 0.0, 0.0, 0.0]], dtype=np.float32),
            dq_r, dq_d,
        )[0]
        skin_cols_in = dyn_skin_cols if dyn_skin_cols is not None else m_data.render_colors
        g_slv_mode = str(getattr(garment, "sleeve_mode", "") or ("long" if getattr(garment, "is_long_sleeve", False) else "short"))
        is_fore_open_cuff = garment.has_sleeves and g_slv_mode in ("three_quarter", "rolled")
        is_uarm_open_cuff = garment.has_sleeves and (not getattr(garment, "is_long_sleeve", False))
        seg_a_l = posed_arm_pts[1] if is_fore_open_cuff else posed_arm_pts[0]
        seg_b_l = posed_arm_pts[6] if is_fore_open_cuff else posed_arm_pts[1]
        seg_a_r = posed_arm_pts[3] if is_fore_open_cuff else posed_arm_pts[2]
        seg_b_r = posed_arm_pts[7] if is_fore_open_cuff else posed_arm_pts[3]
        cuff_f_sh = float(getattr(garment, "forearm_cuff_frac", 0.50)) if is_fore_open_cuff else float(garment.sleeve_cuff_frac)
        dyn_skin_cols = compute_cloth_cast_shadow_on_skin_numba(
            s_verts,
            s_norms,
            hyb.body_region_id,
            m_data.render_sim_idx,
            skin_cols_in,
            seg_a_l,
            seg_b_l,
            seg_a_r,
            seg_b_r,
            float(hyb.neck_base_y),
            t_pos_sh,
            c_up_sh,
            float(rp.arm_r),
            cuff_f_sh,
            1 if (is_uarm_open_cuff or is_fore_open_cuff) else 0,
        )

    with shared_gl_context():
        _update_gl_mesh_geom(mesh_base_cloth, base_cloth_v_idx, ren_v, ren_n, dyn_cloth_cols if dyn_cloth_cols is not None else m_data.render_colors)
        _update_gl_mesh_geom(mesh_base_skin, base_skin_v_idx, ren_v, ren_n, dyn_skin_cols)
        if mesh_garment_cloth is not None and g_ren_v is not None and g_ren_n is not None:
            mesh_garment_cloth.update_geometry(verts=g_ren_v, normals=g_ren_n, colors=dyn_garment_cols)
        if cross_L:
            _update_gl_mesh_geom(mesh_larm_cloth, larm_cloth_v_idx, ren_v, ren_n)
            _update_gl_mesh_geom(mesh_larm_skin, larm_skin_v_idx, ren_v, ren_n, dyn_skin_cols)
            if mesh_garment_larm_low is not None and g_ren_v is not None and g_ren_n is not None:
                _update_gl_mesh_geom(mesh_garment_larm_low, garment_larm_v_idx, g_ren_v, g_ren_n, dyn_garment_cols)
        if cross_R:
            _update_gl_mesh_geom(mesh_rarm_cloth, rarm_cloth_v_idx, ren_v, ren_n)
            _update_gl_mesh_geom(mesh_rarm_skin, rarm_skin_v_idx, ren_v, ren_n, dyn_skin_cols)
            if mesh_garment_rarm_low is not None and g_ren_v is not None and g_ren_n is not None:
                _update_gl_mesh_geom(mesh_garment_rarm_low, garment_rarm_v_idx, g_ren_v, g_ren_n, dyn_garment_cols)
        dyn_leg_cols = None
        if garment is not None and is_bare_hyb:
            _pel_b_sh = BONE_INDEX["pelvis"]
            _p_up_sh = _quat_rotate_vec(posed_quats[_pel_b_sh], np.array([0.0, 1.0, 0.0], dtype=np.float32))
            _p_org_sh = skin_dqs_numba(
                np.zeros((1, 3), dtype=np.float32),
                np.array([[_pel_b_sh, 0, 0, 0]], dtype=np.int32),
                np.array([[1.0, 0.0, 0.0, 0.0]], dtype=np.float32),
                dq_r, dq_d,
            )[0]
            dyn_leg_cols = compute_hem_cast_shadow_on_legs_numba(
                leg_v,
                legs_data.mesh.render_colors,
                _p_org_sh,
                _p_up_sh,
                float(rp.torso_h),
                float(rp.arm_r),
                float(rp.torso_w),
            )
        mesh_legs.update_geometry(verts=leg_v, normals=leg_n, colors=dyn_leg_cols)
        if has_head_3d:
            is_w_head = bool(getattr(head_3d, "is_welded", False)) and (head_skin_v_idx is not None) and (len(head_skin_v_idx) > 0)
            if is_w_head:
                _update_gl_mesh_geom(mesh_head_skin, head_skin_v_idx, ren_v, ren_n, None)
                _, _, he_v, he_n, hl_v, hl_n, hb_v, hb_n, hm_v, hm_n = deform_head_3d(
                    head_3d, rig, dq_r, dq_d, posed_quats, skip_skin=True,
                    deformed_head_verts=ren_v[head_skin_v_idx],
                    deformed_head_norms=ren_n[head_skin_v_idx],
                )
                if mesh_head_ears is not None:
                    ear_v, ear_n = deform_head_3d_ears(head_3d, dq_r, dq_d, posed_quats)
                    mesh_head_ears.update_geometry(verts=ear_v, normals=ear_n)
            else:
                rim_idx = state.get("body_neck_rim_v_idx")
                rim_v = ren_v[rim_idx] if (rim_idx is not None and len(rim_idx) > 0) else None
                rim_n = ren_n[rim_idx] if (rim_idx is not None and len(rim_idx) > 0) else None
                hs_v, hs_n, he_v, he_n, hl_v, hl_n, hb_v, hb_n, hm_v, hm_n = deform_head_3d(
                    head_3d, rig, dq_r, dq_d, posed_quats,
                    body_rim_verts=rim_v,
                    body_rim_norms=rim_n,
                )
                mesh_head_skin.update_geometry(verts=hs_v, normals=hs_n)
            lash_v, lash_n, wet_v, wet_n, he_c = deform_head_3d_eye_accessories(
                head_3d, dq_r, dq_d, posed_quats,
            )
            if mesh_head_eyes is not None:
                mesh_head_eyes.update_geometry(verts=he_v, normals=he_n, colors=he_c)
            if mesh_head_eyelids is not None:
                mesh_head_eyelids.update_geometry(verts=hl_v, normals=hl_n)
            if mesh_head_eyelashes is not None and lash_v is not None and lash_n is not None:
                mesh_head_eyelashes.update_geometry(verts=lash_v, normals=lash_n)
            if mesh_head_eye_wet is not None and wet_v is not None and wet_n is not None:
                mesh_head_eye_wet.update_geometry(verts=wet_v, normals=wet_n)
            if mesh_head_brows is not None:
                mesh_head_brows.update_geometry(verts=hb_v, normals=hb_n)
            if mesh_head_mouth is not None:
                from .facial import compute_mouth_interior_colors, resolve_facial_state_3d

                _m_cols_r = compute_mouth_interior_colors(
                    head_3d.mouth_colors, resolve_facial_state_3d(rig), part_ranges=head_3d.mouth_part_ranges,
                    mouth_verts=getattr(head_3d, "_dyn_mouth_rest_verts", head_3d.mouth_verts),
                    sp=head_3d.specs,
                )
                mesh_head_mouth.update_geometry(verts=hm_v, normals=hm_n, colors=_m_cols_r)
            if hair_3d is not None and (mesh_head_hair_cap is not None or mesh_head_hair_cards is not None):
                hcap_v, hcap_n, hcrd_v, hcrd_n = deform_hair_3d(hair_3d, dq_r, dq_d, posed_quats)
                if mesh_head_hair_cap is not None:
                    mesh_head_hair_cap.update_geometry(verts=hcap_v, normals=hcap_n)
                if mesh_head_hair_cards is not None:
                    mesh_head_hair_cards.update_geometry(verts=hcrd_v, normals=hcrd_n)

    canvas = getattr(surface, "canvas", None)
    use_cache = getattr(rig, "enable_stamp_cache", True) and (canvas is not None)
    cfg_key = rig._config_cache_key() if use_cache else None
    eff_head_rot = float(head_part.rotation) if head_part is not None else (
        rig.rotation + float(rig.joint_angles.get("head", 0.0)) + float(getattr(rig, "_talk_pitch_offset", 0.0))
    )

    # ── Ordered Hybrid Skia + Ortho GL Layer Composition ──
    if not has_head_3d:
        rig._draw_hair_back_pass(surface, camera, use_cache, cfg_key, eff_head_rot, is_back)

    uv_box_proj = UV_HYB_TORSO_B if is_back else UV_HYB_TORSO_F
    mesh_proj_3d = (ren_v, m_data.render_uvs, m_data.render_tris[hyb.tri_mask_base], uv_box_proj, _ATLAS_SIZE, tx_scr, ty_scr, px_per_unit)
    t_part3d = rig.body_parts.get("torso")
    t_rot3d = float(t_part3d.rotation) if t_part3d is not None else float(getattr(rig, "rotation", 0.0))
    b_yaw3d = rig._effective_body_yaw() if hasattr(rig, "_effective_body_yaw") else 0.0

    for hp_key in ("neck", "head"):
        if hp_key in rig.body_parts:
            rig.body_parts[hp_key].is_back_view = is_back
    bridge_neck = (not is_bare_hyb) and should_bridge_collar_neck(rig.config, is_back, surface, is_3d=True)
    # In bare-body mode the 3D mesh includes the seamless sculpted neck + trapezius; skip flat 2D PuppetNeck!
    if "neck" in rig.body_parts and (not bridge_neck) and (not is_bare_hyb):
        rig.body_parts["neck"].draw(surface, camera)

    # GL Pass 1: Connected Body + Garments + Legs + Sculpted 3D Head Assembly in ONE shared hardware depth buffer!
    # When `has_head_3d` is True, raised hands (`Thinking`, `Waving`) naturally Z-buffer in front of the 3D chin & face.
    pass1_meshes: List[GL3DMesh] = [
        m for m in (
            mesh_base_cloth, mesh_base_skin, mesh_garment_cloth, mesh_legs,
            mesh_head_skin, mesh_head_ears, mesh_head_eyes, mesh_head_eyelids, mesh_head_eyelashes, mesh_head_eye_wet, mesh_head_brows, mesh_head_mouth,
            mesh_head_hair_cap, mesh_head_hair_cards,
        ) if m is not None
    ]
    if not _composite_gl_pass(
        renderer, pass1_meshes, gl_cam, lights, surface, tx_scr, ty_scr, ox, oy, ratio, rig.opacity,
        shadows=False,
    ):
        return False

    pass2_meshes: List[GL3DMesh] = []
    if cross_L and not has_head_3d:
        if mesh_larm_cloth is not None:
            pass2_meshes.append(mesh_larm_cloth)
        if mesh_larm_skin is not None:
            pass2_meshes.append(mesh_larm_skin)
        if mesh_garment_larm_low is not None:
            pass2_meshes.append(mesh_garment_larm_low)
    if cross_R and not has_head_3d:
        if mesh_rarm_cloth is not None:
            pass2_meshes.append(mesh_rarm_cloth)
        if mesh_rarm_skin is not None:
            pass2_meshes.append(mesh_rarm_skin)
        if mesh_garment_rarm_low is not None:
            pass2_meshes.append(mesh_garment_rarm_low)

    bridge_dress = (not is_bare_hyb) and should_bridge_dress_neck(rig.config, is_back, surface)
    bridge_vneck = (not is_bare_hyb) and should_bridge_open_vneck(rig.config, is_back, surface)
    has_bowtie_3d = ((not is_bare_hyb) or (garment is not None)) and (not is_back) and bool(getattr(rig.config, "bowtie", False))
    bowtie_proj_3d = (
        (g_ren_v, garment.mesh.render_uvs, garment.mesh.render_tris[garment.tri_mask_torso], uv_box_proj, _ATLAS_SIZE, tx_scr, ty_scr, px_per_unit)
        if (garment is not None and g_ren_v is not None)
        else mesh_proj_3d
    )
    if ((bridge_neck or bridge_dress or bridge_vneck) and "neck" in rig.body_parts) or has_bowtie_3d:
        masked_bridge = bool(pass2_meshes and canvas is not None)
        if masked_bridge:
            tw_p = float(hyb.torso_w_2d * px_per_unit)
            th_p = float(hyb.torso_h_2d * px_per_unit)
            hh_c = head_bounds[3]
            layer_rect = skia.Rect(
                float(tx_scr - tw_p * 0.75),
                float(min(hy_s - hh_c * 0.65, ty_scr - th_p * 1.25)),
                float(tx_scr + tw_p * 0.75),
                float(ty_scr + th_p * 0.15),
            )
            canvas.saveLayer(layer_rect, None)
        try:
            if bridge_neck and "neck" in rig.body_parts:
                draw_collar_neck_bridge(
                    surface, camera, rig.body_parts["neck"], rig.config,
                    (tx_scr, ty_scr), float(hyb.torso_w_2d), float(hyb.torso_h_2d), px_per_unit,
                    torso_rot=t_rot3d, body_yaw=b_yaw3d, is_3d=True, opacity=rig.opacity,
                    mesh_proj_3d=mesh_proj_3d, is_back=is_back,
                )
            elif bridge_dress and "neck" in rig.body_parts:
                draw_dress_neck_bridge(
                    surface, camera, rig.body_parts["neck"], rig.config,
                    (tx_scr, ty_scr), float(hyb.torso_w_2d), float(hyb.torso_h_2d), px_per_unit,
                    torso_rot=t_rot3d, body_yaw=b_yaw3d, is_3d=True,
                    mesh_proj_3d=mesh_proj_3d,
                )
            elif bridge_vneck and "neck" in rig.body_parts:
                draw_open_vneck_bridge(
                    surface, camera, rig.body_parts["neck"], rig.config,
                    float(hyb.torso_w_2d), float(hyb.torso_h_2d), mesh_proj_3d, opacity=rig.opacity,
                )
            if has_bowtie_3d:
                draw_bowtie_overlay_3d(
                    surface, rig.config, float(hyb.torso_w_2d), float(hyb.torso_h_2d),
                    bowtie_proj_3d, opacity=rig.opacity,
                )
            if masked_bridge:
                # Punch out crossing foreground arms so the neck collar rim never draws in front of a raised arm
                _composite_gl_pass(
                    renderer, pass2_meshes, gl_cam, lights, surface, tx_scr, ty_scr, ox, oy, ratio, 255,
                    blend_mode=skia.BlendMode.kDstOut,
                )
        finally:
            if masked_bridge:
                canvas.restore()

    # Pure 2.5D Skia Head, Facial Features, Hair & Accessories (skipped when sculpted 3D head is active!)
    if not has_head_3d:
        if head_part is not None:
            head_part.draw(surface, camera)
        if not is_back:
            for feat in rig.facial_features.values():
                feat.draw(surface, camera)
            if hasattr(rig, "_draw_custom_face_layers"):
                rig._draw_custom_face_layers(surface, camera, is_back)
        if head_part is not None:
            rig._draw_hair_acc_pass(surface, camera, use_cache, cfg_key, eff_head_rot, is_back)

    # GL Pass 2 (warm jaw-clipped contact shadow + crossing forearms/hands in front of jaw)
    if pass2_meshes:
        if hand_caps is not None and not is_back:
            _draw_hand_head_contact_shadow(
                canvas, rig, head_part, head_bounds, eff_head_rot,
                cross_L, cross_R,
                hand_caps[0], hand_caps[1], hand_caps[2],
                hand_caps[3], hand_caps[4], hand_caps[5],
                tx_scr, ty_scr, px_per_unit, l_rad,
            )
        clipped_head = canvas is not None
        if clipped_head:
            canvas.save()
            hx_c, hy_c, hw_c, hh_c = head_bounds
            canvas.translate(float(hx_c), float(hy_c))
            if abs(eff_head_rot) > 0.01:
                canvas.rotate(float(eff_head_rot))
            top_clip = -max(hh_c * 2.2, hy_c + hh_c * 1.5)
            bot_clip = hh_c * (0.74 if getattr(getattr(rig, "config", None), "hair_style", None) == HairStyle.LONG else 0.62)
            canvas.clipRect(skia.Rect(-hw_c * 1.15, float(top_clip), hw_c * 1.15, float(bot_clip)))
            if abs(eff_head_rot) > 0.01:
                canvas.rotate(float(-eff_head_rot))
            canvas.translate(float(-hx_c), float(-hy_c))
        try:
            ok2 = _composite_gl_pass(renderer, pass2_meshes, gl_cam, lights, surface, tx_scr, ty_scr, ox, oy, ratio, rig.opacity)
        finally:
            if clipped_head:
                canvas.restore()
        if not ok2:
            return False

    return True


class _TorsoPartShim:
    """Lightweight torso-part stand-in so `_draw_layered_garment_atlas` bakes suit lapels, shirts & ties."""

    def __init__(self, color: Tuple[int, int, int]) -> None:
        self.color = color
        self.visible: bool = True
        self.rotation: float = 0.0
        self.body_yaw: float = 0.0
        self.sh_lift_l: float = 0.0
        self.sh_lift_r: float = 0.0
        self.spine_bend: float = 0.0
        self.pelvis_tilt: float = 0.0


class _AtlasRigShim:
    """Minimal zero-PuppetCharacter shim for baking 3D body & garment UV atlases."""

    def __init__(self, cfg: Any, torso_w: float, torso_h: float) -> None:
        self.config = cfg
        shirt_col = (
            cfg.effective_outer_color()
            if (cfg is not None and hasattr(cfg, "effective_outer_color"))
            else tuple(int(c) for c in getattr(cfg, "shirt_color", (65, 105, 225))[:3])
        )
        self.body_parts: Dict[str, Any] = {"torso": _TorsoPartShim(shirt_col)}
        self._body_yaw: float = 0.0
        self.opacity: int = 255
        self._torso_w: float = float(torso_w)
        self._torso_h: float = float(torso_h)

    def _draw_shirt_details(
        self,
        surface: Surface,
        tx: float,
        ty: float,
        sc: float,
        body_yaw: float = 0.0,
        sh_lift_l: float = 0.0,
        sh_lift_r: float = 0.0,
        spine_bend: float = 0.0,
        pelvis_tilt: float = 0.0,
        is_3d_atlas: bool = False,
        is_back: bool = False,
    ) -> None:
        from ..two_d.clothing import _draw_shirt_and_neckwear

        _draw_shirt_and_neckwear(
            surface, tx, ty, self._torso_w, self._torso_h, sc, self.config,
            self.opacity, body_yaw=body_yaw, sh_lift_l=sh_lift_l, sh_lift_r=sh_lift_r,
            spine_bend=spine_bend, pelvis_tilt=pelvis_tilt,
            is_3d_atlas=is_3d_atlas, is_back=is_back,
        )


def bake_character_3d_atlases(
    body: BareBodyData,
    garment: Optional[GarmentShellData],
    cfg: Any,
) -> Tuple[Surface, Optional[Surface]]:
    """Bakes the 2048x2048 body-skin and optional layered-garment UV atlases for standalone `Character3D`."""
    shim = _AtlasRigShim(cfg, float(body.torso_w_2d), float(body.torso_h_2d))
    body_atlas = Surface(_ATLAS_SIZE, _ATLAS_SIZE)
    _draw_hybrid_atlas(body_atlas, shim, body, cfg)
    garment_atlas: Optional[Surface] = None
    if garment is not None:
        garment_atlas = Surface(_ATLAS_SIZE, _ATLAS_SIZE)
        _draw_layered_garment_atlas(garment_atlas, shim, body, garment, cfg)
    return body_atlas, garment_atlas


__all__ = ["bake_character_3d_atlases", "draw_character_3d"]
