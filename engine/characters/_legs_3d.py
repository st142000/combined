"""
Watertight 3D Deformable Legs, Stepped Ankle Cuffs, and Sculpted 3D Footwear.

Builds closed, Catmull-Clark subdivided all-quad trousers + shoes (dress shoes
for suits/dress shirts, court sneakers for casual/hoodie/athletic rigs), bakes
a crisp 1024x1024 lower-body albedo atlas, and applies DQS + leg volume guards.
"""

from dataclasses import dataclass
import math
from typing import Any, Dict, List, Optional, Sequence, Tuple
import numpy as np
import skia

from engine.core.surface import Surface, _parse_color
from ._manifold_3d import (
    BONE_INDEX,
    SkeletonRestPose,
    WatertightHumanoidData,
    _QuadCageBuilder,
    _compile_quad_manifold_data,
    _compute_torso_profile_envelope,
    _compute_rest_skeleton,
)
from ._opts import clamp_u8, rgb_luminance, shade_rgb
from ._prim_torso import _get_shoulder_specs
from .types import BodyType, ShirtStyle

_LEGS_ATLAS_SIZE = 1024

UV_LEGS_PANTS_F = (0.04, 0.04, 0.46, 0.46)
UV_LEGS_PANTS_B = (0.54, 0.04, 0.96, 0.46)
UV_LEGS_SHOE = (0.04, 0.54, 0.46, 0.96)
UV_LEGS_SOLE = (0.54, 0.54, 0.96, 0.96)

# Seamless annular UV constants shared between 3D mesh builders & 2D texture baker
_SHOE_UV_R0 = 0.10
_SHOE_UV_RS = 0.31
_SHOE_UV_VC = 0.28


def _shoe_uv_norm(lat_ux: float, uz: float, s_prof: float) -> Tuple[float, float]:
    """Maps continuous shoe angle `(lat_ux, uz)` & profile `s_prof` onto seamless oval UV `[0..1]^2`."""
    r_base = _SHOE_UV_R0 + _SHOE_UV_RS * max(-0.15, min(1.05, s_prof))
    t_fwd = 0.5 * (1.0 + uz)
    u_n = 0.50 + lat_ux * (r_base * 0.96)
    v_n = _SHOE_UV_VC + uz * (r_base * (0.56 + 1.08 * t_fwd))
    return u_n, v_n


@dataclass
class ConnectedLegsData:
    """Watertight DQS legs + sculpted 3D shoes aligned 1:1 to character hip & ankle rig."""
    mesh: WatertightHumanoidData
    hip_x: float
    hip_y: float
    hem_raise: float
    is_dress_shoe: bool
    thigh_vol_idx: np.ndarray
    thigh_vol_side: np.ndarray
    thigh_vol_r: np.ndarray
    shin_vol_idx: np.ndarray
    shin_vol_side: np.ndarray
    shin_vol_r: np.ndarray


def _cap_16gon_quads(
    builder: _QuadCageBuilder,
    ring: Sequence[int],
    zone: str,
    uvs_fn: Any,
    upward: bool = True,
) -> None:
    """Caps a 16-gon ring cleanly with 7 all-quad strips (`upward=+Y` or `downward=-Y` outward)."""
    strips = (
        (15, 0, 1, 2),
        (15, 2, 3, 14),
        (14, 3, 4, 13),
        (13, 4, 5, 12),
        (12, 5, 6, 11),
        (11, 6, 7, 10),
        (10, 7, 8, 9),
    )
    for a, b, c, d in strips:
        qa = (ring[d], ring[c], ring[b], ring[a]) if upward else (ring[a], ring[b], ring[c], ring[d])
        builder.add_quad(*qa, zone=zone, uvs=[uvs_fn(v) for v in qa])


def _cap_26gon_quads(
    builder: _QuadCageBuilder,
    ring: Sequence[int],
    zone: str,
    uvs_fn: Any,
    upward: bool = True,
) -> None:
    """Caps a 26-gon ring cleanly with 12 all-quad strips (`upward=+Y` or `downward=-Y` outward)."""
    strips = (
        (25, 0, 1, 2),
        (25, 2, 3, 24),
        (24, 3, 4, 23),
        (23, 4, 5, 22),
        (22, 5, 6, 21),
        (21, 6, 7, 20),
        (20, 7, 8, 19),
        (19, 8, 9, 18),
        (18, 9, 10, 17),
        (17, 10, 11, 16),
        (16, 11, 12, 15),
        (15, 12, 13, 14),
    )
    for a, b, c, d in strips:
        qa = (ring[d], ring[c], ring[b], ring[a]) if upward else (ring[a], ring[b], ring[c], ring[d])
        builder.add_quad(*qa, zone=zone, uvs=[uvs_fn(v) for v in qa])


def _pants_uv_for_vert(
    builder: _QuadCageBuilder,
    vid: int,
    center_x: float,
    x_span: float,
    uv_top_y: float,
    uv_y_span: float,
    hem_y: float,
    ap_y: float,
    lr: float,
    is_front: bool,
    in_recess: bool = False,
) -> Tuple[float, float]:
    """Maps trouser world/cage vertex onto front/back solid trouser UV quadrants."""
    vx, vy, _ = builder.verts[vid]
    nx = (vx - center_x) / max(1e-4, x_span) + 0.5
    if in_recess:
        nv = 0.94 + 0.04 * max(0.0, min(1.0, (vy - (ap_y + lr * 0.12)) / max(1e-4, hem_y - (ap_y + lr * 0.12))))
    else:
        nv = 0.05 + 0.82 * max(0.0, min(1.0, (uv_top_y - vy) / max(1e-4, uv_y_span)))
    pf0, pfv0, pf1, pfv1 = UV_LEGS_PANTS_F
    pb0, pbv0, pb1, pbv1 = UV_LEGS_PANTS_B
    u0_b, v0_b, u1_b, v1_b = (pf0, pfv0, pf1, pfv1) if is_front else (pb0, pbv0, pb1, pbv1)
    return (
        max(u0_b + 0.004, min(u1_b - 0.004, u0_b + (u1_b - u0_b) * max(0.0, min(1.0, nx)))),
        max(v0_b + 0.004, min(v1_b - 0.004, v0_b + (v1_b - v0_b) * nv)),
    )


def _build_pelvis_and_leg_portals(
    builder: _QuadCageBuilder,
    rest: SkeletonRestPose,
    hip_x: float,
    hw_hem_env: float,
    tdf_hem_env: float,
    tdb_hem_env: float,
    hem_y_bot: float,
    ap_y: float,
) -> Tuple[List[int], List[int], List[Tuple[float, float]], List[Tuple[float, float]]]:
    """
    Builds a single closed 26-gon trouser pelvis recessed cleanly inside the torso hem
    (`<= 0.88` of hem X/Z envelope) and branches into exact Left & Right 16-gon leg portals.
    """
    th = float(rest.torso_h)
    lr = float(rest.leg_r)
    pel_b = BONE_INDEX["pelvis"]
    t_l = BONE_INDEX["thigh_L"]
    t_r = BONE_INDEX["thigh_R"]
    cc_c = 1.016

    # Solid, weight-bearing anatomical pelvis nested cleanly inside torso hem
    y_hem = -th * 0.50
    x_hip_straight = hw_hem_env * 0.945
    x_mid = max(x_hip_straight * 0.026, min(hip_x * 0.075, x_hip_straight * 0.042))
    zf_hip_straight = min(lr * 1.02 * cc_c, tdf_hem_env * 0.925)
    zb_hip_straight = min(lr * 1.02 * cc_c, tdb_hem_env * 0.925)

    uv_top_y = -th * 0.440
    uv_y_span = max(1e-4, uv_top_y - (hem_y_bot - lr * 0.04))
    pel_x_span = max(1e-4, x_hip_straight * 2.15)

    def _p_uv(vid: int, is_f: bool) -> Tuple[float, float]:
        return _pants_uv_for_vert(builder, vid, 0.0, pel_x_span, uv_top_y, uv_y_span, hem_y_bot, ap_y, lr, is_f, False)

    def _pelvis_ring_pts(rx_out: float, rzf: float, rzb: float) -> List[Tuple[float, float, int]]:
        """Returns 26 `(x, z, side_flag)` CW-around-+Y coordinates (`side_flag`: -1=L, 0=center, +1=R)."""
        pts: List[Tuple[float, float, int]] = []
        # 0..12: Left outer arc from front-center (-x_mid, +rzf) around (-rx_out, 0) to back-center (-x_mid, -rzb)
        for step in range(13):
            u = float(step) / 12.0
            phi = u * math.pi  # 0 (front) -> pi (back)
            c_p, s_p = math.cos(phi), math.sin(phi)
            px = -x_mid * (1.0 - s_p) - rx_out * s_p
            pz = (rzf if c_p >= 0.0 else rzb) * c_p
            side_tag = 0 if step in (0, 12) else -1
            pts.append((px, pz, side_tag))
        # 13..25: Right outer arc from back-center (+x_mid, -rzb) around (+rx_out, 0) to front-center (+x_mid, +rzf)
        for step in range(13):
            u = float(step) / 12.0
            phi = math.pi + u * math.pi  # pi (back) -> 2*pi (front)
            c_p, s_p = math.cos(phi), math.sin(phi)
            px = x_mid * (1.0 + s_p) - rx_out * s_p  # -s_p > 0 on right half
            pz = (rzf if c_p >= 0.0 else rzb) * c_p
            side_tag = 0 if step in (0, 12) else 1
            pts.append((px, pz, side_tag))
        return pts

    # Smooth anatomical pelvis contour: recessed top inside waist -> full iliac hip -> subtle trochanter swell below hem
    pel_stations = [
        (y_hem + th * 0.134, x_hip_straight * 0.84, zf_hip_straight * 0.84, zb_hip_straight * 0.84, 0.0,  0.88, 0.92),
        (y_hem + th * 0.105, x_hip_straight * 0.94, zf_hip_straight * 0.93, zb_hip_straight * 0.94, 0.0,  0.88, 0.94),
        (y_hem + th * 0.055, x_hip_straight * 0.985, zf_hip_straight * 0.98, zb_hip_straight * 0.99, 0.06, 0.84, 0.94),
        (y_hem - th * 0.032, x_hip_straight * 1.00, zf_hip_straight * 1.00, zb_hip_straight * 1.02, 0.24, 0.74, 0.95),
    ]
    pel_rings: List[List[int]] = []
    for y_v, rx_o, rzf_v, rzb_v, t_mix, teth_p, ao_p in pel_stations:
        ring: List[int] = []
        for step_i, (px, pz, side_tag) in enumerate(_pelvis_ring_pts(rx_o, rzf_v, rzb_v)):
            if t_mix <= 1e-5:
                w_m = {pel_b: 1.0}
            elif side_tag < 0:
                w_m = {pel_b: 1.0 - t_mix, t_l: t_mix}
            elif side_tag > 0:
                w_m = {pel_b: 1.0 - t_mix, t_r: t_mix}
            else:
                # Center front fly / back seat stays strongly pelvis-bound with subtle symmetric leg pull
                t_c = t_mix * 0.50
                leg_b = t_l if step_i <= 12 else t_r
                w_m = {pel_b: 1.0 - t_c, leg_b: t_c}
            ring.append(builder.add_vert((px, y_v, pz), w_m, tether=teth_p, ao=ao_p))
        pel_rings.append(ring)

    _cap_26gon_quads(builder, pel_rings[0], "pants_back", lambda vid: _p_uv(vid, False), upward=True)
    for r_idx in range(len(pel_rings) - 1):
        ra, rb = pel_rings[r_idx], pel_rings[r_idx + 1]
        for i in range(26):
            j = (i + 1) % 26
            is_f = i in (20, 21, 22, 23, 24, 25, 0, 1, 2, 3, 4, 5)
            zn = "pants_front" if is_f else "pants_back"
            builder.add_quad(
                ra[i], ra[j], rb[j], rb[i],
                zone=zn,
                uvs=[_p_uv(ra[i], is_f), _p_uv(ra[j], is_f), _p_uv(rb[j], is_f), _p_uv(rb[i], is_f)],
            )

    # 4-Quad Crotch Saddle Strip bridging front edge (r_bot[25], r_bot[0]) to back edge (r_bot[12], r_bot[13]) below y_hem
    r_bot = pel_rings[-1]
    x_sad_end = x_mid * 0.72
    x_sad_mid = x_mid * 0.52
    saddle_rows: List[Tuple[int, int]] = [(r_bot[0], r_bot[25])]
    for z_s, y_s, xs, t_leg, ao_s in (
        (zf_hip_straight * 0.46,  y_hem - th * 0.064, x_sad_end, 0.26, 0.92),
        (0.0,                     y_hem - th * 0.092, x_sad_mid, 0.22, 0.88),
        (-zb_hip_straight * 0.46, y_hem - th * 0.064, x_sad_end, 0.26, 0.92),
    ):
        vl = builder.add_vert((-xs, y_s, z_s), {pel_b: 1.0 - t_leg, t_l: t_leg}, tether=0.66, ao=ao_s)
        vr = builder.add_vert((xs, y_s, z_s),  {pel_b: 1.0 - t_leg, t_r: t_leg}, tether=0.66, ao=ao_s)
        saddle_rows.append((vl, vr))
    saddle_rows.append((r_bot[12], r_bot[13]))

    for k in range(4):
        l0, r0 = saddle_rows[k]
        l1, r1 = saddle_rows[k + 1]
        is_f = (k < 2)
        zn = "pants_front" if is_f else "pants_back"
        builder.add_quad(
            r0, l0, l1, r1,
            zone=zn,
            uvs=[_p_uv(r0, is_f), _p_uv(l0, is_f), _p_uv(l1, is_f), _p_uv(r1, is_f)],
        )

    # Exact CW-around-+Y 16-gon portals for Left (-X) & Right (+X) legs
    portal_l = list(r_bot[0:13]) + [saddle_rows[3][0], saddle_rows[2][0], saddle_rows[1][0]]
    portal_r = [r_bot[25], saddle_rows[1][1], saddle_rows[2][1], saddle_rows[3][1]] + list(r_bot[13:25])

    def _portal_angles(portal: Sequence[int], hx: float) -> List[Tuple[float, float]]:
        angs: List[Tuple[float, float]] = []
        for vid in portal:
            vx, _, vz = builder.verts[vid]
            dx = vx - hx
            nrm = math.hypot(dx, vz)
            if nrm <= 1e-6:
                angs.append((0.0, 1.0))
            else:
                angs.append((dx / nrm, vz / nrm))
        return angs

    ang_l = _portal_angles(portal_l, -hip_x)
    ang_r = _portal_angles(portal_r, hip_x)
    return portal_l, portal_r, ang_l, ang_r


def _build_single_leg_and_shoe(
    builder: _QuadCageBuilder,
    rest: SkeletonRestPose,
    is_left: bool,
    is_dress: bool,
    portal_ring: Sequence[int],
    ang_16: Sequence[Tuple[float, float]],
) -> None:
    """Extends a shared 16-gon pelvis leg portal into trouser thigh/knee/calf, cuff, sculpted shoe, and flat outsole."""
    t_b = BONE_INDEX["thigh_L" if is_left else "thigh_R"]
    s_b = BONE_INDEX["shin_L" if is_left else "shin_R"]
    f_b = BONE_INDEX["foot_L" if is_left else "foot_R"]
    pel_b = BONE_INDEX["pelvis"]

    hp = rest.bone_heads[t_b].astype(np.float64)
    lr = float(rest.leg_r)
    ul = float(rest.uleg_len)
    ll = float(rest.lleg_len)
    th = float(rest.torso_h)

    kp_y = float(hp[1]) - ul
    ap_y = kp_y - ll
    hem_raise = min(ll * 0.15, lr * 0.38)
    hem_y = ap_y + hem_raise
    sole_y = ap_y - lr * 0.78

    # Compensate ~1.6% 16-gon Catmull-Clark shrinkage so front silhouette matches 2.5D width
    cc_c = 1.016
    # m_lat = -1 for L (-X is outer lateral), +1 for R (+X is outer lateral)
    m_lat = -1.0 if is_left else 1.0

    su0, sv0, su1, sv1 = UV_LEGS_SHOE
    mu0, mv0, mu1, mv1 = UV_LEGS_SOLE

    uv_top_y = -th * 0.440
    uv_y_span = max(1e-4, uv_top_y - (hem_y - lr * 0.04))
    uv_x_span = max(1e-4, lr * 2.4)

    def _pants_uv(vid: int, is_front: bool, in_recess: bool = False) -> Tuple[float, float]:
        return _pants_uv_for_vert(builder, vid, float(hp[0]), uv_x_span, uv_top_y, uv_y_span, hem_y, ap_y, lr, is_front, in_recess)

    leg_h = max(lr * 4.0, ul + ll)
    toe_z = max(lr * (3.45 if is_dress else 3.25), leg_h * (0.375 if is_dress else 0.355))
    heel_z = -max(lr * 0.82, leg_h * 0.088)
    lng_span = max(1e-4, toe_z - heel_z + lr * 0.06)
    vert_shoe_meta: Dict[int, Tuple[float, float, float]] = {}

    def _shoe_uv(vid: int) -> Tuple[float, float]:
        lat_ux, uz, s_prof = vert_shoe_meta.get(vid, (0.0, 1.0, 0.5))
        u_n, v_n = _shoe_uv_norm(lat_ux, uz, s_prof)
        return (
            max(su0 + 0.004, min(su1 - 0.004, su0 + (su1 - su0) * u_n)),
            max(sv0 + 0.004, min(sv1 - 0.004, sv0 + (sv1 - sv0) * v_n)),
        )

    def _sole_uv(vid: int, band_v: float) -> Tuple[float, float]:
        _, _, vz = builder.verts[vid]
        lng = (vz - heel_z + lr * 0.05) / (lng_span + lr * 0.06)
        return (
            max(mu0 + 0.004, min(mu1 - 0.004, mu0 + (mu1 - mu0) * max(0.0, min(1.0, lng)))),
            max(mv0 + 0.004, min(mv1 - 0.004, mv0 + (mv1 - mv0) * max(0.0, min(1.0, band_v)))),
        )

    def _bridge_pants(ra: Sequence[int], rb: Sequence[int], in_recess: bool = False) -> None:
        for i in range(16):
            j = (i + 1) % 16
            za = builder.verts[ra[i]][2] + builder.verts[ra[j]][2]
            zb = builder.verts[rb[i]][2] + builder.verts[rb[j]][2]
            is_f = (za + zb) >= 0.0
            zn = "pants_front" if is_f else "pants_back"
            uvs = [
                _pants_uv(ra[i], is_f, in_recess),
                _pants_uv(ra[j], is_f, in_recess),
                _pants_uv(rb[j], is_f, in_recess),
                _pants_uv(rb[i], is_f, in_recess),
            ]
            builder.add_quad(ra[i], ra[j], rb[j], rb[i], zone=zn, uvs=uvs)

    def _bridge_shoe(ra: Sequence[int], rb: Sequence[int]) -> None:
        for i in range(16):
            j = (i + 1) % 16
            builder.add_quad(
                ra[i], ra[j], rb[j], rb[i],
                zone="shoe_upper",
                uvs=[_shoe_uv(ra[i]), _shoe_uv(ra[j]), _shoe_uv(rb[j]), _shoe_uv(rb[i])],
            )

    def _bridge_sole(ra: Sequence[int], va: float, rb: Sequence[int], vb: float) -> None:
        for i in range(16):
            j = (i + 1) % 16
            builder.add_quad(
                ra[i], ra[j], rb[j], rb[i],
                zone="shoe_sole",
                uvs=[_sole_uv(ra[i], va), _sole_uv(ra[j], va), _sole_uv(rb[j], vb), _sole_uv(rb[i], vb)],
            )

    # 1. Anatomically proportional Hip -> Thigh -> Knee -> Calf -> Ankle silhouette anchored directly to pelvis portal
    hip_abs = abs(float(hp[0]))
    p_outer_x = max(abs(float(builder.verts[v][0])) for v in portal_ring)
    p_outer_zf = max(float(builder.verts[v][2]) for v in portal_ring)
    p_outer_zb = max(-float(builder.verts[v][2]) for v in portal_ring)
    # Reference thigh radius derived directly from pelvis half-width so legs ALWAYS match shoulder & torso proportions!
    rx_lat_hip = max(hip_abs * 0.85, p_outer_x - hip_abs)
    r_leg_ref = 0.5 * (rx_lat_hip + hip_abs)
    gap_half_top = max(r_leg_ref * 0.055, hip_abs * 0.060)
    max_med_safe = max(hip_abs * 0.45, (hip_abs - gap_half_top) / cc_c)
    rx_med_top = min(max_med_safe, rx_lat_hip * 0.945)
    rx_med_mid = min(max_med_safe * 0.91, rx_lat_hip * 0.865)
    rx_med_low = min(max_med_safe * 0.84, rx_lat_hip * 0.790)
    rx_med_knee = min(max_med_safe * 0.78, rx_lat_hip * 0.740)
    rx_med_calf = min(max_med_safe * 0.80, rx_lat_hip * 0.765)
    rx_med_shin = min(max_med_safe * 0.72, rx_lat_hip * 0.685)
    rx_med_ank = min(max_med_safe * 0.68, rx_lat_hip * 0.655)

    upper_thigh_y = min(-th * 0.635, hp[1] - ul * 0.24)
    rx_lat_top = rx_lat_hip * 0.985
    rx_lat_mid = rx_lat_hip * 0.920
    rx_lat_low = rx_lat_hip * 0.840
    rx_lat_knee = rx_lat_hip * 0.775
    rx_lat_calf = rx_lat_hip * 0.805
    rx_lat_shin = rx_lat_hip * 0.720
    rx_lat_ank = rx_lat_hip * 0.685

    rz_f_top = p_outer_zf * 1.025
    rz_b_top = p_outer_zb * 1.020
    rz_f_mid = p_outer_zf * 0.945
    rz_b_mid = p_outer_zb * 0.925
    rz_f_low = p_outer_zf * 0.865
    rz_b_low = p_outer_zb * 0.845
    rz_f_knee = p_outer_zf * 0.800
    rz_b_knee = p_outer_zb * 0.780
    rz_f_calf = p_outer_zf * 0.810
    rz_b_calf = p_outer_zb * 0.860
    rz_f_shin = p_outer_zf * 0.735
    rz_b_shin = p_outer_zb * 0.735
    rz_f_ank = p_outer_zf * 0.700
    rz_b_ank = p_outer_zb * 0.700
    r_cuff_in = min(rx_lat_ank, rx_med_ank) * 0.78

    # Tuple: (y, rx_lat, rx_med, rz_f, rz_b, z_shift, w_mix, tether, ao, is_recess)
    trouser_stations = [
        (upper_thigh_y,      rx_lat_top,       rx_med_top * cc_c,  rz_f_top,        rz_b_top,        0.0,       {t_b: 0.78, pel_b: 0.22}, 0.74, 0.97, False),
        (hp[1] - ul * 0.44,  rx_lat_mid,       rx_med_mid * cc_c,  rz_f_mid,        rz_b_mid,        lr * 0.02, {t_b: 0.96, s_b: 0.04},   0.84, 0.99, False),
        (hp[1] - ul * 0.70,  rx_lat_low,       rx_med_low * cc_c,  rz_f_low,        rz_b_low,        lr * 0.02, {t_b: 0.90, s_b: 0.10},   0.82, 1.00, False),
        (kp_y,               rx_lat_knee,      rx_med_knee * cc_c, rz_f_knee,       rz_b_knee,       lr * 0.01, {t_b: 0.50, s_b: 0.50},   0.60, 1.00, False),
        (kp_y - ll * 0.28,   rx_lat_calf,      rx_med_calf * cc_c, rz_f_calf,       rz_b_calf,      -lr * 0.04, {s_b: 0.94, t_b: 0.06},   0.84, 1.00, False),
        (kp_y - ll * 0.66,   rx_lat_shin,      rx_med_shin * cc_c, rz_f_shin,       rz_b_shin,      -lr * 0.01, {s_b: 0.97, f_b: 0.03},   0.88, 1.00, False),
        (hem_y,              rx_lat_ank,       rx_med_ank * cc_c,  rz_f_ank,        rz_b_ank,        0.0,       {s_b: 0.92, f_b: 0.08},   0.92, 0.98, False),
        (hem_y - lr * 0.028, rx_lat_ank * 0.98, rx_med_ank * 0.98 * cc_c, rz_f_ank * 0.98, rz_b_ank * 0.98, 0.0, {s_b: 0.90, f_b: 0.10},  0.92, 0.94, False),
        (hem_y + lr * 0.02,  r_cuff_in,        r_cuff_in,          rz_f_ank * 0.78, rz_b_ank * 0.78, 0.0,       {s_b: 0.82, f_b: 0.18},   0.92, 0.72, True),
    ]

    leg_rings: List[Tuple[List[int], bool]] = [(list(portal_ring), False)]
    # Ease smoothly from non-uniform pelvis portal angles into uniform 22.5-deg 16-gon aligned to k_front
    k_front = 2 if is_left else 14
    uni_ang = [
        (
            -math.sin(2.0 * math.pi * ((k - k_front) % 16) / 16.0),
            math.cos(2.0 * math.pi * ((k - k_front) % 16) / 16.0),
        )
        for k in range(16)
    ]

    def _station_angles(blend_u: float) -> List[Tuple[float, float]]:
        if blend_u >= 0.999:
            return uni_ang
        out: List[Tuple[float, float]] = []
        for (px_u, pz_u), (ux_u, uz_u) in zip(ang_16, uni_ang):
            th_p = math.atan2(-px_u, pz_u)
            th_u = math.atan2(-ux_u, uz_u)
            d_th = ((th_u - th_p + math.pi) % (2.0 * math.pi)) - math.pi
            th = th_p + blend_u * d_th
            out.append((-math.sin(th), math.cos(th)))
        return out

    ang_blend = (0.35, 0.72, 1.0)
    for st_i, (y_v, rx_lat, rx_med, rz_f, rz_b, z_off, w_mix, teth, ao_l, is_rec) in enumerate(trouser_stations):
        ring: List[int] = []
        st_angs = _station_angles(ang_blend[st_i] if st_i < len(ang_blend) else 1.0)
        for ux, uz in st_angs:
            lat_ux = ux * m_lat
            t_lat = 0.5 * (1.0 + math.sin(0.5 * math.pi * max(-1.0, min(1.0, lat_ux))))
            rx_eff = rx_med + (rx_lat - rx_med) * t_lat
            rz_eff = rz_f if uz >= 0.0 else rz_b
            ao_v = ao_l * (0.84 if (st_i == 0 and lat_ux < -0.35) else (0.92 if (st_i == 1 and lat_ux < -0.35) else 1.0))
            pt = np.array([hp[0] + ux * rx_eff, y_v, uz * rz_eff + z_off], dtype=np.float64)
            vid = builder.add_vert(pt, w_mix, tether=teth, ao=ao_v)
            if st_i == len(trouser_stations) - 1:
                vert_shoe_meta[vid] = (ux * m_lat, uz, -0.14)
            ring.append(vid)
        leg_rings.append((ring, is_rec))

    for idx in range(len(leg_rings) - 1):
        ra, _ = leg_rings[idx]
        rb, rec_b = leg_rings[idx + 1]
        _bridge_pants(ra, rb, in_recess=rec_b)

    # 2. Sculpted 3D Footwear (Shoe Collar -> Instep -> Mid-Vamp -> Toe Dome -> Outsole)
    w_shoe_col = {s_b: 0.62, f_b: 0.38}
    w_shoe_mid = {s_b: 0.18, f_b: 0.82}
    w_foot = {f_b: 1.0}

    def _shoe_ring(
        y_top_col: float,
        y_toe: float,
        y_heel: float,
        z_f: float,
        z_b: float,
        rx_lat: float,
        rx_med: float,
        toe_taper: float,
        heel_taper: float,
        w_mix: Dict[int, float],
        s_prof: float,
        ao_s: float = 1.0,
    ) -> List[int]:
        ring_out: List[int] = []
        for ux, uz in uni_ang:
            lat_ux = ux * m_lat
            t_lat = 0.5 * (1.0 + math.sin(0.5 * math.pi * max(-1.0, min(1.0, lat_ux))))
            rx_base = rx_med + (rx_lat - rx_med) * t_lat
            f_t = max(0.0, min(1.0, (uz - 0.05) / 0.95))
            s_toe = f_t * f_t * (3.0 - 2.0 * f_t)
            b_t = max(0.0, min(1.0, (-uz - 0.10) / 0.90))
            s_heel = b_t * b_t * (3.0 - 2.0 * b_t)
            w_taper = 1.0 - (1.0 - toe_taper) * (s_toe ** 1.15) - (1.0 - heel_taper) * (s_heel ** 1.10)
            mid_env = math.exp(-((uz - 0.12) / 0.44) ** 2)
            arch_ball = 1.0 + mid_env * (0.04 * max(0.0, lat_ux) - 0.075 * max(0.0, -lat_ux))
            w_mul = w_taper * arch_ball
            px = float(hp[0]) + ux * rx_base * w_mul
            pz = uz * z_f if uz >= 0.0 else (-uz) * z_b
            yf_t = max(0.0, min(1.0, (uz + 0.08) / 1.08))
            s_yf = yf_t * yf_t * (3.0 - 2.0 * yf_t)
            yb_t = max(0.0, min(1.0, (-uz - 0.08) / 0.92))
            s_yb = yb_t * yb_t * (3.0 - 2.0 * yb_t)
            py = y_top_col + (y_toe - y_top_col) * s_yf + (y_heel - y_top_col) * s_yb
            vid = builder.add_vert((px, py, pz), w_mix, tether=0.95, ao=ao_s)
            vert_shoe_meta[vid] = (lat_ux, uz, s_prof)
            ring_out.append(vid)
        return ring_out

    sole_top_y = sole_y + lr * (0.14 if is_dress else 0.17)
    # Proportion shoe width cleanly to the tapered ankle cuff so footwear matches realistic legs across all builds
    lr_sh = min(lr, max(r_leg_ref * 0.88, rx_lat_ank * 1.38))
    collar_r = _shoe_ring(
        y_top_col=ap_y + lr * 0.10, y_toe=ap_y + lr * 0.02, y_heel=ap_y + lr * 0.11,
        z_f=max(lr_sh * 0.74, toe_z * 0.22), z_b=heel_z * 0.82,
        rx_lat=lr_sh * 0.59, rx_med=lr_sh * 0.56, toe_taper=0.92, heel_taper=0.90,
        w_mix=w_shoe_col, s_prof=0.00, ao_s=0.80,
    )
    instep_r = _shoe_ring(
        y_top_col=ap_y - lr * 0.13, y_toe=ap_y - lr * 0.34, y_heel=ap_y - lr * 0.13,
        z_f=toe_z * 0.48, z_b=heel_z * 0.96,
        rx_lat=lr_sh * 0.65, rx_med=lr_sh * 0.59, toe_taper=0.80, heel_taper=0.87,
        w_mix=w_shoe_mid, s_prof=0.32, ao_s=0.95,
    )
    vamp_hi_r = _shoe_ring(
        y_top_col=ap_y - lr * 0.34, y_toe=ap_y - lr * 0.48, y_heel=ap_y - lr * 0.36,
        z_f=toe_z * 0.78, z_b=heel_z * 1.00,
        rx_lat=lr_sh * 0.68, rx_med=lr_sh * 0.61, toe_taper=0.60 if is_dress else 0.70, heel_taper=0.84,
        w_mix=w_foot, s_prof=0.64, ao_s=0.99,
    )
    vamp_lo_r = _shoe_ring(
        y_top_col=ap_y - lr * 0.50, y_toe=sole_top_y + lr * 0.08, y_heel=ap_y - lr * 0.52,
        z_f=toe_z * 0.96, z_b=heel_z * 1.01,
        rx_lat=lr_sh * 0.69, rx_med=lr_sh * 0.62, toe_taper=0.49 if is_dress else 0.64, heel_taper=0.82,
        w_mix=w_foot, s_prof=0.86, ao_s=0.99,
    )
    upper_bot_r = _shoe_ring(
        y_top_col=sole_top_y, y_toe=sole_top_y, y_heel=sole_top_y,
        z_f=toe_z, z_b=heel_z,
        rx_lat=lr_sh * 0.69, rx_med=lr_sh * 0.62, toe_taper=0.45 if is_dress else 0.62, heel_taper=0.80,
        w_mix=w_foot, s_prof=1.00, ao_s=0.96,
    )

    _bridge_shoe(leg_rings[-1][0], collar_r)
    _bridge_shoe(collar_r, instep_r)
    _bridge_shoe(instep_r, vamp_hi_r)
    _bridge_shoe(vamp_hi_r, vamp_lo_r)
    _bridge_shoe(vamp_lo_r, upper_bot_r)

    # 3. Welded Contrast Sole / Welt & Flat Tread Outsole
    welt_out = lr_sh * (0.036 if is_dress else 0.028)
    sole_rim_r = _shoe_ring(
        y_top_col=sole_top_y - lr * 0.02, y_toe=sole_top_y - lr * 0.02, y_heel=sole_top_y - lr * 0.02,
        z_f=toe_z + welt_out, z_b=heel_z - welt_out * 0.8,
        rx_lat=lr_sh * 0.69 + welt_out, rx_med=lr_sh * 0.62 + welt_out * 0.75,
        toe_taper=0.46 if is_dress else 0.64, heel_taper=0.82,
        w_mix=w_foot, s_prof=1.02, ao_s=0.94,
    )
    sole_mid_r = _shoe_ring(
        y_top_col=sole_y + lr * 0.06, y_toe=sole_y + lr * 0.06, y_heel=sole_y + lr * 0.05,
        z_f=toe_z + welt_out * 0.9, z_b=heel_z - welt_out * 0.8,
        rx_lat=lr_sh * 0.69 + welt_out * 0.9, rx_med=lr_sh * 0.62 + welt_out * 0.7,
        toe_taper=0.46 if is_dress else 0.64, heel_taper=0.82,
        w_mix=w_foot, s_prof=1.04, ao_s=0.90,
    )
    sole_bot_r = _shoe_ring(
        y_top_col=sole_y, y_toe=sole_y, y_heel=sole_y,
        z_f=toe_z + welt_out * 0.6, z_b=heel_z - welt_out * 0.6,
        rx_lat=lr_sh * 0.67, rx_med=lr_sh * 0.60,
        toe_taper=0.44 if is_dress else 0.62, heel_taper=0.80,
        w_mix=w_foot, s_prof=1.05, ao_s=0.84,
    )

    _bridge_sole(upper_bot_r, 0.08, sole_rim_r, 0.24)
    _bridge_sole(sole_rim_r, 0.24, sole_mid_r, 0.56)
    _bridge_sole(sole_mid_r, 0.56, sole_bot_r, 0.90)
    sole_bot_rot = sole_bot_r[k_front:] + sole_bot_r[:k_front]
    _cap_16gon_quads(builder, sole_bot_rot, "shoe_sole", lambda vid: _sole_uv(vid, 0.90), upward=False)


def draw_legs_3d_atlas(atlas: Surface, cfg: Any) -> None:
    """Bakes tailored trousers, cuff recess shadows, sculpted shoes, and soles onto 1024x1024 UV quadrants."""
    canvas = atlas.canvas
    canvas.clear(skia.ColorSetARGB(0, 0, 0, 0))

    shirt_style = (cfg.effective_shirt_style() if hasattr(cfg, "effective_shirt_style") else getattr(cfg, "shirt_style", ShirtStyle.T_SHIRT)) if cfg else ShirtStyle.T_SHIRT
    bottom_style = str(getattr(cfg, "bottom_style", "trousers") or "trousers").strip().lower() if cfg else "trousers"
    shoe_style = str(getattr(cfg, "shoe_style", "default") or "default").strip().lower() if cfg else "default"
    is_dress = (shirt_style in (ShirtStyle.SUIT, ShirtStyle.DRESS_SHIRT)) and bottom_style == "trousers"
    is_dress_shoe = (
        shoe_style in ("dress_shoe", "heel", "boot")
        if shoe_style != "default"
        else shirt_style in (ShirtStyle.SUIT, ShirtStyle.DRESS_SHIRT)
    )
    pants_rgb = tuple(int(c) for c in getattr(cfg, "pants_color", (34, 42, 62))[:3]) if cfg else (34, 42, 62)
    shoe_rgb = tuple(int(c) for c in getattr(cfg, "shoes_color", (30, 30, 35))[:3]) if cfg else (30, 30, 35)
    limb_skin = cfg.get_limb_skin_color() if (cfg and hasattr(cfg, "get_limb_skin_color")) else (240, 204, 174)
    S = float(_LEGS_ATLAS_SIZE)

    # ── 1 & 2. Front & Back Trouser Quadrants ──
    for is_front_p, box in ((True, UV_LEGS_PANTS_F), (False, UV_LEGS_PANTS_B)):
        u0, v0, u1, v1 = box
        qx0, qy0 = max(0.0, u0 * S - 36.0), max(0.0, v0 * S - 36.0)
        qx1, qy1 = min(S, u1 * S + 36.0), min(S, v1 * S + 36.0)
        rect = skia.Rect(qx0, qy0, qx1, qy1)
        canvas.save()
        canvas.clipRect(rect)
        canvas.drawRect(rect, skia.Paint(Color=skia.ColorSetARGB(255, *pants_rgb)))

        # Tailored vertical leg shading & sharp center crease for dress trousers (confined strictly to pants atlas)
        y_rec = (v0 + (v1 - v0) * 0.925) * S
        u_px0, u_px1 = u0 * S, u1 * S
        uw_px = u_px1 - u_px0
        u_mid = 0.5 * (u_px0 + u_px1)
        if is_dress:
            # Start lateral vignettes & crease below the pelvis-to-thigh portal (nv ~ 0.16) so shared pelvis/thigh UVs stay seamless
            y_sg0 = (v0 + (v1 - v0) * 0.205) * S
            y_sg1 = (v0 + (v1 - v0) * 0.305) * S
            sg_rect = skia.Rect(qx0, y_sg0, qx1, y_rec)
            canvas.saveLayer(sg_rect, None)
            # Soft cylindrical inner/outer thigh side vignette preserving crisp center drape
            for p_a, p_b, alp in (
                (skia.Point(u_px0, 0.0), skia.Point(u_px0 + uw_px * 0.24, 0.0), 34),
                (skia.Point(u_px1, 0.0), skia.Point(u_px1 - uw_px * 0.24, 0.0), 34),
            ):
                side_g = skia.GradientShader.MakeLinear(
                    points=[p_a, p_b],
                    colors=[_parse_color((6, 8, 16, alp)), _parse_color((6, 8, 16, 0))],
                    positions=[0.0, 1.0],
                )
                canvas.drawRect(sg_rect, skia.Paint(Shader=side_g, AntiAlias=True))
            sg_fade = skia.GradientShader.MakeLinear(
                points=[skia.Point(0.0, y_sg0), skia.Point(0.0, y_sg1)],
                colors=[_parse_color((255, 255, 255, 0)), _parse_color((255, 255, 255, 255))],
                positions=[0.0, 1.0],
            )
            canvas.drawRect(sg_rect, skia.Paint(Shader=sg_fade, BlendMode=skia.BlendMode.kDstIn, AntiAlias=True))
            canvas.restore()
            if is_front_p:
                # Hair-thin front center trouser crease highlight & subtle tonal side stitch
                hi_r = min(255, pants_rgb[0] + 44)
                hi_g = min(255, pants_rgb[1] + 48)
                hi_b = min(255, pants_rgb[2] + 58)
                y_cr0 = (v0 + (v1 - v0) * 0.210) * S
                y_cr1 = y_rec - 6.0
                crease_grad = skia.GradientShader.MakeLinear(
                    points=[skia.Point(u_mid, y_cr0), skia.Point(u_mid, y_cr1)],
                    colors=[
                        skia.ColorSetARGB(0, hi_r, hi_g, hi_b),
                        skia.ColorSetARGB(18, hi_r, hi_g, hi_b),
                        skia.ColorSetARGB(16, hi_r, hi_g, hi_b),
                        skia.ColorSetARGB(0, hi_r, hi_g, hi_b),
                    ],
                    positions=[0.0, 0.14, 0.88, 1.0],
                )
                canvas.drawLine(
                    u_mid, y_cr0, u_mid, y_cr1,
                    skia.Paint(
                        Shader=crease_grad,
                        Style=skia.Paint.kStroke_Style,
                        StrokeWidth=4.0,
                        MaskFilter=skia.MaskFilter.MakeBlur(skia.kNormal_BlurStyle, 2.5),
                        AntiAlias=True,
                    ),
                )
                seam_grad = skia.GradientShader.MakeLinear(
                    points=[skia.Point(0.0, y_cr0), skia.Point(0.0, y_cr1)],
                    colors=[
                        _parse_color((8, 10, 18, 0)),
                        _parse_color((8, 10, 18, 28)),
                        _parse_color((8, 10, 18, 28)),
                        _parse_color((8, 10, 18, 0)),
                    ],
                    positions=[0.0, 0.14, 0.88, 1.0],
                )
                for seam_x in (u_px0 + uw_px * 0.095, u_px1 - uw_px * 0.095):
                    canvas.drawLine(
                        seam_x, y_cr0, seam_x, y_cr1,
                        skia.Paint(
                            Shader=seam_grad,
                            Style=skia.Paint.kStroke_Style,
                            StrokeWidth=1.5,
                            AntiAlias=True,
                        ),
                    )

        # Downward jacket/shirt overhang cast shadow strictly on upper trouser top (0..16% UV)
        y_hem0 = (v0 + (v1 - v0) * 0.072) * S
        y_hem1 = (v0 + (v1 - v0) * 0.165) * S
        hem_sh = skia.GradientShader.MakeLinear(
            points=[skia.Point(0.0, y_hem0), skia.Point(0.0, y_hem1)],
            colors=[_parse_color((6, 8, 16, 95)), _parse_color((6, 8, 16, 36)), _parse_color((6, 8, 16, 0))],
            positions=[0.0, 0.45, 1.0],
        )
        canvas.drawRect(skia.Rect(qx0, qy0, qx1, y_hem1), skia.Paint(Shader=hem_sh, AntiAlias=True))

        # Studio denim jeans tailoring (applies to explicit bottom_style="jeans" AND casual blue denim trousers)
        is_denim = (bottom_style == "jeans") or (
            (not is_dress) and bottom_style == "trousers" and (pants_rgb[2] > pants_rgb[0] + 12)
        )
        if is_denim:
            # Soft cylindrical thigh shading + subtle front-thigh denim wash highlight below pelvis seam (nv >= 0.20)
            y_dg0 = (v0 + (v1 - v0) * 0.200) * S
            y_dg1 = (v0 + (v1 - v0) * 0.300) * S
            dg_rect = skia.Rect(qx0, y_dg0, qx1, y_rec)
            canvas.saveLayer(dg_rect, None)
            for p_a, p_b, alp in (
                (skia.Point(u_px0, 0.0), skia.Point(u_px0 + uw_px * 0.26, 0.0), 42),
                (skia.Point(u_px1, 0.0), skia.Point(u_px1 - uw_px * 0.26, 0.0), 42),
            ):
                side_g = skia.GradientShader.MakeLinear(
                    points=[p_a, p_b],
                    colors=[_parse_color((8, 12, 24, alp)), _parse_color((8, 12, 24, 0))],
                    positions=[0.0, 1.0],
                )
                canvas.drawRect(dg_rect, skia.Paint(Shader=side_g, AntiAlias=True))
            if is_front_p:
                # Subtle lighter denim front-thigh wash
                wash_r = min(255, pants_rgb[0] + 28)
                wash_g = min(255, pants_rgb[1] + 34)
                wash_b = min(255, pants_rgb[2] + 44)
                wash_g_sh = skia.GradientShader.MakeLinear(
                    points=[skia.Point(u_px0 + uw_px * 0.25, 0.0), skia.Point(u_px1 - uw_px * 0.25, 0.0)],
                    colors=[
                        skia.ColorSetARGB(0, wash_r, wash_g, wash_b),
                        skia.ColorSetARGB(28, wash_r, wash_g, wash_b),
                        skia.ColorSetARGB(0, wash_r, wash_g, wash_b),
                    ],
                    positions=[0.0, 0.50, 1.0],
                )
                canvas.drawRect(dg_rect, skia.Paint(Shader=wash_g_sh, AntiAlias=True))
            dg_fade = skia.GradientShader.MakeLinear(
                points=[skia.Point(0.0, y_dg0), skia.Point(0.0, y_dg1)],
                colors=[_parse_color((255, 255, 255, 0)), _parse_color((255, 255, 255, 255))],
                positions=[0.0, 1.0],
            )
            canvas.drawRect(dg_rect, skia.Paint(Shader=dg_fade, BlendMode=skia.BlendMode.kDstIn, AntiAlias=True))
            canvas.restore()

            if is_front_p:
                seam_c = shade_rgb(pants_rgb, 0.56)
                stitch_col = (196, 168, 122) if bottom_style == "jeans" else (
                    min(255, int(pants_rgb[0] * 0.65 + 22)),
                    min(255, int(pants_rgb[1] * 0.65 + 26)),
                    min(255, int(pants_rgb[2] * 0.65 + 34)),
                )
                seam_p = skia.Paint(
                    Color=skia.ColorSetARGB(120, *seam_c),
                    Style=skia.Paint.kStroke_Style,
                    StrokeWidth=2.0,
                    StrokeCap=skia.Paint.kRound_Cap,
                    AntiAlias=True,
                )
                stitch_p = skia.Paint(
                    Color=skia.ColorSetARGB(105, *stitch_col),
                    Style=skia.Paint.kStroke_Style,
                    StrokeWidth=1.4,
                    PathEffect=skia.DashPathEffect.Make([5.0, 3.5], 0.0),
                    AntiAlias=True,
                )
                # 1) Front pelvis center fly J-stitch & curved hip pocket openings (strictly inside pelvis UV nv in [0.085..0.156])
                y_f0 = (v0 + (v1 - v0) * 0.088) * S
                y_f1 = (v0 + (v1 - v0) * 0.156) * S
                fly_x = u_mid + uw_px * 0.032
                fly_p = skia.Path()
                fly_p.moveTo(u_mid, y_f0)
                fly_p.lineTo(u_mid, y_f1)
                canvas.drawPath(fly_p, seam_p)
                j_st = skia.Path()
                j_st.moveTo(fly_x, y_f0)
                j_st.lineTo(fly_x, y_f1 - (y_f1 - y_f0) * 0.25)
                j_st.quadTo(fly_x, y_f1, u_mid, y_f1)
                canvas.drawPath(j_st, stitch_p)

                # Curved front hip pockets (symmetric L & R on outer pelvis edges)
                y_pk0 = (v0 + (v1 - v0) * 0.095) * S
                y_pk1 = (v0 + (v1 - v0) * 0.146) * S
                for side_p in (-1.0, 1.0):
                    x_out = u_mid + side_p * (uw_px * 0.44)
                    x_in = u_mid + side_p * (uw_px * 0.23)
                    pk_path = skia.Path()
                    pk_path.moveTo(x_in, y_pk0)
                    pk_path.quadTo(x_in + side_p * (uw_px * 0.06), y_pk1, x_out, y_pk1)
                    canvas.drawPath(pk_path, seam_p)
                    pk_st = skia.Path()
                    pk_st.moveTo(x_in - side_p * 3.0, y_pk0)
                    pk_st.quadTo(x_in + side_p * (uw_px * 0.06 - 2.0), y_pk1 + 3.0, x_out, y_pk1 + 3.0)
                    canvas.drawPath(pk_st, stitch_p)

                # 2) Clean tonal leg side topstitch lines below hip seam
                y_j0 = (v0 + (v1 - v0) * 0.205) * S
                for sx_j in (u_px0 + uw_px * 0.088, u_px1 - uw_px * 0.088):
                    canvas.drawLine(sx_j, y_j0, sx_j, y_rec - 4.0, stitch_p)
        elif bottom_style in ("shorts", "skirt_short", "skirt_midi"):
            hem_frac = 0.46 if bottom_style in ("shorts", "skirt_short") else 0.72
            y_cut = (v0 + (v1 - v0) * hem_frac) * S
            canvas.drawRect(skia.Rect(qx0, y_cut, qx1, qy1), skia.Paint(Color=skia.ColorSetARGB(255, *limb_skin)))
            canvas.drawLine(
                qx0, y_cut, qx1, y_cut,
                skia.Paint(Color=skia.ColorSetARGB(140, *shade_rgb(pants_rgb, 0.48)), Style=skia.Paint.kStroke_Style, StrokeWidth=3.0, AntiAlias=True),
            )
            hem_sh_b = skia.GradientShader.MakeLinear(
                points=[skia.Point(0.0, y_cut), skia.Point(0.0, y_cut + 14.0)],
                colors=[_parse_color((20, 12, 10, 62)), _parse_color((20, 12, 10, 0))],
                positions=[0.0, 1.0],
            )
            canvas.drawRect(skia.Rect(qx0, y_cut, qx1, y_cut + 14.0), skia.Paint(Shader=hem_sh_b, AntiAlias=True))

        # Dark under-cuff recess strictly inside the tucked cuff underside
        c_dark = shade_rgb(limb_skin if bottom_style in ("shorts", "skirt_short", "skirt_midi") else pants_rgb, 0.42)
        canvas.drawRect(skia.Rect(qx0, y_rec, qx1, qy1), skia.Paint(Color=skia.ColorSetARGB(255, *c_dark)))
        canvas.restore()

    # ── 3. Sculpted Shoe Upper UV Quadrant ([0.04..0.46, 0.54..0.96]) ──
    su0, sv0, su1, sv1 = UV_LEGS_SHOE
    qx0, qy0 = max(0.0, su0 * S - 36.0), max(0.0, sv0 * S - 36.0)
    qx1, qy1 = min(S, su1 * S + 36.0), min(S, sv1 * S + 36.0)
    s_rect = skia.Rect(qx0, qy0, qx1, qy1)
    canvas.save()
    canvas.clipRect(s_rect)
    canvas.drawRect(s_rect, skia.Paint(Color=skia.ColorSetARGB(255, *shoe_rgb)))
    lum_s = rgb_luminance(shoe_rgb)

    sx0, sy0 = su0 * S, sv0 * S
    sw, sh = (su1 - su0) * S, (sv1 - sv0) * S

    def _uv_pt(theta_deg: float, s_prof: float) -> Tuple[float, float]:
        th_r = math.radians(theta_deg)
        u_n, v_n = _shoe_uv_norm(math.sin(th_r), math.cos(th_r), s_prof)
        return (sx0 + sw * u_n, sy0 + sh * v_n)

    def _uv_path(samples: Sequence[Tuple[float, float]], close: bool = False) -> skia.Path:
        pts = [_uv_pt(th, sp_v) for th, sp_v in samples]
        path = skia.Path()
        path.moveTo(pts[0][0], pts[0][1])
        for px, py in pts[1:]:
            path.lineTo(px, py)
        if close:
            path.close()
        return path

    if is_dress_shoe:
        # Executive dress shoe / boot / heel: burnished leather sheen, recessed throat, metallic eyelets, crisp laces
        is_brown = (shoe_rgb[0] > shoe_rgb[2] + 12)

        heel_c = _uv_pt(180.0, 0.55)
        heel_g = skia.GradientShader.MakeRadial(
            center=skia.Point(*heel_c), radius=sw * 0.24,
            colors=[_parse_color((255, 246, 236, 28)), _parse_color((0, 0, 0, 0))],
            positions=[0.0, 1.0],
        )
        canvas.drawCircle(heel_c[0], heel_c[1], sw * 0.24, skia.Paint(Shader=heel_g, AntiAlias=True))

        toe_c = _uv_pt(0.0, 0.90)
        toe_g = skia.GradientShader.MakeRadial(
            center=skia.Point(*toe_c), radius=sw * 0.34,
            colors=[_parse_color((255, 248, 238, 46 if lum_s < 80 else 52)), _parse_color((255, 250, 242, 0))],
            positions=[0.0, 1.0],
        )
        canvas.drawCircle(toe_c[0], toe_c[1], sw * 0.34, skia.Paint(Shader=toe_g, AntiAlias=True))

        # Soft recessed Oxford throat + 4 metallic eyelet pairs + 4 gently arched instep laces
        t_pts = [(-22.0 + 44.0 * (i / 12.0), 0.08 - 0.030 * (1.0 - (i / 6.0 - 1.0) ** 2)) for i in range(13)]
        t_pts += [(22.0 - 2.0 * (i / 6.0), 0.08 + 0.44 * (i / 6.0)) for i in range(1, 7)]
        t_pts += [(20.0 - 40.0 * (i / 12.0), 0.52 - 0.032 * (1.0 - (i / 6.0 - 1.0) ** 2)) for i in range(1, 13)]
        t_pts += [(-20.0 - 2.0 * (i / 6.0), 0.52 - 0.44 * (i / 6.0)) for i in range(1, 6)]
        canvas.drawPath(_uv_path(t_pts, close=True), skia.Paint(Color=_parse_color((6, 8, 14, 115)), AntiAlias=True))

        lace_col = (212, 174, 132, 235) if is_brown else (196, 204, 218, 230)
        eyelet_col = (205, 176, 128, 220) if is_brown else (188, 196, 210, 210)
        lace_sh_p = skia.Paint(Color=_parse_color((4, 6, 12, 95)), Style=skia.Paint.kStroke_Style, StrokeWidth=6.2, StrokeCap=skia.Paint.kRound_Cap, StrokeJoin=skia.Paint.kRound_Join, AntiAlias=True)
        lace_p = skia.Paint(Color=_parse_color(lace_col), Style=skia.Paint.kStroke_Style, StrokeWidth=4.4, StrokeCap=skia.Paint.kRound_Cap, StrokeJoin=skia.Paint.kRound_Join, AntiAlias=True)
        eyelet_p = skia.Paint(Color=_parse_color(eyelet_col), AntiAlias=True)
        for s_row in (0.14, 0.24, 0.34, 0.44):
            for sgn_s in (-1.0, 1.0):
                ex, ey = _uv_pt(sgn_s * 24.5, s_row)
                canvas.drawCircle(ex, ey, 3.8, eyelet_p)
            l_samples = [
                (22.5 * (i / 8.0 - 1.0), s_row - 0.026 * (1.0 - (i / 8.0 - 1.0) ** 2))
                for i in range(17)
            ]
            lp = _uv_path(l_samples)
            canvas.drawPath(lp, lace_sh_p)
            canvas.drawPath(lp, lace_p)
    else:
        # Authentic court sneaker: smoothly swept dual sidewall stripes + tongue + 4 level laces (no thin vamp lines)
        shirt_rgb = tuple(int(c) for c in getattr(cfg, "shirt_color", (50, 100, 200))[:3]) if cfg else (50, 100, 200)
        dr = math.hypot(shirt_rgb[0] - shoe_rgb[0], math.hypot(shirt_rgb[1] - shoe_rgb[1], shirt_rgb[2] - shoe_rgb[2]))
        if lum_s > 135:
            stripe_main = (28, 34, 48, 255)
            stripe_sec = (*shirt_rgb, 255) if (dr > 85.0 and rgb_luminance(shirt_rgb) < 160) else (28, 34, 48, 255)
            stripe_edge = (255, 255, 255, 130)
        else:
            stripe_main = (248, 250, 254, 255)
            stripe_sec = (*shirt_rgb, 255) if (dr > 85.0 and rgb_luminance(shirt_rgb) > 65) else (248, 250, 254, 255)
            stripe_edge = (14, 18, 28, 90)
        for sgn_s in (-1.0, 1.0):
            for th0, th1, th2, sp0, sp1, sp2, str_w, sc_col in (
                (122.0, 96.0, 70.0, 0.28, 0.56, 0.87, 9.0, stripe_main),
                (116.0, 90.0, 66.0, 0.41, 0.69, 0.94, 7.6, stripe_sec),
            ):
                s_samples = []
                for i in range(25):
                    t = i / 24.0
                    th = sgn_s * ((1 - t) * (1 - t) * th0 + 2 * (1 - t) * t * th1 + t * t * th2)
                    sp_v = (1 - t) * (1 - t) * sp0 + 2 * (1 - t) * t * sp1 + t * t * sp2
                    s_samples.append((th, sp_v))
                sp = _uv_path(s_samples)
                canvas.drawPath(sp, skia.Paint(Color=_parse_color(stripe_edge), Style=skia.Paint.kStroke_Style, StrokeWidth=str_w + 2.6, StrokeCap=skia.Paint.kRound_Cap, StrokeJoin=skia.Paint.kRound_Join, AntiAlias=True))
                canvas.drawPath(sp, skia.Paint(Color=_parse_color(sc_col), Style=skia.Paint.kStroke_Style, StrokeWidth=str_w, StrokeCap=skia.Paint.kRound_Cap, StrokeJoin=skia.Paint.kRound_Join, AntiAlias=True))

        # Recessed tongue / eyestay + 4 gently arched athletic laces
        t_pts = [(-24.0 + 48.0 * (i / 12.0), 0.08 - 0.030 * (1.0 - (i / 6.0 - 1.0) ** 2)) for i in range(13)]
        t_pts += [(24.0 - 2.0 * (i / 6.0), 0.08 + 0.44 * (i / 6.0)) for i in range(1, 7)]
        t_pts += [(22.0 - 44.0 * (i / 12.0), 0.52 - 0.032 * (1.0 - (i / 6.0 - 1.0) ** 2)) for i in range(1, 13)]
        t_pts += [(-22.0 - 2.0 * (i / 6.0), 0.52 - 0.44 * (i / 6.0)) for i in range(1, 6)]
        tongue_fill = (20, 24, 34, 85) if lum_s > 135 else (10, 12, 18, 76)
        canvas.drawPath(_uv_path(t_pts, close=True), skia.Paint(Color=_parse_color(tongue_fill), AntiAlias=True))

        lace_c = (242, 245, 250, 255)
        lace_sh = (12, 16, 26, 85)
        lace_sh_p = skia.Paint(Color=_parse_color(lace_sh), Style=skia.Paint.kStroke_Style, StrokeWidth=7.0, StrokeCap=skia.Paint.kRound_Cap, StrokeJoin=skia.Paint.kRound_Join, AntiAlias=True)
        lace_p = skia.Paint(Color=_parse_color(lace_c), Style=skia.Paint.kStroke_Style, StrokeWidth=5.0, StrokeCap=skia.Paint.kRound_Cap, StrokeJoin=skia.Paint.kRound_Join, AntiAlias=True)
        for s_row in (0.14, 0.24, 0.34, 0.44):
            l_samples = [
                (23.5 * (i / 8.0 - 1.0), s_row - 0.026 * (1.0 - (i / 8.0 - 1.0) ** 2))
                for i in range(17)
            ]
            lp = _uv_path(l_samples)
            canvas.drawPath(lp, lace_sh_p)
            canvas.drawPath(lp, lace_p)
    canvas.restore()

    # ── 4. Sole & Welt UV Quadrant ([0.54..0.96, 0.54..0.96]) ──
    mu0, mv0, mu1, mv1 = UV_LEGS_SOLE
    qx0, qy0 = max(0.0, mu0 * S - 36.0), max(0.0, mv0 * S - 36.0)
    qx1, qy1 = min(S, mu1 * S + 36.0), min(S, mv1 * S + 36.0)
    m_rect = skia.Rect(qx0, qy0, qx1, qy1)
    canvas.save()
    canvas.clipRect(m_rect)
    my0, mh = mv0 * S, (mv1 - mv0) * S
    if is_dress:
        # Stacked Chestnut/Cognac Goodyear welt & dark outsole with crisp welt stitching
        is_brown = (shoe_rgb[0] > shoe_rgb[2] + 12)
        welt_c = (132, 86, 52) if is_brown else (106, 74, 52)
        tread_c = (20, 22, 30)
        canvas.drawRect(m_rect, skia.Paint(Color=skia.ColorSetARGB(255, *welt_c)))
        welt_st_col = (236, 198, 152) if is_brown else (222, 194, 158)
        canvas.drawLine(
            qx0, my0 + mh * 0.36, qx1, my0 + mh * 0.36,
            skia.Paint(
                Color=skia.ColorSetARGB(215, *welt_st_col),
                Style=skia.Paint.kStroke_Style,
                StrokeWidth=4.2,
                PathEffect=skia.DashPathEffect.Make([14.0, 10.0], 0.0),
                AntiAlias=True,
            ),
        )
        canvas.drawLine(
            qx0, my0 + mh * 0.56, qx1, my0 + mh * 0.56,
            skia.Paint(Color=skia.ColorSetARGB(155, 28, 18, 12), Style=skia.Paint.kStroke_Style, StrokeWidth=3.5, AntiAlias=True),
        )
        canvas.drawRect(skia.Rect(qx0, my0 + mh * 0.60, qx1, qy1), skia.Paint(Color=skia.ColorSetARGB(255, *tread_c)))
    else:
        # Crisp off-white athletic midsole sidewall + dark racing groove stripe + dark tread base
        mid_c = (238, 241, 247) if lum_s < 175 else (216, 220, 228)
        tread_c = (40, 44, 54)
        canvas.drawRect(m_rect, skia.Paint(Color=skia.ColorSetARGB(255, *mid_c)))
        canvas.drawLine(
            qx0, my0 + mh * 0.30, qx1, my0 + mh * 0.30,
            skia.Paint(Color=skia.ColorSetARGB(150, 44, 50, 64), Style=skia.Paint.kStroke_Style, StrokeWidth=4.5, AntiAlias=True),
        )
        canvas.drawRect(skia.Rect(qx0, my0 + mh * 0.68, qx1, qy1), skia.Paint(Color=skia.ColorSetARGB(255, *tread_c)))
    canvas.restore()


def build_connected_legs(
    config: Any, scale_factor: float = 100.0, subdiv_levels: int = 2,
) -> ConnectedLegsData:
    """Builds closed watertight 3D legs + sculpted shoes aligned to 2.5D rig hip & ankle coords."""
    rest = _compute_rest_skeleton(scale_factor, config, a_pose_deg=42.0)
    bp = config.get_body_params() if hasattr(config, "get_body_params") else {
        "torso_w": 1.0, "torso_h": 1.0, "head_scale": 1.0, "arm_len": 1.0, "leg_len": 1.0, "limb_thick": 1.0,
    }
    tw_2d = 0.58 * float(scale_factor) * float(bp.get("torso_w", 1.0))
    th = float(rest.torso_h)
    is_child = getattr(config, "character_id", "") == "child" or getattr(config, "body_type", BodyType.AVERAGE) == BodyType.CHILD
    shirt_style = getattr(config, "shirt_style", ShirtStyle.T_SHIRT)
    is_dress = shirt_style in (ShirtStyle.SUIT, ShirtStyle.DRESS_SHIRT)
    _, _, sh_x_2d, _, _, _, _, _ = _get_shoulder_specs(tw_2d, th, 0.0, config)
    td_base = max(tw_2d * 0.34, th * 0.23)
    _, _, _, hw_hem_e, hem_turn_e, _, _, _, _, tdf_hem_e, tdb_hem_e, _ = _compute_torso_profile_envelope(
        config, sh_x_2d, td_base, cc_t=1.055,
    )
    # Mathematically couple femur hip spacing `hip_x` directly to shoulder-matched pelvis width so
    # legs always align realistically underneath the hips with a natural V-inseam (never splayed stovepipes!)
    hw_hem_eff = hw_hem_e * hem_turn_e
    hw_pelvis_ref = hw_hem_eff * 0.945
    hip_x = hw_pelvis_ref * (0.502 if is_child else 0.495)
    hip_y = -th * 0.44

    for is_l, t_k, s_k, f_k in (
        (True, "thigh_L", "shin_L", "foot_L"),
        (False, "thigh_R", "shin_R", "foot_R"),
    ):
        sx = -1.0 if is_l else 1.0
        hp = np.array([sx * hip_x, hip_y, 0.0], dtype=np.float32)
        kp = hp + np.array([0.0, -rest.uleg_len, 0.0], dtype=np.float32)
        ap = kp + np.array([0.0, -rest.lleg_len, 0.0], dtype=np.float32)
        rest.bone_heads[BONE_INDEX[t_k]] = hp
        rest.bone_dirs[BONE_INDEX[t_k]] = (0.0, -1.0, 0.0)
        rest.bone_heads[BONE_INDEX[s_k]] = kp
        rest.bone_dirs[BONE_INDEX[s_k]] = (0.0, -1.0, 0.0)
        rest.bone_heads[BONE_INDEX[f_k]] = ap
        rest.bone_dirs[BONE_INDEX[f_k]] = (0.0, 0.0, 1.0)

    builder = _QuadCageBuilder()
    hem_raise = min(float(rest.lleg_len) * 0.15, float(rest.leg_r) * 0.38)
    ap_y_l = float(rest.bone_heads[BONE_INDEX["foot_L"]][1])
    hem_y_bot = ap_y_l + hem_raise

    portal_l, portal_r, ang_l, ang_r = _build_pelvis_and_leg_portals(
        builder, rest, hip_x=hip_x,
        hw_hem_env=hw_hem_e * hem_turn_e,
        tdf_hem_env=tdf_hem_e * hem_turn_e,
        tdb_hem_env=tdb_hem_e * hem_turn_e,
        hem_y_bot=hem_y_bot, ap_y=ap_y_l,
    )
    _build_single_leg_and_shoe(builder, rest, is_left=True, is_dress=is_dress, portal_ring=portal_l, ang_16=ang_l)
    _build_single_leg_and_shoe(builder, rest, is_left=False, is_dress=is_dress, portal_ring=portal_r, ang_16=ang_r)
    mesh = _compile_quad_manifold_data(builder, rest, subdiv_levels=subdiv_levels, smooth_interior_uvs=True)

    # Precompute thigh & shin rest radii along bone axes for DQS cylindrical volume protection
    b0_arr = mesh.bone_ids[:, 0]
    t_idx_l, t_side_l, t_r_l = [], [], []
    s_idx_l, s_side_l, s_r_l = [], [], []
    for s_id, (t_b, s_b, f_b) in (
        (0, (BONE_INDEX["thigh_L"], BONE_INDEX["shin_L"], BONE_INDEX["foot_L"])),
        (1, (BONE_INDEX["thigh_R"], BONE_INDEX["shin_R"], BONE_INDEX["foot_R"])),
    ):
        hp_s = rest.bone_heads[t_b]
        kp_s = rest.bone_heads[s_b]
        ap_s = rest.bone_heads[f_b]

        ax_t = kp_s - hp_s
        l2_t = max(1e-5, float(np.dot(ax_t, ax_t)))
        cand_t = np.nonzero(b0_arr == t_b)[0]
        if cand_t.size > 0:
            vecs = mesh.sim_verts[cand_t] - hp_s
            ts = (vecs @ ax_t) / l2_t
            keep = (ts >= 0.15) & (ts <= 0.90)
            sel = cand_t[keep].astype(np.int32)
            if sel.size > 0:
                proj = hp_s + np.outer(ts[keep], ax_t)
                rads = np.linalg.norm(mesh.sim_verts[sel] - proj, axis=1).astype(np.float32)
                t_idx_l.append(sel)
                t_side_l.append(np.full(sel.shape[0], s_id, dtype=np.int32))
                t_r_l.append(rads)

        ax_s = ap_s - kp_s
        l2_s = max(1e-5, float(np.dot(ax_s, ax_s)))
        max_ts = max(0.2, 1.0 - hem_raise / max(1e-4, float(rest.lleg_len)) - 0.04)
        cand_s = np.nonzero(b0_arr == s_b)[0]
        if cand_s.size > 0:
            vecs = mesh.sim_verts[cand_s] - kp_s
            ts = (vecs @ ax_s) / l2_s
            keep = (ts >= 0.08) & (ts <= max_ts)
            sel = cand_s[keep].astype(np.int32)
            if sel.size > 0:
                proj = kp_s + np.outer(ts[keep], ax_s)
                rads = np.linalg.norm(mesh.sim_verts[sel] - proj, axis=1).astype(np.float32)
                s_idx_l.append(sel)
                s_side_l.append(np.full(sel.shape[0], s_id, dtype=np.int32))
                s_r_l.append(rads)

    return ConnectedLegsData(
        mesh=mesh,
        hip_x=float(hip_x),
        hip_y=float(hip_y),
        hem_raise=float(hem_raise),
        is_dress_shoe=bool(is_dress),
        thigh_vol_idx=np.concatenate(t_idx_l) if t_idx_l else np.zeros(0, dtype=np.int32),
        thigh_vol_side=np.concatenate(t_side_l) if t_side_l else np.zeros(0, dtype=np.int32),
        thigh_vol_r=np.concatenate(t_r_l) if t_r_l else np.zeros(0, dtype=np.float32),
        shin_vol_idx=np.concatenate(s_idx_l) if s_idx_l else np.zeros(0, dtype=np.int32),
        shin_vol_side=np.concatenate(s_side_l) if s_side_l else np.zeros(0, dtype=np.int32),
        shin_vol_r=np.concatenate(s_r_l) if s_r_l else np.zeros(0, dtype=np.float32),
    )


def deform_connected_legs(
    legs_data: ConnectedLegsData, rig: Any,
) -> Tuple[np.ndarray, np.ndarray]:
    """Runs DQS + thigh/shin cylindrical volume protection and returns `(ren_verts, ren_normals)`."""
    from ._skinning_3d import (
        compute_normals_numba,
        enforce_arm_volume_numba,
        evaluate_pose_dq_3d,
        skin_dqs_numba,
    )

    m_data = legs_data.mesh
    rp = m_data.rest_pose
    dq_r, dq_d, _, _, _ = evaluate_pose_dq_3d(rig, rp, tilt_wrist_bone=False)
    s_verts = skin_dqs_numba(m_data.sim_verts, m_data.bone_ids, m_data.bone_weights, dq_r, dq_d)

    anchors = np.array([
        rp.bone_heads[BONE_INDEX["thigh_L"]],
        rp.bone_heads[BONE_INDEX["shin_L"]],
        rp.bone_heads[BONE_INDEX["foot_L"]],
        rp.bone_heads[BONE_INDEX["thigh_R"]],
        rp.bone_heads[BONE_INDEX["shin_R"]],
        rp.bone_heads[BONE_INDEX["foot_R"]],
    ], dtype=np.float32)
    a_bids = np.array([
        [BONE_INDEX["thigh_L"], 0, 0, 0],
        [BONE_INDEX["shin_L"], 0, 0, 0],
        [BONE_INDEX["foot_L"], 0, 0, 0],
        [BONE_INDEX["thigh_R"], 0, 0, 0],
        [BONE_INDEX["shin_R"], 0, 0, 0],
        [BONE_INDEX["foot_R"], 0, 0, 0],
    ], dtype=np.int32)
    a_bw = np.zeros((6, 4), dtype=np.float32)
    a_bw[:, 0] = 1.0
    posed_pts = skin_dqs_numba(anchors, a_bids, a_bw, dq_r, dq_d)

    if len(legs_data.thigh_vol_idx) > 0:
        s_verts = enforce_arm_volume_numba(
            s_verts, legs_data.thigh_vol_idx, legs_data.thigh_vol_side, legs_data.thigh_vol_r,
            posed_pts[0], posed_pts[1], posed_pts[3], posed_pts[4], 0.96, 0.06, 0.18, 0.70, 0.88,
        )
    if len(legs_data.shin_vol_idx) > 0:
        s_verts = enforce_arm_volume_numba(
            s_verts, legs_data.shin_vol_idx, legs_data.shin_vol_side, legs_data.shin_vol_r,
            posed_pts[1], posed_pts[2], posed_pts[4], posed_pts[5], 0.96, 0.10, 0.24, 1.04, 1.04,
        )
    s_norms = compute_normals_numba(s_verts, m_data.sim_tris)
    ren_idx = m_data.render_sim_idx
    return s_verts[ren_idx], s_norms[ren_idx]


__all__ = [
    "ConnectedLegsData",
    "UV_LEGS_PANTS_B",
    "UV_LEGS_PANTS_F",
    "UV_LEGS_SHOE",
    "UV_LEGS_SOLE",
    "build_connected_legs",
    "deform_connected_legs",
    "draw_legs_3d_atlas",
]
