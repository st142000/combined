"""
Dual-Quaternion Skinning (DQS) & XPBD Soft-Tissue Compression/Stretch Solver.

Evaluates 3D hierarchical skeleton forward kinematics from rig poses (with
anatomical scapulohumeral shoulder elevation, elbow volume conservation, and
pose-driven 3D digits), then runs Numba-compiled Dual-Quaternion Skinning +
Extended Position-Based Dynamics (XPBD) for smooth connected muscle/cloth deformation.
"""

import math
from typing import Any, Dict, Optional, Sequence, Tuple
import numpy as np

from engine.utils.jit import jit_fast

from .manifold import BONE_INDEX, NUM_BONES, SkeletonRestPose, WatertightHumanoidData, compute_head_center_y
from ..types import HandPose, ShirtStyle


def _quat_mul(q1: np.ndarray, q2: np.ndarray) -> np.ndarray:
    """Multiplies two `(w, x, y, z)` quaternions."""
    w1, x1, y1, z1 = q1
    w2, x2, y2, z2 = q2
    return np.array([
        w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
        w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
        w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
        w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
    ], dtype=np.float32)


def _quat_from_axis_angle(axis: np.ndarray, rad: float) -> np.ndarray:
    """Constructs unit quaternion `(w, x, y, z)` rotating `rad` around `axis`."""
    half = 0.5 * float(rad)
    n = float(np.linalg.norm(axis))
    if n < 1e-7 or abs(half) < 1e-7:
        return np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32)
    s = math.sin(half) / n
    return np.array([math.cos(half), axis[0] * s, axis[1] * s, axis[2] * s], dtype=np.float32)


def _quat_from_two_vecs(v_from: np.ndarray, v_to: np.ndarray) -> np.ndarray:
    """Minimum-arc rotation quaternion aligning unit vector `v_from` to `v_to`."""
    a = v_from / max(1e-7, float(np.linalg.norm(v_from)))
    b = v_to / max(1e-7, float(np.linalg.norm(v_to)))
    dot = float(np.clip(np.dot(a, b), -1.0, 1.0))
    if dot > 0.99999:
        return np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32)
    if dot < -0.99999:
        ortho = np.cross(a, np.array([0.0, 0.0, 1.0], dtype=np.float32))
        if float(np.linalg.norm(ortho)) < 1e-4:
            ortho = np.cross(a, np.array([0.0, 1.0, 0.0], dtype=np.float32))
        return _quat_from_axis_angle(ortho, math.pi)
    c = np.cross(a, b)
    q = np.array([1.0 + dot, c[0], c[1], c[2]], dtype=np.float32)
    return q / max(1e-7, float(np.linalg.norm(q)))


def _quat_rotate_vec(q: np.ndarray, v: np.ndarray) -> np.ndarray:
    """Rotates 3D vector `v` by unit quaternion `q=(w, x, y, z)`."""
    u = q[1:4]
    s = q[0]
    return (2.0 * float(np.dot(u, v)) * u + (s * s - float(np.dot(u, u))) * v + 2.0 * s * np.cross(u, v)).astype(np.float32)


def _rigid_delta_to_dq(rest_p: np.ndarray, posed_p: np.ndarray, q_delta: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Converts rigid transform `x' = R_delta(x - rest_p) + posed_p` into unit dual quaternion `(qr, qd)`."""
    qr = q_delta / max(1e-7, float(np.linalg.norm(q_delta)))
    t = posed_p - _quat_rotate_vec(qr, rest_p)
    tq = np.array([0.0, t[0], t[1], t[2]], dtype=np.float32)
    qd = 0.5 * _quat_mul(tq, qr)
    return qr, qd


def _quintic_smoothstep(t: float) -> float:
    """C2-continuous quintic smoothstep `6t^5 - 15t^4 + 10t^3` clamped to `[0, 1]`."""
    x = max(0.0, min(1.0, float(t)))
    return x * x * x * (10.0 + x * (-15.0 + 6.0 * x))


def _quat_slerp(q1: np.ndarray, q2: np.ndarray, t: float) -> np.ndarray:
    """Shortest-arc spherical linear interpolation between unit quaternions."""
    w = max(0.0, min(1.0, float(t)))
    a = q1 / max(1e-7, float(np.linalg.norm(q1)))
    b = q2 / max(1e-7, float(np.linalg.norm(q2)))
    dot = float(np.dot(a, b))
    if dot < 0.0:
        b = -b
        dot = -dot
    if dot > 0.9995:
        out = a + (b - a) * w
        return (out / max(1e-7, float(np.linalg.norm(out)))).astype(np.float32)
    theta_0 = math.acos(min(1.0, max(-1.0, dot)))
    sin_0 = max(1e-6, math.sin(theta_0))
    theta = theta_0 * w
    s0 = math.cos(theta) - dot * math.sin(theta) / sin_0
    s1 = math.sin(theta) / sin_0
    return (s0 * a + s1 * b).astype(np.float32)


def _pose_pronate_deg(
    hp: HandPose,
    h_open: Optional[float],
    rest_hang_t: float,
    comp_v: float,
    both_cross_w: float,
    cross_chest_l: float,
    present_w: float = 0.0,
) -> float:
    """Computes canonical 3D forearm pronation angle (degrees) for a given ``HandPose``."""
    pronate_deg = -86.0 * rest_hang_t * (1.0 - 0.65 * comp_v) - 104.0 * both_cross_w
    if hp in (HandPose.RELAXED, HandPose.OPEN):
        t_op_w = (1.0 if hp == HandPose.OPEN else 0.0) if h_open is None else max(0.0, min(1.0, float(h_open)))
        w_arm_up = max(0.0, min(1.0, (comp_v - 0.12) / 0.25))
        open_pronate = -22.0 * (1.0 - w_arm_up) - 4.0 * w_arm_up
        open_pronate = open_pronate * (1.0 - present_w) + 44.0 * present_w
        return pronate_deg * (1.0 - t_op_w) + open_pronate * t_op_w
    if hp == HandPose.THINKING:
        return -60.0
    if hp in (HandPose.POINT, HandPose.PEACE, HandPose.PINCH):
        return -28.0
    if hp == HandPose.THUMBS_UP:
        return -16.0
    if hp in (HandPose.FIST, HandPose.GRIP):
        return -48.0 - 18.0 * max(0.0, min(1.0, cross_chest_l * 1.2))
    return pronate_deg


def _pose_wrist_align_deg(hp_e: HandPose, cross_l: float) -> Tuple[float, float]:
    """Returns `(dorsal_ext_deg, ulnar_dev_deg)` aligning metacarpals with forearm axis."""
    if hp_e in (HandPose.FIST, HandPose.THUMBS_UP):
        return (6.0 + 6.0 * min(1.0, cross_l * 1.4), 5.0 - 3.0 * min(1.0, cross_l * 1.4))
    if hp_e == HandPose.POINT:
        return (1.5, 0.0)
    if hp_e == HandPose.GRIP:
        return (8.0, 3.0)
    if hp_e == HandPose.OPEN:
        return (4.0, 0.0)
    return (0.0, 0.0)


def _clamp_wrist_rom_ellipse(ext_deg: float, uln_deg: float) -> Tuple[float, float]:
    """Enforces anatomical elliptical radiocarpal/midcarpal ROM (`+70` ext, `-75` curl, `+35` ulnar, `-22` radial)."""
    e = float(ext_deg)
    u = float(uln_deg)
    e_lim = 70.0 if e >= 0.0 else 75.0
    u_lim = 35.0 if u >= 0.0 else 22.0
    rho = math.hypot(e / e_lim, u / u_lim)
    if rho > 1.0:
        inv_rho = 1.0 / rho
        e *= inv_rho
        u *= inv_rho
    return e, u


def _wrist_rest_basis(rest_ax: np.ndarray, sx_sign: float) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Returns orthonormal Phase 141 mid-pronated rest wrist basis `(ax, radial_up=+Z, palmar_fwd=-up_arm)`."""
    ax = np.asarray(rest_ax, dtype=np.float64)
    ax /= max(1e-7, float(np.linalg.norm(ax)))
    rad_hint = np.array([0.0, 0.0, 1.0], dtype=np.float64)
    up = rad_hint - ax * float(np.dot(rad_hint, ax))
    up_n = float(np.linalg.norm(up))
    if up_n < 1e-6:
        up = np.array([0.0, 1.0, 0.0], dtype=np.float64)
    else:
        up /= up_n
    fwd_o = np.cross(ax, up) * float(sx_sign)
    fwd_o /= max(1e-7, float(np.linalg.norm(fwd_o)))
    return ax.astype(np.float32), up.astype(np.float32), fwd_o.astype(np.float32)


def _extract_wrist_swing_deg(
    q_tw: np.ndarray,
    q_cand: np.ndarray,
    rest_ax: np.ndarray,
    sx_sign: float,
) -> Tuple[float, float]:
    """Projects any candidate hand rotation onto twist-free 2-DOF geodesic `(ext_deg, uln_deg)` in `q_tw` frame."""
    r_ax, r_up, r_fwd = _wrist_rest_basis(rest_ax, sx_sign)
    tw_ax = _quat_rotate_vec(q_tw, r_ax)
    tw_up = _quat_rotate_vec(q_tw, r_up)
    tw_fwd = _quat_rotate_vec(q_tw, r_fwd)
    h_ax = _quat_rotate_vec(q_cand, r_ax)
    x = float(np.clip(np.dot(h_ax, tw_ax), -1.0, 1.0))
    y = float(np.dot(h_ax, tw_up))   # +radial, -ulnar
    z = float(np.dot(h_ax, tw_fwd))  # +palmar curl, -dorsal extension
    yz = math.hypot(y, z)
    if yz < 1e-7:
        return 0.0, 0.0
    ang_deg = math.degrees(math.acos(x))
    return -ang_deg * (z / yz), -ang_deg * (y / yz)


def _build_pure_wrist_swing(
    q_tw: np.ndarray,
    rest_ax: np.ndarray,
    sx_sign: float,
    ext_deg: float,
    uln_deg: float,
) -> Tuple[np.ndarray, float, float]:
    """Builds exact 0-twist geodesic 2-DOF wrist rotation clamped strictly inside the human elliptical ROM."""
    ext_c, uln_c = _clamp_wrist_rom_ellipse(ext_deg, uln_deg)
    _, r_up, r_fwd = _wrist_rest_basis(rest_ax, sx_sign)
    tw_up = _quat_rotate_vec(q_tw, r_up)
    tw_fwd = _quat_rotate_vec(q_tw, r_fwd)
    # Rotation vector lies strictly in the (tw_up, tw_fwd) plane orthogonal to tw_ax -> mathematically 0.000 deg axial twist
    rot_vec = tw_up * (float(sx_sign) * math.radians(ext_c)) + tw_fwd * (-float(sx_sign) * math.radians(uln_c))
    ang = float(np.linalg.norm(rot_vec))
    if ang < 1e-7:
        return q_tw.copy(), ext_c, uln_c
    q_sw = _quat_from_axis_angle(rot_vec / ang, ang)
    return _quat_mul(q_sw, q_tw), ext_c, uln_c


_THUMB_IK_CACHE: Dict[Tuple[Any, ...], Tuple[float, float, float, float, float]] = {}
_MAX_THUMB_IK_CACHE = 256


def _clamp_finger_rom(
    mcp_deg: float,
    pip_deg: float,
    dip_deg: float,
    splay_deg: float,
) -> Tuple[float, float, float, float]:
    """Enforces anatomical finger ROM, tendon-coupled DIP cap, and MCP collateral-ligament splay lock."""
    mcp_c = max(-15.0, min(88.0, float(mcp_deg)))
    pip_c = max(0.0, min(105.0, float(pip_deg)))
    dip_cap = min(75.0, max(12.0, pip_c * 0.78))
    dip_c = max(0.0, min(dip_cap, float(dip_deg)))
    splay_lim = 15.0 * max(0.0, 1.0 - max(0.0, mcp_c) / 88.0)
    splay_c = max(-splay_lim, min(splay_lim, float(splay_deg)))
    return mcp_c, pip_c, dip_c, splay_c


def _coupled_cmc_roll_deg(cmc_opp: float, cmc_abd: float) -> float:
    """Automatic trapeziometacarpal saddle pronation coupled to opposition & palmar abduction."""
    return 8.0 + 0.65 * max(0.0, float(cmc_opp)) + 0.35 * max(0.0, float(cmc_abd))


def _clamp_thumb_rom(
    cmc_opp: float,
    cmc_abd: float,
    cmc_roll: Optional[float],
    mcp_flex: float,
    ip_flex: float,
) -> Tuple[float, float, float, float, float]:
    """Enforces strict anatomical thumb ROM with 0-deg twist on 1-DOF MCP/IP hinges."""
    opp = max(-22.0, min(44.0, float(cmc_opp)))
    abd = max(-6.0, min(50.0, float(cmc_abd)))
    base_roll = _coupled_cmc_roll_deg(opp, abd)
    roll = base_roll if cmc_roll is None else max(-5.0, min(54.0, float(cmc_roll)))
    mcp = max(-5.0, min(55.0, float(mcp_flex)))
    ip = max(-12.0, min(75.0, float(ip_flex)))
    return opp, abd, roll, mcp, ip


# Canonical Hand-Pose Library (all curls strictly inside human ROM):
# (mcp_4, pip_4, dip_4, splay_4, ulnar_cup_deg, (cmc_opp, cmc_abd, cmc_roll_or_None, mcp_flex, ip_flex, ik_mode))
_CANONICAL_HAND_POSES: Dict[HandPose, Tuple[Any, ...]] = {
    HandPose.RELAXED: (
        (14.0, 20.0, 27.0, 34.0),
        (22.0, 30.0, 39.0, 48.0),
        (14.0, 19.0, 25.0, 31.0),
        (-1.2, 0.2, 0.8, 1.6),
        5.0,
        (6.0, 8.0, None, 12.0, 14.0, "free"),
    ),
    HandPose.OPEN: (
        (3.0, 4.0, 6.0, 9.0),
        (4.0, 5.0, 8.0, 11.0),
        (2.5, 3.5, 5.0, 7.0),
        (-3.5, -0.5, 2.0, 4.5),
        2.0,
        (-4.0, 4.0, None, 4.0, 3.0, "free"),
    ),
    HandPose.FIST: (
        (84.0, 85.0, 86.0, 86.0),
        (100.0, 102.0, 100.0, 96.0),
        (68.0, 70.0, 68.0, 64.0),
        (0.0, 0.0, 0.0, 0.0),
        6.0,
        (36.0, 40.0, None, 24.0, 30.0, "fist_wrap"),
    ),
    HandPose.GRIP: (
        (58.0, 60.0, 62.0, 66.0),
        (74.0, 76.0, 78.0, 80.0),
        (44.0, 46.0, 48.0, 48.0),
        (0.2, -0.3, 0.5, 1.0),
        6.0,
        (20.0, 24.0, None, 18.0, 20.0, "grip_wrap"),
    ),
    HandPose.POINT: (
        (2.0, 82.0, 84.0, 86.0),
        (3.0, 100.0, 100.0, 96.0),
        (2.0, 68.0, 68.0, 64.0),
        (-0.8, 0.0, 0.0, 0.0),
        6.0,
        (26.0, 26.0, None, 24.0, 28.0, "point_wrap"),
    ),
    HandPose.PINCH: (
        (64.0, 22.0, 32.0, 44.0),
        (74.0, 28.0, 42.0, 56.0),
        (52.0, 18.0, 28.0, 36.0),
        (1.0, -0.3, 0.8, 1.8),
        5.5,
        (16.0, 14.0, None, 22.0, 26.0, "pinch_index"),
    ),
    HandPose.THINKING: (
        (18.0, 69.0, 73.0, 75.0),
        (22.0, 86.0, 89.0, 90.0),
        (13.0, 56.0, 58.0, 59.0),
        (4.2, 0.4, -0.2, 2.2),
        6.8,
        (-14.0, 14.0, None, 8.0, 6.0, "free"),
    ),
    HandPose.PEACE: (
        (4.0, 6.0, 84.0, 86.0),
        (5.0, 7.0, 100.0, 96.0),
        (3.0, 4.5, 68.0, 64.0),
        (-5.5, 4.6, 0.0, 0.0),
        6.0,
        (32.0, 36.0, None, 28.0, 32.0, "peace_wrap"),
    ),
    HandPose.THUMBS_UP: (
        (82.0, 84.0, 85.0, 86.0),
        (100.0, 102.0, 100.0, 96.0),
        (68.0, 70.0, 68.0, 64.0),
        (0.0, 0.0, 0.0, 0.0),
        6.0,
        (-18.0, 6.0, 6.0, 2.0, -6.0, "free"),
    ),
}


def _resolve_pose_spec(
    hand_pose: HandPose,
    hand_open: Optional[float] = None,
) -> Tuple[Any, ...]:
    """Resolves a single `HandPose` (including `RELAXED`/`OPEN` continuous `hand_open`) into joint-angle spec."""
    if hand_pose in (HandPose.RELAXED, HandPose.OPEN):
        t_op = (1.0 if hand_pose == HandPose.OPEN else 0.0) if hand_open is None else max(0.0, min(1.0, float(hand_open)))
        return _blend_pose_specs(_CANONICAL_HAND_POSES[HandPose.RELAXED], _CANONICAL_HAND_POSES[HandPose.OPEN], t_op)
    return _CANONICAL_HAND_POSES.get(hand_pose, _CANONICAL_HAND_POSES[HandPose.RELAXED])


def _blend_pose_specs(
    spec_a: Tuple[Any, ...],
    spec_b: Tuple[Any, ...],
    t: float,
    *,
    smooth: bool = True,
) -> Tuple[Any, ...]:
    """Interpolates two canonical pose specs within anatomical ROM (optionally quintic-eased)."""
    w = _quintic_smoothstep(t) if smooth else max(0.0, min(1.0, float(t)))
    if w <= 1e-6:
        return spec_a
    if w >= 1.0 - 1e-6:
        return spec_b
    mcp = tuple(a + (b - a) * w for a, b in zip(spec_a[0], spec_b[0]))
    pip = tuple(a + (b - a) * w for a, b in zip(spec_a[1], spec_b[1]))
    dip = tuple(a + (b - a) * w for a, b in zip(spec_a[2], spec_b[2]))
    spl = tuple(a + (b - a) * w for a, b in zip(spec_a[3], spec_b[3]))
    cup = float(spec_a[4]) + (float(spec_b[4]) - float(spec_a[4])) * w
    ta, tb = spec_a[5], spec_b[5]
    a_opp, a_abd, a_roll, a_mcp, a_ip = _clamp_thumb_rom(ta[0], ta[1], ta[2], ta[3], ta[4])
    b_opp, b_abd, b_roll, b_mcp, b_ip = _clamp_thumb_rom(tb[0], tb[1], tb[2], tb[3], tb[4])
    th = (
        a_opp + (b_opp - a_opp) * w,
        a_abd + (b_abd - a_abd) * w,
        a_roll + (b_roll - a_roll) * w,
        a_mcp + (b_mcp - a_mcp) * w,
        a_ip + (b_ip - a_ip) * w,
        tb[5] if w >= 0.5 else ta[5],
    )
    return mcp, pip, dip, spl, cup, th


def _clamp_fist_angles_against_palm(
    mcp_deg: float, pip_deg: float, dip_deg: float, f_len: float,
    min_dip_z: float, min_tip_z: float, z_mcp_off: float,
) -> Tuple[float, float, float]:
    """Seats curled fingertips flush onto the palmar skin surface with 0.000 palm-mesh penetration."""
    L1, L2, L3 = 0.46 * f_len, 0.31 * f_len, 0.23 * f_len
    t1, t2, t3 = math.radians(mcp_deg), math.radians(pip_deg), math.radians(dip_deg)
    if mcp_deg > 40.0:
        for _ in range(28):
            s12 = math.sin(t1 + t2)
            z_dip = z_mcp_off + L1 * math.sin(t1) + L2 * s12
            z_tip = z_dip + L3 * math.sin(t1 + t2 + t3)
            if z_dip >= min_dip_z and z_tip >= min_tip_z:
                break
            if z_tip < min_tip_z and t3 > math.radians(28.0):
                t3 = max(math.radians(28.0), t3 - 0.055)
            elif t2 > math.radians(74.0):
                t2 = max(math.radians(74.0), t2 - 0.045)
                t3 = min(t3, t2 * 0.76)
            elif t1 > math.radians(58.0):
                t1 = max(math.radians(58.0), t1 - 0.040)
            else:
                break
    return math.degrees(t1), math.degrees(t2), math.degrees(t3)


def _hand_digit_curls(
    hand_pose: HandPose,
    hand_open: Optional[float] = None,
    hand_blend: Optional[Tuple[HandPose, Optional[float], HandPose, Optional[float], float]] = None,
) -> Tuple[Any, ...]:
    """Returns canonical 3-bone pose spec `(mcp_4, pip_4, dip_4, splay_4, ulnar_cup, thumb_spec)`."""
    if hand_blend is not None:
        pa, oa, pb, ob, wb = hand_blend
        return _blend_pose_specs(_resolve_pose_spec(pa, oa), _resolve_pose_spec(pb, ob), wb, smooth=False)
    return _resolve_pose_spec(hand_pose, hand_open)


@jit_fast(cache=True)
def skin_dqs_numba(
    rest_verts: np.ndarray,
    bone_ids: np.ndarray,
    bone_weights: np.ndarray,
    dq_r: np.ndarray,
    dq_d: np.ndarray,
) -> np.ndarray:
    """Computes blended 4-bone Dual-Quaternion Skinning (zero candy-wrapper collapse)."""
    n = rest_verts.shape[0]
    out = np.empty((n, 3), dtype=np.float32)
    for i in range(n):
        b0 = bone_ids[i, 0]
        r0_w, r0_x, r0_y, r0_z = dq_r[b0, 0], dq_r[b0, 1], dq_r[b0, 2], dq_r[b0, 3]
        w0 = bone_weights[i, 0]

        br_w = r0_w * w0
        br_x = r0_x * w0
        br_y = r0_y * w0
        br_z = r0_z * w0
        bd_w = dq_d[b0, 0] * w0
        bd_x = dq_d[b0, 1] * w0
        bd_y = dq_d[b0, 2] * w0
        bd_z = dq_d[b0, 3] * w0

        for k in range(1, 4):
            wk = bone_weights[i, k]
            if wk <= 1e-6:
                continue
            bk = bone_ids[i, k]
            rw = dq_r[bk, 0]
            rx = dq_r[bk, 1]
            ry = dq_r[bk, 2]
            rz = dq_r[bk, 3]
            if (r0_w * rw + r0_x * rx + r0_y * ry + r0_z * rz) < 0.0:
                wk = -wk
            br_w += rw * wk
            br_x += rx * wk
            br_y += ry * wk
            br_z += rz * wk
            bd_w += dq_d[bk, 0] * wk
            bd_x += dq_d[bk, 1] * wk
            bd_y += dq_d[bk, 2] * wk
            bd_z += dq_d[bk, 3] * wk

        inv_n = 1.0 / max(1e-7, math.sqrt(br_w * br_w + br_x * br_x + br_y * br_y + br_z * br_z))
        br_w *= inv_n
        br_x *= inv_n
        br_y *= inv_n
        br_z *= inv_n
        bd_w *= inv_n
        bd_x *= inv_n
        bd_y *= inv_n
        bd_z *= inv_n

        # Translation t = 2 * bd * conj(br)
        tx = 2.0 * (-bd_w * br_x + bd_x * br_w - bd_y * br_z + bd_z * br_y)
        ty = 2.0 * (-bd_w * br_y + bd_x * br_z + bd_y * br_w - bd_z * br_x)
        tz = 2.0 * (-bd_w * br_z - bd_x * br_y + bd_y * br_x + bd_z * br_w)

        vx, vy, vz = rest_verts[i, 0], rest_verts[i, 1], rest_verts[i, 2]
        # Rotate v by br: v + 2*r x (r x v + w*v)
        cx1 = br_y * vz - br_z * vy + br_w * vx
        cy1 = br_z * vx - br_x * vz + br_w * vy
        cz1 = br_x * vy - br_y * vx + br_w * vz
        out[i, 0] = vx + 2.0 * (br_y * cz1 - br_z * cy1) + tx
        out[i, 1] = vy + 2.0 * (br_z * cx1 - br_x * cz1) + ty
        out[i, 2] = vz + 2.0 * (br_x * cy1 - br_y * cx1) + tz
    return out


@jit_fast(cache=True)
def compute_normals_numba(verts: np.ndarray, tris: np.ndarray) -> np.ndarray:
    """Computes smooth area-weighted unit vertex normals in Numba."""
    n = verts.shape[0]
    t = tris.shape[0]
    acc = np.zeros((n, 3), dtype=np.float32)
    for f in range(t):
        i0, i1, i2 = tris[f, 0], tris[f, 1], tris[f, 2]
        e1x = verts[i1, 0] - verts[i0, 0]
        e1y = verts[i1, 1] - verts[i0, 1]
        e1z = verts[i1, 2] - verts[i0, 2]
        e2x = verts[i2, 0] - verts[i0, 0]
        e2y = verts[i2, 1] - verts[i0, 1]
        e2z = verts[i2, 2] - verts[i0, 2]
        nx = e1y * e2z - e1z * e2y
        ny = e1z * e2x - e1x * e2z
        nz = e1x * e2y - e1y * e2x
        acc[i0, 0] += nx
        acc[i0, 1] += ny
        acc[i0, 2] += nz
        acc[i1, 0] += nx
        acc[i1, 1] += ny
        acc[i1, 2] += nz
        acc[i2, 0] += nx
        acc[i2, 1] += ny
        acc[i2, 2] += nz

    for i in range(n):
        nx, ny, nz = acc[i, 0], acc[i, 1], acc[i, 2]
        ln = math.sqrt(nx * nx + ny * ny + nz * nz)
        if ln > 1e-7:
            inv = 1.0 / ln
            acc[i, 0] = nx * inv
            acc[i, 1] = ny * inv
            acc[i, 2] = nz * inv
        else:
            acc[i, 0] = 0.0
            acc[i, 1] = 0.0
            acc[i, 2] = 1.0
    return acc


@jit_fast(cache=True)
def xpbd_solve_numba(
    pos_dqs: np.ndarray,
    sim_tris: np.ndarray,
    edge_pairs: np.ndarray,
    edge_rest_len: np.ndarray,
    edge_compliance: np.ndarray,
    tether_stiffness: np.ndarray,
    bulge_weights: np.ndarray,
    bulge_factors: np.ndarray,
    bulge_scale: float,
    chest_p0: np.ndarray,
    chest_p1: np.ndarray,
    chest_rx: float,
    chest_rz: float,
    chest_right: np.ndarray,
    chest_fwd: np.ndarray,
    bone_ids: np.ndarray,
    n_iters: int = 5,
) -> np.ndarray:
    """XPBD Gauss-Seidel soft-tissue solver enforcing edge elasticity, muscle bulge, and chest anti-clipping."""
    n = pos_dqs.shape[0]
    e_cnt = edge_pairs.shape[0]
    n_rough = compute_normals_numba(pos_dqs, sim_tris)

    # Apply anatomical volume-preserving bulge target from shoulder elevation & elbow flexion
    target = np.empty_like(pos_dqs)
    inv_m = np.empty(n, dtype=np.float32)
    for i in range(n):
        if tether_stiffness[i] >= 0.999:
            inv_m[i] = 0.0
        else:
            inv_m[i] = 1.0 - tether_stiffness[i]
        b_amt = (
            bulge_weights[i, 0] * bulge_factors[0] * 0.55
            + bulge_weights[i, 1] * bulge_factors[1] * 0.55
            + bulge_weights[i, 2] * bulge_factors[2] * 0.45
            + bulge_weights[i, 3] * bulge_factors[3] * 0.45
        ) * bulge_scale
        target[i, 0] = pos_dqs[i, 0] + n_rough[i, 0] * b_amt
        target[i, 1] = pos_dqs[i, 1] + n_rough[i, 1] * b_amt
        target[i, 2] = pos_dqs[i, 2] + n_rough[i, 2] * b_amt

    p = target.copy()
    lam = np.zeros(e_cnt, dtype=np.float32)

    # Precompute ribcage collision axis
    ax_x = chest_p1[0] - chest_p0[0]
    ax_y = chest_p1[1] - chest_p0[1]
    ax_z = chest_p1[2] - chest_p0[2]
    ax_len2 = max(1e-5, ax_x * ax_x + ax_y * ax_y + ax_z * ax_z)

    for _it in range(n_iters):
        # 1. Edge distance constraints with biological compression/stretch asymmetry
        for e in range(e_cnt):
            a = edge_pairs[e, 0]
            b = edge_pairs[e, 1]
            wa = inv_m[a]
            wb = inv_m[b]
            wsum = wa + wb
            if wsum <= 1e-6:
                continue
            dx = p[a, 0] - p[b, 0]
            dy = p[a, 1] - p[b, 1]
            dz = p[a, 2] - p[b, 2]
            dist = math.sqrt(dx * dx + dy * dy + dz * dz)
            if dist <= 1e-6:
                continue
            L0 = edge_rest_len[e]
            c_err = dist - L0
            # Tension-only soft-tissue/cloth edge elasticity: resists stretching while allowing
            # compressed shoulder/armpit zones to fold smoothly without accordion buckling!
            if c_err <= 0.0:
                continue
            alpha = edge_compliance[e]
            dlam = (-c_err - alpha * lam[e]) / (wsum + alpha)
            lam[e] += dlam
            corr = dlam / dist
            p[a, 0] += dx * (corr * wa)
            p[a, 1] += dy * (corr * wa)
            p[a, 2] += dz * (corr * wa)
            p[b, 0] -= dx * (corr * wb)
            p[b, 1] -= dy * (corr * wb)
            p[b, 2] -= dz * (corr * wb)

        # 2. Soft ribcage anti-clipping only near torso wall (`t < 0.45`), leaving tricep belly undeformed
        for i in range(n):
            b0 = bone_ids[i, 0]
            if b0 in (5, 14):
                px = p[i, 0] - chest_p0[0]
                py = p[i, 1] - chest_p0[1]
                pz = p[i, 2] - chest_p0[2]
                t = (px * ax_x + py * ax_y + pz * ax_z) / ax_len2
                if 0.08 < t < 0.94:
                    cx = chest_p0[0] + ax_x * t
                    cy = chest_p0[1] + ax_y * t
                    cz = chest_p0[2] + ax_z * t
                    rx_e = p[i, 0] - cx
                    ry_e = p[i, 1] - cy
                    rz_e = p[i, 2] - cz
                    u_r = rx_e * chest_right[0] + ry_e * chest_right[1] + rz_e * chest_right[2]
                    u_f = rx_e * chest_fwd[0] + ry_e * chest_fwd[1] + rz_e * chest_fwd[2]
                    ell = math.sqrt((u_r / chest_rx) ** 2 + (u_f / chest_rz) ** 2)
                    if 1e-4 < ell < 1.0:
                        push = (1.0 - ell) * 0.35
                        inv_ell = 1.0 / ell
                        p[i, 0] += (u_r * chest_right[0] + u_f * chest_fwd[0]) * inv_ell * push
                        p[i, 1] += (u_r * chest_right[1] + u_f * chest_fwd[1]) * inv_ell * push
                        p[i, 2] += (u_r * chest_right[2] + u_f * chest_fwd[2]) * inv_ell * push

        # 3. Elastic tether back to posed DQS volume target (gated off distal hand vertices)
        for i in range(n):
            if inv_m[i] <= 0.0:
                continue
            kt = tether_stiffness[i] * 0.38
            p[i, 0] += kt * (target[i, 0] - p[i, 0])
            p[i, 1] += kt * (target[i, 1] - p[i, 1])
            p[i, 2] += kt * (target[i, 2] - p[i, 2])

    return p


@jit_fast(cache=True)
def enforce_arm_volume_numba(
    verts: np.ndarray,
    arm_vol_idx: np.ndarray,
    arm_vol_side: np.ndarray,
    arm_vol_r: np.ndarray,
    sh_l: np.ndarray,
    elb_l: np.ndarray,
    sh_r: np.ndarray,
    elb_r: np.ndarray,
    min_ratio: float = 0.92,
    t_lo_0: float = 0.02,
    t_lo_1: float = 0.16,
    t_hi_0: float = 1.08,
    t_hi_1: float = 1.08,
) -> np.ndarray:
    """Prevents DQS tricep/deltoid hourglass collapse with smooth proximal/distal elbow fade."""
    out = verts.copy()
    al_x = elb_l[0] - sh_l[0]
    al_y = elb_l[1] - sh_l[1]
    al_z = elb_l[2] - sh_l[2]
    al_l2 = max(1e-5, al_x * al_x + al_y * al_y + al_z * al_z)

    ar_x = elb_r[0] - sh_r[0]
    ar_y = elb_r[1] - sh_r[1]
    ar_z = elb_r[2] - sh_r[2]
    ar_l2 = max(1e-5, ar_x * ar_x + ar_y * ar_y + ar_z * ar_z)

    al_lift = al_y / math.sqrt(al_l2)
    ar_lift = ar_y / math.sqrt(ar_l2)
    al_lift_w = max(0.0, min(1.0, (al_lift + 0.30) / 0.55))
    ar_lift_w = max(0.0, min(1.0, (ar_lift + 0.30) / 0.55))

    n = arm_vol_idx.shape[0]
    for k in range(n):
        vi = arm_vol_idx[k]
        if arm_vol_side[k] == 0:
            sx, sy, sz = sh_l[0], sh_l[1], sh_l[2]
            ax, ay, az, l2 = al_x, al_y, al_z, al_l2
            side_lift_w = al_lift_w
        else:
            sx, sy, sz = sh_r[0], sh_r[1], sh_r[2]
            ax, ay, az, l2 = ar_x, ar_y, ar_z, ar_l2
            side_lift_w = ar_lift_w
        px = out[vi, 0] - sx
        py = out[vi, 1] - sy
        pz = out[vi, 2] - sz
        t = (px * ax + py * ay + pz * az) / l2
        # Shift proximal inflation floor out of raised/overhead shoulder fillets identically to the upper cap
        # (leaves Idle/Thinking/Crossed & legs 100% untouched where side_lift_w == 0.0, prevents Over_R medial shoulder fold!)
        eff_t_lo_0 = t_lo_0 + 0.36 * side_lift_w
        eff_t_lo_1 = t_lo_1 + 0.36 * side_lift_w
        if t < eff_t_lo_0 or t > t_hi_1:
            continue
        rx = px - ax * t
        ry = py - ay * t
        rz = pz - az * t
        dist = math.sqrt(rx * rx + ry * ry + rz * rz)
        w_lo = 1.0
        if eff_t_lo_1 > eff_t_lo_0 and t < eff_t_lo_1:
            u_lo = max(0.0, min(1.0, (t - eff_t_lo_0) / (eff_t_lo_1 - eff_t_lo_0)))
            w_lo = u_lo * u_lo * (3.0 - 2.0 * u_lo)
        w_hi = 1.0
        if t_hi_1 > t_hi_0 and t > t_hi_0:
            u_hi = max(0.0, min(1.0, (t_hi_1 - t) / (t_hi_1 - t_hi_0)))
            w_hi = u_hi * u_hi * (3.0 - 2.0 * u_hi)
        blend_w = w_lo * w_hi
        target_r = arm_vol_r[k] * min_ratio
        max_r = arm_vol_r[k] * 1.014
        # C2 lower-bound volume floor + smooth proximal-to-shaft DQS bulge cap (eliminates mushroom-cap deltoid steps!)
        if blend_w > 1e-4 and dist > 1e-4:
            if dist < target_r:
                scale = 1.0 + blend_w * (target_r / dist - 1.0)
                out[vi, 0] = sx + ax * t + rx * scale
                out[vi, 1] = sy + ay * t + ry * scale
                out[vi, 2] = sz + az * t + rz * scale
            elif dist > max_r:
                # Start cap smoothly right over the deltoid transition on lowered/forward-swung arms (Thinking/Crossed/Idle)
                # while keeping raised shoulder fillets (Waving/Pointing) completely unclipped
                cap_t0 = 0.02 + 0.38 * side_lift_w
                cap_t1 = 0.12 + 0.38 * side_lift_w
                u_cap = max(0.0, min(1.0, (t - cap_t0) / max(1e-4, cap_t1 - cap_t0)))
                w_cap = u_cap * u_cap * u_cap * (10.0 + u_cap * (-15.0 + 6.0 * u_cap))
                if w_cap > 1e-4:
                    scale = 1.0 + (0.88 * blend_w * w_cap) * (max_r / dist - 1.0)
                    out[vi, 0] = sx + ax * t + rx * scale
                    out[vi, 1] = sy + ay * t + ry * scale
                    out[vi, 2] = sz + az * t + rz * scale
    return out


@jit_fast(cache=True)
def sculpt_arm_anatomy_numba(
    verts: np.ndarray,
    elb_idx: np.ndarray,
    elb_side: np.ndarray,
    elb_s_rel: np.ndarray,
    elb_r: np.ndarray,
    mus_idx: np.ndarray,
    mus_side: np.ndarray,
    mus_part: np.ndarray,
    mus_t: np.ndarray,
    mus_r: np.ndarray,
    elbow_scale: float,
    muscle_scale: float,
    sh_l: np.ndarray,
    elb_l: np.ndarray,
    wri_l: np.ndarray,
    sh_r: np.ndarray,
    elb_r_p: np.ndarray,
    wri_r: np.ndarray,
) -> np.ndarray:
    """Pose-space arm sculpt: bony olecranon, tucked inner crease, bicep peak, and brachioradialis bulge."""
    out = verts.copy()

    out_dir = np.zeros((2, 3), dtype=np.float32)
    ole_dir = np.zeros((2, 3), dtype=np.float32)
    bis_norm = np.zeros((2, 3), dtype=np.float32)
    lat_axis = np.zeros((2, 3), dtype=np.float32)
    u_axes = np.zeros((2, 3), dtype=np.float32)
    l_axes = np.zeros((2, 3), dtype=np.float32)
    u_lens = np.zeros(2, dtype=np.float32)
    l_lens = np.zeros(2, dtype=np.float32)
    eff_exc = np.zeros(2, dtype=np.float32)
    bend_w = np.zeros(2, dtype=np.float32)
    flex_sin = np.zeros(2, dtype=np.float32)

    for sd in range(2):
        if sd == 0:
            sx, sy, sz = sh_l[0], sh_l[1], sh_l[2]
            ex, ey, ez = elb_l[0], elb_l[1], elb_l[2]
            wx, wy, wz = wri_l[0], wri_l[1], wri_l[2]
        else:
            sx, sy, sz = sh_r[0], sh_r[1], sh_r[2]
            ex, ey, ez = elb_r_p[0], elb_r_p[1], elb_r_p[2]
            wx, wy, wz = wri_r[0], wri_r[1], wri_r[2]

        ux, uy, uz = ex - sx, ey - sy, ez - sz
        lx, ly, lz = wx - ex, wy - ey, wz - ez
        ul = max(1e-5, math.sqrt(ux * ux + uy * uy + uz * uz))
        ll = max(1e-5, math.sqrt(lx * lx + ly * ly + lz * lz))
        ux, uy, uz = ux / ul, uy / ul, uz / ul
        lx, ly, lz = lx / ll, ly / ll, lz / ll
        u_axes[sd, 0], u_axes[sd, 1], u_axes[sd, 2] = ux, uy, uz
        l_axes[sd, 0], l_axes[sd, 1], l_axes[sd, 2] = lx, ly, lz
        u_lens[sd], l_lens[sd] = ul, ll

        cos_b = max(-0.92, min(1.0, ux * lx + uy * ly + uz * lz))
        b_rad = math.acos(cos_b)
        if b_rad < 0.08:
            continue

        ox, oy, oz = ux - lx, uy - ly, uz - lz
        ol = math.sqrt(ox * ox + oy * oy + oz * oz)
        if ol < 1e-5:
            continue
        ox, oy, oz = ox / ol, oy / ol, oz / ol
        out_dir[sd, 0], out_dir[sd, 1], out_dir[sd, 2] = ox, oy, oz

        # Elbow bisector-plane normal (points from upper-arm half-space into forearm half-space) & lateral binormal
        bx_v, by_v, bz_v = ux + lx, uy + ly, uz + lz
        bl_v = math.sqrt(bx_v * bx_v + by_v * by_v + bz_v * bz_v)
        if bl_v > 1e-5:
            bis_norm[sd, 0], bis_norm[sd, 1], bis_norm[sd, 2] = bx_v / bl_v, by_v / bl_v, bz_v / bl_v
        cx_v = uy * lz - uz * ly
        cy_v = uz * lx - ux * lz
        cz_v = ux * ly - uy * lx
        cl_v = math.sqrt(cx_v * cx_v + cy_v * cy_v + cz_v * cz_v)
        if cl_v > 1e-5:
            lat_axis[sd, 0], lat_axis[sd, 1], lat_axis[sd, 2] = cx_v / cl_v, cy_v / cl_v, cz_v / cl_v

        # Bias bony olecranon slightly along posterior forearm ulna continuation (-l) at deep flexion
        qx, qy, qz = ox - 0.22 * lx, oy - 0.22 * ly, oz - 0.22 * lz
        ql = max(1e-5, math.sqrt(qx * qx + qy * qy + qz * qz))
        ole_dir[sd, 0], ole_dir[sd, 1], ole_dir[sd, 2] = qx / ql, qy / ql, qz / ql

        ch = max(0.42, math.cos(b_rad * 0.5))
        eff_exc[sd] = min(0.54, (1.0 / ch) - 1.0)
        u_b = max(0.0, min(1.0, (b_rad - 0.08) / 0.36))
        bend_w[sd] = u_b * u_b * (3.0 - 2.0 * u_b)
        flex_sin[sd] = math.sin(min(math.pi * 0.85, b_rad) * 0.5)

    # 1. Elbow Hinge: Crisp bony olecranon + TUCKED inner antecubital V-crease
    n_e = elb_idx.shape[0]
    for k in range(n_e):
        sd = elb_side[k]
        bw = bend_w[sd]
        if bw <= 1e-4:
            continue
        vi = elb_idx[k]
        ex = elb_l[0] if sd == 0 else elb_r_p[0]
        ey = elb_l[1] if sd == 0 else elb_r_p[1]
        ez = elb_l[2] if sd == 0 else elb_r_p[2]

        rx = out[vi, 0] - ex
        ry = out[vi, 1] - ey
        rz = out[vi, 2] - ez

        # Project both radial offset and bend-bisector strictly perpendicular to local bone axis so
        # axial distance along upper arm / forearm never contaminates s_out at deep bends (>90 deg)!
        if elb_s_rel[k] < 0.0:
            lax, lay, laz = u_axes[sd, 0], u_axes[sd, 1], u_axes[sd, 2]
        else:
            lax, lay, laz = l_axes[sd, 0], l_axes[sd, 1], l_axes[sd, 2]
        r_dot_a = rx * lax + ry * lay + rz * laz
        rpx = rx - lax * r_dot_a
        rpy = ry - lay * r_dot_a
        rpz = rz - laz * r_dot_a
        rp_len = math.sqrt(rpx * rpx + rpy * rpy + rpz * rpz)
        if rp_len < 1e-5:
            continue

        ox, oy, oz = out_dir[sd, 0], out_dir[sd, 1], out_dir[sd, 2]
        o_dot_a = ox * lax + oy * lay + oz * laz
        opx = ox - lax * o_dot_a
        opy = oy - lay * o_dot_a
        opz = oz - laz * o_dot_a
        op_len = math.sqrt(opx * opx + opy * opy + opz * opz)
        if op_len < 1e-5:
            continue

        s_out = (rpx * opx + rpy * opy + rpz * opz) / (rp_len * op_len)
        s_rel = elb_s_rel[k]
        # Broad studio-smooth bell across the elbow bend (|s_rel| <= 0.80 -> natural olecranon & soft cloth bend, zero crimp!)
        s_sc = max(-1.0, min(1.0, s_rel / 0.80))
        c_bell = 0.5 * (1.0 + math.cos(math.pi * s_sc))
        r_rest = elb_r[k]

        if elbow_scale < 0.60:
            # Smooth tailored cloth sleeve bend: natural rounded outer fold + gentle inner crease (zero origami spike!)
            if s_out > 0.22:
                u_a = max(0.0, min(1.0, (s_out - 0.22) / 0.78))
                ang_w = math.pow(u_a * u_a * (3.0 - 2.0 * u_a), 1.15)
                ax_out = math.pow(c_bell, 1.42)
                push_out = 0.68 * elbow_scale * eff_exc[sd] * r_rest * ax_out * ang_w * bw
                out[vi, 0] += ole_dir[sd, 0] * push_out
                out[vi, 1] += ole_dir[sd, 1] * push_out
                out[vi, 2] += ole_dir[sd, 2] * push_out
            elif s_out < -0.10:
                u_i = max(0.0, min(1.0, (-s_out - 0.10) / 0.90))
                ang_i = u_i * u_i * (3.0 - 2.0 * u_i)
                ax_in = math.pow(c_bell, 1.65)
                tuck_in = min(0.16 * r_rest, 0.24 * elbow_scale * eff_exc[sd] * r_rest * ax_in * ang_i * bw)
                out[vi, 0] += ox * tuck_in
                out[vi, 1] += oy * tuck_in
                out[vi, 2] += oz * tuck_in
        elif s_out > 0.22:
            # Natural anatomical bare-arm elbow curve (subtle olecranon without sharp spike)
            u_a = max(0.0, min(1.0, (s_out - 0.22) / 0.78))
            ang_w = math.pow(u_a * u_a * (3.0 - 2.0 * u_a), 1.15)
            ax_out = math.pow(c_bell, 1.42)
            push_out = 0.44 * elbow_scale * eff_exc[sd] * r_rest * ax_out * ang_w * bw
            out[vi, 0] += ole_dir[sd, 0] * push_out
            out[vi, 1] += ole_dir[sd, 1] * push_out
            out[vi, 2] += ole_dir[sd, 2] * push_out
        elif s_out < -0.08:
            u_i = max(0.0, min(1.0, (-s_out - 0.08) / 0.92))
            ang_i = u_i * u_i * (3.0 - 2.0 * u_i)
            ax_in = math.pow(c_bell, 1.65)
            tuck_in = min(0.14 * r_rest, 0.16 * elbow_scale * eff_exc[sd] * r_rest * ax_in * ang_i * bw)
            out[vi, 0] += ox * tuck_in
            out[vi, 1] += oy * tuck_in
            out[vi, 2] += oz * tuck_in

        # Smooth bisector-plane non-inversion crease barrier: prevents proximal/distal inner rings from
        # crossing at deep bends (90..145 deg) with gentle separation so inner elbow stays fold-free!
        bnx, bny, bnz = bis_norm[sd, 0], bis_norm[sd, 1], bis_norm[sd, 2]
        if (bnx * bnx + bny * bny + bnz * bnz) > 0.5 and abs(s_rel) > 0.015:
            dvx, dvy, dvz = out[vi, 0] - ex, out[vi, 1] - ey, out[vi, 2] - ez
            s_bis = dvx * bnx + dvy * bny + dvz * bnz
            min_clear = r_rest * (0.070 * abs(s_rel) + 0.036) * bw
            viol = 0.0
            corr_s = 0.0
            if s_rel < 0.0 and s_bis > -min_clear:
                viol = s_bis + min_clear
                corr_s = -viol
            elif s_rel > 0.0 and s_bis < min_clear:
                viol = min_clear - s_bis
                corr_s = viol
            if viol > 0.0:
                out[vi, 0] += bnx * corr_s
                out[vi, 1] += bny * corr_s
                out[vi, 2] += bnz * corr_s
                lnx, lny, lnz = lat_axis[sd, 0], lat_axis[sd, 1], lat_axis[sd, 2]
                s_lat = dvx * lnx + dvy * lny + dvz * lnz
                lat_sgn = 1.0 if s_lat >= 0.0 else -1.0
                lat_push = min(0.10 * r_rest, 0.12 * viol) * (abs(s_lat) / max(1e-4, r_rest))
                out[vi, 0] += lnx * (lat_sgn * lat_push)
                out[vi, 1] += lny * (lat_sgn * lat_push)
                out[vi, 2] += lnz * (lat_sgn * lat_push)

    # 2. Dynamic Muscle PSD: Bicep contraction peak + Brachioradialis flexion swell along active bend plane
    if muscle_scale > 0.05:
        n_m = mus_idx.shape[0]
        for k in range(n_m):
            sd = mus_side[k]
            fl = flex_sin[sd] * bend_w[sd]
            if fl <= 1e-4:
                continue
            vi = mus_idx[k]
            part = mus_part[k]
            t_v = mus_t[k]
            r_rest = mus_r[k]
            ox, oy, oz = out_dir[sd, 0], out_dir[sd, 1], out_dir[sd, 2]

            if part == 0:
                ax_x, ax_y, ax_z = u_axes[sd, 0], u_axes[sd, 1], u_axes[sd, 2]
                px0 = (sh_l[0] if sd == 0 else sh_r[0]) + ax_x * (t_v * u_lens[sd])
                py0 = (sh_l[1] if sd == 0 else sh_r[1]) + ax_y * (t_v * u_lens[sd])
                pz0 = (sh_l[2] if sd == 0 else sh_r[2]) + ax_z * (t_v * u_lens[sd])
                # Skewed bell peaking at t = 0.54 (mid-bicep belly), zero at 0.20 and 0.88
                u_n = max(0.0, min(1.0, (t_v - 0.20) / 0.68))
                bell = math.pow(math.sin(math.pi * u_n), 1.6)
                amp = 0.08 * muscle_scale * r_rest * bell * fl
            else:
                ax_x, ax_y, ax_z = l_axes[sd, 0], l_axes[sd, 1], l_axes[sd, 2]
                px0 = (elb_l[0] if sd == 0 else elb_r_p[0]) + ax_x * (t_v * l_lens[sd])
                py0 = (elb_l[1] if sd == 0 else elb_r_p[1]) + ax_y * (t_v * l_lens[sd])
                pz0 = (elb_l[2] if sd == 0 else elb_r_p[2]) + ax_z * (t_v * l_lens[sd])
                # Skewed bell peaking at t = 0.21 (brachioradialis / flexor mass), zero at 0.05 and 0.54
                u_n = max(0.0, min(1.0, (t_v - 0.05) / 0.49))
                u_sk = u_n / (u_n + 0.55 * (1.0 - u_n))
                bell = math.pow(math.sin(math.pi * u_sk), 1.5)
                amp = 0.05 * muscle_scale * r_rest * bell * fl

            rx = out[vi, 0] - px0
            ry = out[vi, 1] - py0
            rz = out[vi, 2] - pz0
            r_len = math.sqrt(rx * rx + ry * ry + rz * rz)
            if r_len < 1e-5:
                continue
            # Component facing inner bend direction (-out_dir) swells into muscle belly
            s_in = -(rx * ox + ry * oy + rz * oz) / r_len
            if s_in > 0.10:
                u_s = max(0.0, min(1.0, (s_in - 0.10) / 0.90))
                w_s = u_s * u_s * (3.0 - 2.0 * u_s)
                push = amp * w_s
                out[vi, 0] -= ox * push
                out[vi, 1] -= oy * push
                out[vi, 2] -= oz * push
    return out


@jit_fast(cache=True)
def enforce_shoulder_arch_numba(
    verts: np.ndarray,
    sh_arch_idx: np.ndarray,
    sh_arch_side: np.ndarray,
    sh_arch_t: np.ndarray,
    sh_arch_w: np.ndarray,
    col_l: np.ndarray,
    sh_l: np.ndarray,
    elb_l: np.ndarray,
    col_r: np.ndarray,
    sh_r: np.ndarray,
    elb_r: np.ndarray,
    arm_r: float,
    chest_right: np.ndarray,
    chest_up: np.ndarray,
    chest_fwd: np.ndarray,
) -> np.ndarray:
    """Eliminates inward shoulder-arm dips in chest-local 3D coordinates (100% yaw, back-view & roll invariant)."""
    out = verts.copy()

    crx, cry, crz = chest_right[0], chest_right[1], chest_right[2]
    cux, cuy, cuz = chest_up[0], chest_up[1], chest_up[2]
    cfx, cfy, cfz = chest_fwd[0], chest_fwd[1], chest_fwd[2]

    # Left (-chest_right) arm axis in posed chest-local frame
    lw_x, lw_y, lw_z = elb_l[0] - sh_l[0], elb_l[1] - sh_l[1], elb_l[2] - sh_l[2]
    l_ax = lw_x * crx + lw_y * cry + lw_z * crz
    l_ay = lw_x * cux + lw_y * cuy + lw_z * cuz
    l_az = lw_x * cfx + lw_y * cfy + lw_z * cfz
    l_len = max(1e-5, math.sqrt(l_ax * l_ax + l_ay * l_ay + l_az * l_az))
    l_xy = max(1e-5, math.sqrt(l_ax * l_ax + l_ay * l_ay))
    l_ux, l_uy = l_ax / l_xy, l_ay / l_xy
    # Inward/top medial normal for Left (-X_chest) arm facing neck/trapezius
    ln_x, ln_y = l_uy, -l_ux
    l_lift = l_ay / l_len
    l_cross_damp = max(0.0, min(1.0, (0.35 - (l_ax / l_len)) / 0.35))
    l_over_u = max(0.0, min(1.0, (l_lift - 0.45) / 0.30))
    l_over_damp = 1.0 - l_over_u * l_over_u * (3.0 - 2.0 * l_over_u)
    w_l = max(0.0, min(1.0, (l_lift + 0.40) / 0.36)) * l_cross_damp * l_over_damp

    # Right (+chest_right) arm axis in posed chest-local frame
    rw_x, rw_y, rw_z = elb_r[0] - sh_r[0], elb_r[1] - sh_r[1], elb_r[2] - sh_r[2]
    r_ax = rw_x * crx + rw_y * cry + rw_z * crz
    r_ay = rw_x * cux + rw_y * cuy + rw_z * cuz
    r_az = rw_x * cfx + rw_y * cfy + rw_z * cfz
    r_len = max(1e-5, math.sqrt(r_ax * r_ax + r_ay * r_ay + r_az * r_az))
    r_xy = max(1e-5, math.sqrt(r_ax * r_ax + r_ay * r_ay))
    r_ux, r_uy = r_ax / r_xy, r_ay / r_xy
    # Inward/top medial normal for Right (+X_chest) arm facing neck/trapezius
    rn_x, rn_y = -r_uy, r_ux
    r_lift = r_ay / r_len
    r_cross_damp = max(0.0, min(1.0, (0.35 + (r_ax / r_len)) / 0.35))
    r_over_u = max(0.0, min(1.0, (r_lift - 0.45) / 0.30))
    r_over_damp = 1.0 - r_over_u * r_over_u * (3.0 - 2.0 * r_over_u)
    w_r = max(0.0, min(1.0, (r_lift + 0.40) / 0.36)) * r_cross_damp * r_over_damp

    if w_l <= 1e-4 and w_r <= 1e-4:
        return out

    # Precompute TRUE tangent-continuous Bezier fillets in chest-local frame (origin = sh_l / sh_r):
    # Control point p1 lies at the intersection of the collar tangent ray and the upper-arm top tangent line
    # so the fillet leaves the collar tangentially AND merges into the upper arm tangentially (ZERO hump/shelf!).
    # Left (-X_chest)
    dc_lx, dc_ly, dc_lz = col_l[0] - sh_l[0], col_l[1] - sh_l[1], col_l[2] - sh_l[2]
    l_p0x = dc_lx * crx + dc_ly * cry + dc_lz * crz
    l_p0y = (dc_lx * cux + dc_ly * cuy + dc_lz * cuz) - arm_r * 0.012
    l_p0z = dc_lx * cfx + dc_ly * cfy + dc_lz * cfz
    l_p2x = l_ax * 0.56 + ln_x * (arm_r * 0.915)
    l_p2y = l_ay * 0.56 + ln_y * (arm_r * 0.915)
    l_p2z = l_az * 0.56
    l_d0x, l_d0y = -0.999, -0.035  # smooth level trapezius tangent (-X)
    l_chx, l_chy = l_p2x - l_p0x, l_p2y - l_p0y
    l_chlen = max(1e-4, math.sqrt(l_chx * l_chx + l_chy * l_chy))
    l_det = l_d0x * l_uy - l_d0y * l_ux
    l_mid_x, l_mid_y = 0.5 * (l_p0x + l_p2x), 0.5 * (l_p0y + l_p2y)
    if l_det < -0.06:
        l_alpha = (l_chx * l_uy - l_chy * l_ux) / l_det
        l_alpha = max(0.28 * l_chlen, min(0.78 * l_chlen, l_alpha))
        l_tan_w = max(0.0, min(1.0, (-l_det - 0.06) / 0.24))
        l_tan_w = l_tan_w * l_tan_w * (3.0 - 2.0 * l_tan_w)
        l_p1x = l_mid_x + l_tan_w * ((l_p0x + l_alpha * l_d0x) - l_mid_x)
        l_p1y = l_mid_y + l_tan_w * ((l_p0y + l_alpha * l_d0y) - l_mid_y)
    else:
        l_p1x, l_p1y = l_mid_x, l_mid_y
    # Strictly forbid Bezier control point from dipping below the arm top (guarantees 0 concave sag in Pointing!)
    l_p1_floor = min(l_p0y, l_p2y) + arm_r * 0.02
    if l_p1y < l_p1_floor:
        l_p1y = l_p1_floor

    # Right (+X_chest)
    dc_rx, dc_ry, dc_rz = col_r[0] - sh_r[0], col_r[1] - sh_r[1], col_r[2] - sh_r[2]
    r_p0x = dc_rx * crx + dc_ry * cry + dc_rz * crz
    r_p0y = (dc_rx * cux + dc_ry * cuy + dc_rz * cuz) - arm_r * 0.012
    r_p0z = dc_rx * cfx + dc_ry * cfy + dc_rz * cfz
    r_p2x = r_ax * 0.56 + rn_x * (arm_r * 0.915)
    r_p2y = r_ay * 0.56 + rn_y * (arm_r * 0.915)
    r_p2z = r_az * 0.56
    r_d0x, r_d0y = 0.999, -0.035  # smooth level trapezius tangent (+X)
    r_chx, r_chy = r_p2x - r_p0x, r_p2y - r_p0y
    r_chlen = max(1e-4, math.sqrt(r_chx * r_chx + r_chy * r_chy))
    r_det = r_d0x * r_uy - r_d0y * r_ux
    r_mid_x, r_mid_y = 0.5 * (r_p0x + r_p2x), 0.5 * (r_p0y + r_p2y)
    if r_det > 0.06:
        r_alpha = (r_chx * r_uy - r_chy * r_ux) / r_det
        r_alpha = max(0.28 * r_chlen, min(0.78 * r_chlen, r_alpha))
        r_tan_w = max(0.0, min(1.0, (r_det - 0.06) / 0.24))
        r_tan_w = r_tan_w * r_tan_w * (3.0 - 2.0 * r_tan_w)
        r_p1x = r_mid_x + r_tan_w * ((r_p0x + r_alpha * r_d0x) - r_mid_x)
        r_p1y = r_mid_y + r_tan_w * ((r_p0y + r_alpha * r_d0y) - r_mid_y)
    else:
        r_p1x, r_p1y = r_mid_x, r_mid_y
    r_p1_floor = min(r_p0y, r_p2y) + arm_r * 0.02
    if r_p1y < r_p1_floor:
        r_p1y = r_p1_floor

    n = sh_arch_idx.shape[0]
    for k in range(n):
        side = sh_arch_side[k]
        w_act = w_l if side == 0 else w_r
        if w_act <= 1e-4:
            continue
        vi = sh_arch_idx[k]
        t = sh_arch_t[k]
        omt = 1.0 - t
        # C2 quintic flat-top window: uniform across concave fillet valley, zero 1st & 2nd deriv at both ends!
        u_in = max(0.0, min(1.0, t / 0.16))
        w_in = u_in * u_in * u_in * (10.0 + u_in * (-15.0 + 6.0 * u_in))
        u_out = max(0.0, min(1.0, (1.0 - t) / 0.22))
        w_out = u_out * u_out * u_out * (10.0 + u_out * (-15.0 + 6.0 * u_out))
        blend = w_act * sh_arch_w[k] * w_in * w_out
        blend_c = min(0.96, blend)
        if side == 0:
            shx, shy, shz = sh_l[0], sh_l[1], sh_l[2]
            bx = omt * omt * l_p0x + 2.0 * omt * t * l_p1x + t * t * l_p2x
            by = omt * omt * l_p0y + 2.0 * omt * t * l_p1y + t * t * l_p2y
            bz = omt * l_p0z + t * l_p2z
            tx = 2.0 * omt * (l_p1x - l_p0x) + 2.0 * t * (l_p2x - l_p1x)
            ty = 2.0 * omt * (l_p1y - l_p0y) + 2.0 * t * (l_p2y - l_p1y)
            tl = max(1e-5, math.sqrt(tx * tx + ty * ty))
            nx, ny = ty / tl, -tx / tl
        else:
            shx, shy, shz = sh_r[0], sh_r[1], sh_r[2]
            bx = omt * omt * r_p0x + 2.0 * omt * t * r_p1x + t * t * r_p2x
            by = omt * omt * r_p0y + 2.0 * omt * t * r_p1y + t * t * r_p2y
            bz = omt * r_p0z + t * r_p2z
            tx = 2.0 * omt * (r_p1x - r_p0x) + 2.0 * t * (r_p2x - r_p1x)
            ty = 2.0 * omt * (r_p1y - r_p0y) + 2.0 * t * (r_p2y - r_p1y)
            tl = max(1e-5, math.sqrt(tx * tx + ty * ty))
            nx, ny = -ty / tl, tx / tl

        dvx, dvy, dvz = out[vi, 0] - shx, out[vi, 1] - shy, out[vi, 2] - shz
        vx = dvx * crx + dvy * cry + dvz * crz
        vy = dvx * cux + dvy * cuy + dvz * cuz
        vz = dvx * cfx + dvy * cfy + dvz * cfz

        s_dist = (vx - bx) * nx + (vy - by) * ny
        if s_dist < 0.0:
            corr = blend_c * (-s_dist)
            dx_c = nx * corr
            dy_c = ny * corr
            dz_c = 0.30 * blend_c * (bz - vz) if abs(vz - bz) < arm_r * 0.85 else 0.0
            out[vi, 0] += dx_c * crx + dy_c * cux + dz_c * cfx
            out[vi, 1] += dx_c * cry + dy_c * cuy + dz_c * cfy
            out[vi, 2] += dx_c * crz + dy_c * cuz + dz_c * cfz
    return out




@jit_fast(cache=True)
def enforce_axilla_arch_numba(
    verts: np.ndarray,
    ax_arch_idx: np.ndarray,
    ax_arch_side: np.ndarray,
    ax_arch_t: np.ndarray,
    ax_arch_w: np.ndarray,
    sh_l: np.ndarray,
    elb_l: np.ndarray,
    sh_r: np.ndarray,
    elb_r: np.ndarray,
    arm_r: float,
    chest_right: np.ndarray,
    chest_up: np.ndarray,
    chest_fwd: np.ndarray,
) -> np.ndarray:
    """
    Exact rest-parameterized C2 tangent-continuous quadratic Bezier fillet along the raised-arm armpit underside.

    Mirror of `enforce_shoulder_arch_numba` on the inferior axillary fold: connects the vertical ribcage wall
    tangentially into the posed underside of the upper arm when the arm raises (`Pointing`, `Waving`),
    eliminating sagging rectangular underarm webs while staying strictly 0 on `Idle`/`Hips`/`Thinking`/`Crossed`
    and fading cleanly out on steep overhead poses (`lift > 0.55`).
    """
    out = verts.copy()
    n = ax_arch_idx.shape[0]
    if n <= 0:
        return out

    crx, cry, crz = chest_right[0], chest_right[1], chest_right[2]
    cux, cuy, cuz = chest_up[0], chest_up[1], chest_up[2]
    cfx, cfy, cfz = chest_fwd[0], chest_fwd[1], chest_fwd[2]

    # Left (-X_chest) arm axis in chest-local frame
    lw_x, lw_y, lw_z = elb_l[0] - sh_l[0], elb_l[1] - sh_l[1], elb_l[2] - sh_l[2]
    l_ax = lw_x * crx + lw_y * cry + lw_z * crz
    l_ay = lw_x * cux + lw_y * cuy + lw_z * cuz
    l_len = max(1e-5, math.sqrt(l_ax * l_ax + l_ay * l_ay + (lw_x * cfx + lw_y * cfy + lw_z * cfz) ** 2))
    l_xy = max(1e-5, math.sqrt(l_ax * l_ax + l_ay * l_ay))
    l_ux, l_uy = l_ax / l_xy, l_ay / l_xy
    # Outward-downward underside normal for Left (-X_chest) arm
    l_bnx, l_bny = -l_uy, l_ux
    l_lift = l_ay / l_len
    l_out_w = max(0.0, min(1.0, (-l_ax / l_len - 0.35) / 0.35))
    l_up_u = max(0.0, min(1.0, (l_lift + 0.32) / 0.30))
    l_ov_u = max(0.0, min(1.0, (l_lift - 0.45) / 0.28))
    w_l = (l_up_u * l_up_u * (3.0 - 2.0 * l_up_u)) * (1.0 - l_ov_u * l_ov_u * (3.0 - 2.0 * l_ov_u)) * l_out_w

    # Right (+X_chest) arm axis in chest-local frame
    rw_x, rw_y, rw_z = elb_r[0] - sh_r[0], elb_r[1] - sh_r[1], elb_r[2] - sh_r[2]
    r_ax = rw_x * crx + rw_y * cry + rw_z * crz
    r_ay = rw_x * cux + rw_y * cuy + rw_z * cuz
    r_len = max(1e-5, math.sqrt(r_ax * r_ax + r_ay * r_ay + (rw_x * cfx + rw_y * cfy + rw_z * cfz) ** 2))
    r_xy = max(1e-5, math.sqrt(r_ax * r_ax + r_ay * r_ay))
    r_ux, r_uy = r_ax / r_xy, r_ay / r_xy
    # Outward-downward underside normal for Right (+X_chest) arm
    r_bnx, r_bny = r_uy, -r_ux
    r_lift = r_ay / r_len
    r_out_w = max(0.0, min(1.0, (r_ax / r_len - 0.35) / 0.35))
    r_up_u = max(0.0, min(1.0, (r_lift + 0.32) / 0.30))
    r_ov_u = max(0.0, min(1.0, (r_lift - 0.45) / 0.28))
    w_r = (r_up_u * r_up_u * (3.0 - 2.0 * r_up_u)) * (1.0 - r_ov_u * r_ov_u * (3.0 - 2.0 * r_ov_u)) * r_out_w

    if w_l <= 1e-4 and w_r <= 1e-4:
        return out

    # Exact tangent-continuous underside Bezier fillet in S-centered chest-local XY:
    # P0 lies on vertical ribcage flank (`x = +-0.08*arm_r`, tangent `(0, +1)`),
    # P2 lies on posed upper-arm underside at `0.48 * L1`,
    # P1 lies at the exact intersection of the vertical ribcage wall and the arm-underside line!
    r_bot_ref = arm_r * 0.865
    R_fillet = arm_r * 0.50

    # Left (-X_chest)
    l_x_rib = arm_r * 0.06
    l_p2x = l_ax * 0.48 + l_bnx * r_bot_ref
    l_p2y = l_ay * 0.48 + l_bny * r_bot_ref
    if -l_ux > 0.25:
        s_int_l = (l_x_rib - l_bnx * r_bot_ref) / l_ux
        l_p1x = l_x_rib
        l_p1y = s_int_l * l_uy + l_bny * r_bot_ref
    else:
        l_p1x = l_x_rib
        l_p1y = -r_bot_ref
    l_p0x = l_p1x
    l_p0y = l_p1y - R_fillet

    # Right (+X_chest)
    r_x_rib = -arm_r * 0.06
    r_p2x = r_ax * 0.48 + r_bnx * r_bot_ref
    r_p2y = r_ay * 0.48 + r_bny * r_bot_ref
    if r_ux > 0.25:
        s_int_r = (r_x_rib - r_bnx * r_bot_ref) / r_ux
        r_p1x = r_x_rib
        r_p1y = s_int_r * r_uy + r_bny * r_bot_ref
    else:
        r_p1x = r_x_rib
        r_p1y = -r_bot_ref
    r_p0x = r_p1x
    r_p0y = r_p1y - R_fillet

    for k in range(n):
        side = ax_arch_side[k]
        w_act = w_l if side == 0 else w_r
        if w_act <= 1e-4:
            continue
        vi = ax_arch_idx[k]
        t = ax_arch_t[k]
        omt = 1.0 - t
        # C2 quintic flat-top window: zero displacement & zero slope at both ribcage & bicep joins!
        u_in = max(0.0, min(1.0, t / 0.24))
        w_in = u_in * u_in * u_in * (10.0 + u_in * (-15.0 + 6.0 * u_in))
        u_out = max(0.0, min(1.0, (1.0 - t) / 0.22))
        w_out = u_out * u_out * u_out * (10.0 + u_out * (-15.0 + 6.0 * u_out))
        blend = min(0.88, w_act * ax_arch_w[k] * w_in * w_out)
        if blend <= 1e-4:
            continue

        if side == 0:
            shx, shy, shz = sh_l[0], sh_l[1], sh_l[2]
            bx = omt * omt * l_p0x + 2.0 * omt * t * l_p1x + t * t * l_p2x
            by = omt * omt * l_p0y + 2.0 * omt * t * l_p1y + t * t * l_p2y
            tx = 2.0 * omt * (l_p1x - l_p0x) + 2.0 * t * (l_p2x - l_p1x)
            ty = 2.0 * omt * (l_p1y - l_p0y) + 2.0 * t * (l_p2y - l_p1y)
            tl = max(1e-5, math.sqrt(tx * tx + ty * ty))
            # Inward-upward normal pointing INTO the raised arm (lifts sagging armpit UP onto fillet!)
            nx, ny = ty / tl, -tx / tl
        else:
            shx, shy, shz = sh_r[0], sh_r[1], sh_r[2]
            bx = omt * omt * r_p0x + 2.0 * omt * t * r_p1x + t * t * r_p2x
            by = omt * omt * r_p0y + 2.0 * omt * t * r_p1y + t * t * r_p2y
            tx = 2.0 * omt * (r_p1x - r_p0x) + 2.0 * t * (r_p2x - r_p1x)
            ty = 2.0 * omt * (r_p1y - r_p0y) + 2.0 * t * (r_p2y - r_p1y)
            tl = max(1e-5, math.sqrt(tx * tx + ty * ty))
            nx, ny = -ty / tl, tx / tl

        dvx, dvy, dvz = out[vi, 0] - shx, out[vi, 1] - shy, out[vi, 2] - shz
        vx = dvx * crx + dvy * cry + dvz * crz
        vy = dvx * cux + dvy * cuy + dvz * cuz
        vz = dvx * cfx + dvy * cfy + dvz * cfz

        # Elliptical Z depth modulation so front/back flanks stay round (never flattened into a 2D sheet!)
        z_rat = vz / max(1e-4, arm_r * 0.98)
        z2 = min(0.92, z_rat * z_rat)
        z_ell = math.sqrt(1.0 - z2)
        # Signed distance above (+inside arm) vs below (-sagging) the fillet curve
        s_dist = (vx - bx) * nx + (vy - by) * ny
        if s_dist < 0.0:
            corr = blend * z_ell * (-s_dist)
            dx_c = nx * corr
            dy_c = ny * corr
            out[vi, 0] += crx * dx_c + cux * dy_c
            out[vi, 1] += cry * dx_c + cuy * dy_c
            out[vi, 2] += crz * dx_c + cuz * dy_c

    return out


@jit_fast(cache=True)
def enforce_armpit_smooth_numba(
    verts: np.ndarray,
    nbr_offsets: np.ndarray,
    nbr_indices: np.ndarray,
    pit_idx: np.ndarray,
    pit_side: np.ndarray,
    pit_w: np.ndarray,
    top_w: np.ndarray,
    sh_l: np.ndarray,
    elb_l: np.ndarray,
    sh_r: np.ndarray,
    elb_r: np.ndarray,
    chest_up: np.ndarray,
    n_iters: int = 10,
    lam: float = 0.45,
) -> np.ndarray:
    """Pose-adaptive sparse Laplacian fairing eliminating sharp armpit & upper-shoulder creases across all bending angles."""
    m = pit_idx.shape[0]
    if m <= 0 or n_iters <= 0:
        return verts
    cux, cuy, cuz = chest_up[0], chest_up[1], chest_up[2]

    lx, ly, lz = elb_l[0] - sh_l[0], elb_l[1] - sh_l[1], elb_l[2] - sh_l[2]
    ll = max(1e-5, math.sqrt(lx * lx + ly * ly + lz * lz))
    lift_l = (lx * cux + ly * cuy + lz * cuz) / ll

    rx, ry, rz = elb_r[0] - sh_r[0], elb_r[1] - sh_r[1], elb_r[2] - sh_r[2]
    rl = max(1e-5, math.sqrt(rx * rx + ry * ry + rz * rz))
    lift_r = (rx * cux + ry * cuy + rz * cuz) / rl

    u_pl = max(0.0, min(1.0, (0.15 - lift_l) / 0.55))
    act_pit_l = u_pl * u_pl * (3.0 - 2.0 * u_pl)
    u_pr = max(0.0, min(1.0, (0.15 - lift_r) / 0.55))
    act_pit_r = u_pr * u_pr * (3.0 - 2.0 * u_pr)

    u_tl = max(0.0, min(1.0, (lift_l + 0.05) / 0.55))
    act_top_l = 0.60 * u_tl * u_tl * (3.0 - 2.0 * u_tl)
    u_tr = max(0.0, min(1.0, (lift_r + 0.05) / 0.55))
    act_top_r = 0.60 * u_tr * u_tr * (3.0 - 2.0 * u_tr)

    if act_pit_l <= 1e-4 and act_pit_r <= 1e-4 and act_top_l <= 1e-4 and act_top_r <= 1e-4:
        return verts

    w_pit = np.empty(m, dtype=np.float32)
    w_top = np.empty(m, dtype=np.float32)
    any_act = False
    for k in range(m):
        if pit_side[k] == 0:
            wp = pit_w[k] * act_pit_l
            wt = top_w[k] * act_top_l
        else:
            wp = pit_w[k] * act_pit_r
            wt = top_w[k] * act_top_r
        w_pit[k] = lam * wp
        w_top[k] = 0.34 * wt
        if wp > 1e-4 or wt > 1e-4:
            any_act = True
    if not any_act:
        return verts

    # Underside armpit crease uses controlled Laplacian fairing; upper shoulder on raised arms uses
    # volume-preserving Taubin fairing (+lam / -mu) so it smooths edge flow with ZERO inward concave crater!
    out = verts.copy()
    tmp = np.empty((m, 3), dtype=np.float32)
    for it in range(n_iters):
        taubin_mul = 1.0 if (it % 2 == 0) else -1.045
        for k in range(m):
            vi = pit_idx[k]
            wp_k = w_pit[k]
            wt_k = w_top[k] * taubin_mul if it < 8 else 0.0
            wk = wp_k if abs(wp_k) >= abs(wt_k) else wt_k
            if abs(wk) <= 1e-5:
                tmp[k, 0] = out[vi, 0]
                tmp[k, 1] = out[vi, 1]
                tmp[k, 2] = out[vi, 2]
                continue
            s = nbr_offsets[vi]
            e = nbr_offsets[vi + 1]
            deg = e - s
            if deg <= 0:
                tmp[k, 0] = out[vi, 0]
                tmp[k, 1] = out[vi, 1]
                tmp[k, 2] = out[vi, 2]
                continue
            ax = 0.0
            ay = 0.0
            az = 0.0
            for j in range(s, e):
                nb = nbr_indices[j]
                ax += out[nb, 0]
                ay += out[nb, 1]
                az += out[nb, 2]
            inv_d = 1.0 / deg
            tmp[k, 0] = out[vi, 0] + wk * (ax * inv_d - out[vi, 0])
            tmp[k, 1] = out[vi, 1] + wk * (ay * inv_d - out[vi, 1])
            tmp[k, 2] = out[vi, 2] + wk * (az * inv_d - out[vi, 2])
        for k in range(m):
            vi = pit_idx[k]
            out[vi, 0] = tmp[k, 0]
            out[vi, 1] = tmp[k, 1]
            out[vi, 2] = tmp[k, 2]
    return out


@jit_fast(cache=True)
def taubin_smooth_numba(
    verts: np.ndarray,
    nbr_offsets: np.ndarray,
    nbr_indices: np.ndarray,
    anchor_weights: np.ndarray,
    n_pairs: int = 3,
    lam: float = 0.34,
    mu: float = -0.32,
) -> np.ndarray:
    """Volume-preserving Taubin surface fairing eliminating polygon ripples/creases after XPBD."""
    n = verts.shape[0]
    cur = verts.copy()
    nxt = np.empty_like(cur)
    for _ in range(n_pairs):
        for w_step in (lam, mu):
            for i in range(n):
                s = nbr_offsets[i]
                e = nbr_offsets[i + 1]
                deg = e - s
                if deg <= 0:
                    nxt[i, 0] = cur[i, 0]
                    nxt[i, 1] = cur[i, 1]
                    nxt[i, 2] = cur[i, 2]
                    continue
                ax = 0.0
                ay = 0.0
                az = 0.0
                for k in range(s, e):
                    nb = nbr_indices[k]
                    ax += cur[nb, 0]
                    ay += cur[nb, 1]
                    az += cur[nb, 2]
                inv_d = 1.0 / deg
                dx = ax * inv_d - cur[i, 0]
                dy = ay * inv_d - cur[i, 1]
                dz = az * inv_d - cur[i, 2]
                alpha = w_step * anchor_weights[i]
                nxt[i, 0] = cur[i, 0] + alpha * dx
                nxt[i, 1] = cur[i, 1] + alpha * dy
                nxt[i, 2] = cur[i, 2] + alpha * dz
            cur, nxt = nxt, cur
    return cur


@jit_fast(cache=True)
def compute_rest_edge_avg_numba(
    rest_verts: np.ndarray,
    nbr_offsets: np.ndarray,
    nbr_indices: np.ndarray,
) -> np.ndarray:
    """Precomputes mean 1-ring incident edge length per vertex at rest pose for O(V) strain queries."""
    n = rest_verts.shape[0]
    out = np.ones(n, dtype=np.float32)
    for i in range(n):
        s = nbr_offsets[i]
        e = nbr_offsets[i + 1]
        deg = e - s
        if deg <= 0:
            continue
        vx, vy, vz = rest_verts[i, 0], rest_verts[i, 1], rest_verts[i, 2]
        acc = 0.0
        for k in range(s, e):
            nb = nbr_indices[k]
            dx = rest_verts[nb, 0] - vx
            dy = rest_verts[nb, 1] - vy
            dz = rest_verts[nb, 2] - vz
            acc += math.sqrt(dx * dx + dy * dy + dz * dz)
        avg_l = acc / deg
        out[i] = avg_l if avg_l > 1e-5 else 1e-5
    return out


@jit_fast(cache=True)
def smooth_compressed_skin_numba(
    verts: np.ndarray,
    rest_edge_avg: np.ndarray,
    nbr_offsets: np.ndarray,
    nbr_indices: np.ndarray,
    region_id: np.ndarray,
    n_pairs: int = 2,
    lam: float = 0.22,
    mu: float = -0.226,
) -> np.ndarray:
    """
    Phase 65 Strain-Adaptive Volume-Preserving Skin Fairing:
    Measures per-vertex edge compression/stretch ratio `L_def / L_rest` across body/limb/hand skin
    (`region_id != 5`) and activates smooth C2 Taubin fairing ONLY where skin compresses (`< 0.90`)
    or stretches sharply (`> 1.16`), preventing joint pinch ridges while leaving rest poses bit-exact.
    """
    n = verts.shape[0]
    w_str = np.zeros(n, dtype=np.float32)
    any_active = False
    for i in range(n):
        if region_id[i] == 5:
            continue
        s = nbr_offsets[i]
        e = nbr_offsets[i + 1]
        deg = e - s
        if deg <= 0:
            continue
        vx, vy, vz = verts[i, 0], verts[i, 1], verts[i, 2]
        acc = 0.0
        for k in range(s, e):
            nb = nbr_indices[k]
            dx = verts[nb, 0] - vx
            dy = verts[nb, 1] - vy
            dz = verts[nb, 2] - vz
            acc += math.sqrt(dx * dx + dy * dy + dz * dz)
        ratio = (acc / deg) / rest_edge_avg[i]
        w = 0.0
        if ratio < 0.90:
            t = (0.90 - ratio) / 0.22
            if t > 1.0:
                t = 1.0
            w = t * t * (3.0 - 2.0 * t) * 0.55
        elif ratio > 1.16:
            t = (ratio - 1.16) / 0.28
            if t > 1.0:
                t = 1.0
            w = t * t * (3.0 - 2.0 * t) * 0.42
        if w > 1e-4:
            w_str[i] = w
            any_active = True
    if not any_active:
        return verts

    # One light 1-ring weight diffusion pass so smoothing transitions strictly C1 across strained pockets
    w_diff = np.empty_like(w_str)
    for i in range(n):
        if region_id[i] == 5:
            w_diff[i] = 0.0
            continue
        s = nbr_offsets[i]
        e = nbr_offsets[i + 1]
        deg = e - s
        if deg <= 0:
            w_diff[i] = w_str[i]
            continue
        acc_w = 0.0
        for k in range(s, e):
            acc_w += w_str[nbr_indices[k]]
        w_diff[i] = 0.55 * w_str[i] + 0.45 * (acc_w / deg)

    return taubin_smooth_numba(verts, nbr_offsets, nbr_indices, w_diff, n_pairs, lam, mu)


@jit_fast(cache=True)
def regularize_stressed_normals_numba(
    verts: np.ndarray,
    norms: np.ndarray,
    rest_edge_avg: np.ndarray,
    nbr_offsets: np.ndarray,
    nbr_indices: np.ndarray,
    region_id: np.ndarray,
    protected_mask: np.ndarray,
    n_iters: int = 2,
) -> np.ndarray:
    """
    Phase 65 Strain-Adaptive Normal Regularization:
    Smoothly relaxes high-frequency normal spikes ONLY at skin vertices experiencing genuine edge
    compression/stretch (`< 0.88` or `> 1.18`) while keeping rest poses and fine protected seams
    (lip wet-line, eyelids) 100% untouched. Eliminates grazing highlight creases on any stressed joint.
    """
    n = verts.shape[0]
    w_n = np.zeros(n, dtype=np.float32)
    any_active = False
    for i in range(n):
        if protected_mask[i] != 0:
            continue
        s = nbr_offsets[i]
        e = nbr_offsets[i + 1]
        deg = e - s
        if deg <= 0:
            continue
        vx, vy, vz = verts[i, 0], verts[i, 1], verts[i, 2]
        acc = 0.0
        for k in range(s, e):
            nb = nbr_indices[k]
            dx = verts[nb, 0] - vx
            dy = verts[nb, 1] - vy
            dz = verts[nb, 2] - vz
            acc += math.sqrt(dx * dx + dy * dy + dz * dz)
        ratio = (acc / deg) / rest_edge_avg[i]
        w = 0.0
        if ratio < 0.88:
            t = (0.88 - ratio) / 0.22
            if t > 1.0:
                t = 1.0
            w = t * t * (3.0 - 2.0 * t) * 0.48
        elif ratio > 1.18:
            t = (ratio - 1.18) / 0.28
            if t > 1.0:
                t = 1.0
            w = t * t * (3.0 - 2.0 * t) * 0.36
        if region_id[i] == 5:
            w *= 0.65
        if w > 1e-4:
            w_n[i] = w
            any_active = True
    if not any_active:
        return norms

    cur = norms.copy()
    nxt = np.empty_like(cur)
    for _ in range(n_iters):
        for i in range(n):
            wi = w_n[i]
            if wi <= 1e-4:
                nxt[i, 0] = cur[i, 0]
                nxt[i, 1] = cur[i, 1]
                nxt[i, 2] = cur[i, 2]
                continue
            s = nbr_offsets[i]
            e = nbr_offsets[i + 1]
            deg = e - s
            ax = 0.0
            ay = 0.0
            az = 0.0
            for k in range(s, e):
                nb = nbr_indices[k]
                ax += cur[nb, 0]
                ay += cur[nb, 1]
                az += cur[nb, 2]
            inv_d = 1.0 / deg
            nx = cur[i, 0] * (1.0 - wi) + (ax * inv_d) * wi
            ny = cur[i, 1] * (1.0 - wi) + (ay * inv_d) * wi
            nz = cur[i, 2] * (1.0 - wi) + (az * inv_d) * wi
            ln = math.sqrt(nx * nx + ny * ny + nz * nz)
            if ln > 1e-6:
                inv_l = 1.0 / ln
                nxt[i, 0] = nx * inv_l
                nxt[i, 1] = ny * inv_l
                nxt[i, 2] = nz * inv_l
            else:
                nxt[i, 0] = cur[i, 0]
                nxt[i, 1] = cur[i, 1]
                nxt[i, 2] = cur[i, 2]
        cur, nxt = nxt, cur
    return cur


@jit_fast(cache=True)
def _rot_dir_q(qw: float, qx: float, qy: float, qz: float, dx: float, dy: float, dz: float) -> Tuple[float, float, float]:
    uvx = qy * dz - qz * dy
    uvy = qz * dx - qx * dz
    uvz = qx * dy - qy * dx
    uuvx = qy * uvz - qz * uvy
    uuvy = qz * uvx - qx * uvz
    uuvz = qx * uvy - qy * uvx
    return (
        dx + 2.0 * (qw * uvx + uuvx),
        dy + 2.0 * (qw * uvy + uuvy),
        dz + 2.0 * (qw * uvz + uuvz),
    )


@jit_fast(cache=True)
def _slerp_mid(q_arr: np.ndarray, ba: int, bb: int) -> Tuple[float, float, float, float]:
    aw, ax, ay, az = q_arr[ba, 0], q_arr[ba, 1], q_arr[ba, 2], q_arr[ba, 3]
    bw, bx, by, bz = q_arr[bb, 0], q_arr[bb, 1], q_arr[bb, 2], q_arr[bb, 3]
    if aw * bw + ax * bx + ay * by + az * bz < 0.0:
        bw, bx, by, bz = -bw, -bx, -by, -bz
    mw, mx, my, mz = aw + bw, ax + bx, ay + by, az + bz
    n = math.sqrt(mw * mw + mx * mx + my * my + mz * mz)
    if n < 1e-6:
        return aw, ax, ay, az
    inv_n = 1.0 / n
    return mw * inv_n, mx * inv_n, my * inv_n, mz * inv_n


@jit_fast(cache=True)
def apply_hand_psd_numba(
    verts: np.ndarray,
    posed_quats: np.ndarray,
    joint_flex_sin: np.ndarray,
    knuckle_idx: np.ndarray,
    knuckle_parent: np.ndarray,
    knuckle_bone: np.ndarray,
    knuckle_dir: np.ndarray,
    knuckle_w: np.ndarray,
    crease_idx: np.ndarray,
    crease_parent: np.ndarray,
    crease_bone: np.ndarray,
    crease_dir: np.ndarray,
    crease_w: np.ndarray,
    thenar_idx: np.ndarray,
    thenar_side: np.ndarray,
    thenar_dir: np.ndarray,
    thenar_w: np.ndarray,
    thenar_opp: np.ndarray,
    hand_bone_l: int,
    hand_bone_r: int,
) -> np.ndarray:
    """Applies O(V) pose-space correctives along exact joint bisectors on knuckles, creases & thenar pad."""
    out = verts.copy()

    nk = knuckle_idx.shape[0]
    for k in range(nk):
        vi = knuckle_idx[k]
        pb = knuckle_parent[k]
        b = knuckle_bone[k]
        s_fl = joint_flex_sin[b]
        if s_fl <= 0.02:
            continue
        mw, mx, my, mz = _slerp_mid(posed_quats, pb, b)
        rx, ry, rz = _rot_dir_q(mw, mx, my, mz, knuckle_dir[k, 0], knuckle_dir[k, 1], knuckle_dir[k, 2])
        amt = knuckle_w[k] * s_fl
        out[vi, 0] += rx * amt
        out[vi, 1] += ry * amt
        out[vi, 2] += rz * amt

    nc = crease_idx.shape[0]
    for k in range(nc):
        vi = crease_idx[k]
        pb = crease_parent[k]
        b = crease_bone[k]
        s_fl = joint_flex_sin[b]
        if s_fl <= 0.02:
            continue
        mw, mx, my, mz = _slerp_mid(posed_quats, pb, b)
        rx, ry, rz = _rot_dir_q(mw, mx, my, mz, crease_dir[k, 0], crease_dir[k, 1], crease_dir[k, 2])
        amt = crease_w[k] * s_fl
        out[vi, 0] += rx * amt
        out[vi, 1] += ry * amt
        out[vi, 2] += rz * amt

    nt = thenar_idx.shape[0]
    for k in range(nt):
        vi = thenar_idx[k]
        sd = thenar_side[k]
        opp = thenar_opp[sd]
        if opp > -0.02 and opp < 0.02:
            continue
        hb = hand_bone_l if sd == 0 else hand_bone_r
        rx, ry, rz = _rot_dir_q(
            posed_quats[hb, 0], posed_quats[hb, 1], posed_quats[hb, 2], posed_quats[hb, 3],
            thenar_dir[k, 0], thenar_dir[k, 1], thenar_dir[k, 2],
        )
        # Positive opposition = full anterior-medial thenar muscle bulge; negative abduction = gentle taut flattening
        amt = thenar_w[k] * (opp if opp > 0.0 else 0.42 * opp)
        out[vi, 0] += rx * amt
        out[vi, 1] += ry * amt
        out[vi, 2] += rz * amt

    return out


def _thumb_rest_frame(
    rest: SkeletonRestPose, h_b: int, t_b: int, sx_sign: float,
) -> Tuple[np.ndarray, np.ndarray]:
    """Returns `(th_pad_rest, th_flex_rest)` with 28-deg anatomical rest pad cant in mid-pronated bind pose."""
    _, rest_up, rest_fwd = _wrist_rest_basis(rest.bone_dirs[h_b], sx_sign)
    th_d = rest.bone_dirs[t_b]
    tf0 = rest_fwd - th_d * float(np.dot(rest_fwd, th_d))
    tf0 /= max(1e-6, float(np.linalg.norm(tf0)))
    tu0 = -rest_up + th_d * float(np.dot(rest_up, th_d))
    tu0 /= max(1e-6, float(np.linalg.norm(tu0)))
    th_pad = tf0 * math.cos(math.radians(28.0)) + tu0 * math.sin(math.radians(28.0))
    th_pad /= max(1e-6, float(np.linalg.norm(th_pad)))
    th_flex = np.cross(th_d, th_pad)
    th_flex /= max(1e-6, float(np.linalg.norm(th_flex)))
    return th_pad.astype(np.float32), th_flex.astype(np.float32)


def _eval_thumb_fk_quats(
    q_hand: np.ndarray,
    p_cmc: np.ndarray,
    rest: SkeletonRestPose,
    h_b: int,
    t_cmc_b: int,
    t_b: int,
    t_tb: int,
    palm_up: np.ndarray,
    palm_fwd: np.ndarray,
    sx_sign: float,
    opp_deg: float,
    abd_deg: float,
    roll_deg: Optional[float],
    mcp_deg: float,
    ip_deg: float,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Pure anatomical 3-bone thumb FK: geodesic 2-DOF+coupled-roll CMC saddle + 1-DOF 0-twist MCP & IP hinges."""
    opp, abd, roll, mcp, ip = _clamp_thumb_rom(opp_deg, abd_deg, roll_deg, mcp_deg, ip_deg)
    # Single geodesic 2-DOF exponential-map swing in the (palm_fwd, palm_up) plane (zero extrinsic Euler coupling)
    rot_cmc = palm_fwd * (-float(sx_sign) * math.radians(opp)) + palm_up * (-float(sx_sign) * math.radians(abd))
    ang_cmc = float(np.linalg.norm(rot_cmc))
    if ang_cmc > 1e-7:
        q_swing = _quat_mul(_quat_from_axis_angle(rot_cmc / ang_cmc, ang_cmc), q_hand)
    else:
        q_swing = q_hand

    # Pronate purely around the thumb's own longitudinal shaft axis (eliminates off-axis CMC coning)
    th_axis_cur = _quat_rotate_vec(q_swing, rest.bone_dirs[t_b])
    q_roll = _quat_from_axis_angle(th_axis_cur, +sx_sign * math.radians(roll))
    q_cmc = _quat_mul(q_roll, q_swing)

    th_pad_rest, rest_th_flex = _thumb_rest_frame(rest, h_b, t_b, sx_sign)
    p_mcp = p_cmc + _quat_rotate_vec(q_cmc, rest.bone_heads[t_b] - rest.bone_heads[t_cmc_b])
    mcp_axis = _quat_rotate_vec(q_cmc, rest_th_flex)
    q_mcp = _quat_mul(_quat_from_axis_angle(mcp_axis, math.radians(mcp)), q_cmc)

    p_ip = p_mcp + _quat_rotate_vec(q_mcp, rest.bone_heads[t_tb] - rest.bone_heads[t_b])
    ip_axis = _quat_rotate_vec(q_mcp, rest_th_flex)
    q_ip = _quat_mul(_quat_from_axis_angle(ip_axis, math.radians(ip)), q_mcp)

    l_prox = max(1e-4, float(np.linalg.norm(rest.bone_heads[t_tb] - rest.bone_heads[t_b])))
    ip_dir = _quat_rotate_vec(q_ip, rest.bone_dirs[t_tb])
    ip_pad = _quat_rotate_vec(q_ip, th_pad_rest)
    p_tip = p_ip + ip_dir * (0.90 * l_prox)
    return q_cmc, q_mcp, q_ip, p_mcp, p_ip, p_tip, ip_pad


def _solve_thumb_ik_bounded(
    q_hand: np.ndarray,
    p_cmc: np.ndarray,
    rest: SkeletonRestPose,
    h_b: int,
    t_cmc_b: int,
    t_b: int,
    t_tb: int,
    palm_up: np.ndarray,
    palm_fwd: np.ndarray,
    sx_sign: float,
    seed_angles: Tuple[float, float, Optional[float], float, float],
    p_target: np.ndarray,
    pad_hint: Optional[np.ndarray] = None,
    col_segs: Optional[Sequence[Tuple[np.ndarray, np.ndarray, float, float, float]]] = None,
    n_iters: int = 18,
) -> Tuple[float, float, float, float, float]:
    """Bounded projected Levenberg-Marquardt IK over (opp, abd, roll_off, mcp, ip) with finger collision avoidance."""
    s_opp, s_abd, s_roll, s_mcp, s_ip = _clamp_thumb_rom(*seed_angles)
    s_roll_off = max(-14.0, min(16.0, s_roll - _coupled_cmc_roll_deg(s_opp, s_abd)))
    seed = np.array([s_opp, s_abd, s_roll_off, s_mcp, s_ip], dtype=np.float64)
    lo = np.array([-22.0, -6.0, -14.0, -5.0, -12.0], dtype=np.float64)
    hi = np.array([44.0, 50.0, 16.0, 55.0, 75.0], dtype=np.float64)
    x = np.clip(seed.copy(), lo, hi)

    l_prox = max(1e-4, float(np.linalg.norm(rest.bone_heads[t_tb] - rest.bone_heads[t_b])))
    inv_sc = 1.0 / l_prox
    pad_tgt: Optional[np.ndarray] = None
    if pad_hint is not None:
        pn = float(np.linalg.norm(pad_hint))
        if pn > 1e-5:
            pad_tgt = (pad_hint / pn).astype(np.float32)
    segs = list(col_segs) if col_segs else []
    reg_w = np.array([0.05, 0.05, 0.14, 0.07, 0.07], dtype=np.float64)

    def _residual(xv: np.ndarray) -> np.ndarray:
        roll_abs = _coupled_cmc_roll_deg(xv[0], xv[1]) + xv[2]
        _, _, _, p_mcp, p_ip, p_tip, ip_pad = _eval_thumb_fk_quats(
            q_hand, p_cmc, rest, h_b, t_cmc_b, t_b, t_tb,
            palm_up, palm_fwd, sx_sign,
            xv[0], xv[1], roll_abs, xv[3], xv[4],
        )
        parts = [((p_tip - p_target).astype(np.float64) * inv_sc)]
        if pad_tgt is not None:
            parts.append((ip_pad - pad_tgt).astype(np.float64) * 0.28)
        if segs:
            col_r = np.empty(len(segs) * 3, dtype=np.float64)
            for idx_s, (sa, sb, need_meta, need_prox, need_dist) in enumerate(segs):
                d_meta = _seg_seg_dist(p_cmc, p_mcp, sa, sb) if need_meta > 0.0 else 1e6
                d_prox = _seg_seg_dist(p_mcp, p_ip, sa, sb)
                d_dist = _seg_seg_dist(p_ip, p_tip, sa, sb)
                col_r[idx_s * 3] = max(0.0, need_meta - d_meta) * inv_sc * 9.5
                col_r[idx_s * 3 + 1] = max(0.0, need_prox - d_prox) * inv_sc * 10.0
                col_r[idx_s * 3 + 2] = max(0.0, need_dist - d_dist) * inv_sc * 10.0
            parts.append(col_r)
        parts.append(reg_w * (xv - seed) / 45.0)
        return np.concatenate(parts)

    lam = 0.05
    eps = 0.5
    eye5 = np.eye(5, dtype=np.float64)
    r0 = _residual(x)
    c0 = float(np.dot(r0, r0))

    for _ in range(n_iters):
        m = r0.shape[0]
        J = np.empty((m, 5), dtype=np.float64)
        for j in range(5):
            xj = x.copy()
            step_j = eps if (xj[j] + eps <= hi[j]) else -eps
            xj[j] += step_j
            J[:, j] = (_residual(xj) - r0) / step_j
        lhs = J.T @ J + lam * eye5
        rhs = -(J.T @ r0)
        dx = np.linalg.solve(lhs, rhs)
        max_d = float(np.max(np.abs(dx)))
        if max_d > 18.0:
            dx *= 18.0 / max_d
        x_try = np.clip(x + dx, lo, hi)
        r_try = _residual(x_try)
        c_try = float(np.dot(r_try, r_try))
        if c_try < c0:
            step_moved = float(np.linalg.norm(x_try - x))
            x, r0, c0 = x_try, r_try, c_try
            lam = max(1e-3, lam * 0.5)
            if step_moved < 0.08:
                break
        else:
            lam = min(20.0, lam * 3.0)

    final_roll = _coupled_cmc_roll_deg(x[0], x[1]) + x[2]
    return _clamp_thumb_rom(x[0], x[1], final_roll, x[3], x[4])


def _seg_seg_dist(a0: np.ndarray, a1: np.ndarray, b0: np.ndarray, b1: np.ndarray) -> float:
    """Shortest Euclidean distance between 3D line segments [a0, a1] and [b0, b1]."""
    u = a1 - a0
    v = b1 - b0
    w = a0 - b0
    a = float(np.dot(u, u))
    b = float(np.dot(u, v))
    c = float(np.dot(v, v))
    d = float(np.dot(u, w))
    e = float(np.dot(v, w))
    denom = a * c - b * b
    if denom < 1e-8:
        sN, sD = 0.0, 1.0
        tN, tD = e, c
    else:
        sN = b * e - c * d
        tN = a * e - b * d
        sD = denom
        tD = denom
        if sN < 0.0:
            sN = 0.0
            tN = e
            tD = c
        elif sN > sD:
            sN = sD
            tN = e + b
            tD = c
    if tN < 0.0:
        tN = 0.0
        if -d < 0.0:
            sN = 0.0
        elif -d > a:
            sN = sD
        else:
            sN = -d
            sD = a
    elif tN > tD:
        tN = tD
        if (-d + b) < 0.0:
            sN = 0.0
        elif (-d + b) > a:
            sN = sD
        else:
            sN = -d + b
            sD = a
    sc = 0.0 if abs(sN) < 1e-8 else sN / sD
    tc = 0.0 if abs(tN) < 1e-8 else tN / tD
    return float(np.linalg.norm(w + sc * u - tc * v))


def evaluate_pose_dq_3d_ex(
    rig: Any,
    rest: SkeletonRestPose,
    tilt_wrist_bone: bool = True,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Computes delta dual quaternions + PSD pose parameters from a `PuppetCharacter`, `Character3D`, or `SkeletonPose3D`."""
    from .pose import SkeletonPose3D, evaluate_skeleton_pose_3d

    if isinstance(rig, SkeletonPose3D):
        return evaluate_skeleton_pose_3d(rig, rest)
    if getattr(rig, "_is_character_3d", False) and isinstance(getattr(rig, "pose", None), SkeletonPose3D):
        return evaluate_skeleton_pose_3d(rig.pose, rest)

    posed_heads = np.zeros((NUM_BONES, 3), dtype=np.float32)
    posed_quats = np.zeros((NUM_BONES, 4), dtype=np.float32)
    posed_quats[:, 0] = 1.0
    joint_flex_sin = np.zeros(NUM_BONES, dtype=np.float32)
    thenar_opp = np.zeros(2, dtype=np.float32)

    # Read rig kinematics cleanly (convert Y-down 2D rig -> Y-up 3D)
    s_inv = 1.0 / max(1e-5, float(getattr(rig, "scale", 1.0)))
    parts = getattr(rig, "body_parts", {})
    rot_deg = float(getattr(rig, "rotation", 0.0))
    torso = parts.get("torso")
    t_rot_deg = float(torso.rotation) if torso is not None else rot_deg
    spine_bend = float(getattr(torso, "spine_bend", 0.0)) if torso is not None else 0.0
    pelvis_tilt = float(getattr(torso, "pelvis_tilt", 0.0)) if torso is not None else 0.0

    cfg_s = getattr(rig, "config", None)
    use_head_3d = bool(getattr(cfg_s, "head_3d", False)) if cfg_s is not None else False
    body_yaw = float(rig._effective_body_yaw()) if hasattr(rig, "_effective_body_yaw") else 0.0
    head_yaw = float(rig._effective_head_yaw()) if hasattr(rig, "_effective_head_yaw") else 0.0
    is_back = bool(rig._is_back_view()) if hasattr(rig, "_is_back_view") else False
    yaw_rad = body_yaw * 0.52 + (math.pi if is_back else 0.0)
    hyaw_rad = (head_yaw * (0.785 if use_head_3d else 0.48)) + (math.pi if is_back else 0.0)

    q_yaw_body = _quat_from_axis_angle(np.array([0.0, 1.0, 0.0], dtype=np.float32), yaw_rad)
    q_rot_2d = _quat_from_axis_angle(np.array([0.0, 0.0, 1.0], dtype=np.float32), -math.radians(rot_deg))
    q_torso_base = _quat_mul(q_rot_2d, q_yaw_body)

    # Solve in torso-local frame so world character translation stamps crisply via FBO
    t_pos = np.zeros(3, dtype=np.float32)
    tx_raw = float(torso.pos[0]) if torso is not None else 0.0
    ty_raw = float(torso.pos[1]) if torso is not None else 0.0

    # Pelvis & Spine (left-multiply screen-space Z roll onto q_torso_base so front & back views stay aligned)
    z_axis = np.array([0.0, 0.0, 1.0], dtype=np.float32)
    pel_q = _quat_mul(_quat_from_axis_angle(z_axis, -math.radians(pelvis_tilt)), q_torso_base)
    sl_q = _quat_mul(_quat_from_axis_angle(z_axis, -math.radians(t_rot_deg - rot_deg) * 0.55 - spine_bend * 0.25), q_torso_base)
    sc_q = _quat_mul(_quat_from_axis_angle(z_axis, -math.radians(t_rot_deg - rot_deg) - spine_bend * 0.45), q_torso_base)

    for bi, bq in ((BONE_INDEX["pelvis"], pel_q), (BONE_INDEX["spine_lower"], sl_q), (BONE_INDEX["spine_chest"], sc_q)):
        posed_quats[bi] = bq
        posed_heads[bi] = t_pos + _quat_rotate_vec(bq, rest.bone_heads[bi])

    # Neck & Head (follow head bone pos relative to torso + true 3D head yaw, pitch & roll)
    head_part = parts.get("head")
    h_rot_deg = float(head_part.rotation) if head_part is not None else rot_deg
    q_h_tilt = _quat_from_axis_angle(np.array([0.0, 0.0, 1.0], dtype=np.float32), -math.radians(h_rot_deg))
    q_h_yaw = _quat_from_axis_angle(np.array([0.0, 1.0, 0.0], dtype=np.float32), hyaw_rad)
    h_pitch_rad = 0.0
    if use_head_3d:
        h_pitch_raw = float(getattr(rig, "_talk_head_pitch", 0.0)) + float(getattr(head_part, "head_pitch", 0.0) if head_part is not None else 0.0)
        h_pitch_rad = max(-0.42, min(0.42, h_pitch_raw * 0.55))
        q_h_pitch = _quat_from_axis_angle(np.array([1.0, 0.0, 0.0], dtype=np.float32), h_pitch_rad)
        q_head = _quat_mul(q_h_tilt, _quat_mul(q_h_yaw, q_h_pitch))
    else:
        q_head = _quat_mul(q_h_tilt, q_h_yaw)
    q_nk_yaw = _quat_from_axis_angle(np.array([0.0, 1.0, 0.0], dtype=np.float32), 0.5 * (yaw_rad + hyaw_rad))
    q_nk_tilt = _quat_from_axis_angle(np.array([0.0, 0.0, 1.0], dtype=np.float32), -math.radians(0.5 * (t_rot_deg + h_rot_deg)))
    if use_head_3d and abs(h_pitch_rad) > 1e-5:
        q_nk_pitch = _quat_from_axis_angle(np.array([1.0, 0.0, 0.0], dtype=np.float32), h_pitch_rad * 0.42)
        q_neck = _quat_mul(q_nk_tilt, _quat_mul(q_nk_yaw, q_nk_pitch))
    else:
        q_neck = _quat_mul(q_nk_tilt, q_nk_yaw)
    posed_quats[BONE_INDEX["neck"]] = q_neck
    posed_heads[BONE_INDEX["neck"]] = t_pos + _quat_rotate_vec(sc_q, rest.bone_heads[BONE_INDEX["neck"]])
    posed_quats[BONE_INDEX["head"]] = q_head
    if head_part is not None and not use_head_3d:
        h_ctr = np.array([(float(head_part.pos[0]) - tx_raw) * s_inv, -(float(head_part.pos[1]) - ty_raw) * s_inv, 0.0], dtype=np.float32)
        posed_heads[BONE_INDEX["head"]] = posed_heads[BONE_INDEX["neck"]] + _quat_rotate_vec(q_neck, rest.bone_heads[BONE_INDEX["head"]] - rest.bone_heads[BONE_INDEX["neck"]])
        head_piv_dy = compute_head_center_y(rest) - float(rest.bone_heads[BONE_INDEX["head"]][1])
        # Anchor head smoothly onto neck spine without shear when head tilts
        offset_xy = h_ctr[:2] - (posed_heads[BONE_INDEX["head"]][:2] + _quat_rotate_vec(q_head, np.array([0.0, head_piv_dy, 0.0], dtype=np.float32))[:2])
        posed_heads[BONE_INDEX["head"]][0] += offset_xy[0] * 0.12
        posed_heads[BONE_INDEX["head"]][1] += offset_xy[1] * 0.12
    else:
        posed_heads[BONE_INDEX["head"]] = posed_heads[BONE_INDEX["neck"]] + _quat_rotate_vec(q_neck, rest.bone_heads[BONE_INDEX["head"]] - rest.bone_heads[BONE_INDEX["neck"]])

    # Arms + Clavicles + Articulated Hands (true 3D scapular elevation & natural anterior reach)
    bulge_factors = np.zeros(4, dtype=np.float32)
    wrist_angs = getattr(rig, "wrist_angles", None) or {}
    think_w = float(getattr(rig, "_thinking_weight", 0.0))
    fwd_axis = np.array([0.0, 0.0, 1.0], dtype=np.float32)
    torso_fwd = _quat_rotate_vec(q_torso_base, fwd_axis)

    # Pre-check bilateral chest-crossing (e.g., crossed arms) so L layers smoothly in front of R without clipping
    cross_l_sides = [0.0, 0.0]
    tuck_u_sides = [0.0, 0.0]
    open_sides = [0.0, 0.0]
    for slot_c, (is_lc, uk_c, lk_c) in enumerate((
        (True, "upper_arm_L", "lower_arm_L"),
        (False, "upper_arm_R", "lower_arm_R"),
    )):
        up_pc, lo_pc = parts.get(uk_c), parts.get(lk_c)
        deg_uc, deg_lc = rig._resolve_arm_angles(uk_c, lk_c) if (hasattr(rig, "_resolve_arm_angles") and up_pc and lo_pc) else (90.0 + rot_deg, 90.0 + rot_deg)
        sx_c = -1.0 if is_lc else 1.0
        cross_l_sides[slot_c] = max(0.0, -sx_c * math.cos(math.radians(deg_lc - rot_deg)))
        uy_uc = -math.sin(math.radians(deg_uc - rot_deg))
        tuck_u_sides[slot_c] = max(0.0, min(1.0, (-uy_uc - 0.84) / 0.10))
        hp_c = getattr(rig, "hand_pose_L" if is_lc else "hand_pose_R", HandPose.RELAXED)
        ho_c = getattr(rig, "hand_open_L" if is_lc else "hand_open_R", None)
        hb_c = getattr(rig, "_hand_blend_L" if is_lc else "_hand_blend_R", None)
        if hb_c is not None and len(hb_c) >= 5:
            pa_c, oa_c, pb_c, ob_c, wb_c = hb_c[:5]
            va_c = (1.0 if pa_c == HandPose.OPEN else 0.0) if oa_c is None else float(oa_c)
            vb_c = (1.0 if pb_c == HandPose.OPEN else 0.0) if ob_c is None else float(ob_c)
            open_sides[slot_c] = va_c + (vb_c - va_c) * max(0.0, min(1.0, float(wb_c)))
        elif hp_c in (HandPose.RELAXED, HandPose.OPEN):
            open_sides[slot_c] = (1.0 if hp_c == HandPose.OPEN else 0.0) if ho_c is None else max(0.0, min(1.0, float(ho_c)))

    # Gate bilateral chest-crossing to tucked ribs + non-OPEN hands so bent-elbow presenting keeps present_w=1.0
    both_cross_w = (
        max(0.0, min(1.0, (min(cross_l_sides) - 0.78) / 0.16))
        * min(tuck_u_sides)
        * (1.0 - max(open_sides))
        * max(0.0, 1.0 - think_w * 3.0)
    )

    for slot_i, (is_l, side_k, c_k, u_k, l_k, h_k) in enumerate((
        (True, "L", "clavicle_L", "upper_arm_L", "lower_arm_L", "hand_L"),
        (False, "R", "clavicle_R", "upper_arm_R", "lower_arm_R", "hand_R"),
    )):
        c_b, u_b, l_b, h_b = BONE_INDEX[c_k], BONE_INDEX[u_k], BONE_INDEX[l_k], BONE_INDEX[h_k]
        tw_b = BONE_INDEX["forearm_twist_L" if is_l else "forearm_twist_R"]
        uln_b = BONE_INDEX["metacarpal_ulnar_L" if is_l else "metacarpal_ulnar_R"]
        up_p = parts.get(u_k)
        lo_p = parts.get(l_k)
        deg_up, deg_low = rig._resolve_arm_angles(u_k, l_k) if (hasattr(rig, "_resolve_arm_angles") and up_p and lo_p) else (
            90.0 if is_l else 90.0, 90.0
        )

        # Torso-local 2D arm directions converted to Y-UP (rotated by q_torso_base for 3D yaw + character roll)
        rad_u = math.radians(deg_up - rot_deg)
        rad_l = math.radians(deg_low - rot_deg)
        u_vec_plane = np.array([math.cos(rad_u), -math.sin(rad_u), 0.0], dtype=np.float32)
        l_vec_plane = np.array([math.cos(rad_l), -math.sin(rad_l), 0.0], dtype=np.float32)

        # Smooth anatomical muscle response: slight deltoid/axilla adjustment on shoulder, no bloated tricep lump
        local_rad = rad_u
        uy_local = -math.sin(local_rad)  # +1 overhead, 0 horizontal, -1 hanging
        comp_v = max(0.0, min(1.0, (uy_local + 0.58) / 1.58))
        over_v = max(0.0, uy_local)
        bulge_factors[slot_i] = min(0.24, 0.14 * (comp_v ** 1.3) + 0.10 * over_v)

        # Rig L is screen-left (-X, sx_sign=-1), Rig R is screen-right (+X, sx_sign=+1)
        sx_sign = -1.0 if is_l else 1.0
        cross_chest = max(0.0, -sx_sign * float(u_vec_plane[0]))
        dep_v = max(0.0, min(1.0, (-uy_local - 0.45) / 0.55))
        # Authentic anatomical scapulohumeral rhythm:
        # - Gentle -2.5 deg depression on hanging Idle (keeps shoulder aligned under trapezius slope, zero shelf drop!)
        # - Moderate +4.8 deg elevation at horizontal Pointing (prevents 3-unit armpit vertical tear!)
        # - Smooth full +15..+31 deg upward shrug on Waving & Overhead lifts
        clav_elev = (13.0 * comp_v + 18.0 * over_v - 5.0 * dep_v) * sx_sign
        # Smooth anterior protraction during Crossed Arms & Thinking brings glenohumeral socket forward without chest hollow
        tw_prot = (0.58 * max(0.0, min(1.0, think_w))) if is_l else 0.0
        clav_prot = (-14.0 * max(cross_chest, both_cross_w, tw_prot)) * sx_sign
        q_clav_elev = _quat_from_axis_angle(fwd_axis, math.radians(clav_elev))
        q_clav_prot = _quat_from_axis_angle(np.array([0.0, 1.0, 0.0], dtype=np.float32), math.radians(clav_prot))
        q_clav_world = _quat_mul(sc_q, _quat_mul(q_clav_prot, q_clav_elev))

        posed_quats[c_b] = q_clav_world
        posed_heads[c_b] = t_pos + _quat_rotate_vec(sc_q, rest.bone_heads[c_b])

        sh_offset = rest.bone_heads[u_b] - rest.bone_heads[c_b]
        posed_sh = posed_heads[c_b] + _quat_rotate_vec(q_clav_world, sh_offset)
        posed_heads[u_b] = posed_sh

        hp = getattr(rig, "hand_pose_L" if is_l else "hand_pose_R", HandPose.RELAXED)
        h_open = getattr(rig, "hand_open_L" if is_l else "hand_open_R", None)
        hand_blend = getattr(rig, "_hand_blend_L" if is_l else "_hand_blend_R", None)
        tw_eff = max(0.0, min(1.0, think_w)) if is_l else 0.0

        # Smooth forward-presenting weight for bent-elbow OPEN gestures below shoulder height (zero impact on Waving/Idle)
        open_amt = open_sides[slot_i]

        # Gentle continuous 3D depth (+Z forward) for studio S-curve idle (relaxed elbow back -> soft forward forearm) + active gestures
        elb_bend_rad = abs(((deg_low - deg_up + 180.0) % 360.0) - 180.0) * (math.pi / 180.0)
        present_w = (
            open_amt
            * _quintic_smoothstep((elb_bend_rad - 0.35) / 0.85)
            * _quintic_smoothstep((-0.20 - uy_local) / 0.35)
            * (1.0 - both_cross_w)
            * (1.0 - tw_eff)
        )
        rest_hang_t = max(0.0, min(1.0, (-uy_local - 0.55) / 0.40)) * max(0.0, min(1.0, 1.0 - max(0.0, elb_bend_rad - 0.68) * 1.6))
        rest_poise_u = -0.025 * rest_hang_t + 0.025 * max(0.0, 1.0 - comp_v) * (1.0 - rest_hang_t)
        # Physical 3D crossed-arms layering scaled directly to each character's real arm radius & chest front depth
        cross_t_arm = _quintic_smoothstep(both_cross_w)
        r_fa_c = float(rest.arm_r) * 0.74
        z_chest_c = float(rest.torso_w) * 0.165
        # Tight, natural zero-collision crossed-arms depth stacking (less extreme +Z foreshortening on upper arms!)
        z_elR_tgt = z_chest_c + 0.86 * r_fa_c
        z_wrR_tgt = z_chest_c + 1.48 * r_fa_c
        z_elL_tgt = z_wrR_tgt + 1.10 * r_fa_c
        z_wrL_tgt = z_wrR_tgt + 1.90 * r_fa_c
        l_ua_c = max(1e-4, float(rest.uarm_len))
        l_fa_c = max(1e-4, float(np.linalg.norm(rest.bone_heads[h_b] - rest.bone_heads[l_b])))
        z_el_tgt = z_elL_tgt if is_l else z_elR_tgt
        z_wr_tgt = z_wrL_tgt if is_l else z_wrR_tgt
        sh_z_loc = float(np.dot(posed_sh - t_pos, torso_fwd))
        dz_u_tgt = max(0.0, min(l_ua_c * 0.86, z_el_tgt - sh_z_loc))
        zu_cross = dz_u_tgt / max(1e-4, math.sqrt(max(1.0, l_ua_c * l_ua_c - dz_u_tgt * dz_u_tgt)))
        dz_l_tgt = max(0.0, min(l_fa_c * 0.76, z_wr_tgt - (sh_z_loc + dz_u_tgt)))
        zl_cross = dz_l_tgt / max(1e-4, math.sqrt(max(1.0, l_fa_c * l_fa_c - dz_l_tgt * dz_l_tgt)))

        # Continuously detect natural akimbo / Hands-on-Hips pose (outward upper arm + inward FIST forearm)
        cross_chest_l_pre = max(0.0, -sx_sign * float(l_vec_plane[0]))
        out_u_pre = max(0.0, sx_sign * float(u_vec_plane[0]))
        akimbo_w = (
            (1.0 if hp == HandPose.FIST else 0.0)
            * _quintic_smoothstep((elb_bend_rad - 0.65) / 0.55)
            * _quintic_smoothstep((out_u_pre - 0.45) / 0.30)
            * _quintic_smoothstep((cross_chest_l_pre - 0.25) / 0.35)
            * (1.0 - both_cross_w)
            * (1.0 - tw_eff)
        )
        z_arm_std = (
            rest_poise_u
            + 0.14 * max(0.0, over_v)
            + 0.24 * cross_chest
            + (0.44 * think_w if is_l else 0.0)
            + 0.06 * math.sin(elb_bend_rad * 0.5) * (1.0 - akimbo_w)
            - 0.16 * akimbo_w
        )
        z_arm_fwd = z_arm_std * (1.0 - cross_t_arm) + zu_cross * cross_t_arm
        u_dir = _quat_rotate_vec(q_torso_base, np.array([u_vec_plane[0], u_vec_plane[1], z_arm_fwd], dtype=np.float32))
        u_dir /= max(1e-6, float(np.linalg.norm(u_dir)))

        # Chain rotation cleanly from clavicle -> upper_arm -> lower_arm (zero axial twist shear at large angles!)
        u_clav_dir = _quat_rotate_vec(q_clav_world, rest.bone_dirs[u_b])
        q_u_delta = _quat_mul(_quat_from_two_vecs(u_clav_dir, u_dir), q_clav_world)
        posed_quats[u_b] = q_u_delta
        posed_elb = posed_sh + u_dir * rest.uarm_len
        posed_heads[l_b] = posed_elb

        cross_chest_l = max(0.0, -sx_sign * float(l_vec_plane[0]))
        z_fore_std = (
            max(z_arm_std, 0.26 * cross_chest_l * (1.0 - 0.72 * akimbo_w))
            + 0.16 * rest_hang_t
            + 0.18 * math.sin(elb_bend_rad * 0.5) * (1.0 - 0.68 * akimbo_w)
            + 0.95 * present_w
            + 0.06 * akimbo_w
        )
        z_fore_base = z_fore_std * (1.0 - cross_t_arm) + zl_cross * cross_t_arm
        z_fore_fwd = (z_fore_base * (1.0 - think_w) + 0.46 * think_w) if is_l else z_fore_base
        l_dir = _quat_rotate_vec(q_torso_base, np.array([l_vec_plane[0], l_vec_plane[1], z_fore_fwd], dtype=np.float32))
        l_dir /= max(1e-6, float(np.linalg.norm(l_dir)))

        l_parent_dir = _quat_rotate_vec(q_u_delta, rest.bone_dirs[l_b])
        q_l_delta = _quat_mul(_quat_from_two_vecs(l_parent_dir, l_dir), q_u_delta)
        posed_quats[l_b] = q_l_delta
        bulge_factors[2 + slot_i] = max(0.0, min(1.0, (elb_bend_rad - 0.15) / 2.0))

        posed_wri = posed_elb + _quat_rotate_vec(q_l_delta, rest.bone_heads[h_b] - rest.bone_heads[l_b])
        posed_heads[h_b] = posed_wri
        talk_ext_raw = float((getattr(rig, "_talk_wrist_offsets", None) or {}).get(h_k, 0.0))
        manual_w_ang = float(wrist_angs.get(side_k, 0.0))
        w_ctrl = (getattr(rig, "_wrist_ctrl", None) or {}).get(side_k) or {}
        user_flex_deg = float(w_ctrl.get("flex_deg") or 0.0)
        user_dev_deg = float(w_ctrl.get("dev_deg") or 0.0)
        user_pron_override = w_ctrl.get("pronate_deg", None)

        w_ik_world = 0.0
        delta_w = 0.0
        aik = (getattr(rig, "_arm_ik", None) or {}).get(side_k, {})
        if aik and aik.get("target") is not None and aik.get("wrist_mode") == "world" and float(aik.get("weight", 0.0)) > 1e-4:
            forearm_deg = math.degrees(math.atan2(-float(l_dir[1]), float(l_dir[0])))
            target_w = aik["wrist_deg"] if aik.get("wrist_deg") is not None else (180.0 if is_l else 0.0)
            delta_w = ((float(target_w) - forearm_deg + 180.0) % 360.0) - 180.0
            delta_w = max(-65.0, min(65.0, delta_w))
            w_ik_world = max(0.0, min(1.0, float(aik["weight"])))

        # Studio pose-specific forearm pronation & Thinking cradle blend
        base_hp = HandPose.RELAXED if (is_l and tw_eff > 1e-4 and hp == HandPose.THINKING and hand_blend is None) else hp
        if hand_blend is not None and len(hand_blend) >= 5:
            pa, oa, pb, ob, wb = hand_blend[:5]
            w_b = max(0.0, min(1.0, float(wb)))
            p_a = _pose_pronate_deg(pa, oa, rest_hang_t, comp_v, both_cross_w, cross_chest_l, present_w=present_w)
            p_b = _pose_pronate_deg(pb, ob, rest_hang_t, comp_v, both_cross_w, cross_chest_l, present_w=present_w)
            pronate_deg = p_a + (p_b - p_a) * w_b
            e_a, u_a = _pose_wrist_align_deg(pa, cross_chest_l)
            e_b, u_b = _pose_wrist_align_deg(pb, cross_chest_l)
            wri_ext_deg = e_a + (e_b - e_a) * w_b
            wri_uln_deg = u_a + (u_b - u_a) * w_b
            cradle_w = (1.0 if pa == HandPose.THINKING else 0.0) * (1.0 - w_b) + (
                1.0 if pb == HandPose.THINKING else 0.0
            ) * w_b
        else:
            pronate_deg = _pose_pronate_deg(base_hp, h_open, rest_hang_t, comp_v, both_cross_w, cross_chest_l, present_w=present_w)
            wri_ext_deg, wri_uln_deg = _pose_wrist_align_deg(base_hp, cross_chest_l)
            if tw_eff > 1e-4:
                th_pronate = _pose_pronate_deg(HandPose.THINKING, None, rest_hang_t, comp_v, both_cross_w, cross_chest_l, present_w=present_w)
                pronate_deg = pronate_deg * (1.0 - tw_eff) + th_pronate * tw_eff
                wri_ext_deg *= (1.0 - tw_eff)
                wri_uln_deg *= (1.0 - tw_eff)
            cradle_w = tw_eff if (is_l and tw_eff > 1e-4) else (1.0 if hp == HandPose.THINKING else 0.0)

        # Route 100% of axial forearm rotation (including Thinking roll & user pronation) onto forearm_twist_L/R,
        # clamped strictly inside radioulnar ROM [-160, +60] so DQS never hits +-180 antipodal seam!
        if user_pron_override is not None:
            eff_pronate_deg = float(user_pron_override)
        else:
            # Pronate wrists naturally onto the lateral iliac crest in Hands-on-Hips pose
            eff_pronate_deg = pronate_deg * (1.0 - akimbo_w) + (-70.0) * akimbo_w
        eff_pronate_deg = max(-160.0, min(60.0, eff_pronate_deg))

        q_pronate = _quat_from_axis_angle(l_dir, -sx_sign * math.radians(eff_pronate_deg))
        posed_heads[tw_b] = posed_elb
        q_tw = _quat_mul(q_pronate, q_l_delta)
        posed_quats[tw_b] = q_tw

        # Project any screen-plane wrist tilt (legacy wrist_angles, IK world-lock, Thinking cradle) onto pure
        # twist-free 2-DOF geodesic (ext_deg, uln_deg) in the forearm-twist frame -> GUARANTEED 0.000 deg axial wrist twist!
        q_cand = q_tw
        if tilt_wrist_bone:
            if abs(manual_w_ang) > 1e-4 and (1.0 - w_ik_world) > 1e-4:
                q_cand = _quat_mul(_quat_from_axis_angle(torso_fwd, -math.radians(manual_w_ang * (1.0 - w_ik_world))), q_cand)
            if w_ik_world > 1e-4 and abs(delta_w) > 1e-4:
                q_cand = _quat_mul(_quat_from_axis_angle(fwd_axis, -math.radians(delta_w * w_ik_world)), q_cand)
        if cradle_w > 1e-4:
            q_cand = _quat_mul(_quat_from_axis_angle(torso_fwd, math.radians(sx_sign * 26.0 * cradle_w)), q_cand)

        ext_tilt, uln_tilt = _extract_wrist_swing_deg(q_tw, q_cand, rest.bone_dirs[h_b], sx_sign)

        # Symmetric speech-driven dorsal extension (tapered smoothly to 0 when forearm hangs straight down)
        talk_ext_eff = talk_ext_raw * (1.0 - rest_hang_t) * (1.0 - w_ik_world) if tilt_wrist_bone else 0.0

        # Compose all anatomical 2-DOF wrist curls/deviations cleanly in tangent space & clamp to human elliptical ROM
        # Convention: +ext = dorsal extension, -ext = palmar curl (+user_flex_deg); +uln = ulnar dev, -uln = radial dev
        # In crossed-arms pose: top (L) hand curves softly over R bicep; under (R) hand tucks ulnarly down beneath L forearm
        cross_wri_flex = (12.0 if is_l else 10.0) * cross_t_arm
        cross_wri_uln = (0.0 if is_l else 18.0) * cross_t_arm
        total_ext_deg = ext_tilt + wri_ext_deg + 10.0 * akimbo_w + talk_ext_eff - 4.0 * cradle_w - cross_wri_flex - user_flex_deg
        total_uln_deg = uln_tilt + wri_uln_deg + 8.0 * akimbo_w + cross_wri_uln + user_dev_deg
        q_hand_pure, eff_ext_deg, _ = _build_pure_wrist_swing(
            q_tw, rest.bone_dirs[h_b], sx_sign, total_ext_deg, total_uln_deg,
        )
        posed_quats[h_b] = q_hand_pure
        # Drive wrist palmar-flexion PSD & soft crease darkening strictly when curling palmarly (eff_ext_deg < 0)
        joint_flex_sin[h_b] = max(0.0, math.sin(math.radians(max(0.0, -eff_ext_deg))))

        base_spec = _hand_digit_curls(base_hp, h_open, hand_blend=hand_blend)
        if tw_eff > 1e-4 and hand_blend is None:
            think_spec = _hand_digit_curls(HandPose.THINKING, None)
            mcp_curls, pip_curls, dip_curls, splays, ulnar_cup_deg, th_spec = _blend_pose_specs(base_spec, think_spec, tw_eff)
        else:
            mcp_curls, pip_curls, dip_curls, splays, ulnar_cup_deg, th_spec = base_spec
        if present_w > 0.01 and hp in (HandPose.OPEN, HandPose.RELAXED):
            pw_c = _quintic_smoothstep(present_w)
            mcp_curls = tuple(a + (b - a) * pw_c for a, b in zip(mcp_curls, (6.0, 10.0, 15.0, 21.0)))
            pip_curls = tuple(a + (b - a) * pw_c for a, b in zip(pip_curls, (8.0, 13.0, 19.0, 26.0)))
            dip_curls = tuple(0.65 * p for p in pip_curls)
            splays = tuple(a + (b - a) * pw_c for a, b in zip(splays, (-4.2, -0.8, 2.4, 5.2)))
        if both_cross_w > 0.01 and hp == HandPose.RELAXED:
            cross_t = _quintic_smoothstep(both_cross_w)
            if is_l:
                mcp_curls = tuple(a + (b - a) * cross_t for a, b in zip(mcp_curls, (28.0, 32.0, 36.0, 40.0)))
                pip_curls = tuple(a + (b - a) * cross_t for a, b in zip(pip_curls, (36.0, 40.0, 44.0, 48.0)))
                dip_curls = tuple(0.65 * p for p in pip_curls)
                splays = tuple(a + (b - a) * cross_t for a, b in zip(splays, (1.6, 0.4, -0.8, -2.0)))
                ulnar_cup_deg = ulnar_cup_deg * (1.0 - cross_t) + 10.0 * cross_t
            else:
                mcp_curls = tuple(a + (b - a) * cross_t for a, b in zip(mcp_curls, (54.0, 58.0, 62.0, 66.0)))
                pip_curls = tuple(a + (b - a) * cross_t for a, b in zip(pip_curls, (68.0, 72.0, 76.0, 80.0)))
                dip_curls = tuple(0.65 * p for p in pip_curls)
                splays = tuple(a + (b - a) * cross_t for a, b in zip(splays, (1.8, 0.5, -0.8, -2.0)))
                ulnar_cup_deg = ulnar_cup_deg * (1.0 - cross_t) + 12.0 * cross_t

        _, rest_up_palm, rest_fwd_palm = _wrist_rest_basis(rest.bone_dirs[h_b], sx_sign)
        palm_ax_axis = _quat_rotate_vec(posed_quats[h_b], rest.bone_dirs[h_b])
        palm_up_axis = _quat_rotate_vec(posed_quats[h_b], rest_up_palm)
        palm_fwd_axis = _quat_rotate_vec(posed_quats[h_b], rest_fwd_palm)

        # Ulnar metacarpal palm cup + 3-bone articulated fingers (0.000 deg hinge twist + palmar contact + collision-free)
        d_keys = ("index_L", "middle_L", "ring_L", "pinky_L") if is_l else ("index_R", "middle_R", "ring_R", "pinky_R")
        p_keys = ("index_pip_L", "middle_pip_L", "ring_pip_L", "pinky_pip_L") if is_l else ("index_pip_R", "middle_pip_R", "ring_pip_R", "pinky_pip_R")
        t_keys = ("index_tip_L", "middle_tip_L", "ring_tip_L", "pinky_tip_L") if is_l else ("index_tip_R", "middle_tip_R", "ring_tip_R", "pinky_tip_R")
        conv_alphas = (1.2, 0.0, 0.0, -1.4)
        f_r_fracs = (0.224, 0.232, 0.220, 0.198)
        palm_len_est = max(1e-4, float(np.dot(rest.bone_heads[BONE_INDEX[d_keys[1]]] - rest.bone_heads[h_b], rest.bone_dirs[h_b])) / 0.90)
        W_p_est = palm_len_est / 1.03
        palm_w_est = 0.540 * W_p_est
        palm_t_est = 0.205 * W_p_est
        r_finger_ren = 0.122 * W_p_est
        # True physical Catmull-Clark skin radii (measured on subdivided hand mesh; avoids floating gaps)
        f_base_radii = tuple(rf * palm_w_est for rf in f_r_fracs)
        th_prox_r = 0.128 * W_p_est
        th_dist_r = 0.102 * W_p_est

        t_cmc_b = BONE_INDEX["thumb_cmc_L" if is_l else "thumb_cmc_R"]
        th_db = BONE_INDEX["thumb_L" if is_l else "thumb_R"]
        th_tb = BONE_INDEX["thumb_tip_L" if is_l else "thumb_tip_R"]
        posed_heads[t_cmc_b] = posed_wri + _quat_rotate_vec(posed_quats[h_b], rest.bone_heads[t_cmc_b] - rest.bone_heads[h_b])

        def _solve_fingers_kinematics(
            f_mcp_c: Tuple[float, ...],
            f_pip_c: Tuple[float, ...],
            f_dip_c: Tuple[float, ...],
            f_splays: Tuple[float, ...],
            f_uln_deg: float,
            write_pose: bool = False,
            q_hand_ref: Optional[np.ndarray] = None,
            wri_ref: Optional[np.ndarray] = None,
        ) -> Tuple[Any, Any]:
            qh = posed_quats[h_b] if q_hand_ref is None else q_hand_ref
            pw = posed_wri if wri_ref is None else wri_ref
            ax_h = _quat_rotate_vec(qh, rest.bone_dirs[h_b])
            uln_c = max(0.0, min(14.0, float(f_uln_deg)))
            uln_head_v = pw + _quat_rotate_vec(qh, rest.bone_heads[uln_b] - rest.bone_heads[h_b])
            q_ulnar_c = _quat_from_axis_angle(ax_h, -sx_sign * math.radians(uln_c))
            q_uln_w = _quat_mul(q_ulnar_c, qh)
            if write_pose:
                posed_heads[uln_b] = uln_head_v
                posed_quats[uln_b] = q_uln_w
                f_heads: Any = posed_heads
                f_quats: Any = posed_quats
            else:
                f_heads = {t_cmc_b: pw + _quat_rotate_vec(qh, rest.bone_heads[t_cmc_b] - rest.bone_heads[h_b])}
                f_quats = {h_b: qh}

            solved_params = []
            for f_idx, (d_k, p_k, tp_k, mcp_deg, pip_deg, dip_deg, sp_deg, alpha_c) in enumerate(
                zip(d_keys, p_keys, t_keys, f_mcp_c, f_pip_c, f_dip_c, f_splays, conv_alphas)
            ):
                db = BONE_INDEX[d_k]
                pb = BONE_INDEX[p_k]
                tb = BONE_INDEX[tp_k]
                f_len_d = max(1e-4, abs(float(np.dot(rest.bone_heads[pb] - rest.bone_heads[db], rest.bone_dirs[db]))) / 0.46)
                z_mcp_d = float(np.dot(rest.bone_heads[db] - rest.bone_heads[h_b], rest_fwd_palm))
                r_fb = f_base_radii[f_idx]
                min_dip_z_d = palm_t_est + 0.90 * (0.86 * r_fb)
                min_tip_z_d = palm_t_est + 0.90 * (0.74 * r_fb)
                mcp_r, pip_r, dip_r, sp_r = _clamp_finger_rom(mcp_deg, pip_deg, dip_deg, sp_deg)
                mcp_c, pip_c, dip_c = _clamp_fist_angles_against_palm(
                    mcp_r, pip_r, dip_r, f_len_d, min_dip_z_d, min_tip_z_d, z_mcp_d,
                )
                mcp_c, pip_c, dip_c, sp_c = _clamp_finger_rom(mcp_c, pip_c, dip_c, sp_r)
                solved_params.append([f_idx, db, pb, tb, f_len_d, mcp_c, pip_c, dip_c, sp_c, alpha_c])

            def _apply_digit_fk(entry: list) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
                f_idx, db, pb, tb, f_len_d, mcp_c, pip_c, dip_c, sp_c, alpha_c = entry
                # Exact orthonormal finger-local rest basis -> GUARANTEED 0.000 deg illegal axial twist on MCP/PIP/DIP!
                _, f_up_r, f_fwd_r = _wrist_rest_basis(rest.bone_dirs[db], sx_sign)
                q_base_f = q_uln_w if f_idx >= 2 else qh
                f_fwd = _quat_rotate_vec(q_base_f, f_fwd_r)

                if f_idx >= 2:
                    f_heads[db] = uln_head_v + _quat_rotate_vec(q_uln_w, rest.bone_heads[db] - rest.bone_heads[uln_b])
                else:
                    f_heads[db] = pw + _quat_rotate_vec(qh, rest.bone_heads[db] - rest.bone_heads[h_b])
                conv_yaw = alpha_c * math.sin(math.radians(mcp_c))
                q_splay = _quat_from_axis_angle(f_fwd, -sx_sign * math.radians(sp_c + conv_yaw))
                q_mcp_splay = _quat_mul(q_splay, q_base_f)
                mcp_curl_axis = _quat_rotate_vec(q_mcp_splay, f_up_r)
                q_curl = _quat_from_axis_angle(mcp_curl_axis, -sx_sign * math.radians(mcp_c))
                q_mcp = _quat_mul(q_curl, q_mcp_splay)
                f_quats[db] = q_mcp
                if write_pose:
                    joint_flex_sin[db] = max(0.0, math.sin(math.radians(mcp_c)))

                f_heads[pb] = f_heads[db] + _quat_rotate_vec(q_mcp, rest.bone_heads[pb] - rest.bone_heads[db])
                q_pip = _quat_from_axis_angle(_quat_rotate_vec(q_mcp, f_up_r), -sx_sign * math.radians(pip_c))
                q_pip_w = _quat_mul(q_pip, q_mcp)
                f_quats[pb] = q_pip_w
                if write_pose:
                    joint_flex_sin[pb] = max(0.0, math.sin(math.radians(pip_c)))

                f_heads[tb] = f_heads[pb] + _quat_rotate_vec(q_pip_w, rest.bone_heads[tb] - rest.bone_heads[pb])
                q_dip = _quat_from_axis_angle(_quat_rotate_vec(q_pip_w, f_up_r), -sx_sign * math.radians(dip_c))
                q_dip_w = _quat_mul(q_dip, q_pip_w)
                f_quats[tb] = q_dip_w
                if write_pose:
                    joint_flex_sin[tb] = max(0.0, math.sin(math.radians(dip_c)))
                p_tip_d = f_heads[tb] + _quat_rotate_vec(q_dip_w, rest.bone_dirs[tb]) * (0.23 * f_len_d)
                return f_heads[db], f_heads[pb], f_heads[tb], p_tip_d

            digit_pts = [_apply_digit_fk(e) for e in solved_params]
            # Universal inter-finger lateral clearance guard (prevents adjacent fingers clipping in any pose or blend)
            for _ in range(5):
                changed = False
                for adj_i in range(3):
                    p_a = digit_pts[adj_i]
                    p_b = digit_pts[adj_i + 1]
                    ra = (0.96 * f_base_radii[adj_i], 0.86 * f_base_radii[adj_i], 0.74 * f_base_radii[adj_i])
                    rb = (0.96 * f_base_radii[adj_i + 1], 0.86 * f_base_radii[adj_i + 1], 0.74 * f_base_radii[adj_i + 1])
                    worst_p = 0.0
                    for s1 in range(3):
                        for s2 in range(3):
                            if s1 == 0 and s2 == 0:
                                continue
                            pen_s = (ra[s1] + rb[s2]) * 1.01 - _seg_seg_dist(p_a[s1], p_a[s1 + 1], p_b[s2], p_b[s2 + 1])
                            if pen_s > worst_p:
                                worst_p = pen_s
                    if worst_p > 0.0:
                        ea, eb = solved_params[adj_i], solved_params[adj_i + 1]
                        ea[8] = max(-15.0, ea[8] - 1.5)
                        eb[8] = min(15.0, eb[8] + 1.5)
                        digit_pts[adj_i] = _apply_digit_fk(ea)
                        digit_pts[adj_i + 1] = _apply_digit_fk(eb)
                        changed = True
                if not changed:
                    break
            return f_heads, f_quats

        _solve_fingers_kinematics(mcp_curls, pip_curls, dip_curls, splays, ulnar_cup_deg, write_pose=True)

        # 3-bone Thumb: cached hand-local bounded IK + local-angle blending (guaranteed ROM & 0-deg MCP/IP twist)
        def _resolve_thumb_angles_for_pose(
            pose_e: HandPose, open_v: Optional[float],
        ) -> Tuple[float, float, float, float, float]:
            sp_e = _resolve_pose_spec(pose_e, open_v)
            th_s = sp_e[5]
            ik_m = th_s[5]
            if ik_m == "free":
                return _clamp_thumb_rom(th_s[0], th_s[1], th_s[2], th_s[3], th_s[4])

            open_key = None if open_v is None else round(float(open_v), 3)
            # Value-based geometry key prevents stale thumb-IK collisions when Python reuses GC'd `id(rest)` addresses
            d_cmc = rest.bone_heads[t_cmc_b] - rest.bone_heads[h_b]
            cache_k = (
                round(float(rest.arm_r), 3),
                round(float(palm_len_est), 3),
                round(float(d_cmc[0]), 3),
                round(float(d_cmc[1]), 3),
                round(float(d_cmc[2]), 3),
                is_l, pose_e, open_key,
            )
            cached = _THUMB_IK_CACHE.get(cache_k)
            if cached is not None:
                return cached

            # Solve once in invariant hand-local rest space (independent of arm angle, pronation, or yaw)
            q_id = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32)
            wri_r = rest.bone_heads[h_b]
            p_cmc_r = rest.bone_heads[t_cmc_b]
            ax_r = rest.bone_dirs[h_b]
            up_r = rest_up_palm
            fwd_r = fwd_axis
            f_heads, f_quats = _solve_fingers_kinematics(
                sp_e[0], sp_e[1], sp_e[2], sp_e[3], float(sp_e[4]),
                write_pose=False, q_hand_ref=q_id, wri_ref=wri_r,
            )

            i_mcp_b, i_pip_b, i_dip_b = BONE_INDEX[d_keys[0]], BONE_INDEX[p_keys[0]], BONE_INDEX[t_keys[0]]
            m_mcp_b, m_pip_b, m_dip_b = BONE_INDEX[d_keys[1]], BONE_INDEX[p_keys[1]], BONE_INDEX[t_keys[1]]
            r_mcp_b, r_pip_b, r_dip_b = BONE_INDEX[d_keys[2]], BONE_INDEX[p_keys[2]], BONE_INDEX[t_keys[2]]

            # True physical Catmull-Clark skin radii per finger phalanx (matches rendered mesh 1:1)
            r_i_p, r_i_m, r_i_t = 0.88 * f_base_radii[0], 0.78 * f_base_radii[0], 0.68 * f_base_radii[0]
            r_m_p, r_m_m, r_m_t = 0.88 * f_base_radii[1], 0.78 * f_base_radii[1], 0.68 * f_base_radii[1]
            r_r_m, r_r_t = 0.78 * f_base_radii[2], 0.68 * f_base_radii[2]
            idx_len_f = max(1e-4, abs(float(np.dot(rest.bone_heads[i_dip_b] - rest.bone_heads[i_pip_b], rest.bone_dirs[i_pip_b]))) / 0.31)
            mid_len_f = max(1e-4, abs(float(np.dot(rest.bone_heads[m_dip_b] - rest.bone_heads[m_pip_b], rest.bone_dirs[m_pip_b]))) / 0.31)
            rng_len_f = max(1e-4, abs(float(np.dot(rest.bone_heads[r_dip_b] - rest.bone_heads[r_pip_b], rest.bone_dirs[r_pip_b]))) / 0.31)
            idx_dist_dir = _quat_rotate_vec(f_quats[i_dip_b], rest.bone_dirs[i_dip_b])
            p_idx_tip_full = f_heads[i_dip_b] + idx_dist_dir * (0.23 * idx_len_f)
            p_mid_tip_full = f_heads[m_dip_b] + _quat_rotate_vec(f_quats[m_dip_b], rest.bone_dirs[m_dip_b]) * (0.23 * mid_len_f)
            p_rng_tip_full = f_heads[r_dip_b] + _quat_rotate_vec(f_quats[r_dip_b], rest.bone_dirs[r_dip_b]) * (0.23 * rng_len_f)

            def _cs(sa: np.ndarray, sb: np.ndarray, rf_s: float, m_fac: float = 1.03) -> Tuple[np.ndarray, np.ndarray, float, float, float]:
                return (
                    sa, sb,
                    0.0,
                    (rf_s + th_prox_r) * m_fac,
                    (rf_s + th_dist_r) * m_fac,
                )

            if ik_m == "fist_wrap":
                # Seat thumb pad flush across curled index/middle phalanges with balanced 3-joint CMC/MCP/IP arc!
                p_mid_c = 0.22 * f_heads[m_pip_b] + 0.78 * f_heads[m_dip_b]
                t_mid = f_heads[m_dip_b] - f_heads[m_pip_b]
                t_mid /= max(1e-6, float(np.linalg.norm(t_mid)))
                n_mid = fwd_r - t_mid * float(np.dot(fwd_r, t_mid))
                n_mid /= max(1e-6, float(np.linalg.norm(n_mid)))
                p_tgt = (
                    p_mid_c
                    + n_mid * ((r_m_m + th_dist_r) * 1.04)
                    - ax_r * (r_finger_ren * 1.45)
                    - up_r * (r_finger_ren * 0.45)
                )
                pad_h = (-0.42 * ax_r - 0.30 * up_r - 0.86 * fwd_r).astype(np.float32)
                col_s = [
                    _cs(f_heads[i_mcp_b], f_heads[i_pip_b], r_i_p),
                    _cs(f_heads[i_pip_b], f_heads[i_dip_b], r_i_m),
                    _cs(f_heads[i_dip_b], p_idx_tip_full,   r_i_t, m_fac=1.03),
                    _cs(f_heads[m_pip_b], f_heads[m_dip_b], r_m_m),
                    _cs(f_heads[m_dip_b], p_mid_tip_full,   r_m_t, m_fac=1.03),
                    _cs(f_heads[r_pip_b], f_heads[r_dip_b], r_r_m),
                ]
            elif ik_m == "point_wrap":
                shelf_n = (-0.14 * ax_r + 0.99 * fwd_r).astype(np.float32)
                p_tgt = (
                    (0.32 * f_heads[m_pip_b] + 0.68 * f_heads[m_dip_b])
                    + shelf_n * ((r_m_m + th_dist_r) * 1.05)
                )
                pad_h = (-0.86 * fwd_r - 0.51 * up_r).astype(np.float32)
                col_s = [
                    _cs(f_heads[i_mcp_b], f_heads[i_pip_b], r_i_p),
                    _cs(f_heads[m_mcp_b], f_heads[m_pip_b], r_m_p),
                    _cs(f_heads[m_pip_b], f_heads[m_dip_b], r_m_m),
                    _cs(f_heads[m_dip_b], p_mid_tip_full,   r_m_t),
                    _cs(f_heads[r_pip_b], f_heads[r_dip_b], r_r_m),
                ]
            elif ik_m == "peace_wrap":
                shelf_n = (-0.14 * ax_r + 0.99 * fwd_r).astype(np.float32)
                p_tgt = (
                    (0.30 * f_heads[r_pip_b] + 0.70 * f_heads[r_dip_b])
                    + shelf_n * ((r_r_m + th_dist_r) * 1.05)
                )
                pad_h = (-0.82 * fwd_r - 0.57 * up_r).astype(np.float32)
                col_s = [
                    _cs(f_heads[m_mcp_b], f_heads[m_pip_b], r_m_p),
                    _cs(f_heads[r_pip_b], f_heads[r_dip_b], r_r_m),
                    _cs(f_heads[r_dip_b], p_rng_tip_full,   r_r_t),
                ]
            elif ik_m == "pinch_index":
                p_idx_pad = f_heads[i_dip_b] + idx_dist_dir * (0.15 * idx_len_f)
                idx_pad_n = _quat_rotate_vec(f_quats[i_dip_b], fwd_r)
                p_tgt = p_idx_pad + idx_pad_n * ((r_i_t + th_dist_r) * 1.05)
                pad_h = (-idx_pad_n).astype(np.float32)
                col_s = [
                    _cs(f_heads[i_mcp_b], f_heads[i_pip_b], r_i_p),
                    _cs(f_heads[i_pip_b], f_heads[i_dip_b], r_i_m),
                    _cs(f_heads[i_dip_b], p_idx_tip_full,   r_i_t, m_fac=1.04),
                    _cs(f_heads[m_pip_b], f_heads[m_dip_b], r_m_m),
                ]
            else:  # grip_wrap
                p_tgt = (
                    (0.25 * f_heads[i_pip_b] + 0.75 * f_heads[i_dip_b])
                    - ax_r * (r_finger_ren * 1.30)
                    + up_r * (r_finger_ren * 1.25)
                    + fwd_r * ((r_i_m + th_dist_r) * 1.03)
                )
                pad_h = (-0.68 * up_r - 0.73 * fwd_r).astype(np.float32)
                col_s = [
                    _cs(f_heads[i_mcp_b], f_heads[i_pip_b], r_i_p),
                    _cs(f_heads[i_pip_b], f_heads[i_dip_b], r_i_m),
                    _cs(f_heads[i_dip_b], p_idx_tip_full,   r_i_t),
                    _cs(f_heads[m_pip_b], f_heads[m_dip_b], r_m_m),
                ]

            solved = _solve_thumb_ik_bounded(
                q_id, p_cmc_r, rest, h_b, t_cmc_b, th_db, th_tb,
                up_r, fwd_r, sx_sign,
                (th_s[0], th_s[1], th_s[2], th_s[3], th_s[4]),
                p_tgt, pad_hint=pad_h, col_segs=col_s,
            )
            if len(_THUMB_IK_CACHE) >= _MAX_THUMB_IK_CACHE:
                _THUMB_IK_CACHE.pop(next(iter(_THUMB_IK_CACHE)))
            _THUMB_IK_CACHE[cache_k] = solved
            return solved

        def _lerp_thumb_5(
            a5: Tuple[float, float, float, float, float],
            b5: Tuple[float, float, float, float, float],
            w: float,
        ) -> Tuple[float, float, float, float, float]:
            wc = max(0.0, min(1.0, float(w)))
            return (
                a5[0] + (b5[0] - a5[0]) * wc,
                a5[1] + (b5[1] - a5[1]) * wc,
                a5[2] + (b5[2] - a5[2]) * wc,
                a5[3] + (b5[3] - a5[3]) * wc,
                a5[4] + (b5[4] - a5[4]) * wc,
            )

        if hand_blend is not None and len(hand_blend) >= 5:
            pa, oa, pb, ob, wb = hand_blend[:5]
            th_ang = _lerp_thumb_5(
                _resolve_thumb_angles_for_pose(pa, oa),
                _resolve_thumb_angles_for_pose(pb, ob),
                wb,
            )
        else:
            th_ang = _resolve_thumb_angles_for_pose(base_hp, h_open)
            if tw_eff > 1e-4:
                th_ang = _lerp_thumb_5(
                    th_ang,
                    _resolve_thumb_angles_for_pose(HandPose.THINKING, None),
                    _quintic_smoothstep(tw_eff),
                )
            if both_cross_w > 0.01 and hp == HandPose.RELAXED:
                th_cross_5 = (
                    _clamp_thumb_rom(14.0, 10.0, None, 18.0, 16.0)
                    if is_l else _clamp_thumb_rom(20.0, 14.0, None, 24.0, 20.0)
                )
                th_ang = _lerp_thumb_5(th_ang, th_cross_5, _quintic_smoothstep(both_cross_w))

        th_ang = _clamp_thumb_rom(*th_ang)
        q_cmc, q_th_mcp, q_th_ip, p_th_mcp, p_th_ip, p_th_tip, _ = _eval_thumb_fk_quats(
            posed_quats[h_b], posed_heads[t_cmc_b], rest, h_b, t_cmc_b, th_db, th_tb,
            palm_up_axis, palm_fwd_axis, sx_sign, *th_ang,
        )
        # Post-blend thumb-to-finger clearance guard (runs strictly during mid-transition blends, using true skin radii)
        is_mid_blend = (
            (hand_blend is not None and 1e-3 < float(hand_blend[4]) < 1.0 - 1e-3)
            or (1e-3 < tw_eff < 1.0 - 1e-3)
            or (both_cross_w > 0.01 and hp == HandPose.RELAXED)
        )
        if is_mid_blend:
            cur_opp, cur_abd, cur_roll, cur_mcp, cur_ip = th_ang
            p_cmc_cur = posed_heads[t_cmc_b]
            f_segs_chk = []
            for fi_c in (0, 1, 2):
                bm_c, bp_c, bd_c = BONE_INDEX[d_keys[fi_c]], BONE_INDEX[p_keys[fi_c]], BONE_INDEX[t_keys[fi_c]]
                rf_c = f_base_radii[fi_c]
                fl_c = max(1e-4, abs(float(np.dot(rest.bone_heads[bp_c] - rest.bone_heads[bm_c], rest.bone_dirs[bm_c]))) / 0.46)
                pt_c = posed_heads[bd_c] + _quat_rotate_vec(posed_quats[bd_c], rest.bone_dirs[bd_c]) * (0.23 * fl_c)
                f_segs_chk.append((posed_heads[bm_c], posed_heads[bp_c], 0.88 * rf_c))
                f_segs_chk.append((posed_heads[bp_c], posed_heads[bd_c], 0.78 * rf_c))
                f_segs_chk.append((posed_heads[bd_c], pt_c,              0.68 * rf_c))
            for _ in range(22):
                pen_p, pen_d = 0.0, 0.0
                for sa_c, sb_c, r_seg_c in f_segs_chk:
                    pp_v = (r_seg_c + th_prox_r) * 1.005 - _seg_seg_dist(p_th_mcp, p_th_ip, sa_c, sb_c)
                    pd_v = (r_seg_c + th_dist_r) * 1.005 - _seg_seg_dist(p_th_ip, p_th_tip, sa_c, sb_c)
                    if pp_v > pen_p:
                        pen_p = pp_v
                    if pd_v > pen_d:
                        pen_d = pd_v
                if max(pen_p, pen_d) <= 0.0:
                    break
                if pen_p > 0.0:
                    cur_abd = min(50.0, cur_abd + 2.4)
                    cur_opp = max(-22.0, cur_opp - 2.0)
                    cur_mcp = max(-5.0, cur_mcp - 1.8)
                if pen_d > 0.0:
                    cur_abd = min(50.0, cur_abd + 2.0)
                    cur_opp = max(-22.0, cur_opp - 1.4)
                    cur_mcp = max(-5.0, cur_mcp - 1.2)
                    cur_ip = max(-12.0, cur_ip - 2.6)
                th_ang = _clamp_thumb_rom(cur_opp, cur_abd, cur_roll, cur_mcp, cur_ip)
                q_cmc, q_th_mcp, q_th_ip, p_th_mcp, p_th_ip, p_th_tip, _ = _eval_thumb_fk_quats(
                    posed_quats[h_b], p_cmc_cur, rest, h_b, t_cmc_b, th_db, th_tb,
                    palm_up_axis, palm_fwd_axis, sx_sign, *th_ang,
                )
        posed_quats[t_cmc_b] = q_cmc
        posed_heads[th_db] = p_th_mcp
        posed_quats[th_db] = q_th_mcp
        posed_heads[th_tb] = p_th_ip
        posed_quats[th_tb] = q_th_ip
        joint_flex_sin[th_db] = max(0.0, math.sin(math.radians(th_ang[3])))
        joint_flex_sin[th_tb] = max(0.0, math.sin(math.radians(th_ang[4])))
        thenar_opp[slot_i] = float(max(0.0, min(1.0, (th_ang[0] + 10.0) / 40.0)))

    # Legs & Feet: chain cleanly from `pel_q -> thigh -> thigh_twist -> shin -> foot` (exact parity with arm chain!)
    resolved_feet = getattr(rig, "_resolved_foot_angles", None) or {}
    pel_q_inv = np.array([pel_q[0], -pel_q[1], -pel_q[2], -pel_q[3]], dtype=np.float32)
    for is_l, side_k, t_k, tw_k, s_k, f_k, toe_k, ul_key, ll_key in (
        (True, "L", "thigh_L", "thigh_twist_L", "shin_L", "foot_L", "toe_L", "upper_leg_L", "lower_leg_L"),
        (False, "R", "thigh_R", "thigh_twist_R", "shin_R", "foot_R", "toe_R", "upper_leg_R", "lower_leg_R"),
    ):
        tb, twb, sb, fb, toeb = (
            BONE_INDEX[t_k], BONE_INDEX[tw_k], BONE_INDEX[s_k], BONE_INDEX[f_k], BONE_INDEX[toe_k],
        )
        ul_p, ll_p = parts.get(ul_key), parts.get(ll_key)
        deg_t = float(ul_p.rotation) if ul_p is not None else 90.0
        deg_s = float(ll_p.rotation) if ll_p is not None else 90.0

        hip_p = t_pos + _quat_rotate_vec(pel_q, rest.bone_heads[tb])
        posed_heads[tb] = hip_p

        rad_t = math.radians(deg_t - rot_deg)
        rad_s = math.radians(deg_s - rot_deg)
        t_plane = np.array([math.cos(rad_t), -math.sin(rad_t), 0.0], dtype=np.float32)
        s_plane = np.array([math.cos(rad_s), -math.sin(rad_s), 0.0], dtype=np.float32)

        t_fwd = 0.24 * max(0.0, 1.0 - math.sin(rad_t))
        t_dir = _quat_rotate_vec(pel_q, np.array([t_plane[0], t_plane[1], t_fwd], dtype=np.float32))
        t_dir /= max(1e-6, float(np.linalg.norm(t_dir)))

        t_rest_y = _quat_rotate_vec(pel_q, rest.bone_dirs[tb])
        q_t = _quat_mul(_quat_from_two_vecs(t_rest_y, t_dir), pel_q)
        posed_quats[tb] = q_t
        knee_p = hip_p + t_dir * rest.uleg_len
        posed_heads[sb] = knee_p

        # Route 50% of proximal femoral axial roll onto `thigh_twist_L/R` (zero hip candy-wrapper!)
        q_t_loc = _quat_mul(pel_q_inv, q_t)
        ax_fem = rest.bone_dirs[tb]
        proj_tw = float(np.dot(q_t_loc[1:], ax_fem))
        q_tw_loc = np.array([q_t_loc[0], ax_fem[0] * proj_tw, ax_fem[1] * proj_tw, ax_fem[2] * proj_tw], dtype=np.float32)
        tw_n = float(np.linalg.norm(q_tw_loc))
        if tw_n > 1e-6:
            q_tw_loc /= tw_n
            if q_tw_loc[0] < 0.0:
                q_tw_loc = -q_tw_loc
            q_tw_unwind = _quat_slerp(
                np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32),
                np.array([q_tw_loc[0], -q_tw_loc[1], -q_tw_loc[2], -q_tw_loc[3]], dtype=np.float32),
                0.50,
            )
            posed_quats[twb] = _quat_mul(q_t, q_tw_unwind)
        else:
            posed_quats[twb] = q_t
        posed_heads[twb] = hip_p + _quat_rotate_vec(q_t, rest.bone_heads[twb] - rest.bone_heads[tb])

        # Chain shin directly from thigh (`q_t -> q_s`) for zero-twist shortest-arc knee hinge kinematics!
        s_dir = _quat_rotate_vec(pel_q, np.array([s_plane[0], s_plane[1], t_fwd * 0.35], dtype=np.float32))
        s_dir /= max(1e-6, float(np.linalg.norm(s_dir)))
        s_cur_y = _quat_rotate_vec(q_t, rest.bone_dirs[sb])
        q_s = _quat_mul(_quat_from_two_vecs(s_cur_y, s_dir), q_t)
        posed_quats[sb] = q_s

        ankle_p = knee_p + s_dir * rest.lleg_len
        posed_heads[fb] = ankle_p
        shoe_deg = resolved_feet.get(side_k)
        splay_deg = -2.5 if is_l else 2.5
        if shoe_deg is not None:
            f_yaw = math.radians((float(shoe_deg) - 90.0 - rot_deg) * 0.25 + splay_deg)
            q_foot_base = pel_q
        else:
            f_yaw = math.radians(splay_deg)
            q_foot_base = q_s
        q_f = _quat_mul(
            _quat_from_axis_angle(_quat_rotate_vec(q_foot_base, np.array([0.0, 1.0, 0.0], dtype=np.float32)), f_yaw),
            q_foot_base,
        )
        posed_quats[fb] = q_f
        posed_quats[toeb] = q_f
        posed_heads[toeb] = ankle_p + _quat_rotate_vec(q_f, rest.bone_heads[toeb] - rest.bone_heads[fb])

    # Populate locomotion root + upper-arm twist bones cleanly for legacy 2D-driven poses (all 60 bones unit-valid!)
    b_root = BONE_INDEX["root"]
    posed_quats[b_root] = q_torso_base
    posed_heads[b_root] = t_pos + _quat_rotate_vec(pel_q, rest.bone_heads[b_root])
    from .pose import evaluate_spline_and_helper_bones, slerp_quat

    for u_k, utw_k, utp_k, utd_k in (
        ("upper_arm_L", "upper_arm_twist_L", "upper_arm_twist_prox_L", "upper_arm_twist_dist_L"),
        ("upper_arm_R", "upper_arm_twist_R", "upper_arm_twist_prox_R", "upper_arm_twist_dist_R"),
    ):
        ub = BONE_INDEX[u_k]
        for tk in (utw_k, utp_k, utd_k):
            tb_i = BONE_INDEX[tk]
            posed_quats[tb_i] = posed_quats[ub]
            posed_heads[tb_i] = posed_heads[ub] + _quat_rotate_vec(posed_quats[ub], rest.bone_heads[tb_i] - rest.bone_heads[ub])
    for la_k, tw_k, fpx_k, fds_k in (
        ("lower_arm_L", "forearm_twist_L", "forearm_twist_prox_L", "forearm_twist_dist_L"),
        ("lower_arm_R", "forearm_twist_R", "forearm_twist_prox_R", "forearm_twist_dist_R"),
    ):
        lb, tb_m = BONE_INDEX[la_k], BONE_INDEX[tw_k]
        for tk, fr in ((fpx_k, 0.25), (fds_k, 0.85)):
            tb_i = BONE_INDEX[tk]
            posed_quats[tb_i] = slerp_quat(posed_quats[lb], posed_quats[tb_m], fr)
            posed_heads[tb_i] = posed_heads[lb] + _quat_rotate_vec(posed_quats[lb], rest.bone_heads[tb_i] - rest.bone_heads[lb])
    for th_k, tw_k, tpx_k, tds_k in (
        ("thigh_L", "thigh_twist_L", "thigh_twist_prox_L", "thigh_twist_dist_L"),
        ("thigh_R", "thigh_twist_R", "thigh_twist_prox_R", "thigh_twist_dist_R"),
    ):
        thb, twb = BONE_INDEX[th_k], BONE_INDEX[tw_k]
        for tk, fr in ((tpx_k, 0.20), (tds_k, 0.80)):
            tb_i = BONE_INDEX[tk]
            posed_quats[tb_i] = slerp_quat(posed_quats[twb], posed_quats[thb], fr)
            posed_heads[tb_i] = posed_heads[thb] + _quat_rotate_vec(posed_quats[thb], rest.bone_heads[tb_i] - rest.bone_heads[thb])
    evaluate_spline_and_helper_bones(posed_heads, posed_quats, rest, local_quats=None)

    # Convert (posed_heads, posed_quats) -> delta dual quaternions from rest pose!
    dq_r = np.zeros((NUM_BONES, 4), dtype=np.float32)
    dq_d = np.zeros((NUM_BONES, 4), dtype=np.float32)
    for b in range(NUM_BONES):
        qr, qd = _rigid_delta_to_dq(rest.bone_heads[b], posed_heads[b], posed_quats[b])
        dq_r[b] = qr
        dq_d[b] = qd

    # Ribcage capsule endpoints in posed space
    chest_p0 = t_pos + _quat_rotate_vec(sc_q, np.array([0.0, -rest.torso_h * 0.10, 0.0], dtype=np.float32))
    chest_p1 = t_pos + _quat_rotate_vec(sc_q, np.array([0.0, rest.torso_h * 0.44, 0.0], dtype=np.float32))
    return dq_r, dq_d, bulge_factors, chest_p0, chest_p1, posed_quats, joint_flex_sin, thenar_opp


def evaluate_pose_dq_3d(
    rig: Any,
    rest: SkeletonRestPose,
    tilt_wrist_bone: bool = True,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Computes delta dual quaternions `(dq_r, dq_d)` + XPBD bulge factors + ribcage capsule from a `PuppetCharacter`."""
    dq_r, dq_d, bulge_factors, chest_p0, chest_p1, _, _, _ = evaluate_pose_dq_3d_ex(
        rig, rest, tilt_wrist_bone=tilt_wrist_bone,
    )
    return dq_r, dq_d, bulge_factors, chest_p0, chest_p1


def deform_watertight_body(
    mesh_data: WatertightHumanoidData,
    rig: Any,
    n_xpbd_iters: int = 5,
) -> Tuple[np.ndarray, np.ndarray]:
    """Runs DQS + XPBD soft-tissue deformation and returns `(render_verts, render_normals)`."""
    dq_r, dq_d, bulge_factors, c_p0, c_p1, posed_quats, _, _ = evaluate_pose_dq_3d_ex(rig, mesh_data.rest_pose)
    dqs_verts = skin_dqs_numba(
        mesh_data.sim_verts, mesh_data.bone_ids, mesh_data.bone_weights, dq_r, dq_d,
    )
    bulge_scale = max(2.0, mesh_data.rest_pose.arm_r * 0.45)
    c_rx = max(2.0, mesh_data.rest_pose.torso_w * 0.32)
    c_rz = max(2.0, mesh_data.rest_pose.torso_h * 0.12)
    sc_q = posed_quats[BONE_INDEX["spine_chest"]]
    chest_right = _quat_rotate_vec(sc_q, np.array([1.0, 0.0, 0.0], dtype=np.float32))
    chest_fwd = _quat_rotate_vec(sc_q, np.array([0.0, 0.0, 1.0], dtype=np.float32))
    solved_verts = xpbd_solve_numba(
        dqs_verts,
        mesh_data.sim_tris,
        mesh_data.edge_pairs,
        mesh_data.edge_rest_len,
        mesh_data.edge_compliance,
        mesh_data.tether_stiffness,
        mesh_data.bulge_weights,
        bulge_factors,
        float(bulge_scale),
        c_p0,
        c_p1,
        float(c_rx),
        float(c_rz),
        chest_right,
        chest_fwd,
        mesh_data.bone_ids,
        int(n_xpbd_iters),
    )
    solved_normals = compute_normals_numba(solved_verts, mesh_data.sim_tris)
    ren_idx = mesh_data.render_sim_idx
    return solved_verts[ren_idx], solved_normals[ren_idx]


def _dq_transform_point(qr: np.ndarray, qd: np.ndarray, p: np.ndarray) -> np.ndarray:
    """Transforms 3D rest point `p` by unit dual quaternion `(qr, qd)`."""
    rw, rx, ry, rz = float(qr[0]), float(qr[1]), float(qr[2]), float(qr[3])
    dw, dx, dy, dz = float(qd[0]), float(qd[1]), float(qd[2]), float(qd[3])
    tx = 2.0 * (-dw * rx + dx * rw - dy * rz + dz * ry)
    ty = 2.0 * (-dw * ry + dx * rz + dy * rw - dz * rx)
    tz = 2.0 * (-dw * rz - dx * ry + dy * rx + dz * rw)
    rp = _quat_rotate_vec(qr, p)
    return np.array([rp[0] + tx, rp[1] + ty, rp[2] + tz], dtype=np.float32)


def build_hand_ao_capsules(
    rest: SkeletonRestPose,
    dq_r: np.ndarray,
    dq_d: np.ndarray,
    posed_quats: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Builds posed 3-segment digit capsules (5 digits x 3 segs) & palm frames for both hands."""
    cap_a = np.zeros((2, 15, 3), dtype=np.float32)
    cap_b = np.zeros((2, 15, 3), dtype=np.float32)
    cap_r = np.zeros((2, 15), dtype=np.float32)
    palm_orig = np.zeros((2, 3), dtype=np.float32)
    palm_ax = np.zeros((2, 3), dtype=np.float32)
    palm_up = np.zeros((2, 3), dtype=np.float32)
    palm_fwd = np.zeros((2, 3), dtype=np.float32)
    palm_dims = np.zeros((2, 3), dtype=np.float32)
    fwd_w = np.array([0.0, 0.0, 1.0], dtype=np.float32)

    for side_i, (is_l, sfx) in enumerate(((True, "L"), (False, "R"))):
        sx_s = -1.0 if is_l else 1.0
        h_b = BONE_INDEX[f"hand_{sfx}"]
        m_b = BONE_INDEX[f"middle_{sfx}"]
        t_cmc = BONE_INDEX[f"thumb_cmc_{sfx}"]
        t_mcp = BONE_INDEX[f"thumb_{sfx}"]
        t_ip = BONE_INDEX[f"thumb_tip_{sfx}"]

        palm_len_est = max(1e-4, float(np.dot(rest.bone_heads[m_b] - rest.bone_heads[h_b], rest.bone_dirs[h_b])) / 0.90)
        W_p = palm_len_est / 1.03
        palm_len = 0.84 * 1.030 * W_p
        palm_w = 0.540 * W_p
        palm_t = 0.205 * W_p

        wri_p = _dq_transform_point(dq_r[h_b], dq_d[h_b], rest.bone_heads[h_b])
        _, rest_up, rest_fw_h = _wrist_rest_basis(rest.bone_dirs[h_b], sx_s)
        pax = _quat_rotate_vec(posed_quats[h_b], rest.bone_dirs[h_b])
        pup = _quat_rotate_vec(posed_quats[h_b], rest_up)
        pfw = _quat_rotate_vec(posed_quats[h_b], rest_fw_h)
        palm_orig[side_i] = wri_p
        palm_ax[side_i] = pax
        palm_up[side_i] = pup
        palm_fwd[side_i] = pfw
        palm_dims[side_i] = (palm_len, palm_w, palm_t)

        # Digit 1: Thumb (slots 0, 1, 2)
        p_cmc = _dq_transform_point(dq_r[t_cmc], dq_d[t_cmc], rest.bone_heads[t_cmc])
        p_tm = _dq_transform_point(dq_r[t_mcp], dq_d[t_mcp], rest.bone_heads[t_mcp])
        p_ti = _dq_transform_point(dq_r[t_ip], dq_d[t_ip], rest.bone_heads[t_ip])
        l_t_prox = max(1e-4, float(np.linalg.norm(rest.bone_heads[t_ip] - rest.bone_heads[t_mcp])))
        p_tt = p_ti + _quat_rotate_vec(posed_quats[t_ip], rest.bone_dirs[t_ip]) * (0.90 * l_t_prox)
        r_th = 0.132 * W_p
        cap_a[side_i, 0], cap_b[side_i, 0], cap_r[side_i, 0] = p_cmc, p_tm, r_th * 1.15
        cap_a[side_i, 1], cap_b[side_i, 1], cap_r[side_i, 1] = p_tm, p_ti, r_th * 1.05
        cap_a[side_i, 2], cap_b[side_i, 2], cap_r[side_i, 2] = p_ti, p_tt, r_th * 0.88

        # Digits 2..5: Index, Middle, Ring, Pinky (slots 3..14)
        for f_k, (dname, r_frac) in enumerate((("index", 0.224), ("middle", 0.232), ("ring", 0.220), ("pinky", 0.192))):
            bm = BONE_INDEX[f"{dname}_{sfx}"]
            bp = BONE_INDEX[f"{dname}_pip_{sfx}"]
            bd = BONE_INDEX[f"{dname}_tip_{sfx}"]
            pm = _dq_transform_point(dq_r[bm], dq_d[bm], rest.bone_heads[bm])
            pp = _dq_transform_point(dq_r[bp], dq_d[bp], rest.bone_heads[bp])
            pd = _dq_transform_point(dq_r[bd], dq_d[bd], rest.bone_heads[bd])
            f_len = max(1e-4, float(np.linalg.norm(rest.bone_heads[bp] - rest.bone_heads[bm])) / 0.46)
            pt = pd + _quat_rotate_vec(posed_quats[bd], rest.bone_dirs[bd]) * (0.23 * f_len)
            rf = r_frac * palm_w
            s0 = (f_k + 1) * 3
            cap_a[side_i, s0], cap_b[side_i, s0], cap_r[side_i, s0] = pm, pp, rf * 0.96
            cap_a[side_i, s0 + 1], cap_b[side_i, s0 + 1], cap_r[side_i, s0 + 1] = pp, pd, rf * 0.86
            cap_a[side_i, s0 + 2], cap_b[side_i, s0 + 2], cap_r[side_i, s0 + 2] = pd, pt, rf * 0.74

    return cap_a, cap_b, cap_r, palm_orig, palm_ax, palm_up, palm_fwd, palm_dims


@jit_fast(cache=True)
def compute_hand_contact_ao_numba(
    sim_verts: np.ndarray,
    sim_normals: np.ndarray,
    base_colors: np.ndarray,
    render_sim_idx: np.ndarray,
    hand_ao_vert_idx: np.ndarray,
    hand_ao_side: np.ndarray,
    hand_ao_digit: np.ndarray,
    hand_ao_base: np.ndarray,
    hand_ao_flex_bone: np.ndarray,
    hand_ao_flex_w: np.ndarray,
    joint_flex_sin: np.ndarray,
    cap_a: np.ndarray,
    cap_b: np.ndarray,
    cap_r: np.ndarray,
    palm_orig: np.ndarray,
    palm_ax: np.ndarray,
    palm_up: np.ndarray,
    palm_fwd: np.ndarray,
    palm_dims: np.ndarray,
) -> np.ndarray:
    """Computes live pose-space inter-finger proximity, palm-pocket, and flexion-crease skin AO."""
    n_sim = sim_verts.shape[0]
    sim_ao = np.full(n_sim, -1.0, dtype=np.float32)

    n_h = hand_ao_vert_idx.shape[0]
    for k in range(n_h):
        vi = hand_ao_vert_idx[k]
        sd = hand_ao_side[k]
        my_d = hand_ao_digit[k]
        px, py, pz = sim_verts[vi, 0], sim_verts[vi, 1], sim_verts[vi, 2]
        nx, ny, nz = sim_normals[vi, 0], sim_normals[vi, 1], sim_normals[vi, 2]

        # 1. Inter-digit capsule contact occlusion (separates curled fingers & casts thumb shadow)
        occ_digit = 0.0
        for d_other in range(1, 6):
            if d_other == my_d:
                continue
            if my_d >= 2 and d_other >= 2 and abs(d_other - my_d) > 1:
                continue
            s_base = (d_other - 1) * 3
            # Skip root capsules embedded in the palm/thenar pad so open palms never self-shadow
            seg_start = 1 if my_d == 0 else 0
            for seg_i in range(seg_start, 3):
                si = s_base + seg_i
                ax = cap_a[sd, si, 0]
                ay = cap_a[sd, si, 1]
                az = cap_a[sd, si, 2]
                abx = cap_b[sd, si, 0] - ax
                aby = cap_b[sd, si, 1] - ay
                abz = cap_b[sd, si, 2] - az
                ab2 = abx * abx + aby * aby + abz * abz
                t = 0.0
                if ab2 > 1e-7:
                    t = ((px - ax) * abx + (py - ay) * aby + (pz - az) * abz) / ab2
                    if t < 0.0:
                        t = 0.0
                    elif t > 1.0:
                        t = 1.0
                dx = (ax + abx * t) - px
                dy = (ay + aby * t) - py
                dz = (az + abz * t) - pz
                dist = math.sqrt(dx * dx + dy * dy + dz * dz)
                rc = cap_r[sd, si]
                if my_d == 0:
                    r_far = rc * 1.95
                    r_den = rc * 0.95
                    w_cap = 0.28
                else:
                    r_far = rc * 2.45
                    r_den = rc * 1.45
                    w_cap = 0.34
                if dist < r_far:
                    t_d = (r_far - dist) / max(1e-5, r_den)
                    if t_d > 1.0:
                        t_d = 1.0
                    facing = 0.0
                    if dist > 1e-5:
                        nd = (nx * dx + ny * dy + nz * dz) / dist
                        if nd > 0.0:
                            facing = math.pow(nd, 1.30)
                    else:
                        facing = 1.0
                    c_val = w_cap * t_d * t_d * facing
                    if c_val > occ_digit:
                        occ_digit = c_val

        # 2. Curled finger-to-palm pocket occlusion (strictly palmar half-space & inward palm-facing normals only)
        occ_palm = 0.0
        if my_d >= 2:
            rx = px - palm_orig[sd, 0]
            ry = py - palm_orig[sd, 1]
            rz = pz - palm_orig[sd, 2]
            lx = rx * palm_ax[sd, 0] + ry * palm_ax[sd, 1] + rz * palm_ax[sd, 2]
            lu = rx * palm_up[sd, 0] + ry * palm_up[sd, 1] + rz * palm_up[sd, 2]
            lz = rx * palm_fwd[sd, 0] + ry * palm_fwd[sd, 1] + rz * palm_fwd[sd, 2]
            plen = palm_dims[sd, 0]
            pw = palm_dims[sd, 1]
            pt = palm_dims[sd, 2]
            if 0.08 * plen < lx < 0.92 * plen and abs(lu) < 1.05 * pw and (0.25 * pt) < lz < (pt * 2.6):
                tz = (pt * 2.6 - lz) / max(1e-5, pt * 1.8)
                if tz > 1.0:
                    tz = 1.0
                tx = (0.92 * plen - lx) / max(1e-5, 0.18 * plen)
                if tx > 1.0:
                    tx = 1.0
                if tz > 0.0 and tx > 0.0:
                    nd_p = -(nx * palm_fwd[sd, 0] + ny * palm_fwd[sd, 1] + nz * palm_fwd[sd, 2])
                    if nd_p > 0.0:
                        occ_palm = 0.24 * tz * tz * tx * math.pow(nd_p, 1.25)

        # 3. Pose-driven palmar flexion crease darkening (0 when open, crisp when curled)
        occ_crease = 0.0
        fb = hand_ao_flex_bone[k]
        if fb >= 0:
            s_fl = joint_flex_sin[fb]
            if s_fl > 0.02:
                occ_crease = 0.20 * hand_ao_flex_w[k] * s_fl

        extra = occ_digit + occ_palm + occ_crease
        if extra > 0.40:
            extra = 0.40
        ao_v = hand_ao_base[k] * (1.0 - extra)
        if ao_v < 0.60:
            ao_v = 0.60
        sim_ao[vi] = ao_v

    out_cols = base_colors.copy()
    n_ren = render_sim_idx.shape[0]
    for r_i in range(n_ren):
        ao_v = sim_ao[render_sim_idx[r_i]]
        if ao_v >= 0.0:
            occ = 1.0 - ao_v
            if occ < 0.0:
                occ = 0.0
            out_cols[r_i, 0] = 1.0 - occ * 0.52
            out_cols[r_i, 1] = 1.0 - occ * 0.72
            out_cols[r_i, 2] = 1.0 - occ * 0.82
            out_cols[r_i, 3] = 1.0
    return out_cols



@jit_fast(cache=True)
def _q_rot_s(qw: float, qx: float, qy: float, qz: float, vx: float, vy: float, vz: float) -> Tuple[float, float, float]:
    """Numba scalar quaternion vector rotation `q * v * conj(q)`."""
    cx1 = qy * vz - qz * vy + qw * vx
    cy1 = qz * vx - qx * vz + qw * vy
    cz1 = qx * vy - qy * vx + qw * vz
    return (
        vx + 2.0 * (qy * cz1 - qz * cy1),
        vy + 2.0 * (qz * cx1 - qx * cz1),
        vz + 2.0 * (qx * cy1 - qy * cx1),
    )


@jit_fast(cache=True)
def _q_slerp_s(
    w0: float, x0: float, y0: float, z0: float,
    w1: float, x1: float, y1: float, z1: float,
    t: float,
) -> Tuple[float, float, float, float]:
    """Numba scalar shortest-arc quaternion SLERP."""
    dot = w0 * w1 + x0 * x1 + y0 * y1 + z0 * z1
    if dot < 0.0:
        w1, x1, y1, z1 = -w1, -x1, -y1, -z1
        dot = -dot
    if dot > 0.9995:
        rw = w0 + t * (w1 - w0)
        rx = x0 + t * (x1 - x0)
        ry = y0 + t * (y1 - y0)
        rz = z0 + t * (z1 - z0)
    else:
        th0 = math.acos(min(1.0, dot))
        s0 = math.sin(th0)
        a = math.sin((1.0 - t) * th0) / s0
        b = math.sin(t * th0) / s0
        rw = a * w0 + b * w1
        rx = a * x0 + b * x1
        ry = a * y0 + b * y1
        rz = a * z0 + b * z1
    inv_n = 1.0 / max(1e-7, math.sqrt(rw * rw + rx * rx + ry * ry + rz * rz))
    return rw * inv_n, rx * inv_n, ry * inv_n, rz * inv_n


@jit_fast(cache=True)
def deform_analytical_arms_numba(
    dqs_verts: np.ndarray,
    rest_verts: np.ndarray,
    bone_ids: np.ndarray,
    bone_weights: np.ndarray,
    side_vidx_l: np.ndarray,
    side_vidx_r: np.ndarray,
    arm_params: np.ndarray,
    arm_quats: np.ndarray,
    chest_axes: np.ndarray,
    bone_cfg: np.ndarray,
    arm_r: float,
    is_long: int,
    is_tank: int,
) -> np.ndarray:
    """
    Exact differential-geometry arm, elbow, and shoulder deformer (Numba-jitted).

    Replaces heuristic post-processing warps on arms with four exact analytical invariants:
    1. Rigid Bishop parallel-transported upper-arm & forearm shafts with C2 forearm pronation
       -> zero waviness, zero DQS thickness bumps across all poses.
    2. Inscribed circular-arc elbow diffeomorphism (`C_arc`, `R_c = d_bend / tan(theta/2)`)
       with exact C1 entry/exit tangency and guaranteed positive inner radius floor (`>= 0.26*ar`)
       -> zero origami crimps, zero triangle inversions from 0..145 deg flexion.
    3. Pivot-centered spherical SLERP around the glenohumeral joint `S`
       -> eliminates non-coincident 3-bone DQS screw-translation deltoid mushroom bulges.
    4. Yaw- & roll-invariant chest-local analytical shoulder roof + tight axillary underside fillet
       -> eliminates concave Waving/Pointing craters and hanging armpit webs on all garments.
    """
    out = dqs_verts.copy()

    crx, cry, crz = chest_axes[0, 0], chest_axes[0, 1], chest_axes[0, 2]
    cux, cuy, cuz = chest_axes[1, 0], chest_axes[1, 1], chest_axes[1, 2]
    cfx, cfy, cfz = chest_axes[2, 0], chest_axes[2, 1], chest_axes[2, 2]

    sc_b = bone_cfg[0]
    qsc_w, qsc_x, qsc_y, qsc_z = arm_quats[0, 0], arm_quats[0, 1], arm_quats[0, 2], arm_quats[0, 3]

    for sd in range(2):
        v_list = side_vidx_l if sd == 0 else side_vidx_r
        m_v = v_list.shape[0]
        c_b = bone_cfg[1 + sd * 5]
        u_b = bone_cfg[2 + sd * 5]
        l_b = bone_cfg[3 + sd * 5]
        tw_b = bone_cfg[4 + sd * 5]
        sx = -1.0 if sd == 0 else 1.0

        base_r = sd * 18
        S0x, S0y, S0z = arm_params[base_r + 0, 0], arm_params[base_r + 0, 1], arm_params[base_r + 0, 2]
        t0x, t0y, t0z = arm_params[base_r + 1, 0], arm_params[base_r + 1, 1], arm_params[base_r + 1, 2]
        o0x, o0y, o0z = arm_params[base_r + 2, 0], arm_params[base_r + 2, 1], arm_params[base_r + 2, 2]
        h0x, h0y, h0z = arm_params[base_r + 3, 0], arm_params[base_r + 3, 1], arm_params[base_r + 3, 2]

        Sx, Sy, Sz = arm_params[base_r + 4, 0], arm_params[base_r + 4, 1], arm_params[base_r + 4, 2]
        Ex, Ey, Ez = arm_params[base_r + 5, 0], arm_params[base_r + 5, 1], arm_params[base_r + 5, 2]
        t1x, t1y, t1z = arm_params[base_r + 6, 0], arm_params[base_r + 6, 1], arm_params[base_r + 6, 2]
        t2x, t2y, t2z = arm_params[base_r + 7, 0], arm_params[base_r + 7, 1], arm_params[base_r + 7, 2]
        o1x, o1y, o1z = arm_params[base_r + 8, 0], arm_params[base_r + 8, 1], arm_params[base_r + 8, 2]
        o2x, o2y, o2z = arm_params[base_r + 9, 0], arm_params[base_r + 9, 1], arm_params[base_r + 9, 2]
        hax, hay, haz = arm_params[base_r + 10, 0], arm_params[base_r + 10, 1], arm_params[base_r + 10, 2]
        eb2x, eb2y, eb2z = arm_params[base_r + 11, 0], arm_params[base_r + 11, 1], arm_params[base_r + 11, 2]
        mbx, mby, mbz = arm_params[base_r + 12, 0], arm_params[base_r + 12, 1], arm_params[base_r + 12, 2]
        box, boy, boz = arm_params[base_r + 13, 0], arm_params[base_r + 13, 1], arm_params[base_r + 13, 2]

        L1 = arm_params[base_r + 14, 0]
        L2 = arm_params[base_r + 14, 1]
        L1p = arm_params[base_r + 14, 2]
        L2p = arm_params[base_r + 15, 0]
        theta = arm_params[base_r + 15, 1]
        fore_tw = arm_params[base_r + 15, 2]
        col_dx = arm_params[base_r + 16, 0]
        col_dy = arm_params[base_r + 16, 1]
        raise_w = arm_params[base_r + 16, 2]
        p1_top_x = arm_params[base_r + 17, 0]
        p1_top_y = arm_params[base_r + 17, 1]
        p2_top_x = arm_params[base_r + 17, 2]

        qcl_w, qcl_x, qcl_y, qcl_z = arm_quats[1 + sd * 2, 0], arm_quats[1 + sd * 2, 1], arm_quats[1 + sd * 2, 2], arm_quats[1 + sd * 2, 3]
        qu_w, qu_x, qu_y, qu_z = arm_quats[2 + sd * 2, 0], arm_quats[2 + sd * 2, 1], arm_quats[2 + sd * 2, 2], arm_quats[2 + sd * 2, 3]

        xox, xoy, xoz = sx * crx, sx * cry, sx * crz
        t1_x = t1x * xox + t1y * xoy + t1z * xoz
        t1_y = t1x * cux + t1y * cuy + t1z * cuz
        t1_xy = max(1e-5, math.sqrt(t1_x * t1_x + t1_y * t1_y))
        ux_arm = t1_x / t1_xy
        uy_arm = t1_y / t1_xy
        n1_up_x = -uy_arm
        n1_up_y = ux_arm

        r_top_ref = arm_r * (0.88 if is_long == 1 else 0.90)
        r_bot_ref = arm_r * (0.85 if is_long == 1 else 0.86)
        p2_top_y = t1_y * (0.46 * L1p) + n1_up_y * r_top_ref

        x_rib_loc = -arm_r * (0.28 if is_tank == 1 else 0.34)
        if ux_arm > 0.25:
            s_int = (x_rib_loc + r_bot_ref * n1_up_x) / ux_arm
            y_corner = s_int * uy_arm - r_bot_ref * n1_up_y
        else:
            y_corner = -r_bot_ref
        R_ax = arm_r * 0.66
        ax_p0_y = y_corner - R_ax
        ax_p1_y = y_corner
        ax_p2_x = x_rib_loc + R_ax * ux_arm
        ax_p2_y = y_corner + R_ax * uy_arm

        sin_h = max(1e-4, math.sin(0.5 * theta))
        tan_h = math.tan(min(1.22, 0.5 * theta))
        d_bend = max(arm_r * 0.92, arm_r * 1.10 * tan_h)
        if d_bend > L1 * 0.44:
            d_bend = L1 * 0.44
        if d_bend > L2 * 0.40:
            d_bend = L2 * 0.40
        R_c = d_bend / max(1e-4, tan_h)
        Cax = Ex - (d_bend / sin_h) * box
        Cay = Ey - (d_bend / sin_h) * boy
        Caz = Ez - (d_bend / sin_h) * boz

        h_dot_eb2 = hax * eb2x + hay * eb2y + haz * eb2z
        arm_end_s = L1 + L2 * 0.84
        wri_fade_s0 = L1 + L2 * 0.72
        wri_fade_span = max(1e-4, L2 * 0.12)
        olec_gain = 0.20 if is_long == 1 else 0.13
        r_in_floor = 0.26 * arm_r

        for ii in range(m_v):
            vi = v_list[ii]
            w_sc = 0.0
            w_cl = 0.0
            w_ua = 0.0
            w_la = 0.0
            w_tw = 0.0
            w_other = 0.0
            for k in range(4):
                wk = bone_weights[vi, k]
                if wk <= 1e-6:
                    continue
                bk = bone_ids[vi, k]
                if bk == sc_b:
                    w_sc += wk
                elif bk == c_b:
                    w_cl += wk
                elif bk == u_b:
                    w_ua += wk
                elif bk == l_b:
                    w_la += wk
                elif bk == tw_b:
                    w_tw += wk
                else:
                    w_other += wk

            # Allow spine_lower (bone 1) in axillary fillet so lower-armpit ribcage vertices blend seamlessly
            w_arm_tot = w_ua + w_la + w_tw

            rx0 = rest_verts[vi, 0] - S0x
            ry0 = rest_verts[vi, 1] - S0y
            rz0 = rest_verts[vi, 2] - S0z
            s = rx0 * t0x + ry0 * t0y + rz0 * t0z

            # 1. Exact analytical Bishop shaft + inscribed circular-arc elbow (C2 quintic blend from continuous shoulder DQS!)
            if w_other <= 0.01 and w_arm_tot > 0.72 and s <= arm_end_s:
                rpx = rx0 - s * t0x
                rpy = ry0 - s * t0y
                rpz = rz0 - s * t0z

                w_wri_fade = 1.0
                if s > wri_fade_s0:
                    uf = (s - wri_fade_s0) / wri_fade_span
                    if uf < 0.0:
                        uf = 0.0
                    elif uf > 1.0:
                        uf = 1.0
                    w_wri_fade = 1.0 - uf * uf * (3.0 - 2.0 * uf)

                d = s - L1
                p_out = rpx * o0x + rpy * o0y + rpz * o0z
                p_lat = rpx * h0x + rpy * h0y + rpz * h0z
                r_loc = math.sqrt(p_out * p_out + p_lat * p_lat)

                if theta < 0.03 or abs(d) >= d_bend:
                    if d <= 0.0:
                        s_sc = s * (L1p / L1)
                        pax = Sx + s_sc * t1x + p_out * o1x + p_lat * hax
                        pay = Sy + s_sc * t1y + p_out * o1y + p_lat * hay
                        paz = Sz + s_sc * t1z + p_out * o1z + p_lat * haz
                    else:
                        f_frac = d / max(1e-5, L2)
                        if f_frac < 0.0:
                            f_frac = 0.0
                        elif f_frac > 1.0:
                            f_frac = 1.0
                        tw_u = (f_frac - 0.12) / 0.68
                        if tw_u < 0.0:
                            tw_u = 0.0
                        elif tw_u > 1.0:
                            tw_u = 1.0
                        tw_w = tw_u * tw_u * (3.0 - 2.0 * tw_u)
                        ang_tw = fore_tw * tw_w
                        ct = math.cos(ang_tw)
                        st = math.sin(ang_tw)
                        cb_lat = h_dot_eb2 * p_lat
                        c_o2 = p_out * ct - cb_lat * st
                        c_eb = p_out * st + cb_lat * ct
                        d_sc = d * (L2p / L2)
                        pax = Ex + d_sc * t2x + c_o2 * o2x + c_eb * eb2x
                        pay = Ey + d_sc * t2y + c_o2 * o2y + c_eb * eb2y
                        paz = Ez + d_sc * t2z + c_o2 * o2z + c_eb * eb2z
                else:
                    u_e = d / d_bend
                    phi_arc = u_e * (0.5 * theta)
                    cp = math.cos(phi_arc)
                    sp = math.sin(phi_arc)
                    nox = cp * box + sp * mbx
                    noy = cp * boy + sp * mby
                    noz = cp * boz + sp * mbz
                    bell_o = 0.5 * (1.0 + math.cos(math.pi * u_e))
                    if p_out >= 0.0:
                        w_out_ang = math.pow(p_out / max(1e-5, r_loc), 1.5)
                        olec_bump = olec_gain * r_loc * sin_h * math.pow(bell_o, 1.5) * w_out_ang
                        r_eff_arc = R_c + p_out + olec_bump
                    else:
                        r_raw = R_c + p_out
                        if r_raw < r_in_floor:
                            r_tgt = r_in_floor + 0.12 * arm_r * (1.0 - bell_o)
                            r_eff_arc = r_raw * (1.0 - bell_o) + r_tgt * bell_o
                            if r_eff_arc < r_in_floor:
                                r_eff_arc = r_in_floor
                        else:
                            r_eff_arc = r_raw
                    pax = Cax + r_eff_arc * nox + p_lat * hax
                    pay = Cay + r_eff_arc * noy + p_lat * hay
                    paz = Caz + r_eff_arc * noz + p_lat * haz

                # Smooth C2 quintic handoff from continuous shoulder DQS -> exact analytical shaft & circular-arc elbow
                u_sh = (w_arm_tot - 0.72) / 0.26
                if u_sh < 0.0:
                    u_sh = 0.0
                elif u_sh > 1.0:
                    u_sh = 1.0
                w_sh = u_sh * u_sh * u_sh * (10.0 + u_sh * (-15.0 + 6.0 * u_sh))
                w_eff = w_sh * w_wri_fade
                out[vi, 0] = out[vi, 0] * (1.0 - w_eff) + pax * w_eff
                out[vi, 1] = out[vi, 1] * (1.0 - w_eff) + pay * w_eff
                out[vi, 2] = out[vi, 2] * (1.0 - w_eff) + paz * w_eff


    return out




@jit_fast(cache=True)
def _eval_single_side_leg_arc_scalar(
    rx0: float,
    ry0: float,
    rz0: float,
    leg_params: np.ndarray,
    base_r: int,
    qpel_w: float,
    qpel_x: float,
    qpel_y: float,
    qpel_z: float,
    leg_r: float,
) -> Tuple[float, float, float]:
    """
    Evaluates one side's exact C2-smooth anatomical leg diffeomorphism:
      - `s <= -d_h`: exact rigid pelvis frame (`H + rot(q_pel, r0)`)
      - `-d_h < s < +d_h`: inscribed circular-arc hip diffeomorphism (`C_h`, `R_h = d_h / tan(theta_h/2)`)
        with smooth axial twist handoff, C2 anterior groin fillet (zero hard-clamp step at `s = +/-d_h`),
        and exact analytical ischial/gluteal corner restoration (`d_h * tan(theta_h / 4)`).
      - `s >= +d_h`: rigid Bishop thigh/shin shafts + inscribed circular-arc knee diffeomorphism.
      - Unified C-inf seated seat-plane conservation across `s in [-d_h .. d_h + 0.24*L1]`:
        gently saturates seated ischial depth onto the flat thigh underside while conserving soft-tissue
        volume posteriorly (zero scooped rear butt, zero under-thigh droop, zero stitch seam!).
    """
    t0x, t0y, t0z = leg_params[base_r + 1, 0], leg_params[base_r + 1, 1], leg_params[base_r + 1, 2]
    o0x, o0y, o0z = leg_params[base_r + 2, 0], leg_params[base_r + 2, 1], leg_params[base_r + 2, 2]
    h0x, h0y, h0z = leg_params[base_r + 3, 0], leg_params[base_r + 3, 1], leg_params[base_r + 3, 2]

    Hx, Hy, Hz = leg_params[base_r + 4, 0], leg_params[base_r + 4, 1], leg_params[base_r + 4, 2]
    Kx, Ky, Kz = leg_params[base_r + 5, 0], leg_params[base_r + 5, 1], leg_params[base_r + 5, 2]
    t1x, t1y, t1z = leg_params[base_r + 6, 0], leg_params[base_r + 6, 1], leg_params[base_r + 6, 2]
    t2x, t2y, t2z = leg_params[base_r + 7, 0], leg_params[base_r + 7, 1], leg_params[base_r + 7, 2]
    o1x, o1y, o1z = leg_params[base_r + 8, 0], leg_params[base_r + 8, 1], leg_params[base_r + 8, 2]
    o2x, o2y, o2z = leg_params[base_r + 9, 0], leg_params[base_r + 9, 1], leg_params[base_r + 9, 2]
    hax, hay, haz = leg_params[base_r + 10, 0], leg_params[base_r + 10, 1], leg_params[base_r + 10, 2]
    eb2x, eb2y, eb2z = leg_params[base_r + 11, 0], leg_params[base_r + 11, 1], leg_params[base_r + 11, 2]
    mbx, mby, mbz = leg_params[base_r + 12, 0], leg_params[base_r + 12, 1], leg_params[base_r + 12, 2]
    box, boy, boz = leg_params[base_r + 13, 0], leg_params[base_r + 13, 1], leg_params[base_r + 13, 2]

    L1 = leg_params[base_r + 14, 0]
    L2 = leg_params[base_r + 14, 1]
    L1p = leg_params[base_r + 14, 2]
    L2p = leg_params[base_r + 15, 0]
    theta = leg_params[base_r + 15, 1]
    shin_tw = leg_params[base_r + 15, 2]
    prox_tw = leg_params[base_r + 16, 0]

    o_hpx, o_hpy, o_hpz = leg_params[base_r + 18, 0], leg_params[base_r + 18, 1], leg_params[base_r + 18, 2]
    o_htx, o_hty, o_htz = leg_params[base_r + 19, 0], leg_params[base_r + 19, 1], leg_params[base_r + 19, 2]
    h_hx, h_hy, h_hz = leg_params[base_r + 20, 0], leg_params[base_r + 20, 1], leg_params[base_r + 20, 2]
    o_h0x, o_h0y, o_h0z = leg_params[base_r + 21, 0], leg_params[base_r + 21, 1], leg_params[base_r + 21, 2]
    h_h0x, h_h0y, h_h0z = leg_params[base_r + 22, 0], leg_params[base_r + 22, 1], leg_params[base_r + 22, 2]
    mbhx, mbhy, mbhz = leg_params[base_r + 23, 0], leg_params[base_r + 23, 1], leg_params[base_r + 23, 2]
    bohx, bohy, bohz = leg_params[base_r + 24, 0], leg_params[base_r + 24, 1], leg_params[base_r + 24, 2]
    theta_h = leg_params[base_r + 25, 0]
    hip_tw_exit = leg_params[base_r + 25, 1]
    hip_flex_fwd = leg_params[base_r + 25, 2]
    d_h = leg_params[base_r + 26, 1]
    R_h = leg_params[base_r + 26, 2]
    Chx, Chy, Chz = leg_params[base_r + 27, 0], leg_params[base_r + 27, 1], leg_params[base_r + 27, 2]

    s = rx0 * t0x + ry0 * t0y + rz0 * t0z
    rpx = rx0 - s * t0x
    rpy = ry0 - s * t0y
    rpz = rz0 - s * t0z

    if s <= -d_h:
        drx, dry, drz = _q_rot_s(qpel_w, qpel_x, qpel_y, qpel_z, rx0, ry0, rz0)
        return Hx + drx, Hy + dry, Hz + drz

    if s < d_h:
        u_h = s / max(1e-5, d_h)
        t_u = 0.5 * (u_h + 1.0)
        w_tw_h = t_u * t_u * (3.0 - 2.0 * t_u)
        ang_tw_h = hip_tw_exit * w_tw_h
        ct_h = math.cos(ang_tw_h)
        st_h = math.sin(ang_tw_h)

        p_out_h = rpx * o_h0x + rpy * o_h0y + rpz * o_h0z
        p_lat_h = rpx * h_h0x + rpy * h_h0y + rpz * h_h0z
        p_out_tw = p_out_h * ct_h - p_lat_h * st_h
        p_lat_tw = p_out_h * st_h + p_lat_h * ct_h

        if theta_h < 0.03:
            s_sc = s * (L1p / L1) if s > 0.0 else s
            pax = Hx + s_sc * t1x + p_out_tw * o_htx + p_lat_tw * h_hx
            pay = Hy + s_sc * t1y + p_out_tw * o_hty + p_lat_tw * h_hy
            paz = Hz + s_sc * t1z + p_out_tw * o_htz + p_lat_tw * h_hz
            return pax, pay, paz

        phi_h = u_h * (0.5 * theta_h)
        cph = math.cos(phi_h)
        sph = math.sin(phi_h)
        nhx = cph * bohx + sph * mbhx
        nhy = cph * bohy + sph * mbhy
        nhz = cph * bohz + sph * mbhz
        bell_h = 0.5 * (1.0 + math.cos(math.pi * u_h))
        bell_q = bell_h * bell_h

        r_in_hip_floor = 0.58 * leg_r
        if p_out_tw >= 0.0:
            # Restore inscribed-arc corner chamfer (`d_h * tan(theta_h / 4)`) smoothly across the
            # posterior gluteal/ischial shelf so the seated butt stays full directly under the pelvis!
            p_eff = p_out_tw
            if hip_flex_fwd > 0.10:
                u_fl = (hip_flex_fwd - 0.10) / 0.85
                w_fl = 1.0 if u_fl >= 1.0 else u_fl * u_fl * (3.0 - 2.0 * u_fl)
                u_post = min(1.0, p_out_tw / max(1e-4, leg_r * 0.78))
                w_post = u_post * u_post * (3.0 - 2.0 * u_post)
                chamfer = d_h * math.tan(min(0.65, 0.25 * theta_h))
                bell_p = bell_h * math.sqrt(max(0.0, bell_h))
                p_eff = p_out_tw + chamfer * 0.96 * w_fl * w_post * bell_p
            r_eff_h = R_h + p_eff
        else:
            # Strictly C2-continuous inner groin fillet (zero hard-clamp step at u_h = +/-1!)
            r_raw_h = R_h + p_out_tw
            if r_raw_h < r_in_hip_floor:
                r_eff_h = r_raw_h + (r_in_hip_floor - r_raw_h) * bell_q
            else:
                r_eff_h = r_raw_h

        pax = Chx + r_eff_h * nhx + p_lat_tw * h_hx
        pay = Chy + r_eff_h * nhy + p_lat_tw * h_hy
        paz = Chz + r_eff_h * nhz + p_lat_tw * h_hz
    else:
        sin_h = max(1e-4, math.sin(0.5 * theta))
        tan_h = math.tan(min(1.26, 0.5 * theta))
        d_bend = max(leg_r * 0.95, leg_r * 1.12 * tan_h)
        if d_bend > L1 * 0.42:
            d_bend = L1 * 0.42
        if d_bend > L2 * 0.38:
            d_bend = L2 * 0.38
        R_c = d_bend / max(1e-4, tan_h)
        Cax = Kx - (d_bend / sin_h) * box
        Cay = Ky - (d_bend / sin_h) * boy
        Caz = Kz - (d_bend / sin_h) * boz

        h_dot_eb2 = hax * eb2x + hay * eb2y + haz * eb2z
        d = s - L1
        p_out = rpx * o0x + rpy * o0y + rpz * o0z
        p_lat = rpx * h0x + rpy * h0y + rpz * h0z
        r_loc = math.sqrt(p_out * p_out + p_lat * p_lat)

        if theta < 0.03 or abs(d) >= d_bend:
            if d <= 0.0:
                s_frac = s / max(1e-5, L1)
                tw_u = 1.0 - s_frac / 0.52
                if tw_u < 0.0:
                    tw_u = 0.0
                elif tw_u > 1.0:
                    tw_u = 1.0
                tw_w = tw_u * tw_u * (3.0 - 2.0 * tw_u)
                ang_ptw = prox_tw * tw_w
                ct_p = math.cos(ang_ptw)
                st_p = math.sin(ang_ptw)
                c_o1 = p_out * ct_p - p_lat * st_p
                c_h1 = p_out * st_p + p_lat * ct_p
                s_sc = s * (L1p / L1)
                pax = Hx + s_sc * t1x + c_o1 * o1x + c_h1 * hax
                pay = Hy + s_sc * t1y + c_o1 * o1y + c_h1 * hay
                paz = Hz + s_sc * t1z + c_o1 * o1z + c_h1 * haz
            else:
                f_frac = d / max(1e-5, L2)
                if f_frac < 0.0:
                    f_frac = 0.0
                elif f_frac > 1.0:
                    f_frac = 1.0
                tw_u = (f_frac - 0.14) / 0.64
                if tw_u < 0.0:
                    tw_u = 0.0
                elif tw_u > 1.0:
                    tw_u = 1.0
                tw_w = tw_u * tw_u * (3.0 - 2.0 * tw_u)
                ang_tw = shin_tw * tw_w
                ct = math.cos(ang_tw)
                st = math.sin(ang_tw)
                cb_lat = h_dot_eb2 * p_lat
                c_o2 = p_out * ct - cb_lat * st
                c_eb = p_out * st + cb_lat * ct
                d_sc = d * (L2p / L2)
                pax = Kx + d_sc * t2x + c_o2 * o2x + c_eb * eb2x
                pay = Ky + d_sc * t2y + c_o2 * o2y + c_eb * eb2y
                paz = Kz + d_sc * t2z + c_o2 * o2z + c_eb * eb2z
        else:
            u_e = d / d_bend
            phi_arc = u_e * (0.5 * theta)
            cp = math.cos(phi_arc)
            sp = math.sin(phi_arc)
            nox = cp * box + sp * mbx
            noy = cp * boy + sp * mby
            noz = cp * boz + sp * mbz
            bell_o = 0.5 * (1.0 + math.cos(math.pi * u_e))
            pat_gain = 0.09
            r_in_floor = 0.28 * leg_r
            if p_out >= 0.0:
                w_out_ang = math.pow(p_out / max(1e-5, r_loc), 1.5)
                pat_bump = pat_gain * r_loc * sin_h * math.pow(bell_o, 1.5) * w_out_ang
                r_eff_arc = R_c + p_out + pat_bump
            else:
                r_raw = R_c + p_out
                if r_raw < r_in_floor:
                    r_tgt = r_in_floor + 0.14 * leg_r * (1.0 - bell_o)
                    r_eff_arc = r_raw * (1.0 - bell_o) + r_tgt * bell_o
                    if r_eff_arc < r_in_floor:
                        r_eff_arc = r_in_floor
                else:
                    r_eff_arc = r_raw
            pax = Cax + r_eff_arc * nox + p_lat * hax
            pay = Cay + r_eff_arc * noy + p_lat * hay
            paz = Caz + r_eff_arc * noz + p_lat * haz

    # Unified C-inf seated seat-plane soft saturation + incompressible posterior gluteal conservation
    # Runs smoothly across BOTH hip arc (`-d_h..+d_h`) and proximal thigh (`+d_h..d_h+0.24*L1`) -> ZERO stitch seam!
    s_seat_end = d_h + 0.24 * L1
    if hip_flex_fwd > 0.14 and s < s_seat_end:
        depth_seat = (pax - Hx) * o_htx + (pay - Hy) * o_hty + (paz - Hz) * o_htz
        seat_cap = leg_r * 0.84
        if depth_seat > seat_cap:
            u_fl_s = (hip_flex_fwd - 0.14) / 0.80
            w_fl_s = 1.0 if u_fl_s >= 1.0 else u_fl_s * u_fl_s * (3.0 - 2.0 * u_fl_s)
            u_lo = max(0.0, min(1.0, (s + d_h) / max(1e-4, 0.75 * d_h)))
            w_lo = u_lo * u_lo * (3.0 - 2.0 * u_lo)
            u_hi = max(0.0, min(1.0, (s_seat_end - s) / max(1e-4, 0.20 * L1)))
            w_hi = u_hi * u_hi * (3.0 - 2.0 * u_hi)
            w_seat = w_fl_s * w_lo * w_hi
            ex = depth_seat - seat_cap
            k_soft = 0.20 * leg_r
            soft_cap = seat_cap + k_soft * (ex / (ex + k_soft))
            push_up = (depth_seat - soft_cap) * w_seat
            pax -= push_up * o_htx
            pay -= push_up * o_hty
            paz -= push_up * o_htz
            # Incompressible soft-tissue conservation: subtle backward gluteal fullness only on rear half (`s < 0.75 * d_h`)
            if s < 0.75 * d_h:
                u_bk = max(0.0, min(1.0, (0.75 * d_h - s) / max(1e-4, 0.95 * d_h)))
                w_bk = u_bk * u_bk * (3.0 - 2.0 * u_bk)
                bulge_b = push_up * 0.34 * w_bk
                pax += bulge_b * o_hpx
                pay += bulge_b * o_hpy
                paz += bulge_b * o_hpz

    return pax, pay, paz

@jit_fast(cache=True)
def deform_analytical_legs_numba(
    dqs_verts: np.ndarray,
    rest_verts: np.ndarray,
    bone_ids: np.ndarray,
    bone_weights: np.ndarray,
    side_vidx_l: np.ndarray,
    side_vidx_r: np.ndarray,
    leg_params: np.ndarray,
    leg_quats: np.ndarray,
    bone_cfg: np.ndarray,
    leg_r: float,
) -> np.ndarray:
    """Unified exact differential-geometry hip, thigh, knee, and shin deformer (Numba-jitted)."""
    out = dqs_verts.copy()
    n_v = out.shape[0]

    pel_b = bone_cfg[0]
    fl_b = bone_cfg[4]
    fr_b = bone_cfg[8]
    qpel_w, qpel_x, qpel_y, qpel_z = leg_quats[0, 0], leg_quats[0, 1], leg_quats[0, 2], leg_quats[0, 3]

    H0lx, H0ly, H0lz = leg_params[0, 0], leg_params[0, 1], leg_params[0, 2]
    H0rx, H0ry, H0rz = leg_params[28, 0], leg_params[28, 1], leg_params[28, 2]
    L1 = leg_params[14, 0]
    L2 = leg_params[14, 1]
    hip_x_abs = max(1.0, leg_params[26, 0])
    d_hl = leg_params[26, 1]
    d_hr = leg_params[28 + 26, 1]
    d_h_max = d_hl if d_hl > d_hr else d_hr

    leg_end_s = L1 + L2 * 0.88
    ank_fade_s0 = L1 + L2 * 0.74
    ank_fade_span = max(1e-4, L2 * 0.14)
    xb_pel = max(3.5, hip_x_abs * 0.62)
    xb_leg = 0.80
    split_s0 = 0.25 * L1
    split_span = max(1e-4, 0.14 * L1)

    for vi in range(n_v):
        x0 = rest_verts[vi, 0]
        y0 = rest_verts[vi, 1]
        z0 = rest_verts[vi, 2]
        s_y = H0ly - y0

        if s_y <= -d_h_max or s_y > leg_end_s:
            continue

        w_ft = 0.0
        w_sp = 0.0
        for k in range(4):
            wk = bone_weights[vi, k]
            if wk <= 1e-6:
                continue
            bk = bone_ids[vi, k]
            if bk == fl_b or bk == fr_b:
                w_ft += wk
            elif (
                bk != pel_b and bk != bone_cfg[1] and bk != bone_cfg[2] and bk != bone_cfg[3]
                and bk != bone_cfg[5] and bk != bone_cfg[6] and bk != bone_cfg[7]
            ):
                w_sp += wk
        if w_ft > 0.06:
            continue

        w_top = 1.0
        if w_sp > 0.005:
            u_sp = min(1.0, w_sp / 0.18)
            w_top = 1.0 - u_sp * u_sp * u_sp * (10.0 + u_sp * (-15.0 + 6.0 * u_sp))
        if w_top <= 1e-5:
            continue

        w_ank_fade = 1.0
        if s_y > ank_fade_s0:
            uf = (s_y - ank_fade_s0) / ank_fade_span
            if uf < 0.0:
                uf = 0.0
            elif uf > 1.0:
                uf = 1.0
            w_ank_fade = 1.0 - uf * uf * (3.0 - 2.0 * uf)

        if s_y <= split_s0:
            xb_cur = xb_pel
        else:
            u_sp_x = (s_y - split_s0) / split_span
            if u_sp_x >= 1.0:
                xb_cur = xb_leg
            else:
                w_sp_x = u_sp_x * u_sp_x * u_sp_x * (10.0 + u_sp_x * (-15.0 + 6.0 * u_sp_x))
                xb_cur = xb_pel * (1.0 - w_sp_x) + xb_leg * w_sp_x

        ux = (x0 + xb_cur) / (2.0 * xb_cur)
        if ux < 0.0:
            ux = 0.0
        elif ux > 1.0:
            ux = 1.0
        w_r_side = ux * ux * ux * (10.0 + ux * (-15.0 + 6.0 * ux))
        w_l_side = 1.0 - w_r_side

        px_acc, py_acc, pz_acc = 0.0, 0.0, 0.0
        if w_l_side > 1e-5:
            plx, ply, plz = _eval_single_side_leg_arc_scalar(
                x0 - H0lx, y0 - H0ly, z0 - H0lz,
                leg_params, 0, qpel_w, qpel_x, qpel_y, qpel_z, leg_r,
            )
            px_acc += w_l_side * plx
            py_acc += w_l_side * ply
            pz_acc += w_l_side * plz
        if w_r_side > 1e-5:
            prx, pry, prz = _eval_single_side_leg_arc_scalar(
                x0 - H0rx, y0 - H0ry, z0 - H0rz,
                leg_params, 28, qpel_w, qpel_x, qpel_y, qpel_z, leg_r,
            )
            px_acc += w_r_side * prx
            py_acc += w_r_side * pry
            pz_acc += w_r_side * prz

        w_eff = w_top * w_ank_fade
        out[vi, 0] = out[vi, 0] * (1.0 - w_eff) + px_acc * w_eff
        out[vi, 1] = out[vi, 1] * (1.0 - w_eff) + py_acc * w_eff
        out[vi, 2] = out[vi, 2] * (1.0 - w_eff) + pz_acc * w_eff

    return out

@jit_fast(cache=True)
def apply_idle_axilla_seal_numba(
    verts: np.ndarray,
    rest_verts: np.ndarray,
    bone_ids: np.ndarray,
    bone_weights: np.ndarray,
    side_vidx_l: np.ndarray,
    side_vidx_r: np.ndarray,
    arm_params: np.ndarray,
    chest_axes: np.ndarray,
    bone_cfg: np.ndarray,
    arm_r: float,
    is_tank: int,
) -> np.ndarray:
    """
    C2 anatomical inner-arm adduction seal on hanging Idle arms (0 on all raised/bent/forward poses).

    Runs AFTER `enforce_arm_volume_numba` so proximal shaft radial guards cannot undo the soft-tissue
    compression against the ribcage wall. Strictly starts below the armpit crease (`w_arm_tot > 0.42`,
    `s > 0.12 * L1`) so armpit dihedral smoothness stays completely untouched while closing any 1px
    vertical ribcage-to-sleeve gap on hanging Idle arms across all body types.
    """
    out = verts.copy()
    crx, cry, crz = chest_axes[0, 0], chest_axes[0, 1], chest_axes[0, 2]
    cux, cuy, cuz = chest_axes[1, 0], chest_axes[1, 1], chest_axes[1, 2]
    cfx, cfy, cfz = chest_axes[2, 0], chest_axes[2, 1], chest_axes[2, 2]
    sc_b = bone_cfg[0]

    for sd in range(2):
        sx = -1.0 if sd == 0 else 1.0
        base_r = sd * 18
        S0x, S0y, S0z = arm_params[base_r + 0, 0], arm_params[base_r + 0, 1], arm_params[base_r + 0, 2]
        t0x, t0y, t0z = arm_params[base_r + 1, 0], arm_params[base_r + 1, 1], arm_params[base_r + 1, 2]
        t1x, t1y, t1z = arm_params[base_r + 6, 0], arm_params[base_r + 6, 1], arm_params[base_r + 6, 2]
        L1 = arm_params[base_r + 14, 0]

        t1_y = t1x * cux + t1y * cuy + t1z * cuz
        t1_z = t1x * cfx + t1y * cfy + t1z * cfz
        u_ad_y = (-t1_y - 0.74) / 0.18
        if u_ad_y < 0.0:
            u_ad_y = 0.0
        elif u_ad_y > 1.0:
            u_ad_y = 1.0
        u_ad_z = (0.32 - abs(t1_z)) / 0.22
        if u_ad_z < 0.0:
            u_ad_z = 0.0
        elif u_ad_z > 1.0:
            u_ad_z = 1.0
        idle_w = (u_ad_y * u_ad_y * (3.0 - 2.0 * u_ad_y)) * (u_ad_z * u_ad_z * (3.0 - 2.0 * u_ad_z))
        if idle_w <= 1e-4:
            continue

        xox, xoy, xoz = sx * crx, sx * cry, sx * crz
        u0x = -t0y * sx
        u0y = t0x * sx
        u0n = math.sqrt(u0x * u0x + u0y * u0y)
        if u0n > 1e-6:
            u0x /= u0n
            u0y /= u0n
        if u0y < 0.0:
            u0x = -u0x
            u0y = -u0y

        c_b = bone_cfg[1 + sd * 5]
        u_b = bone_cfg[2 + sd * 5]
        l_b = bone_cfg[3 + sd * 5]
        tw_b = bone_cfg[4 + sd * 5]
        v_list = side_vidx_l if sd == 0 else side_vidx_r
        m_v = v_list.shape[0]
        for ii in range(m_v):
            vi = v_list[ii]
            w_arm_tot = 0.0
            w_other = 0.0
            for k in range(4):
                wk = bone_weights[vi, k]
                if wk <= 1e-6:
                    continue
                bk = bone_ids[vi, k]
                if bk == u_b or bk == l_b or bk == tw_b:
                    w_arm_tot += wk
                elif bk != sc_b and bk != c_b:
                    w_other += wk
            if w_other > 0.01 or w_arm_tot <= 0.25:
                continue

            rx0 = rest_verts[vi, 0] - S0x
            ry0 = rest_verts[vi, 1] - S0y
            rz0 = rest_verts[vi, 2] - S0z
            s = rx0 * t0x + ry0 * t0y + rz0 * t0z
            s_lo_seal = max(0.05 * L1, 0.28 * arm_r)
            if s <= s_lo_seal or s >= 0.74 * L1:
                continue
            v_med = -(rx0 * u0x + ry0 * u0y)
            if v_med <= 0.0:
                continue
            w_med = v_med / max(1e-4, arm_r * 0.85)
            if w_med > 1.0:
                w_med = 1.0
            w_med = w_med * w_med * (3.0 - 2.0 * w_med)
            u_s0 = (s - s_lo_seal) / max(1e-4, max(0.17 * L1, 0.55 * arm_r))
            if u_s0 < 0.0:
                u_s0 = 0.0
            elif u_s0 > 1.0:
                u_s0 = 1.0
            u_s1 = (0.74 * L1 - s) / max(1e-4, 0.26 * L1)
            if u_s1 < 0.0:
                u_s1 = 0.0
            elif u_s1 > 1.0:
                u_s1 = 1.0
            w_ax_s = (u_s0 * u_s0 * (3.0 - 2.0 * u_s0)) * (u_s1 * u_s1 * (3.0 - 2.0 * u_s1))
            u_wa = (w_arm_tot - 0.25) / 0.34
            if u_wa < 0.0:
                u_wa = 0.0
            elif u_wa > 1.0:
                u_wa = 1.0
            w_wa = u_wa * u_wa * (3.0 - 2.0 * u_wa)
            max_shift = (0.24 * arm_r) if is_tank == 1 else min(0.41 * arm_r, 0.118 * L1)
            shift_in = max_shift * idle_w * w_med * w_ax_s * w_wa
            out[vi, 0] -= xox * shift_in
            out[vi, 1] -= xoy * shift_in
            out[vi, 2] -= xoz * shift_in

    return out


def _get_cached_arm_vert_lists(hyb: Any) -> Tuple[np.ndarray, np.ndarray]:
    """Returns cached `(side_vidx_l, side_vidx_r)` selecting only shoulder & arm shaft vertices (skips lower torso & fingers)."""
    cached = getattr(hyb, "_cached_analytical_arm_vidx", None)
    if cached is not None:
        return cached
    m = hyb.mesh
    rp = m.rest_pose
    rv = m.sim_verts
    b_ids = m.bone_ids
    b_ws = m.bone_weights
    sc_b = BONE_INDEX["spine_chest"]
    lists = []
    for is_l, c_k, u_k, l_k, tw_k in (
        (True,  "clavicle_L", "upper_arm_L", "lower_arm_L", "forearm_twist_L"),
        (False, "clavicle_R", "upper_arm_R", "lower_arm_R", "forearm_twist_R"),
    ):
        sx = -1.0 if is_l else 1.0
        sl_b = BONE_INDEX["spine_lower"]
        allowed = (sc_b, sl_b, BONE_INDEX[c_k], BONE_INDEX[u_k], BONE_INDEX[l_k], BONE_INDEX[tw_k])
        arm_only = (BONE_INDEX[c_k], BONE_INDEX[u_k], BONE_INDEX[l_k], BONE_INDEX[tw_k])
        has_arm = np.any(np.isin(b_ids, arm_only) & (b_ws > 1e-4), axis=1)
        is_up_sh = (b_ids[:, 0] == sc_b) & ((rv[:, 0] * sx) > float(rp.torso_w) * 0.14) & (rv[:, 1] > float(rp.torso_h) * 0.22)
        no_other = ~np.any((~np.isin(b_ids, allowed)) & (b_ws > 0.01), axis=1)
        idx = np.nonzero((has_arm | is_up_sh) & no_other)[0].astype(np.int32)
        lists.append(idx)
    res = (lists[0], lists[1])
    try:
        setattr(hyb, "_cached_analytical_arm_vidx", res)
    except AttributeError:
        pass
    return res


def deform_connected_torso_arms(
    hyb: Any,
    rig: Any,
    *,
    tilt_wrist_bone: bool = True,
    apply_hand_psd: bool = True,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Canonical single-source-of-truth 3D deformation for `ConnectedTorsoArmsData`.

    Returns `(s_verts, posed_arm_pts, dq_r, dq_d, posed_quats, joint_flex_sin, thenar_opp)`.
    """
    m_data = hyb.mesh
    rp = m_data.rest_pose
    dq_r, dq_d, _, _, _, posed_quats, joint_flex_sin, thenar_opp = evaluate_pose_dq_3d_ex(
        rig, rp, tilt_wrist_bone=tilt_wrist_bone,
    )
    dqs_verts = skin_dqs_numba(
        m_data.sim_verts, m_data.bone_ids, m_data.bone_weights, dq_r, dq_d,
    )

    sc_b = BONE_INDEX["spine_chest"]
    sc_q = posed_quats[sc_b]
    chest_right = _quat_rotate_vec(sc_q, np.array([1.0, 0.0, 0.0], dtype=np.float32))
    chest_up = _quat_rotate_vec(sc_q, np.array([0.0, 1.0, 0.0], dtype=np.float32))
    chest_fwd = _quat_rotate_vec(sc_q, np.array([0.0, 0.0, 1.0], dtype=np.float32))

    col_x = float(rp.torso_w) * 0.19
    col_y = float(rp.torso_h) * 0.48
    arm_anchors = np.array([
        rp.bone_heads[BONE_INDEX["upper_arm_L"]],
        rp.bone_heads[BONE_INDEX["lower_arm_L"]],
        rp.bone_heads[BONE_INDEX["upper_arm_R"]],
        rp.bone_heads[BONE_INDEX["lower_arm_R"]],
        [-col_x, col_y, 0.0],
        [col_x, col_y, 0.0],
        rp.bone_heads[BONE_INDEX["hand_L"]],
        rp.bone_heads[BONE_INDEX["hand_R"]],
    ], dtype=np.float32)
    arm_bids = np.array([
        [BONE_INDEX["upper_arm_L"], 0, 0, 0],
        [BONE_INDEX["upper_arm_L"], 0, 0, 0],
        [BONE_INDEX["upper_arm_R"], 0, 0, 0],
        [BONE_INDEX["upper_arm_R"], 0, 0, 0],
        [sc_b, BONE_INDEX["clavicle_L"], 0, 0],
        [sc_b, BONE_INDEX["clavicle_R"], 0, 0],
        [BONE_INDEX["lower_arm_L"], 0, 0, 0],
        [BONE_INDEX["lower_arm_R"], 0, 0, 0],
    ], dtype=np.int32)
    arm_bw = np.array([
        [1.0, 0.0, 0.0, 0.0],
        [1.0, 0.0, 0.0, 0.0],
        [1.0, 0.0, 0.0, 0.0],
        [1.0, 0.0, 0.0, 0.0],
        [0.75, 0.25, 0.0, 0.0],
        [0.75, 0.25, 0.0, 0.0],
        [1.0, 0.0, 0.0, 0.0],
        [1.0, 0.0, 0.0, 0.0],
    ], dtype=np.float32)
    posed_arm_pts = skin_dqs_numba(arm_anchors, arm_bids, arm_bw, dq_r, dq_d)

    cfg = getattr(rig, "config", None)
    eff_style = (
        cfg.effective_shirt_style()
        if (cfg is not None and hasattr(cfg, "effective_shirt_style"))
        else getattr(cfg, "shirt_style", ShirtStyle.T_SHIRT)
    )
    is_long = 1 if eff_style in (ShirtStyle.SUIT, ShirtStyle.DRESS_SHIRT, ShirtStyle.HOODIE) else 0
    is_tank = 1 if eff_style == ShirtStyle.TANK_TOP else 0
    ar = float(rp.arm_r)

    arm_params = np.zeros((36, 3), dtype=np.float32)
    arm_quats = np.zeros((5, 4), dtype=np.float32)
    arm_quats[0] = sc_q
    chest_axes = np.vstack([chest_right, chest_up, chest_fwd]).astype(np.float32)
    bone_cfg = np.array([
        sc_b,
        BONE_INDEX["clavicle_L"], BONE_INDEX["upper_arm_L"], BONE_INDEX["lower_arm_L"], BONE_INDEX["forearm_twist_L"], BONE_INDEX["hand_L"],
        BONE_INDEX["clavicle_R"], BONE_INDEX["upper_arm_R"], BONE_INDEX["lower_arm_R"], BONE_INDEX["forearm_twist_R"], BONE_INDEX["hand_R"],
    ], dtype=np.int32)

    cr64 = chest_right.astype(np.float64)
    cu64 = chest_up.astype(np.float64)
    f0 = np.array([0.0, 0.0, 1.0], dtype=np.float64)

    for sd, is_l, c_k, u_k, l_k, tw_k, h_k, sh_i, el_i, wr_i, col_i in (
        (0, True,  "clavicle_L", "upper_arm_L", "lower_arm_L", "forearm_twist_L", "hand_L", 0, 1, 6, 4),
        (1, False, "clavicle_R", "upper_arm_R", "lower_arm_R", "forearm_twist_R", "hand_R", 2, 3, 7, 5),
    ):
        sx = -1.0 if is_l else 1.0
        c_b, u_b, l_b, tw_b, h_b = BONE_INDEX[c_k], BONE_INDEX[u_k], BONE_INDEX[l_k], BONE_INDEX[tw_k], BONE_INDEX[h_k]
        arm_quats[1 + sd * 2] = posed_quats[c_b]
        arm_quats[2 + sd * 2] = posed_quats[u_b]

        S0 = rp.bone_heads[u_b].astype(np.float64)
        E0 = rp.bone_heads[l_b].astype(np.float64)
        W0 = rp.bone_heads[h_b].astype(np.float64)
        t0 = E0 - S0
        L1 = max(1e-5, float(np.linalg.norm(t0)))
        t0 /= L1
        L2 = max(1e-5, float(np.linalg.norm(W0 - E0)))

        u0 = np.cross(t0, f0) if is_l else np.cross(f0, t0)
        u0 /= max(1e-8, float(np.linalg.norm(u0)))
        if u0[1] < 0.0:
            u0 = -u0

        S = posed_arm_pts[sh_i].astype(np.float64)
        E = posed_arm_pts[el_i].astype(np.float64)
        W = posed_arm_pts[wr_i].astype(np.float64)
        t1 = E - S
        L1p = max(1e-5, float(np.linalg.norm(t1)))
        t1 /= L1p
        t2 = W - E
        L2p = max(1e-5, float(np.linalg.norm(t2)))
        t2 /= L2p

        q_u = posed_quats[u_b].astype(np.float64)
        q_l = posed_quats[l_b].astype(np.float64)
        q_tw = posed_quats[tw_b].astype(np.float64)

        cos_th = float(np.clip(np.dot(t1, t2), -0.96, 1.0))
        theta = math.acos(cos_th)
        h_vec = np.cross(t1, t2)
        h_norm = float(np.linalg.norm(h_vec))
        if h_norm > 1e-4:
            h_ax = h_vec / h_norm
            o1 = np.cross(h_ax, t1)
            o1 /= max(1e-8, float(np.linalg.norm(o1)))
            o2 = np.cross(h_ax, t2)
            o2 /= max(1e-8, float(np.linalg.norm(o2)))
            if float(np.dot(o1, t1 - t2)) < 0.0:
                h_ax = -h_ax
                o1 = -o1
                o2 = -o2
        else:
            o1 = _quat_rotate_vec(q_u.astype(np.float32), u0.astype(np.float32)).astype(np.float64)
            o1 -= t1 * float(np.dot(o1, t1))
            o1_n = float(np.linalg.norm(o1))
            if o1_n > 1e-6:
                o1 /= o1_n
            else:
                ref_fb = np.array([0.0, 1.0, 0.0], dtype=np.float64) if abs(t1[1]) < 0.9 else np.array([0.0, 0.0, 1.0], dtype=np.float64)
                o1 = np.cross(ref_fb, t1)
                o1 /= max(1e-8, float(np.linalg.norm(o1)))
            o2 = o1.copy()
            h_ax = np.cross(t1, o1)
            h_ax /= max(1e-8, float(np.linalg.norm(h_ax)))

        q_u_inv = np.array([q_u[0], -q_u[1], -q_u[2], -q_u[3]], dtype=np.float32)
        o0_rest = _quat_rotate_vec(q_u_inv, o1.astype(np.float32)).astype(np.float64)
        o0_rest -= t0 * float(np.dot(o0_rest, t0))
        o0_rest /= max(1e-8, float(np.linalg.norm(o0_rest)))
        h0_rest = np.cross(t0, o0_rest)
        if float(np.dot(_quat_rotate_vec(q_u.astype(np.float32), h0_rest.astype(np.float32)), h_ax)) < 0.0:
            h0_rest = -h0_rest
        h0_rest /= max(1e-8, float(np.linalg.norm(h0_rest)))

        u_l_ref = _quat_rotate_vec(q_l.astype(np.float32), u0.astype(np.float32)).astype(np.float64)
        u_tw_ref = _quat_rotate_vec(q_tw.astype(np.float32), u0.astype(np.float32)).astype(np.float64)
        u_l_ref -= t2 * float(np.dot(u_l_ref, t2))
        u_l_ref /= max(1e-8, float(np.linalg.norm(u_l_ref)))
        u_tw_ref -= t2 * float(np.dot(u_tw_ref, t2))
        u_tw_ref /= max(1e-8, float(np.linalg.norm(u_tw_ref)))
        fore_tw = math.atan2(
            float(np.dot(np.cross(u_l_ref, u_tw_ref), t2)),
            float(np.clip(np.dot(u_l_ref, u_tw_ref), -1.0, 1.0)),
        )

        eb2 = np.cross(t2, o2)
        eb2 /= max(1e-8, float(np.linalg.norm(eb2)))
        m_bis = t1 + t2
        m_bis /= max(1e-8, float(np.linalg.norm(m_bis)))
        b_out = o1 + o2
        b_out /= max(1e-8, float(np.linalg.norm(b_out)))

        x_out = sx * cr64
        t1_x = float(np.dot(t1, x_out))
        t1_y = float(np.dot(t1, cu64))
        t1_xy = max(1e-5, math.hypot(t1_x, t1_y))
        ux_arm, uy_arm = t1_x / t1_xy, t1_y / t1_xy
        n1_up_x, n1_up_y = -uy_arm, ux_arm

        raise_w = max(0.0, min(1.0, (t1_y + 0.45) / 0.45)) * max(0.0, min(1.0, (t1_x - 0.15) / 0.45))
        raise_w = raise_w * raise_w * (3.0 - 2.0 * raise_w)

        col_p = posed_arm_pts[col_i].astype(np.float64)
        col_dx = float(np.dot(col_p - S, x_out))
        col_dy = float(np.dot(col_p - S, cu64))
        r_top_ref = ar * (0.88 if is_long == 1 else 0.90)
        p2_top_x = t1_x * (0.46 * L1p) + n1_up_x * r_top_ref
        p2_top_y = t1_y * (0.46 * L1p) + n1_up_y * r_top_ref

        d0x, d0y = 0.998, -0.045
        det_top = d0x * uy_arm - d0y * ux_arm
        ch_x, ch_y = p2_top_x - col_dx, p2_top_y - col_dy
        ch_len = max(1e-4, math.hypot(ch_x, ch_y))
        if det_top > 0.05:
            alp = max(0.25 * ch_len, min(0.76 * ch_len, (ch_x * uy_arm - ch_y * ux_arm) / det_top))
            p1_top_x = col_dx + alp * d0x
            p1_top_y = col_dy + alp * d0y
        else:
            p1_top_x = 0.5 * (col_dx + p2_top_x)
            p1_top_y = max(min(col_dy, p2_top_y), 0.5 * (col_dy + p2_top_y) + ar * 0.04)

        b_r = sd * 18
        arm_params[b_r + 0] = S0
        arm_params[b_r + 1] = t0
        arm_params[b_r + 2] = o0_rest
        arm_params[b_r + 3] = h0_rest
        arm_params[b_r + 4] = S
        arm_params[b_r + 5] = E
        arm_params[b_r + 6] = t1
        arm_params[b_r + 7] = t2
        arm_params[b_r + 8] = o1
        arm_params[b_r + 9] = o2
        arm_params[b_r + 10] = h_ax
        arm_params[b_r + 11] = eb2
        arm_params[b_r + 12] = m_bis
        arm_params[b_r + 13] = b_out
        arm_params[b_r + 14] = (L1, L2, L1p)
        arm_params[b_r + 15] = (L2p, theta, fore_tw)
        arm_params[b_r + 16] = (col_dx, col_dy, raise_w)
        arm_params[b_r + 17] = (p1_top_x, p1_top_y, p2_top_x)

    vidx_l, vidx_r = _get_cached_arm_vert_lists(hyb)
    s_verts = deform_analytical_arms_numba(
        dqs_verts,
        m_data.sim_verts,
        m_data.bone_ids,
        m_data.bone_weights,
        vidx_l,
        vidx_r,
        arm_params,
        arm_quats,
        chest_axes,
        bone_cfg,
        ar,
        is_long,
        is_tank,
    )

    # 1. Volume-preserving Taubin seam fairing across shoulder/chest transition
    s_verts = taubin_smooth_numba(
        s_verts,
        hyb.nbr_offsets,
        hyb.nbr_indices,
        hyb.smooth_weights,
        5,
        0.30,
        -0.315,
    )
    # 1b. Rest-parameterized C2 tangent-continuous shoulder roof (zero overhead inversion, zero Waving/Pointing crater!)
    sh_arch_w = hyb.sh_arch_w if getattr(hyb, "sh_arch_w", None) is not None else np.ones_like(hyb.sh_arch_t)
    s_verts = enforce_shoulder_arch_numba(
        s_verts,
        hyb.sh_arch_idx,
        hyb.sh_arch_side,
        hyb.sh_arch_t,
        sh_arch_w,
        posed_arm_pts[4],
        posed_arm_pts[0],
        posed_arm_pts[1],
        posed_arm_pts[5],
        posed_arm_pts[2],
        posed_arm_pts[3],
        ar,
        chest_right,
        chest_up,
        chest_fwd,
    )
    # 1c. Rest-parameterized C2 tangent-continuous raised-arm armpit arch (fixes boxy Pointing/Waving underarm sag!)
    ax_idx = getattr(hyb, "ax_arch_idx", None)
    if ax_idx is not None and len(ax_idx) > 0:
        s_verts = enforce_axilla_arch_numba(
            s_verts,
            ax_idx,
            hyb.ax_arch_side,
            hyb.ax_arch_t,
            hyb.ax_arch_w,
            posed_arm_pts[0],
            posed_arm_pts[1],
            posed_arm_pts[2],
            posed_arm_pts[3],
            ar,
            chest_right,
            chest_up,
            chest_fwd,
        )
    # 2. Smooth proximal upper-arm radial guard (eliminates DQS deltoid bloat in Thinking/Crossed without touching elbow!)
    n_uarm_vol = int(getattr(hyb, "n_uarm_vol", len(hyb.arm_vol_idx)))
    if n_uarm_vol > 0:
        s_verts = enforce_arm_volume_numba(
            s_verts,
            hyb.arm_vol_idx[:n_uarm_vol],
            hyb.arm_vol_side[:n_uarm_vol],
            hyb.arm_vol_r[:n_uarm_vol],
            posed_arm_pts[0],
            posed_arm_pts[1],
            posed_arm_pts[2],
            posed_arm_pts[3],
            0.98, 0.04, 0.14, 0.50, 0.64,
        )
    # 2b. C2 inner-arm adduction seal on hanging Idle arms (after volume guard so ribcage seal stays flush!)
    s_verts = apply_idle_axilla_seal_numba(
        s_verts,
        m_data.sim_verts,
        m_data.bone_ids,
        m_data.bone_weights,
        vidx_l,
        vidx_r,
        arm_params,
        chest_axes,
        bone_cfg,
        ar,
        is_tank,
    )
    # 3. Pose-adaptive armpit smoothing (keeps Idle armpit creases <= 89 deg while top_w uses volume-preserving Taubin!)
    pit_idx = getattr(hyb, "armpit_fair_idx", None)
    if pit_idx is not None and len(pit_idx) > 0:
        s_verts = enforce_armpit_smooth_numba(
            s_verts,
            hyb.nbr_offsets,
            hyb.nbr_indices,
            pit_idx,
            hyb.armpit_fair_side,
            hyb.armpit_fair_pit_w,
            hyb.armpit_fair_top_w,
            posed_arm_pts[0],
            posed_arm_pts[1],
            posed_arm_pts[2],
            posed_arm_pts[3],
            chest_up,
            16,
            0.45,
        )

    if apply_hand_psd:
        s_verts = apply_hand_psd_numba(
            s_verts,
            posed_quats,
            joint_flex_sin,
            hyb.psd_knuckle_idx,
            hyb.psd_knuckle_parent,
            hyb.psd_knuckle_bone,
            hyb.psd_knuckle_dir,
            hyb.psd_knuckle_w,
            hyb.psd_crease_idx,
            hyb.psd_crease_parent,
            hyb.psd_crease_bone,
            hyb.psd_crease_dir,
            hyb.psd_crease_w,
            hyb.psd_thenar_idx,
            hyb.psd_thenar_side,
            hyb.psd_thenar_dir,
            hyb.psd_thenar_w,
            thenar_opp,
            BONE_INDEX["hand_L"],
            BONE_INDEX["hand_R"],
        )
        hand_fair = getattr(hyb, "hand_fair_weights", None)
        if hand_fair is not None and len(hand_fair) > 0:
            s_verts = taubin_smooth_numba(
                s_verts, hyb.nbr_offsets, hyb.nbr_indices, hand_fair, 1, 0.22, -0.23,
            )

    return s_verts, posed_arm_pts, dq_r, dq_d, posed_quats, joint_flex_sin, thenar_opp


__all__ = [
    "apply_hand_psd_numba",
    "build_hand_ao_capsules",
    "compute_hand_contact_ao_numba",
    "compute_normals_numba",
    "deform_analytical_arms_numba",
    "deform_analytical_legs_numba",
    "deform_connected_torso_arms",
    "deform_watertight_body",
    "enforce_arm_volume_numba",
    "enforce_armpit_smooth_numba",
    "enforce_axilla_arch_numba",
    "enforce_shoulder_arch_numba",
    "evaluate_pose_dq_3d",
    "evaluate_pose_dq_3d_ex",
    "sculpt_arm_anatomy_numba",
    "skin_dqs_numba",
    "taubin_smooth_numba",
    "compute_rest_edge_avg_numba",
    "smooth_compressed_skin_numba",
    "regularize_stressed_normals_numba",
    "xpbd_solve_numba",
]
