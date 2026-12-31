"""
Canonical 60-Bone 3D Skeletal Pose & Forward-Kinematics Engine (`pose.py`).

Decouples 3D character animation from legacy 2D scalar angles (`PuppetCharacter`),
providing:
  - `SkeletonPose3D`: canonical local-quaternion pose buffer (`root_pos`,
    `pelvis_offset`, `local_quats[60, 4]`, `blendshapes`, `gaze_offset`, `expression`)
    with quaternion SLERP crossfading and JSON-safe serialization.
  - `evaluate_skeleton_pose_3d_world` / `evaluate_skeleton_pose_3d`: pure 3D
    hierarchical FK over `BONE_TOPO_ORDER` with automatic Rigify-style swing-twist
    distribution onto `thigh_twist_L/R`, `upper_arm_twist_L/R`, and `forearm_twist_L/R`.
  - `extract_pose_3d_from_rig`: one-way bridge converting legacy 2D rig poses into
    canonical `SkeletonPose3D` instances for unified locomotion & clip blending.
"""

from dataclasses import dataclass, field
import math
from typing import Any, Dict, Mapping, Optional, Sequence, Tuple

import numpy as np

from .manifold import (
    BONE_INDEX,
    BONE_NAMES,
    BONE_PARENT_IDS,
    BONE_TOPO_ORDER,
    NUM_BONES,
    SkeletonRestPose,
)


def normalize_quat(q: np.ndarray) -> np.ndarray:
    """Returns unit `(w, x, y, z)` float32 quaternion (falling back to identity)."""
    arr = np.asarray(q, dtype=np.float32).reshape(4)
    n = float(np.linalg.norm(arr))
    if n < 1e-7:
        return np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32)
    return (arr / n).astype(np.float32)


def quat_mul(q1: np.ndarray, q2: np.ndarray) -> np.ndarray:
    """Multiplies two `(w, x, y, z)` quaternions."""
    w1, x1, y1, z1 = float(q1[0]), float(q1[1]), float(q1[2]), float(q1[3])
    w2, x2, y2, z2 = float(q2[0]), float(q2[1]), float(q2[2]), float(q2[3])
    return np.array([
        w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
        w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
        w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
        w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
    ], dtype=np.float32)


def quat_conj(q: np.ndarray) -> np.ndarray:
    """Returns conjugate (inverse for unit quaternion) of `(w, x, y, z)`."""
    return np.array([float(q[0]), -float(q[1]), -float(q[2]), -float(q[3])], dtype=np.float32)


def quat_rotate_vec(q: np.ndarray, v: np.ndarray) -> np.ndarray:
    """Rotates 3D vector `v` by unit quaternion `q = (w, x, y, z)`."""
    s = float(q[0])
    u = q[1:4]
    uv = np.cross(u, v)
    uuv = np.cross(u, uv)
    return (v + 2.0 * (s * uv + uuv)).astype(np.float32)


def axis_angle_to_quat(axis: Sequence[float], angle_deg: float) -> np.ndarray:
    """Constructs unit `(w, x, y, z)` quaternion rotating `angle_deg` around `axis`."""
    ax = np.asarray(axis, dtype=np.float32).reshape(3)
    n = float(np.linalg.norm(ax))
    if n < 1e-7 or abs(float(angle_deg)) < 1e-7:
        return np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32)
    half = 0.5 * math.radians(float(angle_deg))
    s = math.sin(half) / n
    return np.array([math.cos(half), ax[0] * s, ax[1] * s, ax[2] * s], dtype=np.float32)


def euler_xyz_to_quat(rx_deg: float = 0.0, ry_deg: float = 0.0, rz_deg: float = 0.0) -> np.ndarray:
    """Constructs unit `(w, x, y, z)` quaternion from XYZ Euler degrees (`q_z * q_y * q_x`)."""
    qx = axis_angle_to_quat((1.0, 0.0, 0.0), rx_deg)
    qy = axis_angle_to_quat((0.0, 1.0, 0.0), ry_deg)
    qz = axis_angle_to_quat((0.0, 0.0, 1.0), rz_deg)
    return normalize_quat(quat_mul(qz, quat_mul(qy, qx)))


def slerp_quat(q1: np.ndarray, q2: np.ndarray, t: float) -> np.ndarray:
    """Shortest-arc spherical linear interpolation between unit quaternions."""
    w = max(0.0, min(1.0, float(t)))
    a = normalize_quat(q1)
    b = normalize_quat(q2)
    dot = float(np.dot(a, b))
    if dot < 0.0:
        b = -b
        dot = -dot
    if dot > 0.9995:
        return normalize_quat(a + (b - a) * w)
    th0 = math.acos(min(1.0, max(-1.0, dot)))
    s0_inv = 1.0 / max(1e-6, math.sin(th0))
    th = th0 * w
    return normalize_quat(a * (math.sin(th0 - th) * s0_inv) + b * (math.sin(th) * s0_inv))


def swing_twist_decompose(q: np.ndarray, axis: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """
    Exact swing-twist decomposition `q = q_swing * q_twist` about unit `axis` in `q`'s frame.
    Returns `(q_swing, q_twist)` both normalized `(w, x, y, z)` quaternions.
    """
    qn = normalize_quat(q)
    ax = np.asarray(axis, dtype=np.float32).reshape(3)
    ax_n = float(np.linalg.norm(ax))
    if ax_n < 1e-7:
        ident = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32)
        return qn, ident
    ax = ax / ax_n
    proj = float(np.dot(qn[1:4], ax)) * ax
    q_tw = np.array([float(qn[0]), float(proj[0]), float(proj[1]), float(proj[2])], dtype=np.float32)
    tw_n = float(np.linalg.norm(q_tw))
    if tw_n < 1e-6:
        q_tw = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32)
    else:
        q_tw = (q_tw / tw_n).astype(np.float32)
    q_sw = normalize_quat(quat_mul(qn, quat_conj(q_tw)))
    return q_sw, q_tw



def clamp_hip_rom_quat(q_loc: np.ndarray, is_left: bool = True) -> np.ndarray:
    """Clamps a local hip quaternion `(thigh_L/R)` inside anatomical human ROM.

    Decomposes `q_loc = q_swing * q_twist` about the femoral axis `(0, -1, 0)`:
      - Axial femoral roll (internal/external rotation): clamped to `[-45, +45]` deg
      - Swing plane: flexion (`-X`, forward) `[0..135]` deg, extension (`+X`, backward) `[0..32]` deg,
        abduction (outward) `[0..52]` deg, adduction (inward) `[0..30]` deg via smooth elliptical cone.
    """
    q = normalize_quat(np.asarray(q_loc, dtype=np.float32))
    if _is_identity_quat(q, tol=1e-6):
        return q
    fem_ax = np.array([0.0, -1.0, 0.0], dtype=np.float32)
    q_sw, q_tw = swing_twist_decompose(q, fem_ax)

    tw_sin = float(np.dot(q_tw[1:], fem_ax))
    tw_ang = 2.0 * math.atan2(tw_sin, float(q_tw[0]))
    tw_ang = max(math.radians(-45.0), min(math.radians(45.0), tw_ang))
    q_tw_c = axis_angle_to_quat(fem_ax, math.degrees(tw_ang))

    sw_v = q_sw[1:].astype(np.float64)
    sw_n = float(np.linalg.norm(sw_v))
    if sw_n < 1e-6:
        return q_tw_c
    sw_ang = 2.0 * math.atan2(sw_n, max(1e-8, float(q_sw[0])))
    rot_vec = (sw_v / sw_n) * sw_ang
    rx = float(rot_vec[0])
    rz = float(rot_vec[2])
    lim_x = math.radians(135.0 if rx <= 0.0 else 32.0)
    is_abd = (rz < 0.0) if is_left else (rz > 0.0)
    lim_z = math.radians(52.0 if is_abd else 30.0)
    ell = math.hypot(rx / lim_x, rz / lim_z)
    if ell > 1.0:
        rx /= ell
        rz /= ell
    ang_c = math.hypot(rx, rz)
    if ang_c < 1e-6:
        q_sw_c = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32)
    else:
        q_sw_c = axis_angle_to_quat((rx / ang_c, 0.0, rz / ang_c), math.degrees(ang_c))
    return normalize_quat(quat_mul(q_sw_c, q_tw_c))


def clamp_knee_hinge_quat(q_loc: np.ndarray, max_flex_deg: float = 145.0) -> np.ndarray:
    """Enforces a strict 1-DOF anatomical knee hinge (`+X` flexion `[0..max_flex_deg]`, `0.000 deg` twist/valgus)."""
    q = normalize_quat(np.asarray(q_loc, dtype=np.float32))
    if _is_identity_quat(q, tol=1e-6):
        return np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32)
    hinge_ax = np.array([1.0, 0.0, 0.0], dtype=np.float32)
    _, q_x = swing_twist_decompose(q, hinge_ax)
    ang = 2.0 * math.atan2(float(q_x[1]), float(q_x[0]))
    ang_deg = max(0.0, min(float(max_flex_deg), math.degrees(ang)))
    return axis_angle_to_quat(hinge_ax, ang_deg)


def clamp_ankle_rom_quat(q_loc: np.ndarray) -> np.ndarray:
    """Clamps local ankle quaternion (`foot_L/R`) inside anatomical talocrural + subtalar ROM.

    - Dorsiflexion (`-X`, toes up): `[-42, 0]` deg; Plantarflexion (`+X`, toes down): `[0, +55]` deg
    - Inversion / eversion (`±Z` bank): `[-24, +24]` deg
    - Subtalar transverse yaw (`±Y`): `[-20, +20]` deg
    """
    q = normalize_quat(np.asarray(q_loc, dtype=np.float32))
    if _is_identity_quat(q, tol=1e-6):
        return q
    y_ax = np.array([0.0, 1.0, 0.0], dtype=np.float32)
    q_xz, q_y = swing_twist_decompose(q, y_ax)
    yaw_ang = 2.0 * math.atan2(float(q_y[2]), float(q_y[0]))
    yaw_c = max(math.radians(-20.0), min(math.radians(20.0), yaw_ang))
    q_y_c = axis_angle_to_quat(y_ax, math.degrees(yaw_c))

    v_xz = q_xz[1:].astype(np.float64)
    n_xz = float(np.linalg.norm(v_xz))
    if n_xz < 1e-6:
        return q_y_c
    ang_xz = 2.0 * math.atan2(n_xz, max(1e-8, float(q_xz[0])))
    rv = (v_xz / n_xz) * ang_xz
    rx = float(rv[0])
    rz = float(rv[2])
    lim_x = math.radians(42.0 if rx <= 0.0 else 55.0)
    lim_z = math.radians(24.0)
    ell = math.hypot(rx / lim_x, rz / lim_z)
    if ell > 1.0:
        rx /= ell
        rz /= ell
    ang_c = math.hypot(rx, rz)
    if ang_c < 1e-6:
        q_xz_c = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32)
    else:
        q_xz_c = axis_angle_to_quat((rx / ang_c, 0.0, rz / ang_c), math.degrees(ang_c))
    return normalize_quat(quat_mul(q_xz_c, q_y_c))

def _thumb_joint_basis(rest: SkeletonRestPose, bone_name: str, is_left: bool) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Builds an orthonormal local anatomical frame `(e_axis, e_flex, e_abd)` for a thumb joint."""
    sfx = "L" if is_left else "R"
    ax_b = np.asarray(rest.bone_dirs[BONE_INDEX[bone_name]], dtype=np.float64)
    ax_b /= max(1e-6, float(np.linalg.norm(ax_b)))
    ax_h = np.asarray(rest.bone_dirs[BONE_INDEX[f"hand_{sfx}"]], dtype=np.float64)
    ax_h /= max(1e-6, float(np.linalg.norm(ax_h)))
    fwd_w = np.array([0.0, 0.0, 1.0], dtype=np.float64)
    up_h = np.cross(fwd_w, ax_h) * (-1.0 if is_left else 1.0)
    up_h /= max(1e-6, float(np.linalg.norm(up_h)))
    e_pal = fwd_w - ax_b * float(np.dot(fwd_w, ax_b))
    e_pal /= max(1e-6, float(np.linalg.norm(e_pal)))
    e_uln = -up_h + ax_b * float(np.dot(up_h, ax_b))
    e_uln /= max(1e-6, float(np.linalg.norm(e_uln)))
    e_abd = e_pal * 0.65 + e_uln * 0.76
    e_abd = e_abd - ax_b * float(np.dot(e_abd, ax_b))
    e_abd /= max(1e-6, float(np.linalg.norm(e_abd)))
    e_flex = np.cross(ax_b, e_abd)
    e_flex /= max(1e-6, float(np.linalg.norm(e_flex)))
    return ax_b, e_flex, e_abd


def clamp_thumb_cmc_saddle_quat(
    q_loc: np.ndarray,
    rest: SkeletonRestPose,
    is_left: bool = True,
    *,
    coupled_pronation_gain: float = 0.60,
) -> np.ndarray:
    """Clamps `thumb_cmc_L/R` to a biomechanical 2-DOF trapeziometacarpal saddle joint with coupled pronation.

    - Palmar abduction / retroposition: `[-22, +60]` deg
    - Radial abduction / palmar opposition: `[-24, +48]` deg
    - Coupled screw-home axial pronation: automatically injects `coupled_pronation_gain * max(0, opp_deg)`
      (up to `~29 deg` pronation at full opposition) so the thumb pad rotates to face the fingertips.
    """
    q = normalize_quat(np.asarray(q_loc, dtype=np.float32))
    if _is_identity_quat(q, tol=1e-6):
        return np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32)
    sfx = "L" if is_left else "R"
    e_ax, e_flex, e_abd = _thumb_joint_basis(rest, f"thumb_cmc_{sfx}", is_left)
    q_sw, q_tw = swing_twist_decompose(q, e_ax.astype(np.float32))
    v_sw = q_sw[1:].astype(np.float64)
    n_sw = float(np.linalg.norm(v_sw))
    if n_sw < 1e-6:
        return np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32)
    ang_sw = 2.0 * math.atan2(n_sw, max(1e-8, float(q_sw[0])))
    rv = (v_sw / n_sw) * ang_sw
    r_pal = float(np.dot(rv, e_flex))
    r_opp = float(np.dot(rv, e_abd))
    lim_pal = math.radians(60.0 if r_pal >= 0.0 else 22.0)
    lim_opp = math.radians(48.0 if r_opp >= 0.0 else 24.0)
    ell = math.hypot(r_pal / lim_pal, r_opp / lim_opp)
    if ell > 1.0:
        r_pal /= ell
        r_opp /= ell
    rv_c = e_flex * r_pal + e_abd * r_opp
    ang_c = float(np.linalg.norm(rv_c))
    if ang_c < 1e-6:
        q_sw_c = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32)
    else:
        q_sw_c = axis_angle_to_quat(rv_c / ang_c, math.degrees(ang_c))
    tw_sign = 1.0 if float(np.dot(q_tw[1:], e_ax)) >= 0.0 else -1.0
    tw_res = tw_sign * 2.0 * math.atan2(float(np.linalg.norm(q_tw[1:])), max(1e-8, float(q_tw[0])))
    tw_res = max(math.radians(-10.0), min(math.radians(10.0), tw_res))
    pron_sign = -1.0 if is_left else 1.0
    coupled_rad = pron_sign * float(coupled_pronation_gain) * max(0.0, r_opp)
    total_tw_deg = math.degrees(max(math.radians(-35.0), min(math.radians(35.0), coupled_rad + 0.35 * tw_res)))
    q_tw_c = axis_angle_to_quat(e_ax, total_tw_deg)
    return normalize_quat(quat_mul(q_sw_c, q_tw_c))


def clamp_thumb_mcp_quat(
    q_loc: np.ndarray,
    rest: SkeletonRestPose,
    is_left: bool = True,
) -> np.ndarray:
    """Clamps `thumb_L/R` (MCP) to a condyloid joint (`flex [-10, +55] deg`, `rad/uln ±12 deg`, `0 deg` twist)."""
    q = normalize_quat(np.asarray(q_loc, dtype=np.float32))
    if _is_identity_quat(q, tol=1e-6):
        return np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32)
    sfx = "L" if is_left else "R"
    e_ax, e_flex, e_abd = _thumb_joint_basis(rest, f"thumb_{sfx}", is_left)
    q_sw, _ = swing_twist_decompose(q, e_ax.astype(np.float32))
    v_sw = q_sw[1:].astype(np.float64)
    n_sw = float(np.linalg.norm(v_sw))
    if n_sw < 1e-6:
        return np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32)
    ang_sw = 2.0 * math.atan2(n_sw, max(1e-8, float(q_sw[0])))
    rv = (v_sw / n_sw) * ang_sw
    r_fl = float(np.dot(rv, e_flex))
    r_ab = float(np.dot(rv, e_abd))
    lim_fl = math.radians(55.0 if r_fl >= 0.0 else 10.0)
    lim_ab = math.radians(12.0)
    ell = math.hypot(r_fl / lim_fl, r_ab / lim_ab)
    if ell > 1.0:
        r_fl /= ell
        r_ab /= ell
    rv_c = e_flex * r_fl + e_abd * r_ab
    ang_c = float(np.linalg.norm(rv_c))
    if ang_c < 1e-6:
        return np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32)
    return axis_angle_to_quat(rv_c / ang_c, math.degrees(ang_c))


def clamp_thumb_ip_hinge_quat(
    q_loc: np.ndarray,
    rest: SkeletonRestPose,
    is_left: bool = True,
    *,
    max_flex_deg: float = 80.0,
) -> np.ndarray:
    """Enforces a strict 1-DOF anatomical thumb IP hinge (`flex [-15, +max_flex_deg] deg`, `0.000 deg` side-bend/twist)."""
    q = normalize_quat(np.asarray(q_loc, dtype=np.float32))
    if _is_identity_quat(q, tol=1e-6):
        return np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32)
    sfx = "L" if is_left else "R"
    _, e_flex, _ = _thumb_joint_basis(rest, f"thumb_tip_{sfx}", is_left)
    _, q_fl = swing_twist_decompose(q, e_flex.astype(np.float32))
    fl_sign = 1.0 if float(np.dot(q_fl[1:], e_flex)) >= 0.0 else -1.0
    ang_fl = fl_sign * 2.0 * math.atan2(float(np.linalg.norm(q_fl[1:])), max(1e-8, float(q_fl[0])))
    ang_deg = max(-15.0, min(float(max_flex_deg), math.degrees(ang_fl)))
    return axis_angle_to_quat(e_flex, ang_deg)


def _rigid_delta_to_dq(rest_p: np.ndarray, posed_p: np.ndarray, q_delta: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Converts rigid transform `x' = R(q_delta)(x - rest_p) + posed_p` into unit dual quaternion `(qr, qd)`."""
    qr = normalize_quat(q_delta)
    t = posed_p - quat_rotate_vec(qr, rest_p)
    tq = np.array([0.0, float(t[0]), float(t[1]), float(t[2])], dtype=np.float32)
    qd = (0.5 * quat_mul(tq, qr)).astype(np.float32)
    return qr, qd


def _is_identity_quat(q: np.ndarray, tol: float = 1e-4) -> bool:
    return (1.0 - abs(float(q[0]))) < tol and float(np.dot(q[1:4], q[1:4])) < tol


def _default_local_quats() -> np.ndarray:
    q = np.zeros((NUM_BONES, 4), dtype=np.float32)
    q[:, 0] = 1.0
    return q


@dataclass
class SkeletonPose3D:
    """
    Canonical 60-bone 3D character pose representation (local-space quaternions + root/pelvis
    translation + facial blendshape weights).

    Coordinate convention (matching `three_d/manifold.py`):
      - `+X`: character's left / screen-right when facing camera (`+Z`)
      - `+Y`: up
      - `+Z`: forward (facing viewer)
    """

    root_pos: np.ndarray = field(default_factory=lambda: np.zeros(3, dtype=np.float32))
    pelvis_offset: np.ndarray = field(default_factory=lambda: np.zeros(3, dtype=np.float32))
    local_quats: np.ndarray = field(default_factory=_default_local_quats)
    blendshapes: Dict[str, float] = field(default_factory=dict)
    gaze_offset: Tuple[float, float] = (0.0, 0.0)
    eye_yaw_L: float = 0.0
    eye_pitch_L: float = 0.0
    eye_yaw_R: float = 0.0
    eye_pitch_R: float = 0.0
    expression: Optional[Any] = None
    breath: float = 0.0

    def __post_init__(self) -> None:
        self.root_pos = np.asarray(self.root_pos, dtype=np.float32).reshape(3).copy()
        self.pelvis_offset = np.asarray(self.pelvis_offset, dtype=np.float32).reshape(3).copy()
        lq = np.asarray(self.local_quats, dtype=np.float32)
        if lq.shape != (NUM_BONES, 4):
            fixed = _default_local_quats()
            n_copy = min(NUM_BONES, lq.shape[0]) if lq.ndim == 2 and lq.shape[1] == 4 else 0
            if n_copy > 0:
                fixed[:n_copy] = lq[:n_copy]
            lq = fixed
        else:
            lq = lq.copy()
        self.local_quats = lq
        self.blendshapes = {str(k): float(v) for k, v in self.blendshapes.items()}
        self.breath = float(max(-1.0, min(1.0, float(self.breath))))

    @classmethod
    def identity(cls) -> "SkeletonPose3D":
        """Returns a clean rest-pose `SkeletonPose3D`."""
        return cls()

    def copy(self) -> "SkeletonPose3D":
        """Deep-copies this pose."""
        return SkeletonPose3D(
            root_pos=self.root_pos.copy(),
            pelvis_offset=self.pelvis_offset.copy(),
            local_quats=self.local_quats.copy(),
            blendshapes=dict(self.blendshapes),
            gaze_offset=(float(self.gaze_offset[0]), float(self.gaze_offset[1])),
            eye_yaw_L=float(self.eye_yaw_L),
            eye_pitch_L=float(self.eye_pitch_L),
            eye_yaw_R=float(self.eye_yaw_R),
            eye_pitch_R=float(self.eye_pitch_R),
            expression=self.expression,
            breath=float(self.breath),
        )

    def reset(self) -> "SkeletonPose3D":
        """Resets all bone rotations, root/pelvis translations, gaze, and blendshapes to rest."""
        self.root_pos.fill(0.0)
        self.pelvis_offset.fill(0.0)
        self.local_quats.fill(0.0)
        self.local_quats[:, 0] = 1.0
        self.blendshapes.clear()
        self.gaze_offset = (0.0, 0.0)
        self.eye_yaw_L = 0.0
        self.eye_pitch_L = 0.0
        self.eye_yaw_R = 0.0
        self.eye_pitch_R = 0.0
        self.expression = None
        self.breath = 0.0
        return self

    def _resolve_bone_index(self, bone: Any) -> int:
        if isinstance(bone, (int, np.integer)):
            idx = int(bone)
            if 0 <= idx < NUM_BONES:
                return idx
            raise KeyError(f"Bone index out of range [0..{NUM_BONES - 1}]: {idx}")
        key = str(bone)
        if key not in BONE_INDEX:
            raise KeyError(f"Unknown 3D bone name: {key!r}")
        return BONE_INDEX[key]

    def set_bone_quat(self, bone: Any, q: Sequence[float]) -> "SkeletonPose3D":
        """Sets local rotation quaternion `(w, x, y, z)` for `bone`."""
        idx = self._resolve_bone_index(bone)
        self.local_quats[idx] = normalize_quat(np.asarray(q, dtype=np.float32))
        return self

    def get_bone_quat(self, bone: Any) -> np.ndarray:
        """Returns a copy of local rotation quaternion `(w, x, y, z)` for `bone`."""
        return self.local_quats[self._resolve_bone_index(bone)].copy()

    def set_bone_axis_angle(self, bone: Any, axis: Sequence[float], angle_deg: float) -> "SkeletonPose3D":
        """Sets local rotation of `bone` via axis-angle (degrees)."""
        return self.set_bone_quat(bone, axis_angle_to_quat(axis, angle_deg))

    def set_bone_euler(
        self, bone: Any, rx_deg: float = 0.0, ry_deg: float = 0.0, rz_deg: float = 0.0,
    ) -> "SkeletonPose3D":
        """Sets local rotation of `bone` via XYZ Euler degrees."""
        return self.set_bone_quat(bone, euler_xyz_to_quat(rx_deg, ry_deg, rz_deg))

    def clamp_leg_rom(self, max_knee_flex_deg: float = 145.0) -> "SkeletonPose3D":
        """Clamps both hips, knees (strict 1-DOF hinge, 0-deg twist), and ankles to anatomical human ROM."""
        for is_l, sfx in ((True, "L"), (False, "R")):
            tb = BONE_INDEX[f"thigh_{sfx}"]
            sb = BONE_INDEX[f"shin_{sfx}"]
            fb = BONE_INDEX[f"foot_{sfx}"]
            self.local_quats[tb] = clamp_hip_rom_quat(self.local_quats[tb], is_left=is_l)
            self.local_quats[sb] = clamp_knee_hinge_quat(self.local_quats[sb], max_flex_deg=max_knee_flex_deg)
            self.local_quats[fb] = clamp_ankle_rom_quat(self.local_quats[fb])
        return self

    def clamp_thumb_rom(
        self,
        rest: SkeletonRestPose,
        *,
        coupled_pronation_gain: float = 0.60,
        max_ip_flex_deg: float = 80.0,
    ) -> "SkeletonPose3D":
        """Clamps bilateral thumb CMC (2-DOF saddle + coupled pronation), MCP (condyloid), and IP (1-DOF hinge)."""
        for is_l, sfx in ((True, "L"), (False, "R")):
            cb = BONE_INDEX[f"thumb_cmc_{sfx}"]
            mb = BONE_INDEX[f"thumb_{sfx}"]
            ib = BONE_INDEX[f"thumb_tip_{sfx}"]
            self.local_quats[cb] = clamp_thumb_cmc_saddle_quat(
                self.local_quats[cb], rest, is_left=is_l, coupled_pronation_gain=coupled_pronation_gain,
            )
            self.local_quats[mb] = clamp_thumb_mcp_quat(self.local_quats[mb], rest, is_left=is_l)
            self.local_quats[ib] = clamp_thumb_ip_hinge_quat(
                self.local_quats[ib], rest, is_left=is_l, max_flex_deg=max_ip_flex_deg,
            )
        return self

    def slerp(self, other: "SkeletonPose3D", alpha: float) -> "SkeletonPose3D":
        """Smoothly blends this pose toward `other` by `alpha in [0, 1]` using per-bone quaternion SLERP."""
        t = max(0.0, min(1.0, float(alpha)))
        lq = np.empty((NUM_BONES, 4), dtype=np.float32)
        for bi in range(NUM_BONES):
            lq[bi] = slerp_quat(self.local_quats[bi], other.local_quats[bi], t)
        bs_keys = set(self.blendshapes.keys()) | set(other.blendshapes.keys())
        bs = {
            k: (1.0 - t) * self.blendshapes.get(k, 0.0) + t * other.blendshapes.get(k, 0.0)
            for k in bs_keys
        }
        gx = (1.0 - t) * float(self.gaze_offset[0]) + t * float(other.gaze_offset[0])
        gy = (1.0 - t) * float(self.gaze_offset[1]) + t * float(other.gaze_offset[1])
        return SkeletonPose3D(
            root_pos=(1.0 - t) * self.root_pos + t * other.root_pos,
            pelvis_offset=(1.0 - t) * self.pelvis_offset + t * other.pelvis_offset,
            local_quats=lq,
            blendshapes=bs,
            gaze_offset=(gx, gy),
            eye_yaw_L=(1.0 - t) * float(self.eye_yaw_L) + t * float(other.eye_yaw_L),
            eye_pitch_L=(1.0 - t) * float(self.eye_pitch_L) + t * float(other.eye_pitch_L),
            eye_yaw_R=(1.0 - t) * float(self.eye_yaw_R) + t * float(other.eye_yaw_R),
            eye_pitch_R=(1.0 - t) * float(self.eye_pitch_R) + t * float(other.eye_pitch_R),
            expression=other.expression if t >= 0.5 else self.expression,
            breath=(1.0 - t) * float(self.breath) + t * float(other.breath),
        )

    def to_dict(self) -> Dict[str, Any]:
        """Serializes pose to a compact JSON-friendly dictionary (omitting identity bones)."""
        bones_dict: Dict[str, Tuple[float, float, float, float]] = {}
        for bi, name in enumerate(BONE_NAMES):
            q = self.local_quats[bi]
            if not _is_identity_quat(q):
                bones_dict[name] = (float(q[0]), float(q[1]), float(q[2]), float(q[3]))
        return {
            "root_pos": [float(self.root_pos[0]), float(self.root_pos[1]), float(self.root_pos[2])],
            "pelvis_offset": [float(self.pelvis_offset[0]), float(self.pelvis_offset[1]), float(self.pelvis_offset[2])],
            "bones": bones_dict,
            "blendshapes": dict(self.blendshapes),
            "gaze_offset": [float(self.gaze_offset[0]), float(self.gaze_offset[1])],
            "eye_angles": [float(self.eye_yaw_L), float(self.eye_pitch_L), float(self.eye_yaw_R), float(self.eye_pitch_R)],
            "breath": float(self.breath),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "SkeletonPose3D":
        """Deserializes a `SkeletonPose3D` from a dictionary created by `to_dict()`."""
        pose = cls(
            root_pos=np.asarray(data.get("root_pos", (0.0, 0.0, 0.0)), dtype=np.float32),
            pelvis_offset=np.asarray(data.get("pelvis_offset", (0.0, 0.0, 0.0)), dtype=np.float32),
            blendshapes=dict(data.get("blendshapes", {})),
            gaze_offset=tuple(data.get("gaze_offset", (0.0, 0.0)))[:2],
            eye_yaw_L=float((data.get("eye_angles") or (0.0, 0.0, 0.0, 0.0))[0]),
            eye_pitch_L=float((data.get("eye_angles") or (0.0, 0.0, 0.0, 0.0))[1]),
            eye_yaw_R=float((data.get("eye_angles") or (0.0, 0.0, 0.0, 0.0))[2]),
            eye_pitch_R=float((data.get("eye_angles") or (0.0, 0.0, 0.0, 0.0))[3]),
            breath=float(data.get("breath", 0.0)),
        )
        for bname, qv in (data.get("bones") or {}).items():
            if bname in BONE_INDEX:
                pose.set_bone_quat(bname, qv)
        return pose


# Auto-twist distribution pairs (Rigify B-Bone style):
#   - `thigh_twist_L/R` & `upper_arm_twist_L/R` unwind 50% of parent axial roll at the proximal socket
#   - `forearm_twist_L/R` follows 50% of distal `hand_L/R` axial pronation/supination twist
# Phase 101: 3-segment studio limb twist ramps (20% / 50% / 80%) eliminating candy-wrapper collapse!
_PROXIMAL_TWIST_PAIRS: Tuple[Tuple[int, int, float], ...] = (
    (BONE_INDEX["thigh_twist_prox_L"], BONE_INDEX["thigh_L"], 0.20),
    (BONE_INDEX["thigh_twist_L"], BONE_INDEX["thigh_L"], 0.50),
    (BONE_INDEX["thigh_twist_dist_L"], BONE_INDEX["thigh_L"], 0.80),
    (BONE_INDEX["thigh_twist_prox_R"], BONE_INDEX["thigh_R"], 0.20),
    (BONE_INDEX["thigh_twist_R"], BONE_INDEX["thigh_R"], 0.50),
    (BONE_INDEX["thigh_twist_dist_R"], BONE_INDEX["thigh_R"], 0.80),
    (BONE_INDEX["upper_arm_twist_prox_L"], BONE_INDEX["upper_arm_L"], 0.20),
    (BONE_INDEX["upper_arm_twist_L"], BONE_INDEX["upper_arm_L"], 0.50),
    (BONE_INDEX["upper_arm_twist_dist_L"], BONE_INDEX["upper_arm_L"], 0.80),
    (BONE_INDEX["upper_arm_twist_prox_R"], BONE_INDEX["upper_arm_R"], 0.20),
    (BONE_INDEX["upper_arm_twist_R"], BONE_INDEX["upper_arm_R"], 0.50),
    (BONE_INDEX["upper_arm_twist_dist_R"], BONE_INDEX["upper_arm_R"], 0.80),
)
_DISTAL_TWIST_PAIRS: Tuple[Tuple[int, int, int, float], ...] = (
    (BONE_INDEX["forearm_twist_prox_L"], BONE_INDEX["lower_arm_L"], BONE_INDEX["hand_L"], 0.20),
    (BONE_INDEX["forearm_twist_L"], BONE_INDEX["lower_arm_L"], BONE_INDEX["hand_L"], 0.50),
    (BONE_INDEX["forearm_twist_dist_L"], BONE_INDEX["lower_arm_L"], BONE_INDEX["hand_L"], 0.80),
    (BONE_INDEX["forearm_twist_prox_R"], BONE_INDEX["lower_arm_R"], BONE_INDEX["hand_R"], 0.20),
    (BONE_INDEX["forearm_twist_R"], BONE_INDEX["lower_arm_R"], BONE_INDEX["hand_R"], 0.50),
    (BONE_INDEX["forearm_twist_dist_R"], BONE_INDEX["lower_arm_R"], BONE_INDEX["hand_R"], 0.80),
)


def evaluate_spline_and_helper_bones(
    posed_heads: np.ndarray,
    posed_quats: np.ndarray,
    rest: SkeletonRestPose,
    local_quats: Optional[np.ndarray] = None,
) -> None:
    """
    Phase 101: Evaluates smooth cubic-Hermite spline spine/neck stations and automatic
    half-angle volume helper joints (`deltoid`, `pec`, `elbow`, `glute`, `hip_flesh`, `knee`)
    strictly from the primary posed skeleton (`0.000000u` exact identity at Rest!).
    """
    def _is_auto(bi: int) -> bool:
        return True if local_quats is None else _is_identity_quat(local_quats[bi])

    def _hermite_spline_bone(b_out: int, b_a: int, b_b: int, t: float) -> None:
        if not _is_auto(b_out):
            return
        pa = posed_heads[b_a].astype(np.float64)
        pb = posed_heads[b_b].astype(np.float64)
        qa = posed_quats[b_a]
        qb = posed_quats[b_b]
        # Rest chord vector gives exact 0.000000u identity at Rest pose!
        rest_ab = (rest.bone_heads[b_b] - rest.bone_heads[b_a]).astype(np.float32)
        m0 = quat_rotate_vec(qa, rest_ab).astype(np.float64)
        m1 = quat_rotate_vec(qb, rest_ab).astype(np.float64)
        t2 = t * t
        t3 = t2 * t
        h00 = 2.0 * t3 - 3.0 * t2 + 1.0
        h10 = t3 - 2.0 * t2 + t
        h01 = -2.0 * t3 + 3.0 * t2
        h11 = t3 - t2
        p_h = h00 * pa + h10 * m0 + h01 * pb + h11 * m1
        # Add exact rest offset deviation if rest bone isn't linearly collinear
        rest_lin = rest.bone_heads[b_a] * (1.0 - t) + rest.bone_heads[b_b] * t
        rest_dev = (rest.bone_heads[b_out] - rest_lin).astype(np.float32)
        q_mid = slerp_quat(qa, qb, t)
        if float(np.dot(rest_dev, rest_dev)) > 1e-10:
            p_h = p_h + quat_rotate_vec(q_mid, rest_dev).astype(np.float64)
        posed_heads[b_out] = p_h.astype(np.float32)
        posed_quats[b_out] = q_mid

    # 1. 5-Station Cubic Hermite Spine + 4-Station Cervical Neck Spline
    _hermite_spline_bone(BONE_INDEX["spine_lumbar_low"], BONE_INDEX["pelvis"], BONE_INDEX["spine_lower"], 0.50)
    _hermite_spline_bone(BONE_INDEX["spine_thoracic_mid"], BONE_INDEX["spine_lower"], BONE_INDEX["spine_chest"], 0.50)
    # Phase 107A: Evaluate `neck_lower` directly below `neck` at C7 (zero 18u sternum lever arm!)
    b_nl_i = BONE_INDEX["neck_lower"]
    if _is_auto(b_nl_i):
        b_sc_i = BONE_INDEX["spine_chest"]
        b_nk_i = BONE_INDEX["neck"]
        q_nl = slerp_quat(posed_quats[b_sc_i], posed_quats[b_nk_i], 0.44)
        p_nl = posed_heads[b_nk_i] + quat_rotate_vec(q_nl, rest.bone_heads[b_nl_i] - rest.bone_heads[b_nk_i])
        posed_heads[b_nl_i] = p_nl.astype(np.float32)
        posed_quats[b_nl_i] = q_nl
    _hermite_spline_bone(BONE_INDEX["neck_upper"], BONE_INDEX["neck"], BONE_INDEX["head"], 0.52)

    ar = float(rest.arm_r)
    lr = float(rest.leg_r)
    ident_q = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32)

    # 2. Upper-body Half-Angle Volume Helpers (Deltoid, Pectoral, Olecranon Elbow)
    b_sc = BONE_INDEX["spine_chest"]
    q_sc = posed_quats[b_sc]
    p_sc = posed_heads[b_sc]
    for is_l, sfx in ((True, "L"), (False, "R")):
        sx = -1.0 if is_l else 1.0
        b_cl = BONE_INDEX[f"clavicle_{sfx}"]
        b_ua = BONE_INDEX[f"upper_arm_{sfx}"]
        b_la = BONE_INDEX[f"lower_arm_{sfx}"]
        q_cl, p_cl = posed_quats[b_cl], posed_heads[b_cl]
        q_ua, p_ua = posed_quats[b_ua], posed_heads[b_ua]
        q_la, p_la = posed_quats[b_la], posed_heads[b_la]

        # Pure swing of upper_arm relative to clavicle/chest (prevents helper joints from twisting into candy-wrapper!)
        q_ua_rel_cl = normalize_quat(quat_mul(quat_conj(q_cl), q_ua))
        q_ua_sw_cl, _ = swing_twist_decompose(q_ua_rel_cl, rest.bone_dirs[b_ua])
        q_ua_nosw_cl = normalize_quat(quat_mul(q_cl, q_ua_sw_cl))

        # (a) Deltoid cap helper: 50% swing SLERP + gentle overhead dome lift
        b_dh = BONE_INDEX[f"deltoid_helper_{sfx}"]
        if _is_auto(b_dh):
            q_dh = slerp_quat(q_cl, q_ua_nosw_cl, 0.50)
            p_dh = p_ua + quat_rotate_vec(q_dh, rest.bone_heads[b_dh] - rest.bone_heads[b_ua])
            # Gentle superior-medial acromion dome lift when arm elevates above A-pose
            d0_u = rest.bone_dirs[b_ua].astype(np.float64)
            d1_u = quat_rotate_vec(q_ua_sw_cl, rest.bone_dirs[b_ua]).astype(np.float64)
            el_d = max(0.0, float(d1_u[1] - d0_u[1]))
            if el_d > 0.12:
                u_el = min(1.0, (el_d - 0.12) / 1.05)
                w_el = u_el * u_el * (3.0 - 2.0 * u_el)
                lift_loc = np.array([sx * 0.08 * ar * w_el, 0.28 * ar * w_el, 0.0], dtype=np.float32)
                p_dh = p_dh + quat_rotate_vec(q_cl, lift_loc)
            posed_heads[b_dh] = p_dh.astype(np.float32)
            posed_quats[b_dh] = q_dh

        # (b) Pectoral sweep helper (Phase 113): 34% swing SLERP + subtle anterior fold compression on cross-chest reach
        b_ph = BONE_INDEX[f"pec_helper_{sfx}"]
        if _is_auto(b_ph):
            q_ua_rel_sc = normalize_quat(quat_mul(quat_conj(q_sc), q_ua))
            q_ua_sw_sc, _ = swing_twist_decompose(q_ua_rel_sc, rest.bone_dirs[b_ua])
            q_ph = normalize_quat(quat_mul(q_sc, slerp_quat(ident_q, q_ua_sw_sc, 0.34)))
            p_ph = p_sc + quat_rotate_vec(q_ph, rest.bone_heads[b_ph] - rest.bone_heads[b_sc])
            d0_p = rest.bone_dirs[b_ua].astype(np.float64)
            d1_p = quat_rotate_vec(q_ua_sw_sc, rest.bone_dirs[b_ua]).astype(np.float64)
            fwd_p = max(0.0, float(d1_p[2] - d0_p[2]))
            if fwd_p > 0.20:
                u_fp = min(1.0, (fwd_p - 0.20) / 0.85)
                w_fp = u_fp * u_fp * (3.0 - 2.0 * u_fp)
                p_ph = p_ph + quat_rotate_vec(
                    q_sc,
                    np.array([-sx * 0.05 * ar * w_fp, 0.04 * ar * w_fp, 0.14 * ar * w_fp], dtype=np.float32),
                )
            posed_heads[b_ph] = p_ph.astype(np.float32)
            posed_quats[b_ph] = q_ph

        # (c) Elbow olecranon helper: 50% SLERP(upper_arm, lower_arm) + outer bisector prominence
        b_eh = BONE_INDEX[f"elbow_helper_{sfx}"]
        if _is_auto(b_eh):
            q_eh = slerp_quat(q_ua, q_la, 0.50)
            p_eh = p_la + quat_rotate_vec(q_eh, rest.bone_heads[b_eh] - rest.bone_heads[b_la])
            t1_e = quat_rotate_vec(q_ua, rest.bone_dirs[b_ua]).astype(np.float64)
            t2_e = quat_rotate_vec(q_la, rest.bone_dirs[b_la]).astype(np.float64)
            dot_e = float(np.clip(np.dot(t1_e, t2_e), -0.999, 1.0))
            th_e = math.acos(dot_e)
            if th_e > 0.12:
                b_out_e = t1_e - t2_e
                bn_e = float(np.linalg.norm(b_out_e))
                if bn_e > 1e-5:
                    b_out_e /= bn_e
                    s_half = math.sin(0.5 * th_e)
                    p_eh = p_eh + (b_out_e * (0.16 * ar * s_half * s_half)).astype(np.float32)
            posed_heads[b_eh] = p_eh.astype(np.float32)
            posed_quats[b_eh] = q_eh

    # 3. Lower-body Half-Angle Volume Helpers (Glute, Hip-Flesh Bridge, Patella Knee)
    b_pel = BONE_INDEX["pelvis"]
    q_pel, p_pel = posed_quats[b_pel], posed_heads[b_pel]
    for is_l, sfx in ((True, "L"), (False, "R")):
        b_th = BONE_INDEX[f"thigh_{sfx}"]
        b_sh = BONE_INDEX[f"shin_{sfx}"]
        q_th, p_th = posed_quats[b_th], posed_heads[b_th]
        q_sh, p_sh = posed_quats[b_sh], posed_heads[b_sh]

        sx_l = -1.0 if is_l else 1.0
        q_th_rel = normalize_quat(quat_mul(quat_conj(q_pel), q_th))
        q_th_sw, _ = swing_twist_decompose(q_th_rel, rest.bone_dirs[b_th])
        d_th_loc = quat_rotate_vec(q_th_sw, np.array([0.0, -1.0, 0.0], dtype=np.float32))
        hip_flex_fwd = max(0.0, math.atan2(float(d_th_loc[2]), float(-d_th_loc[1])))
        hip_ext_back = max(0.0, math.atan2(float(-d_th_loc[2]), float(-d_th_loc[1])))
        hip_abd_lat = max(0.0, math.atan2(float(sx_l * d_th_loc[0]), float(-d_th_loc[1])))

        # (a) Glute helper (Phase 109): 26% swing SLERP + convex posterior gluteus maximus fullness on flexion
        # Anchors the upper/mid buttock cleanly to the sacrum so single-leg lifts & sits never hollow out the rear cheek!
        b_gh = BONE_INDEX[f"glute_helper_{sfx}"]
        if _is_auto(b_gh):
            q_gh = normalize_quat(quat_mul(q_pel, slerp_quat(ident_q, q_th_sw, 0.26)))
            p_gh = p_th + quat_rotate_vec(q_gh, rest.bone_heads[b_gh] - rest.bone_heads[b_th])
            if hip_flex_fwd > 0.12:
                s_hf = math.sin(0.5 * min(2.2, hip_flex_fwd))
                gl_shift = quat_rotate_vec(q_pel, np.array([0.0, -0.02 * lr * s_hf, -0.26 * lr * s_hf], dtype=np.float32))
                p_gh = p_gh + gl_shift
            elif hip_ext_back > 0.10:
                s_ex = math.sin(min(1.2, hip_ext_back))
                gl_shift = quat_rotate_vec(q_pel, np.array([0.0, 0.12 * lr * s_ex, -0.10 * lr * s_ex], dtype=np.float32))
                p_gh = p_gh + gl_shift
            posed_heads[b_gh] = p_gh.astype(np.float32)
            posed_quats[b_gh] = q_gh

        # (b) Hip-flesh trochanter/iliac/inguinal bridge helper: 50% swing SLERP + multi-axis lumbopelvic volume flow!
        b_hf = BONE_INDEX[f"hip_flesh_helper_{sfx}"]
        if _is_auto(b_hf):
            q_hf = normalize_quat(quat_mul(q_pel, slerp_quat(ident_q, q_th_sw, 0.50)))
            p_hf = p_th + quat_rotate_vec(q_hf, rest.bone_heads[b_hf] - rest.bone_heads[b_th])
            hf_loc = np.zeros(3, dtype=np.float32)
            if hip_abd_lat > 0.12:
                # Phase 130: Balanced coronal fillet shift filling the V-notch cleanly without ballooning the thigh!
                s_ab = math.sin(min(1.35, hip_abd_lat))
                hf_loc[0] += sx_l * 0.14 * lr * s_ab
                hf_loc[1] += 0.14 * lr * s_ab
            if hip_flex_fwd > 0.14:
                s_fl = math.sin(0.5 * min(2.2, hip_flex_fwd))
                hf_loc[1] += 0.08 * lr * s_fl
                hf_loc[2] += 0.12 * lr * s_fl
            if float(np.dot(hf_loc, hf_loc)) > 1e-10:
                p_hf = p_hf + quat_rotate_vec(q_pel, hf_loc)
            posed_heads[b_hf] = p_hf.astype(np.float32)
            posed_quats[b_hf] = q_hf

        # (c) Knee patella helper: 50% SLERP(thigh, shin) + outer anterior bisector tracking
        b_kh = BONE_INDEX[f"knee_helper_{sfx}"]
        if _is_auto(b_kh):
            q_kh = slerp_quat(q_th, q_sh, 0.50)
            p_kh = p_sh + quat_rotate_vec(q_kh, rest.bone_heads[b_kh] - rest.bone_heads[b_sh])
            t1_k = quat_rotate_vec(q_th, rest.bone_dirs[b_th]).astype(np.float64)
            t2_k = quat_rotate_vec(q_sh, rest.bone_dirs[b_sh]).astype(np.float64)
            dot_k = float(np.clip(np.dot(t1_k, t2_k), -0.999, 1.0))
            th_k = math.acos(dot_k)
            if th_k > 0.12:
                b_out_k = t1_k - t2_k
                bn_k = float(np.linalg.norm(b_out_k))
                if bn_k > 1e-5:
                    b_out_k /= bn_k
                    s_hk = math.sin(0.5 * th_k)
                    p_kh = p_kh + (b_out_k * (0.14 * lr * s_hk * s_hk)).astype(np.float32)
            posed_heads[b_kh] = p_kh.astype(np.float32)
            posed_quats[b_kh] = q_kh


def evaluate_skeleton_pose_3d_world(
    pose: SkeletonPose3D,
    rest: SkeletonRestPose,
    *,
    auto_twist: bool = True,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Evaluates full 60-bone 3D Forward Kinematics for `pose` against `rest`.

    Returns:
      - `posed_heads`: `(60, 3)` float32 world-space bone pivot positions
      - `posed_quats`: `(60, 4)` float32 world-space unit bone orientations `(w, x, y, z)`
      - `dq_r`: `(60, 4)` float32 dual-quaternion real parts for DQS
      - `dq_d`: `(60, 4)` float32 dual-quaternion dual parts for DQS
    """
    posed_heads = np.zeros((NUM_BONES, 3), dtype=np.float32)
    posed_quats = np.zeros((NUM_BONES, 4), dtype=np.float32)
    posed_quats[:, 0] = 1.0

    b_pelvis = BONE_INDEX["pelvis"]

    clav_override: Dict[int, np.ndarray] = {}
    uarm_comp: Dict[int, np.ndarray] = {}
    uarm_shrug_scale: Dict[int, float] = {}
    if auto_twist:
        for is_l_c, ck_c, uk_c in ((True, "clavicle_L", "upper_arm_L"), (False, "clavicle_R", "upper_arm_R")):
            cb_c, ub_c = BONE_INDEX[ck_c], BONE_INDEX[uk_c]
            if not _is_identity_quat(pose.local_quats[cb_c]):
                continue
            qu_l = normalize_quat(pose.local_quats[ub_c])
            if _is_identity_quat(qu_l) and abs(float(getattr(pose, "breath", 0.0))) <= 1e-4:
                continue
            d0_c = rest.bone_dirs[ub_c].astype(np.float64)
            d0_c /= max(1e-8, float(np.linalg.norm(d0_c)))
            d1_c = quat_rotate_vec(qu_l, d0_c.astype(np.float32)).astype(np.float64)
            d1_c /= max(1e-8, float(np.linalg.norm(d1_c)))
            dy_arm = float(d1_c[1] - d0_c[1])
            dz_arm = float(d1_c[2] - d0_c[2])
            el_rise = max(0.0, dy_arm)
            dep_drop = max(0.0, -dy_arm)
            pro_fwd = max(0.0, dz_arm)
            ret_back = max(0.0, -dz_arm)
            # Phase 94/113 Full-Range 2:1 Scapulohumeral Rhythm:
            #   - Overhead elevation (+34 deg) & gentle Idle arm-at-sides settling (-4.0 deg)
            #   - Forward protraction (+20 deg) & backward retraction (-14 deg) on arm extension!
            el_deg = max(0.0, min(34.0, (el_rise - 0.14) * 32.0))
            dep_deg = max(0.0, min(4.0, (dep_drop - 0.14) * 14.0))
            pro_deg = max(0.0, min(20.0, (pro_fwd - 0.12) * 24.0))
            ret_deg = max(0.0, min(14.0, (ret_back - 0.10) * 18.0))
            breath_el = 1.35 * max(-1.0, min(1.0, float(getattr(pose, "breath", 0.0))))
            el_tot = max(-4.8, min(34.5, el_deg - dep_deg + breath_el))
            yaw_tot = pro_deg - ret_deg
            if abs(el_tot) > 0.08 or abs(yaw_tot) > 0.2:
                sx_c = -1.0 if is_l_c else 1.0
                q_el = axis_angle_to_quat((0.0, 0.0, 1.0), sx_c * el_tot)
                q_pr = axis_angle_to_quat((0.0, 1.0, 0.0), -sx_c * yaw_tot)
                q_cl_auto = normalize_quat(quat_mul(q_pr, q_el))
                clav_override[cb_c] = q_cl_auto
                uarm_comp[ub_c] = quat_conj(q_cl_auto)
                # Phase 95: Subtle medial clavicle shrug past ~105 deg overhead raise (`el_rise > 0.90`)
                # aligns the raised humerus naturally closer to the head/ear like Pixar/real anatomy!
                if el_rise > 0.90:
                    u_shg = min(1.0, (el_rise - 0.90) / 0.65)
                    uarm_shrug_scale[ub_c] = 1.0 - 0.11 * (u_shg * u_shg * (3.0 - 2.0 * u_shg))

    for bi in BONE_TOPO_ORDER:
        q_loc = clav_override[bi] if bi in clav_override else normalize_quat(pose.local_quats[bi])
        if bi in uarm_comp:
            q_loc = normalize_quat(quat_mul(uarm_comp[bi], q_loc))
        pi = BONE_PARENT_IDS[bi]
        if pi < 0:
            posed_heads[bi] = rest.bone_heads[bi] + pose.root_pos
            posed_quats[bi] = q_loc
        else:
            q_par = posed_quats[pi]
            rest_off = rest.bone_heads[bi] - rest.bone_heads[pi]
            if bi == b_pelvis:
                rest_off = rest_off + pose.pelvis_offset
            elif bi in uarm_shrug_scale:
                rest_off = rest_off * np.float32(uarm_shrug_scale[bi])
            posed_heads[bi] = posed_heads[pi] + quat_rotate_vec(q_par, rest_off)
            posed_quats[bi] = normalize_quat(quat_mul(q_par, q_loc))

    if auto_twist:
        ident_q = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32)
        for tw_b, src_b, frac in _PROXIMAL_TWIST_PAIRS:
            if not _is_identity_quat(pose.local_quats[tw_b]):
                continue
            q_src_loc = normalize_quat(pose.local_quats[src_b])
            if _is_identity_quat(q_src_loc):
                continue
            _, q_tw = swing_twist_decompose(q_src_loc, rest.bone_dirs[src_b])
            q_unwind = slerp_quat(ident_q, quat_conj(q_tw), 1.0 - frac)
            posed_quats[tw_b] = normalize_quat(quat_mul(posed_quats[src_b], q_unwind))

        for tw_b, par_b, child_b, frac in _DISTAL_TWIST_PAIRS:
            if not _is_identity_quat(pose.local_quats[tw_b]):
                continue
            q_ch_loc = normalize_quat(pose.local_quats[child_b])
            if _is_identity_quat(q_ch_loc):
                continue
            _, q_tw = swing_twist_decompose(q_ch_loc, rest.bone_dirs[par_b])
            q_half = slerp_quat(ident_q, q_tw, frac)
            posed_quats[tw_b] = normalize_quat(quat_mul(posed_quats[par_b], q_half))

        evaluate_spline_and_helper_bones(posed_heads, posed_quats, rest, local_quats=pose.local_quats)

    dq_r = np.zeros((NUM_BONES, 4), dtype=np.float32)
    dq_d = np.zeros((NUM_BONES, 4), dtype=np.float32)
    for bi in range(NUM_BONES):
        qr, qd = _rigid_delta_to_dq(rest.bone_heads[bi], posed_heads[bi], posed_quats[bi])
        dq_r[bi] = qr
        dq_d[bi] = qd

    return posed_heads, posed_quats, dq_r, dq_d


def evaluate_skeleton_pose_3d(
    pose: SkeletonPose3D,
    rest: SkeletonRestPose,
    *,
    auto_twist: bool = True,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Evaluates `SkeletonPose3D` and returns the exact 8-tuple expected by `deform_bare_body_3d`
    and `deform_layered_garment_3d`:
    `(dq_r, dq_d, bulge_factors, chest_p0, chest_p1, posed_quats, joint_flex_sin, thenar_opp)`.
    """
    posed_heads, posed_quats, dq_r, dq_d = evaluate_skeleton_pose_3d_world(
        pose, rest, auto_twist=auto_twist,
    )

    bulge_factors = np.zeros(4, dtype=np.float32)
    joint_flex_sin = np.zeros(NUM_BONES, dtype=np.float32)
    thenar_opp = np.zeros(2, dtype=np.float32)

    for bi in range(NUM_BONES):
        w_cl = min(1.0, abs(float(pose.local_quats[bi, 0])))
        ang = 2.0 * math.acos(w_cl)
        joint_flex_sin[bi] = float(math.sin(min(0.5 * math.pi, ang)))

    for idx_b, (u_k, l_k) in enumerate((("upper_arm_L", "lower_arm_L"), ("upper_arm_R", "lower_arm_R"))):
        d_u = quat_rotate_vec(posed_quats[BONE_INDEX[u_k]], rest.bone_dirs[BONE_INDEX[u_k]])
        d_l = quat_rotate_vec(posed_quats[BONE_INDEX[l_k]], rest.bone_dirs[BONE_INDEX[l_k]])
        cos_a = float(np.clip(np.dot(d_u, d_l), -1.0, 1.0))
        bulge_factors[idx_b] = max(0.0, min(1.0, (1.0 - cos_a) * 0.5))

    # Phase 120: Signed directional thenar opposition driver (`+1` = full opposition bulge, `-1` = wide abduction stretch, `0.0` at rest!)
    for side_i, (is_l_t, sfx_t) in enumerate(((True, "L"), (False, "R"))):
        b_cmc = BONE_INDEX[f"thumb_cmc_{sfx_t}"]
        q_cmc_loc = pose.local_quats[b_cmc]
        if _is_identity_quat(q_cmc_loc, tol=1e-5):
            thenar_opp[side_i] = 0.0
            continue
        d_rest = rest.bone_dirs[b_cmc].astype(np.float64)
        d_rest /= max(1e-6, float(np.linalg.norm(d_rest)))
        d_posed = quat_rotate_vec(q_cmc_loc, d_rest.astype(np.float32)).astype(np.float64)
        ax_h = rest.bone_dirs[BONE_INDEX[f"hand_{sfx_t}"]].astype(np.float64)
        ax_h /= max(1e-6, float(np.linalg.norm(ax_h)))
        fwd_w = np.array([0.0, 0.0, 1.0], dtype=np.float64)
        up_h = np.cross(fwd_w, ax_h) * (-1.0 if is_l_t else 1.0)
        up_h /= max(1e-6, float(np.linalg.norm(up_h)))
        opp_dir = fwd_w * 0.62 - up_h * 0.78
        opp_dir /= max(1e-6, float(np.linalg.norm(opp_dir)))
        delta_opp = float(np.dot(d_posed - d_rest, opp_dir))
        thenar_opp[side_i] = float(max(-1.0, min(1.0, delta_opp / 0.52)))

    sc_b = BONE_INDEX["spine_chest"]
    sc_q = posed_quats[sc_b]
    sc_off_origin = posed_heads[sc_b] - quat_rotate_vec(sc_q, rest.bone_heads[sc_b])
    chest_p0 = sc_off_origin + quat_rotate_vec(sc_q, np.array([0.0, -rest.torso_h * 0.10, 0.0], dtype=np.float32))
    chest_p1 = sc_off_origin + quat_rotate_vec(sc_q, np.array([0.0, rest.torso_h * 0.44, 0.0], dtype=np.float32))

    return dq_r, dq_d, bulge_factors, chest_p0, chest_p1, posed_quats, joint_flex_sin, thenar_opp


def extract_pose_3d_from_rig(rig: Any, rest: SkeletonRestPose) -> SkeletonPose3D:
    """
    Converts a legacy `PuppetCharacter` (or existing `SkeletonPose3D` / `Character3D`)
    into a canonical 60-bone `SkeletonPose3D` by inverting parent-child world rotations.
    """
    if isinstance(rig, SkeletonPose3D):
        return rig.copy()
    if hasattr(rig, "pose") and isinstance(rig.pose, SkeletonPose3D):
        return rig.pose.copy()

    from .skinning import evaluate_pose_dq_3d_ex

    dq_r, dq_d, _, _, _, posed_quats, _, _ = evaluate_pose_dq_3d_ex(rig, rest, tilt_wrist_bone=True)

    posed_heads = np.zeros((NUM_BONES, 3), dtype=np.float32)
    for bi in range(NUM_BONES):
        qr = dq_r[bi]
        qd = dq_d[bi]
        t_q = 2.0 * quat_mul(qd, quat_conj(qr))
        posed_heads[bi] = quat_rotate_vec(qr, rest.bone_heads[bi]) + t_q[1:4]

    local_quats = _default_local_quats()
    for bi in range(NUM_BONES):
        pi = BONE_PARENT_IDS[bi]
        if pi < 0:
            local_quats[bi] = normalize_quat(posed_quats[bi])
        else:
            local_quats[bi] = normalize_quat(quat_mul(quat_conj(posed_quats[pi]), posed_quats[bi]))

    b_root = BONE_INDEX["root"]
    b_pelvis = BONE_INDEX["pelvis"]
    root_pos = posed_heads[b_root] - rest.bone_heads[b_root]
    pel_expected = posed_heads[b_root] + quat_rotate_vec(
        posed_quats[b_root], rest.bone_heads[b_pelvis] - rest.bone_heads[b_root],
    )
    pelvis_offset = quat_rotate_vec(quat_conj(posed_quats[b_root]), posed_heads[b_pelvis] - pel_expected)

    gx, gy = getattr(rig, "_gaze_offset", (0.0, 0.0))
    return SkeletonPose3D(
        root_pos=root_pos,
        pelvis_offset=pelvis_offset,
        local_quats=local_quats,
        gaze_offset=(float(gx), float(gy)),
        expression=getattr(rig, "expression", None),
    )


__all__ = [
    "SkeletonPose3D",
    "axis_angle_to_quat",
    "clamp_ankle_rom_quat",
    "clamp_hip_rom_quat",
    "clamp_knee_hinge_quat",
    "clamp_thumb_cmc_saddle_quat",
    "clamp_thumb_ip_hinge_quat",
    "clamp_thumb_mcp_quat",
    "euler_xyz_to_quat",
    "evaluate_skeleton_pose_3d",
    "evaluate_skeleton_pose_3d_world",
    "extract_pose_3d_from_rig",
    "normalize_quat",
    "quat_conj",
    "quat_mul",
    "quat_rotate_vec",
    "slerp_quat",
    "swing_twist_decompose",
]
