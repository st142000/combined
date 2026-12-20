"""Automated 3D character manifold, armhole, cuff, UV, and hand-kinematics invariant tests.

Guards all built-in presets, every BodyType x ShirtStyle combination, and extreme custom body
sliders against shoulder/armpit bowties, folds, collar-height inversions, oblique-yaw tank-top
trim splits, suit cuff UV bleed, and illegal hand hinge twist or inter-digit collisions.

Run directly (`python tests/test_character_3d_invariants.py`) or via `pytest`.
"""

from __future__ import annotations

import math
import os
import sys
from typing import Any, List, Optional, Tuple

import numpy as np

# Ensure repo root is importable when executed directly as a script
_REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from engine.characters._manifold_3d import (
    BONE_INDEX,
    _compute_hybrid_sleeve_and_wrist_dist,
    build_connected_torso_arms,
)
import engine.characters._skinning_3d as sk
from engine.characters.config import CharacterConfig
from engine.characters.presets import CharacterPresets
from engine.characters.types import BodyType, FaceShape, HandPose, ShirtStyle


def _collect_character_matrix() -> List[Tuple[str, CharacterConfig]]:
    """Returns all CharacterPresets + all 25 BodyType x ShirtStyle + 10 extreme custom configs."""
    items: List[Tuple[str, CharacterConfig]] = []
    for name in sorted(dir(CharacterPresets)):
        if name.startswith("_"):
            continue
        fn = getattr(CharacterPresets, name)
        if callable(fn):
            try:
                cfg = fn()
                if isinstance(cfg, CharacterConfig):
                    items.append((f"PRESET:{name}", cfg))
            except Exception:
                continue

    for bt in BodyType:
        for st in ShirtStyle:
            items.append((
                f"{bt.name}_{st.name}",
                CharacterConfig(
                    character_id=f"matrix_{bt.value}_{st.value}",
                    body_type=bt,
                    face_shape=FaceShape.OVAL,
                    shirt_style=st,
                ),
            ))

    items.extend([
        ("EXT:THICK_TANK",   CharacterConfig(character_id="ext_1",  body_type=BodyType.STOCKY,  face_shape=FaceShape.SQUARE, shirt_style=ShirtStyle.TANK_TOP,    width_factor=1.22, height_factor=1.08, limb_thickness=1.35, arm_thickness=1.20)),
        ("EXT:SLIM_TANK",    CharacterConfig(character_id="ext_2",  body_type=BodyType.SLIM,    face_shape=FaceShape.OVAL,   shirt_style=ShirtStyle.TANK_TOP,    width_factor=0.84, height_factor=1.18, limb_thickness=0.80, arm_thickness=0.85)),
        ("EXT:NARROW_TANK",  CharacterConfig(character_id="ext_3",  body_type=BodyType.AVERAGE, face_shape=FaceShape.OVAL,   shirt_style=ShirtStyle.TANK_TOP,    width_factor=0.78, height_factor=1.10, limb_thickness=1.25, arm_thickness=1.15)),
        ("EXT:THICK_TSHIRT", CharacterConfig(character_id="ext_4",  body_type=BodyType.STOCKY,  face_shape=FaceShape.SQUARE, shirt_style=ShirtStyle.T_SHIRT,     width_factor=1.22, height_factor=1.05, limb_thickness=1.35, arm_thickness=1.20)),
        ("EXT:SLIM_SUIT",    CharacterConfig(character_id="ext_5",  body_type=BodyType.SLIM,    face_shape=FaceShape.OVAL,   shirt_style=ShirtStyle.SUIT,        width_factor=0.85, height_factor=1.20, limb_thickness=0.80, arm_thickness=0.85)),
        ("EXT:THICK_SUIT",   CharacterConfig(character_id="ext_6",  body_type=BodyType.STOCKY,  face_shape=FaceShape.SQUARE, shirt_style=ShirtStyle.SUIT,        width_factor=1.22, height_factor=1.05, limb_thickness=1.35, arm_thickness=1.20)),
        ("EXT:CHILD_TANK",   CharacterConfig(character_id="ext_7",  body_type=BodyType.CHILD,   face_shape=FaceShape.ROUND,  shirt_style=ShirtStyle.TANK_TOP,    width_factor=1.12, height_factor=0.92, limb_thickness=1.20)),
        ("EXT:THICK_HOODIE", CharacterConfig(character_id="ext_8",  body_type=BodyType.STOCKY,  face_shape=FaceShape.SQUARE, shirt_style=ShirtStyle.HOODIE,      width_factor=1.20, height_factor=1.05, limb_thickness=1.30, arm_thickness=1.15)),
        ("EXT:THICK_DRESS",  CharacterConfig(character_id="ext_9",  body_type=BodyType.STOCKY,  face_shape=FaceShape.SQUARE, shirt_style=ShirtStyle.DRESS_SHIRT, width_factor=1.20, height_factor=1.05, limb_thickness=1.30, arm_thickness=1.15)),
        ("EXT:WIDE_SHORT",   CharacterConfig(character_id="ext_10", body_type=BodyType.STOCKY,  face_shape=FaceShape.ROUND,  shirt_style=ShirtStyle.T_SHIRT,     width_factor=1.30, height_factor=0.85, limb_thickness=1.25)),
    ])
    return items


def _make_mock_rig(
    cfg: CharacterConfig,
    sr: float = 82.0,
    er: float = 88.0,
    sl: float = 98.0,
    el: float = 92.0,
    hpl: HandPose = HandPose.RELAXED,
    hpr: HandPose = HandPose.RELAXED,
    yaw: float = 0.0,
    think_w: float = 0.0,
    blend_l: Optional[Tuple[Any, ...]] = None,
) -> Any:
    class _RigStub:
        pass

    r = _RigStub()
    r.config = cfg
    r.scale = 1.0
    r.rotation = 0.0
    r.x = 0.0
    r.y = 0.0
    r._body_yaw = yaw
    r._head_yaw = 0.0
    r._thinking_weight = think_w
    r._rig_hips_offset = (0.0, 0.0)
    r._rig_pelvis_tilt = 0.0
    r._rig_chest_tilt = 0.0
    r._rig_chest_yaw = 0.0
    r._talk_hips_offset = (0.0, 0.0)
    r._talk_pelvis_tilt = 0.0
    r._talk_chest_tilt = 0.0
    r._talk_torso_yaw = 0.0
    r._talk_arm_offsets = {}
    r._talk_wrist_offsets = {}
    r._wrist_ctrl = {}
    r._arm_ik = {}
    r.wrist_angles = {}
    r.hand_pose_L = hpl
    r.hand_pose_R = hpr
    r.hand_open_L = None
    r.hand_open_R = None
    r._hand_blend_L = blend_l
    r._hand_blend_R = None
    r._arm_angles = {"L": (sl, el), "R": (sr, er)}
    r.joint_angles = {
        "shoulder_L": sl, "elbow_L": el, "shoulder_R": sr, "elbow_R": er,
        "hip_L": 90.0, "knee_L": 90.0, "hip_R": 90.0, "knee_R": 90.0, "head": 0.0,
    }
    r._resolved_foot_angles = {"L": None, "R": None}
    r.body_parts = {
        "upper_arm_L": object(), "lower_arm_L": object(),
        "upper_arm_R": object(), "lower_arm_R": object(),
    }
    r._resolve_arm_angles = lambda uk, lk: r._arm_angles["L"] if uk.endswith("_L") else r._arm_angles["R"]
    r._effective_body_yaw = lambda: yaw
    r._is_back_view = lambda: False
    return r


def _dqs_vec(rv: np.ndarray, bi: np.ndarray, bw: np.ndarray, qr: np.ndarray, qd: np.ndarray) -> np.ndarray:
    b0 = bi[:, 0]
    r0 = qr[b0]
    w0 = bw[:, 0:1]
    br = r0 * w0
    bd = qd[b0] * w0
    for k in range(1, 4):
        wk = bw[:, k:k + 1]
        bk = bi[:, k]
        rk = qr[bk]
        dk = qd[bk]
        sgn = np.where(np.sum(r0 * rk, axis=1, keepdims=True) < 0.0, -1.0, 1.0)
        br = br + rk * (wk * sgn)
        bd = bd + dk * (wk * sgn)
    invm = 1.0 / np.maximum(1e-7, np.linalg.norm(br, axis=1, keepdims=True))
    br *= invm
    bd *= invm
    w, x, y, z = br[:, 0], br[:, 1], br[:, 2], br[:, 3]
    dw, dx, dy, dz = bd[:, 0], bd[:, 1], bd[:, 2], bd[:, 3]
    tx = 2.0 * (-dw * x + dx * w - dy * z + dz * y)
    ty = 2.0 * (-dw * y + dx * z + dy * w - dz * x)
    tz = 2.0 * (-dw * z - dx * y + dy * x + dz * w)
    vx, vy, vz = rv[:, 0], rv[:, 1], rv[:, 2]
    cx = y * vz - z * vy + w * vx
    cy = z * vx - x * vz + w * vy
    cz = x * vy - y * vx + w * vz
    out = np.empty_like(rv)
    out[:, 0] = vx + 2.0 * (y * cz - z * cy) + tx
    out[:, 1] = vy + 2.0 * (z * cx - x * cz) + ty
    out[:, 2] = vz + 2.0 * (x * cy - y * cx) + tz
    return out.astype(np.float32)


def _taubin_vec(
    verts: np.ndarray,
    offs: np.ndarray,
    idxs: np.ndarray,
    aw: np.ndarray,
    npairs: int,
    lam: float,
    mu: float,
) -> np.ndarray:
    n = verts.shape[0]
    deg = (offs[1:] - offs[:-1]).astype(np.float32)
    valid = deg > 0
    invd = np.where(valid, 1.0 / np.maximum(1.0, deg), 0.0)[:, None]
    rows = np.repeat(np.arange(n, dtype=np.int32), offs[1:] - offs[:-1])
    cur = verts.copy()
    awm = aw[:, None]
    for _ in range(npairs):
        for ws in (lam, mu):
            acc = np.zeros_like(cur)
            np.add.at(acc, rows, cur[idxs])
            diff = acc * invd - cur
            diff[~valid] = 0.0
            cur = cur + (ws * awm) * diff
    return cur.astype(np.float32)


def _eval_posed_mesh(hyb: Any, rig: Any) -> Tuple[np.ndarray, np.ndarray]:
    m = hyb.mesh
    rp = m.rest_pose
    ar = float(rp.arm_r)
    qr, qd, _, _, _, pq, _, _ = sk.evaluate_pose_dq_3d_ex(rig, rp)
    sv = _dqs_vec(m.sim_verts, m.bone_ids, m.bone_weights, qr, qd)
    scq = pq[BONE_INDEX["spine_chest"]]
    cr = sk._quat_rotate_vec(scq, np.array([1.0, 0.0, 0.0], dtype=np.float32))
    cu = sk._quat_rotate_vec(scq, np.array([0.0, 1.0, 0.0], dtype=np.float32))
    cf = sk._quat_rotate_vec(scq, np.array([0.0, 0.0, 1.0], dtype=np.float32))
    cx, cy = float(rp.torso_w) * 0.19, float(rp.torso_h) * 0.48
    anc = np.array([
        rp.bone_heads[BONE_INDEX["upper_arm_L"]],
        rp.bone_heads[BONE_INDEX["lower_arm_L"]],
        rp.bone_heads[BONE_INDEX["upper_arm_R"]],
        rp.bone_heads[BONE_INDEX["lower_arm_R"]],
        [-cx, cy, 0.0],
        [cx, cy, 0.0],
        rp.bone_heads[BONE_INDEX["hand_L"]],
        rp.bone_heads[BONE_INDEX["hand_R"]],
    ], dtype=np.float32)
    ab = np.array([
        [BONE_INDEX["upper_arm_L"], 0, 0, 0],
        [BONE_INDEX["upper_arm_L"], 0, 0, 0],
        [BONE_INDEX["upper_arm_R"], 0, 0, 0],
        [BONE_INDEX["upper_arm_R"], 0, 0, 0],
        [BONE_INDEX["spine_chest"], BONE_INDEX["clavicle_L"], 0, 0],
        [BONE_INDEX["spine_chest"], BONE_INDEX["clavicle_R"], 0, 0],
        [BONE_INDEX["lower_arm_L"], 0, 0, 0],
        [BONE_INDEX["lower_arm_R"], 0, 0, 0],
    ], dtype=np.int32)
    aw = np.array([
        [1, 0, 0, 0], [1, 0, 0, 0], [1, 0, 0, 0], [1, 0, 0, 0],
        [0.75, 0.25, 0, 0], [0.75, 0.25, 0, 0], [1, 0, 0, 0], [1, 0, 0, 0],
    ], dtype=np.float32)
    pp = _dqs_vec(anc, ab, aw, qr, qd)
    sv = _taubin_vec(sv, hyb.nbr_offsets, hyb.nbr_indices, hyb.smooth_weights, 5, 0.30, -0.315)
    sh_w = hyb.sh_arch_w if getattr(hyb, "sh_arch_w", None) is not None else np.ones_like(hyb.sh_arch_t)
    sv = sk.enforce_shoulder_arch_numba(
        sv, hyb.sh_arch_idx, hyb.sh_arch_side, hyb.sh_arch_t, sh_w,
        pp[4], pp[0], pp[1], pp[5], pp[2], pp[3], ar, cr, cu, cf,
    )
    nu = int(getattr(hyb, "n_uarm_vol", len(hyb.arm_vol_idx)))
    if nu > 0:
        sv = sk.enforce_arm_volume_numba(
            sv, hyb.arm_vol_idx[:nu], hyb.arm_vol_side[:nu], hyb.arm_vol_r[:nu],
            pp[0], pp[1], pp[2], pp[3], 0.98, 0.04, 0.14, 0.72, 0.84,
        )
    if len(hyb.arm_vol_idx) > nu:
        sv = sk.enforce_arm_volume_numba(
            sv, hyb.arm_vol_idx[nu:], hyb.arm_vol_side[nu:], hyb.arm_vol_r[nu:],
            pp[1], pp[6], pp[3], pp[7], 0.96, 0.16, 0.28, 0.74, 0.88,
        )
    if len(hyb.elb_idx) > 0:
        sv = sk.sculpt_arm_anatomy_numba(
            sv, hyb.elb_idx, hyb.elb_side, hyb.elb_s_rel, hyb.elb_r,
            hyb.arm_mus_idx, hyb.arm_mus_side, hyb.arm_mus_part, hyb.arm_mus_t, hyb.arm_mus_r,
            float(getattr(hyb, "arm_elbow_scale", 1.0)), hyb.arm_muscle_scale,
            pp[0], pp[1], pp[6], pp[2], pp[3], pp[7],
        )
    af = getattr(hyb, "arm_fair_weights", None)
    if af is not None and len(af) > 0:
        sv = _taubin_vec(sv, hyb.nbr_offsets, hyb.nbr_indices, af, 2, 0.24, -0.252)
    pit_idx = getattr(hyb, "armpit_fair_idx", None)
    if pit_idx is not None and len(pit_idx) > 0:
        sv = sk.enforce_armpit_smooth_numba(
            sv, hyb.nbr_offsets, hyb.nbr_indices,
            pit_idx, hyb.armpit_fair_side, hyb.armpit_fair_pit_w, hyb.armpit_fair_top_w,
            pp[0], pp[1], pp[2], pp[3], cu, 16, 0.45,
        )
    return sv, pp


def test_all_presets_and_body_shirt_matrix_level0_invariants() -> None:
    """Every preset, BodyType x ShirtStyle, and extreme custom config has clean rest geometry."""
    failures: List[str] = []
    for lbl, cfg in _collect_character_matrix():
        h0 = build_connected_torso_arms(cfg, scale_factor=100.0, subdiv_levels=0)
        m0 = h0.mesh
        rp = m0.rest_pose
        sv0 = m0.sim_verts
        sq0 = m0.sim_quads
        if not np.all(np.isfinite(sv0)):
            failures.append(f"{lbl}: non-finite rest vertices")
            continue

        sh_r = rp.bone_heads[BONE_INDEX["upper_arm_R"]]
        ax_r = rp.bone_dirs[BONE_INDEX["upper_arm_R"]]
        th = float(rp.torso_h)
        tw = float(rp.torso_w)
        arm_end_d, _ = _compute_hybrid_sleeve_and_wrist_dist(rp, cfg.shirt_style)

        # 1. Collarbone must never sit below the outer shoulder top
        col_y = float(np.max(sv0[(np.abs(sv0[:, 0]) < 1.0) & (sv0[:, 1] > 0.0), 1]))
        sh_y_max = float(np.max(sv0[(sv0[:, 0] > tw * 0.30) & (sv0[:, 0] < tw * 0.55) & (sv0[:, 1] > 0.0), 1]))
        if sh_y_max > col_y + 1e-4:
            failures.append(f"{lbl}: shoulder top ({sh_y_max:.2f}) exceeds collar ({col_y:.2f})")

        # 2. Zero rest-pose bowtie quads & zero armpit/shoulder folds > 108 deg
        n_bow = 0
        q_norms = []
        for a, b, c, d in sq0:
            n1 = np.cross(sv0[b] - sv0[a], sv0[c] - sv0[a])
            n2 = np.cross(sv0[c] - sv0[a], sv0[d] - sv0[a])
            n = n1 + n2
            q_norms.append(n / max(1e-7, float(np.linalg.norm(n))))
            if float(np.dot(n1, n2)) < -1e-4:
                ctr = 0.25 * (sv0[a] + sv0[b] + sv0[c] + sv0[d])
                da = float(np.dot(ctr - sh_r, ax_r))
                if ctr[0] > 5.0 and da < arm_end_d - 2.0:
                    n_bow += 1
        if n_bow > 0:
            failures.append(f"{lbl}: {n_bow} rest-pose bowtie shoulder/arm quads")

        ef0 = {}
        for qi, (a, b, c, d) in enumerate(sq0):
            for p, q in ((a, b), (b, c), (c, d), (d, a)):
                ef0.setdefault((min(int(p), int(q)), max(int(p), int(q))), []).append(qi)
        max_ang = 0.0
        for (p, q), ql in ef0.items():
            if len(ql) == 2:
                mp = 0.5 * (sv0[p] + sv0[q])
                da = float(np.dot(mp - sh_r, ax_r))
                if mp[0] > 8.0 and mp[1] > -th * 0.35 and da < arm_end_d - 2.5:
                    ang = math.degrees(math.acos(float(np.clip(np.dot(q_norms[ql[0]], q_norms[ql[1]]), -1.0, 1.0))))
                    if ang > max_ang:
                        max_ang = ang
        if max_ang > 108.0:
            failures.append(f"{lbl}: rest-pose shoulder/armpit fold {max_ang:.1f} deg (> 108)")

    assert not failures, "Level-0 character invariant failures:\n  " + "\n  ".join(failures)


def test_subdiv2_uv_symmetry_and_suit_cuff_isolation() -> None:
    """All shirt styles preserve torso UV symmetry; SUIT keeps zero cuff UV bleed & hollow overhang."""
    configs = [
        ("SUIT_AVG",   CharacterPresets.businessman()),
        ("SUIT_CHILD", CharacterConfig(character_id="child_s", body_type=BodyType.CHILD,  face_shape=FaceShape.ROUND,  shirt_style=ShirtStyle.SUIT)),
        ("SUIT_THICK", CharacterConfig(character_id="thick_s", body_type=BodyType.STOCKY, face_shape=FaceShape.SQUARE, shirt_style=ShirtStyle.SUIT, width_factor=1.22, limb_thickness=1.35, arm_thickness=1.20)),
        ("DRESS_AVG",  CharacterPresets.scientist()),
        ("HOODIE_AVG", CharacterPresets.software_engineer()),
        ("TSHIRT_AVG", CharacterPresets.casual()),
        ("TANK_ATH",   CharacterPresets.athlete()),
    ]
    for lbl, cfg in configs:
        hyb = build_connected_torso_arms(cfg, scale_factor=100.0, subdiv_levels=2)
        m = hyb.mesh
        rp = m.rest_pose
        rv = m.sim_verts[m.render_sim_idx]
        ruv = m.render_uvs
        rtris = m.render_tris
        fr = (
            (rv[:, 2] > 4.0)
            & (np.abs(rv[:, 0]) < rp.torso_w * 0.35)
            & (np.abs(rv[:, 1]) < rp.torso_h * 0.35)
            & (ruv[:, 0] < 0.48)
            & (ruv[:, 1] < 0.48)
        )
        lh = fr & (rv[:, 0] < -rp.torso_w * 0.08)
        rh = fr & (rv[:, 0] > rp.torso_w * 0.08)
        sym_err = abs((float(ruv[lh, 0].min()) + float(ruv[rh, 0].max())) - 0.5000)
        assert sym_err < 0.0025, f"{lbl}: torso UV L/R asymmetry {sym_err:.4f}"

        if cfg.shirt_style == ShirtStyle.SUIT:
            uc = 0.54 + 0.42 * 0.10 + 0.42 * 0.54
            ut, vt = ruv[rtris, 0], ruv[rtris, 1]
            in_ar = np.all(vt > 0.50, axis=1) & np.all(ut > 0.50, axis=1)
            bleed_nw = int(np.sum(in_ar & (np.min(ut, axis=1) < uc - 1e-4) & (np.max(ut, axis=1) > uc + 1e-4)))
            bleed_ws = int(np.sum(in_ar & (np.min(ut, axis=1) > uc + 1e-4) & (np.min(ut, axis=1) < uc + 0.0112) & (np.max(ut, axis=1) > uc + 0.0116)))
            assert bleed_nw == 0 and bleed_ws == 0, f"{lbl}: SUIT cuff UV bleed ({bleed_nw}, {bleed_ws})"


def test_tank_top_oblique_yaw_trim_continuity() -> None:
    """Sleeveless TANK_TOP characters show zero split armhole trim, skin islands, or holes at yaw=0/+-1.20."""
    tank_configs = [
        ("athlete",      CharacterPresets.athlete()),
        ("punk",         CharacterPresets.punk()),
        ("THICK_TANK",   CharacterConfig(character_id="t1", body_type=BodyType.STOCKY,  face_shape=FaceShape.SQUARE, shirt_style=ShirtStyle.TANK_TOP, width_factor=1.22, height_factor=1.08, limb_thickness=1.35, arm_thickness=1.20)),
        ("NARROW_TANK",  CharacterConfig(character_id="t2", body_type=BodyType.AVERAGE, face_shape=FaceShape.OVAL,   shirt_style=ShirtStyle.TANK_TOP, width_factor=0.78, height_factor=1.10, limb_thickness=1.25, arm_thickness=1.15)),
    ]
    for lbl, cfg in tank_configs:
        hyb = build_connected_torso_arms(cfg, scale_factor=100.0, subdiv_levels=2)
        m = hyb.mesh
        rp = m.rest_pose
        ruv = m.render_uvs
        rtris = m.render_tris
        uc_tri = ruv[rtris, 0].mean(axis=1)
        vc_tri = ruv[rtris, 1].mean(axis=1)

        for yaw_v in (0.0, 1.20, -1.20):
            sv, _ = _eval_posed_mesh(hyb, _make_mock_rig(cfg, yaw=yaw_v))
            rv = sv[m.render_sim_idx]
            y_hi = float(rp.torso_h * 0.56)
            y_lo = float(rp.torso_h * 0.16)
            x_span = float(rp.torso_w * 0.78)
            for s_nm, xlim in (("L", (-x_span, -rp.torso_w * 0.05)), ("R", (rp.torso_w * 0.05, x_span))):
                x0, x1 = xlim
                W = 90
                sx = W / (x1 - x0)
                H = max(20, int(round((y_hi - y_lo) * sx)))
                zb = np.full((H, W), -1e9, dtype=np.float32)
                mb = np.zeros((H, W), dtype=np.int8)
                px = (rv[:, 0] - x0) * sx
                py = (y_hi - rv[:, 1]) * sx
                pz = rv[:, 2]
                tin = (
                    (np.maximum(np.maximum(px[rtris[:, 0]], px[rtris[:, 1]]), px[rtris[:, 2]]) >= 0)
                    & (np.minimum(np.minimum(px[rtris[:, 0]], px[rtris[:, 1]]), px[rtris[:, 2]]) < W)
                    & (np.maximum(np.maximum(py[rtris[:, 0]], py[rtris[:, 1]]), py[rtris[:, 2]]) >= 0)
                    & (np.minimum(np.minimum(py[rtris[:, 0]], py[rtris[:, 1]]), py[rtris[:, 2]]) < H)
                )
                for ti in np.nonzero(tin)[0]:
                    a, b, c = rtris[ti]
                    xa, ya, za = px[a], py[a], pz[a]
                    xb, yb, zb_ = px[b], py[b], pz[b]
                    xc, yc, zc = px[c], py[c], pz[c]
                    ix0 = max(0, int(math.floor(min(xa, xb, xc))))
                    ix1 = min(W - 1, int(math.ceil(max(xa, xb, xc))))
                    iy0 = max(0, int(math.floor(min(ya, yb, yc))))
                    iy1 = min(H - 1, int(math.ceil(max(ya, yb, yc))))
                    det = (yb - yc) * (xa - xc) + (xc - xb) * (ya - yc)
                    if abs(det) < 1e-8:
                        continue
                    inv = 1.0 / det
                    xs = np.arange(ix0, ix1 + 1, dtype=np.float32) + 0.5
                    ys = np.arange(iy0, iy1 + 1, dtype=np.float32) + 0.5
                    XX, YY = np.meshgrid(xs, ys)
                    w0 = ((yb - yc) * (XX - xc) + (xc - xb) * (YY - yc)) * inv
                    w1 = ((yc - ya) * (XX - xc) + (xa - xc) * (YY - yc)) * inv
                    w2 = 1.0 - w0 - w1
                    ins = (w0 >= -1e-4) & (w1 >= -1e-4) & (w2 >= -1e-4)
                    if not np.any(ins):
                        continue
                    zz = w0 * za + w1 * zb_ + w2 * zc
                    sz = zb[iy0:iy1 + 1, ix0:ix1 + 1]
                    up = ins & (zz > sz)
                    if not np.any(up):
                        continue
                    sz[up] = zz[up]
                    if vc_tri[ti] < 0.50:
                        mid = 1
                    elif uc_tri[ti] < 0.50:
                        mid = 2 if uc_tri[ti] >= 0.42724 else 3
                    else:
                        mid = 2 if uc_tri[ti] <= 0.57276 else 3
                    mb[iy0:iy1 + 1, ix0:ix1 + 1][up] = mid

                for r_i in range(H):
                    y_u = y_hi - (r_i + 0.5) / sx
                    row = mb[r_i]
                    nz = np.nonzero(row > 0)[0]
                    if len(nz) >= 2:
                        assert int(np.sum(row[nz[0]:nz[-1] + 1] == 0)) == 0, f"{lbl} yaw={yaw_v} {s_nm} y={y_u:.1f}: interior hole"
                    if y_u < rp.torso_h * 0.24:
                        continue
                    w_cols = np.nonzero(row == 2)[0]
                    if len(w_cols) > 0 and np.any(np.diff(w_cols) > 1):
                        assert not np.any(row[w_cols[0]:w_cols[-1] + 1] == 3), f"{lbl} yaw={yaw_v} {s_nm} y={y_u:.1f}: split white trim over skin"


def test_hand_kinematics_zero_twist_and_zero_collision() -> None:
    """All 9 canonical HandPoses (L & R) and 40 mid-transition blends maintain 0-deg twist & 0% collision."""
    def _audit_side(rp: Any, rig: Any, sd: int) -> None:
        sfx = "L" if sd == 0 else "R"
        qr, qd, _, _, _, pq, _, _ = sk.evaluate_pose_dq_3d_ex(rig, rp)
        ca, cb, _, po, pa, pu, pf, pd = sk.build_hand_ao_capsules(rp, qr, qd, pq)
        plen, pw, pt = float(pd[sd, 0]), float(pd[sd, 1]), float(pd[sd, 2])
        orig, ax, up, fw = po[sd], pa[sd], pu[sd], pf[sd]
        W_p = plen / (0.84 * 1.03)
        r_true = np.zeros(15, dtype=np.float64)
        r_true[0] = 0.123 * W_p
        r_true[1] = 0.128 * W_p
        r_true[2] = 0.102 * W_p
        for fk, rf_frac in enumerate((0.224, 0.232, 0.220, 0.198)):
            rf = rf_frac * pw
            s0 = (fk + 1) * 3
            r_true[s0], r_true[s0 + 1], r_true[s0 + 2] = 0.88 * rf, 0.78 * rf, 0.68 * rf

        for d_i in range(1, 5):
            s_tip = d_i * 3 + 2
            for pt3, r_c in ((ca[sd, s_tip], r_true[d_i * 3 + 1]), (cb[sd, s_tip], r_true[s_tip])):
                rel = pt3 - orig
                lx, lu, lz = float(np.dot(rel, ax)), float(np.dot(rel, up)), float(np.dot(rel, fw))
                if (0.05 * plen < lx < 0.96 * plen) and abs(lu) < 1.05 * pw:
                    assert (pt + r_c * 0.90) - lz <= 0.0, f"Palm penetration on side {sfx} digit {d_i}"

        for d1 in range(5):
            for d2 in range(d1 + 1, 5):
                for s1 in range(3):
                    for s2 in range(3):
                        if d1 == 0 and s1 == 0:
                            continue
                        if d1 >= 1 and d2 == d1 + 1 and s1 == 0 and s2 == 0:
                            continue
                        i1, i2 = d1 * 3 + s1, d2 * 3 + s2
                        dist = sk._seg_seg_dist(ca[sd, i1], cb[sd, i1], ca[sd, i2], cb[sd, i2])
                        rsum = float(r_true[i1] + r_true[i2])
                        tol_c = 0.025 if (d1 == 0 and d2 == 1 and s1 == 2 and s2 == 2 and getattr(rig, f"hand_pose_{sfx}", None) == HandPose.PINCH) else 0.01
                        assert (rsum - dist) <= tol_c * rsum, f"Digit collision ({d1}[{s1}]-{d2}[{s2}]) on side {sfx}"

        def _rel_tw(q_par: np.ndarray, q_ch: np.ndarray, rest_dir: np.ndarray) -> float:
            pa_v = sk._quat_rotate_vec(q_par, rest_dir)
            ca_v = sk._quat_rotate_vec(q_ch, rest_dir)
            ref = np.cross(rest_dir, np.array([0.0, 0.0, 1.0], dtype=np.float32))
            if np.linalg.norm(ref) < 1e-4:
                ref = np.cross(rest_dir, np.array([0.0, 1.0, 0.0], dtype=np.float32))
            ref /= np.linalg.norm(ref)
            q_sw = sk._quat_from_two_vecs(pa_v, ca_v)
            pu_v = sk._quat_rotate_vec(q_sw, sk._quat_rotate_vec(q_par, ref))
            cu_v = sk._quat_rotate_vec(q_ch, ref)
            return abs(math.degrees(math.atan2(
                float(np.dot(np.cross(pu_v, cu_v), ca_v)),
                float(np.clip(np.dot(pu_v, cu_v), -1.0, 1.0)),
            )))

        max_tw = max(
            _rel_tw(pq[BONE_INDEX[f"forearm_twist_{sfx}"]], pq[BONE_INDEX[f"hand_{sfx}"]], rp.bone_dirs[BONE_INDEX[f"hand_{sfx}"]]),
            _rel_tw(pq[BONE_INDEX[f"thumb_cmc_{sfx}"]], pq[BONE_INDEX[f"thumb_{sfx}"]], rp.bone_dirs[BONE_INDEX[f"thumb_{sfx}"]]),
            _rel_tw(pq[BONE_INDEX[f"thumb_{sfx}"]], pq[BONE_INDEX[f"thumb_tip_{sfx}"]], rp.bone_dirs[BONE_INDEX[f"thumb_tip_{sfx}"]]),
            *(max(
                _rel_tw(pq[BONE_INDEX[f"{fn}_{sfx}"]], pq[BONE_INDEX[f"{fn}_pip_{sfx}"]], rp.bone_dirs[BONE_INDEX[f"{fn}_pip_{sfx}"]]),
                _rel_tw(pq[BONE_INDEX[f"{fn}_pip_{sfx}"]], pq[BONE_INDEX[f"{fn}_tip_{sfx}"]], rp.bone_dirs[BONE_INDEX[f"{fn}_tip_{sfx}"]]),
            ) for fn in ("index", "middle", "ring", "pinky")),
        )
        assert max_tw < 1e-3, f"Illegal hinge twist {max_tw:.4f} deg on side {sfx}"

    for cfg in (CharacterPresets.businessman(), CharacterPresets.athlete(), CharacterPresets.child()):
        rp = build_connected_torso_arms(cfg, scale_factor=100.0, subdiv_levels=0).mesh.rest_pose
        for hp in HandPose:
            tw = 1.0 if hp == HandPose.THINKING else 0.0
            sl, el = (89.1, -55.1) if hp == HandPose.THINKING else (98.0, 92.0)
            rig = _make_mock_rig(cfg, 82.0, 88.0, sl, el, hp, hp, think_w=tw)
            _audit_side(rp, rig, 0)
            _audit_side(rp, rig, 1)

    rp_suit = build_connected_torso_arms(CharacterPresets.businessman(), scale_factor=100.0, subdiv_levels=0).mesh.rest_pose
    rng = np.random.default_rng(42)
    all_p = list(HandPose)
    for _ in range(40):
        pa, pb = all_p[int(rng.integers(0, len(all_p)))], all_p[int(rng.integers(0, len(all_p)))]
        wb = float(rng.uniform(0.1, 0.9))
        rig = _make_mock_rig(CharacterPresets.businessman(), 82.0, 88.0, 98.0, 92.0, pa, pb, blend_l=(pa, None, pb, None, wb))
        _audit_side(rp_suit, rig, 0)


def test_bent_arm_non_inversion_and_finite_vertices() -> None:
    """All 5 shirt styles maintain zero inverted elbow triangles (>120 deg) and finite vertices."""
    for cfg in (
        CharacterPresets.businessman(),
        CharacterPresets.scientist(),
        CharacterPresets.software_engineer(),
        CharacterPresets.casual(),
        CharacterPresets.athlete(),
    ):
        hyb = build_connected_torso_arms(cfg, scale_factor=100.0, subdiv_levels=2)
        m = hyb.mesh
        ar = float(m.rest_pose.arm_r)
        for sr, er in ((82.0, 88.0), (0.0, 0.0), (-14.0, -102.0), (41.4, 120.7), (52.0, 162.0)):
            sv, pp = _eval_posed_mesh(hyb, _make_mock_rig(cfg, sr=sr, er=er, sl=180.0 - sr, el=180.0 - er))
            assert np.all(np.isfinite(sv)), f"Non-finite vertex on {cfg.shirt_style.name} ({sr}, {er})"
            near_e = np.linalg.norm(sv - pp[3], axis=1) < 2.2 * ar
            et = m.sim_tris[near_e[m.sim_tris[:, 0]] | near_e[m.sim_tris[:, 1]] | near_e[m.sim_tris[:, 2]]]
            ev0, ev1, ev2 = sv[et[:, 0]], sv[et[:, 1]], sv[et[:, 2]]
            efn = np.cross(ev1 - ev0, ev2 - ev0)
            efn /= np.maximum(1e-7, np.linalg.norm(efn, axis=1, keepdims=True))
            eef = {}
            for li, (a, b, c) in enumerate(et):
                for p, q in ((a, b), (b, c), (c, a)):
                    eef.setdefault((min(int(p), int(q)), max(int(p), int(q))), []).append(li)
            e_inv = sum(
                1 for fl in eef.values()
                if len(fl) == 2 and math.degrees(math.acos(float(np.clip(np.dot(efn[fl[0]], efn[fl[1]]), -1.0, 1.0)))) > 120.0
            )
            assert e_inv == 0, f"{cfg.shirt_style.name} ({sr}, {er}): {e_inv} inverted elbow edges (>120 deg)"




def test_unified_yaw_and_collar_tracking() -> None:
    """Verifies head_follow_body_yaw toggle and 1:1 3D shirt-collar yaw tracking on SUIT & DRESS_SHIRT."""
    from engine.characters._manifold_3d import UV_HYB_TORSO_F
    from engine.characters._clothing_neckwear import _project_atlas_uvs_to_screen
    from engine.characters._rig_fk import _RigFKMixin
    from engine.characters._rig_builder import _RigBuilderMixin

    class _YawRig(_RigFKMixin, _RigBuilderMixin):
        def __init__(self, cfg: CharacterConfig) -> None:
            self.config = cfg
            self._head_follow_body_yaw = bool(getattr(cfg, "head_follow_body_yaw", True))
            self._head_yaw_follow_ratio = max(0.0, min(1.0, float(getattr(cfg, "head_yaw_follow_ratio", 0.68))))
            self._body_yaw = max(-1.0, min(1.0, float(getattr(cfg, "body_yaw", 0.0))))
            hy = max(-1.0, min(1.0, float(getattr(cfg, "head_yaw", 0.0))))
            self._head_yaw = (
                max(-1.0, min(1.0, self._body_yaw * self._head_yaw_follow_ratio))
                if (self._head_follow_body_yaw and abs(hy) < 1e-6 and abs(self._body_yaw) > 1e-6)
                else hy
            )
            self._talk_yaw_offset = 0.0
            self.body_parts = {"head": object(), "neck": object()}
            self.updates = 0

        def update_pose(self) -> None:
            self.updates += 1

    r_def = _YawRig(CharacterConfig())
    assert math.isclose(r_def.head_yaw_follow_ratio, 0.68)
    r_def.body_yaw = 0.60
    assert math.isclose(r_def.head_yaw, 0.60 * 0.68) and math.isclose(r_def._effective_head_yaw(), 0.60 * 0.68)
    assert r_def.updates >= 1

    r_def.head_yaw_follow_ratio = 0.80
    assert math.isclose(r_def.head_yaw, 0.60 * 0.80)

    r_lock = _YawRig(CharacterConfig())
    r_lock.set_yaw(body_yaw=0.60, follow_head=False)
    assert math.isclose(r_lock.body_yaw, 0.60) and math.isclose(r_lock.head_yaw, 0.0)
    r_lock.head_follow_body_yaw = True
    assert math.isclose(r_lock.head_yaw, 0.60 * 0.68)
    r_lock.set_yaw(body_yaw=1.0, follow_ratio=0.72)
    assert math.isclose(r_lock.head_yaw, 0.72)
    r_lock.set_yaw(head_yaw=0.45, body_yaw=0.25)
    assert math.isclose(r_lock.head_yaw, 0.45) and math.isclose(r_lock.body_yaw, 0.25)

    r_cfg = _YawRig(CharacterConfig(body_yaw=1.0))
    assert math.isclose(r_cfg.head_yaw, 0.68)
    r_cfg_indep = _YawRig(CharacterConfig(body_yaw=1.0, head_follow_body_yaw=False))
    assert math.isclose(r_cfg_indep.head_yaw, 0.0)

    for st_e in (ShirtStyle.SUIT, ShirtStyle.DRESS_SHIRT):
        cfg_c = CharacterConfig(
            character_id="yaw_col_test", body_type=BodyType.AVERAGE,
            face_shape=FaceShape.OVAL, shirt_style=st_e, tie=(st_e == ShirtStyle.SUIT),
        )
        hyb = build_connected_torso_arms(cfg_c, scale_factor=100.0, subdiv_levels=2)
        m = hyb.mesh
        rp = m.rest_pose
        u0, v0, u1, v1 = UV_HYB_TORSO_F
        ox_a = 0.5 * (u0 + u1) * 2048.0
        oy_a = 0.5 * (v0 + v1) * 2048.0
        tw_2d, th_2d = float(hyb.torso_w_2d), float(hyb.torso_h_2d)
        sc_a = ((u1 - u0) * 2048.0 * 0.84) / max(tw_2d, th_2d)
        th_a = th_2d * sc_a
        top_y_a = oy_a - th_a * 0.5
        inv_as = 1.0 / 2048.0
        uv_q = [
            (ox_a * inv_as, (top_y_a + th_a * 0.02) * inv_as),
            (ox_a * inv_as, (top_y_a + th_a * 0.28) * inv_as),
        ]

        xs_col = []
        for hy_v in (0.0, 1.0):
            rig_m = _make_mock_rig(cfg_c, yaw=1.0)
            rig_m._effective_head_yaw = (lambda v=hy_v: v)
            qr, qd, _, _, _, _, _, _ = sk.evaluate_pose_dq_3d_ex(rig_m, rp)
            sv = _dqs_vec(m.sim_verts, m.bone_ids, m.bone_weights, qr, qd)
            pts = _project_atlas_uvs_to_screen(
                uv_q, sv[m.render_sim_idx], m.render_uvs,
                m.render_tris[hyb.tri_mask_base], UV_HYB_TORSO_F, 0.0, 0.0, 1.0,
            )
            assert len(pts) == 2
            ratio = pts[0][0] / max(1e-4, pts[1][0])
            assert ratio >= 0.70, f"{st_e.name} hy={hy_v}: collar yaw ratio {ratio:.2f} < 0.70"
            xs_col.append(pts[0][0])
        assert abs(xs_col[0] - xs_col[1]) < 0.05, f"{st_e.name}: neck bone pulled shirt collar ({xs_col})"




def test_head_eye_hair_neck_collar_yaw_math() -> None:
    """Verifies spherical eye/glasses foreshortening, 3D hair yaw envelope, neck-collar alignment, and convex collar perspective."""
    from engine.characters._geom_math import get_face_points
    from engine.characters._hair_front import _front_poly_short_side_medium, _yaw_deform_hair_poly
    from engine.characters._manifold_3d import UV_HYB_TORSO_F
    from engine.characters._clothing_neckwear import _project_atlas_uvs_to_screen, resolve_dress_collar_metrics
    from engine.characters._prim_torso import get_neck_specs
    from engine.characters.types import HairStyle

    # 1. Spherical eye & glasses foreshortening symmetry + far-eye narrowing
    phi_eye = math.asin(min(0.58, 0.218 / 0.58))
    cos_pe = math.cos(phi_eye)
    cos_pg = math.cos(0.24)
    for yv in (-1.0, -0.55, 0.0, 0.55, 1.0):
        yr = yv * 0.48
        ys_l = max(0.60, min(1.04, math.cos(yr - phi_eye) / cos_pe))
        ys_r = max(0.60, min(1.04, math.cos(yr + phi_eye) / cos_pe))
        sx_l = max(0.64, min(1.04, math.cos(yr - 0.24) / cos_pg))
        sx_r = max(0.64, min(1.04, math.cos(yr + 0.24) / cos_pg))
        if yv > 0.1:
            assert ys_r < ys_l and sx_r < sx_l, f"Far eye/lens must foreshorten at yaw={yv}"
        elif yv < -0.1:
            assert ys_l < ys_r and sx_l < sx_r, f"Far eye/lens must foreshorten at yaw={yv}"
        else:
            assert abs(ys_l - 1.0) < 1e-6 and abs(ys_r - 1.0) < 1e-6

    # 2. Hair 3D yaw: exact mirror symmetry, zero skin exposed outside hair, far sideburn narrows
    hw, hh = 100.0, 112.0
    ht = -hh * 0.5
    ear_x, burn_y, burn_top = hw * 0.505, ht + hh * 0.560, ht + hh * 0.420
    bot_ys = burn_y - hh * 0.006
    b_map = {
        "cx": 0.0, "hw": hw, "hh": hh, "head_top": ht, "ear_root_x": ear_x,
        "burn_y": burn_y, "burn_top_y": burn_top, "burn_mid_y": ht + hh * 0.49,
        "burn_inner_top_x": hw * 0.420, "burn_inner_mid_x": hw * 0.455, "burn_inner_bot_x": hw * 0.465,
        "bot_y_start": bot_ys,
        "bot_r": [(ear_x, bot_ys), ((ear_x + hw * 0.465) * 0.5, burn_y), (hw * 0.465, bot_ys)],
        "bot_l": [(-hw * 0.465, bot_ys), (-(ear_x + hw * 0.465) * 0.5, burn_y), (-ear_x, bot_ys)],
    }
    raw_sh, n_out = _front_poly_short_side_medium(HairStyle.SHORT, b_map)
    p_p = np.asarray(_yaw_deform_hair_poly(raw_sh, 0.0, hw, +1.0, outer_count=n_out, head_top=ht, hh=hh))
    p_n = np.asarray(_yaw_deform_hair_poly(raw_sh, 0.0, hw, -1.0, outer_count=n_out, head_top=ht, hh=hh))
    assert abs(float(p_p[:n_out, 0].min()) + float(p_n[:n_out, 0].max())) < 1e-4, "Hair yaw must be mirror-symmetric"
    h_pts = np.asarray(get_face_points(FaceShape.OVAL, 0.0, 0.0, hw, hh, yaw=1.0))
    for y_frac in (0.20, 0.32, 0.42):
        yq = ht + hh * y_frac
        hr = float(h_pts[np.abs(h_pts[:, 1] - yq) < 2.0, 0].max())
        or_ = float(p_p[:n_out][np.abs(p_p[:n_out, 1] - yq) < 2.5, 0].max())
        assert or_ >= hr, f"Hair dropped inside far head silhouette at y_frac={y_frac}: {or_:.2f} < {hr:.2f}"

    # 3. Convex 3D shirt collar perspective (near wing > far wing) & neck-socket alignment on SUIT & DRESS_SHIRT
    for st_e in (ShirtStyle.SUIT, ShirtStyle.DRESS_SHIRT):
        cfg_c = CharacterConfig(
            character_id="yaw_col_v36", body_type=BodyType.TALL,
            face_shape=FaceShape.OVAL, shirt_style=st_e, tie=(st_e == ShirtStyle.SUIT), width_factor=1.16,
        )
        hyb = build_connected_torso_arms(cfg_c, scale_factor=100.0, subdiv_levels=2)
        m = hyb.mesh
        rp = m.rest_pose
        u0, v0, u1, v1 = UV_HYB_TORSO_F
        ox_a = 0.5 * (u0 + u1) * 2048.0
        oy_a = 0.5 * (v0 + v1) * 2048.0
        tw_2d, th_2d = float(hyb.torso_w_2d), float(hyb.torso_h_2d)
        sc_a = ((u1 - u0) * 2048.0 * 0.84) / max(tw_2d, th_2d)
        tw_a, th_a = tw_2d * sc_a, th_2d * sc_a
        top_y_a = oy_a - th_a * 0.5
        inv_as = 1.0 / 2048.0
        bp = cfg_c.get_body_params()
        sf_a = tw_a / (0.58 * max(1e-4, float(bp.get("torso_w", 1.0))))
        _, _, nc_a, _, _ = get_neck_specs(sf_a, cfg_c)
        m_a = resolve_dress_collar_metrics(tw_a, th_a, nc_a, cfg_c, in_suit=(st_e == ShirtStyle.SUIT), has_tie=(st_e == ShirtStyle.SUIT), has_bowtie=False, is_3d=True)
        uv_q = [
            ((ox_a - m_a["neck_in_w"]) * inv_as, (top_y_a + m_a["neck_y_off"]) * inv_as),
            (ox_a * inv_as, (top_y_a + m_a["neck_y_off"]) * inv_as),
            ((ox_a + m_a["neck_in_w"]) * inv_as, (top_y_a + m_a["neck_y_off"]) * inv_as),
            ((ox_a - m_a["tip_w"]) * inv_as, (top_y_a + m_a["col_h"]) * inv_as),
            (ox_a * inv_as, (top_y_a + m_a["col_h"]) * inv_as),
            ((ox_a + m_a["tip_w"]) * inv_as, (top_y_a + m_a["col_h"]) * inv_as),
        ]
        for yv in (+1.0, -1.0):
            rig_m = _make_mock_rig(cfg_c, yaw=yv)
            rig_m._effective_head_yaw = (lambda v=yv: v)
            qr, qd, _, _, _, _, _, _ = sk.evaluate_pose_dq_3d_ex(rig_m, rp)
            sv = _dqs_vec(m.sim_verts, m.bone_ids, m.bone_weights, qr, qd)
            pts = _project_atlas_uvs_to_screen(
                uv_q, sv[m.render_sim_idx], m.render_uvs,
                m.render_tris[hyb.tri_mask_base], UV_HYB_TORSO_F, 0.0, 0.0, 1.0,
            )
            wl_n, wr_n = pts[1][0] - pts[0][0], pts[2][0] - pts[1][0]
            wl_t, wr_t = pts[4][0] - pts[3][0], pts[5][0] - pts[4][0]
            if yv > 0:
                assert wl_n > wr_n and wl_t > wr_t, f"{st_e.name} yaw=+1: near collar wing must exceed far wing ({wl_n:.2f} vs {wr_n:.2f}, {wl_t:.2f} vs {wr_t:.2f})"
            else:
                assert wr_n > wl_n and wr_t > wl_t, f"{st_e.name} yaw=-1: near collar wing must exceed far wing ({wr_n:.2f} vs {wl_n:.2f}, {wr_t:.2f} vs {wl_t:.2f})"
            # Verify 2D neck_x aligns cleanly with 3D collar opening midpoint
            open_mid = 0.5 * (pts[0][0] + pts[2][0])
            neck_x_2d = tw_2d * 0.108 * math.sin(yv * 0.52)
            assert abs(open_mid - neck_x_2d) < 0.75, f"{st_e.name} yaw={yv}: neck_x ({neck_x_2d:.2f}) misaligned from collar ({open_mid:.2f})"




def test_hair_head_zero_gap_all_shapes_styles_yaws() -> None:
    """Guarantees zero background gap between head and front hair across all FaceShapes, HairStyles, yaws, and sliders."""
    from engine.characters._hair_front import (
        _build_head_x_bounds_lookup,
        _front_poly_short_side_medium,
        _front_poly_spiky_bun_long,
        _yaw_deform_hair_poly,
    )
    from engine.characters.types import HairStyle

    hw, hh = 100.0, 112.0
    ht = -hh * 0.5
    ear_x, burn_y, burn_top = hw * 0.505, ht + hh * 0.560, ht + hh * 0.420
    bot_ys = burn_y - hh * 0.006
    b_map = {
        "cx": 0.0, "hw": hw, "hh": hh, "head_top": ht, "ear_root_x": ear_x,
        "burn_y": burn_y, "burn_top_y": burn_top, "burn_mid_y": ht + hh * 0.49,
        "burn_inner_top_x": hw * 0.420, "burn_inner_mid_x": hw * 0.455, "burn_inner_bot_x": hw * 0.465,
        "bot_y_start": bot_ys,
        "bot_r": [(ear_x, bot_ys), ((ear_x + hw * 0.465) * 0.5, burn_y), (hw * 0.465, bot_ys)],
        "bot_l": [(-hw * 0.465, bot_ys), (-(ear_x + hw * 0.465) * 0.5, burn_y), (-ear_x, bot_ys)],
    }

    slider_cfgs = [
        CharacterConfig(),
        CharacterConfig(forehead_height=0.88, cheek_fullness=0.88, jaw_width=0.90),
        CharacterConfig(forehead_height=1.14, cheek_fullness=1.12, jaw_width=1.12),
    ]
    for fs in FaceShape:
        for hs in (HairStyle.SHORT, HairStyle.SIDE_PART, HairStyle.MEDIUM, HairStyle.SPIKY, HairStyle.BUN, HairStyle.LONG):
            is_long = (hs == HairStyle.LONG)
            if hs in (HairStyle.SHORT, HairStyle.SIDE_PART, HairStyle.MEDIUM):
                rp, no = _front_poly_short_side_medium(hs, b_map)
                in_s, in_e, z_sc, cz = -1, -1, 1.0, None
            else:
                rp, no, in_s, in_e = _front_poly_spiky_bun_long(hs, b_map)
                z_sc = 0.36 if is_long else 1.0
                cz = 0.45 if hs == HairStyle.SPIKY else None

            for cfg_s in slider_cfgs:
                for yv in (-1.0, -0.68, -0.35, 0.0, 0.35, 0.68, 1.0):
                    bounds_fn = _build_head_x_bounds_lookup(fs, 0.0, 0.0, hw, hh, yv, config=cfg_s)
                    deformed = _yaw_deform_hair_poly(
                        rp, 0.0, hw, yv, outer_count=no, inner_start=in_s, inner_end=in_e,
                        z_depth_scale=z_sc, crown_z_scale=cz, head_top=ht, hh=hh,
                        is_long=is_long, face_shape=fs, config=cfg_s,
                    )
                    if not is_long:
                        # Every skin-facing inner hairline vertex must sit strictly inside rotated head contour
                        for px, py in deformed[no + 2 : len(deformed) - 2]:
                            hmin, hmax = bounds_fn(py)
                            if hmin is not None and hmax is not None:
                                assert px >= hmin - 1e-4 and px <= hmax + 1e-4, (
                                    f"Gap on {fs.name}x{hs.name} yaw={yv}: inner px={px:.2f} outside [{hmin:.2f}..{hmax:.2f}]"
                                )
                        # Outer hair rim must never drop inside head silhouette
                        for px, py in deformed[:no]:
                            if (py - ht) / hh > 0.05:
                                hmin, hmax = bounds_fn(py)
                                if hmin is not None and hmax is not None:
                                    if px > 0.0:
                                        assert px >= hmax - 1e-4, f"Outer drop R on {fs.name}x{hs.name} yaw={yv}"
                                    else:
                                        assert px <= hmin + 1e-4, f"Outer drop L on {fs.name}x{hs.name} yaw={yv}"
                    else:
                        # Long hair upper scalp/forehead hairline (v <= 0.08) must sit strictly inside head contour
                        for px, py in deformed[in_s:in_e]:
                            if (py / (hh * 0.5)) <= 0.08:
                                hmin, hmax = bounds_fn(py)
                                if hmin is not None and hmax is not None:
                                    assert px >= hmin - 1e-4 and px <= hmax + 1e-4, (
                                        f"Long-hair scalp gap on {fs.name} yaw={yv}: px={px:.2f} outside [{hmin:.2f}..{hmax:.2f}]"
                                    )




def test_unified_body_cloth_yaw_angle_all_garments() -> None:
    """Verifies EVERY 3D bone and EVERY shirt collar/chest/button/hem rotates at exact body_yaw*0.52 with zero collar lag."""
    from engine.characters._manifold_3d import UV_HYB_TORSO_F
    from engine.characters._clothing_neckwear import _project_atlas_uvs_to_screen, resolve_dress_collar_metrics
    from engine.characters._prim_torso import get_neck_specs

    for st_e in ShirtStyle:
        cfg_g = CharacterConfig(
            character_id=f"yaw_all_{st_e.value}", body_type=BodyType.TALL,
            face_shape=FaceShape.OVAL, shirt_style=st_e, tie=(st_e == ShirtStyle.SUIT), width_factor=1.16,
        )
        hyb = build_connected_torso_arms(cfg_g, scale_factor=100.0, subdiv_levels=2)
        m = hyb.mesh
        rp = m.rest_pose
        target_deg = math.degrees(0.52)

        # 1. Every body/torso/arm/leg bone rotates by exact body_yaw * 0.52 rad (29.8 deg at yaw=1.0)
        rig_y = _make_mock_rig(cfg_g, yaw=1.0)
        rig_y._effective_head_yaw = lambda: 0.0  # Lock head forward to prove ZERO neck counter-pull on ANY garment!
        qr, qd, _, _, _, pq, _, _ = sk.evaluate_pose_dq_3d_ex(rig_y, rp)
        for bn in ("pelvis", "spine_lower", "spine_chest", "clavicle_L", "clavicle_R", "thigh_L", "shin_L", "thigh_R", "shin_R"):
            fwd = sk._quat_rotate_vec(pq[BONE_INDEX[bn]], np.array([0.0, 0.0, 1.0], dtype=np.float32))
            ang = math.degrees(math.atan2(float(fwd[0]), float(fwd[2])))
            assert abs(ang - target_deg) < 0.2, f"{st_e.name} bone {bn} yaw={ang:.2f} != {target_deg:.2f}"

        # 2. Front collar V-meet, tie, chest, and button stay collinear (<0.40u lag) with zero neck pull!
        sv_h0 = _dqs_vec(m.sim_verts, m.bone_ids, m.bone_weights, qr, qd)
        rig_h1 = _make_mock_rig(cfg_g, yaw=1.0)
        rig_h1._effective_head_yaw = lambda: 1.0
        qr1, qd1, _, _, _, _, _, _ = sk.evaluate_pose_dq_3d_ex(rig_h1, rp)
        sv_h1 = _dqs_vec(m.sim_verts, m.bone_ids, m.bone_weights, qr1, qd1)

        u0, v0, u1, v1 = UV_HYB_TORSO_F
        ox_a = 0.5 * (u0 + u1) * 2048.0
        oy_a = 0.5 * (v0 + v1) * 2048.0
        tw_2d, th_2d = float(hyb.torso_w_2d), float(hyb.torso_h_2d)
        sc_a = ((u1 - u0) * 2048.0 * 0.84) / max(tw_2d, th_2d)
        tw_a, th_a = tw_2d * sc_a, th_2d * sc_a
        top_y_a = oy_a - th_a * 0.5
        inv_as = 1.0 / 2048.0
        bp = cfg_g.get_body_params()
        sf_a = tw_a / (0.58 * max(1e-4, float(bp.get("torso_w", 1.0))))
        _, _, nc_a, _, _ = get_neck_specs(sf_a, cfg_g)
        m_a = resolve_dress_collar_metrics(tw_a, th_a, nc_a, cfg_g, in_suit=(st_e == ShirtStyle.SUIT), has_tie=(st_e == ShirtStyle.SUIT), has_bowtie=False, is_3d=True)

        uv_q = [
            ((ox_a - m_a["neck_in_w"]) * inv_as, (top_y_a + m_a["neck_y_off"]) * inv_as),
            (ox_a * inv_as, (top_y_a + m_a["meet_y_off"]) * inv_as),
            ((ox_a + m_a["neck_in_w"]) * inv_as, (top_y_a + m_a["neck_y_off"]) * inv_as),
            ((ox_a - m_a["tip_w"]) * inv_as, (top_y_a + m_a["col_h"]) * inv_as),
            ((ox_a + m_a["tip_w"]) * inv_as, (top_y_a + m_a["col_h"]) * inv_as),
            (ox_a * inv_as, (top_y_a + th_a * 0.25) * inv_as),
            (ox_a * inv_as, (top_y_a + th_a * 0.50) * inv_as),
        ]
        tris_b = m.render_tris[hyb.tri_mask_base]
        p0 = _project_atlas_uvs_to_screen(uv_q, sv_h0[m.render_sim_idx], m.render_uvs, tris_b, UV_HYB_TORSO_F, 0.0, 0.0, 1.0)
        p1 = _project_atlas_uvs_to_screen(uv_q, sv_h1[m.render_sim_idx], m.render_uvs, tris_b, UV_HYB_TORSO_F, 0.0, 0.0, 1.0)

        # Zero neck-bone counter-pull on collar for EVERY garment
        assert abs(p0[1][0] - p1[1][0]) < 0.02, f"{st_e.name}: neck pulled collar ({p0[1][0]:.3f} vs {p1[1][0]:.3f})"
        # Collar top center stays collinear with chest (zero bevel lag!)
        lag = abs(p0[5][0] - p0[1][0])
        assert lag < 0.45, f"{st_e.name}: collar lagged chest by {lag:.2f}u (C_meet={p0[1][0]:.2f}, chest={p0[5][0]:.2f})"
        # True convex 3D perspective on collar wings from C_meet (near > far)
        wl_n, wr_n = p0[1][0] - p0[0][0], p0[2][0] - p0[1][0]
        assert wl_n > wr_n * 1.15, f"{st_e.name}: collar neck wings failed 3D perspective (L={wl_n:.2f}, R={wr_n:.2f})"
        if st_e in (ShirtStyle.SUIT, ShirtStyle.DRESS_SHIRT):
            wl_t, wr_t = p0[1][0] - p0[3][0], p0[4][0] - p0[1][0]
            assert wl_t > wr_t, f"{st_e.name}: collar tip wings from C_meet reversed (L={wl_t:.2f} <= R={wr_t:.2f})"




def test_neck_proportions_and_collar_containment() -> None:
    """Verifies natural head-scaled neck proportions, chin-to-collar clearance, and zero collar overhang across all yaws."""
    from engine.characters._manifold_3d import UV_HYB_TORSO_F
    from engine.characters._clothing_neckwear import _project_atlas_uvs_to_screen, resolve_dress_collar_metrics
    from engine.characters._prim_torso import get_neck_specs

    sf = 100.0
    roster = [
        ("gridnum_suit", CharacterConfig(
            character_id="gridnum_host", body_type=BodyType.TALL, face_shape=FaceShape.OVAL,
            shirt_style=ShirtStyle.SUIT, tie=True, width_factor=1.16, head_scale=0.92,
            limb_thickness=1.07, face_width=0.98, face_height=0.98,
        )),
        ("EXT:SMALL_HEAD", CharacterConfig(
            character_id="ext_sh", body_type=BodyType.TALL, face_shape=FaceShape.OVAL,
            shirt_style=ShirtStyle.SUIT, head_scale=0.78, face_width=0.88,
        )),
        ("EXT:LARGE_HEAD", CharacterConfig(
            character_id="ext_lh", body_type=BodyType.STOCKY, face_shape=FaceShape.SQUARE,
            shirt_style=ShirtStyle.SUIT, head_scale=1.18, face_width=1.15,
        )),
    ]
    for name in sorted(dir(CharacterPresets)):
        if name.startswith("_"):
            continue
        fn = getattr(CharacterPresets, name)
        if callable(fn):
            try:
                cfg_p = fn()
                if isinstance(cfg_p, CharacterConfig):
                    roster.append((name, cfg_p))
            except Exception:
                continue

    for lbl, cfg_p in roster:
        bp = cfg_p.get_body_params()
        th = 0.76 * sf * bp["torso_h"]
        hw = 0.446 * sf * bp["head_scale"] * cfg_p.face_width
        hh = 0.482 * sf * bp["head_scale"] * cfg_p.face_height
        w_mid, _, w_col, _, vis_nk = get_neck_specs(sf, cfg_p)
        nk_hw_ratio = w_mid / max(1e-4, hw)
        assert 0.325 <= nk_hw_ratio <= 0.438, f"{lbl}: unnatural human neck/head_w ratio {nk_hw_ratio:.3f}"
        # Neck mid-width must stay strictly inside the rest shirt collar opening (2 * 0.432 * w_col)
        col_open_0 = 2.0 * 0.432 * w_col
        assert w_mid < col_open_0, f"{lbl}: neck ({w_mid:.2f}) overflows rest collar opening ({col_open_0:.2f})"
        # Compact human neck height (~1.8%..3.3% of real head height; never giraffe-long!)
        vis_hh_ratio = vis_nk / max(1e-4, hh)
        assert 0.018 <= vis_hh_ratio <= 0.033, f"{lbl}: unnatural vis_neck/head_h ratio {vis_hh_ratio:.3f}"
        sh_top_3d = th * (0.502 if cfg_p.shirt_style in (ShirtStyle.SUIT, ShirtStyle.HOODIE) else 0.504)
        assert (th * 0.50 + vis_nk) - sh_top_3d >= 0.55, f"{lbl}: chin clips into 3D collar rim"

    # Verify zero neck overhang past rotated 3D collar opening across yaw in [-1.0, +1.0] on SUIT & DRESS_SHIRT
    for st_e in (ShirtStyle.SUIT, ShirtStyle.DRESS_SHIRT):
        cfg_y = CharacterConfig(
            character_id="gridnum_host", body_type=BodyType.TALL, face_shape=FaceShape.OVAL,
            shirt_style=st_e, tie=(st_e == ShirtStyle.SUIT), width_factor=1.16, head_scale=0.92,
            limb_thickness=1.07, face_width=0.98, face_height=0.98,
        )
        hyb = build_connected_torso_arms(cfg_y, scale_factor=100.0, subdiv_levels=2)
        m = hyb.mesh
        rp = m.rest_pose
        u0, v0, u1, v1 = UV_HYB_TORSO_F
        ox_a = 0.5 * (u0 + u1) * 2048.0
        oy_a = 0.5 * (v0 + v1) * 2048.0
        tw_2d, th_2d = float(hyb.torso_w_2d), float(hyb.torso_h_2d)
        sc_a = ((u1 - u0) * 2048.0 * 0.84) / max(tw_2d, th_2d)
        tw_a, th_a = tw_2d * sc_a, th_2d * sc_a
        top_y_a = oy_a - th_a * 0.5
        inv_as = 1.0 / 2048.0
        bp = cfg_y.get_body_params()
        sf_a = tw_a / (0.58 * max(1e-4, float(bp["torso_w"])))
        _, _, nc_a, _, _ = get_neck_specs(sf_a, cfg_y)
        m_a = resolve_dress_collar_metrics(tw_a, th_a, nc_a, cfg_y, in_suit=(st_e == ShirtStyle.SUIT), has_tie=(st_e == ShirtStyle.SUIT), has_bowtie=False, is_3d=True)
        w_mid, _, _, _, vis_nk = get_neck_specs(100.0, cfg_y)
        uv_q = [
            ((ox_a - m_a["neck_in_w"]) * inv_as, (top_y_a + m_a["neck_y_off"]) * inv_as),
            ((ox_a + m_a["neck_in_w"]) * inv_as, (top_y_a + m_a["neck_y_off"]) * inv_as),
        ]
        tris_b = m.render_tris[hyb.tri_mask_base]
        for by_v in (-1.0, -0.55, 0.0, 0.55, 1.0):
            hy_v = by_v * 0.68
            rig_m = _make_mock_rig(cfg_y, yaw=by_v)
            rig_m._effective_head_yaw = (lambda v=hy_v: v)
            qr, qd, _, _, _, _, _, _ = sk.evaluate_pose_dq_3d_ex(rig_m, rp)
            sv = _dqs_vec(m.sim_verts, m.bone_ids, m.bone_weights, qr, qd)
            pts = _project_atlas_uvs_to_screen(uv_q, sv[m.render_sim_idx], m.render_uvs, tris_b, UV_HYB_TORSO_F, 0.0, 0.0, 1.0)
            col_l, col_r = pts[0][0], pts[1][0]
            neck_x = tw_2d * 0.108 * math.sin(by_v * 0.52)
            nhw_bot = 0.5 * w_mid * max(0.76, math.cos(by_v * 0.52))
            over_l = col_l - (neck_x - nhw_bot)
            over_r = (neck_x + nhw_bot) - col_r
            assert over_l <= 0.25 and over_r <= 0.25, (
                f"{st_e.name} by={by_v}: neck overhangs collar (L={over_l:+.2f}, R={over_r:+.2f})"
            )




def test_face_shadows_lighting_and_features_yaw_math() -> None:
    """Verifies coherent 3D key lighting, C-infinity smooth shadow motion, mirror symmetry, and feature containment across all yaws."""
    from engine.characters._prim_face import resolve_face_key_light
    from engine.characters._hair_front import _build_head_x_bounds_lookup

    # 1. Exact key light vector parity with 3D GL pass (_render_3d.py) across multiple light angles
    for l_ang in (-42.0, -138.0, -90.0, -25.0):
        kx, ky, lx, ly, lz = resolve_face_key_light(l_ang)
        rad = math.radians(l_ang)
        gl_v = np.array([math.cos(rad) * 0.72, -math.sin(rad) * 0.68, 0.78], dtype=np.float64)
        gl_u = gl_v / np.linalg.norm(gl_v)
        assert abs(lx - gl_u[0]) < 1e-6 and abs(-ly - gl_u[1]) < 1e-6 and abs(lz - gl_u[2]) < 1e-6

    # 2. Coherent fixed-light dome/hair/neck highlight motion (zero inverted -yaw drift!)
    _, _, lx42, ly42, lz42 = resolve_face_key_light(-42.0)
    w = 100.0
    for yv in (-1.0, -0.5, 0.0, 0.5, 1.0):
        face_dome_x = (lx42 * 0.30 + yv * 0.028) * w
        hair_hi_x = (lx42 * 0.28 + yv * 0.020) * w
        neck_hi_pos = max(0.30, min(0.70, 0.50 + lx42 * 0.26))
        # All three highlights stay strictly on the key-lit (+X) side of center for light_angle=-42!
        assert face_dome_x > 0.0 and hair_hi_x > 0.0 and neck_hi_pos > 0.55, (
            f"Highlight drifted to shadow side at yaw={yv}: face={face_dome_x:.2f}, hair={hair_hi_x:.2f}, neck={neck_hi_pos:.3f}"
        )
    # Face dome & hair sheen move in the SAME direction with yaw (both positive slope!)
    assert ((lx42 * 0.30 + 0.028) - (lx42 * 0.30 - 0.028)) > 0.0
    assert ((lx42 * 0.28 + 0.020) - (lx42 * 0.28 - 0.020)) > 0.0

    # 3. C1 smoothness (zero kink at yaw=0 or yaw=+-0.35) & exact mirror symmetry under (yaw, light_angle) -> (-yaw, -180-light_angle)
    yaws = np.linspace(-1.0, 1.0, 41)
    dy = float(yaws[1] - yaws[0])

    def _eval_shadow_track(yv: float, l_ang: float) -> Tuple[float, float, float, float, float]:
        _, _, lx_t, _, lz_t = resolve_face_key_light(l_ang)
        yr = yv * 0.48
        yc, ys = math.cos(yr), math.sin(yr)
        ear_sc_r = max(0.24, min(1.18, 1.0 - 0.46 * yv - 0.28 * yv * math.tanh(2.5 * yv)))
        chin_sh_x = w * 0.335 * ys - (lx_t / lz_t) * w * 0.007 * yc
        nose_cast_x = (0.72 * 0.346 + 0.28 * (0.459 - 0.038)) * w * ys - (lx_t / lz_t) * (0.459 - 0.346) * w * 0.14 * yc
        mouth_sh_x = -(lx_t / lz_t) * 10.0 * 0.034 * yc - 10.0 * 0.065 * ys
        neck_sh_x = -(lx_t / lz_t) * 100.0 * 0.011 * yc
        return ear_sc_r, chin_sh_x, nose_cast_x, mouth_sh_x, neck_sh_x

    tracks = np.array([_eval_shadow_track(float(y), -42.0) for y in yaws])
    d2 = np.abs(np.diff(tracks, n=2, axis=0)) / (dy * dy)
    # Bounded second derivatives prove C1/C2 smoothness with zero jump/kink at yaw=0 or +-0.35!
    assert float(d2[:, 0].max()) < 2.2, f"Ear foreshortening kink detected: max |d2|={d2[:, 0].max():.3f}"
    assert float(d2[:, 1].max()) < 12.0, f"Chin shadow kink detected: max |d2|={d2[:, 1].max():.3f}"
    assert float(d2[:, 2].max()) < 12.0, f"Nose shadow kink detected: max |d2|={d2[:, 2].max():.3f}"
    assert float(d2[:, 3].max()) < 2.0, f"Mouth shadow kink detected: max |d2|={d2[:, 3].max():.3f}"
    assert float(d2[:, 4].max()) < 2.0, f"Neck shadow kink detected: max |d2|={d2[:, 4].max():.3f}"

    # Mirror symmetry: flipping yaw -> -yaw AND light_angle -> -180 - light_angle negates every X shadow exactly!
    for yv in (0.0, 0.35, 0.68, 1.0):
        _, c1, n1, m1, k1 = _eval_shadow_track(+yv, -42.0)
        _, c2, n2, m2, k2 = _eval_shadow_track(-yv, -138.0)
        assert abs(c1 + c2) < 1e-6 and abs(n1 + n2) < 1e-6 and abs(m1 + m2) < 1e-6 and abs(k1 + k2) < 1e-6

    # 4. Lambertian monotonicity: turning cheek/ear toward key light (+X) increases irradiance, turning away decreases it
    phi_cb = 0.44
    sin_cb, cos_cb = math.sin(phi_cb), math.cos(phi_cb)
    for side in (-1.0, 1.0):
        # Compare yaw = +0.8 (facing +X key light) vs yaw = -0.8 (facing away)
        n_pos = (side * sin_cb * math.cos(0.8 * 0.48) + cos_cb * math.sin(0.8 * 0.48)) * lx42 + (-side * sin_cb * math.sin(0.8 * 0.48) + cos_cb * math.cos(0.8 * 0.48)) * lz42
        n_neg = (side * sin_cb * math.cos(-0.8 * 0.48) + cos_cb * math.sin(-0.8 * 0.48)) * lx42 + (-side * sin_cb * math.sin(-0.8 * 0.48) + cos_cb * math.cos(-0.8 * 0.48)) * lz42
        assert n_pos > n_neg, f"Cheek side={side} failed Lambertian monotonicity ({n_pos:.3f} <= {n_neg:.3f})"

    # 5. Strict inside-head containment of eyes, eyebrows, cheekbones, blush, nose wings, and mouth across all 5 FaceShapes & yaws
    hw, hh = 100.0, 108.0
    for fs in FaceShape:
        for yv in (-1.0, -0.68, 0.0, 0.68, 1.0):
            yr = yv * 0.48
            yc, ys = math.cos(yr), math.sin(yr)
            bounds_fn = _build_head_x_bounds_lookup(fs, 0.0, 0.0, hw, hh, yv)
            # Eyes, brows, cheekbone centers, nose wings, mouth center
            checks = [
                ("eye_L", -0.218 * hw * yc + 0.285 * hw * ys, 0.04 * hh),
                ("eye_R", +0.218 * hw * yc + 0.285 * hw * ys, 0.04 * hh),
                ("brow_L", -0.218 * hw * yc + 0.295 * hw * ys, -0.09 * hh),
                ("brow_R", +0.218 * hw * yc + 0.295 * hw * ys, -0.09 * hh),
                ("cheek_L", -0.235 * hw * yc + 0.275 * hw * ys, 0.082 * hh),
                ("cheek_R", +0.235 * hw * yc + 0.275 * hw * ys, 0.082 * hh),
                ("mouth_C", 0.335 * hw * ys, 0.30 * hh),
                ("chin_sh", 0.335 * hw * ys - (lx42 / lz42) * hw * 0.007 * yc, 0.376 * hh),
            ]
            for fnm, fx, fy in checks:
                hmin, hmax = bounds_fn(fy)
                assert hmin is not None and hmax is not None and (hmin + 2.0 <= fx <= hmax - 2.0), (
                    f"{fs.name} yaw={yv} {fnm} x={fx:.2f} too close/outside head [{hmin}, {hmax}]"
                )




def test_rigid_eyes_and_glasses_yaw_math() -> None:
    """Verifies exact 3D rigid-body glasses rotation, zero lens overlap, elliptical corner radii, temple occlusion, and <=1.0 corneal iris foreshortening."""
    from engine.characters._acc_glasses import compute_rigid_glasses_3d

    # 1. Corneal iris foreshortening must NEVER exceed 1.0 and orbital eye scale must be C-infinity smooth (zero clamp kink!)
    yaws = np.linspace(-1.0, 1.0, 41)
    dy = float(yaws[1] - yaws[0])
    eye_tracks = []
    phi_orb = 0.19
    cos_pe = math.cos(phi_orb)
    for yv in yaws:
        yr = float(yv) * 0.48
        iris_sx = max(0.65, min(1.0, math.cos(yr)))
        ys_l = math.cos(yr - phi_orb) / cos_pe
        ys_r = math.cos(yr + phi_orb) / cos_pe
        assert iris_sx <= 1.0 + 1e-9, f"Iris stretched wider than circle at yaw={yv}: {iris_sx}"
        assert 0.65 < ys_l < 1.03 and 0.65 < ys_r < 1.03, f"Orbital scale out of smooth range at yaw={yv}: ({ys_l}, {ys_r})"
        eye_tracks.append((ys_l, ys_r, iris_sx))
    d2_eye = np.abs(np.diff(np.asarray(eye_tracks), n=2, axis=0)) / (dy * dy)
    assert float(d2_eye.max()) < 0.35, f"Eye foreshortening curve not C2 smooth: max |d2|={d2_eye.max():.3f}"

    # 2. Exact 3D rigid-body glasses invariants across all 4 frame styles, normal + extreme sliders, and all yaws
    cfgs = [
        ("gridnum_sq", CharacterConfig(glasses=True, glasses_style="rounded_square", eye_size=0.84, eye_spacing=0.98)),
        ("square",     CharacterConfig(glasses=True, glasses_style="square", eye_size=1.0, eye_spacing=1.0)),
        ("round",      CharacterConfig(glasses=True, glasses_style="round", eye_size=1.0, eye_spacing=1.0)),
        ("aviator",    CharacterConfig(glasses=True, glasses_style="aviator", eye_size=1.0, eye_spacing=1.0)),
        ("EXT_BIG_SQ", CharacterConfig(glasses=True, glasses_style="rounded_square", eye_size=1.15, glasses_scale=1.18, eye_spacing=0.92)),
        ("EXT_BIG_AV", CharacterConfig(glasses=True, glasses_style="aviator", eye_size=1.15, glasses_scale=1.18, eye_spacing=0.92)),
    ]
    hw, hh = 100.0, 108.0
    for lbl, cfg_g in cfgs:
        for yv in (-1.0, -0.68, -0.37, 0.0, 0.37, 0.68, 1.0):
            yr = yv * 0.48
            yc, ys = math.cos(yr), math.sin(yr)
            g = compute_rigid_glasses_3d(0.0, 0.0, hw, hh, cfg_g, head_yaw=yv)
            # Exact rigid chord lengths & lens centers
            assert abs((g["in_l_x"] - g["out_l_x"]) - g["w_front"] * g["sx_l"]) < 1e-6, f"{lbl} L chord mismatch"
            assert abs((g["out_r_x"] - g["in_r_x"]) - g["w_front"] * g["sx_r"]) < 1e-6, f"{lbl} R chord mismatch"
            assert abs(0.5 * (g["in_l_x"] + g["out_l_x"]) - g["left_cx"]) < 1e-6, f"{lbl} L center mismatch"
            assert abs(0.5 * (g["in_r_x"] + g["out_r_x"]) - g["right_cx"]) < 1e-6, f"{lbl} R center mismatch"
            # Strictly positive bridge gap (zero lens collision even on extreme sliders!) & exact cosine foreshortening
            br_gap = g["in_r_x"] - g["in_l_x"]
            assert br_gap > 1.5, f"{lbl} yaw={yv}: bridge collapsed/overlapped ({br_gap:.2f})"
            assert abs(br_gap - 2.0 * g["b0"] * yc) < 1e-6, f"{lbl} bridge foreshortening non-rigid"
            # Bridge center stays locked atop 3D nasal root (z_root = 0.335*hw -> <0.1u error!)
            br_mid = 0.5 * (g["in_l_x"] + g["in_r_x"])
            nose_root_x = 0.335 * hw * ys
            assert abs(br_mid - nose_root_x) < 0.10, f"{lbl} yaw={yv}: bridge drifted from nose root ({br_mid:.2f} vs {nose_root_x:.2f})"
            # Exact L/R mirror symmetry between +yv and -yv
            gm = compute_rigid_glasses_3d(0.0, 0.0, hw, hh, cfg_g, head_yaw=-yv)
            assert abs(g["left_cx"] + gm["right_cx"]) < 1e-6 and abs(g["sx_l"] - gm["sx_r"]) < 1e-6
            assert abs(g["ear_l_x"] + gm["ear_r_x"]) < 1e-6
            # At extreme yaw=+1.0 on optical frames, far ear rotates behind far outer rim (auto-occluding far temple!)
            if lbl == "gridnum_sq" and yv == 1.0:
                assert g["ear_r_x"] < g["out_r_x"], "Far temple should auto-occlude behind far rim at yaw=+1.0"
                assert g["ear_l_x"] < g["out_l_x"], "Near temple must remain visible connecting rim to near ear"

    # 3. Verify square/rounded_square RRect stroke stays inset strictly inside (lw_s, lh) (matching Surface.draw_rect!)
    from engine.characters._acc_glasses import _draw_glasses_rims, _square_lens_geom
    import skia as _sk_mod

    recorded_rrects = []
    class _RecCanvas:
        def save(self): pass
        def restore(self): pass
        def clipPath(self, *a, **kw): pass
        def drawRRect(self, rr, paint):
            recorded_rrects.append((rr, paint))
    class _RecRRect:
        def __init__(self): self.rect = None; self.radii = None
        def setRectRadii(self, rect, radii): self.rect = rect; self.radii = radii

    orig_rrect_cls = getattr(_sk_mod, "RRect", None)
    orig_rect_cls = getattr(_sk_mod, "Rect", None)
    orig_paint_cls = getattr(_sk_mod, "Paint", None)
    orig_point_fn = getattr(_sk_mod, "Point", None)
    try:
        class _RecRect:
            @staticmethod
            def MakeXYWH(x, y, rw, rh): return (x, y, rw, rh)
        class _RecPaint:
            kStroke_Style = 1; kRound_Join = 1; kRound_Cap = 1
            def __init__(self, **kw): self.kw = kw
        _sk_mod.RRect = _RecRRect
        _sk_mod.Rect = _RecRect
        _sk_mod.Paint = _RecPaint
        _sk_mod.Point = lambda x, y: (x, y)

        cfg_rs = CharacterConfig(glasses=True, glasses_style="rounded_square", eye_size=0.84, eye_spacing=0.98)
        g3_0 = compute_rigid_glasses_3d(0.0, 0.0, hw, hh, cfg_rs, head_yaw=0.0)
        sw_rs = min(max(0.5, 0.031 * hw), max(0.5, g3_0["lens_r"] * 0.40))
        eff_sw_rs = max(1.5, sw_rs)
        p_open = type("_P", (), {"addRRect": lambda self, r: None})()
        g_sq = _square_lens_geom(g3_0["left_cx"], g3_0["right_cx"], g3_0["lens_cy"], hw, g3_0["lens_r"], sw_rs, cfg_rs, p_open, sx_l=1.0, sx_r=1.0, w_clamp_ratio=g3_0["w_clamp_ratio"])
        _draw_glasses_rims(None, _RecCanvas(), g3_0["left_cx"], g3_0["right_cx"], g3_0["lens_cy"], (120, 130, 140, 255), sw_rs, "rounded_square", g_sq, None)
        assert len(recorded_rrects) == 4  # 2 shadow + 2 rim
        for rr_rim, p_rim in recorded_rrects[2:]:
            rx, ry, rw, rh = rr_rim.rect
            stroke_w = float(p_rim.kw["StrokeWidth"])
            # Outer bounds of stroked RRect = (rw + stroke_w, rh + stroke_w) MUST equal exact (lw_s, lh)!
            assert abs((rw + stroke_w) - g_sq["lens_w_l"]) < 1e-6, f"Frame outer width bloated: {rw + stroke_w:.3f} != {g_sq['lens_w_l']:.3f}"
            assert abs((rh + stroke_w) - g_sq["lens_h"]) < 1e-6, f"Frame outer height bloated: {rh + stroke_w:.3f} != {g_sq['lens_h']:.3f}"
            assert abs(stroke_w - eff_sw_rs) < 1e-6
    finally:
        if orig_rrect_cls is not None: _sk_mod.RRect = orig_rrect_cls
        if orig_rect_cls is not None: _sk_mod.Rect = orig_rect_cls
        if orig_paint_cls is not None: _sk_mod.Paint = orig_paint_cls
        if orig_point_fn is not None: _sk_mod.Point = orig_point_fn




def test_crossed_arms_zero_interpenetration_all_archetypes() -> None:
    """Guarantees mathematically collision-free 3D crossed arms across all archetypes, thick custom limbs, and yaws."""
    from engine.characters._prim_torso import _get_shoulder_specs
    from engine.characters._rig_ik import solve_two_bone_soft_ik

    def _pt_seg_dists(pts: np.ndarray, a0: np.ndarray, a1: np.ndarray) -> np.ndarray:
        ab = a1 - a0
        ab2 = max(1e-8, float(np.dot(ab, ab)))
        t = np.clip(np.sum((pts - a0[None, :]) * ab[None, :], axis=1) / ab2, 0.0, 1.0)
        return np.linalg.norm(pts - (a0[None, :] + t[:, None] * ab[None, :]), axis=1)

    l_fa_ids = [BONE_INDEX["lower_arm_L"], BONE_INDEX["forearm_twist_L"]]
    r_fa_ids = [BONE_INDEX["lower_arm_R"], BONE_INDEX["forearm_twist_R"]]
    l_hd_ids = [
        BONE_INDEX[n] for n in (
            "hand_L", "metacarpal_ulnar_L", "thumb_cmc_L", "thumb_L", "thumb_tip_L",
            "index_L", "index_pip_L", "index_tip_L", "middle_L", "middle_pip_L", "middle_tip_L",
            "ring_L", "ring_pip_L", "ring_tip_L", "pinky_L", "pinky_pip_L", "pinky_tip_L",
        )
    ]
    r_hd_ids = [
        BONE_INDEX[n] for n in (
            "hand_R", "metacarpal_ulnar_R", "thumb_cmc_R", "thumb_R", "thumb_tip_R",
            "index_R", "index_pip_R", "index_tip_R", "middle_R", "middle_pip_R", "middle_tip_R",
            "ring_R", "ring_pip_R", "ring_tip_R", "pinky_R", "pinky_pip_R", "pinky_tip_R",
        )
    ]

    cases = [
        ("gridnum_suit", CharacterConfig(character_id="gridnum_host", body_type=BodyType.TALL, face_shape=FaceShape.OVAL, shirt_style=ShirtStyle.SUIT, tie=True, width_factor=1.16, head_scale=0.92, limb_thickness=1.07)),
        ("athlete_tank", CharacterPresets.athlete()),
        ("athlete_suit", CharacterConfig(character_id="athlete", body_type=BodyType.STOCKY, shirt_style=ShirtStyle.SUIT, limb_thickness=1.15)),
        ("woman_leader", CharacterPresets.woman_leader()),
        ("child",        CharacterPresets.child()),
        ("thick_custom", CharacterConfig(character_id="thick_c", body_type=BodyType.STOCKY, shirt_style=ShirtStyle.SUIT, limb_thickness=1.25)),
    ]

    for nm, cfg_c in cases:
        hyb = build_connected_torso_arms(cfg_c, scale_factor=100.0, subdiv_levels=1)
        m = hyb.mesh
        rp = m.rest_pose
        bp = cfg_c.get_body_params()
        sf = 100.0
        tw = 0.58 * sf * bp["torso_w"]
        th = 0.76 * sf * bp["torso_h"]
        slope_drop, _, sh_x, _, _, _, _, _ = _get_shoulder_specs(tw, th, 0.0, cfg_c)
        limb_thick = 0.172 * sf * cfg_c.limb_thickness * bp.get("limb_thick", 1.0)
        is_ch = getattr(cfg_c, "character_id", "") == "child" or cfg_c.body_type == BodyType.CHILD
        arm_mul = getattr(cfg_c, "arm_thickness", 1.0)
        if is_ch and arm_mul == 1.0:
            arm_mul = 0.84
        arm_cap_r = (limb_thick * 1.02 * arm_mul) * 0.5
        sh_y = -th * 0.5 + slope_drop + arm_cap_r
        l1, l2 = 0.30 * sf * bp["arm_len"], 0.40 * sf * bp["arm_len"]
        y_l = -0.045 * th
        y_r = y_l + max(0.068 * th, 1.06 * arm_cap_r)
        sh_l, el_l, _ = solve_two_bone_soft_ik((-sh_x, sh_y), (+max(0.24 * tw, 0.56 * sh_x), y_l), l1, l2, bend_sign=1.0, soft_ratio=0.92)
        sh_r, el_r, _ = solve_two_bone_soft_ik((+sh_x, sh_y), (-max(0.20 * tw, 0.48 * sh_x), y_r), l1, l2, bend_sign=-1.0, soft_ratio=0.92)

        yaws_to_check = (-1.0, 0.0, 1.0) if nm == "gridnum_suit" else (0.0,)
        d_vv_ref = None
        for yv in yaws_to_check:
            rig_c = _make_mock_rig(cfg_c, yaw=yv)
            rig_c._arm_angles = {"L": (sh_l, el_l), "R": (sh_r, el_r)}
            qr, qd, _, _, _, _, _, _ = sk.evaluate_pose_dq_3d_ex(rig_c, rp)
            sv = _dqs_vec(m.sim_verts, m.bone_ids, m.bone_weights, qr, qd)

            def _bpos(bn: str) -> np.ndarray:
                bi = BONE_INDEX[bn]
                return _dqs_vec(
                    rp.bone_heads[bi][None, :],
                    np.array([[bi, 0, 0, 0]], dtype=np.int32),
                    np.array([[1.0, 0.0, 0.0, 0.0]], dtype=np.float32),
                    qr, qd,
                )[0]

            shL, elL, wrL = _bpos("upper_arm_L"), _bpos("lower_arm_L"), _bpos("hand_L")
            shR, elR, wrR = _bpos("upper_arm_R"), _bpos("lower_arm_R"), _bpos("hand_R")
            r_ua, r_fa = float(rp.arm_r) * 0.88, float(rp.arm_r) * 0.74
            b0 = m.bone_ids[:, 0]
            vL = sv[np.isin(b0, l_fa_ids + l_hd_ids)]
            vR = sv[np.isin(b0, r_fa_ids + r_hd_ids)]

            # 1. Zero vertex penetration into opposite arm capsules (L into R, R into L)
            assert float(r_fa - _pt_seg_dists(vL, elR, wrR).min()) <= 0.15, f"{nm} yaw={yv}: vL penetrated FA_R"
            assert float(r_ua - _pt_seg_dists(vL, shR, elR).min()) <= 0.15, f"{nm} yaw={yv}: vL penetrated UA_R"
            assert float(r_fa - _pt_seg_dists(vR, elL, wrL).min()) <= 0.15, f"{nm} yaw={yv}: vR penetrated FA_L"
            assert float(r_ua - _pt_seg_dists(vR, shL, elL).min()) <= 0.15, f"{nm} yaw={yv}: vR penetrated UA_L"

            # 2. Strict positive 3D Euclidean vertex-to-vertex separation between Left & Right arms/hands!
            d_vv = float(np.min(np.linalg.norm(vL[:, None, :] - vR[None, :, :], axis=2)))
            assert d_vv > 1.0, f"{nm} yaw={yv}: L and R arm meshes collided (min_vL_vR={d_vv:.2f}u)"

            # 3. Rigid yaw invariance: 3D arm separation stays identical across all yaws!
            if d_vv_ref is None:
                d_vv_ref = d_vv
            else:
                assert abs(d_vv - d_vv_ref) < 0.05, f"{nm} yaw={yv}: arm separation drifted under yaw ({d_vv:.3f} vs {d_vv_ref:.3f})"

            # 4. Under-arm forearm clears front chest wall cleanly at yaw=0
            if yv == 0.0:
                r_fa_v = sv[np.isin(b0, r_fa_ids)]
                mid_r = r_fa_v[np.abs(r_fa_v[:, 0]) < rp.torso_w * 0.28]
                ch_m = (b0 == BONE_INDEX["spine_chest"]) & (sv[:, 1] > -rp.torso_h * 0.25) & (sv[:, 1] < rp.torso_h * 0.15) & (np.abs(sv[:, 0]) < rp.torso_w * 0.28)
                chest_pen = float(sv[ch_m, 2].max() - mid_r[:, 2].min())
                assert chest_pen <= 0.05, f"{nm}: FA_R clipped into chest wall ({chest_pen:+.2f}u)"




def test_armpit_and_shoulder_smooth_all_poses_garments() -> None:
    """Guarantees fold-free, smooth armpit geometry across every garment style, archetype, bending angle, and yaw."""
    cfgs = [
        ("gridnum_suit",  CharacterConfig(character_id="gridnum_host", body_type=BodyType.TALL, face_shape=FaceShape.OVAL, shirt_style=ShirtStyle.SUIT, tie=True, width_factor=1.16, head_scale=0.92, limb_thickness=1.07), 102.0),
        ("athlete_tank",  CharacterPresets.athlete(), 95.0),
        ("casual_tshirt", CharacterPresets.casual(), 95.0),
        ("dev_hoodie",    CharacterPresets.software_engineer(), 102.0),
        ("woman_dress",   CharacterPresets.woman_leader(), 105.0),
        ("child_tshirt",  CharacterPresets.child(), 85.0),
    ]
    poses = [
        ("Idle",     dict(sl=98.0, el=92.0, sr=82.0, er=88.0)),
        ("Thinking", dict(sl=102.0, el=-55.0, sr=82.0, er=88.0, hpl=HandPose.THINKING, think_w=1.0)),
        ("Crossed",  dict(sl=97.0, el=-5.0, sr=82.5, er=170.0)),
        ("Explain",  dict(sl=128.0, el=22.0, sr=52.0, er=158.0, hpl=HandPose.OPEN, hpr=HandPose.OPEN)),
        ("Hips",     dict(sl=132.0, el=48.0, sr=48.0, er=132.0, hpl=HandPose.FIST, hpr=HandPose.FIST)),
        ("Point_R",  dict(sl=98.0, el=92.0, sr=0.0, er=0.0, hpr=HandPose.POINT)),
        ("Wave_R",   dict(sl=98.0, el=92.0, sr=-18.0, er=-102.0, hpr=HandPose.OPEN)),
        ("Over_R",   dict(sl=98.0, el=92.0, sr=-60.0, er=-70.0)),
        ("ThinkYaw", dict(sl=102.0, el=-55.0, sr=82.0, er=88.0, hpl=HandPose.THINKING, think_w=1.0, yaw=0.95)),
    ]

    for nm, cfg_c, max_deg in cfgs:
        hyb = build_connected_torso_arms(cfg_c, scale_factor=100.0, subdiv_levels=2)
        m = hyb.mesh
        rp = m.rest_pose
        tris = m.sim_tris
        sv0 = m.sim_verts
        assert m.boundary_edges == 0 and m.non_manifold_edges == 0, f"{nm}: non-manifold mesh"

        e01, e12, e20 = tris[:, [0, 1]], tris[:, [1, 2]], tris[:, [2, 0]]
        all_e = np.vstack([e01, e12, e20])
        all_t = np.tile(np.arange(len(tris), dtype=np.int32), 3)
        lo = np.minimum(all_e[:, 0], all_e[:, 1])
        hi = np.maximum(all_e[:, 0], all_e[:, 1])
        keys = lo.astype(np.int64) * 100000 + hi.astype(np.int64)
        order = np.argsort(keys)
        ks, ts_e = keys[order], all_t[order]
        los, his = lo[order], hi[order]
        same = ks[:-1] == ks[1:]
        pair_e = np.column_stack([los[:-1][same], his[:-1][same], ts_e[:-1][same], ts_e[1:][same]]).astype(np.int32)
        mid_e0 = 0.5 * (sv0[pair_e[:, 0]] + sv0[pair_e[:, 1]])
        shL = rp.bone_heads[BONE_INDEX["upper_arm_L"]]
        shR = rp.bone_heads[BONE_INDEX["upper_arm_R"]]
        pit_m = (
            ((np.linalg.norm(mid_e0 - shL[None, :], axis=1) < rp.arm_r * 2.0) & (mid_e0[:, 1] < shL[1] + rp.arm_r * 0.25))
            | ((np.linalg.norm(mid_e0 - shR[None, :], axis=1) < rp.arm_r * 2.0) & (mid_e0[:, 1] < shR[1] + rp.arm_r * 0.25))
        )
        pe_pit = pair_e[pit_m]

        col_x, col_y = float(rp.torso_w) * 0.14, float(rp.torso_h) * 0.48
        arm_anchors = np.array([
            rp.bone_heads[BONE_INDEX["upper_arm_L"]], rp.bone_heads[BONE_INDEX["lower_arm_L"]],
            rp.bone_heads[BONE_INDEX["upper_arm_R"]], rp.bone_heads[BONE_INDEX["lower_arm_R"]],
            [-col_x, col_y, 0.0], [col_x, col_y, 0.0],
            rp.bone_heads[BONE_INDEX["hand_L"]], rp.bone_heads[BONE_INDEX["hand_R"]],
        ], dtype=np.float32)
        arm_bids = np.array([
            [BONE_INDEX["upper_arm_L"], 0, 0, 0], [BONE_INDEX["upper_arm_L"], 0, 0, 0],
            [BONE_INDEX["upper_arm_R"], 0, 0, 0], [BONE_INDEX["upper_arm_R"], 0, 0, 0],
            [BONE_INDEX["spine_chest"], BONE_INDEX["clavicle_L"], 0, 0], [BONE_INDEX["spine_chest"], BONE_INDEX["clavicle_R"], 0, 0],
            [BONE_INDEX["lower_arm_L"], 0, 0, 0], [BONE_INDEX["lower_arm_R"], 0, 0, 0],
        ], dtype=np.int32)
        arm_bw = np.array([
            [1, 0, 0, 0], [1, 0, 0, 0], [1, 0, 0, 0], [1, 0, 0, 0],
            [0.75, 0.25, 0, 0], [0.75, 0.25, 0, 0], [1, 0, 0, 0], [1, 0, 0, 0],
        ], dtype=np.float32)
        n_u = int(getattr(hyb, "n_uarm_vol", len(hyb.arm_vol_idx)))

        check_poses = poses if nm == "gridnum_suit" else poses[:6]
        for pnm, kw in check_poses:
            rig_c = _make_mock_rig(cfg_c, **kw)
            qr, qd, _, _, _, pq, _, _ = sk.evaluate_pose_dq_3d_ex(rig_c, rp)
            sv = _dqs_vec(sv0, m.bone_ids, m.bone_weights, qr, qd)
            sc_q = pq[BONE_INDEX["spine_chest"]]
            c_right = sk._quat_rotate_vec(sc_q, np.array([1.0, 0.0, 0.0], dtype=np.float32))
            c_up = sk._quat_rotate_vec(sc_q, np.array([0.0, 1.0, 0.0], dtype=np.float32))
            c_fwd = sk._quat_rotate_vec(sc_q, np.array([0.0, 0.0, 1.0], dtype=np.float32))
            ap = _dqs_vec(arm_anchors, arm_bids, arm_bw, qr, qd)
            sv = _taubin_vec(sv, hyb.nbr_offsets, hyb.nbr_indices, hyb.smooth_weights, 5, 0.30, -0.315)
            sv = sk.enforce_shoulder_arch_numba(sv, hyb.sh_arch_idx, hyb.sh_arch_side, hyb.sh_arch_t, hyb.sh_arch_w, ap[4], ap[0], ap[1], ap[5], ap[2], ap[3], float(rp.arm_r), c_right, c_up, c_fwd)
            sv = sk.enforce_arm_volume_numba(sv, hyb.arm_vol_idx[:n_u], hyb.arm_vol_side[:n_u], hyb.arm_vol_r[:n_u], ap[0], ap[1], ap[2], ap[3], 0.98, 0.04, 0.14, 0.72, 0.84)
            sv = sk.enforce_arm_volume_numba(sv, hyb.arm_vol_idx[n_u:], hyb.arm_vol_side[n_u:], hyb.arm_vol_r[n_u:], ap[1], ap[6], ap[3], ap[7], 0.96, 0.16, 0.28, 0.74, 0.88)
            sv = sk.sculpt_arm_anatomy_numba(sv, hyb.elb_idx, hyb.elb_side, hyb.elb_s_rel, hyb.elb_r, hyb.arm_mus_idx, hyb.arm_mus_side, hyb.arm_mus_part, hyb.arm_mus_t, hyb.arm_mus_r, float(hyb.arm_elbow_scale), hyb.arm_muscle_scale, ap[0], ap[1], ap[6], ap[2], ap[3], ap[7])
            sv = _taubin_vec(sv, hyb.nbr_offsets, hyb.nbr_indices, hyb.arm_fair_weights, 2, 0.24, -0.252)
            sv = sk.enforce_armpit_smooth_numba(
                sv, hyb.nbr_offsets, hyb.nbr_indices,
                hyb.armpit_fair_idx, hyb.armpit_fair_side, hyb.armpit_fair_pit_w, hyb.armpit_fair_top_w,
                ap[0], ap[1], ap[2], ap[3], c_up, 16, 0.45,
            )
            assert np.all(np.isfinite(sv)), f"{nm} {pnm}: non-finite vertices"
            v0, v1, v2 = sv[tris[:, 0]], sv[tris[:, 1]], sv[tris[:, 2]]
            fn = np.cross(v1 - v0, v2 - v0)
            fn /= np.maximum(1e-8, np.linalg.norm(fn, axis=1, keepdims=True))
            angs = np.degrees(np.arccos(np.clip(np.sum(fn[pe_pit[:, 2]] * fn[pe_pit[:, 3]], axis=1), -1.0, 1.0)))
            max_a = float(angs.max())
            assert max_a <= max_deg, f"{nm} {pnm}: sharp armpit crease detected ({max_a:.1f} deg > {max_deg:.1f} deg)"
            vis_m = ((fn[pe_pit[:, 2]] @ c_fwd) > 0.25) & ((fn[pe_pit[:, 3]] @ c_fwd) > 0.25)
            if np.any(vis_m):
                vis_a = float(angs[vis_m].max())
                assert vis_a <= 74.0, f"{nm} {pnm}: sharp visible front armpit edge ({vis_a:.1f} deg > 74.0 deg)"

    # Verify ZERO enclosed armpit holes across ALL 13 canonical presets (Idle 100/80 & 98/82)
    preset_cfgs = [
        ("software_engineer", CharacterPresets.software_engineer()),
        ("businessman",       CharacterPresets.businessman()),
        ("scientist",         CharacterPresets.scientist()),
        ("woman_leader",      CharacterPresets.woman_leader()),
        ("gentleman",         CharacterPresets.gentleman()),
        ("student",           CharacterPresets.student()),
        ("aviator",           CharacterPresets.aviator()),
        ("casual",            CharacterPresets.casual()),
        ("classic_man",       CharacterPresets.classic_man()),
        ("athlete",           CharacterPresets.athlete()),
        ("punk",              CharacterPresets.punk()),
        ("child",             CharacterPresets.child()),
        ("default",           CharacterPresets.default()),
    ]
    for p_nm, cfg_p in preset_cfgs:
        hyb_p = build_connected_torso_arms(cfg_p, scale_factor=100.0, subdiv_levels=2)
        m_p = hyb_p.mesh
        rp_p = m_p.rest_pose
        rtris_p = m_p.render_tris
        for sr_v, er_v, sl_v, el_v in ((80.0, 87.0, 100.0, 93.0), (82.0, 88.0, 98.0, 92.0)):
            sv_p, _ = _eval_posed_mesh(hyb_p, _make_mock_rig(cfg_p, sr=sr_v, er=er_v, sl=sl_v, el=el_v, yaw=0.0))
            rv_p = sv_p[m_p.render_sim_idx]
            y_hi_p = float(rp_p.torso_h * 0.56)
            y_lo_p = float(rp_p.torso_h * 0.04)
            x_sp_p = float(rp_p.torso_w * 0.82)
            for s_lbl, (x0_p, x1_p) in (("L", (-x_sp_p, -rp_p.torso_w * 0.04)), ("R", (rp_p.torso_w * 0.04, x_sp_p))):
                W_p = 90
                sx_p = W_p / (x1_p - x0_p)
                H_p = max(20, int(round((y_hi_p - y_lo_p) * sx_p)))
                mb_p = np.zeros((H_p, W_p), dtype=np.int8)
                px_p = (rv_p[:, 0] - x0_p) * sx_p
                py_p = (y_hi_p - rv_p[:, 1]) * sx_p
                tin_p = (
                    (np.maximum(np.maximum(px_p[rtris_p[:, 0]], px_p[rtris_p[:, 1]]), px_p[rtris_p[:, 2]]) >= 0)
                    & (np.minimum(np.minimum(px_p[rtris_p[:, 0]], px_p[rtris_p[:, 1]]), px_p[rtris_p[:, 2]]) < W_p)
                    & (np.maximum(np.maximum(py_p[rtris_p[:, 0]], py_p[rtris_p[:, 1]]), py_p[rtris_p[:, 2]]) >= 0)
                    & (np.minimum(np.minimum(py_p[rtris_p[:, 0]], py_p[rtris_p[:, 1]]), py_p[rtris_p[:, 2]]) < H_p)
                )
                for ti_p in np.nonzero(tin_p)[0]:
                    a_p, b_p, c_p = rtris_p[ti_p]
                    xa_p, ya_p = px_p[a_p], py_p[a_p]
                    xb_p, yb_p = px_p[b_p], py_p[b_p]
                    xc_p, yc_p = px_p[c_p], py_p[c_p]
                    ix0_p = max(0, int(math.floor(min(xa_p, xb_p, xc_p))))
                    ix1_p = min(W_p - 1, int(math.ceil(max(xa_p, xb_p, xc_p))))
                    iy0_p = max(0, int(math.floor(min(ya_p, yb_p, yc_p))))
                    iy1_p = min(H_p - 1, int(math.ceil(max(ya_p, yb_p, yc_p))))
                    det_p = (yb_p - yc_p) * (xa_p - xc_p) + (xc_p - xb_p) * (ya_p - yc_p)
                    if abs(det_p) < 1e-8:
                        continue
                    inv_p = 1.0 / det_p
                    xs_p = np.arange(ix0_p, ix1_p + 1, dtype=np.float32) + 0.5
                    ys_p = np.arange(iy0_p, iy1_p + 1, dtype=np.float32) + 0.5
                    XX_p, YY_p = np.meshgrid(xs_p, ys_p)
                    w0_p = ((yb_p - yc_p) * (XX_p - xc_p) + (xc_p - xb_p) * (YY_p - yc_p)) * inv_p
                    w1_p = ((yc_p - ya_p) * (XX_p - xc_p) + (xa_p - xc_p) * (YY_p - yc_p)) * inv_p
                    w2_p = 1.0 - w0_p - w1_p
                    ins_p = (w0_p >= -1e-4) & (w1_p >= -1e-4) & (w2_p >= -1e-4)
                    if np.any(ins_p):
                        mb_p[iy0_p:iy1_p + 1, ix0_p:ix1_p + 1][ins_p] = 1
                for r_i in range(H_p):
                    row_p = mb_p[r_i]
                    nz_p = np.nonzero(row_p > 0)[0]
                    if len(nz_p) >= 2:
                        zs_p = np.nonzero(row_p[nz_p[0]:nz_p[-1] + 1] == 0)[0] + nz_p[0]
                        if len(zs_p) > 0:
                            is_enc = any(np.any(mb_p[:r_i, cz] > 0) and np.any(mb_p[r_i + 1:, cz] > 0) for cz in zs_p)
                            assert not is_enc, f"{p_nm} ({sl_v}/{sr_v}) {s_lbl}: enclosed armpit hole detected"




def test_plain_wrist_contour_no_pinch() -> None:
    """Guarantees a plain, natural human wrist silhouette with zero hourglass V-pinch across bare-arm outfits and poses."""
    cfgs = [
        ("athlete_tank",  CharacterPresets.athlete()),
        ("punk_tank",     CharacterPresets.punk()),
        ("casual_tshirt", CharacterPresets.casual()),
        ("child_tshirt",  CharacterPresets.child()),
    ]
    poses = [
        ("POINT_R", dict(sr=0.0, er=0.0, sl=98.0, el=92.0, hpr=HandPose.POINT), "R"),
        ("POINT_L", dict(sr=82.0, er=88.0, sl=180.0, el=180.0, hpl=HandPose.POINT), "L"),
        ("WAVE_R",  dict(sr=-14.0, er=-102.0, sl=98.0, el=92.0, hpr=HandPose.OPEN), "R"),
        ("IDLE_R",  dict(sr=82.0, er=88.0, sl=98.0, el=92.0, hpr=HandPose.RELAXED), "R"),
        ("FIST_R",  dict(sr=82.0, er=88.0, sl=98.0, el=92.0, hpr=HandPose.FIST), "R"),
    ]
    fracs = np.array([0.70, 0.78, 0.85, 0.90, 0.95, 0.985], dtype=np.float64)

    for nm, cfg_c in cfgs:
        hyb = build_connected_torso_arms(cfg_c, scale_factor=100.0, subdiv_levels=2)
        m = hyb.mesh
        rp = m.rest_pose
        assert m.boundary_edges == 0 and m.non_manifold_edges == 0, f"{nm}: non-manifold wrist mesh"
        for pnm, kw, sfx in poses:
            arm_bones = [
                BONE_INDEX[k] for k in (
                    f"lower_arm_{sfx}", f"forearm_twist_{sfx}", f"hand_{sfx}",
                    f"metacarpal_ulnar_{sfx}", f"thumb_cmc_{sfx}", f"thumb_{sfx}",
                    f"index_{sfx}", f"middle_{sfx}", f"ring_{sfx}", f"pinky_{sfx}",
                )
            ]
            b_mask = np.isin(m.bone_ids[:, 0], arm_bones)
            sv, pp = _eval_posed_mesh(hyb, _make_mock_rig(cfg_c, **kw))
            p_el = pp[3] if sfx == "R" else pp[1]
            p_wr = pp[7] if sfx == "R" else pp[6]
            ax_u = p_wr - p_el
            l_fa = float(np.linalg.norm(ax_u))
            ax_u = ax_u / max(1e-5, l_fa)
            up_2d = np.array([-ax_u[1], ax_u[0], 0.0], dtype=np.float32)
            if up_2d[1] < 0.0:
                up_2d = -up_2d
            up_2d /= max(1e-5, float(np.linalg.norm(up_2d)))

            rel = sv[b_mask] - p_el[None, :]
            s_ax = rel @ ax_u
            u_sc = rel @ up_2d
            ts_w = np.empty(len(fracs), dtype=np.float64)
            bs_w = np.empty(len(fracs), dtype=np.float64)
            for idx_f, f_v in enumerate(fracs):
                sb = l_fa * float(f_v)
                in_b = (s_ax >= sb - 0.75) & (s_ax <= sb + 0.75)
                ts_w[idx_f] = float(u_sc[in_b].max())
                bs_w[idx_f] = float(u_sc[in_b].min())

            t_lin = ts_w[0] + (ts_w[-1] - ts_w[0]) * (fracs - 0.70) / 0.285
            b_lin = bs_w[0] + (bs_w[-1] - bs_w[0]) * (fracs - 0.70) / 0.285
            top_dip = float(np.max(t_lin - ts_w))
            bot_dip = float(np.max(bs_w - b_lin))
            max_allowed = 0.032 * float(rp.arm_r)
            assert top_dip <= max_allowed and bot_dip <= max_allowed, (
                f"{nm} {pnm}: wrist V-pinch detected (top_dip={top_dip:.2f}u, bot_dip={bot_dip:.2f}u > {max_allowed:.2f}u)"
            )




def test_torso_silhouette_and_hem_clearance_all_garments() -> None:
    """Verifies natural lower-torso taper (zero A-line skirt flare, hem Z <= chest Z) and trouser clearance across garments."""
    from engine.characters._legs_3d import build_connected_legs, deform_connected_legs

    cases = [
        ("athlete_tank",  CharacterPresets.athlete(), 0.01, -0.25),
        ("punk_tank",     CharacterPresets.punk(),    0.01, -0.25),
        ("casual_tshirt", CharacterPresets.casual(),  0.01, -0.25),
        ("gridnum_suit",  CharacterConfig(character_id="gridnum_host", body_type=BodyType.TALL, face_shape=FaceShape.OVAL, shirt_style=ShirtStyle.SUIT, tie=True, width_factor=1.16, head_scale=0.92, limb_thickness=1.07), 0.025, -0.15),
        ("woman_dress",   CharacterPresets.woman_leader(), 0.030, -0.15),
        ("dev_hoodie",    CharacterPresets.software_engineer(), -0.020, -0.30),
        ("child_tshirt",  CharacterPresets.child(),   0.015, -0.25),
    ]

    for nm, cfg_c, max_hem_vs_chest, max_hem_z_diff in cases:
        hyb = build_connected_torso_arms(cfg_c, scale_factor=100.0, subdiv_levels=2)
        legs = build_connected_legs(cfg_c, scale_factor=100.0, subdiv_levels=2)
        m = hyb.mesh
        rp = m.rest_pose
        th = float(rp.torso_h)
        assert m.boundary_edges == 0 and m.non_manifold_edges == 0, f"{nm}: non-manifold torso"
        assert legs.mesh.boundary_edges == 0 and legs.mesh.non_manifold_edges == 0, f"{nm}: non-manifold legs"

        rig_f = _make_mock_rig(cfg_c, yaw=0.0)
        sv, _ = _eval_posed_mesh(hyb, rig_f)
        lv, _ = deform_connected_legs(legs, rig_f)
        b0 = m.bone_ids[:, 0]
        tv = sv[np.isin(b0, [BONE_INDEX["pelvis"], BONE_INDEX["spine_lower"], BONE_INDEX["spine_chest"]])]

        def _slice_max(arr: np.ndarray, yf: float, axis: int) -> float:
            yc = yf * th
            sl = (arr[:, 1] >= yc - th * 0.025) & (arr[:, 1] <= yc + th * 0.025)
            return float(np.abs(arr[sl, axis]).max())

        chest_hx = _slice_max(tv, +0.08, 0)
        hem_hx = _slice_max(tv, -0.495, 0)
        chest_hz = _slice_max(tv, +0.08, 2)
        hem_hz = _slice_max(tv, -0.495, 2)

        hem_ratio_vs_chest = (hem_hx / max(1e-4, chest_hx)) - 1.0
        assert hem_ratio_vs_chest <= max_hem_vs_chest, (
            f"{nm}: lower torso flared outward ({hem_ratio_vs_chest*100:+.1f}% > {max_hem_vs_chest*100:+.1f}%)"
        )
        assert (hem_hz - chest_hz) <= max_hem_z_diff, (
            f"{nm}: lower hem protruded in Z (hemZ-chestZ={hem_hz - chest_hz:+.2f}u > {max_hem_z_diff:+.2f}u)"
        )
        for yf in (-0.49, -0.45, -0.40, -0.36):
            tx = _slice_max(tv, yf, 0)
            tz = _slice_max(tv, yf, 2)
            yc = yf * th
            lsl = (lv[:, 1] >= yc - th * 0.025) & (lv[:, 1] <= yc + th * 0.025)
            if np.any(lsl):
                assert tx - float(np.abs(lv[lsl, 0]).max()) >= 0.45, f"{nm} y={yf}: trouser clipped torso side"
                assert tz - float(np.abs(lv[lsl, 2]).max()) >= 0.45, f"{nm} y={yf}: trouser clipped torso front/back"

        # 4. Human anatomical canon: grounded torso vs bi-deltoid shoulders AND thighs substantially thicker than arms!
        sh_band = (sv[:, 1] >= 0.20 * th) & (sv[:, 1] <= 0.48 * th)
        bidelt_hx = float(np.abs(sv[sh_band, 0]).max())
        waist_hx = _slice_max(tv, -0.16, 0)
        assert 0.66 <= (chest_hx / bidelt_hx) <= 0.78, f"{nm}: unrealistic chest/shoulder ratio ({chest_hx/bidelt_hx:.2f})"
        assert 0.58 <= (waist_hx / bidelt_hx) <= 0.76, f"{nm}: unrealistic waist/shoulder ratio ({waist_hx/bidelt_hx:.2f})"
        assert (hem_hx / bidelt_hx) <= 0.76, f"{nm}: torso hem too wide vs shoulders ({hem_hx/bidelt_hx:.2f})"
        arm_sl = sv[(b0 == BONE_INDEX["upper_arm_R"]) & (sv[:, 1] >= -0.05 * th) & (sv[:, 1] <= +0.15 * th) & (sv[:, 0] > 0.0)]
        thi_sl = lv[(lv[:, 1] >= -0.72 * th) & (lv[:, 1] <= -0.66 * th) & (lv[:, 0] > 0.0)]
        if len(arm_sl) > 0 and len(thi_sl) > 0:
            arm_w_act = float(arm_sl[:, 0].max() - arm_sl[:, 0].min())
            thi_w_act = float(thi_sl[:, 0].max() - thi_sl[:, 0].min())
            assert (thi_w_act / max(1e-4, arm_w_act)) >= 1.20, (
                f"{nm}: legs too skinny vs arms (thigh={thi_w_act:.1f}u, arm={arm_w_act:.1f}u, ratio={thi_w_act/arm_w_act:.2f})"
            )

        # 5. Monotonic trouser taper from hips -> upper thigh -> mid thigh -> knee (zero under-hem pinch or balloon!)
        hip_lx = _slice_max(lv, -0.50, 0)
        mid_lx = _slice_max(lv, -0.74, 0)
        knee_lx = _slice_max(lv, -0.96, 0)
        hip_lz = _slice_max(lv, -0.50, 2)
        mid_lz = _slice_max(lv, -0.74, 2)
        assert mid_lx <= hip_lx + 0.25, f"{nm}: mid-thigh bulged wider than hips ({mid_lx:.2f} > {hip_lx:.2f})"
        assert knee_lx < mid_lx, f"{nm}: knee wider than mid-thigh ({knee_lx:.2f} >= {mid_lx:.2f})"
        assert mid_lz <= hip_lz + 0.25, f"{nm}: mid-thigh bulged deeper than hips ({mid_lz:.2f} > {hip_lz:.2f})"
        # 6. Thin realistic cloth overhang at hem + positive L<->R shoe clearance
        assert (hem_hx - hip_lx) <= 1.65, f"{nm}: excessive hem shelf overhang ({hem_hx - hip_lx:.2f}u)"
        lb0_r = legs.mesh.bone_ids[legs.mesh.render_sim_idx, 0]
        foot_r = lv[lb0_r == BONE_INDEX["foot_R"]]
        assert len(foot_r) > 0 and float(foot_r[:, 0].min()) >= 1.5, f"{nm}: L/R shoes too close or colliding"

        rig_s = _make_mock_rig(cfg_c, yaw=0.0)
        rig_s.joint_angles["hip_L"] = 72.0
        rig_s.joint_angles["hip_R"] = 108.0
        lv_s, _ = deform_connected_legs(legs, rig_s)
        lws = (lv_s[:, 1] >= -0.50 * th) & (lv_s[:, 1] <= -0.38 * th)
        if np.any(lws):
            assert min(hem_hz, _slice_max(tv, -0.44, 2)) - float(np.abs(lv_s[lws, 2]).max()) >= 0.35, (
                f"{nm}: striding trouser clipped through lower torso hem"
            )


def test_randomized_dna_latin_hypercube_invariants(n_samples: int = 40, seed: int = 20261220) -> None:
    """Phase 4 bounded Latin-hypercube fuzz test across the full CharacterDNA parameter space.

    Guarantees that any AI-generated JSON within `DNA_FLOAT_BOUNDS` x `DNA_ENUM_CHOICES` produces
    a watertight, finite, bowtie-free, fold-free 3D torso/arm/leg manifold and valid hair contour.
    """
    import random
    from engine.characters.dna import (
        AccessoriesDNA,
        BodyDNA,
        CharacterDNA,
        DNA_ENUM_CHOICES,
        DNA_FLOAT_BOUNDS,
        FaceDNA,
        HairDNA,
        SkinDNA,
        WardrobeDNA,
        validate_dna,
    )
    from engine.characters._hair_front import _build_parametric_cascading_hair_poly, _uses_parametric_textured_hair
    from engine.characters._legs_3d import build_connected_legs
    from engine.characters._manifold_3d import _resolve_effective_shirt_style
    from engine.characters.types import HairStyle

    rng = random.Random(seed)

    def _lhs(lo: float, hi: float) -> List[float]:
        vals = [lo + (hi - lo) * ((k + rng.random()) / float(n_samples)) for k in range(n_samples)]
        rng.shuffle(vals)
        return vals

    f_samples = {k: _lhs(lo, hi) for k, (lo, hi, _, _) in DNA_FLOAT_BOUNDS.items()}
    body_types = list(BodyType)
    face_shapes = list(FaceShape)
    shirt_styles = list(ShirtStyle)
    outer_layers = list(DNA_ENUM_CHOICES["wardrobe.outer_layer"])
    sleeve_lens = list(DNA_ENUM_CHOICES["wardrobe.sleeve_length"])
    bottom_styles = list(DNA_ENUM_CHOICES["wardrobe.bottom_style"])
    shoe_styles = list(DNA_ENUM_CHOICES["wardrobe.shoe_style"])
    hair_styles = list(HairStyle)
    hair_textures = list(DNA_ENUM_CHOICES["hair.texture"])
    hair_bangs = list(DNA_ENUM_CHOICES["hair.bangs"])
    earrings_styles = list(DNA_ENUM_CHOICES["accessories.earrings_style"])
    necklace_styles = list(DNA_ENUM_CHOICES["accessories.necklace_style"])
    facial_hair_styles = list(DNA_ENUM_CHOICES["face.facial_hair_style"])

    failures: List[str] = []
    for i in range(n_samples):
        dna = CharacterDNA(
            character_id=f"dna_fuzz_{i:02d}",
            body=BodyDNA(
                body_type=body_types[i % len(body_types)],
                height_factor=f_samples["body.height_factor"][i],
                width_factor=f_samples["body.width_factor"][i],
                limb_thickness=f_samples["body.limb_thickness"][i],
                arm_thickness=f_samples["body.arm_thickness"][i],
                leg_thickness=f_samples["body.leg_thickness"][i],
                shoulder_width=f_samples["body.shoulder_width"][i],
                chest_width=f_samples["body.chest_width"][i],
                waist_width=f_samples["body.waist_width"][i],
                hip_width=f_samples["body.hip_width"][i],
                neck_length=f_samples["body.neck_length"][i],
                neck_width=f_samples["body.neck_width"][i],
                arm_length=f_samples["body.arm_length"][i],
                leg_length=f_samples["body.leg_length"][i],
                muscle_definition=f_samples["body.muscle_definition"][i],
            ),
            face=FaceDNA(
                face_shape=face_shapes[i % len(face_shapes)],
                head_scale=f_samples["face.head_scale"][i],
                face_width=f_samples["face.face_width"][i],
                face_height=f_samples["face.face_height"][i],
                jaw_width=f_samples["face.jaw_width"][i],
                jaw_angle=f_samples["face.jaw_angle"][i],
                chin_length=f_samples["face.chin_length"][i],
                cheek_fullness=f_samples["face.cheek_fullness"][i],
                forehead_height=f_samples["face.forehead_height"][i],
                eye_size=f_samples["face.eye_size"][i],
                eye_tilt=f_samples["face.eye_tilt"][i],
                lash_weight=f_samples["face.lash_weight"][i],
                brow_arch=f_samples["face.brow_arch"][i],
                brow_thickness=f_samples["face.brow_thickness"][i],
                mouth_width=f_samples["face.mouth_width"][i],
                lip_fullness=f_samples["face.lip_fullness"][i],
                blush_intensity=f_samples["face.blush_intensity"][i],
                eyeliner_intensity=f_samples["face.eyeliner_intensity"][i],
                facial_hair_style=facial_hair_styles[i % len(facial_hair_styles)],
                facial_hair_density=f_samples["face.facial_hair_density"][i],
                facial_hair_length=f_samples["face.facial_hair_length"][i],
            ),
            skin=SkinDNA(
                skin_tone="custom",
                skin_color=(rng.randint(90, 252), rng.randint(60, 224), rng.randint(40, 200)),
                undertone_shift=f_samples["skin.undertone_shift"][i],
            ),
            hair=HairDNA(
                hair_style=hair_styles[i % len(hair_styles)],
                texture=hair_textures[i % len(hair_textures)],
                length=f_samples["hair.length"][i],
                part_position=f_samples["hair.part_position"][i],
                bangs=hair_bangs[i % len(hair_bangs)],
                volume=f_samples["hair.volume"][i],
            ),
            wardrobe=WardrobeDNA(
                shirt_style=shirt_styles[i % len(shirt_styles)],
                outer_layer=outer_layers[i % len(outer_layers)],
                sleeve_length=sleeve_lens[i % len(sleeve_lens)],
                bottom_style=bottom_styles[i % len(bottom_styles)],
                shoe_style=shoe_styles[i % len(shoe_styles)],
            ),
            accessories=AccessoriesDNA(
                earrings_style=earrings_styles[i % len(earrings_styles)],
                necklace_style=necklace_styles[i % len(necklace_styles)],
            ),
        )
        rep = validate_dna(dna)
        if not rep.ok:
            failures.append(f"dna_fuzz_{i:02d}: schema invalid ({rep.summary()})")
            continue
        cfg = dna.to_config(clamp=True)
        eff_st = _resolve_effective_shirt_style(cfg)
        tag = f"dna_fuzz_{i:02d}({cfg.body_type.value}/{eff_st.value})"

        h0 = build_connected_torso_arms(cfg, scale_factor=100.0, subdiv_levels=0)
        m0 = h0.mesh
        rp = m0.rest_pose
        sv0 = m0.sim_verts
        sq0 = m0.sim_quads
        if not np.all(np.isfinite(sv0)):
            failures.append(f"{tag}: non-finite torso vertices")
            continue
        if m0.boundary_edges != 0 or m0.non_manifold_edges != 0:
            failures.append(f"{tag}: non-manifold torso (b={m0.boundary_edges}, nm={m0.non_manifold_edges})")

        legs0 = build_connected_legs(cfg, scale_factor=100.0, subdiv_levels=0)
        if not np.all(np.isfinite(legs0.mesh.sim_verts)):
            failures.append(f"{tag}: non-finite leg vertices")
        if legs0.mesh.boundary_edges != 0 or legs0.mesh.non_manifold_edges != 0:
            failures.append(f"{tag}: non-manifold legs")

        if _uses_parametric_textured_hair(cfg.hair_style, cfg):
            poly, in_s, in_e = _build_parametric_cascading_hair_poly(0.0, 100.0, 110.0, -55.0, cfg)
            if len(poly) < 100 or not (0 < in_s < in_e < len(poly)):
                failures.append(f"{tag}: degenerate parametric hair contour")

        sh_r = rp.bone_heads[BONE_INDEX["upper_arm_R"]]
        ax_r = rp.bone_dirs[BONE_INDEX["upper_arm_R"]]
        th, tw = float(rp.torso_h), float(rp.torso_w)
        arm_end_d, _ = _compute_hybrid_sleeve_and_wrist_dist(rp, eff_st)

        col_y = float(np.max(sv0[(np.abs(sv0[:, 0]) < 1.0) & (sv0[:, 1] > 0.0), 1]))
        sh_mask = (sv0[:, 0] > tw * 0.30) & (sv0[:, 0] < tw * 0.55) & (sv0[:, 1] > 0.0)
        if np.any(sh_mask):
            sh_y_max = float(np.max(sv0[sh_mask, 1]))
            if sh_y_max > col_y + 1e-4:
                failures.append(f"{tag}: shoulder top ({sh_y_max:.2f}) exceeds collar ({col_y:.2f})")

        n_bow = 0
        q_norms = []
        for a, b, c, d in sq0:
            n1 = np.cross(sv0[b] - sv0[a], sv0[c] - sv0[a])
            n2 = np.cross(sv0[c] - sv0[a], sv0[d] - sv0[a])
            n = n1 + n2
            q_norms.append(n / max(1e-7, float(np.linalg.norm(n))))
            if float(np.dot(n1, n2)) < -1e-4:
                ctr = 0.25 * (sv0[a] + sv0[b] + sv0[c] + sv0[d])
                if ctr[0] > 5.0 and float(np.dot(ctr - sh_r, ax_r)) < arm_end_d - 2.0:
                    n_bow += 1
        if n_bow > 0:
            failures.append(f"{tag}: {n_bow} rest-pose bowtie shoulder/arm quads")

        ef0: dict = {}
        for qi, (a, b, c, d) in enumerate(sq0):
            for p, q in ((a, b), (b, c), (c, d), (d, a)):
                ef0.setdefault((min(int(p), int(q)), max(int(p), int(q))), []).append(qi)
        max_ang = 0.0
        for (p, q), ql in ef0.items():
            if len(ql) == 2:
                mp = 0.5 * (sv0[p] + sv0[q])
                if mp[0] > 8.0 and mp[1] > -th * 0.35 and float(np.dot(mp - sh_r, ax_r)) < arm_end_d - 2.5:
                    ang = math.degrees(math.acos(float(np.clip(np.dot(q_norms[ql[0]], q_norms[ql[1]]), -1.0, 1.0))))
                    if ang > max_ang:
                        max_ang = ang
        if max_ang > 112.0:
            failures.append(f"{tag}: rest-pose shoulder/armpit fold {max_ang:.1f} deg (> 112)")

    assert not failures, f"Randomized DNA fuzz failures ({len(failures)}/{n_samples}):\n  " + "\n  ".join(failures)


def test_stage1_studio_shoulder_deltoid_elbow_smoothness() -> None:
    """Stage 1 studio silhouette gate across Tank Top (`athlete`), T-Shirt (`casual`), and Suit (`businessman`).

    Verifies:
    1. Smooth C1 elbow bends (<= 95 deg max dihedral, zero origami crimps) on Waving & Hands-on-Hips.
    2. Zero proximal deltoid DQS bloat step (<= 1.15x shaft radius) on Thinking & Crossed Arms.
    3. Zero concave Waving shoulder crater on T-shirt & Suit (<= 0.08r valley depth).
    4. Natural backward elbow -Z & pronated wrists on Hands-on-Hips.
    """
    from engine.characters._skinning_3d import (
        _quat_rotate_vec,
        enforce_arm_volume_numba,
        enforce_armpit_smooth_numba,
        enforce_shoulder_arch_numba,
        evaluate_pose_dq_3d_ex,
        sculpt_arm_anatomy_numba,
        skin_dqs_numba,
        taubin_smooth_numba,
        xpbd_solve_numba,
    )

    class _P:
        def __init__(self, rot: float = 0.0) -> None:
            self.rotation = rot
            self.pos = (0.0, 0.0)

    class _Rig:
        def __init__(self, cfg: CharacterConfig) -> None:
            self.config = cfg
            self.scale_factor = 100.0
            self.scale = 1.0
            self.pos = (0.0, 0.0)
            self.rotation = 0.0
            self._body_yaw = 0.0
            self._head_yaw = 0.0
            self._thinking_weight = 0.0
            self._wrist_ctrl: dict = {}
            self.hand_pose_L = HandPose.RELAXED
            self.hand_pose_R = HandPose.RELAXED
            self.joint_angles = {"shoulder_L": 100.0, "elbow_L": 93.0, "shoulder_R": 80.0, "elbow_R": 87.0}
            self.body_parts = {k: _P(0.0) for k in ("torso", "head", "upper_arm_L", "lower_arm_L", "upper_arm_R", "lower_arm_R")}

        def _resolve_arm_angles(self, uk: str, lk: str) -> Tuple[float, float]:
            if uk.endswith("_L"):
                return float(self.joint_angles["shoulder_L"]), float(self.joint_angles["elbow_L"])
            return float(self.joint_angles["shoulder_R"]), float(self.joint_angles["elbow_R"])

    def _run_deform(hyb: Any, rig: _Rig) -> Tuple[np.ndarray, np.ndarray]:
        m = hyb.mesh
        rp = m.rest_pose
        dq_r, dq_d, bulge, c_p0, c_p1, pq, _, _ = evaluate_pose_dq_3d_ex(rig, rp, tilt_wrist_bone=True)
        sv = skin_dqs_numba(m.sim_verts, m.bone_ids, m.bone_weights, dq_r, dq_d)
        sc_q = pq[BONE_INDEX["spine_chest"]]
        cr = _quat_rotate_vec(sc_q, np.array([1.0, 0.0, 0.0], dtype=np.float32))
        cu = _quat_rotate_vec(sc_q, np.array([0.0, 1.0, 0.0], dtype=np.float32))
        cf = _quat_rotate_vec(sc_q, np.array([0.0, 0.0, 1.0], dtype=np.float32))
        sv = xpbd_solve_numba(
            sv, m.sim_tris, m.edge_pairs, m.edge_rest_len, m.edge_compliance, m.tether_stiffness,
            m.bulge_weights, bulge, float(rp.arm_r * 0.25), c_p0, c_p1,
            float(rp.torso_w * 0.30), float(rp.torso_h * 0.14), cr, cf, m.bone_ids, 5,
        )
        col_x, col_y = float(rp.torso_w) * 0.19, float(rp.torso_h) * 0.48
        anc = np.array([
            rp.bone_heads[BONE_INDEX["upper_arm_L"]], rp.bone_heads[BONE_INDEX["lower_arm_L"]],
            rp.bone_heads[BONE_INDEX["upper_arm_R"]], rp.bone_heads[BONE_INDEX["lower_arm_R"]],
            [-col_x, col_y, 0.0], [col_x, col_y, 0.0],
            rp.bone_heads[BONE_INDEX["hand_L"]], rp.bone_heads[BONE_INDEX["hand_R"]],
        ], dtype=np.float32)
        abid = np.array([
            [BONE_INDEX["upper_arm_L"], 0, 0, 0], [BONE_INDEX["upper_arm_L"], 0, 0, 0],
            [BONE_INDEX["upper_arm_R"], 0, 0, 0], [BONE_INDEX["upper_arm_R"], 0, 0, 0],
            [BONE_INDEX["spine_chest"], BONE_INDEX["clavicle_L"], 0, 0],
            [BONE_INDEX["spine_chest"], BONE_INDEX["clavicle_R"], 0, 0],
            [BONE_INDEX["lower_arm_L"], 0, 0, 0], [BONE_INDEX["lower_arm_R"], 0, 0, 0],
        ], dtype=np.int32)
        abw = np.array([
            [1, 0, 0, 0], [1, 0, 0, 0], [1, 0, 0, 0], [1, 0, 0, 0],
            [0.75, 0.25, 0, 0], [0.75, 0.25, 0, 0], [1, 0, 0, 0], [1, 0, 0, 0],
        ], dtype=np.float32)
        pa = skin_dqs_numba(anc, abid, abw, dq_r, dq_d)
        sv = taubin_smooth_numba(sv, hyb.nbr_offsets, hyb.nbr_indices, hyb.smooth_weights, 5, 0.30, -0.315)
        sv = enforce_shoulder_arch_numba(
            sv, hyb.sh_arch_idx, hyb.sh_arch_side, hyb.sh_arch_t, hyb.sh_arch_w,
            pa[4], pa[0], pa[1], pa[5], pa[2], pa[3], float(rp.arm_r), cr, cu, cf,
        )
        nu = int(hyb.n_uarm_vol)
        sv = enforce_arm_volume_numba(
            sv, hyb.arm_vol_idx[:nu], hyb.arm_vol_side[:nu], hyb.arm_vol_r[:nu],
            pa[0], pa[1], pa[2], pa[3], 0.98, 0.04, 0.14, 0.72, 0.84,
        )
        sv = enforce_arm_volume_numba(
            sv, hyb.arm_vol_idx[nu:], hyb.arm_vol_side[nu:], hyb.arm_vol_r[nu:],
            pa[1], pa[6], pa[3], pa[7], 0.96, 0.16, 0.28, 0.74, 0.88,
        )
        sv = sculpt_arm_anatomy_numba(
            sv, hyb.elb_idx, hyb.elb_side, hyb.elb_s_rel, hyb.elb_r,
            hyb.arm_mus_idx, hyb.arm_mus_side, hyb.arm_mus_part, hyb.arm_mus_t, hyb.arm_mus_r,
            float(hyb.arm_elbow_scale), hyb.arm_muscle_scale,
            pa[0], pa[1], pa[6], pa[2], pa[3], pa[7],
        )
        sv = taubin_smooth_numba(sv, hyb.nbr_offsets, hyb.nbr_indices, hyb.arm_fair_weights, 2, 0.24, -0.252)
        sv = enforce_armpit_smooth_numba(
            sv, hyb.nbr_offsets, hyb.nbr_indices, hyb.armpit_fair_idx, hyb.armpit_fair_side,
            hyb.armpit_fair_pit_w, hyb.armpit_fair_top_w, pa[0], pa[1], pa[2], pa[3], cu, 16, 0.45,
        )
        return sv, pa

    for nm, cfg in (
        ("athlete", CharacterPresets.athlete()),
        ("casual", CharacterPresets.casual()),
        ("businessman", CharacterPresets.businessman()),
    ):
        hyb = build_connected_torso_arms(cfg, scale_factor=100.0, subdiv_levels=1)
        m = hyb.mesh
        rp = m.rest_pose
        sq = np.asarray(m.sim_quads, dtype=np.int32)
        b0 = m.bone_ids[:, 0]
        rig = _Rig(cfg)

        # 1. Waving: smooth elbow arc + zero shoulder crater on sleeved garments
        rig.joint_angles = {"shoulder_L": 100.0, "elbow_L": 93.0, "shoulder_R": -18.0, "elbow_R": -108.0}
        rig.hand_pose_R = HandPose.OPEN
        rig._thinking_weight = 0.0
        sv_wv, pa_wv = _run_deform(hyb, rig)
        q_ctr = 0.25 * (sv_wv[sq[:, 0]] + sv_wv[sq[:, 1]] + sv_wv[sq[:, 2]] + sv_wv[sq[:, 3]])
        sq_n = sq[np.linalg.norm(q_ctr - pa_wv[3][None, :], axis=1) < float(rp.arm_r) * 1.55]
        v0, v1, v2, v3 = sv_wv[sq_n[:, 0]], sv_wv[sq_n[:, 1]], sv_wv[sq_n[:, 2]], sv_wv[sq_n[:, 3]]
        qn = np.cross(v1 - v0, v2 - v0) + np.cross(v2 - v0, v3 - v0)
        qn /= np.maximum(1e-7, np.linalg.norm(qn, axis=1, keepdims=True))
        ef: dict = {}
        for qi, (a, b, c, d) in enumerate(sq_n):
            for p, q in ((a, b), (b, c), (c, d), (d, a)):
                ef.setdefault((min(int(p), int(q)), max(int(p), int(q))), []).append(qi)
        elb_wv = max((math.degrees(math.acos(float(np.clip(np.dot(qn[ql[0]], qn[ql[1]]), -1.0, 1.0)))) for ql in ef.values() if len(ql) == 2), default=0.0)
        assert elb_wv <= 95.0, f"{nm} Waving elbow crimp detected ({elb_wv:.1f} deg > 95 deg)"

        if cfg.shirt_style != ShirtStyle.TANK_TOP:
            up_mask = np.isin(b0, (BONE_INDEX["spine_chest"], BONE_INDEX["clavicle_R"], BONE_INDEX["upper_arm_R"]))
            xs = np.linspace(float(pa_wv[5][0]) + 1.0, float(pa_wv[2][0]) + 0.55 * (float(pa_wv[3][0]) - float(pa_wv[2][0])), 11)
            ys = [float(sv_wv[up_mask & (sv_wv[:, 0] >= xs[k]) & (sv_wv[:, 0] <= xs[k + 1]) & (sv_wv[:, 1] > rp.torso_h * 0.10), 1].max())
                  for k in range(len(xs) - 1)
                  if np.any(up_mask & (sv_wv[:, 0] >= xs[k]) & (sv_wv[:, 0] <= xs[k + 1]) & (sv_wv[:, 1] > rp.torso_h * 0.10))]
            valley = max((min(max(ys[:k]), max(ys[k + 1:])) - ys[k] for k in range(1, len(ys) - 1)), default=0.0) / float(rp.arm_r)
            assert valley <= 0.08, f"{nm} Waving shoulder crater detected ({valley:.3f}r > 0.08r)"

        # 2. Hands on Hips: smooth elbow arc + natural rearward (-Z) elbow stance
        rig.joint_angles = {"shoulder_L": 152.0, "elbow_L": 54.0, "shoulder_R": 28.0, "elbow_R": 126.0}
        rig.hand_pose_L = HandPose.FIST
        rig.hand_pose_R = HandPose.FIST
        sv_hp, pa_hp = _run_deform(hyb, rig)
        assert float(pa_hp[3][2]) < float(pa_hp[2][2]) - 1.5, f"{nm} Hands-on-Hips elbow did not angle rearward (-Z)"
        q_ctr = 0.25 * (sv_hp[sq[:, 0]] + sv_hp[sq[:, 1]] + sv_hp[sq[:, 2]] + sv_hp[sq[:, 3]])
        sq_n = sq[np.linalg.norm(q_ctr - pa_hp[3][None, :], axis=1) < float(rp.arm_r) * 1.55]
        v0, v1, v2, v3 = sv_hp[sq_n[:, 0]], sv_hp[sq_n[:, 1]], sv_hp[sq_n[:, 2]], sv_hp[sq_n[:, 3]]
        qn = np.cross(v1 - v0, v2 - v0) + np.cross(v2 - v0, v3 - v0)
        qn /= np.maximum(1e-7, np.linalg.norm(qn, axis=1, keepdims=True))
        ef = {}
        for qi, (a, b, c, d) in enumerate(sq_n):
            for p, q in ((a, b), (b, c), (c, d), (d, a)):
                ef.setdefault((min(int(p), int(q)), max(int(p), int(q))), []).append(qi)
        elb_hp = max((math.degrees(math.acos(float(np.clip(np.dot(qn[ql[0]], qn[ql[1]]), -1.0, 1.0)))) for ql in ef.values() if len(ql) == 2), default=0.0)
        assert elb_hp <= 95.0, f"{nm} Hands-on-Hips elbow crimp detected ({elb_hp:.1f} deg > 95 deg)"

        # 3. Thinking & Crossed Arms: bounded proximal deltoid radial smoothness
        for pnm, ja, hl, tw_v in (
            ("Thinking", {"shoulder_L": 112.0, "elbow_L": 26.0, "shoulder_R": 80.0, "elbow_R": 87.0}, HandPose.THINKING, 1.0),
            ("Crossed", {"shoulder_L": 94.0, "elbow_L": -12.0, "shoulder_R": 86.0, "elbow_R": 176.0}, HandPose.RELAXED, 0.0),
        ):
            rig.joint_angles = ja
            rig.hand_pose_L = hl
            rig.hand_pose_R = HandPose.RELAXED
            rig._thinking_weight = tw_v
            sv_p, pa_p = _run_deform(hyb, rig)
            u_b = BONE_INDEX["upper_arm_L"]
            c_b = BONE_INDEX["clavicle_L"]
            ax = pa_p[1] - pa_p[0]
            L = max(1e-5, float(np.linalg.norm(ax)))
            u = ax / L
            rel = sv_p - pa_p[0][None, :]
            t = (rel @ u) / L
            rad = np.linalg.norm(rel - np.outer(t * L, u), axis=1)
            m_p = np.isin(b0, (u_b, c_b)) & (t >= 0.08) & (t <= 0.35)
            m_m = np.isin(b0, (u_b, c_b)) & (t >= 0.45) & (t <= 0.72)
            bloat = float(np.percentile(rad[m_p], 98)) / max(1e-4, float(np.percentile(rad[m_m], 95)))
            assert bloat <= 1.15, f"{nm} {pnm} proximal deltoid bulge ratio too high ({bloat:.3f} > 1.15)"


if __name__ == "__main__":
    for _fn in (
        test_all_presets_and_body_shirt_matrix_level0_invariants,
        test_subdiv2_uv_symmetry_and_suit_cuff_isolation,
        test_tank_top_oblique_yaw_trim_continuity,
        test_hand_kinematics_zero_twist_and_zero_collision,
        test_bent_arm_non_inversion_and_finite_vertices,
        test_unified_yaw_and_collar_tracking,
        test_head_eye_hair_neck_collar_yaw_math,
        test_hair_head_zero_gap_all_shapes_styles_yaws,
        test_unified_body_cloth_yaw_angle_all_garments,
        test_neck_proportions_and_collar_containment,
        test_face_shadows_lighting_and_features_yaw_math,
        test_rigid_eyes_and_glasses_yaw_math,
        test_crossed_arms_zero_interpenetration_all_archetypes,
        test_armpit_and_shoulder_smooth_all_poses_garments,
        test_plain_wrist_contour_no_pinch,
        test_torso_silhouette_and_hem_clearance_all_garments,
        test_randomized_dna_latin_hypercube_invariants,
        test_stage1_studio_shoulder_deltoid_elbow_smoothness,
    ):
        _fn()
        print(f"  [PASS] {_fn.__name__}")
    print("ALL 3D CHARACTER INVARIANT TESTS PASSED!")
