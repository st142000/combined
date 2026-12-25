"""
Unit & Mathematical Invariant Suite for Phase-1 Canonical Bare Anatomical 3D Body (`_body_3d.py`).
"""

from collections import Counter
import os
import sys
from types import SimpleNamespace
from typing import Dict

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from engine.characters.three_d.body import (
    build_bare_anatomical_body,
    deform_bare_body_3d,
    eval_body_sdf_and_normal_numba,
)
from engine.characters.three_d.manifold import BONE_INDEX
from engine.characters.three_d.skinning import _quat_rotate_vec
from engine.characters.config import CharacterConfig
from engine.characters.presets import CharacterPresets
from engine.characters.types import BodyType, FaceShape, HandPose


def _mock_rig(cfg: CharacterConfig, sl: float = 100.0, el: float = 93.0, sr: float = 80.0, er: float = 87.0, hpl: HandPose = HandPose.RELAXED, hpr: HandPose = HandPose.RELAXED, think_w: float = 0.0, yaw: float = 0.0) -> SimpleNamespace:
    r = SimpleNamespace()
    r.config = cfg
    r.rotation = 0.0
    r._body_yaw = yaw
    r.joint_angles = {"spine": 0.0, "pelvis": 0.0}
    r.hand_pose_L = hpl
    r.hand_pose_R = hpr
    r.hand_open_L = None
    r.hand_open_R = None
    r._hand_blend_L = None
    r._hand_blend_R = None
    r._thinking_blend = think_w
    r._talk_wrist_offsets = {}
    r._wrist_ctrl = {}
    r._arm_ik = {}
    r._arm_angles = {"L": (sl, el), "R": (sr, er)}
    r._resolved_leg_angles = {"L": (90.0, 90.0), "R": (90.0, 90.0)}
    r._resolved_foot_angles = {"L": None, "R": None}
    r.body_parts = {"upper_arm_L": object(), "lower_arm_L": object(), "upper_arm_R": object(), "lower_arm_R": object()}
    r._resolve_arm_angles = lambda uk, lk: r._arm_angles["L"] if uk.endswith("_L") else r._arm_angles["R"]
    r._effective_body_yaw = lambda: yaw
    r._is_back_view = lambda: False
    return r


def test_bare_body_level0_closed_oriented_manifold_and_harmonic_weights() -> None:
    """All archetypes produce 0 boundary edges, 0 non-manifold edges, 0 orientation flips, and exact harmonic weights."""
    archetypes: Dict[str, CharacterConfig] = {
        "casual":       CharacterPresets.casual(),
        "athlete":      CharacterPresets.athlete(),
        "businessman":  CharacterPresets.businessman(),
        "woman_leader": CharacterPresets.woman_leader(),
        "child":        CharacterPresets.child(),
        "stocky_ext":   CharacterConfig(character_id="s_ext", body_type=BodyType.STOCKY, face_shape=FaceShape.SQUARE, width_factor=1.22, limb_thickness=1.32, arm_thickness=1.18),
        "slim_ext":     CharacterConfig(character_id="sl_ext", body_type=BodyType.SLIM, face_shape=FaceShape.OVAL, width_factor=0.80, arm_thickness=0.82),
    }
    for nm, cfg in archetypes.items():
        b0 = build_bare_anatomical_body(cfg, scale_factor=100.0, subdiv_levels=0)
        m0 = b0.mesh
        assert m0.boundary_edges == 0, f"{nm}: boundary_edges={m0.boundary_edges}"
        assert m0.non_manifold_edges == 0, f"{nm}: non_manifold_edges={m0.non_manifold_edges}"
        assert np.all(np.isfinite(m0.sim_verts)), f"{nm}: non-finite rest verts"

        dir_e: Counter = Counter()
        for a, b, c, d in m0.sim_quads:
            for u, v in ((int(a), int(b)), (int(b), int(c)), (int(c), int(d)), (int(d), int(a))):
                dir_e[(u, v)] += 1
        assert all(cnt == 1 for cnt in dir_e.values()), f"{nm}: inconsistent quad orientation"

        v0, v1, v2 = m0.sim_verts[m0.sim_tris[:, 0]], m0.sim_verts[m0.sim_tris[:, 1]], m0.sim_verts[m0.sim_tris[:, 2]]
        signed_vol = float(np.sum(np.einsum("ij,ij->i", v0, np.cross(v1, v2))) / 6.0)
        assert signed_vol > 0.0, f"{nm}: inverted volume {signed_vol}"

        # Zero bowties anywhere on torso, shoulders, upper arms, elbows, or forearms (regions 0, 1, 2)
        sv0 = m0.sim_verts
        for qi, (a, b, c, d) in enumerate(m0.sim_quads):
            if int(b0.body_region_id[a]) in (0, 1, 2):
                n1 = np.cross(sv0[b] - sv0[a], sv0[c] - sv0[a])
                n2 = np.cross(sv0[c] - sv0[a], sv0[d] - sv0[a])
                assert float(np.dot(n1, n2)) >= -1e-4, f"{nm}: bowtie quad {qi} in region {int(b0.body_region_id[a])}"

        w_sum = np.sum(m0.bone_weights, axis=1)
        assert float(np.min(m0.bone_weights)) >= -1e-6, f"{nm}: negative harmonic weight"
        assert float(np.max(np.abs(w_sum - 1.0))) < 1e-4, f"{nm}: harmonic weight sum drift"


def test_bare_body_subdiv2_multipose_armpit_smoothness_and_sdf() -> None:
    """Subdiv=2 bare body stays kink-free across all 8 canonical poses and has a consistent outward SDF."""
    cfg = CharacterPresets.casual()
    body = build_bare_anatomical_body(cfg, scale_factor=100.0, subdiv_levels=2)
    m = body.mesh
    rp = m.rest_pose
    tris = m.sim_tris
    sv0 = m.sim_verts
    assert m.boundary_edges == 0 and m.non_manifold_edges == 0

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

    poses = (
        ("Idle",     dict(sl=100.0, el=93.0, sr=80.0, er=87.0)),
        ("Explain",  dict(sl=128.0, el=22.0, sr=52.0, er=158.0, hpl=HandPose.OPEN, hpr=HandPose.OPEN)),
        ("Point_R",  dict(sl=100.0, el=93.0, sr=0.0,  er=0.0,  hpr=HandPose.POINT)),
        ("Hips",     dict(sl=152.0, el=54.0, sr=28.0, er=126.0, hpl=HandPose.FIST, hpr=HandPose.FIST)),
        ("Thinking", dict(sl=112.0, el=26.0, sr=80.0, er=87.0, hpl=HandPose.THINKING, think_w=1.0)),
        ("Wave_R",   dict(sl=100.0, el=93.0, sr=-18.0, er=-108.0, hpr=HandPose.OPEN)),
        ("Over_R",   dict(sl=100.0, el=93.0, sr=-60.0, er=-70.0)),
        ("Crossed",  dict(sl=94.0,  el=-12.0, sr=86.0, er=176.0)),
    )
    for pnm, kw in poses:
        rig = _mock_rig(cfg, **kw)
        sv, pa, _, _, pq, _, _ = deform_bare_body_3d(body, rig, tilt_wrist_bone=True, apply_hand_psd=True)
        assert np.all(np.isfinite(sv)), f"{pnm}: non-finite deformed vertices"
        v0, v1, v2 = sv[tris[:, 0]], sv[tris[:, 1]], sv[tris[:, 2]]
        fn = np.cross(v1 - v0, v2 - v0)
        fn /= np.maximum(1e-8, np.linalg.norm(fn, axis=1, keepdims=True))
        angs = np.degrees(np.arccos(np.clip(np.sum(fn[pe_pit[:, 2]] * fn[pe_pit[:, 3]], axis=1), -1.0, 1.0)))
        max_a = float(angs.max())
        assert max_a <= 82.0, f"{pnm}: bare armpit crease too sharp ({max_a:.1f} deg > 82)"

    # Verify analytic SDF sign & unit outward normal on Idle (unobstructed chest)
    rig_idle = _mock_rig(cfg, sl=100.0, el=93.0, sr=80.0, er=87.0)
    _, pa, _, _, pq, _, _ = deform_bare_body_3d(body, rig_idle, tilt_wrist_bone=True, apply_hand_psd=False)
    sc_q = pq[BONE_INDEX["spine_chest"]]
    cr = _quat_rotate_vec(sc_q, np.array([1.0, 0.0, 0.0], dtype=np.float32))
    cu = _quat_rotate_vec(sc_q, np.array([0.0, 1.0, 0.0], dtype=np.float32))
    cf = _quat_rotate_vec(sc_q, np.array([0.0, 0.0, 1.0], dtype=np.float32))
    t0 = np.zeros(3, dtype=np.float32)
    phi_in, _, _, _ = eval_body_sdf_and_normal_numba(
        0.0, 0.0, 0.0, t0, cr, cu, cf, body.sdf_torso_center_y, body.sdf_torso_radii,
        pa[0], pa[1], pa[6], pa[2], pa[3], pa[7], body.sdf_arm_r, body.sdf_wrist_r,
    )
    phi_out, nx, ny, nz = eval_body_sdf_and_normal_numba(
        0.0, 0.0, 40.0, t0, cr, cu, cf, body.sdf_torso_center_y, body.sdf_torso_radii,
        pa[0], pa[1], pa[6], pa[2], pa[3], pa[7], body.sdf_arm_r, body.sdf_wrist_r,
    )
    assert phi_in < -5.0, f"Expected negative SDF inside torso, got {phi_in}"
    assert phi_out > 10.0 and abs(np.hypot(np.hypot(nx, ny), nz) - 1.0) < 1e-4 and nz > 0.9


if __name__ == "__main__":
    test_bare_body_level0_closed_oriented_manifold_and_harmonic_weights()
    test_bare_body_subdiv2_multipose_armpit_smoothness_and_sdf()
    print("ALL BARE BODY PHASE-1 TESTS PASSED!")
