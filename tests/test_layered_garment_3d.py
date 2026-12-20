"""
Phase-2 Independent Layered Garment & XPBD Clearance Invariant Tests (`tests/test_layered_garment_3d.py`).

Verifies:
1. Open-hemmed manifold topology across 7 diverse archetypes (`T_SHIRT` & `TANK_TOP`):
   - `0` non-manifold edges, `0` orientation flips, exact `56` open boundary edges
     (`16` waist hem + `16` collar + `12` L cuff/armhole + `12` R cuff/armhole),
   - `0` rest-pose bowtie quads,
   - harmonic cloth skinning weights strictly in `[0, 1]` summing to `1.0`.
2. Mathematical ZERO skin-through-cloth poke-through across all 8 poses (`Idle`, `Explain`,
   `Point_R`, `Hips`, `Thinking`, `Wave_R`, `Over_R`, `Crossed`) on BOTH `T_SHIRT` (`casual`)
   and `TANK_TOP` (`athlete`):
   - Every cloth vertex satisfies `(p_cloth - b_body) . n_body >= h_min - 1e-3`,
   - All deformed coordinates, normals, and dynamic cast-shadow skin colors remain finite.
"""

from collections import Counter
import os
import sys
import types
from typing import Dict

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

if "skia" not in sys.modules:
    try:
        import skia  # noqa: F401
    except Exception:
        class _DummySkia(types.ModuleType):
            def __getattr__(self, name: str):
                return type(name, (), {})
        sys.modules["skia"] = _DummySkia("skia")

from engine.characters._body_3d import build_bare_anatomical_body, deform_bare_body_3d
from engine.characters._cloth_solver_3d import (
    compute_cloth_cast_shadow_on_skin_numba,
    deform_layered_garment_3d,
)
from engine.characters._garment_3d import build_garment_shell
from engine.characters._legs_3d import build_connected_legs, deform_connected_legs
from engine.characters._manifold_3d import BONE_INDEX
from engine.characters._skinning_3d import _quat_rotate_vec, compute_normals_numba, skin_dqs_numba
from engine.characters.config import CharacterConfig
from engine.characters.presets import CharacterPresets
from engine.characters.types import BodyType, FaceShape, HandPose, ShirtStyle


def _mock_rig(
    cfg: CharacterConfig,
    sl: float = 98.0,
    el: float = 92.0,
    sr: float = 82.0,
    er: float = 88.0,
    yaw: float = 0.0,
    hpl: HandPose = HandPose.RELAXED,
    hpr: HandPose = HandPose.RELAXED,
    think_w: float = 0.0,
) -> types.SimpleNamespace:
    t = types.SimpleNamespace(pos=(0.0, 0.0), rotation=0.0, spine_bend=0.0, pelvis_tilt=0.0)
    parts = {
        "torso": t,
        "upper_arm_L": types.SimpleNamespace(),
        "lower_arm_L": types.SimpleNamespace(),
        "upper_arm_R": types.SimpleNamespace(),
        "lower_arm_R": types.SimpleNamespace(),
    }

    def _res(uk: str, _lk: str):
        return (sl, el) if uk == "upper_arm_L" else (sr, er)

    return types.SimpleNamespace(
        config=cfg,
        scale=1.0,
        rotation=0.0,
        body_parts=parts,
        _resolve_arm_angles=_res,
        _effective_body_yaw=lambda: yaw,
        _effective_head_yaw=lambda: yaw * 0.68,
        _is_back_view=lambda: False,
        hand_pose_L=hpl,
        hand_pose_R=hpr,
        hand_open_L=None,
        hand_open_R=None,
        _hand_blend_L=None,
        _hand_blend_R=None,
        _thinking_weight=think_w,
        wrist_angles={},
    )


def test_layered_garment_level0_open_manifold_orientation_and_bowties() -> None:
    """All 7 archetypes (T_SHIRT & TANK_TOP) build clean open-hemmed shells with 0 bowties & exact harmonic weights."""
    archetypes: Dict[str, CharacterConfig] = {
        "casual_tee":   CharacterPresets.casual(),
        "child_tee":    CharacterPresets.child(),
        "classic_tee":  CharacterPresets.classic_man(),
        "athlete_tank": CharacterPresets.athlete(),
        "punk_tank":    CharacterPresets.punk(),
        "stocky_tee":   CharacterConfig(
            character_id="st_tee", body_type=BodyType.STOCKY, face_shape=FaceShape.SQUARE,
            shirt_style=ShirtStyle.T_SHIRT, width_factor=1.22, limb_thickness=1.30, arm_thickness=1.18,
        ),
        "slim_tank":    CharacterConfig(
            character_id="sl_tank", body_type=BodyType.SLIM, face_shape=FaceShape.OVAL,
            shirt_style=ShirtStyle.TANK_TOP, width_factor=0.80, arm_thickness=0.82,
        ),
    }

    for nm, cfg in archetypes.items():
        b1 = build_bare_anatomical_body(cfg, scale_factor=100.0, subdiv_levels=1)
        g0 = build_garment_shell(b1, cfg, subdiv_levels=0)
        gm = g0.mesh
        assert gm.boundary_edges == 56, f"{nm}: expected 56 open rim edges, got {gm.boundary_edges}"
        assert gm.non_manifold_edges == 0, f"{nm}: non_manifold_edges={gm.non_manifold_edges}"
        assert np.all(np.isfinite(gm.sim_verts)), f"{nm}: non-finite cloth rest verts"

        dir_e: Counter = Counter()
        for a, b, c, d in gm.sim_quads:
            for u, v in ((int(a), int(b)), (int(b), int(c)), (int(c), int(d)), (int(d), int(a))):
                dir_e[(u, v)] += 1
        bad_ori = sum(1 for cnt in dir_e.values() if cnt > 1)
        assert bad_ori == 0, f"{nm}: {bad_ori} inconsistent quad orientations"

        sv0 = gm.sim_verts
        for qi, (a, b, c, d) in enumerate(gm.sim_quads):
            n1 = np.cross(sv0[b] - sv0[a], sv0[c] - sv0[a])
            n2 = np.cross(sv0[c] - sv0[a], sv0[d] - sv0[a])
            assert float(np.dot(n1, n2)) >= -1e-4, f"{nm}: bowtie quad {qi}"

        w_sum = np.sum(gm.bone_weights, axis=1)
        assert np.all(gm.bone_weights >= -1e-6) and np.all(gm.bone_weights <= 1.0 + 1e-6)
        assert float(np.max(np.abs(w_sum - 1.0))) < 1e-4, f"{nm}: harmonic weight sum drift"


def test_layered_garment_multipose_zero_pokethrough_and_cast_shadows() -> None:
    """Both open-sleeve T_SHIRT and sleeveless TANK_TOP guarantee 0 skin poke-through across all 8 poses."""
    poses = (
        ("Idle",     dict(sl=98.0,  el=92.0, sr=82.0, er=88.0)),
        ("Explain",  dict(sl=128.0, el=22.0, sr=52.0, er=158.0, hpl=HandPose.OPEN, hpr=HandPose.OPEN)),
        ("Point_R",  dict(sl=98.0,  el=92.0, sr=0.0,  er=0.0,  hpr=HandPose.POINT)),
        ("Hips",     dict(sl=152.0, el=54.0, sr=28.0, er=126.0, hpl=HandPose.FIST, hpr=HandPose.FIST)),
        ("Thinking", dict(sl=112.0, el=26.0, sr=80.0, er=87.0, hpl=HandPose.THINKING, think_w=1.0)),
        ("Wave_R",   dict(sl=98.0,  el=92.0, sr=-18.0, er=-108.0, hpr=HandPose.OPEN)),
        ("Over_R",   dict(sl=98.0,  el=92.0, sr=-60.0, er=-70.0)),
        ("Crossed",  dict(sl=94.0,  el=-12.0, sr=86.0, er=176.0)),
    )

    for nm, cfg in (("casual_tee", CharacterPresets.casual()), ("athlete_tank", CharacterPresets.athlete())):
        body = build_bare_anatomical_body(cfg, scale_factor=100.0, subdiv_levels=1)
        garm = build_garment_shell(body, cfg, subdiv_levels=1)
        bt = body.mesh.sim_tris
        rp = body.mesh.rest_pose

        for pnm, kw in poses:
            rig = _mock_rig(cfg, **kw)
            bv, pa, dq_r, dq_d, pq, _, _ = deform_bare_body_3d(body, rig, tilt_wrist_bone=True, apply_hand_psd=False)
            bn = compute_normals_numba(bv, bt)
            cv = deform_layered_garment_3d(garm, body, bv, bn, dq_r, dq_d, pq, pa, n_xpbd_iters=6)
            assert np.all(np.isfinite(cv)), f"{nm} {pnm}: non-finite cloth positions"

            va, vb, vc = bt[garm.bind_body_tri, 0], bt[garm.bind_body_tri, 1], bt[garm.bind_body_tri, 2]
            bp = (
                garm.bind_bary[:, 0:1] * bv[va]
                + garm.bind_bary[:, 1:2] * bv[vb]
                + garm.bind_bary[:, 2:3] * bv[vc]
            )
            bn_i = (
                garm.bind_bary[:, 0:1] * bn[va]
                + garm.bind_bary[:, 1:2] * bn[vb]
                + garm.bind_bary[:, 2:3] * bn[vc]
            )
            bn_i /= np.maximum(1e-6, np.linalg.norm(bn_i, axis=1, keepdims=True))
            s_clear = np.einsum("ij,ij->i", cv - bp, bn_i)
            min_margin = float(np.min(s_clear - garm.bind_min_clear))
            assert min_margin >= -1e-3, f"{nm} {pnm}: skin poke-through detected ({min_margin:.4f})"

        # Verify dynamic cuff/collar cast shadow on bare skin remains finite & properly bounded in [0, 1]
        sc_b = BONE_INDEX["spine_chest"]
        c_up = _quat_rotate_vec(pq[sc_b], np.array([0.0, 1.0, 0.0], dtype=np.float32))
        t_pos = skin_dqs_numba(
            np.zeros((1, 3), dtype=np.float32),
            np.array([[sc_b, 0, 0, 0]], dtype=np.int32),
            np.array([[1.0, 0.0, 0.0, 0.0]], dtype=np.float32),
            dq_r, dq_d,
        )[0]
        sh_cols = compute_cloth_cast_shadow_on_skin_numba(
            bv, bn, body.body_region_id, body.mesh.render_sim_idx, body.mesh.render_colors,
            pa[0], pa[1], pa[2], pa[3], float(body.neck_base_y), t_pos, c_up,
            float(rp.arm_r), float(garm.sleeve_cuff_frac), 1 if garm.has_sleeves else 0,
        )
        assert np.all(np.isfinite(sh_cols)) and float(sh_cols.min()) >= 0.0 and float(sh_cols.max()) <= 1.0 + 1e-5


def test_layered_garment_hem_clears_trousers_360_and_pocket_unclipped() -> None:
    """Verifies shirt hem clears trousers around all 360 deg (zero side notch) & pocket stays strictly inside front torso."""
    for nm, cfg in (("casual", CharacterPresets.casual()), ("athlete", CharacterPresets.athlete())):
        b1 = build_bare_anatomical_body(cfg, scale_factor=100.0, subdiv_levels=1)
        g1 = build_garment_shell(b1, cfg, subdiv_levels=1)
        lg = build_connected_legs(cfg, scale_factor=100.0, subdiv_levels=1)
        rig = _mock_rig(cfg, sl=98.0, el=92.0, sr=82.0, er=88.0)
        bv, pa, dq_r, dq_d, pq, _, _ = deform_bare_body_3d(b1, rig, tilt_wrist_bone=True, apply_hand_psd=False)
        bn = compute_normals_numba(bv, b1.mesh.sim_tris)
        cv = deform_layered_garment_3d(g1, b1, bv, bn, dq_r, dq_d, pq, pa, n_xpbd_iters=6)
        lv, _ = deform_connected_legs(lg, rig)
        th = float(b1.mesh.rest_pose.torso_h)

        sh_pts = cv[(~g1.is_lining) & (cv[:, 1] >= -th * 0.51) & (cv[:, 1] <= -th * 0.44)]
        jn_pts = lv[(lv[:, 1] >= -th * 0.51) & (lv[:, 1] <= -th * 0.40)]
        sh_ang = np.arctan2(sh_pts[:, 0], sh_pts[:, 2])
        jn_ang = np.arctan2(jn_pts[:, 0], jn_pts[:, 2])
        for deg in range(0, 360, 30):
            ang = np.deg2rad(deg)
            m_sh = np.abs(np.arctan2(np.sin(sh_ang - ang), np.cos(sh_ang - ang))) < np.deg2rad(16.0)
            m_jn = np.abs(np.arctan2(np.sin(jn_ang - ang), np.cos(jn_ang - ang))) < np.deg2rad(16.0)
            r_sh = float(np.hypot(sh_pts[m_sh, 0], sh_pts[m_sh, 2]).max())
            r_jn = float(np.hypot(jn_pts[m_jn, 0], jn_pts[m_jn, 2]).max())
            assert r_sh > r_jn + 0.35, f"{nm} az={deg}: trousers poke through shirt hem ({r_sh:.2f} <= {r_jn:.2f})"

        if nm == "casual":
            # Verify entire casual chest pocket bounding box sits strictly inside front-torso mesh away from r5[2] portal
            tw_2d = float(b1.torso_w_2d)
            pw = tw_2d * 0.188
            pk_x_max = tw_2d * 0.068 + pw
            pk_y_top = th * (0.50 - 0.278)
            g0 = build_garment_shell(b1, cfg, subdiv_levels=0)
            r5_c2 = g0.mesh.sim_verts[80 + 2]
            assert pk_x_max < float(r5_c2[0]) - 0.8 and pk_y_top < float(r5_c2[1]) - 0.8, (
                f"Pocket top-right ({pk_x_max:.2f}, {pk_y_top:.2f}) too close to r5[2] portal ({r5_c2[0]:.2f}, {r5_c2[1]:.2f})"
            )


if __name__ == "__main__":
    test_layered_garment_level0_open_manifold_orientation_and_bowties()
    test_layered_garment_multipose_zero_pokethrough_and_cast_shadows()
    test_layered_garment_hem_clears_trousers_360_and_pocket_unclipped()
    print("ALL LAYERED GARMENT PHASE-2 TESTS PASSED!")
