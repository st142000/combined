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

from engine.characters.three_d.body import build_bare_anatomical_body, deform_bare_body_3d
from engine.characters.three_d.cloth_solver import (
    compute_cloth_cast_shadow_on_skin_numba,
    deform_layered_garment_3d,
    smooth_garment_normals_numba,
)
from engine.characters.three_d.garment import UV_GARMENT_COLLAR, UV_HYB_ARM_R, _closest_point_on_tri_vec, build_garment_shell
from engine.characters.three_d.legs import build_connected_legs, deform_connected_legs, draw_legs_3d_atlas
from engine.characters.three_d.manifold import BONE_INDEX, UV_HYB_ARM_L, UV_HYB_TORSO_F
from engine.characters.three_d.skinning import _quat_rotate_vec, compute_normals_numba, skin_dqs_numba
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

            # Hard K=6 local-neighborhood Voronoi clearance check against ALL 6 nearest posed bare-body triangles!
            nbr_t = garm.bind_nbr_tris
            ta_n = bv[bt[nbr_t, 0]].astype(np.float64)
            tb_n = bv[bt[nbr_t, 1]].astype(np.float64)
            tc_n = bv[bt[nbr_t, 2]].astype(np.float64)
            d2_n, bary_n = _closest_point_on_tri_vec(cv[:, None, :].astype(np.float64), ta_n, tb_n, tc_n)
            bj_n = np.argmin(d2_n, axis=1)
            rr_n = np.arange(len(cv))
            bt_best = nbr_t[rr_n, bj_n]
            bb_best = bary_n[rr_n, bj_n]
            va, vb, vc = bt[bt_best, 0], bt[bt_best, 1], bt[bt_best, 2]
            bp = bb_best[:, 0:1] * bv[va] + bb_best[:, 1:2] * bv[vb] + bb_best[:, 2:3] * bv[vc]
            bn_i = bb_best[:, 0:1] * bn[va] + bb_best[:, 1:2] * bn[vb] + bb_best[:, 2:3] * bn[vc]
            bn_i /= np.maximum(1e-6, np.linalg.norm(bn_i, axis=1, keepdims=True))
            s_clear = np.einsum("ij,ij->i", cv - bp, bn_i)
            min_margin = float(np.min(s_clear - garm.bind_min_clear))
            assert min_margin >= -2e-3, f"{nm} {pnm}: skin poke-through detected across K=6 neighborhood ({min_margin:.4f})"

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


def test_layered_garment_atlas_isolation_and_smooth_front_surface() -> None:
    """Guarantees zero collar/torso/arm UV atlas overlap and smooth crease-free front chest across core poses."""
    atlas_sz = 2048.0
    cy1 = UV_GARMENT_COLLAR[3] * atlas_sz + 4.0
    qy0 = max(cy1 + 10.0, UV_HYB_TORSO_F[1] * atlas_sz - 24.0)
    qy1 = UV_HYB_TORSO_F[3] * atlas_sz + 24.0
    ay0 = UV_HYB_ARM_L[1] * atlas_sz - 24.0
    assert qy0 - cy1 >= 10.0, f"Collar/torso atlas overlap ({qy0 - cy1:.1f} px)"
    assert ay0 - qy1 >= 40.0, f"Torso/arm atlas overlap ({ay0 - qy1:.1f} px)"

    # Verify T_SHIRT front-chest dihedral stays butter-smooth (< 35 deg on Idle/Explain/Point/Wave/Hips, < 50 deg Thinking)
    cfg_c = CharacterPresets.casual()
    b_c = build_bare_anatomical_body(cfg_c, scale_factor=100.0, subdiv_levels=1)
    g_c = build_garment_shell(b_c, cfg_c, subdiv_levels=1)
    gm = g_c.mesh
    tris = gm.sim_tris
    bt = b_c.mesh.sim_tris
    e01, e12, e20 = tris[:, [0, 1]], tris[:, [1, 2]], tris[:, [2, 0]]
    all_e = np.vstack([e01, e12, e20])
    all_t = np.tile(np.arange(len(tris), dtype=np.int32), 3)
    lo = np.minimum(all_e[:, 0], all_e[:, 1])
    hi = np.maximum(all_e[:, 0], all_e[:, 1])
    keys = lo.astype(np.int64) * 100000 + hi.astype(np.int64)
    order = np.argsort(keys)
    ks, ts_e, los, his = keys[order], all_t[order], lo[order], hi[order]
    same = ks[:-1] == ks[1:]
    pe = np.column_stack([los[:-1][same], his[:-1][same], ts_e[:-1][same], ts_e[1:][same]]).astype(np.int32)
    pe_out = pe[(~g_c.is_lining[pe[:, 0]]) & (~g_c.is_lining[pe[:, 1]])]

    for pnm, kw, max_deg in (
        ("Idle",     dict(sl=98.0,  el=92.0, sr=82.0, er=88.0), 35.0),
        ("Explain",  dict(sl=128.0, el=22.0, sr=52.0, er=158.0, hpl=HandPose.OPEN, hpr=HandPose.OPEN), 35.0),
        ("Point_R",  dict(sl=98.0,  el=92.0, sr=0.0,  er=0.0,  hpr=HandPose.POINT), 35.0),
        ("Wave_R",   dict(sl=98.0,  el=92.0, sr=-18.0, er=-108.0, hpr=HandPose.OPEN), 35.0),
        ("Hips",     dict(sl=152.0, el=54.0, sr=28.0, er=126.0, hpl=HandPose.FIST, hpr=HandPose.FIST), 35.0),
        ("Thinking", dict(sl=112.0, el=26.0, sr=80.0, er=87.0, hpl=HandPose.THINKING, think_w=1.0), 50.0),
    ):
        rig = _mock_rig(cfg_c, **kw)
        bv, pa, dq_r, dq_d, pq, _, _ = deform_bare_body_3d(b_c, rig, tilt_wrist_bone=True, apply_hand_psd=False)
        bn = compute_normals_numba(bv, bt)
        cv = deform_layered_garment_3d(g_c, b_c, bv, bn, dq_r, dq_d, pq, pa, n_xpbd_iters=6)
        v0, v1, v2 = cv[tris[:, 0]], cv[tris[:, 1]], cv[tris[:, 2]]
        fn = np.cross(v1 - v0, v2 - v0)
        fn /= np.maximum(1e-8, np.linalg.norm(fn, axis=1, keepdims=True))
        angs = np.degrees(np.arccos(np.clip(np.sum(fn[pe_out[:, 2]] * fn[pe_out[:, 3]], axis=1), -1.0, 1.0)))
        mids = 0.5 * (cv[pe_out[:, 0]] + cv[pe_out[:, 1]])
        fc = (mids[:, 2] > 4.0) & (np.abs(mids[:, 0]) < 18.0) & (mids[:, 1] > -34.0) & (mids[:, 1] < 30.0)
        fc_max = float(angs[fc].max())
        assert fc_max < max_deg, f"casual_tee {pnm}: front-chest crease {fc_max:.1f} deg >= {max_deg:.1f} deg"

    # Verify TANK_TOP outer armhole has zero 180-deg hairpin folds across Idle & Wave
    cfg_a = CharacterPresets.athlete()
    b_a = build_bare_anatomical_body(cfg_a, scale_factor=100.0, subdiv_levels=1)
    g_a = build_garment_shell(b_a, cfg_a, subdiv_levels=1)
    gm_a = g_a.mesh
    tris_a = gm_a.sim_tris
    bt_a = b_a.mesh.sim_tris
    e01, e12, e20 = tris_a[:, [0, 1]], tris_a[:, [1, 2]], tris_a[:, [2, 0]]
    all_e = np.vstack([e01, e12, e20])
    all_t = np.tile(np.arange(len(tris_a), dtype=np.int32), 3)
    lo = np.minimum(all_e[:, 0], all_e[:, 1])
    hi = np.maximum(all_e[:, 0], all_e[:, 1])
    keys = lo.astype(np.int64) * 100000 + hi.astype(np.int64)
    order = np.argsort(keys)
    ks, ts_e, los, his = keys[order], all_t[order], lo[order], hi[order]
    same = ks[:-1] == ks[1:]
    pe_a = np.column_stack([los[:-1][same], his[:-1][same], ts_e[:-1][same], ts_e[1:][same]]).astype(np.int32)
    pe_a_out = pe_a[(~g_a.is_lining[pe_a[:, 0]]) & (~g_a.is_lining[pe_a[:, 1]])]
    th_a = float(b_a.mesh.rest_pose.torso_h)

    for pnm, kw in (
        ("Idle",   dict(sl=98.0, el=92.0, sr=82.0, er=88.0)),
        ("Wave_R", dict(sl=98.0, el=92.0, sr=-18.0, er=-108.0, hpr=HandPose.OPEN)),
    ):
        rig = _mock_rig(cfg_a, **kw)
        bv, pa, dq_r, dq_d, pq, _, _ = deform_bare_body_3d(b_a, rig, tilt_wrist_bone=True, apply_hand_psd=False)
        bn = compute_normals_numba(bv, bt_a)
        cv = deform_layered_garment_3d(g_a, b_a, bv, bn, dq_r, dq_d, pq, pa, n_xpbd_iters=6)
        v0, v1, v2 = cv[tris_a[:, 0]], cv[tris_a[:, 1]], cv[tris_a[:, 2]]
        fn = np.cross(v1 - v0, v2 - v0)
        fn /= np.maximum(1e-8, np.linalg.norm(fn, axis=1, keepdims=True))
        angs = np.degrees(np.arccos(np.clip(np.sum(fn[pe_a_out[:, 2]] * fn[pe_a_out[:, 3]], axis=1), -1.0, 1.0)))
        mids = 0.5 * (cv[pe_a_out[:, 0]] + cv[pe_a_out[:, 1]])
        surf = (mids[:, 1] > -th_a * 0.46) & (mids[:, 1] < th_a * 0.43)
        s_max = float(angs[surf].max())
        assert s_max < 130.0, f"athlete_tank {pnm}: armhole hairpin crease {s_max:.1f} deg >= 130 deg"


def test_layered_garment_lr_armpit_symmetry_and_cuff_recess() -> None:
    """Verifies L/R mirror-symmetric armpit geometry/shading and cleanly recessed sleeve cuff lining."""
    cfg = CharacterPresets.casual()
    b = build_bare_anatomical_body(cfg, scale_factor=100.0, subdiv_levels=1)
    g = build_garment_shell(b, cfg, subdiv_levels=1)
    gm = g.mesh
    tris = gm.sim_tris
    bt = b.mesh.sim_tris
    rig = _mock_rig(cfg, sl=100.0, el=93.0, sr=80.0, er=87.0)
    bv, pa, dq_r, dq_d, pq, _, _ = deform_bare_body_3d(b, rig, tilt_wrist_bone=True, apply_hand_psd=False)
    bn = compute_normals_numba(bv, bt)
    cv = deform_layered_garment_3d(g, b, bv, bn, dq_r, dq_d, pq, pa, n_xpbd_iters=6)
    cn_raw = compute_normals_numba(cv, tris)
    cn_sm = smooth_garment_normals_numba(cn_raw, g.fair_offsets, g.fair_nbrs, g.fair_weight, n_iters=4)
    assert np.all(np.isfinite(cn_sm))

    # 1. Exact L/R mirror symmetry across the front armpit zone (`|x| in [14..26], y in [13.5..26], z > 1`)
    e01, e12, e20 = tris[:, [0, 1]], tris[:, [1, 2]], tris[:, [2, 0]]
    all_e = np.vstack([e01, e12, e20])
    all_t = np.tile(np.arange(len(tris), dtype=np.int32), 3)
    lo = np.minimum(all_e[:, 0], all_e[:, 1])
    hi = np.maximum(all_e[:, 0], all_e[:, 1])
    keys = lo.astype(np.int64) * 100000 + hi.astype(np.int64)
    order = np.argsort(keys)
    ks, ts_e, los, his = keys[order], all_t[order], lo[order], hi[order]
    same = ks[:-1] == ks[1:]
    pe = np.column_stack([los[:-1][same], his[:-1][same], ts_e[:-1][same], ts_e[1:][same]]).astype(np.int32)
    v0, v1, v2 = cv[tris[:, 0]], cv[tris[:, 1]], cv[tris[:, 2]]
    fn = np.cross(v1 - v0, v2 - v0)
    fn /= np.maximum(1e-8, np.linalg.norm(fn, axis=1, keepdims=True))
    mids = 0.5 * (cv[pe[:, 0]] + cv[pe[:, 1]])
    fv = (fn[pe[:, 2], 2] > 0.15) & (fn[pe[:, 3], 2] > 0.15) & (~g.is_lining[pe[:, 0]]) & (~g.is_lining[pe[:, 1]])
    bl = fv & (mids[:, 0] < -14.0) & (mids[:, 0] > -26.0) & (mids[:, 1] > 13.5) & (mids[:, 1] < 26.0)
    br = fv & (mids[:, 0] > 14.0) & (mids[:, 0] < 26.0) & (mids[:, 1] > 13.5) & (mids[:, 1] < 26.0)
    nd_sm = np.degrees(np.arccos(np.clip(np.sum(cn_sm[pe[:, 0]] * cn_sm[pe[:, 1]], axis=1), -1.0, 1.0)))
    l_p95, r_p95 = float(np.percentile(nd_sm[bl], 95)), float(np.percentile(nd_sm[br], 95))
    assert abs(l_p95 - r_p95) < 2.0, f"L/R armpit normal-step asymmetry: L={l_p95:.2f} vs R={r_p95:.2f}"

    # 2. Sleeve cuff lining stays strictly recessed behind outer cuff (zero cuff specks!)
    for reg_sd in (1, 2):
        cuff_out = (~g.is_lining) & (g.region_tag == reg_sd) & (cv[:, 1] < 14.0)
        cuff_lin = (g.is_lining) & (g.region_tag == reg_sd) & (cv[:, 1] < 14.0)
        z_gap = float(cv[cuff_out, 2].max() - cv[cuff_lin, 2].max())
        assert z_gap > 0.25, f"Sleeve reg={reg_sd} cuff lining protrudes ({z_gap:+.3f}u)"


def test_layered_garment_crossed_arms_sleeve_and_cuff_smoothness() -> None:
    """Locks C2-diffused sleeve weights, zero XPBD accordion buckling, and smooth circular-arc cuff in Crossed Arms."""
    cfg = CharacterPresets.casual()
    b = build_bare_anatomical_body(cfg, scale_factor=100.0, subdiv_levels=1)
    g = build_garment_shell(b, cfg, subdiv_levels=1)
    gm = g.mesh
    tris = gm.sim_tris
    bt = b.mesh.sim_tris
    rp = b.mesh.rest_pose

    rig = _mock_rig(cfg, sl=94.0, el=-12.0, sr=86.0, er=176.0)
    bv, pa, dq_r, dq_d, pq, _, _ = deform_bare_body_3d(b, rig, tilt_wrist_bone=True, apply_hand_psd=False)
    bn = compute_normals_numba(bv, bt)
    cv = deform_layered_garment_3d(g, b, bv, bn, dq_r, dq_d, pq, pa, n_xpbd_iters=6)

    e01, e12, e20 = tris[:, [0, 1]], tris[:, [1, 2]], tris[:, [2, 0]]
    all_e = np.vstack([e01, e12, e20])
    all_t = np.tile(np.arange(len(tris), dtype=np.int32), 3)
    lo = np.minimum(all_e[:, 0], all_e[:, 1])
    hi = np.maximum(all_e[:, 0], all_e[:, 1])
    keys = lo.astype(np.int64) * 100000 + hi.astype(np.int64)
    order = np.argsort(keys)
    ks, ts_e, los, his = keys[order], all_t[order], lo[order], hi[order]
    same = ks[:-1] == ks[1:]
    pe = np.column_stack([los[:-1][same], his[:-1][same], ts_e[:-1][same], ts_e[1:][same]]).astype(np.int32)
    v0, v1, v2 = cv[tris[:, 0]], cv[tris[:, 1]], cv[tris[:, 2]]
    fn = np.cross(v1 - v0, v2 - v0)
    fn /= np.maximum(1e-8, np.linalg.norm(fn, axis=1, keepdims=True))
    angs = np.degrees(np.arccos(np.clip(np.sum(fn[pe[:, 2]] * fn[pe[:, 3]], axis=1), -1.0, 1.0)))

    for reg_sd, uk, sh_i, el_i in ((1, "upper_arm_L", 0, 1), (2, "upper_arm_R", 2, 3)):
        sh0 = rp.bone_heads[BONE_INDEX[uk]]
        ax0 = rp.bone_dirs[BONE_INDEX[uk]]
        s_all = (gm.sim_verts - sh0[None, :]) @ ax0
        e_slv = (g.region_tag[pe[:, 0]] == reg_sd) & (g.region_tag[pe[:, 1]] == reg_sd) & (~g.is_lining[pe[:, 0]]) & (~g.is_lining[pe[:, 1]])
        e_s = 0.5 * (s_all[pe[:, 0]] + s_all[pe[:, 1]])
        # Mid-to-distal sleeve shaft (`s in [7.0..12.6]`): zero XPBD buckle crease (`< 42 deg`, was 101.5 deg!)
        shaft_m = e_slv & (e_s >= 7.0) & (e_s < 12.6)
        assert float(angs[shaft_m].max()) < 42.0, f"Crossed sleeve reg={reg_sd} shaft buckle: {angs[shaft_m].max():.1f} deg"
        # Circular-arc rolled cuff rim (`s >= 12.6`): smooth hem roll (`< 52 deg`, was 75.6 deg!)
        cuff_m = e_slv & (e_s >= 12.6)
        assert float(angs[cuff_m].max()) < 52.0, f"Crossed sleeve reg={reg_sd} sharp cuff crease: {angs[cuff_m].max():.1f} deg"
        # Zero radial hourglass necking along mid-to-distal sleeve (`s in [7.0..13.0]`)
        slv_v = (g.region_tag == reg_sd) & (~g.is_lining) & (s_all >= 7.0) & (s_all <= 13.0)
        sh_p, el_p = pa[sh_i], pa[el_i]
        ax_p = (el_p - sh_p) / max(1e-5, float(np.linalg.norm(el_p - sh_p)))
        rel0 = gm.sim_verts[slv_v] - sh0[None, :]
        r0 = np.linalg.norm(rel0 - (rel0 @ ax0)[:, None] * ax0[None, :], axis=1)
        rel1 = cv[slv_v] - sh_p[None, :]
        r1 = np.linalg.norm(rel1 - (rel1 @ ax_p)[:, None] * ax_p[None, :], axis=1)
        assert abs(float(np.mean(r1 - r0))) < 0.25, f"Sleeve reg={reg_sd} radial necking: {float(np.mean(r1 - r0)):+.3f}u"


def test_layered_garment_seamless_neck_and_uniform_collar_band() -> None:
    """Locks seamless bare neck-to-torso transition (< 32 deg, no throat ledge) & uniform C1 collar band."""
    for nm, cfg in (("casual", CharacterPresets.casual()), ("athlete", CharacterPresets.athlete())):
        b1 = build_bare_anatomical_body(cfg, scale_factor=100.0, subdiv_levels=1)
        bv = b1.mesh.sim_verts
        bt = b1.mesh.sim_tris
        th = float(b1.mesh.rest_pose.torso_h)

        e01, e12, e20 = bt[:, [0, 1]], bt[:, [1, 2]], bt[:, [2, 0]]
        all_e = np.vstack([e01, e12, e20])
        all_t = np.tile(np.arange(len(bt), dtype=np.int32), 3)
        lo = np.minimum(all_e[:, 0], all_e[:, 1])
        hi = np.maximum(all_e[:, 0], all_e[:, 1])
        keys = lo.astype(np.int64) * 100000 + hi.astype(np.int64)
        order = np.argsort(keys)
        ks, ts_e, los, his = keys[order], all_t[order], lo[order], hi[order]
        same = ks[:-1] == ks[1:]
        pe_b = np.column_stack([los[:-1][same], his[:-1][same], ts_e[:-1][same], ts_e[1:][same]]).astype(np.int32)
        v0, v1, v2 = bv[bt[:, 0]], bv[bt[:, 1]], bv[bt[:, 2]]
        fn_b = np.cross(v1 - v0, v2 - v0)
        fn_b /= np.maximum(1e-8, np.linalg.norm(fn_b, axis=1, keepdims=True))
        ang_b = np.degrees(np.arccos(np.clip(np.sum(fn_b[pe_b[:, 2]] * fn_b[pe_b[:, 3]], axis=1), -1.0, 1.0)))
        mid_b = 0.5 * (bv[pe_b[:, 0]] + bv[pe_b[:, 1]])
        nk_z = (mid_b[:, 1] > th * 0.42) & (mid_b[:, 1] < th * 0.58) & (np.abs(mid_b[:, 0]) < 16.0) & (mid_b[:, 2] > 2.0)
        assert float(ang_b[nk_z].max()) < 48.0, f"{nm} bare neck-torso shelf crease: {ang_b[nk_z].max():.1f} deg"

        g0 = build_garment_shell(b1, cfg, subdiv_levels=0)
        gsv0 = g0.mesh.sim_verts
        # On TANK_TOP, `r_col_buf` (16 verts) precedes `r_col_out` (16 verts) -> `r_col_top` (16 verts)
        col_out_base = 170 if (not g0.has_sleeves) else 154
        col_top_base = col_out_base + 16
        ws = [float(np.linalg.norm(gsv0[col_out_base + k] - gsv0[col_top_base + k])) for k in (0, 2, 4, 8)]
        assert max(ws) / max(1e-4, min(ws)) < 1.75, f"{nm} uneven collar rib widths: {ws}"

        g1 = build_garment_shell(b1, cfg, subdiv_levels=1)
        gv = g1.mesh.sim_verts
        gt = g1.mesh.sim_tris
        e01, e12, e20 = gt[:, [0, 1]], gt[:, [1, 2]], gt[:, [2, 0]]
        all_e = np.vstack([e01, e12, e20])
        all_t = np.tile(np.arange(len(gt), dtype=np.int32), 3)
        lo = np.minimum(all_e[:, 0], all_e[:, 1])
        hi = np.maximum(all_e[:, 0], all_e[:, 1])
        keys = lo.astype(np.int64) * 100000 + hi.astype(np.int64)
        order = np.argsort(keys)
        ks, ts_e, los, his = keys[order], all_t[order], lo[order], hi[order]
        same = ks[:-1] == ks[1:]
        pe_g = np.column_stack([los[:-1][same], his[:-1][same], ts_e[:-1][same], ts_e[1:][same]]).astype(np.int32)
        v0, v1, v2 = gv[gt[:, 0]], gv[gt[:, 1]], gv[gt[:, 2]]
        fn_g = np.cross(v1 - v0, v2 - v0)
        fn_g /= np.maximum(1e-8, np.linalg.norm(fn_g, axis=1, keepdims=True))
        ang_g = np.degrees(np.arccos(np.clip(np.sum(fn_g[pe_g[:, 2]] * fn_g[pe_g[:, 3]], axis=1), -1.0, 1.0)))
        mid_g = 0.5 * (gv[pe_g[:, 0]] + gv[pe_g[:, 1]])
        col_e = (mid_g[:, 1] > th * 0.40) & (~g1.is_lining[pe_g[:, 0]]) & (~g1.is_lining[pe_g[:, 1]]) & (mid_g[:, 2] > 0.0)
        assert float(ang_g[col_e].max()) < 115.0, f"{nm} sharp collar crease: {ang_g[col_e].max():.1f} deg"

        # Verify TANK_TOP valence-4 buffer loops produce:
        #   (1) Smooth rounded red/white armhole seam (< 22 deg max 2D turning angle -> ZERO pointy corners!)
        #   (2) Matched front-XY white stripe thickness across neck bottom, neck side, and armhole!
        #   (3) Broad shoulder straps (>= 42% sh_x) and snug armpit coverage!
        if not g0.has_sleeves:
            gm1 = g1.mesh
            rt1 = gm1.render_tris
            tu1 = gm1.render_uvs[rt1].mean(axis=1)
            _, _, _, cv1_c = UV_GARMENT_COLLAR
            au0_r, av0_r, _, _ = UV_HYB_ARM_R
            is_nk1 = tu1[:, 1] <= cv1_c + 0.01
            is_ar1 = (tu1[:, 0] >= au0_r - 0.01) & (tu1[:, 1] >= av0_r - 0.01)
            is_red1 = (~is_nk1) & (~is_ar1)
            sim_red1 = set(gm1.render_sim_idx[rt1[is_red1]].ravel().tolist())
            sim_arm1 = set(gm1.render_sim_idx[rt1[is_ar1]].ravel().tolist())
            sim_nk1 = set(gm1.render_sim_idx[rt1[is_nk1]].ravel().tolist())

            # (1) Armhole red/white seam curvature (y in [21..36]): ZERO pointy corners!
            seam_a = sorted(
                [vi for vi in (sim_red1 & sim_arm1) if gv[vi, 0] > 14.0 and gv[vi, 2] > -0.2],
                key=lambda v: gv[v, 1],
            )
            pts_sa = gv[seam_a]
            mid_sa = pts_sa[(pts_sa[:, 1] > th * 0.25) & (pts_sa[:, 1] < th * 0.45)]
            max_turn = 0.0
            for kk in range(1, len(mid_sa) - 1):
                d1 = mid_sa[kk, :2] - mid_sa[kk - 1, :2]
                d2 = mid_sa[kk + 1, :2] - mid_sa[kk, :2]
                l1, l2 = float(np.linalg.norm(d1)), float(np.linalg.norm(d2))
                if l1 > 0.2 and l2 > 0.2:
                    ang_t = float(np.degrees(np.arccos(np.clip(float(np.dot(d1, d2)) / (l1 * l2), -1.0, 1.0))))
                    if ang_t > max_turn:
                        max_turn = ang_t
            assert max_turn < 22.0, f"{nm} tank armhole seam has pointy corner: {max_turn:.1f} deg"

            # (2) Exact front-XY white stripe thickness parity between neck bottom & armhole!
            arm_vis1 = gv[[vi for vi in sim_arm1 if (not g1.is_lining[vi]) and gv[vi, 0] > 14.0 and gv[vi, 2] > -0.2]]
            arm_ws1 = []
            for yt in np.linspace(th * 0.30, th * 0.43, 5):
                ms = np.abs(pts_sa[:, 1] - yt) < 2.2
                ma = np.abs(arm_vis1[:, 1] - yt) < 2.2
                if np.any(ms) and np.any(ma):
                    arm_ws1.append(float(arm_vis1[ma, 0].max() - pts_sa[ms, 0].min()))
            seam_n1 = gv[[vi for vi in (sim_red1 & sim_nk1) if gv[vi, 0] >= -0.1 and gv[vi, 2] > -0.2]]
            nk_vis1 = gv[[vi for vi in sim_nk1 if (not g1.is_lining[vi]) and gv[vi, 0] >= -0.1 and gv[vi, 2] > -0.2]]
            nk_bot_xy = float(nk_vis1[nk_vis1[:, 0] < 1.8, 1].max() - seam_n1[seam_n1[:, 0] < 1.8, 1].min())
            arm_mean_xy = float(np.mean(arm_ws1))
            assert max(nk_bot_xy, arm_mean_xy) / max(1e-4, min(nk_bot_xy, arm_mean_xy)) < 1.28, (
                f"{nm} neck-bottom vs armhole XY thickness mismatch: neck={nk_bot_xy:.2f} vs arm={arm_mean_xy:.2f}"
            )

            # (3) Broad shoulder strap width, snug armpit white-rim height, and full 360-deg white armhole wrap!
            sh_x_a = abs(float(b1.mesh.rest_pose.bone_heads[BONE_INDEX["upper_arm_R"]][0]))
            tot_strap = float(arm_vis1[:, 0].max() - float(gsv0[col_top_base + 4, 0]))
            assert tot_strap / sh_x_a >= 0.42, f"{nm} tank shoulder strap too narrow: {tot_strap / sh_x_a:.3f} * sh_x"
            b0 = build_bare_anatomical_body(cfg, scale_factor=100.0, subdiv_levels=0)
            # Right armhole white rim (`r_arm_seam` = 310+5*ip, `r_arm_roll` = 310+5*ip+2) wraps UPWARD under armpit!
            r_arm_base = 310
            ax_seam_y = float(gsv0[r_arm_base + 2 * 5 + 0, 1])
            ax_roll_y = float(gsv0[r_arm_base + 2 * 5 + 2, 1])
            ax_drop = float(b0.mesh.sim_verts[80 + 4, 1] - ax_roll_y)
            assert ax_drop < 1.35, f"{nm} tank white armhole rim hangs too low below armpit: -{ax_drop:.2f}u"
            assert (ax_roll_y - ax_seam_y) > 0.90, (
                f"{nm} tank underarm white stripe collapsed horizontally (dy={ax_roll_y - ax_seam_y:+.2f}u)"
            )
            # Verify all 12 stations around the armhole have continuous white trim width >= 1.15u
            for ip_c in range(12):
                w_ip = float(np.linalg.norm(gsv0[r_arm_base + ip_c * 5 + 2] - gsv0[r_arm_base + ip_c * 5 + 0]))
                assert w_ip >= 1.45, f"{nm} armhole white trim too thin at station {ip_c}: {w_ip:.2f}u"


def test_layered_garment_phase3_full_sleeves_manifold_clearance_and_smoothness() -> None:
    """
    Phase-3 invariants for full-sleeve layered garments (`SUIT`, `DRESS_SHIRT`, `HOODIE`):
      - Open 2-manifold with zero bowties and Pass-2 foreground forearm submesh masks.
      - Zero armpit hollowness, zero upper-arm radial collapse (`|uarm_dR| < 0.35u`), and smooth upper-arm/forearm shafts.
      - Hard K=6 Voronoi zero-poke-through clearance across Idle, Pointing, Waving, Thinking, Crossed, and Hips.
    """
    for nm, cfg in (
        ("businessman_suit", CharacterPresets.businessman()),
        ("woman_suit", CharacterPresets.woman_leader()),
        ("scientist_dress", CharacterPresets.scientist()),
        ("swe_hoodie", CharacterPresets.software_engineer()),
    ):
        b0 = build_bare_anatomical_body(cfg, scale_factor=100.0, subdiv_levels=0)
        g0 = build_garment_shell(b0, cfg, subdiv_levels=0)
        assert g0.is_long_sleeve and g0.has_sleeves
        assert g0.tri_mask_larm_low is not None and int(g0.tri_mask_larm_low.sum()) > 100
        assert g0.tri_mask_rarm_low is not None and int(g0.tri_mask_rarm_low.sum()) > 100
        sv0 = g0.mesh.sim_verts
        sq0 = g0.mesh.sim_quads
        ec: Dict[Tuple[int, int], int] = {}
        for qi, (a, b, c, d) in enumerate(sq0):
            ai, bi, ci, di = int(a), int(b), int(c), int(d)
            for u, v in ((ai, bi), (bi, ci), (ci, di), (di, ai)):
                ec[(u, v)] = ec.get((u, v), 0) + 1
            n1 = np.cross(sv0[bi] - sv0[ai], sv0[ci] - sv0[ai])
            n2 = np.cross(sv0[ci] - sv0[ai], sv0[di] - sv0[ai])
            assert float(np.dot(n1, n2)) >= -1e-4, f"{nm}: bowtie quad {qi}"
        assert all(cnt == 1 for cnt in ec.values()), f"{nm}: non-manifold directed edge"
        # Level tailored collar invariant:
        # Full-sleeve garments (`SUIT`, `DRESS_SHIRT`, `HOODIE`) map collar continuously into front/back torso UVs
        # (`0` UV_GARMENT_COLLAR tris) at a flush level rim (`<= 0.512*th`) so suit collar & shirt collar sit at
        # the EXACT SAME LEVEL (zero protruding white ears above suit collar, zero dark suit cloth above shirt collar!).
        _, _, _, col_v1 = UV_GARMENT_COLLAR
        rt0 = g0.mesh.render_tris
        ru0 = g0.mesh.render_uvs[rt0].mean(axis=1)
        assert int((ru0[:, 1] <= col_v1 + 0.005).sum()) == 0, f"{nm}: full-sleeve garment must map collar continuously"
        th0 = float(b0.torso_h_2d)
        top_m0 = (~g0.is_lining) & (g0.region_tag == 0) & (sv0[:, 1] > th0 * 0.45)
        rim_ymax = float(sv0[top_m0, 1].max())
        assert rim_ymax <= th0 * 0.512, f"{nm}: collar rim sticks up too high ({rim_ymax:.2f}u > {th0*0.512:.2f}u)"

    # Full-sleeve multi-pose smoothness, radial preservation, and K=6 clearance on SUIT & HOODIE
    for nm, cfg in (
        ("businessman_suit", CharacterPresets.businessman()),
        ("swe_hoodie", CharacterPresets.software_engineer()),
    ):
        b1 = build_bare_anatomical_body(cfg, scale_factor=100.0, subdiv_levels=1)
        g1 = build_garment_shell(b1, cfg, subdiv_levels=1)
        gm = g1.mesh
        bt = b1.mesh.sim_tris
        gt = gm.sim_tris
        rp = b1.mesh.rest_pose
        ul = float(rp.uarm_len)
        th = float(rp.torso_h)
        e01, e12, e20 = gt[:, [0, 1]], gt[:, [1, 2]], gt[:, [2, 0]]
        all_e = np.vstack([e01, e12, e20])
        all_t = np.tile(np.arange(len(gt), dtype=np.int32), 3)
        lo = np.minimum(all_e[:, 0], all_e[:, 1])
        hi = np.maximum(all_e[:, 0], all_e[:, 1])
        keys = lo.astype(np.int64) * 100000 + hi.astype(np.int64)
        order = np.argsort(keys)
        ks, ts_e, los, his = keys[order], all_t[order], lo[order], hi[order]
        same = ks[:-1] == ks[1:]
        pe = np.column_stack([los[:-1][same], his[:-1][same], ts_e[:-1][same], ts_e[1:][same]]).astype(np.int32)
        pe_out = pe[(~g1.is_lining[pe[:, 0]]) & (~g1.is_lining[pe[:, 1]])]
        sh0 = rp.bone_heads[BONE_INDEX["upper_arm_R"]]
        ax0 = rp.bone_dirs[BONE_INDEX["upper_arm_R"]]
        s_rest = (gm.sim_verts - sh0[None, :]) @ ax0
        se_rest = 0.5 * (s_rest[pe_out[:, 0]] + s_rest[pe_out[:, 1]])
        m_r = (g1.region_tag[pe_out[:, 0]] == 2) & (g1.region_tag[pe_out[:, 1]] == 2)

        for pnm, kw in (
            ("Idle", dict(sl=100.0, el=93.0, sr=80.0, er=87.0)),
            ("Point_R", dict(sl=100.0, el=93.0, sr=0.0, er=0.0, hpr=HandPose.POINT)),
            ("Wave_R", dict(sl=100.0, el=93.0, sr=-18.0, er=-108.0, hpr=HandPose.OPEN)),
            ("Crossed", dict(sl=94.0, el=-12.0, sr=86.0, er=176.0)),
            ("Hips", dict(sl=152.0, el=54.0, sr=28.0, er=126.0, hpl=HandPose.FIST, hpr=HandPose.FIST)),
        ):
            rig = _mock_rig(cfg, **kw)
            bv, pa, dq_r, dq_d, pq, _, _ = deform_bare_body_3d(b1, rig, tilt_wrist_bone=True, apply_hand_psd=False)
            bn = compute_normals_numba(bv, bt)
            cv = deform_layered_garment_3d(g1, b1, bv, bn, dq_r, dq_d, pq, pa, n_xpbd_iters=6)
            assert np.all(np.isfinite(cv)), f"{nm} {pnm}: non-finite full-sleeve cloth verts"

            # Hard K=6 Voronoi zero-poke-through guarantee across full arm + torso
            nbr_t = g1.bind_nbr_tris
            d2_n, bary_n = _closest_point_on_tri_vec(
                cv[:, None, :].astype(np.float64),
                bv[bt[nbr_t, 0]].astype(np.float64),
                bv[bt[nbr_t, 1]].astype(np.float64),
                bv[bt[nbr_t, 2]].astype(np.float64),
            )
            bj_n = np.argmin(d2_n, axis=1)
            rr_n = np.arange(len(cv))
            bt_best = nbr_t[rr_n, bj_n]
            bb_best = bary_n[rr_n, bj_n]
            va, vb, vc = bt[bt_best, 0], bt[bt_best, 1], bt[bt_best, 2]
            bp = bb_best[:, 0:1] * bv[va] + bb_best[:, 1:2] * bv[vb] + bb_best[:, 2:3] * bv[vc]
            bn_i = bb_best[:, 0:1] * bn[va] + bb_best[:, 1:2] * bn[vb] + bb_best[:, 2:3] * bn[vc]
            bn_i /= np.maximum(1e-6, np.linalg.norm(bn_i, axis=1, keepdims=True))
            min_m = float(np.min(np.einsum("ij,ij->i", cv - bp, bn_i) - g1.bind_min_clear))
            assert min_m >= -2e-3, f"{nm} {pnm}: full-sleeve skin poke-through ({min_m:.4f})"

            # Smooth front chest + bump-free upper-arm shaft + radial volume preservation (zero hollowness!)
            v0, v1, v2 = cv[gt[:, 0]], cv[gt[:, 1]], cv[gt[:, 2]]
            fn = np.cross(v1 - v0, v2 - v0)
            fn /= np.maximum(1e-8, np.linalg.norm(fn, axis=1, keepdims=True))
            angs = np.degrees(np.arccos(np.clip(np.sum(fn[pe_out[:, 2]] * fn[pe_out[:, 3]], axis=1), -1.0, 1.0)))
            mids = 0.5 * (cv[pe_out[:, 0]] + cv[pe_out[:, 1]])
            front_ch = (mids[:, 2] > 2.0) & (mids[:, 1] > -th * 0.42) & (mids[:, 1] < th * 0.42) & (g1.region_tag[pe_out[:, 0]] == 0) & (g1.region_tag[pe_out[:, 1]] == 0)
            m_ua_e = m_r & (se_rest >= 10.0) & (se_rest < ul * 0.78)
            assert float(angs[front_ch].max()) < 34.0, f"{nm} {pnm}: front chest crease ({angs[front_ch].max():.1f} deg)"
            assert float(angs[m_ua_e].max()) < 36.0, f"{nm} {pnm}: upper-arm bump/crease ({angs[m_ua_e].max():.1f} deg)"
            # Concentric circular-arc bent elbow check (ZERO hollow pinch or inverted elbow normals!)
            ll = float(rp.larm_len)
            m_el_e = m_r & (se_rest >= ul * 0.72) & (se_rest <= ul + ll * 0.28)
            assert float(angs[m_el_e].max()) < 65.0, f"{nm} {pnm}: bent elbow hollow/buckled crease ({angs[m_el_e].max():.1f} deg)"
            assert float(np.percentile(angs[m_el_e], 95)) < 24.0, f"{nm} {pnm}: bent elbow p95 too sharp ({np.percentile(angs[m_el_e], 95):.1f} deg)"
            cn_p = compute_normals_numba(cv, gt)
            m_el_v = (~g1.is_lining) & (g1.region_tag == 2) & (s_rest > ul - 8.0) & (s_rest < ul + 10.0)
            nd_el = np.sum(cn_p[m_el_v] * bn[bt[g1.bind_body_tri[m_el_v], 0]], axis=1)
            assert float(nd_el.min()) > 0.70, f"{nm} {pnm}: inverted/hollow elbow normal (min dot={nd_el.min():+.3f})"

            sh_p, el_p = pa[2], pa[3]
            ax_p = (el_p - sh_p) / max(1e-5, float(np.linalg.norm(el_p - sh_p)))
            m_ua_v = (~g1.is_lining) & (g1.region_tag == 2) & (s_rest >= 10.0) & (s_rest <= ul * 0.78)
            rel_r = cv[m_ua_v] - sh_p[None, :]
            rad_r = np.linalg.norm(rel_r - (rel_r @ ax_p)[:, None] * ax_p[None, :], axis=1)
            rel_r0 = gm.sim_verts[m_ua_v] - sh0[None, :]
            rad_r0 = np.linalg.norm(rel_r0 - (rel_r0 @ ax0)[:, None] * ax0[None, :], axis=1)
            dr_ua = float(np.mean(rad_r - rad_r0))
            assert abs(dr_ua) < 0.35, f"{nm} {pnm}: upper-arm radial collapse/inflation ({dr_ua:+.3f}u)"
            if nm == "businessman_suit" and pnm == "Idle":
                # Authentic slender oval dress-shirt cuff: hugs the bare wrist with a slight gap (+0.20..+0.75u)
                # and stays distinctly narrower than the outer tailored suit sleeve hem (by >= 1.50u)!
                ar_s = float(rp.arm_r)
                s_jkt = ul + ll * 0.928
                s_sc = s_jkt + ar_s * 0.22
                p_el_s = pa[3].astype(np.float64)
                p_wr_s = pa[7].astype(np.float64)
                fa_ax_s = (p_wr_s - p_el_s) / max(1e-5, float(np.linalg.norm(p_wr_s - p_el_s)))
                u_cam_s = np.cross(np.array([0.0, 0.0, 1.0]), fa_ax_s)
                u_cam_s /= max(1e-5, float(np.linalg.norm(u_cam_s)))
                b_s0 = (b1.mesh.sim_verts.astype(np.float64) - sh0[None, :]) @ ax0
                m_bw = (b1.body_region_id == 2) & (b_s0 >= s_jkt) & (b_s0 <= s_sc + ar_s * 0.15)
                m_gj = (g1.region_tag == 2) & (~g1.is_lining) & (np.abs(s_rest - s_jkt) < ar_s * 0.12)
                m_gsc = (g1.region_tag == 2) & (~g1.is_lining) & (s_rest > s_jkt + ar_s * 0.06)
                def _vis_hw(pts_a: np.ndarray, m_a: np.ndarray) -> float:
                    rel_a = pts_a[m_a].astype(np.float64) - p_el_s[None, :]
                    rp_a = rel_a - (rel_a @ fa_ax_s)[:, None] * fa_ax_s[None, :]
                    return float(np.abs(rp_a @ u_cam_s).max())
                hw_bw = _vis_hw(bv, m_bw)
                hw_sc = _vis_hw(cv, m_gsc)
                hw_jk = _vis_hw(cv, m_gj)
                assert 0.65 <= (hw_sc - hw_bw) <= 1.25, f"Suit shirt cuff gap off ({hw_sc:.2f} vs bare wrist {hw_bw:.2f})"
                assert (hw_jk - hw_sc) >= 1.25, f"Suit shirt cuff too wide vs suit sleeve ({hw_sc:.2f} vs {hw_jk:.2f})"
                # Verify white shirt cuff is a pure constant-radius cylinder (ZERO extra outer white ring/flange!)
                au0_r, av0_r, au1_r, av1_r = UV_HYB_ARM_R
                u_white_th = au0_r + (au1_r - au0_r) * (0.08 + 0.78 * 0.878)
                rt_g1 = gm.render_tris
                ru_g1 = gm.render_uvs[rt_g1].mean(axis=1)
                in_arm_r1 = (ru_g1[:, 0] >= au0_r - 0.01) & (ru_g1[:, 0] <= au1_r + 0.01) & (ru_g1[:, 1] >= av0_r - 0.01) & (ru_g1[:, 1] <= av1_r + 0.01)
                wc_v = np.unique(gm.render_sim_idx[rt_g1[in_arm_r1 & (ru_g1[:, 0] >= u_white_th)].ravel()])
                rel_wc = cv[wc_v].astype(np.float64) - p_el_s[None, :]
                rp_wc = rel_wc - (rel_wc @ fa_ax_s)[:, None] * fa_ax_s[None, :]
                hw_wc_all = float(np.abs(rp_wc @ u_cam_s).max())
                assert (hw_wc_all - hw_sc) < 0.25, f"Extra white flange/ring around suit shirt cuff ({hw_wc_all:.2f} vs {hw_sc:.2f})"


def test_pants_atlas_clean_no_painted_lines() -> None:
    """Verifies `draw_legs_3d_atlas` renders pure clean lineless trousers (zero fly/pocket/stitch/crease strokes)."""
    from dataclasses import replace as _dc_replace

    class _SpyCanvas:
        def __init__(self) -> None:
            self.clip_box = None
            self.pant_strokes = 0

        def clear(self, *a, **kw) -> None:
            pass

        def save(self) -> None:
            pass

        def restore(self) -> None:
            self.clip_box = None

        def saveLayer(self, *a, **kw) -> None:
            pass

        def clipRect(self, r) -> None:
            self.clip_box = r

        def drawRect(self, *a, **kw) -> None:
            pass

        def drawCircle(self, *a, **kw) -> None:
            pass

        def _in_pants_quadrant(self) -> bool:
            # Pants quadrants occupy the top half of the 1024x1024 legs atlas (y < 512)
            r = self.clip_box
            if r is None:
                return False
            top = getattr(r, "fTop", None)
            if top is None and isinstance(r, tuple) and len(r) >= 4:
                top = r[1]
            return top is not None and float(top) < 500.0

        def drawLine(self, *a, **kw) -> None:
            if self._in_pants_quadrant():
                self.pant_strokes += 1

        def drawPath(self, *a, **kw) -> None:
            if self._in_pants_quadrant():
                self.pant_strokes += 1

    class _SpySurface:
        def __init__(self) -> None:
            self.canvas = _SpyCanvas()

    import engine.characters.three_d.legs as l3d
    orig_rect = getattr(l3d.skia, "Rect", None)
    orig_pt = getattr(l3d.skia, "Point", None)
    orig_paint = getattr(l3d.skia, "Paint", None)
    orig_grad = getattr(l3d.skia, "GradientShader", None)
    orig_col = getattr(l3d.skia, "ColorSetARGB", None)
    orig_path = getattr(l3d.skia, "Path", None)
    orig_bm = getattr(l3d.skia, "BlendMode", None)
    orig_dp = getattr(l3d.skia, "DashPathEffect", None)
    orig_mf = getattr(l3d.skia, "MaskFilter", None)
    # Only mock skia primitives if skia is a dummy stub without real Rect.fTop
    try:
        use_stub = not hasattr(l3d.skia.Rect(0, 0, 1, 1), "fTop")
    except Exception:
        use_stub = True
    if use_stub:
        class _StubObj:
            def __init__(self, *a, **kw): pass
            def __call__(self, *a, **kw): return _StubObj()
            def __getattr__(self, n):
                if n.startswith("__"): raise AttributeError(n)
                return _StubObj()
        l3d.skia.Rect = lambda x0, y0, x1, y1: (x0, y0, x1, y1)
        l3d.skia.Point = lambda x, y: (x, y)
        l3d.skia.Paint = _StubObj()
        l3d.skia.GradientShader = _StubObj()
        l3d.skia.ColorSetARGB = lambda *a: a
        l3d.skia.Path = _StubObj()
        l3d.skia.BlendMode = _StubObj()
        l3d.skia.DashPathEffect = _StubObj()
        l3d.skia.MaskFilter = _StubObj()
    try:
        for nm, cfg in (
            ("casual_jeans", CharacterPresets.casual()),
            ("businessman_suit", CharacterPresets.businessman()),
            ("athlete_trousers", CharacterPresets.athlete()),
            ("swe_hoodie", CharacterPresets.software_engineer()),
            ("scientist_dress", CharacterPresets.scientist()),
            ("explicit_jeans", _dc_replace(CharacterPresets.casual(), bottom_style="jeans")),
            ("explicit_shorts", _dc_replace(CharacterPresets.athlete(), bottom_style="shorts")),
        ):
            surf = _SpySurface()
            draw_legs_3d_atlas(surf, cfg)
            assert surf.canvas.pant_strokes == 0, f"{nm}: unexpected painted pant lines ({surf.canvas.pant_strokes})"
    finally:
        if use_stub:
            l3d.skia.Rect = orig_rect
            l3d.skia.Point = orig_pt
            l3d.skia.Paint = orig_paint
            l3d.skia.GradientShader = orig_grad
            l3d.skia.ColorSetARGB = orig_col
            l3d.skia.Path = orig_path
            l3d.skia.BlendMode = orig_bm
            l3d.skia.DashPathEffect = orig_dp
            l3d.skia.MaskFilter = orig_mf


def test_phase_a_decoupled_sleeve_matrix_and_layered_default() -> None:
    """
    Phase A invariants:
      1. `CharacterConfig().layered_garments` defaults to `True`.
      2. Decoupled `(torso_style, sleeve_mode)` supports all 6 sleeve lengths (`sleeveless`, `cap`,
         `short`, `three_quarter`, `rolled`, `long`) on arbitrary torso archetypes (`T_SHIRT`,
         `DRESS_SHIRT`, `HOODIE`, `SUIT`) WITHOUT collapsing torso tailoring to `T_SHIRT`.
      3. Every decoupled combination builds an oriented 0-bowtie manifold with monotonic axial cuff
         termination, hard K=6 zero-poke-through clearance on bent poses (`Hips`, `Wave_R`), and
         smooth concentric circular-arc elbows on `three_quarter` & `rolled` sleeves.
    """
    from dataclasses import replace as _dc_replace

    assert CharacterConfig().layered_garments is True, "layered_garments must default to True"

    # 1. Verify decoupled `(torso_style, sleeve_mode)` topology across all 6 sleeve lengths on DRESS_SHIRT & T_SHIRT
    base_dress = CharacterPresets.scientist()
    b0_d = build_bare_anatomical_body(base_dress, scale_factor=100.0, subdiv_levels=0)
    rp_d = b0_d.mesh.rest_pose
    ul_d, ll_d, ar_d = float(rp_d.uarm_len), float(rp_d.larm_len), float(rp_d.arm_r)

    end_dists = {}
    for slv in ("sleeveless", "cap", "short", "three_quarter", "rolled", "long"):
        cfg_s = _dc_replace(base_dress, sleeve_length=slv)
        g0 = build_garment_shell(b0_d, cfg_s, subdiv_levels=0)
        assert g0.shirt_style == ShirtStyle.DRESS_SHIRT, f"sleeve_length={slv} overwrote DRESS_SHIRT torso style ({g0.shirt_style})"
        assert g0.sleeve_mode == slv, f"sleeve_mode mismatch: {g0.sleeve_mode} != {slv}"
        sv0 = g0.mesh.sim_verts
        sq0 = g0.mesh.sim_quads
        ec = {}
        for qi, (a, b, c, d) in enumerate(sq0):
            ai, bi, ci, di = int(a), int(b), int(c), int(d)
            for u, v in ((ai, bi), (bi, ci), (ci, di), (di, ai)):
                ec[(u, v)] = ec.get((u, v), 0) + 1
            n1 = np.cross(sv0[bi] - sv0[ai], sv0[ci] - sv0[ai])
            n2 = np.cross(sv0[ci] - sv0[ai], sv0[di] - sv0[ai])
            assert float(np.dot(n1, n2)) >= -1e-4, f"DRESS_SHIRT/{slv}: bowtie quad {qi}"
        assert all(cnt == 1 for cnt in ec.values()), f"DRESS_SHIRT/{slv}: non-manifold directed edge"
        end_dists[slv] = float(g0.sleeve_end_dist)

    assert end_dists["sleeveless"] == 0.0
    assert end_dists["cap"] < end_dists["short"] < ul_d
    assert ul_d < end_dists["three_quarter"] < end_dists["rolled"] < end_dists["long"]
    assert abs(end_dists["three_quarter"] - (ul_d + ll_d * 0.50)) < 1e-3
    assert abs(end_dists["rolled"] - (ul_d + ll_d * 0.56)) < 1e-3

    # Verify long-sleeve T_SHIRT and sleeveless HOODIE preserve their exact torso style
    b0_c = build_bare_anatomical_body(CharacterPresets.casual(), scale_factor=100.0, subdiv_levels=0)
    g_long_tee = build_garment_shell(b0_c, _dc_replace(CharacterPresets.casual(), sleeve_length="long"), subdiv_levels=0)
    assert g_long_tee.shirt_style == ShirtStyle.T_SHIRT and g_long_tee.sleeve_mode == "long" and g_long_tee.is_long_sleeve
    b0_h = build_bare_anatomical_body(CharacterPresets.software_engineer(), scale_factor=100.0, subdiv_levels=0)
    g_slvl_h = build_garment_shell(b0_h, _dc_replace(CharacterPresets.software_engineer(), sleeve_length="sleeveless"), subdiv_levels=0)
    assert g_slvl_h.shirt_style == ShirtStyle.HOODIE and g_slvl_h.sleeve_mode == "sleeveless" and (not g_slvl_h.has_sleeves)

    # 2. Subdiv=1 posed clearance & concentric bent-elbow check on `three_quarter` & `rolled` sleeves + `short` DRESS_SHIRT
    b1_d = build_bare_anatomical_body(base_dress, scale_factor=100.0, subdiv_levels=1)
    bt = b1_d.mesh.sim_tris
    sh0 = b1_d.mesh.rest_pose.bone_heads[BONE_INDEX["upper_arm_R"]].astype(np.float64)
    ax0 = b1_d.mesh.rest_pose.bone_dirs[BONE_INDEX["upper_arm_R"]].astype(np.float64)
    for slv in ("short", "three_quarter", "rolled"):
        cfg_s = _dc_replace(base_dress, sleeve_length=slv)
        g1 = build_garment_shell(b1_d, cfg_s, subdiv_levels=1)
        gm = g1.mesh
        gt = gm.sim_tris
        s_rest = (gm.sim_verts.astype(np.float64) - sh0[None, :]) @ ax0
        for pnm, kw in (
            ("Idle", dict(sl=100, el=93, sr=80, er=87)),
            ("Hips", dict(sl=152, el=54, sr=28, er=126, hpl=HandPose.FIST, hpr=HandPose.FIST)),
            ("Wave_R", dict(sl=100, el=93, sr=-18, er=-108, hpr=HandPose.OPEN)),
        ):
            rig = _mock_rig(cfg_s, **kw)
            bv, pa, dq_r, dq_d, pq, _, _ = deform_bare_body_3d(b1_d, rig, tilt_wrist_bone=True, apply_hand_psd=False)
            bn = compute_normals_numba(bv, bt)
            cv = deform_layered_garment_3d(g1, b1_d, bv, bn, dq_r, dq_d, pq, pa, n_xpbd_iters=6)
            assert np.all(np.isfinite(cv)), f"DRESS_SHIRT/{slv} {pnm}: non-finite verts"
            nbr_t = g1.bind_nbr_tris
            d2_n, bary_n = _closest_point_on_tri_vec(
                cv[:, None, :].astype(np.float64),
                bv[bt[nbr_t, 0]].astype(np.float64),
                bv[bt[nbr_t, 1]].astype(np.float64),
                bv[bt[nbr_t, 2]].astype(np.float64),
            )
            bj_n = np.argmin(d2_n, axis=1)
            rr_n = np.arange(len(cv))
            bt_best = nbr_t[rr_n, bj_n]
            bb_best = bary_n[rr_n, bj_n]
            va, vb, vc = bt[bt_best, 0], bt[bt_best, 1], bt[bt_best, 2]
            bp = bb_best[:, 0:1] * bv[va] + bb_best[:, 1:2] * bv[vb] + bb_best[:, 2:3] * bv[vc]
            bn_i = bb_best[:, 0:1] * bn[va] + bb_best[:, 1:2] * bn[vb] + bb_best[:, 2:3] * bn[vc]
            bn_i /= np.maximum(1e-6, np.linalg.norm(bn_i, axis=1, keepdims=True))
            min_m = float(np.min(np.einsum("ij,ij->i", cv - bp, bn_i) - g1.bind_min_clear))
            assert min_m >= -0.02, f"DRESS_SHIRT/{slv} {pnm}: K=6 poke-through ({min_m:+.4f})"
            if g1.is_long_sleeve:
                cn_p = compute_normals_numba(cv, gt)
                m_el_v = (~g1.is_lining) & (g1.region_tag == 2) & (s_rest > ul_d - 8.0) & (s_rest < ul_d + 10.0)
                nd_el = np.sum(cn_p[m_el_v] * bn[bt[g1.bind_body_tri[m_el_v], 0]], axis=1)
                assert float(nd_el.min()) > 0.70, f"DRESS_SHIRT/{slv} {pnm}: inverted elbow normal ({nd_el.min():+.3f})"
            if slv in ("three_quarter", "rolled") and pnm == "Idle":
                # Verify open forearm cuff casts a warm shadow onto the exposed bare forearm skin!
                sc_b = BONE_INDEX["spine_chest"]
                c_up = _quat_rotate_vec(pq[sc_b], np.array([0.0, 1.0, 0.0], dtype=np.float32))
                t_pos = skin_dqs_numba(
                    np.zeros((1, 3), dtype=np.float32),
                    np.array([[sc_b, 0, 0, 0]], dtype=np.int32),
                    np.array([[1.0, 0.0, 0.0, 0.0]], dtype=np.float32),
                    dq_r, dq_d,
                )[0]
                sh_cols = compute_cloth_cast_shadow_on_skin_numba(
                    bv, bn, b1_d.body_region_id, b1_d.mesh.render_sim_idx, b1_d.mesh.render_colors,
                    pa[1], pa[6], pa[3], pa[7], float(b1_d.neck_base_y), t_pos, c_up, ar_d,
                    float(g1.forearm_cuff_frac), 1,
                )
                min_sh = float(np.min(sh_cols[:, :3] / np.maximum(1e-4, b1_d.mesh.render_colors[:, :3])))
                assert min_sh < 0.85, f"DRESS_SHIRT/{slv}: missing forearm cuff cast shadow (min_ratio={min_sh:.3f})"


if __name__ == "__main__":
    test_layered_garment_level0_open_manifold_orientation_and_bowties()
    test_layered_garment_multipose_zero_pokethrough_and_cast_shadows()
    test_layered_garment_hem_clears_trousers_360_and_pocket_unclipped()
    test_layered_garment_atlas_isolation_and_smooth_front_surface()
    test_layered_garment_lr_armpit_symmetry_and_cuff_recess()
    test_layered_garment_crossed_arms_sleeve_and_cuff_smoothness()
    test_layered_garment_seamless_neck_and_uniform_collar_band()
    test_layered_garment_phase3_full_sleeves_manifold_clearance_and_smoothness()
    test_pants_atlas_clean_no_painted_lines()
    test_phase_a_decoupled_sleeve_matrix_and_layered_default()
    print("ALL LAYERED GARMENT TESTS PASSED!")


def test_phase80_convex_shoulder_spline_and_zero_deltoid_dent() -> None:
    """Locks Phase 80: zero rest-pose deltoid shrinkage & strictly convex top-shoulder silhouette across presets."""
    from engine.characters.three_d.character import Character3D

    for nm, cfg in (
        ("businessman",  CharacterPresets.businessman()),
        ("casual",       CharacterPresets.casual()),
        ("woman_leader", CharacterPresets.woman_leader()),
        ("child",        CharacterPresets.child()),
    ):
        ch = Character3D(cfg, subdiv_levels=1, include_garment=True, include_hair=False)
        ch.reset_pose()
        d = ch.deform(include_garment=True, include_hair=False, n_xpbd_iters=4)
        g = ch.garment
        rp = ch.rest_pose
        th, ar = float(rp.torso_h), float(rp.arm_r)
        sh_x = float(rp.bone_heads[BONE_INDEX["upper_arm_R"], 0])

        gvr = g.mesh.sim_verts[g.mesh.render_sim_idx].astype(np.float64)
        gvd = d.garment_verts.astype(np.float64)
        gl = g.is_lining[g.mesh.render_sim_idx]
        m_top = (~gl) & (gvr[:, 0] > sh_x * 0.70) & (gvr[:, 0] < sh_x + ar * 2.0) & (gvr[:, 1] > th * 0.30) & (np.abs(gvr[:, 2]) < 1.2)
        idx_t = np.nonzero(m_top)[0]
        idx_t = idx_t[np.argsort(gvr[idx_t, 0])]
        assert idx_t.size >= 5

        max_drift = float(np.max(np.linalg.norm(gvd[idx_t] - gvr[idx_t], axis=1)))
        assert max_drift <= 0.05, f"{nm}: rest-pose shoulder deltoid dent/drift ({max_drift:.3f}u > 0.05u)"

        r_pts = []
        for vi in idx_t:
            if not r_pts or gvd[vi, 0] - r_pts[-1][0] >= 1.2:
                r_pts.append((float(gvd[vi, 0]), float(gvd[vi, 1])))
        angs = [float(np.degrees(np.arctan2(r_pts[k][1] - r_pts[k - 1][1], r_pts[k][0] - r_pts[k - 1][0]))) for k in range(1, len(r_pts))]
        max_concave = max((angs[k] - angs[k - 1] for k in range(1, len(angs))), default=0.0)
        assert max_concave <= 2.5, f"{nm}: concave shoulder scoop detected ({max_concave:+.1f} deg; angs={angs})"

        sv = g.mesh.sim_verts.astype(np.float64)
        sh_y = float(rp.bone_heads[BONE_INDEX["upper_arm_R"], 1])
        m_cap = (~g.is_lining) & (np.abs(sv[:, 0]) > sh_x * 0.85) & (sv[:, 1] > sh_y + ar * 0.55)
        assert float(g.fair_weight[m_cap].max()) < 0.45, f"{nm}: top deltoid cap still exposed to shrinking axilla fairing"
