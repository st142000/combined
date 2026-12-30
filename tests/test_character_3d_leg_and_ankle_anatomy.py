"""Regression tests for Phase 114: Studio Legs, Knees, Calves, Slender Ankles & Seamless Foot Connection."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import replace
from types import SimpleNamespace

import numpy as np

from engine.characters.presets import CharacterPresets
from engine.characters.three_d.body import build_bare_anatomical_body, deform_bare_body_3d
from engine.characters.three_d.legs import build_connected_legs
from engine.characters.three_d.manifold import BONE_INDEX
from engine.characters.three_d.nails import audit_hands_and_feet_proportions
from engine.characters.three_d.pose import SkeletonPose3D


def test_phase114_studio_legs_slender_ankles_and_foot_connection() -> None:
    """
    Locks Phase 114:
      1. Watertight welded bare manifolds (`0` boundary, `0` non-manifold, positive signed volume)
         across all 4 archetypes (`businessman`, `woman_leader`, `athlete`, `child`).
      2. Studio lower-limb proportions on Businessman L1:
           - Bony knee waist narrower than upper calf (`W_knee < W_calf - 0.4u`).
           - Slender supramalleolar ankle waist (`W_ankle / W_calf in [0.54..0.64]`, down from `0.75` pre-114!).
           - True anatomical oval ankle cross-section (deeper front-to-back than wide: `D_z / W_x >= 1.12`, vs `0.87` pre-114!).
           - Distinct malleoli bony flare (`W_malleoli >= W_ankle_neck + 0.12u`).
           - Seamless foot integration (`heel_to_ball_width in [0.55..0.80]`, `5` separated toes, `20/20` watertight 3D nails).
      3. Exact Rest pose identity (`< 5e-3u`) and clean deformation under Deep Knee Crouch (`118 deg`)
         + Tiptoe Push-Off (`36 deg / -30 deg`).
      4. Standalone `bare_mode=True` and clothed `bare_mode=False` legs remain watertight.
    """
    # 1. Multi-archetype L0 watertightness & positive signed volume
    for pname, fn_p in (
        ("businessman", CharacterPresets.businessman),
        ("woman_leader", CharacterPresets.woman_leader),
        ("athlete", CharacterPresets.athlete),
        ("child", CharacterPresets.child),
    ):
        cfg_a = replace(fn_p(), head_3d=True)
        b0 = build_bare_anatomical_body(cfg_a, subdiv_levels=0, include_legs=True)
        v0 = b0.mesh.sim_verts.astype(np.float64)
        t0 = b0.mesh.sim_tris
        vol = float(np.sum(np.einsum("ij,ij->i", v0[t0[:, 0]], np.cross(v0[t0[:, 1]], v0[t0[:, 2]]))) / 6.0)
        assert b0.mesh.boundary_edges == 0 and b0.mesh.non_manifold_edges == 0, f"{pname}: non-watertight legs!"
        assert vol > 0.0, f"{pname}: non-positive volume ({vol})"

    # 2. L1 Businessman studio proportions & seamless foot connection
    cfg = replace(CharacterPresets.businessman(), head_3d=True)
    b1 = build_bare_anatomical_body(cfg, subdiv_levels=1, include_legs=True)
    m = b1.mesh
    rp = m.rest_pose
    v = m.sim_verts.astype(np.float64)
    t1 = m.sim_tris
    bh = rp.bone_heads.astype(np.float64)
    assert m.boundary_edges == 0 and m.non_manifold_edges == 0

    vr = deform_bare_body_3d(b1, SimpleNamespace(pose=SkeletonPose3D.identity(), config=cfg, _is_character_3d=True))[0].astype(np.float64)
    assert float(np.max(np.linalg.norm(vr - v, axis=1))) < 5e-3

    kn_y = float(bh[BONE_INDEX["shin_R"], 1])
    ank_y = float(bh[BONE_INDEX["foot_R"], 1])
    sole_y = float(bh[BONE_INDEX["root"], 1])
    lr = float(rp.leg_r)
    ll = float(rp.lleg_len)
    rf = v[:, 0] > 0.0

    def _span(y_t: float, band: float = 1.8) -> tuple[float, float]:
        mm = rf & (np.abs(v[:, 1] - y_t) < band)
        assert np.any(mm), f"No right-leg verts near y={y_t:.2f}"
        return float(v[mm, 0].max() - v[mm, 0].min()), float(v[mm, 2].max() - v[mm, 2].min())

    w_knee, _ = _span(kn_y)
    w_calf, _ = _span(kn_y - ll * 0.27)
    w_supra, d_supra = _span(kn_y - ll * 0.84)
    w_neck, d_neck = _span(ank_y + lr * 0.16, band=1.6)
    w_mal, _ = _span(sole_y + lr * 0.86, band=1.3)

    assert w_knee < w_calf - 0.40, f"Knee waist ({w_knee:.2f}u) not slimmer than calf ({w_calf:.2f}u)"
    ank_ratio = w_supra / max(1e-4, w_calf)
    assert 0.52 <= ank_ratio <= 0.65, f"Supramalleolar ankle/calf ratio out of studio range: {ank_ratio:.3f}"
    assert (d_supra / max(1e-4, w_supra)) >= 1.12, f"Ankle cross-section not deeper than wide (D/W={d_supra/w_supra:.2f})"
    assert (d_neck / max(1e-4, w_neck)) <= 1.32, f"Ankle neck overly thick in side profile (D/W={d_neck/w_neck:.2f})"
    assert w_mal >= w_neck + 0.12, f"Malleoli ({w_mal:.2f}u) failed to flare beyond slender ankle neck ({w_neck:.2f}u)"

    # Foot & 20-nail scorecard stays spotless
    rep = audit_hands_and_feet_proportions(b1)
    assert rep["foot"]["n_toes_detected"] == 5
    assert 0.55 <= rep["foot"]["heel_to_ball_width"] <= 0.80
    assert rep["foot"]["medial_arch_clearance"] > 0.55
    assert rep["foot"]["floor_contact_err"] < 0.25
    assert rep["nails"]["total_nails"] == 20
    assert rep["nails"]["boundary_edges"] == 0 and rep["nails"]["non_manifold_edges"] == 0

    # 3. Deep Knee Crouch 118 deg + Tiptoe Push-Off 36/-30 deg deformation quality
    e_to_t = defaultdict(list)
    for ti, (a, bv, cv) in enumerate(t1):
        for u_e, v_e in ((a, bv), (bv, cv), (cv, a)):
            e_to_t[(min(u_e, v_e), max(u_e, v_e))].append(ti)
    edges_all = np.array(list(e_to_t.keys()), dtype=np.int32)
    e_mid = 0.5 * (v[edges_all[:, 0]] + v[edges_all[:, 1]])
    e_adj0 = np.array([e_to_t[(u_e, v_e)][0] if len(e_to_t[(u_e, v_e)]) == 2 else -1 for u_e, v_e in edges_all], dtype=np.int32)
    e_adj1 = np.array([e_to_t[(u_e, v_e)][1] if len(e_to_t[(u_e, v_e)]) == 2 else -1 for u_e, v_e in edges_all], dtype=np.int32)

    p_crouch = SkeletonPose3D.identity()
    p_crouch.set_bone_euler("thigh_L", rx_deg=-68.0)
    p_crouch.set_bone_euler("shin_L", rx_deg=118.0)
    p_crouch.set_bone_euler("foot_L", rx_deg=-22.0)
    p_crouch.set_bone_euler("foot_R", rx_deg=36.0)
    p_crouch.set_bone_euler("toe_R", rx_deg=-30.0)
    vc = deform_bare_body_3d(b1, SimpleNamespace(pose=p_crouch, config=cfg, _is_character_3d=True))[0].astype(np.float64)
    assert np.all(np.isfinite(vc))

    fn = np.cross(vc[t1[:, 1]] - vc[t1[:, 0]], vc[t1[:, 2]] - vc[t1[:, 0]])
    fn /= np.maximum(1e-8, np.linalg.norm(fn, axis=1, keepdims=True))
    em_kn = (e_mid[:, 0] < 0.0) & (np.abs(e_mid[:, 1] - kn_y) < 16.0) & (e_adj0 >= 0)
    em_an = (e_mid[:, 0] > 0.0) & (np.abs(e_mid[:, 1] - ank_y) < 12.0) & (e_adj0 >= 0)
    dih_kn = np.degrees(np.arccos(np.clip(np.sum(fn[e_adj0[em_kn]] * fn[e_adj1[em_kn]], axis=1), -1.0, 1.0)))
    dih_an = np.degrees(np.arccos(np.clip(np.sum(fn[e_adj0[em_an]] * fn[e_adj1[em_an]], axis=1), -1.0, 1.0)))
    assert float(np.percentile(dih_kn, 95)) <= 34.0, f"Knee crouch p95 dihedral regressed: {np.percentile(dih_kn, 95):.1f} deg"
    assert float(np.percentile(dih_an, 95)) <= 36.0, f"Ankle tiptoe p95 dihedral regressed: {np.percentile(dih_an, 95):.1f} deg"

    # 4. Standalone bare & clothed legs remain watertight
    lg_b = build_connected_legs(cfg, subdiv_levels=0, bare_mode=True)
    lg_c = build_connected_legs(cfg, subdiv_levels=0, bare_mode=False)
    assert lg_b.mesh.boundary_edges == 0 and lg_b.mesh.non_manifold_edges == 0
    assert lg_c.mesh.boundary_edges == 0 and lg_c.mesh.non_manifold_edges == 0
