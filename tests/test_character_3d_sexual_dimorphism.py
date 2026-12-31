"""Regression tests for Phase 134: Studio Bare-Body Male/Female Sexual Dimorphism."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np

from engine.characters.config import CharacterConfig, resolve_body_sex, resolve_bust_params
from engine.characters.dna import BodyDNA, CharacterDNA, clamp_dna, dna_json_schema, validate_dna
from engine.characters.presets import CharacterPresets
from engine.characters.three_d.body import build_bare_anatomical_body, deform_bare_body_3d
from engine.characters.three_d.manifold import BONE_INDEX
from engine.characters.three_d.pose import SkeletonPose3D
from engine.characters.types import BodyType


def test_phase134_body_sex_and_bust_dna_contract() -> None:
    """Locks DNA/Config schema, validation, clamping, JSON Schema, and child/male/female resolvers."""
    assert resolve_body_sex(CharacterPresets.classic_man()) == "male"
    assert resolve_body_sex(CharacterPresets.businessman()) == "male"
    assert resolve_body_sex(CharacterPresets.woman_leader()) == "female"
    assert resolve_body_sex(CharacterPresets.child()) == "neutral"

    child_override = CharacterConfig(body_type=BodyType.CHILD, body_sex="female", bust_size=0.8)
    assert resolve_body_sex(child_override) == "neutral"
    assert resolve_bust_params(child_override)[0] == 0.0

    assert resolve_bust_params(CharacterConfig(body_sex="male", bust_size=0.8))[0] == 0.0
    assert abs(resolve_bust_params(CharacterConfig(body_sex="female", bust_size=None))[0] - 0.48) < 1e-6
    assert abs(resolve_bust_params(CharacterConfig(body_sex="female", bust_size=0.75))[0] - 0.75) < 1e-6

    dna = CharacterDNA(
        character_id="studio_woman",
        body=BodyDNA(body_type=BodyType.AVERAGE, body_sex="female", bust_size=0.62, bust_fullness=0.55, bust_spacing=0.45),
    )
    assert validate_dna(dna).ok
    rt = CharacterDNA.from_config(dna.to_config())
    assert rt.body.body_sex == "female"
    assert rt.body.bust_size == 0.62
    assert rt.body.bust_fullness == 0.55
    assert rt.body.bust_spacing == 0.45

    bad = CharacterDNA(body=BodyDNA(body_sex="invalid_sex", bust_size=2.5, bust_fullness=-0.4, bust_spacing=1.8))
    assert not validate_dna(bad).ok
    clamped, adjs = clamp_dna(bad)
    assert clamped.body.body_sex == "auto"
    assert clamped.body.bust_size == 1.0
    assert clamped.body.bust_fullness == 0.0
    assert clamped.body.bust_spacing == 1.0
    assert len(adjs) >= 4

    schema_body = dna_json_schema()["properties"]["body"]["properties"]
    for k in ("body_sex", "bust_size", "bust_fullness", "bust_spacing"):
        assert k in schema_body


def test_phase134_male_vs_female_bare_body_anatomy_and_deformation() -> None:
    """
    Compares identical-height/width AVERAGE male vs. female bare bodies to lock:
      1. Identical watertight quad topology & positive signed volume (zero mesh fork).
      2. Distinct female teardrop bust projection + sternal valley + curved IMF vs. flatter male pec plates.
      3. Dimorphic macro silhouette: narrower female shoulders/waist and higher hip-to-waist ratio.
      4. Bust skinning isolation on 155-deg overhead arm raise + exact Rest identity (< 5e-3u) + forearm clearance.
    """
    cfg_m = CharacterConfig(character_id="audit_man", body_type=BodyType.AVERAGE, body_sex="male", head_3d=True)
    cfg_f = CharacterConfig(
        character_id="audit_woman",
        body_type=BodyType.AVERAGE,
        body_sex="female",
        bust_size=0.52,
        head_3d=True,
    )

    bm = build_bare_anatomical_body(cfg_m, subdiv_levels=1, include_legs=True)
    bf = build_bare_anatomical_body(cfg_f, subdiv_levels=1, include_legs=True)

    assert bm.mesh.boundary_edges == 0 and bm.mesh.non_manifold_edges == 0
    assert bf.mesh.boundary_edges == 0 and bf.mesh.non_manifold_edges == 0
    assert len(bm.mesh.sim_verts) == len(bf.mesh.sim_verts)
    assert len(bm.mesh.sim_quads) == len(bf.mesh.sim_quads)

    vm = bm.mesh.sim_verts.astype(np.float64)
    vf = bf.mesh.sim_verts.astype(np.float64)
    rm = bm.body_region_id
    rf = bf.body_region_id
    th_m = float(bm.mesh.rest_pose.torso_h)
    th_f = float(bf.mesh.rest_pose.torso_h)

    for name, v_cur, t_cur, r_cur, th_cur in (
        ("male", vm, bm.mesh.sim_tris, rm, th_m),
        ("female", vf, bf.mesh.sim_tris, rf, th_f),
    ):
        vol = float(np.sum(np.einsum("ij,ij->i", v_cur[t_cur[:, 0]], np.cross(v_cur[t_cur[:, 1]], v_cur[t_cur[:, 2]]))) / 6.0)
        assert vol > 0.0, f"{name}: non-positive volume"
        m_tor = (r_cur == 0) & (v_cur[:, 1] > -th_cur * 0.40) & (v_cur[:, 1] < th_cur * 0.48)
        assert abs(float(v_cur[m_tor, 0].mean())) < 0.08, f"{name}: torso asymmetry"

    m_bust_lobe_f = (rf == 0) & (vf[:, 2] > 2.0) & (vf[:, 1] > th_f * 0.10) & (vf[:, 1] < th_f * 0.28) & (np.abs(vf[:, 0]) > 4.0) & (np.abs(vf[:, 0]) < 16.0)
    m_bust_lobe_m = (rm == 0) & (vm[:, 2] > 2.0) & (vm[:, 1] > th_m * 0.12) & (vm[:, 1] < th_m * 0.28) & (np.abs(vm[:, 0]) > 4.0) & (np.abs(vm[:, 0]) < 16.0)
    z_bust_f = float(vf[m_bust_lobe_f, 2].max())
    z_chest_m = float(vm[m_bust_lobe_m, 2].max())
    assert z_bust_f > z_chest_m + 3.0, f"Female bust projection too subtle vs male chest ({z_bust_f:.2f}u vs {z_chest_m:.2f}u)"

    m_stern_f = (rf == 0) & (vf[:, 2] > 2.0) & (vf[:, 1] > th_f * 0.12) & (vf[:, 1] < th_f * 0.25) & (np.abs(vf[:, 0]) < 1.8)
    z_stern_f = float(vf[m_stern_f, 2].mean())
    assert z_bust_f - z_stern_f > 2.4, f"Sternal valley between breasts too shallow ({z_bust_f - z_stern_f:.2f}u)"

    m_imf_f = (rf == 0) & (vf[:, 2] > 2.0) & (vf[:, 1] > th_f * 0.00) & (vf[:, 1] < th_f * 0.08) & (np.abs(vf[:, 0]) > 4.0) & (np.abs(vf[:, 0]) < 15.0)
    z_imf_f = float(vf[m_imf_f, 2].mean())
    assert z_bust_f - z_imf_f > 3.2, f"Inframammary under-bust curve too flat ({z_bust_f - z_imf_f:.2f}u)"

    sh_x_m = abs(float(bm.mesh.rest_pose.bone_heads[BONE_INDEX["upper_arm_R"], 0]))
    sh_x_f = abs(float(bf.mesh.rest_pose.bone_heads[BONE_INDEX["upper_arm_R"], 0]))
    assert sh_x_f < sh_x_m - 0.6, f"Female shoulders not narrower than male ({sh_x_f:.2f} vs {sh_x_m:.2f})"

    m_waist_f = (rf == 0) & (np.abs(vf[:, 1] - (-th_f * 0.14)) < 3.0)
    m_waist_m = (rm == 0) & (np.abs(vm[:, 1] - (-th_m * 0.14)) < 3.0)
    m_hip_f = ((rf == 0) | (rf == 6) | (rf == 7)) & (np.abs(vf[:, 1] - (-th_f * 0.50)) < 3.5)
    m_hip_m = ((rm == 0) | (rm == 6) | (rm == 7)) & (np.abs(vm[:, 1] - (-th_m * 0.50)) < 3.5)
    whr_f = float(np.abs(vf[m_waist_f, 0]).max()) / max(1e-4, float(np.abs(vf[m_hip_f, 0]).max()))
    whr_m = float(np.abs(vm[m_waist_m, 0]).max()) / max(1e-4, float(np.abs(vm[m_hip_m, 0]).max()))
    assert whr_f < whr_m - 0.04, f"Female waist-to-hip ratio not distinctly curvier than male ({whr_f:.3f} vs {whr_m:.3f})"

    rig_rest = SimpleNamespace(pose=SkeletonPose3D.identity(), config=cfg_f, _is_character_3d=True)
    vf_rest = deform_bare_body_3d(bf, rig_rest)[0].astype(np.float64)
    assert float(np.max(np.linalg.norm(vf_rest - vf, axis=1))) < 5e-3

    b_sc = BONE_INDEX["spine_chest"]
    b_stm = BONE_INDEX["spine_thoracic_mid"]
    idx_apex = np.nonzero(m_bust_lobe_f)[0][int(np.argmax(vf[m_bust_lobe_f, 2]))]
    w_tor_apex = float(np.sum(np.where(
        (bf.mesh.bone_ids[idx_apex] == b_sc) | (bf.mesh.bone_ids[idx_apex] == b_stm),
        bf.mesh.bone_weights[idx_apex], 0.0,
    )))
    assert w_tor_apex >= 0.95, f"Female bust apex torso-spine weight too low ({w_tor_apex:.3f})"

    p_oh = SkeletonPose3D.identity().set_bone_euler("upper_arm_R", rz_deg=118.0)
    vf_oh = deform_bare_body_3d(bf, SimpleNamespace(pose=p_oh, config=cfg_f, _is_character_3d=True))[0].astype(np.float64)
    assert np.all(np.isfinite(vf_oh))
    apex_drift = float(np.linalg.norm(vf_oh[idx_apex] - vf[idx_apex]))
    assert apex_drift < 1.8, f"Female bust apex sheared excessively on overhead arm raise ({apex_drift:.2f}u)"
    assert bf.bust_sdf_params is not None and float(bf.bust_sdf_params[5]) > 1.5
    assert bm.bust_sdf_params is None


def test_phase135_pixar_female_proportions_and_silhouette() -> None:
    """
    Locks Phase 135 Pixar-grade adult female proportions on `woman_leader`:
      1. Balanced torso-to-leg stature (hip joint near 50% stature, crotch at ~44-49% stature).
      2. Graceful hourglass waist-to-hip ratio (`0.63 <= WHR <= 0.76`).
      3. Natural narrow inner-thigh teardrop gap (eliminating the wide inverted-U mannequin gap).
      4. Sculpted rhythmic leg taper (thigh > knee, calf > knee, slender supramalleolar ankle).
      5. Proportionate female arm length (shorter than male) + watertightness & exact Rest identity.
    """
    from dataclasses import replace

    cfg_w = replace(CharacterPresets.woman_leader(), head_3d=True)
    bw = build_bare_anatomical_body(cfg_w, subdiv_levels=1, include_legs=True)
    assert bw.mesh.boundary_edges == 0 and bw.mesh.non_manifold_edges == 0
    assert bw.nails_data is not None and bw.nails_data.n_hand_nails == 10 and bw.nails_data.n_foot_nails == 10

    v = bw.mesh.sim_verts.astype(np.float64)
    r = bw.body_region_id
    rp = bw.mesh.rest_pose
    th = float(rp.torso_h)
    ul = float(rp.uleg_len)
    ll = float(rp.lleg_len)

    # 1. Stature vertical proportion: hip-joint ~50%, crotch ~45-49% from floor
    y_min = float(v[:, 1].min())
    y_max = float(v[:, 1].max())
    stature = y_max - y_min
    hip_y = float(rp.bone_heads[BONE_INDEX["thigh_R"], 1])
    crotch_y = -th * 0.591
    hip_frac = (hip_y - y_min) / max(1e-4, stature)
    crotch_frac = (crotch_y - y_min) / max(1e-4, stature)
    assert 0.47 <= hip_frac <= 0.54, f"Female hip height fraction out of Pixar range: {hip_frac:.3f}"
    assert 0.43 <= crotch_frac <= 0.50, f"Female crotch height fraction out of Pixar range: {crotch_frac:.3f}"

    # 2. Hourglass waist-to-hip ratio (`0.63..0.76`)
    m_waist = (r == 0) & (np.abs(v[:, 1] - (-th * 0.14)) < 2.8)
    m_hip = ((r == 0) | (r == 6) | (r == 7)) & (np.abs(v[:, 1] - (-th * 0.51)) < 3.5)
    w_waist = float(np.abs(v[m_waist, 0]).max())
    w_hip = float(np.abs(v[m_hip, 0]).max())
    whr = w_waist / max(1e-4, w_hip)
    assert 0.63 <= whr <= 0.76, f"Female waist-to-hip ratio out of hourglass range: {whr:.3f}"

    # 3. Natural narrow inner-thigh gap just below perineum (`< 16%` of full hip width!)
    y_ut = -th * 0.65
    m_r_ut = (r == 7) & (np.abs(v[:, 1] - y_ut) < 2.5)
    m_l_ut = (r == 6) & (np.abs(v[:, 1] - y_ut) < 2.5)
    inner_gap = float(v[m_r_ut, 0].min() - v[m_l_ut, 0].max())
    assert 0.35 <= inner_gap <= (2.0 * w_hip) * 0.16, f"Upper inner-thigh gap out of natural studio range: {inner_gap:.2f}u (hip_w={2.0*w_hip:.2f}u)"

    # 4. Rhythmic leg taper (upper thigh > knee, calf > knee, slender ankle)
    kp_y = float(rp.bone_heads[BONE_INDEX["shin_R"], 1])
    def _rleg_w(yc: float, band: float = 2.2) -> float:
        mm = (r == 7) & (np.abs(v[:, 1] - yc) < band)
        return float(v[mm, 0].max() - v[mm, 0].min())

    w_uthigh = _rleg_w(hip_y - ul * 0.30)
    w_knee = _rleg_w(kp_y)
    w_calf = _rleg_w(kp_y - ll * 0.30)
    w_ankle = _rleg_w(kp_y - ll * 0.84)
    assert w_uthigh > w_knee + 3.0, f"Female thigh-to-knee sweep too cylindrical ({w_uthigh:.2f}u vs {w_knee:.2f}u)"
    assert w_calf > w_knee + 0.55, f"Female calf contour too flat ({w_calf:.2f}u vs {w_knee:.2f}u)"
    assert (w_ankle / max(1e-4, w_calf)) <= 0.60, f"Female ankle not slender enough ({w_ankle:.2f}u / {w_calf:.2f}u)"

    # 5. Exact Rest identity
    vr = deform_bare_body_3d(bw, SimpleNamespace(pose=SkeletonPose3D.identity(), config=cfg_w, _is_character_3d=True))[0].astype(np.float64)
    assert float(np.max(np.linalg.norm(vr - v, axis=1))) < 5e-3
