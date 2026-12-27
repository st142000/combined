"""
Phase 69 Invariant Suite: Mathematically Realistic 3D Sagittal Body, Plumb-Line & Shoe Proportions.

Locks down:
  1. Unified `compute_torso_depth_base`, `compute_neck_z_center`, and `compute_foot_dimensions`
     shared across `manifold.py`, `body.py`, `garment.py`, `legs.py`, `head.py`, and `ik.py`.
  2. Realistic sagittal chest thickness relative to cranial depth (zero flat cardboard torso).
  3. Plumb-aligned head/ear/neck posture over the thoracic spine (zero forward-head jut).
  4. True sagittal spinal S-curve (lumbar hollow forward of posterior thoracic/pelvic contour).
  5. Anatomical sagittal leg taper (quad sweep -> gastrocnemius calf -> tapered ankle cuff).
  6. Grounded 3D shoe last proportions (~14-17% stature, ~25/75 heel-toe split, rounded toe box).
"""

import numpy as np

from engine.characters import Character3D, CharacterPresets
from engine.characters.three_d import (
    BONE_INDEX,
    compute_foot_contact_metrics,
    compute_foot_dimensions,
    compute_neck_z_center,
    compute_torso_depth_base,
)


def test_sagittal_torso_plumb_line_and_s_curve() -> None:
    """Verifies anatomical chest depth, ear plumb-line alignment, and lumbar S-curve across presets."""
    for pname in ("businessman", "woman_leader", "athlete", "child", "casual"):
        cfg = CharacterPresets.get(pname)
        ch = Character3D(cfg, subdiv_levels=1)
        d = ch.deform(n_xpbd_iters=2)
        sp = ch.head.specs
        bv = d.body_verts
        gv = d.garment_verts
        assert gv is not None

        head_z = bv[ch.body.body_region_id[ch.body.mesh.render_sim_idx] == 5, 2]
        skull_d = float(head_z.max() - head_z.min())

        chest_m = (bv[:, 1] > 0.0) & (bv[:, 1] < 20.0) & (np.abs(bv[:, 0]) < 15.0)
        gchest_m = (gv[:, 1] > 0.0) & (gv[:, 1] < 20.0) & (np.abs(gv[:, 0]) < 15.0)
        gwaist_m = (gv[:, 1] > -16.0) & (gv[:, 1] < -4.0) & (np.abs(gv[:, 0]) < 15.0)

        bare_chest_d = float(bv[chest_m, 2].max() - bv[chest_m, 2].min())
        grm_chest_d = float(gv[gchest_m, 2].max() - gv[gchest_m, 2].min())
        assert grm_chest_d >= skull_d * 0.64, f"{pname}: garment chest too thin ({grm_chest_d:.1f} vs skull {skull_d:.1f})"
        assert bare_chest_d >= 20.0, f"{pname}: bare chest too thin ({bare_chest_d:.1f})"

        # Ear canal sits near the torso vertical plumb line (never shoved far in front of chest)
        assert -1.0 <= float(sp.ear_z) <= 4.0, f"{pname}: ear plumb drifted (ear_z={sp.ear_z:+.2f})"

        # Lumbar back contour curves inward (+Z) compared to posterior thoracic chest
        chest_back_z = float(gv[gchest_m, 2].min())
        waist_back_z = float(gv[gwaist_m, 2].min())
        assert waist_back_z > chest_back_z + 0.8, (
            f"{pname}: flat back silhouette (waist_back_z={waist_back_z:+.2f} vs chest_back_z={chest_back_z:+.2f})"
        )


def test_sagittal_leg_taper_and_3d_shoe_last() -> None:
    """Verifies sagittal leg contour (thigh/calf/ankle) and realistic 3D shoe last proportions."""
    for pname in ("businessman", "casual", "woman_leader", "athlete"):
        cfg = CharacterPresets.get(pname)
        ch = Character3D(cfg, subdiv_levels=1, include_garment=False, include_hair=False)
        d = ch.deform(include_garment=False, include_hair=False)
        lv = d.legs_verts
        rp = ch.rest_pose
        is_dress = ch._is_dress_shoe()
        fm = compute_foot_contact_metrics(rp, is_dress=is_dress)

        stature = float(d.body_verts[:, 1].max() - lv[:, 1].min())
        shoe_m = lv[:, 1] < float(rp.bone_heads[BONE_INDEX["foot_L"], 1]) + 2.0
        shoe_v = lv[shoe_m]
        shoe_len = float(shoe_v[:, 2].max() - shoe_v[:, 2].min())
        len_ratio = shoe_len / max(1.0, stature)
        assert 0.135 <= len_ratio <= 0.180, f"{pname}: shoe length ratio {len_ratio:.3f} out of [0.135, 0.180]"

        # Heel accounts for ~24-28% of total shoe length behind the ankle axis
        heel_frac = abs(fm.heel_z) / max(1e-4, fm.toe_z - fm.heel_z)
        assert 0.22 <= heel_frac <= 0.30, f"{pname}: heel split {heel_frac:.3f} out of [0.22, 0.30]"

        # Toe-box front (z >= 0.85 * toe_z) has real vertical thickness above outsole (no knife-edge blade)
        sole_y = float(shoe_v[:, 1].min())
        toe_m = shoe_v[:, 2] >= fm.toe_z * 0.85
        toe_box_h = float(shoe_v[toe_m, 1].max() - sole_y)
        assert toe_box_h >= float(rp.leg_r) * 0.42, f"{pname}: flattened toe box ({toe_box_h:.2f}u)"

        # Sagittal ankle depth is noticeably trimmer than upper thigh depth (no uniform stovepipe)
        hip_y = float(rp.bone_heads[BONE_INDEX["thigh_L"], 1])
        ank_y = float(rp.bone_heads[BONE_INDEX["foot_L"], 1])
        thigh_m = (lv[:, 0] < 0.0) & (np.abs(lv[:, 1] - (hip_y - float(rp.uleg_len) * 0.35)) < 4.0)
        ank_m = (lv[:, 0] < 0.0) & (np.abs(lv[:, 1] - (ank_y + float(rp.leg_r) * 0.5)) < 3.0)
        thigh_d = float(lv[thigh_m, 2].max() - lv[thigh_m, 2].min())
        ank_d = float(lv[ank_m, 2].max() - lv[ank_m, 2].min())
        assert ank_d < thigh_d * 0.72, f"{pname}: leg lacks sagittal taper (ank={ank_d:.1f} vs thigh={thigh_d:.1f})"


def test_shared_sagittal_helpers_consistency() -> None:
    """Verifies exported shared helpers return finite, monotonic anatomical values."""
    td_slim = compute_torso_depth_base(54.0, 27.0, 76.0, CharacterPresets.woman_leader())
    td_avg = compute_torso_depth_base(58.0, 29.0, 76.0, CharacterPresets.businessman())
    td_ath = compute_torso_depth_base(70.0, 35.0, 76.0, CharacterPresets.athlete())
    assert 22.0 < td_slim < td_avg < td_ath < 40.0
    assert 0.5 < compute_neck_z_center(58.0) < 2.5
    ank_h, toe_z, ball_z, heel_z = compute_foot_dimensions(9.8, 98.0, is_dress=True)
    assert ank_h > 8.5 and heel_z < -8.0 and 0.0 < ball_z < toe_z < 30.0
