"""
Phase 42 Invariant Suite: 3D Facial Animation (Blinks, Squints, Gaze Lid-Follow & Visemes).

Verifies:
  1. Exact zero-overhead neutral identity (neutral pose produces bit-identical vertices).
  2. Symmetric blink & asymmetric wink (`blink_L=1.0, blink_R=0.0`):
       - Left upper eyelid & upper eyelashes sweep downward to seal the fissure while right eye stays open.
       - Hard spherical corneal-clearance invariant: ZERO eyeball or corneal-dome clipping on
         anterior welded eyelids (`r / eye_r >= 1.018`), eyelashes (`>= 1.045`), and wet meniscus (`>= 1.020`)
         across `blink = 0.0, 0.5, 1.0`, `squint = 1.0`, `eye_wide = 1.0`, AND extreme gaze, while
         deep recessed conjunctival socket-floor vertices (`r_rest < 0.92 * eye_r`) stay untouched!
       - Dynamic upper-lid cast shadow darkens upper eyeball as lid descends.
  3. Automatic vertical gaze lid-follow (looking down lowers upper lid; looking up raises it).
  4. All 9 Rhubarb/SpeechSync visemes (`X`, `A`..`H`) & TMJ jaw rotation:
       - `viseme_D` (`AA`) opens chin & lower dental arch cleanly while upper teeth stay fixed.
       - `viseme_F` (`OO`) narrows mouth width and protrudes lips forward (`+Z`).
       - `mouth_smile` lifts & widens mouth corners; `viseme_G` (`F/V`) tucks lower lip inward.
  5. ARKit blendshape alias compatibility (`eyeBlinkLeft`, `jawOpen`, `mouthSmileLeft`, `browOuterUpRight`)
     + conformal eyebrow articulation.
  6. Combined 3D locomotion + talking + blinking + legacy `PuppetCharacter(head_3d=True)` parity!
"""

import numpy as np

from engine.characters import Character3D, CharacterPresets, VISEME_BLENDSHAPES
from engine.characters.three_d import (
    deform_bare_body_3d,
    deform_head_3d,
    deform_head_3d_eye_accessories,
    resolve_facial_state_3d,
)


def _check_eye_clearance(ch: Character3D, d_rest, d, label: str) -> None:
    """Asserts strict spherical globe clearance on anterior welded eyelids, eyelashes, and wet tear meniscus."""
    sp = ch.head.specs
    eye_r = float(sp.eye_r)
    bv_rest = d_rest.body_verts.astype(np.float64)
    bv = d.body_verts.astype(np.float64)

    for is_r, sgn in ((False, -1.0), (True, 1.0)):
        ctr = np.array([sgn * float(sp.eye_x), float(sp.eye_y), float(sp.eye_cz)], dtype=np.float64)

        lv = d.head_eyelash_verts.astype(np.float64)
        lm = (lv[:, 0] >= 0.0) if is_r else (lv[:, 0] < 0.0)
        r_lash = np.linalg.norm(lv[lm] - ctr[None, :], axis=1) / eye_r
        assert float(r_lash.min()) >= 1.045, f"{label} {'R' if is_r else 'L'} eyelash clipped globe ({r_lash.min():.4f})"

        wv = d.head_eye_wet_verts.astype(np.float64)
        wm = (wv[:, 0] >= 0.0) if is_r else (wv[:, 0] < 0.0)
        r_wet = np.linalg.norm(wv[wm] - ctr[None, :], axis=1) / eye_r
        assert float(r_wet.min()) >= 1.020, f"{label} {'R' if is_r else 'L'} eye_wet clipped globe ({r_wet.min():.4f})"

        rel_r0 = bv_rest - ctr[None, :]
        r0 = np.linalg.norm(rel_r0, axis=1)
        rel = bv - ctr[None, :]
        bm_ant = (
            ((bv_rest[:, 0] >= 0.0) if is_r else (bv_rest[:, 0] < 0.0))
            & (r0 >= eye_r * 0.96)
            & (rel_r0[:, 2] > eye_r * 0.25)
            & (np.abs(rel_r0[:, 0]) < float(sp.eye_open_rx) * 1.15)
            & (np.abs(rel_r0[:, 1]) < float(sp.eye_open_ry) * 1.65)
        )
        assert np.any(bm_ant)
        r_lid = np.linalg.norm(rel[bm_ant], axis=1) / eye_r
        assert float(r_lid.min()) >= 1.018, f"{label} {'R' if is_r else 'L'} eyelid clipped globe ({r_lid.min():.4f})"

        bm_deep = (
            ((bv_rest[:, 0] >= 0.0) if is_r else (bv_rest[:, 0] < 0.0))
            & (r0 < eye_r * 0.92)
            & (rel_r0[:, 2] > 0.0)
            & (np.abs(rel_r0[:, 0]) < float(sp.eye_open_rx) * 1.15)
            & (np.abs(rel_r0[:, 1]) < float(sp.eye_open_ry) * 1.65)
        )
        if np.any(bm_deep):
            deep_drift = float(np.linalg.norm(bv[bm_deep] - bv_rest[bm_deep], axis=1).max())
            assert deep_drift < 1e-4, f"{label} {'R' if is_r else 'L'} deep socket floor shifted ({deep_drift:.4f}u)"


def test_neutral_facial_bypass_is_exact_identity() -> None:
    """Neutral FacialState3D produces bit-identical vertices with zero drift."""
    ch = Character3D.from_preset("businessman", subdiv_levels=0, include_garment=False, include_hair=False)
    fs = resolve_facial_state_3d(ch)
    assert fs.is_neutral()
    d0 = ch.deform(include_garment=False, include_hair=False)
    ch.set_blink(0.0).set_viseme("X", 1.0)
    d1 = ch.deform(include_garment=False, include_hair=False)
    assert np.array_equal(d0.body_verts, d1.body_verts)
    assert np.array_equal(d0.head_eyelash_verts, d1.head_eyelash_verts)
    assert np.array_equal(d0.head_mouth_verts, d1.head_mouth_verts)


def test_blink_wink_squint_wide_and_zero_cornea_clipping() -> None:
    """Verifies bilateral & asymmetric wink closure, eyelash tracking, shadow sync, and zero globe clips."""
    ch = Character3D.from_preset("businessman", subdiv_levels=1, include_garment=False, include_hair=False)
    sp = ch.head.specs
    d_open = ch.deform(include_garment=False, include_hair=False)

    ch.set_blink(left=1.0, right=0.0)
    d_wink = ch.deform(include_garment=False, include_hair=False)
    _check_eye_clearance(ch, d_open, d_wink, "wink_L")

    lv0, lv1 = d_open.head_eyelash_verts, d_wink.head_eyelash_verts
    l_up = (lv0[:, 0] < 0.0) & (lv0[:, 1] > float(sp.eye_y))
    r_up = (lv0[:, 0] > 0.0) & (lv0[:, 1] > float(sp.eye_y))
    l_drop = float((lv0[l_up, 1] - lv1[l_up, 1]).max())
    r_diff = float(np.linalg.norm(lv1[r_up] - lv0[r_up], axis=1).max())
    assert l_drop > float(sp.eye_open_ry) * 0.95, f"Left upper lashes barely moved on blink: {l_drop:.3f}u"
    assert r_diff < 1e-4, f"Right eye moved during left-only wink: {r_diff:.5f}u"

    n_eye_l = len(ch.head.eye_verts_l)
    lum_l_open = float(d_open.head_eye_colors[:n_eye_l, :3].mean())
    lum_l_shut = float(d_wink.head_eye_colors[:n_eye_l, :3].mean())
    lum_r_open = float(d_open.head_eye_colors[n_eye_l:, :3].mean())
    lum_r_shut = float(d_wink.head_eye_colors[n_eye_l:, :3].mean())
    assert lum_l_shut < lum_l_open - 0.02, f"Upper-lid cast shadow did not deepen on blink ({lum_l_shut:.4f} vs {lum_l_open:.4f})"
    assert abs(lum_r_shut - lum_r_open) < 1e-5

    for label, setup in (
        ("half_blink", lambda c: c.clear_facial_blendshapes().set_blink(0.5)),
        ("full_blink_gaze", lambda c: c.clear_facial_blendshapes().set_blink(1.0).set_gaze(5.0, 4.0)),
        ("squint", lambda c: c.clear_facial_blendshapes().set_gaze(0.0, 0.0).set_squint(1.0)),
        ("eye_wide", lambda c: c.clear_facial_blendshapes().set_blendshape("eye_wide", 1.0)),
        ("gaze_down_follow", lambda c: c.clear_facial_blendshapes().set_gaze(0.0, 4.0)),
    ):
        setup(ch)
        d = ch.deform(include_garment=False, include_hair=False)
        assert np.all(np.isfinite(d.body_verts)) and np.all(np.isfinite(d.head_eyelash_verts))
        _check_eye_clearance(ch, d_open, d, label)


def test_visemes_jaw_teeth_and_arkit_aliases() -> None:
    """Tests all 9 Rhubarb visemes, lower teeth TMJ pivot, lip protrusion/smile/tuck, and ARKit aliases."""
    ch = Character3D.from_preset("woman_leader", subdiv_levels=1, include_garment=False, include_hair=False)
    sp = ch.head.specs
    d_rest = ch.deform(include_garment=False, include_hair=False)

    for v_let in VISEME_BLENDSHAPES:
        ch.clear_facial_blendshapes().set_viseme(v_let, 1.0)
        d = ch.deform(include_garment=False, include_hair=False)
        assert np.all(np.isfinite(d.body_verts)) and np.all(np.isfinite(d.head_mouth_verts))

    ch.clear_facial_blendshapes().set_viseme("D", 1.0)
    d_open = ch.deform(include_garment=False, include_hair=False)
    pr = ch.head.mouth_part_ranges
    assert pr is not None and {"upper_gums", "upper_teeth", "lower_gums", "lower_teeth", "tongue", "backdrop"} <= set(pr.keys())
    ut0, ut1 = pr["upper_teeth"]
    lt0, lt1 = pr["lower_teeth"]
    tg0, tg1 = pr["tongue"]
    up_teeth_err = float(np.linalg.norm(d_open.head_mouth_verts[ut0:ut1] - d_rest.head_mouth_verts[ut0:ut1], axis=1).max())
    lo_teeth_drop = float((d_rest.head_mouth_verts[lt0:lt1, 1] - d_open.head_mouth_verts[lt0:lt1, 1]).mean())
    assert up_teeth_err < 1e-4, f"Upper teeth moved during jaw open: {up_teeth_err:.5f}u"
    assert lo_teeth_drop > 1.4, f"Lower teeth did not drop cleanly on viseme D: {lo_teeth_drop:.3f}u"

    role_r = ch.body.mouth_vert_role[ch.body.mesh.render_sim_idx]
    assert role_r is not None
    up_mid = (role_r == 1) & (np.abs(d_rest.body_verts[:, 0]) < 1.2)
    lo_mid = (role_r == 2) & (np.abs(d_rest.body_verts[:, 0]) < 1.2)
    rest_gap = float(d_rest.body_verts[up_mid, 1].min() - d_rest.body_verts[lo_mid, 1].max())
    open_gap = float(d_open.body_verts[up_mid, 1].min() - d_open.body_verts[lo_mid, 1].max())
    assert abs(rest_gap) < 0.22, f"Closed mouth lips should seal cleanly at rest (gap={rest_gap:+.3f}u)"
    assert 2.2 < open_gap < 4.5, f"Open viseme D aperture out of organic speech range (gap={open_gap:.3f}u)"

    ch.clear_facial_blendshapes().set_viseme("H", 1.0)
    d_h = ch.deform(include_garment=False, include_hair=False)
    ch.clear_facial_blendshapes().set_blendshape("jaw_open", 0.42)
    d_h_noj = ch.deform(include_garment=False, include_hair=False)
    assert float(d_h.head_mouth_verts[tg0:tg1, 1].max() - d_h_noj.head_mouth_verts[tg0:tg1, 1].max()) > 0.8

    bv0, bv1 = d_rest.body_verts, d_open.body_verts
    chin_m = (bv0[:, 2] > float(sp.head_cz) + 5.0) & (np.abs(bv0[:, 0]) < 2.5) & (bv0[:, 1] < float(sp.chin_y) + 3.0) & (bv0[:, 1] > float(sp.chin_y) - 1.0)
    assert np.any(chin_m)
    chin_drop = float((bv0[chin_m, 1] - bv1[chin_m, 1]).mean())
    assert chin_drop > 0.9, f"3D chin did not drop on viseme D: {chin_drop:.3f}u"

    ch.clear_facial_blendshapes().set_viseme("F", 1.0)
    d_oo = ch.deform(include_garment=False, include_hair=False)
    lip_ctr_m = (bv0[:, 2] > float(sp.head_cz) + 6.0) & (np.abs(bv0[:, 0]) < 2.0) & (np.abs(bv0[:, 1] - float(sp.mouth_y)) < 1.2)
    lip_dz = float((d_oo.body_verts[lip_ctr_m, 2] - bv0[lip_ctr_m, 2]).mean())
    assert lip_dz > 0.35, f"Pursed viseme F lip protrusion too small: {lip_dz:.3f}u"

    ch.clear_facial_blendshapes().set_facial_blendshapes({
        "eyeBlinkLeft": 0.9,
        "jawOpen": 0.6,
        "mouthSmileLeft": 0.8,
        "browOuterUpRight": 1.0,
    })
    fs_ak = resolve_facial_state_3d(ch)
    assert abs(fs_ak.blink_L - 0.9) < 1e-5 and fs_ak.blink_R == 0.0
    assert abs(fs_ak.jaw_open - 0.6) < 1e-5
    assert abs(fs_ak.mouth_smile - 0.8) < 1e-5
    assert abs(fs_ak.brow_up_R - 1.0) < 1e-5
    d_ak = ch.deform(include_garment=False, include_hair=False)
    br_r_m = d_rest.head_brow_verts[:, 0] > 0.0
    assert float((d_ak.head_brow_verts[br_r_m, 1] - d_rest.head_brow_verts[br_r_m, 1]).mean()) > 0.30


def test_locomotion_plus_talking_and_legacy_rig_parity() -> None:
    """Verifies simultaneous walk + blink + lip-sync on Character3D AND legacy PuppetCharacter(head_3d=True)."""
    ch = Character3D.from_preset("athlete", subdiv_levels=0, include_garment=False, include_hair=True)
    ch.pose_walk(0.25).set_talk_state(openness=0.65, blink=0.75, viseme_from="C", viseme_to="D", viseme_blend=0.5)
    d = ch.deform(include_garment=False, include_hair=True)
    assert np.all(np.isfinite(d.body_verts)) and np.all(np.isfinite(d.legs_verts)) and np.all(np.isfinite(d.hair_cap_verts))

    from dataclasses import replace
    from engine.characters.two_d import PuppetCharacter

    cfg = replace(CharacterPresets.businessman(), head_3d=True)
    rig = PuppetCharacter(config=cfg, scale_factor=100.0)
    ch_ref = Character3D(cfg, scale_factor=100.0, subdiv_levels=0, include_garment=False, include_hair=False)

    sv_neu, _, dq_r0, dq_d0, pq0, _, _ = deform_bare_body_3d(ch_ref.body, rig, tilt_wrist_bone=True, apply_hand_psd=False)
    _, _, _, _, _, _, _, _, hm0, _ = deform_head_3d(ch_ref.head, rig, dq_r0, dq_d0, pq0, skip_skin=True)
    lash0, _, _, _, _ = deform_head_3d_eye_accessories(ch_ref.head, dq_r0, dq_d0, pq0)

    rig.set_talk_state(openness=0.75, blink=1.0, viseme_from="D")
    sv_talk, _, dq_r1, dq_d1, pq1, _, _ = deform_bare_body_3d(ch_ref.body, rig, tilt_wrist_bone=True, apply_hand_psd=False)
    _, _, _, _, _, _, _, _, hm1, _ = deform_head_3d(ch_ref.head, rig, dq_r1, dq_d1, pq1, skip_skin=True)
    lash1, _, _, _, _ = deform_head_3d_eye_accessories(ch_ref.head, dq_r1, dq_d1, pq1)

    assert float(np.linalg.norm(sv_talk - sv_neu, axis=1).max()) > 1.0
    assert float(np.linalg.norm(hm1 - hm0, axis=1).max()) > 1.0
    assert float(np.linalg.norm(lash1 - lash0, axis=1).max()) > 0.8


def test_monotonic_unfolding_blink_and_zero_cheek_pinch_pucker() -> None:
    """Locks Phase 45 mathematical invariants: strictly monotonic upper-lid blink (0 double fold) & zero cheek shear on OO."""
    ch = Character3D.from_preset("businessman", subdiv_levels=1, include_garment=False, include_hair=False)
    sp = ch.head.specs
    d0 = ch.deform(include_garment=False, include_hair=False)

    ch.set_blink(1.0)
    d_bl = ch.deform(include_garment=False, include_hair=False)
    ctr_l = np.array([-float(sp.eye_x), float(sp.eye_y), float(sp.eye_cz)], dtype=np.float64)
    bv0 = d0.body_verts.astype(np.float64)
    bv1 = d_bl.body_verts.astype(np.float64)
    rel0 = bv0 - ctr_l[None, :]
    r0 = np.linalg.norm(rel0, axis=1)
    m_up_c = (
        (bv0[:, 0] < 0.0) & (np.abs(rel0[:, 0]) < 0.30) & (rel0[:, 2] > float(sp.eye_r) * 0.45)
        & (r0 >= float(sp.eye_r) * 0.98) & (rel0[:, 1] > float(sp.eye_open_ry) * 0.85)
        & (rel0[:, 1] < float(sp.eye_open_ry) * 2.55)
    )
    assert np.sum(m_up_c) >= 4
    ay0 = np.arcsin(np.clip(rel0[m_up_c, 1] / r0[m_up_c], -1.0, 1.0))
    rel1 = bv1[m_up_c] - ctr_l[None, :]
    ay1 = np.arcsin(np.clip(rel1[:, 1] / np.linalg.norm(rel1, axis=1), -1.0, 1.0))
    order = np.argsort(ay0)
    ay0_s, ay1_s = ay0[order], ay1[order]
    for i_a in range(len(ay0_s)):
        for i_b in range(i_a + 1, len(ay0_s)):
            if (ay0_s[i_b] - ay0_s[i_a]) >= np.radians(1.5):
                assert ay1_s[i_b] >= ay1_s[i_a] - np.radians(0.8), (
                    f"Upper lid folded over itself on blink: ay0=({np.degrees(ay0_s[i_a]):.1f},{np.degrees(ay0_s[i_b]):.1f}) "
                    f"-> ay1=({np.degrees(ay1_s[i_a]):.1f},{np.degrees(ay1_s[i_b]):.1f})"
                )

    ch.reset_pose().set_viseme("F", 1.0)
    d_oo = ch.deform(include_garment=False, include_hair=False)
    bv_oo = d_oo.body_verts.astype(np.float64)
    chk_oo = (
        (bv0[:, 2] > float(sp.head_cz) + 6.0)
        & (np.abs(bv0[:, 0] - float(sp.mouth_half_w) * 1.35) < 0.65)
        & (np.abs(bv0[:, 1] - float(sp.mouth_y)) < float(sp.mouth_half_w) * 1.15)
    )
    assert np.sum(chk_oo) >= 4
    y_oo = bv0[chk_oo, 1]
    dx_oo = bv_oo[chk_oo, 0] - bv0[chk_oo, 0]
    ord_y = np.argsort(y_oo)
    ys, dxs = y_oo[ord_y], dx_oo[ord_y]
    slopes = [
        abs(dxs[j] - dxs[i]) / max(0.35, abs(ys[j] - ys[i]))
        for i in range(len(ys)) for j in range(i + 1, len(ys))
        if abs(ys[j] - ys[i]) >= 0.45
    ]
    max_shear = max(slopes) if slopes else 0.0
    assert max_shear < 0.38, f"Viseme F OO creates horizontal cheek pinch crease (max |d(dx)/dy|={max_shear:.3f})"


def test_exact_lid_deltas_partial_clamp_broadcast_and_stress_poses() -> None:
    """Locks partial-mask scaling in `_eval_exact_lid_deltas_at_u` so mixed blink/squint/gaze never raises broadcast errors."""
    from engine.characters.three_d.facial import FacialState3D, _eval_exact_lid_deltas_at_u

    ch = Character3D.from_preset("businessman", subdiv_levels=1, include_garment=False, include_hair=False)
    sp = ch.head.specs

    # Directly test vector `u_ap` where only a subset of stations trigger `close_sum > max_close_u`
    u_vec = np.linspace(-1.0, 1.0, 257, dtype=np.float64)
    st_over = FacialState3D(blink_L=0.95, blink_R=0.95, squint_L=0.85, squint_R=0.85, gaze_pitch_rad=0.32)
    for is_r in (False, True):
        du, dl, ay_u, ay_l = _eval_exact_lid_deltas_at_u(u_vec, sp, st_over, ch.config, is_right=is_r)
        assert du.shape == u_vec.shape and dl.shape == u_vec.shape
        assert np.all(np.isfinite(du)) and np.all(np.isfinite(dl))

    # End-to-end deformation across extreme blink + squint + gaze + mouth combinations
    for setup_fn in (
        lambda c: c.reset_pose().set_blink(1.0),
        lambda c: c.reset_pose().set_blink(left=1.0, right=0.0),
        lambda c: c.reset_pose().set_squint(0.85).set_gaze(4.0, 2.0),
        lambda c: c.reset_pose().set_blink(0.95).set_squint(0.85).set_gaze(-12.0, 18.0),
        lambda c: c.reset_pose().set_facial_blendshapes({"mouth_smile": 0.9, "brow_up_L": 0.65, "brow_up_R": 0.65}),
    ):
        setup_fn(ch)
        d = ch.deform(include_garment=False, include_hair=False)
        assert np.all(np.isfinite(d.body_verts))
        assert np.all(np.isfinite(d.head_eyelash_verts))
        assert np.all(np.isfinite(d.head_eye_wet_verts))
        assert np.all(np.isfinite(d.head_mouth_verts))


def test_pass1_airtight_closed_mouth_recessed_teeth_and_locked_eyelid_lashes() -> None:
    """Locks Pass 1 studio realism invariants: 0-slit closed mouth, backward-shifted teeth, intra-oral light & locked blink lashes."""
    from engine.characters.three_d.facial import compute_mouth_interior_colors, resolve_facial_state_3d

    ch = Character3D.from_preset("businessman", subdiv_levels=2, include_garment=False, include_hair=False)
    sp = ch.head.specs
    role_r = ch.body.mouth_vert_role[ch.body.mesh.render_sim_idx]
    pr = ch.head.mouth_part_ranges
    assert pr is not None

    # 1. Neutral mouth seals 100% airtight (gap <= 0.02u) & teeth sit well behind closed lips (>= 1.4u)
    d0 = ch.reset_pose().deform(include_garment=False, include_hair=False)
    bv0 = d0.body_verts
    up_lip = (role_r == 1) & (np.abs(bv0[:, 0]) < 1.2)
    lo_lip = (role_r == 2) & (np.abs(bv0[:, 0]) < 1.2)
    rest_gap = float(bv0[up_lip, 1].min() - bv0[lo_lip, 1].max())
    assert rest_gap <= 0.02, f"Closed Neutral lips have visible gap: {rest_gap:+.3f}u"
    ut0, ut1 = pr["upper_teeth"]
    teeth_margin = float(bv0[up_lip, 2].min() - d0.head_mouth_verts[ut0:ut1, 2].max())
    assert teeth_margin >= 1.40, f"Teeth not shifted backward enough behind closed lips ({teeth_margin:+.2f}u)"

    # 2. Intra-oral light occlusion: dark when closed/pursed, luminous on open Viseme D AA
    c_closed = compute_mouth_interior_colors(ch.head.mouth_colors, resolve_facial_state_3d(ch), part_ranges=pr)
    ch.set_viseme("D", 1.0)
    c_open = compute_mouth_interior_colors(ch.head.mouth_colors, resolve_facial_state_3d(ch), part_ranges=pr)
    assert float(c_closed[ut0:ut1, :3].max()) < 0.22, "Closed mouth teeth must stay dark-occluded"
    assert float(c_open[ut0:ut1, :3].max()) > 0.80, "Open Viseme D upper incisors must be naturally lit"

    # 3. Blink 1.0: skin seals completely (`gap <= 0.0 deg`) AND upper lashes stay locked to upper lid skin!
    ch.reset_pose().set_blink(1.0)
    d_bl = ch.deform(include_garment=False, include_hair=False)
    ctr_l = np.array([-float(sp.eye_x), float(sp.eye_y), float(sp.eye_cz)], dtype=np.float64)
    rel0 = bv0.astype(np.float64) - ctr_l[None, :]
    r0 = np.linalg.norm(rel0, axis=1)
    bm_e = (bv0[:, 0] < 0.0) & (r0 >= float(sp.eye_r) * 0.96) & (rel0[:, 2] > float(sp.eye_r) * 0.35) & (np.abs(rel0[:, 0]) < 0.9) & (np.abs(rel0[:, 1]) < float(sp.eye_open_ry) * 2.5)
    ay0 = np.degrees(np.arcsin(np.clip(rel0[bm_e, 1] / r0[bm_e], -1.0, 1.0)))
    rel1 = d_bl.body_verts[bm_e].astype(np.float64) - ctr_l[None, :]
    ay1 = np.degrees(np.arcsin(np.clip(rel1[:, 1] / np.linalg.norm(rel1, axis=1), -1.0, 1.0)))
    skin_gap_deg = float(ay1[ay0 >= 0.0].min() - ay1[ay0 < 0.0].max())
    assert skin_gap_deg <= 0.0, f"Blink 1.0 eyelid skin left open gap: {skin_gap_deg:+.2f} deg"

    skin_up_y = float(d_bl.body_verts[bm_e][ay0 >= 0.0, 1].min())
    lv0, lv1 = d0.head_eyelash_verts, d_bl.head_eyelash_verts
    up_lm = (lv0[:, 0] < 0.0) & (np.abs(lv0[:, 0] - ctr_l[0]) < 0.8) & (lv0[:, 1] >= ctr_l[1])
    lash_up_y = float(lv1[up_lm, 1].mean())
    assert abs(lash_up_y - skin_up_y) < 0.30, f"Upper lashes detached from closed lid skin (lash={lash_up_y:.2f} vs skin={skin_up_y:.2f})"


def test_pass2_all_mouth_shapes_proportions_zero_cheek_shear_and_open_smile() -> None:
    """Locks Pass 2 studio invariants across all 14 mouth shapes: zero cheek shear, circular OO, gleaming D/G/Smile teeth, clean press."""
    from engine.characters.three_d.facial import compute_mouth_interior_colors, resolve_facial_state_3d

    ch = Character3D.from_preset("businessman", subdiv_levels=1, include_garment=False, include_hair=False)
    sp = ch.head.specs
    role_r = ch.body.mouth_vert_role[ch.body.mesh.render_sim_idx]
    pr = ch.head.mouth_part_ranges
    assert pr is not None
    ut0, ut1 = pr["upper_teeth"]

    d0 = ch.reset_pose().deform(include_garment=False, include_hair=False)
    bv0 = d0.body_verts.astype(np.float64)
    up_lip = (role_r == 1) & (np.abs(bv0[:, 0]) < 1.2)
    lo_lip = (role_r == 2) & (np.abs(bv0[:, 0]) < 1.2)
    comm = (role_r == 3)
    chk_oo = (
        (bv0[:, 2] > float(sp.head_cz) + 6.0)
        & (np.abs(bv0[:, 0] - float(sp.mouth_half_w) * 1.35) < 0.65)
        & (np.abs(bv0[:, 1] - float(sp.mouth_y)) < float(sp.mouth_half_w) * 1.15)
    )

    def _measure(setup_fn):
        setup_fn(ch)
        d = ch.deform(include_garment=False, include_hair=False)
        bv = d.body_verts.astype(np.float64)
        mv = d.head_mouth_verts.astype(np.float64)
        gap = float(bv[up_lip, 1].min() - bv[lo_lip, 1].max())
        width = float(bv[comm, 0].max() - bv[comm, 0].min())
        up_t_vis = max(0.0, float(bv[up_lip, 1].min()) - float(mv[ut0:ut1, 1].min())) if gap > 0.05 else 0.0
        ys = bv0[chk_oo, 1]
        dxs = bv[chk_oo, 0] - bv0[chk_oo, 0]
        oy = np.argsort(ys)
        ys, dxs = ys[oy], dxs[oy]
        slopes = [abs(dxs[j] - dxs[i]) / max(0.35, abs(ys[j] - ys[i])) for i in range(len(ys)) for j in range(i + 1, len(ys)) if abs(ys[j] - ys[i]) >= 0.45]
        cols = compute_mouth_interior_colors(ch.head.mouth_colors, resolve_facial_state_3d(ch), part_ranges=pr)
        return gap, width, up_t_vis, (max(slopes) if slopes else 0.0), float(cols[ut0:ut1, :3].max())

    gap_f, w_f, _, sh_f, tbr_f = _measure(lambda c: c.reset_pose().set_viseme("F", 1.0))
    assert 0.55 < gap_f < 1.65, f"Viseme F OO vertical opening off: {gap_f:.2f}u"
    assert w_f < 6.85, f"Viseme F OO too wide / not circular: {w_f:.2f}u"
    assert sh_f < 0.30, f"Viseme F OO cheek pinch shear too high: {sh_f:.3f}"
    assert tbr_f < 0.25, f"Viseme F OO teeth too bright inside pursed lips: {tbr_f:.2f}"

    gap_d, w_d, ut_d, sh_d, tbr_d = _measure(lambda c: c.reset_pose().set_viseme("D", 1.0))
    assert 2.6 < gap_d < 4.2, f"Viseme D AA gap out of range: {gap_d:.2f}u"
    assert ut_d >= 0.55, f"Viseme D AA upper incisors barely visible: {ut_d:.2f}u"
    assert sh_d < 0.25 and tbr_d > 0.85

    _, _, ut_g, _, tbr_g = _measure(lambda c: c.reset_pose().set_viseme("G", 1.0))
    assert ut_g >= 0.35 and tbr_g > 0.70, f"Viseme G labiodental upper incisors not cleanly lit/visible ({ut_g:.2f}u, br={tbr_g:.2f})"

    gap_sc, w_sc, _, sh_sc, _ = _measure(lambda c: c.reset_pose().set_facial_blendshapes({"mouth_smile": 0.42}))
    gap_so, w_so, ut_so, sh_so, tbr_so = _measure(lambda c: c.reset_pose().set_facial_blendshapes({"mouth_smile": 0.92}))
    assert gap_sc <= 0.05, f"Gentle closed smile should stay sealed: {gap_sc:+.2f}u"
    assert gap_so >= 0.85 and ut_so >= 0.55 and tbr_so > 0.80, f"Open smile failed to show gleaming upper teeth (gap={gap_so:.2f}, ut={ut_so:.2f}, br={tbr_so:.2f})"
    assert w_so > w_sc and sh_so < 0.28 and sh_sc < 0.28

    gap_a, _, _, _, tbr_a = _measure(lambda c: c.reset_pose().set_viseme("A", 1.0))
    assert -0.45 <= gap_a <= 0.02 and tbr_a < 0.20, f"Bilabial Viseme A seal/fold off: gap={gap_a:+.2f}u"


def test_harmonic_facial_continuum_zero_tears_zero_box_cliffs_all_mouth_poses() -> None:
    """Locks Phase 48 Discrete Harmonic Continuum invariants: max edge displacement gradient < 1.45, zero under-eye/chin cliffs, and smooth cheek shear."""
    from engine.characters.three_d.facial import apply_facial_skin_morph_rest, resolve_facial_state_3d

    ch = Character3D.from_preset("businessman", subdiv_levels=1, include_garment=False, include_hair=False)
    sp = ch.head.specs
    bm = ch.body.mesh
    assert ch.body.facial_harmonic_weights is not None
    assert ch.body.facial_harmonic_weights.shape == (len(bm.sim_verts), 6)
    assert float(ch.body.facial_harmonic_weights.min()) >= -1e-6
    assert float(ch.body.facial_harmonic_weights.max()) <= 1.0 + 1e-6

    sv0 = bm.sim_verts.astype(np.float64)
    head_m = ch.body.body_region_id == 5
    role = ch.body.mouth_vert_role

    edges_set = set()
    for a, b, c in bm.sim_tris:
        if head_m[a] and head_m[b] and head_m[c]:
            for u, v in ((a, b), (b, c), (c, a)):
                if (role[u] < 4 or role[u] == 7) and (role[v] < 4 or role[v] == 7):
                    edges_set.add((min(int(u), int(v)), max(int(u), int(v))))
    e_ext = np.asarray(sorted(edges_set), dtype=np.int32)
    e_len0 = np.maximum(1e-5, np.linalg.norm(sv0[e_ext[:, 1]] - sv0[e_ext[:, 0]], axis=1))

    for label, setup_fn in (
        ("Viseme A",    lambda c: c.reset_pose().set_viseme("A", 1.0)),
        ("Viseme D AA", lambda c: c.reset_pose().set_viseme("D", 1.0)),
        ("Viseme E O",  lambda c: c.reset_pose().set_viseme("E", 1.0)),
        ("Viseme F OO", lambda c: c.reset_pose().set_viseme("F", 1.0)),
        ("Viseme G FV", lambda c: c.reset_pose().set_viseme("G", 1.0)),
        ("Smile 0.90",  lambda c: c.reset_pose().set_facial_blendshapes({"mouth_smile": 0.90})),
        ("Frown 0.90",  lambda c: c.reset_pose().set_facial_blendshapes({"mouth_frown": 0.90})),
    ):
        setup_fn(ch)
        st = resolve_facial_state_3d(ch)
        sv1 = apply_facial_skin_morph_rest(
            bm.sim_verts, sp, st, config=ch.config, head_mask=head_m,
            mouth_vert_role=role, facial_harmonic_weights=ch.body.facial_harmonic_weights,
        ).astype(np.float64)
        disp = sv1 - sv0
        grad = np.linalg.norm(disp[e_ext[:, 1]] - disp[e_ext[:, 0]], axis=1) / e_len0
        ratio = np.linalg.norm(sv1[e_ext[:, 1]] - sv1[e_ext[:, 0]], axis=1) / e_len0
        assert float(grad.max()) < 1.45, f"{label}: sharp skin tear/cliff detected (max_grad={grad.max():.3f})"
        assert float(ratio.min()) > 0.45, f"{label}: crushed/inverted skin edge (min_ratio={ratio.min():.3f})"
        assert float(ratio.max()) < 2.60, f"{label}: over-stretched corner edge (max_ratio={ratio.max():.3f})"
        nose_eye_m = head_m & (sv0[:, 1] >= float(sp.eye_y) - float(sp.eye_open_ry) * 0.90)
        if not st.has_eye_motion():
            assert float(np.linalg.norm(disp[nose_eye_m], axis=1).max()) < 1e-4, f"{label}: mouth motion leaked into eyes/forehead!"
        else:
            from dataclasses import replace as _dc_replace

            st_m_only = _dc_replace(st, blink_L=0.0, blink_R=0.0, squint_L=0.0, squint_R=0.0, eye_wide_L=0.0, eye_wide_R=0.0, gaze_pitch_rad=0.0)
            sv_m = apply_facial_skin_morph_rest(
                bm.sim_verts, sp, st_m_only, config=ch.config, head_mask=head_m,
                mouth_vert_role=role, facial_harmonic_weights=ch.body.facial_harmonic_weights,
            ).astype(np.float64)
            assert float(np.linalg.norm(sv_m[nose_eye_m] - sv0[nose_eye_m], axis=1).max()) < 1e-4, f"{label}: mouth-only motion leaked into eyes/forehead!"


def test_phase49_exact_zero_gap_non_crossing_neutral_lips_and_monotonic_cavity_shading() -> None:
    """Permanently locks exact 0.000u closed lip contact across full width, 0 lip self-crossing, smooth philtrum, and monotonic cavity depth shading."""
    from engine.characters.three_d.head import _eval_lip_contour

    ch = Character3D.from_preset("businessman", subdiv_levels=2, include_garment=False, include_hair=False)
    sp = ch.head.specs
    bm = ch.body.mesh
    sv = bm.sim_verts.astype(np.float64)
    sn = bm.sim_normals.astype(np.float64)
    role = ch.body.mouth_vert_role
    rc = bm.render_colors
    rsim = bm.render_sim_idx

    m_hw = float(sp.mouth_half_w)
    for uf in (0.0, 0.25, 0.50, 0.70, 0.85, 0.94):
        xq = uf * m_hw
        sl = (ch.body.body_region_id == 5) & (np.abs(sv[:, 0] - xq) < 0.30) & (sv[:, 2] > 18.0)
        m_up = sl & (role == 1)
        m_lo = sl & (role == 2)
        assert np.any(m_up) and np.any(m_lo)
        up_dy = min(float(sv[vi, 1]) - _eval_lip_contour(float(sv[vi, 0]) / m_hw, sp)[0] for vi in np.nonzero(m_up)[0])
        lo_dy = max(float(sv[vi, 1]) - _eval_lip_contour(float(sv[vi, 0]) / m_hw, sp)[0] for vi in np.nonzero(m_lo)[0])
        gap = up_dy - lo_dy
        assert abs(gap) <= 0.002, f"Neutral lip gap/crossing at u={uf:.2f}: gap={gap:+.5f}u (up_dy={up_dy:+.5f}, lo_dy={lo_dy:+.5f})"

    for vi in np.nonzero(role == 1)[0]:
        py_c, _, _, _ = _eval_lip_contour(float(sv[vi, 0]) / m_hw, sp)
        assert float(sv[vi, 1]) >= py_c - 0.005, f"Upper lip vertex crossed below stomion by {float(sv[vi,1])-py_c:+.4f}u"
    for vi in np.nonzero(role == 2)[0]:
        py_c, _, _, _ = _eval_lip_contour(float(sv[vi, 0]) / m_hw, sp)
        assert float(sv[vi, 1]) <= py_c + 0.005, f"Lower lip vertex crossed above stomion by {float(sv[vi,1])-py_c:+.4f}u"

    cav_r = (role[rsim] == 4) | (role[rsim] == 5)
    rv = sv[rsim]
    cav_front = cav_r & (rv[:, 2] > float(sp.head_cz) + float(sp.rz_front) * 0.82)
    cav_deep = cav_r & (rv[:, 2] < float(sp.head_cz) + float(sp.rz_front) * 0.55)
    assert np.any(cav_front) and np.any(cav_deep)
    front_lum = float(rc[cav_front, :3].mean())
    deep_lum = float(rc[cav_deep, :3].mean())
    assert front_lum > deep_lum + 0.25, f"Oral cavity shading inverted or flat (front={front_lum:.3f} vs deep={deep_lum:.3f})"

    phil_m = (
        (ch.body.body_region_id == 5)
        & (np.abs(sv[:, 0]) < 1.2)
        & (sv[:, 2] > float(sp.head_cz) + 6.0)
        & (sv[:, 1] > float(sp.mouth_y) + float(sp.ry) * 0.078)
        & (sv[:, 1] < float(sp.nose_base_y) - float(sp.ry) * 0.03)
    )
    assert np.any(phil_m)
    assert float(sn[phil_m, 1].max()) < 0.38, f"Steep upward specular shelf above upper lip (max N.y={sn[phil_m,1].max():.3f})"

    # 5. Phase 50 Unified-Surface Continuity: ZERO cheek parenthesis trench across `role 7 <-> role 0`!
    cheek_kinks = []
    for a, b, c in bm.sim_tris:
        if ch.body.body_region_id[a] == 5 and ch.body.body_region_id[b] == 5 and ch.body.body_region_id[c] == 5:
            for u_e, v_e in ((int(a), int(b)), (int(b), int(c)), (int(c), int(a))):
                if {int(role[u_e]), int(role[v_e])} == {0, 7}:
                    pm_y = 0.5 * (sv[u_e, 1] + sv[v_e, 1])
                    if pm_y < float(sp.nose_base_y) - float(sp.ry) * 0.04:
                        ang_e = float(np.degrees(np.arccos(np.clip(float(np.dot(sn[u_e], sn[v_e])), -1.0, 1.0))))
                        cheek_kinks.append(ang_e)
    assert len(cheek_kinks) > 0 and max(cheek_kinks) < 12.0, f"Cheek trench kink across role 0/7 boundary: max={max(cheek_kinks):.1f} deg"


def test_phase51_decoupled_exterior_lip_normals_zero_black_band_and_convex_lip_pillows() -> None:
    """Locks Phase 51 studio lip realism: decoupled exterior wet-line normals (N.z >= 0.60, zero black bar) at build AND runtime deform."""
    ch = Character3D.from_preset("businessman", subdiv_levels=2, include_garment=False, include_hair=False)
    bm = ch.body.mesh
    sp = ch.head.specs
    seam_idx = ch.body.mouth_seam_vert_idx
    assert seam_idx is not None and len(seam_idx) > 10

    d0 = ch.reset_pose().deform(include_garment=False, include_hair=False)
    sv0 = bm.sim_verts
    sn_build = bm.sim_normals
    mid_seam = seam_idx[np.abs(sv0[seam_idx, 0]) < float(sp.mouth_half_w) * 0.80]
    assert len(mid_seam) >= 16
    assert float(sn_build[mid_seam, 2].min()) >= 0.60, f"Build-time lip wet-line normal polluted by cavity (min N.z={sn_build[mid_seam,2].min():.3f})"

    seam_ren_mask = np.isin(bm.render_sim_idx, mid_seam)
    assert np.any(seam_ren_mask)
    min_nz_rt = float(d0.body_norms[seam_ren_mask, 2].min())
    assert min_nz_rt >= 0.60, f"Runtime deformed lip wet-line normal polluted by cavity (min N.z={min_nz_rt:.3f})"

    role = ch.body.mouth_vert_role
    mid_m = (ch.body.body_region_id == 5) & (np.abs(sv0[:, 0]) < 0.25) & (sv0[:, 2] > 20.0)
    z_stom = float(sv0[mid_m & (role == 1), 2][np.argmin(sv0[mid_m & (role == 1), 1])])
    z_lo_crest = float(sv0[mid_m & (role == 2) & (sv0[:, 1] < float(sp.mouth_y) - 0.35), 2].max())
    assert z_lo_crest >= z_stom + 0.04, f"Lower lip lacks convex forward swell over stomion (z_lo={z_lo_crest:.3f} vs z_stom={z_stom:.3f})"


def test_phase52_realistic_continuous_dental_arches_outward_normals_and_warm_enamel() -> None:
    """Locks Phase 52 dental realism: outward CCW normals on all 6 oral parts, flat-convex labial faces, dominant upper incisors & warm chroma shading."""
    from engine.characters.three_d.facial import compute_mouth_interior_colors, resolve_facial_state_3d

    ch = Character3D.from_preset("businessman", subdiv_levels=1, include_garment=False, include_hair=False)
    sp = ch.head.specs
    pr = ch.head.mouth_part_ranges
    assert pr is not None

    mv0 = ch.head.mouth_verts.astype(np.float64)
    mn0 = ch.head.mouth_norms.astype(np.float64)

    # 1. Strictly outward-facing normals on ALL 6 oral parts (ZERO inside-out `-0.99` normals!)
    for k in ("upper_teeth", "lower_teeth", "backdrop"):
        s0, s1 = pr[k]
        pts, nrm = mv0[s0:s1], mn0[s0:s1]
        z_thr = np.percentile(pts[:, 2], 72)
        front = (pts[:, 2] >= z_thr) & (np.abs(pts[:, 0]) < float(sp.mouth_half_w) * 0.45) & (np.abs(nrm[:, 1]) < 0.65)
        assert np.any(front), f"{k}: empty front labial slice"
        assert float(nrm[front, 2].mean()) > 0.80, f"{k}: front labial normals inverted or sideways (mean N.z={nrm[front,2].mean():+.3f})"
    for k in ("upper_gums", "lower_gums"):
        s0, s1 = pr[k]
        pts, nrm = mv0[s0:s1], mn0[s0:s1]
        # First half of rows is the outer labial alveolar wall; second half is the inner lingual wall
        half_n = len(pts) // 2
        lab_p, lab_n = pts[:half_n], nrm[:half_n]
        front_g = (np.abs(lab_p[:, 0]) < float(sp.mouth_half_w) * 0.45) & (np.abs(lab_n[:, 1]) < 0.65)
        assert np.any(front_g), f"{k}: empty labial gum wall"
        assert float(lab_n[front_g, 2].mean()) > 0.85, f"{k}: labial gum normals inverted (mean N.z={lab_n[front_g,2].mean():+.3f})"
    tg0, tg1 = pr["tongue"]
    assert float(mn0[tg0:tg1, 1].mean()) > 0.35, f"tongue dorsal normals not facing upward ({mn0[tg0:tg1,1].mean():+.3f})"

    # 2. Central labial enamel faces stay smooth & forward-facing (NO 90-deg picket-fence dark stripes!)
    for k in ("upper_teeth", "lower_teeth"):
        s0, s1 = pr[k]
        # Slice rows iv=1..3 (the 3 visible front labial crown bands of the 9x109 dental ribbon)
        pts_g = mv0[s0:s1].reshape(9, 109, 3)[1:4].reshape(-1, 3)
        nrm_g = mn0[s0:s1].reshape(9, 109, 3)[1:4].reshape(-1, 3)
        lab_c = (np.abs(pts_g[:, 0]) < 1.8) & (np.abs(nrm_g[:, 1]) < 0.55)
        assert np.sum(lab_c) >= 40
        assert float(nrm_g[lab_c, 2].min()) > 0.70, f"{k}: labial incisors roll off too sharply (min N.z={nrm_g[lab_c,2].min():+.3f})"

    # 3. Clinical exposure & upper-incisor dominance in Viseme D AA and Smile 0.90 (plus deformed outward normals!)
    ch.reset_pose().set_viseme("D", 1.0)
    d_d = ch.deform(include_garment=False, include_hair=False)
    ut0, ut1 = pr["upper_teeth"]
    lt0, lt1 = pr["lower_teeth"]
    # Verify deformed lower teeth normals remain outward-facing after TMJ rotation!
    lt_d_pts, lt_d_nrm = d_d.head_mouth_verts[lt0:lt1], d_d.head_mouth_norms[lt0:lt1]
    lt_front = (lt_d_pts[:, 2] >= np.percentile(lt_d_pts[:, 2], 72)) & (np.abs(lt_d_pts[:, 0]) < 1.8) & (np.abs(lt_d_nrm[:, 1]) < 0.65)
    assert float(lt_d_nrm[lt_front, 2].mean()) > 0.80, f"Deformed lower teeth normals flipped (mean N.z={lt_d_nrm[lt_front,2].mean():+.3f})!"

    bm = ch.body.mesh
    rrole = ch.body.mouth_vert_role[bm.render_sim_idx]
    rv = d_d.body_verts
    mid_r = (np.abs(rv[:, 0]) < 1.0) & (rv[:, 2] > float(sp.head_cz) + 6.0)
    up_lip_bot = float(rv[mid_r & (rrole == 1), 1].min())
    lo_lip_top = float(rv[mid_r & (rrole == 2), 1].max())
    ut_mid = d_d.head_mouth_verts[ut0:ut1]
    ut_mid = ut_mid[np.abs(ut_mid[:, 0]) < 1.5]
    lt_mid = lt_d_pts[np.abs(lt_d_pts[:, 0]) < 1.5]
    ut_vis = up_lip_bot - float(ut_mid[:, 1].min())
    lt_vis = float(lt_mid[:, 1].max()) - lo_lip_top
    assert ut_vis >= 0.90, f"Viseme D AA upper incisors barely visible ({ut_vis:.2f}u)"
    assert ut_vis > lt_vis, f"Upper incisors should dominate lower teeth in Viseme D AA (up={ut_vis:.2f}u vs lo={lt_vis:.2f}u)"

    # 4. Warm chroma-preserving oral shading (R > G > B on both upper & shaded lower teeth, zero grey/blue tint!)
    mcols = compute_mouth_interior_colors(ch.head.mouth_colors, resolve_facial_state_3d(ch), part_ranges=pr)
    for k, s0, s1 in (("upper_teeth", ut0, ut1), ("lower_teeth", lt0, lt1)):
        c_m = mcols[s0:s1, :3].mean(axis=0)
        assert c_m[0] > c_m[1] > c_m[2], f"{k}: lost warm ivory chroma in oral shading (mean RGB={c_m.round(3).tolist()})"


def test_phase53_biomechanical_facs_d_shaped_smile_laugh_and_cylindrical_wrap() -> None:
    """Locks Phase 53 biomechanical 3D expressions: D-shaped upper lip (no 2D banana), cylindrical corner wrap & Duchenne AU6 squint."""
    from engine.characters.three_d.facial import (
        EXPRESSION_PRESETS_3D,
        apply_facial_skin_morph_rest,
        resolve_facial_state_3d,
    )

    ch = Character3D.from_preset("businessman", subdiv_levels=1, include_garment=False, include_hair=False)
    sp = ch.head.specs
    bm = ch.body.mesh
    sv0 = bm.sim_verts.astype(np.float64)
    head_m = ch.body.body_region_id == 5
    role = ch.body.mouth_vert_role
    W = ch.body.facial_harmonic_weights

    for pname in ("duchenne_smile", "laugh"):
        ch.reset_pose().set_facial_blendshapes(EXPRESSION_PRESETS_3D[pname])
        st = resolve_facial_state_3d(ch)
        sv1 = apply_facial_skin_morph_rest(
            bm.sim_verts, sp, st, config=ch.config, head_mask=head_m,
            mouth_vert_role=role, facial_harmonic_weights=W,
        ).astype(np.float64)
        mu_mid = head_m & (role == 1) & (np.abs(sv0[:, 0]) < 0.35) & (sv0[:, 2] > 19.5)
        ml_mid = head_m & (role == 2) & (np.abs(sv0[:, 0]) < 0.35) & (sv0[:, 2] > 19.5)
        mc = head_m & (role == 3) & (sv0[:, 0] > 4.0)
        y_up_mid = float(sv1[mu_mid, 1].min())
        y_lo_mid = float(sv1[ml_mid, 1].max())
        ic = np.nonzero(mc)[0][np.argmax(sv0[mc, 0])]
        y_corner = float(sv1[ic, 1])
        dz_corner = float(sv1[ic, 2] - sv0[ic, 2])
        assert y_corner <= y_up_mid + 0.15, f"{pname}: banana upper lip detected (y_corner={y_corner:.2f} vs y_up_mid={y_up_mid:.2f})"
        assert dz_corner < -0.55, f"{pname}: corners failed to wrap posteriorly along dental cylinder (dz={dz_corner:+.2f}u)"
        assert (y_up_mid - y_lo_mid) > 1.25, f"{pname}: open teeth aperture too narrow ({y_up_mid - y_lo_mid:.2f}u)"
        assert st.squint_L >= 0.28 and st.squint_R >= 0.28, f"{pname}: missing Duchenne eye squint ({st.squint_L:.2f})"


def test_phase55_57_full_16_facs_matrix_spline_brows_oculomotor_lids_smooth_wrinkle_free_skin() -> None:
    """Locks Phase 55+57: all 16 FACS matrix expressions, non-rigid spline brow bending, AU5/AU7/AU41 lids, unilateral smirk & clean wrinkle-free skin."""
    from engine.characters.three_d.facial import (
        FACS_MATRIX_16_SPECS,
        apply_facial_skin_morph_rest,
        resolve_facial_state_3d,
    )

    ch = Character3D.from_preset("businessman", subdiv_levels=1, include_garment=False, include_hair=False)
    sp = ch.head.specs
    bm = ch.body.mesh
    sv0 = bm.sim_verts.astype(np.float64)
    head_m = ch.body.body_region_id == 5
    role = ch.body.mouth_vert_role
    W = ch.body.facial_harmonic_weights

    assert len(FACS_MATRIX_16_SPECS) == 16
    edges_set = set()
    y_sub_eye = float(sp.eye_y) - float(sp.eye_open_ry) * 1.15
    for a, b, c in bm.sim_tris:
        if head_m[a] and head_m[b] and head_m[c]:
            for u, v in ((a, b), (b, c), (c, a)):
                if (role[u] < 4 or role[u] == 7) and (role[v] < 4 or role[v] == 7):
                    if sv0[u, 1] < y_sub_eye and sv0[v, 1] < y_sub_eye:
                        edges_set.add((min(int(u), int(v)), max(int(u), int(v))))
    e_ext = np.asarray(sorted(edges_set), dtype=np.int32)
    e_len0 = np.maximum(1e-5, np.linalg.norm(sv0[e_ext[:, 1]] - sv0[e_ext[:, 0]], axis=1))

    brow_y_rest = ch.head.brow_verts[:, 1].astype(np.float64)
    brow_x_rest = ch.head.brow_verts[:, 0].astype(np.float64)

    for key, _title, _au, weights in FACS_MATRIX_16_SPECS:
        ch.reset_pose().set_facial_blendshapes(weights)
        d = ch.deform(include_garment=False, include_hair=False)
        assert np.all(np.isfinite(d.body_verts)) and np.all(np.isfinite(d.head_brow_verts)) and np.all(np.isfinite(d.head_mouth_verts))
        st = resolve_facial_state_3d(ch)
        sv1 = apply_facial_skin_morph_rest(
            bm.sim_verts, sp, st, config=ch.config, head_mask=head_m,
            mouth_vert_role=role, facial_harmonic_weights=W,
        ).astype(np.float64)
        disp = sv1 - sv0
        grad = np.linalg.norm(disp[e_ext[:, 1]] - disp[e_ext[:, 0]], axis=1) / e_len0
        assert float(grad.max()) < 1.85, f"FACS expression '{key}' exceeded smooth strain bound (max_grad={grad.max():.3f})"

    ch.reset_pose().set_facial_blendshapes(dict(FACS_MATRIX_16_SPECS[4][3]))  # 05_sad
    d_sad = ch.deform(include_garment=False, include_hair=False)
    dy_brow_sad = d_sad.head_brow_verts[:, 1].astype(np.float64) - brow_y_rest
    in_m = np.abs(brow_x_rest) < float(sp.eye_x) * 0.72
    out_m = np.abs(brow_x_rest) > float(sp.eye_x) * 1.15
    assert float(dy_brow_sad[in_m].mean()) > float(dy_brow_sad[out_m].mean()) + 0.35, "05_sad failed oblique inverted-V brow bend"

    ch.reset_pose().set_facial_blendshapes(dict(FACS_MATRIX_16_SPECS[8][3]))  # 09_angry
    d_ang = ch.deform(include_garment=False, include_hair=False)
    dy_brow_ang = d_ang.head_brow_verts[:, 1].astype(np.float64) - brow_y_rest
    assert float(dy_brow_ang[in_m].mean()) < -0.55, f"09_angry medial brow did not lower ({dy_brow_ang[in_m].mean():+.2f}u)"

    ch.reset_pose().set_facial_blendshapes(dict(FACS_MATRIX_16_SPECS[14][3]))  # 15_confused
    d_cnf = ch.deform(include_garment=False, include_hair=False)
    dy_brow_cnf = d_cnf.head_brow_verts[:, 1].astype(np.float64) - brow_y_rest
    assert float(dy_brow_cnf[brow_x_rest > 0.0].mean()) > float(dy_brow_cnf[brow_x_rest < 0.0].mean()) + 0.55, "15_confused missing L/R brow asymmetry"

    ch.reset_pose().set_facial_blendshapes(dict(FACS_MATRIX_16_SPECS[15][3]))  # 16_contempt
    st_cnt = resolve_facial_state_3d(ch)
    sv_cnt = apply_facial_skin_morph_rest(
        bm.sim_verts, sp, st_cnt, config=ch.config, head_mask=head_m,
        mouth_vert_role=role, facial_harmonic_weights=W,
    ).astype(np.float64)
    mc_l = head_m & (role == 3) & (sv0[:, 0] < -4.0)
    mc_r = head_m & (role == 3) & (sv0[:, 0] > +4.0)
    dy_cl = float((sv_cnt[mc_l, 1] - sv0[mc_l, 1]).mean())
    dy_cr = float((sv_cnt[mc_r, 1] - sv0[mc_r, 1]).mean())
    assert dy_cl > dy_cr + 0.35, f"16_contempt failed unilateral left smirk (dy_L={dy_cl:+.2f} vs dy_R={dy_cr:+.2f})"
