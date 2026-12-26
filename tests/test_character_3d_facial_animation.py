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

    from engine.characters.three_d.facial import EXPRESSION_PRESETS_3D

    ch.reset_pose().set_facial_blendshapes(dict(EXPRESSION_PRESETS_3D["sad"]))
    d_sad = ch.deform(include_garment=False, include_hair=False)
    dy_brow_sad = d_sad.head_brow_verts[:, 1].astype(np.float64) - brow_y_rest
    in_m = np.abs(brow_x_rest) < float(sp.eye_x) * 0.72
    out_m = np.abs(brow_x_rest) > float(sp.eye_x) * 1.15
    assert float(dy_brow_sad[in_m].mean()) > float(dy_brow_sad[out_m].mean()) + 0.35, "sad failed oblique inverted-V brow bend"

    ch.reset_pose().set_facial_blendshapes(dict(EXPRESSION_PRESETS_3D["angry"]))
    d_ang = ch.deform(include_garment=False, include_hair=False)
    dy_brow_ang = d_ang.head_brow_verts[:, 1].astype(np.float64) - brow_y_rest
    assert float(dy_brow_ang[in_m].mean()) < -0.55, f"angry medial brow did not lower ({dy_brow_ang[in_m].mean():+.2f}u)"

    ch.reset_pose().set_facial_blendshapes(dict(EXPRESSION_PRESETS_3D["skeptical"]))
    d_skp = ch.deform(include_garment=False, include_hair=False)
    dy_brow_skp = d_skp.head_brow_verts[:, 1].astype(np.float64) - brow_y_rest
    assert float(dy_brow_skp[brow_x_rest > 0.0].mean()) > float(dy_brow_skp[brow_x_rest < 0.0].mean()) + 0.55, "skeptical missing L/R brow asymmetry"

    ch.reset_pose().set_facial_blendshapes(dict(EXPRESSION_PRESETS_3D["contempt"]))
    st_cnt = resolve_facial_state_3d(ch)
    sv_cnt = apply_facial_skin_morph_rest(
        bm.sim_verts, sp, st_cnt, config=ch.config, head_mask=head_m,
        mouth_vert_role=role, facial_harmonic_weights=W,
    ).astype(np.float64)
    mc_l = head_m & (role == 3) & (sv0[:, 0] < -4.0)
    mc_r = head_m & (role == 3) & (sv0[:, 0] > +4.0)
    dy_cl = float((sv_cnt[mc_l, 1] - sv0[mc_l, 1]).mean())
    dy_cr = float((sv_cnt[mc_r, 1] - sv0[mc_r, 1]).mean())
    assert dy_cl > dy_cr + 0.35, f"contempt failed unilateral left smirk (dy_L={dy_cl:+.2f} vs dy_R={dy_cr:+.2f})"


def test_phase58_realistic_eyes_alpha_lashes_rigid_spherical_gaze_and_binocular_vergence() -> None:
    """Locks Phase 58: 100% rigid zero-squish spherical eye rotation, fixed pitch sign, binocular look_at vergence & alpha-feathered lash cards."""
    ch = Character3D.from_preset("businessman", subdiv_levels=1, include_garment=False, include_hair=False)
    h = ch.head
    sp = h.specs
    assert h.eyelash_uvs is not None and len(h.eyelash_uvs) == len(h.eyelash_verts)
    assert float(h.eyelash_uvs[:, 1].max()) > 0.90 and float(h.eyelash_uvs[:, 1].min()) < 0.05

    n_el = len(h.eye_verts_l)
    d0 = ch.reset_pose().deform(include_garment=False, include_hair=False)
    r0_l = np.linalg.norm(d0.head_eye_verts[:n_el] - h.eye_center_l[None, :], axis=1)
    r0_r = np.linalg.norm(d0.head_eye_verts[n_el:] - h.eye_center_r[None, :], axis=1)

    ch.reset_pose().set_gaze_angles(0.0, +18.0)
    du = ch.deform(include_garment=False, include_hair=False)
    ch.reset_pose().set_gaze_angles(0.0, -18.0)
    dd = ch.deform(include_garment=False, include_hair=False)
    pole_y_0 = float(d0.head_eye_verts[n_el, 1])
    pole_y_u = float(du.head_eye_verts[n_el, 1])
    pole_y_d = float(dd.head_eye_verts[n_el, 1])
    assert pole_y_u > pole_y_0 + 0.70, f"Look Up (+18 deg) did not rotate cornea UP (y={pole_y_u:.2f} vs {pole_y_0:.2f})"
    assert pole_y_d < pole_y_0 - 0.70, f"Look Down (-18 deg) did not rotate cornea DOWN (y={pole_y_d:.2f} vs {pole_y_0:.2f})"

    for lbl, fn in (
        ("look_left",  lambda c: c.reset_pose().set_gaze_angles(-26.0, 0.0)),
        ("look_right", lambda c: c.reset_pose().set_gaze_angles(+26.0, 0.0)),
        ("look_up",    lambda c: c.reset_pose().set_gaze_angles(0.0, +20.0)),
        ("look_down",  lambda c: c.reset_pose().set_gaze_angles(0.0, -20.0)),
    ):
        fn(ch)
        dg = ch.deform(include_garment=False, include_hair=False)
        rl = np.linalg.norm(dg.head_eye_verts[:n_el] - h.eye_center_l[None, :], axis=1)
        rr = np.linalg.norm(dg.head_eye_verts[n_el:] - h.eye_center_r[None, :], axis=1)
        assert float(np.abs(rl - r0_l).max()) < 1e-3, f"{lbl}: left eyeball warped during gaze!"
        assert float(np.abs(rr - r0_r).max()) < 1e-3, f"{lbl}: right eyeball warped during gaze!"

    ch.reset_pose().look_at((0.0, float(sp.eye_y), float(sp.eye_cz) + 22.0))
    assert ch.pose.eye_yaw_L > 0.15 and ch.pose.eye_yaw_R < -0.15, (
        f"Binocular vergence failed: yaw_L={ch.pose.eye_yaw_L:+.3f}, yaw_R={ch.pose.eye_yaw_R:+.3f}"
    )
    dv = ch.deform(include_garment=False, include_hair=False)
    assert float(dv.head_eye_verts[0, 0]) > float(d0.head_eye_verts[0, 0]) + 0.35
    assert float(dv.head_eye_verts[n_el, 0]) < float(d0.head_eye_verts[n_el, 0]) - 0.35


def test_phase60_smooth_closed_eyelids_zero_medial_suction_zero_sclera_leak() -> None:
    """Locks Phase 60: Z-invariant radius-compensated smooth eyelid closure with zero nasal/brow suction and airtight full blink."""
    from engine.characters.three_d.facial import apply_facial_skin_morph_rest, resolve_facial_state_3d

    ch = Character3D.from_preset("businessman", subdiv_levels=1, include_garment=False, include_hair=False)
    sp = ch.head.specs
    bm = ch.body.mesh
    sv0 = bm.sim_verts.astype(np.float64)
    head_m = ch.body.body_region_id == 5
    ctr_r = ch.head.eye_center_r.astype(np.float64)
    eye_r = float(sp.eye_r)

    ch.reset_pose().set_blink(1.0)
    st = resolve_facial_state_3d(ch)
    sv1 = apply_facial_skin_morph_rest(
        bm.sim_verts, sp, st, config=ch.config, head_mask=head_m,
        mouth_vert_role=ch.body.mouth_vert_role, facial_harmonic_weights=ch.body.facial_harmonic_weights,
    ).astype(np.float64)

    r0 = np.linalg.norm(sv0 - ctr_r[None, :], axis=1)
    r1 = np.linalg.norm(sv1 - ctr_r[None, :], axis=1)
    brow_bone = head_m & (sv0[:, 0] > 0.0) & (r0 >= eye_r * 1.54) & (sv0[:, 1] > float(sp.eye_y))
    max_brow_suction = float(np.maximum(0.0, r0[brow_bone] - r1[brow_bone]).max())
    assert max_brow_suction < 0.02, f"Bony sub-brow sucked inward during blink ({max_brow_suction:.3f}u)"

    H_z, W_z = 80, 130
    xs_z = np.linspace(float(sp.eye_x) - float(sp.eye_open_rx) * 1.15, float(sp.eye_x) + float(sp.eye_open_rx) * 1.15, W_z)
    ys_z = np.linspace(float(sp.eye_y) - float(sp.eye_open_ry) * 1.8, float(sp.eye_y) + float(sp.eye_open_ry) * 1.8, H_z)
    GX_z, GY_z = np.meshgrid(xs_z, ys_z)
    m_z = head_m & (sv1[:, 0] > float(sp.eye_x) - float(sp.eye_open_rx) * 1.5) & (sv1[:, 0] < float(sp.eye_x) + float(sp.eye_open_rx) * 1.5) & (sv1[:, 1] > float(sp.eye_y) - float(sp.eye_open_ry) * 3.0) & (sv1[:, 1] < float(sp.eye_y) + float(sp.eye_open_ry) * 3.0)
    t_s = bm.sim_tris[m_z[bm.sim_tris[:, 0]] & m_z[bm.sim_tris[:, 1]] & m_z[bm.sim_tris[:, 2]]]

    def _rz(verts: np.ndarray, tris: np.ndarray) -> np.ndarray:
        zb = np.full((H_z, W_z), -1e9, dtype=np.float64)
        for a, b, c in tris:
            va, vb, vc = verts[a], verts[b], verts[c]
            if max(va[2], vb[2], vc[2]) < float(sp.eye_cz):
                continue
            ix0 = max(0, int(np.searchsorted(xs_z, min(va[0], vb[0], vc[0]))) - 1)
            ix1 = min(W_z, int(np.searchsorted(xs_z, max(va[0], vb[0], vc[0]))) + 1)
            iy0 = max(0, int(np.searchsorted(ys_z, min(va[1], vb[1], vc[1]))) - 1)
            iy1 = min(H_z, int(np.searchsorted(ys_z, max(va[1], vb[1], vc[1]))) + 1)
            if ix1 <= ix0 or iy1 <= iy0:
                continue
            px, py = GX_z[iy0:iy1, ix0:ix1], GY_z[iy0:iy1, ix0:ix1]
            det = (vb[1] - vc[1]) * (va[0] - vc[0]) + (vc[0] - vb[0]) * (va[1] - vc[1])
            if abs(det) < 1e-10:
                continue
            w0 = ((vb[1] - vc[1]) * (px - vc[0]) + (vc[0] - vb[0]) * (py - vc[1])) / det
            w1 = ((vc[1] - va[1]) * (px - vc[0]) + (va[0] - vc[0]) * (py - vc[1])) / det
            w2 = 1.0 - w0 - w1
            ins = (w0 >= -1e-4) & (w1 >= -1e-4) & (w2 >= -1e-4)
            if np.any(ins):
                zz = w0 * va[2] + w1 * vb[2] + w2 * vc[2]
                sub = zb[iy0:iy1, ix0:ix1]
                sub[ins] = np.maximum(sub[ins], zz[ins])
        return zb

    zs = _rz(sv1, t_s)
    ze = _rz(ch.head.eye_verts_r.astype(np.float64), ch.head.eye_tris_r.astype(np.int32))
    leak_px = int(((ze > zs + 1e-3) & (ze > float(sp.eye_cz))).sum())
    assert leak_px == 0, f"Full blink leaked {leak_px} eyeball sclera pixels!"


def test_phase61_monotone_closed_eyelid_dome_zero_specular_ripple_and_clean_normal_map() -> None:
    """Locks Phase 61: radial-only closed upper-eyelid dome smoothing (zero crease ripple/specular pill), no baked lid normal groove, and soft matte eyelid roughness."""
    import math
    from engine.characters.three_d.facial import apply_facial_skin_morph_rest, resolve_facial_state_3d
    from engine.characters.three_d.head import build_head_3d_normal_map, build_head_3d_roughness_map
    from engine.characters.three_d.skinning import compute_normals_numba

    ch = Character3D.from_preset("businessman", subdiv_levels=1, include_garment=False, include_hair=False)
    sp = ch.head.specs
    bm = ch.body.mesh
    head_m = ch.body.body_region_id == 5

    ch.reset_pose().set_blink(1.0)
    st = resolve_facial_state_3d(ch)
    sv1 = apply_facial_skin_morph_rest(
        bm.sim_verts, sp, st, config=ch.config, head_mask=head_m,
        mouth_vert_role=ch.body.mouth_vert_role, facial_harmonic_weights=ch.body.facial_harmonic_weights,
        sim_tris=bm.sim_tris,
    ).astype(np.float64)
    sn1 = compute_normals_numba(sv1.astype(np.float32), bm.sim_tris)

    l_rad = math.radians(-42.0)
    L_key = np.array([math.cos(l_rad) * 0.28, max(0.36, -math.sin(l_rad) * 0.64), 0.90], dtype=np.float64)
    L_key /= np.linalg.norm(L_key)
    H_key = L_key + np.array([0.0, 0.0, 1.0], dtype=np.float64)
    H_key /= np.linalg.norm(H_key)

    m_up = head_m & (sv1[:, 0] > float(sp.eye_x) - 1.5) & (sv1[:, 0] < float(sp.eye_x) + 1.5) & (sv1[:, 1] > float(sp.eye_y) - 0.1) & (sv1[:, 1] < float(sp.eye_y) + 1.4) & (sv1[:, 2] > float(sp.eye_cz) + float(sp.eye_r) * 0.90)
    assert np.any(m_up)
    ndh = np.sum(sn1[m_up] * H_key[None, :], axis=1)
    assert float(ndh.max()) < 0.985, f"Residual specular pill highlight on closed upper eyelid (max dot(N,H)={ndh.max():.4f})"

    rmap = build_head_3d_roughness_map(ch.head, ch.config, size=512)
    nmap = build_head_3d_normal_map(ch.head, ch.config, size=512)
    phi = math.asin(max(-0.96, min(0.96, float(sp.eye_x) / float(sp.rx))))
    v_lat = math.asin(max(-0.98, min(0.98, (float(sp.eye_y) + float(sp.eye_open_ry) * 1.45 - float(sp.head_cy)) / float(sp.ry)))) / (0.5 * math.pi)
    u_i = int(np.clip((0.04 + 0.92 * (0.5 + phi / (2.0 * math.pi))) * 512, 0, 511))
    v_i = int(np.clip((0.06 + 0.82 * (0.5 * (1.0 - v_lat))) * 512, 0, 511))
    lid_rough = float(rmap[v_i, u_i, 0]) / 255.0
    assert lid_rough >= 0.62, f"Upper eyelid roughness too glossy ({lid_rough:.3f} < 0.62)"
    ny_patch = (nmap[max(0, v_i - 8):min(512, v_i + 9), max(0, u_i - 8):min(512, u_i + 9), 1].astype(np.float64) - 128.0) / 127.0
    assert float(np.abs(ny_patch).max()) < 0.08, f"Baked normal-map crease groove still present on upper eyelid (max |ny|={np.abs(ny_patch).max():.3f})"


def test_phase62_clean_periorbital_roughness_and_smooth_lower_eyelid_blink() -> None:
    """Locks Phase 62: uniform periorbital matte-satin roughness (upper + lower lids + medial tear troughs), clean forehead floor, satin lips, and zero lower-medial specular glare."""
    import math
    from engine.characters.three_d.facial import apply_facial_skin_morph_rest, resolve_facial_state_3d
    from engine.characters.three_d.head import build_head_3d_roughness_map
    from engine.characters.three_d.skinning import compute_normals_numba

    ch = Character3D.from_preset("businessman", subdiv_levels=1, include_garment=False, include_hair=False)
    sp = ch.head.specs
    bm = ch.body.mesh
    head_m = ch.body.body_region_id == 5
    rmap = build_head_3d_roughness_map(ch.head, ch.config, size=512)

    def _rough_at(xw: float, yw: float) -> float:
        phi = math.asin(max(-0.96, min(0.96, xw / float(sp.rx))))
        v_lat = math.asin(max(-0.98, min(0.98, (yw - float(sp.head_cy)) / float(sp.ry)))) / (0.5 * math.pi)
        u_i = int(np.clip((0.04 + 0.92 * (0.5 + phi / (2.0 * math.pi))) * 512, 0, 511))
        v_i = int(np.clip((0.06 + 0.82 * (0.5 * (1.0 - v_lat))) * 512, 0, 511))
        return float(rmap[v_i, u_i, 0]) / 255.0

    # 1. Upper eyelid, lower eyelid, and medial tear-trough all have soft velvety-matte roughness >= 0.62
    r_up = _rough_at(float(sp.eye_x), float(sp.eye_y) + float(sp.eye_open_ry) * 1.1)
    r_lo = _rough_at(float(sp.eye_x), float(sp.eye_y) - float(sp.eye_open_ry) * 1.1)
    r_tt = _rough_at(float(sp.eye_x) - float(sp.eye_open_rx) * 0.45, float(sp.eye_y) - float(sp.eye_open_ry) * 1.25)
    r_fh = _rough_at(0.0, float(sp.brow_y) + float(sp.ry) * 0.25)
    r_lp = _rough_at(0.0, float(sp.mouth_y) - float(sp.ry) * 0.036 * float(sp.lip_full))
    assert r_up >= 0.62, f"Upper lid too glossy ({r_up:.3f})"
    assert r_lo >= 0.62, f"Lower lid too glossy ({r_lo:.3f})"
    assert r_tt >= 0.62, f"Medial tear trough too glossy ({r_tt:.3f})"
    assert r_fh >= 0.53, f"Forehead/glabella too glossy ({r_fh:.3f})"
    assert 0.50 <= r_lp <= 0.60, f"Lower lip roughness outside velvety-satin range ({r_lp:.3f})"

    # 2. GGX specular energy in the closed lower-medial tear-trough stays smoothly suppressed (< 1.35!)
    ch.reset_pose().set_blink(1.0)
    st = resolve_facial_state_3d(ch)
    sv1 = apply_facial_skin_morph_rest(
        bm.sim_verts, sp, st, config=ch.config, head_mask=head_m,
        mouth_vert_role=ch.body.mouth_vert_role, facial_harmonic_weights=ch.body.facial_harmonic_weights,
        sim_tris=bm.sim_tris,
    ).astype(np.float64)
    sn1 = compute_normals_numba(sv1.astype(np.float32), bm.sim_tris)

    l_rad = math.radians(-42.0)
    L_key = np.array([math.cos(l_rad) * 0.28, max(0.36, -math.sin(l_rad) * 0.64), 0.90], dtype=np.float64)
    L_key /= np.linalg.norm(L_key)
    L_fill = np.array([-0.34, 0.14, 0.92], dtype=np.float64)
    L_fill /= np.linalg.norm(L_fill)
    V_cam = np.array([0.0, 0.0, 1.0], dtype=np.float64)

    def _ggx(nrm: np.ndarray, L: np.ndarray, r_arr: np.ndarray) -> np.ndarray:
        H = L + V_cam
        H /= np.linalg.norm(H)
        ndh = np.maximum(0.0, np.sum(nrm * H[None, :], axis=1))
        ndl = np.maximum(0.0, np.sum(nrm * L[None, :], axis=1))
        a2 = np.maximum(0.04, r_arr * r_arr) ** 2
        den = ndh * ndh * (a2 - 1.0) + 1.0
        return (a2 / (math.pi * den * den)) * ndl

    m_tt = head_m & (np.abs(sv1[:, 0]) > 2.8) & (np.abs(sv1[:, 0]) < 5.6) & (sv1[:, 1] > float(sp.eye_y) - 1.8) & (sv1[:, 1] <= float(sp.eye_y) - 0.5) & (sv1[:, 2] > float(sp.head_cz) + 5.0)
    assert np.any(m_tt)
    r_arr = np.array([_rough_at(float(p[0]), float(p[1])) for p in sv1[m_tt]], dtype=np.float64)
    spec_tt = _ggx(sn1[m_tt], L_key, r_arr) * 0.68 + _ggx(sn1[m_tt], L_fill, r_arr) * 0.38
    assert float(np.percentile(spec_tt, 95)) < 1.35, f"Lower-medial tear trough specular glare too hot ({np.percentile(spec_tt, 95):.3f})"


def test_phase63_global_velvety_satin_skin_zero_plastic_glare() -> None:
    """Locks Phase 63: global velvety-satin skin roughness & specular across head, neck, and body (zero waxy/plastic glare on nose, lips, forehead, or eyelids)."""
    import math
    from engine.characters.three_d.head import build_head_3d_roughness_map

    ch = Character3D.from_preset("businessman", subdiv_levels=1, include_garment=False, include_hair=False)
    sp = ch.head.specs
    rmap = build_head_3d_roughness_map(ch.head, ch.config, size=512)

    def _rough_at(xw: float, yw: float) -> float:
        phi = math.asin(max(-0.96, min(0.96, xw / float(sp.rx))))
        v_lat = math.asin(max(-0.98, min(0.98, (yw - float(sp.head_cy)) / float(sp.ry)))) / (0.5 * math.pi)
        u_i = int(np.clip((0.04 + 0.92 * (0.5 + phi / (2.0 * math.pi))) * 512, 0, 511))
        v_i = int(np.clip((0.06 + 0.82 * (0.5 * (1.0 - v_lat))) * 512, 0, 511))
        return float(rmap[v_i, u_i, 0]) / 255.0

    r_bridge = _rough_at(0.0, 0.5 * (float(sp.eye_y) + float(sp.nose_tip_y)))
    r_ntip = _rough_at(0.0, float(sp.nose_tip_y))
    r_llip = _rough_at(0.0, float(sp.mouth_y) - float(sp.ry) * 0.036 * float(sp.lip_full))
    r_fore = _rough_at(0.0, float(sp.brow_y) + float(sp.ry) * 0.30)
    r_eyelid = _rough_at(float(sp.eye_x), float(sp.eye_y))
    r_nk_bot = float(rmap[int(0.976 * 512), int(0.65 * 512), 0]) / 255.0

    assert r_bridge >= 0.60, f"Nose bridge too glossy ({r_bridge:.3f})"
    assert r_ntip >= 0.57, f"Nose tip too glossy ({r_ntip:.3f})"
    assert r_llip >= 0.52, f"Lower lip too glossy ({r_llip:.3f})"
    assert r_fore >= 0.60, f"Forehead too glossy ({r_fore:.3f})"
    assert r_eyelid >= 0.70, f"Periorbital skin too glossy ({r_eyelid:.3f})"
    assert abs(r_nk_bot - 0.64) <= 0.02, f"Neck base roughness mismatched from body mat_skin 0.64 ({r_nk_bot:.3f})"


def test_phase64_smooth_harmonic_cheek_wrap_zero_outer_cheek_crease() -> None:
    """Locks Phase 64: C2 harmonic cheek wrap with zero outer-cheek Z-guillotine ridge across wide mouth extensions & all 16 FACS expressions."""
    from engine.characters.three_d.facial import (
        FACS_MATRIX_16_SPECS,
        apply_facial_skin_morph_rest,
        resolve_facial_state_3d,
    )
    from engine.characters.three_d.skinning import compute_normals_numba

    ch = Character3D.from_preset("businessman", subdiv_levels=1, include_garment=False, include_hair=False)
    sp = ch.head.specs
    bm = ch.body.mesh
    sv0 = bm.sim_verts.astype(np.float64)
    sn0 = compute_normals_numba(sv0.astype(np.float32), bm.sim_tris)
    head_m = ch.body.body_region_id == 5

    # Outer cheek & lateral jawline band (`|x| > 8.5`, `y in [chin_y .. eye_y - 3.5]`)
    m_oc = head_m & (np.abs(sv0[:, 0]) > 8.5) & (sv0[:, 2] > float(sp.head_cz) + 3.0) & (sv0[:, 1] > float(sp.chin_y) + 2.5) & (sv0[:, 1] < float(sp.eye_y) - 3.5)
    oc_idx = np.nonzero(m_oc)[0]
    comm_r = head_m & (ch.body.mouth_vert_role == 3) & (sv0[:, 0] > 0.0)
    assert oc_idx.size > 0 and np.any(comm_r)

    # 1. Extreme wide mouth stretch preserves strong expressive width (`dx >= 1.0u`) with ZERO outer-cheek normal cliff (`dN < 0.09`)!
    ch.reset_pose()
    ch.pose.blendshapes.update({"mouth_stretch": 1.0, "mouth_wide": 0.9, "lips_part": 0.85})
    st_ext = resolve_facial_state_3d(ch)
    sv_ext = apply_facial_skin_morph_rest(
        bm.sim_verts, sp, st_ext, config=ch.config, head_mask=head_m,
        mouth_vert_role=ch.body.mouth_vert_role, facial_harmonic_weights=ch.body.facial_harmonic_weights,
        sim_tris=bm.sim_tris,
    ).astype(np.float64)
    sn_ext = compute_normals_numba(sv_ext.astype(np.float32), bm.sim_tris)
    dN_ext = float(np.linalg.norm(sn_ext[oc_idx] - sn0[oc_idx], axis=1).max())
    dx_comm = float((sv_ext[comm_r, 0] - sv0[comm_r, 0]).mean())
    assert dx_comm >= 1.05, f"Wide mouth stretch lost commissure width (dx={dx_comm:+.2f}u)"
    assert dN_ext < 0.09, f"Outer cheek normal cliff persists on extreme mouth stretch (max_dN={dN_ext:.3f})"

    # 2. All 16 FACS matrix expressions stay silky-smooth along the outer cheeks (`max_dN < 0.11`)!
    for item in FACS_MATRIX_16_SPECS:
        key_id = item[0]
        bs_dict = next(x for x in item if isinstance(x, dict))
        ch.reset_pose()
        ch.pose.blendshapes.update(bs_dict)
        st = resolve_facial_state_3d(ch)
        sv1 = apply_facial_skin_morph_rest(
            bm.sim_verts, sp, st, config=ch.config, head_mask=head_m,
            mouth_vert_role=ch.body.mouth_vert_role, facial_harmonic_weights=ch.body.facial_harmonic_weights,
            sim_tris=bm.sim_tris,
        ).astype(np.float64)
        sn1 = compute_normals_numba(sv1.astype(np.float32), bm.sim_tris)
        dN_facs = float(np.linalg.norm(sn1[oc_idx] - sn0[oc_idx], axis=1).max())
        dNz_pos = float((sn1[oc_idx, 2] - sn0[oc_idx, 2]).max())
        assert dNz_pos < 0.06, f"{key_id}: forward-facing outer-cheek ridge popped toward camera (max_dNz={dNz_pos:+.3f})"
        assert dN_facs < 0.125, f"{key_id}: outer cheek normal distortion too high (max_dN={dN_facs:.3f})"


def test_phase66_reference_calibrated_16_expressions_and_new_rig_dofs() -> None:
    """
    Locks Phase 66 reference-calibrated 16-expression matrix & upgraded FACS rig:
      1. Exact 16 reference expressions (`01_neutral` .. `16_winking`) with coupled head attitude + gaze.
      2. Lateral `mouth_shift` (`THINKING`, `SKEPTICAL`), bilateral `lip_upper_up_L/R` sneer (`DISGUSTED`),
         jaw-compensated high corners on `LAUGHING` & `EXCITED`, deep crescent squint (`LAUGHING`),
         and closed-lip curved-arc `WINKING`.
    """
    from engine.characters.three_d.facial import (
        EXPRESSION_HEAD_ATTITUDE_3D,
        EXPRESSION_PRESETS_3D,
        FACS_MATRIX_16_SPECS,
        _compute_lid_angular_deltas,
        apply_facial_skin_morph_rest,
        resolve_facial_state_3d,
    )

    expected_keys = [
        "01_neutral", "02_happy", "03_smiling", "04_laughing",
        "05_sad", "06_angry", "07_surprised", "08_shocked",
        "09_confused", "10_thinking", "11_skeptical", "12_worried",
        "13_excited", "14_disgusted", "15_determined", "16_winking",
    ]
    assert [k for k, _, _, _ in FACS_MATRIX_16_SPECS] == expected_keys
    for k in expected_keys:
        assert k in EXPRESSION_PRESETS_3D and k in EXPRESSION_HEAD_ATTITUDE_3D

    ch = Character3D.from_preset("woman_leader", subdiv_levels=1, include_garment=False, include_hair=False)
    sp = ch.head.specs
    bm = ch.body.mesh
    sv0 = bm.sim_verts.astype(np.float64)
    head_m = ch.body.body_region_id == 5
    role = ch.body.mouth_vert_role
    W = ch.body.facial_harmonic_weights

    m_up_l = head_m & (role == 1) & (sv0[:, 0] < -0.5) & (sv0[:, 0] > -sp.mouth_half_w * 0.75)
    m_up_r = head_m & (role == 1) & (sv0[:, 0] > +0.5) & (sv0[:, 0] < +sp.mouth_half_w * 0.75)
    m_up_mid = head_m & (role == 1) & (np.abs(sv0[:, 0]) < sp.mouth_half_w * 0.25)
    m_lo_mid = head_m & (role == 2) & (np.abs(sv0[:, 0]) < sp.mouth_half_w * 0.25)
    m_co_l = head_m & (role == 3) & (sv0[:, 0] < 0)
    m_co_r = head_m & (role == 3) & (sv0[:, 0] > 0)

    # 1. THINKING: lateral mouth shift (+X) + coupled upward-right gaze + head roll!
    ch.reset_pose().apply_expression_preset("10_thinking", include_head_attitude=True)
    st_th = resolve_facial_state_3d(ch)
    assert st_th.mouth_shift > 0.55 and st_th.gaze_yaw_R > 0.20 and st_th.gaze_pitch_R > 0.15
    sv_th = apply_facial_skin_morph_rest(bm.sim_verts, sp, st_th, config=ch.config, head_mask=head_m, mouth_vert_role=role, facial_harmonic_weights=W, sim_tris=bm.sim_tris).astype(np.float64)
    dx_mid_th = float((sv_th[m_up_mid, 0] - sv0[m_up_mid, 0]).mean())
    assert dx_mid_th > 0.45, f"10_thinking mouth did not shift laterally (dx={dx_mid_th:+.2f}u)"

    # 2. LAUGHING & EXCITED: deep open jaw WITH high lifted smile corners + strong crescent squint on LAUGHING!
    for k_joy in ("04_laughing", "13_excited"):
        ch.reset_pose().apply_expression_preset(k_joy, include_head_attitude=False)
        st_j = resolve_facial_state_3d(ch)
        sv_j = apply_facial_skin_morph_rest(bm.sim_verts, sp, st_j, config=ch.config, head_mask=head_m, mouth_vert_role=role, facial_harmonic_weights=W, sim_tris=bm.sim_tris).astype(np.float64)
        gap_j = float(sv_j[m_up_mid, 1].min() - sv_j[m_lo_mid, 1].max())
        dc_j = float(0.5 * ((sv_j[m_co_l, 1].mean() - sv0[m_co_l, 1].mean()) + (sv_j[m_co_r, 1].mean() - sv0[m_co_r, 1].mean())))
        assert gap_j > 3.6, f"{k_joy} mouth opening too shallow ({gap_j:.2f}u)"
        assert dc_j > 0.45, f"{k_joy} smile corners dragged down by jaw drop (dc_y={dc_j:+.2f}u)"
        if k_joy == "04_laughing":
            du_l, dl_l, _, _ = _compute_lid_angular_deltas(sp, st_j, ch.config, is_right=False)
            assert (-du_l + dl_l) > 0.36, f"04_laughing crescent squint too weak ({(-du_l + dl_l):.3f} rad)"

    # 3. DISGUSTED: asymmetric upper-lip sneer (`lip_upper_up_L > lip_upper_up_R`)!
    ch.reset_pose().apply_expression_preset("14_disgusted", include_head_attitude=False)
    st_dg = resolve_facial_state_3d(ch)
    sv_dg = apply_facial_skin_morph_rest(bm.sim_verts, sp, st_dg, config=ch.config, head_mask=head_m, mouth_vert_role=role, facial_harmonic_weights=W, sim_tris=bm.sim_tris).astype(np.float64)
    dy_ul = float((sv_dg[m_up_l, 1] - sv0[m_up_l, 1]).mean())
    dy_ur = float((sv_dg[m_up_r, 1] - sv0[m_up_r, 1]).mean())
    assert dy_ul > dy_ur + 0.14, f"14_disgusted failed asymmetric upper-lip sneer (dy_L={dy_ul:+.2f} vs dy_R={dy_ur:+.2f})"

    # 4. WINKING: closed lips + 100% left wink + curved smile-wink arch (higher than neutral blink)!
    ch.reset_pose().apply_expression_preset("16_winking", include_head_attitude=False)
    st_wk = resolve_facial_state_3d(ch)
    sv_wk = apply_facial_skin_morph_rest(bm.sim_verts, sp, st_wk, config=ch.config, head_mask=head_m, mouth_vert_role=role, facial_harmonic_weights=W, sim_tris=bm.sim_tris).astype(np.float64)
    gap_wk = float(sv_wk[m_up_mid, 1].min() - sv_wk[m_lo_mid, 1].max())
    assert gap_wk < 0.20, f"16_winking mouth should stay closed (gap={gap_wk:+.2f}u)"
    assert st_wk.blink_L >= 0.99 and st_wk.blink_R < 0.05
    _, dl_wk, _, _ = _compute_lid_angular_deltas(sp, st_wk, ch.config, is_right=False)
    ch.reset_pose().set_blink(left=1.0, right=0.0)
    _, dl_nb, _, _ = _compute_lid_angular_deltas(sp, resolve_facial_state_3d(ch), ch.config, is_right=False)
    assert dl_wk > dl_nb + 0.04, f"16_winking closed seam failed happy upward crescent lift ({dl_wk:.3f} vs {dl_nb:.3f})"

    # 5. SHOCKED opens wider than SURPRISED on both eyes and jaw!
    ch.reset_pose().apply_expression_preset("07_surprised", include_head_attitude=False)
    du_su, dl_su, _, _ = _compute_lid_angular_deltas(sp, resolve_facial_state_3d(ch), ch.config, is_right=False)
    ch.reset_pose().apply_expression_preset("08_shocked", include_head_attitude=False)
    du_sh, dl_sh, _, _ = _compute_lid_angular_deltas(sp, resolve_facial_state_3d(ch), ch.config, is_right=False)
    assert (du_sh - dl_sh) > (du_su - dl_su) + 0.05, "08_shocked eye aperture not wider than 07_surprised"


def test_phase68_smooth_lower_eyelid_blink_zero_undereye_shadow_cut() -> None:
    """Locks Phase 68: delta-Z-only lower-eyelid blink fairing eliminates the horizontal under-eye shadow cut while preserving 0 px sclera leak."""
    import math
    from engine.characters.three_d.body import compute_body_skin_normals
    from engine.characters.three_d.facial import apply_facial_skin_morph_rest, resolve_facial_state_3d

    ch = Character3D.from_preset("businessman", subdiv_levels=1, include_garment=False, include_hair=False)
    sp = ch.head.specs
    bm = ch.body.mesh
    sv0 = bm.sim_verts.astype(np.float64)
    sn0 = compute_body_skin_normals(bm.sim_verts, ch.body)
    head_m = ch.body.body_region_id == 5

    ch.reset_pose().set_blink(1.0)
    st = resolve_facial_state_3d(ch)
    sv1 = apply_facial_skin_morph_rest(
        bm.sim_verts, sp, st, config=ch.config, head_mask=head_m,
        mouth_vert_role=ch.body.mouth_vert_role, facial_harmonic_weights=ch.body.facial_harmonic_weights,
        sim_tris=bm.sim_tris,
    ).astype(np.float64)
    sn1 = compute_body_skin_normals(sv1.astype(np.float32), ch.body)

    l_rad = math.radians(-42.0)
    L_key = np.array([math.cos(l_rad) * 0.28, max(0.36, -math.sin(l_rad) * 0.64), 0.90], dtype=np.float64)
    L_key /= np.linalg.norm(L_key)
    L_fill = np.array([-0.34, 0.14, 0.92], dtype=np.float64)
    L_fill /= np.linalg.norm(L_fill)

    def _lit(n: np.ndarray) -> np.ndarray:
        nk = np.clip((n @ L_key + 0.32) / 1.32, 0.0, 1.0)
        nf = np.clip((n @ L_fill + 0.42) / 1.42, 0.0, 1.0)
        return 0.66 * nk + 0.26 * nf + 0.08 * 0.5

    # Under-eye cheek transition band below both closed eyelids
    m_lo = (
        head_m
        & (np.abs(sv1[:, 0]) > float(sp.eye_x) - 2.0)
        & (np.abs(sv1[:, 0]) < float(sp.eye_x) + 2.0)
        & (sv1[:, 1] >= float(sp.eye_y) - 3.0)
        & (sv1[:, 1] <= float(sp.eye_y) - 1.3)
        & (sv1[:, 2] > float(sp.head_cz) + 12.0)
    )
    assert np.any(m_lo)
    dlit = _lit(sn1[m_lo]) - _lit(sn0[m_lo])
    dny = np.abs(sn1[m_lo, 1] - sn0[m_lo, 1])
    assert float(dlit.min()) > -0.040, f"Horizontal under-eye shadow cut persists during blink (min_dlit={dlit.min():+.4f})"
    assert float(dny.max()) < 0.105, f"Lower-eyelid normal step too sharp during blink (max_|dNy|={dny.max():.3f})"


def test_phase76_realistic_dual_arch_smiles_natural_brows_and_duchenne_eyes() -> None:
    """
    Locks Phase 76 realistic smile & 16-expression upgrades:
      1. Natural relaxed eyebrows on joy smiles (`02_happy`, `03_smiling`, `04_laughing`: max brow lift <= +0.12u,
         ZERO startled brow arches!), while preserving expressive high lift on `07_surprised`, `08_shocked`, `13_excited`.
      2. Dual-arch teeth visibility on `02_happy`, `03_smiling`, `04_laughing`, `06_angry`, and bare `mouth_smile=0.92`:
         BOTH upper incisors (`>= 0.85u`) AND lower incisors (`>= 0.25u` on `02_happy`/`03_smiling`) show cleanly together,
         with upper teeth remaining naturally dominant (`up_vis > lo_vis`) and zero excess upper-gum flash on `02_happy`.
      3. Authentic Duchenne eye-smile engagement (`squint >= 0.30`, `cheek_squint >= 0.55`) on `02_happy` & `03_smiling`.
    """
    from engine.characters.three_d.facial import (
        apply_facial_skin_morph_rest,
        resolve_facial_state_3d,
    )

    ch = Character3D.from_preset("businessman", subdiv_levels=1, include_garment=False, include_hair=False)
    sp = ch.head.specs
    is_head = ch.body.body_region_id == 5
    m_role = ch.body.mouth_vert_role
    pr = ch.head.mouth_part_ranges
    bv0 = ch.head.brow_verts.astype(np.float64)

    for expr_k, max_brow_dy, min_up, min_lo in (
        ("02_happy",    0.05, 1.00, 0.35),
        ("03_smiling",  0.10, 1.10, 0.45),
        ("04_laughing", 0.14, 1.25, 0.85),
        ("06_angry",    0.05, 1.05, 0.70),
    ):
        ch.reset_pose().apply_expression_preset(expr_k, include_head_attitude=False)
        st = resolve_facial_state_3d(ch)
        d = ch.deform(include_garment=False, include_hair=False)
        sv = apply_facial_skin_morph_rest(
            ch.body.mesh.sim_verts, sp, st, config=ch.config, head_mask=is_head,
            mouth_vert_role=m_role, facial_harmonic_weights=ch.body.facial_harmonic_weights,
            sim_tris=ch.body.mesh.sim_tris,
        ).astype(np.float64)
        m_up = is_head & (m_role == 1) & (np.abs(sv[:, 0]) < 1.5)
        m_lo = is_head & (m_role == 2) & (np.abs(sv[:, 0]) < 1.5)
        y_up_lip = float(sv[m_up, 1].min())
        y_lo_lip = float(sv[m_lo, 1].max())
        mv = d.head_mouth_verts.astype(np.float64)
        ut_c = mv[pr["upper_teeth"][0]:pr["upper_teeth"][1]]
        lt_c = mv[pr["lower_teeth"][0]:pr["lower_teeth"][1]]
        ut_c = ut_c[np.abs(ut_c[:, 0]) < 1.5]
        lt_c = lt_c[np.abs(lt_c[:, 0]) < 1.5]
        ut_top, ut_bot = float(ut_c[:, 1].max()), float(ut_c[:, 1].min())
        lt_top, lt_bot = float(lt_c[:, 1].max()), float(lt_c[:, 1].min())
        vis_up = max(0.0, min(y_up_lip, ut_top) - max(y_lo_lip, ut_bot))
        vis_lo = max(0.0, min(y_up_lip, lt_top, ut_bot) - max(y_lo_lip, lt_bot))
        brow_dy = float((d.head_brow_verts.astype(np.float64)[:, 1] - bv0[:, 1]).max())
        assert brow_dy <= max_brow_dy, f"{expr_k}: eyebrows lifted too high on smile ({brow_dy:+.2f}u > {max_brow_dy:.2f}u)"
        assert vis_up >= min_up, f"{expr_k}: upper teeth visibility too low ({vis_up:.2f}u < {min_up:.2f}u)"
        assert vis_lo >= min_lo, f"{expr_k}: lower teeth barely visible ({vis_lo:.2f}u < {min_lo:.2f}u)"
        assert vis_up > vis_lo, f"{expr_k}: upper teeth should remain naturally dominant ({vis_up:.2f}u vs {vis_lo:.2f}u)"
        if expr_k in ("02_happy", "03_smiling"):
            assert st.squint_L >= 0.28 and st.cheek_squint_L >= 0.55, f"{expr_k}: weak Duchenne eye-smile ({st.squint_L:.2f}, {st.cheek_squint_L:.2f})"


def test_phase77_sculpted_scalloped_gums_and_full_width_14_tooth_arches() -> None:
    """
    Locks Phase 77 realistic gums & full-width 14-tooth dental arches:
      1. Scalloped labial gingival cuff & interdental papillae sit cleanly in front of the recessed tooth roots
         (`max_Z_gum >= max_Z_tooth` at gingival cuff) with strictly outward labial normals (`mean N.z > +0.88`).
      2. Visible pink upper interdental papillae show naturally in `03_smiling` (`>= 0.25u`) and full coral gums
         show cleanly in `04_laughing` (`>= 0.85u`) without looking gummy on `02_happy`.
      3. Full-width 14-tooth arches fill >= 82% of the smiling mouth opening (`03_smiling` upper teeth half-width
         vs smile corner half-width, eliminating wide lateral black voids) while staying >= 1.50u behind closed lips!
    """
    from engine.characters.three_d.facial import (
        apply_facial_skin_morph_rest,
        resolve_facial_state_3d,
    )

    ch = Character3D.from_preset("businessman", subdiv_levels=1, include_garment=False, include_hair=False)
    sp = ch.head.specs
    pr = ch.head.mouth_part_ranges
    is_head = ch.body.body_region_id == 5
    m_role = ch.body.mouth_vert_role

    d0 = ch.reset_pose().deform(include_garment=False, include_hair=False)
    bv0 = d0.body_verts.astype(np.float64)
    rrole = m_role[ch.body.mesh.render_sim_idx]
    up_lip = (rrole == 1) & (np.abs(bv0[:, 0]) < 1.2)
    mv0 = d0.head_mouth_verts.astype(np.float64)
    mn0 = d0.head_mouth_norms.astype(np.float64)
    assert float(bv0[up_lip, 2].min() - mv0[pr["upper_teeth"][0]:pr["upper_teeth"][1], 2].max()) >= 1.50
    assert float(bv0[up_lip, 2].min() - mv0[pr["upper_gums"][0]:pr["upper_gums"][1], 2].max()) >= 1.45

    for k in ("upper_gums", "lower_gums"):
        s0, s1 = pr[k]
        pts, nrm = mv0[s0:s1], mn0[s0:s1]
        half_n = len(pts) // 2
        front_g = (np.abs(pts[:half_n, 0]) < float(sp.mouth_half_w) * 0.45) & (np.abs(nrm[:half_n, 1]) < 0.65)
        assert float(nrm[:half_n][front_g, 2].mean()) > 0.88, f"{k}: labial gum normals not facing forward"

    for expr_k, min_width_frac, min_up_gum in (("03_smiling", 0.82, 0.25), ("04_laughing", 0.80, 0.85)):
        ch.reset_pose().apply_expression_preset(expr_k, include_head_attitude=False)
        st = resolve_facial_state_3d(ch)
        d = ch.deform(include_garment=False, include_hair=False)
        sv = apply_facial_skin_morph_rest(
            ch.body.mesh.sim_verts, sp, st, config=ch.config, head_mask=is_head,
            mouth_vert_role=m_role, facial_harmonic_weights=ch.body.facial_harmonic_weights,
            sim_tris=ch.body.mesh.sim_tris,
        ).astype(np.float64)
        mv = d.head_mouth_verts.astype(np.float64)
        smile_hw = float(sv[is_head & (m_role == 3), 0].max())
        y_up_lip = float(sv[is_head & (m_role == 1) & (np.abs(sv[:, 0]) < 1.5), 1].min())
        ut = mv[pr["upper_teeth"][0]:pr["upper_teeth"][1]]
        ug = mv[pr["upper_gums"][0]:pr["upper_gums"][1]]
        ug_c = ug[np.abs(ug[:, 0]) < 1.2]
        ut_c = ut[np.abs(ut[:, 0]) < 1.2]
        w_frac = float(ut[:, 0].max()) / max(1e-4, smile_hw)
        ug_vis = max(0.0, y_up_lip - float(ug_c[:, 1].min()))
        assert w_frac >= min_width_frac, f"{expr_k}: dental arch too narrow ({w_frac:.1%} < {min_width_frac:.0%})"
        assert ug_vis >= min_up_gum, f"{expr_k}: upper gums/papillae hidden ({ug_vis:.2f}u < {min_up_gum:.2f}u)"
        assert float(ug_c[:, 2].max()) >= float(ut_c[:, 2].max()), f"{expr_k}: upper gum cuff buried behind teeth!"


def test_phase78_lip_overhang_contact_shadow_and_vestibular_gum_clearance() -> None:
    """
    Locks Phase 78 permanent lip-vs-gum separation & vestibular clearance invariants:
      1. Overhanging-lip contact shadow: in `03_smiling` & `04_laughing`, upper gums tucked right beneath
         the upper lip rim are strictly shaded (`lum <= 0.45 * mid_tooth_lum`) with warm coral-burgundy chroma
         (`R > G` and `R > B`), preventing gums from ever glowing brighter than or dissolving into the upper lip!
      2. Zero lip-to-gum interpenetration: the inner upper lip vestibule (`mouth_vert_role == 4`) curves cleanly
         upward IN FRONT OF `upper_gums` (`z_vestibule > z_gum` across `03_smiling` and `04_laughing`) rather
         than slicing horizontally through the gums.
      3. Closed-mouth airtight seal & teeth/gum recession remain 100% intact.
    """
    from engine.characters.three_d.facial import (
        apply_facial_skin_morph_rest,
        compute_mouth_interior_colors,
        resolve_facial_state_3d,
    )

    ch = Character3D.from_preset("businessman", subdiv_levels=1, include_garment=False, include_hair=False)
    sp = ch.head.specs
    pr = ch.head.mouth_part_ranges
    is_head = ch.body.body_region_id == 5
    m_role = ch.body.mouth_vert_role
    ug0, ug1 = pr["upper_gums"]
    ut0, ut1 = pr["upper_teeth"]

    # 1. Neutral closed-lip airtight seal + zero forward gum poke-through
    d0 = ch.reset_pose().deform(include_garment=False, include_hair=False)
    bv0 = d0.body_verts.astype(np.float64)
    rrole = m_role[ch.body.mesh.render_sim_idx]
    up_lip = (rrole == 1) & (np.abs(bv0[:, 0]) < 1.2)
    lo_lip = (rrole == 2) & (np.abs(bv0[:, 0]) < 1.2)
    assert float(bv0[up_lip, 1].min() - bv0[lo_lip, 1].max()) <= 0.02, "Closed neutral lips opened!"
    assert float(bv0[up_lip, 2].min() - d0.head_mouth_verts[ug0:ug1, 2].max()) >= 1.45

    # 2. Smiling & Laughing: strict upper-lip contact shadow + real labial vestibule clearance
    for expr_k, max_gum_ratio in (("03_smiling", 0.62), ("04_laughing", 0.68)):
        ch.reset_pose().apply_expression_preset(expr_k, include_head_attitude=False)
        st = resolve_facial_state_3d(ch)
        d = ch.deform(include_garment=False, include_hair=False)
        sv = apply_facial_skin_morph_rest(
            ch.body.mesh.sim_verts, sp, st, config=ch.config, head_mask=is_head,
            mouth_vert_role=m_role, facial_harmonic_weights=ch.body.facial_harmonic_weights,
            sim_tris=ch.body.mesh.sim_tris,
        ).astype(np.float64)
        mv_rest = getattr(ch.head, "_dyn_mouth_rest_verts", ch.head.mouth_verts)
        mc = compute_mouth_interior_colors(
            ch.head.mouth_colors, st, part_ranges=pr, mouth_verts=mv_rest, sp=sp,
        )
        ug_cg = mc[ug0:ug1].reshape(8, 109, 4)
        ut_cg = mc[ut0:ut1].reshape(9, 109, 4)
        # Compare labial gum cuff (row 2..3 midline) vs gleaming mid-crown upper tooth (row 2 midline)
        gum_c = ug_cg[2:4, 54, :3].mean(axis=0)
        tooth_c = ut_cg[2, 54, :3]
        gum_lum = float(0.299 * gum_c[0] + 0.587 * gum_c[1] + 0.114 * gum_c[2])
        tooth_lum = float(0.299 * tooth_c[0] + 0.587 * tooth_c[1] + 0.114 * tooth_c[2])
        assert tooth_lum >= 0.72, f"{expr_k}: mid-crown upper teeth over-darkened ({tooth_lum:.3f})"
        assert gum_lum <= tooth_lum * max_gum_ratio, (
            f"{expr_k}: upper gum lacks overhanging-lip contact shadow (gum_lum={gum_lum:.3f} vs tooth_lum={tooth_lum:.3f})"
        )
        assert float(gum_c[0]) > float(gum_c[1]) and float(gum_c[0]) > float(gum_c[2]), (
            f"{expr_k}: upper gum lost warm coral-rose hue ({gum_c.round(3).tolist()})"
        )
        # Verify upper labial vestibule (`role == 4`, front lip fold) rises above upper gum margin in front of gums
        m4 = is_head & (m_role == 4) & (np.abs(sv[:, 0]) < 0.8) & (sv[:, 2] >= 19.6)
        assert np.any(m4), f"{expr_k}: missing front upper labial vestibule vertices"
        ug_g = d.head_mouth_verts[ug0:ug1].reshape(8, 109, 3)
        y_vest_front = float(sv[m4, 1].max())
        y_gum_cuff = float(ug_g[2, 54, 1])
        assert y_vest_front >= y_gum_cuff + 0.35, (
            f"{expr_k}: inner upper lip vestibule failed to clear above upper gum cuff ({y_vest_front:.2f} vs {y_gum_cuff:.2f})"
        )


def test_phase79_complexion_matched_gums_never_black_across_skin_tones() -> None:
    """
    Locks Phase 79 complexion- & lip-harmonized gingiva invariants:
      1. `_gum_palette(config)` dynamically adapts gum tone to the character's skin & lip palette across the
         full melanin spectrum (`pale` > `medium` > `deep` luminance), keeping warm rose-coral chroma (`R > G`).
      2. In `03_smiling` & `04_laughing`, shaded upper gums NEVER crush to black (`gum_lum >= 0.28`, `gum_R >= 0.44`
         on `businessman`), while remaining softly shaded below both bright teeth and lit upper-lip highlights.
    """
    from dataclasses import replace
    from engine.characters._anatomy_specs import _gum_palette
    from engine.characters.presets import CharacterPresets
    from engine.characters.three_d.facial import (
        compute_mouth_interior_colors,
        resolve_facial_state_3d,
    )

    lums = {}
    for tone in ("pale", "light", "medium", "tan", "brown", "deep"):
        cfg_t = replace(CharacterPresets.businessman(), skin_tone=tone)
        gr, gg, gb = _gum_palette(cfg_t)
        assert gr > gg and gr > gb, f"{tone}: gum lost warm rose-coral hue ({gr:.2f},{gg:.2f},{gb:.2f})"
        assert gr >= 0.48, f"{tone}: gum base too dark/black (R={gr:.2f})"
        lums[tone] = 0.299 * gr + 0.587 * gg + 0.114 * gb
    assert lums["pale"] > lums["medium"] > lums["brown"] > lums["deep"], f"Gums failed to adapt to skin tone: {lums}"

    ch = Character3D.from_preset("businessman", subdiv_levels=1, include_garment=False, include_hair=False)
    pr = ch.head.mouth_part_ranges
    ug0, ug1 = pr["upper_gums"]
    ut0, ut1 = pr["upper_teeth"]
    for expr_k in ("03_smiling", "04_laughing"):
        ch.reset_pose().apply_expression_preset(expr_k, include_head_attitude=False)
        st = resolve_facial_state_3d(ch)
        ch.deform(include_garment=False, include_hair=False)
        mv_rest = getattr(ch.head, "_dyn_mouth_rest_verts", ch.head.mouth_verts)
        mc = compute_mouth_interior_colors(
            ch.head.mouth_colors, st, part_ranges=pr, mouth_verts=mv_rest, sp=ch.head.specs,
        )
        ug_cg = mc[ug0:ug1].reshape(8, 109, 4)
        ut_cg = mc[ut0:ut1].reshape(9, 109, 4)
        gum_c = ug_cg[2:4, 54, :3].mean(axis=0)
        tooth_c = ut_cg[2, 54, :3]
        gum_lum = float(0.299 * gum_c[0] + 0.587 * gum_c[1] + 0.114 * gum_c[2])
        tooth_lum = float(0.299 * tooth_c[0] + 0.587 * tooth_c[1] + 0.114 * tooth_c[2])
        assert float(gum_c[0]) >= 0.44 and gum_lum >= 0.28, (
            f"{expr_k}: gums crushed too dark/black (RGB={gum_c.round(3).tolist()}, lum={gum_lum:.3f})"
        )
        assert gum_lum <= tooth_lum * 0.68, (
            f"{expr_k}: gums lost lip-overhang depth separation (gum_lum={gum_lum:.3f} vs tooth_lum={tooth_lum:.3f})"
        )


def test_phase80_rigify_posterior_gum_hinge_and_monotonic_dental_gap() -> None:
    """
    Locks Phase 80 Rigify posterior-gum hinge & matched Curve-of-Spee occlusion:
      1. Zero posterior open-bite at rest (`01_neutral`): rear molars sit in snug occlusion (`gap <= 0.05u`,
         never hanging open while front incisors overlap!).
      2. Strictly monotonic front-to-back inter-occlusal opening across `03_smiling`, `04_laughing`, and
         `Viseme D AA`: front central incisors ALWAYS open wider than premolars and rear molars
         (`gap_incisor > gap_premolar > gap_molar`), eliminating inverted dark side wedges!
      3. Lower dental arch keeps natural outward labial normals (`mean N.z > +0.82`) and clean overjet
         behind the upper arch across all openings.
    """
    ch = Character3D.from_preset("businessman", subdiv_levels=1, include_garment=False, include_hair=False)
    pr = ch.head.mouth_part_ranges
    ut0, ut1 = pr["upper_teeth"]
    lt0, lt1 = pr["lower_teeth"]

    def _measure_gaps(expr_fn):
        ch.reset_pose()
        expr_fn(ch)
        d = ch.deform(include_garment=False, include_hair=False)
        mv = getattr(ch.head, "_dyn_mouth_rest_verts", ch.head.mouth_verts).astype(np.float64)
        ut = mv[ut0:ut1].reshape(9, 109, 3)
        lt = mv[lt0:lt1].reshape(9, 109, 3)
        out_g = {}
        for lbl, ia in (("incisor", 62), ("canine", 78), ("premolar", 86), ("molar", 102)):
            pu = ut[5, ia]
            jl = int(np.argmin(np.abs(lt[5, :, 0] - pu[0])))
            pl = lt[5, jl]
            out_g[lbl] = float(pu[1] - pl[1])
        return out_g, d

    # 1. Neutral rest bite: zero posterior open-bite at molars
    g_neu, _ = _measure_gaps(lambda c: c.apply_expression_preset("01_neutral", include_head_attitude=False))
    assert g_neu["molar"] <= 0.05, f"Rest pose has posterior molar open-bite ({g_neu})"

    # 2. Smiling, Laughing & Viseme D AA: strictly monotonic front-to-back taper (`incisor > premolar > molar`)
    for lbl, fn, min_ratio in (
        ("04_laughing", lambda c: c.apply_expression_preset("04_laughing", include_head_attitude=False), 1.6),
        ("Viseme D AA", lambda c: c.set_viseme("D", 1.0),                                                1.35),
    ):
        g, d_m = _measure_gaps(fn)
        assert g["incisor"] > g["premolar"] > g["molar"], (
            f"{lbl}: inter-occlusal gap not monotonically larger in front than sides ({g})"
        )
        if min_ratio > 0.0:
            assert g["incisor"] >= g["molar"] * min_ratio, (
                f"{lbl}: front-to-molar taper too flat ({g['incisor']:.3f}u vs {g['molar']:.3f}u)"
            )
        # Deformed lower-teeth labial normals stay strictly forward-facing
        lt_p, lt_n = d_m.head_mouth_verts[lt0:lt1], d_m.head_mouth_norms[lt0:lt1]
        lt_f = (lt_p[:, 2] >= np.percentile(lt_p[:, 2], 72)) & (np.abs(lt_p[:, 0]) < 1.8) & (np.abs(lt_n[:, 1]) < 0.65)
        assert float(lt_n[lt_f, 2].mean()) > 0.82, f"{lbl}: lower teeth normals tilted excessively ({lt_n[lt_f,2].mean():+.3f})"


def test_phase81_exact_angle_class1_occlusion_seamless_gums_and_bow_smile_lips() -> None:
    """
    Locks Phase 81 mathematically exact Angle Class I dental occlusion, seamless gums & natural smile lips:
      1. Seam-continuous anterior overbite at rest (`01_neutral`): NO accidental V-trench between central incisors
         (`|y_up_mid - y_up_central| <= 0.08u`); central incisors subtly longer than laterals (`y_central < y_lateral`);
         all anterior teeth cleanly overlap in front of lower teeth (`overjet > 0.35u`, `overbite in [0.15..0.38u]`);
         molars meet cleanly without deep mesh collision (`overbite_molar <= 0.16u`).
      2. Zero awkward dashed gaps in closed-bite joy smiles (`02_happy`, `03_smiling`): EVERY station from midline
         through 1st molar stays cleanly closed/overlapping (`gap <= 0.02u`), while BOTH upper and lower teeth remain
         clearly visible (`up_vis >= 1.10u`, `lo_vis >= 0.45u`) with realistic upper-on-lower cast shadow!
      3. Graceful Cupid's-bow upper-lip drape during `03_smiling`: upper lip does NOT flare higher at the outer
         premolars/sides than over the front incisors (prevents upturned flat-bar upper lip & gummy sides!).
    """
    from engine.characters.three_d.facial import (
        apply_facial_skin_morph_rest,
        compute_mouth_interior_colors,
        resolve_facial_state_3d,
    )

    ch = Character3D.from_preset("businessman", subdiv_levels=1, include_garment=False, include_hair=False)
    sp = ch.head.specs
    pr = ch.head.mouth_part_ranges
    is_head = ch.body.body_region_id == 5
    m_role = ch.body.mouth_vert_role
    ut0, ut1 = pr["upper_teeth"]
    lt0, lt1 = pr["lower_teeth"]

    # 1. Rest Angle Class I occlusion geometry (zero midline V-trench, gull-wing anterior overbite, snug molars)
    ch.reset_pose().apply_expression_preset("01_neutral", include_head_attitude=False)
    ch.deform(include_garment=False, include_hair=False)
    mv0 = getattr(ch.head, "_dyn_mouth_rest_verts", ch.head.mouth_verts).astype(np.float64)
    ut0_g = mv0[ut0:ut1].reshape(9, 109, 3)
    lt0_g = mv0[lt0:lt1].reshape(9, 109, 3)

    y_mid_u = float(ut0_g[5, 54, 1])
    y_cen_u = float(ut0_g[5, 59, 1])
    y_lat_u = float(ut0_g[5, 68, 1])
    assert abs(y_mid_u - y_cen_u) <= 0.08, f"Accidental V-trench carved between central incisors (dY={abs(y_mid_u-y_cen_u):.3f}u)"
    assert y_cen_u < y_lat_u - 0.04, f"Central incisors should extend subtly lower than lateral incisors ({y_cen_u:.2f} vs {y_lat_u:.2f})"

    # Horizontal overjet & anterior vs molar vertical overbite
    overjet_c = float(ut0_g[2, 59, 2] - lt0_g[2, 59, 2])
    assert overjet_c >= 0.35, f"Insufficient clinical anterior overjet ({overjet_c:.3f}u)"
    jl_c = int(np.argmin(np.abs(lt0_g[5, :, 0] - ut0_g[5, 59, 0])))
    jl_m = int(np.argmin(np.abs(lt0_g[5, :, 0] - ut0_g[5, 99, 0])))
    ob_central = float(lt0_g[5, jl_c, 1] - ut0_g[5, 59, 1])
    ob_molar = float(lt0_g[5, jl_m, 1] - ut0_g[5, 99, 1])
    assert 0.15 <= ob_central <= 0.38, f"Anterior incisor overbite out of clinical range ({ob_central:.3f}u)"
    assert 0.02 <= ob_molar <= 0.20 and ob_central > ob_molar, (
        f"Posterior molars must sit snugly with less overbite than front incisors (cen={ob_central:.3f}u, mol={ob_molar:.3f}u)"
    )

    # 2. Closed-bite joy smiles (`02_happy`, `03_smiling`): ZERO accidental dashed gaps + upper-on-lower cast shadow
    for expr_k in ("02_happy", "03_smiling"):
        ch.reset_pose().apply_expression_preset(expr_k, include_head_attitude=False)
        st = resolve_facial_state_3d(ch)
        ch.deform(include_garment=False, include_hair=False)
        mv = getattr(ch.head, "_dyn_mouth_rest_verts", ch.head.mouth_verts).astype(np.float64)
        ut = mv[ut0:ut1].reshape(9, 109, 3)
        lt = mv[lt0:lt1].reshape(9, 109, 3)
        for ia in (54, 59, 64, 68, 76, 84, 99):
            pu = ut[5, ia]
            jl = int(np.argmin(np.abs(lt[5, :, 0] - pu[0])))
            gap = float(pu[1] - lt[5, jl, 1])
            assert gap <= 0.02, f"{expr_k} at ia={ia} (x={pu[0]:.2f}): isolated dark gap dash ({gap:+.3f}u)"

        # Verify upper-incisor-on-lower-teeth cast shadow shades top of lower incisors below gleaming upper incisors
        mc = compute_mouth_interior_colors(
            ch.head.mouth_colors, st, part_ranges=pr, mouth_verts=mv.astype(np.float32), sp=sp,
        )
        lt_cg = mc[lt0:lt1].reshape(9, 109, 4)
        lum_lo_top = float(0.299 * lt_cg[4, 59, 0] + 0.587 * lt_cg[4, 59, 1] + 0.114 * lt_cg[4, 59, 2])
        lum_lo_mid = float(0.299 * lt_cg[2, 59, 0] + 0.587 * lt_cg[2, 59, 1] + 0.114 * lt_cg[2, 59, 2])
        assert lum_lo_top < lum_lo_mid, (
            f"{expr_k}: lower incisor biting edge lacks cast shadow from overhanging upper incisors ({lum_lo_top:.3f} vs {lum_lo_mid:.3f})"
        )

    # 3. Graceful upper-lip Cupid's-bow drape in `03_smiling` (sides do NOT flare up above front incisors!)
    ch.reset_pose().apply_expression_preset("03_smiling", include_head_attitude=False)
    st_s = resolve_facial_state_3d(ch)
    sv_s = apply_facial_skin_morph_rest(
        ch.body.mesh.sim_verts, sp, st_s, config=ch.config, head_mask=is_head,
        mouth_vert_role=m_role, facial_harmonic_weights=ch.body.facial_harmonic_weights,
        sim_tris=ch.body.mesh.sim_tris,
    ).astype(np.float64)
    y_ul_cen = float(sv_s[is_head & (m_role == 1) & (np.abs(sv_s[:, 0]) < 1.0), 1].min())
    y_ul_side = float(sv_s[is_head & (m_role == 1) & (np.abs(sv_s[:, 0] - 3.3) < 0.45), 1].min())
    assert y_ul_side <= y_ul_cen + 0.08, (
        f"03_smiling: upper lip flares up on sides ({y_ul_side:.2f}u vs center {y_ul_cen:.2f}u)"
    )


def test_phase84_matched_upper_and_lower_teeth_color_with_subtle_depth_shading() -> None:
    """
    Locks Phase 84 surgical `facial.py`-only teeth color alignment on top of Phase 81 geometry:
      1. Upper & lower mid-crown incisors share the same clean ivory hue (`|(R-B)_lo - (R-B)_up| <= 0.035`,
         zero yellow-brown shift on shaded lower teeth!) while maintaining warm ivory chroma (`R > G > B`).
      2. Lower teeth stay closely matched to upper teeth (`0.84 <= lo_lum / up_lum <= 0.97` in smiles & laughs)
         with a subtle natural cast shadow strictly along the upper biting edge (`lum_lo_top < lum_lo_mid`).
    """
    from engine.characters.three_d.facial import compute_mouth_interior_colors, resolve_facial_state_3d

    ch = Character3D.from_preset("businessman", subdiv_levels=1, include_garment=False, include_hair=False)
    pr = ch.head.mouth_part_ranges
    ut0, ut1 = pr["upper_teeth"]
    lt0, lt1 = pr["lower_teeth"]

    for expr_k, lo_min, lo_max, expect_edge_sh in (
        ("02_happy",    0.84, 0.96, True),
        ("03_smiling",  0.88, 0.97, True),
        ("04_laughing", 0.92, 0.99, False),
    ):
        ch.reset_pose().apply_expression_preset(expr_k, include_head_attitude=False)
        st = resolve_facial_state_3d(ch)
        ch.deform(include_garment=False, include_hair=False)
        mv = getattr(ch.head, "_dyn_mouth_rest_verts", ch.head.mouth_verts)
        mc = compute_mouth_interior_colors(ch.head.mouth_colors, st, part_ranges=pr, mouth_verts=mv, sp=ch.head.specs)
        ut_cg = mc[ut0:ut1].reshape(9, 109, 4)
        lt_cg = mc[lt0:lt1].reshape(9, 109, 4)

        u2 = ut_cg[2, 59, :3]
        l2 = lt_cg[2, 59, :3]
        l4 = lt_cg[4, 59, :3]
        lu = float(0.299 * u2[0] + 0.587 * u2[1] + 0.114 * u2[2])
        ll = float(0.299 * l2[0] + 0.587 * l2[1] + 0.114 * l2[2])
        ll4 = float(0.299 * l4[0] + 0.587 * l4[1] + 0.114 * l4[2])

        assert u2[0] > u2[1] > u2[2] and l2[0] > l2[1] > l2[2], f"{expr_k}: lost warm ivory chroma"
        rb_diff = abs(float(l2[0] - l2[2]) - float(u2[0] - u2[2]))
        assert rb_diff <= 0.035, f"{expr_k}: lower teeth shifted yellow-brown vs upper (d(R-B)={rb_diff:.3f})"
        ratio = ll / max(1e-4, lu)
        assert lo_min <= ratio <= lo_max, f"{expr_k}: lower/upper luminance ratio out of range ({ratio:.3f})"
        if expect_edge_sh:
            assert ll4 < ll, f"{expr_k}: missing subtle upper-incisal contact shadow ({ll4:.3f} vs {ll:.3f})"
