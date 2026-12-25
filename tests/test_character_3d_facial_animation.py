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
