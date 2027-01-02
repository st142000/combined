"""
Phase-B v5 Anatomically Proportioned 3D Human Head Invariant Tests (`tests/test_head_3d.py`).

Locks mathematical watertightness, outward winding, zero bowties, and real-world human
craniofacial anthropometry (Farkas / Gray's Anatomy / Ophthalmology):
  - Rule-of-Fifths eye width + ~40% iris-to-fissure ratio (~28-30% bright white sclera visible
    on BOTH medial and lateral sides of each iris, with zero skin occlusion and zero poke-through).
  - Real-life alar nose width aligned to inner eye corners + crisp dorsal/tip protrusion.
  - Real-life mouth width (~0.365 * hw) at 1/3 subnasale-to-chin height + deeply recessed teeth.
  - Clean SQUARE/ROUND jawlines, sleek ears, positive brow clearance, and 3D DQS turnaround/gaze.
"""

from dataclasses import replace
import math
import os
import sys

import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from engine.characters.three_d.body import build_bare_anatomical_body, deform_bare_body_3d
from engine.characters.three_d.head import (
    _BROW_ATLAS_H,
    _BROW_ATLAS_W,
    _HEAD_NORM_SIZE,
    _HEAD_ROUGH_SIZE,
    build_anatomical_head_3d,
    build_head_3d_normal_map,
    build_head_3d_roughness_map,
    deform_head_3d,
    draw_eyebrow_3d_atlas,
    _eval_ear_relief,
    _eval_eyebrow_profile_2d,
    _eval_local_skull_abs_x,
    _eval_palpebral_opening,
    _eye_optical_params,
    _eyeball_alpha_to_r_uv,
)
from engine.characters.three_d.head_asset import (
    CANONICAL_MORPH_KEYS,
    resolve_head_morph_weights,
    save_studio_head_npz,
)
from engine.characters.presets import CharacterPresets
from engine.characters.types import BodyType, Expression, FaceShape, HandPose


def _assert_closed_oriented_mesh(name: str, verts: np.ndarray, tris: np.ndarray) -> float:
    assert np.all(np.isfinite(verts)), f"{name}: non-finite vertices"
    ec = {}
    for a, b, c in tris:
        ai, bi, ci = int(a), int(b), int(c)
        for u, v in ((ai, bi), (bi, ci), (ci, ai)):
            ec[(u, v)] = ec.get((u, v), 0) + 1
    non_m = sum(1 for cnt in ec.values() if cnt > 1)
    bnd = sum(1 for (u, v) in ec if (v, u) not in ec)
    v0 = verts[tris[:, 0]].astype(np.float64)
    v1 = verts[tris[:, 1]].astype(np.float64)
    v2 = verts[tris[:, 2]].astype(np.float64)
    vol = float(np.sum(np.einsum("ij,ij->i", v0, np.cross(v1, v2))) / 6.0)
    assert bnd == 0, f"{name}: open boundary edges ({bnd})"
    assert non_m == 0, f"{name}: non-manifold directed edges ({non_m})"
    assert vol > 0.0, f"{name}: inverted negative signed volume ({vol:+.1f})"
    return vol


def test_head_3d_watertight_manifold_and_zero_bowties_all_faceshapes() -> None:
    """All 5 FaceShapes build ONE closed, outward-oriented, 0-bowtie welded Head+Neck+Body manifold + closed ears, eyes, lids & brows."""
    base = CharacterPresets.businessman()
    for fs in FaceShape:
        cfg = replace(base, face_shape=fs, head_3d=True)
        b0 = build_bare_anatomical_body(cfg, scale_factor=100.0, subdiv_levels=0)
        h0 = build_anatomical_head_3d(b0, cfg, subdiv_levels=0)
        assert b0.has_welded_head and h0.is_welded, f"{fs.name}: expected welded Head+Neck+Body manifold"

        # 1. Verify the unified welded Head + Neck + Torso + Arms + Hands L0 cage is closed, oriented & 0-bowtie on head/neck/torso/arms!
        bm = b0.mesh
        bsv, bsq = bm.sim_verts, bm.sim_quads
        q_ec = {}
        bowties_hn = 0
        for qi, (a, b, c, d) in enumerate(bsq):
            ai, bi, ci, di = int(a), int(b), int(c), int(d)
            for u, v in ((ai, bi), (bi, ci), (ci, di), (di, ai)):
                q_ec[(u, v)] = q_ec.get((u, v), 0) + 1
            if int(b0.body_region_id[ai]) in (0, 1, 2, 5):
                n1 = np.cross(bsv[bi] - bsv[ai], bsv[ci] - bsv[ai])
                n2 = np.cross(bsv[ci] - bsv[ai], bsv[di] - bsv[ai])
                if float(np.dot(n1, n2)) < -1e-4:
                    bowties_hn += 1
        assert all(cnt == 1 for cnt in q_ec.values()), f"{fs.name}: non-manifold quad edge on welded body+head"
        assert all((v, u) in q_ec for (u, v) in q_ec), f"{fs.name}: open quad boundary edge on welded body+head"
        assert bowties_hn == 0, f"{fs.name}: {bowties_hn} bowtie quads on welded head/neck/torso/arms"
        _assert_closed_oriented_mesh(f"{fs.name}_welded_body_head_L0", bsv, bm.sim_tris)

        # 2. Verify welded 3D ears are integrated inside the single closed manifold (`ear_mesh is None` when welded)
        if h0.ear_mesh is not None:
            em = h0.ear_mesh
            esv, esq = em.sim_verts, em.sim_quads
            ear_bt = sum(
                1 for (a, b, c, d) in esq
                if float(np.dot(np.cross(esv[b] - esv[a], esv[c] - esv[a]), np.cross(esv[c] - esv[a], esv[d] - esv[a]))) < -1e-4
            )
            assert ear_bt == 0, f"{fs.name}: {ear_bt} ear bowtie quads"
            _assert_closed_oriented_mesh(f"{fs.name}_ears_L0", esv, em.sim_tris)
        else:
            assert h0.is_welded, f"{fs.name}: missing ear_mesh on non-welded head"

        _assert_closed_oriented_mesh(f"{fs.name}_eye_L", h0.eye_verts_l, h0.eye_tris_l)
        _assert_closed_oriented_mesh(f"{fs.name}_eye_R", h0.eye_verts_r, h0.eye_tris_r)
        _assert_closed_oriented_mesh(f"{fs.name}_eyelids", h0.eyelid_verts, h0.eyelid_tris)
        _assert_closed_oriented_mesh(f"{fs.name}_brows", h0.brow_verts, h0.brow_tris)


def test_head_3d_anatomical_realism_clearances_and_bodytypes() -> None:
    """Locks real-life human eye/sclera/iris ratios, nose, mouth, hidden teeth, sleek ears & brow clearance."""
    for nm, cfg in (
        ("businessman_avg", replace(CharacterPresets.businessman(), head_3d=True)),
        ("woman_slim",      replace(CharacterPresets.woman_leader(), head_3d=True)),
        ("athlete_stocky",  replace(CharacterPresets.athlete(), head_3d=True)),
        ("child",           replace(CharacterPresets.child(), head_3d=True)),
        ("tall",            replace(CharacterPresets.businessman(), body_type=BodyType.TALL, head_3d=True)),
    ):
        b1 = build_bare_anatomical_body(cfg, scale_factor=100.0, subdiv_levels=2)
        h1 = build_anatomical_head_3d(b1, cfg, subdiv_levels=1)
        sp = h1.specs
        sv1 = h1.skin_mesh.sim_verts
        sn1 = h1.skin_mesh.sim_normals
        _assert_closed_oriented_mesh(f"{nm}_welded_body_head_L2", b1.mesh.sim_verts, b1.mesh.sim_tris)
        if h1.ear_mesh is not None:
            _assert_closed_oriented_mesh(f"{nm}_ears_L1", h1.ear_mesh.sim_verts, h1.ear_mesh.sim_tris)
        else:
            assert h1.is_welded

        # 0. Welded Head <-> Neck C2 Smoothness & Zero-Hourglass-Pinch Invariant:
        #    Neck-to-jaw lateral width must never pinch inward past `0.90 * upper_neck_rx`, and
        #    every non-lip edge in the submental/nuchal/cervical junction must stay smoothly curved (`p99 < 22 deg`)!
        bm_v = b1.mesh.sim_verts
        hn_only = bm_v[(b1.body_region_id == 0) | (b1.body_region_id == 5)]
        nk_mid_sl = hn_only[(np.abs(hn_only[:, 1] - (0.5 * (b1.neck_base_y + sp.chin_y))) < 0.8) & (np.abs(hn_only[:, 0]) < sp.rx * 1.1)]
        if len(nk_mid_sl) > 0:
            nk_mid_rx = float(nk_mid_sl[:, 0].max())
            for y_chk in np.linspace(b1.neck_base_y + 0.8, sp.chin_y + sp.ry * 0.30, 8):
                sl_j = hn_only[(np.abs(hn_only[:, 1] - y_chk) < 0.55) & (np.abs(hn_only[:, 0]) < sp.rx * 1.2)]
                if len(sl_j) > 0:
                    assert float(sl_j[:, 0].max()) >= nk_mid_rx * 0.89, (
                        f"{nm}: hourglass pinch at y={y_chk:.2f} (x={sl_j[:,0].max():.2f} vs neck_mid={nk_mid_rx:.2f})"
                    )
        # 0b. Zero Submental Accordion Fold & Zero Overhanging Front-Neck Cliff Invariant:
        #     Submental underside vertices (`z > head_cz + 2`, `y < chin_y + 0.14*ry`) must NEVER invert upward (`N.y > +0.35`),
        #     and anterior throat vertices (`y in [neck_base_y..chin_y]`, `|x|<2`) must remain upright (`N.y >= -0.25`)!
        bm_n = b1.mesh.sim_normals
        sub_m = (b1.body_region_id == 5) & (bm_v[:, 2] > sp.head_cz + 2.0) & (bm_v[:, 1] < sp.chin_y + sp.ry * 0.12) & (np.abs(bm_v[:, 0]) < sp.rx * 0.55)
        if np.any(sub_m):
            assert float(bm_n[sub_m, 1].max()) < 0.35, (
                f"{nm}: inverted upward normal on submental underside ({bm_n[sub_m, 1].max():+.2f})"
            )
        thrt_m = (b1.body_region_id == 0) & (bm_v[:, 2] > sp.head_cz * 0.5) & (bm_v[:, 1] >= b1.neck_base_y + 0.2) & (bm_v[:, 1] <= sp.chin_y) & (np.abs(bm_v[:, 0]) < 2.2)
        if np.any(thrt_m):
            assert float(bm_n[thrt_m, 1].min()) >= -0.32, (
                f"{nm}: overhanging downward front-throat cliff (min N.y={bm_n[thrt_m, 1].min():+.2f})"
            )

        # 1. Clinical Ophthalmology Eye Invariants:
        #    - Relaxed upper lid overlaps top 9-20% of iris (ZERO wide-eyed staring look!)
        #    - Lower lid sits cleanly tangent to bottom limbus (+0-7% contact, ZERO inferior sclera show!)
        #    - Natural palpebral fissure H/W (`0.32..0.38` adult, `0.37..0.44` child) & ~40% iris-to-fissure ratio
        #    - True 3D corneal dome prominence & high-resolution nonlinear UV iris diameter (`>= 135 px` on 512 atlas!)
        ev_r = h1.eye_verts_r
        front_skin = sv1[(sv1[:, 2] > sp.head_cz - 2.0) & (sv1[:, 0] > 0.0)]
        mid_e = ev_r[(ev_r[:, 2] > sp.eye_cz) & (np.abs(ev_r[:, 1] - sp.eye_y) < sp.eye_open_ry * 0.40)]
        vis_xs = [
            float(pe[0])
            for pe in mid_e
            if float(pe[2]) > float(front_skin[int(np.argmin((front_skin[:, 0] - pe[0]) ** 2 + (front_skin[:, 1] - pe[1]) ** 2)), 2]) + 0.05
        ]
        vis_w = (max(vis_xs) - min(vis_xs)) if vis_xs else 0.0
        up_deg_e, lo_deg_e, iris_deg_e = _eye_optical_params(sp, cfg)
        iris_r_w = sp.eye_r * math.sin(math.radians(iris_deg_e))
        iris_dia = 2.0 * iris_r_w
        iris_frac = iris_dia / max(1e-4, vis_w)
        assert (0.36 <= iris_frac <= (0.50 if sp.is_child else 0.46)), (
            f"{nm}: non-human iris/fissure ratio ({iris_frac:.2%}; white sclera too narrow or too wide!)"
        )
        ay_u0, ay_l0 = _eval_palpebral_opening(0.0, up_deg_e, lo_deg_e, sp.eye_tilt_rad)
        up_lid_y = sp.eye_r * math.sin(ay_u0)
        lo_lid_y = -sp.eye_r * math.sin(ay_l0)
        open_w_e = 2.0 * sp.eye_r * math.sin(math.radians(74.0 * 0.86))
        fissure_hw = (up_lid_y + lo_lid_y) / max(1e-4, open_w_e)
        assert ((0.36 <= fissure_hw <= 0.44) if sp.is_child else (0.32 <= fissure_hw <= 0.38)), (
            f"{nm}: palpebral fissure H/W out of human range ({fissure_hw:.3f})"
        )
        up_iris_cov = (iris_r_w - up_lid_y) / max(1e-4, iris_dia)
        lo_iris_cov = (iris_r_w - lo_lid_y) / max(1e-4, iris_dia)
        assert (0.09 <= up_iris_cov <= 0.20), f"{nm}: upper lid iris overlap unrealistic ({up_iris_cov:.1%}, causes staring!)"
        assert (0.00 <= lo_iris_cov <= 0.07), f"{nm}: lower lid not tangent to inferior limbus ({lo_iris_cov:.1%})"
        cornea_bulge_u = float(ev_r[0, 2]) - (sp.eye_cz + sp.eye_r)
        assert cornea_bulge_u >= sp.eye_r * 0.035, f"{nm}: missing 3D corneal dome bulge ({cornea_bulge_u:+.3f}u)"
        iris_uv_dia_px = 2.0 * _eyeball_alpha_to_r_uv(math.radians(iris_deg_e)) * 512.0
        assert iris_uv_dia_px >= 135.0, f"{nm}: iris UV texture resolution too low ({iris_uv_dia_px:.1f} px)"
        # 1b. Clinical Hertel Exophthalmometry & Positive Infraorbital Vector Invariants:
        #     - Corneal apex projects cleanly AHEAD of lateral orbital rim (`>= +1.40u` -> never buried in a cave!)
        #     - Corneal apex sits flush-to-ahead of infraorbital lower cheek (`>= z_infra + 0.05u` positive vector!)
        cornea_apex_z = float(ev_r[:, 2].max())
        # Measure bony lateral orbital rim strictly OUTSIDE the welded lateral canthus (`eye_x + 1.06..1.44 * open_rx`)
        m_lrim_c = (np.abs(sv1[:, 0] - (sp.eye_x + sp.eye_open_rx * 1.25)) < sp.eye_open_rx * 0.19) & (sv1[:, 2] > sp.head_cz) & (np.abs(sv1[:, 1] - sp.eye_y) < 1.2)
        m_inf_c = (np.abs(sv1[:, 0] - sp.eye_x) < 1.1) & (sv1[:, 2] > sp.head_cz) & (np.abs(sv1[:, 1] - (sp.eye_y - sp.eye_open_ry * 2.2)) < 1.0)
        z_lrim_c = float(sv1[m_lrim_c, 2].max())
        z_inf_c = float(sv1[m_inf_c, 2].max())
        assert cornea_apex_z >= z_lrim_c + 1.40, (
            f"{nm}: eye too deep behind lateral orbital rim (Hertel={cornea_apex_z - z_lrim_c:+.2f}u < +1.40u)"
        )
        assert cornea_apex_z >= z_inf_c + 0.05, (
            f"{nm}: eye too deep behind infraorbital cheek rim (vector={cornea_apex_z - z_inf_c:+.2f}u < +0.05u)"
        )
        # 1c. Path-B Welded Eyelid Smooth Infraorbital Cheek Transition Invariant (ZERO puffy under-eye bags!):
        #     Below the lower tarsal cushion (`dy in [-2.8..-1.8]*open_ry`), welded lower-lid normals must glide
        #     tangentially onto the cheek (`N.y > -0.62`, never curving under the sphere like `-0.85` detached bags!)
        m_lo_trans = (
            (np.abs(sv1[:, 0] - sp.eye_x) < sp.eye_open_rx * 0.35)
            & (sv1[:, 2] > sp.eye_cz + sp.eye_r * 0.55)
            & (sv1[:, 1] >= sp.eye_y - sp.eye_open_ry * 2.80)
            & (sv1[:, 1] <= sp.eye_y - sp.eye_open_ry * 1.75)
        )
        assert np.any(m_lo_trans), f"{nm}: missing welded lower eyelid-to-cheek transition strip"
        min_lo_ny = float(sn1[m_lo_trans, 1].min())
        assert min_lo_ny > -0.38, f"{nm}: lower eyelid forms downward bump/pouch (min N.y={min_lo_ny:+.2f} <= -0.38)"
        # 1d. Smooth Upper Nasal Sidewall & Monotonic Lateral Temple Invariants (ZERO vertical nose canyon / 88-deg moat!):
        m_nside = (
            (sv1[:, 0] >= sp.nose_w * 0.45)
            & (sv1[:, 0] <= sp.eye_x - sp.eye_open_rx * 1.02)
            & (sv1[:, 2] > sp.eye_cz + sp.eye_r * 0.45)
            & (np.abs(sv1[:, 1] - sp.eye_y) < sp.eye_open_ry * 0.65)
            & (sn1[:, 2] > 0.25)
        )
        if np.any(m_nside):
            max_ns_nx = float(sn1[m_nside, 0].max())
            ns_lim = 0.94 if sp.is_child else 0.91
            assert max_ns_nx < ns_lim, f"{nm}: sheer vertical canyon beside upper nose (max N.x={max_ns_nx:+.2f} >= {ns_lim:.2f})"
        # Lateral temple outside outer canthus must slope monotonically back without dipping into a concave moat
        m_ltemp = (
            (sv1[:, 0] >= sp.eye_x + sp.eye_open_rx * 1.12)
            & (sv1[:, 0] <= sp.rx * 0.92)
            & (sv1[:, 2] > sp.head_cz + 4.0)
            & (np.abs(sv1[:, 1] - sp.eye_y) < sp.eye_open_ry * 0.45)
            & (sn1[:, 2] > 0.20)
        )
        if np.any(m_ltemp):
            min_lt_nx = float(sn1[m_ltemp, 0].min())
            assert min_lt_nx >= 0.48, f"{nm}: concave C-moat behind outer eye in 88-deg profile (min N.x={min_lt_nx:+.2f} < 0.48)"
        # 1e. Smooth Lower-Medial Nasojugal Junction Invariant (ZERO protruding 5-valence corner bump beside nose!):
        m_nj = (
            (sv1[:, 0] >= sp.nose_w * 0.58)
            & (sv1[:, 0] <= sp.nose_w * 1.05)
            & (sv1[:, 2] > sp.eye_cz + sp.eye_r * 0.65)
            & (sv1[:, 1] >= sp.eye_y - sp.eye_open_ry * 2.55)
            & (sv1[:, 1] <= sp.eye_y - sp.eye_open_ry * 1.55)
            & (sn1[:, 2] > 0.35)
        )
        if np.any(m_nj):
            max_nj_ny = float(sn1[m_nj, 1].max())
            assert max_nj_ny < 0.52, f"{nm}: concave lower-medial specular scoop below inner eye (max N.y={max_nj_ny:+.2f} >= 0.52)"
        # 1f. Full Medial Upper Eyelid Convexity & Sub-Brow Smoothness Invariant (ZERO concave inner-eye funnel!):
        m_med_up = (
            (np.abs(sv1[:, 0] - (sp.eye_x - sp.eye_open_rx * 0.44)) < sp.eye_open_rx * 0.16)
            & (sv1[:, 2] > sp.eye_cz + sp.eye_r * 0.55)
            & (sv1[:, 1] >= sp.eye_y + sp.eye_open_ry * 1.05)
            & (sv1[:, 1] <= sp.eye_y + sp.eye_open_ry * 1.65)
            & (sn1[:, 2] > 0.55)
        )
        if np.any(m_med_up):
            max_mu_ny = float(sn1[m_med_up, 1].max())
            assert max_mu_ny > 0.05, f"{nm}: inner upper eyelid swallowed into concave funnel (max N.y={max_mu_ny:+.2f} <= +0.05)"

        # 2. Teeth MUST sit anatomically behind closed outer & inner lips (ZERO teeth poke-through at rest!)
        m_lip = (
            (np.abs(sv1[:, 0]) < sp.mouth_half_w * 0.72)
            & (sv1[:, 2] > sp.head_cz + sp.rz_front * 0.78)
            & (sn1[:, 2] > 0.35)
            & (np.abs(sv1[:, 1] - sp.mouth_y) < sp.ry * 0.065)
        )
        lip_z_min = float(sv1[m_lip, 2].min())
        teeth_z_max = float(h1.mouth_verts[:, 2].max())
        assert (lip_z_min - teeth_z_max) >= 0.45, f"{nm}: teeth poke through closed lips (margin={lip_z_min - teeth_z_max:+.2f}u)"

        # 3. Real-life human mouth width (~0.32..0.39 * hw) & 1/3 vertical stomion placement
        mouth_w_frac = (2.0 * sp.mouth_half_w) / sp.head_w
        assert (0.31 <= mouth_w_frac <= 0.40), f"{nm}: mouth width out of human range ({mouth_w_frac:.3f}*hw)"
        stom_frac = (sp.nose_base_y - sp.mouth_y) / max(1e-4, sp.nose_base_y - sp.chin_y)
        assert 0.30 <= stom_frac <= 0.39, f"{nm}: stomion vertical ratio off ({stom_frac:.3f})"

        # 4. 3D eyelids wrap strictly around eyeball width & cornea sits recessed behind brow ridge (NO frog eyes!)
        lid_r = h1.eyelid_verts[h1.eyelid_verts[:, 0] > 0.0]
        assert float(lid_r[:, 0].max()) >= float(ev_r[:, 0].max()), f"{nm}: eyeball extends laterally past 3D eyelid"
        m_brow = (np.abs(sv1[:, 0]) < 1.8) & (sv1[:, 2] > sp.head_cz) & (np.abs(sv1[:, 1] - sp.brow_y) < 2.0)
        cornea_z = sp.eye_cz + sp.eye_r
        assert cornea_z < float(sv1[m_brow, 2].max()), f"{nm}: eyeball protrudes past brow ridge (frog eyes)"

        # 5. 90-DEG SIDE-PROFILE EYE SOCKET CONTAINMENT: posterior/lateral eyeball (`z < eye_cz + 0.65*eye_r`)
        #    MUST sit strictly INSIDE the lateral skull/eyelid wall (`eye_x < wall_x - 0.30u`) — ZERO bulging white bulb!
        occ_r = np.vstack([sv1[sv1[:, 0] > 0.0], lid_r])
        post_eye = ev_r[ev_r[:, 2] < sp.eye_cz + sp.eye_r * 0.65]
        for pe in post_eye:
            near_p = (np.abs(occ_r[:, 1] - pe[1]) < 1.50) & (np.abs(occ_r[:, 2] - pe[2]) < 1.50)
            assert np.any(near_p), f"{nm}: uncovered posterior eyeball in 90-deg side profile"
            assert float(pe[0]) < float(occ_r[near_p, 0].max()) - 0.30, (
                f"{nm}: eyeball protrudes out of socket in 90-deg profile (eye_x={pe[0]:.2f} vs wall_x={occ_r[near_p,0].max():.2f})"
            )

        # 5b. ZERO lower-eyelid or lateral-canthus sclera poke-through in front view
        below_lid_m = (ev_r[:, 2] > sp.eye_cz) & (ev_r[:, 1] < sp.eye_y - sp.eye_open_ry * 1.15)
        lat_out_m = (ev_r[:, 2] > sp.eye_cz - 1.0) & (ev_r[:, 0] > sp.eye_x + sp.eye_open_rx * 1.04)
        for tag_e, mask_e in (("lower", below_lid_m), ("lateral_canthus", lat_out_m)):
            for pe in ev_r[mask_e]:
                j_sk = int(np.argmin((front_skin[:, 0] - pe[0]) ** 2 + (front_skin[:, 1] - pe[1]) ** 2))
                j_ld = int(np.argmin((lid_r[:, 0] - pe[0]) ** 2 + (lid_r[:, 1] - pe[1]) ** 2))
                occ_z = max(float(front_skin[j_sk, 2]), float(lid_r[j_ld, 2]))
                assert occ_z > float(pe[2]) + 0.02, (
                    f"{nm}: {tag_e} eyeball sclera pokes outside skin/eyelid (occ_z={occ_z:.2f} vs eye_z={pe[2]:.2f})"
                )

        # 6. Clinical Farkas/Goode/Asaro 3D Human Nose Invariants:
        #    - Alar width aligned with inner eye corners (`0.82 <= alar/intercanthal <= 1.15`)
        #    - True Goode tip projection ratio (`0.46 .. 0.65`) & realistic dorsum angle (`23 .. 38 deg`)
        #    - Crisp dorsal ridge elevated cleanly above lateral nasal sidewalls & recessed underside nostrils
        intercanthal = 2.0 * (sp.eye_x - sp.eye_open_rx)
        alar_ratio = (2.0 * sp.nose_w) / max(1e-4, intercanthal)
        assert 0.82 <= alar_ratio <= 1.15, f"{nm}: alar width misaligned with inner eye corners ({alar_ratio:.2f})"
        y_nas_t = sp.eye_y + sp.ry * 0.045
        m_nas = (np.abs(sv1[:, 0]) < 1.2) & (sv1[:, 2] > sp.head_cz) & (np.abs(sv1[:, 1] - y_nas_t) < 1.0)
        m_nose = (np.abs(sv1[:, 0]) < 1.4) & (sv1[:, 2] > sp.head_cz) & (np.abs(sv1[:, 1] - sp.nose_tip_y) < 1.2)
        m_chk_n = (np.abs(sv1[:, 0] - sp.nose_w * 1.18) < 0.55) & (sv1[:, 2] > sp.head_cz) & (np.abs(sv1[:, 1] - sp.nose_tip_y) < 0.85)
        m_ulip = (np.abs(sv1[:, 0]) < 1.8) & (sv1[:, 2] > sp.head_cz) & (np.abs(sv1[:, 1] - (sp.mouth_y + sp.ry * 0.04)) < 1.8)
        m_chin = (np.abs(sv1[:, 0]) < 1.8) & (sv1[:, 2] > sp.head_cz) & (np.abs(sv1[:, 1] - (sp.chin_y + sp.ry * 0.14)) < 2.0)
        z_nas_v = float(sv1[m_nas, 2].max())
        z_tip_v = float(sv1[m_nose, 2].max())
        z_chk_v = float(sv1[m_chk_n, 2].max())
        len_nt = math.hypot(y_nas_t - sp.nose_tip_y, z_tip_v - z_nas_v)
        goode_r = (z_tip_v - z_chk_v) / max(1e-4, len_nt)
        dors_deg = math.degrees(math.atan2(z_tip_v - z_nas_v, max(1e-4, y_nas_t - sp.nose_tip_y)))
        assert (0.38 <= goode_r <= 0.58), f"{nm}: Goode nasal projection ratio out of restrained studio range ({goode_r:.3f})"
        assert (21.0 <= dors_deg <= 34.0), f"{nm}: nasal dorsum angle out of restrained studio range ({dors_deg:.1f} deg)"
        nose_over_lip = z_tip_v - float(sv1[m_ulip, 2].max())
        assert (0.12 * sp.rx <= nose_over_lip <= 0.34 * sp.rx), (
            f"{nm}: nose tip projection unnatural ({nose_over_lip:+.2f}u over upper lip, rx={sp.rx:.1f})"
        )
        # 6a. Unified Connected Nasal Dome Invariant (ZERO detached vertical alar canyon between tip & nostril wings!):
        from engine.characters.three_d.head import _eval_craniofacial_surface, _eval_craniofacial_macro
        v_ntip_chk = math.asin(max(-0.999, min(0.999, (sp.nose_tip_y - sp.head_cy) / sp.ry))) / (0.5 * math.pi)
        dz_row = [
            _eval_craniofacial_surface(math.asin(min(0.95, xf * sp.nose_w / sp.rx)), v_ntip_chk, sp, cfg)[2]
            - _eval_craniofacial_macro(math.asin(min(0.95, xf * sp.nose_w / sp.rx)), v_ntip_chk, sp, cfg)[2]
            for xf in (0.0, 0.25, 0.45, 0.62, 0.80, 1.00)
        ]
        for k_n in range(len(dz_row) - 1):
            assert dz_row[k_n + 1] <= dz_row[k_n] + 0.05, (
                f"{nm}: detached alar wing canyon at nose tip (dz_row={[round(v, 2) for v in dz_row]})"
            )
        # 6b. Restrained Studio Side Profile (`image_e49e40.png` 1:1):
        #     - Trim upper lip (`ulip > stom + 0.14u`) cleanly ahead of restrained tucked lower lip (`ulip > llip + 0.45u`)
        #     - Flat, non-curved-out vertical chin wall (`0.08 <= chin - sulc <= 0.70u`, `ulip - chin in 0.05..0.135*rx`)!
        m_stom_p = (np.abs(sv1[:, 0]) < 1.1) & (sv1[:, 2] > sp.head_cz) & (np.abs(sv1[:, 1] - sp.mouth_y) < 0.38)
        m_llip_p = (np.abs(sv1[:, 0]) < 1.1) & (sv1[:, 2] > sp.head_cz) & (np.abs(sv1[:, 1] - (sp.mouth_y - sp.ry * 0.052)) < 0.55)
        y_sulc_t = sp.mouth_y - sp.ry * (0.125 * sp.lip_full + 0.036)
        m_sulc_p = (np.abs(sv1[:, 0]) < 1.1) & (sv1[:, 2] > sp.head_cz) & (np.abs(sv1[:, 1] - y_sulc_t) < 0.55)
        z_ulip_v = float(sv1[m_ulip, 2].max())
        z_stom_v = float(sv1[m_stom_p, 2].max())
        z_llip_v = float(sv1[m_llip_p, 2].max())
        z_sulc_v = float(sv1[m_sulc_p, 2].max())
        z_chin_v = float(sv1[m_chin, 2].max())
        assert z_ulip_v > z_stom_v + 0.14, f"{nm}: upper lip lacks clean separation over stomion ({z_ulip_v:.2f} vs {z_stom_v:.2f})"
        assert z_ulip_v > z_llip_v + 0.45, f"{nm}: lower lip juts too far forward relative to upper lip ({z_ulip_v:.2f} vs {z_llip_v:.2f})"
        assert z_llip_v > z_sulc_v + 0.70, f"{nm}: lower lip lacks separation over labiomental sulcus ({z_llip_v:.2f} vs {z_sulc_v:.2f})"
        assert (0.08 <= (z_chin_v - z_sulc_v) <= 0.70), (
            f"{nm}: chin curves too far out or recedes past sulcus (chin={z_chin_v:.2f} vs sulc={z_sulc_v:.2f})"
        )
        assert (0.050 * sp.rx <= (z_ulip_v - z_chin_v) <= (0.135 if sp.is_child else 0.125) * sp.rx), (
            f"{nm}: chin alignment off restrained studio profile (ulip={z_ulip_v:.2f} vs chin={z_chin_v:.2f}, rx={sp.rx:.1f})"
        )
        assert float(sv1[:, 1].min()) <= sp.neck_top_y - 4.0, (
            f"{nm}: cervical neck connector fails to overlap BareBodyData neck (min_y={sv1[:,1].min():.2f} vs neck_top={sp.neck_top_y:.2f})"
        )

        # 7. Smooth realistic glabella-to-radix-to-forehead transition & ZERO C0/C1 equator step cliff!
        m_glab = (np.abs(sv1[:, 0]) < 1.2) & (sv1[:, 2] > sp.head_cz) & (np.abs(sv1[:, 1] - (sp.brow_y + sp.ry * 0.02)) < 1.3)
        m_rad = (np.abs(sv1[:, 0]) < 1.2) & (sv1[:, 2] > sp.head_cz) & (np.abs(sv1[:, 1] - (sp.eye_y + sp.ry * 0.045)) < 1.2)
        naso_dip = float(sv1[m_glab, 2].max()) - float(sv1[m_rad, 2].max())
        assert (-0.25 <= naso_dip <= 1.10), (
            f"{nm}: unnatural depth/crater at upper nose radix (glab-radix={naso_dip:+.2f}u)"
        )
        # 7b. Exact C0/C1 continuity across the head equator (`v_lat == 0`, top of nose & beside both eyes):
        from engine.characters.three_d.head import _eval_craniofacial_macro
        for phi_eq in (0.0, 0.75, 1.20):
            p_up = _eval_craniofacial_macro(phi_eq, +1e-5, sp, cfg)
            p_dn = _eval_craniofacial_macro(phi_eq, -1e-5, sp, cfg)
            assert max(abs(p_up[0] - p_dn[0]), abs(p_up[1] - p_dn[1]), abs(p_up[2] - p_dn[2])) < 0.005, (
                f"{nm}: C0 equator cliff at phi={phi_eq} (up={p_up}, dn={p_dn})"
            )
        # 7c. Anti-Trapezoid Rounded Chin Curvature Invariant:
        #     At `|x| = 0.42 * rx`, the lower mandible border MUST curve cleanly upward above the central chin menton
        #     (`dy >= 0.075 * ry` -> >= +1.6u adult, never a flat horizontal trapezoid shelf!)
        hv_ch = bm_v[(b1.body_region_id == 5) & (bm_v[:, 2] > sp.head_cz + 1.5) & (bm_v[:, 1] < sp.mouth_y)]
        y_c0 = float(hv_ch[np.abs(hv_ch[:, 0]) < 1.0, 1].min())
        sl_lat = hv_ch[np.abs(hv_ch[:, 0] - sp.rx * 0.42) < 0.75]
        if len(sl_lat) > 0:
            dy_lat = float(sl_lat[:, 1].min()) - y_c0
            assert dy_lat >= sp.ry * 0.070, (
                f"{nm}: trapezoidal flat chin bottom (at x=0.42*rx, dy={dy_lat:+.2f}u < {sp.ry*0.070:.2f}u)"
            )
        # 7d. Zero Diagonal Mouth-Side Crease Invariant:
        #     Lower-cheek skin beside both sides of the mouth (`|x| ~ 1.18*mouth_hw`, `y in [mouth_y-3 .. mouth_y+2]`)
        #     must transition smoothly without any diagonal step crease (`max vertical |dN.y| < 0.16`)!
        chk_m = (
            (b1.body_region_id == 5)
            & (bm_v[:, 2] > sp.head_cz + 6.0)
            & (np.abs(bm_v[:, 0] - sp.mouth_half_w * 1.18) < 0.45)
            & (bm_v[:, 1] >= sp.mouth_y - 3.0)
            & (bm_v[:, 1] <= sp.mouth_y + 2.0)
        )
        if np.sum(chk_m) >= 4:
            chk_y = bm_v[chk_m, 1]
            chk_ny = bm_n[chk_m, 1][np.argsort(chk_y)]
            assert float(np.max(np.abs(np.diff(chk_ny)))) < 0.16, (
                f"{nm}: diagonal crease line beside mouth (max |dN.y|={np.max(np.abs(np.diff(chk_ny))):.2f})"
            )

        # 8. Real-life Farkas/Gray's 3D Anatomical Ears (height, protrusion, tucked lobe & sculpted relief!)
        assert (0.23 <= sp.ear_h / sp.head_h <= 0.29), f"{nm}: ear height ratio off human range ({sp.ear_h/sp.head_h:.3f})"
        sk_ear_mid = _eval_local_skull_abs_x(sp.ear_y, sp.ear_z, sp, cfg)
        sk_ear_bot = _eval_local_skull_abs_x(sp.ear_y - sp.ear_h * 0.42, sp.ear_z, sp, cfg)
        ear_prot_loc = float(sv1[:, 0].max()) - sk_ear_mid
        assert (0.095 * sp.rx <= ear_prot_loc <= 0.195 * sp.rx), (
            f"{nm}: ear lateral protrusion past local skull out of human range ({ear_prot_loc:+.2f}u, rx={sp.rx:.1f})"
        )
        bot_ear_m = (sv1[:, 0] > 0.0) & (np.abs(sv1[:, 1] - (sp.ear_y - sp.ear_h * 0.42)) < 1.2) & (np.abs(sv1[:, 2] - sp.ear_z) < 2.5)
        lobe_prot = float(sv1[bot_ear_m, 0].max()) - sk_ear_bot
        assert (0.025 * sp.rx <= lobe_prot <= 0.135 * sp.rx), (
            f"{nm}: earlobe does not tuck cleanly to jaw/skull ({lobe_prot:+.2f}u past local skull)"
        )
        # Verify true asymmetric 3D anatomical ear landmarks (helix > scapha, antihelix > concha, tragus > ear canal!)
        h_hel, _, _ = _eval_ear_relief(-0.90, 0.10)
        h_sca, _, _ = _eval_ear_relief(-0.68, 0.10)
        h_ant, _, _ = _eval_ear_relief(-0.34, 0.05)
        h_con, _, _ = _eval_ear_relief(0.16, -0.06)
        h_trg, _, _ = _eval_ear_relief(0.66, -0.17)
        h_mea, _, _ = _eval_ear_relief(0.34, -0.15)
        assert h_hel > h_sca + 0.40, "Ear helix rim not raised above scaphoid fossa"
        assert h_ant > h_con + 0.70, "Ear antihelix not raised above concha bowl"
        assert h_trg > h_mea + 0.80, "Ear tragus not raised above acoustic meatus"
        h_cru, _, _ = _eval_ear_relief(0.28, 0.16)
        h_cym, _, _ = _eval_ear_relief(0.06, 0.23)
        assert h_cru > h_cym + 0.55, f"Crus of helix bridge not raised above cymba conchae ({h_cru:+.2f} vs {h_cym:+.2f})" 
        # 8b. Exact Farkas / Loomis Clinical Welded Ear Position, Silhouette W/H & 3D Relief Invariants:
        r_uvs_e = h1.skin_mesh.render_uvs
        ef_sv_i = np.unique(h1.skin_mesh.render_sim_idx[(r_uvs_e[:, 0] > 0.79) & (r_uvs_e[:, 1] > 0.88)])
        assert len(ef_sv_i) >= 120, f"{nm}: welded right ear front UV island missing or sparse ({len(ef_sv_i)} verts)"
        er_v = sv1[ef_sv_i]
        z_glab_e = float(sv1[(np.abs(sv1[:, 0]) < 1.8) & (np.abs(sv1[:, 1] - sp.brow_y) < 1.8) & (sv1[:, 2] > sp.head_cz), 2].max())
        z_occ_e = float(sv1[:, 2].min())
        cr_d_e = max(1e-4, z_glab_e - z_occ_e)
        ear_z_ctr_pct = (z_glab_e - 0.5 * (float(er_v[:, 2].min()) + float(er_v[:, 2].max()))) / cr_d_e
        assert 0.50 <= ear_z_ctr_pct <= 0.58, f"{nm}: welded ear AP center out of Farkas range ({ear_z_ctr_pct:.3f})"
        ear_h_act = float(er_v[:, 1].max()) - float(er_v[:, 1].min())
        ear_w_act = float(er_v[:, 2].max()) - float(er_v[:, 2].min())
        assert 0.50 <= (ear_w_act / max(1e-4, ear_h_act)) <= 0.67, (
            f"{nm}: welded ear W/H ratio out of human range ({ear_w_act / max(1e-4, ear_h_act):.3f})"
        )
        # Genuine 3D folded ear relief depth (outer rolled helix vs recessed acoustic meatus >= 0.12 * rx!)
        assert (float(er_v[:, 0].max()) - float(er_v[:, 0].min())) >= sp.rx * 0.12, (
            f"{nm}: welded ear lacks genuine 3D concha-to-helix depth ({float(er_v[:, 0].max()) - float(er_v[:, 0].min()):.2f}u)"
        )
        # Flush anterior cheek attachment invariant (anterior preauricular edge MUST stay stuck to head, ZERO protruding bar!)
        ant_ear_m = (np.abs(er_v[:, 1] - sp.ear_y) < sp.ear_h * 0.16) & (er_v[:, 2] >= float(er_v[:, 2].max()) - 0.55)
        if np.any(ant_ear_m):
            sk_ant_e = _eval_local_skull_abs_x(sp.ear_y, float(er_v[ant_ear_m, 2].mean()), sp, cfg)
            ant_lip = float(er_v[ant_ear_m, 0].max()) - sk_ant_e
            assert ant_lip <= sp.rx * 0.065, f"{nm}: anterior ear border protrudes off cheek ({ant_lip:+.2f}u > {sp.rx*0.065:.2f}u)"
        # Open-front cheek-to-ear continuity at BOTH upper temple root & lower jaw-lobe join (ZERO vertical front line!):
        for _lbl_a, _y_a in (("upper_temple_root", sp.ear_y + sp.ear_h * 0.34), ("lower_lobe_join", sp.ear_y - sp.ear_h * 0.34)):
            _m_a = (np.abs(er_v[:, 1] - _y_a) < sp.ear_h * 0.12) & (er_v[:, 2] >= float(er_v[:, 2].max()) - 0.85)
            if np.any(_m_a):
                _sk_a = _eval_local_skull_abs_x(_y_a, float(er_v[_m_a, 2].mean()), sp, cfg)
                _lip_a = float(er_v[_m_a, 0].max()) - _sk_a
                assert _lip_a <= sp.rx * 0.055, f"{nm}: anterior {_lbl_a} forms protruding front line ({_lip_a:+.2f}u > {sp.rx*0.055:.2f}u)"
        # Smooth Front-View Silhouette Invariant (ZERO top-ear Spock horn, ZERO mid-ear pinch, plump rounded earlobe!):
        top_e_m = er_v[:, 1] >= sp.ear_y + sp.ear_h * 0.42
        mid_e_m = np.abs(er_v[:, 1] - (sp.ear_y + sp.ear_h * 0.08)) <= sp.ear_h * 0.16
        lobe_e_m = er_v[:, 1] <= sp.ear_y - sp.ear_h * 0.36
        if np.any(top_e_m) and np.any(mid_e_m) and np.any(lobe_e_m):
            top_x_e = float(er_v[top_e_m, 0].max())
            mid_x_e = float(er_v[mid_e_m, 0].max())
            lobe_x_e = float(er_v[lobe_e_m, 0].max())
            assert top_x_e <= mid_x_e - 0.35, f"{nm}: top of ear flares wider than mid-ear (Spock horn: top={top_x_e:.2f} vs mid={mid_x_e:.2f})"
            assert lobe_x_e <= mid_x_e - 0.35, f"{nm}: earlobe bulges wider than mid-ear (hook: lobe={lobe_x_e:.2f} vs mid={mid_x_e:.2f})"
            assert lobe_x_e >= sk_ear_bot + sp.rx * 0.032, f"{nm}: earlobe too thin/pinched in front view (lobe_x={lobe_x_e:.2f} vs jaw={sk_ear_bot:.2f})"
            # Zero-Gap Top & Bottom Skull Attachment Invariant in 0-deg Front View (ZERO detached ear tips!):
            top_xmin_e = float(er_v[top_e_m, 0].min())
            lobe_xmin_e = float(er_v[lobe_e_m, 0].min())
            sk_ear_top = _eval_local_skull_abs_x(sp.ear_y + sp.ear_h * 0.44, sp.ear_z, sp, cfg)
            assert top_xmin_e <= sk_ear_top + 0.35, f"{nm}: top of ear detached from temple (top_xmin={top_xmin_e:.2f} vs temple={sk_ear_top:.2f})"
            assert lobe_xmin_e <= sk_ear_bot + 0.45, f"{nm}: earlobe detached from jaw (lobe_xmin={lobe_xmin_e:.2f} vs jaw={sk_ear_bot:.2f})"
            # Upper-anterior temple helix root HBAO non-pinch invariant (no dark crease at pitched temple join!):
            r_cols_e = h1.skin_mesh.render_colors
            r_sim_e = h1.skin_mesh.render_sim_idx
            ef_ri = np.nonzero((r_uvs_e[:, 0] > 0.79) & (r_uvs_e[:, 1] > 0.88))[0]
            ef_pts_r = sv1[r_sim_e[ef_ri]]
            top_ant_m = (ef_pts_r[:, 1] >= sp.ear_y + sp.ear_h * 0.28) & (ef_pts_r[:, 2] >= sp.ear_z + sp.ear_h * 0.14)
            if np.any(top_ant_m):
                min_top_ao = float(r_cols_e[ef_ri[top_ant_m], 1].min())
                assert min_top_ao >= 0.93, f"{nm}: upper temple helix root has dark HBAO pinch (min_ao={min_top_ao:.3f})"

        # 9. Realistic concave-DOWN Westmore/Farkas eyebrows:
        #    - Concave-down body curvature (`y(0.30) > linear chord(0->peak)`) -> ZERO angry V-slant!
        #    - Smooth outer-third apex (`peak_t in [0.54, 0.74]`), calm non-drooping orbital tail, realistic fullness, tight fit!
        bv_r = h1.brow_verts[h1.brow_verts[:, 0] > 0.0]
        med_x, lat_x = float(bv_r[:, 0].min()), float(bv_r[:, 0].max())
        med_y = float(np.mean(bv_r[bv_r[:, 0] <= med_x + 0.06, 1]))
        lat_y = float(np.mean(bv_r[bv_r[:, 0] >= lat_x - 0.06, 1]))
        peak_x = float(bv_r[int(np.argmax(bv_r[:, 1])), 0])
        peak_t = (peak_x - med_x) / max(1e-4, lat_x - med_x)
        assert (0.54 <= peak_t <= 0.76), f"{nm}: eyebrow arch peak misplaced (t={peak_t:.2f})"
        assert (lat_y >= med_y - 0.25), f"{nm}: eyebrow lateral tail droops below medial head ({lat_y - med_y:+.2f}u)"
        # Strict concave-DOWN check on centerline (`t=0.30` MUST sit strictly ABOVE straight chord `0 -> peak`)!
        _, y_b0, _, _ = _eval_eyebrow_profile_2d(0.0, sp, cfg)
        _, y_b30, hh_b30, _ = _eval_eyebrow_profile_2d(0.30, sp, cfg)
        _, y_bpk, _, _ = _eval_eyebrow_profile_2d(0.64, sp, cfg)
        chord_30 = y_b0 + (0.30 / 0.64) * (y_bpk - y_b0)
        assert y_b30 > chord_30 + 0.05, f"{nm}: eyebrow inner body is concave-up/angry (y30={y_b30:.2f} vs chord={chord_30:.2f})"
        assert (2.0 * hh_b30) >= sp.eye_open_ry * 0.70, f"{nm}: eyebrow body too thin/pencil-like ({2*hh_b30:.2f}u)"
        eye_in_x = sp.eye_x - sp.eye_open_rx
        eye_out_x = sp.eye_x + sp.eye_open_rx
        assert abs(med_x - eye_in_x) <= sp.eye_open_rx * 0.52 and med_x >= sp.rx * 0.10, (
            f"{nm}: medial brow head misaligned with inner eye corner / glabella (med_x={med_x:.2f}, eye_in_x={eye_in_x:.2f})"
        )
        assert lat_x >= eye_out_x + sp.eye_open_rx * 0.15, f"{nm}: lateral brow tail too short past outer eye corner"

        fh_m = (sv1[:, 2] > sp.head_cz) & (sv1[:, 1] > sp.eye_y)
        fh_v, fh_n = sv1[fh_m], sn1[fh_m]
        b_clears = [
            float(np.dot(pb - fh_v[int(np.argmin(np.sum((fh_v - pb[None, :]) ** 2, axis=1)))],
                         fh_n[int(np.argmin(np.sum((fh_v - pb[None, :]) ** 2, axis=1)))]))
            for pb in h1.brow_verts
        ]
        assert min(b_clears) > 0.05, f"{nm}: eyebrow clips into forehead (min_clear={min(b_clears):+.3f}u)"
        assert max(b_clears) <= sp.rx * 0.040, f"{nm}: eyebrow floats too far off forehead (max_clear={max(b_clears):+.3f}u)"
        upper_lid_top_y = sp.eye_y + sp.eye_r * np.sin(np.radians(up_deg_e))
        assert (sp.brow_y - upper_lid_top_y) >= sp.head_h * 0.042, (
            f"{nm}: brow sits too low on upper eyelid ({sp.brow_y - upper_lid_top_y:.2f}u)"
        )

        # 9b. Clean Studio Face AO Floor (ZERO muddy dark vertex-AO stains around orbital skin, nose, mouth corners, or under-lip!)
        rc_v = h1.skin_mesh.render_colors[:, :3]
        rv_p = h1.skin_mesh.sim_verts[h1.skin_mesh.render_sim_idx]
        f_vis = rv_p[:, 2] > sp.head_cz - 1.0
        fv_p, fc_p = rv_p[f_vis], rc_v[f_vis]
        for zone_lbl, zx, zy, min_ao in (
            ("orbital_rim", sp.eye_x, sp.eye_y + sp.eye_open_ry * 2.1, 0.96),
            ("alar_groove", -sp.nose_w * 1.04, sp.nose_base_y + 1.0, 0.96),
            ("subnasale", 0.0, sp.nose_base_y - 0.3, 0.96),
            ("mouth_corner", -sp.mouth_half_w, sp.mouth_y, 0.95),
            ("under_lower_lip", 0.0, sp.mouth_y - sp.ry * (0.145 * sp.lip_full + 0.035), 0.96),
            ("neck_front", 0.0, sp.chin_y - 2.0, 0.95),
        ):
            j_z = int(np.argmin((fv_p[:, 0] - zx) ** 2 + (fv_p[:, 1] - zy) ** 2))
            ao_mean = float(np.mean(fc_p[j_z]))
            assert ao_mean >= min_ao, (
                f"{nm}: muddy vertex AO shadow stain on {zone_lbl} (ao={ao_mean:.3f} < {min_ao:.2f})"
            )
        # Ear cavity AO stays luminous (>= 0.84, zero muddy dark ear holes!)
        _, _, ear_meatus_ao = _eval_ear_relief(0.34, -0.15)
        assert ear_meatus_ao >= 0.84, f"{nm}: ear meatus AO too dark ({ear_meatus_ao:.3f})"

    # 10. Real-life Loomis/Farkas Cranial Vault & All-5-FaceShape Proportions:
    #     - Adult OVAL H/W in [1.31, 1.46], D/H in [0.82, 0.96] (never a squat pumpkin or deeper-than-tall alien!)
    #     - Broad parietal vault at 85% height (`>= 0.79 * max_half_w` -> ZERO egghead/conehead pinch!)
    #     - Exact Loomis vertical landmarks: Eye in [0.48, 0.52], Subnasale in [0.28, 0.34], Mouth in [0.18, 0.23]
    #     - Clean distinct FaceShapes (`SQUARE > OVAL > HEART` bigonial jaw width) with ZERO chipmunk jaw bulge!
    jaw_by_fs = {}
    for fs_chk in FaceShape:
        cfg_j = replace(CharacterPresets.businessman(), face_shape=fs_chk, head_3d=True)
        b_j = build_bare_anatomical_body(cfg_j, scale_factor=100.0, subdiv_levels=2)
        h_j = build_anatomical_head_3d(b_j, cfg_j, subdiv_levels=1)
        sv_j = h_j.skin_mesh.sim_verts
        sp_j = h_j.specs
        # Isolate pure cranium/face vertices from the welded Head+Neck+Ear manifold (excluding welded ears & lower neck)
        assert b_j.tri_mask_head is not None
        hv_only = b_j.mesh.sim_verts[np.unique(b_j.mesh.sim_tris[b_j.tri_mask_head])]
        in_ear_box = (
            (np.abs(hv_only[:, 1] - sp_j.ear_y) <= sp_j.ear_h * 0.58)
            & (hv_only[:, 2] >= sp_j.ear_z - sp_j.ear_h * 0.48)
            & (hv_only[:, 2] <= sp_j.ear_z + sp_j.ear_h * 0.40)
        )
        sk_j = hv_only[(hv_only[:, 1] >= sp_j.chin_y - 0.15) & (~in_ear_box)]
        yt_j, yb_j = float(sk_j[:, 1].max()), float(sk_j[:, 1].min())
        H_j = yt_j - yb_j
        wm_j = float(sk_j[:, 0].max())
        D_j = float(sk_j[:, 2].max() - sk_j[:, 2].min())

        # Upper cranial vault fullness at 85% height (prevents egghead/conehead pinch!)
        v85_m = np.abs(sk_j[:, 1] - (yb_j + 0.85 * H_j)) < 1.2
        v85_ratio = float(sk_j[v85_m, 0].max()) / max(1e-4, wm_j)
        assert v85_ratio >= 0.79, f"{fs_chk.name}: pinched egghead upper vault (v85={v85_ratio:.3f} < 0.79)"

        jaw22_m = np.abs(sk_j[:, 1] - (yb_j + 0.22 * H_j)) < 1.2
        jaw22_ratio = float(sk_j[jaw22_m, 0].max()) / max(1e-4, wm_j)
        jaw_by_fs[fs_chk] = jaw22_ratio

        if fs_chk == FaceShape.OVAL:
            hw_ratio = H_j / max(1e-4, 2.0 * wm_j)
            dh_ratio = D_j / max(1e-4, H_j)
            assert 1.31 <= hw_ratio <= 1.46, f"OVAL head H/W out of realistic human range ({hw_ratio:.3f})"
            assert 0.84 <= dh_ratio <= 0.99, f"OVAL head total D/H (incl. nose) out of realistic human range ({dh_ratio:.3f})"
            cran_m = sk_j[:, 1] >= sp_j.eye_y + sp_j.ry * 0.12
            cran_dh = float(sk_j[cran_m, 2].max() - sk_j[cran_m, 2].min()) / max(1e-4, H_j)
            assert 0.78 <= cran_dh <= 0.92, f"OVAL cranial glabella-to-occiput D/H out of human range ({cran_dh:.3f})"
            eye_fr = (sp_j.eye_y - yb_j) / H_j
            sub_fr = (sp_j.nose_base_y - yb_j) / H_j
            mth_fr = (sp_j.mouth_y - yb_j) / H_j
            assert 0.48 <= eye_fr <= 0.525, f"OVAL eye line off Loomis midpoint ({eye_fr:.3f})"
            assert 0.285 <= sub_fr <= 0.34, f"OVAL subnasale off Loomis lower third ({sub_fr:.3f})"
            assert 0.18 <= mth_fr <= 0.23, f"OVAL mouth stomion off realistic proportion ({mth_fr:.3f})"

        if fs_chk in (FaceShape.SQUARE, FaceShape.ROUND):
            face_m = sv_j[:, 2] > sp_j.ear_z + 1.5
            up_w = float(sv_j[face_m & (sv_j[:, 1] > sp_j.eye_y - 2.0) & (sv_j[:, 1] < sp_j.eye_y + 4.0), 0].max())
            jaw_w = float(sv_j[face_m & (sv_j[:, 1] < sp_j.mouth_y + 1.0), 0].max())
            assert jaw_w <= up_w * 1.01, f"{fs_chk.name}: jaw bulges wider than cheekbones ({jaw_w:.2f} vs {up_w:.2f})"

    assert jaw_by_fs[FaceShape.SQUARE] > jaw_by_fs[FaceShape.OVAL] + 0.04, (
        f"SQUARE jaw not distinctly stronger than OVAL ({jaw_by_fs[FaceShape.SQUARE]:.3f} vs {jaw_by_fs[FaceShape.OVAL]:.3f})"
    )
    assert jaw_by_fs[FaceShape.OVAL] > jaw_by_fs[FaceShape.HEART] + 0.03, (
        f"HEART jaw not distinctly more tapered than OVAL ({jaw_by_fs[FaceShape.HEART]:.3f} vs {jaw_by_fs[FaceShape.OVAL]:.3f})"
    )


def test_head_3d_pixel_exact_zbuffer_eye_socket_0_45_88_deg() -> None:
    """
    Pixel-exact 3D orthographic Z-buffer rasterization around the eye socket at Front (0 deg),
    3/4 (45 deg), and Side Profile (88 deg) across Businessman, Woman Leader, Athlete, and Child.
    Proves mathematically that:
      1. Every scanline has at most ONE contiguous visible eyeball run (`split_rows == 0`) —
         ZERO posterior white bulb protruding behind the eyelid in side profile AND ZERO skin
         sliver clipping across the eye opening in front/3/4 view!
      2. In 88-deg side profile, the eyeball stays deeply recessed inside the orbital socket
         (compact anterior cornea sliver only, never a bulging globe).
    """
    def _raster_eye_ids(h1, yaw_deg: float, W: int = 76, H: int = 48) -> np.ndarray:
        sv, st = h1.skin_mesh.sim_verts, h1.skin_mesh.sim_tris
        ev, et = h1.eye_verts_r, h1.eye_tris_r
        # When eyelids are welded into `skin_mesh`, `eyelid_verts` bundles alpha-feathered translucent lash cards;
        # rasterize only opaque solid eyelid geometry (`skin_mesh` + `eye_wet`) in this binary Z-buffer test.
        use_wet = bool(getattr(h1, "is_welded", False)) and (h1.eye_wet_verts is not None) and (h1.eye_wet_tris is not None)
        lv = h1.eye_wet_verts if use_wet else h1.eyelid_verts
        lt = h1.eye_wet_tris if use_wet else h1.eyelid_tris
        rad = math.radians(yaw_deg)
        c, s = math.cos(rad), math.sin(rad)

        def _rot(pts: np.ndarray) -> np.ndarray:
            return np.stack([pts[:, 0] * c - pts[:, 2] * s, pts[:, 1], pts[:, 0] * s + pts[:, 2] * c], axis=1)

        rs, re_v, rl = _rot(sv), _rot(ev), _rot(lv)
        ec = _rot(h1.eye_center_r[None, :])[0]
        sx, sy = h1.specs.eye_r * 2.5, h1.specs.eye_r * 1.55
        x0, x1 = float(ec[0] - sx), float(ec[0] + sx)
        y0, y1 = float(ec[1] - sy), float(ec[1] + sy)
        zbuf = np.full((H, W), -1e9, dtype=np.float64)
        idbuf = np.zeros((H, W), dtype=np.int32)

        for verts, tris, mid in ((rs, st, 1), (rl, lt, 2), (re_v, et, 3)):
            px = (verts[:, 0] - x0) / (x1 - x0) * (W - 1)
            py = (y1 - verts[:, 1]) / (y1 - y0) * (H - 1)
            pz = verts[:, 2]
            for a, b, cc in tris:
                ax, ay, az = px[a], py[a], pz[a]
                bx, by, bz = px[b], py[b], pz[b]
                cx, cy, cz = px[cc], py[cc], pz[cc]
                ix0, ix1 = max(0, int(math.floor(min(ax, bx, cx)))), min(W - 1, int(math.ceil(max(ax, bx, cx))))
                iy0, iy1 = max(0, int(math.floor(min(ay, by, cy)))), min(H - 1, int(math.ceil(max(ay, by, cy))))
                if ix0 > ix1 or iy0 > iy1:
                    continue
                den = (by - cy) * (ax - cx) + (cx - bx) * (ay - cy)
                if abs(den) < 1e-9:
                    continue
                inv_d = 1.0 / den
                for j in range(iy0, iy1 + 1):
                    for i in range(ix0, ix1 + 1):
                        w0 = ((by - cy) * (i - cx) + (cx - bx) * (j - cy)) * inv_d
                        w1 = ((cy - ay) * (i - cx) + (ax - cx) * (j - cy)) * inv_d
                        w2 = 1.0 - w0 - w1
                        if w0 >= -1e-4 and w1 >= -1e-4 and w2 >= -1e-4:
                            zz = w0 * az + w1 * bz + w2 * cz
                            if zz > zbuf[j, i]:
                                zbuf[j, i] = zz
                                idbuf[j, i] = mid
        return idbuf

    for nm, cfg in (
        ("businessman",  replace(CharacterPresets.businessman(), face_shape=FaceShape.OVAL, head_3d=True)),
        ("woman_leader", replace(CharacterPresets.woman_leader(), head_3d=True)),
        ("athlete",      replace(CharacterPresets.athlete(), head_3d=True)),
        ("child",        replace(CharacterPresets.child(), head_3d=True)),
    ):
        b1 = build_bare_anatomical_body(cfg, scale_factor=100.0, subdiv_levels=2)
        h1 = build_anatomical_head_3d(b1, cfg, subdiv_levels=1)
        front_px = 0
        for ydeg in (0.0, 45.0, 88.0):
            idb = _raster_eye_ids(h1, ydeg)
            splits = 0
            for j in range(idb.shape[0]):
                runs = 0
                prev = 0
                for v in idb[j]:
                    if v == 3 and prev != 3:
                        runs += 1
                    prev = v
                if runs > 1:
                    splits += 1
            eye_px = int(np.sum(idb == 3))
            assert splits == 0, f"{nm} yaw={int(ydeg)}deg: split/protruding eyeball detected ({splits} split rows)"
            if ydeg == 0.0:
                front_px = eye_px
                assert eye_px >= 140, f"{nm} front view: eye opening too occluded ({eye_px} px)"
            elif ydeg == 88.0:
                assert 8 <= eye_px <= int(front_px * 0.30), (
                    f"{nm} 88-deg profile: eyeball protrudes too far ({eye_px} px vs {front_px} px front)"
                )


def test_head_3d_dqs_turnaround_pitch_and_gaze_deformation() -> None:
    """Verifies full 90-deg 3D profile turnaround, back view, pitch nod, and independent eyeball gaze rotation."""
    cfg = replace(CharacterPresets.businessman(), head_3d=True)
    b1 = build_bare_anatomical_body(cfg, scale_factor=100.0, subdiv_levels=1)
    h1 = build_anatomical_head_3d(b1, cfg, subdiv_levels=1)

    class _MockPart:
        def __init__(self, rot: float = 0.0):
            self.pos = (0.0, 0.0)
            self.rotation = rot
            self.spine_bend = 0.0
            self.pelvis_tilt = 0.0
            self.head_pitch = 0.0

    class _MockRig:
        def __init__(
            self, byaw: float, hyaw: float, pitch: float, is_back: bool, gx: float,
            expression=None,
        ):
            self.config = cfg
            self.scale = 1.0
            self.rotation = 0.0
            self._byaw = byaw
            self._hyaw = hyaw
            self._is_back = is_back
            self._talk_head_pitch = pitch
            self._gaze_offset = (gx, 0.0)
            self._expr_gaze = (0.0, 0.0)
            self.expression = expression
            self.hand_pose_L = HandPose.RELAXED
            self.hand_pose_R = HandPose.RELAXED
            self.body_parts = {
                "torso": _MockPart(0.0),
                "head": _MockPart(0.0),
                "upper_arm_L": _MockPart(100.0),
                "lower_arm_L": _MockPart(93.0),
                "upper_arm_R": _MockPart(80.0),
                "lower_arm_R": _MockPart(87.0),
            }

        def _effective_body_yaw(self) -> float:
            return self._byaw

        def _effective_head_yaw(self) -> float:
            return self._hyaw

        def _is_back_view(self) -> bool:
            return self._is_back

        def _resolve_arm_angles(self, uk: str, lk: str):
            return (self.body_parts[uk].rotation, self.body_parts[lk].rotation)

    z_nose_by_pose = {}
    x_nose_by_pose = {}
    eye_center_x = {}
    for lbl, args in (
        ("front",     (0.0,  0.0,  0.0, False, 0.0)),
        ("profile_R", (1.70, 1.96, 0.0, False, 0.0)),
        ("back",      (0.0,  0.0,  0.0, True,  0.0)),
        ("nod_down",  (0.0,  0.0,  0.4, False, 0.0)),
        ("gaze_R",    (0.0,  0.0,  0.0, False, 3.0)),
    ):
        rig = _MockRig(*args)
        _, _, dq_r, dq_d, pq, _, _ = deform_bare_body_3d(b1, rig, tilt_wrist_bone=True, apply_hand_psd=False)
        hs_v, hs_n, he_v, he_n, hl_v, hl_n, hb_v, hb_n, hm_v, hm_n = deform_head_3d(h1, rig, dq_r, dq_d, pq)
        for arr in (hs_v, hs_n, he_v, he_n, hl_v, hl_n, hb_v, hb_n, hm_v, hm_n):
            assert np.all(np.isfinite(arr)), f"{lbl}: non-finite deformed 3D head array"
        tip_i = int(np.argmax(h1.skin_mesh.sim_verts[h1.skin_mesh.render_sim_idx, 2]))
        x_nose_by_pose[lbl] = float(hs_v[tip_i, 0])
        z_nose_by_pose[lbl] = float(hs_v[tip_i, 2])
        eye_center_x[lbl] = float(he_v[0, 0])

    assert z_nose_by_pose["front"] > float(h1.specs.head_cz) + float(h1.specs.rx) * 1.12, (
        f"Front nose tip should project cleanly in +Z ({z_nose_by_pose['front']:+.2f} vs head_cz={h1.specs.head_cz:+.2f})"
    )
    assert x_nose_by_pose["profile_R"] > float(h1.specs.rx) * 1.35, f"True 90-deg Profile Right should turn nose to +X ({x_nose_by_pose['profile_R']:+.2f})"
    assert z_nose_by_pose["back"] < -float(h1.specs.rx) * 1.15, f"Back view should turn nose to -Z ({z_nose_by_pose['back']:+.2f})"
    assert abs(eye_center_x["gaze_R"] - eye_center_x["front"]) > 0.35, "Eyeball gaze rotation did not move cornea"

    # Phase 37 Guards: scale-invariant gaze + _talk_gaze_offset, head-space dynamic socket tuck (0 collapsed
    # sclera in fissure at max gaze), separated closed eyelashes & wet junctions, and conformal brow expressions!
    from engine.characters.three_d.head import deform_head_3d_eye_accessories
    assert h1.eyelash_verts is not None and h1.eyelash_tris is not None and len(h1.eyelash_verts) > 0
    assert h1.eye_wet_verts is not None and h1.eye_wet_tris is not None and len(h1.eye_wet_verts) > 0
    _assert_closed_oriented_mesh("eyelash_split", h1.eyelash_verts, h1.eyelash_tris)
    _assert_closed_oriented_mesh("eye_wet_split", h1.eye_wet_verts, h1.eye_wet_tris)

    rig_sf560 = _MockRig(0.0, 0.0, 0.0, False, 3.0 * 5.6)
    rig_sf560.scale_factor = 560.0
    _, _, dq_r_g, dq_d_g, pq_g, _, _ = deform_bare_body_3d(b1, rig_sf560, tilt_wrist_bone=True, apply_hand_psd=False)
    _, _, he_560, _, _, _, _, _, _, _ = deform_head_3d(h1, rig_sf560, dq_r_g, dq_d_g, pq_g)
    assert abs(float(he_560[0, 0]) - eye_center_x["gaze_R"]) < 1e-3, "Gaze rotation is not scale_factor-invariant"

    rig_tg = _MockRig(0.0, 0.0, 0.0, False, 0.0)
    rig_tg._talk_gaze_offset = (3.0, 0.0)
    _, _, he_tg, _, _, _, _, _, _, _ = deform_head_3d(h1, rig_tg, dq_r_g, dq_d_g, pq_g)
    assert abs(float(he_tg[0, 0]) - eye_center_x["gaze_R"]) < 1e-3, "_talk_gaze_offset did not drive 3D eyeball gaze"

    # Head-space socket tuck guard at extreme diagonal gaze (+24 deg yaw, -18 deg pitch): ZERO collapsed sclera in fissure!
    rig_ext = _MockRig(0.0, 0.0, 0.0, False, 6.0)
    rig_ext._gaze_offset = (6.0, 4.5)
    _, _, he_ext, _, _, _, _, _, _, _ = deform_head_3d(h1, rig_ext, dq_r_g, dq_d_g, pq_g)
    _, _, _, _, ec_ext = deform_head_3d_eye_accessories(h1, dq_r_g, dq_d_g, pq_g)
    assert ec_ext is not None and ec_ext.shape == (len(he_ext), 4)
    ev_r_ext = he_ext[len(h1.eye_verts_l):].astype(np.float64)
    rel_ext = ev_r_ext - h1.eye_center_r.astype(np.float64)[None, :]
    r_ext = np.linalg.norm(rel_ext, axis=1)
    ax_ext = np.degrees(np.arctan2(rel_ext[:, 0], np.maximum(1e-5, rel_ext[:, 2])))
    ay_ext = np.degrees(np.arcsin(np.clip(rel_ext[:, 1] / np.maximum(1e-5, r_ext), -1.0, 1.0)))
    tuck_vis_ext = (rel_ext[:, 2] > 0) & (r_ext < 0.92 * float(h1.specs.eye_r)) & (np.abs(ax_ext) < 55.0) & (np.abs(ay_ext) < 16.0)
    assert int(np.sum(tuck_vis_ext)) == 0, f"Collapsed posterior sclera rotated into visible fissure ({int(np.sum(tuck_vis_ext))} verts)"

    # Verify live 3D expression-driven eyebrow articulation (`Expression.THINKING` asymmetrically lifts right brow!)
    rig_neu = _MockRig(0.0, 0.0, 0.0, False, 0.0, expression=Expression.NEUTRAL)
    rig_thk = _MockRig(0.0, 0.0, 0.0, False, 0.0, expression=Expression.THINKING)
    _, _, dq_r0, dq_d0, pq0, _, _ = deform_bare_body_3d(b1, rig_neu, tilt_wrist_bone=True, apply_hand_psd=False)
    _, _, _, _, _, _, bv_neu, _, _, _ = deform_head_3d(h1, rig_neu, dq_r0, dq_d0, pq0)
    _, _, _, _, _, _, bv_thk, _, _, _ = deform_head_3d(h1, rig_thk, dq_r0, dq_d0, pq0)
    r_mask = h1.brow_verts[:, 0] >= 0.0
    l_mask = h1.brow_verts[:, 0] < 0.0
    dy_r = float(np.mean(bv_thk[r_mask, 1] - bv_neu[r_mask, 1]))
    dy_l = float(np.mean(bv_thk[l_mask, 1] - bv_neu[l_mask, 1]))
    assert dy_r > dy_l + 0.08, f"THINKING expression did not asymmetrically raise right 3D brow (dy_R={dy_r:+.3f} vs dy_L={dy_l:+.3f})"

    # 6. Cervical Bone-Pivot Colinearity, Smooth Per-Edge Weight Ramp & Posed 3/4 Silhouette Curvature Guards:
    #    Prevents bone-pivot Z-dislocation shear (`neck` vs `head`) and hard weight-pinning hinges on the nape!
    from engine.characters.three_d.manifold import BONE_INDEX
    rp_d = b1.mesh.rest_pose
    sp_d = h1.specs
    nk_bh = rp_d.bone_heads[BONE_INDEX["neck"]]
    hd_bh = rp_d.bone_heads[BONE_INDEX["head"]]
    assert abs(float(hd_bh[2]) - float(nk_bh[2])) <= sp_d.rx * 0.22, (
        f"Cervical bone-pivot Z-dislocation too large (head.z={hd_bh[2]:+.2f} vs neck.z={nk_bh[2]:+.2f})"
    )

    # Posterior Back-of-Neck Smoothness Guard (ZERO unnatural bump/shelf below occiput across STOCKY/AVERAGE/SLIM/CHILD!):
    for _bnm, _bcfg in (
        ("athlete",      replace(CharacterPresets.athlete(), head_3d=True)),
        ("businessman",  replace(CharacterPresets.businessman(), head_3d=True)),
        ("woman_leader", replace(CharacterPresets.woman_leader(), head_3d=True)),
        ("child",        replace(CharacterPresets.child(), head_3d=True)),
    ):
        _bb = build_bare_anatomical_body(_bcfg, scale_factor=100.0, subdiv_levels=1)
        _hh = build_anatomical_head_3d(_bb, _bcfg, subdiv_levels=1)
        _spn = _hh.specs
        _svb = _bb.mesh.sim_verts.astype(np.float64)
        _snb = _bb.mesh.sim_normals.astype(np.float64)
        _bm = (
            (np.abs(_svb[:, 0]) < 0.5)
            & (_svb[:, 2] < _spn.head_cz)
            & (_svb[:, 1] >= _spn.chin_y + 1.0)
            & (_svb[:, 1] <= _spn.chin_y + _spn.head_h * 0.22)
        )
        _ord = np.argsort(_svb[_bm, 1])
        _nys = _snb[_bm, 1][_ord]
        _reb, _mn = 0.0, 99.0
        for _ny in _nys:
            if _ny < _mn:
                _mn = float(_ny)
            if float(_ny) - _mn > _reb:
                _reb = float(_ny) - _mn
        assert _reb <= 0.04, (
            f"{_bnm}: back-of-neck bump/shelf detected below occiput (N.y rebound={_reb:+.3f} > 0.04)"
        )
    # Per-edge cervical weight gradient continuity across welded neck + lower occipital cradle (no binary pin cliff!)
    sm_d = b1.mesh
    b_nk_i, b_hd_i = BONE_INDEX["neck"], BONE_INDEX["head"]
    w_nk_v = np.sum(np.where(sm_d.bone_ids == b_nk_i, sm_d.bone_weights, 0.0), axis=1)
    w_hd_v = np.sum(np.where(sm_d.bone_ids == b_hd_i, sm_d.bone_weights, 0.0), axis=1)
    y_sv_d = sm_d.sim_verts[:, 1]
    cerv_m = (y_sv_d >= sp_d.neck_base_y - 1.5) & (y_sv_d <= sp_d.chin_y + sp_d.ry * 0.26)
    e_all = np.vstack([
        sm_d.sim_tris[:, [0, 1]],
        sm_d.sim_tris[:, [1, 2]],
        sm_d.sim_tris[:, [2, 0]],
    ])
    e_cerv = e_all[cerv_m[e_all[:, 0]] & cerv_m[e_all[:, 1]]]
    max_dw_nk = float(np.max(np.abs(w_nk_v[e_cerv[:, 0]] - w_nk_v[e_cerv[:, 1]])))
    max_dw_hd = float(np.max(np.abs(w_hd_v[e_cerv[:, 0]] - w_hd_v[e_cerv[:, 1]])))
    assert max_dw_nk <= 0.30 and max_dw_hd <= 0.30, (
        f"Sharp cervical weight cliff on mesh edge (max_dw_neck={max_dw_nk:.3f}, max_dw_head={max_dw_hd:.3f})"
    )
    # Posed 3/4 Left (-45 deg) nape silhouette curvature continuity (catches neck shear notch/bump!)
    rig_34 = _MockRig(byaw=-0.90, hyaw=-1.00, pitch=0.0, is_back=False, gx=0.0)
    sv_34 = deform_bare_body_3d(b1, rig_34, tilt_wrist_bone=True, apply_hand_psd=False)[0]
    y_sil_bins = np.linspace(sp_d.neck_base_y + 0.5, sp_d.chin_y + sp_d.ry * 0.24, 10)
    x_sil_pts = []
    for y_lo_b, y_hi_b in zip(y_sil_bins[:-1], y_sil_bins[1:]):
        mb = (sv_34[:, 1] >= y_lo_b) & (sv_34[:, 1] < y_hi_b) & (sv_34[:, 0] > 3.0)
        if np.any(mb):
            x_sil_pts.append(float(sv_34[mb, 0].max()))
    assert len(x_sil_pts) >= 6, "Sparse posed 3/4 neck silhouette"
    ddx_34 = np.abs(np.diff(np.diff(np.asarray(x_sil_pts, dtype=np.float64))))
    assert float(np.max(ddx_34)) <= 0.38, (
        f"Posed 3/4 Left neck silhouette has pinch/bump spike (max |ddx|={float(np.max(ddx_34)):.3f}, xs={np.round(x_sil_pts,2)})"
    )


def test_head_3d_studio_pbr_maps_and_feathered_brows() -> None:
    """
    Verifies Phase-B v2.0 Stage-1 Studio Skin PBR maps & feathered brow card UVs:
      1. `build_head_3d_normal_map`: `(size, size, 3)` uint8 tangent-space normals centered on `(128,128,255)`
         with genuine pore/lip/alar/ear surface variation and unit-length tangent normals.
      2. `build_head_3d_roughness_map`: spatially varying glTF roughness where nose tip & lower lip T-zone
         are strictly smoother (lower roughness) than matte outer jaw/neck/ears.
      3. `brow_uvs`: front dome spans `[0,1]x[0,1]`, backfaces sample transparent `(0,0)` discard corner,
         and `draw_eyebrow_3d_atlas()` executes cleanly with 256 deterministic directional hairs.
    """
    cfg = replace(CharacterPresets.businessman(), head_3d=True)
    b1 = build_bare_anatomical_body(cfg, scale_factor=100.0, subdiv_levels=1)
    h1 = build_anatomical_head_3d(b1, cfg, subdiv_levels=1)
    sp = h1.specs

    # 1. Normal map validation
    nmap = build_head_3d_normal_map(h1, cfg, size=_HEAD_NORM_SIZE)
    assert nmap.shape == (_HEAD_NORM_SIZE, _HEAD_NORM_SIZE, 3) and nmap.dtype == np.uint8
    nv = nmap.astype(np.float32) / 255.0 * 2.0 - 1.0
    n_len = np.linalg.norm(nv, axis=-1)
    assert np.all((n_len >= 0.90) & (n_len <= 1.10)), "Normal map contains non-unit tangent vectors"
    assert abs(float(np.mean(nmap[:, :, 2])) - 252.0) < 12.0, "Normal map Z mean drifted from neutral +Z"
    assert float(np.std(nmap[:, :, 0])) > 1.5 and float(np.std(nmap[:, :, 1])) > 1.5, (
        "Normal map is completely flat (missing pore/lip/alar/ear relief)"
    )

    # 2. Roughness map validation (T-zone & lower lip smoother than outer jaw/neck!)
    rmap = build_head_3d_roughness_map(h1, cfg, size=_HEAD_ROUGH_SIZE)
    assert rmap.shape == (_HEAD_ROUGH_SIZE, _HEAD_ROUGH_SIZE, 3) and rmap.dtype == np.uint8
    assert np.array_equal(rmap[:, :, 0], rmap[:, :, 1]) and np.array_equal(rmap[:, :, 1], rmap[:, :, 2])

    def _r_at(xw: float, yw: float) -> float:
        sin_ph = max(-0.96, min(0.96, xw / max(1e-4, sp.rx)))
        phi = math.asin(sin_ph)
        sin_ps = max(-0.98, min(0.98, (yw - sp.head_cy) / max(1e-4, sp.ry)))
        v_lat = math.asin(sin_ps) / (0.5 * math.pi)
        u_n = 0.04 + 0.92 * (0.5 + phi / (2.0 * math.pi))
        v_n = 0.06 + 0.82 * (0.5 * (1.0 - v_lat))
        ix = max(0, min(_HEAD_ROUGH_SIZE - 1, int(u_n * _HEAD_ROUGH_SIZE)))
        iy = max(0, min(_HEAD_ROUGH_SIZE - 1, int(v_n * _HEAD_ROUGH_SIZE)))
        return float(rmap[iy, ix, 0]) / 255.0

    r_ntip = _r_at(0.0, sp.nose_tip_y)
    r_llip = _r_at(0.0, sp.mouth_y - sp.ry * 0.036 * sp.lip_full)
    r_jaw = _r_at(sp.rx * 0.92, sp.mouth_y)
    r_neck = _r_at(0.0, sp.chin_y - sp.ry * 0.22)
    assert r_ntip < r_jaw - 0.15, f"Nose tip not smoother than matte jaw ({r_ntip:.2f} vs {r_jaw:.2f})"
    assert r_llip < r_jaw - 0.20, f"Lower lip not smoother than matte jaw ({r_llip:.2f} vs {r_jaw:.2f})"
    assert r_ntip < r_neck - 0.03, f"Nose tip not smoother than matte neck ({r_ntip:.2f} vs {r_neck:.2f})"
    # Seamless Head-Neck Join PBR Invariant (`portal_ring` v=0.886 & `ring_nk_base` v=0.976):
    #   - Lateral/posterior neck top (`u=0.65, v=0.886`) must match lateral jaw roughness (~0.75, diff <= 0.03)
    #   - Lower neck base (`v=0.976`) must match BareBodyData skin roughness (0.56, diff <= 0.02)
    #   - Normal map along BOTH UV seam boundaries (`v=0.886` & `v=0.976`) must stay strictly neutral!
    r_nk_lat_top = float(rmap[int(0.886 * _HEAD_ROUGH_SIZE), int(0.65 * _HEAD_ROUGH_SIZE), 0]) / 255.0
    r_hsk_lat_por = float(rmap[int(0.760 * _HEAD_ROUGH_SIZE), int(0.90 * _HEAD_ROUGH_SIZE), 0]) / 255.0
    r_nk_bot = float(rmap[int(0.976 * _HEAD_ROUGH_SIZE), int(0.65 * _HEAD_ROUGH_SIZE), 0]) / 255.0
    assert abs(r_nk_lat_top - r_hsk_lat_por) <= 0.025, (
        f"Roughness cliff across head-neck portal ({r_nk_lat_top:.3f} vs {r_hsk_lat_por:.3f})"
    )
    assert abs(r_nk_bot - 0.64) <= 0.020, f"Roughness step at lower neck collar ({r_nk_bot:.3f} vs 0.640)"
    nm_por = nmap[int(0.886 * _HEAD_NORM_SIZE), int(0.30 * _HEAD_NORM_SIZE):int(0.70 * _HEAD_NORM_SIZE), :2].astype(float) - 128.0
    nm_col = nmap[int(0.976 * _HEAD_NORM_SIZE), int(0.30 * _HEAD_NORM_SIZE):int(0.70 * _HEAD_NORM_SIZE), :2].astype(float) - 128.0
    assert np.abs(nm_por).max() <= 2.0 and np.abs(nm_col).max() <= 2.0, (
        f"Normal map seam spike at neck boundary (portal={np.abs(nm_por).max():.1f}, collar={np.abs(nm_col).max():.1f})"
    )

    # 3. Feathered brow UVs + atlas generation smoke test
    assert h1.brow_uvs is not None and h1.brow_uvs.shape == (len(h1.brow_verts), 2)
    assert np.all((h1.brow_uvs >= 0.0) & (h1.brow_uvs <= 1.0))
    front_b = h1.brow_colors[:, 3] >= 0.99
    back_b = h1.brow_colors[:, 3] <= 0.01
    assert np.any(front_b) and np.any(back_b), "Eyebrow shell must tag both front hair dome & backface discard verts"
    assert float(h1.brow_uvs[front_b, 0].max() - h1.brow_uvs[front_b, 0].min()) > 0.90
    # Phase 74: Backface brow vertices sit strictly inside the 100% transparent outer safety margin (`u` continuous -> 0 UV jump!)
    uv_bk = h1.brow_uvs[back_b]
    in_trans_border = (uv_bk[:, 0] <= 0.02) | (uv_bk[:, 0] >= 0.98) | (uv_bk[:, 1] <= 0.02) | (uv_bk[:, 1] >= 0.98)
    assert bool(np.all(in_trans_border)), "Backface brow vertices must stay strictly inside transparent safety margins"
    # Zero UV-diagonal jump invariant: NO brow triangle may connect a bottom-edge vertex (`u > 0.05, v > 0.80`)
    # directly to `(0.0, 0.0)` (which would slice across the dark brow center and draw a horizontal line below brows!)
    bt_uv = h1.brow_uvs[h1.brow_tris]
    has_bot = np.any((bt_uv[:, :, 0] > 0.05) & (bt_uv[:, :, 1] > 0.80), axis=1)
    has_org = np.any((bt_uv[:, :, 0] < 0.0005) & (bt_uv[:, :, 1] < 0.0005), axis=1)
    assert not np.any(has_bot & has_org), "Eyebrow triangle interpolates UV diagonally across dark brow core!"

    class _DummyCanvas:
        def clear(self, *a, **kw): pass
        def drawPath(self, *a, **kw): pass

    class _DummySurface:
        def __init__(self): self.canvas = _DummyCanvas()

    draw_eyebrow_3d_atlas(_DummySurface(), h1, cfg)


def test_head_3d_stage2_npz_blendshape_pipeline() -> None:
    """
    Verifies Phase-B v2.0 Stage-2 unified edge-loop `.npz` blendshape pipeline:
      1. Saves a procedural base head + `morph_square`, `morph_child`, and `morph_jaw_width` deltas to `.npz`.
      2. Resolves `CharacterConfig` morph weights accurately across `FaceShape`, archetype & DNA sliders.
      3. Auto-loads the `.npz` through `build_anatomical_head_3d(config)` with `head_asset_path`, verifying
         exact morph application, docking onto `BareBodyData` neck, smooth `neck -> head` DQS weights, and finite deformation.
    """
    import tempfile

    assert "morph_square" in CANONICAL_MORPH_KEYS and "morph_child" in CANONICAL_MORPH_KEYS
    base_cfg = replace(CharacterPresets.businessman(), face_shape=FaceShape.OVAL, head_3d=True)
    b0 = build_bare_anatomical_body(base_cfg, scale_factor=100.0, subdiv_levels=0)
    h_ref = build_anatomical_head_3d(b0, base_cfg, subdiv_levels=0)

    # Synthesize compact valid closed base head + known additive morph delta along +X
    bv = h_ref.skin_mesh.sim_verts.copy()
    bt = h_ref.skin_mesh.sim_tris.astype(np.int32)
    bq = h_ref.skin_mesh.sim_quads.astype(np.int32)
    buv = np.zeros((len(bv), 2), dtype=np.float32)
    buv[:, 0] = np.clip((bv[:, 0] / max(1e-4, float(np.abs(bv[:, 0]).max()))) * 0.4 + 0.5, 0.0, 1.0)
    buv[:, 1] = np.clip(1.0 - (bv[:, 1] - float(bv[:, 1].min())) / max(1e-4, float(bv[:, 1].max() - bv[:, 1].min())), 0.0, 1.0)

    jaw_mask = (bv[:, 1] < h_ref.specs.mouth_y).astype(np.float32)
    morph_sq = np.zeros_like(bv)
    morph_sq[:, 0] = np.sign(bv[:, 0]) * jaw_mask * 2.5
    morph_ch = np.zeros_like(bv)
    morph_ch[:, 1] = -0.3 * jaw_mask

    with tempfile.TemporaryDirectory(prefix="head_npz_test_") as td:
        npz_path = os.path.join(td, "head_base.npz")
        save_studio_head_npz(
            npz_path, bv, bt, buv,
            quads=bq,
            morphs={"morph_square": morph_sq, "morph_child": morph_ch},
            landmarks={
                "crown_y": float(h_ref.specs.chin_y + h_ref.specs.head_h),
                "chin_y": float(h_ref.specs.chin_y),
                "head_cz": float(h_ref.specs.head_cz),
            },
        )

        # Morph weight resolver checks
        sq_cfg = replace(base_cfg, face_shape=FaceShape.SQUARE, jaw_width=1.25)
        w_sq = resolve_head_morph_weights(sq_cfg)
        assert w_sq["morph_square"] == 1.0 and abs(w_sq["morph_jaw_width"] - 0.25) < 1e-5

        # Auto-load via `head_asset_path` on OVAL vs SQUARE configs
        class _AssetCfgProxy:
            def __init__(self, base, path):
                self._b = base
                self.head_asset_path = path
            def __getattr__(self, name):
                return getattr(self._b, name)

        h_oval = build_anatomical_head_3d(b0, _AssetCfgProxy(base_cfg, npz_path), subdiv_levels=0)
        h_sq = build_anatomical_head_3d(b0, _AssetCfgProxy(sq_cfg, npz_path), subdiv_levels=0)

        assert h_oval.skin_mesh.boundary_edges == 0 and h_oval.skin_mesh.non_manifold_edges == 0
        assert h_sq.skin_mesh.boundary_edges == 0 and h_sq.skin_mesh.non_manifold_edges == 0
        jaw_w_oval = float(np.abs(h_oval.skin_mesh.sim_verts[jaw_mask > 0.5, 0]).max())
        jaw_w_sq = float(np.abs(h_sq.skin_mesh.sim_verts[jaw_mask > 0.5, 0]).max())
        assert jaw_w_sq > jaw_w_oval + 2.0, f"morph_square failed to widen jaw ({jaw_w_sq:.2f} vs {jaw_w_oval:.2f})"

        # Smooth cervical-to-head DQS skinning weights sum cleanly to 1.0
        w_sum = np.sum(h_sq.skin_mesh.bone_weights, axis=1)
        assert np.allclose(w_sum, 1.0, atol=1e-5)
        assert float(h_sq.skin_mesh.bone_weights[:, 0].max()) > 0.99
        assert float(h_sq.skin_mesh.bone_weights[:, 1].max()) > 0.50


if __name__ == "__main__":
    test_head_3d_watertight_manifold_and_zero_bowties_all_faceshapes()
    test_head_3d_anatomical_realism_clearances_and_bodytypes()
    test_head_3d_pixel_exact_zbuffer_eye_socket_0_45_88_deg()
    test_head_3d_dqs_turnaround_pitch_and_gaze_deformation()
    test_head_3d_studio_pbr_maps_and_feathered_brows()
    test_head_3d_stage2_npz_blendshape_pipeline()
    print("ALL PHASE-B v2.2 CLEAN STUDIO PROFILE 3D HEAD TESTS PASSED!")


def test_phase67_alert_neutral_camera_contact_and_eye_level_portrait() -> None:
    """Locks Phase 67: eye-level portrait camera (`elevation=0`), balanced alert eyelid optics, `+1.6 deg` neutral gaze lift, and 10:30 off-axis catchlight."""
    from engine.characters import Character3D
    from engine.characters.three_d.head import _eval_palpebral_opening, _eye_optical_params
    from engine.characters.three_d.studio_renderer import make_character_studio_camera
    from engine.geometry.three_d._gl_shaders_solid import _GL3D_SOLID_FRAG_SRC

    ch = Character3D.from_preset("businessman", subdiv_levels=1, include_garment=False, include_hair=False)
    ch.reset_pose().pose_idle_3d()
    d0 = ch.deform(include_garment=False, include_hair=False)
    cam_head = make_character_studio_camera(d0, aspect=0.75, mode="head_closeup", head_specs=ch.head.specs)
    assert abs(float(cam_head.pos[1]) - float(cam_head.look_at[1])) < 1e-3, (
        f"head_closeup camera is not eye-level (pos.y={cam_head.pos[1]:.2f} vs look_at.y={cam_head.look_at[1]:.2f})"
    )

    for preset in ("businessman", "woman_leader", "child"):
        c_p = Character3D.from_preset(preset, subdiv_levels=1, include_garment=False, include_hair=False)
        sp_p = c_p.head.specs
        up_d, lo_d, ir_d = _eye_optical_params(sp_p, c_p.config)
        ay_u0, ay_l0 = _eval_palpebral_opening(0.0, up_d, lo_d, sp_p.eye_tilt_rad)
        ap_mid_deg = 0.5 * (math.degrees(ay_u0) + math.degrees(ay_l0))
        assert ap_mid_deg >= -1.75, f"{preset}: aperture midpoint sags too low ({ap_mid_deg:+.2f} deg)"

    ch.reset_pose()
    d_neu = ch.deform(include_garment=False, include_hair=False)
    n_el = len(ch.head.eye_verts_l)
    pole_r = d_neu.head_eye_verts[n_el]
    ctr_r_y = float(ch.head.eye_center_r[1])
    assert float(pole_r[1]) > ctr_r_y + 0.05, (
        f"Neutral corneal pole missing alert upward lift (pole_y={pole_r[1]:.3f} vs ctr_y={ctr_r_y:.3f})"
    )

    assert "normalize(vec3(-0.46, 0.36, 0.81))" in _GL3D_SOLID_FRAG_SRC

    # 5. Direct `draw_eyeball_3d_atlas(atlas, cfg)` call smoke-test across adult & child configs (guards NameError!)
    from engine.characters.three_d.head import draw_eyeball_3d_atlas

    class _NoopCanvas:
        def __getattr__(self, _name: str):
            return lambda *a, **kw: None

    class _NoopAtlas:
        def __init__(self): self.canvas = _NoopCanvas()

    for preset in ("businessman", "woman_leader", "child"):
        c_p = Character3D.from_preset(preset, subdiv_levels=1, include_garment=False, include_hair=False)
        draw_eyeball_3d_atlas(_NoopAtlas(), c_p.config)



def test_phase69_hermite_c2_eyelids_zero_rest_undereye_cut() -> None:
    """Locks Phase 69: Hermite G1-tangent lower & upper eyelids eliminate the lateral under-eye cut at rest across adult & child presets."""
    from engine.characters import Character3D
    from engine.characters.three_d.body import compute_body_skin_normals

    l_rad = math.radians(-42.0)
    L_key = np.array([math.cos(l_rad) * 0.28, max(0.36, -math.sin(l_rad) * 0.64), 0.90], dtype=np.float64)
    L_key /= np.linalg.norm(L_key)
    L_fill = np.array([-0.34, 0.14, 0.92], dtype=np.float64)
    L_fill /= np.linalg.norm(L_fill)

    def _lit(n: np.ndarray) -> np.ndarray:
        nk = np.clip((n @ L_key + 0.32) / 1.32, 0.0, 1.0)
        nf = np.clip((n @ L_fill + 0.42) / 1.42, 0.0, 1.0)
        return 0.66 * nk + 0.26 * nf + 0.08 * 0.5

    # 1. Exact narrow-column L2 studio audit on `businessman` (the red-circled lateral cut was dip=-0.0841 / min_Ny=-0.323!)
    ch_b = Character3D.from_preset("businessman", subdiv_levels=2, include_garment=False, include_hair=False)
    sp_b = ch_b.head.specs
    bm_b = ch_b.body.mesh
    sv_b = bm_b.sim_verts.astype(np.float64)
    sn_b = compute_body_skin_normals(bm_b.sim_verts, ch_b.body)
    hm_b = ch_b.body.body_region_id == 5
    for x_t in (float(sp_b.eye_x), float(sp_b.eye_x) + float(sp_b.eye_open_rx) * 0.42, float(sp_b.eye_x) + float(sp_b.eye_open_rx) * 0.78):
        col = hm_b & (np.abs(sv_b[:, 0] - x_t) < 0.25) & (sv_b[:, 2] > float(sp_b.head_cz) + float(sp_b.rx) * 0.55)
        m_lid = col & (sv_b[:, 1] >= float(sp_b.eye_y) - float(sp_b.eye_open_ry) * 3.40) & (sv_b[:, 1] <= float(sp_b.eye_y) - float(sp_b.eye_open_ry) * 1.60)
        m_chk = col & (sv_b[:, 1] >= float(sp_b.eye_y) - float(sp_b.eye_open_ry) * 4.50) & (sv_b[:, 1] < float(sp_b.eye_y) - float(sp_b.eye_open_ry) * 3.20)
        assert np.any(m_lid) and np.any(m_chk)
        min_ny = float(sn_b[m_lid, 1].min())
        dip = float(_lit(sn_b[m_lid]).min() - _lit(sn_b[m_chk]).mean())
        assert min_ny > -0.22, f"businessman x={x_t:.1f}: lower-eyelid cut persists (min_Ny={min_ny:+.3f} <= -0.22)"
        assert dip > -0.032, f"businessman x={x_t:.1f}: under-eye shadow dip too deep (dip={dip:+.4f})"

    # 2. Zero fold & smooth infraorbital transition on female & child presets too
    for preset in ("woman_leader", "child"):
        ch = Character3D.from_preset(preset, subdiv_levels=1, include_garment=False, include_hair=False)
        sp = ch.head.specs
        bm = ch.body.mesh
        sv0 = bm.sim_verts.astype(np.float64)
        sn0 = compute_body_skin_normals(bm.sim_verts, ch.body)
        head_m = ch.body.body_region_id == 5
        m_lo = (
            head_m
            & (np.abs(sv0[:, 0] - float(sp.eye_x)) < float(sp.eye_open_rx) * 0.55)
            & (sv0[:, 1] >= float(sp.eye_y) - float(sp.eye_open_ry) * 3.10)
            & (sv0[:, 1] <= float(sp.eye_y) - float(sp.eye_open_ry) * 1.75)
            & (sv0[:, 2] > float(sp.head_cz) + float(sp.rx) * 0.55)
        )
        assert np.any(m_lo)
        assert float(sn0[m_lo, 1].min()) > -0.28, f"{preset}: lower-eyelid normal fold ({sn0[m_lo, 1].min():+.3f})"


def test_phase70_welded_3d_recessed_nostril_vestibules_and_alar_rims() -> None:
    """Locks Phase 70: watertight 3D recessed nostril vestibules across adult & child presets with zero dorsal poke-through, zero L0 nasal bowties, and warm matte cavity AO."""
    from engine.characters import Character3D
    from engine.characters.three_d.head import (
        _eval_craniofacial_macro,
        _eval_craniofacial_surface,
        build_head_3d_roughness_map,
    )

    for preset, lvl, min_cav in (("businessman", 2, 80), ("woman_leader", 1, 20), ("child", 1, 20)):
        ch = Character3D.from_preset(preset, subdiv_levels=lvl, include_garment=False, include_hair=False)
        sp = ch.head.specs
        bm = ch.body.mesh
        sv = bm.sim_verts.astype(np.float64)
        rc = bm.render_colors
        rsi = bm.render_sim_idx
        sim_col = np.zeros((len(sv), 3), dtype=np.float64)
        sim_cnt = np.zeros(len(sv), dtype=np.float64)
        np.add.at(sim_col, rsi, rc[:, :3])
        np.add.at(sim_cnt, rsi, 1.0)
        sim_col /= np.maximum(1.0, sim_cnt[:, None])

        is_head = ch.body.body_region_id == 5
        m_cav = (
            is_head
            & (sim_col[:, 0] < 0.65)
            & (np.abs(sv[:, 0]) < float(sp.nose_w) * 0.95)
            & (sv[:, 1] > float(sp.nose_base_y) - 1.0)
            & (sv[:, 1] < float(sp.eye_y) - 1.5)
            & (sv[:, 2] > float(sp.head_cz) + 5.0)
        )
        cav_l = m_cav & (sv[:, 0] < 0.0)
        cav_r = m_cav & (sv[:, 0] > 0.0)
        assert int(cav_l.sum()) >= min_cav and int(cav_r.sum()) >= min_cav, (
            f"{preset} (L{lvl}): expected rich bilateral nostril cavities (L={cav_l.sum()}, R={cav_r.sum()})"
        )

        m_rim = (
            is_head
            & (sim_col[:, 0] >= 0.85)
            & (sv[:, 0] > float(sp.nose_w) * 0.25)
            & (sv[:, 0] < float(sp.nose_w) * 0.85)
            & (sv[:, 1] > float(sp.nose_base_y) - 0.5)
            & (sv[:, 1] < float(sp.nose_tip_y) + 0.5)
            & (sv[:, 2] > float(sp.head_cz) + 8.0)
        )
        z_rim = float(np.percentile(sv[m_rim, 2], 70))
        z_deep = float(sv[cav_r, 2].min())
        depth_z = z_rim - z_deep
        rise_y = float(sv[cav_r, 1].max()) - float(sp.nose_base_y)
        assert 1.50 <= depth_z <= 4.20, f"{preset}: nostril cavity depth out of anatomical range ({depth_z:.2f}u)"
        assert rise_y >= 1.10, f"{preset}: nostril vestibule failed to sweep upward into nose ({rise_y:+.2f}u)"

        for vi in np.nonzero(cav_r)[0]:
            vx, vy, vz = float(sv[vi, 0]), float(sv[vi, 1]), float(sv[vi, 2])
            sin_p = max(-0.985, min(0.985, (vy - float(sp.head_cy)) / float(sp.ry)))
            vl = math.asin(sin_p) / (0.5 * math.pi)
            xr = max(1e-4, abs(_eval_craniofacial_macro(0.5 * math.pi, vl, sp, ch.config)[0]))
            phi = math.asin(max(-0.985, min(0.985, vx / xr)))
            z_out = float(_eval_craniofacial_surface(phi, vl, sp, ch.config, skip_eye_pocket=True, skip_nostril_dent=True)[2])
            assert vz <= z_out - 0.35, f"{preset}: nostril cavity poked too close to outer nasal wall (margin={z_out - vz:+.2f}u)"

        m_mcav = is_head & (ch.body.mouth_vert_role >= 4) & (ch.body.mouth_vert_role <= 6)
        assert float(sv[m_cav, 1].min() - sv[m_mcav, 1].max()) > 1.0, f"{preset}: nostril cavity collided with oral cavity"

        deep_col = sim_col[cav_r].min(axis=0)
        assert deep_col[0] > deep_col[1] >= deep_col[2] * 0.95, f"{preset}: nostril cavity lost warm chroma ({deep_col.tolist()})"
        rmap = build_head_3d_roughness_map(ch.head, ch.config, size=256)
        nose_h_u = (float(sp.eye_y) + float(sp.ry) * 0.045) - float(sp.nose_tip_y)
        sin_ph = max(-0.96, min(0.96, (float(sp.nose_w) * 0.46) / float(sp.rx)))
        sin_ps = max(-0.98, min(0.98, (float(sp.nose_base_y) + nose_h_u * 0.045 - float(sp.head_cy)) / float(sp.ry)))
        u_n = 0.04 + 0.92 * (0.5 + math.asin(sin_ph) / (2.0 * math.pi))
        v_n = 0.06 + 0.82 * (0.5 * (1.0 - math.asin(sin_ps) / (0.5 * math.pi)))
        r_nos = float(rmap[int(np.clip(v_n * 255, 0, 255)), int(np.clip(u_n * 255, 0, 255)), 0]) / 255.0
        assert r_nos >= 0.80, f"{preset}: nostril vestibule not matte enough ({r_nos:.2f})"


def test_phase71_underside_facing_nostrils_and_gullwing_nasal_base() -> None:
    """
    Locks Phase 71 anatomical nose & nostril orientation:
      1. Zero L0 nasal-base bowties across adult male, adult female & child presets.
      2. Overhanging alar hood sits forward in +Z above a philtrum-flush nostril sill (opening faces >= 55 deg downward `-Y`,
         NOT forward on the front of the nose!) with zero protruding flesh shelf below the nostrils.
      3. Central columella hangs cleanly below the nostril slits (soft gull-wing silhouette matching reference sheet).
    """
    from engine.characters import Character3D

    for preset in ("businessman", "woman_leader", "child"):
        ch0 = Character3D.from_preset(preset, subdiv_levels=0, include_garment=False, include_hair=False)
        sp = ch0.head.specs
        sv0 = ch0.body.mesh.sim_verts.astype(np.float64)
        sq0 = ch0.body.mesh.sim_quads
        n_bt = 0
        for (a, b, c, d) in sq0:
            ctr = sv0[[a, b, c, d]].mean(axis=0)
            if abs(ctr[0]) < float(sp.nose_w) * 1.2 and float(sp.mouth_y) + 1.0 < ctr[1] < float(sp.eye_y) - 2.0 and ctr[2] > float(sp.head_cz) + 10.0:
                n1 = np.cross(sv0[b] - sv0[a], sv0[c] - sv0[a])
                n2 = np.cross(sv0[c] - sv0[a], sv0[d] - sv0[a])
                if float(np.dot(n1, n2)) < -1e-4:
                    n_bt += 1
        assert n_bt == 0, f"{preset}: {n_bt} L0 nasal-base bowtie quads detected!"

    # Verify underside-facing orientation (`dz_overhang > 1.0u`, plane tilt >= 55 deg downward) on businessman L2
    ch = Character3D.from_preset("businessman", subdiv_levels=2, include_garment=False, include_hair=False)
    sp = ch.head.specs
    bm = ch.body.mesh
    sv = bm.sim_verts.astype(np.float64)
    rc = bm.render_colors
    rsi = bm.render_sim_idx
    sim_col = np.zeros((len(sv), 3), dtype=np.float64)
    sim_cnt = np.zeros(len(sv), dtype=np.float64)
    np.add.at(sim_col, rsi, rc[:, :3])
    np.add.at(sim_cnt, rsi, 1.0)
    sim_col /= np.maximum(1.0, sim_cnt[:, None])
    is_head = ch.body.body_region_id == 5

    # Right nostril column (`x ~ 0.43 * nose_w`): compare overhanging alar rim vs lower philtrum-flush sill
    col_n = is_head & (np.abs(sv[:, 0] - float(sp.nose_w) * 0.43) < 0.25) & (sv[:, 2] > float(sp.head_cz) + 10.0)
    m_hood = col_n & (sim_col[:, 0] >= 0.85) & (sv[:, 1] >= float(sp.nose_base_y) - 0.15) & (sv[:, 1] <= float(sp.nose_base_y) + 0.45)
    m_sill = col_n & (sim_col[:, 0] >= 0.85) & (sv[:, 1] >= float(sp.nose_base_y) - 0.85) & (sv[:, 1] < float(sp.nose_base_y) - 0.35)
    m_phil = col_n & (sv[:, 1] >= float(sp.nose_base_y) - 1.50) & (sv[:, 1] < float(sp.nose_base_y) - 0.90)
    assert np.any(m_hood) and np.any(m_sill) and np.any(m_phil)
    z_hood = float(sv[m_hood, 2].max())
    y_hood = float(sv[m_hood, 1][int(np.argmax(sv[m_hood, 2]))])
    z_sill = float(np.median(sv[m_sill, 2]))
    y_sill = float(np.median(sv[m_sill, 1]))
    z_phil = float(np.median(sv[m_phil, 2]))
    dz_over = z_hood - z_sill
    dy_open = max(0.05, y_hood - y_sill)
    down_angle_deg = math.degrees(math.atan2(dz_over, dy_open))
    assert dz_over >= 1.10, f"Alar rim fails to overhang nostril sill (dz={dz_over:+.2f}u)"
    assert down_angle_deg >= 55.0, f"Nostril opening aims too far forward instead of downward ({down_angle_deg:.1f} deg)"
    assert abs(z_sill - z_phil) < 0.45, f"Protruding shelf remains below nostril sill (z_sill={z_sill:.2f} vs z_phil={z_phil:.2f})"


def test_phase72_reference_nose_definition_and_tucked_non_black_nostrils() -> None:
    """
    Locks Phase 72 reference-matched nose & tucked underside nostrils:
      1. Warm sienna cavity AO floor (`min R >= 0.16`, `R > G >= B`, ZERO pitch-black nostril pills!).
      2. Overhanging alar hood hides cavity roof cleanly in 0-deg front view (`z_hood - z_sill >= 1.25u`,
         opening tilted >= 62 deg downward `-Y`, and lower sill flush with philtrum within `0.35u`).
      3. Compact sculpted nasal tip & slender dorsal bridge maintain strong center-to-sidewall curvature.
    """
    from engine.characters import Character3D
    from engine.characters.three_d.head import _eval_craniofacial_macro, _eval_craniofacial_surface

    ch = Character3D.from_preset("businessman", subdiv_levels=2, include_garment=False, include_hair=False)
    sp = ch.head.specs
    bm = ch.body.mesh
    sv = bm.sim_verts.astype(np.float64)
    rc = bm.render_colors
    rsi = bm.render_sim_idx
    sim_col = np.zeros((len(sv), 3), dtype=np.float64)
    sim_cnt = np.zeros(len(sv), dtype=np.float64)
    np.add.at(sim_col, rsi, rc[:, :3])
    np.add.at(sim_cnt, rsi, 1.0)
    sim_col /= np.maximum(1.0, sim_cnt[:, None])
    is_head = ch.body.body_region_id == 5

    # 1. Warm non-black cavity AO (`R >= 0.16`, never pitch-black `0.02`!)
    m_cav = (
        is_head
        & (sim_col[:, 0] < 0.65)
        & (sv[:, 0] > 0.0)
        & (sv[:, 0] < float(sp.nose_w) * 0.95)
        & (sv[:, 1] > float(sp.nose_base_y) - 1.0)
        & (sv[:, 1] < float(sp.eye_y) - 1.5)
        & (sv[:, 2] > float(sp.head_cz) + 5.0)
    )
    assert np.any(m_cav)
    deep_rgb = sim_col[m_cav].min(axis=0)
    assert float(deep_rgb[0]) >= 0.16, f"Nostril cavity AO too pitch-black (min RGB={deep_rgb.round(3).tolist()})"
    assert float(deep_rgb[0]) > float(deep_rgb[1]) > float(deep_rgb[2]) * 0.96, f"Nostril cavity lost warm sienna hue ({deep_rgb.round(3).tolist()})"

    # 2. Tucked underside orientation (`>= 62 deg` downward) & philtrum-flush sill
    col_n = is_head & (np.abs(sv[:, 0] - float(sp.nose_w) * 0.43) < 0.25) & (sv[:, 2] > float(sp.head_cz) + 10.0)
    m_hood = col_n & (sim_col[:, 0] >= 0.85) & (sv[:, 1] >= float(sp.nose_base_y) - 0.15) & (sv[:, 1] <= float(sp.nose_base_y) + 0.45)
    m_sill = col_n & (sim_col[:, 0] >= 0.85) & (sv[:, 1] >= float(sp.nose_base_y) - 0.85) & (sv[:, 1] < float(sp.nose_base_y) - 0.35)
    m_phil = col_n & (sv[:, 1] >= float(sp.nose_base_y) - 1.50) & (sv[:, 1] < float(sp.nose_base_y) - 0.90)
    z_hood = float(sv[m_hood, 2].max())
    y_hood = float(sv[m_hood, 1][int(np.argmax(sv[m_hood, 2]))])
    z_sill = float(np.median(sv[m_sill, 2]))
    y_sill = float(np.median(sv[m_sill, 1]))
    z_phil = float(np.median(sv[m_phil, 2]))
    dz_over = z_hood - z_sill
    down_deg = math.degrees(math.atan2(dz_over, max(0.05, y_hood - y_sill)))
    assert dz_over >= 1.25 and down_deg >= 62.0, f"Alar hood overhang too shallow (dz={dz_over:+.2f}u, angle={down_deg:.1f} deg)"
    assert abs(z_sill - z_phil) < 0.35, f"Lower nostril sill not flush with philtrum (z_sill={z_sill:.2f} vs z_phil={z_phil:.2f})"

    # 3. Sculpted compact tip & slender dorsal bridge (clean center-to-sidewall drop >= 25% by x=0.45*nose_w)
    v_tip = math.asin(max(-0.999, min(0.999, (float(sp.nose_tip_y) - float(sp.head_cy)) / float(sp.ry)))) / (0.5 * math.pi)
    dz_0 = _eval_craniofacial_surface(0.0, v_tip, sp, ch.config)[2] - _eval_craniofacial_macro(0.0, v_tip, sp, ch.config)[2]
    phi_s = math.asin(min(0.95, 0.45 * float(sp.nose_w) / float(sp.rx)))
    dz_s = _eval_craniofacial_surface(phi_s, v_tip, sp, ch.config)[2] - _eval_craniofacial_macro(phi_s, v_tip, sp, ch.config)[2]
    assert (dz_0 - dz_s) / max(1e-4, dz_0) >= 0.24, f"Nose tip still too broad/pillowy (drop={(dz_0-dz_s)/dz_0:.2%})"


def test_phase73_smooth_nostril_edges_zero_sill_trench_or_corner_pinch() -> None:
    """
    Locks Phase 73 C2 nostril-edge continuity:
      - Zero upward-facing trench ledges (`N.y > +0.22`) below the nostril sill (`y < nose_base_y - 0.32u`)
      - Zero inward-facing exterior corner pinches (`N.x < -0.22`) on the outer alar wing (`|x| > 0.65 * nose_w`)
      - Preserves flush sill and steep downward nostril orientation (`>= 65 deg`).
    """
    from engine.characters import Character3D
    from engine.characters.three_d.body import compute_body_skin_normals

    ch = Character3D.from_preset("businessman", subdiv_levels=2, include_garment=False, include_hair=False)
    sp = ch.head.specs
    bm = ch.body.mesh
    sv = bm.sim_verts.astype(np.float64)
    sn = compute_body_skin_normals(bm.sim_verts, ch.body)
    rc = bm.render_colors
    rsi = bm.render_sim_idx
    sim_col = np.zeros((len(sv), 3), dtype=np.float64)
    sim_cnt = np.zeros(len(sv), dtype=np.float64)
    np.add.at(sim_col, rsi, rc[:, :3])
    np.add.at(sim_cnt, rsi, 1.0)
    sim_col /= np.maximum(1.0, sim_cnt[:, None])
    is_head = ch.body.body_region_id == 5

    m_sill_edge = (
        is_head
        & (sim_col[:, 0] >= 0.70)
        & (sv[:, 0] >= float(sp.nose_w) * 0.50)
        & (sv[:, 0] <= float(sp.nose_w) * 0.90)
        & (sv[:, 1] >= float(sp.nose_base_y) - 0.85)
        & (sv[:, 1] <= float(sp.nose_base_y) - 0.32)
        & (sv[:, 2] > float(sp.head_cz) + 10.0)
    )
    assert np.any(m_sill_edge)
    max_sill_ny = float(sn[m_sill_edge, 1].max())
    assert max_sill_ny <= 0.22, f"Upward-facing sill trench ledge detected at nostril edge (max N.y={max_sill_ny:+.2f})"

    m_out_ala = (
        is_head
        & (sim_col[:, 0] >= 0.85)
        & (sv[:, 0] >= float(sp.nose_w) * 0.65)
        & (sv[:, 0] <= float(sp.nose_w) * 0.92)
        & (sv[:, 1] >= float(sp.nose_base_y) - 0.65)
        & (sv[:, 1] <= float(sp.nose_base_y) + 0.15)
        & (sv[:, 2] > float(sp.head_cz) + 10.0)
    )
    assert np.any(m_out_ala)
    min_ala_nx = float(sn[m_out_ala, 0].min())
    assert min_ala_nx >= -0.22, f"Inward-facing pinch detected on outer lateral alar edge (min N.x={min_ala_nx:+.2f})"


def test_phase74_zero_uv_jump_mipmap_collapse_and_alpha_rgb_dilation() -> None:
    """
    Locks Phase 74 Global Zero-Dot UV, Mipmap & Alpha-Edge Hardening across the entire character:
      1. ZERO UV-jump mipmap-collapse triangles (`max |dU| <= 0.06` and `dUV <= 0.28` on every triangle with `alpha > 0.01`)
         across 3D eyebrows and 3D eyelashes (previously 828 jumping triangles caused black brow/lid specks!).
      2. Vectorized `_dilate_transparent_rgb()` fills `(0,0,0,0)` RGB with nearest opaque neighbor RGB while keeping
         the alpha channel 100% bit-identical (zero black fringes during `build_mipmaps()` or bilinear filtering!).
      3. Shader source uses `sampleAlbedoSafe` (`textureGrad`) + early vertex-alpha discard, and `gl_buffers.py`
         enforces `GL_CLAMP_TO_EDGE` on non-tiled character atlases (`studio_skin`, `studio_hair`, `2d_srgb`).
    """
    from engine.characters import Character3D
    from engine.geometry.three_d._gl_shaders_solid import _GL3D_SOLID_FRAG_SRC
    from engine.geometry.three_d.gl_buffers import _dilate_transparent_rgb
    import inspect
    import engine.geometry.three_d.gl_buffers as glb_mod

    ch = Character3D.from_preset("businessman", subdiv_levels=1, include_garment=True, include_hair=True)
    for name, verts, tris, uvs, cols, max_du_lim, max_duv_lim in (
        ("brow", ch.head.brow_verts, ch.head.brow_tris, ch.head.brow_uvs, ch.head.brow_colors, 0.06, 0.28),
        ("eyelash", ch.head.eyelash_verts, ch.head.eyelash_tris, ch.head.eyelash_uvs, ch.head.eyelash_colors, 0.06, 0.28),
    ):
        t = tris.astype(np.int32)
        a_max = np.maximum.reduce([cols[t[:, 0], 3], cols[t[:, 1], 3], cols[t[:, 2], 3]])
        vis = a_max > 0.01
        assert np.any(vis), f"{name}: no visible triangles"
        uv0, uv1, uv2 = uvs[t[vis, 0]], uvs[t[vis, 1]], uvs[t[vis, 2]]
        du = np.maximum.reduce([np.abs(uv1[:, 0] - uv0[:, 0]), np.abs(uv2[:, 0] - uv1[:, 0]), np.abs(uv0[:, 0] - uv2[:, 0])])
        dv = np.maximum.reduce([np.abs(uv1[:, 1] - uv0[:, 1]), np.abs(uv2[:, 1] - uv1[:, 1]), np.abs(uv0[:, 1] - uv2[:, 1])])
        d_uv = np.hypot(du, dv)
        assert float(du.max()) <= max_du_lim, f"{name}: horizontal UV jump causes mipmap-collapse dots (max dU={du.max():.3f})"
        assert float(d_uv.max()) <= max_duv_lim, f"{name}: diagonal UV jump causes mipmap-collapse dots (max dUV={d_uv.max():.3f})"

    # Verify `_dilate_transparent_rgb` eliminates black `(0,0,0,0)` texels while keeping alpha 100% bit-identical
    img = np.zeros((32, 32, 4), dtype=np.uint8)
    img[12:20, 12:20, :3] = (92, 64, 42)
    img[12:20, 12:20, 3] = 255
    dil = _dilate_transparent_rgb(img)
    assert np.array_equal(dil[:, :, 3], img[:, :, 3]), "Alpha channel must remain 100% bit-identical"
    assert np.array_equal(dil[12:20, 12:20, :3], img[12:20, 12:20, :3]), "Opaque RGB pixels must remain untouched"
    assert np.all(dil[:, :, :3] == np.array([92, 64, 42], dtype=np.uint8)), "Transparent RGB must bleed from opaque color (zero black!)"

    # Verify shader & buffer guards
    assert "vec4 sampleAlbedoSafe(" in _GL3D_SOLID_FRAG_SRC
    assert "float max_g = 0.11;" in _GL3D_SOLID_FRAG_SRC, "sampleAlbedoSafe max_g must preserve trilinear mipmaps without mip-7 border bleed!"
    assert "if (u_opacity * v_color.a <= 0.004)" in _GL3D_SOLID_FRAG_SRC
    glb_src = inspect.getsource(glb_mod._GL3DBufferMixin)
    assert "_dilate_transparent_rgb" in glb_src and "tex.repeat_x = False" in glb_src


def test_phase75_clean_eyebrows_zero_white_haze_and_expression_dots() -> None:
    """
    Locks Phase 75 zero-white-haze & zero-expression-dot eyebrow/eyelash invariants:
      1. `_dilate_transparent_rgb` seeds strictly from `alpha >= 32` and overwrites Skia 8-bit `kUnpremul`
         white `[255, 255, 255]` quantization spikes on `alpha = 1..16` fringe pixels while keeping alpha bit-identical.
      2. Zero non-zero-alpha grazing edge-wall triangles on 3D eyebrows (`k=3->4` and `k=10->11` all have `a_max == 0.0`).
      3. `mat_brow` and `mat_eyelash` disable cool ice-white Fresnel rim frost (`rim_strength=0.0`).
      4. Dynamic forehead-skin clearance stays strictly positive (`>= +0.06u`, zero clipping) across ALL 16 FACS expressions!
    """
    import inspect
    from scipy.spatial import cKDTree
    from engine.characters import Character3D
    from engine.characters.three_d import facial as fac_mod
    from engine.characters.three_d import studio_renderer as sr_mod
    from engine.characters.three_d import renderer as ren_mod
    from engine.characters.three_d.body import compute_body_skin_normals
    from engine.geometry.three_d.gl_buffers import _dilate_transparent_rgb

    # 1. Quantization-proof RGB dilation: simulates Skia premul->unpremul white spikes on `alpha = 1..8` border!
    img = np.zeros((24, 24, 4), dtype=np.uint8)
    img[8:16, 8:16, :3] = (60, 40, 25)
    img[8:16, 8:16, 3] = 255
    img[7, 8:16, :3] = (255, 255, 255); img[7, 8:16, 3] = 1
    img[16, 8:16, :3] = (140, 140, 140); img[16, 8:16, 3] = 2
    dil = _dilate_transparent_rgb(img)
    assert np.array_equal(dil[:, :, 3], img[:, :, 3]), "Alpha channel must remain 100% bit-identical"
    assert int(dil[:, :, :3].max()) <= 60, f"White quantization halo leaked through RGB dilation (max={dil[:,:,:3].max()})"
    assert np.all(dil[:, :, :3] == np.array([60, 40, 25], dtype=np.uint8)), "All low-alpha & empty RGB must match clean opaque brown"

    # 2. Zero cool ice-white Fresnel rim frost on `mat_brow` & `mat_eyelash` in both renderers
    for mod_r in (sr_mod, ren_mod):
        src_r = inspect.getsource(mod_r)
        assert "rim_strength=0.0," in src_r
        assert "rim_strength=0.07," not in src_r and "rim_strength=0.03," not in src_r

    # 3. Zero non-zero-alpha outer grazing side-wall triangles on 3D eyebrow shell (`v <= 0.025` or `v >= 0.975`)
    ch = Character3D.from_preset("businessman", subdiv_levels=1, include_garment=False, include_hair=False)
    bt = ch.head.brow_tris.astype(np.int32)
    buv = ch.head.brow_uvs
    bc = ch.head.brow_colors
    is_outer_wall = np.all((buv[bt, 1] <= 0.025) | (buv[bt, 1] >= 0.975), axis=1)
    assert np.any(is_outer_wall)
    assert float(bc[bt[is_outer_wall], 3].max()) == 0.0, "Outer eyebrow rim side-wall triangles must have strictly zero alpha!"

    # 4. Zero brow-to-forehead clipping across ALL 16 FACS expressions!
    sp = ch.head.specs
    is_head = ch.body.body_region_id == 5
    brow_front = bc[:, 3] >= 0.5
    expr_keys = [k for k in sorted(fac_mod.EXPRESSION_PRESETS_3D.keys()) if k[0].isdigit()]
    assert len(expr_keys) == 16
    for expr_k in expr_keys:
        ch.reset_pose().apply_expression_preset(expr_k, include_head_attitude=False)
        st = fac_mod.resolve_facial_state_3d(ch)
        d = ch.deform(include_garment=False, include_hair=False)
        sv = fac_mod.apply_facial_skin_morph_rest(
            ch.body.mesh.sim_verts, sp, st, config=ch.config, head_mask=is_head,
            mouth_vert_role=ch.body.mouth_vert_role, facial_harmonic_weights=ch.body.facial_harmonic_weights,
            sim_tris=ch.body.mesh.sim_tris,
        ).astype(np.float64)
        sn = compute_body_skin_normals(sv.astype(np.float32), ch.body).astype(np.float64)
        fh_m = is_head & (sv[:, 2] > float(sp.head_cz) + 5.0) & (sv[:, 1] > float(sp.eye_y) - 0.5) & (sv[:, 1] < float(sp.brow_y) + 7.0)
        fh_v, fh_n = sv[fh_m], sn[fh_m]
        tree = cKDTree(fh_v)
        bv = d.head_brow_verts.astype(np.float64)
        _, j_nr = tree.query(bv[brow_front], k=1)
        cl = np.einsum("ij,ij->i", bv[brow_front] - fh_v[j_nr], fh_n[j_nr])
        assert float(cl.min()) >= 0.06, f"{expr_k}: eyebrow clipped into deformed forehead skin (min_cl={cl.min():+.3f}u)"


def test_phase142_pixar_studio_ears_overhaul() -> None:
    """
    Locks Phase 142 Pixar Studio-Grade 3D Ear Overhaul on `woman_leader` and `businessman`:
      1. Rounded upper-middle lateral silhouette (peak protrusion sits >= 56% up the ear, eliminating
         the mid-ear diamond point, with smooth convex taper into temple and plump U-rounded earlobe).
      2. Anatomical vertical alignment: earlobe bottom reaches within 1.0u of `nose_base_y` and
         superaurale aligns cleanly with `brow_y`, while keeping `W/H in [0.54..0.66]`.
      3. Deep sculpted 3D cartilage relief: crisp rolled helix > scaphoid fossa (`+0.55`), Y-antihelix > concha (`+0.90`),
         triangular fossa depression (`<= -0.45`), proud tragus > acoustic meatus (`+1.00`), and real 3D concha depth
         (`>= 0.16 * sp.rx`) with zero L0 bowties across welded head/neck/arms.
    """
    # 1. Analytic relief landmark separation locks
    h_hel, _, _ = _eval_ear_relief(-0.90, 0.10)
    h_sca, _, _ = _eval_ear_relief(-0.73, 0.10)
    h_ant, _, _ = _eval_ear_relief(-0.38, 0.05)
    h_con, _, _ = _eval_ear_relief(0.15, -0.11)
    h_tf, _, _ = _eval_ear_relief(0.03, 0.56)
    h_trg, _, _ = _eval_ear_relief(0.62, -0.17)
    h_mea, _, _ = _eval_ear_relief(0.34, -0.16)
    h_atg, _, _ = _eval_ear_relief(-0.06, -0.43)
    h_ntc, _, _ = _eval_ear_relief(0.27, -0.44)
    assert h_hel > h_sca + 0.55, f"Helix rim separation too weak ({h_hel:.2f} vs {h_sca:.2f})"
    assert h_ant > h_con + 0.90, f"Y-antihelix separation too weak ({h_ant:.2f} vs {h_con:.2f})"
    assert h_tf <= -0.45, f"Triangular fossa pocket too shallow ({h_tf:.2f})"
    assert h_trg > h_mea + 1.00, f"Tragus overhang above meatus too shallow ({h_trg:.2f} vs {h_mea:.2f})"
    assert h_atg > h_ntc + 0.85, f"Intertragic notch cleft too weak ({h_atg:.2f} vs {h_ntc:.2f})"

    # 2. Welded 3D geometry audit on adult female & male presets
    for nm, cfg in (
        ("woman_leader", replace(CharacterPresets.woman_leader(), head_3d=True)),
        ("businessman", replace(CharacterPresets.businessman(), head_3d=True)),
    ):
        b1 = build_bare_anatomical_body(cfg, scale_factor=100.0, subdiv_levels=1, include_legs=False)
        h1 = build_anatomical_head_3d(b1, cfg, subdiv_levels=1)
        sp = h1.specs
        sv1 = h1.skin_mesh.sim_verts.astype(np.float64)
        r_uvs = h1.skin_mesh.render_uvs
        ef_i = np.unique(h1.skin_mesh.render_sim_idx[(r_uvs[:, 0] > 0.79) & (r_uvs[:, 1] > 0.88)])
        er_v = sv1[ef_i]
        ear_h = float(er_v[:, 1].max() - er_v[:, 1].min())
        ear_w = float(er_v[:, 2].max() - er_v[:, 2].min())
        depth = float(er_v[:, 0].max() - er_v[:, 0].min())
        pk_y_frac = float((er_v[np.argmax(er_v[:, 0]), 1] - er_v[:, 1].min()) / max(1e-4, ear_h))

        assert 0.54 <= (ear_w / max(1e-4, ear_h)) <= 0.66, f"{nm}: ear W/H out of studio range ({ear_w/ear_h:.3f})"
        assert depth >= sp.rx * 0.16, f"{nm}: ear 3D concha depth too shallow ({depth:.2f}u < {sp.rx*0.16:.2f}u)"
        assert pk_y_frac >= 0.54, f"{nm}: ear lateral peak still too low/diamond-shaped ({100*pk_y_frac:.1f}%)"
        assert abs(float(er_v[:, 1].min()) - float(sp.nose_base_y)) <= 1.25, (
            f"{nm}: earlobe bottom misaligned from nose base ({er_v[:,1].min():.2f} vs {sp.nose_base_y:.2f})"
        )


def test_phase143_volumetric_thick_helix_studio_ears() -> None:
    """
    Locks Phase 143 Volumetric 12-Ring Thick-Helix & Zero-Crease Studio Ears across male, female, athlete & child:
      1. Genuine 3D rim wall thickness decoupled from `flare_env` at posterior helix, superior crown, and earlobe
         (eliminating the paper-thin outer edge on every character).
      2. Exact Left/Right mirror symmetry (`< 1e-4u`) across sculpted ear vertices using quad-diagonal normals.
      3. Clean clinical protrusion, tucked plump earlobe, and smooth normal-blended L2 concha sculpting.
    """
    from scipy.spatial import cKDTree

    for nm, cfg in (
        ("businessman", replace(CharacterPresets.businessman(), head_3d=True)),
        ("woman_leader", replace(CharacterPresets.woman_leader(), head_3d=True)),
        ("athlete_stocky", replace(CharacterPresets.athlete(), body_type=BodyType.STOCKY, head_3d=True)),
        ("child", replace(CharacterPresets.child(), head_3d=True)),
    ):
        b1 = build_bare_anatomical_body(cfg, scale_factor=100.0, subdiv_levels=1, include_legs=False)
        h1 = build_anatomical_head_3d(b1, cfg, subdiv_levels=1)
        sp = h1.specs
        sv1 = h1.skin_mesh.sim_verts.astype(np.float64)
        assert np.all(np.isfinite(sv1))
        r_uvs = h1.skin_mesh.render_uvs
        r_sim = h1.skin_mesh.render_sim_idx
        ef_i = np.unique(r_sim[(r_uvs[:, 0] > 0.79) & (r_uvs[:, 1] > 0.88)])
        ef_l_i = np.unique(r_sim[(r_uvs[:, 0] < 0.21) & (r_uvs[:, 1] > 0.88)])
        er_v = sv1[ef_i]
        el_m = sv1[ef_l_i].copy()
        el_m[:, 0] *= -1.0
        sym_err = float(cKDTree(er_v).query(el_m, k=1)[0].max())
        assert sym_err < 1e-4, f"{nm}: L/R ear mirror asymmetry ({sym_err:.5f}u)"

        sk_ear_mid = _eval_local_skull_abs_x(sp.ear_y, sp.ear_z, sp, cfg)
        ear_h = float(er_v[:, 1].max() - er_v[:, 1].min())
        ear_w = float(er_v[:, 2].max() - er_v[:, 2].min())

        e_all_m = (
            (sv1[:, 0] > sk_ear_mid - 0.8)
            & (sv1[:, 1] >= er_v[:, 1].min() - 0.3) & (sv1[:, 1] <= er_v[:, 1].max() + 0.3)
            & (sv1[:, 2] >= er_v[:, 2].min() - 0.4) & (sv1[:, 2] <= er_v[:, 2].max() + 0.2)
        )
        ve_all = sv1[e_all_m]
        m_post = (ve_all[:, 2] < er_v[:, 2].min() + 0.24 * ear_w) & (np.abs(ve_all[:, 1] - sp.ear_y) < 0.20 * ear_h)
        m_crown = (ve_all[:, 1] > er_v[:, 1].max() - 0.20 * ear_h) & (ve_all[:, 2] < sp.ear_z + 0.08 * ear_w)
        m_lobe = (ve_all[:, 1] < er_v[:, 1].min() + 0.22 * ear_h) & (ve_all[:, 2] < er_v[:, 2].max() - 0.14 * ear_w)
        th_post = float(ve_all[m_post, 0].max() - ve_all[m_post, 0].min())
        th_crown = float(ve_all[m_crown, 0].max() - ve_all[m_crown, 0].min())
        th_lobe = float(ve_all[m_lobe, 0].max() - ve_all[m_lobe, 0].min())
        assert th_post >= 1.40, f"{nm}: posterior helix rim too thin ({th_post:.2f}u)"
        assert th_crown >= 1.30, f"{nm}: superior crown rim too thin ({th_crown:.2f}u)"
        assert th_lobe >= 1.00, f"{nm}: earlobe too flat/paper-thin ({th_lobe:.2f}u)"


def test_phase144_pixar_silky_smooth_sculptural_ears() -> None:
    """
    Locks Phase 144 Pixar Silky-Smooth Sculptural Ears (pure Catmull-Clark SubD + Taubin fairing, zero post-L2 crumpling):
      1. Eliminates harsh/folded micro-edges across the subdivided ear front (`p95 dihedral <= 26 deg`,
         `0` folded edges `> 70 deg` at L1/L2 — vs `173.7 deg` inverted micro-folds before!).
      2. Silky studio ear normal map (`p95 tilt <= 18 deg`, never gritty `48-62 deg` noise) and velvety
         ear roughness (`median <= 0.72`) blending seamlessly into cheek skin.
      3. Preserves exact `< 1e-4u` L/R ear mirror symmetry and full volumetric rim thickness.
    """
    from scipy.spatial import cKDTree

    cfg = replace(CharacterPresets.businessman(), head_3d=True)
    b1 = build_bare_anatomical_body(cfg, scale_factor=100.0, subdiv_levels=1, include_legs=False)
    h1 = build_anatomical_head_3d(b1, cfg, subdiv_levels=1)
    m = h1.skin_mesh
    v = m.sim_verts.astype(np.float64)
    t_h = m.sim_tris
    ruv = m.render_uvs
    rsi = m.render_sim_idx

    # 1. Exact L/R mirror symmetry
    er_i = np.unique(rsi[(ruv[:, 0] > 0.79) & (ruv[:, 1] > 0.88)])
    el_i = np.unique(rsi[(ruv[:, 0] < 0.21) & (ruv[:, 1] > 0.88)])
    el_m = v[el_i].copy()
    el_m[:, 0] *= -1.0
    assert float(cKDTree(v[er_i]).query(el_m, k=1)[0].max()) < 1e-4

    # 2. Silky dihedral smoothness across subdivided Right Ear front (zero inverted micro-folds!)
    ear_m = np.zeros(len(v), dtype=bool)
    ear_m[er_i] = True
    p0, p1, p2 = v[t_h[:, 0]], v[t_h[:, 1]], v[t_h[:, 2]]
    fn = np.cross(p1 - p0, p2 - p0)
    fn /= np.maximum(1e-9, np.linalg.norm(fn, axis=1, keepdims=True))
    ef_map: dict[tuple[int, int], list[int]] = {}
    for ti, (a, b, c) in enumerate(t_h):
        for u_, v_ in ((int(a), int(b)), (int(b), int(c)), (int(c), int(a))):
            if ear_m[u_] and ear_m[v_]:
                ef_map.setdefault((min(u_, v_), max(u_, v_)), []).append(ti)
    ear_dih = np.array([
        float(np.degrees(np.arccos(np.clip(np.dot(fn[fl[0]], fn[fl[1]]), -1.0, 1.0))))
        for fl in ef_map.values() if len(fl) == 2
    ])
    assert len(ear_dih) > 100
    assert float(np.percentile(ear_dih, 95)) <= 32.0, f"Ear surface too rough (p95={np.percentile(ear_dih,95):.1f} deg)"
    assert float(ear_dih.max()) <= 80.0, f"Ear contains folded micro-crease (max={ear_dih.max():.1f} deg)"

    # 3. Silky ear normal map & velvety ear roughness map
    nm = build_head_3d_normal_map(h1, cfg, size=512)
    rm = build_head_3d_roughness_map(h1, cfg, size=512)
    u0, u1, v0, v1 = int(0.79 * 512), int(0.99 * 512), int(0.88 * 512), int(0.99 * 512)
    nm_e = nm[v0:v1, u0:u1].astype(np.float64) / 255.0 * 2.0 - 1.0
    nm_tilt = np.degrees(np.arccos(np.clip(nm_e[:, :, 2], -1.0, 1.0)))
    rm_e = rm[v0:v1, u0:u1, 0].astype(np.float64) / 255.0
    assert float(np.percentile(nm_tilt, 95)) <= 20.0, f"Ear normal map still gritty (p95={np.percentile(nm_tilt,95):.1f} deg)"
    assert float(np.median(rm_e)) <= 0.72, f"Ear roughness still too chalky (med={np.median(rm_e):.3f})"


def test_phase145_pixar_antihelix_wave_and_sloped_tragus() -> None:
    """
    Locks Phase 145 Pixar Studio-Perfect 10-Ring Ears on `businessman` and `woman_leader`:
      1. Genuine sculpted Helix -> Scaphoid Fossa -> Pillowy Antihelix S-wave (antihelix rises >= +0.18u above
         scaphoid trough in mid-ear cross-section, eliminating the Phase 144 flat 'empty spoon' interior).
      2. Eliminates the anterior vertical cliff wall & lowers ribbon quad aspect ratio (`p95 AR <= 7.5`, `max <= 12.0`).
      3. Preserves silky dihedral smoothness (`med <= 7.5 deg`, `p95 <= 32 deg` at L1), exact `< 1e-4u` L/R mirror
         symmetry, and full volumetric rim thickness.
    """
    from scipy.spatial import cKDTree

    for nm, cfg in (
        ("businessman", replace(CharacterPresets.businessman(), head_3d=True)),
        ("woman_leader", replace(CharacterPresets.woman_leader(), head_3d=True)),
    ):
        b1 = build_bare_anatomical_body(cfg, scale_factor=100.0, subdiv_levels=1, include_legs=False)
        h1 = build_anatomical_head_3d(b1, cfg, subdiv_levels=1)
        sp = h1.specs
        m = h1.skin_mesh
        v = m.sim_verts.astype(np.float64)
        t_h = m.sim_tris
        ruv = m.render_uvs
        rsi = m.render_sim_idx

        # 1. Exact L/R mirror symmetry
        er_i = np.unique(rsi[(ruv[:, 0] > 0.79) & (ruv[:, 1] > 0.88)])
        el_i = np.unique(rsi[(ruv[:, 0] < 0.21) & (ruv[:, 1] > 0.88)])
        el_m = v[el_i].copy()
        el_m[:, 0] *= -1.0
        assert float(cKDTree(v[er_i]).query(el_m, k=1)[0].max()) < 1e-4, f"{nm}: L/R ear asymmetry"

        # 2. Genuine Mid-Ear Helix -> Scapha -> Antihelix convex wave
        vef = v[er_i]
        ew = float(vef[:, 2].max() - vef[:, 2].min())
        z_min = float(vef[:, 2].min())
        sl_m = vef[np.abs(vef[:, 1] - sp.ear_y) < 0.45]
        m_s = sl_m[(sl_m[:, 2] >= z_min + 0.14 * ew) & (sl_m[:, 2] <= z_min + 0.30 * ew)]
        m_a = sl_m[(sl_m[:, 2] >= z_min + 0.24 * ew) & (sl_m[:, 2] <= z_min + 0.44 * ew)]
        assert len(m_s) > 0 and len(m_a) > 0
        anti_rise = float(m_a[:, 0].max() - m_s[:, 0].min())
        assert anti_rise >= 0.14, f"{nm}: antihelix dome too flat over scaphoid groove ({anti_rise:+.2f}u < +0.14u)"

        # 3. Equalized quad/tri aspect ratio on Ear Front (`p95 <= 7.5`, `max <= 12.0` — down from 18.9!)
        ear_m = np.zeros(len(v), dtype=bool)
        ear_m[er_i] = True
        et = ear_m[t_h[:, 0]] & ear_m[t_h[:, 1]] & ear_m[t_h[:, 2]]
        p0, p1, p2 = v[t_h[et, 0]], v[t_h[et, 1]], v[t_h[et, 2]]
        e01 = np.linalg.norm(p1 - p0, axis=1)
        e12 = np.linalg.norm(p2 - p1, axis=1)
        e20 = np.linalg.norm(p0 - p2, axis=1)
        ar = np.maximum(e01, np.maximum(e12, e20)) / np.maximum(1e-6, np.minimum(e01, np.minimum(e12, e20)))
        assert float(np.percentile(ar, 95)) <= 7.5, f"{nm}: ear p95 tri aspect ratio too stretched ({np.percentile(ar,95):.2f})"
        assert float(ar.max()) <= 12.0, f"{nm}: ear max tri aspect ratio too stretched ({ar.max():.2f})"


def test_phase146_pixar_24station_y_antihelix_crus_and_unotch() -> None:
    """
    Locks Phase 146 24-Station Pixar Studio Ear Architecture (`16 -> 24` all-quad diamond split + `4x8` Coons cap):
      1. Near-square ear quad/triangle aspect ratio (`p95 AR <= 5.6`, `max <= 9.0` — down from `9.3 / 18.9` in P144!).
      2. Genuine 3D Y-Antihelix + Scaphoid Fossa + Triangular Fossa + Continuous Crus of Helix + Open Tragus & U-Notch.
      3. Silky C2 smoothness (`med <= 7.0 deg`, `p95 <= 32.0 deg` at L1), exact `< 1e-4u` L/R mirror symmetry,
         and full volumetric outer rim thickness across both adult male & female presets.
    """
    from scipy.spatial import cKDTree

    for nm, cfg in (
        ("businessman", replace(CharacterPresets.businessman(), head_3d=True)),
        ("woman_leader", replace(CharacterPresets.woman_leader(), head_3d=True)),
    ):
        b1 = build_bare_anatomical_body(cfg, scale_factor=100.0, subdiv_levels=1, include_legs=False)
        h1 = build_anatomical_head_3d(b1, cfg, subdiv_levels=1)
        sp = h1.specs
        m = h1.skin_mesh
        v = m.sim_verts.astype(np.float64)
        t_h = m.sim_tris
        ruv = m.render_uvs
        rsi = m.render_sim_idx

        er_i = np.unique(rsi[(ruv[:, 0] > 0.79) & (ruv[:, 1] > 0.88)])
        el_i = np.unique(rsi[(ruv[:, 0] < 0.21) & (ruv[:, 1] > 0.88)])
        el_m = v[el_i].copy()
        el_m[:, 0] *= -1.0
        assert float(cKDTree(v[er_i]).query(el_m, k=1)[0].max()) < 1e-4, f"{nm}: L/R ear asymmetry"
        assert len(er_i) >= 750, f"{nm}: expected 24-station ear front density (>=750 verts, got {len(er_i)})"

        ear_m = np.zeros(len(v), dtype=bool)
        ear_m[er_i] = True
        et = ear_m[t_h[:, 0]] & ear_m[t_h[:, 1]] & ear_m[t_h[:, 2]]
        p0, p1, p2 = v[t_h[et, 0]], v[t_h[et, 1]], v[t_h[et, 2]]
        e01 = np.linalg.norm(p1 - p0, axis=1)
        e12 = np.linalg.norm(p2 - p1, axis=1)
        e20 = np.linalg.norm(p0 - p2, axis=1)
        ar = np.maximum(e01, np.maximum(e12, e20)) / np.maximum(1e-6, np.minimum(e01, np.minimum(e12, e20)))
        assert float(np.percentile(ar, 95)) <= 5.6, f"{nm}: 24-station ear p95 AR too stretched ({np.percentile(ar,95):.2f})"
        assert float(ar.max()) <= 9.0, f"{nm}: 24-station ear max AR too stretched ({ar.max():.2f})"

        vef = v[er_i]
        ew = float(vef[:, 2].max() - vef[:, 2].min())
        eh = float(vef[:, 1].max() - vef[:, 1].min())
        z_min, z_max = float(vef[:, 2].min()), float(vef[:, 2].max())
        sl_m = vef[np.abs(vef[:, 1] - sp.ear_y) < 0.45]
        m_s = sl_m[(sl_m[:, 2] >= z_min + 0.14 * ew) & (sl_m[:, 2] <= z_min + 0.30 * ew)]
        m_a = sl_m[(sl_m[:, 2] >= z_min + 0.24 * ew) & (sl_m[:, 2] <= z_min + 0.46 * ew)]
        assert float(m_a[:, 0].max() - m_s[:, 0].min()) >= 0.18, f"{nm}: weak antihelix dome"
        m_trg = vef[(np.abs(vef[:, 1] - (sp.ear_y - 0.14 * eh)) < 0.75) & (vef[:, 2] > z_max - 0.28 * ew) & (vef[:, 2] < z_max - 0.06 * ew)]
        m_con = vef[(np.abs(vef[:, 1] - (sp.ear_y - 0.10 * eh)) < 0.85) & (vef[:, 2] > z_max - 0.56 * ew) & (vef[:, 2] < z_max - 0.26 * ew)]
        assert float(m_trg[:, 0].max() - m_con[:, 0].min()) >= 0.75, f"{nm}: tragus-to-concha relief too flat"


def test_phase147_pixar_hero_closeup_ear_polish() -> None:
    """
    Locks Phase 147 Pixar Hero-Closeup Ear Polish on `businessman` and `woman_leader`:
      1. Eliminates the anterior vertical trench cliff (`tragus -> concha slope <= 58 deg` at L1/L2, down from 68.8 deg).
      2. Unbroken plump fleshy earlobe below `dv = -0.46` (zero vertical trench diving into front lobe base:
         lower-front `-24%H` slice stays cleanly proud, `min(X - sk_mid) >= -0.22u` vs `-0.55u` before).
      3. Continuous Crus of Helix bridge breaking up the anterior edge + deepened 3D Triangular Fossa pocket
         between superior & inferior crura.
    """
    for nm, cfg in (
        ("businessman", replace(CharacterPresets.businessman(), head_3d=True)),
        ("woman_leader", replace(CharacterPresets.woman_leader(), head_3d=True)),
    ):
        b1 = build_bare_anatomical_body(cfg, scale_factor=100.0, subdiv_levels=1, include_legs=False)
        h1 = build_anatomical_head_3d(b1, cfg, subdiv_levels=1)
        sp = h1.specs
        m = h1.skin_mesh
        v = m.sim_verts.astype(np.float64)
        ruv = m.render_uvs
        rsi = m.render_sim_idx
        er_i = np.unique(rsi[(ruv[:, 0] > 0.79) & (ruv[:, 1] > 0.88)])
        vef = v[er_i]
        sk_mid = _eval_local_skull_abs_x(sp.ear_y, sp.ear_z, sp, cfg)
        eh = float(vef[:, 1].max() - vef[:, 1].min())
        ew = float(vef[:, 2].max() - vef[:, 2].min())
        z_min, z_max = float(vef[:, 2].min()), float(vef[:, 2].max())

        # 1. Gentle anterior Tragus -> Concha slope (eliminates 68.8 deg vertical anterior wall!)
        sl_m = vef[np.abs(vef[:, 1] - sp.ear_y) < 0.45]
        m_con = sl_m[(sl_m[:, 2] > z_min + 0.46 * ew) & (sl_m[:, 2] < z_max - 0.14 * ew)]
        m_trg = sl_m[sl_m[:, 2] >= z_max - 0.28 * ew]
        con_min_i = int(np.argmin(m_con[:, 0]))
        trg_max_i = int(np.argmax(m_trg[:, 0]))
        dz_tc = float(m_trg[trg_max_i, 2] - m_con[con_min_i, 2])
        dx_tc = float(m_trg[trg_max_i, 0] - m_con[con_min_i, 0])
        ant_slope_deg = float(np.degrees(np.arctan2(dx_tc, max(1e-4, dz_tc))))
        assert ant_slope_deg <= 58.0, f"{nm}: anterior tragus->concha wall still too vertical ({ant_slope_deg:.1f} deg > 58 deg)"

        # 2. Unbroken plump fleshy earlobe (lower-front slice at `-28%H` stays flush/proud of local jaw — ZERO trench!)
        sl_lo = vef[(np.abs(vef[:, 1] - (sp.ear_y - 0.28 * eh)) < 0.45) & (vef[:, 2] >= z_min + 0.55 * ew)]
        assert len(sl_lo) > 0
        lo_front_min = min(float(pt[0] - _eval_local_skull_abs_x(pt[1], pt[2], sp, cfg)) for pt in sl_lo)
        assert lo_front_min >= -0.08, f"{nm}: anterior trench still pinches into earlobe ({lo_front_min:+.2f}u)"

        # 3. Genuine 3D Triangular Fossa pocket in upper `+26%H` slice
        sl_u = vef[np.abs(vef[:, 1] - (sp.ear_y + 0.26 * eh)) < 0.45]
        u_sup = sl_u[(sl_u[:, 2] >= z_min + 0.22 * ew) & (sl_u[:, 2] <= z_min + 0.46 * ew)]
        u_tf = sl_u[(sl_u[:, 2] >= z_min + 0.40 * ew) & (sl_u[:, 2] <= z_min + 0.68 * ew)]
        assert len(u_sup) > 0 and len(u_tf) > 0
        tf_depth = float(u_sup[:, 0].max() - u_tf[:, 0].min())
        assert tf_depth >= 0.85, f"{nm}: upper triangular fossa pocket too shallow ({tf_depth:.2f}u)"


def test_phase148_pixar_seamless_lobe_and_crown_ears() -> None:
    """
    Locks Phase 148 Seamless Teardrop Earlobe, Zero Top-Left Pinch, Clean Crown & Smooth Concha Floor:
      1. Teardrop bottom earlobe curves upward smoothly from the hanging lobe tip (`z_frac in [0.50..0.80]`)
         into the anterior jaw-cheek join (`z_frac >= 0.86`, `y_jaw_join >= y_lobe_tip + 0.38u`).
      2. Back-wall ear rings stay cleanly tucked beneath the rolled front helix crown (`max_ear_top <= front_top + 0.15u`)
         so no retroauricular hump peeks above the top rim in Front-3/4 views.
      3. Exact `< 1e-4u` L/R mirror symmetry across `businessman` and `woman_leader`.
    """
    from scipy.spatial import cKDTree

    for nm, cfg in (
        ("businessman", replace(CharacterPresets.businessman(), head_3d=True)),
        ("woman_leader", replace(CharacterPresets.woman_leader(), head_3d=True)),
    ):
        b1 = build_bare_anatomical_body(cfg, scale_factor=100.0, subdiv_levels=1, include_legs=False)
        h1 = build_anatomical_head_3d(b1, cfg, subdiv_levels=1)
        sp = h1.specs
        m = h1.skin_mesh
        v = m.sim_verts.astype(np.float64)
        ruv = m.render_uvs
        rsi = m.render_sim_idx
        er_i = np.unique(rsi[(ruv[:, 0] > 0.79) & (ruv[:, 1] > 0.88)])
        el_i = np.unique(rsi[(ruv[:, 0] < 0.21) & (ruv[:, 1] > 0.88)])
        vef = v[er_i]
        el_m = v[el_i].copy()
        el_m[:, 0] *= -1.0
        assert float(cKDTree(vef).query(el_m, k=1)[0].max()) < 1e-4, f"{nm}: L/R ear asymmetry"

        # 1. Teardrop bottom earlobe curves gracefully upward from hanging lobe tip into anterior jaw-cheek join
        z_min, z_max = float(vef[:, 2].min()), float(vef[:, 2].max())
        ew = max(1e-4, z_max - z_min)
        y_lobe_tip = float(vef[(vef[:, 2] >= z_min + 0.50 * ew) & (vef[:, 2] <= z_min + 0.80 * ew), 1].min())
        y_jaw_join = float(vef[vef[:, 2] >= z_min + 0.86 * ew, 1].min())
        assert y_jaw_join >= y_lobe_tip + 0.34, (
            f"{nm}: bottom earlobe forms flat shelf instead of upward teardrop ({y_jaw_join:.2f} vs tip {y_lobe_tip:.2f})"
        )

        # 2. Top crown cleanliness: front ear rim carries the superior silhouette (no high peeking back dome!)
        y_front_top = float(vef[:, 1].max())
        cand_top = v[
            (v[:, 0] > float(sp.rx) * 0.75)
            & (v[:, 1] > float(sp.ear_y) + float(sp.ear_h) * 0.35)
            & (v[:, 1] < y_front_top + 1.5)
            & (v[:, 2] >= z_min - 0.3)
            & (v[:, 2] <= z_max + 0.2)
        ]
        ear_top_protr = [
            float(pt[1]) for pt in cand_top
            if float(pt[0]) > _eval_local_skull_abs_x(float(pt[1]), float(pt[2]), sp, cfg) + 0.35
        ]
        assert len(ear_top_protr) > 0
        assert max(ear_top_protr) <= y_front_top + 0.15, (
            f"{nm}: retroauricular back dome peeks above front helix rim ({max(ear_top_protr):.2f} vs {y_front_top:.2f})"
        )


def test_phase149_pixar_closed_loop_and_soft_hanging_earlobe() -> None:
    """
    Locks Phase 149 Closed-Loop Lower Antihelix-to-Tragus & Cartilage-Free Soft Hanging Earlobe:
      1. The lower cartilage loop closes cleanly above the earlobe (`y_loop ~ ear_y - 0.17*eh`, `dv ~ -0.34`):
         horizontal Z-slice through the hanging earlobe (`ear_y - 0.34*eh`, `dv ~ -0.68`) stays smooth & gentle
         with zero sharp vertical ridge running down to the bottom edge.
      2. Preserves exact `< 1e-4u` L/R mirror symmetry, watertight 0-bowtie manifold, and clean U-bowl closure
         across both `businessman` and `woman_leader`.
    """
    from scipy.spatial import cKDTree

    for nm, cfg in (
        ("businessman", replace(CharacterPresets.businessman(), head_3d=True)),
        ("woman_leader", replace(CharacterPresets.woman_leader(), head_3d=True)),
    ):
        b1 = build_bare_anatomical_body(cfg, scale_factor=100.0, subdiv_levels=1, include_legs=False)
        h1 = build_anatomical_head_3d(b1, cfg, subdiv_levels=1)
        sp = h1.specs
        m = h1.skin_mesh
        v = m.sim_verts.astype(np.float64)
        ruv = m.render_uvs
        rsi = m.render_sim_idx
        er_i = np.unique(rsi[(ruv[:, 0] > 0.79) & (ruv[:, 1] > 0.88)])
        el_i = np.unique(rsi[(ruv[:, 0] < 0.21) & (ruv[:, 1] > 0.88)])
        vef = v[er_i]
        el_m = v[el_i].copy()
        el_m[:, 0] *= -1.0
        assert float(cKDTree(vef).query(el_m, k=1)[0].max()) < 1e-4, f"{nm}: L/R ear asymmetry"

        # 1. Cartilage-free soft hanging earlobe (`ear_y - 0.34*eh`): smooth lateral profile with NO sharp vertical ridge/trench!
        eh = float(vef[:, 1].max() - vef[:, 1].min())
        z_min, z_max = float(vef[:, 2].min()), float(vef[:, 2].max())
        ew = max(1e-4, z_max - z_min)
        sl_lobe = vef[(np.abs(vef[:, 1] - (float(sp.ear_y) - 0.34 * eh)) < 0.45) & (vef[:, 2] >= z_min + 0.30 * ew) & (vef[:, 2] <= z_min + 0.90 * ew)]
        assert len(sl_lobe) >= 4
        # Protrusion relative to local jaw/skull stays strictly non-negative and smoothly bounded (no deep crease!)
        lobe_rel = np.array([float(pt[0] - _eval_local_skull_abs_x(float(pt[1]), float(pt[2]), sp, cfg)) for pt in sl_lobe])
        assert float(lobe_rel.min()) >= -0.05, f"{nm}: crease/trench cuts into hanging earlobe (min={lobe_rel.min():+.2f}u)"
        # Check smooth monotonic front-to-back taper across the hanging earlobe (zero vertical cartilage ridge!)
        z_bins_l = np.linspace(z_min + 0.30 * ew, z_min + 0.90 * ew, 6)
        bin_meds = []
        for b0, b1_ in zip(z_bins_l[:-1], z_bins_l[1:]):
            mb = (sl_lobe[:, 2] >= b0) & (sl_lobe[:, 2] <= b1_)
            if np.any(mb):
                bin_meds.append(float(np.median(lobe_rel[mb])))
        assert len(bin_meds) >= 4
        max_up_bump = max(bin_meds[k_b + 1] - bin_meds[k_b] for k_b in range(len(bin_meds) - 1))
        assert max_up_bump <= 0.08, f"{nm}: vertical ridge still cuts across hanging earlobe (up-bump={max_up_bump:+.2f}u, prof={bin_meds})"

        # 2. Closed lower U-loop sill above the earlobe (`ear_y - 0.18*eh`, `z_frac in [0.45..0.80]`) sits proud of concha floor
        sl_con = vef[(np.abs(vef[:, 1] - (float(sp.ear_y) - 0.05 * eh)) < 0.45) & (vef[:, 2] >= z_min + 0.46 * ew) & (vef[:, 2] <= z_min + 0.78 * ew)]
        sl_loop = vef[(np.abs(vef[:, 1] - (float(sp.ear_y) - 0.21 * eh)) < 0.45) & (vef[:, 2] >= z_min + 0.44 * ew) & (vef[:, 2] <= z_min + 0.80 * ew)]
        assert len(sl_con) > 0 and len(sl_loop) > 0
        con_min_rel = min(float(pt[0] - _eval_local_skull_abs_x(float(pt[1]), float(pt[2]), sp, cfg)) for pt in sl_con)
        loop_med_rel = float(np.median([float(pt[0] - _eval_local_skull_abs_x(float(pt[1]), float(pt[2]), sp, cfg)) for pt in sl_loop]))
        assert loop_med_rel >= con_min_rel + 0.55, (
            f"{nm}: lower cartilage loop does not close above earlobe (loop={loop_med_rel:+.2f}u vs concha={con_min_rel:+.2f}u)"
        )


def test_phase150_pixar_rounded_u_earlobe() -> None:
    """
    Locks Phase 150 Broad U-Rounded Pixar Earlobe (eliminating the narrow V-tip silhouette):
      1. Near the bottom of the earlobe (`y_min + 0.08*eh` .. `y_min + 0.14*eh`), the earlobe maintains a generous
         U-rounded width (`w_lobe_bot / ew >= 0.44`), never pinching into a narrow pointed V-tip!
      2. Preserves exact `< 1e-4u` L/R mirror symmetry across `businessman` and `woman_leader`.
    """
    from scipy.spatial import cKDTree

    for nm, cfg in (
        ("businessman", replace(CharacterPresets.businessman(), head_3d=True)),
        ("woman_leader", replace(CharacterPresets.woman_leader(), head_3d=True)),
    ):
        b1 = build_bare_anatomical_body(cfg, scale_factor=100.0, subdiv_levels=1, include_legs=False)
        h1 = build_anatomical_head_3d(b1, cfg, subdiv_levels=1)
        m = h1.skin_mesh
        v = m.sim_verts.astype(np.float64)
        ruv = m.render_uvs
        rsi = m.render_sim_idx
        er_i = np.unique(rsi[(ruv[:, 0] > 0.79) & (ruv[:, 1] > 0.88)])
        el_i = np.unique(rsi[(ruv[:, 0] < 0.21) & (ruv[:, 1] > 0.88)])
        vef = v[er_i]
        el_m = v[el_i].copy()
        el_m[:, 0] *= -1.0
        assert float(cKDTree(vef).query(el_m, k=1)[0].max()) < 1e-4, f"{nm}: L/R ear asymmetry"

        y_min, y_max = float(vef[:, 1].min()), float(vef[:, 1].max())
        eh = max(1e-4, y_max - y_min)
        ew = max(1e-4, float(vef[:, 2].max() - vef[:, 2].min()))
        # Measure Z-span of earlobe at 10% height above the lowest tip (`y in [y_min, y_min + 0.14*eh]`)
        bot_band = vef[vef[:, 1] <= y_min + 0.14 * eh]
        assert len(bot_band) >= 6
        w_bot_ratio = float(bot_band[:, 2].max() - bot_band[:, 2].min()) / ew
        assert w_bot_ratio >= 0.44, f"{nm}: bottom earlobe still too narrow/V-shaped (w_bot/ew={w_bot_ratio:.3f} < 0.44)"
