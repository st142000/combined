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

from engine.characters._body_3d import build_bare_anatomical_body, deform_bare_body_3d
from engine.characters._head_3d import (
    build_anatomical_head_3d,
    deform_head_3d,
    _eval_eyebrow_profile_2d,
    _eval_local_skull_abs_x,
)
from engine.characters.presets import CharacterPresets
from engine.characters.types import BodyType, FaceShape, HandPose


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
    """All 5 FaceShapes build closed, outward-oriented, 0-bowtie quad manifolds + closed eyeballs, eyelids & brows."""
    base = CharacterPresets.businessman()
    for fs in FaceShape:
        cfg = replace(base, face_shape=fs, head_3d=True)
        b0 = build_bare_anatomical_body(cfg, scale_factor=100.0, subdiv_levels=0)
        h0 = build_anatomical_head_3d(b0, cfg, subdiv_levels=0)
        sm = h0.skin_mesh
        sv, sq = sm.sim_verts, sm.sim_quads
        q_ec = {}
        bowties = 0
        for qi, (a, b, c, d) in enumerate(sq):
            ai, bi, ci, di = int(a), int(b), int(c), int(d)
            for u, v in ((ai, bi), (bi, ci), (ci, di), (di, ai)):
                q_ec[(u, v)] = q_ec.get((u, v), 0) + 1
            n1 = np.cross(sv[bi] - sv[ai], sv[ci] - sv[ai])
            n2 = np.cross(sv[ci] - sv[ai], sv[di] - sv[ai])
            if float(np.dot(n1, n2)) < -1e-4:
                bowties += 1
        assert all(cnt == 1 for cnt in q_ec.values()), f"{fs.name}: non-manifold quad edge"
        assert all((v, u) in q_ec for (u, v) in q_ec), f"{fs.name}: open quad boundary edge"
        assert bowties == 0, f"{fs.name}: {bowties} bowtie quads"
        _assert_closed_oriented_mesh(f"{fs.name}_skin_L0", sv, sm.sim_tris)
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
        b1 = build_bare_anatomical_body(cfg, scale_factor=100.0, subdiv_levels=1)
        h1 = build_anatomical_head_3d(b1, cfg, subdiv_levels=1)
        sp = h1.specs
        sv1 = h1.skin_mesh.sim_verts
        sn1 = h1.skin_mesh.sim_normals
        _assert_closed_oriented_mesh(f"{nm}_skin_L1", sv1, h1.skin_mesh.sim_tris)

        # 1. Real-life human eye sclera visibility & iris-to-fissure proportion (`~40-41%` iris, `~29%` white sclera EACH side!)
        ev_r = h1.eye_verts_r
        front_skin = sv1[(sv1[:, 2] > sp.head_cz - 2.0) & (sv1[:, 0] > 0.0)]
        mid_e = ev_r[(ev_r[:, 2] > sp.eye_cz) & (np.abs(ev_r[:, 1] - sp.eye_y) < sp.eye_open_ry * 0.40)]
        vis_xs = [
            float(pe[0])
            for pe in mid_e
            if float(pe[2]) > float(front_skin[int(np.argmin((front_skin[:, 0] - pe[0]) ** 2 + (front_skin[:, 1] - pe[1]) ** 2)), 2]) + 0.05
        ]
        vis_w = (max(vis_xs) - min(vis_xs)) if vis_xs else 0.0
        iris_r_uv = 0.063 if sp.is_child else 0.056
        iris_dia = 2.0 * sp.eye_r * math.sin((iris_r_uv / 0.49) * math.pi)
        iris_frac = iris_dia / max(1e-4, vis_w)
        assert (0.36 <= iris_frac <= (0.49 if sp.is_child else 0.44)), (
            f"{nm}: non-human iris/fissure ratio ({iris_frac:.2%}; white sclera too narrow or too wide!)"
        )

        # 2. Teeth MUST stay deeply recessed behind closed outer lips (ZERO teeth poke-through!)
        m_lip = (np.abs(sv1[:, 0]) < sp.mouth_half_w * 0.85) & (sv1[:, 2] > sp.head_cz + sp.rz_front * 0.55) & (np.abs(sv1[:, 1] - sp.mouth_y) < sp.ry * 0.08)
        lip_z_min = float(sv1[m_lip, 2].min())
        teeth_z_max = float(h1.mouth_verts[:, 2].max())
        assert (lip_z_min - teeth_z_max) >= 3.0, f"{nm}: teeth too close to closed lips (margin={lip_z_min - teeth_z_max:+.2f}u)"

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

        # 6. Natural rounded human nose: realistic projection (neither flat nor pointy Pinocchio beak!) & aligned alar width
        intercanthal = 2.0 * (sp.eye_x - sp.eye_open_rx)
        alar_ratio = (2.0 * sp.nose_w) / max(1e-4, intercanthal)
        assert 0.85 <= alar_ratio <= 1.15, f"{nm}: alar width misaligned with inner eye corners ({alar_ratio:.2f})"
        m_nose = (np.abs(sv1[:, 0]) < 1.8) & (sv1[:, 2] > sp.head_cz) & (np.abs(sv1[:, 1] - sp.nose_tip_y) < 2.2)
        m_ulip = (np.abs(sv1[:, 0]) < 1.8) & (sv1[:, 2] > sp.head_cz) & (np.abs(sv1[:, 1] - (sp.mouth_y + sp.ry * 0.04)) < 1.8)
        m_chin = (np.abs(sv1[:, 0]) < 1.8) & (sv1[:, 2] > sp.head_cz) & (np.abs(sv1[:, 1] - (sp.chin_y + sp.ry * 0.14)) < 2.0)
        nose_over_lip = float(sv1[m_nose, 2].max()) - float(sv1[m_ulip, 2].max())
        assert (0.10 * sp.rx <= nose_over_lip <= 0.28 * sp.rx), (
            f"{nm}: nose tip projection unnatural ({nose_over_lip:+.2f}u over upper lip, rx={sp.rx:.1f})"
        )
        # Scale-invariant Ricketts' E-line chin alignment (no receding chin!) & seamless cervical neck overlap
        assert (float(sv1[m_ulip, 2].max()) - float(sv1[m_chin, 2].max())) <= 0.145 * sp.rx, (
            f"{nm}: receding chin in profile (ulip={sv1[m_ulip,2].max():.2f} vs chin={sv1[m_chin,2].max():.2f}, rx={sp.rx:.1f})"
        )
        assert float(sv1[:, 1].min()) <= sp.neck_top_y - 4.0, (
            f"{nm}: cervical neck connector fails to overlap BareBodyData neck (min_y={sv1[:,1].min():.2f} vs neck_top={sp.neck_top_y:.2f})"
        )

        # 7. Smooth realistic glabella-to-radix-to-forehead transition (NO deep notch/crater at upper nose!)
        m_glab = (np.abs(sv1[:, 0]) < 1.2) & (sv1[:, 2] > sp.head_cz) & (np.abs(sv1[:, 1] - (sp.brow_y + sp.ry * 0.02)) < 1.3)
        m_rad = (np.abs(sv1[:, 0]) < 1.2) & (sv1[:, 2] > sp.head_cz) & (np.abs(sv1[:, 1] - (sp.eye_y + sp.ry * 0.045)) < 1.2)
        naso_dip = float(sv1[m_glab, 2].max()) - float(sv1[m_rad, 2].max())
        assert (-0.25 <= naso_dip <= 1.10), (
            f"{nm}: unnatural depth/crater at upper nose radix (glab-radix={naso_dip:+.2f}u)"
        )

        # 8. Surface-conformal ears sticking flush to the local temporal skull & earlobe (NO floating ears!)
        sk_ear_mid = _eval_local_skull_abs_x(sp.ear_y, sp.ear_z, sp, cfg)
        sk_ear_bot = _eval_local_skull_abs_x(sp.ear_y - sp.ear_h * 0.42, sp.ear_z, sp, cfg)
        ear_prot_loc = float(sv1[:, 0].max()) - sk_ear_mid
        assert (0.85 <= ear_prot_loc <= 2.65), (
            f"{nm}: ear lateral protrusion past local skull out of human range ({ear_prot_loc:+.2f}u)"
        )
        bot_ear_m = (sv1[:, 0] > 0.0) & (np.abs(sv1[:, 1] - (sp.ear_y - sp.ear_h * 0.42)) < 1.2) & (np.abs(sv1[:, 2] - sp.ear_z) < 2.5)
        lobe_prot = float(sv1[bot_ear_m, 0].max()) - sk_ear_bot
        assert (0.20 <= lobe_prot <= 1.55), (
            f"{nm}: earlobe does not stick flush to jaw/skull ({lobe_prot:+.2f}u past local skull)"
        )

        # 9. Realistic concave-DOWN Westmore/Farkas eyebrows:
        #    - Concave-down body curvature (`y(0.30) > linear chord(0->peak)`) -> ZERO angry V-slant!
        #    - Smooth outer-third apex (`peak_t in [0.54, 0.74]`), calm non-drooping orbital tail, realistic fullness, tight fit!
        bv_r = h1.brow_verts[h1.brow_verts[:, 0] > 0.0]
        med_x, lat_x = float(bv_r[:, 0].min()), float(bv_r[:, 0].max())
        med_y = float(bv_r[int(np.argmin(bv_r[:, 0])), 1])
        lat_y = float(bv_r[int(np.argmax(bv_r[:, 0])), 1])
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
        assert abs(med_x - eye_in_x) <= sp.eye_open_rx * 0.35, f"{nm}: medial brow head misaligned with inner eye corner"
        assert lat_x >= eye_out_x + sp.eye_open_rx * 0.15, f"{nm}: lateral brow tail too short past outer eye corner"

        fh_m = (sv1[:, 2] > sp.head_cz) & (sv1[:, 1] > sp.eye_y)
        fh_v, fh_n = sv1[fh_m], sn1[fh_m]
        b_clears = [
            float(np.dot(pb - fh_v[int(np.argmin(np.sum((fh_v - pb[None, :]) ** 2, axis=1)))],
                         fh_n[int(np.argmin(np.sum((fh_v - pb[None, :]) ** 2, axis=1)))]))
            for pb in h1.brow_verts
        ]
        assert min(b_clears) > 0.05, f"{nm}: eyebrow clips into forehead (min_clear={min(b_clears):+.3f}u)"
        assert max(b_clears) <= sp.rx * 0.036, f"{nm}: eyebrow floats too far off forehead (max_clear={max(b_clears):+.3f}u)"
        upper_lid_top_y = sp.eye_y + sp.eye_r * np.sin(np.radians(22.5 if sp.is_child else 19.8))
        assert (sp.brow_y - upper_lid_top_y) >= sp.head_h * 0.042, (
            f"{nm}: brow sits too low on upper eyelid ({sp.brow_y - upper_lid_top_y:.2f}u)"
        )

    # 8. Lock clean SQUARE & ROUND jawlines (no chipmunk lower-cheek bulge wider than upper cheekbones!)
    for fs_chk in (FaceShape.SQUARE, FaceShape.ROUND):
        cfg_j = replace(CharacterPresets.businessman(), face_shape=fs_chk, head_3d=True)
        b_j = build_bare_anatomical_body(cfg_j, scale_factor=100.0, subdiv_levels=0)
        h_j = build_anatomical_head_3d(b_j, cfg_j, subdiv_levels=0)
        sv_j = h_j.skin_mesh.sim_verts
        sp_j = h_j.specs
        face_m = sv_j[:, 2] > sp_j.ear_z + 1.5
        up_w = float(sv_j[face_m & (sv_j[:, 1] > sp_j.eye_y - 2.0) & (sv_j[:, 1] < sp_j.eye_y + 4.0), 0].max())
        jaw_w = float(sv_j[face_m & (sv_j[:, 1] < sp_j.mouth_y + 1.0), 0].max())
        assert jaw_w <= up_w * 1.01, f"{fs_chk.name}: jaw bulges wider than cheekbones ({jaw_w:.2f} vs {up_w:.2f})"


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
        lv, lt = h1.eyelid_verts, h1.eyelid_tris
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
        b1 = build_bare_anatomical_body(cfg, scale_factor=100.0, subdiv_levels=1)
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
        def __init__(self, byaw: float, hyaw: float, pitch: float, is_back: bool, gx: float):
            self.config = cfg
            self.scale = 1.0
            self.rotation = 0.0
            self._byaw = byaw
            self._hyaw = hyaw
            self._is_back = is_back
            self._talk_head_pitch = pitch
            self._gaze_offset = (gx, 0.0)
            self._expr_gaze = (0.0, 0.0)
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

    assert z_nose_by_pose["front"] > 24.0, "Front nose tip should face +Z"
    assert x_nose_by_pose["profile_R"] > 22.0, f"True 90-deg Profile Right should turn nose to +X ({x_nose_by_pose['profile_R']:+.2f})"
    assert z_nose_by_pose["back"] < -18.0, f"Back view should turn nose to -Z ({z_nose_by_pose['back']:+.2f})"
    assert abs(eye_center_x["gaze_R"] - eye_center_x["front"]) > 0.35, "Eyeball gaze rotation did not move cornea"


if __name__ == "__main__":
    test_head_3d_watertight_manifold_and_zero_bowties_all_faceshapes()
    test_head_3d_anatomical_realism_clearances_and_bodytypes()
    test_head_3d_pixel_exact_zbuffer_eye_socket_0_45_88_deg()
    test_head_3d_dqs_turnaround_pitch_and_gaze_deformation()
    print("ALL PHASE-B v9 REALISTIC EYEBROWS 3D HEAD TESTS PASSED!")
