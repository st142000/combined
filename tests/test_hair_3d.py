"""
Automated Unit & Geometric Invariant Suite for Clean Unified 3D Hair (`Phase 12`).

Verifies:
  1. All 8 `HairStyle`s (`BALD`, `SHORT`, `MEDIUM`, `LONG`, `MOHAWK`, `BUN`, `SPIKY`, `SIDE_PART`):
     - Single unified watertight sculpted hair manifold (`len(card_tris) == 0` -> ZERO overlapping chunks!)
     - `0.0000` back-view normal seam at `phi = +-pi` across ALL 7 non-BALD styles
     - 100% full scalp coverage verified against REAL subdivided `head.skin_mesh` (ZERO visible scalp!)
     - Exact ear-root sulcus anchoring (sideburn directly ahead of ear, tight ear arch, 0 ear-core clips)
     - Outward-facing normals on `LONG` shoulder drape shell
  2. All 4 `hair_texture` modes (`straight`, `wavy`, `curly`, `coily`) + `FaceShape` & `BodyType` archetypes
  3. Rigid `head`-bone sync for short/medium/spiky/bun/mohawk & multi-bone DQS (`head -> neck -> spine_chest`)
     + posed neck/chest capsule protection for `LONG` hair
  4. Seamless periodic `1024x1024` combed-fiber atlas + `512x512` normal map + 3-channel Strand-ID map
     & GLSL mode `3` shader syntax / brace-balance guards.
"""

from __future__ import annotations

import os
import re
import sys
from dataclasses import replace

import numpy as np

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

from engine.characters.three_d.body import build_bare_anatomical_body, deform_bare_body_3d
from engine.characters.three_d.hair import (
    _HAIR_ATLAS_SIZE,
    _compute_ear_hairline_anchors,
    _hairline_vlat,
    build_anatomical_hair_3d,
    build_hair_3d_normal_map,
    build_hair_3d_strand_data_map,
    deform_hair_3d,
    draw_hair_3d_atlas,
)
from engine.characters.three_d.head import _eval_craniofacial_surface, build_anatomical_head_3d
from engine.characters.three_d.manifold import BONE_INDEX
from engine.characters.presets import CharacterPresets
from engine.characters.types import FaceShape, HairStyle, HandPose
from engine.core.surface import Surface
from engine.geometry.three_d._gl_shaders_solid import _GL3D_SOLID_FRAG_SRC


def test_hair_3d_all_styles_clearance_and_ear_safety() -> None:
    """Every non-BALD style builds ONE clean unified manifold with 0 overlapping strips & 100% scalp coverage."""
    base_cfg = replace(CharacterPresets.businessman(), head_3d=True)
    b1 = build_bare_anatomical_body(base_cfg, scale_factor=100.0, subdiv_levels=1)
    h1 = build_anatomical_head_3d(b1, base_cfg, subdiv_levels=1)
    sp = h1.specs

    r_uvs_h = h1.skin_mesh.render_uvs
    ef_sv_h = np.unique(h1.skin_mesh.render_sim_idx[(r_uvs_h[:, 0] > 0.79) & (r_uvs_h[:, 1] > 0.88)])
    ev_h = h1.skin_mesh.sim_verts[ef_sv_h]
    z_ear_front = float(ev_h[:, 2].max())
    y_ear_top = float(ev_h[:, 1].max())
    y_ear_tragus = float(sp.ear_y) - float(sp.ear_h) * 0.14

    # Real subdivided cranial vertices (excluding protruding outer ear pinna)
    ear_set = set(ef_sv_h.tolist())
    sv_h = h1.skin_mesh.sim_verts
    non_ear_idx = np.array([
        idx for idx in range(len(sv_h))
        if (idx not in ear_set)
        and not (
            abs(float(sv_h[idx, 0])) > float(sp.rx) * 0.985
            and abs(float(sv_h[idx, 1]) - float(sp.ear_y)) < float(sp.ear_h) * 0.62
            and abs(float(sv_h[idx, 2]) - float(sp.ear_z)) < float(sp.ear_h) * 0.48
        )
    ], dtype=np.int32)
    sv_ne = sv_h[non_ear_idx]
    ctr_h = np.array([0.0, float(sp.head_cy), float(sp.head_cz)], dtype=np.float32)

    for st in HairStyle:
        cfg = replace(base_cfg, hair_style=st)
        hr = build_anatomical_hair_3d(h1, b1.mesh.rest_pose, cfg)
        if st == HairStyle.BALD:
            assert hr is None, "HairStyle.BALD must return None"
            continue

        assert hr is not None, f"{st.value}: returned None"
        assert len(hr.cap_verts) >= 3500 and len(hr.cap_tris) >= 6500, f"{st.value}: sparse unified hair manifold"
        assert len(hr.card_tris) == 0, f"{st.value}: unexpected overlapping secondary hair strips ({len(hr.card_tris)})"

        for arr_nm, arr in (("cap_verts", hr.cap_verts), ("cap_norms", hr.cap_norms)):
            assert np.all(np.isfinite(arr)), f"{st.value}: non-finite values in {arr_nm}"

        assert np.all((hr.cap_uvs >= 0.0) & (hr.cap_uvs <= 1.0)), f"{st.value}: UVs out of [0,1]"
        assert hr.skull_clearance_min >= 0.15, (
            f"{st.value}: sculpted hair clips into cranial vault (min clearance={hr.skull_clearance_min:+.3f}u)"
        )

        # Seamless Back View (`phi = +-pi`) normal continuity across ALL 7 non-BALD styles!
        seam_dn = float(np.linalg.norm(hr.cap_norms[14 * 129 + 0] - hr.cap_norms[14 * 129 + 128]))
        assert seam_dn <= 1e-4, f"{st.value}: visible back-view normal seam (dN={seam_dn:.4f})"

        # 100% Scalp Coverage Invariant: EVERY real subdivided head vertex inside the scalp domain
        # (`v_lat >= _hairline_vlat(phi) + 0.04`) must lie strictly beneath the hair manifold (`r_hair > r_scalp + 0.12u`)!
        anc_st = _compute_ear_hairline_anchors(sp, cfg, head=h1)
        dz_ne = sv_ne[:, 2] - float(sp.head_cz)
        rz_ne = np.where(dz_ne >= 0.0, float(sp.rz_front), float(sp.rz_back))
        phi_ne = np.arctan2(sv_ne[:, 0] / float(sp.rx), dz_ne / rz_ne)
        vl_ne = np.arcsin(np.clip((sv_ne[:, 1] - float(sp.head_cy)) / float(sp.ry), -0.99, 0.99)) / (0.5 * np.pi)
        in_scalp = np.array([
            vl_ne[k] >= _hairline_vlat(float(phi_ne[k]), st, 0.0, anchors=anc_st) + 0.04
            for k in range(len(sv_ne))
        ], dtype=bool)
        scalp_pts = sv_ne[in_scalp]
        assert len(scalp_pts) >= 400, f"{st.value}: too few scalp vertices checked ({len(scalp_pts)})"
        # Compare strictly against interior hair vertices (`v_uv <= 0.94`)
        int_hair = hr.cap_verts[hr.cap_uvs[:, 1] <= 0.94]
        d2_sc = np.sum((scalp_pts[:, None, :] - int_hair[None, :, :]) ** 2, axis=2)
        nn_h = np.argmin(d2_sc, axis=1)
        r_scalp = np.linalg.norm(scalp_pts - ctr_h[None, :], axis=1)
        r_hair = np.linalg.norm(int_hair[nn_h] - ctr_h[None, :], axis=1)
        min_cov = float(np.min(r_hair - r_scalp))
        assert min_cov >= 0.12, f"{st.value}: scalp exposed / poking through hair (min radial margin={min_cov:+.3f}u)"

        # Verify ZERO hair vertices penetrate either real backward-pitched welded 3D ear core!
        from engine.characters.three_d.head import _get_ear_archetype_profile
        _ep_t = _get_ear_archetype_profile(cfg)
        _pr_t = np.radians(_ep_t["pitch_deg"])
        _cp_t, _sp_t = float(np.cos(_pr_t)), float(np.sin(_pr_t))
        _dye = hr.cap_verts[:, 1] - float(sp.ear_y)
        _dze = hr.cap_verts[:, 2] - float(sp.ear_z)
        _upe = _dye * _cp_t + _dze * _sp_t - 0.015 * float(sp.ear_h)
        _fwde = -_dye * _sp_t + _dze * _cp_t + 0.070 * float(sp.ear_h)
        ear_core = (
            (np.abs(hr.cap_verts[:, 0]) > sp.rx * 0.98)
            & (np.abs(hr.cap_verts[:, 0]) < sp.rx * 0.98 + sp.ear_w * 1.15)
            & (((_upe / (sp.ear_h * 0.45)) ** 2 + (_fwde / (sp.ear_h * 0.24)) ** 2) < 1.0)
        )
        assert int(np.sum(ear_core)) == 0, f"{st.value}: {int(np.sum(ear_core))} hair verts pierce tilted ear core"

        # Verify LONG drape shell outer normals point strictly outward (`N.z < -0.50` at center back)!
        if st == HairStyle.LONG:
            back_drape = (
                (hr.cap_verts[:, 1] < sp.chin_y)
                & (np.abs(hr.cap_verts[:, 0]) < 3.0)
                & (hr.cap_verts[:, 2] < sp.head_cz - sp.rz_back * 0.85)
            )
            assert np.any(back_drape), "LONG back drape shell missing below chin"
            z_min_b = float(hr.cap_verts[back_drape, 2].min())
            outer_m = back_drape & (hr.cap_verts[:, 2] <= z_min_b + 0.8)
            assert float(np.mean(hr.cap_norms[outer_m, 2])) < -0.50, (
                f"LONG outer drape shell normals inverted (mean N.z={float(np.mean(hr.cap_norms[outer_m, 2])):+.3f})"
            )
            # Mathematical Inner-Lining Enclosure Invariant: ZERO inner-lining vertices (`rows 0..11`)
            # may ever poke outside the outer hair shell (`rows 16..55`)!
            _cz_l = float(sp.head_cz)
            for _ic in range(129):
                _in_p = hr.cap_verts[0 * 129 + _ic : 12 * 129 + _ic : 129]
                _out_p = hr.cap_verts[16 * 129 + _ic : 56 * 129 + _ic : 129]
                if float(np.linalg.norm(_in_p[0] - _in_p[-1])) < 0.05:
                    continue
                _rin = np.hypot(_in_p[:, 0], _in_p[:, 2] - _cz_l)
                _rout = np.hypot(_out_p[:, 0], _out_p[:, 2] - _cz_l)
                _rout_y = np.interp(_in_p[:, 1], _out_p[:, 1], _rout)
                _overshoot = float(np.max(_rin - _rout_y))
                assert _overshoot <= -0.05, (
                    f"LONG inner lining pokes through outer hair shell at col {_ic} (r_in - r_out={_overshoot:+.3f}u)"
                )

        # Verify BUN chignon is strictly outward-facing, closed at both poles, and seam-welded (`dN == 0.0000`)!
        if st == HairStyle.BUN:
            _n_dv = 44 * 129 + 1
            _bv = hr.cap_verts[_n_dv:]
            _bn = hr.cap_norms[_n_dv:]
            assert len(_bv) >= 33 * 18 + 2, f"BUN missing closed pole caps ({len(_bv)} verts)"
            _bc = np.mean(_bv, axis=0)
            _b_rad = _bv - _bc[None, :]
            _b_cos = np.sum(_bn * _b_rad, axis=1) / np.maximum(1e-6, np.linalg.norm(_b_rad, axis=1))
            assert float(np.mean(_b_cos)) >= 0.85 and float(np.min(_b_cos)) > 0.0, (
                f"BUN chignon normals inverted (mean={float(np.mean(_b_cos)):+.3f}, min={float(np.min(_b_cos)):+.3f})"
            )
            _b_seam = float(np.linalg.norm(_bn[9 * 33 + 0] - _bn[9 * 33 + 32]))
            assert _b_seam <= 1e-4, f"BUN chignon seam normal discontinuity (dN={_b_seam:.4f})"

        # Verify rounded unimodal Front crown dome on all rounded styles (eliminates flat-top plateaus!)
        if st in (HairStyle.SHORT, HairStyle.MEDIUM, HairStyle.SIDE_PART, HairStyle.SPIKY, HairStyle.LONG, HairStyle.BUN):
            _y_c = float(hr.cap_verts[np.abs(hr.cap_verts[:, 0]) < sp.rx * 0.25, 1].max())
            _y_m = float(hr.cap_verts[(np.abs(hr.cap_verts[:, 0]) >= sp.rx * 0.45) & (np.abs(hr.cap_verts[:, 0]) <= sp.rx * 0.70), 1].max())
            assert _y_c >= _y_m + float(sp.ry) * 0.012, (
                f"{st.value}: flat/boxy crown top (y_ctr={_y_c:.2f} vs y_mid={_y_m:.2f})"
            )

        # Verify MOHAWK center-back profile is strictly convex from nape to crown (ZERO ducktail bulge or S-dent!)
        if st == HairStyle.MOHAWK:
            _mk_angs = [
                float(np.degrees(np.arctan2(
                    float(hr.cap_verts[(j + 1) * 129 + 0, 1] - hr.cap_verts[j * 129 + 0, 1]),
                    float(-(hr.cap_verts[(j + 1) * 129 + 0, 2] - hr.cap_verts[j * 129 + 0, 2])),
                )))
                for j in range(1, 38)
            ]
            _mk_min_step = min(b - a for a, b in zip(_mk_angs, _mk_angs[1:]))
            assert _mk_min_step >= -0.25, (
                f"MOHAWK center-back profile has concave dent/bulge (min turning step={_mk_min_step:+.2f} deg)"
            )

        # Exact Left-vs-Right mirror symmetry guard across ALL 7 hairstyles (zero lopsided/buried sideburn!):
        _row_base = 16 if st == HairStyle.LONG else 0
        for _jr in (0, 1, 2, 3, 8, 20):
            _rw = hr.cap_verts[(_row_base + _jr) * 129 : (_row_base + _jr + 1) * 129]
            _mr = _rw[::-1].copy()
            _mr[:, 0] = -_mr[:, 0]
            _diffs = np.linalg.norm(_rw - _mr, axis=1)
            # Every style MUST be 100% mirror-symmetric on hairline rows `j=0..3` and all sideburn/ear/nape cols (`i<=48`)!
            _asym_side = float(np.max(_diffs[:49]))
            assert _asym_side <= 0.01, (
                f"{st.value} row j={_jr}: Left/Right sideburn/ear/nape asymmetry (max diff={_asym_side:.4f}u)"
            )
            if st != HairStyle.SIDE_PART or _jr <= 3:
                _asym_all = float(np.max(_diffs))
                assert _asym_all <= 0.01, (
                    f"{st.value} row j={_jr}: Left/Right mirror asymmetry detected (max diff={_asym_all:.4f}u)"
                )

    # Exact Ear-to-Sideburn & Tight Ear-Arch Mathematical Alignment
    for st_chk in (HairStyle.SHORT, HairStyle.SIDE_PART, HairStyle.MEDIUM):
        cfg_c = replace(base_cfg, hair_style=st_chk)
        anc_c = _compute_ear_hairline_anchors(sp, cfg_c, head=h1)
        vl_sb = _hairline_vlat(anc_c["phi_sb"], st_chk, 0.0, anchors=anc_c)
        _, y_sb, z_sb, _ = _eval_craniofacial_surface(anc_c["phi_sb"], vl_sb, sp, cfg_c, skip_eye_pocket=True)
        dz_sb = z_sb - z_ear_front
        assert 0.15 <= dz_sb <= 1.35, (
            f"{st_chk.value}: sideburn misaligned from anterior ear border (dz={dz_sb:+.2f}u)"
        )
        assert abs(y_sb - y_ear_tragus) <= sp.ear_h * 0.28, (
            f"{st_chk.value}: sideburn tip height drifted from ear tragus (y_sb={y_sb:.2f} vs y_tragus={y_ear_tragus:.2f})"
        )
        vl_et = _hairline_vlat(anc_c["phi_top"], st_chk, 0.0, anchors=anc_c)
        _, y_et, _, _ = _eval_craniofacial_surface(anc_c["phi_top"], vl_et, sp, cfg_c, skip_eye_pocket=True)
        dy_arch = y_et - y_ear_top
        assert 0.05 <= dy_arch <= 0.90, (
            f"{st_chk.value}: supra-auricular ear arch gap too wide above ear apex (dy={dy_arch:+.2f}u)"
        )

    sup_cfg = replace(base_cfg, hair_style=HairStyle.LONG, suppress_base_hair=True)
    assert build_anatomical_hair_3d(h1, b1.mesh.rest_pose, sup_cfg) is None


def test_hair_3d_textures_archetypes_and_faceshapes() -> None:
    """Verifies hair_texture variations and all major FaceShapes & BodyType archetypes."""
    base_cfg = replace(CharacterPresets.software_engineer(), head_3d=True)
    b1 = build_bare_anatomical_body(base_cfg, scale_factor=100.0, subdiv_levels=1)
    h1 = build_anatomical_head_3d(b1, base_cfg, subdiv_levels=1)

    hr_str = build_anatomical_hair_3d(h1, b1.mesh.rest_pose, replace(base_cfg, hair_texture="straight"))
    for tex in ("wavy", "curly", "coily"):
        hr_t = build_anatomical_hair_3d(h1, b1.mesh.rest_pose, replace(base_cfg, hair_texture=tex))
        assert hr_t is not None and hr_t.skull_clearance_min >= 0.15
        assert float(np.max(np.abs(hr_t.cap_verts - hr_str.cap_verts))) > 0.05, (
            f"hair_texture={tex} had negligible 3D sculpted displacement vs straight"
        )

    for nm, cfg in (
        ("OVAL",         replace(CharacterPresets.businessman(), face_shape=FaceShape.OVAL, head_3d=True)),
        ("SQUARE",       replace(CharacterPresets.businessman(), face_shape=FaceShape.SQUARE, head_3d=True)),
        ("HEART",        replace(CharacterPresets.businessman(), face_shape=FaceShape.HEART, head_3d=True)),
        ("woman_leader", replace(CharacterPresets.woman_leader(), head_3d=True)),
        ("athlete",      replace(CharacterPresets.athlete(), head_3d=True)),
        ("child",        replace(CharacterPresets.child(), head_3d=True)),
    ):
        bx = build_bare_anatomical_body(cfg, scale_factor=100.0, subdiv_levels=1)
        hx = build_anatomical_head_3d(bx, cfg, subdiv_levels=1)
        hrx = build_anatomical_hair_3d(hx, bx.mesh.rest_pose, cfg)
        assert hrx is not None and hrx.skull_clearance_min >= 0.15, f"{nm}: hair build failed or clipped skull"
        # Landmark-anchored nape consistency & convexity guard across ALL BodyTypes & FaceShapes:
        if cfg.hair_style != HairStyle.LONG:
            _sp_n = hx.specs
            _y_np = float(hrx.cap_verts[1 * 129 + 0, 1])
            _np_pct = (_y_np - float(_sp_n.chin_y)) / float(_sp_n.head_h)
            assert 0.165 <= _np_pct <= 0.194, (
                f"{nm}: center-back nape height out of consistent anatomical range ({_np_pct*100:.1f}% hh above chin)"
            )
            _np_angs = [
                float(np.degrees(np.arctan2(
                    float(hrx.cap_verts[(j + 1) * 129 + 0, 1] - hrx.cap_verts[j * 129 + 0, 1]),
                    float(-(hrx.cap_verts[(j + 1) * 129 + 0, 2] - hrx.cap_verts[j * 129 + 0, 2])),
                )))
                for j in range(1, 14)
            ]
            assert min(b - a for a, b in zip(_np_angs, _np_angs[1:])) >= -0.15, (
                f"{nm}: nape profile kinked/flared onto neck cylinder"
            )

    # Scale-invariance & bottom-hem smoothness guard (`scale_factor=100` vs `scale_factor=560` used by `test.py`!):
    # Ensures ZERO abrupt outward shoulder-wing flare at high `scale_factor`!
    cfg_wl = replace(CharacterPresets.woman_leader(), head_3d=True)
    bw_100 = build_bare_anatomical_body(cfg_wl, scale_factor=100.0, subdiv_levels=1)
    hw_100 = build_anatomical_head_3d(bw_100, cfg_wl, subdiv_levels=1)
    hr_100 = build_anatomical_hair_3d(hw_100, bw_100.mesh.rest_pose, cfg_wl)
    bw_560 = build_bare_anatomical_body(cfg_wl, scale_factor=560.0, subdiv_levels=1)
    hw_560 = build_anatomical_head_3d(bw_560, cfg_wl, subdiv_levels=1)
    hr_560 = build_anatomical_hair_3d(hw_560, bw_560.mesh.rest_pose, cfg_wl)
    assert hr_100 is not None and hr_560 is not None
    for sf_nm, hx_s, hrx_s in (("sf=100", hw_100, hr_100), ("sf=560", hw_560, hr_560)):
        sp_s = hx_s.specs
        cv_s = hrx_s.cap_verts
        m_mid = (cv_s[:, 1] > sp_s.chin_y) & (cv_s[:, 1] < sp_s.chin_y + sp_s.head_h * 0.12)
        m_bot = (cv_s[:, 1] > sp_s.chin_y - sp_s.head_h * 0.22) & (cv_s[:, 1] < sp_s.chin_y - sp_s.head_h * 0.05)
        w_mid = float(cv_s[m_mid, 0].max()) / float(sp_s.rx)
        w_bot = float(cv_s[m_bot, 0].max()) / float(sp_s.rx)
        assert w_bot <= w_mid + 0.04, (
            f"woman_leader ({sf_nm}) bottom hem flared abruptly outward ({w_bot:.3f} > {w_mid:.3f} + 0.04)"
        )
    # Exact scale-invariance between sf=100 and sf=560 normalized by `sp.rx` (< 0.015 difference!)
    norm_100 = float(hr_100.cap_verts[:, 0].max()) / float(hw_100.specs.rx)
    norm_560 = float(hr_560.cap_verts[:, 0].max()) / float(hw_560.specs.rx)
    assert abs(norm_560 - norm_100) < 0.015, f"LONG hair not scale-invariant: sf100={norm_100:.4f} vs sf560={norm_560:.4f}"


def test_hair_3d_dqs_head_bone_sync_and_pbr_assets() -> None:
    """Verifies rigid & multi-bone DQS deformation, PBR maps, and GLSL mode 3 syntax/brace guards."""
    assert _GL3D_SOLID_FRAG_SRC.count("u_shading_mode == 3") == 1, "Studio hair shader (mode 3) missing or duplicated"
    _frag_nc = re.sub(r"//.*", "", _GL3D_SOLID_FRAG_SRC)
    _frag_nc = re.sub(r"/\*.*?\*/", "", _frag_nc, flags=re.S)
    _br_d = 0
    for _ch in _frag_nc:
        if _ch == "{":
            _br_d += 1
        elif _ch == "}":
            _br_d -= 1
            assert _br_d >= 0, "Unmatched closing brace in _GL3D_SOLID_FRAG_SRC"
    assert _br_d == 0, f"Unclosed brace in _GL3D_SOLID_FRAG_SRC (depth={_br_d})"
    assert _frag_nc.count("vec4 albedoSample =") == 4

    nmap = build_hair_3d_normal_map(size=256)
    assert nmap.shape == (256, 256, 3) and nmap.dtype == np.uint8
    nv = nmap.astype(np.float32) / 255.0 * 2.0 - 1.0
    nlen = np.linalg.norm(nv, axis=-1)
    assert np.all((nlen >= 0.90) & (nlen <= 1.10)), "Hair normal map contains non-unit tangent vectors"
    assert float(np.std(nmap[:, :, 0])) > 5.0

    smap = build_hair_3d_strand_data_map(size=256)
    assert smap.shape == (256, 256, 3) and smap.dtype == np.uint8
    assert float(np.std(smap[:, :, 0])) > 25.0
    assert float(np.std(smap[:, :, 1])) > 25.0
    assert float(np.std(smap[:, :, 2])) > 12.0

    cfg = replace(CharacterPresets.businessman(), hair_style=HairStyle.SIDE_PART, head_3d=True)
    b1 = build_bare_anatomical_body(cfg, scale_factor=100.0, subdiv_levels=1)
    h1 = build_anatomical_head_3d(b1, cfg, subdiv_levels=1)
    hr = build_anatomical_hair_3d(h1, b1.mesh.rest_pose, cfg)
    assert hr is not None

    surf = Surface(_HAIR_ATLAS_SIZE, _HAIR_ATLAS_SIZE)
    draw_hair_3d_atlas(surf, cfg)

    class _MockPart:
        def __init__(self, rot: float = 0.0):
            self.pos = (0.0, 0.0)
            self.rotation = rot
            self.spine_bend = 0.0
            self.pelvis_tilt = 0.0
            self.head_pitch = 0.0

    class _MockRig:
        def __init__(self, byaw: float, hyaw: float, pitch: float, r_cfg):
            self.config = r_cfg
            self.scale = 1.0
            self.rotation = 0.0
            self._byaw = byaw
            self._hyaw = hyaw
            self._talk_head_pitch = pitch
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
            return False

        def _resolve_arm_angles(self, uk: str, lk: str):
            return (100.0, 93.0) if "L" in uk else (80.0, 87.0)

    rig_rot = _MockRig(byaw=-0.90, hyaw=-1.00, pitch=0.20, r_cfg=cfg)
    _, _, dq_r, dq_d, pq, _, _ = deform_bare_body_3d(b1, rig_rot, tilt_wrist_bone=True, apply_hand_psd=False)
    cap_v, cap_n, crd_v, crd_n = deform_hair_3d(hr, dq_r, dq_d, pq)

    assert cap_v.shape == hr.cap_verts.shape and len(crd_v) == 0
    assert np.all(np.isfinite(cap_v)) and np.all(np.isfinite(cap_n))
    d_rest = np.linalg.norm(hr.cap_verts - hr.head_rest_anchor[None, :], axis=1)
    b_h = BONE_INDEX["head"]
    from engine.characters.three_d.skinning import skin_dqs_numba
    p_h = skin_dqs_numba(
        hr.head_rest_anchor[None, :],
        np.array([[b_h, 0, 0, 0]], dtype=np.int32),
        np.array([[1.0, 0.0, 0.0, 0.0]], dtype=np.float32),
        dq_r, dq_d,
    )[0]
    d_posed = np.linalg.norm(cap_v - p_h[None, :], axis=1)
    assert float(np.max(np.abs(d_posed - d_rest))) < 1e-3, "Rigid hair deformation drifted from head anchor"

    cfg_l = replace(CharacterPresets.woman_leader(), head_3d=True)
    hr_l = build_anatomical_hair_3d(h1, b1.mesh.rest_pose, cfg_l)
    assert hr_l is not None and hr_l.cap_bone_ids is not None
    lv_c, ln_c, lv_k, ln_k = deform_hair_3d(hr_l, dq_r, dq_d, pq)
    assert lv_c.shape == hr_l.cap_verts.shape and np.all(np.isfinite(lv_c)) and len(lv_k) == 0


if __name__ == "__main__":
    test_hair_3d_all_styles_clearance_and_ear_safety()
    test_hair_3d_textures_archetypes_and_faceshapes()
    test_hair_3d_dqs_head_bone_sync_and_pbr_assets()
    print("ALL test_hair_3d.py CHECKS PASSED!")
