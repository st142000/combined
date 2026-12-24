"""
Feature-Animation Sculpted 3D Hair Groom Engine (`Phase 10D`).

Delivers Pixar / DreamWorks-grade stylized-realistic 3D hair with zero game-engine alpha
cutout noise and zero "swim-cap + round sausage tube" artifacts:
  1. **True Barber-Sculpted Asymmetric Primary Mass (`_build_sculpted_primary_volume`):**
     - Squared/tapered masculine temple & nape fade (feathers flush to skin at the lower nape
       and sideburns — ZERO thick dark rubber-cap edge on Front or Back views!).
     - Asymmetric parietal-to-crown volume lift + crisp sculpted parting terrace (`hair_part_position`).
     - Exact seam-duplicated UVs (`u: 0 -> 1`) & welded normals at `phi = +-pi` (`0.0000` back seam!).
  2. **Shallow Crescent-Blade Sculpted Locks (`_append_sculpted_blade_lock`):**
     - Replaces fat cylindrical tubes with wide, shallow lenticular/crescent-blade cross-sections
       (`height / width ~ 0.22..0.28`) featuring a subtle 3-strand fluted ridge and lateral edges that
       sink invisibly into the underlying mass — ZERO dark worm outlines, ZERO forehead peek gaps!
  3. **Tailored Stylist Silhouettes Per Archetype:**
     - `MEDIUM` (`Gridnum Host`) & `SIDE_PART` (`Businessman`): sleek faded sides + flowing swept
       frontal quiff/fringe + staggered occipital shingle layers on the back.
     - `SHORT` (`Athlete`): crisp athletic high-fade tapering smoothly into scalp skin + short
       textured upward-brushed top crop.
     - `LONG` (`Woman Leader`): natural parted crown flowing seamlessly into a cheek-framing
       S-wave full-wrap drape resting softly over both shoulders & upper back (multi-bone DQS skinned).
     - `SPIKY` (`Child`): cohesive, energetic Pixar tousled golden locks sweeping together across
       forehead and crown (zero isolated antenna cones, warm honey-gold crevice shading).
  4. **Alias-Free Silky Combed-Fiber `1024x1024` Atlas & Periodic `512x512` Normal/Shift Map:**
     - Eliminates high-frequency Moiré grain and bowling-ball glare in favor of a soft, silky
       strand-broken anisotropic studio sheen.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import skia

from ..core.surface import Surface
from ._head_3d import (
    Head3DData,
    HeadLandmarkSpecs,
    _eval_craniofacial_surface,
    _get_ear_archetype_profile,
)
from ._manifold_3d import BONE_INDEX, SkeletonRestPose
from ._skinning_3d import compute_normals_numba, skin_dqs_numba
from .types import HairStyle

_HAIR_ATLAS_SIZE = 1024
_HAIR_NORM_SIZE = 512


def _clamp_u8(v: float) -> int:
    return max(0, min(255, int(round(v))))


def _smoothstep(e0: float, e1: float, x: float) -> float:
    t = max(0.0, min(1.0, (x - e0) / max(1e-6, e1 - e0)))
    return t * t * (3.0 - 2.0 * t)


def _smootherstep(e0: float, e1: float, x: float) -> float:
    t = max(0.0, min(1.0, (x - e0) / max(1e-6, e1 - e0)))
    return t * t * t * (t * (t * 6.0 - 15.0) + 10.0)


@dataclass
class Hair3DData:
    """Complete feature-animation sculpted 3D hair assembly (barber primary mass + blade locks)."""

    # Primary watertight barber-sculpted hair volume (+ continuous drape for LONG / sculpted bun for BUN)
    cap_verts: np.ndarray
    cap_norms: np.ndarray
    cap_colors: np.ndarray
    cap_uvs: np.ndarray
    cap_tris: np.ndarray

    # Shallow crescent-blade sculpted 3D hair locks (edges sink seamlessly into primary mass!)
    card_verts: np.ndarray
    card_norms: np.ndarray
    card_colors: np.ndarray
    card_uvs: np.ndarray
    card_tris: np.ndarray

    head_rest_anchor: np.ndarray
    style_name: str
    clump_count: int = 0
    skull_clearance_min: float = 0.0
    ear_clearance_min: float = 0.0

    # Optional multi-bone DQS skinning arrays (populated for LONG shoulder-draping hair; None = fast rigid head)
    cap_bone_ids: Optional[np.ndarray] = None
    cap_bone_weights: Optional[np.ndarray] = None
    card_bone_ids: Optional[np.ndarray] = None
    card_bone_weights: Optional[np.ndarray] = None


class _CranialSurfaceCache:
    """Fast precomputed `(72 x 35)` bilinear lookup table over `_eval_craniofacial_surface(phi, v_lat)`."""

    def __init__(self, sp: HeadLandmarkSpecs, config: Any):
        self.sp = sp
        self.config = config
        self.n_phi = 72
        self.n_v = 35
        self.v_min = -0.92
        self.v_max = 0.996

        pts = np.zeros((self.n_v, self.n_phi, 3), dtype=np.float64)
        for j in range(self.n_v):
            v_lat = self.v_min + (self.v_max - self.v_min) * (j / float(self.n_v - 1))
            for i in range(self.n_phi):
                phi = -math.pi + (2.0 * math.pi) * (i / float(self.n_phi))
                x, y, z, _ = _eval_craniofacial_surface(phi, v_lat, sp, config, skip_eye_pocket=True)
                pts[j, i] = (x, y, z)

        nrms = np.zeros_like(pts)
        ctr = np.array([0.0, float(sp.head_cy), float(sp.head_cz)], dtype=np.float64)
        for j in range(self.n_v):
            j_lo = max(0, j - 1)
            j_hi = min(self.n_v - 1, j + 1)
            for i in range(self.n_phi):
                if j == self.n_v - 1:
                    nrms[j, i] = (0.0, 1.0, 0.0)
                    continue
                i_lo = (i - 1) % self.n_phi
                i_hi = (i + 1) % self.n_phi
                dp_dv = pts[j_hi, i] - pts[j_lo, i]
                dp_dp = pts[j, i_hi] - pts[j, i_lo]
                n = np.cross(dp_dv, dp_dp)
                nl = float(np.linalg.norm(n))
                if nl < 1e-8:
                    n = pts[j, i] - ctr
                    nl = max(1e-8, float(np.linalg.norm(n)))
                n = n / nl
                if float(np.dot(n, pts[j, i] - ctr)) < 0.0:
                    n = -n
                nrms[j, i] = n

        self.pts = pts
        self.nrms = nrms

        ear_prof = _get_ear_archetype_profile(config)
        pitch = math.radians(ear_prof["pitch_deg"])
        self.ear_cp = math.cos(pitch)
        self.ear_sp = math.sin(pitch)
        self.ear_cx = float(sp.rx) * 0.97 + float(sp.ear_w) * 0.48
        self.ear_ey = float(sp.ear_y)
        self.ear_ez = float(sp.ear_z)
        self.ear_eh = float(sp.ear_h)
        self.ear_ew = float(sp.ear_w)
        self.anchors = _compute_ear_hairline_anchors(sp, config)

    def eval_pos_nrm(self, phi: float, v_lat: float) -> Tuple[np.ndarray, np.ndarray]:
        """Fast bilinear evaluation of `(pos, outward_normal)` on the anatomical craniofacial surface."""
        phi_w = (phi + math.pi) % (2.0 * math.pi) - math.pi
        fu = ((phi_w + math.pi) / (2.0 * math.pi)) * float(self.n_phi)
        i0 = int(math.floor(fu)) % self.n_phi
        i1 = (i0 + 1) % self.n_phi
        tu = fu - math.floor(fu)

        vc = max(self.v_min, min(self.v_max, v_lat))
        fv = ((vc - self.v_min) / (self.v_max - self.v_min)) * float(self.n_v - 1)
        j0 = min(self.n_v - 2, max(0, int(math.floor(fv))))
        j1 = j0 + 1
        tv = max(0.0, min(1.0, fv - j0))

        w00 = (1.0 - tu) * (1.0 - tv)
        w10 = tu * (1.0 - tv)
        w01 = (1.0 - tu) * tv
        w11 = tu * tv

        p = (
            self.pts[j0, i0] * w00 + self.pts[j0, i1] * w10
            + self.pts[j1, i0] * w01 + self.pts[j1, i1] * w11
        )
        n = (
            self.nrms[j0, i0] * w00 + self.nrms[j0, i1] * w10
            + self.nrms[j1, i0] * w01 + self.nrms[j1, i1] * w11
        )
        nl = float(np.linalg.norm(n))
        return p, (n / nl if nl > 1e-8 else np.array([0.0, 1.0, 0.0], dtype=np.float64))

    def project_outside_skull_and_ears(
        self,
        pt: np.ndarray,
        min_skull_clear: float,
        ear_clear: float,
        avoid_ears: bool = True,
        avoid_face: bool = False,
    ) -> np.ndarray:
        """Analytically keeps hair strictly outside skull, ears, neck/shoulders, and anterior face corridor."""
        p = pt.astype(np.float64).copy()
        sp = self.sp
        cy, cz = float(sp.head_cy), float(sp.head_cz)
        rx, ry = max(1e-4, float(sp.rx)), max(1e-4, float(sp.ry))
        rz_f, rz_b = max(1e-4, float(sp.rz_front)), max(1e-4, float(sp.rz_back))

        if avoid_face and (float(sp.chin_y) - 1.0 <= p[1] <= float(sp.brow_y) + ry * 0.14):
            z_face_cut = float(sp.head_cz) + rz_f * 0.44
            if p[2] > z_face_cut:
                sgn_x = 1.0 if p[0] >= 0.0 else -1.0
                min_x = rx * 0.90
                if abs(p[0]) < min_x:
                    p[0] = sgn_x * min_x
                p[2] = min(p[2], z_face_cut + (abs(p[0]) - min_x) * 0.35)

        if p[1] >= float(sp.chin_y) - ry * 0.10:
            dz = p[2] - cz
            rz_loc = rz_f if dz >= 0.0 else rz_b
            phi = math.atan2(p[0] / rx, dz / rz_loc)
            dy_n = max(-0.985, min(0.985, (p[1] - cy) / max(1e-4, ry * 1.06)))
            v_lat = math.asin(dy_n) / (0.5 * math.pi)
            sk_p, sk_n = self.eval_pos_nrm(phi, v_lat)
            signed_d = float(np.dot(p - sk_p, sk_n))
            if signed_d < min_skull_clear:
                p = p + sk_n * (min_skull_clear - signed_d)

        if p[1] < float(sp.chin_y) + 1.5:
            nk_r_x = float(sp.neck_rx) * 1.18
            nk_r_z = float(sp.neck_rz) * 1.18
            t_sh = _smootherstep(float(sp.neck_base_y) + 2.5, float(sp.neck_base_y) - 9.5, p[1])
            rx_blk = nk_r_x * (1.0 - t_sh) + (rx * 1.32) * t_sh
            rz_blk = nk_r_z * (1.0 - t_sh) + (rz_b * 0.84) * t_sh
            zc_blk = float(sp.neck_zc) * (1.0 - t_sh) + 0.0 * t_sh
            dx_b = p[0] / max(1.0, rx_blk)
            dz_b = (p[2] - zc_blk) / max(1.0, rz_blk)
            q_b = dx_b * dx_b + dz_b * dz_b
            if 1e-6 < q_b < 1.0:
                sc_b = 1.0 / math.sqrt(q_b)
                p[0] *= sc_b
                p[2] = zc_blk + (p[2] - zc_blk) * sc_b

        if avoid_ears and abs(p[0]) > rx * 0.68:
            sgn = 1.0 if p[0] >= 0.0 else -1.0
            dy_e = p[1] - self.ear_ey
            dz_e = p[2] - self.ear_ez
            up_e = dy_e * self.ear_cp + dz_e * self.ear_sp
            fwd_e = -dy_e * self.ear_sp + dz_e * self.ear_cp
            dx_e = (p[0] - sgn * self.ear_cx) * sgn
            rad_x = self.ear_ew * 0.98 + ear_clear
            rad_y = self.ear_eh * 0.58 + ear_clear
            rad_z = self.ear_eh * 0.38 + ear_clear
            q_e = (dx_e / rad_x) ** 2 + (up_e / rad_y) ** 2 + (fwd_e / rad_z) ** 2
            if 1e-6 < q_e < 1.0:
                rq = math.sqrt(q_e)
                push = (1.0 / rq) - 1.0
                d_lat = max(0.0, dx_e) * push + rad_x * 0.42 * (1.0 - rq)
                d_up = up_e * push * 0.45
                d_fwd = fwd_e * push * 0.35
                p[0] += sgn * d_lat
                p[1] += d_up * self.ear_cp - d_fwd * self.ear_sp
                p[2] += d_up * self.ear_sp + d_fwd * self.ear_cp

        return p


def _compute_ear_hairline_anchors(
    sp: Optional[HeadLandmarkSpecs],
    config: Any = None,
) -> Dict[str, float]:
    """
    Analytically computes the exact cranial `(phi, v_lat)` coordinates of the welded 3D ear's
    anterior border (`phi_ant`), superior helix apex (`phi_top`, `vl_top`), posterior rim (`phi_post`),
    and mid-tragus level (`vl_tragus`) directly from `HeadLandmarkSpecs`.
    Guarantees sideburns ALWAYS sit directly in front of the ears and ear arches hug the top crease
    across ALL 5 `FaceShape`s and ALL 5 `BodyType`s!
    """
    if sp is None:
        return {
            "phi_ant": 1.50, "phi_sb": 1.38, "phi_top": 1.77, "phi_post": 1.88,
            "vl_top": 0.09, "vl_tragus": -0.10,
        }
    ear_prof = _get_ear_archetype_profile(config)
    pitch = math.radians(ear_prof["pitch_deg"])
    cp, sp_p = math.cos(pitch), math.sin(pitch)
    eh = float(sp.ear_h)
    ey, ez = float(sp.ear_y), float(sp.ear_z)
    cy, cz = float(sp.head_cy), float(sp.head_cz)
    ry = max(1e-4, float(sp.ry))
    rzf, rzb = max(1e-4, float(sp.rz_front)), max(1e-4, float(sp.rz_back))

    # Anterior preauricular edge (`du = +1.0, dv = -0.10`)
    w_ant = eh * 0.245
    y_ant = ey + (-0.10 * eh * 0.542) * cp - w_ant * sp_p
    z_ant = ez + (-0.10 * eh * 0.542) * sp_p + w_ant * cp
    # Superior helix apex (`du = -0.05, dv = +0.96`)
    y_top = ey + (0.96 * eh * 0.542) * cp - (-0.04 * eh) * sp_p
    z_top = ez + (0.96 * eh * 0.542) * sp_p + (-0.04 * eh) * cp
    # Posterior helix rim (`du = -1.0, dv = +0.10`)
    w_post = eh * 0.265
    y_post = ey + (0.10 * eh * 0.542) * cp - (-w_post) * sp_p
    z_post = ez + (0.10 * eh * 0.542) * sp_p + (-w_post) * cp

    def _to_phi_vl(y_p: float, z_p: float) -> Tuple[float, float]:
        dz = z_p - cz
        rz = rzf if dz >= 0.0 else rzb
        sin_p = max(-0.98, min(0.98, (y_p - cy) / ry))
        vl = math.asin(sin_p) / (0.5 * math.pi)
        cos_p = math.sqrt(max(0.06, 1.0 - sin_p * sin_p))
        dz_n = max(-0.98, min(0.98, dz / max(1e-4, rz * cos_p)))
        sin_phi = math.sqrt(max(0.01, 1.0 - dz_n * dz_n))
        return math.atan2(sin_phi, dz_n), vl

    phi_ant, _ = _to_phi_vl(y_ant, z_ant)
    phi_top, vl_top = _to_phi_vl(y_top, z_top)
    phi_post, _ = _to_phi_vl(y_post, z_post)
    _, vl_tragus = _to_phi_vl(ey - 0.10 * eh, z_ant)
    # Place sideburn centerline ~1.3u directly in front of the ear's anterior border!
    phi_sb = max(1.18, phi_ant - 0.115)
    return {
        "phi_ant": float(phi_ant),
        "phi_sb": float(phi_sb),
        "phi_top": float(phi_top),
        "phi_post": float(phi_post),
        "vl_top": float(vl_top),
        "vl_tragus": float(vl_tragus),
    }


def _hairline_vlat(
    phi: float,
    style: HairStyle,
    part_pos: float,
    sp: Optional[HeadLandmarkSpecs] = None,
    config: Any = None,
    anchors: Optional[Dict[str, float]] = None,
) -> float:
    """
    Landmark-anchored anatomical barber hairline latitude `v_lat` at azimuth `phi`:
      - Forehead hairline (`0 .. phi_corner`): natural curved frontal contour with soft temporal corners
      - Pre-auricular sideburn (`phi_sb` = ~1.3u directly ahead of the ear): descends neatly to
        mid-tragus level (`vl_tragus`) — ZERO bald desert between sideburn and ear!
      - Supra-auricular ear arch (`phi_top`): hugs tightly just above the superior helix apex (`vl_top + 0.04`)
      - Retroauricular mastoid & soft nape (`phi_post .. pi`): drops cleanly behind the ear into a
        smooth anatomical nape line!
    """
    ap = abs(phi)
    if style == HairStyle.MOHAWK:
        t_b = _smootherstep(0.45, 2.75, ap)
        return 0.44 * (1.0 - t_b) + (-0.30) * t_b

    anc = anchors if anchors is not None else _compute_ear_hairline_anchors(sp, config)
    phi_ant = anc["phi_ant"]
    phi_sb = anc["phi_sb"]
    phi_top = anc["phi_top"]
    phi_post = anc["phi_post"]
    vl_top = anc["vl_top"]
    vl_tragus = anc["vl_tragus"]

    phi_corner = max(0.74, phi_sb - 0.54)
    temple_rec = 0.044 * math.exp(-0.5 * ((ap - phi_corner) / 0.22) ** 2)
    widow_dip = -0.020 * math.exp(-0.5 * (ap / 0.28) ** 2)
    part_phi = max(-0.85, min(0.85, part_pos)) * 0.72
    part_notch = 0.020 * math.exp(-0.5 * ((phi - part_phi) / 0.14) ** 2)

    if style == HairStyle.SHORT:
        v_fore = 0.42 + temple_rec * 0.90 + widow_dip
        v_sb_tip = vl_tragus + 0.045
        v_ear_clear = vl_top + 0.052
        v_nape_mid = -0.24
    elif style == HairStyle.SIDE_PART:
        v_fore = 0.41 + temple_rec + widow_dip + part_notch
        v_sb_tip = vl_tragus + 0.010
        v_ear_clear = vl_top + 0.040
        v_nape_mid = -0.30
    elif style == HairStyle.SPIKY:
        v_fore = 0.37 + temple_rec * 0.55 + widow_dip
        v_sb_tip = vl_tragus + 0.040
        v_ear_clear = vl_top + 0.048
        v_nape_mid = -0.28
    elif style == HairStyle.BUN:
        v_fore = 0.43 + temple_rec * 0.45 + widow_dip
        v_sb_tip = vl_top + 0.010
        v_ear_clear = vl_top + 0.040
        v_nape_mid = -0.26
    elif style == HairStyle.LONG:
        v_fore = 0.40 + temple_rec * 0.40 + widow_dip + part_notch * 0.80
        v_sb_tip = vl_tragus + 0.020
        v_ear_clear = vl_top + 0.038
        v_nape_mid = -0.34
    else:
        # MEDIUM (`gridnum` signature presenter cut)
        v_fore = 0.40 + temple_rec * 0.72 + widow_dip + part_notch
        v_sb_tip = vl_tragus + 0.005
        v_ear_clear = vl_top + 0.038
        v_nape_mid = -0.31

    nape_curve = v_nape_mid - 0.045 * math.exp(-0.5 * ((math.pi - ap) / 0.58) ** 2)

    if ap <= phi_sb:
        # Forehead smoothly descends into the tapered sideburn tab directly ahead of the ear!
        t_to_sb = _smootherstep(phi_corner + 0.16, phi_sb, ap)
        v_lat = v_fore * (1.0 - t_to_sb) + v_sb_tip * t_to_sb
    elif ap <= phi_top:
        # Tightly climbs from sideburn tip (`phi_sb`) right around front helix root to ear-top crease (`phi_top`)!
        t_up_ear = _smootherstep(phi_sb + 0.035, phi_ant + 0.14, ap)
        v_lat = v_sb_tip * (1.0 - t_up_ear) + v_ear_clear * t_up_ear
    else:
        # Hugs behind the ear (`phi_top .. phi_post`) and sweeps smoothly down into the curved occipital nape!
        t_to_nape = _smootherstep(phi_top + 0.05, phi_post + 0.34, ap)
        v_lat = v_ear_clear * (1.0 - t_to_nape) + nape_curve * t_to_nape

    return float(v_lat)


def _eval_primary_thickness_and_ao(
    phi: float,
    tv: float,
    style: HairStyle,
    part_phi: float,
    vol: float,
    hh: float,
    texture: str,
    is_light_hair: bool = False,
) -> Tuple[float, float]:
    """
    Barber-sculpted primary hair mass field returning `(radial_lift, vertex_ao)`:
      - **Feathered Zero-Lip Barber Taper:** At lower temples & nape (`|phi| > 0.75`), hair thickness
        feathers smoothly to `+0.02u` flush with skin (ZERO thick dark rubber rim on Back View!).
      - **Asymmetric Parietal & Crown Volume:** Squared/tapered sides rising smoothly into an intentional
        swept top silhouette (NOT a uniform spherical helmet!).
    """
    ap = abs(phi)
    if tv <= 0.001:
        # Flush-tucked perimeter edge (zero floating gap, zero thick visor or boxy nape lip!)
        return -hh * 0.0010, (0.91 if is_light_hair else 0.88)

    # Smooth C2 organic barber feather ramps:
    #   - Forehead (`ap < 0.88`): gradual convex S-ramp over `tv in [0..0.38]` (ELIMINATES stiff visor ledge!)
    #   - Sideburns, ear arch & nape (`ap > 1.25`): silky long `sin^2.2` fade over `tv in [0..0.48]`
    #     (ELIMINATES boxy 90-deg shelf at the back nape in Profile & Back views!)
    is_back_or_side = _smoothstep(0.88, 1.32, ap)
    t_fr = max(0.0, min(1.0, tv / 0.38))
    front_bevel = (math.sin(0.5 * math.pi * t_fr)) ** 1.55
    t_bf = max(0.0, min(1.0, tv / 0.48))
    barber_fade = (math.sin(0.5 * math.pi * t_bf)) ** 2.20
    edge_env = front_bevel * (1.0 - is_back_or_side) + barber_fade * is_back_or_side

    t_parietal = _smootherstep(0.18, 0.62, tv)
    t_crown = _smootherstep(0.40, 0.84, tv)
    t_front = math.exp(-0.5 * (ap / 1.00) ** 2)
    t_temple = math.exp(-0.5 * ((ap - 1.25) / 0.42) ** 2)
    t_back = _smootherstep(1.60, 2.50, ap)
    sweep_dir = 1.0 if part_phi <= 0.0 else -1.0
    sweep_side = _smootherstep(-0.08, 0.68, (phi - part_phi) * sweep_dir)

    if style == HairStyle.SHORT:
        # Crisp athletic high-fade: ultra-tight sides & nape (`0.08..0.28u`), squared upper parietal, neat cropped top!
        low_t = hh * (0.0035 + 0.0025 * t_back)
        mid_t = hh * (0.014 + 0.012 * t_front) * vol
        top_t = hh * (0.036 + 0.014 * t_front) * vol
        base_lift = low_t * (1.0 - t_parietal) + (mid_t * (1.0 - t_crown) + top_t * t_crown) * t_parietal
    elif style == HairStyle.SIDE_PART:
        # Executive side-part: clean tapered sides/nape (`0.14..0.38u`), squared parietal, asymmetric swept crown!
        low_t = hh * (0.0055 + 0.0035 * t_back)
        mid_t = hh * (0.022 + 0.014 * sweep_side + 0.008 * t_temple) * vol
        top_t = hh * (0.044 + 0.020 * sweep_side * t_front) * vol
        base_lift = low_t * (1.0 - t_parietal) + (mid_t * (1.0 - t_crown) + top_t * t_crown) * t_parietal
    elif style == HairStyle.MEDIUM:
        # Modern studio presenter (`gridnum`): clean tapered nape & ear arch -> sculpted parietal lift -> swept top!
        low_t = hh * (0.0065 + 0.0045 * t_back)
        mid_t = hh * (0.026 + 0.014 * sweep_side + 0.010 * t_temple) * vol
        top_t = hh * (0.048 + 0.018 * sweep_side * t_front) * vol
        base_lift = low_t * (1.0 - t_parietal) + (mid_t * (1.0 - t_crown) + top_t * t_crown) * t_parietal
    elif style == HairStyle.SPIKY:
        # Cohesive Pixar tousled golden silhouette: tapered lower nape/sides -> energetic lifted crown!
        low_t = hh * (0.0070 + 0.0040 * t_back)
        mid_t = hh * (0.026 + 0.010 * t_front) * vol
        top_t = hh * (0.046 + 0.014 * t_front) * vol
        base_lift = low_t * (1.0 - t_parietal) + (mid_t * (1.0 - t_crown) + top_t * t_crown) * t_parietal
    elif style == HairStyle.LONG:
        # Soft parted crown with natural root lift flowing cleanly into cheek-framing & back drape!
        low_t = hh * (0.016 + 0.014 * t_back) * vol
        mid_t = hh * (0.036 + 0.010 * sweep_side) * vol
        top_t = hh * (0.044 + 0.010 * t_front) * vol
        base_lift = low_t * (1.0 - t_parietal) + (mid_t * (1.0 - t_crown) + top_t * t_crown) * t_parietal
    elif style == HairStyle.BUN:
        low_t = hh * (0.008 + 0.004 * t_back)
        top_t = hh * 0.030 * vol
        base_lift = low_t * (1.0 - t_parietal) + top_t * t_parietal
    else:
        low_t = hh * 0.010
        top_t = hh * 0.056 * vol
        base_lift = low_t * (1.0 - t_parietal) + top_t * t_parietal

    # Sculpted natural parting terrace (subtle, organic, never a harsh dark trench!)
    part_dip = 0.0
    part_ao = 1.0
    if style in (HairStyle.SIDE_PART, HairStyle.MEDIUM, HairStyle.LONG):
        d_part = phi - part_phi
        while d_part > math.pi:
            d_part -= 2.0 * math.pi
        while d_part < -math.pi:
            d_part += 2.0 * math.pi
        part_w = 0.15 if style == HairStyle.SIDE_PART else 0.18
        part_env = math.exp(-0.5 * (d_part / part_w) ** 2) * _smoothstep(0.05, 0.22, tv) * (1.0 - _smoothstep(0.74, 0.94, tv))
        part_dip = -base_lift * (0.36 if style == HairStyle.SIDE_PART else 0.28) * part_env
        part_ao = 1.0 - (0.08 if is_light_hair else 0.12) * part_env

    # Soft periodic combed-bundle sculpting (strictly integer harmonics in `phi` -> 0.000 back seam!)
    tex_mul = 1.45 if texture in ("wavy", "curly") else (1.70 if texture == "coily" else 1.0)
    flute_env = _smoothstep(0.12, 0.38, tv) * (1.0 - _smoothstep(0.84, 0.99, tv))
    phi_flow = phi + 0.18 * math.sin(phi) * (1.0 - tv)
    flute_wave = (
        0.56 * math.cos(14.0 * phi_flow)
        + 0.30 * math.cos(22.0 * phi_flow + 1.1)
        + 0.14 * math.sin(30.0 * phi_flow - 0.7)
    )
    flute_amp = hh * (0.0022 if style == HairStyle.SHORT else 0.0038) * tex_mul * flute_env
    flute_ao = 1.0 + (0.035 if is_light_hair else 0.050) * flute_wave * flute_env

    lift = max(hh * 0.0016, hh * 0.0016 * (1.0 - edge_env) + (base_lift + part_dip + flute_wave * flute_amp) * edge_env)
    ao_base = (0.90 + 0.10 * _smoothstep(0.0, 0.28, tv)) if is_light_hair else (0.86 + 0.14 * _smoothstep(0.0, 0.28, tv))
    ao = ao_base * part_ao * flute_ao
    return float(lift), float(max(0.76, min(1.05, ao)))


def _build_sculpted_primary_volume(
    cache: _CranialSurfaceCache,
    style: HairStyle,
    part_pos: float,
    vol: float,
    texture: str,
    hair_rgb: Tuple[int, int, int],
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Builds the seamless barber-sculpted primary hair mass (`73 x 28`) with 0.0000 back-view seam."""
    sp = cache.sp
    hh = float(sp.head_h)
    luma = (0.299 * hair_rgb[0] + 0.587 * hair_rgb[1] + 0.114 * hair_rgb[2]) / 255.0
    is_light = (luma > 0.52)

    is_mohawk = (style == HairStyle.MOHAWK)
    n_phi = 72 if not is_mohawk else 18
    n_lat = 28
    wrap_phi = (not is_mohawk)
    n_cols = (n_phi + 1) if wrap_phi else n_phi

    eff_part = part_pos
    if style == HairStyle.SIDE_PART and abs(eff_part) < 0.08:
        eff_part = -0.46
    elif style == HairStyle.MEDIUM and abs(eff_part) < 0.08:
        eff_part = -0.34
    elif style == HairStyle.LONG and abs(eff_part) < 0.08:
        eff_part = -0.24
    part_phi = max(-0.85, min(0.85, eff_part)) * 0.78

    verts: List[List[float]] = []
    cols: List[List[float]] = []
    uvs: List[List[float]] = []
    tris: List[List[int]] = []

    grid_idx = np.zeros((n_lat, n_cols), dtype=np.int32)
    for j in range(n_lat):
        tv = j / float(n_lat - 1)
        tv_e = 0.58 * (tv ** 1.30) + 0.42 * tv
        for i in range(n_cols):
            phi = (-math.pi + (2.0 * math.pi) * (i / float(n_phi))) if wrap_phi else (
                -0.36 + 0.72 * (i / float(n_cols - 1))
            )
            v_lo = _hairline_vlat(phi, style, eff_part, anchors=cache.anchors)
            v_lat = v_lo + (0.986 - v_lo) * (tv_e ** 0.90)
            sk_p, sk_n = cache.eval_pos_nrm(phi, v_lat)
            lift, ao = _eval_primary_thickness_and_ao(phi, tv_e, style, part_phi, vol, hh, texture, is_light_hair=is_light)
            p = sk_p + sk_n * lift
            grid_idx[j, i] = len(verts)
            verts.append([float(p[0]), float(p[1]), float(p[2])])
            cols.append([ao, ao, ao, 1.0])
            u_val = (i / float(n_phi)) if wrap_phi else (i / float(max(1, n_cols - 1)))
            v_val = 0.04 + 0.92 * (1.0 - tv_e)
            uvs.append([float(u_val), float(v_val)])

    p_top, n_top = cache.eval_pos_nrm(0.0, 0.996)
    lift_top, ao_top = _eval_primary_thickness_and_ao(0.0, 1.0, style, part_phi, vol, hh, texture, is_light_hair=is_light)
    p_top = p_top + n_top * lift_top
    v_pole = len(verts)
    verts.append([float(p_top[0]), float(p_top[1]), float(p_top[2])])
    cols.append([ao_top, ao_top, ao_top, 1.0])
    uvs.append([0.5, 0.02])

    for j in range(n_lat - 1):
        for i in range(n_cols - 1):
            a, b = int(grid_idx[j, i]), int(grid_idx[j, i + 1])
            c, d = int(grid_idx[j + 1, i + 1]), int(grid_idx[j + 1, i])
            tris.append([a, b, c])
            tris.append([a, c, d])

    j_top = n_lat - 1
    for i in range(n_cols - 1):
        tris.append([int(grid_idx[j_top, i]), int(grid_idx[j_top, i + 1]), v_pole])

    n_dome_t = len(tris)
    if style == HairStyle.LONG:
        _append_long_hair_drape_shell(cache, part_phi, vol, texture, verts, cols, uvs, tris)
    if style == HairStyle.BUN:
        _append_sculpted_bun_volume(cache, vol, verts, cols, uvs, tris)

    v_arr = np.asarray(verts, dtype=np.float32)
    t_arr = np.asarray(tris, dtype=np.int32)
    n_arr = compute_normals_numba(v_arr, t_arr)

    ctr_h = np.array([0.0, float(sp.head_cy), float(sp.head_cz)], dtype=np.float32)
    n_dome_v = v_pole + 1
    dots = np.sum(n_arr[:n_dome_v] * (v_arr[:n_dome_v] - ctr_h[None, :]), axis=1)
    if float(np.mean(dots)) < 0.0:
        t_arr[:n_dome_t] = t_arr[:n_dome_t, [0, 2, 1]]
        n_arr = compute_normals_numba(v_arr, t_arr)

    if wrap_phi:
        for j in range(n_lat):
            i0 = int(grid_idx[j, 0])
            i1 = int(grid_idx[j, n_cols - 1])
            avg_n = n_arr[i0] + n_arr[i1]
            al = float(np.linalg.norm(avg_n))
            if al > 1e-6:
                avg_n /= al
                n_arr[i0] = avg_n
                n_arr[i1] = avg_n
        n_arr[v_pole] = np.array([0.0, 1.0, 0.0], dtype=np.float32)

    return v_arr, n_arr, np.asarray(cols, dtype=np.float32), np.asarray(uvs, dtype=np.float32), t_arr


def _append_long_hair_drape_shell(
    cache: _CranialSurfaceCache,
    part_phi: float,
    vol: float,
    texture: str,
    out_v: List[List[float]],
    out_c: List[List[float]],
    out_uv: List[List[float]],
    out_t: List[List[int]],
) -> None:
    """
    Appends a lush, continuous, cheek-hugging sculpted S-wave shoulder drape shell for `HairStyle.LONG`:
      - Sweeps forward around BOTH cheeks & jawline (`ang_b in [-2.12 .. +2.12]` -> closes the hollow
        cheek-to-drape gap visible in 3/4 view!) while staying clear of eyes, nose, and lips.
      - Softly scalloped salon-layered hem resting organically over the clavicles & upper back.
    """
    sp = cache.sp
    hh = float(sp.head_h)
    rx = float(sp.rx)
    rz_b = float(sp.rz_back)
    cz = float(sp.head_cz)

    n_u = 42
    n_v = 20
    y_top_back = float(sp.head_cy) + float(sp.ry) * 0.28
    y_hem_base = float(sp.chin_y) - hh * 0.30

    outer_grid = np.zeros((n_v, n_u), dtype=np.int32)
    inner_grid = np.zeros((n_v, n_u), dtype=np.int32)

    for j in range(n_v):
        tv = j / float(n_v - 1)
        for i in range(n_u):
            tu = i / float(n_u - 1)
            # Wide wrap `+-2.10 rad` from back center -> front borders frame the cheekbones softly!
            ang_b = (tu - 0.5) * (2.0 * 2.10)
            edge_frac = abs(tu - 0.5) * 2.0  # 0 at center back, 1 at anterior face-framing edges

            # Soft U-shaped layered hem: gently shorter & tapered at front framing edges
            edge_lift = hh * 0.11 * (edge_frac ** 2.0)
            scallop = hh * 0.015 * math.sin(tu * 12.0 * math.pi) * _smoothstep(0.60, 1.0, tv)
            y_j = y_top_back * (1.0 - tv) + (y_hem_base + edge_lift + scallop) * tv

            # Graceful Pixar S-wave silhouette (hugs cheeks softly, curves inward at neck, waves gently over shoulders)
            cheek_hug = -hh * 0.032 * (edge_frac ** 1.6) * math.sin(math.pi * _smoothstep(0.10, 0.72, tv))
            neck_in = -hh * 0.020 * math.sin(math.pi * _smoothstep(0.18, 0.72, tv))
            sh_flare = hh * 0.038 * _smootherstep(0.50, 1.0, tv) * vol
            s_wave_r = hh * (0.020 if texture == "straight" else 0.034) * math.sin(tv * 2.2 * math.pi + tu * 2.0 * math.pi) * _smoothstep(0.22, 0.58, tv)
            flute_r = hh * 0.007 * math.cos(tu * 18.0 * math.pi + tv * 1.2) * _smoothstep(0.12, 0.35, tv)

            rad_x = rx * (1.07 + 0.08 * _smoothstep(0.0, 0.38, tv)) * vol + cheek_hug + neck_in + sh_flare + s_wave_r + flute_r
            rad_z = rz_b * (1.07 + 0.06 * _smoothstep(0.0, 0.38, tv)) * vol + neck_in * 0.6 + sh_flare * 0.7 + s_wave_r * 0.8 + flute_r
            px = math.sin(ang_b) * rad_x
            pz = cz - math.cos(ang_b) * rad_z

            out_dir = np.array([math.sin(ang_b), 0.0, -math.cos(ang_b)], dtype=np.float64)
            # Softly tapered thickness at anterior framing edges (`1 - 0.78*edge^2`) so edges read light & airy!
            shell_t = hh * 0.052 * math.sin(math.pi * max(0.04, min(0.96, tv ** 0.84))) * (1.0 - 0.76 * (edge_frac ** 2.2))

            p_out = np.array([px, y_j, pz], dtype=np.float64)
            p_out = cache.project_outside_skull_and_ears(
                p_out, min_skull_clear=hh * 0.012, ear_clear=hh * 0.018, avoid_ears=True, avoid_face=True,
            )
            p_in = p_out - out_dir * shell_t
            p_in = cache.project_outside_skull_and_ears(
                p_in, min_skull_clear=hh * 0.004, ear_clear=hh * 0.010, avoid_ears=True, avoid_face=True,
            )

            ao_out = (0.88 + 0.12 * _smoothstep(0.0, 0.30, tv)) * (1.0 + 0.045 * math.cos(tu * 18.0 * math.pi + tv * 1.2))
            ao_in = 0.72 + 0.14 * tv

            outer_grid[j, i] = len(out_v)
            out_v.append([float(p_out[0]), float(p_out[1]), float(p_out[2])])
            out_c.append([float(ao_out), float(ao_out), float(ao_out), 1.0])
            out_uv.append([float(tu), float(0.08 + 0.88 * tv)])

            inner_grid[j, i] = len(out_v)
            out_v.append([float(p_in[0]), float(p_in[1]), float(p_in[2])])
            out_c.append([float(ao_in), float(ao_in), float(ao_in), 1.0])
            out_uv.append([float(tu), float(0.08 + 0.88 * tv)])

    # Outer surface (strictly outward normals)
    for j in range(n_v - 1):
        for i in range(n_u - 1):
            a, b = int(outer_grid[j, i]), int(outer_grid[j, i + 1])
            c, d = int(outer_grid[j + 1, i + 1]), int(outer_grid[j + 1, i])
            out_t.append([a, b, c])
            out_t.append([a, c, d])
    # Inner surface
    for j in range(n_v - 1):
        for i in range(n_u - 1):
            a, b = int(inner_grid[j, i]), int(inner_grid[j, i + 1])
            c, d = int(inner_grid[j + 1, i + 1]), int(inner_grid[j + 1, i])
            out_t.append([a, c, b])
            out_t.append([a, d, c])
    # Watertight bottom hem & tapered side seams
    j_bot = n_v - 1
    for i in range(n_u - 1):
        a, b = int(outer_grid[j_bot, i]), int(outer_grid[j_bot, i + 1])
        c, d = int(inner_grid[j_bot, i + 1]), int(inner_grid[j_bot, i])
        out_t.append([a, c, b])
        out_t.append([a, d, c])
    for j in range(n_v - 1):
        a, b = int(outer_grid[j, 0]), int(outer_grid[j + 1, 0])
        c, d = int(inner_grid[j + 1, 0]), int(inner_grid[j, 0])
        out_t.append([a, c, b])
        out_t.append([a, d, c])
        a, b = int(outer_grid[j, n_u - 1]), int(outer_grid[j + 1, n_u - 1])
        c, d = int(inner_grid[j + 1, n_u - 1]), int(inner_grid[j, n_u - 1])
        out_t.append([a, b, c])
        out_t.append([a, c, d])


def _append_sculpted_bun_volume(
    cache: _CranialSurfaceCache,
    vol: float,
    out_v: List[List[float]],
    out_c: List[List[float]],
    out_uv: List[List[float]],
    out_t: List[List[int]],
) -> None:
    """Appends a solid spiral-fluted 3D chignon bun seated cleanly on the upper occiput."""
    hh = float(cache.sp.head_h)
    bun_c, bun_n = cache.eval_pos_nrm(math.pi, 0.28)
    bun_r = hh * 0.165 * vol
    center = bun_c + bun_n * (bun_r * 0.62)

    n_u, n_v = 28, 16
    grid = np.zeros((n_v, n_u + 1), dtype=np.int32)
    for j in range(n_v):
        tv = j / float(n_v - 1)
        lat = -0.45 * math.pi + 0.94 * math.pi * tv
        cl, sl = math.cos(lat), math.sin(lat)
        for i in range(n_u + 1):
            tu = i / float(n_u)
            th = tu * 2.0 * math.pi
            flute = 1.0 + 0.055 * math.sin(6.0 * th + tv * 5.2) * math.sin(math.pi * tv)
            p = center + np.array([
                bun_r * 1.04 * flute * cl * math.cos(th),
                bun_r * 0.96 * flute * cl * math.sin(th),
                -bun_r * 0.80 * flute * sl,
            ], dtype=np.float64)
            ao = (0.82 + 0.18 * tv) * (1.0 + 0.04 * math.sin(6.0 * th + tv * 5.2))
            grid[j, i] = len(out_v)
            out_v.append([float(p[0]), float(p[1]), float(p[2])])
            out_c.append([float(ao), float(ao), float(ao), 1.0])
            out_uv.append([float(tu), float(tv)])

    for j in range(n_v - 1):
        for i in range(n_u):
            a, b = int(grid[j, i]), int(grid[j, i + 1])
            c, d = int(grid[j + 1, i + 1]), int(grid[j + 1, i])
            out_t.append([a, b, c])
            out_t.append([a, c, d])


def _append_sculpted_blade_lock(
    out_v: List[List[float]],
    out_c: List[List[float]],
    out_uv: List[List[float]],
    out_t: List[List[int]],
    spine_pts: np.ndarray,
    spine_nrms: np.ndarray,
    half_widths: np.ndarray,
    crest_heights: np.ndarray,
    tint_rgb: Tuple[float, float, float],
    root_ao: float,
    tip_ao: float,
    cache: _CranialSurfaceCache,
    min_skull_clear: float,
    ear_clear: float,
    avoid_ears: bool = True,
    avoid_face: bool = False,
    flush_tip: bool = False,
) -> None:
    """
    Extrudes a **shallow, wide, lenticular crescent-blade sculpted 3D hair lock** along `spine_pts`:
      - 9-point cross-section across the width (`s in [-1..+1]`) where lateral edges tuck softly down
        (`h = -0.24`) into the underlying hair mass while the top arch rises smoothly to a subtly
        3-strand-fluted crest (`h = +1.0`) — ZERO cylindrical worm outlines & ZERO hard dark seams!
      - Closed flat underside & crisp pointed tip apex so every lock is solid watertight MSAA geometry.
    """
    n_seg = len(spine_pts)
    if n_seg < 3:
        return

    sp = cache.sp
    # 10-vertex closed crescent-blade ring: 7 top crest stations (`-1 -> +1`) + 3 tucked underside stations (`+0.55 -> -0.55`)
    # Top has subtle 3-strand sculpted fluting so each wide lock reads like combed sub-strands, NOT a smooth sausage!
    ring_s = (-1.00, -0.72, -0.36, 0.00, +0.36, +0.72, +1.00, +0.56, 0.00, -0.56, -1.00)
    ring_h = (-0.20, +0.42, +0.78, +1.00, +0.78, +0.42, -0.20, -0.30, -0.32, -0.30, -0.20)
    ring_ao = (0.88, 0.96, 1.00, 1.03, 1.00, 0.96, 0.88, 0.84, 0.82, 0.84, 0.88)
    ring_u = (0.00, 0.16, 0.34, 0.50, 0.66, 0.84, 1.00, 0.78, 0.50, 0.22, 0.00)
    n_ring = len(ring_s) - 1  # 10 quads around closed perimeter
    ring_cols = n_ring + 1

    tangents = np.zeros_like(spine_pts, dtype=np.float64)
    for k in range(n_seg):
        d = (spine_pts[1] - spine_pts[0]) if k == 0 else (
            (spine_pts[-1] - spine_pts[-2]) if k == n_seg - 1 else (spine_pts[k + 1] - spine_pts[k - 1])
        )
        tangents[k] = d / max(1e-8, float(np.linalg.norm(d)))

    ctr_h = np.array([0.0, float(sp.head_cy), float(sp.head_cz)], dtype=np.float64)
    ring_base = len(out_v)
    prev_side: Optional[np.ndarray] = None

    for k in range(n_seg):
        t_v = k / float(n_seg - 1)
        p_c = spine_pts[k]
        t_dir = tangents[k]
        n_dir = spine_nrms[k].astype(np.float64)
        n_dir = n_dir - t_dir * float(np.dot(n_dir, t_dir))
        nl = float(np.linalg.norm(n_dir))
        if nl < 1e-6:
            n_dir = p_c - ctr_h
            n_dir = n_dir - t_dir * float(np.dot(n_dir, t_dir))
            nl = max(1e-6, float(np.linalg.norm(n_dir)))
        n_dir = n_dir / nl

        side = np.cross(n_dir, t_dir)
        sl = float(np.linalg.norm(side))
        side = np.array([1.0, 0.0, 0.0], dtype=np.float64) if sl < 1e-6 else (side / sl)
        if prev_side is not None and float(np.dot(side, prev_side)) < 0.0:
            side = -side
        prev_side = side

        hw_k = float(half_widths[k])
        ch_k = float(crest_heights[k])
        ao_len = root_ao + (1.0 - root_ao) * _smoothstep(0.0, 0.30, t_v)
        ao_len *= 1.0 - (1.0 - tip_ao) * _smoothstep(0.80, 1.0, t_v)
        v_uv = 0.02 + 0.96 * t_v

        for j in range(ring_cols):
            pt_j = p_c + side * (ring_s[j] * hw_k) + n_dir * (ring_h[j] * ch_k)
            # Keep roots & underside neatly embedded; push exposed outer crest strictly clear of skull/ears/face!
            if k >= 1 and j <= 6:
                pt_j = cache.project_outside_skull_and_ears(
                    pt_j, min_skull_clear, ear_clear, avoid_ears=avoid_ears, avoid_face=avoid_face,
                )
            elif k >= 1:
                pt_j = cache.project_outside_skull_and_ears(
                    pt_j, min_skull_clear * 0.65, ear_clear * 0.85, avoid_ears=avoid_ears, avoid_face=avoid_face,
                )
            out_v.append([float(pt_j[0]), float(pt_j[1]), float(pt_j[2])])
            ao_j = min(1.05, ao_len * ring_ao[j])
            out_c.append([float(tint_rgb[0] * ao_j), float(tint_rgb[1] * ao_j), float(tint_rgb[2] * ao_j), 1.0])
            out_uv.append([float(ring_u[j]), float(v_uv)])

    # Closed root cap & crisp tapered tip apex
    v_root_apex = len(out_v)
    p_ra = spine_pts[0] - tangents[0] * max(0.12, float(crest_heights[0]) * 0.5)
    out_v.append([float(p_ra[0]), float(p_ra[1]), float(p_ra[2])])
    out_c.append([float(tint_rgb[0] * root_ao * 0.90), float(tint_rgb[1] * root_ao * 0.90), float(tint_rgb[2] * root_ao * 0.90), 1.0])
    out_uv.append([0.5, 0.01])

    v_tip_apex = len(out_v)
    if flush_tip:
        # Flush-immersed lock tip: gently tucks into primary volume instead of poking off the tangent into mid-air!
        n_end = spine_nrms[-1].astype(np.float64)
        n_end /= max(1e-6, float(np.linalg.norm(n_end)))
        p_ta = spine_pts[-1] + tangents[-1] * max(0.08, float(half_widths[-1]) * 0.45) - n_end * max(0.04, float(crest_heights[-1]) * 0.55)
        p_ta = cache.project_outside_skull_and_ears(
            p_ta, min_skull_clear * 0.85, ear_clear * 0.60, avoid_ears=avoid_ears, avoid_face=avoid_face,
        )
    else:
        p_ta = spine_pts[-1] + tangents[-1] * max(0.18, float(half_widths[-1]) * 1.65)
        p_ta = cache.project_outside_skull_and_ears(
            p_ta, min_skull_clear, ear_clear, avoid_ears=avoid_ears, avoid_face=avoid_face,
        )
    out_v.append([float(p_ta[0]), float(p_ta[1]), float(p_ta[2])])
    out_c.append([float(tint_rgb[0] * tip_ao), float(tint_rgb[1] * tip_ao), float(tint_rgb[2] * tip_ao), 1.0])
    out_uv.append([0.5, 0.99])

    # Auto-verify outward normal orientation on top crest quad (`j=3`)
    r0_0 = ring_base
    r1_0 = ring_base + ring_cols
    p_a = np.asarray(out_v[r0_0 + 2], dtype=np.float64)
    p_b = np.asarray(out_v[r0_0 + 3], dtype=np.float64)
    p_c_v = np.asarray(out_v[r1_0 + 3], dtype=np.float64)
    n_test = np.cross(p_b - p_a, p_c_v - p_a)
    out_test = p_b - spine_pts[0]
    flip_w = (float(np.dot(n_test, out_test)) < 0.0)

    for k in range(n_seg - 1):
        r0 = ring_base + k * ring_cols
        r1 = ring_base + (k + 1) * ring_cols
        for j in range(n_ring):
            a, b, c, d = r0 + j, r0 + j + 1, r1 + j + 1, r1 + j
            if flip_w:
                out_t.append([a, c, b])
                out_t.append([a, d, c])
            else:
                out_t.append([a, b, c])
                out_t.append([a, c, d])

    r_first = ring_base
    r_last = ring_base + (n_seg - 1) * ring_cols
    for j in range(n_ring):
        if flip_w:
            out_t.append([v_root_apex, r_first + j, r_first + j + 1])
            out_t.append([v_tip_apex, r_last + j + 1, r_last + j])
        else:
            out_t.append([v_root_apex, r_first + j + 1, r_first + j])
            out_t.append([v_tip_apex, r_last + j, r_last + j + 1])


def _grow_sculpted_lock_spline(
    cache: _CranialSurfaceCache,
    phi0: float,
    v0: float,
    phi1: float,
    v1: float,
    n_pts: int,
    root_lift: float,
    mid_lift: float,
    tip_lift: float,
    fwd_arch: float,
    drop_y: float,
    s_wave_amp: float,
    wave_cycles: float,
    wave_phase: float,
    min_skull_clear: float,
    ear_clear: float,
    avoid_ears: bool = True,
    avoid_face: bool = False,
    primary_style: Optional[HairStyle] = None,
    primary_part_phi: float = 0.0,
    primary_eff_part: float = 0.0,
    primary_vol: float = 1.0,
    primary_tex: str = "straight",
) -> Tuple[np.ndarray, np.ndarray]:
    """Generates a graceful Pixar S-curve guide spline tightly integrated with the primary mass."""
    pts = np.zeros((n_pts, 3), dtype=np.float64)
    nrms = np.zeros((n_pts, 3), dtype=np.float64)

    dphi = phi1 - phi0
    while dphi > math.pi:
        dphi -= 2.0 * math.pi
    while dphi < -math.pi:
        dphi += 2.0 * math.pi

    for k in range(n_pts):
        t = k / float(n_pts - 1)
        t_ease = 0.28 * t + 0.72 * (t * t * (3.0 - 2.0 * t))
        phi_k = phi0 + dphi * t_ease
        v_k = v0 + (v1 - v0) * t
        v_eval = max(-0.88, min(0.992, v_k))
        arch_c = math.sin(math.pi * (t ** 0.88))
        if primary_style is not None and drop_y <= 1e-5:
            # Clamp strictly inside primary hairline (`>= v_hl + 0.04`) so lock tips NEVER overhang into mid-air!
            v_hl_k = _hairline_vlat(phi_k, primary_style, primary_eff_part, anchors=cache.anchors)
            v_eval = max(v_hl_k + 0.045, min(0.990, v_eval))
            sk_p, sk_n = cache.eval_pos_nrm(phi_k, v_eval)
            tv_k = max(0.04, min(1.0, (v_eval - v_hl_k) / max(0.08, 0.986 - v_hl_k)))
            l_prim, _ = _eval_primary_thickness_and_ao(
                phi_k, tv_k, primary_style, primary_part_phi, primary_vol, float(cache.sp.head_h), primary_tex,
            )
            # Smooth `sin(pi*t)^1.3` relief returns to `0.000` at BOTH root & tip!
            lift_k = max(min_skull_clear, l_prim + mid_lift * (arch_c ** 1.30))
        else:
            sk_p, sk_n = cache.eval_pos_nrm(phi_k, v_eval)
            lift_k = root_lift * (1.0 - t) + tip_lift * t + mid_lift * arch_c
        p = sk_p + sk_n * lift_k

        if abs(fwd_arch) > 1e-5:
            p[1] += fwd_arch * 0.55 * arch_c
            p[2] += fwd_arch * 0.85 * arch_c

        if drop_y > 1e-5:
            t_d = _smootherstep(0.28, 1.0, t)
            p[1] -= drop_y * t_d
            p[0] += (1.0 if p[0] >= 0.0 else -1.0) * drop_y * 0.05 * t_d

        if abs(s_wave_amp) > 1e-5:
            w_env = _smoothstep(0.18, 0.55, t)
            lat_dir = np.cross(sk_n, np.array([0.0, 1.0, 0.0], dtype=np.float64))
            ll = float(np.linalg.norm(lat_dir))
            if ll > 1e-5:
                p += (lat_dir / ll) * (math.sin(t * wave_cycles * math.pi + wave_phase) * s_wave_amp * w_env)
            p += sk_n * (math.cos(t * wave_cycles * math.pi + wave_phase) * s_wave_amp * 0.36 * w_env)

        if k >= 1:
            p = cache.project_outside_skull_and_ears(
                p, min_skull_clear, ear_clear, avoid_ears=avoid_ears, avoid_face=avoid_face,
            )
        pts[k] = p
        nrms[k] = sk_n

    return pts, nrms


def _generate_sculpted_hero_locks(
    cache: _CranialSurfaceCache,
    style: HairStyle,
    texture: str,
    part_pos: float,
    volume: float,
    is_light_hair: bool,
    rng: np.random.Generator,
    out_v: List[List[float]],
    out_c: List[List[float]],
    out_uv: List[List[float]],
    out_t: List[List[int]],
) -> int:
    """Builds cohesive, shallow crescent-blade sculpted locks tailored per HairStyle (zero sausages!)."""
    sp = cache.sp
    hh = float(sp.head_h)
    vol = max(0.60, min(1.60, float(volume)))
    min_sk = hh * 0.0110
    ear_cl = hh * 0.020
    wave_amp_base = 0.0 if texture == "straight" else (hh * 0.015 if texture == "wavy" else hh * 0.020)
    wave_cyc_base = 2.0 if texture in ("straight", "wavy") else (3.6 if texture == "curly" else 5.0)
    base_root_ao = 0.88 if is_light_hair else 0.82
    clump_count = 0

    def _emit_blade(
        phi0: float, v0: float, phi1: float, v1: float,
        hw_base: float, crest_h: float,
        root_lift: float, mid_lift: float, tip_lift: float,
        fwd_arch: float = 0.0, drop_y: float = 0.0,
        n_pts: int = 12, root_ao: Optional[float] = None, tip_ao: float = 1.00,
        s_wave: Optional[float] = None, avoid_face: bool = False,
    ) -> None:
        nonlocal clump_count
        w_amp = wave_amp_base if s_wave is None else s_wave
        use_hug = (drop_y <= 1e-5 and style in (HairStyle.SHORT, HairStyle.SIDE_PART, HairStyle.MEDIUM, HairStyle.BUN))
        pts, nrms = _grow_sculpted_lock_spline(
            cache, phi0, v0, phi1, v1, n_pts=n_pts,
            root_lift=root_lift, mid_lift=mid_lift, tip_lift=tip_lift,
            fwd_arch=fwd_arch, drop_y=drop_y,
            s_wave_amp=w_amp, wave_cycles=wave_cyc_base, wave_phase=float(rng.uniform(0.0, 2.0 * math.pi)),
            min_skull_clear=min_sk, ear_clear=ear_cl, avoid_ears=True, avoid_face=avoid_face,
            primary_style=(style if use_hug else None),
            primary_part_phi=part_phi, primary_eff_part=eff_part, primary_vol=vol, primary_tex=texture,
        )
        t_arr = np.linspace(0.0, 1.0, n_pts)
        taper_w = (0.84 + 0.24 * np.sin(np.pi * (t_arr ** 0.72))) * (1.0 - 0.86 * (t_arr ** 1.40))
        if use_hug:
            # Flush contour relief: crest height melts cleanly to ~0 at BOTH root and tip!
            taper_h = np.sin(np.pi * np.clip(t_arr, 0.0, 1.0)) ** 1.15
        else:
            taper_h = (0.72 + 0.32 * np.sin(np.pi * (t_arr ** 0.75))) * (1.0 - 0.82 * (t_arr ** 1.35))
        hw_arr = np.maximum(hh * 0.004, hw_base * taper_w)
        ch_arr = np.maximum(hh * 0.0020, crest_h * taper_h)
        jit = float(rng.uniform(0.96, 1.04))
        _append_sculpted_blade_lock(
            out_v, out_c, out_uv, out_t, pts, nrms, hw_arr, ch_arr,
            tint_rgb=(min(1.05, jit * 1.01), jit, max(0.90, jit * 0.99)),
            root_ao=(base_root_ao if root_ao is None else root_ao), tip_ao=tip_ao, cache=cache,
            min_skull_clear=min_sk, ear_clear=ear_cl, avoid_ears=True, avoid_face=avoid_face,
            flush_tip=use_hug,
        )
        clump_count += 1

    eff_part = part_pos
    if style == HairStyle.SIDE_PART and abs(eff_part) < 0.08:
        eff_part = -0.46
    elif style == HairStyle.MEDIUM and abs(eff_part) < 0.08:
        eff_part = -0.34
    elif style == HairStyle.LONG and abs(eff_part) < 0.08:
        eff_part = -0.24
    part_phi = max(-0.85, min(0.85, eff_part)) * 0.78
    sweep_dir = 1.0 if part_phi <= 0.0 else -1.0

    if style == HairStyle.SHORT:
        # Crisp athletic short textured crop: 10 shallow upward-brushed blade tufts integrated into the top crop
        # (Zero bulky sausages, zero side bulk, clean hairline breakup!)
        for k in range(6):
            tk = k / 5.0
            phi_r = -0.54 + 1.08 * tk
            phi_t = phi_r + 0.12 * (0.3 + 0.7 * tk)
            _emit_blade(
                phi_r, 0.72 - 0.06 * abs(tk - 0.5),
                phi_t, 0.47 + 0.04 * abs(tk - 0.5),
                hw_base=hh * 0.072, crest_h=hh * 0.013,
                root_lift=hh * 0.022 * vol, mid_lift=hh * 0.011 * vol, tip_lift=hh * 0.008 * vol,
                fwd_arch=hh * 0.004 * vol, n_pts=10,
            )
        for k in range(4):
            phi_c = -0.46 + 0.31 * k
            _emit_blade(
                phi_c, 0.88, phi_c + 0.12, 0.58,
                hw_base=hh * 0.068, crest_h=hh * 0.013,
                root_lift=hh * 0.028 * vol, mid_lift=hh * 0.014 * vol, tip_lift=hh * 0.011 * vol,
                n_pts=9,
            )
        return clump_count

    if style == HairStyle.SPIKY:
        # Cohesive Pixar *Dash / Hiro* Tousled Golden Hair:
        # Wide, sweeping, overlapping layered blade locks flowing dynamically together — ZERO isolated cones!
        # 1. Playful sweeping tousled frontal bangs (7 overlapping curved blade locks breaking up forehead!)
        for ph0, v0, ph1, v1, hw_f, lift_f, fwd_f in (
            (-0.74, 0.58, -0.92, 0.30, 0.086, 0.028, 0.020),
            (-0.52, 0.64, -0.44, 0.31, 0.092, 0.036, 0.032),
            (-0.26, 0.70, -0.06, 0.30, 0.098, 0.044, 0.042),
            (-0.02, 0.72, +0.22, 0.31, 0.098, 0.046, 0.044),
            (+0.22, 0.70, +0.48, 0.33, 0.094, 0.040, 0.036),
            (+0.46, 0.64, +0.74, 0.34, 0.088, 0.034, 0.028),
            (+0.68, 0.58, +0.96, 0.32, 0.082, 0.026, 0.018),
        ):
            _emit_blade(
                ph0, v0, ph1, v1,
                hw_base=hh * hw_f, crest_h=hh * 0.026,
                root_lift=hh * 0.030 * vol, mid_lift=hh * lift_f * vol, tip_lift=hh * 0.026 * vol,
                fwd_arch=hh * fwd_f * vol, n_pts=11, tip_ao=1.03,
            )
        # 2. Integrated dynamic crown swoosh tufts (7 bold curving crest locks — rooted deep, sweeping together!)
        for k in range(7):
            tk = k / 6.0
            ph_c = -0.85 + 1.70 * tk
            _emit_blade(
                ph_c - 0.14, 0.88 - 0.10 * abs(tk - 0.5),
                ph_c + 0.32, 0.54 - 0.06 * abs(tk - 0.5),
                hw_base=hh * 0.096, crest_h=hh * 0.032,
                root_lift=hh * 0.036 * vol, mid_lift=hh * 0.052 * vol, tip_lift=hh * 0.046 * vol,
                fwd_arch=hh * 0.022 * (1.0 - abs(tk - 0.5)) * vol, n_pts=10, tip_ao=1.04,
            )
        # 3. Layered tousled back & upper-side shingle locks (8 locks so profile & back views look equally sculpted!)
        for k in range(8):
            ph_b = -math.pi + (2.0 * math.pi) * ((k + 0.5) / 8.0)
            if abs(ph_b) < 0.88:
                continue
            v_end = _hairline_vlat(ph_b, style, eff_part, anchors=cache.anchors) + 0.12
            _emit_blade(
                ph_b, 0.78, ph_b + (0.14 if ph_b > 0.0 else -0.14), v_end,
                hw_base=hh * 0.092, crest_h=hh * 0.022,
                root_lift=hh * 0.026 * vol, mid_lift=hh * 0.026 * vol, tip_lift=hh * 0.018 * vol,
                n_pts=10,
            )
        return clump_count

    if style == HairStyle.MOHAWK:
        for k in range(12):
            tk = k / 11.0
            ang_m = math.radians(48.0 - 150.0 * tk)
            v_r = max(-0.26, min(0.96, math.cos(ang_m)))
            phi_r = 0.0 if ang_m >= 0.0 else math.pi
            v_t = max(-0.36, v_r - 0.16) if ang_m < 0.0 else min(0.98, v_r + 0.16)
            loft_m = hh * (0.10 + 0.06 * math.sin(math.pi * tk)) * vol
            _emit_blade(
                phi_r, v_r, phi_r, v_t,
                hw_base=hh * 0.072, crest_h=hh * 0.036,
                root_lift=hh * 0.024, mid_lift=loft_m * 0.72, tip_lift=loft_m * 0.82,
                fwd_arch=(hh * 0.028 if tk < 0.35 else 0.0), n_pts=10,
            )
        return clump_count

    if style == HairStyle.BUN:
        for sgn in (-1.0, 1.0):
            _emit_blade(
                sgn * 0.76, 0.44, sgn * 1.04, 0.10,
                hw_base=hh * 0.032, crest_h=hh * 0.010,
                root_lift=hh * 0.012, mid_lift=hh * 0.014, tip_lift=hh * 0.010,
                n_pts=10,
            )
        return clump_count

    if style == HairStyle.LONG:
        # ── `Woman Leader` LUSH SALON S-WAVE BLADE LOCKS (CHEEK-FRAMING, ZERO NOODLES!) ──
        # 1. Soft sweeping parted crown & cheek-framing curtain layers on long-sweep side (6 broad overlapping blades)
        for k in range(6):
            tk = k / 5.0
            phi0 = part_phi + sweep_dir * (0.02 + 0.10 * tk)
            v0 = 0.42 + 0.38 * tk
            phi1 = part_phi + sweep_dir * (1.30 + 0.62 * tk)
            v1 = 0.04 - 0.30 * tk
            _emit_blade(
                phi0, v0, phi1, v1,
                hw_base=hh * 0.098, crest_h=hh * 0.022,
                root_lift=hh * 0.026 * vol, mid_lift=hh * 0.026 * vol, tip_lift=hh * 0.022 * vol,
                fwd_arch=hh * 0.022 * (1.0 - 0.65 * tk) * vol,
                drop_y=hh * (0.34 + 0.12 * tk),
                n_pts=16, s_wave=hh * (0.022 if texture == "straight" else 0.034), avoid_face=True,
            )
        # 2. Short-part side cheek-framing curtain cascade (5 broad overlapping blades)
        for k in range(5):
            tk = k / 4.0
            phi0 = part_phi - sweep_dir * (0.03 + 0.10 * tk)
            v0 = 0.42 + 0.36 * tk
            phi1 = part_phi - sweep_dir * (0.96 + 0.56 * tk)
            v1 = 0.02 - 0.30 * tk
            _emit_blade(
                phi0, v0, phi1, v1,
                hw_base=hh * 0.094, crest_h=hh * 0.021,
                root_lift=hh * 0.024 * vol, mid_lift=hh * 0.024 * vol, tip_lift=hh * 0.020 * vol,
                fwd_arch=hh * 0.016 * (1.0 - 0.65 * tk) * vol,
                drop_y=hh * (0.32 + 0.12 * tk),
                n_pts=16, s_wave=hh * (0.020 if texture == "straight" else 0.032), avoid_face=True,
            )
        # 3. 9 broad layered back S-wave locks melding seamlessly across the drape shell!
        for k in range(9):
            tu = k / 8.0
            phi_b = math.pi + (tu - 0.5) * 2.75
            _emit_blade(
                phi_b, 0.74 - 0.08 * abs(tu - 0.5),
                phi_b + (0.08 if tu > 0.5 else -0.08), -0.34,
                hw_base=hh * 0.106, crest_h=hh * 0.022,
                root_lift=hh * 0.026 * vol, mid_lift=hh * 0.024 * vol, tip_lift=hh * 0.022 * vol,
                drop_y=hh * (0.42 - 0.08 * abs(tu - 0.5) * 2.0),
                n_pts=16, s_wave=hh * (0.024 if texture == "straight" else 0.038), avoid_face=True,
            )
        return clump_count

    # ── `SIDE_PART` (Businessman) & `MEDIUM` (Gridnum Host): LAYERED PIXAR BARBER CUT! ──
    is_med = (style == HairStyle.MEDIUM)
    phi_ear_post = cache.anchors["phi_post"]
    # 1. Hero Frontal Swept Quiff / Natural Layered Fringe (8 flush-immersed overlapping blades — ZERO visor shelf!)
    n_hero = 8
    for k in range(n_hero):
        tk = k / float(n_hero - 1)
        phi0 = part_phi + sweep_dir * (0.02 + 0.08 * tk)
        v0 = 0.48 + 0.38 * tk
        phi1 = part_phi + sweep_dir * (0.64 + 0.60 * (1.0 - 0.25 * tk))
        v_stag = 0.022 * math.sin(k * 1.9)
        v1 = (0.44 if is_med else 0.46) + 0.14 * tk + v_stag
        _emit_blade(
            phi0, v0, phi1, v1,
            hw_base=hh * (0.086 if k < 4 else 0.078),
            crest_h=hh * (0.015 if k < 4 else 0.012),
            root_lift=hh * 0.024 * vol,
            mid_lift=hh * (0.015 if is_med else 0.017) * (1.08 - 0.30 * tk) * vol,
            tip_lift=hh * 0.008 * vol,
            fwd_arch=hh * (0.008 if is_med else 0.010) * (1.0 - 0.72 * tk) * vol,
            n_pts=12,
        )

    # 2. Short-side sleek temple contour blades (5 flush locks sweeping cleanly back above the temple!)
    for k in range(5):
        tk = k / 4.0
        phi0 = part_phi - sweep_dir * (0.02 + 0.07 * tk)
        v0 = 0.48 + 0.36 * tk
        phi1 = part_phi - sweep_dir * (0.56 + 0.42 * tk)
        v1 = (0.42 if is_med else 0.44) + 0.12 * tk
        _emit_blade(
            phi0, v0, phi1, v1,
            hw_base=hh * 0.076, crest_h=hh * 0.012,
            root_lift=hh * 0.020 * vol, mid_lift=hh * 0.010 * vol, tip_lift=hh * 0.006 * vol,
            fwd_arch=hh * 0.004 * (1.0 - tk) * vol, n_pts=11,
        )

    # 3. Staggered Occipital Layered Barber Shingles (10 flush shallow blades STRICTLY behind `phi_post + 0.08`
    #    so ZERO blade tips ever touch the ear repulsion zone or poke out on the temple in Profile view!)
    rear_span = max(0.85, math.pi - (phi_ear_post + 0.10))
    for tier_b, (n_b, v_s_b, v_e_off, hw_b, ch_b, lift_b) in enumerate((
        (5, 0.88, 0.38, 0.098, 0.013, 0.012),
        (5, 0.56, 0.16, 0.088, 0.010, 0.009),
    )):
        for k in range(n_b):
            tu_b = (k + 0.5 * (tier_b % 2)) / float(n_b)
            phi_b = math.pi + (tu_b - 0.5) * (2.0 * rear_span)
            v_end = _hairline_vlat(phi_b, style, eff_part, anchors=cache.anchors) + v_e_off
            _emit_blade(
                phi_b, v_s_b,
                phi_b + (0.05 if tu_b > 0.5 else -0.05), v_end,
                hw_base=hh * hw_b, crest_h=hh * ch_b,
                root_lift=hh * lift_b * vol, mid_lift=hh * lift_b * vol, tip_lift=hh * 0.005 * vol,
                n_pts=10,
            )

    return clump_count


def _compute_long_hair_skin_weights(
    verts: np.ndarray,
    sp: HeadLandmarkSpecs,
) -> Tuple[np.ndarray, np.ndarray]:
    """Smooth 3-bone cervical DQS weights (`head -> neck -> spine_chest`) for shoulder-draping `LONG` hair."""
    n = len(verts)
    b_hd = BONE_INDEX["head"]
    b_nk = BONE_INDEX["neck"]
    b_ch = BONE_INDEX["spine_chest"]
    b_ids = np.zeros((n, 4), dtype=np.int32)
    b_w = np.zeros((n, 4), dtype=np.float32)
    if n == 0:
        return b_ids, b_w

    y_hi = float(sp.chin_y) + 3.5
    y_mid = float(sp.neck_base_y) + 1.0
    y_lo = float(sp.neck_base_y) - 9.0

    for i in range(n):
        yv = float(verts[i, 1])
        if yv >= y_hi:
            b_ids[i, 0] = b_hd
            b_w[i, 0] = 1.0
        else:
            t_nk = _smootherstep(y_hi, y_mid, yv)
            t_ch = _smootherstep(y_mid + 2.5, y_lo, yv)
            w_hd = max(0.0, 1.0 - t_nk)
            w_ch = 0.68 * t_ch
            w_nk = max(0.0, 1.0 - w_hd - w_ch)
            tot = max(1e-6, w_hd + w_nk + w_ch)
            b_ids[i, 0] = b_hd; b_w[i, 0] = np.float32(w_hd / tot)
            b_ids[i, 1] = b_nk; b_w[i, 1] = np.float32(w_nk / tot)
            b_ids[i, 2] = b_ch; b_w[i, 2] = np.float32(w_ch / tot)
    return b_ids, b_w


def build_anatomical_hair_3d(
    head: Head3DData,
    rest: SkeletonRestPose,
    config: Any = None,
) -> Optional[Hair3DData]:
    """Builds the complete Phase 10D sculpted 3D hair assembly (`Hair3DData`)."""
    if config is not None and bool(getattr(config, "suppress_base_hair", False)):
        return None
    style = getattr(config, "hair_style", HairStyle.SHORT) if config is not None else HairStyle.SHORT
    if isinstance(style, str):
        try:
            style = HairStyle(style.lower())
        except ValueError:
            style = HairStyle.SHORT
    if style == HairStyle.BALD:
        return None

    sp = head.specs
    hair_rgb = config.get_hair_rgb() if (config is not None and hasattr(config, "get_hair_rgb")) else (60, 40, 25)
    luma = (0.299 * hair_rgb[0] + 0.587 * hair_rgb[1] + 0.114 * hair_rgb[2]) / 255.0
    is_light_hair = (luma > 0.52)
    texture = str(getattr(config, "hair_texture", "straight") if config is not None else "straight").lower()
    part_pos = float(getattr(config, "hair_part_position", 0.0) if config is not None else 0.0)
    volume = float(getattr(config, "hair_volume", 1.0) if config is not None else 1.0)

    cache = _CranialSurfaceCache(sp, config)

    cap_v, cap_n, cap_c, cap_uv, cap_t = _build_sculpted_primary_volume(
        cache, style, part_pos, volume, texture, hair_rgb,
    )

    seed_val = (abs(hash((style.value, texture, round(part_pos, 2), round(volume, 2)))) % 100000) + 5281
    rng = np.random.default_rng(seed_val)
    out_v: List[List[float]] = []
    out_c: List[List[float]] = []
    out_uv: List[List[float]] = []
    out_t: List[List[int]] = []

    clump_count = _generate_sculpted_hero_locks(
        cache, style, texture, part_pos, volume, is_light_hair, rng, out_v, out_c, out_uv, out_t,
    )

    card_v = np.asarray(out_v, dtype=np.float32) if out_v else np.zeros((0, 3), dtype=np.float32)
    card_c = np.asarray(out_c, dtype=np.float32) if out_c else np.zeros((0, 4), dtype=np.float32)
    card_uv = np.asarray(out_uv, dtype=np.float32) if out_uv else np.zeros((0, 2), dtype=np.float32)
    card_t = np.asarray(out_t, dtype=np.int32) if out_t else np.zeros((0, 3), dtype=np.int32)
    card_n = compute_normals_numba(card_v, card_t) if len(card_t) > 0 else np.zeros((0, 3), dtype=np.float32)

    sk_clear_min = 999.0
    if len(card_v) > 0:
        exposed = np.nonzero(card_uv[:, 1] > 0.14)[0]
        step = max(1, len(exposed) // 240)
        cy, cz = float(sp.head_cy), float(sp.head_cz)
        rx, ry = max(1e-4, float(sp.rx)), max(1e-4, float(sp.ry))
        rz_f, rz_b = max(1e-4, float(sp.rz_front)), max(1e-4, float(sp.rz_back))
        for idx_s in exposed[::step]:
            p_s = card_v[idx_s]
            if float(p_s[1]) < float(sp.chin_y):
                continue
            dz = float(p_s[2]) - cz
            phi = math.atan2(float(p_s[0]) / rx, dz / (rz_f if dz >= 0.0 else rz_b))
            v_lat = math.asin(max(-0.985, min(0.985, (float(p_s[1]) - cy) / (ry * 1.06)))) / (0.5 * math.pi)
            sk_p, sk_n = cache.eval_pos_nrm(phi, v_lat)
            sd = float(np.dot(p_s.astype(np.float64) - sk_p, sk_n))
            if sd < sk_clear_min:
                sk_clear_min = sd
    if sk_clear_min > 900.0:
        sk_clear_min = 0.0

    cap_bi = cap_bw = crd_bi = crd_bw = None
    if style == HairStyle.LONG:
        cap_bi, cap_bw = _compute_long_hair_skin_weights(cap_v, sp)
        crd_bi, crd_bw = _compute_long_hair_skin_weights(card_v, sp)

    b_h = BONE_INDEX["head"]
    anchor = head.head_rest_anchor.astype(np.float32).copy() if head.head_rest_anchor is not None else rest.bone_heads[b_h].astype(np.float32).copy()

    return Hair3DData(
        cap_verts=cap_v,
        cap_norms=cap_n,
        cap_colors=cap_c,
        cap_uvs=cap_uv,
        cap_tris=cap_t,
        card_verts=card_v,
        card_norms=card_n,
        card_colors=card_c,
        card_uvs=card_uv,
        card_tris=card_t,
        head_rest_anchor=anchor,
        style_name=style.value,
        clump_count=clump_count,
        skull_clearance_min=float(sk_clear_min),
        ear_clearance_min=float(sp.head_h) * 0.020,
        cap_bone_ids=cap_bi,
        cap_bone_weights=cap_bw,
        card_bone_ids=crd_bi,
        card_bone_weights=crd_bw,
    )


def draw_hair_3d_atlas(atlas: Surface, cfg: Any = None) -> None:
    """
    Paints a **100% opaque, seamlessly tileable, alias-free `1024x1024` Pixar combed-fiber hair texture**:
      - Rich, saturated root-to-tip melanin warmth (honey-amber blonde roots, warm espresso dark roots)
      - Soft painterly combed bundle shading + 480 silky anti-aliased fiber strokes (zero harsh Moiré!).
    """
    canvas = atlas.canvas
    S = float(_HAIR_ATLAS_SIZE)

    hair_rgb = cfg.get_hair_rgb() if (cfg is not None and hasattr(cfg, "get_hair_rgb")) else (60, 40, 25)
    luma = (0.299 * hair_rgb[0] + 0.587 * hair_rgb[1] + 0.114 * hair_rgb[2]) / 255.0
    hi_raw = getattr(cfg, "hair_highlight_color", None) if cfg is not None else None
    if hi_raw is not None:
        hi_rgb = (_clamp_u8(hi_raw[0]), _clamp_u8(hi_raw[1]), _clamp_u8(hi_raw[2]))
    else:
        hi_rgb = (
            _clamp_u8(hair_rgb[0] * 1.18 + 14),
            _clamp_u8(hair_rgb[1] * 1.16 + 11),
            _clamp_u8(hair_rgb[2] * 1.12 + 8),
        )

    if luma > 0.52:
        # Warm golden-honey roots & caramel shadow tones (keeps blonde hair rich & sunlit!)
        root_rgb = (
            _clamp_u8(hair_rgb[0] * 0.84),
            _clamp_u8(hair_rgb[1] * 0.72),
            _clamp_u8(hair_rgb[2] * 0.46),
        )
        mid_dark = (
            _clamp_u8(hair_rgb[0] * 0.92),
            _clamp_u8(hair_rgb[1] * 0.84),
            _clamp_u8(hair_rgb[2] * 0.64),
        )
    else:
        root_rgb = (
            _clamp_u8(hair_rgb[0] * 0.70),
            _clamp_u8(hair_rgb[1] * 0.66),
            _clamp_u8(hair_rgb[2] * 0.63),
        )
        mid_dark = (
            _clamp_u8(hair_rgb[0] * 0.84),
            _clamp_u8(hair_rgb[1] * 0.81),
            _clamp_u8(hair_rgb[2] * 0.78),
        )

    tip_rgb = (
        _clamp_u8(hair_rgb[0] * 1.07 + 4),
        _clamp_u8(hair_rgb[1] * 1.06 + 3),
        _clamp_u8(hair_rgb[2] * 1.04 + 2),
    )

    base_grad = skia.GradientShader.MakeLinear(
        points=[skia.Point(0.0, 0.0), skia.Point(0.0, S)],
        colors=[
            skia.ColorSetARGB(255, *root_rgb),
            skia.ColorSetARGB(255, *hair_rgb),
            skia.ColorSetARGB(255, *hair_rgb),
            skia.ColorSetARGB(255, *tip_rgb),
        ],
        positions=[0.0, 0.24, 0.78, 1.0],
    )
    canvas.drawRect(skia.Rect.MakeWH(S, S), skia.Paint(Shader=base_grad))

    # Soft periodic combed-bundle shading bands (painterly Pixar tonal depth)
    n_bands = 16
    bw = S / float(n_bands)
    for b_i in range(n_bands):
        bx = (b_i + 0.5) * bw
        sh_col = mid_dark if (b_i % 2 == 0) else hi_rgb
        alp_b = 34 if (b_i % 2 == 0) else 24
        band_g = skia.GradientShader.MakeLinear(
            points=[skia.Point(bx - bw * 0.5, 0.0), skia.Point(bx + bw * 0.5, 0.0)],
            colors=[
                skia.ColorSetARGB(0, *sh_col),
                skia.ColorSetARGB(alp_b, *sh_col),
                skia.ColorSetARGB(0, *sh_col),
            ],
            positions=[0.0, 0.5, 1.0],
        )
        canvas.drawRect(skia.Rect.MakeXYWH(bx - bw * 0.5, 0.0, bw, S), skia.Paint(Shader=band_g))

    # 480 silky, softly blended combed micro-fibers (horizontally periodic across x=0/S!)
    rng = np.random.default_rng(9137)
    for _ in range(480):
        x0 = float(rng.uniform(0.0, S))
        sway = float(rng.uniform(-5.0, 5.0))
        roll = float(rng.random())
        if roll < 0.40:
            col = mid_dark
            alp = int(rng.integers(34, 72))
        elif roll < 0.72:
            col = root_rgb
            alp = int(rng.integers(24, 54))
        else:
            col = hi_rgb
            alp = int(rng.integers(28, 64))
        w_px = float(rng.uniform(1.5, 3.2))

        for x_off in (0.0, -S, +S):
            xx = x0 + x_off
            if xx < -18.0 or xx > S + 18.0:
                continue
            p = skia.Path()
            p.moveTo(xx, 0.0)
            p.cubicTo(xx + sway, S * 0.33, xx - sway * 0.7, S * 0.67, xx, S)
            canvas.drawPath(
                p,
                skia.Paint(
                    Color=skia.ColorSetARGB(alp, *col),
                    Style=skia.Paint.kStroke_Style,
                    StrokeWidth=w_px,
                    AntiAlias=True,
                ),
            )


def build_hair_3d_normal_map(size: int = _HAIR_NORM_SIZE) -> np.ndarray:
    """
    Synthesizes an **alias-free, strictly horizontally periodic** `(size, size, 3)` uint8
    combed-fiber normal & tangent-shift map (mid-frequency silky grooves, zero Moiré noise!).
    """
    idx = (np.arange(size, dtype=np.float32) + 0.5) / float(size)
    uu, vv = np.meshgrid(idx, idx)

    # Smooth painterly combed frequencies (`12, 26, 48` cycles — zero 144-cycle Moiré aliasing!)
    wave = 0.008 * np.sin(vv * 2.0 * math.pi) + 0.004 * np.cos(vv * 4.0 * math.pi)
    u_f = uu + wave
    height = (
        0.42 * np.sin(u_f * 2.0 * math.pi * 12.0)
        + 0.32 * np.sin(u_f * 2.0 * math.pi * 26.0 + 1.3)
        + 0.18 * np.sin(u_f * 2.0 * math.pi * 48.0 - 0.8 + vv * 1.5)
    )

    dhdx = (np.roll(height, -1, axis=1) - np.roll(height, 1, axis=1)) * (0.5 * float(size) * 0.0022)
    dhdy = np.gradient(height, axis=0) * (float(size) * 0.0010)
    nx = -dhdx
    ny = -dhdy
    nz = np.ones_like(nx)
    n_len = np.maximum(1e-6, np.sqrt(nx * nx + ny * ny + nz * nz))
    nx /= n_len
    ny /= n_len
    nz /= n_len

    rgb = np.stack([
        np.clip((nx * 0.5 + 0.5) * 255.0, 0.0, 255.0),
        np.clip((ny * 0.5 + 0.5) * 255.0, 0.0, 255.0),
        np.clip((nz * 0.5 + 0.5) * 255.0, 0.0, 255.0),
    ], axis=-1).astype(np.uint8)
    return np.ascontiguousarray(rgb)


def deform_hair_3d(
    hair: Hair3DData,
    dq_r: np.ndarray,
    dq_d: np.ndarray,
    posed_quats: np.ndarray,
    posed_heads: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Deforms primary hair mass & blade locks (multi-bone DQS for LONG, fast rigid head for all others)."""
    if hair.cap_bone_ids is not None and hair.cap_bone_weights is not None:
        cap_v = skin_dqs_numba(hair.cap_verts, hair.cap_bone_ids, hair.cap_bone_weights, dq_r, dq_d)
        cap_n = compute_normals_numba(cap_v, hair.cap_tris)
        if len(hair.card_verts) > 0 and hair.card_bone_ids is not None and hair.card_bone_weights is not None:
            card_v = skin_dqs_numba(hair.card_verts, hair.card_bone_ids, hair.card_bone_weights, dq_r, dq_d)
            card_n = compute_normals_numba(card_v, hair.card_tris)
        else:
            card_v = np.zeros((0, 3), dtype=np.float32)
            card_n = np.zeros((0, 3), dtype=np.float32)
        return cap_v, cap_n, card_v, card_n

    b_h = BONE_INDEX["head"]
    q_h = posed_quats[b_h].astype(np.float32)
    h0 = hair.head_rest_anchor.astype(np.float32)
    if posed_heads is not None:
        p_h = posed_heads[b_h].astype(np.float32)
    else:
        p_h = skin_dqs_numba(
            h0[None, :],
            np.array([[b_h, 0, 0, 0]], dtype=np.int32),
            np.array([[1.0, 0.0, 0.0, 0.0]], dtype=np.float32),
            dq_r, dq_d,
        )[0].astype(np.float32)

    qw, qv = q_h[0], q_h[1:4]

    def _xform(pts: np.ndarray, nrms: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        if len(pts) == 0:
            empty = np.zeros((0, 3), dtype=np.float32)
            return empty, empty
        rel = pts - h0[None, :]
        tv = 2.0 * np.cross(qv[None, :], rel)
        out_v = p_h[None, :] + rel + qw * tv + np.cross(qv[None, :], tv)
        tn = 2.0 * np.cross(qv[None, :], nrms)
        out_n = nrms + qw * tn + np.cross(qv[None, :], tn)
        out_n /= np.maximum(1e-6, np.linalg.norm(out_n, axis=1, keepdims=True))
        return out_v.astype(np.float32), out_n.astype(np.float32)

    cap_v, cap_n = _xform(hair.cap_verts, hair.cap_norms)
    card_v, card_n = _xform(hair.card_verts, hair.card_norms)
    return cap_v, cap_n, card_v, card_n


__all__ = [
    "Hair3DData",
    "_HAIR_ATLAS_SIZE",
    "_HAIR_NORM_SIZE",
    "_compute_ear_hairline_anchors",
    "_hairline_vlat",
    "build_anatomical_hair_3d",
    "build_hair_3d_normal_map",
    "deform_hair_3d",
    "draw_hair_3d_atlas",
]
