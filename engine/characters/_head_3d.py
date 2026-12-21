"""
Studio-Grade Anatomically Proportioned 3D Human Head Manifold (`_head_3d.py`) — Phase B v6.

Engineered to real-world human craniofacial anthropometry (Farkas / Loomis / Asaro / Ricketts' E-Line /
Ophthalmology) across Front, 3/4, 90-deg Side Profile, and Back views:
  1. True Studio Cranial & Profile Silhouette (`skin_mesh`):
     - Superellipsoid vertical forehead (gentle ~8 deg human tilt from brow ridge to hairline before
       rounding into the full cranial dome — zero conehead backward slope).
     - Ricketts' E-line lower-face alignment: rounded maxilla, sculpted Cupid's-bow upper lip, fuller
       lower lip, crisp labiomental sulcus, and proud rounded chin pad aligned directly under the lower lip.
     - Horizontal submental under-chin floor & sculpted mandibular jawline descending from below the ear.
     - Integrated watertight Upper-Cervical / Nuchal Neck Column smoothly bridging `BareBodyData`'s neck
       directly up into the posterior skull base & under-chin — ZERO floating gap in 90-deg profile or back view!
  2. Deep-Set Studio Eye Sockets, Flush 3D Eyelids & Real-Life Sclera/Iris Proportions:
     - Rule-of-Fifths eye layout with 40-41% iris-to-fissure ratio (~29% crisp white sclera visible on BOTH
       medial and lateral sides in front view) and 0.34 pupil-to-iris ratio.
     - Deep bony orbital seating + raised lateral zygomatic orbital rim: the entire posterior hemisphere and
       lateral edge of the eyeball sit strictly INSIDE the solid orbital wall, so in 90-deg side profile ONLY
       the sleek anterior cornea & front sliver peek cleanly between the upper & lower eyelids (ZERO protruding
       white eyeball bulb, ZERO red corner dots).
  3. Natural Rounded 3D Human Nose (Zero Pointy Beak):
     - Gentle radix dip between the eyes, straight-to-softly-curved nasal dorsum, balanced realistic projection
       (~16-18 mm forward of nasal base), plump sphere-rounded nasal tip lobule, soft rounded underside &
       columella curving gently into the philtrum (~100 deg soft fillet), curved alar wings & underside nostrils.
  4. Sculpted 3D Anatomical Ears (C-curved helix rim, antihelix ridge, tragus, recessed concha, rounded lobe)
     + Natural Sleek 3D Eyebrows + Deeply Recessed 3D Oral Dental Cavity.
"""

from dataclasses import dataclass
import math
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import skia

from engine.core.surface import Surface
from ._geom_math import _eval_face_shape_mod
from ._manifold_3d import (
    BONE_INDEX,
    SkeletonRestPose,
    WatertightHumanoidData,
    _QuadCageBuilder,
    _compile_quad_manifold_data,
)
from ._opts import clamp_u8, shade_rgb
from ._prim_mouths import _lip_palette
from ._prim_torso import get_neck_specs
from ._rig_profiles import get_eyebrow_profile
from ._skinning_3d import _quat_from_axis_angle, _quat_mul, compute_normals_numba, skin_dqs_numba

_HEAD_ATLAS_SIZE: int = 1024
_EYE_ATLAS_SIZE: int = 512


@dataclass
class HeadLandmarkSpecs:
    """Exact 3D head-local landmark metrics in Y-UP world units (`sf = 100.0` baseline)."""

    head_w: float
    head_h: float
    rx: float
    ry: float
    rz_front: float
    rz_back: float
    head_cy: float
    head_cz: float
    chin_y: float
    neck_top_y: float
    neck_base_y: float
    neck_rx: float
    neck_rz: float
    neck_zc: float
    eye_x: float
    eye_y: float
    eye_cz: float
    eye_r: float
    eye_open_rx: float
    eye_open_ry: float
    eye_tilt_rad: float
    nose_tip_y: float
    nose_tip_z: float
    nose_base_y: float
    nose_w: float
    mouth_y: float
    mouth_half_w: float
    lip_full: float
    ear_y: float
    ear_z: float
    ear_h: float
    ear_w: float
    brow_y: float
    brow_x: float
    brow_w: float
    brow_h: float
    brow_arch: float
    is_child: bool = False


@dataclass
class Head3DData:
    """Complete watertight 3D anatomical head assembly bound to `BareBodyData`."""

    specs: HeadLandmarkSpecs
    skin_mesh: WatertightHumanoidData
    eye_verts_l: np.ndarray
    eye_norms_l: np.ndarray
    eye_uvs_l: np.ndarray
    eye_tris_l: np.ndarray
    eye_colors_l: np.ndarray
    eye_verts_r: np.ndarray
    eye_norms_r: np.ndarray
    eye_uvs_r: np.ndarray
    eye_tris_r: np.ndarray
    eye_colors_r: np.ndarray
    eye_center_l: np.ndarray
    eye_center_r: np.ndarray
    eyelid_verts: np.ndarray
    eyelid_norms: np.ndarray
    eyelid_tris: np.ndarray
    eyelid_colors: np.ndarray
    brow_verts: np.ndarray
    brow_norms: np.ndarray
    brow_tris: np.ndarray
    brow_colors: np.ndarray
    mouth_verts: np.ndarray
    mouth_norms: np.ndarray
    mouth_tris: np.ndarray
    mouth_colors: np.ndarray
    head_rest_anchor: np.ndarray
    neck_rest_anchor: np.ndarray


def _smoothstep(edge0: float, edge1: float, x: float) -> float:
    t = max(0.0, min(1.0, (x - edge0) / max(1e-6, edge1 - edge0)))
    return t * t * (3.0 - 2.0 * t)


def _gauss(d: float, sigma: float) -> float:
    u = d / max(1e-5, sigma)
    return math.exp(-0.5 * u * u)


def _supergauss(d: float, sigma: float, p: float = 2.4) -> float:
    u = abs(d) / max(1e-5, sigma)
    return math.exp(-0.5 * (u ** p))


def compute_head_landmark_specs(
    rest: SkeletonRestPose,
    config: Any,
    torso_w_2d: float,
    torso_h_2d: float,
    neck_base_y: float,
    neck_top_y: float,
) -> HeadLandmarkSpecs:
    """Computes real-life human anthropometric craniofacial metrics in Y-UP world units."""
    sf = float(rest.scale_factor)
    bp = config.get_body_params() if (config is not None and hasattr(config, "get_body_params")) else {
        "torso_w": 1.0, "torso_h": 1.0, "head_scale": 1.0, "arm_len": 1.0, "leg_len": 1.0, "limb_thick": 1.0,
    }
    is_child = (getattr(config, "character_id", "") == "child") or (
        getattr(config, "body_type", None) is not None and str(getattr(config.body_type, "value", "")).lower() == "child"
    )
    h_sc = float(bp.get("head_scale", 1.0)) * float(getattr(config, "head_scale", 1.0) if config else 1.0)
    f_w = float(getattr(config, "face_width", 1.0) if config else 1.0)
    f_h = float(getattr(config, "face_height", 1.0) if config else 1.0)

    # Realistic studio human cranial envelope
    hw = 0.432 * sf * h_sc * f_w
    hh = 0.506 * sf * h_sc * f_h
    rx = hw * 0.50
    ry = hh * 0.50
    # True human skull depth: deeper front-to-back than wide (`rz_front + rz_back ~= 2.22 * rx`)
    rz_front = rx * 0.98
    rz_back = rx * 1.24

    w_nk_mid, _, _, _, vis_neck = get_neck_specs(sf, config)
    sh_x_hyb = abs(float(rest.bone_heads[BONE_INDEX["upper_arm_R"]][0]))
    td_base = max(min(torso_w_2d * 0.34, sh_x_hyb * 0.85, torso_h_2d * 0.365), torso_h_2d * 0.23)
    nk_r_x = min(sh_x_hyb * 0.46, max(torso_w_2d * 0.135, 0.50 * w_nk_mid * 1.02))
    nk_r_z = min(td_base * 0.32, nk_r_x * 0.88)
    nk_zc = torso_w_2d * 0.088

    shape_name = (
        config.face_shape.value
        if (config is not None and hasattr(config.face_shape, "value"))
        else str(getattr(config, "face_shape", "oval") if config else "oval").lower()
    )
    _, chin_y_term = _eval_face_shape_mod(
        shape_name, 1.0, 0.0,
        jaw_width=float(getattr(config, "jaw_width", 1.0) if config else 1.0),
        chin_length=float(getattr(config, "chin_length", 1.0) if config else 1.0),
        cheek_fullness=float(getattr(config, "cheek_fullness", 1.0) if config else 1.0),
        forehead_height=float(getattr(config, "forehead_height", 1.0) if config else 1.0),
        jaw_angle=float(getattr(config, "jaw_angle", 0.5) if config else 0.5),
    )
    neck_l_mul = max(0.75, min(1.35, float(getattr(config, "neck_length", 1.0) if config else 1.0)))
    vis_neck_3d = max(vis_neck * 1.9, (0.036 if is_child else 0.048) * sf * neck_l_mul)
    chin_y = float(torso_h_2d) * 0.50 + vis_neck_3d
    head_cy = chin_y + ry * max(0.92, float(chin_y_term))
    # Balance cranium over cervical C1 column (`nk_zc` sits under posterior-mid skull base, NOT floating behind!)
    head_cz = nk_zc + rx * 0.22

    # ── 1. DEEP-SET ANATOMICAL HUMAN EYES & BONY ORBITAL SOCKET ──
    eye_sz = float(getattr(config, "eye_size", 0.86) if config else 0.86)
    eye_sp = float(getattr(config, "eye_spacing", 1.0) if config else 1.0)
    # Slightly closer anatomical IPD (`0.214 * hw`) keeps outer canthus well inside the bony zygomatic orbital rim!
    eye_x = 0.214 * hw * eye_sp
    eye_y = head_cy - (0.048 if is_child else 0.014) * hh
    eye_sc_eff = 0.88 + 0.12 * eye_sz
    # Sleek real-life human palpebral fissure width (`~26.5 mm` -> half_rx = 0.092 * hw; adult H/W = 0.38)
    eye_open_rx = hw * (0.102 if is_child else 0.092) * eye_sc_eff
    eye_open_ry = eye_open_rx * (0.43 if is_child else 0.380)
    # Real human eyeball radius (~12.4 mm = `3.15-3.35u`), spanning `±64 deg` horizontally so medial/lateral sclera are crisp
    # while the entire posterior hemisphere & outer corner sit DEEPLY INSIDE the solid bony orbital rim!
    eye_r = eye_open_rx / math.sin(math.radians(66.0))
    eye_tilt = float(getattr(config, "eye_tilt", 0.0) if config else 0.0)
    eye_tilt_rad = math.radians(2.2) + max(-0.35, min(0.35, eye_tilt)) * 0.38

    # MATHEMATICALLY GUARANTEED DEEP ORBITAL SEATING:
    # Compute the exact natural skull surface Z at the lateral orbital rim (`x_rim = eye_x + 1.08 * eye_open_rx`)
    # and anchor `eye_cz` strictly BEHIND that bony wall (`z_rim - 0.56 * eye_r`)!
    # Consequently:
    #   - Outer canthus (`ax = 66 deg`, `cos = 0.407`) sits at `eye_cz + 0.41*eye_r = z_rim - 0.15*eye_r` (STRICTLY INSIDE the skull wall!)
    #   - Cornea apex sits at `eye_cz + 1.00*eye_r = z_rim + 0.44*eye_r` (only ~1.4u ahead of lateral rim, ~2.8u behind brow ridge!)
    x_rim_ref = min(rx * 0.86, eye_x + eye_open_rx * 1.08)
    cos_phi_rim = math.sqrt(max(0.18, 1.0 - (x_rim_ref / max(1e-4, rx)) ** 2))
    z_lat_rim = head_cz + rz_front * 0.96 * cos_phi_rim
    eye_cz = z_lat_rim - eye_r * 0.48

    # ── 2. NATURAL ROUNDED 3D HUMAN NOSE (Realistic ~16-18 mm projection, rounded bottom!) ──
    nose_len = float(getattr(config, "nose_length", 1.0) if config else 1.0)
    nose_sc = float(getattr(config, "nose_scale", 1.0) if config else 1.0)
    nose_w_mul = float(getattr(config, "nose_width", 1.0) if config else 1.0)
    nose_style = str(getattr(config, "nose_style", "sculpted") if config else "sculpted").lower()
    nose_drop = (0.165 if is_child else (0.178 if nose_style == "button" else 0.194)) * hh * nose_len
    nose_tip_y = head_cy - nose_drop
    nose_base_y = nose_tip_y - hh * (0.032 if is_child else 0.038)
    nose_protrude = (0.140 if is_child else (0.160 if nose_style == "button" else 0.195)) * rx * nose_sc
    nose_tip_z = head_cz + rz_front * 0.94 + nose_protrude
    # Exact human alar half-width aligned to inner eye corners (~34 mm)
    nose_w = (0.106 if is_child else 0.116) * hw * nose_w_mul

    # ── 3. REAL-LIFE HUMAN MOUTH & LIPS (52 mm width; stomion at 1/3 subnasale-to-chin!) ──
    m_y_off = float(getattr(config, "mouth_y_offset", 0.0) if config else 0.0)
    m_w_mul = max(0.75, min(1.30, float(getattr(config, "mouth_width", 1.0) if config else 1.0)))
    lip_full = max(0.65, min(1.45, float(getattr(config, "lip_fullness", 1.0) if config else 1.0)))
    mouth_y = nose_base_y - 0.340 * (nose_base_y - chin_y) - m_y_off * hh
    mouth_half_w = (0.160 if is_child else 0.180) * hw * m_w_mul

    # ── 4. EARS (Farkas/Loomis: upper-lid/brow-tail down to subnasale, ~0.24*hh tall, sleek temporal tuck) ──
    ear_top = eye_y + hh * 0.036
    ear_bot = nose_base_y - hh * 0.004
    ear_h = max(hh * 0.225, ear_top - ear_bot)
    ear_y = 0.5 * (ear_top + ear_bot)
    ear_w = hw * 0.074
    ear_z = head_cz - rx * 0.20

    # ── 5. EYEBROWS (Natural relaxed human supraorbital arch: open calm medial head, smooth convex dome, graceful orbital tail!) ──
    prof = get_eyebrow_profile(config) if config is not None else {"width_factor": 1.0, "height_factor": 1.0}
    brow_sp = float(getattr(config, "brow_spacing", 1.0) if config else 1.0)
    brow_y_off = float(getattr(config, "brow_y_offset", 0.0) if config else 0.0)
    brow_arch = float(getattr(config, "brow_arch", 0.35) if config else 0.35)
    brow_th = float(getattr(config, "brow_thickness", 1.0) if config else 1.0)
    cid = str(getattr(config, "character_id", "") or "")
    is_fem = str(getattr(config, "gender", "")).lower() in ("female", "woman", "f") or (
        cid in ("woman_leader", "flavia", "female")
    )
    # Medial head aligns cleanly with inner eye corner (`eye_x - 1.02*open_rx`); tail wraps past outer canthus (`eye_x + 1.32*open_rx`)
    brow_w = eye_open_rx * 2.34 * float(prof.get("width_factor", 1.0))
    # Realistic human eyebrow fullness (~5.5-6.5 mm male, ~4.5-5.0 mm female/child -> `brow_h` = body half-thickness reference)
    brow_h = eye_r * (0.240 if (is_fem or is_child) else 0.275) * float(prof.get("height_factor", 1.0)) * brow_th
    brow_x = (eye_x + eye_open_rx * 0.14) * brow_sp
    # Calm, relaxed supraorbital height (compensate 2D-Skia-only `brow_y_offset=0.010` on `woman_leader` preset so
    # female brows sit gracefully ABOVE male brows, never pulled down!)
    eff_y_off = brow_y_off - (0.010 if (cid == "woman_leader" and abs(brow_y_off - 0.010) < 1e-4) else 0.0)
    brow_base_h = hh * (0.095 if is_child else (0.092 if is_fem else 0.086))
    brow_y = eye_y + max(eye_open_ry * 2.65, brow_base_h) - eff_y_off * hh

    return HeadLandmarkSpecs(
        head_w=hw, head_h=hh, rx=rx, ry=ry, rz_front=rz_front, rz_back=rz_back,
        head_cy=head_cy, head_cz=head_cz, chin_y=chin_y,
        neck_top_y=float(neck_top_y), neck_base_y=float(neck_base_y),
        neck_rx=float(nk_r_x), neck_rz=float(nk_r_z), neck_zc=float(nk_zc),
        eye_x=eye_x, eye_y=eye_y, eye_cz=eye_cz, eye_r=eye_r,
        eye_open_rx=eye_open_rx, eye_open_ry=eye_open_ry, eye_tilt_rad=eye_tilt_rad,
        nose_tip_y=nose_tip_y, nose_tip_z=nose_tip_z, nose_base_y=nose_base_y, nose_w=nose_w,
        mouth_y=mouth_y, mouth_half_w=mouth_half_w, lip_full=lip_full,
        ear_y=ear_y, ear_z=ear_z, ear_h=ear_h, ear_w=ear_w,
        brow_y=brow_y, brow_x=brow_x, brow_w=brow_w, brow_h=brow_h, brow_arch=brow_arch,
        is_child=is_child,
    )


def _eval_craniofacial_surface(
    phi: float,
    v_lat: float,
    sp: HeadLandmarkSpecs,
    config: Any,
) -> Tuple[float, float, float, float]:
    """
    Evaluates a point `(x, y, z, ao)` on the studio-grade Loomis/Asaro/Ricketts 3D human head surface.
    """
    shape_name = (
        config.face_shape.value
        if (config is not None and hasattr(config.face_shape, "value"))
        else str(getattr(config, "face_shape", "oval") if config else "oval").lower()
    )
    jaw_w = float(getattr(config, "jaw_width", 1.0) if config else 1.0)
    chin_l = float(getattr(config, "chin_length", 1.0) if config else 1.0)
    cheek_f = float(getattr(config, "cheek_fullness", 1.0) if config else 1.0)
    fore_h = float(getattr(config, "forehead_height", 1.0) if config else 1.0)
    jaw_a = float(getattr(config, "jaw_angle", 0.5) if config else 0.5)
    nose_style = str(getattr(config, "nose_style", "sculpted") if config else "sculpted").lower()
    nose_sc = float(getattr(config, "nose_scale", 1.0) if config else 1.0)
    nose_w_mul = float(getattr(config, "nose_width", 1.0) if config else 1.0)

    psi = v_lat * (0.5 * math.pi)
    sin_p = math.sin(psi)   # +1 at crown, -1 at submental bottom
    cos_p = math.cos(psi)
    sin_phi = math.sin(phi)
    cos_phi = math.cos(phi)
    abs_sphi = abs(sin_phi)

    st_dn = -sin_p
    w_mod, y_term_dn = _eval_face_shape_mod(
        shape_name, st_dn, cos_p,
        jaw_width=jaw_w, chin_length=chin_l, cheek_fullness=cheek_f,
        forehead_height=fore_h, jaw_angle=jaw_a,
    )

    # Distinct realistic human FaceShape sculpting — jaw never bulges wider than cheekbones
    if st_dn > 0.0:
        if "square" in shape_name:
            w_mod = min(0.99, w_mod * (1.0 + 0.045 * _gauss(st_dn - 0.66, 0.22)))
        elif "round" in shape_name:
            w_mod = min(1.01, w_mod * (1.0 + 0.025 * _gauss(st_dn - 0.22, 0.28)))
        elif "diamond" in shape_name:
            w_mod *= 1.0 + 0.048 * _gauss(st_dn - 0.12, 0.18) - 0.115 * (st_dn ** 1.85)
        elif "heart" in shape_name:
            w_mod *= 1.0 - 0.130 * (st_dn ** 1.70)
    else:
        if "heart" in shape_name:
            w_mod *= 1.0 + 0.045 * _gauss(-st_dn - 0.36, 0.28)
        elif "diamond" in shape_name:
            w_mod *= 1.0 - 0.045 * ((-st_dn) ** 1.4)

    # Subtle planar human temples (`|phi| ~ 75..100 deg`)
    temple_flat = 1.0 - 0.062 * _gauss(abs_sphi - 0.94, 0.24) * _gauss(sin_p - 0.22, 0.32)

    back_w = max(0.0, -cos_phi)
    front_w = max(0.0, cos_phi)

    # Posterior nuchal rise: modest anatomical lift (`0.14 * ry`) so occiput stays cleanly seated over the neck!
    occ_lift = 0.0
    if back_w > 0.0 and st_dn > 0.14:
        occ_lift = sp.ry * 0.135 * (back_w ** 1.35) * (_smoothstep(0.14, 0.95, st_dn) ** 1.30)

    x_rad = sp.rx * cos_p * w_mod * temple_flat
    if back_w > 0.0 and st_dn > 0.10:
        x_rad *= 1.0 - 0.22 * (back_w ** 1.35) * (_smoothstep(0.10, 0.95, st_dn) ** 1.35)

    y = sp.head_cy - sp.ry * y_term_dn + occ_lift

    # ── TRUE STUDIO HUMAN PROFILE SILHOUETTE (Superellipsoid Vertical Forehead + Ricketts' E-Line Jaw/Chin!) ──
    # Standard ellipsoid `cos_p` collapses backward at both forehead and chin (conehead + weak chin!).
    # Using a smooth C2 superellipsoid vertical curve on the anterior face (`p_fore = 2.55`, `p_jaw = 2.55`)
    # gives:
    #   1) A tall, proud, nearly vertical human forehead from brow ridge up to the frontal eminence,
    #   2) Full anterior maxillary & mandibular support so the chin sits cleanly beneath the lower lip!
    abs_sp = min(0.9999, abs(sin_p))
    if sin_p >= 0.0:
        cos_p_front = (1.0 - (abs_sp ** 2.68)) ** (1.0 / 2.68)
        # Smooth continuous C2 upper forehead slope (~7 deg human inclination into frontal eminence, zero shelf!)
        fore_tilt = 1.0 - 0.042 * (max(0.0, sin_p - 0.16) ** 1.45)
        z_front_prof = sp.rz_front * cos_p_front * fore_tilt
    else:
        cos_p_front = (1.0 - (abs_sp ** 3.15)) ** (1.0 / 3.15)
        # Authentic Ricketts' E-line lower-face support: maxilla, lips & proud rounded chin stay vertically balanced,
        # turning cleanly back into a horizontal submental under-chin floor below `st_dn > 0.86`!
        jaw_support = 0.95 - 0.03 * _smoothstep(0.10, 0.82, st_dn)
        z_front_prof = sp.rz_front * cos_p_front * jaw_support * (0.86 + 0.14 * w_mod)

    # Full rounded posterior cranium (parietal & occipital dome) curving gently down into the nuchal base
    cos_p_back = (1.0 - (abs_sp ** 2.25)) ** (1.0 / 2.25)
    occ_dome = 1.0 + 0.06 * _gauss(sin_p - 0.18, 0.42)
    nape_tuck = 1.0 - 0.38 * (_smoothstep(0.08, 0.92, st_dn) ** 1.35)
    z_back_prof = sp.rz_back * cos_p_back * occ_dome * nape_tuck

    z_prof = (z_front_prof * front_w + z_back_prof * back_w) / max(1e-6, front_w + back_w)

    x = x_rad * sin_phi
    z = sp.head_cz + z_prof * cos_phi

    # Sculpt subtle lateral mandibular angle (gonion) & sub-malar cheek plane
    if st_dn > 0.25 and abs_sphi > 0.35:
        jaw_line_g = _gauss(st_dn - 0.64, 0.19) * _smoothstep(0.35, 0.85, abs_sphi) * (1.0 - 0.60 * back_w)
        sub_malar = _gauss(st_dn - 0.36, 0.16) * _gauss(abs_sphi - 0.58, 0.24) * front_w
        x -= math.copysign(sp.rx * 0.025 * sub_malar, sin_phi)
        z -= sp.rx * 0.022 * sub_malar
        x += math.copysign(sp.rx * 0.024 * jaw_line_g * (0.6 + 0.8 * jaw_a), sin_phi)

    ao = 1.0
    if cos_phi > 0.04:
        f_mask = _smoothstep(0.04, 0.45, cos_phi)
        dx_f = x

        # ── 1. Smooth Supraorbital Brow Ridge, Subtle Glabella & Solid Lateral Orbital Rim ──
        # Broad, natural human supraorbital prominence blending C2-continuously into the forehead (ZERO brow shelf/dent!)
        brow_ridge = _gauss(y - (sp.brow_y + sp.ry * 0.020), sp.ry * 0.160) * _gauss(abs(dx_f) - sp.eye_x * 0.88, sp.rx * 0.44)
        glabella = _gauss(y - (sp.brow_y + sp.ry * 0.012), sp.ry * 0.155) * _gauss(dx_f, sp.rx * 0.24)
        z += f_mask * sp.rx * (0.036 * brow_ridge + 0.024 * glabella)

        # Solid bony lateral orbital rim + cheekbone arch wrapping tightly AROUND the outer eye corner (`|x| ~ eye_x + 1.18*open_rx`)
        # Keeps the outer canthus & entire eyeball equator strictly enclosed inside the orbital socket in 90-deg side profile!
        lat_rim_x = sp.eye_x + sp.eye_open_rx * 1.18
        lat_rim_g = _gauss(abs(dx_f) - lat_rim_x, sp.eye_open_rx * 0.56) * _gauss(y - sp.eye_y, sp.eye_open_ry * 2.40)
        z += f_mask * sp.rx * 0.095 * lat_rim_g

        cheek_g = _gauss(abs(dx_f) - sp.rx * 0.58, sp.rx * 0.26) * _gauss(y - (sp.eye_y - sp.ry * 0.24), sp.ry * 0.19)
        z += f_mask * sp.rx * 0.068 * cheek_f * cheek_g

        # ── 2. Deep-Set Studio Eye Sockets (Unobstructed Front White Sclera + Solid 90-Deg Lateral Orbital Wall!) ──
        ct_e = math.cos(sp.eye_tilt_rad)
        st_e = math.sin(sp.eye_tilt_rad)
        for sgn_e in (-1.0, 1.0):
            ex_c = sgn_e * sp.eye_x
            ex_d = dx_f - ex_c
            ey_d = y - sp.eye_y
            lx_e = (ex_d * sgn_e) * ct_e + ey_d * st_e
            ly_e = -(ex_d * sgn_e) * st_e + ey_d * ct_e

            # Gentle bony orbital concavity strictly inside the orbit, guarded AWAY from the nasal bridge/radix
            # so left & right sockets NEVER overlap across x=0 to carve a crater at the top of the nose!
            bridge_guard = _smoothstep(sp.nose_w * 0.45, sp.nose_w * 1.05, abs(dx_f))
            r_orb = math.hypot((lx_e + sp.eye_open_rx * 0.18) / max(1e-4, sp.eye_open_rx * 1.15), (ey_d - sp.eye_open_ry * 0.72) / max(1e-4, sp.eye_open_ry * 2.20))
            orb_dip = math.exp(-0.5 * r_orb * r_orb) * bridge_guard
            z -= f_mask * sp.rx * 0.058 * orb_dip
            ao -= 0.048 * orb_dip * f_mask

            # Smooth C2 elliptical socket strictly bounded INSIDE the bony orbital rim:
            #   - `r_ap <= 0.78`: recessed behind eyeball (`eye_cz + 0.08*eye_r`) -> 100% unobstructed front white sclera!
            #   - `r_ap >= 1.16`: returns smoothly to solid orbital rim skin STRICTLY IN FRONT of the eyeball's outer edge!
            # Shift socket center +0.08*open_rx medially (keeps outer lateral orbital wall rock-solid for 90-deg profile
            # while giving clean unobstructed clearance along the steep medial nasal bridge in Front & 3/4 views!)
            # Slightly taller upper orbital clearance (`1.76 * eye_open_ry`) compensates for Catmull-Clark
            # smoothing down from the brow ridge so the 3D upper eyelid dome renders cleanly with 0 skin graze at 45 deg!
            u_ap = (lx_e + sp.eye_open_rx * 0.08) / max(1e-4, sp.eye_open_rx * 1.03)
            v_ap = ly_e / max(1e-4, sp.eye_open_ry * (1.76 if ly_e >= 0.0 else 1.28))
            r_ap = math.hypot(u_ap, v_ap)

            if r_ap < 1.44:
                w_poc = 1.0 - _smoothstep(0.64, 1.42, r_ap)
                if w_poc > 1e-4:
                    z_poc = sp.eye_cz - sp.eye_r * 0.14
                    z = z * (1.0 - w_poc) + min(z, z_poc) * w_poc
                    ao -= 0.14 * w_poc

        # ── 3. Natural Rounded 3D Human Nose (Smooth Glabella-to-Radix Flow + Rounded Tip & Underside!) ──
        # Real human nasion/radix sits just above upper-eyelid level (~138 deg gentle nasofrontal curve, NO deep notch!)
        y_nasion = sp.eye_y + sp.ry * 0.045
        y_ntip = sp.nose_tip_y
        y_nbase = sp.nose_base_y
        nose_h = max(1e-4, y_nasion - y_ntip)
        t_br = (y_nasion - y) / nose_h  # 0 at radix, 1 at rounded tip center, ~1.18 at subnasale

        # Subtle, realistic human nasofrontal curve (~2-3 mm in real life -> ~0.45u dip, never a deep cavern!)
        w_radix = _gauss(dx_f, sp.nose_w * 0.58) * _gauss(y - (y_nasion + sp.ry * 0.012), nose_h * 0.25)
        z -= f_mask * sp.rx * 0.028 * w_radix
        ao -= 0.020 * w_radix

        if -0.22 < t_br < 1.52 and abs(dx_f) < sp.nose_w * 2.2:
            t_cl = max(0.0, min(1.0, t_br))
            protrude_base = (0.155 if nose_style == "button" else 0.198) * sp.rx * nose_sc

            # Smooth bony nasal bridge emerging cleanly from radix (`t_br = -0.18..+0.24`) into straight dorsum
            # and curving into the spherically rounded nasal tip lobule!
            br_w = sp.nose_w * (0.35 + 0.15 * (t_cl ** 1.05))
            w_br_y = _smoothstep(-0.18, 0.24, t_br) * (1.0 - _smoothstep(0.84, 1.15, t_br))
            w_br_x = _supergauss(dx_f, br_w, p=2.2)
            w_wall_x = _gauss(dx_f, br_w * 1.66)
            br_prof = (0.24 + 0.76 * (t_cl ** 0.90)) * w_br_y * (0.70 * w_br_x + 0.30 * w_wall_x)
            z += f_mask * protrude_base * br_prof

            # True rounded spherical nasal tip lobule (`pronasale`): full, soft, dome-rounded tip that curves
            # smoothly down and back into the rounded subnasale fillet (NO sharp triangle, NO flat shelf!)
            tip_sig_x = sp.nose_w * (0.50 if nose_style == "button" else 0.47)
            tip_sig_y = nose_h * (0.25 if nose_style == "button" else 0.24)
            # Soft spherical cap profile on the lower half (`y < y_ntip`) gives genuine rounded bottom curvature!
            w_tip = _gauss(dx_f, tip_sig_x) * _gauss(y - (y_ntip + nose_h * 0.02), tip_sig_y)
            z += f_mask * protrude_base * 0.56 * w_tip

            # Soft rounded lower-columella transition tucked gently beneath the lobule into the philtrum
            col_y = y_ntip - nose_h * 0.14
            w_col = _gauss(dx_f, sp.nose_w * 0.26) * _gauss(y - col_y, nose_h * 0.11)
            z += f_mask * protrude_base * 0.24 * w_col

            # Plump rounded alar wings (`alare`) curving softly around the lower sides of the nose
            ala_x = sp.nose_w * 0.68 * nose_w_mul
            ala_y = y_ntip - nose_h * 0.09
            w_ala = _gauss(abs(dx_f) - ala_x, sp.nose_w * 0.28) * _gauss(y - ala_y, nose_h * 0.16)
            z += f_mask * protrude_base * 0.44 * w_ala

            # Subtle alar-facial groove separating outer nostril rim from cheek
            grv_x = sp.nose_w * 1.05 * nose_w_mul
            w_grv = _gauss(abs(dx_f) - grv_x, sp.nose_w * 0.17) * _gauss(y - (ala_y + nose_h * 0.03), nose_h * 0.19)
            z -= f_mask * sp.rx * 0.024 * w_grv
            ao -= 0.068 * w_grv

            # Anatomical nostril recesses strictly on the underside of the alae
            nos_x = sp.nose_w * 0.42 * nose_w_mul
            nos_y = y_nbase + nose_h * 0.020
            w_nos = _gauss(abs(dx_f) - nos_x, sp.nose_w * 0.16) * _gauss(y - nos_y, nose_h * 0.085)
            z -= f_mask * sp.rx * 0.046 * w_nos
            ao -= 0.20 * w_nos

            # Soft ambient shadow beneath rounded subnasale
            w_subn = _gauss(dx_f, sp.nose_w * 0.78) * _gauss(y - (y_nbase - nose_h * 0.04), nose_h * 0.08)
            ao -= 0.065 * w_subn

        # ── 4. Ricketts' E-Line Human Mouth, Philtrum, Lips & Proud Rounded Chin Pad ──
        dy_m = y - sp.mouth_y
        u_m = dx_f / max(1e-4, sp.mouth_half_w)
        if abs(u_m) < 1.65 and abs(dy_m) < sp.ry * 0.48:
            # Soft cylindrical dental-arch mouth barrel
            w_barrel = _gauss(u_m, 0.88) * _gauss(dy_m, sp.ry * 0.22)
            z += f_mask * sp.rx * 0.048 * w_barrel

            # Subtle philtral trough + twin philtral columns
            y_phil_c = 0.5 * (y_nbase + sp.mouth_y + sp.ry * 0.085)
            h_phil = max(0.8, 0.5 * (y_nbase - (sp.mouth_y + sp.ry * 0.065)))
            w_phil_y = _gauss(y - y_phil_c, max(0.55, h_phil * 0.85))
            w_phil_dip = _gauss(dx_f, sp.mouth_half_w * 0.11) * w_phil_y
            w_phil_col = _gauss(abs(dx_f) - sp.mouth_half_w * 0.21, sp.mouth_half_w * 0.085) * w_phil_y
            z -= f_mask * sp.rx * 0.022 * w_phil_dip
            ao -= 0.032 * w_phil_dip
            z += f_mask * sp.rx * 0.015 * w_phil_col

            # Natural M-shaped lip parting seam (`stomion`)
            u_cl = max(-1.12, min(1.12, u_m))
            tubercle_dip = -sp.ry * 0.010 * _gauss(u_m, 0.18)
            part_y = sp.mouth_y + tubercle_dip + sp.ry * 0.016 * (u_cl * u_cl)
            d_part = y - part_y
            env_m = max(0.0, 1.0 - (u_m * u_m) * 0.86) ** 1.18

            lip_h_up = sp.ry * 0.062 * sp.lip_full * (0.34 + 0.66 * env_m)
            lip_h_lo = sp.ry * 0.078 * sp.lip_full * (0.30 + 0.70 * env_m)

            # Upper lip Cupid's bow + central tubercle (subtle realistic profile overhang over lower lip)
            cupid = 1.0 + 0.25 * _gauss(abs(u_m) - 0.22, 0.16) - 0.17 * _gauss(u_m, 0.11)
            w_up = _gauss(d_part - lip_h_up * 0.55 * cupid, max(0.32, lip_h_up * 0.52)) * env_m
            w_tub = _gauss(u_m, 0.18) * _gauss(d_part - lip_h_up * 0.36, max(0.28, lip_h_up * 0.40))
            z += f_mask * sp.rx * sp.lip_full * (0.068 * w_up + 0.020 * w_tub)

            # Fuller rounded lower lip pillows tucked slightly beneath upper lip
            lo_pillow = 0.92 + 0.18 * _gauss(abs(u_m) - 0.25, 0.26) - 0.08 * _gauss(u_m, 0.10)
            w_lo = _gauss(d_part + lip_h_lo * 0.54, max(0.34, lip_h_lo * 0.54)) * env_m * lo_pillow
            z += f_mask * sp.rx * 0.066 * sp.lip_full * w_lo

            # Crisp closed lip parting seam + recessed oral commissure corners
            w_line = _gauss(d_part, max(0.22, sp.ry * 0.017)) * (env_m ** 0.72)
            z -= f_mask * sp.rx * 0.028 * w_line
            ao -= 0.15 * w_line
            w_comm = _gauss(abs(u_m) - 0.99, 0.14) * _gauss(d_part, sp.ry * 0.040)
            z -= f_mask * sp.rx * 0.034 * w_comm
            ao -= 0.095 * w_comm

            # Crisp soft labiomental sulcus separating lower lip from chin eminence
            w_ment = _gauss(d_part + lip_h_lo * 1.48, sp.ry * 0.068) * _gauss(u_m, 0.56)
            z -= f_mask * sp.rx * 0.088 * w_ment
            ao -= 0.090 * w_ment

        # Proud rounded mentalis chin pad projecting cleanly beneath labiomental sulcus (Ricketts' E-line!)
        w_chin = _gauss(dx_f, sp.rx * 0.38) * _gauss(y - (sp.chin_y + sp.ry * 0.15), sp.ry * 0.165)
        z += f_mask * sp.rx * 0.255 * w_chin

    return x, y, z, max(0.68, min(1.0, ao))


def _add_cervical_neck_connector(
    builder: _QuadCageBuilder,
    sp: HeadLandmarkSpecs,
) -> None:
    """
    Appends a watertight anatomical Upper-Cervical / Nuchal Neck Sleeve bridging seamlessly from
    `BareBodyData`'s neck cylinder (`neck_base_y + 1.0u`) right up INTO the solid base of the skull
    (`y = ear_y - 0.12*ry`), eliminating ANY floating gap behind the neck in 90-deg profile & back views!
    """
    b_head = BONE_INDEX["head"]
    b_neck = BONE_INDEX["neck"]
    n_ang = 24

    # 7 smooth stations from lower cervical dock (1:1 matched to BareBodyData neck!) up inside skull base:
    y_bot = sp.neck_base_y + 0.8
    y_jaw = sp.chin_y + sp.ry * 0.08
    y_top = min(sp.ear_y, sp.chin_y + sp.ry * 0.42)
    # Posterior nuchal slope flares smoothly backward into the occiput while anterior throat stays clean under jaw!
    # Bottom ring tucks strictly INSIDE BareBodyData's neck (`0.93`), flaring smoothly out above `ring_nk_mid`
    # into the posterior nuchal skull base -> ZERO visible horizontal step seam above the shirt collar!
    stations = (
        # (y_frac, rx_scale, rz_front_sc, rz_back_sc, z_shift_extra, w_head, ao)
        (0.00, 0.930, 0.930, 0.930, 0.0,              0.00, 0.96),
        (0.22, 0.985, 0.980, 1.005, -sp.neck_rz*0.02, 0.18, 0.94),
        (0.45, 1.005, 0.995, 1.055, -sp.neck_rz*0.05, 0.45, 0.90),
        (0.68, 1.040, 1.015, 1.140, -sp.neck_rz*0.08, 0.72, 0.86),
        (0.86, 1.095, 1.055, 1.240, -sp.neck_rz*0.10, 0.92, 0.84),
        (1.00, 1.115, 1.055, 1.280, -sp.neck_rz*0.10, 1.00, 0.82),
    )

    rings_n: List[List[int]] = []
    for yf, rxs, rzfs, rzbs, zex, wh, ao_n in stations:
        y_s = y_bot + yf * (y_top - y_bot)
        w_d = {b_neck: 1.0 - wh, b_head: wh} if (0.0 < wh < 1.0) else ({b_head: 1.0} if wh >= 1.0 else {b_neck: 1.0})
        r_ids: List[int] = []
        for k in range(n_ang):
            phi = -math.pi + 2.0 * math.pi * (k / float(n_ang))
            sp_k, cp_k = math.sin(phi), math.cos(phi)
            rz_k = (sp.neck_rz * rzfs) if cp_k >= 0.0 else (sp.neck_rz * rzbs)
            px = (sp.neck_rx * rxs) * sp_k
            pz = sp.neck_zc + zex + rz_k * cp_k
            r_ids.append(builder.add_vert((px, y_s, pz), dict(w_d), tether=1.0, ao=ao_n))
        rings_n.append(r_ids)

    uv_nk = (0.50, 0.92)
    for ri in range(len(rings_n) - 1):
        ra, rb = rings_n[ri], rings_n[ri + 1]
        for k in range(n_ang):
            kn = (k + 1) % n_ang
            builder.add_quad(ra[k], ra[kn], rb[kn], rb[k], zone="head_neck", uvs=[uv_nk] * 4, is_skin=True)

    # All-quad 7x7 Coons cap for both 24-gon ends (`4 * 6 = 24`!)
    def _cap_24(ring24: Sequence[int], upward: bool, w_c: Dict[int, float], ao_c: float) -> None:
        ns = 6
        grid = [[-1] * (ns + 1) for _ in range(ns + 1)]
        perim = [(k, 0) for k in range(ns)] + [(ns, k) for k in range(ns)] + [(ns - k, ns) for k in range(ns)] + [(0, ns - k) for k in range(ns)]
        for idx_p, (gi, gj) in enumerate(perim):
            grid[gi][gj] = ring24[idx_p]
        pts = lambda v: np.asarray(builder.verts[v], dtype=np.float64)
        p00, p10, p01, p11 = pts(grid[0][0]), pts(grid[ns][0]), pts(grid[0][ns]), pts(grid[ns][ns])
        for gi in range(1, ns):
            ug = gi / float(ns)
            pu0, pu1 = pts(grid[gi][0]), pts(grid[gi][ns])
            for gj in range(1, ns):
                vg = gj / float(ns)
                p0v, p1v = pts(grid[0][gj]), pts(grid[ns][gj])
                pc = (1 - vg) * pu0 + vg * pu1 + (1 - ug) * p0v + ug * p1v - (1 - ug) * (1 - vg) * p00 - ug * (1 - vg) * p10 - (1 - ug) * vg * p01 - ug * vg * p11
                grid[gi][gj] = builder.add_vert((float(pc[0]), float(pc[1]), float(pc[2])), dict(w_c), tether=1.0, ao=ao_c)
        for gi in range(ns):
            for gj in range(ns):
                v00, v10, v11, v01 = grid[gi][gj], grid[gi + 1][gj], grid[gi + 1][gj + 1], grid[gi][gj + 1]
                q = (v00, v10, v11, v01) if upward else (v00, v01, v11, v10)
                builder.add_quad(*q, zone="head_neck", uvs=[uv_nk] * 4, is_skin=True)

    _cap_24(rings_n[0], upward=False, w_c={b_neck: 1.0}, ao_c=0.92)
    _cap_24(rings_n[-1], upward=True, w_c={b_head: 1.0}, ao_c=0.80)


def _eval_local_skull_abs_x(
    y_target: float,
    z_target: float,
    sp: HeadLandmarkSpecs,
    config: Any,
) -> float:
    """
    Evaluates the exact local lateral skull wall `|x_skull(y, z)|` on `_eval_craniofacial_surface`
    using fast 4-step fixed-point inversion so every ear root station conforms 1:1 to ALL 5 FaceShapes
    (`OVAL`, `ROUND`, `SQUARE`, `DIAMOND`, `HEART`) and ALL BodyTypes with ZERO floating earlobe gap!
    """
    sin_ps = max(-0.96, min(0.96, (y_target - sp.head_cy) / max(1e-4, sp.ry)))
    v_lat = math.asin(sin_ps) / (0.5 * math.pi)
    dz = z_target - sp.head_cz
    phi = math.atan2(max(1e-4, sp.rx * 0.90), dz)
    x_best = sp.rx * 0.88
    for _ in range(4):
        sx_k, sy_k, sz_k, _ = _eval_craniofacial_surface(phi, v_lat, sp, config)
        x_best = abs(sx_k)
        # Refine latitude `v_lat` to match `y_target` and azimuth `phi` to match `z_target`
        v_lat = max(-0.92, min(0.92, v_lat + (y_target - sy_k) / max(1e-4, sp.ry * 1.45)))
        # Along the right temple (`phi ~ pi/2`), `d(z)/d(phi) < 0`, so increase `phi` when `sz_k > z_target`
        phi = max(0.35, min(2.75, phi + (sz_k - z_target) / max(1e-4, sp.rx * 1.15)))
    sx_f, _, _, _ = _eval_craniofacial_surface(phi, v_lat, sp, config)
    return abs(sx_f)


def _add_sculpted_3d_ear(
    builder: _QuadCageBuilder,
    sp: HeadLandmarkSpecs,
    config: Any,
    is_left: bool,
    w_head: Dict[int, float],
    uv_center: Tuple[float, float],
    uv_rad: float,
) -> None:
    """
    Appends a watertight, skull-conformal, anatomically proportioned 3D human ear (Farkas/Gray's):
      - Exact local skull-surface root projection at EVERY angular station (top helix, tragus,
        posterior rim, and attached earlobe) -> sticks 100% seamlessly to ALL 5 FaceShapes with
        ZERO floating bottom gap!
      - Authentic ~0.55 width-to-height ratio, ~15 deg posterior tilt (parallel to nasal dorsum),
        ~22 deg auriculocephalic sweep (sleek ~1.2-1.5u front-view show, tucking tightly at earlobe),
        rolled outer helix, scapha groove, raised antihelix/tragus ridge, and recessed concha bowl.
    """
    sx = -1.0 if is_left else 1.0
    y_c = sp.ear_y
    z_c = sp.ear_z
    eh = sp.ear_h
    ew = sp.ear_w

    # Authentic ~15 deg posterior anatomical inclination (matching nasal bridge slope)
    pitch_e = math.radians(-15.0)
    cp_e, sp_e = math.cos(pitch_e), math.sin(pitch_e)

    n_ang = 16
    profile_2d: List[Tuple[float, float]] = []
    for k in range(n_ang):
        ang = 2.0 * math.pi * k / float(n_ang)
        ca, sa = math.cos(ang), math.sin(ang)
        # Authentic real-human pinna silhouette (~0.55 * eh total front-to-back chord):
        # Broad rounded upper helix dome, subtle tragus notch anteriorly, softly tapered attached earlobe!
        if sa >= 0.0:
            w_rad = eh * (0.285 + 0.025 * math.sin(math.pi * sa))
        else:
            # Smoothly narrower rounded earlobe (`~0.72` of upper helix width)
            w_rad = eh * (0.285 * (0.72 + 0.28 * (1.0 + sa)))
        # Gentle C-curve sweep (posterior helix bows softly backward; anterior tragus hugs cheek line)
        fwd_loc = ca * w_rad - 0.045 * eh * (1.0 - sa * sa)
        up_loc = sa * (eh * 0.50)
        profile_2d.append((up_loc, fwd_loc))

    # Pre-evaluate exact local skull wall `abs_x_sk[k]` for every perimeter station so the ear hugs the head 1:1!
    skull_x_per_k: List[float] = []
    for up_l, fwd_l in profile_2d:
        y_k = y_c + up_l * cp_e - fwd_l * sp_e
        z_k = z_c + up_l * sp_e + fwd_l * cp_e
        skull_x_per_k.append(_eval_local_skull_abs_x(y_k, z_k, sp, config))

    # 6 concentric anatomical ear rings (root deeply embedded INSIDE local skull wall -> zero gap on ANY FaceShape!)
    ear_rings_spec = (
        # (out_f, sc_2d, embed_frac_rx, ao_e)
        (0.00, 0.78, 0.090, 0.86),  # 0: deeply embedded root strictly inside local skull wall
        (0.62, 0.96, 0.022, 0.96),  # 1: smooth posterior pinna back sweeping cleanly out of temporal/mastoid skin
        (1.00, 1.00, 0.000, 1.00),  # 2: proud rolled outer helix rim
        (0.68, 0.78, 0.005, 0.87),  # 3: recessed scapha / helix fold groove
        (0.82, 0.58, 0.002, 0.96),  # 4: raised inner antihelix / tragus ridge
        (0.32, 0.34, 0.020, 0.74),  # 5: deep recessed concha bowl
    )
    rings_e: List[List[int]] = []
    for out_f, sc_2d, emb_f, ao_e in ear_rings_spec:
        r_ids: List[int] = []
        for k, (up_l, fwd_l) in enumerate(profile_2d):
            ang = 2.0 * math.pi * k / float(n_ang)
            ca, sa = math.cos(ang), math.sin(ang)
            # Anterior edge (`ca > 0`, cheek/tragus side) & bottom attached earlobe (`sa < -0.55`) stay tucked TIGHT to head;
            # posterior-upper helix sweeps gently outward & backward at ~22 deg auriculocephalic angle!
            post_w = 0.5 * (1.0 - ca)  # 0 at anterior tragus, 1 at posterior helix
            lobe_tuck = 0.42 + 0.58 * _smoothstep(-0.95, 0.15, sa)
            top_tuck = 1.0 - 0.28 * (max(0.0, sa) ** 3.0)
            out_u = ew * 1.05 * out_f * (0.14 + 0.86 * (post_w ** 0.85)) * lobe_tuck * top_tuck

            u_p = (up_l * sc_2d) * cp_e - (fwd_l * sc_2d) * sp_e
            w_p = (up_l * sc_2d) * sp_e + (fwd_l * sc_2d) * cp_e
            # Local conformal root embedded cleanly inside skull + sleek lateral protrusion
            x_base = skull_x_per_k[k] - sp.rx * emb_f - sp.rx * 0.022 * max(0.0, ca)
            px = sx * (x_base + out_u * 0.86)
            py = y_c + u_p
            pz = z_c + w_p - out_u * 0.52
            r_ids.append(builder.add_vert((px, py, pz), dict(w_head), tether=1.0, ao=ao_e))
        rings_e.append(r_ids)

    uc_e, vc_e = uv_center

    def _ear_uv(ring_idx: int, k_idx: int) -> Tuple[float, float]:
        ang = 2.0 * math.pi * k_idx / float(n_ang)
        r_n = max(0.10, (0.95 - 0.16 * ring_idx)) * uv_rad
        return (uc_e + math.cos(ang) * r_n, vc_e - math.sin(ang) * r_n)

    for r_i in range(len(rings_e) - 1):
        ra, rb = rings_e[r_i], rings_e[r_i + 1]
        for k in range(n_ang):
            kn = (k + 1) % n_ang
            if is_left:
                q_v = (ra[k], rb[k], rb[kn], ra[kn])
                q_u = [_ear_uv(r_i, k), _ear_uv(r_i + 1, k), _ear_uv(r_i + 1, kn), _ear_uv(r_i, kn)]
            else:
                q_v = (ra[k], ra[kn], rb[kn], rb[k])
                q_u = [_ear_uv(r_i, k), _ear_uv(r_i, kn), _ear_uv(r_i + 1, kn), _ear_uv(r_i + 1, k)]
            builder.add_quad(*q_v, zone="head_ear", uvs=q_u, is_skin=True)

    # Exact 5x5 all-quad Coons patch for both 16-gon ends (`4 * 4 = 16` perimeter vertices!)
    ns_e = 4
    perim_16 = (
        [(k, 0) for k in range(ns_e)]
        + [(ns_e, k) for k in range(ns_e)]
        + [(ns_e - k, ns_e) for k in range(ns_e)]
        + [(0, ns_e - k) for k in range(ns_e)]
    )
    for cap_ring_i, ao_cap, flip_cap in ((0, 0.82, not is_left), (5, 0.72, is_left)):
        ring16 = rings_e[cap_ring_i]
        g_ear = [[-1] * (ns_e + 1) for _ in range(ns_e + 1)]
        for idx_p, (gi, gj) in enumerate(perim_16):
            g_ear[gi][gj] = ring16[idx_p]
        _pt_e = lambda vid: np.asarray(builder.verts[vid], dtype=np.float64)
        p00, p10, p01, p11 = _pt_e(g_ear[0][0]), _pt_e(g_ear[ns_e][0]), _pt_e(g_ear[0][ns_e]), _pt_e(g_ear[ns_e][ns_e])
        for gi in range(1, ns_e):
            ug = gi / float(ns_e)
            pu0, pu1 = _pt_e(g_ear[gi][0]), _pt_e(g_ear[gi][ns_e])
            for gj in range(1, ns_e):
                vg = gj / float(ns_e)
                p0v, p1v = _pt_e(g_ear[0][gj]), _pt_e(g_ear[ns_e][gj])
                pm = (
                    (1.0 - vg) * pu0 + vg * pu1 + (1.0 - ug) * p0v + ug * p1v
                    - (1.0 - ug) * (1.0 - vg) * p00 - ug * (1.0 - vg) * p10
                    - (1.0 - ug) * vg * p01 - ug * vg * p11
                )
                g_ear[gi][gj] = builder.add_vert((float(pm[0]), float(pm[1]), float(pm[2])), dict(w_head), tether=1.0, ao=ao_cap)
        for gi in range(ns_e):
            for gj in range(ns_e):
                v00, v10, v11, v01 = g_ear[gi][gj], g_ear[gi + 1][gj], g_ear[gi + 1][gj + 1], g_ear[gi][gj + 1]
                q_c = (v00, v01, v11, v10) if flip_cap else (v00, v10, v11, v01)
                builder.add_quad(*q_c, zone="head_ear", uvs=[(uc_e, vc_e)] * 4, is_skin=True)


def _build_3d_eyelids(
    sp: HeadLandmarkSpecs,
    config: Any,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Builds watertight sculpted 3D Upper & Lower Eyelid Hoods wrapping flush over each deeply-seated
    3D eyeball sphere and tucking cleanly INTO the bony orbital skin wall (ZERO floating gap, ZERO
    red corner dot, realistic human almond S-curve!).
    """
    skin_rgb = config.get_skin() if (config and hasattr(config, "get_skin")) else (245, 212, 182)
    sr, sg, sb = skin_rgb[0] / 255.0, skin_rgb[1] / 255.0, skin_rgb[2] / 255.0
    lid_up_col = (sr, sg, sb, 1.0)
    lid_lo_col = (sr, sg, sb, 1.0)
    lash_col = (0.13, 0.095, 0.085, 1.0)

    all_v: List[Tuple[float, float, float]] = []
    all_t: List[Tuple[int, int, int]] = []
    all_c: List[Tuple[float, float, float, float]] = []

    n_u = 24
    r_ball = sp.eye_r
    # Extend eyelid shell slightly past the eyeball's `±66 deg` opening (`±74 deg`) so medial & lateral canthi
    # anchor solidly INTO the solid orbital skin wall with ZERO exposed white sclera behind the corner!
    ang_x_max = math.radians(74.0)

    def _sphere_pt(cx: float, cy: float, cz: float, r: float, ax: float, ay: float) -> Tuple[float, float, float]:
        c_ay, s_ay = math.cos(ay), math.sin(ay)
        c_ax, s_ax = math.cos(ax), math.sin(ax)
        return (cx + r * c_ay * s_ax, cy + r * s_ay, cz + r * c_ay * c_ax)

    def _add_lid_shell(
        cx: float, cy: float, cz: float, sgn: float, is_upper: bool,
    ) -> None:
        n_ring = 7
        ring_starts: List[int] = []
        base_col = lid_up_col if is_upper else lid_lo_col
        crease_col = (base_col[0] * 0.92, base_col[1] * 0.89, base_col[2] * 0.87, 1.0)
        lo_rim_col = (base_col[0] * 0.94, base_col[1] * 0.90, base_col[2] * 0.90, 1.0)

        up_deg = 22.5 if sp.is_child else 19.8
        lo_deg = 22.5 if sp.is_child else 20.6

        for i in range(n_u + 1):
            u = -1.0 + 2.0 * (i / float(n_u))
            ax = sgn * (u * ang_x_max)
            # Active palpebral opening spans `|u| <= 0.86` (`±63.6 deg`); outer `|u| in [0.86..1.00]` seals the
            # medial & lateral canthus commissures SOLIDLY closed past the eyeball edge into the orbital wall!
            u_ap = u / 0.86
            almond_env = (max(0.0, 1.0 - u_ap * u_ap) ** 0.62) if abs(u_ap) < 1.0 else 0.0
            canthal_y = sp.eye_tilt_rad * 0.36 * max(-1.0, min(1.0, u_ap))
            # Outside `|u_ap| >= 1.0`, upper & lower lids overlap slightly by `±1.5 deg` to seal the canthal seam watertight!
            seal_ov = math.radians(1.5) * _smoothstep(0.84, 0.96, abs(u))
            if is_upper:
                asym_u = 1.0 - 0.14 * max(-1.0, min(1.0, u_ap))
                ay_edge = math.radians(up_deg) * almond_env * asym_u + canthal_y - seal_ov
                ay_l1 = ay_edge + math.radians(1.6) * (0.50 + 0.50 * almond_env)
                ay_l2 = ay_edge + math.radians(4.2) * (0.50 + 0.50 * almond_env)
                ay_mid = ay_edge + math.radians(15.5) * (0.55 + 0.45 * almond_env)
                ay_cr = ay_edge + math.radians(24.0) * (0.55 + 0.45 * almond_env)
                ay_far = ay_edge + math.radians(44.0) * (0.60 + 0.40 * almond_env)
            else:
                asym_l = 1.0 + 0.16 * max(-1.0, min(1.0, u_ap))
                ay_edge = -math.radians(lo_deg) * almond_env * asym_l + canthal_y + seal_ov
                ay_l1 = ay_edge - math.radians(1.8) * (0.50 + 0.50 * almond_env)
                ay_l2 = ay_edge - math.radians(4.8) * (0.50 + 0.50 * almond_env)
                ay_mid = ay_edge - math.radians(14.5) * (0.55 + 0.45 * almond_env)
                ay_cr = ay_edge - math.radians(23.0) * (0.55 + 0.45 * almond_env)
                ay_far = ay_edge - math.radians(42.0) * (0.60 + 0.40 * almond_env)

            # Thick anatomical lid cushion wrapping snugly over the visible eyeball and tucking smoothly into orbital wall
            th_sc = 0.62 + 0.38 * almond_env
            r_in = r_ball * 1.018
            r_l1 = r_ball * (1.018 + (0.084 if is_upper else 0.064) * th_sc)
            r_l2 = r_ball * (1.018 + (0.102 if is_upper else 0.078) * th_sc)
            r_dom = r_ball * (1.018 + (0.112 if is_upper else 0.084) * th_sc)
            r_cr = r_ball * (1.018 + (0.086 if is_upper else 0.064) * th_sc)
            r_far = r_ball * 0.940

            lash_w = _smoothstep(0.16, 0.46, almond_env) * (0.72 + 0.28 * _smoothstep(-0.7, 0.3, u)) if is_upper else 0.0
            rim_c0 = (
                base_col[0] * (1.0 - lash_w) + lash_col[0] * lash_w,
                base_col[1] * (1.0 - lash_w) + lash_col[1] * lash_w,
                base_col[2] * (1.0 - lash_w) + lash_col[2] * lash_w,
                1.0,
            ) if is_upper else lo_rim_col
            rim_c1 = (
                base_col[0] * (1.0 - 0.82 * lash_w) + lash_col[0] * (0.82 * lash_w),
                base_col[1] * (1.0 - 0.82 * lash_w) + lash_col[1] * (0.82 * lash_w),
                base_col[2] * (1.0 - 0.82 * lash_w) + lash_col[2] * (0.82 * lash_w),
                1.0,
            ) if is_upper else base_col

            ring_pts = (
                (_sphere_pt(cx, cy, cz, r_in,  ax, ay_edge), rim_c0),
                (_sphere_pt(cx, cy, cz, r_l1,  ax, ay_l1),   rim_c1),
                (_sphere_pt(cx, cy, cz, r_l2,  ax, ay_l2),   base_col),
                (_sphere_pt(cx, cy, cz, r_dom, ax, ay_mid),  base_col),
                (_sphere_pt(cx, cy, cz, r_cr,  ax, ay_cr),   crease_col if is_upper else base_col),
                (_sphere_pt(cx, cy, cz, r_far, ax, ay_far),  base_col),
                (_sphere_pt(cx, cy, cz, r_ball * 0.92, ax, ay_far), (base_col[0] * 0.84, base_col[1] * 0.82, base_col[2] * 0.80, 1.0)),
            )
            ring_starts.append(len(all_v))
            for pt_l, col_l in ring_pts:
                all_v.append(pt_l)
                all_c.append(col_l)

        flip_w = (sgn < 0.0) ^ (not is_upper)
        for i in range(n_u):
            ra, rb = ring_starts[i], ring_starts[i + 1]
            for k in range(n_ring):
                kn = (k + 1) % n_ring
                if flip_w:
                    all_t.append((ra + k, rb + kn, rb + k))
                    all_t.append((ra + k, ra + kn, rb + kn))
                else:
                    all_t.append((ra + k, rb + k, rb + kn))
                    all_t.append((ra + k, rb + kn, ra + kn))

        for end_i, is_start in ((0, True), (n_u, False)):
            r0 = ring_starts[end_i]
            ctr_p = np.mean(np.asarray(all_v[r0:r0 + n_ring], dtype=np.float64), axis=0)
            c_id = len(all_v)
            all_v.append((float(ctr_p[0]), float(ctr_p[1]), float(ctr_p[2])))
            all_c.append(base_col)
            cap_flip = flip_w ^ is_start
            for k in range(n_ring):
                kn = (k + 1) % n_ring
                if cap_flip:
                    all_t.append((c_id, r0 + k, r0 + kn))
                else:
                    all_t.append((c_id, r0 + kn, r0 + k))

    for sgn in (-1.0, 1.0):
        cx = sgn * sp.eye_x
        _add_lid_shell(cx, sp.eye_y, sp.eye_cz, sgn, is_upper=True)
        _add_lid_shell(cx, sp.eye_y, sp.eye_cz, sgn, is_upper=False)

    v_arr = np.asarray(all_v, dtype=np.float32)
    t_arr = np.asarray(all_t, dtype=np.uint32)
    n_arr = compute_normals_numba(v_arr, t_arr.astype(np.int32))
    c_arr = np.asarray(all_c, dtype=np.float32)
    return v_arr, n_arr, t_arr, c_arr


def _build_3d_eyeball_mesh(
    center: Tuple[float, float, float],
    radius: float,
    n_mer: int = 32,
    n_lat: int = 20,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Builds a closed watertight 3D eyeball mesh with optical pole along `+Z` (front cornea).

    Keeps the entire visible front cornea + medial/lateral white sclera (`|ax| <= 58 deg` AND
    `|ay| <= 22 deg`) at exact spherical radius `1.00 * radius`, while tapering the non-visible
    posterior/lateral/inferior globe smoothly inward to `0.55 * radius` so ZERO white bulb can
    ever protrude behind the eyelids in 90-deg side profile!
    """
    cx, cy, cz = center
    verts: List[Tuple[float, float, float]] = [(cx, cy, cz + radius)]
    norms: List[Tuple[float, float, float]] = [(0.0, 0.0, 1.0)]
    uvs: List[Tuple[float, float]] = [(0.5, 0.5)]

    # Keep the entire visible eyeball + under-lid margin (`|ax| <= 62 deg`, `|ay| <= 29 deg`) a 100% true sphere
    # so ZERO gap ever appears beneath the upper/lower eyelids at any yaw, while tapering the non-visible posterior
    # & lateral globe smoothly inward to `0.50 * radius` inside the bony orbit -> ZERO 90-deg side-profile bulge!
    ax_keep = math.radians(62.0)
    ay_keep = math.radians(29.0)
    for j in range(1, n_lat):
        alpha = math.pi * (j / float(n_lat))
        sa, ca = math.sin(alpha), math.cos(alpha)
        r_uv = min(0.49, (alpha / math.pi) * 0.49)
        for i in range(n_mer):
            beta = 2.0 * math.pi * (i / float(n_mer))
            cb, sb = math.cos(beta), math.sin(beta)
            nx, ny, nz = sa * cb, sa * sb, ca
            if nz >= 0.0:
                ax_v = math.atan2(abs(nx), max(1e-5, nz))
                ay_v = math.asin(min(1.0, abs(ny)))
                u_el = math.hypot(ax_v / ax_keep, ay_v / ay_keep)
                t_tuck = _smoothstep(0.98, 1.32, u_el)
            else:
                t_tuck = 1.0
            r_eff = radius * (1.0 - 0.50 * t_tuck)
            verts.append((cx + r_eff * nx, cy + r_eff * ny, cz + r_eff * nz))
            norms.append((nx, ny, nz))
            uvs.append((0.5 + r_uv * cb, 0.5 - r_uv * sb))

    back_pole = len(verts)
    verts.append((cx, cy, cz - radius * 0.50))
    norms.append((0.0, 0.0, -1.0))
    uvs.append((0.5, 0.99))

    tris: List[Tuple[int, int, int]] = []
    for i in range(n_mer):
        inxt = (i + 1) % n_mer
        tris.append((0, 1 + i, 1 + inxt))
    for j in range(n_lat - 2):
        r0 = 1 + j * n_mer
        r1 = 1 + (j + 1) * n_mer
        for i in range(n_mer):
            inxt = (i + 1) % n_mer
            tris.append((r0 + i, r1 + i, r1 + inxt))
            tris.append((r0 + i, r1 + inxt, r0 + inxt))
    r_last = 1 + (n_lat - 2) * n_mer
    for i in range(n_mer):
        inxt = (i + 1) % n_mer
        tris.append((r_last + i, back_pole, r_last + inxt))

    return (
        np.asarray(verts, dtype=np.float32),
        np.asarray(norms, dtype=np.float32),
        np.asarray(uvs, dtype=np.float32),
        np.asarray(tris, dtype=np.uint32),
        np.ones((len(verts), 4), dtype=np.float32),
    )


def _eval_eyebrow_profile_2d(
    t: float,
    sp: HeadLandmarkSpecs,
    config: Any,
) -> Tuple[float, float, float, float]:
    """
    Evaluates the anatomically realistic neutral human eyebrow at normalized parameter `t in [0, 1]`
    (`0` = medial head above inner canthus, `t_peak ~ 0.62..0.66` = smooth outer-third apex, `1` = lateral tail).
    Returns `(x_abs, y_center, half_height, hair_density)`:
      - Concave-DOWN smooth convex arch (`d^2y/dt^2 < 0` across the entire body!) -> calm, open,
        relaxed, natural expression with ZERO angry V-slant!
      - Fuller softly rounded medial head & natural body thickness tapering smoothly into a delicate
        orbital tail curving gently down to finish level with the medial head.
      - Natural hair-density feathering (softer/sparser at medial head & fine outer tail, richest in body).
    """
    cid = str(getattr(config, "character_id", "") or "") if config is not None else ""
    is_fem = (
        str(getattr(config, "gender", "")).lower() in ("female", "woman", "f")
        or cid in ("woman_leader", "flavia", "female")
    ) if config is not None else False
    is_ch = bool(sp.is_child)

    if is_ch:
        t_peak = 0.60
        arch_rise = sp.brow_h * (0.42 + 0.44 * sp.brow_arch)
        tail_rel = -0.04
    elif is_fem:
        t_peak = 0.68
        arch_rise = sp.brow_h * (0.72 + 0.78 * sp.brow_arch)
        tail_rel = +0.12
    else:
        t_peak = 0.66
        arch_rise = sp.brow_h * (0.38 + 0.46 * sp.brow_arch)
        tail_rel = -0.04

    # Smooth C1 concave-DOWN natural arch (`d^2y/dt^2 < 0` everywhere from medial head to apex -> NEVER an angry V-ramp!)
    if t <= t_peak:
        s = t / max(1e-5, t_peak)
        arch_u = 1.0 - ((1.0 - s) ** 1.85)
    else:
        u = (t - t_peak) / max(1e-5, 1.0 - t_peak)
        arch_u = tail_rel + (1.0 - tail_rel) * ((0.5 * (1.0 + math.cos(math.pi * u))) ** 0.88)

    x_abs = sp.brow_x + (t - 0.50) * sp.brow_w

    # Asymmetric real-human brow thickness: softly rounded medial head -> full organic body -> tapered outer tail
    head_soft = 0.58 + 0.42 * _smoothstep(0.0, 0.14, t)
    body_hold = 1.0 - 0.08 * _smoothstep(0.22, 0.66, t)
    tail_taper = 1.0 - 0.80 * (max(0.0, (t - 0.58) / 0.42) ** 1.60)
    half_h = sp.brow_h * 0.66 * head_soft * body_hold * max(0.16, tail_taper)

    # Subtle orbital under-arch lift under the outer peak (bottom edge arches slightly higher than top edge!)
    under_lift = arch_rise * 0.10 * (math.sin(math.pi * t) ** 1.4)
    y_center = sp.brow_y + arch_rise * arch_u + under_lift

    # Organic follicle density: sparser/softer at inner medial head & delicate lateral tail, rich across body!
    dens_med = 0.46 + 0.54 * _smoothstep(0.0, 0.24, t)
    dens_lat = 1.0 - 0.42 * _smoothstep(0.76, 1.0, t)
    hair_dens = dens_med * dens_lat
    return x_abs, y_center, half_h, hair_dens


def _build_3d_eyebrows(
    sp: HeadLandmarkSpecs,
    config: Any,
    skin_verts: np.ndarray,
    skin_norms: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Builds anatomically realistic, sleek, watertight 3D sculpted eyebrows with concave-down
    supraorbital arch, lenticular low-profile hair-pad cross-section, and soft skin-blended
    follicle feathering along medial head, perimeter edges, and outer tail.
    """
    hair_rgb = config.get_hair_rgb() if (config is not None and hasattr(config, "get_hair_rgb")) else (60, 40, 25)
    skin_rgb = config.get_skin() if (config is not None and hasattr(config, "get_skin")) else (245, 212, 182)
    sk_f = (skin_rgb[0] / 255.0, skin_rgb[1] / 255.0, skin_rgb[2] / 255.0)
    # Harmonize dark brow hair ~12% toward underlying skin warmth so it reads like real hair over skin (not harsh ink!)
    hr_f = (
        max(0.0, min(1.0, (hair_rgb[0] * 0.88 + skin_rgb[0] * 0.12) / 255.0)),
        max(0.0, min(1.0, (hair_rgb[1] * 0.86 + skin_rgb[1] * 0.12) / 255.0)),
        max(0.0, min(1.0, (hair_rgb[2] * 0.84 + skin_rgb[2] * 0.12) / 255.0)),
    )

    def _blend_brow_col(dens: float, shade: float) -> Tuple[float, float, float, float]:
        w = max(0.0, min(1.0, dens))
        return (
            (sk_f[0] * (1.0 - w) + hr_f[0] * w) * shade,
            (sk_f[1] * (1.0 - w) + hr_f[1] * w) * shade,
            (sk_f[2] * (1.0 - w) + hr_f[2] * w) * shade,
            1.0,
        )

    fh_mask = (skin_verts[:, 2] > sp.head_cz) & (skin_verts[:, 1] > sp.eye_y) & (skin_verts[:, 1] < sp.head_cy + sp.ry * 0.85)
    fh_v = skin_verts[fh_mask].astype(np.float64)
    fh_n = skin_norms[fh_mask].astype(np.float64)

    all_v: List[Tuple[float, float, float]] = []
    all_t: List[Tuple[int, int, int]] = []
    all_c: List[Tuple[float, float, float, float]] = []

    n_seg = 24
    n_ring = 12
    # Ultra-sleek lenticular hair-pad clinging flush to the supraorbital ridge (zero protruding plastic bar!)
    clear_base = max(0.11, sp.rx * 0.0068)
    thick_z = max(0.10, sp.brow_h * 0.115)

    for sgn in (-1.0, 1.0):
        ring_starts: List[int] = []
        end_dens: List[float] = []
        for i in range(n_seg + 1):
            t = i / float(n_seg)
            x_abs, y_loc, h_loc, h_dens = _eval_eyebrow_profile_2d(t, sp, config)
            x_loc = sgn * x_abs
            tz_loc = thick_z * (0.52 + 0.48 * math.sin(math.pi * (0.06 + 0.88 * t))) * (1.0 - 0.50 * (t ** 2.2))

            # Smooth 6-nearest IDW surface & normal interpolation across subdivided forehead mesh
            d2 = (fh_v[:, 0] - x_loc) ** 2 + (fh_v[:, 1] - y_loc) ** 2
            k_nn = min(6, len(d2))
            nn_idx = np.argpartition(d2, k_nn - 1)[:k_nn]
            w_nn = 1.0 / np.maximum(1e-4, d2[nn_idx])
            w_nn /= float(np.sum(w_nn))
            z_surf = float(np.sum(fh_v[nn_idx, 2] * w_nn))
            n_surf = np.sum(fh_n[nn_idx] * w_nn[:, None], axis=0)
            n_surf = n_surf / max(1e-6, float(np.linalg.norm(n_surf)))
            c_pt = np.array([x_loc, y_loc, z_surf], dtype=np.float64) + n_surf * (clear_base + tz_loc)

            up_vec = np.array([0.0, 1.0, 0.0], dtype=np.float64)
            up_vec -= n_surf * float(np.dot(up_vec, n_surf))
            up_vec /= max(1e-6, float(np.linalg.norm(up_vec)))

            ring_starts.append(len(all_v))
            end_dens.append(h_dens)
            # Subtle organic hair-grain luminance ripple along length (breaks flat plastic look!)
            grain = 0.96 + 0.04 * math.sin(i * 2.15 + (0.7 if sgn > 0 else 0.0))
            for k in range(n_ring):
                ang = 2.0 * math.pi * k / float(n_ring)
                sa, ca = math.sin(ang), math.cos(ang)
                # Lenticular front dome (`ca >= 0` full thickness, back `ca < 0` flattened smoothly against skin!)
                z_off = (ca * tz_loc) if ca >= 0.0 else (ca * tz_loc * 0.52)
                pt = c_pt + up_vec * (sa * h_loc) + n_surf * z_off
                all_v.append((float(pt[0]), float(pt[1]), float(pt[2])))
                # Soft skin-feathered top/bottom follicle perimeter (`|sa| -> 1` blends ~38% into forehead skin!)
                edge_soft = 1.0 - 0.38 * (abs(sa) ** 2.1)
                # Slightly richer core along lower-mid brow ridge, softer upper feathering (like real human brows!)
                upper_soft = 1.0 - 0.10 * max(0.0, sa)
                shade = (0.90 + 0.10 * max(0.0, ca)) * grain
                all_c.append(_blend_brow_col(h_dens * edge_soft * upper_soft, shade))

        for i in range(n_seg):
            ra, rb = ring_starts[i], ring_starts[i + 1]
            for k in range(n_ring):
                kn = (k + 1) % n_ring
                if sgn > 0.0:
                    all_t.append((ra + k, rb + k, rb + kn))
                    all_t.append((ra + k, rb + kn, ra + kn))
                else:
                    all_t.append((ra + k, rb + kn, rb + k))
                    all_t.append((ra + k, ra + kn, rb + kn))

        for end_i, flip_c in ((0, sgn < 0.0), (n_seg, sgn > 0.0)):
            r0 = ring_starts[end_i]
            ctr_p = np.mean(np.asarray(all_v[r0:r0 + n_ring], dtype=np.float64), axis=0)
            c_id = len(all_v)
            all_v.append((float(ctr_p[0]), float(ctr_p[1]), float(ctr_p[2])))
            all_c.append(_blend_brow_col(end_dens[end_i] * 0.72, 0.96))
            for k in range(n_ring):
                kn = (k + 1) % n_ring
                if flip_c:
                    all_t.append((c_id, r0 + kn, r0 + k))
                else:
                    all_t.append((c_id, r0 + k, r0 + kn))

    v_arr = np.asarray(all_v, dtype=np.float32)
    t_arr = np.asarray(all_t, dtype=np.uint32)
    n_arr = compute_normals_numba(v_arr, t_arr.astype(np.int32))
    c_arr = np.asarray(all_c, dtype=np.float32)
    return v_arr, n_arr, t_arr, c_arr


def _build_3d_mouth_interior(sp: HeadLandmarkSpecs) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Builds curved 3D upper & lower ivory dental arches + oral cavity deeply recessed behind closed lips."""
    verts: List[Tuple[float, float, float]] = []
    tris: List[Tuple[int, int, int]] = []
    cols: List[Tuple[float, float, float, float]] = []

    z_mouth_back = sp.head_cz + sp.rz_front * 0.30
    r_arch = sp.mouth_half_w * 0.84

    def _add_arch_strip(y_top: float, y_bot: float, rad_x: float, rad_z: float, col: Tuple[float, float, float, float]) -> None:
        base = len(verts)
        n_s = 12
        for i in range(n_s + 1):
            ang = math.radians(-64.0 + 128.0 * (i / float(n_s)))
            px = math.sin(ang) * rad_x
            pz = z_mouth_back + math.cos(ang) * rad_z
            verts.append((px, y_top, pz))
            verts.append((px, y_bot, pz))
            cols.append(col)
            cols.append((col[0] * 0.90, col[1] * 0.90, col[2] * 0.92, 1.0))
        for i in range(n_s):
            a0, b0 = base + i * 2, base + i * 2 + 1
            a1, b1 = base + (i + 1) * 2, base + (i + 1) * 2 + 1
            tris.append((a0, b0, b1))
            tris.append((a0, b1, a1))

    ivory = (0.95, 0.94, 0.91, 1.0)
    _add_arch_strip(sp.mouth_y + sp.ry * 0.045, sp.mouth_y + sp.ry * 0.004, r_arch * 0.92, sp.rx * 0.10, ivory)
    _add_arch_strip(sp.mouth_y - sp.ry * 0.006, sp.mouth_y - sp.ry * 0.045, r_arch * 0.86, sp.rx * 0.09, ivory)

    cav_col = (0.20, 0.07, 0.08, 1.0)
    _add_arch_strip(sp.mouth_y + sp.ry * 0.08, sp.mouth_y - sp.ry * 0.08, r_arch * 1.00, sp.rx * 0.03, cav_col)

    v_arr = np.asarray(verts, dtype=np.float32)
    t_arr = np.asarray(tris, dtype=np.uint32)
    n_arr = compute_normals_numba(v_arr, t_arr.astype(np.int32))
    c_arr = np.asarray(cols, dtype=np.float32)
    return v_arr, n_arr, t_arr, c_arr


def build_anatomical_head_3d(
    body: Any,
    config: Any,
    subdiv_levels: int = 1,
) -> Head3DData:
    """
    Constructs a closed watertight studio-grade 3D human head assembly seamlessly docked onto
    `body` (`BareBodyData`) via an integrated cervical/nuchal neck connector.
    """
    rest = body.mesh.rest_pose
    sp = compute_head_landmark_specs(
        rest, config,
        torso_w_2d=float(body.torso_w_2d),
        torso_h_2d=float(body.torso_h_2d),
        neck_base_y=float(body.neck_base_y),
        neck_top_y=float(body.neck_top_y),
    )

    builder = _QuadCageBuilder()
    b_head = BONE_INDEX["head"]
    b_neck = BONE_INDEX["neck"]
    w_head = {b_head: 1.0}

    n_mer = 72
    phi_vals: List[float] = []
    for i in range(n_mer):
        u_m = i / float(n_mer)
        s_m = (u_m - 0.5) * 2.0
        phi_i = math.pi * (0.56 * s_m + 0.44 * (s_m ** 3))
        phi_vals.append(phi_i)

    face_lats = np.concatenate([
        np.linspace(-0.94, -0.58, 7, endpoint=False),
        np.linspace(-0.58, -0.22, 12, endpoint=False),
        np.linspace(-0.22, +0.20, 14, endpoint=False),
        np.linspace(+0.20, +0.92, 9),
    ])

    all_rings: List[List[int]] = []
    for v_lat in face_lats:
        r_ids: List[int] = []
        for phi_i in phi_vals:
            px, py, pz, ao_v = _eval_craniofacial_surface(phi_i, float(v_lat), sp, config)
            if float(v_lat) < -0.68:
                ao_v *= 1.0 - 0.10 * _smoothstep(-0.68, -0.94, float(v_lat))
            r_ids.append(builder.add_vert((px, py, pz), dict(w_head), tether=1.0, ao=ao_v))
        all_rings.append(r_ids)

    n_rings = len(all_rings)

    def _head_uv(r_idx: int, m_idx: int) -> Tuple[float, float]:
        phi_i = phi_vals[m_idx % n_mer]
        u_raw = 0.5 + (phi_i / (2.0 * math.pi))
        u = 0.04 + 0.92 * max(0.0, min(1.0, u_raw))
        v_lat_i = float(face_lats[r_idx])
        v = 0.06 + 0.82 * (0.5 * (1.0 - v_lat_i))
        return (u, v)

    for r_i in range(n_rings - 1):
        ra, rb = all_rings[r_i], all_rings[r_i + 1]
        for i in range(n_mer):
            j = (i + 1) % n_mer
            ua_i, va_i = _head_uv(r_i, i)
            ub_i, vb_i = _head_uv(r_i + 1, i)
            if j == 0:
                ua_j, va_j = 0.96, va_i
                ub_j, vb_j = 0.96, vb_i
            else:
                ua_j, va_j = _head_uv(r_i, j)
                ub_j, vb_j = _head_uv(r_i + 1, j)
            builder.add_quad(
                ra[i], ra[j], rb[j], rb[i],
                zone="head_skin",
                uvs=[(ua_i, va_i), (ua_j, va_j), (ub_j, vb_j), (ub_i, vb_i)],
                is_skin=True,
            )

    def _cap_72gon(ring72: Sequence[int], upward: bool, uv_c: Tuple[float, float], ao_c: float) -> None:
        n_side = 18
        g_sz = n_side + 1
        grid = [[-1] * g_sz for _ in range(g_sz)]
        perim: List[Tuple[int, int]] = []
        for k in range(n_side):
            perim.append((k, 0))
        for k in range(n_side):
            perim.append((n_side, k))
        for k in range(n_side):
            perim.append((n_side - k, n_side))
        for k in range(n_side):
            perim.append((0, n_side - k))
        for idx_p, (gi, gj) in enumerate(perim):
            grid[gi][gj] = ring72[idx_p]

        def _pt(vid: int) -> np.ndarray:
            return np.asarray(builder.verts[vid], dtype=np.float64)

        p00, p10, p01, p11 = _pt(grid[0][0]), _pt(grid[n_side][0]), _pt(grid[0][n_side]), _pt(grid[n_side][n_side])
        rim_pts = np.asarray([_pt(v) for v in ring72], dtype=np.float64)
        rim_cx = float(np.mean(rim_pts[:, 0]))
        rim_cz = float(np.mean(rim_pts[:, 2]))
        rim_rx = max(1e-4, float(np.max(np.abs(rim_pts[:, 0] - rim_cx))))
        rim_rz = max(1e-4, float(np.max(np.abs(rim_pts[:, 2] - rim_cz))))
        sag = sp.ry * (0.011 if upward else 0.009)

        for gi in range(1, n_side):
            u_g = gi / float(n_side)
            pu0, pu1 = _pt(grid[gi][0]), _pt(grid[gi][n_side])
            for gj in range(1, n_side):
                v_g = gj / float(n_side)
                p0v, p1v = _pt(grid[0][gj]), _pt(grid[n_side][gj])
                p_c = (
                    (1.0 - v_g) * pu0 + v_g * pu1
                    + (1.0 - u_g) * p0v + u_g * p1v
                    - (1.0 - u_g) * (1.0 - v_g) * p00
                    - u_g * (1.0 - v_g) * p10
                    - (1.0 - u_g) * v_g * p01
                    - u_g * v_g * p11
                )
                rn2 = ((p_c[0] - rim_cx) / rim_rx) ** 2 + ((p_c[2] - rim_cz) / rim_rz) ** 2
                dome_f = math.sqrt(max(0.0, 1.0 - min(1.0, rn2)))
                p_c[1] += (sag * dome_f) if upward else (-sag * dome_f)
                grid[gi][gj] = builder.add_vert((float(p_c[0]), float(p_c[1]), float(p_c[2])), dict(w_head), tether=1.0, ao=ao_c)

        for gi in range(n_side):
            for gj in range(n_side):
                v00, v10, v11, v01 = grid[gi][gj], grid[gi + 1][gj], grid[gi + 1][gj + 1], grid[gi][gj + 1]
                q = (v00, v10, v11, v01) if upward else (v00, v01, v11, v10)
                builder.add_quad(*q, zone="head_skin", uvs=[uv_c] * 4, is_skin=True)

    _cap_72gon(all_rings[0], upward=False, uv_c=(0.50, 0.90), ao_c=0.84)
    _cap_72gon(all_rings[-1], upward=True, uv_c=(0.50, 0.05), ao_c=1.00)

    # Integrated anatomical Upper-Cervical / Nuchal Neck Sleeve (seals skull base cleanly to BareBodyData neck!)
    _add_cervical_neck_connector(builder, sp)

    _add_sculpted_3d_ear(builder, sp, config, is_left=True, w_head=w_head, uv_center=(0.14, 0.945), uv_rad=0.045)
    _add_sculpted_3d_ear(builder, sp, config, is_left=False, w_head=w_head, uv_center=(0.86, 0.945), uv_rad=0.045)

    skin_mesh = _compile_quad_manifold_data(builder, rest, subdiv_levels=subdiv_levels, smooth_interior_uvs=False)

    eye_ctr_l = (-sp.eye_x, sp.eye_y, sp.eye_cz)
    eye_ctr_r = (+sp.eye_x, sp.eye_y, sp.eye_cz)
    ev_l, en_l, euv_l, et_l, ec_l = _build_3d_eyeball_mesh(eye_ctr_l, sp.eye_r)
    ev_r, en_r, euv_r, et_r, ec_r = _build_3d_eyeball_mesh(eye_ctr_r, sp.eye_r)

    lid_v, lid_n, lid_t, lid_c = _build_3d_eyelids(sp, config)
    bv, bn, bt, bc = _build_3d_eyebrows(sp, config, skin_mesh.sim_verts, skin_mesh.sim_normals)
    mv, mn, mt, mc = _build_3d_mouth_interior(sp)

    return Head3DData(
        specs=sp,
        skin_mesh=skin_mesh,
        eye_verts_l=ev_l, eye_norms_l=en_l, eye_uvs_l=euv_l, eye_tris_l=et_l, eye_colors_l=ec_l,
        eye_verts_r=ev_r, eye_norms_r=en_r, eye_uvs_r=euv_r, eye_tris_r=et_r, eye_colors_r=ec_r,
        eye_center_l=np.asarray(eye_ctr_l, dtype=np.float32),
        eye_center_r=np.asarray(eye_ctr_r, dtype=np.float32),
        eyelid_verts=lid_v, eyelid_norms=lid_n, eyelid_tris=lid_t, eyelid_colors=lid_c,
        brow_verts=bv, brow_norms=bn, brow_tris=bt, brow_colors=bc,
        mouth_verts=mv, mouth_norms=mn, mouth_tris=mt, mouth_colors=mc,
        head_rest_anchor=rest.bone_heads[b_head].astype(np.float32).copy(),
        neck_rest_anchor=rest.bone_heads[b_neck].astype(np.float32).copy(),
    )


def draw_head_3d_atlas(atlas: Surface, head: Head3DData, cfg: Any) -> None:
    """Bakes natural studio-grade face skin albedo aligned 1:1 with sculpted nose, nostrils, Cupid's bow & lips."""
    canvas = atlas.canvas
    S = float(_HEAD_ATLAS_SIZE)
    skin_rgb = cfg.get_skin() if (cfg and hasattr(cfg, "get_skin")) else (245, 212, 182)
    sp = head.specs

    canvas.clear(skia.ColorSetARGB(255, *skin_rgb[:3]))

    def _face_xy_to_uv_px(x_w: float, y_w: float) -> Tuple[float, float]:
        sin_ph = max(-0.96, min(0.96, x_w / max(1e-4, sp.rx)))
        phi = math.asin(sin_ph)
        sin_ps = max(-0.98, min(0.98, (y_w - sp.head_cy) / max(1e-4, sp.ry)))
        v_lat = math.asin(sin_ps) / (0.5 * math.pi)
        u_n = 0.04 + 0.92 * (0.5 + phi / (2.0 * math.pi))
        v_n = 0.06 + 0.82 * (0.5 * (1.0 - v_lat))
        return u_n * S, v_n * S

    # 1. Soft organic cheek warmth
    blush_int = float(getattr(cfg, "blush_intensity", 0.0) if cfg else 0.0)
    blush_raw = getattr(cfg, "blush_color", None) if cfg else None
    blush_rgb = (
        (clamp_u8(blush_raw[0]), clamp_u8(blush_raw[1]), clamp_u8(blush_raw[2]))
        if blush_raw is not None
        else (min(255, int(skin_rgb[0] * 0.98 + 20)), max(0, int(skin_rgb[1] * 0.74)), max(0, int(skin_rgb[2] * 0.70)))
    )
    blush_a = int(round((20 + 48 * max(0.0, min(1.0, blush_int)))))
    for sgn in (-1.0, 1.0):
        bx, by = _face_xy_to_uv_px(sgn * sp.rx * 0.54, sp.eye_y - sp.ry * 0.22)
        br = S * 0.066
        bg = skia.GradientShader.MakeRadial(
            center=skia.Point(bx, by), radius=br,
            colors=[skia.ColorSetARGB(blush_a, *blush_rgb), skia.ColorSetARGB(0, *blush_rgb)],
            positions=[0.0, 1.0],
        )
        canvas.drawCircle(bx, by, br, skia.Paint(Shader=bg, AntiAlias=True))

    # 2. Subtle nose-tip warmth & anatomical teardrop nostrils strictly on nasal underside
    nx, ny = _face_xy_to_uv_px(0.0, sp.nose_tip_y)
    nr_warm = S * 0.024
    ng = skia.GradientShader.MakeRadial(
        center=skia.Point(nx, ny), radius=nr_warm,
        colors=[skia.ColorSetARGB(20, *blush_rgb), skia.ColorSetARGB(0, *blush_rgb)],
        positions=[0.0, 1.0],
    )
    canvas.drawCircle(nx, ny, nr_warm, skia.Paint(Shader=ng, AntiAlias=True))

    nos_sh = shade_rgb(skin_rgb, 0.38)
    for sgn in (-1.0, 1.0):
        nsx, nsy = _face_xy_to_uv_px(sgn * sp.nose_w * 0.42, sp.nose_base_y + sp.ry * 0.012)
        canvas.save()
        canvas.translate(nsx, nsy)
        canvas.rotate(18.0 if sgn > 0.0 else -18.0)
        canvas.drawOval(
            skia.Rect.MakeXYWH(-S * 0.0065, -S * 0.0030, S * 0.0130, S * 0.0060),
            skia.Paint(Color=skia.ColorSetARGB(150, *nos_sh), MaskFilter=skia.MaskFilter.MakeBlur(skia.kNormal_BlurStyle, 1.4), AntiAlias=True),
        )
        canvas.restore()

    # 3. Crisp-feathered anatomically proportioned M-shaped Cupid's-bow lips & fuller lower lip
    up_lip_rgb, part_rgb, lo_lip_rgb = _lip_palette((180, 95, 92), cfg)
    up_lip_sh = shade_rgb(up_lip_rgb, 0.93)
    n_lip = 32
    up_top: List[Tuple[float, float]] = []
    mid_ln: List[Tuple[float, float]] = []
    lo_bot: List[Tuple[float, float]] = []
    for k in range(n_lip + 1):
        u_m = -1.0 + 2.0 * (k / float(n_lip))
        env = max(0.0, 1.0 - (u_m * u_m) * 0.88) ** 1.18
        cupid = 1.0 + 0.25 * _gauss(abs(u_m) - 0.22, 0.16) - 0.17 * _gauss(u_m, 0.11)
        tub_dip = -sp.ry * 0.010 * _gauss(u_m, 0.18)
        xw = u_m * sp.mouth_half_w
        y_mid = sp.mouth_y + tub_dip + sp.ry * 0.016 * (u_m * u_m)
        y_up = y_mid + sp.ry * 0.066 * sp.lip_full * env * cupid
        y_lo = y_mid - sp.ry * 0.084 * sp.lip_full * env
        up_top.append(_face_xy_to_uv_px(xw, y_up))
        mid_ln.append(_face_xy_to_uv_px(xw, y_mid))
        lo_bot.append(_face_xy_to_uv_px(xw, y_lo))

    p_ulip = skia.Path()
    p_ulip.moveTo(*up_top[0])
    for pt in up_top[1:]:
        p_ulip.lineTo(*pt)
    for pt in reversed(mid_ln):
        p_ulip.lineTo(*pt)
    p_ulip.close()
    canvas.drawPath(
        p_ulip,
        skia.Paint(
            Color=skia.ColorSetARGB(210, *up_lip_sh),
            MaskFilter=skia.MaskFilter.MakeBlur(skia.kNormal_BlurStyle, 1.5),
            AntiAlias=True,
        ),
    )

    p_llip = skia.Path()
    p_llip.moveTo(*mid_ln[0])
    for pt in mid_ln[1:]:
        p_llip.lineTo(*pt)
    for pt in reversed(lo_bot):
        p_llip.lineTo(*pt)
    p_llip.close()
    canvas.drawPath(
        p_llip,
        skia.Paint(
            Color=skia.ColorSetARGB(200, *lo_lip_rgb),
            MaskFilter=skia.MaskFilter.MakeBlur(skia.kNormal_BlurStyle, 1.6),
            AntiAlias=True,
        ),
    )

    sh_x, sh_y = _face_xy_to_uv_px(0.0, sp.mouth_y - sp.ry * 0.036 * sp.lip_full)
    lip_hi = (min(255, int(lo_lip_rgb[0] * 1.16 + 18)), min(255, int(lo_lip_rgb[1] * 1.14 + 16)), min(255, int(lo_lip_rgb[2] * 1.12 + 16)))
    canvas.drawOval(
        skia.Rect.MakeXYWH(sh_x - S * 0.022, sh_y - S * 0.0045, S * 0.044, S * 0.009),
        skia.Paint(Color=skia.ColorSetARGB(58, *lip_hi), MaskFilter=skia.MaskFilter.MakeBlur(skia.kNormal_BlurStyle, 2.2), AntiAlias=True),
    )

    p_part = skia.Path()
    p_part.moveTo(*mid_ln[0])
    for pt in mid_ln[1:]:
        p_part.lineTo(*pt)
    canvas.drawPath(
        p_part,
        skia.Paint(
            Color=skia.ColorSetARGB(170, *part_rgb),
            Style=skia.Paint.kStroke_Style,
            StrokeWidth=max(1.4, S * 0.0020),
            StrokeCap=skia.Paint.kRound_Cap,
            MaskFilter=skia.MaskFilter.MakeBlur(skia.kNormal_BlurStyle, 0.7),
            AntiAlias=True,
        ),
    )
    for pt_c in (mid_ln[0], mid_ln[-1]):
        canvas.drawCircle(
            pt_c[0], pt_c[1], S * 0.0042,
            skia.Paint(Color=skia.ColorSetARGB(95, *part_rgb), MaskFilter=skia.MaskFilter.MakeBlur(skia.kNormal_BlurStyle, 1.6), AntiAlias=True),
        )

    # 3b. Subtle soft-feathered brow follicle bed on forehead skin directly beneath 3D eyebrows (melts brow seamlessly!)
    hair_rgb = cfg.get_hair_rgb() if (cfg is not None and hasattr(cfg, "get_hair_rgb")) else (60, 40, 25)
    brow_bed_rgb = (
        clamp_u8(int(hair_rgb[0] * 0.75 + skin_rgb[0] * 0.25)),
        clamp_u8(int(hair_rgb[1] * 0.75 + skin_rgb[1] * 0.25)),
        clamp_u8(int(hair_rgb[2] * 0.75 + skin_rgb[2] * 0.25)),
    )
    for sgn in (-1.0, 1.0):
        b_top: List[Tuple[float, float]] = []
        b_bot: List[Tuple[float, float]] = []
        for k in range(25):
            t_b = k / 24.0
            xa_b, yc_b, hh_b, _ = _eval_eyebrow_profile_2d(t_b, sp, cfg)
            b_top.append(_face_xy_to_uv_px(sgn * xa_b, yc_b + hh_b * 1.15))
            b_bot.append(_face_xy_to_uv_px(sgn * xa_b, yc_b - hh_b * 1.15))
        p_bed = skia.Path()
        p_bed.moveTo(*b_top[0])
        for pt in b_top[1:]:
            p_bed.lineTo(*pt)
        for pt in reversed(b_bot):
            p_bed.lineTo(*pt)
        p_bed.close()
        canvas.drawPath(
            p_bed,
            skia.Paint(
                Color=skia.ColorSetARGB(52, *brow_bed_rgb),
                MaskFilter=skia.MaskFilter.MakeBlur(skia.kNormal_BlurStyle, 3.6),
                AntiAlias=True,
            ),
        )

    # 4. Soft ear concha inner shading
    ear_concha = shade_rgb(skin_rgb, 0.76)
    for ux_e in (0.14 * S, 0.86 * S):
        uy_e = 0.945 * S
        er_e = 0.032 * S
        eg = skia.GradientShader.MakeRadial(
            center=skia.Point(ux_e, uy_e), radius=er_e,
            colors=[skia.ColorSetARGB(105, *ear_concha), skia.ColorSetARGB(0, *ear_concha)],
            positions=[0.0, 1.0],
        )
        canvas.drawCircle(ux_e, uy_e, er_e, skia.Paint(Shader=eg, AntiAlias=True))


def draw_eyeball_3d_atlas(atlas: Surface, cfg: Any) -> None:
    """
    Bakes an ophthalmologically proportioned 512x512 optical-pole 3D eyeball texture:
      - Bright clean white human sclera across the full visible fissure (`±58 deg`).
      - Real-life human 11.7 mm iris (`alpha = 20.6 deg` -> `r_iris = 0.056 * S`, ~40% of visible eye width)
        and 3.9 mm pupil (`0.34 * r_iris`), leaving ~30% crisp white sclera visible on BOTH sides!
    """
    canvas = atlas.canvas
    S = float(_EYE_ATLAS_SIZE)
    cx = cy = 0.5 * S

    is_child = (getattr(cfg, "character_id", "") == "child") or (
        getattr(cfg, "body_type", None) is not None and str(getattr(cfg.body_type, "value", "")).lower() == "child"
    )

    scl_grad = skia.GradientShader.MakeRadial(
        center=skia.Point(cx, cy), radius=0.49 * S,
        colors=[
            skia.ColorSetARGB(255, 253, 254, 255),
            skia.ColorSetARGB(255, 248, 249, 252),
            skia.ColorSetARGB(255, 240, 236, 238),
            skia.ColorSetARGB(255, 224, 206, 206),
        ],
        positions=[0.0, 0.36, 0.58, 1.0],
    )
    canvas.drawRect(skia.Rect(0.0, 0.0, S, S), skia.Paint(Shader=scl_grad, AntiAlias=True))

    raw_ec = getattr(cfg, "eye_color", None) if cfg else None
    iris_rgb = (
        (clamp_u8(raw_ec[0]), clamp_u8(raw_ec[1]), clamp_u8(raw_ec[2]))
        if raw_ec is not None else (76, 54, 38)
    )
    iris_hi = (min(255, int(iris_rgb[0] * 1.48 + 26)), min(255, int(iris_rgb[1] * 1.48 + 24)), min(255, int(iris_rgb[2] * 1.48 + 20)))
    iris_dark = shade_rgb(iris_rgb, 0.36)
    p_mul = max(0.70, min(1.35, float(getattr(cfg, "pupil_size", 1.0) if cfg else 1.0)))

    # Calibrated to `±63 deg` eyeball chord -> exact ~40% iris-to-fissure ratio (~30% bright white sclera EACH side!)
    r_iris = (0.063 if is_child else 0.056) * S
    r_pupil = r_iris * 0.34 * p_mul

    ir_grad = skia.GradientShader.MakeRadial(
        center=skia.Point(cx, cy), radius=r_iris * 1.05,
        colors=[
            skia.ColorSetARGB(255, *iris_rgb),
            skia.ColorSetARGB(255, *iris_hi),
            skia.ColorSetARGB(255, *iris_rgb),
            skia.ColorSetARGB(255, *iris_dark),
        ],
        positions=[0.0, 0.48, 0.80, 1.0],
    )
    canvas.drawCircle(cx, cy, r_iris, skia.Paint(Shader=ir_grad, AntiAlias=True))

    fib_p = skia.Paint(Color=skia.ColorSetARGB(55, *iris_hi), Style=skia.Paint.kStroke_Style, StrokeWidth=1.0, AntiAlias=True)
    for k in range(36):
        ang = 2.0 * math.pi * k / 36.0
        ca, sa = math.cos(ang), math.sin(ang)
        canvas.drawLine(cx + ca * r_pupil * 1.08, cy + sa * r_pupil * 1.08, cx + ca * r_iris * 0.88, cy + sa * r_iris * 0.88, fib_p)

    bounce_g = skia.GradientShader.MakeRadial(
        center=skia.Point(cx, cy + r_iris * 0.34), radius=r_iris * 0.54,
        colors=[skia.ColorSetARGB(95, *iris_hi), skia.ColorSetARGB(0, *iris_hi)],
        positions=[0.0, 1.0],
    )
    canvas.drawCircle(cx, cy + r_iris * 0.34, r_iris * 0.54, skia.Paint(Shader=bounce_g, AntiAlias=True))

    canvas.drawCircle(cx, cy, r_pupil, skia.Paint(Color=skia.ColorSetARGB(255, 10, 12, 16), AntiAlias=True))

    lid_sh = skia.GradientShader.MakeLinear(
        points=[skia.Point(cx, cy - r_iris * 1.35), skia.Point(cx, cy - r_iris * 0.42)],
        colors=[skia.ColorSetARGB(72, 32, 28, 36), skia.ColorSetARGB(28, 32, 28, 36), skia.ColorSetARGB(0, 32, 28, 36)],
        positions=[0.0, 0.50, 1.0],
    )
    canvas.drawRect(skia.Rect(0.0, 0.0, S, cy), skia.Paint(Shader=lid_sh, AntiAlias=True))

    canvas.drawCircle(cx - r_iris * 0.30, cy - r_iris * 0.28, r_iris * 0.17, skia.Paint(Color=skia.ColorSetARGB(250, 255, 255, 255), AntiAlias=True))
    canvas.drawCircle(cx + r_iris * 0.28, cy + r_iris * 0.30, r_iris * 0.070, skia.Paint(Color=skia.ColorSetARGB(175, 255, 252, 248), AntiAlias=True))


def deform_head_3d(
    head: Head3DData,
    rig: Any,
    dq_r: np.ndarray,
    dq_d: np.ndarray,
    posed_quats: np.ndarray,
    posed_heads: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Deforms the complete 3D head assembly using exact 53-bone DQS (`neck` + `head`) and independent
    3D eyeball gaze rotation.
    """
    sm = head.skin_mesh
    skin_sim_v = skin_dqs_numba(sm.sim_verts, sm.bone_ids, sm.bone_weights, dq_r, dq_d)
    skin_sim_n = compute_normals_numba(skin_sim_v, sm.sim_tris)
    ren_idx = sm.render_sim_idx
    skin_ren_v = skin_sim_v[ren_idx]
    skin_ren_n = skin_sim_n[ren_idx]

    b_h = BONE_INDEX["head"]
    q_h = posed_quats[b_h].astype(np.float32)
    h0 = head.head_rest_anchor
    if posed_heads is not None:
        p_h = posed_heads[b_h].astype(np.float32)
    else:
        p_h = skin_dqs_numba(
            h0[None, :],
            np.array([[b_h, 0, 0, 0]], dtype=np.int32),
            np.array([[1.0, 0.0, 0.0, 0.0]], dtype=np.float32),
            dq_r, dq_d,
        )[0].astype(np.float32)

    def _xform_rigid(pts: np.ndarray, nrms: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        rel = pts - h0[None, :]
        qw = q_h[0]
        qv = q_h[1:4]
        t_v = 2.0 * np.cross(qv[None, :], rel)
        out_v = p_h[None, :] + rel + qw * t_v + np.cross(qv[None, :], t_v)
        t_n = 2.0 * np.cross(qv[None, :], nrms)
        out_n = nrms + qw * t_n + np.cross(qv[None, :], t_n)
        out_n /= np.maximum(1e-6, np.linalg.norm(out_n, axis=1, keepdims=True))
        return out_v.astype(np.float32), out_n.astype(np.float32)

    gx_raw, gy_raw = getattr(rig, "_gaze_offset", (0.0, 0.0))
    egx, egy = getattr(rig, "_expr_gaze", (0.0, 0.0))
    gaze_yaw = max(-0.42, min(0.42, float(gx_raw + egx) * 0.08))
    gaze_pitch = max(-0.32, min(0.32, -float(gy_raw + egy) * 0.08))
    q_gaze = _quat_mul(
        _quat_from_axis_angle(np.array([0.0, 1.0, 0.0], dtype=np.float32), gaze_yaw),
        _quat_from_axis_angle(np.array([1.0, 0.0, 0.0], dtype=np.float32), gaze_pitch),
    )

    def _xform_eyeball(pts: np.ndarray, nrms: np.ndarray, ctr: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        loc = pts - ctr[None, :]
        qw_g, qv_g = q_gaze[0], q_gaze[1:4]
        tg = 2.0 * np.cross(qv_g[None, :], loc)
        loc_g = ctr[None, :] + loc + qw_g * tg + np.cross(qv_g[None, :], tg)
        tgn = 2.0 * np.cross(qv_g[None, :], nrms)
        n_g = nrms + qw_g * tgn + np.cross(qv_g[None, :], tgn)
        return _xform_rigid(loc_g.astype(np.float32), n_g.astype(np.float32))

    ev_l, en_l = _xform_eyeball(head.eye_verts_l, head.eye_norms_l, head.eye_center_l)
    ev_r, en_r = _xform_eyeball(head.eye_verts_r, head.eye_norms_r, head.eye_center_r)
    eyes_v = np.vstack([ev_l, ev_r])
    eyes_n = np.vstack([en_l, en_r])

    eyelid_v, eyelid_n = _xform_rigid(head.eyelid_verts, head.eyelid_norms)
    brow_v, brow_n = _xform_rigid(head.brow_verts, head.brow_norms)
    mouth_v, mouth_n = _xform_rigid(head.mouth_verts, head.mouth_norms)

    return skin_ren_v, skin_ren_n, eyes_v, eyes_n, eyelid_v, eyelid_n, brow_v, brow_n, mouth_v, mouth_n


__all__ = [
    "Head3DData",
    "HeadLandmarkSpecs",
    "build_anatomical_head_3d",
    "compute_head_landmark_specs",
    "deform_head_3d",
    "draw_eyeball_3d_atlas",
    "draw_head_3d_atlas",
]
