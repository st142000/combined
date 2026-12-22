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

    shape_name = (
        config.face_shape.value
        if (config is not None and hasattr(config.face_shape, "value"))
        else str(getattr(config, "face_shape", "oval") if config else "oval").lower()
    )

    # Real-life Farkas/Loomis studio cranial proportions:
    #   - Adult H/W ~= 1.36-1.40 (ROUND gently softer ~1.28; Child fuller pediatric ~1.23)
    #   - Cranial depth D/W ~= 1.26, D/H ~= 0.90 (never deeper than tall!)
    hw_base = 0.420 if is_child else (0.408 if "round" in shape_name else 0.396)
    hh_base = 0.514 if is_child else (0.520 if "round" in shape_name else 0.538)
    hw = hw_base * sf * h_sc * f_w
    hh = hh_base * sf * h_sc * f_h
    rx = hw * 0.50
    ry = hh * 0.50
    # True human skull depth: `rz_front + rz_back = 2.26 * rx = 1.13 * hw` (+ nose -> `D/H ~= 0.91`)
    rz_front = rx * 1.00
    rz_back = rx * 1.26

    w_nk_mid, _, _, _, vis_neck = get_neck_specs(sf, config)
    sh_x_hyb = abs(float(rest.bone_heads[BONE_INDEX["upper_arm_R"]][0]))
    td_base = max(min(torso_w_2d * 0.34, sh_x_hyb * 0.85, torso_h_2d * 0.365), torso_h_2d * 0.23)
    nk_r_x = min(sh_x_hyb * 0.46, max(torso_w_2d * 0.135, 0.50 * w_nk_mid * 1.02))
    nk_r_z = min(td_base * 0.32, nk_r_x * 0.88)
    nk_zc = torso_w_2d * 0.088

    chin_l_cfg = float(getattr(config, "chin_length", 1.0) if config else 1.0)
    chin_y_term = 1.00 + 0.025 * (chin_l_cfg - 1.0)
    neck_l_mul = max(0.75, min(1.35, float(getattr(config, "neck_length", 1.0) if config else 1.0)))
    vis_neck_3d = max(vis_neck * 1.9, (0.036 if is_child else 0.048) * sf * neck_l_mul)
    chin_y = float(torso_h_2d) * 0.50 + vis_neck_3d
    head_cy = chin_y + ry * max(0.95, chin_y_term)
    # Balance cranium cleanly over cervical C1 column
    head_cz = nk_zc + rx * 0.22

    # ── 1. OPHTHALMOLOGICALLY PROPORTIONED 3D EYES & RULE OF FIFTHS (EXACT LOOMIS MIDPOINT!) ──
    eye_sz = float(getattr(config, "eye_size", 0.86) if config else 0.86)
    eye_sp = float(getattr(config, "eye_spacing", 1.0) if config else 1.0)
    cid_e = str(getattr(config, "character_id", "") or "")
    is_fem_e = str(getattr(config, "gender", "")).lower() in ("female", "woman", "f") or (
        cid_e in ("woman_leader", "flavia", "female")
    )
    # True Rule of Fifths: IPD = `0.428 * hw` (`eye_x = 0.214 * hw`), palpebral fissure W = `~0.196 * hw`
    # -> Intercanthal / EyeW ~= 1.18, Alar / Intercanthal ~= 1.01, Lateral temple margin ~= 0.96 * EyeW!
    eye_x = 0.214 * hw * eye_sp
    # Exact Loomis midpoint: adult eyes sit right at `0.50 * hh` (`head_cy`); child eyes sit lower (`~0.46 * hh`)
    eye_y = head_cy - (0.044 if is_child else 0.004) * hh
    eye_sc_eff = 0.88 + 0.12 * eye_sz
    eye_open_rx = hw * (0.107 if is_child else 0.099) * eye_sc_eff
    # Exact relaxed human palpebral fissure aspect ratio `H/W ~= 0.345-0.360` adult (`0.405` child)
    eye_open_ry = eye_open_rx * (0.405 if is_child else (0.360 if is_fem_e else 0.348))
    # Real human eyeball radius (~12.4 mm), spanning `±64 deg` horizontally so medial/lateral sclera are crisp
    # while the entire posterior hemisphere & outer corner sit DEEPLY INSIDE the solid bony orbital rim!
    eye_r = eye_open_rx / math.sin(math.radians(66.0))
    eye_tilt = float(getattr(config, "eye_tilt", 0.0) if config else 0.0)
    eye_tilt_rad = math.radians(3.2 if is_fem_e else 2.2) + max(-0.35, min(0.35, eye_tilt)) * 0.38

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

    # ── 2. MATHEMATICALLY PROPORTIONED 3D HUMAN NOSE (Goode 0.55-0.60, Dorsum 30-35 deg, Nasolabial 95-106 deg!) ──
    nose_len = float(getattr(config, "nose_length", 1.0) if config else 1.0)
    nose_sc = float(getattr(config, "nose_scale", 1.0) if config else 1.0)
    nose_w_mul = float(getattr(config, "nose_width", 1.0) if config else 1.0)
    nose_style = str(getattr(config, "nose_style", "sculpted") if config else "sculpted").lower()
    cid_n = str(getattr(config, "character_id", "") or "")
    is_fem_n = str(getattr(config, "gender", "")).lower() in ("female", "woman", "f") or (
        cid_n in ("woman_leader", "flavia", "female")
    )
    # Exact Loomis vertical thirds: eye-line (0.50) -> subnasale (0.31) -> menton (0.00)
    nose_drop = (0.156 if is_child else (0.148 if (nose_style == "button" or is_fem_n) else 0.160)) * hh * nose_len
    nose_tip_y = eye_y - nose_drop
    nose_base_y = nose_tip_y - hh * (0.026 if is_child else (0.028 if is_fem_n else 0.030))
    # True Goode tip projection (`~0.56 * nasal_len` adult, gentler pediatric projection for child)
    nose_protrude = (0.210 if is_child else (0.245 if (nose_style == "button" or is_fem_n) else 0.275)) * rx * nose_sc
    nose_tip_z = head_cz + rz_front * 0.94 + nose_protrude
    # Exact human alar half-width aligned to inner eye corners (slightly more delicate on female/child)
    nose_w = (0.106 if is_child else (0.108 if is_fem_n else 0.118)) * hw * nose_w_mul

    # ── 3. REAL-LIFE HUMAN MOUTH & LIPS (52 mm width; stomion at 1/3 subnasale-to-chin!) ──
    m_y_off = float(getattr(config, "mouth_y_offset", 0.0) if config else 0.0)
    m_w_mul = max(0.75, min(1.30, float(getattr(config, "mouth_width", 1.0) if config else 1.0)))
    lip_full = max(0.65, min(1.45, float(getattr(config, "lip_fullness", 1.0) if config else 1.0)))
    mouth_y = nose_base_y - 0.340 * (nose_base_y - chin_y) - m_y_off * hh
    mouth_half_w = (0.160 if is_child else 0.180) * hw * m_w_mul

    # ── 4. EARS (Farkas/Gray's Anatomy: lateral brow/upper-orbit top down to subnasale, ~0.265*hh tall, ~24 deg protrusion!) ──
    ear_top = eye_y + hh * (0.056 if is_child else 0.064)
    ear_bot = nose_base_y - hh * 0.006
    ear_h = max(hh * (0.245 if is_child else 0.260), ear_top - ear_bot)
    ear_y = 0.5 * (ear_top + ear_bot)
    # Realistic human auriculocephalic lateral projection (~18-20 mm on 142 mm face -> ~2.1u past local temporal wall!)
    ear_w = hw * (0.072 if is_child else 0.078)
    ear_z = head_cz - rx * 0.17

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
    abs_sp = min(0.9999, abs(sin_p))
    abs_phi = abs(phi)
    back_w = max(0.0, -cos_phi)
    front_w = max(0.0, cos_phi)

    # ── TRUE LOOMIS / FARKAS 3D CRANIAL VAULT & MANDIBULAR WIDTH PROFILE ──
    # Upper cranium (`sin_p >= 0`): broad superellipsoid parietal vault (`p = 2.75`) eliminates the egg/cone-top
    # pinch completely — sides rise smoothly from cheekbones through temples & parietal bosses into a full dome!
    # Lower face (`st_dn > 0`): sculpted adult zygomatic -> buccal -> mandibular gonion -> clean tapered chin!
    if sin_p >= 0.0:
        # Smooth natural human cranial superellipsoid (`p = 2.52`): full broad parietal vault (`v85 ~= 0.83`, `v75 ~= 0.94`)
        # rounding organically into a silky dome crown (`v95 ~= 0.54`, ZERO egghead pinch, ZERO flat boxy corners!)
        cos_p_x = (1.0 - (abs_sp ** 2.52)) ** (1.0 / 2.52)
        w_mod = 1.0
        if "heart" in shape_name:
            w_mod *= 1.0 + 0.032 * _gauss(sin_p - 0.34, 0.30)
        elif "diamond" in shape_name:
            w_mod *= 1.0 - 0.058 * (sin_p ** 1.15)
        elif "square" in shape_name:
            w_mod *= 1.0 + 0.022 * _gauss(sin_p - 0.28, 0.30)
        # Subtle Loomis parietal fullness behind temples + gentle anterior-lateral temporal plane flattening!
        parietal_boss = 0.026 * _gauss(sin_p - 0.36, 0.24) * _smoothstep(0.20, -0.45, cos_phi) * (abs_sphi ** 1.4)
        temple_plane = -0.042 * _gauss(abs_phi - 1.18, 0.28) * _gauss(sin_p - 0.28, 0.22)
        w_mod += parietal_boss + temple_plane
        y_term_dn = -sin_p * (1.0 + (fore_h - 1.0) * (sin_p ** 1.2))
    else:
        cos_p_x = cos_p
        # Clean Farkas/Loomis lower-face lateral width taper (`1.00` cheekbones -> `~0.90` sub-malar ->
        # `~0.77` bigonial jaw angle at `st_dn=0.56` -> `~0.42` sculpted chin — ZERO potato cheeks!)
        w_mod = 1.0 - 0.210 * (st_dn ** 1.38) + 0.042 * _gauss(st_dn - 0.56, 0.18)
        if "square" in shape_name:
            # Strong architectural straight lateral mandible & crisp gonial corner (`jaw22 ~= 0.86`)
            w_mod = min(1.03, w_mod + 0.145 * _gauss(st_dn - 0.56, 0.22) + 0.095 * _gauss(st_dn - 0.80, 0.18))
        elif "round" in shape_name:
            # Soft fuller mid-cheek & gently rounded jaw (`jaw22 ~= 0.84`, softer H/W ~= 1.29)
            w_mod = min(1.02, w_mod + 0.095 * _gauss(st_dn - 0.38, 0.28) + 0.070 * _gauss(st_dn - 0.72, 0.22))
        elif "diamond" in shape_name:
            # Sculpted high anterior zygomatic prominence (strictly near eye/cheek level — ZERO lower cheek triangles!)
            # tapering sleekly down into a refined narrow jaw & chin (`jaw22 ~= 0.71`)
            w_mod += 0.032 * _gauss(st_dn - 0.06, 0.13) * front_w - 0.095 * (st_dn ** 1.30)
        elif "heart" in shape_name:
            # Smooth continuous V-taper from broad forehead/cheekbones into delicate tapered chin (`jaw22 ~= 0.70`)
            w_mod -= 0.115 * (st_dn ** 1.28)

        # DNA sliders (`cheek_fullness`, `jaw_width`, `jaw_angle`, `chin_length`)
        if cheek_f != 1.0:
            w_mod *= 1.0 + (cheek_f - 1.0) * 0.45 * _gauss(st_dn - 0.16, 0.24)
        if jaw_w != 1.0:
            w_mod *= 1.0 + (jaw_w - 1.0) * 0.55 * (st_dn ** 1.30) * (1.0 - 0.30 * (st_dn ** 3))
        if abs(jaw_a - 0.5) > 1e-4:
            ja_d = max(-0.5, min(0.5, jaw_a - 0.5)) * 2.0
            w_mod *= 1.0 + 0.075 * ja_d * _gauss(st_dn - 0.58, 0.18)
        y_term_dn = st_dn * (1.0 + 0.025 * (chin_l - 1.0) * (st_dn ** 1.5))

    # Posterior nuchal rise + taut horizontal submental jawline floor (eliminates droopy double-chin sag!)
    occ_lift = 0.0
    if back_w > 0.0 and st_dn > 0.14:
        occ_lift = sp.ry * 0.135 * (back_w ** 1.35) * (_smoothstep(0.14, 0.95, st_dn) ** 1.30)

    # Taut youthful submental floor lift: as the jawline wraps under the chin (`st_dn > 0.84`) back toward the neck
    # (`cos_phi` decreasing), lift the underside smoothly upward so the jaw-to-throat silhouette is crisp & taut!
    submental_lift = 0.0
    if st_dn > 0.82:
        t_sub = _smoothstep(0.82, 0.99, st_dn)
        # Hold anterior chin menton (`cos_phi > 0.65`) at full `chin_y`; lift smoothly behind the chin toward the throat!
        ant_hold = _smoothstep(0.45, 0.85, cos_phi)
        submental_lift = sp.ry * (0.040 if sp.is_child else 0.075) * (t_sub ** 1.20) * (1.0 - ant_hold)

    x_rad = sp.rx * cos_p_x * w_mod
    if back_w > 0.0 and st_dn > 0.10:
        x_rad *= 1.0 - 0.20 * (back_w ** 1.35) * (_smoothstep(0.10, 0.95, st_dn) ** 1.35)

    y = sp.head_cy - sp.ry * y_term_dn + occ_lift + submental_lift

    # ── TRUE STUDIO HUMAN PROFILE SILHOUETTE (Vertical Forehead + Proud Ricketts' E-Line Jaw/Chin + Taut Under-Chin!) ──
    if sin_p >= 0.0:
        cos_p_front = (1.0 - (abs_sp ** 2.74)) ** (1.0 / 2.74)
        fore_slope_k = 0.018 if sp.is_child else 0.038
        fore_tilt = 1.0 - fore_slope_k * (max(0.0, sin_p - 0.16) ** 1.45)
        z_front_prof = sp.rz_front * cos_p_front * fore_tilt
    else:
        # Strong architectural mandibular superellipsoid (`p = 3.35` adult, `2.95` child) keeps the chin button
        # (`st_dn ~ 0.84`) aligned proudly under the lips, then turns cleanly into the taut submental floor!
        p_jaw = 3.35 if sp.is_child else 3.55
        cos_p_front = (1.0 - (abs_sp ** p_jaw)) ** (1.0 / p_jaw)
        # Strong architectural maxillary & mandibular anterior plane supporting both lips & proud sculpted chin!
        jaw_support = 0.96 - 0.025 * _smoothstep(0.15, 0.78, st_dn)
        z_front_prof = sp.rz_front * cos_p_front * jaw_support * (0.90 + 0.10 * min(1.05, w_mod))

    # Full rounded posterior cranium (parietal & occipital dome) curving gently down into the nuchal base
    cos_p_back = (1.0 - (abs_sp ** 2.42)) ** (1.0 / 2.42)
    occ_dome = 1.0 + 0.055 * _gauss(sin_p - 0.16, 0.40)
    nape_tuck = 1.0 - 0.36 * (_smoothstep(0.08, 0.92, st_dn) ** 1.35)
    z_back_prof = sp.rz_back * cos_p_back * occ_dome * nape_tuck

    z_prof = (z_front_prof * front_w + z_back_prof * back_w) / max(1e-6, front_w + back_w)

    x = x_rad * sin_phi
    z = sp.head_cz + z_prof * cos_phi

    # Silky studio Asaro/Loomis cheek-to-jaw planes (ultra-smooth continuous transition, zero blotchy cheek dents!)
    if st_dn > 0.22 and abs_sphi > 0.32:
        adult_def = 0.0 if sp.is_child else (0.35 if "round" in shape_name else 1.0)
        jaw_line_g = _gauss(st_dn - 0.58, 0.18) * _smoothstep(0.38, 0.85, abs_sphi) * (1.0 - 0.55 * back_w)
        sub_malar = adult_def * _gauss(st_dn - 0.36, 0.18) * _gauss(abs_sphi - 0.62, 0.25) * _smoothstep(0.05, 0.65, cos_phi)
        x -= math.copysign(sp.rx * 0.014 * sub_malar, sin_phi)
        z -= sp.rx * 0.011 * sub_malar
        x += math.copysign(sp.rx * 0.018 * jaw_line_g * (0.55 + 0.85 * jaw_a), sin_phi)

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
            z -= f_mask * sp.rx * 0.052 * orb_dip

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

            if r_ap < 1.48:
                w_poc = 1.0 - _smoothstep(0.60, 1.46, r_ap)
                if w_poc > 1e-4:
                    z_poc = sp.eye_cz - sp.eye_r * 0.14
                    z = z * (1.0 - w_poc) + min(z, z_poc) * w_poc
                    # Keep subtle AO strictly deep behind the eyeball (ZERO dark raccoon halo on visible orbital skin!)
                    ao -= 0.032 * (1.0 - _smoothstep(0.35, 0.78, r_ap))

        # ── 3. Studio Asaro / Rhinoplasty 5-Component 3D Human Nose ──
        # Calibrated to real human clinical anthropometry:
        #   - Goode tip projection ratio ~= 0.54-0.60, Dorsum angle ~= 29-35 deg, Nasolabial angle ~= 95-106 deg
        #   - Distinct narrow hourglass dorsal plane + angled lateral sidewalls + subtle supratip break
        #   - Rounded spherical tip lobule + Gunter gull-in-flight columella & curved C-shaped alar rims
        #   - Crisp supra-alar & alar-facial creases + recessed anatomical nostrils strictly on the inferior base plane!
        cid_s = str(getattr(config, "character_id", "") or "") if config is not None else ""
        is_fem_s = (
            str(getattr(config, "gender", "")).lower() in ("female", "woman", "f")
            or cid_s in ("woman_leader", "flavia", "female")
        ) if config is not None else False

        y_nasion = sp.eye_y + sp.ry * 0.045
        y_ntip = sp.nose_tip_y
        y_nbase = sp.nose_base_y
        nose_h = max(1e-4, y_nasion - y_ntip)
        t_br = (y_nasion - y) / nose_h  # 0 at radix, 1 at rounded tip apex, ~1.16 at subnasale
        abs_x = abs(dx_f)

        # Gentle nasofrontal radix curve (~136 deg smooth transition from glabella to bony nasal bridge, zero dark stain!)
        w_radix = _gauss(dx_f, sp.nose_w * 0.56) * _gauss(y - (y_nasion + sp.ry * 0.012), nose_h * 0.24)
        z -= f_mask * sp.rx * 0.024 * w_radix

        if -0.22 < t_br < 1.48 and abs_x < sp.nose_w * 2.15:
            t_cl = max(0.0, min(1.0, t_br))
            # True Goode projection amplitude (~0.23-0.29 * rx -> 0.54-0.60 Goode ratio & 30-35 deg dorsum!)
            if sp.is_child:
                protrude_base = 0.246 * sp.rx * nose_sc
            elif nose_style == "button" or is_fem_s:
                protrude_base = 0.280 * sp.rx * nose_sc
            else:
                protrude_base = 0.296 * sp.rx * nose_sc

            # 3a. Hourglass Dorsal Ridge + Crisp Sloped Lateral Nasal Sidewalls (Asaro 3-plane pyramid!)
            waist = 1.0 - 0.18 * math.sin(math.pi * (t_cl ** 0.90))
            dors_w = sp.nose_w * (0.30 + 0.08 * t_cl) * waist
            wall_w = sp.nose_w * (0.58 + 0.34 * (t_cl ** 0.95))

            # Smooth radix ramp-in (`-0.06..+0.24`) and soft rounded dorsal handoff into the spherical tip lobule (`0.74..1.08`)
            # -> eliminates the sharp pointy triangle corner at the tip!
            w_br_y = _smoothstep(0.00, 0.26, t_br) * (1.0 - _smoothstep(0.74, 1.08, t_br))
            st_break = (0.055 if (is_fem_s or sp.is_child or nose_style == "button") else 0.024) * _gauss(t_br - 0.76, 0.14)
            dors_line = max(0.0, (0.14 + 0.86 * (t_cl ** 0.92)) - st_break)

            w_dors_x = _supergauss(dx_f, dors_w, p=2.5)
            u_wall = min(1.0, abs_x / max(1e-4, wall_w))
            w_side_x = (1.0 - (u_wall * u_wall * (3.0 - 2.0 * u_wall))) ** 0.85
            z += f_mask * protrude_base * dors_line * w_br_y * (0.46 * w_dors_x + 0.54 * w_side_x)

            # 3b. Full Softly Rounded Spherical Nasal Tip Lobule (`pronasale` + smooth infratip curve!)
            # Broad spherical dome curves softly around the tip and underneath into the columella (ZERO pointy beak!)
            tip_sig_x = sp.nose_w * (0.46 if (is_fem_s or sp.is_child) else 0.44)
            tip_sig_y = nose_h * (0.26 if sp.is_child else 0.245)
            w_tip = _gauss(dx_f, tip_sig_x) * _gauss(y - (y_ntip + nose_h * 0.020), tip_sig_y)
            # Gentle rounded infratip cushion right beneath the apex for true circular tip profile!
            w_infra = _gauss(dx_f, sp.nose_w * 0.34) * _gauss(y - (y_ntip - nose_h * 0.040), nose_h * 0.105)
            z += f_mask * protrude_base * (0.58 * w_tip + 0.13 * w_infra)

            # 3c. Central Columella Pillar (lowest center dip of the Gunter "gull-in-flight" nose base contour!)
            col_y = y_nbase + nose_h * 0.075
            w_col = _gauss(dx_f, sp.nose_w * 0.17) * _gauss(y - col_y, nose_h * 0.095)
            z += f_mask * protrude_base * 0.34 * w_col

            # 3d. Sculpted C-Curved Alar Wings (Nostril Flares) wrapping around the outer nostrils!
            # Arch subtly higher over the nostril opening (`|x| ~ 0.58*nose_w`), flaring widest at `0.76*nose_w`,
            # curving cleanly down into the alar base sill at `subnasale` level!
            ala_x = sp.nose_w * 0.76 * nose_w_mul
            ala_y = y_ntip - nose_h * 0.075
            # Curved alar arc center follows outer nostril hood
            y_ala_arc = ala_y + nose_h * 0.045 * _gauss(abs_x - sp.nose_w * 0.62, sp.nose_w * 0.22)
            w_ala = _gauss(abs_x - ala_x, sp.nose_w * 0.23) * _gauss(y - y_ala_arc, nose_h * 0.145)
            z += f_mask * protrude_base * 0.46 * w_ala

            # 3e. Delicate Supra-Alar Crease separating rounded tip lobule cleanly from each flaring alar wing (clean geometry, zero dark stain!)
            sa_x = sp.nose_w * 0.56 * nose_w_mul
            sa_y = y_ntip + nose_h * 0.065
            w_sa = _gauss(abs_x - sa_x, sp.nose_w * 0.14) * _gauss(y - sa_y, nose_h * 0.105)
            z -= f_mask * sp.rx * 0.016 * w_sa

            # 3f. Clean Alar-Facial Groove separating outer nostril wing from cheek (gentle geometric plane break, whisper AO!)
            grv_x = sp.nose_w * 1.04 * nose_w_mul
            w_grv = _gauss(abs_x - grv_x, sp.nose_w * 0.15) * _gauss(y - (ala_y + nose_h * 0.015), nose_h * 0.155)
            z -= f_mask * sp.rx * 0.018 * w_grv
            ao -= 0.016 * w_grv

            # 3g. Anatomical Recessed Teardrop Nostrils (`nares`) strictly on the inferior underside base plane
            nos_x = sp.nose_w * 0.42 * nose_w_mul
            nos_y = y_nbase + nose_h * 0.045 - 0.10 * (abs_x - nos_x)
            w_nos = _gauss(abs_x - nos_x, sp.nose_w * 0.135) * _gauss(y - nos_y, nose_h * 0.062)
            z -= f_mask * sp.rx * 0.058 * w_nos
            ao -= 0.11 * w_nos

        # ── 4. Studio Ricketts' E-Line Philtrum, 3D Sculpted Lip Rolls, Labiomental Sulcus & Proud Chin Eminence ──
        dy_m = y - sp.mouth_y
        u_m = dx_f / max(1e-4, sp.mouth_half_w)
        if abs(u_m) < 1.65 and abs(dy_m) < sp.ry * 0.48:
            # Subtle dental-arch cylindrical support behind the lips (never drowning the lip rolls!)
            w_barrel = _gauss(u_m, 0.85) * _gauss(dy_m, sp.ry * 0.19)
            z += f_mask * sp.rx * 0.032 * w_barrel

            # Concave upper philtrum curve sweeping gracefully from subnasale down to the upper vermilion border!
            y_phil_c = 0.5 * (y_nbase + sp.mouth_y + sp.ry * 0.090)
            h_phil = max(0.8, 0.5 * (y_nbase - (sp.mouth_y + sp.ry * 0.065)))
            w_phil_y = _gauss(y - y_phil_c, max(0.55, h_phil * 0.88))
            w_phil_sweep = _gauss(u_m, 0.65) * w_phil_y
            w_phil_dip = _gauss(dx_f, sp.mouth_half_w * 0.11) * w_phil_y
            w_phil_col = _gauss(abs(dx_f) - sp.mouth_half_w * 0.21, sp.mouth_half_w * 0.085) * w_phil_y
            z -= f_mask * sp.rx * (0.042 * w_phil_sweep + 0.015 * w_phil_dip)
            z += f_mask * sp.rx * 0.014 * w_phil_col

            # Natural M-shaped lip parting seam (`stomion`)
            u_cl = max(-1.12, min(1.12, u_m))
            tubercle_dip = -sp.ry * 0.010 * _gauss(u_m, 0.18)
            part_y = sp.mouth_y + tubercle_dip + sp.ry * 0.016 * (u_cl * u_cl)
            d_part = y - part_y
            env_m = max(0.0, 1.0 - (u_m * u_m) * 0.86) ** 1.18

            lip_h_up = sp.ry * 0.062 * sp.lip_full * (0.34 + 0.66 * env_m)
            lip_h_lo = sp.ry * 0.076 * sp.lip_full * (0.30 + 0.70 * env_m)

            # Distinct sculpted 3D Upper Lip Vermilion Roll (projects cleanly ~0.4u ahead of lower lip in side profile!)
            cupid = 1.0 + 0.25 * _gauss(abs(u_m) - 0.22, 0.16) - 0.17 * _gauss(u_m, 0.11)
            w_up = _gauss(d_part - lip_h_up * 0.62 * cupid, max(0.32, lip_h_up * 0.44)) * env_m
            w_tub = _gauss(u_m, 0.18) * _gauss(d_part - lip_h_up * 0.44, max(0.28, lip_h_up * 0.36))
            z += f_mask * sp.rx * sp.lip_full * (0.128 * w_up + 0.032 * w_tub)

            # Distinct plump 3D Lower Lip Roll tucked cleanly ~0.35u beneath upper lip overhang
            lo_pillow = 0.92 + 0.18 * _gauss(abs(u_m) - 0.25, 0.26) - 0.08 * _gauss(u_m, 0.10)
            w_lo = _gauss(d_part + lip_h_lo * 0.60, max(0.34, lip_h_lo * 0.46)) * env_m * lo_pillow
            z += f_mask * sp.rx * 0.128 * sp.lip_full * w_lo

            # Crisp recessed oral parting valley (`stomion`) surviving Catmull-Clark so upper & lower lips separate cleanly in 90-deg profile!
            w_line = _gauss(d_part, max(0.28, sp.ry * 0.024)) * (env_m ** 0.72)
            z -= f_mask * sp.rx * 0.118 * w_line
            ao -= 0.022 * w_line
            w_comm = _gauss(abs(u_m) - 0.99, 0.15) * _gauss(d_part, sp.ry * 0.042)
            z -= f_mask * sp.rx * 0.015 * w_comm

            # Graceful concave Labiomental Sulcus (`B-point`) separating lower lip from chin pad (ZERO dark AO stain!)
            y_sulc = sp.mouth_y - sp.ry * (0.125 * sp.lip_full + 0.032)
            w_ment = _gauss(y - y_sulc, sp.ry * (0.056 if sp.is_child else 0.064)) * _gauss(u_m, 0.78)
            z -= f_mask * sp.rx * (0.125 if sp.is_child else 0.122) * w_ment

        # Proud, sculpted, studio-grade Chin Eminence (`Pogonion`): steps cleanly FORWARD (+0.8..+1.4u ahead of sulcus!)
        # to align within ~0.4-0.9u of the lips (exact Ricketts' E-line / Loomis profile!), then rounds crisply under Menton!
        chin_pad_amp = 0.370 if sp.is_child else (0.295 if "heart" in shape_name else 0.320)
        chin_pad_y = sp.chin_y + sp.ry * (0.125 if sp.is_child else 0.145)
        w_chin = _gauss(dx_f, sp.rx * 0.35) * _gauss(y - chin_pad_y, sp.ry * (0.112 if sp.is_child else 0.128))
        z += f_mask * sp.rx * chin_pad_amp * w_chin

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

    # Seamless 7-station cervical column tracking `BareBodyData`'s EXACT neck slant `z_nk(y)` 1:1:
    #   - At `y = neck_base_y`: `z_nk = 0.56 * sp.neck_zc`, tucked cleanly inside collar (`0.94 * r`) -> ZERO collar step!
    #   - Across `y = neck_top_y`: `z_nk = 1.00 * sp.neck_zc`, wrapping seamlessly at `1.02 * r` -> completely hides
    #     `BareBodyData`'s horizontal top cap (`ring_nk_top`) with ZERO mid-neck crease!
    y_bot = sp.neck_base_y + 0.25
    y_top = min(sp.ear_y, sp.chin_y + sp.ry * 0.42)
    nk_span = max(1e-4, sp.neck_top_y - sp.neck_base_y)

    stations = (
        # (y_frac, rx_scale, rz_front_sc, rz_back_sc, z_shift_extra, w_head, ao)
        (0.00, 0.945, 0.945, 0.945, 0.0,              0.00, 0.992),
        (0.18, 1.005, 1.002, 1.015, 0.0,              0.10, 0.988),
        (0.38, 1.022, 1.018, 1.045, -sp.neck_rz*0.02, 0.28, 0.982),
        (0.56, 1.032, 1.022, 1.095, -sp.neck_rz*0.05, 0.52, 0.975),
        (0.74, 1.055, 1.025, 1.165, -sp.neck_rz*0.08, 0.76, 0.968),
        (0.88, 1.095, 1.045, 1.245, -sp.neck_rz*0.10, 0.92, 0.960),
        (1.00, 1.115, 1.050, 1.280, -sp.neck_rz*0.10, 1.00, 0.955),
    )

    rings_n: List[List[int]] = []
    for yf, rxs, rzfs, rzbs, zex, wh, ao_n in stations:
        y_s = y_bot + yf * (y_top - y_bot)
        # Match BareBodyData's exact cervical Z-column slant (`0.56 -> 1.00 * neck_zc` from `neck_base_y` to `neck_top_y`)
        t_nk = max(0.0, min(1.0, (y_s - sp.neck_base_y) / nk_span))
        zc_s = sp.neck_zc * (0.56 + 0.44 * t_nk) + zex
        w_d = {b_neck: 1.0 - wh, b_head: wh} if (0.0 < wh < 1.0) else ({b_head: 1.0} if wh >= 1.0 else {b_neck: 1.0})
        r_ids: List[int] = []
        for k in range(n_ang):
            phi = -math.pi + 2.0 * math.pi * (k / float(n_ang))
            sp_k, cp_k = math.sin(phi), math.cos(phi)
            rz_k = (sp.neck_rz * rzfs) if cp_k >= 0.0 else (sp.neck_rz * rzbs)
            px = (sp.neck_rx * rxs) * sp_k
            pz = zc_s + rz_k * cp_k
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

    _cap_24(rings_n[0], upward=False, w_c={b_neck: 1.0}, ao_c=0.97)
    _cap_24(rings_n[-1], upward=True, w_c={b_head: 1.0}, ao_c=0.95)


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


def _eval_ear_relief(du: float, dv: float) -> Tuple[float, float, float]:
    """
    Evaluates exact real-human anatomical 3D auricle (pinna) relief in normalized disk coordinates
    `(du, dv)` (`du = -1` posterior helix, `du = +1` anterior cheek/tragus, `dv = -1` earlobe, `dv = +1` top helix).

    Returns `(h_front, h_back, ao_front)` in normalized thickness units:
      - Rolled outer **Helix** rim (`r ~ 0.86..1.00`, fading smoothly into the soft earlobe below `dv = -0.42`)
      - **Crus of Helix** curving horizontally out of the upper concha bowl
      - Recessed **Scaphoid Fossa** (scapha) groove running parallel inside the helix
      - Raised **Y-shaped Antihelix** bifurcating into **Superior & Inferior Crura** cradling the **Triangular Fossa**
      - Deep eccentric **Concha Bowl** & **External Acoustic Meatus** (ear canal) shadowed behind the tragus
      - Proud anterior **Tragus** flap + opposing **Antitragus** separated by the U-shaped **Intertragic Notch**
      - Soft, convex, cartilage-free **Earlobe (Lobule)** cushion across `dv < -0.52`
    """
    r = math.hypot(du, dv)

    # 1. Rolled outer Helix rim (proud C-rim from upper-anterior root over top & down posterior border -> fades into lobe!)
    ang_h = math.atan2(dv, du)
    # Active along posterior, top, and upper-anterior border; fades smoothly to 0 along anterior tragus & bottom earlobe
    helix_arc = _smoothstep(-0.52, -0.05, dv) * (1.0 - _smoothstep(0.55, 0.92, du) * (1.0 - _smoothstep(0.18, 0.56, dv)))
    w_helix = _gauss(r - 0.90, 0.12) * helix_arc

    # 2. Crus of Helix (curved horizontal ridge emerging out of upper-anterior concha into anterior helix root)
    d_crus = math.hypot((du - 0.34) / 0.34, (dv - (0.14 + 0.24 * max(0.0, du - 0.10))) / 0.115)
    w_crus = math.exp(-0.5 * d_crus * d_crus)

    # 3. Scaphoid Fossa (scapha): narrow shaded crescent channel right inside the superior & posterior helix rim
    scapha_arc = _smoothstep(-0.42, 0.05, dv) * (1.0 - _smoothstep(-0.08, 0.38, du))
    w_scapha = _gauss(r - 0.68, 0.115) * scapha_arc

    # 4. Y-shaped Antihelix (stem + superior crus + inferior crus)
    # Stem curves cleanly from antitragus `(0.02, -0.36)` -> posterior arch `(-0.34, +0.02)` -> fork `(-0.18, +0.34)`
    u_stem = -0.35 + 0.38 * ((dv + 0.02) ** 2)
    w_stem = _gauss(du - u_stem, 0.145) * _smoothstep(-0.46, -0.22, dv) * (1.0 - _smoothstep(0.24, 0.46, dv))
    # Superior crus: curves smoothly up-back from fork `(-0.18, +0.32)` to `(-0.22, +0.68)`
    w_sup_cr = _gauss(du - (-0.20 - 0.04 * (dv - 0.32)), 0.13) * _smoothstep(0.22, 0.40, dv) * (1.0 - _smoothstep(0.62, 0.80, dv))
    # Inferior crus: curves forward-up from fork `(-0.18, +0.32)` to `(+0.22, +0.44)`
    v_inf_c = 0.34 + 0.24 * (du + 0.18)
    w_inf_cr = _gauss(dv - v_inf_c, 0.105) * _smoothstep(-0.28, -0.08, du) * (1.0 - _smoothstep(0.18, 0.40, du))
    w_antihelix = min(1.15, w_stem + 0.78 * w_sup_cr + 0.82 * w_inf_cr)

    # 5. Triangular Fossa (shaded triangular hollow cradled cleanly between superior & inferior crura)
    d_tf = math.hypot((du - 0.06) / 0.19, (dv - 0.56) / 0.14)
    w_tf = math.exp(-0.5 * d_tf * d_tf)

    # 6. Deep Eccentric Concha Bowl (cavum conchae) & External Acoustic Meatus (dark ear canal right behind tragus!)
    d_concha = math.hypot((du - 0.16) / 0.34, (dv + 0.06) / 0.30)
    w_concha = math.exp(-0.5 * d_concha * d_concha)
    d_meatus = math.hypot((du - 0.34) / 0.17, (dv + 0.15) / 0.16)
    w_meatus = math.exp(-0.5 * d_meatus * d_meatus)

    # 7. Anterior Tragus flap (firm prominence on cheek border shielding ear canal!)
    d_tragus = math.hypot((du - 0.66) / 0.18, (dv + 0.17) / 0.17)
    w_tragus = math.exp(-0.5 * d_tragus * d_tragus)

    # 8. Antitragus prominence & U-shaped Intertragic Notch separating tragus & antitragus above the earlobe
    d_antitrag = math.hypot((du - 0.04) / 0.16, (dv + 0.41) / 0.12)
    w_antitrag = math.exp(-0.5 * d_antitrag * d_antitrag)
    d_notch = math.hypot((du - 0.34) / 0.14, (dv + 0.43) / 0.11)
    w_notch = math.exp(-0.5 * d_notch * d_notch)

    # 9. Smooth fleshy convex Earlobe (lobule) cushion (`dv < -0.48`)
    w_lobe = _smoothstep(-0.38, -0.68, dv) * (1.0 - 0.30 * max(0.0, r - 0.55))

    # Assemble smooth C2 front lateral height `h_front` (positive = proud cartilage/flesh, negative = recessed cavity)
    h_front = (
        0.58 * w_helix
        + 0.42 * w_crus
        + 0.44 * w_antihelix
        + 0.48 * w_tragus
        + 0.32 * w_antitrag
        + 0.24 * w_lobe
        - 0.36 * w_scapha
        - 0.34 * w_tf
        - 0.72 * w_concha
        - 0.45 * w_meatus
        - 0.30 * w_notch
    )
    # Soft outer rim roll-off right at the silhouette edge (`r -> 1.0`) so helix & lobe meet the rim seamlessly
    rim_blend = _smoothstep(0.86, 1.00, r)
    h_front = h_front * (1.0 - 0.45 * rim_blend) + 0.16 * rim_blend

    # Smooth convex back medial pinna dome (eminentia conchae behind the concha bowl -> realistic 180-deg Back View!)
    h_back = -0.34 * (1.0 - 0.65 * (r * r)) - 0.22 * w_concha

    # Soft studio-lit ear cavity occlusion (lets true 3D geometry & warm bounce keep ears luminous, zero muddy holes!)
    ao = (
        1.0
        - 0.035 * w_scapha
        - 0.035 * w_tf
        - 0.055 * w_concha
        - 0.075 * w_meatus
        - 0.028 * w_notch
    )
    return h_front, h_back, max(0.86, min(1.0, ao))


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
    Appends a high-resolution, closed, watertight, all-quad studio 3D human ear manifold (Farkas / Gray's):
      - Bijective squircle-to-pinna 11x15 front + 11x15 back + rolled rim strip (`0` poles, `0` bowties!).
      - True asymmetric anatomical 3D relief: rolled outer helix, helix crus, scaphoid fossa, Y-shaped
        antihelix (superior/inferior crura + triangular fossa), deep eccentric concha bowl & ear canal,
        anterior tragus flap, antitragus, U-shaped intertragic notch, and plump cartilage-free earlobe!
      - Every vertex is projected relative to the exact local temporal/mandibular skull wall
        `_eval_local_skull_abs_x(y, z)` with root anchored strictly inside the skull -> ZERO gap on ANY
        FaceShape or BodyType, with realistic ~24 deg auriculocephalic sweep visible cleanly from 0..180 deg!
    """
    sx = -1.0 if is_left else 1.0
    y_c = sp.ear_y
    z_c = sp.ear_z
    eh = sp.ear_h
    ew = sp.ear_w

    # Authentic ~16 deg posterior anatomical inclination (parallel to nasal dorsum!)
    pitch_e = math.radians(-16.0)
    cp_e, sp_e = math.cos(pitch_e), math.sin(pitch_e)

    n_u = 10  # 11 columns across ear width (posterior -> anterior)
    n_v = 14  # 15 rows across ear height (earlobe -> top helix)
    # Sculptural relief depth scale (`~11.5%` of ear height -> crisp 1.3u helix/antihelix/concha/tragus depth!)
    th_relief = max(0.58, eh * 0.115)
    # Minimum structural thickness between front & back ear surfaces (prevents self-intersection at deep concha!)
    min_plate_th = max(0.38, eh * 0.042)

    uc_e, vc_e = uv_center

    def _pinna_coords(su: float, sv: float) -> Tuple[float, float, float, float, float, float, float]:
        # Smooth bijective softened-squircle mapping (`k=0.34` keeps all 4 corner quads strictly convex ~135 deg -> 0 bowties!)
        du = su * math.sqrt(max(0.0, 1.0 - 0.34 * sv * sv))
        dv = sv * math.sqrt(max(0.0, 1.0 - 0.34 * su * su))

        # True asymmetric human pinna silhouette (width/height ~= 0.57):
        #   - Broad rounded upper helix dome (`dv > 0`), slight cheek-side tragus tuck,
        #   - Softly tapered rounded fleshy earlobe (`dv < -0.25`)!
        if dv >= 0.0:
            w_rad = eh * (0.288 + 0.024 * math.sin(math.pi * dv))
        else:
            w_rad = eh * (0.288 * (0.68 + 0.32 * (1.0 + dv)))
        # Subtle anterior cheek contour & gentle C-sweep (upper helix bows slightly back, lobe gently forward)
        fwd_loc = du * w_rad + 0.042 * eh * (dv * dv - 0.35)
        up_loc = dv * (eh * 0.50)

        # Rotate into tilted anatomical ear plane
        u_p = up_loc * cp_e - fwd_loc * sp_e
        w_p = up_loc * sp_e + fwd_loc * cp_e
        y_w = y_c + u_p
        z_w = z_c + w_p
        sk_x = _eval_local_skull_abs_x(y_w, z_w, sp, config)
        return du, dv, y_w, z_w, sk_x, up_loc, fwd_loc

    front_grid = [[-1] * (n_v + 1) for _ in range(n_u + 1)]
    back_grid = [[-1] * (n_v + 1) for _ in range(n_u + 1)]
    uv_grid = [[(uc_e, vc_e)] * (n_v + 1) for _ in range(n_u + 1)]

    for iu in range(n_u + 1):
        su = -1.0 + 2.0 * (iu / float(n_u))  # -1 = posterior helix, +1 = anterior tragus/cheek
        for iv in range(n_v + 1):
            sv = -1.0 + 2.0 * (iv / float(n_v))  # -1 = earlobe bottom, +1 = top helix
            du, dv, y_w, z_w, sk_x, _, _ = _pinna_coords(su, sv)
            h_f, h_b, ao_f = _eval_ear_relief(du, dv)

            # Natural auriculocephalic sweep (~25 deg):
            #   - Anterior root (`du -> +1`) anchors deeply INSIDE cheek/temple skin (`embed`),
            #   - Posterior helix (`du -> -1`) sweeps gracefully outward & backward (`out_base ~ ew`),
            #   - Earlobe (`dv < -0.45`) & very top (`dv > 0.78`) tuck sleekly closer to the head!
            post_frac = max(0.0, min(1.0, 0.5 * (1.0 - du)))  # 0 at cheek, 1 at posterior helix
            lobe_env = 0.42 + 0.58 * _smoothstep(-0.98, 0.15, dv)
            top_env = 1.0 - 0.22 * (max(0.0, dv) ** 3.0)
            out_base = ew * (post_frac ** 0.85) * lobe_env * top_env

            # Root anchor: anterior edge (`post_frac ~ 0`) embeds strictly inside skull (`-0.075*rx`) -> ZERO seam/gap!
            embed_x = sp.rx * (0.075 * ((1.0 - post_frac) ** 1.35) + 0.015)

            # Ensure front surface always sits strictly lateral to back surface (`>= min_plate_th`) -> positive volume!
            lat_f = out_base + h_f * th_relief
            lat_b = out_base + h_b * th_relief - min_plate_th
            if lat_f < lat_b + min_plate_th * 0.75:
                lat_b = lat_f - min_plate_th * 0.75
            # Deeply embed the central-anterior cranial root on the back medial face into the mastoid skull!
            root_dock = _smoothstep(0.62, 0.08, post_frac) * (1.0 - 0.35 * max(0.0, -dv - 0.55))
            lat_b -= sp.rx * 0.085 * root_dock

            # Transform lateral offset along the ~26 deg outward-posterior normal `(0.90*sx, 0, -0.44)`
            px_f = sx * (sk_x - embed_x + lat_f * 0.90)
            pz_f = z_w - lat_f * 0.44
            px_b = sx * (sk_x - embed_x + lat_b * 0.90)
            pz_b = z_w - lat_b * 0.44

            front_grid[iu][iv] = builder.add_vert((px_f, y_w, pz_f), dict(w_head), tether=1.0, ao=ao_f)
            back_grid[iu][iv] = builder.add_vert((px_b, y_w, pz_b), dict(w_head), tether=1.0, ao=0.95)
            # Clean dedicated ear UV coordinate (`du` horizontal, `dv` vertical) matching `draw_head_3d_atlas()`!
            uv_grid[iu][iv] = (uc_e + du * uv_rad, vc_e - dv * uv_rad)

    # 1. Front lateral face quads (exact outward CCW normal pointing `+X` on right ear, `-X` on left ear!)
    # Check right ear (`sx = +1`): increasing `iu` moves `+du` -> `+Z` (anterior); increasing `iv` moves `+dv` -> `+Y` (up).
    # `(v00 -> v01)` is `+Y`, `(v00 -> v10)` is `+Z` -> `(+Y) x (+Z) = +X` (OUTWARD on right ear!).
    for iu in range(n_u):
        for iv in range(n_v):
            v00 = front_grid[iu][iv]
            v10 = front_grid[iu + 1][iv]
            v11 = front_grid[iu + 1][iv + 1]
            v01 = front_grid[iu][iv + 1]
            u00, u10, u11, u01 = uv_grid[iu][iv], uv_grid[iu + 1][iv], uv_grid[iu + 1][iv + 1], uv_grid[iu][iv + 1]
            if is_left:
                builder.add_quad(v00, v10, v11, v01, zone="head_ear", uvs=[u00, u10, u11, u01], is_skin=True)
            else:
                builder.add_quad(v00, v01, v11, v10, zone="head_ear", uvs=[u00, u01, u11, u10], is_skin=True)

    # 2. Back medial face quads (opposite winding -> outward normal pointing `-X` on right ear, `+X` on left ear!)
    uv_back = (uc_e - uv_rad * 0.85, vc_e - uv_rad * 0.85)
    for iu in range(n_u):
        for iv in range(n_v):
            v00 = back_grid[iu][iv]
            v10 = back_grid[iu + 1][iv]
            v11 = back_grid[iu + 1][iv + 1]
            v01 = back_grid[iu][iv + 1]
            if is_left:
                builder.add_quad(v00, v01, v11, v10, zone="head_ear", uvs=[uv_back] * 4, is_skin=True)
            else:
                builder.add_quad(v00, v10, v11, v01, zone="head_ear", uvs=[uv_back] * 4, is_skin=True)

    # 3. Smooth rounded outer Helix & Earlobe Rim Strip stitching the 48-edge front & back perimeters watertight!
    # Traverse perimeter CCW in `(iu, iv)` so rim outward normal matches front/back winding with ZERO inverted edges!
    perim_idx: List[Tuple[int, int]] = (
        [(iu, 0) for iu in range(n_u)]
        + [(n_u, iv) for iv in range(n_v)]
        + [(n_u - iu, n_v) for iu in range(n_u)]
        + [(0, n_v - iv) for iv in range(n_v)]
    )
    n_per = len(perim_idx)
    mid_ring: List[int] = []
    mid_uvs: List[Tuple[float, float]] = []
    for iu, iv in perim_idx:
        pf = np.asarray(builder.verts[front_grid[iu][iv]], dtype=np.float64)
        pb = np.asarray(builder.verts[back_grid[iu][iv]], dtype=np.float64)
        pm = 0.5 * (pf + pb)
        # Push rim midpoint gently outward radially from ear center to form a silky rolled helix & plump lobe edge!
        su = -1.0 + 2.0 * (iu / float(n_u))
        sv = -1.0 + 2.0 * (iv / float(n_v))
        du = su * math.sqrt(max(0.0, 1.0 - 0.34 * sv * sv))
        dv = sv * math.sqrt(max(0.0, 1.0 - 0.34 * su * su))
        roll_r = th_relief * (0.20 if dv > -0.45 else 0.15) * (1.0 - 0.72 * max(0.0, du))
        dy_r = (dv * cp_e - du * sp_e) * roll_r
        dz_r = (dv * sp_e + du * cp_e) * roll_r
        mid_ring.append(builder.add_vert((float(pm[0]), float(pm[1] + dy_r), float(pm[2] + dz_r)), dict(w_head), tether=1.0, ao=0.98))
        mid_uvs.append(uv_grid[iu][iv])

    for k in range(n_per):
        kn = (k + 1) % n_per
        iu0, iv0 = perim_idx[k]
        iu1, iv1 = perim_idx[kn]
        f0, f1 = front_grid[iu0][iv0], front_grid[iu1][iv1]
        m0, m1 = mid_ring[k], mid_ring[kn]
        b0, b1 = back_grid[iu0][iv0], back_grid[iu1][iv1]
        uf0, uf1 = uv_grid[iu0][iv0], uv_grid[iu1][iv1]
        um0, um1 = mid_uvs[k], mid_uvs[kn]
        if is_left:
            # Front edge `(f0 -> f1)` runs along front quad border in reverse of front CCW -> `(f0, m0, m1, f1)`!
            builder.add_quad(f0, m0, m1, f1, zone="head_ear", uvs=[uf0, um0, um1, uf1], is_skin=True)
            builder.add_quad(m0, b0, b1, m1, zone="head_ear", uvs=[um0, uv_back, uv_back, um1], is_skin=True)
        else:
            builder.add_quad(f0, f1, m1, m0, zone="head_ear", uvs=[uf0, uf1, um1, um0], is_skin=True)
            builder.add_quad(m0, m1, b1, b0, zone="head_ear", uvs=[um0, um1, uv_back, uv_back], is_skin=True)


def _eyeball_alpha_to_r_uv(alpha: float) -> float:
    """
    Smooth monotonic nonlinear optical-pole UV mapping giving 6.5x more texture pixels to the
    visible iris & cornea (`alpha <= 25 deg` -> `r_uv <= 0.155`, ~150 px iris diameter on 512x512!)
    while keeping the entire front sclera smoothly mapped across `r_uv in [0.15, 0.36]`.
    """
    t_a = max(0.0, min(1.0, alpha / math.pi))
    return min(0.49, 0.49 * (t_a ** 0.58))


def _eye_optical_params(sp: HeadLandmarkSpecs, config: Any) -> Tuple[float, float, float]:
    """
    Returns exact ophthalmological angles `(up_lid_deg, lo_lid_deg, iris_alpha_deg)` for relaxed
    human neutral gaze:
      - Upper lid naturally overlaps top ~12-16% of iris diameter (ZERO wide-eyed staring look!)
      - Lower lid sits cleanly tangent to bottom limbus (+2-4% contact, ZERO inferior sclera gap!)
      - Iris diameter spans ~40-42% of visible palpebral fissure width (~29% crisp sclera each side).
    """
    cid = str(getattr(config, "character_id", "") or "") if config is not None else ""
    is_fem = (
        str(getattr(config, "gender", "")).lower() in ("female", "woman", "f")
        or cid in ("woman_leader", "flavia", "female")
    ) if config is not None else False
    if sp.is_child:
        return (18.8, 22.6, 24.4)
    if is_fem:
        return (16.4, 20.4, 21.8)
    return (15.4, 20.4, 21.8)


def _eval_palpebral_opening(
    u_ap: float,
    up_deg: float,
    lo_deg: float,
    tilt_rad: float,
) -> Tuple[float, float]:
    """
    Evaluates the authentic asymmetric human almond palpebral aperture `(ay_up_rad, ay_lo_rad)`
    for `u_ap in [-1, +1]` (`-1` = medial canthus / inner lacrimal corner, `+1` = lateral canthus):
      - Upper eyelid arches smoothly to its apex MEDIALLY at ~40% from inner corner (`u_ap ~= -0.20`),
        sweeping down gracefully to a crisp pointed outer canthus.
      - Lower eyelid sweeps gently to its nadir LATERALLY at ~64% from inner corner (`u_ap ~= +0.28`),
        curving up smoothly into the lifted outer canthus.
    """
    if abs(u_ap) >= 1.0:
        canth = tilt_rad * 0.42 * (1.0 if u_ap > 0.0 else -1.0)
        return canth, canth

    # Skewed S-curve envelopes: upper peak shifted medially (`t^0.84`), lower nadir shifted laterally (`(1-t)^0.84`)
    t_pos = 0.5 * (u_ap + 1.0)  # 0 = medial canthus, 1 = lateral canthus
    s_u = 4.0 * (t_pos ** 0.84) * ((1.0 - t_pos) ** 1.18)
    env_u = max(0.0, min(1.0, s_u / 0.965)) ** 0.64
    s_l = 4.0 * (t_pos ** 1.18) * ((1.0 - t_pos) ** 0.84)
    env_l = max(0.0, min(1.0, s_l / 0.965)) ** 0.68

    # Subtle medial lacrimal dip at inner corner (`u_ap -> -1`) + natural positive canthal tilt (`u_ap -> +1`)
    med_dip = -math.radians(1.4) * ((1.0 - t_pos) ** 2.6)
    canthal_y = tilt_rad * 0.42 * u_ap + med_dip

    ay_u = math.radians(up_deg) * env_u + canthal_y
    ay_l = -math.radians(lo_deg) * env_l + canthal_y
    return ay_u, ay_l


def _build_3d_eyelids(
    sp: HeadLandmarkSpecs,
    config: Any,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Builds studio-grade, watertight 3D Upper & Lower Eyelids + Curved 3D Upper Eyelash Fringes:
      - Authentic asymmetric human almond S-curve palpebral opening (upper lid covers top 12-16% of iris,
        lower lid sits tangent to bottom limbus -> calm, alive, realistic human expression!).
      - 10-station anatomical tarsal cross-section: real ~2mm warm-pink wet waterline margin, crisp outer
        ciliary rim, rounded pretarsal cushion, TRUE 3D INDENTED SUPRATARSAL EYELID CREASE, overhanging
        upper orbital hood fold, and seamless deep orbital wall tuck.
      - Watertight 3D sculpted curved upper eyelash fringe curling gently forward & upward along the outer
        upper eyelid margin (fuller toward outer lateral third -> crisp 3/4 and 90-deg profile realism!).
    """
    skin_rgb = config.get_skin() if (config and hasattr(config, "get_skin")) else (245, 212, 182)
    hair_rgb = config.get_hair_rgb() if (config and hasattr(config, "get_hair_rgb")) else (55, 38, 26)
    sr, sg, sb = skin_rgb[0] / 255.0, skin_rgb[1] / 255.0, skin_rgb[2] / 255.0
    cid = str(getattr(config, "character_id", "") or "") if config is not None else ""
    is_fem = (
        str(getattr(config, "gender", "")).lower() in ("female", "woman", "f")
        or cid in ("woman_leader", "flavia", "female")
    ) if config is not None else False

    lid_col = (sr, sg, sb, 1.0)
    # Warm-pinkish wet inner tarsal waterline margin (harmonized subtly with character skin tone)
    waterline_col = (
        min(1.0, sr * 0.96 + 0.045),
        max(0.0, sg * 0.80 + 0.015),
        max(0.0, sb * 0.81 + 0.015),
        1.0,
    )
    # Natural dark hair-matched eyelash color (slightly darker than scalp hair, never flat harsh #000!)
    hr_d = (
        max(0.05, min(0.24, (hair_rgb[0] * 0.42) / 255.0)),
        max(0.04, min(0.19, (hair_rgb[1] * 0.40) / 255.0)),
        max(0.04, min(0.17, (hair_rgb[2] * 0.38) / 255.0)),
    )
    lash_col = (hr_d[0], hr_d[1], hr_d[2], 1.0)
    # Soft rosy-peach natural lid fold shading (rested, youthful high-budget studio skin — ZERO tired dark lid bar!)
    crease_col = (sr * 0.955, sg * 0.905, sb * 0.892, 1.0)
    lo_fold_col = (sr * 0.978, sg * 0.950, sb * 0.942, 1.0)

    up_deg, lo_deg, _ = _eye_optical_params(sp, config)

    all_v: List[Tuple[float, float, float]] = []
    all_t: List[Tuple[int, int, int]] = []
    all_c: List[Tuple[float, float, float, float]] = []

    n_u = 32
    r_ball = sp.eye_r
    # Extend eyelid shell past the eyeball's `±66 deg` opening (`±74 deg`) so medial & lateral canthi
    # anchor solidly INTO the bony orbital skin wall with ZERO exposed white sclera behind the corner!
    ang_x_max = math.radians(74.0)

    def _sphere_pt(cx: float, cy: float, cz: float, r: float, ax: float, ay: float) -> Tuple[float, float, float]:
        c_ay, s_ay = math.cos(ay), math.sin(ay)
        c_ax, s_ax = math.cos(ax), math.sin(ax)
        return (cx + r * c_ay * s_ax, cy + r * s_ay, cz + r * c_ay * c_ax)

    def _mix_c(c0: Tuple[float, float, float, float], c1: Tuple[float, float, float, float], w: float) -> Tuple[float, float, float, float]:
        wc = max(0.0, min(1.0, w))
        return (
            c0[0] * (1.0 - wc) + c1[0] * wc,
            c0[1] * (1.0 - wc) + c1[1] * wc,
            c0[2] * (1.0 - wc) + c1[2] * wc,
            1.0,
        )

    def _add_lid_shell(
        cx: float, cy: float, cz: float, sgn: float, is_upper: bool,
    ) -> None:
        n_ring = 10
        ring_starts: List[int] = []

        for i in range(n_u + 1):
            u = -1.0 + 2.0 * (i / float(n_u))
            ax = sgn * (u * ang_x_max)
            # Active palpebral opening spans `|u| <= 0.86` (`±63.6 deg`); outer `|u| in [0.86..1.00]` seals canthi watertight!
            u_ap = u / 0.86
            ay_u_raw, ay_l_raw = _eval_palpebral_opening(u_ap, up_deg, lo_deg, sp.eye_tilt_rad)
            open_env = max(0.0, (ay_u_raw - ay_l_raw) / max(1e-4, math.radians(up_deg + lo_deg)))
            # Outside `|u_ap| >= 1.0`, upper & lower lids overlap slightly by `±1.6 deg` to seal the canthal commissures!
            seal_ov = math.radians(1.6) * _smoothstep(0.84, 0.96, abs(u))

            # Clear corneal bulge radius at the eye front (`+0.052 * r_ball` across center) so lids glide smoothly OVER cornea!
            cornea_pad = 0.054 * _gauss(u_ap, 0.44)
            th_sc = 0.58 + 0.42 * (open_env ** 0.72)

            if is_upper:
                ay_edge = ay_u_raw - seal_ov
                # Real human upper eyelid angular stations: waterline -> lash rim -> pretarsal plate ->
                # INDENTED SUPRATARSAL CREASE -> overhanging upper orbital hood -> orbital skin tuck!
                ay_wl  = ay_edge + math.radians(0.8)
                ay_l1  = ay_edge + math.radians(2.1) * (0.55 + 0.45 * open_env)
                ay_pt1 = ay_edge + math.radians(6.2) * (0.55 + 0.45 * open_env)
                ay_pt2 = ay_edge + math.radians(11.4) * (0.55 + 0.45 * open_env)
                ay_cr  = ay_edge + math.radians(15.2) * (0.58 + 0.42 * open_env)
                ay_hd  = ay_edge + math.radians(22.5) * (0.60 + 0.40 * open_env)
                ay_ob  = ay_edge + math.radians(31.5) * (0.60 + 0.40 * open_env)
                ay_far = ay_edge + math.radians(44.0) * (0.62 + 0.38 * open_env)

                r_in_b = r_ball * (0.992 + cornea_pad * 0.85)
                r_wl   = r_ball * (1.022 + cornea_pad)
                r_l1   = r_ball * (1.022 + cornea_pad + 0.068 * th_sc)
                r_pt1  = r_ball * (1.022 + cornea_pad + 0.094 * th_sc)
                r_pt2  = r_ball * (1.022 + cornea_pad + 0.098 * th_sc)
                # Refined studio 3D supratarsal crease (`-0.034 * r_ball` silky soft fold beneath orbital hood!)
                cr_depth = 0.034 * _smoothstep(0.05, 0.35, open_env)
                r_cr   = r_ball * (1.022 + cornea_pad + (0.098 * th_sc - cr_depth))
                r_hd   = r_ball * (1.022 + cornea_pad * 0.65 + 0.108 * th_sc)
                r_ob   = r_ball * (1.022 + cornea_pad * 0.25 + 0.072 * th_sc)
                r_far  = r_ball * 0.938

                # Rich natural upper lash-root shadow along outer ciliary edge (heavier laterally, soft medially!)
                lash_w = _smoothstep(0.10, 0.38, open_env) * (0.62 + 0.38 * _smoothstep(-0.65, 0.45, u_ap))
                c_wl  = _mix_c(waterline_col, lash_col, 0.28 * lash_w)
                c_l1  = _mix_c(lid_col, lash_col, (0.88 if is_fem else 0.76) * lash_w)
                c_pt1 = _mix_c(lid_col, lash_col, 0.22 * lash_w)
                c_cr  = _mix_c(lid_col, crease_col, 0.95 * _smoothstep(0.06, 0.35, open_env))
                c_hd  = lid_col
            else:
                ay_edge = ay_l_raw + seal_ov
                # Real human lower eyelid: wet waterline -> delicate lower ciliary rim -> gentle pretarsal
                # orbicularis cushion -> soft infraciliary crease -> smooth infraorbital cheek blend!
                ay_wl  = ay_edge - math.radians(0.8)
                ay_l1  = ay_edge - math.radians(2.2) * (0.55 + 0.45 * open_env)
                ay_pt1 = ay_edge - math.radians(6.5) * (0.55 + 0.45 * open_env)
                ay_pt2 = ay_edge - math.radians(11.5) * (0.55 + 0.45 * open_env)
                ay_cr  = ay_edge - math.radians(16.0) * (0.58 + 0.42 * open_env)
                ay_hd  = ay_edge - math.radians(23.0) * (0.60 + 0.40 * open_env)
                ay_ob  = ay_edge - math.radians(31.5) * (0.60 + 0.40 * open_env)
                ay_far = ay_edge - math.radians(42.0) * (0.62 + 0.38 * open_env)

                r_in_b = r_ball * (0.992 + cornea_pad * 0.70)
                r_wl   = r_ball * (1.020 + cornea_pad * 0.85)
                r_l1   = r_ball * (1.020 + cornea_pad * 0.85 + 0.058 * th_sc)
                r_pt1  = r_ball * (1.020 + cornea_pad * 0.75 + 0.078 * th_sc)
                r_pt2  = r_ball * (1.020 + cornea_pad * 0.60 + 0.082 * th_sc)
                # Gentle lower infraciliary fold (softly contoured, never dark eyebags!)
                r_cr   = r_ball * (1.020 + cornea_pad * 0.45 + 0.064 * th_sc)
                r_hd   = r_ball * (1.020 + cornea_pad * 0.25 + 0.070 * th_sc)
                r_ob   = r_ball * (1.020 + 0.048 * th_sc)
                r_far  = r_ball * 0.938

                # Subtle lower-lid outer ciliary root shadow (fades out completely toward inner half!)
                lo_lash = _smoothstep(0.14, 0.42, open_env) * _smoothstep(-0.20, 0.65, u_ap) * (0.36 if is_fem else 0.24)
                c_wl  = waterline_col
                c_l1  = _mix_c(lid_col, lash_col, lo_lash)
                c_pt1 = lid_col
                c_cr  = _mix_c(lid_col, lo_fold_col, 0.65 * _smoothstep(0.08, 0.38, open_env))
                c_hd  = lid_col

            back_c = (sr * 0.84, sg * 0.82, sb * 0.80, 1.0)
            ring_pts = (
                (_sphere_pt(cx, cy, cz, r_in_b, ax, ay_edge), c_wl),
                (_sphere_pt(cx, cy, cz, r_wl,   ax, ay_wl),   c_wl),
                (_sphere_pt(cx, cy, cz, r_l1,   ax, ay_l1),   c_l1),
                (_sphere_pt(cx, cy, cz, r_pt1,  ax, ay_pt1),  c_pt1),
                (_sphere_pt(cx, cy, cz, r_pt2,  ax, ay_pt2),  lid_col),
                (_sphere_pt(cx, cy, cz, r_cr,   ax, ay_cr),   c_cr),
                (_sphere_pt(cx, cy, cz, r_hd,   ax, ay_hd),   c_hd),
                (_sphere_pt(cx, cy, cz, r_ob,   ax, ay_ob),   lid_col),
                (_sphere_pt(cx, cy, cz, r_far,  ax, ay_far),  lid_col),
                (_sphere_pt(cx, cy, cz, r_ball * 0.91, ax, ay_far), back_c),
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
            all_c.append(lid_col)
            cap_flip = flip_w ^ is_start
            for k in range(n_ring):
                kn = (k + 1) % n_ring
                if cap_flip:
                    all_t.append((c_id, r0 + k, r0 + kn))
                else:
                    all_t.append((c_id, r0 + kn, r0 + k))

    def _add_upper_lash_fringe(cx: float, cy: float, cz: float, sgn: float) -> None:
        """
        Appends a watertight, gracefully curved, organically tapered 3D upper eyelash fringe
        curling gently forward & upward off the upper ciliary margin (thicker toward the outer
        lateral third, creating authentic studio lash definition in front, 3/4, and 90-deg profile!).
        """
        n_ls = 20
        n_lr = 6
        l_starts: List[int] = []
        lash_len_max = r_ball * (0.165 if is_fem else (0.125 if sp.is_child else 0.115))
        lash_th_base = max(0.055, r_ball * (0.028 if is_fem else 0.022))

        for i in range(n_ls + 1):
            t_l = i / float(n_ls)
            u_ap = -0.68 + 1.62 * t_l  # inner-medial to outer lateral corner!
            u = u_ap * 0.86
            ax = sgn * (u * ang_x_max)
            ay_u_raw, ay_l_raw = _eval_palpebral_opening(u_ap, up_deg, lo_deg, sp.eye_tilt_rad)
            open_env = max(0.0, (ay_u_raw - ay_l_raw) / max(1e-4, math.radians(up_deg + lo_deg)))
            cornea_pad = 0.054 * _gauss(u_ap, 0.44)
            th_sc = 0.58 + 0.42 * (open_env ** 0.72)

            # Anchor root seamlessly inside the upper ciliary margin (`r_l1`)
            r_root = r_ball * (1.022 + cornea_pad + 0.058 * th_sc)
            ay_root = ay_u_raw + math.radians(1.6) * (0.55 + 0.45 * open_env)

            # Organic lash length envelope: shorter medially, fullest & subtly winged across lateral third!
            env_l = (math.sin(math.pi * t_l) ** 0.65) * (0.52 + 0.62 * _smoothstep(0.15, 0.78, t_l))
            l_len = lash_len_max * env_l
            l_th = lash_th_base * (0.35 + 0.65 * env_l)

            p_root = np.asarray(_sphere_pt(cx, cy, cz, r_root, ax, ay_root), dtype=np.float64)
            # Local outward normal & upward curl direction (`forward +Z`, gentle lateral fan, upward curl!)
            rad_dir = p_root - np.array([cx, cy, cz], dtype=np.float64)
            rad_dir /= max(1e-6, float(np.linalg.norm(rad_dir)))
            # Curl gently outward (`+rad_dir`), slightly upward (`+Y`), and slightly fanned laterally (`+sgn*X`)
            curl_dir = rad_dir * 0.84 + np.array([sgn * 0.22 * max(0.0, u_ap), 0.50 + 0.14 * max(0.0, u_ap), 0.18], dtype=np.float64)
            curl_dir /= max(1e-6, float(np.linalg.norm(curl_dir)))
            up_n = np.array([0.0, 1.0, 0.0], dtype=np.float64)
            up_n -= curl_dir * float(np.dot(up_n, curl_dir))
            up_n /= max(1e-6, float(np.linalg.norm(up_n)))

            p_mid = p_root + curl_dir * (l_len * 0.52) - up_n * (l_len * 0.06)
            p_tip = p_root + curl_dir * l_len + up_n * (l_len * 0.16)

            c_dark = lash_col
            c_tip = (lash_col[0] * 0.85, lash_col[1] * 0.85, lash_col[2] * 0.85, 1.0)
            ring_6 = (
                (p_root - up_n * (l_th * 0.85), c_dark),
                (p_mid  - up_n * (l_th * 0.45), c_dark),
                (p_tip,                         c_tip),
                (p_tip  + up_n * (l_th * 0.28), c_tip),
                (p_mid  + up_n * (l_th * 0.65), c_dark),
                (p_root + up_n * (l_th * 0.95), c_dark),
            )
            l_starts.append(len(all_v))
            for pt_v, col_v in ring_6:
                all_v.append((float(pt_v[0]), float(pt_v[1]), float(pt_v[2])))
                all_c.append(col_v)

        flip_l = sgn < 0.0
        for i in range(n_ls):
            ra, rb = l_starts[i], l_starts[i + 1]
            for k in range(n_lr):
                kn = (k + 1) % n_lr
                if flip_l:
                    all_t.append((ra + k, rb + kn, rb + k))
                    all_t.append((ra + k, ra + kn, rb + kn))
                else:
                    all_t.append((ra + k, rb + k, rb + kn))
                    all_t.append((ra + k, rb + kn, ra + kn))
        for end_i, is_start in ((0, True), (n_ls, False)):
            r0 = l_starts[end_i]
            ctr_p = np.mean(np.asarray(all_v[r0:r0 + n_lr], dtype=np.float64), axis=0)
            c_id = len(all_v)
            all_v.append((float(ctr_p[0]), float(ctr_p[1]), float(ctr_p[2])))
            all_c.append(lash_col)
            c_fl = flip_l ^ is_start
            for k in range(n_lr):
                kn = (k + 1) % n_lr
                if c_fl:
                    all_t.append((c_id, r0 + k, r0 + kn))
                else:
                    all_t.append((c_id, r0 + kn, r0 + k))

    for sgn in (-1.0, 1.0):
        cx = sgn * sp.eye_x
        _add_lid_shell(cx, sp.eye_y, sp.eye_cz, sgn, is_upper=True)
        _add_lid_shell(cx, sp.eye_y, sp.eye_cz, sgn, is_upper=False)
        _add_upper_lash_fringe(cx, sp.eye_y, sp.eye_cz, sgn)

    v_arr = np.asarray(all_v, dtype=np.float32)
    t_arr = np.asarray(all_t, dtype=np.uint32)
    n_arr = compute_normals_numba(v_arr, t_arr.astype(np.int32))
    c_arr = np.asarray(all_c, dtype=np.float32)
    return v_arr, n_arr, t_arr, c_arr


def _build_3d_eyeball_mesh(
    center: Tuple[float, float, float],
    radius: float,
    n_mer: int = 36,
    n_lat: int = 26,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Builds a closed watertight studio 3D eyeball mesh with optical pole along `+Z`:
      - True anatomical **3D Corneal Bulge** (`+0.052 * radius` smooth dome across `alpha < 24 deg`)
        so ModernGL clearcoat catches a real glistening specular highlight in 0, 3/4, and 88-deg profile!
      - Nonlinear optical-pole UV mapping (`_eyeball_alpha_to_r_uv`) allocating 6.5x more pixels to the
        iris & cornea while keeping the entire visible sclera smoothly mapped.
      - Keeps the entire visible cornea + sclera (`|ax| <= 62 deg`, `|ay| <= 29 deg`) a true spherical globe
        while tapering the non-visible posterior globe smoothly inward to `0.50 * radius` inside the bony orbit.
    """
    cx, cy, cz = center
    cornea_bulge_max = 0.052
    alpha_cornea = math.radians(24.5)

    verts: List[Tuple[float, float, float]] = [(cx, cy, cz + radius * (1.0 + cornea_bulge_max))]
    uvs: List[Tuple[float, float]] = [(0.5, 0.5)]

    ax_keep = math.radians(62.0)
    ay_keep = math.radians(29.0)
    for j in range(1, n_lat):
        # Denser front-hemisphere rings (`^1.32`) give silky smooth curvature across the corneal dome & limbus!
        alpha = math.pi * ((j / float(n_lat)) ** 1.32)
        sa, ca = math.sin(alpha), math.cos(alpha)
        r_uv = _eyeball_alpha_to_r_uv(alpha)
        # Smooth C2 corneal dome bulge (`+5.2%` radius at optical apex, tapering smoothly to 0 at limbus!)
        c_dome = cornea_bulge_max * ((1.0 - _smoothstep(0.0, alpha_cornea, alpha)) ** 1.15)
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
            r_eff = radius * (1.0 + c_dome - 0.50 * t_tuck)
            verts.append((cx + r_eff * nx, cy + r_eff * ny, cz + r_eff * nz))
            uvs.append((0.5 + r_uv * cb, 0.5 - r_uv * sb))

    back_pole = len(verts)
    verts.append((cx, cy, cz - radius * 0.50))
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

    v_arr = np.asarray(verts, dtype=np.float32)
    t_arr = np.asarray(tris, dtype=np.uint32)
    # Compute exact smooth surface normals capturing the true 3D corneal dome curvature for glistening clearcoat!
    n_arr = compute_normals_numba(v_arr, t_arr.astype(np.int32))
    return (
        v_arr,
        n_arr,
        np.asarray(uvs, dtype=np.float32),
        t_arr,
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
        np.linspace(-0.94, -0.56, 12, endpoint=False),
        np.linspace(-0.56, -0.34, 12, endpoint=False),
        np.linspace(-0.34, +0.08, 16, endpoint=False),
        np.linspace(+0.08, +0.92, 14),
    ])

    all_rings: List[List[int]] = []
    for v_lat in face_lats:
        r_ids: List[int] = []
        for phi_i in phi_vals:
            px, py, pz, ao_v = _eval_craniofacial_surface(phi_i, float(v_lat), sp, config)
            if float(v_lat) < -0.74:
                ao_v *= 1.0 - 0.032 * _smoothstep(-0.74, -0.94, float(v_lat))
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

    _cap_72gon(all_rings[0], upward=False, uv_c=(0.50, 0.90), ao_c=0.94)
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

    # 1. High-Budget Studio Portrait Skin Color Zones (Pixar/Disney Look-Dev — clean, living, luminous!)
    #    - Warm golden-ivory T-zone highlight (forehead center, nose bridge, chin center)
    #    - Bright rested under-eye luminosity (eliminates any tired eye shadows!)
    #    - Living rosy subsurface blood-flow warmth across cheekbones, nose tip & ear helix
    skin_hi_rgb = (
        min(255, int(skin_rgb[0] * 1.06 + 12)),
        min(255, int(skin_rgb[1] * 1.05 + 10)),
        min(255, int(skin_rgb[2] * 1.04 + 8)),
    )
    # 1a. Luminous forehead center & chin studio highlight
    for (hx_w, hy_w, hr_f, ha_v) in (
        (0.0, sp.brow_y + sp.ry * 0.34, 0.088, 22),
        (0.0, sp.chin_y + sp.ry * 0.18, 0.038, 18),
    ):
        hx, hy = _face_xy_to_uv_px(hx_w, hy_w)
        hr_px = S * hr_f
        hg = skia.GradientShader.MakeRadial(
            center=skia.Point(hx, hy), radius=hr_px,
            colors=[skia.ColorSetARGB(ha_v, *skin_hi_rgb), skia.ColorSetARGB(0, *skin_hi_rgb)],
            positions=[0.0, 1.0],
        )
        canvas.drawCircle(hx, hy, hr_px, skia.Paint(Shader=hg, AntiAlias=True))

    # 1b. Clean rested under-eye brightening + living rosy cheek warmth
    blush_int = float(getattr(cfg, "blush_intensity", 0.0) if cfg else 0.0)
    blush_raw = getattr(cfg, "blush_color", None) if cfg else None
    blush_rgb = (
        (clamp_u8(blush_raw[0]), clamp_u8(blush_raw[1]), clamp_u8(blush_raw[2]))
        if blush_raw is not None
        else (min(255, int(skin_rgb[0] * 0.99 + 22)), max(0, int(skin_rgb[1] * 0.77)), max(0, int(skin_rgb[2] * 0.74)))
    )
    blush_a = int(round((18 + 44 * max(0.0, min(1.0, blush_int)))))
    for sgn in (-1.0, 1.0):
        # Rested tear-trough / under-eye brightness
        ux_e, uy_e = _face_xy_to_uv_px(sgn * sp.eye_x, sp.eye_y - sp.eye_open_ry * 2.15)
        ur_px = S * 0.036
        ug = skia.GradientShader.MakeRadial(
            center=skia.Point(ux_e, uy_e), radius=ur_px,
            colors=[skia.ColorSetARGB(20, *skin_hi_rgb), skia.ColorSetARGB(0, *skin_hi_rgb)],
            positions=[0.0, 1.0],
        )
        canvas.drawCircle(ux_e, uy_e, ur_px, skia.Paint(Shader=ug, AntiAlias=True))

        # Soft living mid-face cheek warmth
        bx, by = _face_xy_to_uv_px(sgn * sp.rx * 0.52, sp.eye_y - sp.ry * 0.24)
        br = S * 0.072
        bg = skia.GradientShader.MakeRadial(
            center=skia.Point(bx, by), radius=br,
            colors=[skia.ColorSetARGB(blush_a, *blush_rgb), skia.ColorSetARGB(0, *blush_rgb)],
            positions=[0.0, 1.0],
        )
        canvas.drawCircle(bx, by, br, skia.Paint(Shader=bg, AntiAlias=True))

    # 2. Clean Studio Nose Albedo: soft tip warmth, delicate dorsal highlight & clean recessed underside nostrils
    #    (ZERO dark alar smudge lines — let smooth 3D sculpted nose planes catch studio light naturally!)
    nx, ny = _face_xy_to_uv_px(0.0, sp.nose_tip_y)
    nr_warm = S * 0.024
    ng = skia.GradientShader.MakeRadial(
        center=skia.Point(nx, ny), radius=nr_warm,
        colors=[skia.ColorSetARGB(16, *blush_rgb), skia.ColorSetARGB(0, *blush_rgb)],
        positions=[0.0, 1.0],
    )
    canvas.drawCircle(nx, ny, nr_warm, skia.Paint(Shader=ng, AntiAlias=True))

    y_nas_u = sp.eye_y + sp.ry * 0.045
    bx0, by0 = _face_xy_to_uv_px(0.0, y_nas_u - (y_nas_u - sp.nose_tip_y) * 0.14)
    bx1, by1 = _face_xy_to_uv_px(0.0, sp.nose_tip_y + (y_nas_u - sp.nose_tip_y) * 0.04)
    canvas.drawLine(
        bx0, by0, bx1, by1,
        skia.Paint(
            Color=skia.ColorSetARGB(38, *skin_hi_rgb),
            Style=skia.Paint.kStroke_Style,
            StrokeWidth=max(2.0, S * 0.0072),
            StrokeCap=skia.Paint.kRound_Cap,
            MaskFilter=skia.MaskFilter.MakeBlur(skia.kNormal_BlurStyle, 3.0),
            AntiAlias=True,
        ),
    )

    # Clean, delicate underside teardrop nostril slits strictly tucked in the inferior nasal base
    nos_sh = shade_rgb(skin_rgb, 0.46)
    nose_h_u = max(1e-4, y_nas_u - sp.nose_tip_y)
    for sgn in (-1.0, 1.0):
        nsx, nsy = _face_xy_to_uv_px(sgn * sp.nose_w * 0.42, sp.nose_base_y + nose_h_u * 0.042)
        canvas.save()
        canvas.translate(nsx, nsy)
        canvas.rotate(14.0 if sgn > 0.0 else -14.0)
        canvas.drawOval(
            skia.Rect.MakeXYWH(-S * 0.0050, -S * 0.0018, S * 0.0100, S * 0.0036),
            skia.Paint(Color=skia.ColorSetARGB(96, *nos_sh), MaskFilter=skia.MaskFilter.MakeBlur(skia.kNormal_BlurStyle, 1.1), AntiAlias=True),
        )
        canvas.restore()

    # 3. Studio Sculpted M-Shaped Cupid's-Bow Lips (soft satin vermilion fade, ZERO dark corner smudges!)
    up_lip_rgb, part_rgb, lo_lip_rgb = _lip_palette((180, 95, 92), cfg)
    up_lip_sh = shade_rgb(up_lip_rgb, 0.95)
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
        y_up = y_mid + sp.ry * 0.064 * sp.lip_full * env * cupid
        y_lo = y_mid - sp.ry * 0.082 * sp.lip_full * env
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
            Color=skia.ColorSetARGB(195, *up_lip_sh),
            MaskFilter=skia.MaskFilter.MakeBlur(skia.kNormal_BlurStyle, 1.8),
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
            Color=skia.ColorSetARGB(188, *lo_lip_rgb),
            MaskFilter=skia.MaskFilter.MakeBlur(skia.kNormal_BlurStyle, 1.9),
            AntiAlias=True,
        ),
    )

    # Soft moist satin sheen across center lower lip pillow + delicate Cupid's bow philtral ridge highlight!
    sh_x, sh_y = _face_xy_to_uv_px(0.0, sp.mouth_y - sp.ry * 0.036 * sp.lip_full)
    lip_hi = (min(255, int(lo_lip_rgb[0] * 1.18 + 24)), min(255, int(lo_lip_rgb[1] * 1.16 + 22)), min(255, int(lo_lip_rgb[2] * 1.14 + 20)))
    canvas.drawOval(
        skia.Rect.MakeXYWH(sh_x - S * 0.022, sh_y - S * 0.0046, S * 0.044, S * 0.0092),
        skia.Paint(Color=skia.ColorSetARGB(72, *lip_hi), MaskFilter=skia.MaskFilter.MakeBlur(skia.kNormal_BlurStyle, 2.2), AntiAlias=True),
    )
    cb_x, cb_y = _face_xy_to_uv_px(0.0, sp.mouth_y + sp.ry * 0.068 * sp.lip_full)
    canvas.drawOval(
        skia.Rect.MakeXYWH(cb_x - S * 0.016, cb_y - S * 0.0025, S * 0.032, S * 0.0050),
        skia.Paint(Color=skia.ColorSetARGB(34, *skin_hi_rgb), MaskFilter=skia.MaskFilter.MakeBlur(skia.kNormal_BlurStyle, 1.8), AntiAlias=True),
    )

    # Delicate natural lip parting line fading cleanly toward corners (ZERO dark corner dot smudges!)
    part_g = skia.GradientShader.MakeLinear(
        points=[skia.Point(*mid_ln[0]), skia.Point(*mid_ln[-1])],
        colors=[
            skia.ColorSetARGB(45, *part_rgb),
            skia.ColorSetARGB(148, *part_rgb),
            skia.ColorSetARGB(158, *part_rgb),
            skia.ColorSetARGB(148, *part_rgb),
            skia.ColorSetARGB(45, *part_rgb),
        ],
        positions=[0.0, 0.16, 0.50, 0.84, 1.0],
    )
    p_part = skia.Path()
    p_part.moveTo(*mid_ln[0])
    for pt in mid_ln[1:]:
        p_part.lineTo(*pt)
    canvas.drawPath(
        p_part,
        skia.Paint(
            Shader=part_g,
            Style=skia.Paint.kStroke_Style,
            StrokeWidth=max(1.2, S * 0.0018),
            StrokeCap=skia.Paint.kRound_Cap,
            MaskFilter=skia.MaskFilter.MakeBlur(skia.kNormal_BlurStyle, 0.7),
            AntiAlias=True,
        ),
    )

    # 3b. Whisper-soft brow follicle bed on forehead skin directly beneath 3D eyebrows (zero dark halo!)
    hair_rgb = cfg.get_hair_rgb() if (cfg is not None and hasattr(cfg, "get_hair_rgb")) else (60, 40, 25)
    brow_bed_rgb = (
        clamp_u8(int(hair_rgb[0] * 0.65 + skin_rgb[0] * 0.35)),
        clamp_u8(int(hair_rgb[1] * 0.65 + skin_rgb[1] * 0.35)),
        clamp_u8(int(hair_rgb[2] * 0.65 + skin_rgb[2] * 0.35)),
    )
    for sgn in (-1.0, 1.0):
        b_top: List[Tuple[float, float]] = []
        b_bot: List[Tuple[float, float]] = []
        for k in range(25):
            t_b = k / 24.0
            xa_b, yc_b, hh_b, _ = _eval_eyebrow_profile_2d(t_b, sp, cfg)
            b_top.append(_face_xy_to_uv_px(sgn * xa_b, yc_b + hh_b * 1.05))
            b_bot.append(_face_xy_to_uv_px(sgn * xa_b, yc_b - hh_b * 1.05))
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
                Color=skia.ColorSetARGB(34, *brow_bed_rgb),
                MaskFilter=skia.MaskFilter.MakeBlur(skia.kNormal_BlurStyle, 4.2),
                AntiAlias=True,
            ),
        )

    # 4. Warm Sunlit Studio Ear Shading aligned 1:1 with `(du, dv)` pinna UV islands (clean translucent cartilage, zero dark holes!)
    ear_cav = shade_rgb(skin_rgb, 0.82)
    ear_deep = shade_rgb(skin_rgb, 0.64)
    ear_hi = skin_hi_rgb
    uv_rad_px = 0.045 * S
    for ux_e in (0.14 * S, 0.86 * S):
        uy_e = 0.945 * S

        def _euv(du_e: float, dv_e: float) -> Tuple[float, float]:
            return (ux_e + du_e * uv_rad_px, uy_e - dv_e * uv_rad_px)

        # 4a. Gentle warm concha bowl shadow (`du=+0.16, dv=-0.06`)
        cx_c, cy_c = _euv(0.16, -0.06)
        r_c = 0.36 * uv_rad_px
        cg = skia.GradientShader.MakeRadial(
            center=skia.Point(cx_c, cy_c), radius=r_c,
            colors=[skia.ColorSetARGB(68, *ear_cav), skia.ColorSetARGB(0, *ear_cav)],
            positions=[0.0, 1.0],
        )
        canvas.drawCircle(cx_c, cy_c, r_c, skia.Paint(Shader=cg, AntiAlias=True))

        # 4b. Soft recessed external acoustic meatus shadow behind tragus (`du=+0.34, dv=-0.15`)
        mx_c, my_c = _euv(0.34, -0.15)
        r_m = 0.19 * uv_rad_px
        mg = skia.GradientShader.MakeRadial(
            center=skia.Point(mx_c, my_c), radius=r_m,
            colors=[skia.ColorSetARGB(88, *ear_deep), skia.ColorSetARGB(0, *ear_deep)],
            positions=[0.0, 1.0],
        )
        canvas.drawCircle(mx_c, my_c, r_m, skia.Paint(Shader=mg, AntiAlias=True))

        # 4c. Subtle triangular fossa (`du=+0.06, dv=+0.56`) & intertragic notch (`du=+0.34, dv=-0.43`)
        for (du_s, dv_s, rad_s, alp_s) in ((0.06, 0.56, 0.21, 50), (0.34, -0.43, 0.14, 42)):
            sx_s, sy_s = _euv(du_s, dv_s)
            rs_px = rad_s * uv_rad_px
            sg_p = skia.GradientShader.MakeRadial(
                center=skia.Point(sx_s, sy_s), radius=rs_px,
                colors=[skia.ColorSetARGB(alp_s, *ear_cav), skia.ColorSetARGB(0, *ear_cav)],
                positions=[0.0, 1.0],
            )
            canvas.drawCircle(sx_s, sy_s, rs_px, skia.Paint(Shader=sg_p, AntiAlias=True))

        # 4d. Soft scaphoid fossa channel curving smoothly inside the outer helix rim
        p_sc = skia.Path()
        for k_s in range(15):
            a_s = math.radians(78.0 + 132.0 * (k_s / 14.0))
            px_s, py_s = _euv(0.68 * math.cos(a_s), 0.68 * math.sin(a_s))
            if k_s == 0:
                p_sc.moveTo(px_s, py_s)
            else:
                p_sc.lineTo(px_s, py_s)
        canvas.drawPath(
            p_sc,
            skia.Paint(
                Color=skia.ColorSetARGB(44, *ear_cav),
                Style=skia.Paint.kStroke_Style,
                StrokeWidth=max(1.8, 0.13 * uv_rad_px),
                StrokeCap=skia.Paint.kRound_Cap,
                MaskFilter=skia.MaskFilter.MakeBlur(skia.kNormal_BlurStyle, 2.4),
                AntiAlias=True,
            ),
        )

        # 4e. Warm sunlit translucency along outer helix & tragus
        tx_h, ty_h = _euv(0.66, -0.17)
        canvas.drawCircle(
            tx_h, ty_h, 0.16 * uv_rad_px,
            skia.Paint(Color=skia.ColorSetARGB(42, *ear_hi), MaskFilter=skia.MaskFilter.MakeBlur(skia.kNormal_BlurStyle, 2.2), AntiAlias=True),
        )


def draw_eyeball_3d_atlas(atlas: Surface, cfg: Any) -> None:
    """
    Bakes a high-resolution studio-grade 512x512 optical-pole 3D eyeball texture synced 1:1 with
    `_eyeball_alpha_to_r_uv()` (~150 px iris diameter!):
      - Natural warm porcelain-ivory sclera with subtle peripheral conjunctival warmth & delicate corner blush.
      - Softly feathered dark limbal ring, multi-layered radial iris stroma fibers (96 trabeculae),
        organic scalloped collarette & peripupillary amber ring, delicate crypts, and lower corneal caustic glow.
      - Curved upper-eyelid ambient cast shadow + crisp studio softbox catchlight & secondary bounce glint.
    """
    canvas = atlas.canvas
    S = float(_EYE_ATLAS_SIZE)
    cx = cy = 0.5 * S

    is_child = (getattr(cfg, "character_id", "") == "child") or (
        getattr(cfg, "body_type", None) is not None and str(getattr(cfg.body_type, "value", "")).lower() == "child"
    )

    # 1. Natural porcelain-ivory sclera (never sterile #FFFFFF, gently warming toward outer canthal corners!)
    scl_grad = skia.GradientShader.MakeRadial(
        center=skia.Point(cx, cy), radius=0.49 * S,
        colors=[
            skia.ColorSetARGB(255, 250, 249, 247),
            skia.ColorSetARGB(255, 246, 244, 242),
            skia.ColorSetARGB(255, 238, 229, 228),
            skia.ColorSetARGB(255, 218, 192, 190),
        ],
        positions=[0.0, 0.44, 0.68, 1.0],
    )
    canvas.drawRect(skia.Rect(0.0, 0.0, S, S), skia.Paint(Shader=scl_grad, AntiAlias=True))

    # Ultra-subtle peripheral conjunctival warmth far out near medial/lateral corners (`alpha > 42 deg`)
    vein_col = (205, 138, 135)
    vein_p = skia.Paint(
        Color=skia.ColorSetARGB(22, *vein_col),
        Style=skia.Paint.kStroke_Style,
        StrokeWidth=1.0,
        MaskFilter=skia.MaskFilter.MakeBlur(skia.kNormal_BlurStyle, 0.9),
        AntiAlias=True,
    )
    r_sc_in = _eyeball_alpha_to_r_uv(math.radians(40.0)) * S
    r_sc_out = _eyeball_alpha_to_r_uv(math.radians(66.0)) * S
    for side_a in (0.0, math.pi):
        for k_v in (-2, -1, 0, 1, 2):
            a0 = side_a + math.radians(k_v * 11.5)
            a1 = a0 + math.radians(4.0 * math.sin(k_v * 1.7 + side_a))
            canvas.drawLine(
                cx + math.cos(a0) * r_sc_out, cy + math.sin(a0) * r_sc_out,
                cx + math.cos(a1) * r_sc_in,  cy + math.sin(a1) * r_sc_in,
                vein_p,
            )

    # 2. Exact ophthalmological iris & pupil radii synced 1:1 with `_eyeball_alpha_to_r_uv()`
    raw_ec = getattr(cfg, "eye_color", None) if cfg else None
    iris_rgb = (
        (clamp_u8(raw_ec[0]), clamp_u8(raw_ec[1]), clamp_u8(raw_ec[2]))
        if raw_ec is not None else (78, 55, 38)
    )
    iris_hi = (
        min(255, int(iris_rgb[0] * 1.50 + 28)),
        min(255, int(iris_rgb[1] * 1.46 + 24)),
        min(255, int(iris_rgb[2] * 1.38 + 18)),
    )
    iris_warm = (
        min(255, int(iris_rgb[0] * 1.35 + 36)),
        min(255, int(iris_rgb[1] * 1.18 + 20)),
        min(255, int(iris_rgb[2] * 0.92 + 8)),
    )
    iris_dark = shade_rgb(iris_rgb, 0.34)
    iris_limbus = shade_rgb(iris_rgb, 0.24)
    p_mul = max(0.70, min(1.35, float(getattr(cfg, "pupil_size", 1.0) if cfg else 1.0)))

    alpha_iris_rad = math.radians(24.4 if is_child else 21.8)
    r_iris = _eyeball_alpha_to_r_uv(alpha_iris_rad) * S
    r_pupil = _eyeball_alpha_to_r_uv(alpha_iris_rad * 0.32 * p_mul) * S

    # Softly feathered corneal limbal transition halo (`1.04 * r_iris`) so iris blends organically into sclera!
    lim_halo = skia.GradientShader.MakeRadial(
        center=skia.Point(cx, cy), radius=r_iris * 1.07,
        colors=[
            skia.ColorSetARGB(255, *iris_limbus),
            skia.ColorSetARGB(220, *iris_limbus),
            skia.ColorSetARGB(0, *iris_limbus),
        ],
        positions=[0.84, 0.94, 1.0],
    )
    canvas.drawCircle(cx, cy, r_iris * 1.07, skia.Paint(Shader=lim_halo, AntiAlias=True))

    # Rich multi-zone iris base gradient (deep limbal border -> luminous mid-stroma -> warm collarette!)
    ir_grad = skia.GradientShader.MakeRadial(
        center=skia.Point(cx, cy), radius=r_iris,
        colors=[
            skia.ColorSetARGB(255, *iris_warm),
            skia.ColorSetARGB(255, *iris_hi),
            skia.ColorSetARGB(255, *iris_rgb),
            skia.ColorSetARGB(255, *iris_dark),
            skia.ColorSetARGB(255, *iris_limbus),
        ],
        positions=[0.0, 0.44, 0.68, 0.87, 1.0],
    )
    canvas.drawCircle(cx, cy, r_iris, skia.Paint(Shader=ir_grad, AntiAlias=True))

    # 3. High-detail 96-fiber radial iris stroma trabeculae + delicate dark crypts
    fib_hi = skia.Paint(Color=skia.ColorSetARGB(58, *iris_hi), Style=skia.Paint.kStroke_Style, StrokeWidth=1.15, AntiAlias=True)
    fib_dk = skia.Paint(Color=skia.ColorSetARGB(46, *iris_dark), Style=skia.Paint.kStroke_Style, StrokeWidth=1.10, AntiAlias=True)
    for k in range(96):
        ang = 2.0 * math.pi * k / 96.0
        ca, sa = math.cos(ang), math.sin(ang)
        r0_f = r_pupil * (1.06 + 0.14 * ((k * 7) % 5) / 4.0)
        r1_f = r_iris * (0.78 + 0.14 * ((k * 11) % 5) / 4.0)
        p_use = fib_hi if (k % 2 == 0) else fib_dk
        canvas.drawLine(cx + ca * r0_f, cy + sa * r0_f, cx + ca * r1_f, cy + sa * r1_f, p_use)

    # Organic scalloped iris collarette ring (`~0.50 * r_iris`)
    col_p = skia.Path()
    for k in range(48):
        ang = 2.0 * math.pi * k / 48.0
        rr = r_iris * (0.48 + 0.045 * math.sin(ang * 9.0 + 0.4) + 0.025 * math.cos(ang * 15.0))
        px_c, py_c = cx + math.cos(ang) * rr, cy + math.sin(ang) * rr
        if k == 0:
            col_p.moveTo(px_c, py_c)
        else:
            col_p.lineTo(px_c, py_c)
    col_p.close()
    canvas.drawPath(
        col_p,
        skia.Paint(
            Color=skia.ColorSetARGB(62, *iris_warm),
            Style=skia.Paint.kStroke_Style,
            StrokeWidth=2.0,
            MaskFilter=skia.MaskFilter.MakeBlur(skia.kNormal_BlurStyle, 1.4),
            AntiAlias=True,
        ),
    )

    # 4. Corneal caustic internal refraction glow (bright luminous crescent on lower-right iris opposite key light!)
    caustic_g = skia.GradientShader.MakeRadial(
        center=skia.Point(cx + r_iris * 0.14, cy + r_iris * 0.38), radius=r_iris * 0.56,
        colors=[skia.ColorSetARGB(108, *iris_hi), skia.ColorSetARGB(36, *iris_warm), skia.ColorSetARGB(0, *iris_hi)],
        positions=[0.0, 0.55, 1.0],
    )
    canvas.drawCircle(cx + r_iris * 0.14, cy + r_iris * 0.38, r_iris * 0.56, skia.Paint(Shader=caustic_g, AntiAlias=True))

    # 5. Deep jet-black pupil with subtly feathered pupillary border
    canvas.drawCircle(
        cx, cy, r_pupil * 1.06,
        skia.Paint(Color=skia.ColorSetARGB(195, 12, 10, 12), MaskFilter=skia.MaskFilter.MakeBlur(skia.kNormal_BlurStyle, 1.2), AntiAlias=True),
    )
    canvas.drawCircle(cx, cy, r_pupil, skia.Paint(Color=skia.ColorSetARGB(255, 8, 9, 13), AntiAlias=True))

    # 6. Soft curved upper-eyelid ambient occlusion cast across upper sclera & upper iris dome!
    lid_sh = skia.GradientShader.MakeLinear(
        points=[skia.Point(cx, cy - r_iris * 1.30), skia.Point(cx, cy - r_iris * 0.25)],
        colors=[
            skia.ColorSetARGB(92, 30, 24, 32),
            skia.ColorSetARGB(42, 30, 24, 32),
            skia.ColorSetARGB(0, 30, 24, 32),
        ],
        positions=[0.0, 0.48, 1.0],
    )
    canvas.drawRect(skia.Rect(0.0, 0.0, S, cy), skia.Paint(Shader=lid_sh, AntiAlias=True))

    # 7. Crisp studio softbox primary corneal catchlight (tilted rounded window reflection, off-pupil!) + subtle secondary bounce
    canvas.save()
    canvas.translate(cx - r_iris * 0.36, cy - r_iris * 0.34)
    canvas.rotate(-22.0)
    canvas.drawRoundRect(
        skia.Rect.MakeXYWH(-r_iris * 0.18, -r_iris * 0.13, r_iris * 0.36, r_iris * 0.26),
        r_iris * 0.08, r_iris * 0.08,
        skia.Paint(Color=skia.ColorSetARGB(242, 255, 255, 255), MaskFilter=skia.MaskFilter.MakeBlur(skia.kNormal_BlurStyle, 0.7), AntiAlias=True),
    )
    canvas.restore()
    canvas.drawCircle(
        cx + r_iris * 0.32, cy + r_iris * 0.34, r_iris * 0.068,
        skia.Paint(Color=skia.ColorSetARGB(155, 255, 252, 248), MaskFilter=skia.MaskFilter.MakeBlur(skia.kNormal_BlurStyle, 0.6), AntiAlias=True),
    )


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
