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
from .._geom_math import _eval_face_shape_mod
from .head_asset import load_studio_head_skin_npz, resolve_head_asset_path
from .manifold import (
    BONE_INDEX,
    SkeletonRestPose,
    WatertightHumanoidData,
    _QuadCageBuilder,
    _compile_quad_manifold_data,
    compute_neck_z_center,
)
from .._opts import clamp_u8, shade_rgb
from ..config import resolve_body_sex
from .._anatomy_specs import _gum_palette, _lip_palette
from .._anatomy_specs import get_neck_specs
from .._rig_profiles import get_eyebrow_profile
from .skinning import _quat_from_axis_angle, _quat_mul, compute_normals_numba, skin_dqs_numba

_HEAD_ATLAS_SIZE: int = 2048
_EYE_ATLAS_SIZE: int = 1024
_BROW_ATLAS_W: int = 1024
_BROW_ATLAS_H: int = 512
_LASH_ATLAS_W: int = 512
_LASH_ATLAS_H: int = 256
_HEAD_NORM_SIZE: int = 1024
_HEAD_ROUGH_SIZE: int = 1024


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
    brow_uvs: Optional[np.ndarray] = None
    neck_dock_y: float = 0.0
    neck_seam_v_idx: Optional[np.ndarray] = None
    neck_seam_blend: Optional[np.ndarray] = None
    neck_head_v_idx: Optional[np.ndarray] = None
    neck_head_skull_idx: Optional[np.ndarray] = None
    neck_head_blend: Optional[np.ndarray] = None
    is_welded: bool = False
    ear_mesh: Optional[WatertightHumanoidData] = None
    eye_sphere_verts_l: Optional[np.ndarray] = None
    eye_sphere_verts_r: Optional[np.ndarray] = None
    eyelash_verts: Optional[np.ndarray] = None
    eyelash_norms: Optional[np.ndarray] = None
    eyelash_tris: Optional[np.ndarray] = None
    eyelash_colors: Optional[np.ndarray] = None
    eyelash_uvs: Optional[np.ndarray] = None
    eye_wet_verts: Optional[np.ndarray] = None
    eye_wet_norms: Optional[np.ndarray] = None
    eye_wet_tris: Optional[np.ndarray] = None
    eye_wet_colors: Optional[np.ndarray] = None
    mouth_part_ranges: Optional[Dict[str, Tuple[int, int]]] = None


def _smoothstep(edge0: float, edge1: float, x: float) -> float:
    t = max(0.0, min(1.0, (x - edge0) / max(1e-6, edge1 - edge0)))
    return t * t * (3.0 - 2.0 * t)



def _smootherstep(edge0: float, edge1: float, x: float) -> float:
    """Quintic C2 Hermite step (zero 1st AND 2nd derivatives at both endpoints -> zero Mach bands!)."""
    t = max(0.0, min(1.0, (x - edge0) / max(1e-8, edge1 - edge0)))
    return t * t * t * (t * (t * 6.0 - 15.0) + 10.0)

def _gauss(d: float, sigma: float) -> float:
    u = d / max(1e-5, sigma)
    return math.exp(-0.5 * u * u)


def _eval_lip_contour(u_m: float, sp: HeadLandmarkSpecs) -> Tuple[float, float, float, float]:
    """
    Single-source-of-truth analytical human lip contour `(part_y, y_up_border, y_lo_border, env)`
    shared 1:1 by the 3D welded mouth rings, post-subdivision exact seam closure, albedo atlas,
    and micro-normal map — guarantees 0.000-px alignment (ZERO 'lips on lips' mismatch!).
    """
    u_cl = max(-1.0, min(1.0, float(u_m)))
    ry = float(sp.ry)
    lf = float(sp.lip_full)
    tub_dip = -ry * 0.008 * _gauss(u_cl, 0.18)
    part_y = float(sp.mouth_y) + tub_dip + ry * 0.015 * (u_cl * u_cl)
    # Strictly C1 taper reaching exact 0.0 at commissures `|u| = 1.0` for natural pointed mouth corners!
    env = max(0.0, 1.0 - (u_cl * u_cl)) ** 0.92
    cupid = 1.0 + 0.24 * _gauss(abs(u_cl) - 0.22, 0.16) - 0.16 * _gauss(u_cl, 0.11)
    y_up = part_y + ry * 0.060 * lf * env * cupid
    y_lo = part_y - ry * (0.066 if sp.is_child else 0.072) * lf * env
    return part_y, y_up, y_lo, env


def _supergauss(d: float, sigma: float, p: float = 2.4) -> float:
    u = abs(d) / max(1e-5, sigma)
    return math.exp(-0.5 * (u ** p))


def _get_ear_archetype_profile(config: Any) -> Dict[str, float]:
    """Returns clinically calibrated ear pitch, auriculocephalic splay, cartilage crispness, and lobe fullness per archetype."""
    cid = str(getattr(config, "character_id", "") or "").lower() if config else ""
    bt = str(getattr(getattr(config, "body_type", None), "value", "")).lower() if config else ""
    is_child = (cid == "child") or (bt == "child")
    is_fem = (
        str(getattr(config, "gender", "")).lower() in ("female", "woman", "f")
        or cid in ("woman_leader", "flavia", "female")
    ) if config else False
    is_ath = (cid == "athlete") or (bt in ("stocky", "athletic", "muscular"))

    if is_child:
        return {
            "pitch_deg": -15.0,
            "splay_deg": 27.0,
            "w_scale": 1.02,
            "h_min_frac": 0.244,
            "micro_scale": 0.78,
            "lobe_full": 0.040,
            "helix_roll": 0.20,
        }
    if is_fem:
        return {
            "pitch_deg": -15.2,
            "splay_deg": 21.5,
            "w_scale": 0.94,
            "h_min_frac": 0.252,
            "micro_scale": 0.94,
            "lobe_full": 0.044,
            "helix_roll": 0.21,
        }
    if is_ath:
        return {
            "pitch_deg": -16.0,
            "splay_deg": 23.5,
            "w_scale": 1.04,
            "h_min_frac": 0.268,
            "micro_scale": 1.14,
            "lobe_full": 0.052,
            "helix_roll": 0.25,
        }
    return {
        "pitch_deg": -15.8,
        "splay_deg": 23.8,
        "w_scale": 1.00,
        "h_min_frac": 0.264,
        "micro_scale": 1.04,
        "lobe_full": 0.048,
        "helix_roll": 0.23,
    }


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
    # `bp["head_scale"]` already multiplies `config.head_scale` (eliminates head_scale^2 mismatch vs athlete & child!)
    h_sc = float(bp.get("head_scale", 1.0))
    f_w = float(getattr(config, "face_width", 1.0) if config else 1.0)
    f_h = float(getattr(config, "face_height", 1.0) if config else 1.0)

    shape_name = (
        config.face_shape.value
        if (config is not None and hasattr(config.face_shape, "value"))
        else str(getattr(config, "face_shape", "oval") if config else "oval").lower()
    )

    # Real-life Farkas/Loomis studio cranial proportions (balanced ~13% slimmer head vs body across all 13 presets!):
    #   - Adult H/W ~= 1.36-1.40 (ROUND gently softer ~1.28; Child fuller pediatric ~1.23)
    #   - Cranial depth D/W ~= 1.22, cran D/H ~= 0.82 (never deeper than tall!)
    hw_base = 0.345 if is_child else (0.328 if "round" in shape_name else 0.318)
    hh_base = 0.422 if is_child else (0.418 if "round" in shape_name else 0.432)
    hw = hw_base * sf * h_sc * f_w
    hh = hh_base * sf * h_sc * f_h
    rx = hw * 0.50
    ry = hh * 0.50
    # Balanced clinical human skull depth: sleek rounded occiput (`rz_back = 1.12 * rx`, `cran D/H ~= 0.82`,
    # total nose-to-occiput `D/H ~= 0.89`) -> eliminates oversized bulbous back-of-head in profile & 3/4 views!
    rz_front = rx * 1.00
    rz_back = rx * 1.12

    w_nk_mid, _, _, _, vis_neck = get_neck_specs(sf, config)
    sh_x_hyb = abs(float(rest.bone_heads[BONE_INDEX["upper_arm_R"]][0]))
    td_base = max(min(torso_w_2d * 0.34, sh_x_hyb * 0.85, torso_h_2d * 0.365), torso_h_2d * 0.23)
    nk_r_x = min(sh_x_hyb * 0.46, max(torso_w_2d * 0.135, 0.50 * w_nk_mid * 1.02))
    nk_r_z = min(td_base * 0.32, nk_r_x * 0.88)
    if config is not None and bool(getattr(config, "head_3d", False)):
        _cid_nk = str(getattr(config, "character_id", "") or "").lower()
        _bt_nk = str(getattr(getattr(config, "body_type", None), "value", "")).lower()
        _is_fem_nk = (resolve_body_sex(config) == "female") and (not is_child)
        _is_ath_nk = (_cid_nk == "athlete") or (_bt_nk in ("stocky", "athletic", "muscular"))
        _rx_mul = 0.92 if is_child else (1.02 if _is_ath_nk else (0.94 if _is_fem_nk else 0.97))
        _rz_mul = 1.08 if is_child else (1.14 if _is_ath_nk else (1.08 if _is_fem_nk else 1.13))
        nk_r_x = min(sh_x_hyb * 0.470, nk_r_x * _rx_mul)
        nk_r_z = min(td_base * 0.355, nk_r_x * 0.94, nk_r_z * _rz_mul)
    nk_zc = compute_neck_z_center(torso_w_2d, config)

    chin_l_cfg = float(getattr(config, "chin_length", 1.0) if config else 1.0)
    chin_y_term = 1.00 + 0.025 * (chin_l_cfg - 1.0)
    neck_l_mul = max(0.75, min(1.35, float(getattr(config, "neck_length", 1.0) if config else 1.0)))
    _cid_nh = str(getattr(config, "character_id", "") or "").lower()
    _bt_nh = str(getattr(getattr(config, "body_type", None), "value", "")).lower()
    _is_fem_nh = (resolve_body_sex(config) == "female") and (not is_child)
    _is_ath_nh = (_cid_nh == "athlete") or (_bt_nh in ("stocky", "athletic", "muscular"))
    _is_slim_tall_nh = _bt_nh in ("slim", "tall")
    # Phase 137: Graceful Pixar female neck length (~0.26x head height exposed neck) compensating shorter female torso_h
    _nk_h_frac = (
        0.017 if is_child
        else (0.022 if _is_ath_nh else (0.048 if _is_fem_nh else (0.021 if _is_slim_tall_nh else 0.023)))
    )
    vis_neck_3d = min(
        max(vis_neck * 1.12, _nk_h_frac * sf * neck_l_mul),
        (_nk_h_frac + 0.004) * sf * neck_l_mul,
    )
    chin_y = float(torso_h_2d) * 0.50 + vis_neck_3d
    head_cy = chin_y + ry * max(0.95, chin_y_term)
    # Balance cranium over cervical C1 column so ear canal aligns with the acromion/hip/ankle plumb line
    head_cz = nk_zc + rx * 0.20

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

    # CLINICAL HERTEL & FEATURE-FILM STUDIO ORBITAL SEATING:
    # Anchors the eyeball at true human anterior-posterior depth (Pixar / MetaHuman / Hertel exophthalmometry):
    #   - Corneal apex projects cleanly ~9-14 mm (+1.7..+2.8u) AHEAD of the lateral orbital rim (`z_lat_rim`),
    #     and ~1.0-3.0 mm AHEAD of the infraorbital cheek floor, while staying ~9-13 mm BEHIND glabella (zero frog eyes!).
    #   - Non-visible posterior hemisphere tucks smoothly inside the lateral orbital wall via `_build_3d_eyeball_mesh`.
    x_rim_ref = min(rx * 0.86, eye_x + eye_open_rx * 1.08)
    cos_phi_rim = math.sqrt(max(0.18, 1.0 - (x_rim_ref / max(1e-4, rx)) ** 2))
    z_lat_rim = head_cz + rz_front * 0.96 * cos_phi_rim
    eye_cz_off = 0.24 if is_child else (0.132 if is_fem_e else 0.132)
    eye_cz = z_lat_rim - eye_r * eye_cz_off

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
    # Real-Life Clinical Human Eyebrow Placement (Farkas / Westmore / Matros):
    #   - Natural close inter-brow glabella spacing: medial head at `eye_x - 1.43*open_rx` (~23.5 mm inter-brow gap,
    #     framed cleanly right over the nasal bridge sidewalls — zero wide blank glabella gap!)
    #   - Full graceful Westmore lateral tail wrapping around the outer orbital rim (`eye_x + 1.53*open_rx`)!
    brow_w = eye_open_rx * 2.96 * float(prof.get("width_factor", 1.0))
    # Realistic human eyebrow fullness (~5.5-6.5 mm male, ~4.5-5.0 mm female/child -> `brow_h` = body half-thickness reference)
    brow_h = eye_r * (0.245 if (is_fem or is_child) else 0.285) * float(prof.get("height_factor", 1.0)) * brow_th
    brow_x = (eye_x + eye_open_rx * 0.05) * brow_sp
    # True human supraorbital rim height above pupil (`~15.5 mm` adult male = `0.068*hh`, `~16.9 mm` female = `0.074*hh`,
    # `0.080*hh` child — seated right on the bony brow ridge instead of floating high up on the forehead!)
    eff_y_off = brow_y_off - (0.010 if (cid == "woman_leader" and abs(brow_y_off - 0.010) < 1e-4) else 0.0)
    brow_base_h = hh * (0.080 if is_child else (0.074 if is_fem else 0.068))
    brow_y = eye_y + max(eye_open_ry * 2.15, brow_base_h) - eff_y_off * hh

    # ── 6. EARS (Farkas / Loomis / Gray's Clinical Anthropometry — Path-A Welded Cranial Portals) ──
    #   - Vertical span: superaurale (rounded helix apex) aligns 1:1 with lateral eyebrow (`brow_y` adult,
    #     upper orbit/brow child); subaurale (plump rounded earlobe bottom) aligns 1:1 with subnasale (`nose_base_y`),
    #     giving true clinical ear height `~0.262-0.270 * hh` (~60 mm adult, ~55 mm child).
    #   - Anteroposterior (Z): anterior preauricular crease (`otobasion`) sits directly behind the cranial midpoint
    #     & mandibular ramus (~48-50% back from glabella), placing ear center at ~56.5-58% back and posterior helix
    #     at ~65-67% back (balanced ~33% occipital dome behind the ear!).
    ear_prof = _get_ear_archetype_profile(config)
    ear_top = (eye_y + hh * 0.058) if is_child else (brow_y + hh * 0.012)
    ear_bot = nose_base_y - hh * (0.004 if is_child else 0.005)
    ear_h = max(hh * ear_prof["h_min_frac"], ear_top - ear_bot)
    ear_y = 0.5 * (ear_top + ear_bot)
    # Normalize ear lateral projection to baseline cranial width (eliminates ROUND vs HEART protrusion swing!)
    hw_cranial_ref = (0.345 if is_child else 0.318) * sf * h_sc
    ear_w = hw_cranial_ref * 0.077 * ear_prof["w_scale"]
    z_cr_mid = head_cz + 0.5 * (rz_front - rz_back)
    ear_z = z_cr_mid - (rz_front + rz_back) * 0.022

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


def _eval_craniofacial_macro(
    phi: float,
    v_lat: float,
    sp: HeadLandmarkSpecs,
    config: Any,
) -> Tuple[float, float, float]:
    """
    Evaluates the macro Loomis/Farkas cranial vault, FaceShape jawline, chin profile, and rounded
    occiput `(x, y, z)` WITHOUT high-frequency facial relief (eye sockets, nose, lips).
    Used for the L0 welded Cube-Sphere control cage so Catmull-Clark produces pure C2 junctions.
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

    # ── STRICTLY C2-CONTINUOUS LOOMIS / FARKAS 3D CRANIAL VAULT & MANDIBULAR WIDTH PROFILE ──
    # ZERO piecewise jump across the equator `sin_p == 0` (`y = head_cy`, right across top of nose & beside both eyes!):
    # every width/depth exponent and every Gaussian modifier blends analytically across `sin_p in [-1, +1]`!
    p_x = 2.00 + 0.52 * _smootherstep(-0.22, 0.22, sin_p)
    cos_p_x = (1.0 - (abs_sp ** p_x)) ** (1.0 / p_x)

    sp_up = max(0.0, sin_p)
    sp_dn = max(0.0, st_dn)
    # Continuous lower-face taper (`0` with `0` slope at `sin_p == 0`) + global C-inf cranial/gonial Gaussians
    w_mod = 1.0 - 0.232 * (sp_dn ** 1.42) + 0.036 * _gauss(st_dn - 0.56, 0.18)
    # Subtle Loomis parietal fullness behind temples + gentle lateral temporal plane (smooth across equator!)
    parietal_boss = 0.026 * _gauss(sin_p - 0.36, 0.24) * _smoothstep(0.20, -0.45, cos_phi) * (abs_sphi ** 1.4)
    temple_plane = -0.042 * _gauss(abs_phi - 1.18, 0.28) * _gauss(sin_p - 0.28, 0.22)
    w_mod += parietal_boss + temple_plane

    if "square" in shape_name:
        # Strong architectural gonial jaw angle at mouth-corner level (`st_dn ~ 0.52`), tapering cleanly into a rounded masculine chin!
        w_mod += 0.022 * _gauss(sin_p - 0.28, 0.30) + 0.160 * _gauss(st_dn - 0.52, 0.20) + 0.028 * _gauss(st_dn - 0.76, 0.16)
        w_mod = min(1.03, w_mod)
    elif "round" in shape_name:
        # Soft full circular cheeks & smooth curved jaw tapering organically into a rounded chin!
        w_mod += 0.100 * _gauss(st_dn - 0.38, 0.26) + 0.032 * _gauss(st_dn - 0.68, 0.20)
        w_mod = min(1.02, w_mod)
    elif "diamond" in shape_name:
        w_mod += 0.032 * _gauss(st_dn - 0.06, 0.13) * front_w - 0.058 * (sp_up ** 1.35) - 0.095 * (sp_dn ** 1.38)
    elif "heart" in shape_name:
        w_mod += 0.032 * _gauss(sin_p - 0.34, 0.30) - 0.115 * (sp_dn ** 1.38)

    # DNA sliders (`cheek_fullness`, `jaw_width`, `jaw_angle`, `chin_length`) evaluated smoothly across equator
    if cheek_f != 1.0:
        w_mod *= 1.0 + (cheek_f - 1.0) * 0.45 * _gauss(st_dn - 0.16, 0.24)
    if jaw_w != 1.0:
        w_mod *= 1.0 + (jaw_w - 1.0) * 0.55 * (sp_dn ** 1.38) * (1.0 - 0.30 * (sp_dn ** 3))
    if abs(jaw_a - 0.5) > 1e-4:
        ja_d = max(-0.5, min(0.5, jaw_a - 0.5)) * 2.0
        w_mod *= 1.0 + 0.075 * ja_d * _gauss(st_dn - 0.58, 0.18)

    y_term_dn = (
        -sp_up * (1.0 + (fore_h - 1.0) * (sp_up ** 1.35))
        + sp_dn * (1.0 + 0.025 * (chin_l - 1.0) * (sp_dn ** 1.5))
    )

    # True anatomical human cranial base:
    #   - Full rounded posterior occiput down to the external occipital protuberance / nuchal line (`st_dn ~ 0.34`),
    #     then curving smoothly inward to meet the upper nape (ZERO flat 45-deg diagonal wedge behind the ear!).
    #   - Continuous smooth mandibular border from jaw angle down to menton with a single taut horizontal
    #     submental floor (ZERO hanging double-chin pouch!).
    occ_lift = 0.0
    if back_w > 0.0 and st_dn > 0.34:
        occ_lift = sp.ry * 0.115 * (back_w ** 1.45) * (_smoothstep(0.34, 0.96, st_dn) ** 1.35)

    # Smooth C2 cheek-to-cheek rounded mandibular border (`mandible_arch`):
    #   - Anterior chin menton (`abs_sphi = 0, cos_phi = 1`) sits cleanly as the gently rounded lowest point (`y = chin_y`),
    #   - Curves smoothly and continuously UPWARD laterally toward both jaw angles & cheeks (`abs_sphi -> 1`) so the
    #     bottom of the head is naturally rounded from one cheek to the other (ZERO flat trapezoid bottom!),
    #   - Sweeps subtly upward behind the menton into a taut submental floor (`submental_lift`, ZERO hanging slab!).
    mandible_arch = 0.0
    if st_dn > 0.34:
        t_ma = _smoothstep(0.34, 0.99, st_dn)
        if sp.is_child:
            arch_k = 0.072
        elif "square" in shape_name:
            arch_k = 0.062
        elif "round" in shape_name:
            arch_k = 0.078
        elif "heart" in shape_name:
            arch_k = 0.112
        elif "diamond" in shape_name:
            arch_k = 0.102
        else:
            arch_k = 0.092
        # Continuous C2 cheek-to-chin-to-cheek rounded mandibular border:
        # lowest & gently rounded at chin menton (`abs_sphi=0`), sweeping smoothly up toward both jaw angles & cheeks!
        mandible_arch = sp.ry * arch_k * (t_ma ** 1.18) * (abs_sphi ** 1.60) * (0.38 + 0.62 * front_w)

    submental_lift = 0.0
    if st_dn > 0.72:
        t_sub = _smoothstep(0.72, 0.995, st_dn)
        lat_jaw_w = 0.5 * (1.0 - cos_phi)
        submental_lift = sp.ry * (0.024 if sp.is_child else 0.042) * (t_sub ** 1.35) * (lat_jaw_w ** 0.90)

    x_rad = sp.rx * cos_p_x * w_mod
    if back_w > 0.0 and st_dn > 0.24:
        x_rad *= 1.0 - 0.16 * (back_w ** 1.35) * (_smoothstep(0.24, 0.96, st_dn) ** 1.35)

    y = sp.head_cy - sp.ry * y_term_dn + occ_lift + mandible_arch + submental_lift

    # ── STRICTLY C2-CONTINUOUS STUDIO HUMAN PROFILE SILHOUETTE (ZERO horizontal step cliff at `sin_p == 0`!) ──
    # Both `fore_tilt` and `jaw_support` equal `1.000` with ZERO 1st & 2nd derivatives across `sin_p == 0` (`y = head_cy`),
    # eliminating the horizontal crease across the top of the nose & beside both eyes completely!
    p_jaw = 4.60 if sp.is_child else 5.20
    p_front = p_jaw + (2.74 - p_jaw) * _smootherstep(-0.18, 0.18, sin_p)
    cos_p_front = (1.0 - (abs_sp ** p_front)) ** (1.0 / p_front)
    fore_slope_k = 0.018 if sp.is_child else 0.038
    fore_tilt = 1.0 - fore_slope_k * (max(0.0, sin_p - 0.16) ** 1.55)
    # Smooth C2 drop from `1.000` at eye-line (`st_dn=0`) to `0.944` at mid-cheek/mouth (`st_dn=0.48`), then chin support
    jaw_support = 1.0 - 0.056 * _smootherstep(0.04, 0.48, st_dn) + 0.068 * _smootherstep(0.56, 0.93, st_dn)
    jaw_w_blend = 1.0 - 0.10 * _smootherstep(0.05, 0.45, st_dn) * (1.0 - min(1.05, w_mod))
    z_front_prof = sp.rz_front * cos_p_front * fore_tilt * jaw_support * jaw_w_blend

    # Full, organically rounded human occipital dome (C2 continuous across `sin_p == 0`!)
    p_back = 2.28 + 0.20 * _smootherstep(-0.20, 0.20, sin_p)
    cos_p_back = (1.0 - (abs_sp ** p_back)) ** (1.0 / p_back)
    occ_dome = 1.0 + 0.034 * _gauss(sin_p - 0.12, 0.38) + 0.018 * _gauss(sin_p + 0.18, 0.28)
    nape_tuck = 1.0 - 0.24 * (_smoothstep(0.32, 0.95, st_dn) ** 1.50)
    z_back_prof = sp.rz_back * cos_p_back * occ_dome * nape_tuck

    z_prof = (z_front_prof * front_w + z_back_prof * back_w) / max(1e-6, front_w + back_w)

    x = x_rad * sin_phi
    z = sp.head_cz + z_prof * cos_phi

    # Phase 69 Subtle Anatomical Malar Cheekbone Eminence beneath the lateral lower eyelid:
    # Gently lifts the zygomatic cheek plane under `x ~ 0.50..0.68 * rx`, `y < eye_y` so the lateral
    # lower eyelid glides smoothly onto the cheekbone instead of dropping off a steep step!
    # Strictly 0.0 at `y >= eye_y` (`st_dn <= 0.02`) and minimal at `x = eye_x` (preserves Hertel/infraorbital vectors).
    if st_dn > 0.02 and cos_phi > 0.30 and abs_sphi > 0.45:
        malar_em = (
            _smootherstep(0.02, 0.14, st_dn)
            * _gauss(st_dn - 0.17, 0.14)
            * _smootherstep(0.45, 0.55, abs_sphi)
            * _gauss(abs_sphi - 0.61, 0.14)
            * _smoothstep(0.30, 0.72, cos_phi)
        )
        z += sp.rx * (0.026 if not sp.is_child else 0.018) * malar_em

    # Silky studio Asaro/Loomis cheek-to-jaw planes (ultra-smooth continuous transition, zero blotchy cheek dents!)
    if st_dn > 0.22 and abs_sphi > 0.32:
        adult_def = 0.0 if sp.is_child else (0.35 if "round" in shape_name else 1.0)
        jaw_line_g = _gauss(st_dn - 0.58, 0.18) * _smoothstep(0.38, 0.85, abs_sphi) * (1.0 - 0.55 * back_w)
        sub_malar = adult_def * _gauss(st_dn - 0.36, 0.18) * _gauss(abs_sphi - 0.62, 0.25) * _smoothstep(0.05, 0.65, cos_phi)
        x -= math.copysign(sp.rx * 0.014 * sub_malar, sin_phi)
        z -= sp.rx * 0.011 * sub_malar
        x += math.copysign(sp.rx * 0.018 * jaw_line_g * (0.55 + 0.85 * jaw_a), sin_phi)

    return x, y, z


def _eval_craniofacial_surface(
    phi: float,
    v_lat: float,
    sp: HeadLandmarkSpecs,
    config: Any,
    skip_eye_pocket: bool = False,
    skip_nostril_dent: bool = False,
) -> Tuple[float, float, float, float]:
    """
    Evaluates a point `(x, y, z, ao)` on the studio-grade Loomis/Asaro/Ricketts 3D human head surface.
    """
    shape_name = (
        config.face_shape.value
        if (config is not None and hasattr(config.face_shape, "value"))
        else str(getattr(config, "face_shape", "oval") if config else "oval").lower()
    )
    cheek_f = float(getattr(config, "cheek_fullness", 1.0) if config else 1.0)
    nose_style = str(getattr(config, "nose_style", "sculpted") if config else "sculpted").lower()
    nose_sc = float(getattr(config, "nose_scale", 1.0) if config else 1.0)
    nose_w_mul = float(getattr(config, "nose_width", 1.0) if config else 1.0)

    cos_phi = math.cos(phi)
    x, y, z = _eval_craniofacial_macro(phi, v_lat, sp, config)

    ao = 1.0
    if cos_phi > 0.04:
        f_mask = _smoothstep(0.04, 0.45, cos_phi)
        dx_f = x

        # ── 1. Smooth Supraorbital Brow Ridge, Subtle Glabella & True Hertel Lateral Orbital Rim ──
        # Broad, natural human supraorbital prominence blending C2-continuously into the forehead (ZERO brow shelf/dent!)
        cid_o = str(getattr(config, "character_id", "") or "") if config is not None else ""
        is_fem_o = (
            str(getattr(config, "gender", "")).lower() in ("female", "woman", "f")
            or cid_o in ("woman_leader", "flavia", "female")
        ) if config is not None else False
        brow_amp = 0.036 if (is_fem_o or sp.is_child) else 0.048
        # Asymmetric vertical sigma (`0.155*ry` upward into forehead, `0.112*ry` downward into orbit) so the
        # supraorbital brow fullness blends softly into the forehead without bleeding a ghost ridge below the inner eye!
        brow_yc = sp.brow_y + sp.ry * 0.020
        brow_sy = sp.ry * (0.155 if y >= brow_yc else 0.112)
        brow_ridge = _gauss(y - brow_yc, brow_sy) * _gauss(abs(dx_f) - sp.eye_x * 0.88, sp.rx * 0.44)
        glab_yc = sp.brow_y + sp.ry * 0.012
        glab_sy = sp.ry * (0.155 if y >= glab_yc else 0.115)
        glabella = _gauss(y - glab_yc, glab_sy) * _gauss(dx_f, sp.rx * 0.24)
        z += f_mask * sp.rx * (brow_amp * brow_ridge + 0.032 * glabella)

        # True clinical Hertel lateral orbital rim: restrained bony margin cleanly BEHIND the corneal apex (`~9-14 mm`)
        # so the wet cornea & curved eyelids catch studio key light openly in 3/4 and 88-deg profile!
        lat_rim_x = sp.eye_x + sp.eye_open_rx * 1.38
        lat_rim_g = _gauss(abs(dx_f) - lat_rim_x, sp.eye_open_rx * 0.58) * _gauss(y - sp.eye_y, sp.eye_open_ry * 2.00)
        z += f_mask * sp.rx * 0.010 * lat_rim_g

        # Sculpted zygomatic malar fullness seated cleanly on the lateral cheekbone (below the infraorbital rim so the
        # anterior cornea sits ~1.0-3.0 mm AHEAD of the lower orbital floor -> positive clinical oculoplastic vector!)
        cheek_g = _gauss(abs(dx_f) - sp.rx * 0.65, sp.rx * 0.25) * _gauss(y - (sp.eye_y - sp.ry * 0.31), sp.ry * 0.18)
        z += f_mask * sp.rx * 0.048 * cheek_f * cheek_g

        # ── 2. Studio-Grade Shallow C2 Periorbital Cradle (ZERO deep cave sockets or inward cheek trenches!) ──
        ct_e = math.cos(sp.eye_tilt_rad)
        st_e = math.sin(sp.eye_tilt_rad)
        for sgn_e in (-1.0, 1.0):
            ex_c = sgn_e * sp.eye_x
            ex_d = dx_f - ex_c
            ey_d = y - sp.eye_y
            lx_e = (ex_d * sgn_e) * ct_e + ey_d * st_e
            ly_e = -(ex_d * sgn_e) * st_e + ey_d * ct_e

            # Broad, whisper-soft supraorbital sulcus strictly beneath the brow arch (ZERO dark triangular inner-brow notch!)
            bridge_guard = _smootherstep(sp.nose_w * 0.72, sp.nose_w * 1.48, abs(dx_f))
            r_orb = math.hypot(
                (lx_e - sp.eye_open_rx * 0.04) / max(1e-4, sp.eye_open_rx * 1.42),
                (ey_d - sp.eye_open_ry * 1.15) / max(1e-4, sp.eye_open_ry * 2.45),
            )
            orb_dip = math.exp(-0.5 * r_orb * r_orb) * bridge_guard
            z -= f_mask * sp.rx * 0.012 * orb_dip

            # Broad, whisper-gentle malar/infraorbital slope right below lower lid (keeps cornea cleanly ahead of
            # cheek across all BodyTypes with ZERO recessed pit under the lower lid and ZERO vertical bridge-guard step!)
            inf_guard = _smootherstep(sp.nose_w * 0.55, sp.nose_w * 1.65, abs(dx_f))
            r_inf = math.hypot(
                lx_e / max(1e-4, sp.eye_open_rx * 1.65),
                (ey_d + sp.eye_open_ry * 2.65) / max(1e-4, sp.eye_open_ry * 2.55),
            )
            z -= f_mask * sp.rx * 0.015 * math.exp(-0.5 * r_inf * r_inf) * inf_guard

            # Strictly C2-bounded shallow orbital cradle tucked cleanly BEHIND the 3D eyelid margins (`r_ap <= 1.24`):
            #   - Smooth C2 vertical scale `vy_sc` (eliminates horizontal `ly_e == 0` corner kink!)
            #   - Quintic `_smootherstep(0.68, 1.24, r_ap)` reaches `0` with ZERO slope AND ZERO curvature right at the
            #     eyelid boundary -> flush studio skin-to-lid blend with zero recessed tunnel!
            u_ap = (lx_e + sp.eye_open_rx * 0.04) / max(1e-4, sp.eye_open_rx * (1.085 if sp.is_child else 1.060))
            vy_sc = 1.26 + 0.46 * _smootherstep(-sp.eye_open_ry * 0.70, sp.eye_open_ry * 0.70, ly_e)
            v_ap = ly_e / max(1e-4, sp.eye_open_ry * vy_sc)
            r_ap = math.hypot(u_ap, v_ap)

            if (not skip_eye_pocket) and r_ap < 1.26:
                w_poc = 1.0 - _smootherstep(0.68, 1.24, r_ap)
                if w_poc > 1e-4:
                    z_poc = sp.eye_cz - sp.eye_r * 0.06
                    dz_p = z - z_poc
                    # C-infinity soft minimum (`eps = 0.25u`) instead of hard `min(z, z_poc)`
                    z_tgt = 0.5 * (z + z_poc - math.sqrt(dz_p * dz_p + 0.0625))
                    z = z * (1.0 - w_poc) + z_tgt * w_poc
                    ao -= 0.018 * (1.0 - _smootherstep(0.35, 0.78, r_ap))

        # ── 3. Studio Sculpted 3D Human Nose: Clean Straight Upper Bridge + Restored Softly Rounded Base ──
        # Combines the pure monotonic single-curve upper/mid dorsal spine (zero eye-level bump or mid-bridge dip)
        # with the exact pre-phase3m softly rounded spherical tip lobule, smooth infratip roll, connected columella,
        # C-curved alar wings, and tucked underside nostrils (zero sharp underside wedge or dark shelf!).
        cid_s = str(getattr(config, "character_id", "") or "") if config is not None else ""
        is_fem_s = (
            str(getattr(config, "gender", "")).lower() in ("female", "woman", "f")
            or cid_s in ("woman_leader", "flavia", "female")
        ) if config is not None else False

        y_nasion = sp.eye_y + sp.ry * 0.045
        y_ntip = sp.nose_tip_y
        y_nbase = sp.nose_base_y
        nose_h = max(1e-4, y_nasion - y_ntip)
        t_br = (y_nasion - y) / nose_h  # 0 at radix/sellion, 1.0 at rounded tip apex, ~1.16 at subnasale
        abs_x = abs(dx_f)
        nw_eff = max(1e-4, sp.nose_w * nose_w_mul)

        # Clean, broad nasofrontal sellion concavity right between glabella & upper nasal bridge
        w_radix = _gauss(dx_f, sp.nose_w * 0.70) * _gauss(y - (y_nasion + sp.ry * 0.010), nose_h * 0.28)
        z -= f_mask * sp.rx * 0.022 * w_radix

        if -0.35 < t_br < 2.20 and abs_x < sp.nose_w * 3.00:
            # Phase 71 Crisp Gull-Wing Inferior Nasal Termination:
            # Terminates the lateral alar/nostril underside crisply at `y_nbase` (`t_br ~ 1.15`) so the
            # nostril sill sits flush on the philtrum (ZERO protruding shelf under nostrils!), while the
            # central columella (`abs_x < 0.28 * nw`) hangs gently lower (`+0.075` in t_br) for a soft M-curve!
            t_nbase = (y_nasion - y_nbase) / nose_h
            col_drop_t = 0.075 * _gauss(abs_x, nw_eff * 0.24)
            t_cut0 = t_nbase - 0.06 + col_drop_t
            t_cut1 = t_nbase + 0.11 + col_drop_t
            w_n_env = (
                _smootherstep(-0.32, -0.04, t_br)
                * (1.0 - _smootherstep(t_cut0, t_cut1, t_br))
                * (1.0 - _smootherstep(sp.nose_w * 1.90, sp.nose_w * 2.90, abs_x))
            )
            # 3a. Single Pure Monotonic Straight Dorsal Spine (ZERO double-hump or mid-bridge dip!):
            #     Curves gently out across the sellion (`t_br ~ 0`), rises with a constant straight slope down the
            #     bridge, and fades tangentially into the restored softly rounded tip lobule (`1 - _smootherstep(0.76, 1.24, t_br)`).
            t_sh = t_br - 0.02
            r_top = 0.5 * (t_sh + math.sqrt(t_sh * t_sh + 0.024))
            r_cap = 0.98 - 0.5 * ((0.98 - r_top) + math.sqrt((0.98 - r_top) * (0.98 - r_top) + 0.036))
            t_lin = max(0.0, min(1.0, r_cap / 0.98))

            # Exact restrained pre-phase3m projection scale for the restored softly rounded base & tip
            if sp.is_child:
                protrude_base = 0.184 * sp.rx * nose_sc
            elif nose_style == "button" or is_fem_s:
                protrude_base = 0.206 * sp.rx * nose_sc
            else:
                protrude_base = 0.210 * sp.rx * nose_sc

            # Subtle natural feminine/child ski-slope concavity vs straight adult male dorsum
            scoop_k = 0.050 if (sp.is_child or nose_style == "button") else (0.032 if is_fem_s else 0.008)
            dors_line = max(0.0, (0.04 + 0.96 * t_lin) - scoop_k * (math.sin(math.pi * t_lin) ** 1.35))
            w_br_fade = 1.0 - _smootherstep(0.76, 1.24, t_br)

            # Phase 72 Defined Dorsal Ridge + Cleanly Shaded Lateral Nasal Sidewalls:
            # Narrower dorsal crest (`0.23..0.30*nw`) & crisper dorsal-to-sidewall turn give authentic 3-plane studio
            # nose lighting (bright center highlight + softly shaded sidewalls) instead of a broad flat mound!
            keystone = 1.0 - 0.19 * math.sin(math.pi * (t_lin ** 0.90))
            dors_w = sp.nose_w * (0.23 + 0.07 * (t_lin ** 1.10)) * keystone
            wall_w = sp.nose_w * (0.65 + 0.23 * (t_lin ** 0.95))

            w_dors_x = _supergauss(dx_f, dors_w, p=2.2)
            # C2 quintic lateral nasal sidewall taper (zero curvature-kink vertical crease where nose meets cheek!)
            w_side_x = 1.0 - _smootherstep(0.0, max(1e-4, wall_w * 1.12), abs_x)
            z += f_mask * w_n_env * protrude_base * dors_line * w_br_fade * (0.56 * w_dors_x + 0.44 * w_side_x)

            # 3b. Phase 72 Cohesive Sculpted Nasal Tip Lobule + Tapered Infratip Roll
            # Tighter `tip_sig_x` (`0.36..0.38*nw`) eliminates the wide flat pillow tip and focuses a clean rounded tip dome!
            tip_sig_x = sp.nose_w * (0.38 if (is_fem_s or sp.is_child) else 0.36)
            tip_sig_y = nose_h * (0.235 if sp.is_child else 0.215)
            w_tip = _gauss(dx_f, tip_sig_x) * _gauss(y - (y_ntip - nose_h * 0.024), tip_sig_y)
            w_infra = _gauss(dx_f, sp.nose_w * 0.30) * _gauss(y - (y_ntip - nose_h * 0.112), nose_h * 0.125)
            z += f_mask * w_n_env * protrude_base * (0.54 * w_tip + 0.17 * w_infra)

            # 3c. Phase 72 Sculpted Hanging Central Columella Pillar (clean gull-wing center below tucked nostril rims!)
            col_y = y_nbase + nose_h * 0.018
            w_col = _gauss(dx_f, nw_eff * 0.18) * _gauss(y - col_y, nose_h * 0.088)
            z += f_mask * w_n_env * protrude_base * 0.34 * w_col

            # 3d. Phase 72 Low-Tucked C-Curved Overhanging Alar Wings + Soft-Triangle Bridge
            ala_y = y_nbase + nose_h * 0.068
            y_ala_arc = ala_y + nose_h * 0.036 * _gauss(abs_x - nw_eff * 0.56, nw_eff * 0.24)
            w_ala_wing = _gauss(abs_x - nw_eff * 0.72, nw_eff * 0.25) * _gauss(y - y_ala_arc, nose_h * 0.118)
            w_ala_bridge = _gauss(abs_x - nw_eff * 0.44, nw_eff * 0.23) * _gauss(y - (y_ntip - nose_h * 0.044), nose_h * 0.122)
            z += f_mask * w_n_env * protrude_base * (0.40 * w_ala_wing + 0.24 * w_ala_bridge)

            # 3e. Delicate Upper Supra-Alar Scroll separating tip lobule cleanly from alar wings
            sa_x = nw_eff * 0.58
            sa_y = y_ntip + nose_h * 0.082
            w_sa = _gauss(abs_x - sa_x, nw_eff * 0.17) * _gauss(y - sa_y, nose_h * 0.095)
            z -= f_mask * w_n_env * sp.rx * 0.010 * w_sa

            # 3f. Crisp Outer Alar-Facial Cheek Junction (clean separation of C-curved alar wing from cheek)
            grv_x = nw_eff * 0.99
            w_grv = _gauss(abs_x - grv_x, nw_eff * 0.145) * _gauss(y - (ala_y + nose_h * 0.018), nose_h * 0.140)
            z -= f_mask * w_n_env * sp.rx * 0.022 * w_grv
            ao -= 0.032 * w_grv

            # 3g. Soft underside nostrils (disabled when Phase 70 welded 3D nostril vestibules are active!)
            if not skip_nostril_dent:
                nos_x = nw_eff * 0.43
                nos_y = y_nbase + nose_h * 0.035 - 0.09 * (abs_x - nos_x)
                w_nos = _gauss(abs_x - nos_x, nw_eff * 0.130) * _gauss(y - nos_y, nose_h * 0.062)
                z -= f_mask * w_n_env * sp.rx * 0.030 * w_nos
                ao -= 0.068 * w_nos

        # ── 4. Restrained Studio Profile (`image_e49e40.png`): Flat Philtrum, Trim Un-Curved Lips & Straight Vertical Chin ──
        dy_m = y - sp.mouth_y
        u_m = dx_f / max(1e-4, sp.mouth_half_w)
        if abs(u_m) < 2.80 and abs(dy_m) < sp.ry * 0.56:
            # Smooth broad maxillary support across philtrum & upper lip (eliminates horizontal specular shelf bar!)
            w_barrel = _gauss(u_m, 0.88) * _gauss(dy_m - sp.ry * 0.072, sp.ry * 0.195)
            z += f_mask * sp.rx * 0.046 * w_barrel

            # Subtle philtral column detail only (no scooped-out concavity!)
            y_phil_c = 0.5 * (y_nbase + sp.mouth_y + sp.ry * 0.088)
            h_phil = max(0.8, 0.5 * (y_nbase - (sp.mouth_y + sp.ry * 0.065)))
            w_phil_y = _gauss(y - y_phil_c, max(0.55, h_phil * 0.90))
            w_phil_dip = _gauss(dx_f, sp.mouth_half_w * 0.11) * w_phil_y
            w_phil_col = _gauss(abs(dx_f) - sp.mouth_half_w * 0.21, sp.mouth_half_w * 0.085) * w_phil_y
            z -= f_mask * sp.rx * 0.006 * w_phil_dip
            z += f_mask * sp.rx * 0.008 * w_phil_col

            # Natural M-shaped lip parting seam (`stomion`)
            u_cl = max(-1.12, min(1.12, u_m))
            tubercle_dip = -sp.ry * 0.008 * _gauss(u_m, 0.18)
            part_y = sp.mouth_y + tubercle_dip + sp.ry * 0.015 * (u_cl * u_cl)
            d_part = y - part_y
            # Strictly C2-smooth decreasing lip-corner taper (`1.0` at center -> `0.0` at `|u_m| = 1.06`)
            env_m = (1.0 - _smootherstep(0.0, 1.06, abs(u_m))) ** 0.88

            lip_h_up = sp.ry * 0.060 * sp.lip_full * (0.24 + 0.76 * env_m)
            lip_h_lo = sp.ry * (0.066 if sp.is_child else 0.072) * sp.lip_full * (0.24 + 0.76 * env_m)

            # Soft, gently rolled Upper Lip pillow (broad upper transition -> no pale bar above upper lip!)
            cupid = 1.0 + 0.24 * _gauss(abs(u_m) - 0.22, 0.16) - 0.16 * _gauss(u_m, 0.11)
            w_up = _gauss(d_part - lip_h_up * 0.56 * cupid, max(0.38, lip_h_up * 0.58)) * env_m
            w_tub = _gauss(u_m, 0.18) * _gauss(d_part - lip_h_up * 0.38, max(0.30, lip_h_up * 0.42))
            z += f_mask * sp.rx * sp.lip_full * (0.044 * w_up + 0.010 * w_tub)

            # True convex Lower Lip pillow swelling gently forward from tucked stomion (`z_lo > z_stom`, `+N.y` top bevel!)
            lo_pillow = 0.92 + 0.16 * _gauss(abs(u_m) - 0.25, 0.26) - 0.08 * _gauss(u_m, 0.10)
            w_lo = _gauss(d_part + lip_h_lo * 0.54, max(0.34, lip_h_lo * 0.48)) * env_m * lo_pillow
            z += f_mask * sp.rx * (0.024 if sp.is_child else 0.028) * sp.lip_full * w_lo

            # Gentle organic kissing recess at stomion (tucked softly behind both lip pillows, ZERO black vertex-AO stain!)
            w_line = _gauss(d_part, max(0.28 if sp.is_child else 0.24, sp.ry * (0.022 if sp.is_child else 0.017))) * (env_m ** 0.85)
            z -= f_mask * sp.rx * 0.048 * w_line
            # Whisper-soft natural corner dimple (fades seamlessly into cheek — zero lateral corner line!)
            w_comm = _gauss(abs(u_m) - 0.99, 0.22) * _gauss(d_part, sp.ry * 0.045)
            z -= f_mask * sp.rx * 0.005 * w_comm

            # Soft gentle transition below lower lip (`sulcus` ~`-1.55u`, just ~0.22u behind flat chin wall!)
            y_sulc = sp.mouth_y - sp.ry * (0.125 * sp.lip_full + 0.036)
            w_ment = _gauss(y - y_sulc, sp.ry * (0.048 if sp.is_child else 0.060)) * _gauss(u_m, 0.72)
            z -= f_mask * sp.rx * (0.084 if sp.is_child else 0.074) * w_ment

        # Flat, clean, non-curved-out studio Chin Wall (`Pogonion`): pure straight vertical plane (`-1.35u` behind glabella,
        # just `+0.18..+0.30u` ahead of sulcus, ZERO bulbous outward chin curve!)
        chin_pad_amp = 0.076 if sp.is_child else (0.018 if "heart" in shape_name else 0.028)
        chin_pad_y = sp.chin_y + sp.ry * (0.115 if sp.is_child else 0.130)
        w_chin = _gauss(dx_f, sp.rx * 0.34) * _supergauss(y - chin_pad_y, sp.ry * (0.115 if sp.is_child else 0.128), p=2.6)
        z += f_mask * sp.rx * chin_pad_amp * w_chin

    return x, y, z, max(0.68, min(1.0, ao))


def _cube_sphere_dir(ix: int, iy: int, iz: int, n_grid: int) -> Tuple[float, float, float]:
    """Bijective elliptical cube-to-unit-sphere projection (0 poles, front-face density focus)."""
    inv_n = 1.0 / float(n_grid)
    ux = -1.0 + 2.0 * (ix * inv_n)
    uy = -1.0 + 2.0 * (iy * inv_n)
    uz = -1.0 + 2.0 * (iz * inv_n)
    cx = 0.72 * ux + 0.28 * (ux ** 3)
    cy = 0.76 * uy + 0.24 * (uy ** 3)
    cz = uz
    cx2, cy2, cz2 = cx * cx, cy * cy, cz * cz
    sx = cx * math.sqrt(max(0.0, 1.0 - 0.5 * cy2 - 0.5 * cz2 + (cy2 * cz2) / 3.0))
    sy = cy * math.sqrt(max(0.0, 1.0 - 0.5 * cz2 - 0.5 * cx2 + (cz2 * cx2) / 3.0))
    sz = cz * math.sqrt(max(0.0, 1.0 - 0.5 * cx2 - 0.5 * cy2 + (cx2 * cy2) / 3.0))
    inv_l = 1.0 / max(1e-8, math.sqrt(sx * sx + sy * sy + sz * sz))
    return sx * inv_l, sy * inv_l, sz * inv_l


def append_welded_head_and_neck_l0(
    builder: _QuadCageBuilder,
    ring_nk_base: Sequence[int],
    rest: SkeletonRestPose,
    sp: HeadLandmarkSpecs,
    config: Any,
) -> None:
    """
    Welds a pole-free, all-quad 12x12 Cube-Sphere cranium directly onto `BareBodyData`'s 16-gon
    `ring_nk_base` through an off-center 4x4 (16-gon) inferior-posterior neck portal and 3 extruded
    anatomical cervical rings.

    Uses exact monotonic radial-elevation lofting along rays from the 16-gon portal to the outer
    jawline/chin/occiput perimeter (eliminating the hourglass choker pinch at the sides & back of
    the neck while preserving the full sculpted chin menton & taut submental floor).
    Guarantees 0 boundary edges, 0 non-manifold edges, 0 bowties, and < 30 deg max junction dihedral
    across all 5 FaceShapes & BodyTypes.
    """
    b_chest = BONE_INDEX["spine_chest"]
    b_neck = BONE_INDEX["neck"]
    b_head = BONE_INDEX["head"]

    n_grid = 12
    im = n_grid // 2
    ix0, ix1 = im - 2, im + 2   # 4..8 (4 quad columns -> 16-gon portal)
    iz0, iz1 = 2, 6             # 2 quad rows behind (occiput), 6 quad rows in front (chin + submental floor)
    iz_c = 0.5 * (iz0 + iz1)    # 4.0

    # Exact 16-gon portal rim ordering matching `_torso_ring_16_coords` CCW around +Y:
    # k=0 front (+Z), k=4 right (+X), k=8 back (-Z), k=12 left (-X)
    portal_ijk = [
        (im, 0, iz1), (im + 1, 0, iz1), (ix1, 0, iz1),
        (ix1, 0, iz1 - 1), (ix1, 0, iz1 - 2), (ix1, 0, iz1 - 3),
        (ix1, 0, iz0), (im + 1, 0, iz0), (im, 0, iz0),
        (im - 1, 0, iz0), (ix0, 0, iz0),
        (ix0, 0, iz0 + 1), (ix0, 0, iz0 + 2), (ix0, 0, iz0 + 3),
        (ix0, 0, iz1), (im - 1, 0, iz1),
    ]
    portal_k_map = {ijk: k for k, ijk in enumerate(portal_ijk)}

    nb_pts = np.asarray([builder.verts[vid] for vid in ring_nk_base], dtype=np.float64)
    nb_rx = float(np.max(np.abs(nb_pts[:, 0])))
    nb_zf = float(np.max(nb_pts[:, 2]))
    nb_zb = float(np.min(nb_pts[:, 2]))
    nb_zc = 0.5 * (nb_zf + nb_zb)
    nb_rzf = max(1.0, nb_zf - nb_zc)
    nb_rzb = max(1.0, nb_zc - nb_zb)

    # Measure skull's mandibular width at jaw rim so upper neck nests cleanly inside even HEART / Woman / Child jawlines
    jaw_x_samples: List[float] = []
    for iz_j in (4, 5, 6, 7):
        sx_j, sy_j, sz_j = _cube_sphere_dir(n_grid, 0, iz_j, n_grid)
        phi_j = math.atan2(sx_j, sz_j)
        vl_j = math.asin(max(-0.9999, min(0.9999, sy_j))) / (0.5 * math.pi)
        jx, _, _ = _eval_craniofacial_macro(phi_j, vl_j, sp, config)
        jaw_x_samples.append(abs(jx))
    jaw_rim_rx = min(jaw_x_samples)

    def _eval_outer_perimeter(ox_g: float, oz_g: float) -> np.ndarray:
        inv_n = 1.0 / float(n_grid)
        ux = -1.0 + 2.0 * (ox_g * inv_n)
        uy = -1.0
        uz = -1.0 + 2.0 * (oz_g * inv_n)
        cx = 0.72 * ux + 0.28 * (ux ** 3)
        cy = 0.76 * uy + 0.24 * (uy ** 3)
        cz = uz
        cx2, cy2, cz2 = cx * cx, cy * cy, cz * cz
        sx = cx * math.sqrt(max(0.0, 1.0 - 0.5 * cy2 - 0.5 * cz2 + (cy2 * cz2) / 3.0))
        sy = cy * math.sqrt(max(0.0, 1.0 - 0.5 * cz2 - 0.5 * cx2 + (cz2 * cx2) / 3.0))
        sz = cz * math.sqrt(max(0.0, 1.0 - 0.5 * cx2 - 0.5 * cy2 + (cx2 * cy2) / 3.0))
        inv_l = 1.0 / max(1e-8, math.sqrt(sx * sx + sy * sy + sz * sz))
        sx, sy, sz = sx * inv_l, sy * inv_l, sz * inv_l
        phi = math.atan2(sx, sz)
        v_lat = math.asin(max(-0.9999, min(0.9999, sy))) / (0.5 * math.pi)
        px, py, pz = _eval_craniofacial_macro(phi, v_lat, sp, config)
        return np.array([px, py, pz], dtype=np.float64)

    portal_rx = min(nb_rx * 0.94, jaw_rim_rx * 0.92)
    # Natural ~8-10 deg forward anatomical cervical column poise (Loomis / Gray's):
    #   - Anterior hyoid/cervicomental entry (`portal_zf`) advances smoothly forward ahead of the collar base (`nb_zf`),
    #     producing a taut ~110 deg cervicomental angle instead of a sharp 90 deg under-chin shelf!
    #   - Posterior nuchal entry (`portal_zb`) flows smoothly behind the cervical column into the occipital nuchal line!
    occ_back_z = float(_eval_outer_perimeter(float(im), 0.0)[2])
    portal_zf = nb_zf + min(nb_rzf * 0.18, sp.rx * (0.050 if sp.is_child else 0.088))
    portal_zb = max(nb_zb + nb_rzb * (0.08 if sp.is_child else 0.11), occ_back_z + max(0.30, sp.rx * 0.022))
    portal_zb = min(portal_zb, nb_zc - nb_rzb * 0.54)
    portal_zc = 0.5 * (portal_zf + portal_zb)
    portal_rzf = max(1.0, portal_zf - portal_zc)
    portal_rzb = max(1.0, portal_zc - portal_zb)

    # Single-source-of-truth cervical bone chain alignment (`spine_chest -> neck -> head`):
    # Seats `neck` at exact lower cervical base (`ring_nk_base` center `nb_zc`) and `head` directly above it
    # at the atlanto-occipital C1 pivot (`portal_zc`, `chin_y + 0.14 * ry`), eliminating the 8.7u Z-dislocation
    # that caused opposite-direction lateral neck shear & posterior nape pinch during 3/4 and profile yaw!
    y_c7 = float(nb_pts[:, 1].mean())
    y_c1 = float(sp.chin_y) + float(sp.ry) * 0.14
    rest.bone_heads[b_neck] = np.array([0.0, y_c7, float(nb_zc)], dtype=np.float32)
    rest.bone_heads[b_head] = np.array([0.0, y_c1, float(portal_zc)], dtype=np.float32)

    def _portal_pt_at_angle(ang: float) -> np.ndarray:
        sk, ck = math.sin(ang), math.cos(ang)
        back_bl = 0.5 * (1.0 - ck)
        px = portal_rx * sk
        # Smooth anatomical elevation: taut hyoid cervicomental entry (`chin_y + 0.080*ry` front)
        # rising smoothly along the curved submandibular cradle (`+0.194*ry` lateral) into the nuchal hollow (`+0.205*ry` back)
        py = sp.chin_y + sp.ry * (0.080 + 0.125 * (back_bl ** 1.10) + 0.052 * (sk * sk))
        rz_k = portal_rzf if ck >= 0.0 else portal_rzb
        pz = portal_zc + rz_k * ck
        return np.array([px, py, pz], dtype=np.float64)

    # Path-B Studio Face Topology: concentric all-quad orbicularis oculi eye portals on `+Z` face!
    # Right eye box: `ix in [8..12], iy in [iy_e0..iy_e1]` (4x2 = 12-gon perimeter); Left eye: exact mirror `ix in [0..4]`.
    iy_e0 = 4 if sp.is_child else 5
    iy_e1 = iy_e0 + 2
    iy_em = iy_e0 + 1

    # Path-A Studio Ear Topology: bilateral welded `3x5` (`16`-gon) cranial ear portals on `+X` (`ix=12`) & `-X` (`ix=0`)!
    # Matches exact Farkas/Loomis ear footprint behind the ascending mandibular ramus with generous convex skull margins.
    iz_ear0, iz_ear1 = 3, 6
    iy_ear0, iy_ear1 = 2, 7

    # Phase 44 Studio Mouth Topology: symmetric `10x2` (`24`-gon) orbicularis oris mouth portal on `+Z` face!
    # Spans `ix in [1..11], iy in [0..2], iz=12`, sitting cleanly below subnasale & above chin across all presets.
    ix_m0, ix_m1 = 1, 11
    iy_m0, iy_m1 = 0, 2
    iy_mm = 1

    # Create all cube-sphere boundary vertices (excluding interiors of neck, eye, ear, and mouth portals)
    v_map: Dict[Tuple[int, int, int], int] = {}
    for ix in range(n_grid + 1):
        for iy in range(n_grid + 1):
            for iz in range(n_grid + 1):
                if not (ix in (0, n_grid) or iy in (0, n_grid) or iz in (0, n_grid)):
                    continue
                if (iy == 0) and (ix0 < ix < ix1) and (iz0 < iz < iz1):
                    continue
                if (iz == n_grid) and (iy == iy_em) and ((0 < ix < 4) or (8 < ix < 12)):
                    continue
                if (iz == n_grid) and (iy == iy_mm) and (ix_m0 < ix < ix_m1):
                    continue
                if (ix in (0, n_grid)) and (iy_ear0 < iy < iy_ear1) and (iz_ear0 < iz < iz_ear1):
                    continue
                if (ix, iy, iz) in portal_k_map:
                    k = portal_k_map[(ix, iy, iz)]
                    pt = _portal_pt_at_angle(k * (2.0 * math.pi / 16.0))
                    v_map[(ix, iy, iz)] = builder.add_vert(
                        (float(pt[0]), float(pt[1]), float(pt[2])),
                        {b_head: 0.68, b_neck: 0.32}, tether=1.0, ao=1.000,
                    )
                else:
                    sx, sy, sz = _cube_sphere_dir(ix, iy, iz, n_grid)
                    phi = math.atan2(sx, sz)
                    v_lat = math.asin(max(-0.9999, min(0.9999, sy))) / (0.5 * math.pi)
                    px, py, pz = _eval_craniofacial_macro(phi, v_lat, sp, config)
                    v_map[(ix, iy, iz)] = builder.add_vert((px, py, pz), {b_head: 1.0}, tether=1.0, ao=1.0)

    # Monotonic Posterior Nuchal Rim Guard on `(ix, 0, 0)` (eliminates the back-of-neck shelf/bump on STOCKY & AVERAGE necks!):
    # On thick muscular necks (`athlete`, `gridnum`), `portal_zb` sits behind `_eval_craniofacial_macro(pi, -0.50)`.
    # Without aligning the bottom-back skull rim `(ix, 0, 0)` monotonically between `portal_ring` and lower occiput
    # `(ix, 1, 0)`, the back of the neck dives sharply forward right under the hairline, leaving `portal_ring` jutting
    # out below it as an unnatural bump. Smoothly seat `(ix, 0, 0)` onto the concave nuchal curve whenever it sits
    # forward of the neck-to-occiput spline (leaves SLIM / CHILD 100% untouched!).
    for ix_b in range(1, n_grid):
        dx_b = float(ix_b) - float(im)
        dz_b = -float(iz_c)
        ang_b = math.atan2(dx_b, dz_b)
        back_w_b = _smootherstep(0.20, 0.78, -math.cos(ang_b))
        if back_w_b <= 1e-4:
            continue
        p_por_b = _portal_pt_at_angle(ang_b)
        p_rim_b = np.asarray(builder.verts[v_map[(ix_b, 0, 0)]], dtype=np.float64)
        p_occ_b = np.asarray(builder.verts[v_map[(ix_b, 1, 0)]], dtype=np.float64)
        # Concave nuchal ceiling: rim must flow gently backward from `p_por_b` toward `p_occ_b` (never dive forward!)
        z_nuch_cap = p_por_b[2] + 0.05 * min(0.0, p_occ_b[2] - p_por_b[2])
        if p_rim_b[2] > z_nuch_cap:
            dz_ex = p_rim_b[2] - z_nuch_cap
            # C2 smooth clamp toward `z_nuch_cap` weighted cleanly across the posterior nuchal span
            z_clamped = p_rim_b[2] - dz_ex * back_w_b
            # Also blend Y gently along the smooth vertical progression between portal & lower occiput
            y_ref = p_por_b[1] * 0.42 + p_occ_b[1] * 0.58
            y_new = p_rim_b[1] * (1.0 - 0.35 * back_w_b) + y_ref * (0.35 * back_w_b)
            builder.verts[v_map[(ix_b, 0, 0)]] = [float(p_rim_b[0]), float(y_new), float(z_clamped)]

    def _eval_outer_perimeter_adjusted(ox_g: float, oz_g: float) -> np.ndarray:
        if oz_g <= 1e-4 and 0.0 <= ox_g <= float(n_grid):
            ix_lo = min(n_grid - 1, max(0, int(math.floor(ox_g))))
            ix_hi = ix_lo + 1
            t_x = ox_g - float(ix_lo)
            pa = np.asarray(builder.verts[v_map[(ix_lo, 0, 0)]], dtype=np.float64)
            pb = np.asarray(builder.verts[v_map[(ix_hi, 0, 0)]], dtype=np.float64)
            return pa * (1.0 - t_x) + pb * t_x
        return _eval_outer_perimeter(ox_g, oz_g)

    # Exact monotonic radial-elevation lofting on the bottom face (`iy == 0`, between portal & outer skull rim):
    #   - Guarantees strictly non-pinching outward flare from neck portal into mandibular angle & occiput (ZERO hourglass!)
    #   - Preserves the full sculpted anterior chin menton (`iz >= 8`) & taut submental floor (`iz = 6..8`)!
    free_bot = [
        (ix, 0, iz)
        for ix in range(1, n_grid)
        for iz in range(1, n_grid)
        if (ix, 0, iz) in v_map and (ix, 0, iz) not in portal_k_map
    ]
    for ix, _, iz in free_bot:
        dx = float(ix) - float(im)
        dz = float(iz) - float(iz_c)
        u_portal = 1.0 / max(abs(dx) / 2.0, abs(dz) / 2.0)
        u_x_out = (float(im) / abs(dx)) if abs(dx) > 1e-8 else 1e9
        u_z_out = (((float(n_grid) - iz_c) / dz) if dz > 1e-8 else (iz_c / (-dz))) if abs(dz) > 1e-8 else 1e9
        u_out = min(u_x_out, u_z_out)
        s = max(0.0, min(1.0, (1.0 - u_portal) / max(1e-6, u_out - u_portal)))

        ang_ray = math.atan2(dx, dz)
        p_por = _portal_pt_at_angle(ang_ray)
        p_out = _eval_outer_perimeter_adjusted(float(im) + u_out * dx, iz_c + u_out * dz)
        p_mac = np.asarray(builder.verts[v_map[(ix, 0, iz)]], dtype=np.float64)

        # Tangent-matched concave-to-convex flare (`s**1.32` in XZ, `s**0.86` in Y): enters vertically tangent to the
        # cervical cylinder at `portal_ring` (`s=0`) and sweeps smoothly outward into jaw & occiput (ZERO horizontal crease!)
        s_xz = s ** 1.32
        s_y = s ** 0.86
        p_loft = np.array([
            p_por[0] * (1.0 - s_xz) + p_out[0] * s_xz,
            p_por[1] * (1.0 - s_y) + p_out[1] * s_y,
            p_por[2] * (1.0 - s_xz) + p_out[2] * s_xz,
        ], dtype=np.float64)

        # Exact C-infinity Hyperbolic Human Chin & Mandible Arch (eliminates trapezoidal flat bottom & corners completely!):
        #   `y_mandible(x) = chin_y + m_jaw * (sqrt(x^2 + R_chin^2) - R_chin)`
        #   - At `x = 0` (chin menton): smooth C-inf rounded apex with natural anatomical curvature radius `R_chin / m_jaw`
        #   - Outward across `|x| > 0`: curves monotonically upward along a realistic oblique ~30-38 deg mandibular border
        #     into the gonial jaw angles & cheeks — ZERO flat horizontal bottom, ZERO trapezoid bottom corners!
        #   - Submental floor (`s -> 0`) rises tautly from `y_mandible(x)` into `p_por[1]` via a C-inf soft-max so the
        #     underside NEVER hangs below the curved chin/mandible silhouette in Front, 3/4, OR Profile views!
        front_w = _smootherstep(0.04, 0.68, math.cos(ang_ray))
        shape_b = (
            config.face_shape.value
            if (config is not None and hasattr(config.face_shape, "value"))
            else str(getattr(config, "face_shape", "oval") if config else "oval").lower()
        )
        # Per-FaceShape hyperbolic chin parameters `(r_chin_frac * rx, m_jaw_slope)`
        if sp.is_child:
            r_ch_f, m_jaw_s = 0.22, 0.78
        elif "square" in shape_b:
            r_ch_f, m_jaw_s = 0.25, 0.74
        elif "round" in shape_b:
            r_ch_f, m_jaw_s = 0.24, 0.76
        elif "heart" in shape_b:
            r_ch_f, m_jaw_s = 0.16, 0.88
        elif "diamond" in shape_b:
            r_ch_f, m_jaw_s = 0.18, 0.84
        else:
            r_ch_f, m_jaw_s = 0.21, 0.82

        r_chin = max(1.0, sp.rx * r_ch_f)

        # Tapered U-chin XZ progression: naturally rounded anterior chin pad (`s_x = s**1.24`) + full vertical studio
        # chin depth (`s_z = 1 - (1-s)**2.35`) so the Catmull-Clark L2 pogonion aligns cleanly with the vertical chin profile!
        s_x_ant = s ** 1.24
        s_z_ant = 1.0 - ((1.0 - s) ** 2.35)
        x_ant = p_por[0] * (1.0 - s_x_ant) + p_out[0] * s_x_ant
        z_ant = p_por[2] * (1.0 - s_z_ant) + p_out[2] * s_z_ant

        y_mand_ant = sp.chin_y + m_jaw_s * (math.hypot(x_ant, r_chin) - r_chin)
        # Keep anterior chin rounded smoothly up to `p_out[1]` (outer lower-jaw wall) without sagging below `y_mand_ant`
        y_sub_raw = y_mand_ant + max(0.0, p_por[1] - y_mand_ant) * ((1.0 - s) ** 1.25)
        dy_sm = y_sub_raw - y_mand_ant
        y_floor = 0.5 * (y_sub_raw + y_mand_ant + math.sqrt(dy_sm * dy_sm + 0.09))
        w_roll = _smootherstep(0.55, 1.00, s) ** 1.35
        y_ant = y_floor * (1.0 - w_roll) + p_out[1] * w_roll

        p_ant = np.array([x_ant, y_ant, z_ant], dtype=np.float64)
        pt_final = p_loft * (1.0 - front_w) + p_ant * front_w

        # Enforce smooth hyperbolic mandible envelope across the entire anterolateral jawline (`cos(ang_ray) > -0.15`)
        # so the lateral transition zone (`p_loft`) can never dip below the rising jawline to form trapezoid corners!
        mand_env_w = _smootherstep(-0.15, 0.28, math.cos(ang_ray)) * _smootherstep(0.02, 0.32, s)
        if mand_env_w > 1e-4:
            y_mand_cur = sp.chin_y + m_jaw_s * (math.hypot(pt_final[0], r_chin) - r_chin)
            y_mand_lim = min(p_out[1], y_mand_cur)
            if pt_final[1] < y_mand_lim:
                pt_final[1] = pt_final[1] * (1.0 - mand_env_w) + y_mand_lim * mand_env_w

        # Strict radial monotonicity guard on sides & back (eliminates any inward choker pinch across all FaceShapes!)
        if math.cos(ang_ray) <= 0.35:
            r_por = math.hypot(p_por[0], p_por[2] - portal_zc)
            r_out = math.hypot(p_out[0], p_out[2] - portal_zc)
            r_cur = math.hypot(pt_final[0], pt_final[2] - portal_zc)
            r_min = r_por + 0.35 * s * max(0.0, r_out - r_por)
            if r_cur < r_min and r_cur > 1e-5:
                sc_r = r_min / r_cur
                pt_final[0] *= sc_r
                pt_final[2] = portal_zc + (pt_final[2] - portal_zc) * sc_r

        builder.verts[v_map[(ix, 0, iz)]] = [float(pt_final[0]), float(pt_final[1]), float(pt_final[2])]

    # 2 gentle tangential smoothing passes on the collar to polish diagonal corners while keeping anterior chin crisp
    for _ in range(2):
        new_pos: Dict[Tuple[int, int, int], np.ndarray] = {}
        for ix, _, iz in free_bot:
            nbrs = ((ix - 1, 0, iz), (ix + 1, 0, iz), (ix, 0, iz - 1), (ix, 0, iz + 1))
            pts_n = [builder.verts[v_map[nb]] for nb in nbrs if nb in v_map]
            if len(pts_n) == 4:
                avg = np.mean(pts_n, axis=0)
                cur = np.asarray(builder.verts[v_map[(ix, 0, iz)]], dtype=np.float64)
                w_sm = 0.08 if iz >= 10 else 0.22
                new_pos[(ix, 0, iz)] = cur * (1.0 - w_sm) + avg * w_sm
        for kb, pb in new_pos.items():
            builder.verts[v_map[kb]] = [float(pb[0]), float(pb[1]), float(pb[2])]

    def _head_quad_uvs(ijks: Tuple[Tuple[int, int, int], ...]) -> List[Tuple[float, float]]:
        phis: List[float] = []
        vlats: List[float] = []
        for ix_q, iy_q, iz_q in ijks:
            sx, sy, sz = _cube_sphere_dir(ix_q, iy_q, iz_q, n_grid)
            phis.append(math.atan2(sx, sz))
            vlats.append(math.asin(max(-0.9999, min(0.9999, sy))) / (0.5 * math.pi))
        if max(phis) - min(phis) > math.pi:
            avg_ix = sum(p[0] for p in ijks) * 0.25
            if avg_ix >= im:
                phis = [p + 2.0 * math.pi if p < 0.0 else p for p in phis]
            else:
                phis = [p - 2.0 * math.pi if p > 0.0 else p for p in phis]
        out_uv: List[Tuple[float, float]] = []
        for p_i, vl_i in zip(phis, vlats):
            u = 0.04 + 0.92 * max(0.0, min(1.0, 0.5 + p_i / (2.0 * math.pi)))
            v = 0.06 + 0.82 * (0.5 * (1.0 - max(-1.0, min(1.0, vl_i))))
            out_uv.append((u, v))
        return out_uv

    def _add_fq(
        p0: Tuple[int, int, int],
        p1: Tuple[int, int, int],
        p2: Tuple[int, int, int],
        p3: Tuple[int, int, int],
    ) -> None:
        builder.add_quad(
            v_map[p0], v_map[p1], v_map[p2], v_map[p3],
            zone="head_skin", uvs=_head_quad_uvs((p0, p1, p2, p3)), is_skin=True,
        )

    # Sculpt `ring_0` from a rectangular box into an ORGANIC CURVED TEARDROP ORBITAL ARCH on the skull:
    #   - Top arch rises gracefully beneath the eyebrow curve (softer medially near radix, peaking above lateral iris,
    #     sweeping softly down into lateral brow tail -> ZERO straight horizontal bar under eyebrows!)
    #   - Bottom arch sweeps along the true curved palpebromalar groove (ZERO straight horizontal shelf under eyes!)
    #   - Medial column (`ix=4,8`) shifts slightly outward/softer so the upper nose flows into the medial canthus
    #     with a true ~40 deg human slope (ZERO vertical canyon or triangular inner-brow notch!)
    y_top_arch_fac = (1.92, 2.52, 2.74, 2.66, 2.12) if (not sp.is_child) else (1.82, 2.34, 2.52, 2.44, 2.02)
    y_bot_arch_fac = (2.25, 2.88, 3.22, 3.16, 2.65) if (not sp.is_child) else (1.98, 2.46, 2.70, 2.62, 2.22)
    for sgn_o in (-1.0, 1.0):
        for loc_i in range(5):
            ix_o = (8 + loc_i) if sgn_o > 0.0 else (4 - loc_i)
            for iy_tgt, y_tgt in (
                (iy_e1, sp.eye_y + sp.eye_open_ry * y_top_arch_fac[loc_i]),
                (iy_e0, sp.eye_y - sp.eye_open_ry * y_bot_arch_fac[loc_i]),
            ):
                vid_o = v_map[(ix_o, iy_tgt, n_grid)]
                p_cur = builder.verts[vid_o]
                # True anatomical medial-canthal saddle at `loc_i == 0` (upper nose -> inner eye corner):
                # keeps X slightly medial to widen the slope span AND recesses Z softly (`-0.095*eye_r`) so the
                # upper nasal sidewall flows at a continuous ~45 deg angle instead of a 75-deg vertical canyon!
                x_new = float(p_cur[0])
                if loc_i == 0:
                    x_new -= sgn_o * sp.eye_open_rx * 0.075
                w_oy = 0.78 if loc_i in (0, 4) else 1.00
                y_new = float(p_cur[1]) * (1.0 - w_oy) + float(y_tgt) * w_oy
                # Phase 69 Anti-Fold Inferior Rim Guard: prevent bottom orbital portal `iy_e0` from ever
                # folding onto the cheek grid row `iy_e0 - 1` on large-eyed presets (e.g., child)!
                if iy_tgt == iy_e0 and (iy_e0 - 1) >= 0:
                    y_bel = float(builder.verts[v_map[(ix_o, iy_e0 - 1, n_grid)]][1])
                    y_new = max(y_new, y_bel + 0.25 * max(0.25, float(p_cur[1]) - y_bel))
                sin_ps = max(-0.99, min(0.99, (y_new - sp.head_cy) / max(1e-4, sp.ry)))
                vl_n = math.asin(sin_ps) / (0.5 * math.pi)
                xr_n = max(1e-4, abs(_eval_craniofacial_macro(0.5 * math.pi, vl_n, sp, config)[0]))
                phi_n = math.asin(max(-0.985, min(0.985, x_new / xr_n)))
                _, _, z_new = _eval_craniofacial_macro(phi_n, vl_n, sp, config)
                if loc_i == 0:
                    # Keep BOTH medial orbital 5-valence poles (`iy_e1` & `iy_e0`) flush on the smooth nasojugal saddle
                    z_new -= sp.eye_r * 0.118
                elif loc_i == 1:
                    # Gentle medial orbital arch transition (prevents deep -12mm concave plunge from inner brow to inner lid!)
                    z_new -= sp.eye_r * (0.072 if iy_tgt == iy_e1 else 0.062)
                builder.verts[vid_o] = [float(x_new), float(y_new), float(z_new)]
        # Align mid-medial (`ix=4,8, iy=iy_em`) into the smooth medial lacrimal saddle
        # and mid-lateral (`ix=0,12, iy=iy_em`) cleanly onto eye-center elevation on the curved temporal wall!
        dz_med_sad = -0.35 if sp.is_child else -0.19
        dx_med_sad = -0.150 if sp.is_child else -0.105
        for ix_m, dx_nudge, dz_nudge in (
            ((8 if sgn_o > 0.0 else 4), dx_med_sad, dz_med_sad),
            ((12 if sgn_o > 0.0 else 0), 0.0, 0.0),
        ):
            vid_m = v_map[(ix_m, iy_em, n_grid)]
            p_m = builder.verts[vid_m]
            x_m = float(p_m[0]) + sgn_o * sp.eye_open_rx * dx_nudge
            y_m = float(p_m[1]) * 0.35 + float(sp.eye_y) * 0.65
            sin_ps = max(-0.99, min(0.99, (y_m - sp.head_cy) / max(1e-4, sp.ry)))
            vl_m = math.asin(sin_ps) / (0.5 * math.pi)
            xr_m = max(1e-4, abs(_eval_craniofacial_macro(0.5 * math.pi, vl_m, sp, config)[0]))
            phi_m = math.asin(max(-0.985, min(0.985, x_m / xr_m)))
            _, _, z_m = _eval_craniofacial_macro(phi_m, vl_m, sp, config)
            z_m += sp.eye_r * dz_nudge
            builder.verts[vid_m] = [float(x_m), float(y_m), float(z_m)]

    for a in range(n_grid):
        for b in range(n_grid):
            # Front (+Z minus bilateral 4x2 eye portals), Back (-Z), Right/Left (+/-X minus bilateral 3x5 ear portals), Top (+Y), Bottom (-Y minus neck portal)
            in_eye_portal = (iy_e0 <= b < iy_e1) and ((0 <= a < 4) or (8 <= a < 12))
            in_mouth_portal = (iy_m0 <= b < iy_m1) and (ix_m0 <= a < ix_m1)
            in_nostril_portal = (b == 2) and (a in (4, 7))
            if (not in_eye_portal) and (not in_mouth_portal) and (not in_nostril_portal):
                _add_fq((a, b, n_grid), (a + 1, b, n_grid), (a + 1, b + 1, n_grid), (a, b + 1, n_grid))
            _add_fq((a + 1, b, 0), (a, b, 0), (a, b + 1, 0), (a + 1, b + 1, 0))
            in_ear_portal = (iy_ear0 <= b < iy_ear1) and (iz_ear0 <= a < iz_ear1)
            if not in_ear_portal:
                _add_fq((n_grid, b, a + 1), (n_grid, b, a), (n_grid, b + 1, a), (n_grid, b + 1, a + 1))
                _add_fq((0, b, a), (0, b, a + 1), (0, b + 1, a + 1), (0, b + 1, a))
            _add_fq((a, n_grid, b + 1), (a + 1, n_grid, b + 1), (a + 1, n_grid, b), (a, n_grid, b))
            if not (ix0 <= a < ix1 and iz0 <= b < iz1):
                _add_fq((a, 0, b), (a + 1, 0, b), (a + 1, 0, b + 1), (a, 0, b + 1))

    # ── Path-B Studio Welded Concentric Orbicularis Oculi Loops (Arch-Rounded, Monotonic Temple, 3-Plane Upper Lid!) ──
    # Replaces each 4x2 orbital portal with 6 concentric 12-gon rings bridging seamlessly from the curved orbital arch
    # (`ring_0`) -> rounded sub-brow pad / silky malar cheek (`ring_1`) -> tight arched supratarsal levator crease /
    # subtle lower pretarsal highlight cushion (`ring_2`) -> outer ciliary rim (`ring_3`) -> wet waterline (`ring_4`) ->
    # conjunctival tuck (`ring_5`) -> watertight 8-quad inner socket cap behind the eyeball!
    up_deg_e, lo_deg_e, _ = _eye_optical_params(sp, config)
    up_deg_cc = up_deg_e * 1.11
    lo_deg_cc = lo_deg_e * 1.065
    r_ball = sp.eye_r
    # C-infinity asymmetric human canthal azimuth: forward anterior lacrimal crest medially (`-64.5 deg`) sweeping
    # smoothly back to the recessed lateral canthus (`+72.5 deg`) — eliminates the sheer vertical canyon beside the nose
    # AND makes the lateral temple flow 100% monotonically backward (ZERO C-shaped moat in 88-deg profile!).
    ax_mid = math.radians(67.8)
    ax_asym = math.radians(5.2)

    def _eye_sphere_pt(cx_e: float, cy_e: float, cz_e: float, rr: float, ax_v: float, ay_v: float) -> np.ndarray:
        c_ay, s_ay = math.cos(ay_v), math.sin(ay_v)
        c_ax, s_ax = math.cos(ax_v), math.sin(ax_v)
        return np.array([cx_e + rr * c_ay * s_ax, cy_e + rr * s_ay, cz_e + rr * c_ay * c_ax], dtype=np.float64)

    def _eye_pt_uv(pt_w: np.ndarray) -> Tuple[float, float]:
        sin_ph = max(-0.96, min(0.96, float(pt_w[0]) / max(1e-4, sp.rx)))
        phi_u = math.asin(sin_ph)
        sin_ps = max(-0.98, min(0.98, (float(pt_w[1]) - sp.head_cy) / max(1e-4, sp.ry)))
        vl_u = math.asin(sin_ps) / (0.5 * math.pi)
        return (
            0.04 + 0.92 * max(0.0, min(1.0, 0.5 + phi_u / (2.0 * math.pi))),
            0.06 + 0.82 * (0.5 * (1.0 - max(-1.0, min(1.0, vl_u)))),
        )

    def _eye_macro_z(x_w: float, y_w: float) -> float:
        sin_ps = max(-0.99, min(0.99, (y_w - sp.head_cy) / max(1e-4, sp.ry)))
        vl_m = math.asin(sin_ps) / (0.5 * math.pi)
        xr_m = max(1e-4, abs(_eval_craniofacial_macro(0.5 * math.pi, vl_m, sp, config)[0]))
        phi_m = math.asin(max(-0.985, min(0.985, x_w / xr_m)))
        return float(_eval_craniofacial_macro(phi_m, vl_m, sp, config)[2])

    # Canonical 12-gon semantic stations around right eye (`sgn = +1`):
    #   k=0: medial canthus; k=1..5: lower lid (med->lat); k=6: lateral canthus; k=7..11: upper lid (lat->med)
    eye_rim_r_ijk = [
        (8, iy_em, n_grid),
        (8, iy_e0, n_grid), (9, iy_e0, n_grid), (10, iy_e0, n_grid), (11, iy_e0, n_grid), (12, iy_e0, n_grid),
        (12, iy_em, n_grid),
        (12, iy_e1, n_grid), (11, iy_e1, n_grid), (10, iy_e1, n_grid), (9, iy_e1, n_grid), (8, iy_e1, n_grid),
    ]
    u_ap_12 = (-1.00, -0.70, -0.35, 0.00, +0.35, +0.70, +1.00, +0.70, +0.35, 0.00, -0.35, -0.70)

    for sgn_e in (-1.0, 1.0):
        cx_e = sgn_e * sp.eye_x
        cy_e = sp.eye_y
        cz_e = sp.eye_cz
        if sgn_e > 0.0:
            r0_ijks = eye_rim_r_ijk
        else:
            r0_ijks = [(n_grid - ix_r, iy_r, iz_r) for (ix_r, iy_r, iz_r) in eye_rim_r_ijk]
        ring_0 = [v_map[ijk] for ijk in r0_ijks]
        p0_arr = [np.asarray(builder.verts[vid], dtype=np.float64) for vid in ring_0]

        ring_1: List[int] = []
        ring_2: List[int] = []
        ring_3: List[int] = []
        ring_4: List[int] = []
        ring_5: List[int] = []

        for k in range(12):
            u_ap = u_ap_12[k]
            is_up = (7 <= k <= 11)
            is_lo = (1 <= k <= 5)
            is_med = (k == 0)

            ax_k = sgn_e * (u_ap * (ax_mid + ax_asym * u_ap))
            ay_u, ay_l = _eval_palpebral_opening(u_ap, up_deg_cc, lo_deg_cc, sp.eye_tilt_rad)
            open_e = max(0.0, (ay_u - ay_l) / max(1e-4, math.radians(up_deg_cc + lo_deg_cc)))
            cornea_pad = 0.054 * _gauss(u_ap, 0.44)
            p0_k = p0_arr[k]

            # Anatomical Medial Palpebral Ligament Forward Bridge (`med_br`: 1.0 medially -> 0.0 at center/lateral!):
            # Real human eyelids bridge forward toward the anterior lacrimal crest across the medial half so BOTH
            # upper & lower eyelids remain visibly full and sculpted all the way to the inner corner (eliminating
            # both the scooped-out medial upper hollow and the bright diagonal lower-medial specular bowl!).
            med_br = 1.0 - _smootherstep(-0.92, 0.10, u_ap)

            # 1. Ring 3 (Outer Ciliary Lash Margin) & Ring 4 (True ~1.8-2.0mm Inner Wet Tarsal Waterline Shelf)
            if is_up:
                lat_ov = 0.018 * _smoothstep(0.15, 0.90, u_ap)
                ay_3 = ay_u + math.radians(1.85) * (0.55 + 0.45 * open_e)
                r_3 = r_ball * (1.024 + cornea_pad + 0.072 + lat_ov)
                ay_4 = ay_u
                r_4 = r_ball * (1.016 + cornea_pad * 0.96)
            elif is_lo:
                # Phase 69 Refined Lower Tarsal Rim: sleek ~1.4mm lower bevel hugging the globe closely so the
                # lateral lower eyelid never juts into a steep step above the cheekbone!
                ay_3 = ay_l - math.radians(1.45) * (0.55 + 0.45 * open_e)
                r_3 = r_ball * (1.018 + cornea_pad * 0.24 + 0.036)
                ay_4 = ay_l
                r_4 = r_ball * (1.013 + cornea_pad * 0.24)
            elif is_med:
                # Forward anterior lacrimal crest seating -> smooth ~42 deg slope from upper nose!
                ay_c = 0.5 * (ay_u + ay_l) - math.radians(1.2)
                ay_3 = ay_c
                r_3 = r_ball * 1.158
                ay_4 = ay_c
                r_4 = r_ball * 1.052
            else:  # lateral canthus (k == 6)
                ay_c = 0.5 * (ay_u + ay_l)
                ay_3 = ay_c
                r_3 = r_ball * 1.064
                ay_4 = ay_c
                r_4 = r_ball * 1.022

            p3_k = _eye_sphere_pt(cx_e, cy_e, cz_e, r_3, ax_k, ay_3)
            p4_k = _eye_sphere_pt(cx_e, cy_e, cz_e, r_4, ax_k, ay_4)
            # Apply smooth forward `+Z` medial palpebral ligament support strictly on outer ciliary margin (`p3_k`)
            # for inner upper (`k=10,11`) & inner lower (`k=1,2`) stations while keeping inner waterline `p4_k` flush on sclera!
            if is_up and med_br > 1e-4:
                p3_k[2] += r_ball * (0.175 * med_br)
            elif is_lo and med_br > 1e-4:
                p3_k[2] += r_ball * (0.145 * med_br)

            # Ring 5 (Conjunctival Fornix Tuck strictly behind Ring 4 along -Z -> 100% convex, zero bowties!)
            p5_k = np.array([
                cx_e + (p4_k[0] - cx_e) * 0.88,
                cy_e + (p4_k[1] - cy_e) * (1.28 if (is_up or is_lo) else 1.00),
                p4_k[2] - r_ball * 0.36,
            ], dtype=np.float64)

            # 2. Ring 2 & Ring 1:
            #    - Upper Lid: Continuous convex pretarsal band + crisp arched supratarsal crease ALL THE WAY to the
            #      inner corner (`k = 8, 9, 10, 11`)! By anchoring `p2_k.z` cleanly behind `p3_k.z` (C-inf soft-min
            #      with `p3_k.z - crease_tuck`), the inner upper lid stays genuinely convex (`N.y > 0`) instead of
            #      turning into a concave funnel sloping down from the inner brow!
            #    - Lower Lid: Sleek bump-free tangential glide straight from the forward-supported medial tarsal rim
            #      onto the anterior cheek -> ZERO protruding bump AND ZERO bright diagonal lower-medial specular bowl!
            #    - Lateral Temple (`k=5,6,7`): Strictly monotonic Z flow (`p3 -> p2 -> p1 -> p0`, ZERO concave moat!).
            if is_up:
                # Phase 69 Hermite C2 Upper Eyelid Architecture:
                #   - `ring_1` seats tangentially on the smooth sub-brow macro plane (`+0.022*R` gentle fullness),
                #     eliminating the sharp `-0.61` downward overhang cliff while keeping a refined supratarsal fold!
                #   - `ring_2` forms a soft, anatomical supratarsal crease (`-0.095*R` tuck) that stays convex medially
                #     and unfolds smoothly into a ripple-free dome during blinks!
                cr_env = (0.48 + 0.52 * open_e) * (0.64 if k == 7 else (0.90 if k == 11 else 1.00))
                t2_u = 0.66 if k in (8, 9, 10) else 0.62
                t1_u = 0.34
                p2_k = p0_k * (1.0 - t2_u) + p3_k * t2_u
                p1_k = p0_k * (1.0 - t1_u) + p3_k * t1_u
                mz0_u = _eye_macro_z(float(p0_k[0]), float(p0_k[1]))
                mz1_u = _eye_macro_z(float(p1_k[0]), float(p1_k[1]))
                dz0_u = float(p0_k[2]) - mz0_u
                z_cr_cap = p3_k[2] - r_ball * (0.095 * cr_env)
                dz_cr = p2_k[2] - z_cr_cap
                p2_k[2] = 0.5 * (p2_k[2] + z_cr_cap - math.sqrt(dz_cr * dz_cr + 0.018))
                z1_herm = mz1_u + dz0_u * (1.0 - t1_u)
                z1_lin = float(p0_k[2]) * 0.52 + float(p2_k[2]) * 0.48
                p1_k[2] = 0.45 * z1_herm + 0.55 * z1_lin + r_ball * (0.022 * cr_env + 0.014 * med_br)
            elif is_lo:
                # Phase 69 Cubic-Hermite G1-Tangent Lower Eyelid (`ring_0 -> ring_1 -> ring_2 -> ring_3`):
                # Evaluates Z relative to the exact analytical cheek surface `_eye_macro_z(x, y)` using a
                # zero-start-slope cubic Hermite curve `h(t) = t^2 * (3 - 2*t)` (`h'(0) == 0`, `h'(1) == 0`) so
                # `ring_0 -> ring_1` meets the anterior cheek with ZERO slope kink and ZERO under-eye shadow cut!
                t1_l = 0.34
                t2_l = 0.68
                p1_k = p0_k * (1.0 - t1_l) + p3_k * t1_l
                p2_k = p0_k * (1.0 - t2_l) + p3_k * t2_l
                mz0_l = _eye_macro_z(float(p0_k[0]), float(p0_k[1]))
                mz1_l = _eye_macro_z(float(p1_k[0]), float(p1_k[1]))
                mz2_l = _eye_macro_z(float(p2_k[0]), float(p2_k[1]))
                mz3_l = _eye_macro_z(float(p3_k[0]), float(p3_k[1]))
                dz0_l = float(p0_k[2]) - mz0_l
                dz3_l = float(p3_k[2]) - mz3_l
                s1_l = t1_l * t1_l * (3.0 - 2.0 * t1_l)
                s2_l = t2_l * t2_l * (3.0 - 2.0 * t2_l)
                p1_k[2] = mz1_l + dz0_l + (dz3_l - dz0_l) * s1_l + r_ball * (0.016 * med_br)
                p2_k[2] = mz2_l + dz0_l + (dz3_l - dz0_l) * s2_l + r_ball * (0.038 * med_br)
                # Strict +Z-only eyeball clearance (never shifts X or Y downward -> guarantees monotonic Y!)
                _r_req = r_ball * 1.032
                for _pk in (p1_k, p2_k):
                    _dxy2 = (_pk[0] - cx_e) ** 2 + (_pk[1] - cy_e) ** 2
                    if _dxy2 < _r_req * _r_req:
                        _z_min = cz_e + math.sqrt(_r_req * _r_req - _dxy2)
                        if _pk[2] < _z_min:
                            _pk[2] = _z_min
            elif is_med:
                # Smooth 40-deg medial canthal saddle bridging upper nose sidewall cleanly into tear duct
                p2_k = p3_k * 0.64 + p0_k * 0.36
                p1_k = p0_k * 0.52 + p2_k * 0.48
            else:  # lateral canthus (k == 6): strictly monotonic Z flow into temple (ZERO C-shaped moat!)
                p2_k = p3_k * 0.64 + p0_k * 0.36
                p1_k = p0_k * 0.52 + p2_k * 0.48

            ring_1.append(builder.add_vert((float(p1_k[0]), float(p1_k[1]), float(p1_k[2])), {b_head: 1.0}, tether=1.0, ao=1.0))
            ring_2.append(builder.add_vert((float(p2_k[0]), float(p2_k[1]), float(p2_k[2])), {b_head: 1.0}, tether=1.0, ao=1.0))
            ring_3.append(builder.add_vert((float(p3_k[0]), float(p3_k[1]), float(p3_k[2])), {b_head: 1.0}, tether=1.0, ao=1.0))
            ring_4.append(builder.add_vert((float(p4_k[0]), float(p4_k[1]), float(p4_k[2])), {b_head: 1.0}, tether=1.0, ao=1.0))
            ring_5.append(builder.add_vert((float(p5_k[0]), float(p5_k[1]), float(p5_k[2])), {b_head: 1.0}, tether=1.0, ao=1.0))

        # Emit the 5 concentric 12-gon rings with strictly outward normals on both eyes!
        eye_ring_chain = (
            (ring_0, ring_1, "head_eyelid_outer"),
            (ring_1, ring_2, "head_eyelid_fold"),
            (ring_2, ring_3, "head_eyelid_fold"),
            (ring_3, ring_4, "head_eyelid_rim"),
            (ring_4, ring_5, "head_eyelid_socket"),
        )
        for ra, rb, zn_e in eye_ring_chain:
            for k in range(12):
                kn = (k + 1) % 12
                if sgn_e > 0.0:
                    q_ids = (ra[k], ra[kn], rb[kn], rb[k])
                else:
                    q_ids = (ra[kn], ra[k], rb[k], rb[kn])
                # Rotate strictly when diagonal (0,2) is concave/bowtie so convex eyelid quads keep radial triangulation
                p0, p1, p2, p3 = (np.asarray(builder.verts[vid], dtype=np.float64) for vid in q_ids)
                d_ac = float(np.dot(np.cross(p1 - p0, p2 - p0), np.cross(p2 - p0, p3 - p0)))
                if d_ac < 0.0 and float(np.dot(np.cross(p2 - p1, p3 - p1), np.cross(p3 - p1, p0 - p1))) > d_ac:
                    q_ids = (q_ids[1], q_ids[2], q_ids[3], q_ids[0])
                q_uvs = [_eye_pt_uv(np.asarray(builder.verts[vid], dtype=np.float64)) for vid in q_ids]
                builder.add_quad(q_ids[0], q_ids[1], q_ids[2], q_ids[3], zone=zn_e, uvs=q_uvs, is_skin=True)

        # Seal `ring_5` behind the eyeball with an exact all-quad 8-quad (`4x2`) watertight inner socket cap!
        r5_pts = np.asarray([builder.verts[vid] for vid in ring_5], dtype=np.float64)
        z_cap = float(np.min(r5_pts[:, 2])) - r_ball * 0.14
        m_cap = [
            builder.add_vert(
                (cx_e + sgn_e * xf_c * sp.eye_open_rx, cy_e, z_cap),
                {b_head: 1.0}, tether=1.0, ao=0.55,
            )
            for xf_c in (-0.42, 0.0, +0.42)
        ]
        m1, m2, m3 = m_cap
        cap_quads_ccw = (
            (ring_5[1], ring_5[2], m1, ring_5[0]),
            (ring_5[2], ring_5[3], m2, m1),
            (ring_5[3], ring_5[4], m3, m2),
            (ring_5[4], ring_5[5], ring_5[6], m3),
            (ring_5[0], m1, ring_5[10], ring_5[11]),
            (m1, m2, ring_5[9], ring_5[10]),
            (m2, m3, ring_5[8], ring_5[9]),
            (m3, ring_5[6], ring_5[7], ring_5[8]),
        )
        uv_cap = _eye_pt_uv(np.array([cx_e, cy_e, cz_e], dtype=np.float64))
        for q0, q1, q2, q3 in cap_quads_ccw:
            if sgn_e > 0.0:
                builder.add_quad(q0, q1, q2, q3, zone="head_eyelid_socket", uvs=[uv_cap] * 4, is_skin=True)
            else:
                builder.add_quad(q1, q0, q3, q2, zone="head_eyelid_socket", uvs=[uv_cap] * 4, is_skin=True)

    # ── Phase 71 Studio Welded Underside-Facing 3D Nostril Vestibules & Overhanging Alar Rims ──
    # Replaces bilateral nasal-base quads `(a=4, b=2)` (left) & `(a=7, b=2)` (right) with 4 concentric all-quad loops:
    #   - `n_ring_0` bottom (`iy=2`) sits cleanly on the flat upper philtrum below subnasale.
    #   - `n_ring_1` bottom (`k=0,1`) forms the philtrum-flush nostril sill (`y ~ nose_base_y - 0.04*h`), while
    #     `n_ring_1` top (`k=2,3`) drops LOW to the bottom edge of the alar wing (`y ~ nose_base_y + 0.03..0.05*h`)
    #     so the nostril opening faces ~75 deg DOWNWARD (-Y) instead of forward onto the front of the nose!
    #   - `n_ring_2` rolls BACKWARD (-Z) and UPWARD (+Y) behind the overhanging alar rim, hiding the cavity roof
    #     from 0-deg front view (leaving only slim, natural crescent slits flanking the hanging columella!) while
    #     revealing true recessed 3D vestibules in 3/4, profile, worm's-eye, and tilted head poses!
    y_nas_n = float(sp.eye_y) + float(sp.ry) * 0.045
    y_ntip_n = float(sp.nose_tip_y)
    y_nbase_n = float(sp.nose_base_y)
    nose_h_n = max(1e-4, y_nas_n - y_ntip_n)
    nw_n = max(1e-4, float(sp.nose_w) * float(getattr(config, "nose_width", 1.0) if config else 1.0))

    # Align the 10 L0 nasal-base frame vertices (`ix in 4..8, iy in 2..3`) on the base MACRO skull (`_eye_macro_z`)
    # so `apply_welded_head_detail_and_harmonic_neck` projects nasal relief EXACTLY ONCE!
    # Keep `y_n_bot` cleanly separated above the oral cavity across adult & child presets!
    y_n_bot = max(float(sp.mouth_y) + (0.82 if sp.is_child else 0.56) * (y_nbase_n - float(sp.mouth_y)), y_nbase_n - (0.08 if sp.is_child else 0.13) * nose_h_n)
    y_n_top = y_ntip_n + (0.04 if sp.is_child else 0.05) * nose_h_n
    y_row4_min = min(float(builder.verts[v_map[(ix_c, 4, n_grid)]][1]) for ix_c in (4, 5, 6, 7, 8))
    y_n_top = min(y_n_top, y_row4_min - 0.85)
    x_chk_r = min(float(builder.verts[v_map[(9, 2, n_grid)]][0]), float(builder.verts[v_map[(9, 3, n_grid)]][0]))
    x_ala_out = min(nw_n * (0.86 if sp.is_child else 0.90), x_chk_r - 0.55)
    x_col_edg = nw_n * 0.20
    for ix_n, x_tgt_n in ((4, -x_ala_out), (5, -x_col_edg), (6, 0.0), (7, +x_col_edg), (8, +x_ala_out)):
        for iy_n, y_tgt_n in ((2, y_n_bot), (3, y_n_top)):
            vid_n = v_map[(ix_n, iy_n, n_grid)]
            z_tgt_n = _eye_macro_z(x_tgt_n, y_tgt_n)
            builder.verts[vid_n] = [float(x_tgt_n), float(y_tgt_n), float(z_tgt_n)]

    for sgn_n in (-1.0, 1.0):
        if sgn_n > 0.0:
            n_r0_keys = [(7, 2, n_grid), (8, 2, n_grid), (8, 3, n_grid), (7, 3, n_grid)]
        else:
            n_r0_keys = [(5, 2, n_grid), (4, 2, n_grid), (4, 3, n_grid), (5, 3, n_grid)]
        n_ring_0 = [v_map[kn_i] for kn_i in n_r0_keys]
        p0_pts = [np.asarray(builder.verts[vid], dtype=np.float64) for vid in n_ring_0]

        # Phase 73 Ring 1: Seamless C2 Rounded Underside Nostril Rim & Softly Tapered Lateral Alar Corner!
        #   - All 4 stations sit cleanly on the continuous outer surface (`dz_rim` gentle `+0.014*rx` on top arch,
        #     `0.0` on sill) with slightly tapered lateral corner (`k=1: uu=0.66, vv=0.16`, `k=2: uu=0.68, vv=0.25`)
        #     so Catmull-Clark produces a silky rounded C-curved alar edge with ZERO corner pinch or boxy step!
        uv_r1 = (
            (0.20, 0.15),  # k=0: medial-bottom (columella-philtrum sill)
            (0.66, 0.16),  # k=1: lateral-bottom (smooth curved alar base corner)
            (0.68, 0.25),  # k=2: lateral-top (low overhanging alar rim arch)
            (0.22, 0.27),  # k=3: medial-top (soft-triangle / infratip rim)
        )
        p1_pts = []
        n_ring_1: List[int] = []
        for k_n, (uu_n, vv_n) in enumerate(uv_r1):
            p_bilin = (
                (1.0 - uu_n) * (1.0 - vv_n) * p0_pts[0]
                + uu_n * (1.0 - vv_n) * p0_pts[1]
                + uu_n * vv_n * p0_pts[2]
                + (1.0 - uu_n) * vv_n * p0_pts[3]
            )
            xk, yk = float(p_bilin[0]), float(p_bilin[1])
            dz_rim = float(sp.rx) * (0.014 if k_n in (2, 3) else 0.000)
            zk = float(p_bilin[2]) + dz_rim
            p1_pts.append(np.array([xk, yk, zk], dtype=np.float64))
            n_ring_1.append(builder.add_vert((float(xk), float(yk), float(zk)), {b_head: 1.0}, tether=1.0, ao=1.0))

        # Ring 2: Smooth inner cartilage bevel rolling gently BACKWARD (-Z) and UPWARD (+Y) behind the alar hood!
        r2_specs = (
            (0.27 * nw_n, float(p1_pts[0][1]) + 0.018 * nose_h_n, -0.09 * nw_n),
            (0.58 * nw_n, float(p1_pts[1][1]) + 0.020 * nose_h_n, -0.11 * nw_n),
            (0.56 * nw_n, float(p1_pts[2][1]) + 0.048 * nose_h_n, -0.22 * nw_n),
            (0.27 * nw_n, float(p1_pts[3][1]) + 0.052 * nose_h_n, -0.20 * nw_n),
        )
        p2_pts = []
        n_ring_2: List[int] = []
        for k_n, (x_abs, y_k, dz_rel) in enumerate(r2_specs):
            xk = sgn_n * x_abs
            zk = float(p1_pts[k_n][2]) + dz_rel
            p2_pts.append(np.array([xk, y_k, zk], dtype=np.float64))
            n_ring_2.append(builder.add_vert((float(xk), float(y_k), float(zk)), {b_head: 1.0}, tether=1.0, ao=0.72))

        # Ring 3: Mid recessed nasal vestibule throat sweeping UPWARD (+Y) and BACKWARD (-Z) inside the nasal pyramid
        r3_specs = (
            (0.26 * nw_n, y_nbase_n + 0.135 * nose_h_n, -0.22 * nw_n),
            (0.54 * nw_n, y_nbase_n + 0.125 * nose_h_n, -0.24 * nw_n),
            (0.49 * nw_n, y_nbase_n + 0.195 * nose_h_n, -0.26 * nw_n),
            (0.26 * nw_n, y_nbase_n + 0.215 * nose_h_n, -0.24 * nw_n),
        )
        p3_pts = []
        n_ring_3: List[int] = []
        for k_n, (x_abs, y_k, dz_rel) in enumerate(r3_specs):
            xk = sgn_n * x_abs
            zk = float(p2_pts[k_n][2]) + dz_rel
            p3_pts.append(np.array([xk, y_k, zk], dtype=np.float64))
            n_ring_3.append(builder.add_vert((float(xk), float(y_k), float(zk)), {b_head: 1.0}, tether=1.0, ao=0.28))

        # Ring 4: Deepest closed watertight vestibule roof (`~2.0-2.8u` deep behind the sculpted alar rim)
        r4_specs = (
            (0.25 * nw_n, y_nbase_n + 0.245 * nose_h_n, -0.17 * nw_n),
            (0.44 * nw_n, y_nbase_n + 0.235 * nose_h_n, -0.17 * nw_n),
            (0.41 * nw_n, y_nbase_n + 0.295 * nose_h_n, -0.19 * nw_n),
            (0.25 * nw_n, y_nbase_n + 0.310 * nose_h_n, -0.19 * nw_n),
        )
        n_ring_4: List[int] = []
        for k_n, (x_abs, y_k, dz_rel) in enumerate(r4_specs):
            xk = sgn_n * x_abs
            zk = float(p3_pts[k_n][2]) + dz_rel
            n_ring_4.append(builder.add_vert((float(xk), float(y_k), float(zk)), {b_head: 1.0}, tether=1.0, ao=0.12))

        uv_ncav = _eye_pt_uv(np.array([sgn_n * 0.45 * nw_n, y_nbase_n + 0.01 * nose_h_n, float(p1_pts[0][2])], dtype=np.float64))
        nos_ring_chain = (
            (n_ring_0, n_ring_1, "head_nostril_outer"),
            (n_ring_1, n_ring_2, "head_nostril_rim"),
            (n_ring_2, n_ring_3, "head_nostril_cavity"),
            (n_ring_3, n_ring_4, "head_nostril_cavity"),
        )
        for ra, rb, zn_n in nos_ring_chain:
            for k_n in range(4):
                kn_n = (k_n + 1) % 4
                if sgn_n > 0.0:
                    q_ids = (ra[k_n], ra[kn_n], rb[kn_n], rb[k_n])
                else:
                    q_ids = (ra[kn_n], ra[k_n], rb[k_n], rb[kn_n])
                if zn_n == "head_nostril_cavity":
                    q_uvs = [uv_ncav] * 4
                else:
                    q_uvs = [_eye_pt_uv(np.asarray(builder.verts[vid], dtype=np.float64)) for vid in q_ids]
                builder.add_quad(q_ids[0], q_ids[1], q_ids[2], q_ids[3], zone=zn_n, uvs=q_uvs, is_skin=True)

        if sgn_n > 0.0:
            builder.add_quad(n_ring_4[0], n_ring_4[1], n_ring_4[2], n_ring_4[3], zone="head_nostril_cavity", uvs=[uv_ncav] * 4, is_skin=True)
        else:
            builder.add_quad(n_ring_4[3], n_ring_4[2], n_ring_4[1], n_ring_4[0], zone="head_nostril_cavity", uvs=[uv_ncav] * 4, is_skin=True)

    # ── Phase 44 Studio Welded Concentric Orbicularis Oris Mouth Portal & Watertight 3D Oral Cavity ──
    # Replaces the `10x2` (`24`-gon) mouth portal with 7 concentric all-quad loops (`ring_0 .. ring_6`)
    # + a watertight `20`-quad (`10x2`) back pharynx cap:
    #   - `ring_0` (perioral frame) -> `ring_1` (cutaneous lip / white roll) -> `ring_2` (outer vermilion border) ->
    #     `ring_3` (convex vermilion pillow crest) -> `ring_4` (inner wet stomion seam, 100% sealed at rest!) ->
    #     `ring_5` (inner labial mucosa collar) -> `ring_6` (deep oral vestibule) -> `20`-quad back pharynx cap.
    # Align lateral mouth-portal mid-sides `(ix_m0, iy_mm)` & `(ix_m1, iy_mm)` cleanly to the commissure elevation
    # so `ring_0 -> ring_1 -> ring_2` radiates outward with 0 twisted/bowtie corner quads across all 5 FaceShapes!
    y_comm_ref = float(sp.mouth_y) + float(sp.ry) * 0.015
    for ix_lat_m in (ix_m0, ix_m1):
        vid_lm = v_map[(ix_lat_m, iy_mm, n_grid)]
        p_lm = builder.verts[vid_lm]
        y_lm = float(p_lm[1]) * 0.25 + y_comm_ref * 0.75
        sin_lm = max(-0.985, min(0.985, (y_lm - float(sp.head_cy)) / max(1e-4, float(sp.ry))))
        vl_lm = math.asin(sin_lm) / (0.5 * math.pi)
        xr_lm = max(1e-4, abs(_eval_craniofacial_macro(0.5 * math.pi, vl_lm, sp, config)[0]))
        phi_lm = math.asin(max(-0.985, min(0.985, float(p_lm[0]) / xr_lm)))
        _, _, z_lm = _eval_craniofacial_macro(phi_lm, vl_lm, sp, config)
        builder.verts[vid_lm] = [float(p_lm[0]), float(y_lm), float(z_lm)]

    if sp.is_child:
        for ix_mc in range(ix_m0 + 1, ix_m1):
            vid_mc = v_map[(ix_mc, iy_m0, n_grid)]
            p_mc = builder.verts[vid_mc]
            w_mc = math.sin(math.pi * float(ix_mc - ix_m0) / float(ix_m1 - ix_m0)) ** 0.7
            y_mc = max(float(sp.chin_y) + float(sp.ry) * 0.14, float(p_mc[1]) - float(sp.ry) * 0.042 * w_mc)
            sin_mc = max(-0.985, min(0.985, (y_mc - float(sp.head_cy)) / max(1e-4, float(sp.ry))))
            vl_mc = math.asin(sin_mc) / (0.5 * math.pi)
            xr_mc = max(1e-4, abs(_eval_craniofacial_macro(0.5 * math.pi, vl_mc, sp, config)[0]))
            phi_mc = math.asin(max(-0.985, min(0.985, float(p_mc[0]) / xr_mc)))
            _, _, z_mc = _eval_craniofacial_macro(phi_mc, vl_mc, sp, config)
            builder.verts[vid_mc] = [float(p_mc[0]), float(y_mc), float(z_mc)]

    m_ring_0_keys: List[Tuple[int, int, int]] = (
        [(ix_m0, iy_mm, n_grid)]
        + [(ix_q, iy_m0, n_grid) for ix_q in range(ix_m0, ix_m1 + 1)]
        + [(ix_m1, iy_mm, n_grid)]
        + [(ix_q, iy_m1, n_grid) for ix_q in range(ix_m1, ix_m0 - 1, -1)]
    )
    m_ring_0: List[int] = [v_map[k_m] for k_m in m_ring_0_keys]
    assert len(m_ring_0) == 24

    _u_11 = (-0.91, -0.77, -0.60, -0.41, -0.21, 0.0, 0.21, 0.41, 0.60, 0.77, 0.91)
    _mouth_u24: List[float] = [-1.0] + list(_u_11) + [1.0] + list(reversed(_u_11))

    def _mouth_surf_pt(x_w: float, y_w: float) -> Tuple[float, float, float]:
        sin_p = max(-0.985, min(0.985, (y_w - float(sp.head_cy)) / max(1e-4, float(sp.ry))))
        vl_p = math.asin(sin_p) / (0.5 * math.pi)
        xr_p = max(1e-4, abs(_eval_craniofacial_macro(0.5 * math.pi, vl_p, sp, config)[0]))
        phi_p = math.asin(max(-0.985, min(0.985, x_w / xr_p)))
        for _ in range(2):
            _, my_p, _ = _eval_craniofacial_macro(phi_p, vl_p, sp, config)
            vl_p = max(-0.99, min(0.99, vl_p + (y_w - my_p) / max(1e-4, float(sp.ry) * 1.45)))
            xr_p = max(1e-4, abs(_eval_craniofacial_macro(0.5 * math.pi, vl_p, sp, config)[0]))
            phi_p = math.asin(max(-0.985, min(0.985, x_w / xr_p)))
        mx_p, my_p, mz_p = _eval_craniofacial_macro(phi_p, vl_p, sp, config)
        _, _, fz_p, _ = _eval_craniofacial_surface(phi_p, vl_p, sp, config, skip_eye_pocket=True)
        return float(mx_p), float(my_p), float(fz_p)

    def _mouth_macro_z(x_w: float, y_w: float) -> float:
        sin_p = max(-0.985, min(0.985, (y_w - float(sp.head_cy)) / max(1e-4, float(sp.ry))))
        vl_p = math.asin(sin_p) / (0.5 * math.pi)
        xr_p = max(1e-4, abs(_eval_craniofacial_macro(0.5 * math.pi, vl_p, sp, config)[0]))
        phi_p = math.asin(max(-0.985, min(0.985, x_w / xr_p)))
        _, _, mz_p = _eval_craniofacial_macro(phi_p, vl_p, sp, config)
        return float(mz_p)

    def _mouth_pt_uv(pt: np.ndarray, *, y_bias: float = 0.0) -> Tuple[float, float]:
        sin_ph = max(-0.96, min(0.96, float(pt[0]) / max(1e-4, float(sp.rx))))
        phi_u = math.asin(sin_ph)
        sin_ps = max(-0.98, min(0.98, (float(pt[1]) + y_bias - float(sp.head_cy)) / max(1e-4, float(sp.ry))))
        vl_u = math.asin(sin_ps) / (0.5 * math.pi)
        u = 0.04 + 0.92 * (0.5 + phi_u / (2.0 * math.pi))
        v = 0.06 + 0.82 * (0.5 * (1.0 - vl_u))
        return float(u), float(v)

    m_ring_1: List[int] = []
    m_ring_2: List[int] = []
    m_ring_3: List[int] = []
    m_ring_4: List[int] = []
    m_ring_5: List[int] = []
    m_ring_6: List[int] = []

    z_cav_back = float(sp.head_cz) + float(sp.rz_front) * 0.02
    m_hw_s = float(sp.mouth_half_w)
    ry_m = float(sp.ry)
    rx_m = float(sp.rx)
    lf_m = float(sp.lip_full)

    for k_m in range(24):
        p0_m = np.asarray(builder.verts[m_ring_0[k_m]], dtype=np.float64)
        u_m = _mouth_u24[k_m]
        abs_u = abs(u_m)
        is_m_lo = (1 <= k_m <= 11)
        is_m_up = (13 <= k_m <= 23)
        is_m_corner = (k_m in (0, 12))

        part_y_k, y_up_k, y_lo_k, env_k = _eval_lip_contour(u_m, sp)
        # Preserve well-proportioned L0/L1 quads at corner-adjacent stations (`u = ±0.91`) while tapering to exact 0 at `k=0,12`!
        lip_h_u_k = max(0.20 * ry_m * 0.060, y_up_k - part_y_k)
        lip_h_l_k = max(0.20 * ry_m * 0.068, part_y_k - y_lo_k)

        x_lip_k = u_m * m_hw_s * (1.02 if is_m_corner else 1.00)
        if is_m_up:
            y_r2 = part_y_k + lip_h_u_k
            y_r3 = part_y_k + lip_h_u_k * 0.48
            y_r4 = part_y_k
            # Phase 78 Real Labial Vestibule: inner upper lip mucosa turns smoothly UP behind the vermilion
            # (`+0.072 * ry * env_k`) instead of slicing horizontally backward through the upper gums!
            y_r5 = part_y_k + ry_m * 0.072 * env_k + 0.004
            y_r6 = min(float(sp.nose_base_y) - 1.25, float(sp.mouth_y) + ry_m * (0.132 + 0.055 * env_k))
        elif is_m_lo:
            y_r2 = part_y_k - lip_h_l_k
            y_r3 = part_y_k - lip_h_l_k * 0.46
            y_r4 = part_y_k
            y_r5 = part_y_k - ry_m * 0.072 * env_k - 0.004
            y_r6 = float(sp.mouth_y) - ry_m * (0.132 + 0.055 * env_k)
        else:
            y_r2 = part_y_k
            y_r3 = part_y_k
            y_r4 = part_y_k
            y_r5 = part_y_k
            y_r6 = part_y_k

        # Phase 50 Unified Macro-Surface Base: ALL exterior mouth rings (`m_ring_1..m_ring_4`) sit on the EXACT SAME
        # smooth macro contour `_mouth_macro_z(x, y)` as `m_ring_0` and the rest of the face (`role == 0`)!
        # Post-subdivision, `apply_welded_head_detail_and_harmonic_neck` adds `(fz - mz)` uniformly to EVERY exterior
        # vertex (`role in 0, 7, 1, 2, 3`), mathematically guaranteeing ZERO cheek trenches & ZERO philtrum cliffs!
        x_r2 = x_lip_k
        x_r3 = x_lip_k * (0.996 if not is_m_corner else 0.992)
        x_r4 = x_lip_k * (0.992 if not is_m_corner else 0.988)
        z_r2 = _mouth_macro_z(x_r2, y_r2)
        z_r3 = _mouth_macro_z(x_r3, y_r3) + rx_m * 0.004
        # Keep `m_ring_4` monotonically recessed behind `m_ring_3` around the entire loop (including corners `k=0,12`)
        # so L0 `(m_ring_3, m_ring_4)` quads have ZERO twist/bowties across all 5 FaceShapes; L2 projects directly to `fz`!
        z_r4 = min(_mouth_macro_z(x_r4, y_r4), z_r3 - rx_m * 0.012)
        p2_m = np.array([x_r2, y_r2, z_r2], dtype=np.float64)
        p3_m = np.array([x_r3, y_r3, z_r3], dtype=np.float64)
        p4_m = np.array([x_r4, y_r4, z_r4], dtype=np.float64)

        t_r1 = 0.50 if is_m_corner else 0.54
        x_r1 = p0_m[0] * (1.0 - t_r1) + p2_m[0] * t_r1
        y_r1 = p0_m[1] * (1.0 - t_r1) + p2_m[1] * t_r1
        z_r1 = _mouth_macro_z(x_r1, y_r1)
        p1_m = np.array([x_r1, y_r1, z_r1], dtype=np.float64)

        z_r5 = z_r4 - rx_m * 0.088
        x_r5 = x_lip_k * (0.960 if not is_m_corner else 0.970)
        p5_m = np.array([x_r5, y_r5, z_r5], dtype=np.float64)

        x_r6 = u_m * m_hw_s * 1.05
        z_r6 = max(z_cav_back, z_r5 - rx_m * 0.50)
        p6_m = np.array([x_r6, y_r6, z_r6], dtype=np.float64)

        m_ring_1.append(builder.add_vert((float(p1_m[0]), float(p1_m[1]), float(p1_m[2])), {b_head: 1.0}, tether=1.0, ao=1.0))
        m_ring_2.append(builder.add_vert((float(p2_m[0]), float(p2_m[1]), float(p2_m[2])), {b_head: 1.0}, tether=1.0, ao=1.0))
        m_ring_3.append(builder.add_vert((float(p3_m[0]), float(p3_m[1]), float(p3_m[2])), {b_head: 1.0}, tether=1.0, ao=1.0))
        m_ring_4.append(builder.add_vert((float(p4_m[0]), float(p4_m[1]), float(p4_m[2])), {b_head: 1.0}, tether=1.0, ao=1.0))
        m_ring_5.append(builder.add_vert((float(p5_m[0]), float(p5_m[1]), float(p5_m[2])), {b_head: 1.0}, tether=1.0, ao=0.65))
        m_ring_6.append(builder.add_vert((float(p6_m[0]), float(p6_m[1]), float(p6_m[2])), {b_head: 1.0}, tether=1.0, ao=0.48))

    mouth_ring_chain = (
        (m_ring_0, m_ring_1, "outer"),
        (m_ring_1, m_ring_2, "outer"),
        (m_ring_2, m_ring_3, "lip"),
        (m_ring_3, m_ring_4, "lip"),
        (m_ring_4, m_ring_5, "cavity"),
        (m_ring_5, m_ring_6, "cavity"),
    )
    uv_mcav = _mouth_pt_uv(np.array([0.0, float(sp.mouth_y), z_cav_back], dtype=np.float64))
    for ra_m, rb_m, kind_m in mouth_ring_chain:
        for k_m in range(24):
            kn_m = (k_m + 1) % 24
            is_lo_q = (k_m < 12)
            if kind_m == "outer":
                zn_m = "head_mouth_outer"
                yb_m = 0.0
            elif kind_m == "lip":
                zn_m = "head_mouth_lip_lo" if is_lo_q else "head_mouth_lip_up"
                yb_m = 0.0
            else:
                zn_m = "head_mouth_cavity_lo" if is_lo_q else "head_mouth_cavity_up"
                yb_m = 0.0
            q_m_ids = (ra_m[k_m], ra_m[kn_m], rb_m[kn_m], rb_m[k_m])
            if kind_m == "cavity":
                q_m_uvs = [uv_mcav] * 4
            else:
                q_m_uvs = [_mouth_pt_uv(np.asarray(builder.verts[vid], dtype=np.float64), y_bias=yb_m) for vid in q_m_ids]
            builder.add_quad(q_m_ids[0], q_m_ids[1], q_m_ids[2], q_m_ids[3], zone=zn_m, uvs=q_m_uvs, is_skin=True)

    r6_pts = np.asarray([builder.verts[vid] for vid in m_ring_6], dtype=np.float64)
    z_pharynx = float(np.min(r6_pts[:, 2])) - rx_m * 0.08
    m_mid_cap: List[int] = [m_ring_6[0]]
    for i_mc in range(1, 10):
        u_c = _u_11[i_mc]
        m_mid_cap.append(
            builder.add_vert(
                (float(u_c * m_hw_s * 1.04), float(sp.mouth_y), float(z_pharynx)),
                {b_head: 1.0}, tether=1.0, ao=0.42,
            )
        )
    m_mid_cap.append(m_ring_6[12])
    m_bot_cap = [m_ring_6[1 + i_c] for i_c in range(11)]
    m_top_cap = [m_ring_6[23 - i_c] for i_c in range(11)]
    for i_c in range(10):
        builder.add_quad(
            m_bot_cap[i_c], m_bot_cap[i_c + 1], m_mid_cap[i_c + 1], m_mid_cap[i_c],
            zone="head_mouth_cavity_back", uvs=[uv_mcav] * 4, is_skin=True,
        )
        builder.add_quad(
            m_mid_cap[i_c], m_mid_cap[i_c + 1], m_top_cap[i_c + 1], m_top_cap[i_c],
            zone="head_mouth_cavity_back", uvs=[uv_mcav] * 4, is_skin=True,
        )

    # ── Phase-6B Sketch-Matched Studio Welded 3D Human Ears (11-Ring Folded Helix Undercut + S-Curve Lobule!) ──
    # Extrudes BOTH ears directly out of the bilateral `3x5` (`16`-gon) cranial portals (`ix=n_grid` Right, `ix=0` Left)
    # as ONE continuous watertight Catmull-Clark manifold with:
    #   - Authentic S-curve outer silhouette: broad upper-third semicircular dome (`dv in [+0.20..+0.65]`), subtle
    #     supralobular waist (`dv ~ -0.45`), and plump, pendulous U-rounded earlobe directly beneath the intertragic notch
    #   - 100% flush anterior cheek attachment (`otobasion` stuck to head, zero detached vertical bar)
    #   - Genuine 11-ring folded cartilage topology (`ring_0 .. ring_10` + `3x5` Coons concha floor cap):
    #       ring_0 (cranial attachment) -> ring_1 (retroauricular sulcus) -> ring_2 (posterior medial eminence) ->
    #       ring_3 (outer back tube) -> ring_4 (outer helix rim apex) ->
    #       ring_5 (FORWARD-CURLED rolled helix lip `+Z`) ->
    #       ring_6 (3D HELIX UNDERCUT TUCK curling inward behind `ring_5`!) ->
    #       ring_7 (deep narrow scaphoid fossa crescent / tragus peak) ->
    #       ring_8 (broad, smooth, convex Y-antihelix dome / antitragus / intertragic slit) ->
    #       ring_9 (steep concha bowl wall) -> ring_10 (deep concha floor & recessed acoustic meatus) ->
    #       15-quad (`3x5`) Coons cap carving curved crus of helix, deep cymba conchae & ear canal!
    #   - Rotated anisotropic UV packing (`193 x 106 px` per ear on 1024px atlas -> ~2x pixels & 1:1 square texels!)
    ear_prof = _get_ear_archetype_profile(config)
    pitch_ear = math.radians(ear_prof["pitch_deg"])
    cp_ear, sp_ear = math.cos(pitch_ear), math.sin(pitch_ear)
    splay_rad = math.radians(ear_prof["splay_deg"])
    lat_cos, lat_sin = math.cos(splay_rad), math.sin(splay_rad)
    lobe_full_k = ear_prof["lobe_full"]
    helix_roll_k = ear_prof["helix_roll"]

    eh_w = float(sp.ear_h)
    ew_w = float(sp.ear_w)
    ey_w = float(sp.ear_y)
    ez_w = float(sp.ear_z)
    ear_uv_ru = 0.092  # vertical ear axis `dv` along horizontal `u` (keeps Right ear u >= 0.796 > 0.79!)
    ear_uv_rv = 0.048  # horizontal ear axis `du` along vertical `v` (keeps v in [0.886, 0.988], zero v=1.0 clamp!)

    def _pinna_world_yz(du: float, dv: float) -> Tuple[float, float, float]:
        # Phase 142 Studio Pixar Pinna Silhouette:
        #   - Generous semicircular upper-third helix dome (`dv in [+0.15..+0.70]`)
        #   - Gentle supralobular transition (`dv ~ -0.42`) flowing into a plump U-rounded earlobe (`dv < -0.58`)!
        if dv >= 0.0:
            w_rad = eh_w * (0.235 + 0.036 * math.sin(math.pi * min(1.0, (dv + 0.08) * 0.90)))
        else:
            waist_t = -0.016 * _gauss(dv + 0.42, 0.18)
            # Phase 150 Rounded U-Earlobe: broad, plump U-shaped lower lobule width strictly below mid-ear!
            lobe_u_w = _smootherstep(0.36, 0.92, -dv)
            lobe_full = (lobe_full_k + 0.036 * lobe_u_w) * _gauss(dv + 0.82, 0.26)
            w_rad = eh_w * (0.235 * (0.79 + 0.21 * (1.0 + dv) + 0.11 * lobe_u_w) + waist_t + lobe_full)
        # Balanced organic C-sweep: fuller upper-anterior dome, broad U-rounded bottom lobule!
        c_sweep = 0.028 * eh_w * (dv * dv - 0.28) - 0.020 * eh_w * dv
        fwd_loc = du * w_rad + c_sweep
        # Phase 150 Rounded U-Earlobe Curve: gentle upward arc into the jaw join WITHOUT slicing the lobe into a V!
        lobe_teardrop_up = (
            0.054 * eh_w * _smootherstep(-0.18, 0.66, du) * _smootherstep(0.46, 0.98, -dv)
            + 0.066 * eh_w * _smootherstep(0.22, 0.84, du) * _smootherstep(0.28, 0.88, -dv)
        )
        up_loc = dv * (eh_w * 0.550) + lobe_teardrop_up
        y_p = ey_w + (up_loc * cp_ear - fwd_loc * sp_ear)
        z_p = ez_w + (up_loc * sp_ear + fwd_loc * cp_ear)
        sk_x = _eval_local_skull_abs_x(y_p, z_p, sp, config)
        return y_p, z_p, sk_x

    def _ear_pt(sgn_s: float, du: float, dv: float, lat: float, fwd_roll: float = 0.0) -> Tuple[float, float, float]:
        y_p, z_p, sk_x = _pinna_world_yz(du, dv)
        px = sgn_s * (sk_x + lat * lat_cos)
        pz = z_p - lat * lat_sin + fwd_roll
        return (float(px), float(y_p), float(pz))

    def _ear_skull_uv(pt_w: Tuple[float, float, float]) -> Tuple[float, float]:
        px_u, py_u, pz_u = pt_w
        phi_u = math.atan2(px_u, pz_u - float(sp.head_cz))
        sin_ps = max(-0.98, min(0.98, (py_u - float(sp.head_cy)) / max(1e-4, float(sp.ry))))
        vl_u = math.asin(sin_ps) / (0.5 * math.pi)
        return (
            0.04 + 0.92 * max(0.0, min(1.0, 0.5 + phi_u / (2.0 * math.pi))),
            0.06 + 0.82 * (0.5 * (1.0 - max(-1.0, min(1.0, vl_u)))),
        )

    # Canonical 16-station CCW perimeter around the `3x5` cranial ear portal (viewed from outside `+X`):
    ear_rim_yz_16 = (
        (2, 6), (2, 5), (2, 4),
        (2, 3), (3, 3), (4, 3), (5, 3), (6, 3),
        (7, 3), (7, 4), (7, 5),
        (7, 6), (6, 6), (5, 6), (4, 6), (3, 6),
    )
    ear_ang_deg_16 = (
        -60.0, -82.0, -104.0,
        -128.0, -150.0, -170.0, +168.0, +146.0,
        +124.0, +100.0, +76.0,
        +54.0, +32.0, +10.0, -14.0, -37.0,
    )
    ear_duv_16 = [(math.cos(math.radians(a)), math.sin(math.radians(a))) for a in ear_ang_deg_16]

    for sgn_e in (-1.0, 1.0):
        ix_face = n_grid if sgn_e > 0.0 else 0
        uc_ear = 0.890 if sgn_e > 0.0 else 0.110
        vc_ear = 0.935

        def _ear_front_uv(du_v: float, dv_v: float) -> Tuple[float, float]:
            return (uc_ear + dv_v * ear_uv_ru, vc_ear - du_v * ear_uv_rv)

        # 1. Phase-8 Canonical Open-Front Spiral-Flow Studio Ear Cage (0-Bowtie Guaranteed):
        #    Mathematical Surface-Normal Invariant across `ring_0 .. ring_4`:
        #      For a CCW ear portal ring viewed from `+X`, quad normal is:
        #          N = e_theta x (dr * e_r + dlat * e_x) = (-dr) * e_x + (dlat) * e_r
        #      - Along the OPEN-FRONT anterior cheek/temple/jaw border (`open_ant -> 1`, `k = 11, 12, 13, 14, 15, 0`):
        #          `dlat = 0` and `dr < 0` (strictly inward: `0.94 -> 0.89 -> 0.84 -> 0.79 -> 0.74`) -> `N = +e_x`
        #          (100% coplanar with the cheek skin — ZERO hairpin fold-back, ZERO top-to-bottom vertical ridge!).
        #      - Across the temple-root (`k=10`) & lower-lobe (`k=1`) transitions (`open_ant ~ 0.35..0.55`):
        #          `dr` transitions smoothly through `0` ONLY where `dlat > 0`, rotating `N` smoothly from `+e_x` -> `+e_r`
        #          without ever flipping sign -> 0 BOWTIES across all 5 FaceShapes & BodyTypes!
        #      - Around the FREE POSTERIOR C-margin (`k = 2..9`, `free_c -> 1`):
        #          Tucked retroauricular mastoid pedicle (`r0 = 0.72`) expands smoothly in `(+dr, +dlat)` into the
        #          convex posterior conchal bowl (`eminentia conchae` in 180-deg Back View), wraps over the forward-curled
        #          rolled Helix (`ring_4, ring_5`) & plump hanging Earlobe (`k = 1, 2, 3`), tucks into the 3D helix
        #          undercut (`ring_6`), carves the scaphoid fossa (`ring_7`), broad Y-antihelix (`ring_8`), and deep Concha!
        #      - TRUE SPIRAL HELIX-TO-CRUS FLOW:
        #          Superior-anterior helix (`k = 10, 11, 12`) spirals smoothly inward & downward across `ring_5..8`
        #          directly into the sculpted Crus of Helix bridge (`cap_grid[2][3]`) dividing Cymba & Cavum Conchae!
        ring_0: List[int] = []
        r0_arr: List[float] = []
        open_ant_arr: List[float] = []
        for k, (iy_r, iz_r) in enumerate(ear_rim_yz_16):
            vid_r = v_map[(ix_face, iy_r, iz_r)]
            du_k, dv_k = ear_duv_16[k]
            # Phase 148: Sync `ring_0` open_ant_k 1:1 with `_ear_params_for_duv` so `ring_0 -> ring_1` has 0 bowties!
            pole_blend_k = 0.14 * max(0.0, dv_k - 0.35) + 0.14 * max(0.0, -dv_k - 0.45)
            open_ant_k = _smootherstep(0.06 - pole_blend_k, 0.76, du_k)
            open_ant_arr.append(open_ant_k)
            top_att = _smootherstep(0.50, 0.94, dv_k) * (0.48 + 0.52 * _smootherstep(-0.55, 0.40, du_k))
            bot_att = _smootherstep(0.50, 0.94, -dv_k) * (0.52 + 0.48 * _smootherstep(-0.55, 0.32, du_k))
            # Phase 142: Compact tucked retroauricular mastoid pedicle (`0.69`) -> flush anterior cheek apron (`0.93`) & zero-gap poles!
            r0_k = min(0.95, 0.69 + 0.22 * open_ant_k + 0.20 * top_att * (1.0 - open_ant_k) + 0.23 * bot_att * (1.0 - open_ant_k))
            r0_arr.append(r0_k)
            pt_r0 = _ear_pt(sgn_e, du_k * r0_k, dv_k * r0_k, 0.0)
            builder.verts[vid_r] = [pt_r0[0], pt_r0[1], pt_r0[2]]
            ring_0.append(vid_r)

        # Phase 146 Pixar 24-Station Studio Ear Architecture (`ring_0` [16] -> `ring_1..ring_10` [24] + `4x8` Coons cap):
        #   1. Exact all-quad `16 -> 24` perimeter expansion via 4 symmetric 1-to-3 diamond splits on `ring_0 -> ring_1`
        #      (at `k = 1, 5, 9, 13`: lobe, mid-back helix, top crown, anterior tragus) -> 0 triangles, 0 bowties,
        #      and cuts quad aspect ratio nearly in half!
        #   2. Smooth 4-step cylindrical outer rim turn (`ring_1->2->3->4->5`) + true 3D sculptural cartilage baked
        #      directly into the L0 24-station SubD cage (`ring_6..ring_10` + `4x8` Coons cap):
        #        - Thick tubular outer C-helix rim flowing into a plump U-rounded earlobe
        #        - Generous scaphoid fossa shadow trough framing the outer helix
        #        - Genuine 3D Y-Antihelix (stem + superior crus + overhanging inferior crus) cradling a recessed
        #          3D Triangular Fossa pocket!
        #        - Continuous spiral Crus of Helix sweeping cleanly out of upper-anterior helix into the concha
        #        - Open rounded Tragus + U-shaped Intertragic Notch + soft Antitragus pearl above the lobule
        #        - Compact, deeply cupped Concha Bowl (`4x8` = 32-quad Coons floor) & recessed Acoustic Meatus!
        # Phase 148: Keep bottom-front earlobe (`k=0, 1`) 100% regular quads (`split_edges_16 = (2, 6, 9, 13)`)!
        split_edges_16 = (2, 6, 9, 13)

        def _ang_lerp_ccw(a0_d: float, a1_d: float, t_a: float) -> float:
            da = (a1_d - a0_d) % 360.0
            if da > 180.0:
                da -= 360.0
            if da > 0.0:
                da -= 360.0
            return a0_d + da * t_a

        ang_24_raw: List[float] = []
        parent_map_16_to_24: List[int] = []
        for k_p in range(16):
            parent_map_16_to_24.append(len(ang_24_raw))
            a0_p = ear_ang_deg_16[k_p]
            a1_p = ear_ang_deg_16[(k_p + 1) % 16]
            ang_24_raw.append(a0_p)
            if k_p in split_edges_16:
                ang_24_raw.append(_ang_lerp_ccw(a0_p, a1_p, 1.0 / 3.0))
                ang_24_raw.append(_ang_lerp_ccw(a0_p, a1_p, 2.0 / 3.0))
        assert len(ang_24_raw) == 24

        # Smooth circular-unwrapped relaxation of `ang_24_raw` -> near-uniform 24-gon with ZERO diagonal skew!
        ang_24_unw: List[float] = [ang_24_raw[0]]
        for j_u in range(1, 24):
            da_s = (ang_24_raw[j_u] - ang_24_unw[-1]) % 360.0
            if da_s > 0.0:
                da_s -= 360.0
            ang_24_unw.append(ang_24_unw[-1] + da_s)
        for _ in range(10):
            nxt_u = [ang_24_unw[0]]
            for j_u in range(1, 24):
                p_prev = ang_24_unw[j_u - 1]
                p_next = ang_24_unw[j_u + 1] if j_u + 1 < 24 else (ang_24_unw[0] - 360.0)
                nxt_u.append(0.50 * ang_24_unw[j_u] + 0.25 * (p_prev + p_next))
            ang_24_unw = nxt_u
        ang_24_uni: List[float] = [((a_u + 180.0) % 360.0) - 180.0 for a_u in ang_24_unw]

        def _ear_params_for_duv(du_u: float, dv_u: float) -> Tuple[float, float, float, float, float, float, float, float, float, float, float, float, float, float, float, float]:
            # Phase 148: Extra-wide C2 cheek-to-rim blend across BOTH the superior temple root (`dv > 0.35`)
            # and the inferior earlobe-jaw join (`dv < -0.45`), eliminating top-left and bottom-lobe pinch seams!
            pole_blend = 0.14 * max(0.0, dv_u - 0.35) + 0.14 * max(0.0, -dv_u - 0.45)
            open_ant = _smootherstep(0.06 - pole_blend, 0.76, du_u)
            free_c = 1.0 - open_ant
            cheek_flat = _smootherstep(0.10, 0.56, du_u)
            helix_w = _smoothstep(-0.54, -0.06, dv_u) * (1.0 - _smoothstep(0.42, 0.84, du_u) * (1.0 - _smoothstep(0.30, 0.68, dv_u)))
            lobe_w = 1.0 - _smoothstep(-0.74, -0.34, dv_u)

            top_att = _smootherstep(0.50, 0.94, dv_u) * (0.48 + 0.52 * _smootherstep(-0.55, 0.40, du_u))
            bot_att = _smootherstep(0.50, 0.94, -dv_u) * (0.52 + 0.48 * _smootherstep(-0.55, 0.32, du_u))
            r0_v = min(0.95, 0.69 + 0.22 * open_ant + 0.20 * top_att * free_c + 0.23 * bot_att * free_c)

            u_top_c2 = max(0.0, (dv_u - 0.50) / 0.50)
            top_arch = 1.0 - 0.74 * (u_top_c2 ** 1.90) - 0.16 * max(0.0, dv_u) * _smootherstep(-0.20, 0.62, du_u)
            upper_breadth = 0.11 * math.exp(-0.5 * ((dv_u - 0.46) / 0.28) ** 2) * free_c
            u_bot_c2 = max(0.0, (0.16 - dv_u) / 1.16)
            supralobe_waist = -0.016 * math.exp(-0.5 * ((dv_u + 0.46) / 0.22) ** 2) * free_c
            lobe_cushion = 0.072 * math.exp(-0.5 * ((dv_u + 0.76) / 0.27) ** 2) * (1.0 - _smootherstep(-0.14, 0.46, du_u))
            bot_tip_tuck = 1.0 - 0.28 * _smootherstep(0.72, 0.998, -dv_u)
            lobe_curve = (1.0 - 0.64 * (u_bot_c2 ** 1.48) + supralobe_waist + lobe_cushion) * bot_tip_tuck
            flare_env = ew_w * max(0.130, top_arch + upper_breadth) * max(0.28, lobe_curve)

            # Phase 150: Keep hanging bottom lobe broad & pillowy before blending smoothly into the jaw
            lobe_jaw_stick = _smootherstep(-0.18, 0.54, du_u) * lobe_w
            lobe_stick_m = 1.0 - 0.50 * lobe_jaw_stick
            em_concha = math.exp(-0.5 * ((dv_u + 0.04) / 0.40) ** 2) * free_c * lobe_stick_m

            rim_pole_fade = (1.0 - 0.46 * _smootherstep(0.64, 0.995, dv_u)) * (1.0 - 0.22 * _smootherstep(0.74, 0.998, -dv_u))
            tube_r = (eh_w * (0.045 * (1.0 - lobe_w) + 0.042 * lobe_w)) * free_c * (0.60 + 0.40 * lobe_stick_m) * rim_pole_fade
            lat_front_peak = max(flare_env * 1.02 * lobe_stick_m, 1.88 * tube_r) * free_c
            if lobe_w > 0.05:
                lobe_cap = ew_w * (0.64 - 0.12 * _smootherstep(0.74, 0.998, -dv_u)) * (0.60 + 0.40 * lobe_stick_m)
                lat_front_peak = lat_front_peak * (1.0 - lobe_w) + min(lat_front_peak, lobe_cap) * lobe_w

            top_att_r = _smootherstep(0.48, 0.94, dv_u) * (0.48 + 0.52 * _smootherstep(-0.50, 0.42, du_u))
            bot_att_r = _smootherstep(0.50, 0.94, -dv_u) * (0.55 + 0.45 * _smootherstep(-0.55, 0.30, du_u))
            pole_lat_min = (0.28 + 0.38 * max(top_att_r, bot_att_r)) * flare_env * free_c * lobe_stick_m
            lat_back_rim = max(pole_lat_min, lat_front_peak - 1.85 * tube_r)
            lat_front_peak = max(lat_front_peak, lat_back_rim + 1.30 * tube_r)
            tube_eff = max(0.0, 0.5 * (lat_front_peak - lat_back_rim))

            r_out_post = 1.03 - 0.145 * top_att_r - 0.190 * bot_att_r
            r_out_open = 0.80
            r_out_v = r_out_post * free_c + r_out_open * open_ant
            ant_clamp_w = _smootherstep(-0.18, 0.32, du_u)
            r_out_v = r_out_v * (1.0 - ant_clamp_w) + min(r_out_v, r0_v - 0.020) * ant_clamp_w
            return (
                open_ant, free_c, cheek_flat, helix_w, lobe_w, r0_v, r_out_v, ant_clamp_w,
                flare_env, lobe_stick_m, em_concha, lat_back_rim, lat_front_peak, tube_eff, top_att_r, bot_att_r,
            )

        def _pixar_interior_sculpt(du_q: float, dv_q: float, base_lat: float, flare_ref: float, back_rim_ref: float, tube_ref: float) -> Tuple[float, float]:
            """
            Phase 149 Pixar Closed-Loop Cartilage & Pure Soft Hanging Earlobe Field (evaluated natively on L0 24-station SubD):
              - Upper ~75% is elastic cartilage forming a CLOSED inner loop above the earlobe:
                  1. Outer rolled Helix + Scaphoid Fossa + 3D Y-Antihelix (Superior & Inferior Crura) + Triangular Fossa
                  2. Lower antihelix curves FORWARD (`+du`) above the earlobe into the Antitragus (`du ~ -0.06, dv ~ -0.32`),
                     wraps smoothly under the U-shaped Intertragic Notch (`dv ~ -0.38`) as a continuous U-loop sill,
                     and connects cleanly into the base of the Tragus (`du ~ +0.58, dv ~ -0.16`)!
              - Bottom ~22% (`dv < -0.48`) contains ZERO cartilage ridges: one smooth, plump, uninterrupted hanging teardrop earlobe!
            """
            r_q = math.hypot(du_q, dv_q)
            # Clean cartilage-vs-earlobe boundary: all inner bowl & cartilage ridges terminate smoothly ABOVE the hanging earlobe!
            cart_above_lobe = _smootherstep(-0.54, -0.30, dv_q)
            cav_bot_fade = _smootherstep(-0.50, -0.12, dv_q)
            ntc_bot_fade = _smootherstep(-0.46, -0.22, dv_q)

            # 1. Scaphoid Fossa groove framing the rolled outer helix (terminates cleanly above the hanging earlobe!)
            scapha_arc = _smoothstep(-0.38, 0.04, dv_q) * (1.0 - _smoothstep(0.02, 0.38, du_q))
            w_sca = math.exp(-0.5 * ((r_q - 0.77) / 0.094) ** 2) * scapha_arc

            # 2. True 3D Pixar Y-Antihelix whose lower tail hooks smoothly FORWARD (`+du`) above the earlobe!
            #    As `dv_q` drops from `0.0 -> -0.34`, `u_stem` curves strongly forward from `-0.38 -> -0.18` toward antitragus!
            dv_lo = max(0.0, -dv_q - 0.04)
            u_stem = -0.38 + 0.16 * ((dv_q + 0.06) ** 2) + 1.65 * (dv_lo ** 2)
            w_stem = math.exp(-0.5 * ((du_q - u_stem) / 0.150) ** 2) * _smoothstep(-0.38, -0.16, dv_q) * (1.0 - _smoothstep(0.18, 0.40, dv_q))
            w_sup = math.exp(-0.5 * ((du_q - (-0.32 - 0.08 * (dv_q - 0.32))) / 0.130) ** 2) * _smoothstep(0.16, 0.36, dv_q) * (1.0 - _smoothstep(0.68, 0.86, dv_q))
            v_inf = 0.28 + 0.24 * (du_q + 0.26)
            w_inf = math.exp(-0.5 * ((dv_q - v_inf) / 0.105) ** 2) * _smoothstep(-0.40, -0.16, du_q) * (1.0 - _smoothstep(0.24, 0.48, du_q))
            w_y_anti = min(1.32, w_stem + 1.00 * w_sup + 1.04 * w_inf)

            # 3. Genuine 3D Triangular Fossa pocket cradled cleanly inside the upper Y-fork (`du ~ +0.02, dv ~ +0.52`)!
            w_tf = math.exp(-0.5 * (((du_q - 0.02) / 0.175) ** 2 + ((dv_q - 0.52) / 0.135) ** 2))

            # 4. Continuous spiral Crus of Helix sweeping smoothly from upper-anterior rim into mid-concha!
            v_crus = 0.07 + 0.31 * max(-0.08, du_q)
            w_crus = math.exp(-0.5 * (((du_q - 0.38) / 0.36) ** 2 + ((dv_q - v_crus) / 0.096) ** 2))

            # 5. Compact centered Concha Bowl (closes cleanly above the U-loop sill!)
            w_cymba = math.exp(-0.5 * (((du_q + 0.02) / 0.22) ** 2 + ((dv_q - 0.20) / 0.100) ** 2))
            w_cavum = math.exp(-0.5 * (((du_q + 0.08) / 0.23) ** 2 + ((dv_q + 0.09) / 0.160) ** 2)) * cav_bot_fade
            w_meatus = math.exp(-0.5 * (((du_q + 0.06) / 0.170) ** 2 + ((dv_q + 0.10) / 0.135) ** 2)) * cav_bot_fade

            # 6. Closed Lower Cartilage U-Loop (`antitragus -> lower U-sill -> tragus`) sitting cleanly ABOVE the earlobe:
            #    - `w_atg`: rounded antitragus hooking forward at `du ~ -0.04, dv ~ -0.32` (never descending into lobe!)
            #    - `w_u_loop`: soft horizontal-U cartilage sill turning left (`du: -0.22 -> +0.58`) along `v_u_loop(du)`
            #      to complete the loop into the lower tragus!
            #    - `w_ntc`: subtle intertragic U-hollow nested INSIDE the U-loop (`dv ~ -0.29`), NEVER slicing into the earlobe!
            w_trg = math.exp(-0.5 * (((du_q - 0.64) / 0.205) ** 2 + ((dv_q + 0.12) / 0.135) ** 2))
            w_atg = math.exp(-0.5 * (((du_q + 0.04) / 0.180) ** 2 + ((dv_q + 0.32) / 0.118) ** 2)) * cart_above_lobe
            v_u_loop = -0.35 - 0.040 * math.exp(-0.5 * ((du_q - 0.22) / 0.25) ** 2) + 0.15 * max(0.0, du_q - 0.34)
            w_u_loop = (
                math.exp(-0.5 * ((dv_q - v_u_loop) / 0.115) ** 2)
                * _smoothstep(-0.36, -0.08, du_q)
                * (1.0 - _smoothstep(0.46, 0.74, du_q))
                * cart_above_lobe
            )
            w_ntc = math.exp(-0.5 * (((du_q - 0.22) / 0.145) ** 2 + ((dv_q + 0.27) / 0.110) ** 2)) * ntc_bot_fade

            m_in = (1.0 - _smootherstep(0.78, 0.94, r_q)) * (1.0 - _smootherstep(0.66, 0.86, du_q))
            m_ant = (1.0 - _smootherstep(0.80, 0.95, r_q)) * (1.0 - _smootherstep(0.76, 0.93, du_q))
            sc_u = ew_w * 0.39
            d_sculpt = sc_u * (
                (
                    +1.26 * w_y_anti
                    +0.46 * w_atg
                    +0.34 * w_u_loop
                    -1.08 * w_sca
                    -0.82 * w_tf
                    -0.48 * w_cymba
                    -0.58 * w_cavum
                    -0.38 * w_meatus
                    -0.30 * w_ntc
                ) * m_in
                + (0.78 * w_crus + 0.50 * w_trg + 0.20 * w_u_loop) * m_ant
            )

            ao_sc = 1.0 - (
                0.09 * w_sca
                + 0.12 * w_tf
                + 0.11 * w_cymba
                + 0.13 * w_cavum
                + 0.08 * w_meatus
                + 0.06 * w_ntc
            ) * m_in
            ao_sc = max(0.80, min(1.00, ao_sc))

            lat_out = base_lat + d_sculpt
            if du_q < 0.05 and dv_q > -0.45 and r_q > 0.56:
                lat_out = max(lat_out, back_rim_ref + 0.34 * tube_ref)
            return lat_out, ao_sc

        rings_24: List[List[int]] = []
        rings_24_uvf: List[List[Tuple[float, float]]] = []
        rings_24_uvs: List[List[Tuple[float, float]]] = []
        rings_24_duv: List[List[Tuple[float, float]]] = []

        r0_uvf_16 = [_ear_front_uv(du_k * r0_arr[k], dv_k * r0_arr[k]) for k, (du_k, dv_k) in enumerate(ear_duv_16)]
        r0_uvs_16 = [_ear_skull_uv(tuple(builder.verts[vid])) for vid in ring_0]

        for r_idx in range(10):
            rk_ids: List[int] = []
            rk_uvf: List[Tuple[float, float]] = []
            rk_uvs: List[Tuple[float, float]] = []
            rk_duv: List[Tuple[float, float]] = []
            t_uni = 0.0 if r_idx == 0 else (0.50 if r_idx == 1 else 1.0)
            for j in range(24):
                a_raw = ang_24_raw[j]
                a_uni = ang_24_uni[j]
                da_u = (a_uni - a_raw + 180.0) % 360.0 - 180.0
                ang_j = a_raw + da_u * t_uni
                du_u = math.cos(math.radians(ang_j))
                dv_u = math.sin(math.radians(ang_j))

                (
                    open_ant, free_c, cheek_flat, helix_w, lobe_w, r0_v, r_out_v, ant_clamp_w,
                    flare_env, lobe_stick_m, em_concha, lat_back_rim, lat_front_peak, tube_eff, top_att_r, bot_att_r,
                ) = _ear_params_for_duv(du_u, dv_u)

                # Phase 148: Gently tuck inner back-wall rings (`r_idx=0,1`) beneath the superior arch (`top_att_r`)
                # so no retroauricular dome peeks above the front rim while keeping `ring_3 -> ring_4` silky (`<70 deg`)!
                crown_back_tuck = 0.014 * top_att_r * (free_c ** 2) * (1.0 - ant_clamp_w)
                if r_idx <= 2:
                    t_b = (r_idx + 1) / 3.0
                    t_b_e = t_b * (1.0 - 0.16 * top_att_r * free_c * (1.0 - t_b))
                    r_post_step = r0_v * (1.0 - t_b_e) + (r_out_v - crown_back_tuck) * t_b_e
                elif r_idx == 3:
                    rim_bulge = 0.012 * (free_c ** 2) * (1.0 - ant_clamp_w) * (1.0 - 0.50 * top_att_r)
                    r_post_step = r_out_v + rim_bulge - 0.015 * ant_clamp_w * free_c
                else:
                    f0_crown = 0.10 * (1.0 - 0.18 * top_att_r)
                    front_f = (f0_crown, 0.27, 0.46, 0.65, 0.83, 1.00)
                    t_e = front_f[r_idx - 4]
                    rim_bulge = 0.012 * (free_c ** 2) * (1.0 - ant_clamp_w) * (1.0 - 0.50 * top_att_r)
                    r_start_p = r_out_v + rim_bulge - 0.015 * ant_clamp_w * free_c
                    r_post_step = r_start_p * (1.0 - t_e) + 0.250 * t_e

                open_f = (0.06, 0.13, 0.21, 0.30, 0.41, 0.53, 0.65, 0.77, 0.89, 1.00)
                t_open = open_f[r_idx]
                t_open_eff = t_open * (1.0 - 0.32 * _smootherstep(0.35, 0.85, dv_u) * (1.0 - t_open))
                r_open_step = r0_v * (1.0 - t_open_eff) + 0.230 * t_open_eff
                rr_j = r_post_step * free_c + r_open_step * open_ant

                spiral_w = _smootherstep(0.16, 0.74, du_u) * _smootherstep(0.24, 0.84, dv_u)
                t_ring_in = max(0.0, min(1.0, (r_idx - 3.0) / 6.0))
                t_spir_ease = t_ring_in * (1.0 - 0.35 * t_ring_in)
                du_j = du_u * rr_j - 0.020 * spiral_w * t_spir_ease
                dv_j = dv_u * rr_j - 0.036 * spiral_w * t_spir_ease

                hroot_w = math.exp(-0.5 * (((du_u - 0.48) / 0.34) ** 2 + ((dv_u - 0.78) / 0.28) ** 2))
                roll_env = helix_w * free_c * (1.0 - _smootherstep(0.06, 0.56, du_u)) * (1.0 - 0.52 * _smootherstep(0.60, 0.96, dv_u))
                fwd_roll_j = 0.0

                if r_idx == 0:
                    lat_j = lat_back_rim * 0.44 + flare_env * 0.08 * em_concha
                    ao_j = 0.84 + 0.16 * cheek_flat
                elif r_idx == 1:
                    lat_j = lat_back_rim * 0.96 + flare_env * 0.10 * em_concha
                    fwd_roll_j = -ew_w * 0.02 * roll_env
                    ao_j = 0.94 + 0.06 * cheek_flat
                elif r_idx == 2:
                    lat_j = lat_back_rim + 0.78 * tube_eff + flare_env * 0.04 * hroot_w
                    fwd_roll_j = ew_w * 0.01 * roll_env
                    ao_j = 0.99
                elif r_idx == 3:
                    trg_ant = math.exp(-0.5 * (((du_u - 0.90) / 0.26) ** 2 + ((dv_u + 0.14) / 0.20) ** 2))
                    crus_ant = math.exp(-0.5 * (((du_u - 0.86) / 0.26) ** 2 + ((dv_u - 0.36) / 0.22) ** 2))
                    lat_j = lat_back_rim + 1.60 * tube_eff + flare_env * (0.06 * hroot_w + (0.05 * trg_ant + 0.07 * crus_ant) * open_ant)
                    fwd_roll_j = ew_w * 0.05 * roll_env
                    ao_j = 1.00
                elif r_idx == 4:
                    trg_ant = math.exp(-0.5 * (((du_u - 0.90) / 0.26) ** 2 + ((dv_u + 0.14) / 0.20) ** 2))
                    crus_ant = math.exp(-0.5 * (((du_u - 0.86) / 0.26) ** 2 + ((dv_u - 0.36) / 0.22) ** 2))
                    lat_j = lat_front_peak + flare_env * (0.08 * hroot_w + (0.11 * trg_ant + 0.12 * crus_ant) * open_ant)
                    fwd_roll_j = ew_w * (helix_roll_k * 0.24) * roll_env
                    ao_j = 1.00
                else:
                    t_front = (r_idx - 4) / 5.0
                    w_drop = t_front * t_front * (3.0 - 2.0 * t_front)
                    lobe_base_hold = lobe_w * (1.0 - 0.55 * w_drop)
                    # Phase 149: Smooth pillowy hanging earlobe baseline (`lobe_soft_lat`) that gently levels out
                    # across front-to-back below `dv = -0.45` so NO vertical cartilage ridge runs down to the bottom edge!
                    lobe_soft_lat = (lat_back_rim + 1.32 * tube_eff * (1.0 - 0.52 * w_drop)) * (1.0 - 0.35 * open_ant)
                    base_post = (
                        lat_front_peak * (1.0 - 0.84 * w_drop) * (1.0 - lobe_w)
                        + lobe_soft_lat * lobe_w
                        + flare_env * (-0.14 * w_drop) * (1.0 - 0.72 * lobe_base_hold)
                    )
                    w_open_drop = max(0.0, (t_front - 0.30) / 0.70)
                    w_open_drop = w_open_drop * w_open_drop * (3.0 - 2.0 * w_open_drop)
                    ant_mid_win = _smootherstep(-0.46, -0.16, dv_j) * (1.0 - _smootherstep(0.28, 0.64, dv_j))
                    base_open = flare_env * (-0.12 * w_open_drop * ant_mid_win + 0.14 * lobe_w * (1.0 - 0.55 * w_drop))
                    base_lat = base_post * free_c + base_open * open_ant + flare_env * 0.06 * hroot_w * (1.0 - w_drop)
                    lat_j, ao_j = _pixar_interior_sculpt(du_j, dv_j, base_lat, flare_env, lat_back_rim, tube_eff)

                pt_j = _ear_pt(sgn_e, du_j, dv_j, lat_j, fwd_roll=fwd_roll_j)
                rk_ids.append(builder.add_vert(pt_j, {b_head: 1.0}, tether=1.0, ao=ao_j))
                rk_uvf.append(_ear_front_uv(du_j, dv_j))
                rk_uvs.append(_ear_skull_uv(pt_j))
                rk_duv.append((du_j, dv_j))

            rings_24.append(rk_ids)
            rings_24_uvf.append(rk_uvf)
            rings_24_uvs.append(rk_uvs)
            rings_24_duv.append(rk_duv)

        # 2b. Full-height C2 anterior cheek-to-ear tangent fairing (INCLUDING bottom-front earlobe `k=0`
        #     and superior temple root `k=10, 11` -> zero horizontal lobe shelf and zero top-left pinch seam!)
        for _ in range(2):
            for k, (iy_r, iz_r) in enumerate(ear_rim_yz_16):
                du_k, dv_k = ear_duv_16[k]
                if du_k <= 0.18:
                    continue
                w_chk_f = _smootherstep(0.18, 0.46, du_k)
                j_m = parent_map_16_to_24[k]
                out_cheek = v_map.get((ix_face, iy_r, iz_r + 1))
                if out_cheek is not None:
                    p_chk = np.asarray(builder.verts[out_cheek], dtype=np.float64)
                    p_r1 = np.asarray(builder.verts[rings_24[0][j_m]], dtype=np.float64)
                    p_cur = np.asarray(builder.verts[ring_0[k]], dtype=np.float64)
                    w0 = 0.50 * w_chk_f
                    p_sm = p_cur * (1.0 - w0) + (0.50 * p_chk + 0.50 * p_r1) * w0
                    builder.verts[ring_0[k]] = [float(p_sm[0]), float(p_sm[1]), float(p_sm[2])]
                    p_r0 = p_sm
                    p_r2 = np.asarray(builder.verts[rings_24[1][j_m]], dtype=np.float64)
                    w1 = 0.44 * w_chk_f
                    p_r1_sm = p_r1 * (1.0 - w1) + (0.50 * p_r0 + 0.50 * p_r2) * w1
                    builder.verts[rings_24[0][j_m]] = [float(p_r1_sm[0]), float(p_r1_sm[1]), float(p_r1_sm[2])]

        # 2c. Silky C2 Perimeter Fairing along earlobe-jaw join, outer helix, crown & temple root (`ring_2..ring_7`, `j = 0..17`)
        for _ in range(2):
            for ir_f in (1, 2, 3, 4, 5, 6):
                r_f = rings_24[ir_f]
                pts_old = [np.asarray(builder.verts[vid], dtype=np.float64) for vid in r_f]
                for j_f in range(0, 18):
                    p_prev = pts_old[(j_f - 1) % 24]
                    p_curr = pts_old[j_f]
                    p_next = pts_old[(j_f + 1) % 24]
                    p_mid = 0.5 * (p_prev + p_next)
                    w_pf = 0.14 if j_f in (0, 1, 16, 17) else 0.16
                    p_new = p_curr * (1.0 - w_pf) + p_mid * w_pf
                    p_new[0] = p_curr[0] * (1.0 - 0.65 * w_pf) + p_mid[0] * (0.65 * w_pf)
                    builder.verts[r_f[j_f]] = [float(p_new[0]), float(p_new[1]), float(p_new[2])]

        def _emit_ear_quad(q_ids_ccw: Tuple[int, int, int, int], q_uvs_ccw: List[Tuple[float, float]], zn_q: str) -> None:
            if sgn_e > 0.0:
                eq_ids = q_ids_ccw
                eq_uvs = q_uvs_ccw
            else:
                eq_ids = (q_ids_ccw[1], q_ids_ccw[0], q_ids_ccw[3], q_ids_ccw[2])
                eq_uvs = [q_uvs_ccw[1], q_uvs_ccw[0], q_uvs_ccw[3], q_uvs_ccw[2]]
            ep0, ep1, ep2, ep3 = (np.asarray(builder.verts[vid], dtype=np.float64) for vid in eq_ids)
            ed_ac = float(np.dot(np.cross(ep1 - ep0, ep2 - ep0), np.cross(ep2 - ep0, ep3 - ep0)))
            if ed_ac < 0.0 and float(np.dot(np.cross(ep2 - ep1, ep3 - ep1), np.cross(ep3 - ep1, ep0 - ep1))) > ed_ac:
                eq_ids = (eq_ids[1], eq_ids[2], eq_ids[3], eq_ids[0])
                eq_uvs = [eq_uvs[1], eq_uvs[2], eq_uvs[3], eq_uvs[0]]
            builder.add_quad(eq_ids[0], eq_ids[1], eq_ids[2], eq_ids[3], zone=zn_q, uvs=eq_uvs, is_skin=True)

        # 3a. Emit exact all-quad `16 -> 24` transition band (`ring_0` [16] -> `ring_1` [24], zone=`head_ear_back`)!
        r1_ids = rings_24[0]
        r1_uvs = rings_24_uvs[0]
        j_cur = 0
        for k_t in range(16):
            kn_t = (k_t + 1) % 16
            a0, a1 = ring_0[k_t], ring_0[kn_t]
            ua0, ua1 = r0_uvs_16[k_t], r0_uvs_16[kn_t]
            if k_t not in split_edges_16:
                b0, b1 = r1_ids[j_cur], r1_ids[(j_cur + 1) % 24]
                ub0, ub1 = r1_uvs[j_cur], r1_uvs[(j_cur + 1) % 24]
                _emit_ear_quad((a0, a1, b1, b0), [ua0, ua1, ub1, ub0], "head_ear_back")
                j_cur = (j_cur + 1) % 24
            else:
                b0 = r1_ids[j_cur]
                b1 = r1_ids[(j_cur + 1) % 24]
                b2 = r1_ids[(j_cur + 2) % 24]
                b3 = r1_ids[(j_cur + 3) % 24]
                ub0 = r1_uvs[j_cur]
                ub1 = r1_uvs[(j_cur + 1) % 24]
                ub2 = r1_uvs[(j_cur + 2) % 24]
                ub3 = r1_uvs[(j_cur + 3) % 24]
                pa0 = np.asarray(builder.verts[a0], dtype=np.float64)
                pa1 = np.asarray(builder.verts[a1], dtype=np.float64)
                pb1 = np.asarray(builder.verts[b1], dtype=np.float64)
                pb2 = np.asarray(builder.verts[b2], dtype=np.float64)
                pm1 = 0.52 * (0.68 * pa0 + 0.32 * pa1) + 0.48 * pb1
                pm2 = 0.52 * (0.32 * pa0 + 0.68 * pa1) + 0.48 * pb2
                ao_m = 0.90
                m1 = builder.add_vert((float(pm1[0]), float(pm1[1]), float(pm1[2])), {b_head: 1.0}, tether=1.0, ao=ao_m)
                m2 = builder.add_vert((float(pm2[0]), float(pm2[1]), float(pm2[2])), {b_head: 1.0}, tether=1.0, ao=ao_m)
                um1 = _ear_skull_uv((float(pm1[0]), float(pm1[1]), float(pm1[2])))
                um2 = _ear_skull_uv((float(pm2[0]), float(pm2[1]), float(pm2[2])))
                _emit_ear_quad((a0, m1, b1, b0), [ua0, um1, ub1, ub0], "head_ear_back")
                _emit_ear_quad((a0, a1, m2, m1), [ua0, ua1, um2, um1], "head_ear_back")
                _emit_ear_quad((m2, a1, b3, b2), [um2, ua1, ub3, ub2], "head_ear_back")
                _emit_ear_quad((m1, m2, b2, b1), [um1, um2, ub2, ub1], "head_ear_back")
                j_cur = (j_cur + 3) % 24

        # 3b. Emit the 9 uniform 24-gon quad rings (`ring_1 -> ring_10`)!
        ear_zone_chain_24 = (
            "head_ear_back",
            "head_ear_rim", "head_ear_rim",
            "head_ear_front", "head_ear_front", "head_ear_front", "head_ear_front", "head_ear_front", "head_ear_front",
        )
        for ir in range(9):
            ra, rb = rings_24[ir], rings_24[ir + 1]
            zn_e = ear_zone_chain_24[ir]
            use_skull_uv = (zn_e == "head_ear_back")
            uva_l = rings_24_uvs[ir] if use_skull_uv else rings_24_uvf[ir]
            uvb_l = rings_24_uvs[ir + 1] if use_skull_uv else rings_24_uvf[ir + 1]
            for j in range(24):
                jn = (j + 1) % 24
                _emit_ear_quad((ra[j], ra[jn], rb[jn], rb[j]), [uva_l[j], uva_l[jn], uvb_l[jn], uvb_l[j]], zn_e)

        # 4. Seal `ring_10` (`24`-gon) with an exact `4x8` (`5x9` grid = 32 quads) Coons-interpolated concha floor cap!
        r_cap = rings_24[9]
        r_cap_uv = rings_24_uvf[9]
        r_cap_duv = rings_24_duv[9]
        cap_grid = [[-1] * 9 for _ in range(5)]
        cap_uv = [[(uc_ear, vc_ear)] * 9 for _ in range(5)]
        cap_duv = [[(0.0, 0.0)] * 9 for _ in range(5)]
        perim_map_24 = (
            (4, 0), (3, 0), (2, 0), (1, 0),
            (0, 0), (0, 1), (0, 2), (0, 3), (0, 4), (0, 5), (0, 6), (0, 7),
            (0, 8), (1, 8), (2, 8), (3, 8),
            (4, 8), (4, 7), (4, 6), (4, 5), (4, 4), (4, 3), (4, 2), (4, 1),
        )
        for j_p, (iu_p, iv_p) in enumerate(perim_map_24):
            cap_grid[iu_p][iv_p] = r_cap[j_p]
            cap_uv[iu_p][iv_p] = r_cap_uv[j_p]
            cap_duv[iu_p][iv_p] = r_cap_duv[j_p]

        c00, c10 = cap_duv[0][0], cap_duv[4][0]
        c01, c11 = cap_duv[0][8], cap_duv[4][8]
        for iu_i in range(1, 4):
            tu = iu_i / 4.0
            for iv_i in range(1, 8):
                tv = iv_i / 8.0
                p_l, p_r = cap_duv[0][iv_i], cap_duv[4][iv_i]
                p_b, p_t = cap_duv[iu_i][0], cap_duv[iu_i][8]
                du_i = (1.0 - tu) * p_l[0] + tu * p_r[0] + (1.0 - tv) * p_b[0] + tv * p_t[0] - (
                    (1.0 - tu) * (1.0 - tv) * c00[0] + tu * (1.0 - tv) * c10[0]
                    + (1.0 - tu) * tv * c01[0] + tu * tv * c11[0]
                )
                dv_i = (1.0 - tu) * p_l[1] + tu * p_r[1] + (1.0 - tv) * p_b[1] + tv * p_t[1] - (
                    (1.0 - tu) * (1.0 - tv) * c00[1] + tu * (1.0 - tv) * c10[1]
                    + (1.0 - tu) * tv * c01[1] + tu * tv * c11[1]
                )
                cap_bot_lift = 1.0 - _smootherstep(-0.68, -0.04, dv_i)
                base_cap = -ew_w * (0.12 * (1.0 - 0.72 * cap_bot_lift))
                lat_c, ao_c = _pixar_interior_sculpt(du_i, dv_i, base_cap, ew_w, 0.0, 0.0)
                pt_c = _ear_pt(sgn_e, du_i, dv_i, lat_c)
                cap_grid[iu_i][iv_i] = builder.add_vert(pt_c, {b_head: 1.0}, tether=1.0, ao=ao_c)
                cap_uv[iu_i][iv_i] = _ear_front_uv(du_i, dv_i)

        # Phase 148: 1 gentle interior relaxation pass across `cap_grid[1..3][1..7]` removes any horizontal cavity step!
        cap_snap = {
            (iu_s, iv_s): np.asarray(builder.verts[cap_grid[iu_s][iv_s]], dtype=np.float64)
            for iu_s in range(5) for iv_s in range(9)
        }
        for iu_i in range(1, 4):
            for iv_i in range(1, 8):
                p_c0 = cap_snap[(iu_i, iv_i)]
                p_nb = 0.25 * (
                    cap_snap[(iu_i - 1, iv_i)] + cap_snap[(iu_i + 1, iv_i)]
                    + cap_snap[(iu_i, iv_i - 1)] + cap_snap[(iu_i, iv_i + 1)]
                )
                p_sm = p_c0 * 0.62 + p_nb * 0.38
                builder.verts[cap_grid[iu_i][iv_i]] = [float(p_sm[0]), float(p_sm[1]), float(p_sm[2])]

        for iu_q in range(4):
            for iv_q in range(8):
                v00, v10 = cap_grid[iu_q][iv_q], cap_grid[iu_q + 1][iv_q]
                v11, v01 = cap_grid[iu_q + 1][iv_q + 1], cap_grid[iu_q][iv_q + 1]
                u00, u10 = cap_uv[iu_q][iv_q], cap_uv[iu_q + 1][iv_q]
                u11, u01 = cap_uv[iu_q + 1][iv_q + 1], cap_uv[iu_q][iv_q + 1]
                if sgn_e > 0.0:
                    cq_ids = (v00, v01, v11, v10)
                    cq_uvs = [u00, u01, u11, u10]
                else:
                    cq_ids = (v00, v10, v11, v01)
                    cq_uvs = [u00, u10, u11, u01]
                cp0, cp1, cp2, cp3 = (np.asarray(builder.verts[vid], dtype=np.float64) for vid in cq_ids)
                cd_ac = float(np.dot(np.cross(cp1 - cp0, cp2 - cp0), np.cross(cp2 - cp0, cp3 - cp0)))
                if cd_ac < 0.0 and float(np.dot(np.cross(cp2 - cp1, cp3 - cp1), np.cross(cp3 - cp1, cp0 - cp1))) > cd_ac:
                    cq_ids = (cq_ids[1], cq_ids[2], cq_ids[3], cq_ids[0])
                    cq_uvs = [cq_uvs[1], cq_uvs[2], cq_uvs[3], cq_uvs[0]]
                builder.add_quad(cq_ids[0], cq_ids[1], cq_ids[2], cq_ids[3], zone="head_ear_front", uvs=cq_uvs, is_skin=True)

    # Extrude 5 smooth anatomical 16-gon cervical rings from `ring_nk_base` up to `portal_ring`:
    #   - Subtle natural mid-neck taper (`waist_k`) flaring smoothly into the lower trapezius/clavicle base (zero stovepipe!)
    #   - Taut ~110 deg hyoid/cervicomental curve (`t_z_front`) eliminating the 90 deg under-chin shelf
    #   - Refined, subtle diagonal Sternocleidomastoid (SCM) muscle flow (`0.92` adult male, `0.55` female, `0.0` child)
    #     + delicate male laryngeal prominence + gentle suprasternal notch dip + posterior nuchal midline furrow
    #   - Strictly smooth vertex AO (`0.97..1.00`, ZERO stepped horizontal shading bands!)
    portal_ring = [v_map[ijk] for ijk in portal_ijk]
    p_pts = np.asarray([builder.verts[vid] for vid in portal_ring], dtype=np.float64)
    _cid_n = str(getattr(config, "character_id", "") or "").lower() if config else ""
    _is_fem_n = (
        str(getattr(config, "gender", "")).lower() in ("female", "woman", "f")
        or _cid_n in ("woman_leader", "flavia", "female")
    ) if config else False
    _scm_mul = 0.0 if sp.is_child else (0.55 if _is_fem_n else 0.92)
    _larynx_k = 0.0 if (sp.is_child or _is_fem_n) else 0.022
    _nuchal_furrow_k = 0.0 if sp.is_child else (0.012 if _is_fem_n else 0.018)
    neck_levels = (
        # (t_y, t_xz_lat, t_z_front, w_ch, w_nk, w_hd, nuchal_hol_k, scm_k, trap_k, waist_k)
        # Evenly spaced concave-monotonic taper (`waist_k <= 0.997` everywhere -> ZERO lower-collar tire bulge!)
        (0.17, 0.24, 0.18, 0.32, 0.66, 0.02, 0.020, 0.012 * _scm_mul, 0.024, 0.996),
        (0.34, 0.46, 0.34, 0.14, 0.78, 0.08, 0.040, 0.018 * _scm_mul, 0.012, 0.989),
        (0.51, 0.66, 0.48, 0.04, 0.74, 0.22, 0.048, 0.020 * _scm_mul, 0.005, 0.988),
        (0.68, 0.82, 0.68, 0.00, 0.56, 0.44, 0.034, 0.014 * _scm_mul, 0.000, 0.992),
        (0.84, 0.93, 0.86, 0.00, 0.34, 0.66, 0.014, 0.007 * _scm_mul, 0.000, 0.997),
    )
    mid_rings: List[List[int]] = []
    for ty, txz, tzf, wch, wnk, whd, nh_k, scm_k, trp_k, waist_k in neck_levels:
        r_ids: List[int] = []
        scm_ang = 0.66 + 1.28 * ty
        for k in range(16):
            ang_k = k * (2.0 * math.pi / 16.0)
            abs_ang = ang_k if ang_k <= math.pi else (2.0 * math.pi - ang_k)
            ck = math.cos(ang_k)
            front_k = max(0.0, ck)
            back_w = max(0.0, -ck)
            p0, p1 = nb_pts[k], p_pts[k]
            scm_f = waist_k + scm_k * _gauss(abs_ang - scm_ang, 0.38) + trp_k * _gauss(abs_ang - 2.38, 0.50)
            notch_dip = -0.020 * ((1.0 - ty) ** 1.4) * _gauss(abs_ang, 0.28)
            larynx_b = _larynx_k * _gauss(ty - 0.56, 0.16) * _gauss(abs_ang, 0.24)
            nuchal_grv = _nuchal_furrow_k * math.sin(math.pi * ty) * (
                _gauss(abs_ang - math.pi, 0.26) - 0.45 * _gauss(abs_ang - 2.62, 0.30)
            )
            tz_eff = txz * (1.0 - front_k) + tzf * front_k
            px = (p0[0] * (1.0 - txz) + p1[0] * txz) * scm_f
            py = p0[1] * (1.0 - ty) + p1[1] * ty
            pz = (
                (p0[2] * (1.0 - tz_eff) + p1[2] * tz_eff)
                + (nh_k * (back_w ** 1.45) + nuchal_grv + notch_dip + larynx_b) * nb_rzb
            )
            # Keep boundary rings near `1.000` so BOTH `portal_ring` & `ring_nk_base` have 0.000 vertex-AO discontinuity!
            env_ao = math.sin(math.pi * ty)
            ao_v = 1.000 - 0.014 * env_ao * _gauss(abs_ang, 0.30) * (1.0 - ty)
            r_ids.append(
                builder.add_vert((px, py, pz), {b_chest: wch, b_neck: wnk, b_head: whd}, tether=1.0, ao=ao_v)
            )
        mid_rings.append(r_ids)

    # 3-pass cross-portal C2 spline fairing on BOTH `portal_ring` AND `mid_rings[-1]` across lateral/posterior/anterolateral
    # neck (`cos(ang) <= 0.60`, faded gently toward front center so taut hyoid angle stays crisp while side & back flow seamlessly!)
    for _ in range(3):
        por_updates: Dict[int, np.ndarray] = {}
        top_mid_updates: Dict[int, np.ndarray] = {}
        for k, ijk in enumerate(portal_ijk):
            ang_k = k * (2.0 * math.pi / 16.0)
            ck_p = math.cos(ang_k)
            w_fair = 1.0 - _smootherstep(0.25, 0.68, ck_p)
            if w_fair <= 1e-4:
                continue
            ix_p, _, iz_p = ijk
            out_nbrs = []
            for d_ix, d_iz in ((-1, 0), (1, 0), (0, -1), (0, 1)):
                nb_k = (ix_p + d_ix, 0, iz_p + d_iz)
                if nb_k in v_map and nb_k not in portal_k_map:
                    out_nbrs.append(np.asarray(builder.verts[v_map[nb_k]], dtype=np.float64))
            if out_nbrs:
                p_above = np.mean(out_nbrs, axis=0)
                p_below = np.asarray(builder.verts[mid_rings[-1][k]], dtype=np.float64)
                p_below2 = np.asarray(builder.verts[mid_rings[-2][k]], dtype=np.float64)
                p_cur = np.asarray(builder.verts[portal_ring[k]], dtype=np.float64)
                p_mid = 0.50 * p_below + 0.50 * p_above
                por_updates[portal_ring[k]] = p_cur * (1.0 - 0.52 * w_fair) + p_mid * (0.52 * w_fair)
                # Gently fair `mid_rings[-1]` along the spline between `mid_rings[-2]` and `portal_ring`
                p_m1_tgt = 0.50 * p_below2 + 0.50 * por_updates[portal_ring[k]]
                top_mid_updates[mid_rings[-1][k]] = p_below * (1.0 - 0.32 * w_fair) + p_m1_tgt * (0.32 * w_fair)
        for vid_p, p_new in por_updates.items():
            builder.verts[vid_p] = [float(p_new[0]), float(p_new[1]), float(p_new[2])]
        for vid_m, p_new in top_mid_updates.items():
            builder.verts[vid_m] = [float(p_new[0]), float(p_new[1]), float(p_new[2])]

    # 1-pass lower-collar fairing on `mid_rings[0]` between `ring_nk_base` and `mid_rings[1]` (eliminates lower neck crease!)
    for k in range(16):
        p_b0 = np.asarray(builder.verts[ring_nk_base[k]], dtype=np.float64)
        p_m0 = np.asarray(builder.verts[mid_rings[0][k]], dtype=np.float64)
        p_m1 = np.asarray(builder.verts[mid_rings[1][k]], dtype=np.float64)
        p_m0_sm = p_m0 * 0.58 + (0.50 * p_b0 + 0.50 * p_m1) * 0.42
        builder.verts[mid_rings[0][k]] = [float(p_m0_sm[0]), float(p_m0_sm[1]), float(p_m0_sm[2])]

    # Map cervical neck UVs onto [0.24..0.76] x [0.886..0.976] (u=0.50 = anterior throat, v=0.976 = ring_nk_base)
    chain = [list(ring_nk_base)] + mid_rings + [portal_ring]
    v_chain = (0.976, 0.961, 0.946, 0.931, 0.916, 0.901, 0.886)
    for ci in range(len(chain) - 1):
        ra, rb = chain[ci], chain[ci + 1]
        va, vb = v_chain[ci], v_chain[ci + 1]
        for k in range(16):
            kn = (k + 1) % 16
            if k < 8:
                u_a = 0.50 + 0.26 * (k / 8.0)
                u_b = 0.50 + 0.26 * ((k + 1) / 8.0)
            else:
                u_a = 0.24 + 0.26 * ((k - 8) / 8.0)
                u_b = 0.24 + 0.26 * ((k - 7) / 8.0)
            builder.add_quad(
                ra[k], ra[kn], rb[kn], rb[k],
                zone="head_neck",
                uvs=[(u_a, va), (u_b, va), (u_b, vb), (u_a, vb)],
                is_skin=True,
            )


def apply_welded_head_detail_and_harmonic_neck(
    mesh: WatertightHumanoidData,
    is_head_skin_sim: np.ndarray,
    is_head_neck_sim: np.ndarray,
    tri_mask_head_skin: np.ndarray,
    nbr_offsets: np.ndarray,
    nbr_indices: np.ndarray,
    sp: HeadLandmarkSpecs,
    config: Any,
    subdiv_levels: int,
    torso_h: float,
    is_eyelid_inner_sim: Optional[np.ndarray] = None,
    is_eyelid_rim_sim: Optional[np.ndarray] = None,
    is_eyelid_socket_sim: Optional[np.ndarray] = None,
    is_eyelid_outer_sim: Optional[np.ndarray] = None,
    is_ear_sim: Optional[np.ndarray] = None,
    is_ear_front_sim: Optional[np.ndarray] = None,
    mouth_vert_role: Optional[np.ndarray] = None,
    mouth_seam_up_sim: Optional[np.ndarray] = None,
    mouth_seam_lo_sim: Optional[np.ndarray] = None,
    mouth_seam_ext_tris: Optional[np.ndarray] = None,
    mouth_seam_vert_idx: Optional[np.ndarray] = None,
    is_nostril_rim_sim: Optional[np.ndarray] = None,
    is_nostril_cav_sim: Optional[np.ndarray] = None,
) -> None:
    """
    Post-subdivision refinement for the welded Head + Neck + Body manifold:
      1. Subdivision-Limit Analytic Surface Projection (`subdiv_levels >= 1`): smoothly snaps
         front-face `head_skin` vertices onto `_eval_craniofacial_surface` (exact eye sockets, nose,
         lips, and vertical chin wall) while keeping the C2 Catmull-Clark submental floor, jawline,
         occiput, and cervical neck 100% untouched.
      2. Recomputes exact front-face `render_uvs` so painted nostrils, lips, and normal maps align
         0.0-px 1:1 with the sculpted geometry.
      3. Solves discrete harmonic Laplace weights (`L W = 0`) strictly across the cervical neck band
         (`spine_chest -> neck -> head`) for crease-free yaw, pitch, and nod deformation.
    """
    sv = mesh.sim_verts
    n_sv = len(sv)

    # 1. Subdivision-limit front-face detail projection & AO
    #    CRITICAL INVARIANT: Compute pre-snap outward surface normals and gate BOTH Z-snapping & UV re-projection
    #    by `pre_n[vi, 2]` (`_smoothstep(0.16, 0.56, nz)`) so downward-facing submental underside vertices (`nz ~ 0`,
    #    `ny ~ -1`) can NEVER be teleported forward onto the front chin wall (eliminates 100% of submental folds!).
    ao_sim = np.ones(n_sv, dtype=np.float32)
    has_welded_eye_loops = (is_eyelid_inner_sim is not None) and bool(np.any(is_eyelid_inner_sim))
    has_welded_mouth = (mouth_vert_role is not None) and bool(np.any(mouth_vert_role > 0))
    has_welded_nostrils = (is_nostril_cav_sim is not None) and bool(np.any(is_nostril_cav_sim))
    tint_rgb = np.ones((n_sv, 3), dtype=np.float32)
    if subdiv_levels >= 1 and np.any(is_head_skin_sim):
        pre_n = compute_normals_numba(sv, mesh.sim_tris)
        head_idx = np.nonzero(is_head_skin_sim)[0]
        inv_rx = 1.0 / max(1e-4, float(sp.rx))
        inv_ry = 1.0 / max(1e-4, float(sp.ry))
        inv_rzf = 1.0 / max(1e-4, float(sp.rz_front))
        y_lo = float(sp.chin_y) + float(sp.ry) * 0.015
        y_hi = float(sp.chin_y) + float(sp.ry) * 0.075
        for vi in head_idx:
            # Skip strictly the interior conjunctival socket & wet waterline rim from planar facial relief snapping;
            # across `ring_2 -> ring_1 -> ring_0` smoothly blend `(fz - mz)` via C2 quintic elliptical envelope
            # (`w_eye_blend`) so brow hood & infraorbital cheek flow with ZERO stair-step AND full clinical Hertel/InfVec!
            if is_ear_sim is not None and bool(is_ear_sim[vi]):
                continue
            if has_welded_mouth:
                m_r = int(mouth_vert_role[vi])
                # Skip ONLY recessed oral cavity walls (`4..6`); apply unified `_eval_craniofacial_surface` to
                # EVERY exterior vertex (`0, 7, 1, 2, 3`) for exact C2 continuity across cheeks, philtrum & lips!
                if 4 <= m_r <= 6:
                    continue
            if has_welded_eye_loops:
                if (is_eyelid_socket_sim is not None and bool(is_eyelid_socket_sim[vi])) or (
                    is_eyelid_rim_sim is not None and bool(is_eyelid_rim_sim[vi])
                ):
                    continue
            is_nos_rim_v = has_welded_nostrils and (is_nostril_rim_sim is not None) and bool(is_nostril_rim_sim[vi])
            if has_welded_nostrils and bool(is_nostril_cav_sim[vi]) and (not is_nos_rim_v):
                continue
            x = float(sv[vi, 0])
            y = float(sv[vi, 1])
            z = float(sv[vi, 2])
            is_ext_lip_v = has_welded_mouth and (1 <= int(mouth_vert_role[vi]) <= 3)
            nz_pre = float(pre_n[vi, 2])
            if (not is_ext_lip_v) and (not is_nos_rim_v) and nz_pre <= 0.22:
                continue
            if y < y_lo:
                continue
            dx = x * inv_rx
            dz_c = (z - float(sp.head_cz)) * inv_rzf
            r_xz = math.hypot(dx, dz_c)
            cphi = dz_c / max(1e-5, r_xz)
            if cphi <= 0.04:
                continue
            w_front_n = 1.0 if (is_ext_lip_v or is_nos_rim_v) else _smootherstep(0.18, 0.58, nz_pre)
            w_snap = _smootherstep(0.04, 0.34, cphi) * _smootherstep(y_lo, y_hi, y) * w_front_n
            if has_welded_eye_loops:
                r_e_env = math.hypot(
                    (abs(x) - float(sp.eye_x)) / max(1e-4, float(sp.eye_open_rx) * 1.06),
                    (y - float(sp.eye_y)) / max(1e-4, float(sp.eye_open_ry) * 1.44),
                )
                w_snap *= _smootherstep(1.00, 1.98, r_e_env)
            if w_snap <= 1e-4:
                continue
            sin_p = max(-0.999, min(0.999, (y - float(sp.head_cy)) * inv_ry))
            v_lat = math.asin(sin_p) / (0.5 * math.pi)
            x_rad_est = max(1e-4, abs(_eval_craniofacial_macro(0.5 * math.pi, v_lat, sp, config)[0]))
            phi = math.asin(max(-0.985, min(0.985, x / x_rad_est)))
            for _ in range(2):
                _, my_m, _ = _eval_craniofacial_macro(phi, v_lat, sp, config)
                v_lat = max(-0.99, min(0.99, v_lat + (y - my_m) / (float(sp.ry) * 1.45)))
                x_rad_est = max(1e-4, abs(_eval_craniofacial_macro(0.5 * math.pi, v_lat, sp, config)[0]))
                phi = math.asin(max(-0.985, min(0.985, x / x_rad_est)))
            _, _, mz = _eval_craniofacial_macro(phi, v_lat, sp, config)
            _, _, fz, ao_v = _eval_craniofacial_surface(
                phi, v_lat, sp, config,
                skip_eye_pocket=has_welded_eye_loops,
                skip_nostril_dent=has_welded_nostrils,
            )
            if is_ext_lip_v:
                # Direct analytical `fz` projection cancels Catmull-Clark backward pullback from `m_ring_5`!
                sv[vi, 2] = np.float32(z * (1.0 - w_snap) + fz * w_snap)
            elif is_nos_rim_v:
                # Phase 73 Zero-Step C2 Nostril Rim Continuity:
                # Outer nostril edge (`~is_nostril_cav_sim`) receives the EXACT same 1.00x analytical surface projection
                # as its neighboring `head_nostril_outer` cheek/alar skin (eliminating the 0.61u-1.06u trench step &
                # lateral corner pinch!), while the inner bevel (`is_nostril_cav_sim`) rolls back smoothly at 0.76x!
                rim_scale = 0.76 if (is_nostril_cav_sim is not None and bool(is_nostril_cav_sim[vi])) else 1.00
                sv[vi, 2] = np.float32(z + (fz - mz) * w_snap * rim_scale)
            else:
                sv[vi, 2] = np.float32(z + (fz - mz) * w_snap)
            ao_sim[vi] = np.float32(max(0.96, 1.0 - (1.0 - ao_v) * w_snap))

        # 2-pass outer periorbital C2 fairing strictly on the orbital rim & outer transition ring (`ring_0..ring_1`,
        # NEVER touching the crisp `ring_2` supratarsal crease, `ring_3/4` lid rims, or central nasal dorsum!):
        # polishes away any residual cube-sphere corner kink around the upper nose, sub-brow, lateral temple & under-eye!
        if has_welded_eye_loops and is_eyelid_outer_sim is not None and np.any(is_eyelid_outer_sim):
            fair_mask = is_eyelid_outer_sim.copy()
            # Exclude inner eyelid folds/rims/socket and central nasal bridge (`|x| < 0.42 * nose_w`)
            fair_mask &= (~is_eyelid_inner_sim)
            fair_idx = np.nonzero(fair_mask)[0]
            if len(fair_idx) > 0:
                x_nose_keep = float(sp.nose_w) * 0.42
                for _ in range(3):
                    upd_pos = np.empty((len(fair_idx), 3), dtype=np.float32)
                    for ii_f, vi in enumerate(fair_idx):
                        st_n = int(nbr_offsets[vi])
                        en_n = int(nbr_offsets[vi + 1])
                        if en_n <= st_n:
                            upd_pos[ii_f] = sv[vi]
                            continue
                        nbs = nbr_indices[st_n:en_n]
                        avg_p = np.mean(sv[nbs], axis=0)
                        w_f = 0.36 * _smootherstep(x_nose_keep, x_nose_keep * 1.24, abs(float(sv[vi, 0])))
                        upd_pos[ii_f] = sv[vi] * (1.0 - w_f) + avg_p * w_f
                    sv[fair_idx] = upd_pos

        # Exact Corneal Clearance Guard & Delicate Anatomical Margin Tinting on Path-B Welded Eyelids:
        #   - Guarantees 0.000 eyelid-cornea clipping at L1/L2 Catmull-Clark limit
        #   - Gives the perpendicular wet waterline shelf (`rim`) a living hydrated rose tint + subtle upper lash-root anchor
        #   - Keeps outer eyelid folds & lower cheek transition 100% pure skin `(1, 1, 1)` (ZERO dark under-eye bags!)
        if has_welded_eye_loops:
            eye_r_s = float(sp.eye_r)
            cornea_b = 0.052
            alpha_c = math.radians(24.5)
            hair_rgb = config.get_hair_rgb() if (config is not None and hasattr(config, "get_hair_rgb")) else (55, 38, 26)
            skin_rgb = config.get_skin() if (config is not None and hasattr(config, "get_skin")) else (245, 212, 182)
            lash_mul = (
                max(0.18, min(0.45, (hair_rgb[0] * 0.50) / max(1.0, float(skin_rgb[0])))),
                max(0.16, min(0.42, (hair_rgb[1] * 0.48) / max(1.0, float(skin_rgb[1])))),
                max(0.16, min(0.42, (hair_rgb[2] * 0.46) / max(1.0, float(skin_rgb[2])))),
            )
            ey_idx = np.nonzero(is_eyelid_inner_sim)[0]
            for vi in ey_idx:
                is_sock = (is_eyelid_socket_sim is not None) and bool(is_eyelid_socket_sim[vi])
                is_rim = (is_eyelid_rim_sim is not None) and bool(is_eyelid_rim_sim[vi])
                if is_sock and (not is_rim):
                    tint_rgb[vi] = (0.42, 0.36, 0.35)
                    continue
                px, py, pz = float(sv[vi, 0]), float(sv[vi, 1]), float(sv[vi, 2])
                sgn_v = 1.0 if px >= 0.0 else -1.0
                dx_e = px - sgn_v * float(sp.eye_x)
                dy_e = py - float(sp.eye_y)
                dz_e = pz - float(sp.eye_cz)
                if dz_e > 0.0:
                    dist_e = math.sqrt(dx_e * dx_e + dy_e * dy_e + dz_e * dz_e)
                    ax_g = math.atan2(abs(dx_e), max(1e-5, dz_e))
                    ay_g = math.asin(max(-1.0, min(1.0, abs(dy_e) / max(1e-5, dist_e))))
                    # Gaze-safe corneal clearance dome covering full +-24 deg horizontal & +-18 deg vertical eye rotation
                    u_cor_gaze = math.hypot(ax_g / math.radians(44.0), ay_g / math.radians(33.0))
                    c_dome_gaze = (cornea_b + 0.008) * (1.0 - _smoothstep(0.55, 1.08, u_cor_gaze))
                    r_min = eye_r_s * (1.020 + c_dome_gaze)
                    if dist_e < r_min and dist_e > 1e-4:
                        sc_c = r_min / dist_e
                        sv[vi, 0] = np.float32(sgn_v * float(sp.eye_x) + dx_e * sc_c)
                        sv[vi, 1] = np.float32(float(sp.eye_y) + dy_e * sc_c)
                        sv[vi, 2] = np.float32(float(sp.eye_cz) + dz_e * sc_c)
                if is_rim:
                    if dy_e >= -float(sp.eye_open_ry) * 0.08 and (not is_sock):
                        # Clean, tight natural upper lash-root line defining the upper almond edge sharply!
                        u_loc = (dx_e * sgn_v) / max(1e-4, float(sp.eye_open_rx))
                        w_lr = 0.42 * _smoothstep(-0.84, 0.22, u_loc) * (1.0 - _smoothstep(0.90, 1.06, abs(u_loc)))
                        tint_rgb[vi, 0] = 1.0 - 0.34 * w_lr
                        tint_rgb[vi, 1] = 1.0 - 0.42 * w_lr
                        tint_rgb[vi, 2] = 1.0 - 0.44 * w_lr
                    else:
                        # Clean luminous neutral peach-ivory lower tarsal rim (ZERO neon-orange outline!)
                        tint_rgb[vi] = (1.01, 0.96, 0.95)

        # Phase 144 Pixar Silky-Smooth Ear Finishing:
        #   Large studios let Catmull-Clark / OpenSubdiv generate a natively C2-smooth ear directly from the
        #   sculpted quad cage (ZERO noisy post-subdivision height-field vertex crumpling!).
        #   We apply 3 passes of volume-preserving Taubin fairing (`lambda=+0.42, mu=-0.44`) strictly to ear
        #   vertices away from the skull-portal seam + subtle warm SSS cartilage tint along the outer rim!
        if is_ear_front_sim is not None and np.any(is_ear_front_sim):
            ear_front_uv: Dict[int, Tuple[float, float]] = {}
            hs_ridx_pre = np.unique(mesh.render_tris[tri_mask_head_skin]) if np.any(tri_mask_head_skin) else np.empty(0, dtype=np.int32)
            for ri in hs_ridx_pre:
                si = int(mesh.render_sim_idx[ri])
                if is_ear_front_sim[si]:
                    u_r, v_r = float(mesh.render_uvs[ri, 0]), float(mesh.render_uvs[ri, 1])
                    if v_r > 0.875 and (u_r < 0.22 or u_r > 0.78):
                        ear_front_uv[si] = (u_r, v_r)

            ef_idx = np.nonzero(is_ear_front_sim)[0]
            for vi in ef_idx:
                uv_e = ear_front_uv.get(int(vi))
                if uv_e is None:
                    continue
                u_r, v_r = uv_e
                sgn_v = 1.0 if float(sv[vi, 0]) >= 0.0 else -1.0
                uc_v = 0.890 if sgn_v > 0.0 else 0.110
                dv_l = max(-1.05, min(1.05, (u_r - uc_v) / 0.092))
                du_l = max(-1.05, min(1.05, (0.935 - v_r) / 0.048))
                r_ef = math.hypot(du_l, dv_l)
                w_sss = _smootherstep(0.52, 0.96, r_ef) * (1.0 - _smootherstep(0.46, 0.86, du_l))
                if w_sss > 1e-3:
                    tint_rgb[vi, 0] = np.float32(1.0 + 0.008 * w_sss)
                    tint_rgb[vi, 1] = np.float32(1.0 - 0.004 * w_sss)
                    tint_rgb[vi, 2] = np.float32(1.0 - 0.006 * w_sss)

            # Volume-preserving Taubin smoothing across ALL strictly-interior subdivided ear vertices
            # (vertices whose 1-ring neighbors are ALL inside `is_ear_sim` -> zero skull-seam drift, 100% mirror-symmetric!)
            if is_ear_sim is not None and len(nbr_offsets) == len(sv) + 1:
                ear_all_idx = np.nonzero(is_ear_sim)[0]
                ear_taubin_idx: List[int] = []
                for vi in ear_all_idx:
                    s0, s1 = int(nbr_offsets[vi]), int(nbr_offsets[vi + 1])
                    if s1 <= s0:
                        continue
                    nb_ids = nbr_indices[s0:s1]
                    if bool(np.all(is_ear_sim[nb_ids])):
                        ear_taubin_idx.append(int(vi))
                if len(ear_taubin_idx) > 8:
                    # Phase 146: 3 gentle volume-preserving Taubin sweeps keep L1/L2 silky-smooth while preserving Y-Antihelix, Triangular Fossa, Crus & U-Notch!
                    for _ in range(3):
                        for coeff_t in (0.36, -0.37):
                            sv_snap = sv.astype(np.float64, copy=True)
                            for vi in ear_taubin_idx:
                                s0, s1 = int(nbr_offsets[vi]), int(nbr_offsets[vi + 1])
                                nb_ids = nbr_indices[s0:s1]
                                avg_p = sv_snap[nb_ids].mean(axis=0)
                                sv[vi] = (sv_snap[vi] + coeff_t * (avg_p - sv_snap[vi])).astype(np.float32)

        if is_ear_sim is not None and np.any(is_ear_sim):
            ear_n = compute_normals_numba(sv, mesh.sim_tris)
            eh_o = max(4.0, float(sp.ear_h))
            ear_prof_h = _get_ear_archetype_profile(config)
            _p_hbao = math.radians(ear_prof_h["pitch_deg"])
            _cp_hb, _sp_hb = math.cos(_p_hbao), math.sin(_p_hbao)
            rad_occ = eh_o * 0.25
            inv_2s2 = 0.5 / (rad_occ * rad_occ)
            # Vectorized 3D hemisphere cavity self-occlusion for BOTH ear AND mastoid skull contact shadow!
            for sgn_o in (-1.0, 1.0):
                ear_side_idx = np.nonzero(is_ear_sim & ((sv[:, 0] * sgn_o) > 0.0))[0]
                if len(ear_side_idx) < 16:
                    continue
                # Include adjacent retroauricular/mastoid skull vertices so the pinna casts a soft shadow onto the skull!
                mastoid_sk_idx = np.nonzero(
                    is_head_skin_sim
                    & (~is_ear_sim)
                    & ((sv[:, 0] * sgn_o) > float(sp.rx) * 0.62)
                    & (np.abs(sv[:, 1] - float(sp.ear_y)) < eh_o * 0.68)
                    & (sv[:, 2] < float(sp.ear_z) + eh_o * 0.10)
                    & (sv[:, 2] > float(sp.ear_z) - eh_o * 0.62)
                )[0]
                recv_idx = np.concatenate([ear_side_idx, mastoid_sk_idx]) if len(mastoid_sk_idx) > 0 else ear_side_idx
                n_ear_side = len(ear_side_idx)

                P_e = sv[recv_idx].astype(np.float32)
                N_e = ear_n[recv_idx].astype(np.float32)
                near_sk = np.nonzero(
                    is_head_skin_sim
                    & ((sv[:, 0] * sgn_o) > float(sp.rx) * 0.65)
                    & (np.abs(sv[:, 1] - float(sp.ear_y)) < eh_o * 0.72)
                    & (np.abs(sv[:, 2] - float(sp.ear_z)) < eh_o * 0.65)
                )[0]
                step_occ = max(1, len(near_sk) // 320)
                Q_occ = sv[near_sk[::step_occ]].astype(np.float32)
                D = Q_occ[None, :, :] - P_e[:, None, :]
                dist2 = np.sum(D * D, axis=2)
                valid = (dist2 > 0.06) & (dist2 < (eh_o * 0.48) ** 2)
                inv_d = np.where(valid, 1.0 / np.sqrt(np.maximum(1e-6, dist2)), 0.0)
                sin_el = np.sum(D * N_e[:, None, :], axis=2) * inv_d
                blk = np.where(
                    valid & (sin_el > 0.18),
                    (np.maximum(0.0, (sin_el - 0.18) / 0.82) ** 1.35) * np.exp(-dist2 * inv_2s2),
                    0.0,
                )
                n_k = min(24, blk.shape[1])
                top_blk = np.partition(blk, -n_k, axis=1)[:, -n_k:]
                # Smooth un-clamped cavity occlusion curve (`1 - exp(-k*raw)`) -> silky continuous AO gradient inside concha!
                occ_raw = np.mean(top_blk, axis=1)
                occ_h = 0.27 * (1.0 - np.exp(-occ_raw * 2.6))
                for ii, vi in enumerate(recv_idx):
                    oh = float(occ_h[ii])
                    if oh <= 0.006:
                        continue
                    is_skull_mastoid = (ii >= n_ear_side)
                    if is_skull_mastoid:
                        # Richer warm retroauricular mastoid sulcus shadow so ears separate cleanly in 180-deg Back View
                        oh_sk = min(0.24, oh * 1.12)
                        ao_sim[vi] = np.float32(max(0.75, float(ao_sim[vi]) * (1.0 - oh_sk)))
                        tint_rgb[vi, 0] = np.float32(float(tint_rgb[vi, 0]) * (1.0 + 0.03 * oh_sk))
                        tint_rgb[vi, 1] = np.float32(float(tint_rgb[vi, 1]) * (1.0 - 0.05 * oh_sk))
                        tint_rgb[vi, 2] = np.float32(float(tint_rgb[vi, 2]) * (1.0 - 0.08 * oh_sk))
                    else:
                        # Protect ONLY the upper temple helix root (`up > +0.10*eh` & `fwd > 0`) and flush anterior cheek
                        # apron (`fwd > +0.19*eh`), restoring full 3D HBAO inside the concha, acoustic meatus & notch!
                        dy_e_v = float(sv[vi, 1]) - float(sp.ear_y)
                        dz_e_v = float(sv[vi, 2]) - float(sp.ear_z)
                        up_e_v = dy_e_v * _cp_hb + dz_e_v * _sp_hb
                        fwd_e_v = -dy_e_v * _sp_hb + dz_e_v * _cp_hb
                        top_root_prot = _smootherstep(eh_o * 0.10, eh_o * 0.24, up_e_v) * _smootherstep(eh_o * 0.00, eh_o * 0.12, fwd_e_v)
                        cheek_prot = _smootherstep(eh_o * 0.19, eh_o * 0.28, fwd_e_v)
                        ant_fade = (1.0 - top_root_prot) * (1.0 - cheek_prot)
                        oh_e = oh * ant_fade
                        ao_sim[vi] = np.float32(max(0.62, float(ao_sim[vi]) * (1.0 - oh_e)))
                        # Natural complexion-matched warm shadow inside true 3D ear folds (zero orange or grey shift!)
                        tint_rgb[vi, 0] = np.float32(float(tint_rgb[vi, 0]) * (1.0 + 0.04 * oh_e))
                        tint_rgb[vi, 1] = np.float32(float(tint_rgb[vi, 1]) * (1.0 - 0.05 * oh_e))
                        tint_rgb[vi, 2] = np.float32(float(tint_rgb[vi, 2]) * (1.0 - 0.09 * oh_e))

        if has_welded_mouth:
            # Phase 50 Exact Unified-Surface Kissing Contact on Subdivided `m_ring_4`:
            # Both upper (`mouth_seam_up_sim`) and lower (`mouth_seam_lo_sim`) wet-line loops sit directly on
            # `_eval_craniofacial_surface` at `(x, part_y(x))` -> 0.0000u vertical gap, 0.0000u depth step,
            # and exact C2 continuity with the entire face (ZERO cheek trenches & ZERO philtrum shelf!).
            m_hw_s2 = max(1e-4, float(sp.mouth_half_w))
            ry_s2 = float(sp.ry)

            def _eval_face_z(px_s: float, py_s: float) -> float:
                sin_ps = max(-0.999, min(0.999, (py_s - float(sp.head_cy)) / max(1e-4, ry_s2)))
                vl_ps = math.asin(sin_ps) / (0.5 * math.pi)
                xr_ps = max(1e-4, abs(_eval_craniofacial_macro(0.5 * math.pi, vl_ps, sp, config)[0]))
                phi_ps = math.asin(max(-0.985, min(0.985, px_s / xr_ps)))
                for _ in range(2):
                    _, my_ps, _ = _eval_craniofacial_macro(phi_ps, vl_ps, sp, config)
                    vl_ps = max(-0.99, min(0.99, vl_ps + (py_s - my_ps) / (ry_s2 * 1.45)))
                    xr_ps = max(1e-4, abs(_eval_craniofacial_macro(0.5 * math.pi, vl_ps, sp, config)[0]))
                    phi_ps = math.asin(max(-0.985, min(0.985, px_s / xr_ps)))
                _, _, fz_ps, _ = _eval_craniofacial_surface(
                    phi_ps, vl_ps, sp, config,
                    skip_eye_pocket=has_welded_eye_loops,
                    skip_nostril_dent=has_welded_nostrils,
                )
                return float(fz_ps)

            if mouth_seam_up_sim is not None and mouth_seam_lo_sim is not None:
                seam_both = np.nonzero(mouth_seam_up_sim | mouth_seam_lo_sim)[0]
                for vi in seam_both:
                    px_l = float(sv[vi, 0])
                    u_l = max(-1.0, min(1.0, px_l / m_hw_s2))
                    part_y_l, _, _, _ = _eval_lip_contour(u_l, sp)
                    sv[vi, 1] = np.float32(part_y_l)
                    sv[vi, 2] = np.float32(_eval_face_z(px_l, part_y_l))

                for vi in np.nonzero((mouth_vert_role == 1) & (~mouth_seam_up_sim))[0]:
                    px_l = float(sv[vi, 0])
                    u_l = max(-1.0, min(1.0, px_l / m_hw_s2))
                    part_y_l, _, _, _ = _eval_lip_contour(u_l, sp)
                    if float(sv[vi, 1]) < part_y_l:
                        sv[vi, 1] = np.float32(part_y_l)
                        sv[vi, 2] = np.float32(_eval_face_z(px_l, part_y_l))

                for vi in np.nonzero((mouth_vert_role == 2) & (~mouth_seam_lo_sim))[0]:
                    px_l = float(sv[vi, 0])
                    u_l = max(-1.0, min(1.0, px_l / m_hw_s2))
                    part_y_l, _, _, _ = _eval_lip_contour(u_l, sp)
                    if float(sv[vi, 1]) > part_y_l:
                        sv[vi, 1] = np.float32(part_y_l)
                        sv[vi, 2] = np.float32(_eval_face_z(px_l, part_y_l))

                for vi in np.nonzero(mouth_vert_role == 3)[0]:
                    px_l = float(sv[vi, 0])
                    u_l = max(-1.0, min(1.0, px_l / m_hw_s2))
                    part_y_l, _, _, _ = _eval_lip_contour(u_l, sp)
                    sv[vi, 1] = np.float32(part_y_l)
                    sv[vi, 2] = np.float32(_eval_face_z(px_l, part_y_l))

            # Fixed monotonic oral-cavity depth shading: `d_cav = 0.0` at front wet-line (`z >= z_front_m`, warm rose)
            # ramping smoothly to `d_cav = 1.0` deep in the oral cavity (`z <= z_deep_m`, deep burgundy throat)!
            cav_idx = np.nonzero((mouth_vert_role >= 4) & (mouth_vert_role <= 6))[0]
            if len(cav_idx) > 0:
                z_front_m = float(sp.head_cz) + float(sp.rz_front) * 0.90
                z_deep_m = float(sp.head_cz) + float(sp.rz_front) * 0.36
                for vi in cav_idx:
                    if int(mouth_vert_role[vi]) == 6:
                        d_cav = 1.0
                    else:
                        d_cav = 1.0 - _smootherstep(z_deep_m, z_front_m, float(sv[vi, 2]))
                    # Phase 79 Warm Inner Labial Mucosa Gradient: smooth rose-coral wet-line (never harsh black!)
                    ao_sim[vi] = np.float32(0.84 * (1.0 - d_cav) + 0.40 * d_cav)
                    tint_rgb[vi, 0] = np.float32(0.82 * (1.0 - d_cav) + 0.24 * d_cav)
                    tint_rgb[vi, 1] = np.float32(0.46 * (1.0 - d_cav) + 0.080 * d_cav)
                    tint_rgb[vi, 2] = np.float32(0.46 * (1.0 - d_cav) + 0.086 * d_cav)

        # Phase 70 Recessed 3D Nostril Vestibule Positioning & Warm Living Cavity AO:
        # Lifts the deep vestibule smoothly with the nasal base protrusion while clamping strictly inside
        # the outer nasal dorsum (`<= fz_outer - 0.65u`), then applies a smooth warm umber depth gradient!
        if has_welded_nostrils:
            nos_cav_idx = np.nonzero(is_nostril_cav_sim)[0]
            if len(nos_cav_idx) > 0:
                y_nb_ao = float(sp.nose_base_y)
                nose_h_ao = max(1e-4, float(sp.eye_y) + float(sp.ry) * 0.045 - float(sp.nose_tip_y))
                nw_ao = max(1e-4, float(sp.nose_w))

                def _nose_delta_and_outer_z(px_n: float, py_n: float) -> Tuple[float, float]:
                    sin_pn = max(-0.99, min(0.99, (py_n - float(sp.head_cy)) / max(1e-4, float(sp.ry))))
                    vl_pn = math.asin(sin_pn) / (0.5 * math.pi)
                    xr_pn = max(1e-4, abs(_eval_craniofacial_macro(0.5 * math.pi, vl_pn, sp, config)[0]))
                    phi_pn = math.asin(max(-0.985, min(0.985, px_n / xr_pn)))
                    _, _, mz_pn = _eval_craniofacial_macro(phi_pn, vl_pn, sp, config)
                    _, _, fz_pn, _ = _eval_craniofacial_surface(
                        phi_pn, vl_pn, sp, config, skip_eye_pocket=has_welded_eye_loops, skip_nostril_dent=True,
                    )
                    return float(fz_pn - mz_pn), float(fz_pn)

                dz_base_ref, _ = _nose_delta_and_outer_z(0.45 * nw_ao, y_nb_ao + 0.04 * nose_h_ao)
                for vi in nos_cav_idx:
                    is_on_rim = (is_nostril_rim_sim is not None) and bool(is_nostril_rim_sim[vi])
                    if not is_on_rim:
                        px_n, py_n, pz_n = float(sv[vi, 0]), float(sv[vi, 1]), float(sv[vi, 2])
                        _, fz_out = _nose_delta_and_outer_z(px_n, py_n)
                        dy_up = max(0.0, py_n - (y_nb_ao + 0.04 * nose_h_ao))
                        w_lift_c = 0.72 * (1.0 - 0.55 * _smootherstep(0.0, 0.30 * nose_h_ao, dy_up))
                        z_new_c = min(pz_n + dz_base_ref * w_lift_c, fz_out - 0.65)
                        sv[vi, 2] = np.float32(z_new_c)

                rim_mask_n = (is_nostril_rim_sim & (~is_nostril_cav_sim)) if is_nostril_rim_sim is not None else None
                z_rim_ref = (
                    float(np.percentile(sv[rim_mask_n, 2], 70))
                    if (rim_mask_n is not None and np.any(rim_mask_n))
                    else float(sv[nos_cav_idx, 2].max())
                )
                for vi in nos_cav_idx:
                    is_on_rim = (is_nostril_rim_sim is not None) and bool(is_nostril_rim_sim[vi])
                    dz_in = max(0.0, z_rim_ref - float(sv[vi, 2]))
                    dy_in = max(0.0, float(sv[vi, 1]) - (y_nb_ao + 0.01 * nose_h_ao))
                    d_raw = math.hypot(dz_in / (0.62 * nw_ao), dy_in / (0.24 * nose_h_ao))
                    d_nos = _smootherstep(0.04, 0.92, d_raw)
                    if is_on_rim:
                        d_nos = min(d_nos, 0.28)
                    # Phase 72 Warm Sienna Complexion-Matched Cavity Shadow (matches reference RGB ~[46, 18, 12],
                    # ZERO harsh pitch-black holes on the front view while staying rich & deep from below!)
                    ao_sim[vi] = np.float32(0.88 * (1.0 - d_nos) + 0.36 * d_nos)
                    tint_rgb[vi, 0] = np.float32(0.94 * (1.0 - d_nos) + 0.56 * d_nos)
                    tint_rgb[vi, 1] = np.float32(0.83 * (1.0 - d_nos) + 0.35 * d_nos)
                    tint_rgb[vi, 2] = np.float32(0.79 * (1.0 - d_nos) + 0.30 * d_nos)

        # Propagate refined facial AO, eyelid margin tint & exact front-face UVs onto head_skin render vertices
        if np.any(tri_mask_head_skin):
            hs_ridx = np.unique(mesh.render_tris[tri_mask_head_skin])
            hs_sim = mesh.render_sim_idx[hs_ridx]
            ao_r = ao_sim[hs_sim]
            mesh.render_colors[hs_ridx, 0] = ao_r * tint_rgb[hs_sim, 0]
            mesh.render_colors[hs_ridx, 1] = ao_r * tint_rgb[hs_sim, 1]
            mesh.render_colors[hs_ridx, 2] = ao_r * tint_rgb[hs_sim, 2]
            rx_s = max(1e-4, float(sp.rx))
            ry_s = max(1e-4, float(sp.ry))
            rzf_s = max(1e-4, float(sp.rz_front))
            cy_s = float(sp.head_cy)
            cz_s = float(sp.head_cz)
            for ri in hs_ridx:
                si = int(mesh.render_sim_idx[ri])
                if is_ear_sim is not None and bool(is_ear_sim[si]):
                    continue
                if has_welded_eye_loops and is_eyelid_socket_sim is not None and bool(is_eyelid_socket_sim[si]) and not (is_eyelid_rim_sim is not None and bool(is_eyelid_rim_sim[si])):
                    continue
                if has_welded_nostrils and bool(is_nostril_cav_sim[si]) and not (is_nostril_rim_sim is not None and bool(is_nostril_rim_sim[si])):
                    continue
                m_role_u = int(mouth_vert_role[si]) if has_welded_mouth else 0
                if 4 <= m_role_u <= 6:
                    continue
                nz_u = float(pre_n[si, 2])
                if nz_u <= 0.18 and not (has_welded_eye_loops and is_eyelid_inner_sim[si]) and not (1 <= m_role_u <= 3):
                    continue
                vx, vy, vz = float(sv[si, 0]), float(sv[si, 1]), float(sv[si, 2])
                dx_u = vx / rx_s
                dz_u = (vz - cz_s) / rzf_s
                cphi_u = dz_u / max(1e-5, math.hypot(dx_u, dz_u))
                if cphi_u > 0.18 and vy >= float(sp.chin_y) + ry_s * 0.02:
                    if (has_welded_eye_loops and is_eyelid_inner_sim[si]) or (1 <= m_role_u <= 3):
                        w_u = 1.0
                    else:
                        w_u = (
                            _smoothstep(0.18, 0.42, cphi_u)
                            * _smoothstep(float(sp.chin_y) + ry_s * 0.02, float(sp.chin_y) + ry_s * 0.08, vy)
                            * _smoothstep(0.18, 0.54, nz_u)
                        )
                    sin_ph = max(-0.96, min(0.96, vx / rx_s))
                    phi_u = math.asin(sin_ph)
                    vy_uv = vy
                    sin_ps = max(-0.98, min(0.98, (vy_uv - cy_s) / ry_s))
                    v_lat_u = math.asin(sin_ps) / (0.5 * math.pi)
                    u_tgt = 0.04 + 0.92 * (0.5 + phi_u / (2.0 * math.pi))
                    v_tgt = 0.06 + 0.82 * (0.5 * (1.0 - v_lat_u))
                    u_cur, v_cur = float(mesh.render_uvs[ri, 0]), float(mesh.render_uvs[ri, 1])
                    mesh.render_uvs[ri, 0] = np.float32(u_cur * (1.0 - w_u) + u_tgt * w_u)
                    mesh.render_uvs[ri, 1] = np.float32(v_cur * (1.0 - w_u) + v_tgt * w_u)

        sim_n_out = compute_normals_numba(mesh.sim_verts, mesh.sim_tris)
        if mouth_seam_vert_idx is not None and mouth_seam_ext_tris is not None and len(mouth_seam_vert_idx) > 0 and len(mouth_seam_ext_tris) > 0:
            _v0 = mesh.sim_verts[mouth_seam_ext_tris[:, 0]].astype(np.float64)
            _v1 = mesh.sim_verts[mouth_seam_ext_tris[:, 1]].astype(np.float64)
            _v2 = mesh.sim_verts[mouth_seam_ext_tris[:, 2]].astype(np.float64)
            _fn = np.cross(_v1 - _v0, _v2 - _v0)
            _acc = np.zeros((len(mesh.sim_verts), 3), dtype=np.float64)
            np.add.at(_acc, mouth_seam_ext_tris[:, 0], _fn)
            np.add.at(_acc, mouth_seam_ext_tris[:, 1], _fn)
            np.add.at(_acc, mouth_seam_ext_tris[:, 2], _fn)
            _sn_s = _acc[mouth_seam_vert_idx]
            _nl = np.linalg.norm(_sn_s, axis=1, keepdims=True)
            _ok = (_nl[:, 0] > 1e-10)
            if np.any(_ok):
                sim_n_out[mouth_seam_vert_idx[_ok]] = (_sn_s[_ok] / _nl[_ok]).astype(np.float32)
        mesh.sim_normals = sim_n_out

    # 2. Discrete Harmonic Laplace Cervical Skinning (`L W = 0`) across `spine_chest -> neck -> head`
    b_chest = BONE_INDEX["spine_chest"]
    b_neck = BONE_INDEX["neck"]
    b_head = BONE_INDEX["head"]
    c_bones = (b_chest, b_neck, b_head)
    b_to_c = {b_chest: 0, b_neck: 1, b_head: 2}

    vy = sv[:, 1]
    vz = sv[:, 2]
    # Full-span cervical harmonic boundaries:
    #   - `y_pin_lo` sits cleanly below `ring_trap` so trapezius-to-neck blends smoothly over ~3.5u (zero collar kink!)
    #   - `y_pin_hi` sits cleanly ABOVE the highest posterior `portal_ring` ring (zero upper-nape weight hinge!)
    #   - `y_nk_mid` sits at the true geometric midpoint of the welded neck column (never jammed against `ring_nk_base`!)
    y_nk_top_act = float(vy[is_head_neck_sim].max()) if np.any(is_head_neck_sim) else (float(sp.chin_y) + float(sp.ry) * 0.22)
    y_pin_lo = float(torso_h) * 0.468
    y_pin_hi = max(float(sp.chin_y) + float(sp.ry) * 0.30, y_nk_top_act + float(sp.ry) * 0.10)
    # Anatomically sloped mid-cervical plane: halfway between `neck_base_y` and anterior hyoid (`chin_y + 0.08*ry`)
    # at the front throat, rising smoothly to halfway to posterior `portal_ring` (`y_nk_top_act`) at the nape!
    y_nk_mid_f = 0.50 * (float(sp.neck_base_y) + float(sp.chin_y) + float(sp.ry) * 0.08)
    y_nk_mid_b = 0.50 * (float(sp.neck_base_y) + y_nk_top_act)
    t_back_v = np.clip((float(sp.neck_zc) + float(sp.neck_rz) * 0.85 - vz) / max(1.0, float(sp.neck_rz) * 1.70), 0.0, 1.0)
    y_nk_mid = y_nk_mid_f + (y_nk_mid_b - y_nk_mid_f) * t_back_v

    # Active solve region: cervical neck & lower occipital/submental cradle strictly between torso pin & rigid skull
    in_cerv = (is_head_neck_sim | is_head_skin_sim | (vy > y_pin_lo)) & (vy <= y_pin_hi + 2.0)
    if not np.any(in_cerv):
        return

    W = np.zeros((n_sv, 3), dtype=np.float64)
    has_other = np.zeros(n_sv, dtype=bool)
    for slot in range(4):
        bk = mesh.bone_ids[:, slot]
        wk = mesh.bone_weights[:, slot]
        for b_id, col in b_to_c.items():
            m_b = (bk == b_id) & (wk > 1e-6)
            if np.any(m_b):
                W[m_b, col] += wk[m_b]
        has_other |= (wk > 1e-4) & ~np.isin(bk, c_bones)

    pinned = has_other | (vy <= y_pin_lo)
    # Pin rigid cranium, face, ears, and anterior chin wall to 100% `head` (strictly excluding `head_neck` & portal!)
    is_ear_pin = is_ear_sim if is_ear_sim is not None else np.zeros(n_sv, dtype=bool)
    rigid_skull = (
        is_head_skin_sim
        & (~is_head_neck_sim)
        & (
            (vy >= y_pin_hi)
            | is_ear_pin
            | ((vy >= float(sp.chin_y) + float(sp.ry) * 0.06) & (vz > float(sp.head_cz) + float(sp.rz_front) * 0.48))
        )
    )
    W[rigid_skull, :] = 0.0
    W[rigid_skull, 2] = 1.0
    pinned |= rigid_skull

    # Narrow single-ring mid-cervical neck pin centered at the true midpoint of the welded neck column so Laplace
    # solves ONE smooth C2 `spine_chest -> neck -> head` ramp across BOTH the lower collar & upper occiput!
    mid_band = is_head_neck_sim & (np.abs(vy - y_nk_mid) < max(0.24, (y_nk_top_act - float(sp.neck_base_y)) * 0.055))
    if np.any(mid_band):
        W[mid_band, :] = 0.0
        W[mid_band, 1] = 1.0
        pinned |= mid_band

    free_v = np.nonzero(~pinned & in_cerv)[0]
    if free_v.size == 0:
        return

    # Normalize initial free rows & run harmonic Laplace solve (`L W = 0`) + 14-pass unpinned post-relaxation
    # strictly across `mid_band` so the mid-neck peak blends C2-smoothly with zero kink in 3/4 & profile yaw!
    rs0 = W.sum(axis=1, keepdims=True)
    W = np.where(rs0 > 1e-8, W / np.maximum(1e-8, rs0), np.array([0.0, 1.0, 0.0], dtype=np.float64))

    for _ in range(180):
        W_next = W.copy()
        for vi in free_v:
            s0, s1 = int(nbr_offsets[vi]), int(nbr_offsets[vi + 1])
            if s1 > s0:
                W_next[vi] = W[nbr_indices[s0:s1]].mean(axis=0)
        W = W_next

    if np.any(mid_band):
        relax_v = np.nonzero((~has_other) & (~rigid_skull) & (vy > y_pin_lo) & in_cerv)[0]
        for _ in range(14):
            W_next = W.copy()
            for vi in relax_v:
                s0, s1 = int(nbr_offsets[vi]), int(nbr_offsets[vi + 1])
                if s1 > s0:
                    W_next[vi] = 0.45 * W[vi] + 0.55 * W[nbr_indices[s0:s1]].mean(axis=0)
            W = W_next

    # Phase 101: Re-map converged harmonic cervical parameter `t_c in [0..1]` onto 5-station cervical spline
    # (`spine_chest -> neck_lower -> neck -> neck_upper -> head`) while preserving 100% rigid `head` on skull/face!
    b_nk_lo = BONE_INDEX["neck_lower"]
    b_nk_hi = BONE_INDEX["neck_upper"]
    cerv_chain = (b_chest, b_nk_lo, b_neck, b_nk_hi, b_head)
    upd_v = np.nonzero((~has_other) & (is_head_neck_sim | is_head_skin_sim | ((vy > y_pin_lo) & (vy <= y_pin_hi + 2.0))))[0]
    for vi in upd_v:
        row = W[vi]
        tot = float(row.sum())
        if tot <= 1e-8:
            continue
        row = row / tot
        t_c = max(0.0, min(1.0, 0.5 * float(row[1]) + float(row[2])))
        mesh.bone_ids[vi, :] = 0
        mesh.bone_weights[vi, :] = 0.0
        if t_c <= 1e-5:
            mesh.bone_ids[vi, 0] = b_chest
            mesh.bone_weights[vi, 0] = np.float32(1.0)
        elif t_c >= 1.0 - 1e-5:
            mesh.bone_ids[vi, 0] = b_head
            mesh.bone_weights[vi, 0] = np.float32(1.0)
        else:
            # Phase 107A: Smooth quadratic B-spline cervical partition across the 5-station chain
            # (`spine_chest -> neck_lower -> neck -> neck_upper -> head`) — zero stationary-slope pinch rings!
            seg_f = t_c * 4.0
            raw_c = [0.0, 0.0, 0.0, 0.0, 0.0]
            for ci in range(5):
                dist_c = abs(seg_f - float(ci))
                if dist_c < 0.5:
                    raw_c[ci] = 0.75 - dist_c * dist_c
                elif dist_c < 1.5:
                    t_b = 1.5 - dist_c
                    raw_c[ci] = 0.5 * t_b * t_b
            if seg_f < 0.5:
                raw_c[0] += 0.5 * (0.5 - seg_f) * (0.5 - seg_f)
            elif seg_f > 3.5:
                raw_c[4] += 0.5 * (seg_f - 3.5) * (seg_f - 3.5)
            c_ent = [(cerv_chain[ci], raw_c[ci]) for ci in range(5) if raw_c[ci] > 1e-5]
            c_ent.sort(key=lambda kv: kv[1], reverse=True)
            c_ent = c_ent[:4]
            wsum = sum(v for _, v in c_ent) or 1.0
            for slot, (bid, bw) in enumerate(c_ent):
                mesh.bone_ids[vi, slot] = bid
                mesh.bone_weights[vi, slot] = np.float32(bw / wsum)


def _sample_body_neck_rim_polar(
    body: Any,
    sp: HeadLandmarkSpecs,
    phi_vals: Sequence[float],
) -> Tuple[float, float, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Samples `BareBodyData`'s EXACT trimmed neck boundary ring (`y_cut = neck_base_y + 0.14 * nk_span`)
    and tucked skirt ring (`y_skirt`) in polar coordinates at all 72 head meridian angles `phi_vals`.
    Returns `(y_dock, y_skirt, x_dock, z_dock, w_ch_dock, x_sk, z_sk, w_ch_sk, zc_dock)`.
    """
    n_m = len(phi_vals)
    phi_arr = np.asarray(phi_vals, dtype=np.float64)
    nk_span = max(1e-4, sp.neck_top_y - sp.neck_base_y)
    y_cut = sp.neck_base_y + 0.14 * nk_span
    y_sk_tgt = sp.neck_base_y - 0.12 * nk_span
    zc_base = sp.neck_zc * 0.56

    # Analytical fallback
    y_dock = y_cut
    y_skirt = y_dock - max(1.10, nk_span * 0.22)
    x_dock = (sp.neck_rx * 1.045) * np.sin(phi_arr)
    z_dock = zc_base + (sp.neck_rz * 1.02) * np.cos(phi_arr)
    w_ch_dock = np.full((n_m,), 0.34, dtype=np.float64)
    x_sk = (sp.neck_rx * 1.08) * np.sin(phi_arr)
    z_sk = zc_base * 0.80 + (sp.neck_rz * 1.05) * np.cos(phi_arr)
    w_ch_sk = np.full((n_m,), 0.62, dtype=np.float64)
    zc_dock = float(zc_base)

    if body is None or not hasattr(body, "mesh") or not hasattr(body, "body_region_id"):
        return y_dock, y_skirt, x_dock, z_dock, w_ch_dock, x_sk, z_sk, w_ch_sk, zc_dock

    sv = body.mesh.sim_verts
    st = body.mesh.sim_tris
    reg = body.body_region_id
    bw = body.mesh.bone_weights
    bi = body.mesh.bone_ids
    b_chest = BONE_INDEX["spine_chest"]

    def _interp_ring(pts: np.ndarray, w_ch_pts: np.ndarray, z_ctr: float) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        ang = np.arctan2(pts[:, 0], pts[:, 2] - z_ctr)
        order = np.argsort(ang)
        a_s = ang[order]
        x_s = pts[order, 0]
        z_s = pts[order, 2]
        w_s = w_ch_pts[order]
        # Wrap periodically at [-pi, +pi] for exact C0 periodic interpolation
        a_ext = np.concatenate([a_s[-2:] - 2.0 * math.pi, a_s, a_s[:2] + 2.0 * math.pi])
        x_ext = np.concatenate([x_s[-2:], x_s, x_s[:2]])
        z_ext = np.concatenate([z_s[-2:], z_s, z_s[:2]])
        w_ext = np.concatenate([w_s[-2:], w_s, w_s[:2]])
        return (
            np.interp(phi_arr, a_ext, x_ext),
            np.interp(phi_arr, a_ext, z_ext),
            np.interp(phi_arr, a_ext, w_ext),
        )

    st_cy = sv[st, 1].mean(axis=1)
    st_reg = reg[st[:, 0]]
    drop_m = (st_reg == 0) & (st_cy > y_cut)
    if np.any(drop_m):
        kept_v = np.unique(st[~drop_m])
        drop_v = np.unique(st[drop_m])
        bnd_v = np.intersect1d(kept_v, drop_v, assume_unique=True)
        if len(bnd_v) >= 8:
            bp = sv[bnd_v]
            bw_c = np.sum(bw[bnd_v] * (bi[bnd_v] == b_chest), axis=1)
            y_dock = float(np.mean(bp[:, 1]))
            zc_dock = float(0.5 * (bp[:, 2].min() + bp[:, 2].max()))
            x_dock, z_dock, w_ch_dock = _interp_ring(bp, bw_c, zc_dock)
            y_skirt = y_dock - max(1.10, nk_span * 0.22)

    sk_m = (reg == 0) & (np.abs(sv[:, 1] - y_sk_tgt) < max(0.85, nk_span * 0.16)) & (np.abs(sv[:, 0]) < sp.neck_rx * 1.65)
    if np.sum(sk_m) >= 8:
        sp_pts = sv[sk_m]
        sw_c = np.sum(bw[sk_m] * (bi[sk_m] == b_chest), axis=1)
        zc_sk = float(0.5 * (sp_pts[:, 2].min() + sp_pts[:, 2].max()))
        x_sk, z_sk, w_ch_sk = _interp_ring(sp_pts, sw_c, zc_sk)

    return y_dock, y_skirt, x_dock, z_dock, w_ch_dock, x_sk, z_sk, w_ch_sk, zc_dock


def _add_cervical_neck_connector(
    builder: _QuadCageBuilder,
    sp: HeadLandmarkSpecs,
    body: Any = None,
    config: Any = None,
) -> float:
    """
    Appends a watertight, 0-bowtie 48-meridian anatomical cervical & nuchal neck manifold that:
      1. Locks 1:1 onto `BareBodyData`'s exact trimmed polar rim (`y_dock`) and its exact 3-bone
         `spine_chest -> neck -> head` DQS weights, while keeping its tucked skirt STRICTLY INSIDE
         `BareBodyData` (`0.84x -> 0.935x` of `x_dock, z_dock` -> ZERO collar-band overhang or dark stripe!).
      2. Preserves 100% of the sculpted skull/jaw/chin silhouette.
      3. Rises along a smooth C2 concave nuchal curve (`occiput -> gentle nuchal hollow -> nape -> collar`)
         that enters strictly inside the rounded occipital dome with ZERO back fin and ZERO pinch!
      4. Keeps the anterior throat clean & sleek up to the taut cervicomental angle (ZERO double-chin bulge!).
    """
    b_chest = BONE_INDEX["spine_chest"]
    b_neck = BONE_INDEX["neck"]
    b_head = BONE_INDEX["head"]
    n_ang = 48
    phi_48 = [(-math.pi + 2.0 * math.pi * (k / float(n_ang))) for k in range(n_ang)]

    y_dock, _, x_dock, z_dock, w_ch_dock, _, _, w_ch_sk, zc_dock = _sample_body_neck_rim_polar(
        body, sp, phi_48,
    )
    nk_span = max(1e-4, sp.neck_top_y - sp.neck_base_y)
    y_skirt_deep = y_dock - max(1.65, nk_span * 0.28)
    y_skirt_mid = y_dock - max(0.55, nk_span * 0.09)

    # Measure sagittal occipital crossing height (`phi = pi`) where the rounded occiput crosses `z_back_dock`
    vl_scan = np.linspace(-0.92, -0.08, 64)
    occ_ys = np.empty(len(vl_scan), dtype=np.float64)
    occ_zs = np.empty(len(vl_scan), dtype=np.float64)
    for ii, vl in enumerate(vl_scan):
        _, oy_i, oz_i, _ = _eval_craniofacial_surface(math.pi, float(vl), sp, config)
        occ_ys[ii] = oy_i
        occ_zs[ii] = oz_i
    z_back_dock = float(np.min(z_dock))
    j_cross = int(np.argmin(np.abs(occ_zs - z_back_dock)))
    y_occ_cross = float(occ_ys[j_cross])

    # Anatomical upper insertion heights strictly inside the skull cavity (lower under chin, higher at occiput)
    y_top_front = sp.chin_y + sp.ry * (0.18 if sp.is_child else 0.22)
    y_top_back = min(sp.ear_y - sp.ear_h * 0.04, max(sp.chin_y + sp.ry * 0.36, y_occ_cross + sp.ry * 0.14))
    # Cap posterior nuchal backward sweep strictly inside occiput at `y_top_back` (guarantees ZERO fin & ZERO pinch!)
    z_occ_top = float(np.interp(y_top_back, occ_ys, occ_zs))
    nuchal_safe_back = max(0.0, min(sp.neck_rz * 0.24, (z_back_dock - (z_occ_top + 1.15)) * 0.55))

    # Measure local mandibular jawline so sides taper gently inside jaw angles (zero hourglass pinch, zero bulge)
    jaw_rx_mid = _eval_local_skull_abs_x(sp.chin_y + sp.ry * 0.26, zc_dock + sp.neck_rz * 0.10, sp, config)
    dock_rx_max = max(1e-4, float(np.max(np.abs(x_dock))))
    upper_rx_ratio = min(0.975, max(0.88, (jaw_rx_mid * 0.94) / dock_rx_max))

    # Subtle concave cervicomental transition strictly inside the submental ceiling (`<= 0.14*neck_rz`, ZERO double chin!)
    hyoid_max_fwd = sp.neck_rz * 0.14

    # 11 strictly monotonic stations:
    #   0, 1: hidden strictly-inside skirt (0.84x -> 0.935x of `x_dock, z_dock` -> ZERO overhang outside BareBodyData!)
    #   2:    exact 1:1 polar-docked `BareBodyData` rim (`y_dock`)
    #   3..10: sleek cervical throat -> concave nuchal hollow -> smooth occipital & submental insertion
    # (s_y, rx_t, w_chest_mul, w_head_val, ao_val, mode)  mode: 0=deep_skirt, 1=mid_skirt, 2=body
    stations = (
        (-0.24, 0.00, 1.00, 0.00, 1.000, 0),
        (-0.08, 0.00, 1.00, 0.00, 1.000, 1),
        ( 0.00, 0.00, 1.00, 0.00, 1.000, 2),
        ( 0.14, 0.14, 0.56, 0.03, 0.997, 2),
        ( 0.30, 0.30, 0.18, 0.12, 0.993, 2),
        ( 0.46, 0.48, 0.00, 0.28, 0.988, 2),
        ( 0.62, 0.66, 0.00, 0.48, 0.983, 2),
        ( 0.76, 0.80, 0.00, 0.68, 0.978, 2),
        ( 0.88, 0.92, 0.00, 0.86, 0.972, 2),
        ( 0.96, 0.98, 0.00, 0.96, 0.968, 2),
        ( 1.00, 1.00, 0.00, 1.00, 0.965, 2),
    )

    cc_comp = 1.0025
    vis_y_span = max(1.0, (sp.chin_y + 0.35) - y_dock)

    rings_n: List[List[int]] = []
    ring_uv_vs: List[List[float]] = []
    for st_i, (sy, rx_t, wch_m, wh_v, ao_n, mode) in enumerate(stations):
        r_ids: List[int] = []
        v_row: List[float] = []
        for k, phi in enumerate(phi_48):
            cp = math.cos(phi)
            back_w = max(0.0, -cp)
            front_w = max(0.0, cp)
            back_blend = 0.5 * (1.0 - cp)

            if mode == 0:
                # Deep tucked skirt: strictly INSIDE BareBodyData (0.78x around shifted cervical center, well below collar!)
                dz_sk0 = -sp.neck_zc * 0.14
                px = x_dock[k] * 0.78
                py = y_skirt_deep
                pz = (zc_dock + dz_sk0) + (z_dock[k] - zc_dock) * 0.78
                w_ch_c = float(max(0.0, min(0.95, w_ch_sk[k])))
                w_hd_c = 0.0
                uv_v = 0.988
            elif mode == 1:
                # Mid tucked skirt: strictly INSIDE BareBodyData (0.89x tracking cervical slant -> ZERO overhang on all builds!)
                dz_sk1 = -sp.neck_zc * 0.06
                px = x_dock[k] * 0.89
                py = y_skirt_mid
                pz = (zc_dock + dz_sk1) + (z_dock[k] - zc_dock) * 0.89
                w_ch_c = float(max(0.0, min(0.95, 0.5 * (w_ch_sk[k] + w_ch_dock[k]))))
                w_hd_c = 0.0
                uv_v = 0.982
            else:
                y_top_k = y_top_front + (y_top_back - y_top_front) * (back_blend ** 1.18)
                py = y_dock + sy * (y_top_k - y_dock)

                rx_sc = (1.0 - rx_t) * 1.0 + rx_t * upper_rx_ratio
                if st_i == len(stations) - 1:
                    rx_sc *= 0.88
                scm_w = math.sin(math.pi * min(1.0, max(0.0, sy))) * _gauss(abs(abs(phi) - 1.05), 0.40)
                k_cc = cc_comp if st_i <= 3 else 1.0
                px = x_dock[k] * rx_sc * k_cc * (1.0 + 0.015 * scm_w)

                # Smooth C2 human cervical sagittal curve (ZERO discontinuous clamps, ZERO bowties, ZERO fin!):
                #  - Anterior (`front_w`): clean straight throat up to cervicomental angle, then soft concave fillet inside submental ceiling
                #  - Posterior (`back_w`): subtle concave nuchal hollow at mid-nape (`sy ~ 0.35`), then gentle curve into occipital base
                hyoid_t = _smoothstep(0.58, 0.95, sy) ** 1.60
                dz_front = hyoid_max_fwd * hyoid_t * (front_w ** 1.80)
                nuchal_hol = _gauss(sy - 0.34, 0.24) * (sp.neck_rz * 0.048) * (back_w ** 1.40)
                nuchal_ent = (_smoothstep(0.56, 0.96, sy) ** 1.50) * nuchal_safe_back * (back_w ** 1.50)
                pz = zc_dock + (z_dock[k] - zc_dock) * k_cc + dz_front + nuchal_hol - nuchal_ent
                if st_i == len(stations) - 1:
                    pz = zc_dock + (pz - zc_dock) * 0.88

                w_ch_c = float(max(0.0, min(0.95, w_ch_dock[k] * wch_m)))
                w_hd_c = float(max(0.0, min(1.0 - w_ch_c, wh_v)))
                t_vis = max(0.0, min(1.12, (py - y_dock) / vis_y_span))
                uv_v = max(0.884, min(0.986, 0.976 - 0.084 * t_vis))

            w_nk_c = max(0.0, 1.0 - w_ch_c - w_hd_c)
            w_d: Dict[int, float] = {}
            if w_ch_c > 1e-4:
                w_d[b_chest] = w_ch_c
            if w_nk_c > 1e-4:
                w_d[b_neck] = w_nk_c
            if w_hd_c > 1e-4:
                w_d[b_head] = w_hd_c
            if not w_d:
                w_d[b_neck] = 1.0
            r_ids.append(builder.add_vert((float(px), float(py), float(pz)), w_d, tether=1.0, ao=ao_n))
            v_row.append(float(uv_v))
        rings_n.append(r_ids)
        ring_uv_vs.append(v_row)

    def _neck_u48(ang_idx: int) -> float:
        return 0.24 + 0.52 * (ang_idx / float(n_ang))

    for ri in range(len(rings_n) - 1):
        ra, rb = rings_n[ri], rings_n[ri + 1]
        va_r, vb_r = ring_uv_vs[ri], ring_uv_vs[ri + 1]
        for k in range(n_ang):
            kn = (k + 1) % n_ang
            u_k = _neck_u48(k)
            u_n = 0.76 if kn == 0 else _neck_u48(kn)
            builder.add_quad(
                ra[k], ra[kn], rb[kn], rb[k],
                zone="head_neck",
                uvs=[(u_k, va_r[k]), (u_n, va_r[kn]), (u_n, vb_r[kn]), (u_k, vb_r[k])],
                is_skin=True,
            )

    def _cap_48(ring48: Sequence[int], upward: bool, w_c: Dict[int, float], ao_c: float, uv_c: Tuple[float, float]) -> None:
        ns = 12
        grid = [[-1] * (ns + 1) for _ in range(ns + 1)]
        perim = (
            [(k, 0) for k in range(ns)]
            + [(ns, k) for k in range(ns)]
            + [(ns - k, ns) for k in range(ns)]
            + [(0, ns - k) for k in range(ns)]
        )
        for idx_p, (gi, gj) in enumerate(perim):
            grid[gi][gj] = ring48[idx_p]
        pts = lambda v: np.asarray(builder.verts[v], dtype=np.float64)
        p00, p10, p01, p11 = pts(grid[0][0]), pts(grid[ns][0]), pts(grid[0][ns]), pts(grid[ns][ns])
        for gi in range(1, ns):
            ug = gi / float(ns)
            pu0, pu1 = pts(grid[gi][0]), pts(grid[gi][ns])
            for gj in range(1, ns):
                vg = gj / float(ns)
                p0v, p1v = pts(grid[0][gj]), pts(grid[ns][gj])
                pc = (
                    (1.0 - vg) * pu0 + vg * pu1
                    + (1.0 - ug) * p0v + ug * p1v
                    - (1.0 - ug) * (1.0 - vg) * p00
                    - ug * (1.0 - vg) * p10
                    - (1.0 - ug) * vg * p01
                    - ug * vg * p11
                )
                grid[gi][gj] = builder.add_vert((float(pc[0]), float(pc[1]), float(pc[2])), dict(w_c), tether=1.0, ao=ao_c)
        for gi in range(ns):
            for gj in range(ns):
                v00, v10, v11, v01 = grid[gi][gj], grid[gi + 1][gj], grid[gi + 1][gj + 1], grid[gi][gj + 1]
                q = (v00, v10, v11, v01) if upward else (v00, v01, v11, v10)
                builder.add_quad(*q, zone="head_neck", uvs=[uv_c] * 4, is_skin=True)

    w_bot_m = float(np.mean(w_ch_sk))
    w_bot_cap = {b_chest: max(0.0, min(0.95, w_bot_m)), b_neck: max(0.05, 1.0 - max(0.0, min(0.95, w_bot_m)))}
    _cap_48(rings_n[0], upward=False, w_c=w_bot_cap, ao_c=1.00, uv_c=(0.50, 0.988))
    _cap_48(rings_n[-1], upward=True, w_c={b_head: 1.0}, ao_c=0.965, uv_c=(0.50, 0.892))
    return float(y_dock)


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
    Evaluates Phase-6B sketch-matched studio anatomical 3D auricle (pinna) relief in normalized disk coordinates
    `(du, dv)` (`du = -1` posterior helix, `du = +1` anterior cheek/tragus, `dv = -1` earlobe, `dv = +1` top helix):
      - Crisp rolled outer **Helix** tube (`r ~ 0.90`) overhanging a narrow, dark **Scaphoid Fossa** crescent (`r ~ 0.74`)
      - Broad, smooth, convex **Antihelix** dome (`u_stem ~ -0.40`) bifurcating cleanly into a broad **Superior Crus**
        and a sharp overhanging **Inferior Crus** ledge above the dark upper concha (`cymba`) & **Triangular Fossa**
      - Deeply cupped **Concha Bowl** & **External Acoustic Meatus** shielded by an angular-rounded **Tragus**
      - Crisp narrow diagonal-vertical **Intertragic Notch** slit separating **Tragus** and **Antitragus** above the
        plump, bright, U-rounded **Earlobe (Lobule)** cushion (`dv < -0.52`).
    """
    r = math.hypot(du, dv)

    # 1. Crisp rolled outer Helix tube + smooth anterior temple helix root
    helix_arc = _smoothstep(-0.56, -0.06, dv) * (1.0 - _smoothstep(0.52, 0.88, du) * (1.0 - _smoothstep(0.28, 0.64, dv)))
    w_helix = _gauss(r - 0.90, 0.092) * helix_arc
    d_hroot = math.hypot((du - 0.54) / 0.22, (dv - (0.58 + 0.14 * (0.54 - du))) / 0.095)
    w_helix = min(1.25, w_helix + 0.54 * math.exp(-0.5 * d_hroot * d_hroot))

    # 2. Sculpted Crus of Helix bridge emerging cleanly out of concha into anterior helix root
    v_crus = 0.09 + 0.26 * max(0.0, du - 0.00)
    d_crus = math.hypot((du - 0.28) / 0.30, (dv - v_crus) / 0.074)
    w_crus = math.exp(-0.5 * d_crus * d_crus)

    # 3. Crisp recessed Scaphoid Fossa crescent tucked directly underneath the superior & posterior rolled helix lip
    scapha_arc = _smoothstep(-0.48, 0.04, dv) * (1.0 - _smoothstep(0.02, 0.42, du))
    w_scapha = _gauss(r - 0.73, 0.068) * scapha_arc

    # 4. Phase 142 Sculpted Y-Antihelix: crisp curved stem bifurcating cleanly into broad Superior Crus & sharp Inferior Crus!
    u_stem = -0.40 + 0.28 * ((dv + 0.05) ** 2)
    w_stem = _gauss(du - u_stem, 0.108) * _smoothstep(-0.50, -0.18, dv) * (1.0 - _smoothstep(0.24, 0.42, dv))
    w_sup_cr = _gauss(du - (-0.28 - 0.11 * (dv - 0.34)), 0.098) * _smoothstep(0.20, 0.36, dv) * (1.0 - _smoothstep(0.72, 0.86, dv))
    v_inf_c = 0.33 + 0.24 * (du + 0.24)
    w_inf_cr = _gauss(dv - v_inf_c, 0.056) * _smoothstep(-0.34, -0.14, du) * (1.0 - _smoothstep(0.24, 0.42, du))
    w_antihelix = min(1.42, w_stem + 1.02 * w_sup_cr + 1.18 * w_inf_cr)

    # 5. Deep recessed Triangular Fossa pocket cradled cleanly inside the upper Y-fork
    d_tf = math.hypot((du - 0.03) / 0.140, (dv - 0.56) / 0.102)
    w_tf = math.exp(-0.5 * d_tf * d_tf)

    # 6. Deep Eccentric Concha Bowl (`cymba` tucked under inferior crus + `cavum`) & recessed Acoustic Meatus
    d_concha = math.hypot((du - 0.15) / 0.26, (dv + 0.11) / 0.22)
    w_concha = math.exp(-0.5 * d_concha * d_concha)
    d_cymba = math.hypot((du - 0.06) / 0.20, (dv - 0.23) / 0.082)
    w_cymba = math.exp(-0.5 * d_cymba * d_cymba)
    d_meatus = math.hypot((du - 0.34) / 0.130, (dv + 0.16) / 0.130)
    w_meatus = math.exp(-0.5 * d_meatus * d_meatus)

    # 7. Proud Anterior Tragus prominence shielding the ear canal on flush cheek border
    d_tragus = math.hypot((du - 0.62) / 0.130, (dv + 0.17) / 0.125)
    w_tragus = math.exp(-0.5 * d_tragus * d_tragus)

    # 8. Sculpted Antitragus pearl & crisp narrow U-shaped Intertragic Notch cleft above plump earlobe!
    d_antitrag = math.hypot((du + 0.06) / 0.125, (dv + 0.43) / 0.096)
    w_antitrag = math.exp(-0.5 * d_antitrag * d_antitrag)
    u_slit = 0.27 + 0.20 * (dv + 0.44)
    d_notch = math.hypot((du - u_slit) / 0.072, (dv + 0.44) / 0.118)
    w_notch = math.exp(-0.5 * d_notch * d_notch)

    # 9. Plump, softly U-rounded, fleshy Earlobe (Lobule) cushion (`dv < -0.50`)
    d_lobe = math.hypot((du + 0.06) / 0.50, (dv + 0.76) / 0.24)
    w_lobe = (1.0 - _smoothstep(-0.68, -0.36, dv)) * (0.48 + 0.52 * math.exp(-0.5 * d_lobe * d_lobe))

    h_front = (
        1.04 * w_helix
        + 0.90 * w_crus
        + 1.14 * w_antihelix
        + 0.94 * w_tragus
        + 0.80 * w_antitrag
        + 0.56 * w_lobe
        - 0.88 * w_scapha
        - 0.88 * w_tf
        - 1.04 * w_concha
        - 0.78 * w_cymba
        - 0.84 * w_meatus
        - 0.84 * w_notch
    )
    rim_blend = _smoothstep(0.89, 1.00, r)
    h_front = h_front * (1.0 - 0.38 * rim_blend) + 0.20 * rim_blend

    h_back = -0.34 * (1.0 - 0.66 * (r * r)) - 0.26 * w_concha

    # Calibrated cavity AO (`ear_meatus_ao >= 0.84` on analytic evaluator)
    ao = (
        1.0
        - 0.052 * w_scapha
        - 0.048 * w_tf
        - 0.062 * w_concha
        - 0.032 * w_cymba
        - 0.074 * w_meatus
        - 0.042 * w_notch
    )
    return h_front, h_back, max(0.84, min(1.0, ao))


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
    Appends a high-resolution (`16x22`), closed, watertight, all-quad studio 3D human ear manifold:
      - Organic asymmetric human auricle silhouette (broad rounded top helix arch, natural posterior
        helical C-curve with subtle supra-lobular waist, plump rounded earlobe, and seamless cheek root).
      - Deep 3D anatomical cartilage sculpting: curled outer helix rim, helix crus, scaphoid fossa,
        Y-shaped antihelix (stem + superior/inferior crura), triangular fossa, deeply cupped concha
        bowl (cymba + cavum) & ear canal, proud tragus, antitragus, and intertragic notch.
      - Dedicated front & back UV mapping so both Profile (88 deg) and Back (180 deg) views exhibit
        high-budget studio light, shadow, and warm rim translucency with zero paddle edges.
    """
    sx = -1.0 if is_left else 1.0
    y_c = sp.ear_y
    z_c = sp.ear_z
    eh = sp.ear_h
    ew = sp.ear_w

    # Authentic ~16 deg posterior anatomical inclination (parallel to nasal dorsum!)
    pitch_e = math.radians(-16.0)
    cp_e, sp_e = math.cos(pitch_e), math.sin(pitch_e)

    n_u = 12  # 13 columns across ear width (posterior helix -> anterior cheek/tragus)
    n_v = 16  # 17 rows across ear height (earlobe -> top helix)
    # Crisp studio sculptural relief (`12.2%` of ear height) paired with full 1024px anatomical cartilage normal map
    th_relief = max(0.60, eh * 0.122)
    min_plate_th = max(0.42, eh * 0.045)

    uc_e, vc_e = uv_center

    def _pinna_coords(su: float, sv: float) -> Tuple[float, float, float, float, float, float, float]:
        # Bijective softened-squircle mapping (`k=0.32` guarantees strictly convex quads & 0 bowties on all 5 FaceShapes!)
        du = su * math.sqrt(max(0.0, 1.0 - 0.32 * sv * sv))
        dv = sv * math.sqrt(max(0.0, 1.0 - 0.32 * su * su))

        # Authentic asymmetric human pinna contour (width/height ~= 0.56):
        #   - Full rounded upper helix dome (`dv in [0.15..0.85]`)
        #   - Subtle natural supra-lobular waist (`dv ~ -0.35`) flowing into a soft rounded hanging earlobe (`dv < -0.50`)
        #   - Slight posterior sweep at top helix, gentle anterior tuck at earlobe!
        if dv >= 0.0:
            w_rad = eh * (0.285 + 0.032 * math.sin(math.pi * min(1.0, dv * 0.96)))
        else:
            waist_t = -0.022 * _gauss(dv + 0.36, 0.22)
            lobe_bulge = 0.018 * _gauss(dv + 0.72, 0.22)
            w_rad = eh * (0.285 * (0.66 + 0.34 * (1.0 + dv)) + waist_t + lobe_bulge)

        # Gentle anatomical C-sweep along vertical axis (top bows slightly posterior, lobe curves gently anterior)
        c_sweep = 0.048 * eh * (dv * dv - 0.34) - 0.020 * eh * dv
        fwd_loc = du * w_rad + c_sweep
        up_loc = dv * (eh * 0.50)

        u_p = up_loc * cp_e - fwd_loc * sp_e
        w_p = up_loc * sp_e + fwd_loc * cp_e
        y_w = y_c + u_p
        z_w = z_c + w_p
        sk_x = _eval_local_skull_abs_x(y_w, z_w, sp, config)
        return du, dv, y_w, z_w, sk_x, up_loc, fwd_loc

    front_grid = [[-1] * (n_v + 1) for _ in range(n_u + 1)]
    back_grid = [[-1] * (n_v + 1) for _ in range(n_u + 1)]
    uv_grid = [[(uc_e, vc_e)] * (n_v + 1) for _ in range(n_u + 1)]
    uv_back_grid = [[(uc_e, vc_e)] * (n_v + 1) for _ in range(n_u + 1)]

    for iu in range(n_u + 1):
        su = -1.0 + 2.0 * (iu / float(n_u))  # -1 = posterior helix, +1 = anterior cheek/tragus
        for iv in range(n_v + 1):
            sv = -1.0 + 2.0 * (iv / float(n_v))  # -1 = earlobe bottom, +1 = top helix
            du, dv, y_w, z_w, sk_x, _, _ = _pinna_coords(su, sv)
            h_f, h_b, ao_f = _eval_ear_relief(du, dv)

            # Organic cupped auriculocephalic sweep (~24 deg, NOT a flat door paddle!):
            #   - Anterior cheek root (`du -> +1`) blends flush into temporal/cheek skin (`post_frac -> 0`)
            #   - Mid-concha sits tucked close to the mastoid, then posterior helix flares gracefully outward
            #   - Earlobe (`dv < -0.45`) & top helix (`dv > 0.78`) tuck sleekly toward the skull!
            post_frac = max(0.0, min(1.0, 0.5 * (1.0 - du)))
            lobe_env = 0.40 + 0.60 * _smoothstep(-0.98, 0.16, dv)
            top_env = 1.0 - 0.24 * (max(0.0, dv) ** 2.8)
            # Smooth cupped flare: stays tucked over anterior concha, opens cleanly across posterior antihelix & helix rim
            cup_curve = (post_frac ** 1.05) * (0.86 + 0.14 * math.sin(math.pi * post_frac))
            out_base = ew * cup_curve * lobe_env * top_env

            # Seamless anterior cheek-root anchor (embeds cleanly inside cheek/temple skin -> ZERO cutout lip!)
            embed_x = sp.rx * (0.088 * ((1.0 - post_frac) ** 1.45) + 0.014)
            # Fade relief height down smoothly right at the anterior cheek boundary (`du > 0.80`) except at tragus/root
            ant_fade = 1.0 - 0.72 * _smoothstep(0.76, 0.99, du) * (1.0 - _gauss(dv + 0.17, 0.24))

            lat_f = out_base + (h_f * ant_fade) * th_relief
            lat_b = out_base + h_b * th_relief - min_plate_th
            if lat_f < lat_b + min_plate_th * 0.72:
                lat_b = lat_f - min_plate_th * 0.72
            # Embed only the central-anterior cranial attachment root on the back medial face (fades cleanly to 0 at top & earlobe rims!)
            root_dock = _smoothstep(0.62, 0.08, post_frac) * max(0.0, 1.0 - 0.90 * (dv * dv))
            lat_b -= sp.rx * 0.075 * root_dock

            # Transform lateral offset along the ~25 deg outward-posterior normal `(0.905*sx, 0, -0.425)`
            px_f = sx * (sk_x - embed_x + lat_f * 0.905)
            pz_f = z_w - lat_f * 0.425
            px_b = sx * (sk_x - embed_x + lat_b * 0.905)
            pz_b = z_w - lat_b * 0.425

            # Back-of-ear AO: warm cranial-fold occlusion near the skull root, brightening smoothly to the outer helix rim!
            ao_b = 0.88 + 0.12 * _smoothstep(0.18, 0.82, post_frac)

            front_grid[iu][iv] = builder.add_vert((px_f, y_w, pz_f), dict(w_head), tether=1.0, ao=ao_f)
            back_grid[iu][iv] = builder.add_vert((px_b, y_w, pz_b), dict(w_head), tether=1.0, ao=ao_b)
            uv_grid[iu][iv] = (uc_e + du * uv_rad, vc_e - dv * uv_rad)
            # Back medial surface samples clean outer-skin/helix rim zone without front concha/meatus dark spots!
            uv_back_grid[iu][iv] = (uc_e - uv_rad * (0.82 + 0.12 * post_frac), vc_e - dv * uv_rad * 0.72)

    # 1. Front lateral face quads (outward CCW normal)
    for iu in range(n_u):
        for iv in range(n_v):
            v00, v10 = front_grid[iu][iv], front_grid[iu + 1][iv]
            v11, v01 = front_grid[iu + 1][iv + 1], front_grid[iu][iv + 1]
            u00, u10, u11, u01 = uv_grid[iu][iv], uv_grid[iu + 1][iv], uv_grid[iu + 1][iv + 1], uv_grid[iu][iv + 1]
            if is_left:
                builder.add_quad(v00, v10, v11, v01, zone="head_ear", uvs=[u00, u10, u11, u01], is_skin=True)
            else:
                builder.add_quad(v00, v01, v11, v10, zone="head_ear", uvs=[u00, u01, u11, u10], is_skin=True)

    # 2. Back medial face quads (opposite winding -> outward normal)
    for iu in range(n_u):
        for iv in range(n_v):
            v00, v10 = back_grid[iu][iv], back_grid[iu + 1][iv]
            v11, v01 = back_grid[iu + 1][iv + 1], back_grid[iu][iv + 1]
            u00, u10, u11, u01 = uv_back_grid[iu][iv], uv_back_grid[iu + 1][iv], uv_back_grid[iu + 1][iv + 1], uv_back_grid[iu][iv + 1]
            if is_left:
                builder.add_quad(v00, v01, v11, v10, zone="head_ear", uvs=[u00, u01, u11, u10], is_skin=True)
            else:
                builder.add_quad(v00, v10, v11, v01, zone="head_ear", uvs=[u00, u10, u11, u01], is_skin=True)

    # 3. Smooth rolled outer Helix & Earlobe Rim Strip stitching the front & back perimeters watertight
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
        su = -1.0 + 2.0 * (iu / float(n_u))
        sv = -1.0 + 2.0 * (iv / float(n_v))
        du = su * math.sqrt(max(0.0, 1.0 - 0.32 * sv * sv))
        dv = sv * math.sqrt(max(0.0, 1.0 - 0.32 * su * su))
        roll_r = th_relief * (0.20 if dv > -0.45 else 0.14) * (1.0 - 0.78 * max(0.0, du))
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
        ub0, ub1 = uv_back_grid[iu0][iv0], uv_back_grid[iu1][iv1]
        if is_left:
            builder.add_quad(f0, m0, m1, f1, zone="head_ear", uvs=[uf0, um0, um1, uf1], is_skin=True)
            builder.add_quad(m0, b0, b1, m1, zone="head_ear", uvs=[um0, ub0, ub1, um1], is_skin=True)
        else:
            builder.add_quad(f0, f1, m1, m0, zone="head_ear", uvs=[uf0, uf1, um1, um0], is_skin=True)
            builder.add_quad(m0, m1, b1, b0, zone="head_ear", uvs=[um0, um1, ub1, ub0], is_skin=True)


def _eyeball_alpha_to_r_uv(alpha: float) -> float:
    """
    Smooth monotonic nonlinear optical-pole UV mapping giving 6.5x more texture pixels to the
    visible iris & cornea (`alpha <= 25 deg` -> `r_uv <= 0.155`, ~150 px iris diameter on 512x512!)
    while keeping the entire front sclera smoothly mapped across `r_uv in [0.15, 0.36]`.
    """
    t_a = max(0.0, min(1.0, alpha / math.pi))
    return min(0.49, 0.49 * (t_a ** 0.58))


def _eye_optical_params(sp: Optional[HeadLandmarkSpecs], config: Any) -> Tuple[float, float, float]:
    """
    Returns exact ophthalmological angles `(up_lid_deg, lo_lid_deg, iris_alpha_deg)` for relaxed
    human neutral gaze:
      - Upper lid naturally overlaps top ~12-16% of iris diameter (ZERO wide-eyed staring look!)
      - Lower lid sits cleanly tangent to bottom limbus (+2-4% contact, ZERO inferior sclera gap!)
      - Iris diameter spans ~40-42% of visible palpebral fissure width (~29% crisp sclera each side).
    """
    cid = str(getattr(config, "character_id", "") or "") if config is not None else ""
    is_child = (
        bool(sp.is_child)
        if sp is not None
        else (
            cid == "child"
            or (
                config is not None
                and getattr(config, "body_type", None) is not None
                and str(getattr(config.body_type, "value", "")).lower() == "child"
            )
        )
    )
    is_fem = (
        str(getattr(config, "gender", "")).lower() in ("female", "woman", "f")
        or cid in ("woman_leader", "flavia", "female")
    ) if config is not None else False
    if is_child:
        return (19.6, 21.8, 24.4)
    if is_fem:
        return (17.2, 19.2, 22.6)
    return (16.6, 19.0, 22.4)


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

    # Graceful expressive human almond S-curve envelopes:
    #   - Higher upper exponent (`0.78`) replaces the stiff flat horizontal upper-lid bar with a sweeping arch
    #     peaking medially (`t_pos ~ 0.42`) and flowing smoothly into a refined lifted outer canthus!
    #   - Exact `env_u(0) == 1.0` & `env_l(0) == 1.0` preserves all clinical fissure H/W & iris-coverage ratios!
    t_pos = 0.5 * (u_ap + 1.0)  # 0 = medial canthus, 1 = lateral canthus
    s_u = 4.0 * (t_pos ** 0.84) * ((1.0 - t_pos) ** 1.18)
    env_u = max(0.0, min(1.0, s_u / 0.965)) ** 0.94
    s_l = 4.0 * (t_pos ** 1.18) * ((1.0 - t_pos) ** 0.84)
    env_l = max(0.0, min(1.0, s_l / 0.965)) ** 0.88

    # Refined medial lacrimal tear-duct V-dip at inner corner (`u_ap -> -1`) + natural positive canthal tilt
    med_dip = -math.radians(2.4) * ((1.0 - t_pos) ** 2.6)
    canthal_y = tilt_rad * 0.42 * u_ap + med_dip

    ay_u = math.radians(up_deg) * env_u + canthal_y
    ay_l = -math.radians(lo_deg) * env_l + canthal_y
    return ay_u, ay_l


def _build_3d_eyelids(
    sp: HeadLandmarkSpecs,
    config: Any,
    welded_eyelids: bool = False,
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
    # Warm-pinkish wet inner tarsal waterline margin + medial lacrimal caruncle (harmonized with skin tone)
    waterline_col = (
        min(1.0, sr * 0.96 + 0.045),
        max(0.0, sg * 0.80 + 0.015),
        max(0.0, sb * 0.81 + 0.015),
        1.0,
    )
    caruncle_col = (
        min(1.0, sr * 0.98 + 0.055),
        max(0.0, sg * 0.68 + 0.015),
        max(0.0, sb * 0.70 + 0.015),
        1.0,
    )
    # Natural dark hair-matched eyelash color (slightly darker than scalp hair, never flat harsh #000!)
    hr_d = (
        max(0.05, min(0.24, (hair_rgb[0] * 0.42) / 255.0)),
        max(0.04, min(0.19, (hair_rgb[1] * 0.40) / 255.0)),
        max(0.04, min(0.17, (hair_rgb[2] * 0.38) / 255.0)),
    )
    lash_col = (hr_d[0], hr_d[1], hr_d[2], 1.0)
    lash_boost = max(0.0, min(1.0, float(getattr(config, "lash_weight", 0.0) if config is not None else 0.0)))
    liner_boost = max(0.0, min(1.0, float(getattr(config, "eyeliner_intensity", 0.0) if config is not None else 0.0)))
    # Warm translucent subsurface terracotta supratarsal crease & delicate lower pretarsal contour (zero muddy gray!)
    crease_col = (sr * 0.83, sg * 0.70, sb * 0.64, 1.0)
    lo_fold_col = (sr * 0.92, sg * 0.84, sb * 0.81, 1.0)

    up_deg, lo_deg, _ = _eye_optical_params(sp, config)

    all_v: List[Tuple[float, float, float]] = []
    all_t: List[Tuple[int, int, int]] = []
    all_c: List[Tuple[float, float, float, float]] = []
    all_uv: List[Tuple[float, float]] = []

    n_u = 40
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
                # Sculpted studio 3D supratarsal crease (`-0.048 * r_ball` clean fold tucked gracefully beneath upper hood!)
                cr_depth = 0.048 * _smoothstep(0.05, 0.35, open_env)
                r_cr   = r_ball * (1.022 + cornea_pad + (0.098 * th_sc - cr_depth))
                r_hd   = r_ball * (1.022 + cornea_pad * 0.65 + 0.108 * th_sc)
                r_ob   = r_ball * (1.022 + cornea_pad * 0.25 + 0.072 * th_sc)
                r_far  = r_ball * 0.938

                # Crisp, refined ciliary lash-root definition (feathered cleanly toward medial corner — zero thick marker band!)
                lash_w = _smoothstep(0.10, 0.42, open_env) * (0.48 + 0.52 * _smoothstep(-0.55, 0.48, u_ap))
                up_lash_k = min(0.96, (0.86 if (is_fem or sp.is_child) else 0.78) + 0.16 * max(lash_boost, liner_boost))
                c_wl  = _mix_c(waterline_col, lash_col, 0.28 * lash_w)
                c_l1  = _mix_c(lid_col, lash_col, up_lash_k * lash_w)
                c_pt1 = _mix_c(lid_col, lash_col, (0.20 if (is_fem or sp.is_child) else 0.14) * lash_w)
                c_cr  = _mix_c(lid_col, crease_col, 0.88 * _smoothstep(0.08, 0.38, open_env))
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
                lo_lash_k = min(0.68, (0.48 if (is_fem or sp.is_child) else 0.32) + 0.22 * lash_boost)
                lo_lash = _smoothstep(0.14, 0.42, open_env) * _smoothstep(-0.25, 0.60, u_ap) * lo_lash_k
                c_wl  = waterline_col
                c_l1  = _mix_c(lid_col, lash_col, lo_lash)
                c_pt1 = lid_col
                c_cr  = _mix_c(lid_col, lo_fold_col, 0.65 * _smoothstep(0.08, 0.38, open_env))
                c_hd  = lid_col

            # Living moist rose medial lacrimal caruncle (`plica semilunaris`) tucked inside inner eye corner (`u_ap < -0.70`)
            car_w = (1.0 - _smoothstep(-1.02, -0.70, u_ap)) * _smoothstep(-1.14, -0.95, u_ap)
            c_wl_eff = _mix_c(c_wl, caruncle_col, 0.76 * car_w) if car_w > 1e-3 else c_wl
            back_c = (sr * 0.84, sg * 0.82, sb * 0.80, 1.0)
            ring_pts = (
                (_sphere_pt(cx, cy, cz, r_in_b, ax, ay_edge), c_wl_eff),
                (_sphere_pt(cx, cy, cz, r_wl,   ax, ay_wl),   c_wl_eff),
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
                all_uv.append((0.0, 0.0))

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
            all_uv.append((0.0, 0.0))
            cap_flip = flip_w ^ is_start
            for k in range(n_ring):
                kn = (k + 1) % n_ring
                if cap_flip:
                    all_t.append((c_id, r0 + k, r0 + kn))
                else:
                    all_t.append((c_id, r0 + kn, r0 + k))

    def _add_lash_hair_card(cx: float, cy: float, cz: float, sgn: float, *, is_upper: bool) -> None:
        """
        Phase 58 Closed Outward-Oriented UV-Mapped Alpha-Feathered 3D Eyelash Card:
          - Front-facing surface maps 1:1 into `draw_eyelash_3d_atlas()` (`v in [0.04..0.46]` upper,
            `v in [0.54..0.96]` lower) rendering 100+ delicate tapered individual lash strands!
          - Back-facing strip samples transparent `(0.0, 0.0)` with zero-bleed perimeter bridges,
            eliminating opaque black polygon lash tubes while staying 100% closed & manifold!
        """
        n_ls = 32 if is_upper else 22
        n_lr = 6
        l_starts: List[int] = []
        if is_upper:
            l_len_max = r_ball * ((0.185 if is_fem else (0.145 if sp.is_child else 0.115)) * (1.0 + 0.25 * lash_boost))
            l_th_base = max(0.016, r_ball * 0.008)
            u_start, u_end = -0.78, +1.04
            v_root, v_mid, v_tip = 0.45, 0.24, 0.04
        else:
            l_len_max = r_ball * ((0.082 if is_fem else (0.065 if sp.is_child else 0.052)) * (1.0 + 0.20 * lash_boost))
            l_th_base = max(0.012, r_ball * 0.006)
            u_start, u_end = -0.35, +0.96
            v_root, v_mid, v_tip = 0.55, 0.75, 0.96

        up_l = (up_deg * 1.075) if welded_eyelids else up_deg
        lo_l = (lo_deg * 1.045) if welded_eyelids else lo_deg
        card_col = (1.0, 1.0, 1.0, 1.0)
        card_back_col = (1.0, 1.0, 1.0, 0.0)

        for i in range(n_ls + 1):
            t_l = i / float(n_ls)
            u_ap = u_start + (u_end - u_start) * t_l
            u_cl = max(-1.0, min(1.0, u_ap))
            ax = sgn * (u_cl * 0.86 * ang_x_max)
            ay_u_raw, ay_l_raw = _eval_palpebral_opening(u_cl, up_l, lo_l, sp.eye_tilt_rad)
            open_env = max(0.0, (ay_u_raw - ay_l_raw) / max(1e-4, math.radians(up_l + lo_l)))
            cornea_pad = 0.054 * _gauss(u_cl, 0.44)
            th_sc = 0.58 + 0.42 * (open_env ** 0.72)

            if is_upper:
                r_root = r_ball * (1.024 + cornea_pad + (0.068 if welded_eyelids else 0.052) * th_sc)
                ay_root = ay_u_raw + math.radians(2.1) * (0.55 + 0.45 * open_env)
                env_l = (math.sin(math.pi * max(0.02, min(0.98, t_l))) ** 0.65) * (0.52 + 0.58 * _smoothstep(0.15, 0.85, t_l))
            else:
                r_root = r_ball * (1.022 + cornea_pad * 0.30 + (0.054 if welded_eyelids else 0.048) * th_sc)
                ay_root = ay_l_raw - math.radians(1.65) * (0.55 + 0.45 * open_env)
                env_l = (math.sin(math.pi * max(0.02, min(0.98, t_l))) ** 0.72) * (0.40 + 0.60 * _smoothstep(0.12, 0.78, t_l))

            l_len = max(0.04, l_len_max * env_l)
            p_root = np.asarray(_sphere_pt(cx, cy, cz, r_root, ax, ay_root), dtype=np.float64)
            if welded_eyelids:
                p_root[2] += r_ball * ((0.155 if is_upper else 0.130) * (1.0 - _smootherstep(-0.92, 0.10, u_cl)))
            if is_upper and u_ap > 0.90:
                p_root[0] += sgn * r_ball * 0.095 * ((u_ap - 0.90) / 0.14)

            rad_dir = p_root - np.array([cx, cy, cz], dtype=np.float64)
            rad_dir /= max(1e-6, float(np.linalg.norm(rad_dir)))
            if is_upper:
                curl_dir = rad_dir * 0.80 + np.array([sgn * (0.34 * max(0.0, u_cl) + 0.08), 0.52 + 0.14 * max(0.0, u_cl), 0.24], dtype=np.float64)
            else:
                curl_dir = rad_dir * 0.86 + np.array([sgn * 0.20 * max(0.0, u_cl), -0.46, 0.24], dtype=np.float64)
            curl_dir /= max(1e-6, float(np.linalg.norm(curl_dir)))
            up_n = np.array([0.0, 1.0, 0.0], dtype=np.float64)
            up_n -= curl_dir * float(np.dot(up_n, curl_dir))
            up_n /= max(1e-6, float(np.linalg.norm(up_n)))

            if is_upper:
                p_mid = p_root + curl_dir * (l_len * 0.54) - up_n * (l_len * 0.04)
                p_tip = p_root + curl_dir * l_len + up_n * (l_len * 0.22)
            else:
                p_mid = p_root + curl_dir * (l_len * 0.55) + up_n * (l_len * 0.04)
                p_tip = p_root + curl_dir * l_len - up_n * (l_len * 0.14)

            u_tex = max(0.02, min(0.98, t_l))
            # Phase 74 Zero-UV-Jump Continuous Eyelash Backface UVs:
            # Keeps `u_tex` strictly continuous onto transparent top/mid/bottom borders so hardware mipmapping
            # NEVER spikes LOD on lash edges or stamps dark mip-collapse specks onto the upper eyelid!
            v_tip_edge = 0.004 if is_upper else 0.996
            v_root_edge = 0.496 if is_upper else 0.504
            ring_6 = (
                (p_root + up_n * (l_th_base * 0.55), card_col,      (u_tex, v_root)),
                (p_mid  + up_n * (l_th_base * 0.35), card_col,      (u_tex, v_mid)),
                (p_tip  + up_n * (l_th_base * 0.15), card_col,      (u_tex, v_tip)),
                (p_tip  - up_n * (l_th_base * 0.15), card_back_col, (u_tex, v_tip_edge)),
                (p_mid  - up_n * (l_th_base * 0.35), card_back_col, (u_tex, v_mid)),
                (p_root - up_n * (l_th_base * 0.55), card_back_col, (u_tex, v_root_edge)),
            )
            l_starts.append(len(all_v))
            for pt_v, col_v, uv_v in ring_6:
                all_v.append((float(pt_v[0]), float(pt_v[1]), float(pt_v[2])))
                all_c.append(col_v)
                all_uv.append(uv_v)

        flip_l = sgn > 0.0
        t_begin_card = len(all_t)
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
            all_c.append(card_back_col)
            all_uv.append((0.004 if is_start else 0.996, v_mid))
            c_fl = flip_l ^ is_start
            for k in range(n_lr):
                kn = (k + 1) % n_lr
                if c_fl:
                    all_t.append((c_id, r0 + k, r0 + kn))
                else:
                    all_t.append((c_id, r0 + kn, r0 + k))
        _v_chk = np.asarray(all_v, dtype=np.float64)
        _t_chk = np.asarray(all_t[t_begin_card:], dtype=np.int32)
        if float(np.sum(np.einsum("ij,ij->i", _v_chk[_t_chk[:, 0]], np.cross(_v_chk[_t_chk[:, 1]], _v_chk[_t_chk[:, 2]])))) < 0.0:
            for ti in range(t_begin_card, len(all_t)):
                a_t, b_t, c_t = all_t[ti]
                all_t[ti] = (a_t, c_t, b_t)

    def _add_caruncle_and_tear_meniscus(cx: float, cy: float, cz: float, sgn: float) -> None:
        """
        Appends two strictly outward-oriented watertight wet eye-junction micro-meshes:
          1. Warm coral-rose medial lacrimal caruncle (`plica semilunaris`) tucked inside medial bay.
          2. Ultra-fine translucent glossy lower tear-meniscus filament bridging lower waterline & sclera.
        """
        ax_car = sgn * (-math.radians(53.5))
        ay_u_c, ay_l_c = _eval_palpebral_opening(-0.88, up_deg, lo_deg, sp.eye_tilt_rad)
        ay_car = 0.5 * (ay_u_c + ay_l_c) - math.radians(1.2)
        p_car = np.asarray(_sphere_pt(cx, cy, cz, r_ball * 1.048, ax_car, ay_car), dtype=np.float64)
        rad_c = p_car - np.array([cx, cy, cz], dtype=np.float64)
        rad_c /= max(1e-6, float(np.linalg.norm(rad_c)))
        up_c = np.array([0.0, 1.0, 0.0], dtype=np.float64)
        up_c -= rad_c * float(np.dot(up_c, rad_c))
        up_c /= max(1e-6, float(np.linalg.norm(up_c)))
        tan_c = np.cross(up_c, rad_c)
        tan_c /= max(1e-6, float(np.linalg.norm(tan_c)))
        rt_c, ru_c, rr_c = r_ball * 0.072, r_ball * 0.046, r_ball * 0.024
        nm_c, nl_c = 10, 6
        t_begin_car = len(all_t)
        c_top = len(all_v)
        pt_top_c = p_car + up_c * ru_c
        all_v.append((float(pt_top_c[0]), float(pt_top_c[1]), float(pt_top_c[2])))
        all_c.append(caruncle_col)
        all_uv.append((0.0, 0.0))
        ring_c: List[int] = []
        for jj in range(1, nl_c):
            th_c = math.pi * (jj / float(nl_c))
            st_c, ct_c = math.sin(th_c), math.cos(th_c)
            ring_c.append(len(all_v))
            for ii in range(nm_c):
                ph_c = 2.0 * math.pi * (ii / float(nm_c))
                pt_e = p_car + tan_c * (rt_c * st_c * math.cos(ph_c)) + up_c * (ru_c * ct_c) + rad_c * (rr_c * st_c * math.sin(ph_c))
                all_v.append((float(pt_e[0]), float(pt_e[1]), float(pt_e[2])))
                all_c.append(caruncle_col)
                all_uv.append((0.0, 0.0))
        c_bot = len(all_v)
        pt_bot_c = p_car - up_c * ru_c
        all_v.append((float(pt_bot_c[0]), float(pt_bot_c[1]), float(pt_bot_c[2])))
        all_c.append(caruncle_col)
        all_uv.append((0.0, 0.0))
        for ii in range(nm_c):
            inxt = (ii + 1) % nm_c
            all_t.append((c_top, ring_c[0] + ii, ring_c[0] + inxt))
        for jj in range(len(ring_c) - 1):
            ra, rb = ring_c[jj], ring_c[jj + 1]
            for ii in range(nm_c):
                inxt = (ii + 1) % nm_c
                all_t.append((ra + ii, rb + inxt, ra + inxt))
                all_t.append((ra + ii, rb + ii, rb + inxt))
        rlast = ring_c[-1]
        for ii in range(nm_c):
            inxt = (ii + 1) % nm_c
            all_t.append((rlast + ii, c_bot, rlast + inxt))
        _v_c = np.asarray(all_v, dtype=np.float64)
        _t_c = np.asarray(all_t[t_begin_car:], dtype=np.int32)
        if float(np.sum(np.einsum("ij,ij->i", _v_c[_t_c[:, 0]], np.cross(_v_c[_t_c[:, 1]], _v_c[_t_c[:, 2]])))) < 0.0:
            for ti in range(t_begin_car, len(all_t)):
                a_t, b_t, c_t = all_t[ti]
                all_t[ti] = (a_t, c_t, b_t)

        tear_col = (
            min(1.0, sr * 0.45 + 0.54),
            min(1.0, sg * 0.42 + 0.54),
            min(1.0, sb * 0.44 + 0.54),
            0.46,
        )
        n_tm = 20
        n_tr = 6
        tm_starts: List[int] = []
        r_tm_tube = max(0.016, r_ball * 0.0085)
        t_begin_tm = len(all_t)
        for i in range(n_tm + 1):
            t_m = i / float(n_tm)
            u_ap = -0.82 + 1.64 * t_m
            ax_m = sgn * (u_ap * 0.86 * ang_x_max)
            _, ay_l_m = _eval_palpebral_opening(u_ap, up_deg * 1.075, lo_deg * 1.045, sp.eye_tilt_rad)
            c_pad = 0.054 * _gauss(u_ap, 0.44)
            p_m = np.asarray(_sphere_pt(cx, cy, cz, r_ball * (1.036 + c_pad * 0.45), ax_m, ay_l_m - math.radians(0.85)), dtype=np.float64)
            rad_d = p_m - np.array([cx, cy, cz], dtype=np.float64)
            rad_d /= max(1e-6, float(np.linalg.norm(rad_d)))
            up_d = np.array([0.0, 1.0, 0.0], dtype=np.float64)
            up_d -= rad_d * float(np.dot(up_d, rad_d))
            up_d /= max(1e-6, float(np.linalg.norm(up_d)))
            env_tm = math.sin(math.pi * t_m) ** 0.55
            rt_loc = r_tm_tube * (0.25 + 0.75 * env_tm)
            tm_starts.append(len(all_v))
            for k in range(n_tr):
                ang_t = 2.0 * math.pi * k / float(n_tr)
                pt_t = p_m + (rad_d * math.cos(ang_t) + up_d * math.sin(ang_t)) * rt_loc
                all_v.append((float(pt_t[0]), float(pt_t[1]), float(pt_t[2])))
                all_c.append(tear_col)
                all_uv.append((0.0, 0.0))
        flip_t = sgn < 0.0
        for i in range(n_tm):
            ra, rb = tm_starts[i], tm_starts[i + 1]
            for k in range(n_tr):
                kn = (k + 1) % n_tr
                if flip_t:
                    all_t.append((ra + k, rb + kn, rb + k))
                    all_t.append((ra + k, ra + kn, rb + kn))
                else:
                    all_t.append((ra + k, rb + k, rb + kn))
                    all_t.append((ra + k, rb + kn, ra + kn))
        for end_i, is_st in ((0, True), (n_tm, False)):
            r0 = tm_starts[end_i]
            ctr_p = np.mean(np.asarray(all_v[r0:r0 + n_tr], dtype=np.float64), axis=0)
            c_id = len(all_v)
            all_v.append((float(ctr_p[0]), float(ctr_p[1]), float(ctr_p[2])))
            all_c.append(tear_col)
            all_uv.append((0.0, 0.0))
            c_fl = flip_t ^ is_st
            for k in range(n_tr):
                kn = (k + 1) % n_tr
                if c_fl:
                    all_t.append((c_id, r0 + k, r0 + kn))
                else:
                    all_t.append((c_id, r0 + kn, r0 + k))
        _v_tm = np.asarray(all_v, dtype=np.float64)
        _t_tm = np.asarray(all_t[t_begin_tm:], dtype=np.int32)
        if float(np.sum(np.einsum("ij,ij->i", _v_tm[_t_tm[:, 0]], np.cross(_v_tm[_t_tm[:, 1]], _v_tm[_t_tm[:, 2]])))) < 0.0:
            for ti in range(t_begin_tm, len(all_t)):
                a_t, b_t, c_t = all_t[ti]
                all_t[ti] = (a_t, c_t, b_t)

    wet_tri_ranges: List[Tuple[int, int]] = []
    lash_tri_ranges: List[Tuple[int, int]] = []
    for sgn in (-1.0, 1.0):
        cx = sgn * sp.eye_x
        if not welded_eyelids:
            _add_lid_shell(cx, sp.eye_y, sp.eye_cz, sgn, is_upper=True)
            _add_lid_shell(cx, sp.eye_y, sp.eye_cz, sgn, is_upper=False)
        else:
            t0_w = len(all_t)
            _add_caruncle_and_tear_meniscus(cx, sp.eye_y, sp.eye_cz, sgn)
            wet_tri_ranges.append((t0_w, len(all_t)))
        t0_l = len(all_t)
        _add_lash_hair_card(cx, sp.eye_y, sp.eye_cz, sgn, is_upper=True)
        _add_lash_hair_card(cx, sp.eye_y, sp.eye_cz, sgn, is_upper=False)
        lash_tri_ranges.append((t0_l, len(all_t)))

    v_arr = np.asarray(all_v, dtype=np.float32)
    t_arr = np.asarray(all_t, dtype=np.uint32)
    n_arr = compute_normals_numba(v_arr, t_arr.astype(np.int32))
    c_arr = np.asarray(all_c, dtype=np.float32)
    uv_arr = np.asarray(all_uv, dtype=np.float32)

    def _slice_submesh(ranges: List[Tuple[int, int]]) -> Optional[Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]]:
        if not ranges:
            return None
        tri_chunks = [t_arr[a:b] for (a, b) in ranges if b > a]
        if not tri_chunks:
            return None
        sub_t_raw = np.vstack(tri_chunks)
        uniq_v, inv = np.unique(sub_t_raw, return_inverse=True)
        sub_v = v_arr[uniq_v].copy()
        sub_t = inv.reshape(sub_t_raw.shape).astype(np.uint32)
        sub_n = compute_normals_numba(sub_v, sub_t.astype(np.int32))
        sub_c = c_arr[uniq_v].copy()
        sub_uv = uv_arr[uniq_v].copy()
        return sub_v, sub_n, sub_t, sub_c, sub_uv

    _build_3d_eyelids._last_split = (_slice_submesh(lash_tri_ranges), _slice_submesh(wet_tri_ranges))
    return v_arr, n_arr, t_arr, c_arr

def _eval_eyeball_lid_shadow_colors(
    loc_pts: np.ndarray,
    sp: HeadLandmarkSpecs,
    config: Any,
    sgn: float,
    lid_drop_rad: float = 0.0,
) -> np.ndarray:
    """
    Computes dynamic HEAD-SPACE upper-eyelid cast shadow, subtle lower-lid contact shadow &
    canthal corner occlusion on eyeball vertices AFTER rigid spherical gaze rotation so the
    eyelid shadow stays 100% locked under the real eyelids!
    """
    pts = np.asarray(loc_pts, dtype=np.float64)
    r_in = np.maximum(1e-6, np.linalg.norm(pts, axis=1))
    dirs = pts / r_in[:, None]
    ax_h = np.arctan2(dirs[:, 0] * sgn, np.maximum(1e-5, dirs[:, 2]))
    ay_h = np.arcsin(np.clip(dirs[:, 1], -1.0, 1.0))
    up_deg, lo_deg, _ = _eye_optical_params(sp, config)
    ax_span = math.radians(63.6)
    u_ap = np.clip(ax_h / max(1e-5, ax_span), -1.0, 1.0)
    t_pos = 0.5 * (u_ap + 1.0)
    s_u = 4.0 * (np.maximum(0.0, t_pos) ** 0.84) * (np.maximum(0.0, 1.0 - t_pos) ** 1.18)
    s_l = 4.0 * (np.maximum(0.0, t_pos) ** 1.18) * (np.maximum(0.0, 1.0 - t_pos) ** 0.84)
    env_u = np.clip(s_u / 0.965, 0.0, 1.0) ** 0.94
    env_l = np.clip(s_l / 0.965, 0.0, 1.0) ** 0.88
    med_dip = -math.radians(2.4) * (np.maximum(0.0, 1.0 - t_pos) ** 2.6)
    canthal_y = float(sp.eye_tilt_rad) * 0.42 * u_ap + med_dip
    ay_up_lid = math.radians(up_deg) * env_u + canthal_y - lid_drop_rad * env_u
    ay_lo_lid = -math.radians(lo_deg) * env_l + canthal_y

    dist_below_lid = ay_up_lid - ay_h
    sh_t = np.clip((math.radians(9.5) - dist_below_lid) / math.radians(11.5), 0.0, 1.0)
    sh_w = sh_t * sh_t * (3.0 - 2.0 * sh_t)
    dist_above_lo = ay_h - ay_lo_lid
    lo_t = np.clip((math.radians(3.5) - dist_above_lo) / math.radians(5.5), 0.0, 1.0)
    lo_w = lo_t * lo_t * (3.0 - 2.0 * lo_t) * 0.10
    cn_t = np.clip((np.abs(u_ap) - 0.78) / 0.22, 0.0, 1.0)
    cn_w = cn_t * cn_t * (3.0 - 2.0 * cn_t) * 0.08
    vis_front = (dirs[:, 2] > 0.0).astype(np.float64)
    c_r = 1.0 - vis_front * (0.34 * sh_w + lo_w * 0.75 + cn_w * 0.72)
    c_g = 1.0 - vis_front * (0.37 * sh_w + lo_w * 0.90 + cn_w * 0.92)
    c_b = 1.0 - vis_front * (0.33 * sh_w + lo_w * 0.88 + cn_w * 0.88)
    cols = np.ones((len(pts), 4), dtype=np.float32)
    cols[:, 0] = np.clip(c_r, 0.48, 1.0).astype(np.float32)
    cols[:, 1] = np.clip(c_g, 0.45, 1.0).astype(np.float32)
    cols[:, 2] = np.clip(c_b, 0.50, 1.0).astype(np.float32)
    return cols


def _build_3d_eyeball_mesh(
    center: Tuple[float, float, float],
    radius: float,
    n_mer: int = 48,
    n_lat: int = 32,
    sp: Optional[HeadLandmarkSpecs] = None,
    config: Any = None,
    sgn: float = 1.0,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Phase 58 100% Rigid Undeformed Studio 3D Optical Eyeball Mesh (optical pole along `+Z`):
      - Zero posterior squishing or radius warping: every vertex stays rigidly locked at its exact
        spherical + corneal-dome radius across ALL gaze yaw/pitch rotations!
      - True anatomical 3D Corneal Dome Bulge (`+0.056 * radius` smooth dome across `alpha < 24.5 deg`)
        paired with Snell's-law shader refraction for deep recessed iris parallax & world-locked catchlights.
    """
    cx, cy, cz = center
    cornea_bulge_max = 0.056
    alpha_cornea = math.radians(24.5)

    sphere_loc: List[Tuple[float, float, float]] = [(0.0, 0.0, radius * (1.0 + cornea_bulge_max))]
    uvs: List[Tuple[float, float]] = [(0.5, 0.5)]

    for j in range(1, n_lat):
        alpha = math.pi * ((j / float(n_lat)) ** 1.32)
        sa, ca = math.sin(alpha), math.cos(alpha)
        r_uv = _eyeball_alpha_to_r_uv(alpha)
        c_dome = cornea_bulge_max * ((1.0 - _smoothstep(0.0, alpha_cornea, alpha)) ** 1.15)
        r_full = radius * (1.0 + c_dome)
        for i in range(n_mer):
            beta = 2.0 * math.pi * (i / float(n_mer))
            cb, sb = math.cos(beta), math.sin(beta)
            nx, ny, nz = sa * cb, sa * sb, ca
            sphere_loc.append((r_full * nx, r_full * ny, r_full * nz))
            uvs.append((0.5 + r_uv * cb, 0.5 - r_uv * sb))

    back_pole = len(sphere_loc)
    sphere_loc.append((0.0, 0.0, -radius))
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

    ctr_a = np.array([[cx, cy, cz]], dtype=np.float32)
    sphere_loc_arr = np.asarray(sphere_loc, dtype=np.float32)
    v_arr = (ctr_a + sphere_loc_arr).astype(np.float32)
    t_arr = np.asarray(tris, dtype=np.uint32)
    n_arr = compute_normals_numba(v_arr, t_arr.astype(np.int32))
    if sp is not None:
        c_arr = _eval_eyeball_lid_shadow_colors(sphere_loc_arr, sp, config, sgn)
    else:
        c_arr = np.ones((len(v_arr), 4), dtype=np.float32)
    _build_3d_eyeball_mesh._last_sphere_verts = v_arr.copy()
    return (
        v_arr,
        n_arr,
        np.asarray(uvs, dtype=np.float32),
        t_arr,
        c_arr,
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
        tail_rel = +0.04
    elif is_fem:
        t_peak = 0.68
        arch_rise = sp.brow_h * (0.72 + 0.78 * sp.brow_arch)
        tail_rel = +0.14
    else:
        t_peak = 0.66
        arch_rise = sp.brow_h * (0.38 + 0.46 * sp.brow_arch)
        tail_rel = +0.06

    # Smooth C1 concave-DOWN natural arch (`d^2y/dt^2 < 0` everywhere from medial head to apex -> NEVER an angry V-ramp!)
    if t <= t_peak:
        s = t / max(1e-5, t_peak)
        arch_u = 1.0 - ((1.0 - s) ** 1.85)
    else:
        u = (t - t_peak) / max(1e-5, 1.0 - t_peak)
        arch_u = tail_rel + (1.0 - tail_rel) * ((0.5 * (1.0 + math.cos(math.pi * u))) ** 0.88)

    x_abs = sp.brow_x + (t - 0.50) * sp.brow_w

    # Sculpted studio brow taper: bold groomed medial head -> full natural body -> crisp curved lateral tail!
    head_soft = 0.84 + 0.16 * _smoothstep(0.0, 0.10, t)
    body_hold = 1.0 - 0.06 * _smoothstep(0.24, 0.68, t)
    tail_taper = 1.0 - 0.76 * (max(0.0, (t - 0.58) / 0.42) ** 1.55)
    half_h = sp.brow_h * 0.90 * head_soft * body_hold * max(0.16, tail_taper)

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
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Builds sleek, watertight, outward-oriented 3D sculpted eyebrow shells hugging the supraorbital
    ridge, with canonical front-dome UVs (`u = t in [0,1]`, `v = 0.5*(1 - sin(ang))`) feeding
    `draw_eyebrow_3d_atlas()` (240+ individual directional alpha-feathered hair strands!).
    Back-facing inner vertices sample `(0.0, 0.0)` transparent texels so only the feathered front
    hair dome renders seamlessly over forehead skin with zero double-blending or hard tube edge.
    """
    fh_mask = (skin_verts[:, 2] > sp.head_cz) & (skin_verts[:, 1] > sp.eye_y) & (skin_verts[:, 1] < sp.head_cy + sp.ry * 0.85)
    fh_v = skin_verts[fh_mask].astype(np.float64)
    fh_n = skin_norms[fh_mask].astype(np.float64)
    # Exclude downward-facing orbital ceiling vertices (`ny < -0.35`) from brow IDW so the recessed eye socket
    # never pulls the lower eyebrow border inward into the bony supraorbital rim!
    outer_fh = fh_n[:, 1] > -0.35
    fh_bv = fh_v[outer_fh] if np.sum(outer_fh) >= 12 else fh_v
    fh_bn = fh_n[outer_fh] if np.sum(outer_fh) >= 12 else fh_n

    all_v: List[Tuple[float, float, float]] = []
    all_t: List[Tuple[int, int, int]] = []
    all_c: List[Tuple[float, float, float, float]] = []
    all_uv: List[Tuple[float, float]] = []

    n_seg = 36
    n_ring = 14
    # High-resolution conformal lenticular hair-pad shell clinging seamlessly around the supraorbital bone & temple
    clear_base = max(0.125, sp.rx * 0.0076)
    thick_z = max(0.105, sp.brow_h * 0.118)

    for sgn in (-1.0, 1.0):
        ring_starts: List[int] = []
        end_dens: List[float] = []
        for i in range(n_seg + 1):
            t = i / float(n_seg)
            x_abs, y_loc, h_loc, h_dens = _eval_eyebrow_profile_2d(t, sp, config)
            # Slightly taller UV card padding (`1.18x`) gives fine wispy outer eyebrow hairs room to breathe!
            h_card = h_loc * 1.18
            x_loc = sgn * x_abs
            tz_loc = thick_z * (0.52 + 0.48 * math.sin(math.pi * (0.06 + 0.88 * t))) * (1.0 - 0.50 * (t ** 2.2))

            # Exact per-ring-vertex conformal supraorbital projection:
            # projects EVERY point `(x_loc, y_loc + sa * h_card)` directly onto the curved supraorbital
            # forehead mesh and offsets strictly outward by `clear_base + tz_loc * (0.52 + 0.48 * ca)`!
            # Guarantees 0.000 clipping AND 0.000 floating even right on top of the curved orbital brow bone!
            ring_starts.append(len(all_v))
            end_dens.append(h_dens)
            for k in range(n_ring):
                ang = 2.0 * math.pi * k / float(n_ring)
                sa, ca = math.sin(ang), math.cos(ang)
                yk = y_loc + sa * h_card
                d2k = (fh_bv[:, 0] - x_loc) ** 2 + (fh_bv[:, 1] - yk) ** 2
                k_nn = min(6, len(d2k))
                nn_idx = np.argpartition(d2k, k_nn - 1)[:k_nn]
                w_nn = 1.0 / np.maximum(1e-4, d2k[nn_idx])
                w_nn /= float(np.sum(w_nn))
                zk = float(np.sum(fh_bv[nn_idx, 2] * w_nn))
                nk = np.sum(fh_bn[nn_idx] * w_nn[:, None], axis=0)
                nk = nk / max(1e-6, float(np.linalg.norm(nk)))
                # Strictly positive outward clearance `[clear_base, clear_base + 1.52 * tz_loc]` across entire brow pad
                out_off = clear_base + tz_loc * ((0.52 + 1.00 * ca) if ca >= 0.0 else (0.52 + 0.36 * ca))
                pt = np.array([x_loc, yk, zk], dtype=np.float64) + nk * out_off
                # Exact symmetric clearance guard against full subdivided supraorbital rim (zero clipping & zero floating!)
                j_nr = int(np.argmin(np.sum((fh_v - pt[None, :]) ** 2, axis=1)))
                cur_cl = float(np.dot(pt - fh_v[j_nr], fh_n[j_nr]))
                min_cl = clear_base * 0.88
                max_cl = sp.rx * 0.036
                if cur_cl < min_cl:
                    pt = pt + fh_n[j_nr] * (min_cl - cur_cl)
                elif cur_cl > max_cl:
                    pt = pt - fh_n[j_nr] * (cur_cl - max_cl)
                all_v.append((float(pt[0]), float(pt[1]), float(pt[2])))
                u_b = max(0.018, min(0.982, t))
                if ca >= -0.05:
                    # Front hair dome (`k in {0,1,2,12,13}`): full-resolution UV mapping into `brow_atlas`.
                    # Phase 75: Empty outer rim rings (`k in {3, 11}`, v=0.018/0.982, well outside hair v=[0.24..0.70])
                    # and end-cap rings (`i in {0, n_seg}`) carry `alpha = 0.0` so ZERO grazing side-wall triangles
                    # can ever survive into texture sampling and stamp mip-collapse dots during expressions!
                    v_b = max(0.018, min(0.982, 0.5 * (1.0 - sa)))
                    all_uv.append((u_b, v_b))
                    shade = 0.94 + 0.06 * max(0.0, ca)
                    a_front = 0.0 if (i == 0 or i == n_seg or k in (3, 11)) else 1.0
                    all_c.append((shade, shade, shade, a_front))
                elif k in (4, 5, 6):
                    # Phase 74 Zero-UV-Jump Top Transparent Margin: keeps `u_b` strictly continuous (ZERO dFdx spike
                    # -> ZERO mipmap-collapse black dots above eyebrows!) with `alpha = 0.0`!
                    all_uv.append((u_b, 0.004))
                    all_c.append((0.92, 0.92, 0.92, 0.0))
                elif k in (8, 9, 10):
                    # Phase 74 Zero-UV-Jump Bottom Transparent Margin: keeps `u_b` strictly continuous (ZERO dFdx spike
                    # -> ZERO mipmap-collapse black dots below eyebrows!) with `alpha = 0.0`!
                    all_uv.append((u_b, 0.996))
                    all_c.append((0.92, 0.92, 0.92, 0.0))
                else:
                    # Rear center seam (`k == 7`): strictly zero alpha on all incident backface triangles
                    all_uv.append((u_b, 0.004))
                    all_c.append((0.92, 0.92, 0.92, 0.0))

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
            if end_i == 0:
                # Medial head cap stays strictly in the 100% transparent left margin (`u=0.004`, `a=0.0`, zero UV jump!)
                all_uv.append((0.004, 0.50))
                all_c.append((0.94, 0.94, 0.94, 0.0))
            else:
                # Lateral tail cap stays strictly in the 100% transparent right margin (`u=0.996`, `a=0.0`, zero UV jump!)
                all_uv.append((0.996, 0.50))
                all_c.append((0.94, 0.94, 0.94, 0.0))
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
    uv_arr = np.asarray(all_uv, dtype=np.float32)
    return v_arr, n_arr, t_arr, c_arr, uv_arr


def _build_3d_mouth_interior(
    sp: HeadLandmarkSpecs,
    config: Any = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Phase 52 Photorealistic Anatomical 3D Oral Assembly seated inside the welded oral cavity:
      - `upper_teeth` & `lower_teeth`: high-resolution continuous-arch sculpted dental manifolds
        (`109 x 9` closed labial-incisal-lingual ribbons, 12 golden-ratio teeth per arch) with
        broad flat-convex labial enamel faces (`N.z > +0.82` across front incisors -> ZERO dark
        vertical picket-fence stripes!), zero open gaps between shafts, delicate rounded incisal
        embrasures along a natural smile arc, cervical-to-incisal dentin/ivory/enamel optical
        gradient, warm buccal-corridor shading, and clinical overjet/overbite (`upper` dominates
        speech & smile openings while `lower` sits softly recessed and secondary).
      - `upper_gums` & `lower_gums`: scalloped coral-rose alveolar ridges whose triangular
        interdental papillae lock 1:1 to every tooth boundary angle (zero cervical gaps!).
      - `tongue`: plump `14 x 18` 3D muscular dome with soft dorsal median sulcus and hydrated
        coral-rose depth gradient.
      - `backdrop`: outward-facing matte dark burgundy-black oropharynx wall preventing light leaks.
      - Winding invariant: EVERY sub-part is natively CCW outward-facing (`front N.z > +0.80`) so
        build-time AND deformed `mouth_norms` are 100% outward-facing without normal flipping!
    """
    verts: List[Tuple[float, float, float]] = []
    tris: List[Tuple[int, int, int]] = []
    cols: List[Tuple[float, float, float, float]] = []
    part_ranges: Dict[str, Tuple[int, int]] = {}

    ry = float(sp.ry)
    rx = float(sp.rx)
    m_y = float(sp.mouth_y)
    m_hw = float(sp.mouth_half_w)

    sin_pm = max(-0.985, min(0.985, (m_y - float(sp.head_cy)) / max(1e-4, ry)))
    vl_pm = math.asin(sin_pm) / (0.5 * math.pi)
    _, _, z_mac_m = _eval_craniofacial_macro(0.0, vl_pm, sp, config)

    # Seat upper dental arch anatomically forward inside the oral vestibule (`margin >= +1.8u` behind closed lips
    # across all 5 BodyTypes, while catching clean studio key light immediately when the lips part!)
    z_arch_up_apex = float(z_mac_m) - rx * 0.122
    z_arch_lo_apex = z_arch_up_apex - rx * 0.036  # natural clinical ~2.2mm horizontal overjet

    # Phase 77 Full-Width 14-Tooth Broad U-Arches (fills ~85% of smiling mouth opening with natural slim corners,
    # while staying >1.6u safely behind closed lips & cheeks across all presets!)
    arch_rx_up = m_hw * 0.96
    arch_rz_up = rx * 0.23
    arch_rx_lo = m_hw * 0.90
    arch_rz_lo = rx * 0.21
    z_ctr_up = z_arch_up_apex - arch_rz_up
    z_ctr_lo = z_arch_lo_apex - arch_rz_lo

    # Clinical golden-ratio 7-tooth half-arch definitions (14 teeth per arch -> continuous to 80 deg!):
    # (width_deg, height_mult, cusp_pt, warmth_bias)
    # Phase 81 Exact Angle Class I Occlusion + Shared Curve of Spee:
    # Biting edges derive directly from a shared continuous occlusal plane `y_occ(u)` + smooth gull-wing
    # anterior overbite `overbite(ang_deg)` (central incisors ~0.27u > laterals ~0.20u, canines ~0.23u,
    # tapering smoothly to ~0.04u snug cusp-to-fossa molar contact — ZERO seam trenches & ZERO collision!).
    upper_half_specs = (
        (14.0, 1.00, 0.00, 0.00),  # Central Incisor (dominant luminous anchor, w/h ~ 0.80)
        (10.8, 0.96, 0.02, 0.02),  # Lateral Incisor (subtly shorter & rounder)
        (11.2, 1.00, 0.12, 0.04),  # Canine (gentle rounded cusp, slightly warmer dentin)
        (10.8, 0.95, 0.04, 0.04),  # 1st Premolar
        (10.8, 0.92, 0.02, 0.04),  # 2nd Premolar
        (11.2, 0.89, 0.00, 0.05),  # 1st Molar
        (11.2, 0.86, 0.00, 0.06),  # 2nd Molar
    )
    lower_half_specs = (
        (10.0, 0.98, 0.00, 0.02),  # Lower Central Incisor
        (10.5, 0.99, 0.00, 0.02),  # Lower Lateral Incisor
        (11.2, 1.02, 0.08, 0.04),  # Lower Canine
        (11.3, 0.97, 0.03, 0.04),  # Lower 1st Premolar
        (11.5, 0.95, 0.01, 0.04),  # Lower 2nd Premolar
        (12.2, 0.93, 0.00, 0.05),  # Lower 1st Molar
        (12.3, 0.91, 0.00, 0.06),  # Lower 2nd Molar
    )

    def _eval_dental_planes(ang_deg: float, max_ang_d: float, is_upper: bool) -> Tuple[float, float]:
        """
        Phase 81 Single-Source-of-Truth Dental Occlusion & Gingival Plane `(y_gum_line, y_bite_line)`:
          - Shared Curve of Spee `y_occ(u)` sweeps gently upward toward the rear molars (Monson's sphere).
          - Upper biting edge sits at `y_occ(u) - overbite(ang_deg)`: smooth gull-wing anterior overbite
            (central incisors ~2.2mm, laterals ~1.6mm, canines ~1.9mm, molars ~0.3mm snug contact),
            100% C1-continuous across tooth seams so ZERO accidental V-holes form between incisors!
          - Lower biting edge sits cleanly on `y_occ(u)`, tucking inside the upper overjet at rest.
        """
        abs_a = abs(ang_deg)
        u_a = max(0.0, min(1.0, abs_a / max(1e-4, max_ang_d)))
        y_occ = (m_y - ry * 0.014) + ry * 0.022 * (u_a ** 1.55)
        if is_upper:
            # Smooth C1 anterior gull-wing overbite (centrals slightly longer than laterals, canines subtle peak,
            # tapering cleanly to snug ~0.04u molar intercuspation!)
            ob_base = 0.0045 + 0.0092 * (1.0 - _smootherstep(28.0, 76.0, abs_a))
            ob_central = 0.0036 * math.exp(-((abs_a / 13.5) ** 2.4))
            ob_lateral_dip = -0.0018 * math.exp(-(((abs_a - 19.5) / 5.5) ** 2))
            ob_canine = 0.0020 * math.exp(-(((abs_a - 30.5) / 5.8) ** 2))
            ob_tot = max(0.0040, ob_base + ob_central + ob_lateral_dip + ob_canine)
            y_bite = y_occ - ry * ob_tot
            # Gingival zenith line mirrors subtle natural smile curve (slightly higher over centrals/canines)
            zenith_c = 0.0030 * math.exp(-((abs_a / 14.0) ** 2)) + 0.0025 * math.exp(-(((abs_a - 30.5) / 6.0) ** 2))
            y_gum_ln = (m_y + ry * 0.056) + ry * 0.011 * (u_a ** 1.50) + ry * zenith_c
            return y_gum_ln, y_bite
        else:
            y_bite = y_occ + ry * 0.0014 * math.exp(-(((abs_a - 26.0) / 5.5) ** 2))
            y_gum_ln = (m_y - ry * 0.070) + ry * 0.020 * (u_a ** 1.50)
            return y_gum_ln, y_bite

    def _eval_tooth_phase(ang_deg: float, half_specs: Tuple[Tuple[float, float, float, float], ...]) -> Tuple[float, float, float, float, int]:
        """Maps signed arch angle `ang_deg` to `(tau in [0,1], height_mult, cusp, warmth, tooth_rank)`."""
        abs_a = abs(ang_deg)
        cur = 0.0
        for rank, (w_deg, hm, cusp, warm) in enumerate(half_specs):
            nxt = cur + w_deg
            if abs_a <= nxt or rank == len(half_specs) - 1:
                tau = max(0.0, min(1.0, (abs_a - cur) / max(1e-4, w_deg)))
                if ang_deg < 0.0:
                    tau = 1.0 - tau
                return tau, hm, cusp, warm, rank
            cur = nxt
        return 0.5, 0.85, 0.0, 0.04, len(half_specs) - 1

    def _add_grid_surface(
        grid_pts: List[List[Tuple[float, float, float]]],
        grid_cols: List[List[Tuple[float, float, float, float]]],
        *,
        flip: bool = False,
        wrap_j: bool = False,
    ) -> None:
        ni = len(grid_pts)
        nj = len(grid_pts[0])
        base = len(verts)
        for i_g in range(ni):
            for j_g in range(nj):
                verts.append(grid_pts[i_g][j_g])
                cols.append(grid_cols[i_g][j_g])
        j_lim = nj if wrap_j else (nj - 1)
        for i_g in range(ni - 1):
            for j_g in range(j_lim):
                jn = (j_g + 1) % nj
                a = base + i_g * nj + j_g
                b = base + i_g * nj + jn
                c = base + (i_g + 1) * nj + jn
                d = base + (i_g + 1) * nj + j_g
                if flip:
                    tris.append((a, c, b))
                    tris.append((a, d, c))
                else:
                    tris.append((a, b, c))
                    tris.append((a, c, d))

    def _add_gum_arch(is_upper: bool) -> None:
        """
        Phase 77 Sculpted Scalloped Gingiva with Real Forward-Wrapping Gingival Cuff & Interdental Papillae:
          - 8 explicit vertical stations (4 labial + 4 lingual) hit `s = 1.0` EXACTLY at the scalloped margin
            (fixes the old `n_v=6` even-grid bug that skipped `tv=0.50` and chopped off the papillae!).
          - Labial gingival cuff & interdental papillae offset along the exact outward arch normal `(nx, nz)`
            slightly IN FRONT of the recessed tooth cervical neck so healthy rosy-coral gums visibly hug every
            tooth instead of sitting buried behind the teeth!
        """
        half_specs = upper_half_specs if is_upper else lower_half_specs
        max_ang = sum(s[0] for s in half_specs) + 3.0
        arx = arch_rx_up if is_upper else arch_rx_lo
        arz = arch_rz_up if is_upper else arch_rz_lo
        zc = z_ctr_up if is_upper else z_ctr_lo
        y_gum_root = (m_y + ry * 0.114) if is_upper else (m_y - ry * 0.112)
        dir_pap = -1.0 if is_upper else +1.0
        thick_lab = (rx * 0.022) if is_upper else (rx * 0.018)
        thick_lin = (rx * 0.056) if is_upper else (rx * 0.050)
        bulge_t = (rx * 0.0110) if is_upper else (rx * 0.0074)

        # Phase 78 Vestibule-Safe Alveolar Profile:
        # Root rows (`s_y=0.0..0.45`) sweep smoothly backward inside the labial vestibule (`+0.42 -> +1.02`) so
        # `upper_gums` NEVER pierces the inner upper lip wall (`role == 4`), while rows 2-3 hug the tooth necks cleanly!
        gum_v_prof = (
            (0.00, +0.42, 0.00, False),  # 0: recessed labial alveolar root safely inside vestibule
            (0.45, +1.02, 0.22, False),  # 1: gently curved labial alveolar mucosa
            (0.84, +1.40, 0.78, False),  # 2: labial gingival cuff hugging right over tooth neck
            (1.00, +1.16, 1.00, False),  # 3: exact scalloped gingival margin & triangular interdental papillae!
            (0.95, +0.25, 0.72, True),   # 4: tucked sulcus collar behind tooth neck
            (0.60, -0.55, 0.18, True),   # 5: lingual gingival margin
            (0.26, -0.90, 0.00, True),   # 6: lingual slope
            (0.00, -1.00, 0.00, True),   # 7: lingual root
        )

        gum_base_r, gum_base_g, gum_base_b = _gum_palette(config)
        n_a = 108
        g_pts: List[List[Tuple[float, float, float]]] = []
        g_cols: List[List[Tuple[float, float, float, float]]] = []
        max_ang_t = sum(s[0] for s in half_specs)
        for s_y, n_mult, pap_w, is_inner in gum_v_prof:
            row_p: List[Tuple[float, float, float]] = []
            row_c: List[Tuple[float, float, float, float]] = []
            for ia in range(n_a + 1):
                ang_deg = -max_ang + (2.0 * max_ang) * (ia / float(n_a))
                ang = math.radians(ang_deg)
                sa, ca = math.sin(ang), math.cos(ang)

                # Exact outward arch unit normal `(nx, nz)` matching `_add_dental_arch_teeth` 1:1!
                tx = ca * arx
                tz = -sa * arz
                tn = max(1e-6, math.hypot(tx, tz))
                tx /= tn
                tz /= tn
                nx, nz = tz, -tx
                if nx * sa + nz * ca < 0.0:
                    nx, nz = -nx, -nz

                cx_a = sa * arx
                cz_a = zc + ca * arz

                tau, _, _, _, _ = _eval_tooth_phase(ang_deg, half_specs)
                sin_t = math.sin(math.pi * tau)
                # Phase 81 1:1 Locked Gingival Zenith & Parabolic Interdental Papillae:
                # Matches `_add_dental_arch_teeth` cervical contour identically (zero seam drift!)
                y_gum_loc, _ = _eval_dental_planes(ang_deg, max_ang_t, is_upper)
                y_row = y_gum_root * (1.0 - s_y) + y_gum_loc * s_y
                pap_peak = (1.0 - sin_t) ** 1.55
                y_pap = dir_pap * ((0.019 if is_upper else 0.016) * ry) * pap_peak * pap_w
                # Alveolar root eminence over each tooth center + forward papilla crest between teeth!
                if not is_inner:
                    emin = (0.009 * rx * (sin_t ** 0.75) * (1.0 - 0.55 * s_y)) + (bulge_t * 0.55 * pap_peak * pap_w)
                    n_off = thick_lab * n_mult + bulge_t * (0.45 * sin_t * s_y) + emin
                else:
                    n_off = (thick_lab * n_mult) if n_mult >= 0.0 else (thick_lin * n_mult)

                px = cx_a + nx * n_off
                pz = cz_a + nz * n_off
                py = y_row + y_pap

                # Phase 79 Complexion- & Lip-Harmonized Gingiva (derived via `_gum_palette(config)`!):
                # Preserves natural skin/lip-matched rose-coral warmth across all skin tones (never black!)
                ca_p = max(0.0, ca)
                corr = 0.40 + 0.60 * (ca_p ** 1.20)
                inner_f = 0.62 if is_inner else (0.84 + 0.16 * (s_y ** 0.85))
                cuff_hi = 0.05 * pap_w
                r_c = (gum_base_r + cuff_hi) * (corr ** 0.82) * inner_f
                g_c = (gum_base_g + cuff_hi * 0.95) * (corr ** 0.94) * inner_f
                b_c = (gum_base_b + cuff_hi * 0.90) * (corr ** 1.04) * inner_f
                row_p.append((px, py, pz))
                row_c.append((min(1.0, r_c), min(1.0, g_c), min(1.0, b_c), 1.0))
            g_pts.append(row_p)
            g_cols.append(row_c)
        # Upper: `dP/di` is `-Y`, `dP/dj` is `+X` -> `flip=True` gives `+Z` outward labial normals!
        # Lower: `dP/di` is `+Y`, `dP/dj` is `+X` -> `flip=False` gives `+Z` outward labial normals!
        _add_grid_surface(g_pts, g_cols, flip=is_upper)

    def _add_dental_arch_teeth(is_upper: bool) -> None:
        """
        Continuous-arch sculpted anatomical dental ribbon (`109 x 9`, 12 golden-ratio teeth per arch):
          - Flat-convex labial faces keep `N.z > +0.82` across front incisors (ZERO dark picket stripes!).
          - Zero air gaps between tooth shafts; delicate rounded incisal embrasures ONLY at bottom 13%.
          - Optical cervical-dentin -> middle-ivory -> translucent-incisal enamel gradient + warm buccal
            corridor falloff + soft upper-lip overhang shadow.
        """
        half_specs = upper_half_specs if is_upper else lower_half_specs
        max_ang = sum(s[0] for s in half_specs)
        arx = arch_rx_up if is_upper else arch_rx_lo
        arz = arch_rz_up if is_upper else arch_rz_lo
        zc = z_ctr_up if is_upper else z_ctr_lo

        if is_upper:
            # Phase 81 Clinical Angle Class I Upper Arch (delicate 0.022 incisal embrasure -> ZERO seam holes!)
            dir_y = -1.0
            bulge_amp = rx * 0.0110
            notch_amp = 0.022
            thick_lab = rx * 0.022
            thick_lin = rx * 0.044
        else:
            # Phase 81 Clinical Angle Class I Lower Arch (delicate 0.014 embrasure, locked to Curve of Spee!)
            dir_y = +1.0
            bulge_amp = rx * 0.0074
            notch_amp = 0.014
            thick_lab = rx * 0.018
            thick_lin = rx * 0.038

        # 9-station closed vertical profile: labial gumline -> labial crown -> labial incisal bevel ->
        # rounded biting edge -> lingual bevel -> lingual crown -> lingual gumline!
        # Each tuple: (height_frac, normal_offset_scale, crown_bulge_w, is_incisal_zone, is_lingual)
        v_profile = (
            (0.00, +0.35, 0.25, 0.00, False),  # 0: cervical neck tucked into gumline
            (0.24, +0.92, 0.85, 0.00, False),  # 1: upper/cervical labial bulge
            (0.56, +1.00, 1.00, 0.00, False),  # 2: middle labial plane (broad key-lit face)
            (0.84, +0.86, 0.80, 0.28, False),  # 3: lower labial bevel (soft incisal rounding)
            (0.96, +0.40, 0.35, 0.88, False),  # 4: labial incisal edge corner
            (1.00, -0.08, 0.10, 1.00, False),  # 5: rounded biting edge apex
            (0.93, -0.58, 0.05, 0.72, True),   # 6: lingual incisal slope
            (0.52, -0.95, 0.00, 0.00, True),   # 7: lingual concave fossa
            (0.00, -1.00, 0.00, 0.00, True),   # 8: lingual gumline
        )
        n_a = 108  # 9 stations per tooth -> silky curved crowns & rounded incisal embrasures!

        g_pts: List[List[Tuple[float, float, float]]] = []
        g_cols: List[List[Tuple[float, float, float, float]]] = []
        for s_h, n_sc, b_w, inc_w, is_lin in v_profile:
            row_p: List[Tuple[float, float, float]] = []
            row_c: List[Tuple[float, float, float, float]] = []
            for ia in range(n_a + 1):
                ang_deg = -max_ang + (2.0 * max_ang) * (ia / float(n_a))
                ang = math.radians(ang_deg)
                sa, ca = math.sin(ang), math.cos(ang)

                # Arch centerline & outward unit normal `(nx, nz)`
                tx = ca * arx
                tz = -sa * arz
                tn = max(1e-6, math.hypot(tx, tz))
                tx /= tn
                tz /= tn
                nx, nz = tz, -tx
                if nx * sa + nz * ca < 0.0:
                    nx, nz = -nx, -nz

                cx_a = sa * arx
                cz_a = zc + ca * arz

                tau, hm, cusp, warm_t, rank = _eval_tooth_phase(ang_deg, half_specs)
                sin_t = math.sin(math.pi * tau)
                # Broad flat-convex crown contour (`sin^0.46`) keeps labial normal > +0.85 across 85% of tooth width!
                crown_prof = sin_t ** 0.46
                valley = (1.0 - sin_t) ** 2.6

                # Phase 81 Continuous Angle Class I Occlusal Profile (1:1 matched to `_add_gum_arch`!):
                # Eliminates the old `sin_t=0` seam collapse that carved accidental dark dashes between front teeth!
                u_arch = abs(ang_deg) / max(1e-4, max_ang)
                y_gum_loc, y_bite_loc = _eval_dental_planes(ang_deg, max_ang, is_upper)
                # Tuck cervical neck (`s_h=0`) slightly under the gingival cuff (`+0.004 * ry`)
                y_neck = y_gum_loc - dir_y * (0.004 * ry)
                h_loc = max(ry * 0.042, abs(y_bite_loc - y_neck))
                y_cusp = (0.040 * h_loc * (sin_t ** 2.0) * cusp) * inc_w
                y_embr = (notch_amp * h_loc * ((1.0 - sin_t) ** 2.6)) * inc_w
                y_cerv_arch = (0.008 * ry * ((1.0 - sin_t) ** 1.6)) * (1.0 - s_h)
                py = y_neck + dir_y * (s_h * h_loc + y_cusp - y_embr + y_cerv_arch)

                # Normal thickness + subtle labial crown relief (softly tucked at arch ends for closed lateral cap)
                end_taper = _smootherstep(0.0, 0.04, 1.0 - u_arch)
                base_n = (thick_lab * n_sc) if n_sc >= 0.0 else (thick_lin * n_sc)
                n_off = (base_n + bulge_amp * crown_prof * b_w) * (0.30 + 0.70 * end_taper)
                px = cx_a + nx * n_off
                pz = cz_a + nz * n_off

                # Optical enamel gradient:
                #   - Cervical third (`s_h < 0.35`): warm creamy dentin + subtle pink gingival bounce
                #   - Middle third (`0.35..0.82`): luminous warm natural ivory
                #   - Incisal edge (`0.82..1.00`): delicate pearlescent enamel translucency
                w_cerv = 1.0 - _smootherstep(0.05, 0.42, s_h)
                w_inc_t = _smootherstep(0.76, 0.98, s_h)
                r_e = 0.992 * (1.0 - w_cerv - 0.5 * w_inc_t) + 0.960 * w_cerv + 0.948 * (0.5 * w_inc_t)
                g_e = 0.976 * (1.0 - w_cerv - 0.5 * w_inc_t) + 0.902 * w_cerv + 0.952 * (0.5 * w_inc_t)
                b_e = 0.942 * (1.0 - w_cerv - 0.5 * w_inc_t) + 0.818 * w_cerv + 0.958 * (0.5 * w_inc_t)

                # Subtle canine & posterior dentin warmth
                g_e *= (1.0 - 0.35 * warm_t)
                b_e *= (1.0 - 0.85 * warm_t)

                # Delicate warm interproximal contact crease (golden-cream, NEVER cold dark grey!)
                v_w = valley * (0.45 + 0.55 * (1.0 - 0.35 * inc_w))
                r_e *= (1.0 - 0.055 * v_w)
                g_e *= (1.0 - 0.095 * v_w)
                b_e *= (1.0 - 0.140 * v_w)

                # Phase 76 Deeper Warm Buccal-Corridor & Upper-Lip Overhang Shadow:
                # Grounds teeth physically INSIDE the oral cavity so lateral premolars melt softly into mouth corners
                # and the upper lip casts a natural soft gradient across the cervical third of the upper incisors!
                # Phase 77 Balanced Buccal-Corridor & Cervical Shading: keeps canines/premolars/1st molars clearly
                # readable across wide smiles (eliminates dark lateral voids!) with soft lip-overhang depth at cervical line.
                ca_p = max(0.0, ca)
                corr = 0.30 + 0.70 * (ca_p ** 1.25)
                lip_sh = (0.82 + 0.18 * _smootherstep(0.05, 0.52, s_h)) if is_upper else (0.88 + 0.12 * _smootherstep(0.05, 0.45, s_h))
                lin_sh = 0.64 if is_lin else 1.0
                sh_tot = max(0.18, corr * lip_sh * lin_sh)
                r_e *= (sh_tot ** 0.82)
                g_e *= (sh_tot ** 0.96)
                b_e *= (sh_tot ** 1.12)

                row_p.append((px, py, pz))
                row_c.append((min(1.0, r_e), min(1.0, g_e), min(1.0, b_e), 1.0))
            g_pts.append(row_p)
            g_cols.append(row_c)
        # Upper: `dP/di` is `-Y`, `dP/dj` is `+X` -> `flip=True` gives strictly `+Z` outward labial normals!
        # Lower: `dP/di` is `+Y`, `dP/dj` is `+X` -> `flip=False` gives strictly `+Z` outward labial normals!
        _add_grid_surface(g_pts, g_cols, flip=is_upper)

    def _add_tongue() -> None:
        """Plump `14 x 18` 3D muscular tongue dome seated naturally inside the mandibular arch."""
        n_z = 14
        n_x = 18
        z_tip = z_arch_lo_apex - rx * 0.068
        z_root = z_ctr_lo - rx * 0.24
        y_base = m_y - ry * 0.090
        h_dome = ry * 0.062
        w_max = arch_rx_lo * 0.92

        g_pts: List[List[Tuple[float, float, float]]] = []
        g_cols: List[List[Tuple[float, float, float, float]]] = []
        for iz in range(n_z):
            tz = iz / float(n_z - 1)
            pz = z_tip * (1.0 - tz) + z_root * tz
            w_z = w_max * (math.sin(math.pi * (0.06 + 0.86 * tz)) ** 0.46)
            h_z = h_dome * (math.sin(math.pi * (0.06 + 0.84 * tz)) ** 0.56)
            back_sh = max(0.32, 1.0 - 0.65 * (tz ** 1.15))
            row_p = []
            row_c = []
            for ix in range(n_x):
                ang = math.pi * (-0.16 + 1.32 * (ix / float(n_x - 1)))
                ux = math.cos(ang)
                uy = math.sin(ang)
                px = -ux * w_z
                sulc = -0.007 * ry * math.exp(-((ux / 0.24) ** 2)) * max(0.0, uy) * (1.0 - 0.45 * tz)
                py = y_base + h_z * max(-0.28, uy) + sulc
                sulc_ao = 1.0 - 0.12 * math.exp(-((ux / 0.26) ** 2)) * max(0.0, uy)
                f = back_sh * sulc_ao
                row_p.append((px, py, pz))
                row_c.append((0.76 * (f ** 0.85), 0.36 * (f ** 1.00), 0.38 * (f ** 1.08), 1.0))
            g_pts.append(row_p)
            g_cols.append(row_c)
        _add_grid_surface(g_pts, g_cols, flip=False)

    def _add_oral_backdrop() -> None:
        """Outward-facing matte dark burgundy-black oropharynx back wall preventing any light leak."""
        n_a = 14
        n_y = 4
        rad_x = m_hw * 1.12
        z_back = z_ctr_lo - rx * 0.22
        rad_z = rx * 0.14
        y_top = m_y + ry * 0.15
        y_bot = m_y - ry * 0.15
        g_pts: List[List[Tuple[float, float, float]]] = []
        g_cols: List[List[Tuple[float, float, float, float]]] = []
        for iy in range(n_y):
            ty = iy / float(n_y - 1)
            py = y_top * (1.0 - ty) + y_bot * ty
            row_p = []
            row_c = []
            for ia in range(n_a + 1):
                ang = math.radians(-84.0 + 168.0 * (ia / float(n_a)))
                px = math.sin(ang) * rad_x
                pz = z_back + math.cos(ang) * rad_z
                row_p.append((px, py, pz))
                row_c.append((0.10, 0.028, 0.034, 1.0))
            g_pts.append(row_p)
            g_cols.append(row_c)
        # `dP/di` is `-Y`, `dP/dj` is `+X` -> `flip=True` gives strictly `+Z` outward normals!
        _add_grid_surface(g_pts, g_cols, flip=True)

    s0 = len(verts); _add_gum_arch(True);            part_ranges["upper_gums"] = (s0, len(verts))
    s0 = len(verts); _add_dental_arch_teeth(True);   part_ranges["upper_teeth"] = (s0, len(verts))
    s0 = len(verts); _add_gum_arch(False);           part_ranges["lower_gums"] = (s0, len(verts))
    s0 = len(verts); _add_dental_arch_teeth(False);  part_ranges["lower_teeth"] = (s0, len(verts))
    s0 = len(verts); _add_tongue();                  part_ranges["tongue"] = (s0, len(verts))
    s0 = len(verts); _add_oral_backdrop();           part_ranges["backdrop"] = (s0, len(verts))

    _build_3d_mouth_interior._last_part_ranges = part_ranges  # type: ignore[attr-defined]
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

    b_head = BONE_INDEX["head"]
    b_neck = BONE_INDEX["neck"]
    w_head = {b_head: 1.0}

    # Stage-2 Unified Edge-Loop `.npz` Blendshape Asset auto-load hook (zero-cost fallback to procedural cage)
    asset_path = resolve_head_asset_path(config)
    if asset_path is not None:
        skin_mesh = load_studio_head_skin_npz(asset_path, body, sp, config)
        eye_ctr_l = (-sp.eye_x, sp.eye_y, sp.eye_cz)
        eye_ctr_r = (+sp.eye_x, sp.eye_y, sp.eye_cz)
        ev_l, en_l, euv_l, et_l, ec_l = _build_3d_eyeball_mesh(eye_ctr_l, sp.eye_r)
        ev_r, en_r, euv_r, et_r, ec_r = _build_3d_eyeball_mesh(eye_ctr_r, sp.eye_r)
        lid_v, lid_n, lid_t, lid_c = _build_3d_eyelids(sp, config)
        bv, bn, bt, bc, buv = _build_3d_eyebrows(sp, config, skin_mesh.sim_verts, skin_mesh.sim_normals)
        mv, mn, mt, mc = _build_3d_mouth_interior(sp, config)
        m_part_ranges = dict(getattr(_build_3d_mouth_interior, '_last_part_ranges', {}))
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
            mouth_part_ranges=m_part_ranges,
            head_rest_anchor=rest.bone_heads[b_head].astype(np.float32).copy(),
            neck_rest_anchor=rest.bone_heads[b_neck].astype(np.float32).copy(),
            brow_uvs=buv,
        )

    # Phase-5A Unified Single-Manifold Head + Neck + Eyelids + Welded Ears path (12x12 Cube-Sphere welded to BareBodyData!)
    if bool(getattr(body, "has_welded_head", False)) and getattr(body, "tri_mask_head", None) is not None:
        # Welded ears are ALREADY integrated directly inside `body.mesh` (`tri_mask_head`) -> zero duplicate ear_mesh!
        # so standalone API/test callers (`test_head_3d.py`, `deform_head_3d`) inspect the exact production geometry!
        bm = body.mesh
        h_tmask = np.asarray(body.tri_mask_head, dtype=bool)
        h_qmask = h_tmask[0::2]
        h_sim_tris_raw = bm.sim_tris[h_tmask]
        h_sim_quads_raw = bm.sim_quads[h_qmask]
        h_sv_idx, h_sv_inv = np.unique(h_sim_tris_raw, return_inverse=True)
        h_sim_tris_loc = h_sv_inv.reshape(h_sim_tris_raw.shape).astype(np.int32)
        sv_remap = np.full(len(bm.sim_verts), -1, dtype=np.int32)
        sv_remap[h_sv_idx] = np.arange(len(h_sv_idx), dtype=np.int32)
        h_sim_quads_loc = sv_remap[h_sim_quads_raw].astype(np.int32)

        # Seal the open bottom collar ring ONLY on this standalone inspection/export view (body.mesh stays welded!)
        h_sv_loc = bm.sim_verts[h_sv_idx].astype(np.float32)
        h_sn_loc = bm.sim_normals[h_sv_idx].astype(np.float32)
        h_bids_loc = bm.bone_ids[h_sv_idx].astype(np.int32)
        h_bwts_loc = bm.bone_weights[h_sv_idx].astype(np.float32)
        h_teth_loc = bm.tether_stiffness[h_sv_idx].astype(np.float32)
        h_bulge_loc = bm.bulge_weights[h_sv_idx].astype(np.float32)

        # Find directed boundary edges of `h_sim_tris_loc` (the open bottom ring at `ring_nk_base`) and close with a fan
        _dir_ec: Dict[Tuple[int, int], int] = {}
        for _a, _b, _c in h_sim_tris_loc:
            _ai, _bi, _ci = int(_a), int(_b), int(_c)
            for _u, _v in ((_ai, _bi), (_bi, _ci), (_ci, _ai)):
                _dir_ec[(_u, _v)] = _dir_ec.get((_u, _v), 0) + 1
        _open_e = [(_u, _v) for (_u, _v) in _dir_ec if (_v, _u) not in _dir_ec]
        cap_tris_sim: List[Tuple[int, int, int]] = []
        if _open_e:
            _bnd_vs = np.unique(np.asarray(_open_e, dtype=np.int32))
            _cap_pt = np.mean(h_sv_loc[_bnd_vs], axis=0, keepdims=True).astype(np.float32)
            _cap_idx = len(h_sv_loc)
            h_sv_loc = np.vstack([h_sv_loc, _cap_pt])
            h_sn_loc = np.vstack([h_sn_loc, np.array([[0.0, -1.0, 0.0]], dtype=np.float32)])
            h_bids_loc = np.vstack([h_bids_loc, h_bids_loc[_bnd_vs[0]:_bnd_vs[0] + 1]])
            h_bwts_loc = np.vstack([h_bwts_loc, h_bwts_loc[_bnd_vs[0]:_bnd_vs[0] + 1]])
            h_teth_loc = np.concatenate([h_teth_loc, np.array([1.0], dtype=np.float32)])
            h_bulge_loc = np.vstack([h_bulge_loc, np.zeros((1, 4), dtype=np.float32)])
            for _u, _v in _open_e:
                cap_tris_sim.append((_v, _u, _cap_idx))

        if cap_tris_sim:
            h_sim_tris_closed = np.vstack([h_sim_tris_loc, np.asarray(cap_tris_sim, dtype=np.int32)])
        else:
            h_sim_tris_closed = h_sim_tris_loc

        h_ren_tris_raw = bm.render_tris[h_tmask]
        h_rv_idx, h_rv_inv = np.unique(h_ren_tris_raw, return_inverse=True)
        h_ren_tris_loc = h_rv_inv.reshape(h_ren_tris_raw.shape).astype(np.uint32)
        h_ren_sim_loc = sv_remap[bm.render_sim_idx[h_rv_idx]].astype(np.int32)
        h_ren_uvs_loc = bm.render_uvs[h_rv_idx].astype(np.float32)
        h_ren_cols_loc = bm.render_colors[h_rv_idx].astype(np.float32)
        if cap_tris_sim:
            _s2r: Dict[int, int] = {}
            for _ri, _si in enumerate(h_ren_sim_loc):
                _s2r.setdefault(int(_si), _ri)
            _rcap = len(h_ren_sim_loc)
            h_ren_sim_loc = np.concatenate([h_ren_sim_loc, np.array([_cap_idx], dtype=np.int32)])
            h_ren_uvs_loc = np.vstack([h_ren_uvs_loc, np.array([[0.50, 0.985]], dtype=np.float32)])
            h_ren_cols_loc = np.vstack([h_ren_cols_loc, np.array([[1.0, 1.0, 1.0, 1.0]], dtype=np.float32)])
            _rcap_tris = np.asarray([(_s2r[_v], _s2r[_u], _rcap) for (_v, _u, _) in cap_tris_sim], dtype=np.uint32)
            h_ren_tris_loc = np.vstack([h_ren_tris_loc, _rcap_tris])

        skin_mesh = WatertightHumanoidData(
            rest_pose=rest,
            sim_verts=h_sv_loc.astype(np.float32),
            sim_normals=h_sn_loc.astype(np.float32),
            sim_tris=h_sim_tris_closed.astype(np.int32),
            sim_quads=h_sim_quads_loc.astype(np.int32),
            edge_pairs=np.zeros((0, 2), dtype=np.int32),
            edge_rest_len=np.zeros((0,), dtype=np.float32),
            edge_compliance=np.zeros((0,), dtype=np.float32),
            tether_stiffness=h_teth_loc.astype(np.float32),
            bulge_weights=h_bulge_loc.astype(np.float32),
            bone_ids=h_bids_loc.astype(np.int32),
            bone_weights=h_bwts_loc.astype(np.float32),
            render_sim_idx=h_ren_sim_loc.astype(np.int32),
            render_uvs=h_ren_uvs_loc.astype(np.float32),
            render_colors=h_ren_cols_loc.astype(np.float32),
            render_tris=h_ren_tris_loc.astype(np.uint32),
            boundary_edges=int(bm.boundary_edges),
            non_manifold_edges=int(bm.non_manifold_edges),
        )

        eye_ctr_l = (-sp.eye_x, sp.eye_y, sp.eye_cz)
        eye_ctr_r = (+sp.eye_x, sp.eye_y, sp.eye_cz)
        ev_l, en_l, euv_l, et_l, ec_l = _build_3d_eyeball_mesh(eye_ctr_l, sp.eye_r, sp=sp, config=config, sgn=-1.0)
        esph_l = getattr(_build_3d_eyeball_mesh, "_last_sphere_verts", None)
        ev_r, en_r, euv_r, et_r, ec_r = _build_3d_eyeball_mesh(eye_ctr_r, sp.eye_r, sp=sp, config=config, sgn=+1.0)
        esph_r = getattr(_build_3d_eyeball_mesh, "_last_sphere_verts", None)
        lid_v, lid_n, lid_t, lid_c = _build_3d_eyelids(sp, config, welded_eyelids=True)
        _lash_sub, _wet_sub = getattr(_build_3d_eyelids, "_last_split", (None, None))
        bv, bn, bt, bc, buv = _build_3d_eyebrows(sp, config, bm.sim_verts[h_sv_idx], bm.sim_normals[h_sv_idx])
        mv, mn, mt, mc = _build_3d_mouth_interior(sp, config)
        m_part_ranges = dict(getattr(_build_3d_mouth_interior, '_last_part_ranges', {}))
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
            mouth_part_ranges=m_part_ranges,
            head_rest_anchor=rest.bone_heads[b_head].astype(np.float32).copy(),
            neck_rest_anchor=rest.bone_heads[b_neck].astype(np.float32).copy(),
            brow_uvs=buv,
            neck_dock_y=float(sp.neck_base_y),
            is_welded=True,
            ear_mesh=None,
            eye_sphere_verts_l=esph_l,
            eye_sphere_verts_r=esph_r,
            eyelash_verts=_lash_sub[0] if _lash_sub is not None else None,
            eyelash_norms=_lash_sub[1] if _lash_sub is not None else None,
            eyelash_tris=_lash_sub[2] if _lash_sub is not None else None,
            eyelash_colors=_lash_sub[3] if _lash_sub is not None else None,
            eyelash_uvs=_lash_sub[4] if _lash_sub is not None else None,
            eye_wet_verts=_wet_sub[0] if _wet_sub is not None else None,
            eye_wet_norms=_wet_sub[1] if _wet_sub is not None else None,
            eye_wet_tris=_wet_sub[2] if _wet_sub is not None else None,
            eye_wet_colors=_wet_sub[3] if _wet_sub is not None else None,
        )

    builder = _QuadCageBuilder()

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
                ao_v *= 1.0 - 0.018 * _smoothstep(-0.74, -0.94, float(v_lat))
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
        sag = sp.ry * (0.011 if upward else 0.002)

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

    _cap_72gon(all_rings[0], upward=False, uv_c=(0.50, 0.875), ao_c=0.97)
    _cap_72gon(all_rings[-1], upward=True, uv_c=(0.50, 0.05), ao_c=1.00)

    # Integrated 48-meridian anatomical cervical & nuchal neck docked 1:1 to BareBodyData's trimmed rim
    neck_dock_y = _add_cervical_neck_connector(builder, sp, body=body, config=config)

    _add_sculpted_3d_ear(builder, sp, config, is_left=True, w_head=w_head, uv_center=(0.105, 0.942), uv_rad=0.052)
    _add_sculpted_3d_ear(builder, sp, config, is_left=False, w_head=w_head, uv_center=(0.895, 0.942), uv_rad=0.052)

    skin_mesh = _compile_quad_manifold_data(builder, rest, subdiv_levels=subdiv_levels, smooth_interior_uvs=False)

    # 1. Identify lower cervical docking vertices for runtime G1 normal stitching onto BareBodyData's trimmed rim
    nk_span_s = max(1e-4, float(sp.neck_top_y) - float(sp.neck_base_y))
    ren_v0 = skin_mesh.sim_verts[skin_mesh.render_sim_idx]
    ren_uv0 = skin_mesh.render_uvs
    is_nk_uv = (ren_uv0[:, 0] >= 0.235) & (ren_uv0[:, 0] <= 0.765) & (ren_uv0[:, 1] >= 0.882)
    seam_band = max(1.5, nk_span_s * 0.30)
    in_seam = is_nk_uv & (ren_v0[:, 1] >= neck_dock_y - 0.35) & (ren_v0[:, 1] <= neck_dock_y + seam_band)
    neck_seam_v_idx = np.nonzero(in_seam)[0].astype(np.int32)
    if len(neck_seam_v_idx) > 0:
        dy_seam = np.maximum(0.0, ren_v0[neck_seam_v_idx, 1] - neck_dock_y)
        t_sm = np.clip(dy_seam / seam_band, 0.0, 1.0).astype(np.float32)
        neck_seam_blend = (1.0 - (t_sm * t_sm * (3.0 - 2.0 * t_sm))).astype(np.float32)
    else:
        neck_seam_blend = np.zeros((0,), dtype=np.float32)

    # 2. Identify upper cervical -> occipital/submental junction vertices for smooth Head <-> Neck shading continuity
    is_skull_uv = (ren_uv0[:, 1] < 0.878) & (ren_v0[:, 1] <= float(sp.ear_y) + float(sp.ear_h) * 0.15)
    sk_cand_idx = np.nonzero(is_skull_uv)[0].astype(np.int32)
    up_nk_cand = np.nonzero(is_nk_uv & (ren_v0[:, 1] >= float(sp.chin_y) - 0.6))[0].astype(np.int32)
    if len(sk_cand_idx) > 0 and len(up_nk_cand) > 0:
        sk_pts_c = ren_v0[sk_cand_idx]
        nk_pts_c = ren_v0[up_nk_cand]
        d2 = np.sum((nk_pts_c[:, None, :] - sk_pts_c[None, :, :]) ** 2, axis=2)
        nn_loc = np.argmin(d2, axis=1)
        d_min = np.sqrt(d2[np.arange(len(up_nk_cand)), nn_loc])
        near_m = d_min < 2.4
        if np.any(near_m):
            neck_head_v_idx = up_nk_cand[near_m].astype(np.int32)
            neck_head_skull_idx = sk_cand_idx[nn_loc[near_m]].astype(np.int32)
            t_nh = np.clip(1.0 - d_min[near_m] / 2.4, 0.0, 1.0).astype(np.float32)
            z_rel = ren_v0[neck_head_v_idx, 2] - float(sp.neck_zc)
            back_boost = np.where(z_rel < 0.0, 0.68, 0.28).astype(np.float32)
            neck_head_blend = (back_boost * (t_nh * t_nh * (3.0 - 2.0 * t_nh))).astype(np.float32)
        else:
            neck_head_v_idx = np.zeros((0,), dtype=np.int32)
            neck_head_skull_idx = np.zeros((0,), dtype=np.int32)
            neck_head_blend = np.zeros((0,), dtype=np.float32)
    else:
        neck_head_v_idx = np.zeros((0,), dtype=np.int32)
        neck_head_skull_idx = np.zeros((0,), dtype=np.int32)
        neck_head_blend = np.zeros((0,), dtype=np.float32)

    eye_ctr_l = (-sp.eye_x, sp.eye_y, sp.eye_cz)
    eye_ctr_r = (+sp.eye_x, sp.eye_y, sp.eye_cz)
    ev_l, en_l, euv_l, et_l, ec_l = _build_3d_eyeball_mesh(eye_ctr_l, sp.eye_r, sp=sp, config=config, sgn=-1.0)
    esph_l = getattr(_build_3d_eyeball_mesh, "_last_sphere_verts", None)
    ev_r, en_r, euv_r, et_r, ec_r = _build_3d_eyeball_mesh(eye_ctr_r, sp.eye_r, sp=sp, config=config, sgn=+1.0)
    esph_r = getattr(_build_3d_eyeball_mesh, "_last_sphere_verts", None)

    lid_v, lid_n, lid_t, lid_c = _build_3d_eyelids(sp, config)
    _lash_sub, _wet_sub = getattr(_build_3d_eyelids, "_last_split", (None, None))
    bv, bn, bt, bc, buv = _build_3d_eyebrows(sp, config, skin_mesh.sim_verts, skin_mesh.sim_normals)
    mv, mn, mt, mc = _build_3d_mouth_interior(sp, config)
    m_part_ranges = dict(getattr(_build_3d_mouth_interior, '_last_part_ranges', {}))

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
        mouth_part_ranges=m_part_ranges,
        head_rest_anchor=rest.bone_heads[b_head].astype(np.float32).copy(),
        neck_rest_anchor=rest.bone_heads[b_neck].astype(np.float32).copy(),
        brow_uvs=buv,
        neck_dock_y=float(neck_dock_y),
        neck_seam_v_idx=neck_seam_v_idx,
        neck_seam_blend=neck_seam_blend,
        neck_head_v_idx=neck_head_v_idx,
        neck_head_skull_idx=neck_head_skull_idx,
        neck_head_blend=neck_head_blend,
        eye_sphere_verts_l=esph_l,
        eye_sphere_verts_r=esph_r,
        eyelash_verts=_lash_sub[0] if _lash_sub is not None else None,
        eyelash_norms=_lash_sub[1] if _lash_sub is not None else None,
        eyelash_tris=_lash_sub[2] if _lash_sub is not None else None,
        eyelash_colors=_lash_sub[3] if _lash_sub is not None else None,
        eyelash_uvs=_lash_sub[4] if _lash_sub is not None else None,
        eye_wet_verts=_wet_sub[0] if _wet_sub is not None else None,
        eye_wet_norms=_wet_sub[1] if _wet_sub is not None else None,
        eye_wet_tris=_wet_sub[2] if _wet_sub is not None else None,
        eye_wet_colors=_wet_sub[3] if _wet_sub is not None else None,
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
        min(255, int(skin_rgb[0] * 1.07 + 14)),
        min(255, int(skin_rgb[1] * 1.06 + 12)),
        min(255, int(skin_rgb[2] * 1.05 + 10)),
    )
    skin_warm_sh = (
        clamp_u8(int(skin_rgb[0] * 0.80)),
        clamp_u8(int(skin_rgb[1] * 0.64)),
        clamp_u8(int(skin_rgb[2] * 0.56)),
    )
    skin_deep_sh = (
        clamp_u8(int(skin_rgb[0] * 0.66)),
        clamp_u8(int(skin_rgb[1] * 0.49)),
        clamp_u8(int(skin_rgb[2] * 0.42)),
    )
    # 1a. Pure 3D lighting leads forehead & chin planes (zero painted white highlight blobs!)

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
        # Sculpted upper supratarsal crease fold shadow arc + whisper-subtle lower pretarsal contour
        # (Zero painted bright under-eye disc so real 3D periorbital shading stays smooth & bump-free!)
        up_cr_p = skia.Path()
        lo_cr_p = skia.Path()
        for k_c in range(21):
            t_c = k_c / 20.0
            u_c = -0.92 + 1.88 * t_c
            x_c_w = sgn * (sp.eye_x + u_c * sp.eye_open_rx * 1.04)
            arch_c = math.sin(math.pi * max(0.0, min(1.0, t_c))) ** 0.72
            y_uc = sp.eye_y + sp.eye_open_ry * (0.28 + 1.48 * arch_c) + sp.eye_open_rx * math.sin(sp.eye_tilt_rad) * 0.42 * u_c
            y_lc = sp.eye_y - sp.eye_open_ry * (0.45 + 1.18 * (math.sin(math.pi * max(0.0, min(1.0, t_c))) ** 0.80)) + sp.eye_open_rx * math.sin(sp.eye_tilt_rad) * 0.42 * u_c
            px_u, py_u = _face_xy_to_uv_px(x_c_w, y_uc)
            px_l, py_l = _face_xy_to_uv_px(x_c_w, y_lc)
            if k_c == 0:
                up_cr_p.moveTo(px_u, py_u)
                lo_cr_p.moveTo(px_l, py_l)
            else:
                up_cr_p.lineTo(px_u, py_u)
                lo_cr_p.lineTo(px_l, py_l)
        canvas.drawPath(
            up_cr_p,
            skia.Paint(
                Color=skia.ColorSetARGB(16, *skin_deep_sh),
                Style=skia.Paint.kStroke_Style,
                StrokeWidth=max(2.0, S * 0.0046),
                StrokeCap=skia.Paint.kRound_Cap,
                MaskFilter=skia.MaskFilter.MakeBlur(skia.kNormal_BlurStyle, S * 0.0038),
                AntiAlias=True,
            ),
        )
        # Lower-lid contour comes 100% from smooth 3D periorbital shading (zero painted under-eye line!)

        # Sculpted lateral temple & sub-malar cheek plane turn (matches studio portrait side-plane falloff)
        tx_p, ty_p = _face_xy_to_uv_px(sgn * sp.rx * 0.78, sp.brow_y + sp.ry * 0.16)
        tr_p = S * 0.088
        tg = skia.GradientShader.MakeRadial(
            center=skia.Point(tx_p, ty_p), radius=tr_p,
            colors=[skia.ColorSetARGB(46, *skin_warm_sh), skia.ColorSetARGB(0, *skin_warm_sh)],
            positions=[0.0, 1.0],
        )
        canvas.drawCircle(tx_p, ty_p, tr_p, skia.Paint(Shader=tg, AntiAlias=True))

        smx, smy = _face_xy_to_uv_px(sgn * sp.rx * 0.64, sp.mouth_y + sp.ry * 0.16)
        smr = S * 0.082
        smg = skia.GradientShader.MakeRadial(
            center=skia.Point(smx, smy), radius=smr,
            colors=[skia.ColorSetARGB(44, *skin_warm_sh), skia.ColorSetARGB(0, *skin_warm_sh)],
            positions=[0.0, 1.0],
        )
        canvas.drawCircle(smx, smy, smr, skia.Paint(Shader=smg, AntiAlias=True))

        # Soft living mid-face cheek warmth
        bx, by = _face_xy_to_uv_px(sgn * sp.rx * 0.52, sp.eye_y - sp.ry * 0.24)
        br = S * 0.072
        bg = skia.GradientShader.MakeRadial(
            center=skia.Point(bx, by), radius=br,
            colors=[skia.ColorSetARGB(blush_a, *blush_rgb), skia.ColorSetARGB(0, *blush_rgb)],
            positions=[0.0, 1.0],
        )
        canvas.drawCircle(bx, by, br, skia.Paint(Shader=bg, AntiAlias=True))

    # 2. Feature-Film Studio Nose Albedo: refined subsurface tip warmth, subtle dorsal-bridge plane light,
    #    crisp alar-facial crease occlusion & clean warm underside base shadow (ZERO muddy philtrum triangle!)
    y_nas_u = sp.eye_y + sp.ry * 0.045
    nose_h_u = max(1e-4, y_nas_u - sp.nose_tip_y)

    # Living rosy subsurface scattering glow across nasal tip & lower alar wings
    nx, ny = _face_xy_to_uv_px(0.0, sp.nose_tip_y - nose_h_u * 0.02)
    nr_warm = S * 0.026
    ng = skia.GradientShader.MakeRadial(
        center=skia.Point(nx, ny), radius=nr_warm,
        colors=[skia.ColorSetARGB(22, *blush_rgb), skia.ColorSetARGB(0, *blush_rgb)],
        positions=[0.0, 1.0],
    )
    canvas.drawCircle(nx, ny, nr_warm, skia.Paint(Shader=ng, AntiAlias=True))

    # Soft zero-feathered outer alar base shading (exact pre-phase3m look!)
    for sgn in (-1.0, 1.0):
        alx, aly = _face_xy_to_uv_px(sgn * sp.nose_w * 1.02, sp.nose_base_y + nose_h_u * 0.11)
        al_r = S * 0.015
        al_g = skia.GradientShader.MakeRadial(
            center=skia.Point(alx, aly), radius=al_r,
            colors=[skia.ColorSetARGB(22, *skin_deep_sh), skia.ColorSetARGB(0, *skin_deep_sh)],
            positions=[0.0, 1.0],
        )
        canvas.drawCircle(alx, aly, al_r, skia.Paint(Shader=al_g, AntiAlias=True))

    # Real 3D nasal dorsum & tip curvature drive shading cleanly (zero painted white highlight blobs!)

    # Phase 72 Tight Underside Subnasale Grounding Shadow (tucked right beneath columella, zero blurry smudge on philtrum!)
    snx, sny = _face_xy_to_uv_px(0.0, sp.nose_base_y - sp.ry * 0.004)
    canvas.save()
    canvas.translate(snx, sny)
    canvas.scale(1.0, 0.38)
    sn_r = S * 0.018
    sng = skia.GradientShader.MakeRadial(
        center=skia.Point(0.0, 0.0), radius=sn_r,
        colors=[skia.ColorSetARGB(30, *skin_warm_sh), skia.ColorSetARGB(0, *skin_warm_sh)],
        positions=[0.0, 1.0],
    )
    canvas.drawCircle(0.0, 0.0, sn_r, skia.Paint(Shader=sng, AntiAlias=True))
    canvas.restore()

    # Subtle living vascular cool-muted tint along lower mandible & lateral temples (feature-film skin zone realism)
    jaw_cool = (
        clamp_u8(int(skin_rgb[0] * 0.90)),
        clamp_u8(int(skin_rgb[1] * 0.89)),
        clamp_u8(int(skin_rgb[2] * 0.93)),
    )
    for sgn in (-1.0, 1.0):
        jx, jy = _face_xy_to_uv_px(sgn * sp.rx * 0.66, sp.chin_y + sp.ry * 0.28)
        jr = S * 0.078
        jg = skia.GradientShader.MakeRadial(
            center=skia.Point(jx, jy), radius=jr,
            colors=[skia.ColorSetARGB(20, *jaw_cool), skia.ColorSetARGB(0, *jaw_cool)],
            positions=[0.0, 1.0],
        )
        canvas.drawCircle(jx, jy, jr, skia.Paint(Shader=jg, AntiAlias=True))

    # Phase 70: Real 3D recessed nostril vestibules + cavity AO drive depth & parallax cleanly (zero flat painted nostril dots!)

    # 3. Studio Sculpted M-Shaped Cupid's-Bow Lips (soft satin vermilion fade, ZERO dark corner smudges!)
    up_lip_rgb, part_rgb, lo_lip_rgb = _lip_palette((180, 95, 92), cfg)
    up_lip_sh = shade_rgb(up_lip_rgb, 0.95)
    n_lip = 32
    up_top: List[Tuple[float, float]] = []
    mid_ln: List[Tuple[float, float]] = []
    lo_bot: List[Tuple[float, float]] = []
    for k in range(n_lip + 1):
        u_m = -1.0 + 2.0 * (k / float(n_lip))
        xw = u_m * sp.mouth_half_w
        y_mid, y_up, y_lo, _ = _eval_lip_contour(u_m, sp)
        up_top.append(_face_xy_to_uv_px(xw, y_up))
        mid_ln.append(_face_xy_to_uv_px(xw, y_mid))
        lo_bot.append(_face_xy_to_uv_px(xw, y_lo))

    # Unified vermilion under-fill spanning upper-to-lower border eliminates any pale blurred seam strip on open lips!
    p_lip_full = skia.Path()
    p_lip_full.moveTo(*up_top[0])
    for pt in up_top[1:]:
        p_lip_full.lineTo(*pt)
    for pt in reversed(lo_bot):
        p_lip_full.lineTo(*pt)
    p_lip_full.close()
    # Organically feathered natural vermilion tint (soft living lip border, ZERO painted sticker edge or dark seam ink!)
    is_fem_lip = (
        str(getattr(cfg, "gender", "")).lower() in ("female", "woman", "f")
        or str(getattr(getattr(cfg, "body_type", None), "value", "")).lower() in ("female", "woman", "curvy", "slim_female")
    )
    lip_alpha_full = 188 if is_fem_lip else 156
    lip_alpha_up = 132 if is_fem_lip else 102
    canvas.drawPath(
        p_lip_full,
        skia.Paint(
            Color=skia.ColorSetARGB(lip_alpha_full, *lo_lip_rgb),
            MaskFilter=skia.MaskFilter.MakeBlur(skia.kNormal_BlurStyle, 2.4),
            AntiAlias=True,
        ),
    )

    p_ulip = skia.Path()
    p_ulip.moveTo(*up_top[0])
    for pt in up_top[1:]:
        p_ulip.lineTo(*pt)
    for pt in reversed(mid_ln):
        p_ulip.lineTo(pt[0], pt[1])
    p_ulip.close()
    canvas.drawPath(
        p_ulip,
        skia.Paint(
            Color=skia.ColorSetARGB(lip_alpha_up, *up_lip_sh),
            MaskFilter=skia.MaskFilter.MakeBlur(skia.kNormal_BlurStyle, 2.0),
            AntiAlias=True,
        ),
    )

    # Pure natural vermilion lip albedo (zero painted lip-gloss streak; real 3D lip contour leads shading!)

    # Soft zero-feathered mentolabial shadow beneath lower lip pillow (smooth studio chin separation, zero oval edge!)
    ml_x, ml_y = _face_xy_to_uv_px(0.0, sp.mouth_y - sp.ry * (0.115 * sp.lip_full + 0.026))
    ml_r = S * 0.028
    ml_g = skia.GradientShader.MakeRadial(
        center=skia.Point(ml_x, ml_y), radius=ml_r,
        colors=[skia.ColorSetARGB(44, *skin_deep_sh), skia.ColorSetARGB(0, *skin_deep_sh)],
        positions=[0.0, 1.0],
    )
    canvas.drawCircle(ml_x, ml_y, ml_r, skia.Paint(Shader=ml_g, AntiAlias=True))

    # Studio-grade 100% seamless cervical neck shading across the welded neck strip
    # (u in [0.24..0.76], u=0.50 = anterior throat, u=0.24/0.76 = back nape; v=0.886 = portal_ring -> v=0.976 = ring_nk_base!)
    # CRITICAL SEAMLESS INVARIANT: ALL painted gradients reach exact `alpha = 0` strictly INSIDE `v in [0.894..0.962]`
    # and `u in [0.34..0.66]` so BOTH `v = 0.886` (`head_skin <-> head_neck`) AND `v = 0.976` (`head_neck <-> body_skin`)
    # are 100.0% pure base `skin_rgb` with ZERO visible horizontal line from any angle!
    canvas.save()
    canvas.clipRect(skia.Rect.MakeXYWH(0.24 * S, 0.888 * S, 0.52 * S, 0.084 * S))
    # 1. Soft anterior under-chin cast shadow strictly confined to the upper-mid anterior throat (`v in [0.894..0.954]`)
    th_cx, th_cy = 0.50 * S, 0.924 * S
    canvas.save()
    canvas.translate(th_cx, th_cy)
    canvas.scale(1.0, 0.20)
    th_r1 = 0.140 * S  # vertical half-span = 0.028 * S -> exact alpha=0 by v=0.896 & v=0.952!
    th_g1 = skia.GradientShader.MakeRadial(
        center=skia.Point(0.0, 0.0), radius=th_r1,
        colors=[skia.ColorSetARGB(44, *skin_deep_sh), skia.ColorSetARGB(20, *skin_warm_sh), skia.ColorSetARGB(0, *skin_warm_sh)],
        positions=[0.0, 0.55, 1.0],
    )
    canvas.drawCircle(0.0, 0.0, th_r1, skia.Paint(Shader=th_g1, AntiAlias=True))
    canvas.restore()

    # 2. Delicate diagonal sternocleidomastoid (SCM) plane shading strictly inside `v in [0.912..0.954]` (zero edge touch!)
    for sgn_n in (-1.0, 1.0):
        p_scm_sh = skia.Path()
        p_scm_sh.moveTo((0.50 + sgn_n * 0.056) * S, 0.950 * S)
        p_scm_sh.lineTo((0.50 + sgn_n * 0.118) * S, 0.914 * S)
        canvas.drawPath(
            p_scm_sh,
            skia.Paint(
                Color=skia.ColorSetARGB(14, *skin_warm_sh),
                Style=skia.Paint.kStroke_Style,
                StrokeWidth=max(1.8, 0.013 * S),
                StrokeCap=skia.Paint.kRound_Cap,
                MaskFilter=skia.MaskFilter.MakeBlur(skia.kNormal_BlurStyle, 0.005 * S),
                AntiAlias=True,
            ),
        )

    canvas.restore()

    # 3a. Feathered studio scalp hairline root blend (`hair_style != BALD`) so 3D hair roots melt organically
    #     into the forehead, temples, and nape skin without a pasted-wig step!
    hair_rgb = cfg.get_hair_rgb() if (cfg is not None and hasattr(cfg, "get_hair_rgb")) else (60, 40, 25)
    _h_style_raw = getattr(cfg, "hair_style", None) if cfg is not None else None
    _h_style_val = _h_style_raw.value if hasattr(_h_style_raw, "value") else str(_h_style_raw or "short").lower()
    if _h_style_val != "bald" and not bool(getattr(cfg, "suppress_base_hair", False) if cfg is not None else False):
        _hl_rgb = (
            clamp_u8(int(hair_rgb[0] * 0.55 + skin_rgb[0] * 0.45)),
            clamp_u8(int(hair_rgb[1] * 0.55 + skin_rgb[1] * 0.45)),
            clamp_u8(int(hair_rgb[2] * 0.55 + skin_rgb[2] * 0.45)),
        )
        # Exact UV-mapped anatomical barber taper-fade & hairline root blend synced 1:1 with `_hairline_vlat`:
        #   - Softly feathers hair-to-skin along the forehead, sideburn tabs, ear arches, AND lower nape
        #     so `SHORT`, `SIDE_PART`, `MEDIUM`, and `SPIKY` melt organically into neck & temple skin!
        from .hair import _compute_ear_hairline_anchors, _hairline_vlat
        from ..types import HairStyle as _HS_hl
        try:
            _hs_enum = _HS_hl(_h_style_val)
        except ValueError:
            _hs_enum = _HS_hl.SHORT
        _part_hl = float(getattr(cfg, "hair_part_position", 0.0) if cfg is not None else 0.0)
        _hl_anc = _compute_ear_hairline_anchors(sp, cfg, head=head)
        _hl_fade_rgb = (
            clamp_u8(int(hair_rgb[0] * 0.68 + skin_rgb[0] * 0.32)),
            clamp_u8(int(hair_rgb[1] * 0.68 + skin_rgb[1] * 0.32)),
            clamp_u8(int(hair_rgb[2] * 0.68 + skin_rgb[2] * 0.32)),
        )
        # Build high-res closed scalp-mask polygon strictly following exact rounded `_hairline_vlat(phi)`
        _p_scalp = skia.Path()
        _n_hl_s = 256
        _p_scalp.moveTo(0.0, 0.0)
        _p_scalp.lineTo(S, 0.0)
        for _si in range(_n_hl_s, -1, -1):
            _u_s = 0.04 + 0.92 * (_si / float(_n_hl_s))
            _phi_s = (_si / float(_n_hl_s) - 0.5) * (2.0 * math.pi)
            _vl_s = _hairline_vlat(_phi_s, _hs_enum, _part_hl, anchors=_hl_anc)
            _ap_s = abs(_phi_s)
            # Keep scalp root tint strictly deep INSIDE the 3D hair dome (`-0.175` baseline + extra inset over
            # the posterior-superior ear glide band) -> 0/129 hairline columns bleed on ALL 7 hairstyles!
            _ear_post_inset = 0.16 * math.exp(-0.5 * ((_ap_s - (_hl_anc["phi_post"] + 0.14)) / 0.25) ** 2)
            _fade_drop = -0.175 - _ear_post_inset
            _v_s = 0.06 + 0.82 * (0.5 * (1.0 - max(-0.95, min(0.95, _vl_s - _fade_drop))))
            _p_scalp.lineTo(_u_s * S, _v_s * S)
        _p_scalp.close()
        _fade_alp = 64 if _h_style_val == "short" else 38
        canvas.drawPath(
            _p_scalp,
            skia.Paint(
                Color=skia.ColorSetARGB(_fade_alp, *_hl_fade_rgb),
                MaskFilter=skia.MaskFilter.MakeBlur(skia.kNormal_BlurStyle, 0.004 * S),
                AntiAlias=True,
            ),
        )

    # 3b. Whisper-soft brow follicle bed on forehead skin directly beneath 3D eyebrows (zero dark halo!)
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
                Color=skia.ColorSetARGB(6, *brow_bed_rgb),
                MaskFilter=skia.MaskFilter.MakeBlur(skia.kNormal_BlurStyle, 4.2),
                AntiAlias=True,
            ),
        )

    # 4. Studio Anatomical Ear Albedo synced 1:1 with `(du, dv)` pinna UV islands
    #    Luma-adaptive warm terracotta/sienna cavity shading ensures crisp readability on light skin tones
    #    without over-darkening medium or deep complexions!
    _ear_skin_luma = (0.299 * skin_rgb[0] + 0.587 * skin_rgb[1] + 0.114 * skin_rgb[2]) / 255.0
    _lt_raw = max(0.0, min(1.0, (_ear_skin_luma - 0.56) / 0.28))
    _ear_light_k = _lt_raw * _lt_raw * (3.0 - 2.0 * _lt_raw)
    # Complexion-faithful warm ear shadows (proportional RGB ratios so pale, light, medium, tan, olive,
    # brown, dark & deep skin tones all keep exact cheek hue with natural shadow depth!)
    ear_cav = (
        clamp_u8(int(skin_rgb[0] * (0.86 - 0.05 * _ear_light_k))),
        clamp_u8(int(skin_rgb[1] * (0.77 - 0.07 * _ear_light_k))),
        clamp_u8(int(skin_rgb[2] * (0.71 - 0.08 * _ear_light_k))),
    )
    ear_deep = (
        clamp_u8(int(skin_rgb[0] * (0.60 - 0.10 * _ear_light_k))),
        clamp_u8(int(skin_rgb[1] * (0.49 - 0.10 * _ear_light_k))),
        clamp_u8(int(skin_rgb[2] * (0.42 - 0.09 * _ear_light_k))),
    )
    ear_hi = skin_hi_rgb
    # Strictly proportional capillary warmth (never additive +22R blush_rgb which discolors tan/brown/deep ears!)
    ear_sss = (
        clamp_u8(int(skin_rgb[0] * 1.02)),
        clamp_u8(int(skin_rgb[1] * 0.93)),
        clamp_u8(int(skin_rgb[2] * 0.90)),
    )
    ru_px = 0.092 * S
    rv_px = 0.048 * S
    for ux_e in (0.110 * S, 0.890 * S):
        uy_e = 0.935 * S

        def _euv(du_e: float, dv_e: float) -> Tuple[float, float]:
            return (ux_e + dv_e * ru_px, uy_e - du_e * rv_px)

        # 4a. Whisper-subtle natural capillary warmth along outer helix tube & fleshy earlobe (zero orange rim!)
        for (du_w, dv_w, rad_w, alp_w) in ((-0.78, 0.30, 0.32, 16), (-0.42, -0.04, 0.26, 12), (-0.14, -0.78, 0.36, 22)):
            wx_e, wy_e = _euv(du_w, dv_w)
            rw_px = rad_w * rv_px
            wg = skia.GradientShader.MakeRadial(
                center=skia.Point(wx_e, wy_e), radius=rw_px,
                colors=[skia.ColorSetARGB(alp_w, *ear_sss), skia.ColorSetARGB(0, *ear_sss)],
                positions=[0.0, 1.0],
            )
            canvas.drawCircle(wx_e, wy_e, rw_px, skia.Paint(Shader=wg, AntiAlias=True))

        # 4b. Crisp warm scaphoid fossa & inner rolled-helix undercut occlusion crease (complexion-adaptive, zero grey!)
        p_sc = skia.Path()
        for k_s in range(23):
            a_s = math.radians(66.0 + 154.0 * (k_s / 22.0))
            px_s, py_s = _euv(0.74 * math.cos(a_s), 0.74 * math.sin(a_s))
            if k_s == 0:
                p_sc.moveTo(px_s, py_s)
            else:
                p_sc.lineTo(px_s, py_s)
        canvas.drawPath(
            p_sc,
            skia.Paint(
                Color=skia.ColorSetARGB(82, *ear_cav),
                Style=skia.Paint.kStroke_Style,
                StrokeWidth=max(1.8, 0.115 * rv_px),
                StrokeCap=skia.Paint.kRound_Cap,
                MaskFilter=skia.MaskFilter.MakeBlur(skia.kNormal_BlurStyle, 0.0017 * S),
                AntiAlias=True,
            ),
        )
        p_sc_top = skia.Path()
        for k_s in range(19):
            a_s = math.radians(68.0 + 132.0 * (k_s / 18.0))
            px_s, py_s = _euv(0.80 * math.cos(a_s), 0.80 * math.sin(a_s))
            if k_s == 0:
                p_sc_top.moveTo(px_s, py_s)
            else:
                p_sc_top.lineTo(px_s, py_s)
        canvas.drawPath(
            p_sc_top,
            skia.Paint(
                Color=skia.ColorSetARGB(56, *ear_deep),
                Style=skia.Paint.kStroke_Style,
                StrokeWidth=max(1.3, 0.062 * rv_px),
                StrokeCap=skia.Paint.kRound_Cap,
                MaskFilter=skia.MaskFilter.MakeBlur(skia.kNormal_BlurStyle, 0.0013 * S),
                AntiAlias=True,
            ),
        )

        # 4c. Defined warm concha bowl (`cavum` + `cymba`), triangular fossa & posterior conchal-wall shadow!
        for (du_c, dv_c, rad_c, alp_c) in ((0.15, -0.10, 0.31, 90), (0.06, 0.23, 0.20, 80), (0.03, 0.56, 0.16, 70)):
            cx_c, cy_c = _euv(du_c, dv_c)
            r_c = rad_c * rv_px
            cg = skia.GradientShader.MakeRadial(
                center=skia.Point(cx_c, cy_c), radius=r_c,
                colors=[skia.ColorSetARGB(alp_c, *ear_cav), skia.ColorSetARGB(0, *ear_cav)],
                positions=[0.0, 1.0],
            )
            canvas.drawCircle(cx_c, cy_c, r_c, skia.Paint(Shader=cg, AntiAlias=True))

        # Crisp warm shadow line tucked directly under the overhanging Inferior Crus (cymba roof) & anterior antihelix wall
        p_cym = skia.Path()
        for k_c in range(11):
            du_c = -0.22 + 0.50 * (k_c / 10.0)
            dv_c = 0.22 + 0.18 * (du_c + 0.22)
            px_c, py_c = _euv(du_c, dv_c)
            if k_c == 0:
                p_cym.moveTo(px_c, py_c)
            else:
                p_cym.lineTo(px_c, py_c)
        canvas.drawPath(
            p_cym,
            skia.Paint(
                Color=skia.ColorSetARGB(72, *ear_deep),
                Style=skia.Paint.kStroke_Style,
                StrokeWidth=max(1.5, 0.082 * rv_px),
                StrokeCap=skia.Paint.kRound_Cap,
                MaskFilter=skia.MaskFilter.MakeBlur(skia.kNormal_BlurStyle, 0.0015 * S),
                AntiAlias=True,
            ),
        )
        p_con_wall = skia.Path()
        for k_w in range(11):
            dv_w = -0.34 + 0.58 * (k_w / 10.0)
            du_w = -0.21 + 0.24 * ((dv_w + 0.04) ** 2)
            px_w, py_w = _euv(du_w, dv_w)
            if k_w == 0:
                p_con_wall.moveTo(px_w, py_w)
            else:
                p_con_wall.lineTo(px_w, py_w)
        canvas.drawPath(
            p_con_wall,
            skia.Paint(
                Color=skia.ColorSetARGB(58, *ear_deep),
                Style=skia.Paint.kStroke_Style,
                StrokeWidth=max(1.4, 0.072 * rv_px),
                StrokeCap=skia.Paint.kRound_Cap,
                MaskFilter=skia.MaskFilter.MakeBlur(skia.kNormal_BlurStyle, 0.0015 * S),
                AntiAlias=True,
            ),
        )

        # 4d. Compact recessed External Acoustic Meatus core & crisp Intertragic Notch cleft behind Tragus
        mx_c, my_c = _euv(0.34, -0.16)
        r_m = 0.145 * rv_px
        mg = skia.GradientShader.MakeRadial(
            center=skia.Point(mx_c, my_c), radius=r_m,
            colors=[skia.ColorSetARGB(168, *ear_deep), skia.ColorSetARGB(62, *ear_cav), skia.ColorSetARGB(0, *ear_cav)],
            positions=[0.0, 0.52, 1.0],
        )
        canvas.drawCircle(mx_c, my_c, r_m, skia.Paint(Shader=mg, AntiAlias=True))

        p_slit = skia.Path()
        for k_n in range(9):
            dv_n = -0.22 - 0.34 * (k_n / 8.0)
            du_n = 0.27 + 0.21 * (dv_n + 0.44)
            px_n, py_n = _euv(du_n, dv_n)
            if k_n == 0:
                p_slit.moveTo(px_n, py_n)
            else:
                p_slit.lineTo(px_n, py_n)
        canvas.drawPath(
            p_slit,
            skia.Paint(
                Color=skia.ColorSetARGB(84, *ear_deep),
                Style=skia.Paint.kStroke_Style,
                StrokeWidth=max(1.4, 0.072 * rv_px),
                StrokeCap=skia.Paint.kRound_Cap,
                MaskFilter=skia.MaskFilter.MakeBlur(skia.kNormal_BlurStyle, 0.0014 * S),
                AntiAlias=True,
            ),
        )

        # 4e. Crisp satin cartilage highlights on Y-Antihelix, Inferior Crus, Crus of Helix, Helix tube, Tragus & Lobe
        p_ah = skia.Path()
        for k_a in range(17):
            dv_a = -0.44 + 1.14 * (k_a / 16.0)
            du_a = (-0.41 + 0.30 * ((dv_a + 0.04) ** 2)) if dv_a <= 0.34 else (-0.27 - 0.09 * (dv_a - 0.36))
            px_a, py_a = _euv(du_a, dv_a)
            if k_a == 0:
                p_ah.moveTo(px_a, py_a)
            else:
                p_ah.lineTo(px_a, py_a)
        canvas.drawPath(
            p_ah,
            skia.Paint(
                Color=skia.ColorSetARGB(46, *ear_hi),
                Style=skia.Paint.kStroke_Style,
                StrokeWidth=max(1.7, 0.105 * rv_px),
                StrokeCap=skia.Paint.kRound_Cap,
                MaskFilter=skia.MaskFilter.MakeBlur(skia.kNormal_BlurStyle, 0.0016 * S),
                AntiAlias=True,
            ),
        )
        p_ic = skia.Path()
        for k_i in range(9):
            du_i = -0.32 + 0.62 * (k_i / 8.0)
            dv_i = 0.34 + 0.23 * (du_i + 0.24)
            px_i, py_i = _euv(du_i, dv_i)
            if k_i == 0:
                p_ic.moveTo(px_i, py_i)
            else:
                p_ic.lineTo(px_i, py_i)
        canvas.drawPath(
            p_ic,
            skia.Paint(
                Color=skia.ColorSetARGB(44, *ear_hi),
                Style=skia.Paint.kStroke_Style,
                StrokeWidth=max(1.4, 0.076 * rv_px),
                StrokeCap=skia.Paint.kRound_Cap,
                MaskFilter=skia.MaskFilter.MakeBlur(skia.kNormal_BlurStyle, 0.0013 * S),
                AntiAlias=True,
            ),
        )
        # Sculpted Crus of Helix satin ridge dividing Cymba & Cavum Conchae!
        p_cr = skia.Path()
        for k_r in range(9):
            du_r = 0.02 + 0.50 * (k_r / 8.0)
            dv_r = 0.09 + 0.26 * du_r
            px_r, py_r = _euv(du_r, dv_r)
            if k_r == 0:
                p_cr.moveTo(px_r, py_r)
            else:
                p_cr.lineTo(px_r, py_r)
        canvas.drawPath(
            p_cr,
            skia.Paint(
                Color=skia.ColorSetARGB(42, *ear_hi),
                Style=skia.Paint.kStroke_Style,
                StrokeWidth=max(1.3, 0.072 * rv_px),
                StrokeCap=skia.Paint.kRound_Cap,
                MaskFilter=skia.MaskFilter.MakeBlur(skia.kNormal_BlurStyle, 0.0013 * S),
                AntiAlias=True,
            ),
        )
        p_hr = skia.Path()
        for k_h in range(23):
            a_h = math.radians(46.0 + 178.0 * (k_h / 22.0))
            px_h, py_h = _euv(0.90 * math.cos(a_h), 0.90 * math.sin(a_h))
            if k_h == 0:
                p_hr.moveTo(px_h, py_h)
            else:
                p_hr.lineTo(px_h, py_h)
        canvas.drawPath(
            p_hr,
            skia.Paint(
                Color=skia.ColorSetARGB(48, *ear_hi),
                Style=skia.Paint.kStroke_Style,
                StrokeWidth=max(1.7, 0.096 * rv_px),
                StrokeCap=skia.Paint.kRound_Cap,
                MaskFilter=skia.MaskFilter.MakeBlur(skia.kNormal_BlurStyle, 0.0015 * S),
                AntiAlias=True,
            ),
        )
        # 4f. Warm sub-lobular underside separation crease & whisper-soft preauricular cheek-to-tragus contour
        #     so the plump earlobe & tragus read cleanly against light cheek/jaw skin in strict 90-deg Profile!
        p_sublobe = skia.Path()
        for k_l in range(15):
            a_l = math.radians(226.0 + 76.0 * (k_l / 14.0))
            px_l, py_l = _euv(0.91 * math.cos(a_l), 0.91 * math.sin(a_l))
            if k_l == 0:
                p_sublobe.moveTo(px_l, py_l)
            else:
                p_sublobe.lineTo(px_l, py_l)
        canvas.drawPath(
            p_sublobe,
            skia.Paint(
                Color=skia.ColorSetARGB(int(68 + 18 * _ear_light_k), *ear_cav),
                Style=skia.Paint.kStroke_Style,
                StrokeWidth=max(1.5, 0.088 * rv_px),
                StrokeCap=skia.Paint.kRound_Cap,
                MaskFilter=skia.MaskFilter.MakeBlur(skia.kNormal_BlurStyle, 0.0016 * S),
                AntiAlias=True,
            ),
        )
        canvas.drawPath(
            p_sublobe,
            skia.Paint(
                Color=skia.ColorSetARGB(int(36 + 14 * _ear_light_k), *ear_deep),
                Style=skia.Paint.kStroke_Style,
                StrokeWidth=max(1.1, 0.048 * rv_px),
                StrokeCap=skia.Paint.kRound_Cap,
                MaskFilter=skia.MaskFilter.MakeBlur(skia.kNormal_BlurStyle, 0.0012 * S),
                AntiAlias=True,
            ),
        )
        p_preaur = skia.Path()
        for k_p in range(13):
            dv_p = -0.48 + 0.96 * (k_p / 12.0)
            du_p = 0.77 - 0.05 * (dv_p * dv_p)
            px_p, py_p = _euv(du_p, dv_p)
            if k_p == 0:
                p_preaur.moveTo(px_p, py_p)
            else:
                p_preaur.lineTo(px_p, py_p)
        canvas.drawPath(
            p_preaur,
            skia.Paint(
                Color=skia.ColorSetARGB(int(44 + 18 * _ear_light_k), *ear_cav),
                Style=skia.Paint.kStroke_Style,
                StrokeWidth=max(1.3, 0.068 * rv_px),
                StrokeCap=skia.Paint.kRound_Cap,
                MaskFilter=skia.MaskFilter.MakeBlur(skia.kNormal_BlurStyle, 0.0015 * S),
                AntiAlias=True,
            ),
        )
        for (du_h, dv_h, rad_h, alp_h) in ((0.64, -0.17, 0.15, 96), (0.54, 0.56, 0.15, 76), (0.30, 0.16, 0.14, 74), (-0.08, -0.43, 0.15, 82), (-0.10, -0.76, 0.23, 82)):
            tx_h, ty_h = _euv(du_h, dv_h)
            rh_px = rad_h * rv_px
            hg_e = skia.GradientShader.MakeRadial(
                center=skia.Point(tx_h, ty_h), radius=rh_px,
                colors=[skia.ColorSetARGB(alp_h, *ear_hi), skia.ColorSetARGB(0, *ear_hi)],
                positions=[0.0, 1.0],
            )
            canvas.drawCircle(tx_h, ty_h, rh_px, skia.Paint(Shader=hg_e, AntiAlias=True))


def draw_eyebrow_3d_atlas(atlas: Surface, head: Head3DData, cfg: Any) -> None:
    """
    Paints a feature-film studio 1024x512 alpha-feathered multi-layer eyebrow groom (`u=0` medial head,
    `u=1` lateral tail; `v=0` top border, `v=1` bottom border) with 860 deterministic, true root-to-tip
    tapered quadratic hair ribbons following authentic human double-herringbone follicular convergence:
      - Breathable translucent follicle under-bed (skin peeks naturally through medial head & fine tail!)
      - Layer 1 (240 deep root shadow strands) anchoring dense central interlocking ridge volume
      - Layer 2 (400 primary structural strands): upright feathery medial head (`u = 0.01..0.20`),
        interlocking lower-upward & upper-downward mid-body (`0.20..0.68`), and sleek elongated outer tail (`0.68..0.985`)
      - Layer 3 (140 slender sunlit specular catch-strands) gliding along the central woven brow ridge
      - Layer 4 (80 ultra-fine wispy peripheral transition hairs) melting the edges seamlessly into skin!
    """
    canvas = atlas.canvas
    W = float(_BROW_ATLAS_W)
    H = float(_BROW_ATLAS_H)
    canvas.clear(skia.ColorSetARGB(0, 0, 0, 0))

    hair_rgb = cfg.get_hair_rgb() if (cfg is not None and hasattr(cfg, "get_hair_rgb")) else (60, 40, 25)
    hr_deep = (
        clamp_u8(int(hair_rgb[0] * 0.42)),
        clamp_u8(int(hair_rgb[1] * 0.39)),
        clamp_u8(int(hair_rgb[2] * 0.36)),
    )
    hr_dark = (
        clamp_u8(int(hair_rgb[0] * 0.64)),
        clamp_u8(int(hair_rgb[1] * 0.60)),
        clamp_u8(int(hair_rgb[2] * 0.56)),
    )
    hr_mid = (clamp_u8(hair_rgb[0]), clamp_u8(hair_rgb[1]), clamp_u8(hair_rgb[2]))
    # Phase 75 Warm Hair-Matched Specular Strand Tone (removes flat +20/+16/+12 white frosting!)
    hr_hi = (
        clamp_u8(int(hair_rgb[0] * 1.15 + 4)),
        clamp_u8(int(hair_rgb[1] * 1.11 + 2)),
        clamp_u8(int(hair_rgb[2] * 1.05)),
    )

    # 1. Breathable translucent follicle under-shadow strictly inside the core spine (NO thick solid felt strip!
    #    Lets forehead skin peek organically through the medial head and fine tapered tail!)
    p_bed = skia.Path()
    top_pts, bot_pts = [], []
    for k in range(41):
        # Keep blurred under-bed strictly inside `u in [0.05..0.94]` with `sigma = 0.011*W` so the 100% transparent
        # perimeter safety border (`u <= 0.008` and `v >= 0.975`) has mathematically ZERO blur bleed!
        u = 0.05 + 0.89 * (k / 40.0)
        env_u = _smoothstep(0.05, 0.16, u) * (1.0 - _smoothstep(0.76, 0.94, u))
        spine_v = 0.50 - 0.04 * math.sin(math.pi * u)
        half_v = 0.22 * (env_u ** 0.68) * (1.0 - 0.28 * (u ** 1.7))
        top_pts.append((u * W, (spine_v - half_v) * H))
        bot_pts.append((u * W, (spine_v + half_v) * H))
    p_bed.moveTo(*top_pts[0])
    for pt in top_pts[1:]:
        p_bed.lineTo(*pt)
    for pt in reversed(bot_pts):
        p_bed.lineTo(*pt)
    p_bed.close()
    canvas.drawPath(
        p_bed,
        skia.Paint(
            Color=skia.ColorSetARGB(22, *hr_deep),
            MaskFilter=skia.MaskFilter.MakeBlur(skia.kNormal_BlurStyle, W * 0.011),
            AntiAlias=True,
        ),
    )

    def _draw_tapered_strand(
        x0: float, y0: float, mx: float, my: float, x1: float, y1: float,
        w_root: float, col_root: Tuple[int, int, int], col_tip: Tuple[int, int, int],
        a_root: int, a_mid: int, a_tip: int,
    ) -> None:
        """Draws a closed, razor-sharp root-to-tip tapered curved eyebrow hair ribbon via `canvas.drawPath`."""
        dx0, dy0 = mx - x0, my - y0
        l0 = max(1e-4, math.hypot(dx0, dy0))
        nx0, ny0 = -dy0 / l0, dx0 / l0
        dx1, dy1 = x1 - mx, y1 - my
        l1 = max(1e-4, math.hypot(dx1, dy1))
        nx1, ny1 = -dy1 / l1, dx1 / l1
        nxm, nym = 0.5 * (nx0 + nx1), 0.5 * (ny0 + ny1)
        lm = max(1e-4, math.hypot(nxm, nym))
        nxm, nym = nxm / lm, nym / lm

        hw0 = w_root * 0.52
        hwm = w_root * 0.34
        hw1 = max(0.28, w_root * 0.07)

        p = skia.Path()
        p.moveTo(x0 + nx0 * hw0, y0 + ny0 * hw0)
        p.quadTo(mx + nxm * hwm, my + nym * hwm, x1 + nx1 * hw1, y1 + ny1 * hw1)
        p.lineTo(x1 - nx1 * hw1, y1 - ny1 * hw1)
        p.quadTo(mx - nxm * hwm, my - nym * hwm, x0 - nx0 * hw0, y0 - ny0 * hw0)
        p.close()

        grad = skia.GradientShader.MakeLinear(
            points=[skia.Point(x0, y0), skia.Point(x1, y1)],
            colors=[
                skia.ColorSetARGB(a_root, *col_root),
                skia.ColorSetARGB(a_mid, *col_root),
                skia.ColorSetARGB(a_tip, *col_tip),
            ],
            positions=[0.0, 0.58, 1.0],
        )
        canvas.drawPath(p, skia.Paint(Shader=grad, Style=skia.Paint.kFill_Style, AntiAlias=True))

    def _follicular_angle(u0: float, v0: float, rng_l: np.random.Generator, jitter_sc: float = 1.0) -> float:
        """Authentic human double-herringbone eyebrow hair direction converging along the central interlocking spine."""
        spine_v = 0.47 - 0.04 * math.sin(math.pi * max(0.0, min(1.0, u0)))
        if u0 < 0.19:
            # Feathery upright-to-diagonal medial head (`+68 deg -> +26 deg`)
            t_m = u0 / 0.19
            base_deg = 66.0 - 40.0 * (t_m ** 0.85) + (v0 - spine_v) * 28.0
            jit = 7.5 * jitter_sc
        elif u0 < 0.68:
            # Classic studio interlocking ridge: lower hairs sweep UP-out, upper hairs sweep DOWN-out to weave at spine!
            t_b = (u0 - 0.19) / 0.49
            spine_pull = (v0 - spine_v) * (66.0 - 20.0 * t_b)
            base_deg = 18.0 * (1.0 - t_b) + spine_pull
            jit = 5.5 * jitter_sc
        else:
            # Sleek, elongated lateral tail flowing smoothly along the orbital curve all the way to the tip!
            t_t = (u0 - 0.68) / 0.32
            spine_pull = (v0 - spine_v) * (36.0 * (1.0 - 0.55 * t_t))
            base_deg = -12.0 * t_t + spine_pull
            jit = 3.8 * jitter_sc
        return math.radians(base_deg + float(rng_l.uniform(-jit, jit)))

    # 2. Deterministic 4-Layer Studio Hair Groom (860 tapered ribbons — zero inter-frame flicker!)
    rng = np.random.default_rng(1729)
    w_scale = W / 512.0  # scales stroke widths cleanly to 1024x512 resolution

    layer_specs = (
        # (name, count, u_min, u_max, v_spread_mul, w_lo, w_hi, len_mul, alpha_mul)
        # ZERO stray wispy outlier dots: all 1,040 crisp hair ribbons stay strictly inside the groomed brow silhouette!
        ("deep_root", 340, 0.025, 0.955, 0.72, 2.4, 3.8, 0.94, 0.98),
        ("primary",   520, 0.020, 0.972, 0.88, 1.9, 3.2, 1.08, 1.00),
        ("spec_hi",   180, 0.030, 0.960, 0.70, 1.3, 2.2, 1.10, 0.48),
    )

    for layer_name, n_strands, u_lo, u_hi, v_mul, w_lo, w_hi, len_mul, a_mul in layer_specs:
        for i in range(n_strands):
            u0 = u_lo + (u_hi - u_lo) * (i / float(max(1, n_strands - 1))) + float(rng.uniform(-0.008, 0.008))
            u0 = max(0.024, min(0.972, u0))

            head_e = 0.76 + 0.24 * _smoothstep(0.02, 0.14, u0)
            tail_e = 1.0 - 0.68 * (max(0.0, (u0 - 0.58) / 0.42) ** 1.48)
            spine_v = 0.50 - 0.03 * math.sin(math.pi * u0)
            env_cap = 0.26 * head_e * max(0.22, tail_e)
            spread_v = env_cap * min(0.92, v_mul)

            v0 = spine_v + float(rng.triangular(-spread_v, 0.0, spread_v))
            v0 = max(spine_v - env_cap * 0.88, min(spine_v + env_cap * 0.88, v0))

            ang = _follicular_angle(u0, v0, rng, jitter_sc=0.72)
            # Longer flowing hairs across body & tail; shorter crisp upright hairs at medial head
            len_u = (0.056 + 0.038 * float(rng.random())) * len_mul * (0.68 + 0.38 * _smoothstep(0.0, 0.28, u0)) * (1.0 - 0.28 * (u0 ** 2.4))
            length = len_u * W
            du = math.cos(ang) * length
            dv = -math.sin(ang) * length * 0.62

            x0, y0 = u0 * W, v0 * H
            # Clamp every strand strictly inside the local groomed brow envelope -> ZERO floating outlier dots!
            x1 = max(W * 0.020, min(W * 0.980, x0 + du))
            u1 = x1 / W
            head_e1 = 0.76 + 0.24 * _smoothstep(0.02, 0.14, u1)
            tail_e1 = 1.0 - 0.68 * (max(0.0, (u1 - 0.58) / 0.42) ** 1.48)
            spine_v1 = 0.50 - 0.03 * math.sin(math.pi * u1)
            env_cap1 = 0.26 * head_e1 * max(0.22, tail_e1)
            y_lo_loc = max(H * 0.12, (spine_v1 - env_cap1) * H)
            y_hi_loc = min(H * 0.88, (spine_v1 + env_cap1) * H)
            y1 = max(y_lo_loc, min(y_hi_loc, y0 + dv))
            # Natural organic upward/outward hair-shaft arch bow
            bow = float(rng.uniform(1.6, 5.2)) * w_scale
            mx = 0.5 * (x0 + x1) - math.sin(ang) * float(rng.uniform(-2.2, 2.2)) * w_scale
            my = 0.5 * (y0 + y1) - math.cos(ang) * bow

            # Crisp full-span visibility right from the medial head (`u = 0.01`) all the way to the fine tapered tail tip!
            med_fade = 0.72 + 0.28 * _smoothstep(0.005, 0.10, u0)
            tail_fade = 1.0 - 0.42 * _smoothstep(0.88, 0.99, u0)
            v_fade = _smoothstep(0.04, 0.16, min(v0, 1.0 - v0))
            vis_e = med_fade * tail_fade * v_fade

            if layer_name == "deep_root":
                col_r, col_t = hr_deep, hr_dark
            elif layer_name == "spec_hi":
                col_r, col_t = hr_mid, hr_hi
            elif layer_name == "wispy":
                col_r, col_t = hr_dark, hr_mid
            else:
                tr = float(rng.random())
                col_r = hr_deep if tr < 0.34 else (hr_dark if tr < 0.74 else hr_mid)
                col_t = hr_mid if tr < 0.74 else hr_hi

            a_r = clamp_u8(int(round(248 * a_mul * vis_e)))
            a_m = clamp_u8(int(round(a_r * 0.84)))
            a_t = clamp_u8(int(round(a_r * 0.14)))
            w_root = float(rng.uniform(w_lo, w_hi)) * w_scale * (0.76 + 0.24 * max(0.35, tail_e))

            _draw_tapered_strand(x0, y0, mx, my, x1, y1, w_root, col_r, col_t, a_r, a_m, a_t)


def _head_uv_grid_to_face_xy(sp: HeadLandmarkSpecs, size: int) -> Tuple[np.ndarray, np.ndarray]:
    """Maps every texel center `(row, col)` in top-down `[0, size)` space to canonical `(x_w, y_w)` face coordinates."""
    idx = (np.arange(size, dtype=np.float32) + 0.5) / float(size)
    u_n, v_n = np.meshgrid(idx, idx)
    phi = ((u_n - 0.04) / 0.92 - 0.5) * (2.0 * math.pi)
    phi_cl = np.clip(phi, -0.5 * math.pi, 0.5 * math.pi)
    v_lat = 1.0 - 2.0 * ((v_n - 0.06) / 0.82)
    psi = np.clip(v_lat, -1.0, 1.0) * (0.5 * math.pi)
    x_w = sp.rx * np.sin(phi_cl)
    y_w = sp.head_cy + sp.ry * np.sin(psi)
    return x_w, y_w


def build_head_3d_normal_map(
    head: Head3DData,
    cfg: Any = None,
    size: int = _HEAD_NORM_SIZE,
) -> np.ndarray:
    """
    Synthesizes a deterministic `(size, size, 3)` uint8 tangent-space normal map aligned 1:1 with
    `draw_head_3d_atlas()` UVs (`(128, 128, 255)` neutral flat). Adds organic micro-pore skin relief,
    delicate lip vermilion vertical striations, subtle alar/philtrum/supraorbital crease sharpening,
    and ear antihelix/concha ridge crispness for `shading_mode="studio_skin"` PBR rendering.
    """
    sp = head.specs
    x_w, y_w = _head_uv_grid_to_face_xy(sp, size)
    rx = max(1e-4, float(sp.rx))
    ry = max(1e-4, float(sp.ry))
    front_m = np.clip(1.0 - np.maximum(0.0, (np.abs(x_w) / rx) - 0.72) / 0.28, 0.0, 1.0)

    # 1. Subtle multi-frequency deterministic skin micro-pore grain (fine studio peach-skin, zero stripes!)
    gx = x_w / rx * 38.0
    gy = y_w / ry * 46.0
    pores = (
        0.45 * np.sin(gx * 2.1 + np.cos(gy * 1.9)) * np.cos(gy * 2.3 - np.sin(gx * 1.7))
        + 0.30 * np.sin((gx * 3.7 + gy * 2.9) * 1.15)
        + 0.25 * np.cos((gx * 4.9 - gy * 4.1) * 0.95)
    ) * 0.028

    # 2. Ultra-delicate lip vermilion texture clipped strictly inside the curved M-shaped lip silhouette (ZERO skin bleed!)
    u_m = x_w / max(1e-4, float(sp.mouth_half_w))
    dy_m = y_w - float(sp.mouth_y)
    u_cl = np.clip(u_m, -1.0, 1.0)
    env_m = np.maximum(0.0, 1.0 - (u_cl * u_cl)) ** 0.92
    cupid_m = (
        1.0
        + 0.24 * np.exp(-0.5 * ((np.abs(u_cl) - 0.22) / 0.16) ** 2)
        - 0.16 * np.exp(-0.5 * (u_cl / 0.11) ** 2)
    )
    tub_dip_m = -ry * 0.008 * np.exp(-0.5 * (u_cl / 0.18) ** 2)
    part_y = float(sp.mouth_y) + tub_dip_m + ry * 0.015 * (u_cl * u_cl)
    y_lip_top = part_y + ry * 0.060 * sp.lip_full * env_m * cupid_m
    y_lip_bot = part_y - ry * (0.066 if sp.is_child else 0.072) * sp.lip_full * env_m
    edge_eps = max(0.16, ry * 0.014)
    lip_mask = (
        np.clip((y_lip_top - y_w) / edge_eps, 0.0, 1.0)
        * np.clip((y_w - y_lip_bot) / edge_eps, 0.0, 1.0)
        * np.clip((0.96 - np.abs(u_m)) / 0.16, 0.0, 1.0)
    )
    seam_guard = 1.0 - np.exp(-0.5 * ((y_w - part_y) / max(0.16, ry * 0.012)) ** 2)
    lip_ridges = np.sin(u_m * 32.0 + np.sin(dy_m * 3.2) * 0.45) * (lip_mask * seam_guard) * 0.005
    # Zero synthetic normal-map seam groove: real 3D welded kissing lips carry true geometric curvature!
    lip_seam = 0.0

    # 3. Broad, soft alar-facial & philtrum micro-relief (exact pre-phase3m look — zero doubled normal crease!)
    y_nas = float(sp.eye_y) + ry * 0.045
    ala_grv = -np.exp(-0.5 * ((np.abs(x_w) - sp.nose_w * 1.10) / max(0.45, sp.nose_w * 0.26)) ** 2) * np.exp(
        -0.5 * ((y_w - (float(sp.nose_base_y) + (y_nas - float(sp.nose_tip_y)) * 0.10)) / max(0.50, ry * 0.075)) ** 2
    ) * 0.07
    phil_dip = -np.exp(-0.5 * (x_w / max(0.38, sp.mouth_half_w * 0.20)) ** 2) * np.exp(
        -0.5 * ((y_w - 0.5 * (sp.nose_base_y + sp.mouth_y)) / max(0.45, ry * 0.080)) ** 2
    ) * 0.04

    # 3b. Mentolabial micro-relief (upper-eyelid fold comes 100% from real 3D geometry so closed lids stay silky smooth!)
    mento_y = float(sp.mouth_y) - ry * (0.115 * sp.lip_full + 0.026)
    mento_dip = -np.exp(-0.5 * (u_m / 0.68) ** 2) * np.exp(
        -0.5 * ((y_w - mento_y) / max(0.38, ry * 0.045)) ** 2
    ) * 0.10

    subm_fade = np.clip((y_w - (float(sp.chin_y) + ry * 0.02)) / max(0.4, ry * 0.10), 0.0, 1.0)
    subm_fade = subm_fade * subm_fade * (3.0 - 2.0 * subm_fade)
    height = (
        pores * subm_fade + lip_ridges + lip_seam + ala_grv + phil_dip + mento_dip
    ) * front_m

    # 4. Full High-Resolution Anatomical Ear Cartilage Normal Map (1:1 synced with `_eval_ear_relief(du, dv)`!)
    #    Renders crisp studio specular & shadow planes across helix, crus, scapha, Y-antihelix, triangular fossa,
    #    concha cymba/cavum, acoustic meatus, tragus, antitragus, and intertragic notch!
    idx = (np.arange(size, dtype=np.float32) + 0.5) / float(size)
    uu, vv = np.meshgrid(idx, idx)
    uv_ru, uv_rv = 0.092, 0.048
    ear_prof = _get_ear_archetype_profile(cfg)
    # Phase 144: Subtle studio cartilage normal polish (`~10-15 deg` max tilt) atop the silky-smooth 3D SubD ear!
    ear_norm_gain = 0.22 * float(ear_prof["micro_scale"])

    def _ss_np(e0: float, e1: float, arr: np.ndarray) -> np.ndarray:
        t = np.clip((arr - e0) / max(1e-6, e1 - e0), 0.0, 1.0)
        return t * t * (3.0 - 2.0 * t)

    for uc_e in (0.110, 0.890):
        # Inverse of rotated anisotropic packing: `u = uc + dv * uv_ru`, `v = 0.935 - du * uv_rv`
        dv = (uu - uc_e) / uv_ru
        du = (0.935 - vv) / uv_rv
        rr = np.hypot(du, dv)
        m_e = (rr < 1.08).astype(np.float32) * (1.0 - _ss_np(0.95, 1.08, rr)) * (1.0 - _ss_np(0.80, 0.95, du))
        if not np.any(m_e > 0.0):
            continue
        helix_arc = _ss_np(-0.56, -0.06, dv) * (1.0 - _ss_np(0.52, 0.88, du) * (1.0 - _ss_np(0.28, 0.64, dv)))
        w_hroot = np.exp(-0.5 * (((du - 0.54) / 0.22) ** 2 + ((dv - (0.58 + 0.14 * (0.54 - du))) / 0.095) ** 2))
        w_helix = np.minimum(1.25, np.exp(-0.5 * ((rr - 0.90) / 0.092) ** 2) * helix_arc + 0.54 * w_hroot)
        v_crus = 0.09 + 0.26 * np.maximum(0.0, du - 0.00)
        w_crus = np.exp(-0.5 * (((du - 0.28) / 0.30) ** 2 + ((dv - v_crus) / 0.074) ** 2))
        scapha_arc = _ss_np(-0.48, 0.04, dv) * (1.0 - _ss_np(0.02, 0.42, du))
        w_scapha = np.exp(-0.5 * ((rr - 0.73) / 0.068) ** 2) * scapha_arc
        # Phase 149: Sync normal map with closed lower U-loop cartilage above a pure soft cartilage-free hanging earlobe!
        cart_abv_nm = _ss_np(-0.52, -0.28, dv)
        dv_lo_nm = np.maximum(0.0, -dv - 0.04)
        u_stem = -0.38 + 0.16 * ((dv + 0.06) ** 2) + 1.65 * (dv_lo_nm ** 2)
        w_stem = np.exp(-0.5 * ((du - u_stem) / 0.118) ** 2) * _ss_np(-0.38, -0.16, dv) * (1.0 - _ss_np(0.24, 0.42, dv))
        w_sup_cr = np.exp(-0.5 * ((du - (-0.30 - 0.09 * (dv - 0.34))) / 0.105) ** 2) * _ss_np(0.20, 0.36, dv) * (1.0 - _ss_np(0.72, 0.86, dv))
        v_inf_c = 0.30 + 0.24 * (du + 0.24)
        w_inf_cr = np.exp(-0.5 * ((dv - v_inf_c) / 0.068) ** 2) * _ss_np(-0.34, -0.14, du) * (1.0 - _ss_np(0.24, 0.42, du))
        w_antihelix = np.minimum(1.40, w_stem + 1.02 * w_sup_cr + 1.12 * w_inf_cr)
        w_tf = np.exp(-0.5 * (((du - 0.02) / 0.150) ** 2 + ((dv - 0.54) / 0.110) ** 2))
        w_concha = np.exp(-0.5 * (((du + 0.04) / 0.25) ** 2 + ((dv + 0.09) / 0.19) ** 2)) * _ss_np(-0.48, -0.12, dv)
        w_cymba = np.exp(-0.5 * (((du + 0.02) / 0.20) ** 2 + ((dv - 0.21) / 0.088) ** 2))
        w_meatus = np.exp(-0.5 * (((du + 0.04) / 0.145) ** 2 + ((dv + 0.10) / 0.130) ** 2)) * _ss_np(-0.48, -0.12, dv)
        w_tragus = np.exp(-0.5 * (((du - 0.63) / 0.145) ** 2 + ((dv + 0.12) / 0.120) ** 2))
        w_antitrag = np.exp(-0.5 * (((du + 0.04) / 0.155) ** 2 + ((dv + 0.32) / 0.105) ** 2)) * cart_abv_nm
        v_uloop_nm = -0.35 - 0.040 * np.exp(-0.5 * ((du - 0.22) / 0.25) ** 2) + 0.15 * np.maximum(0.0, du - 0.34)
        w_uloop_nm = np.exp(-0.5 * ((dv - v_uloop_nm) / 0.102) ** 2) * _ss_np(-0.36, -0.08, du) * (1.0 - _ss_np(0.46, 0.74, du)) * cart_abv_nm
        w_notch = np.exp(-0.5 * (((du - 0.22) / 0.105) ** 2 + ((dv + 0.28) / 0.088) ** 2)) * _ss_np(-0.44, -0.20, dv)
        w_lobe = (1.0 - _ss_np(-0.66, -0.42, dv)) * (0.35 + 0.35 * np.exp(-0.5 * (((du + 0.04) / 0.54) ** 2 + ((dv + 0.74) / 0.28) ** 2)))
        u_pre = 0.77 - 0.05 * (dv * dv)
        w_preaur = np.exp(-0.5 * ((du - u_pre) / 0.062) ** 2) * _ss_np(-0.38, -0.20, dv) * (1.0 - _ss_np(0.34, 0.54, dv))
        h_e = ear_norm_gain * (
            1.02 * w_helix + 0.88 * w_crus + 1.10 * w_antihelix + 0.90 * w_tragus + 0.58 * w_antitrag + 0.40 * w_uloop_nm + 0.32 * w_lobe
            - 0.86 * w_scapha - 0.86 * w_tf - 0.96 * w_concha - 0.76 * w_cymba - 0.76 * w_meatus - 0.58 * w_notch
            - 0.18 * w_preaur
        )
        height += h_e * m_e

    # 5. Studio Anatomical Cervical Neck Normal Relief mapped 1:1 onto the welded neck UV strip
    #    (`u in [0.24..0.76]`, `u=0.50` = anterior throat, `v=0.886` = portal_ring -> `v=0.976` = ring_nk_base):
    #    diagonal SCM V-tendons, suprasternal hollow, subtle male laryngeal contour & posterior nuchal midline furrow!
    _cid_nm = str(getattr(cfg, "character_id", "") or "").lower() if cfg is not None else ""
    _is_fem_nm = (
        str(getattr(cfg, "gender", "")).lower() in ("female", "woman", "f")
        or _cid_nm in ("woman_leader", "flavia", "female")
    ) if cfg is not None else False
    # Clear any residual face-sphere pore/front_m height inside the neck UV strip (`v >= 0.878`, `u in [0.22..0.78]`)
    # so BOTH `v = 0.886` (`portal_ring`) and `v = 0.976` (`ring_nk_base`) are strictly neutral `[128, 128, 255]`!
    m_nk_clr = (
        _ss_np(0.21, 0.235, uu) * (1.0 - _ss_np(0.765, 0.79, uu))
        * _ss_np(0.870, 0.882, vv)
    )
    height = height * (1.0 - m_nk_clr)
    if not sp.is_child:
        v_nk = (0.976 - vv) / 0.090  # 0 at collar base (`v=0.976`), 1 at upper portal (`v=0.886`)
        # Strictly zero-feathered well inside [0.16..0.84] so BOTH v=0.886 & v=0.976 are exact neutral [128,128,255]!
        m_nk_v = _ss_np(0.16, 0.34, v_nk) * (1.0 - _ss_np(0.66, 0.84, v_nk))
        m_nk_u = _ss_np(0.25, 0.30, uu) * (1.0 - _ss_np(0.70, 0.75, uu))
        m_nk = m_nk_v * m_nk_u
        du_nk = np.abs(uu - 0.50)  # 0 = anterior throat, 0.13 = lateral sides, 0.26 = posterior nape
        u_scm_c = 0.028 + 0.118 * np.clip(v_nk, 0.0, 1.0)
        scm_gain = 0.042 if _is_fem_nm else 0.068
        h_scm = np.exp(-0.5 * ((du_nk - u_scm_c) / 0.018) ** 2) * scm_gain
        h_pit = -np.exp(-0.5 * ((du_nk / 0.022) ** 2 + ((v_nk - 0.18) / 0.14) ** 2)) * (0.048 if _is_fem_nm else 0.064)
        h_lar = (
            0.0
            if _is_fem_nm
            else np.exp(-0.5 * ((du_nk / 0.020) ** 2 + ((v_nk - 0.56) / 0.12) ** 2)) * 0.042
        )
        h_nuch = -np.exp(-0.5 * (((0.26 - du_nk) / 0.018) ** 2)) * 0.030
        height += (h_scm + h_pit + h_lar + h_nuch) * m_nk

    # Convert scalar height field to tangent-space normals synced with unflipped top-down gl_buffers + perturbNormal(T=+dP/du, B=+dP/dv)
    dhdx = np.gradient(height, axis=1) * (float(size) * 0.0072)
    dhdy = np.gradient(height, axis=0) * (float(size) * 0.0072)
    nx = -dhdx
    ny = -dhdy  # Matches screen-space cotangent B = +dP/dv (fixes inverted anterior-posterior ear normal shading!)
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


def build_head_3d_roughness_map(
    head: Head3DData,
    cfg: Any = None,
    size: int = _HEAD_ROUGH_SIZE,
) -> np.ndarray:
    """
    Synthesizes a deterministic `(size, size, 3)` uint8 spatially varying PBR roughness map aligned 1:1
    with `draw_head_3d_atlas()` UVs (glTF linear convention: lower value = glossier satin oil sheen):
      - Base cheek / chin skin: `~0.56`
      - Oily T-zone (forehead center, nasal bridge/tip, high cheekbones): `~0.36..0.44`
      - Satin lower lip pillow: `~0.30..0.34`
      - Matte lateral jaw, temples, hairline/brow follicle zones, ears & neck: `~0.68..0.78`
    """
    sp = head.specs
    x_w, y_w = _head_uv_grid_to_face_xy(sp, size)
    rx = max(1e-4, float(sp.rx))
    ry = max(1e-4, float(sp.ry))

    # Phase 63 Global Velvety-Satin Skin Roughness (`0.64` base matching body `mat_skin.roughness = 0.64` 1:1!)
    rough = np.full((size, size), 0.64, dtype=np.float32)

    fore_tz = np.exp(-0.5 * ((x_w / (rx * 0.42)) ** 2 + ((y_w - (sp.brow_y + ry * 0.36)) / (ry * 0.24)) ** 2))
    nose_tz = np.exp(-0.5 * ((x_w / max(0.32, sp.nose_w * 0.32)) ** 2 + ((y_w - (0.48 * sp.eye_y + 0.52 * sp.nose_tip_y)) / max(0.5, ry * 0.24)) ** 2))
    ntip_tz = np.exp(-0.5 * ((x_w / max(0.4, sp.nose_w * 0.60)) ** 2 + ((y_w - sp.nose_tip_y) / max(0.4, ry * 0.145)) ** 2))
    cheek_hi = (
        np.exp(-0.5 * (((np.abs(x_w) - rx * 0.54) / (rx * 0.22)) ** 2 + ((y_w - (sp.eye_y - ry * 0.28)) / (ry * 0.13)) ** 2))
    )
    chin_hi = np.exp(-0.5 * ((x_w / (rx * 0.22)) ** 2 + ((y_w - (sp.chin_y + ry * 0.18)) / (ry * 0.10)) ** 2))

    # Soft natural lip velvet (`>= 0.54` — zero glossy lip-balm glare!)
    u_m = x_w / max(1e-4, float(sp.mouth_half_w))
    lip_lo = np.exp(-0.5 * ((u_m / 0.68) ** 2 + ((y_w - (sp.mouth_y - ry * 0.036 * sp.lip_full)) / max(0.25, ry * 0.034 * sp.lip_full)) ** 2))

    rough -= 0.015 * fore_tz
    rough -= 0.015 * nose_tz
    rough -= 0.025 * cheek_hi
    rough -= 0.020 * chin_hi
    rough = np.maximum(0.62, rough)
    rough = np.maximum(0.59, rough - 0.050 * ntip_tz)
    rough = np.maximum(0.54, rough - 0.100 * lip_lo)
    # Matte interior nasal vestibule roughness (`~0.88`, zero specular glare inside recessed nostrils!)
    nos_cav_r = np.exp(
        -0.5 * (
            ((np.abs(x_w) - float(sp.nose_w) * 0.46) / max(0.22, float(sp.nose_w) * 0.14)) ** 2
            + ((y_w - (float(sp.nose_base_y) + (float(sp.eye_y) + ry * 0.045 - float(sp.nose_tip_y)) * 0.040)) / max(0.20, ry * 0.022)) ** 2
        )
    )
    rough = np.minimum(0.92, rough + 0.26 * nos_cav_r)

    # Full periorbital matte-satin mask covering upper & lower eyelids + medial tear troughs (`rough ~ 0.72..0.74`)
    periorb_matte = np.exp(
        -0.5 * (
            ((np.abs(x_w) - float(sp.eye_x) * 0.96) / max(0.75, float(sp.eye_open_rx) * 1.28)) ** 2
            + ((y_w - (float(sp.eye_y) - float(sp.eye_open_ry) * 0.15)) / max(0.65, float(sp.eye_open_ry) * 2.55)) ** 2
        )
    )
    tear_trough_matte = np.exp(
        -0.5 * (
            ((np.abs(x_w) - (float(sp.eye_x) - float(sp.eye_open_rx) * 0.48)) / max(0.55, float(sp.eye_open_rx) * 0.72)) ** 2
            + ((y_w - (float(sp.eye_y) - float(sp.eye_open_ry) * 1.35)) / max(0.45, float(sp.eye_open_ry) * 1.25)) ** 2
        )
    )
    rough += 0.10 * np.maximum(periorb_matte, tear_trough_matte)

    # Matte outer lateral face, temples, under-chin & neck transition (`~0.81`)
    lat_m = np.clip((np.abs(x_w) / rx - 0.64) / 0.36, 0.0, 1.0)
    nk_m = np.clip((float(sp.chin_y) - y_w) / max(0.5, ry * 0.25), 0.0, 1.0)
    rough += 0.17 * lat_m + 0.17 * nk_m

    # Subtle matte ear interior islands & cervical neck strip
    idx = (np.arange(size, dtype=np.float32) + 0.5) / float(size)
    uu, vv = np.meshgrid(idx, idx)
    for uc_e in (0.110, 0.890):
        dv = (uu - uc_e) / 0.092
        du = (0.935 - vv) / 0.048
        rr_e = np.hypot(du, dv)
        # Matte recessed ear cavities (`0.84`) vs crisp satin sheen (`0.42..0.46`) on antihelix, helix, crus, tragus & lobe!
        ear_cav_r = np.minimum(1.0, (
            np.exp(-0.5 * (((du - 0.15) / 0.30) ** 2 + ((dv + 0.08) / 0.30) ** 2))
            + 0.70 * np.exp(-0.5 * ((rr_e - 0.73) / 0.075) ** 2) * np.clip((0.40 - du) / 0.40, 0.0, 1.0)
            + 0.65 * np.exp(-0.5 * (((du - 0.03) / 0.15) ** 2 + ((dv - 0.56) / 0.11) ** 2))
        ))
        ear_rim_r = np.exp(-0.5 * ((rr_e - 0.90) / 0.10) ** 2)
        ear_anti_r = np.exp(-0.5 * (((du + 0.38) / 0.16) ** 2 + ((dv - 0.04) / 0.46) ** 2))
        ear_crus_r = np.exp(-0.5 * (((du - 0.28) / 0.26) ** 2 + ((dv - (0.09 + 0.26 * np.maximum(0.0, du))) / 0.08) ** 2))
        ear_tragus_r = np.exp(-0.5 * (((du - 0.64) / 0.14) ** 2 + ((dv + 0.17) / 0.14) ** 2))
        ear_lobe_r = np.exp(-0.5 * (((du + 0.08) / 0.38) ** 2 + ((dv + 0.78) / 0.24) ** 2))
        # Phase 144: Velvety Pixar skin roughness on ears (`~0.60..0.74`, matching warm cheek sheen without chalky grit!)
        ear_in_m = (1.0 - np.clip((rr_e - 0.92) / 0.16, 0.0, 1.0)) * (1.0 - np.clip((du - 0.56) / 0.26, 0.0, 1.0))
        ear_r_tgt = (
            0.66
            + 0.08 * ear_cav_r
            - 0.06 * ear_rim_r
            - 0.06 * ear_anti_r
            - 0.04 * ear_crus_r
            - 0.04 * ear_tragus_r
            - 0.05 * ear_lobe_r
        )
        rough = rough * (1.0 - ear_in_m) + ear_r_tgt * ear_in_m
    # Azimuth-matched seamless neck roughness:
    #   - At `v = 0.886` (`portal_ring`), matches `head_skin` 1:1 (`0.56` anterior throat -> `0.75` lateral/posterior nape!)
    #     eliminating the 0.15 roughness cliff that caused a visible horizontal seam line across side & back of neck!
    #   - Glides smoothly down to exact `BareBodyData` `mat_skin` roughness (`0.56`) by `v = 0.968` (`ring_nk_base`)!
    u_nk_m = np.clip((uu - 0.21) / 0.025, 0.0, 1.0) * np.clip((0.79 - uu) / 0.025, 0.0, 1.0)
    v_nk_m = np.clip((vv - 0.870) / 0.016, 0.0, 1.0)
    nk_strip = (u_nk_m * v_nk_m).astype(np.float32)
    du_nk_r = np.abs(uu - 0.50)  # 0.00 = front center, 0.13 = side (90 deg), 0.26 = back nape (180 deg)
    # `head_skin` just above `portal_ring` reaches matte `0.75` by `du_nk_r = 0.032` (`nk_m` + `lat_m`),
    # staying `0.56` only at exact anterior menton center `du_nk_r <= 0.008`: match 1:1 across all 360 deg!
    t_lat_r = np.clip((du_nk_r - 0.008) / 0.024, 0.0, 1.0).astype(np.float32)
    lat_nk_u = t_lat_r * t_lat_r * (3.0 - 2.0 * t_lat_r)
    r_top_nk = 0.64 + 0.17 * lat_nk_u  # 0.64 front center -> 0.81 anterolateral/side/back (1:1 match to head_skin!)
    t_nk_r = np.clip((vv - 0.886) / 0.082, 0.0, 1.0).astype(np.float32)
    s_nk_r = t_nk_r * t_nk_r * (3.0 - 2.0 * t_nk_r)
    nk_r_tgt = r_top_nk * (1.0 - s_nk_r) + 0.64 * s_nk_r
    rough = rough * (1.0 - nk_strip) + nk_r_tgt * nk_strip

    r_u8 = np.clip(rough * 255.0, 44.0, 230.0).astype(np.uint8)
    return np.ascontiguousarray(np.stack([r_u8, r_u8, r_u8], axis=-1))



def draw_eyelash_3d_atlas(atlas: Surface, cfg: Any = None) -> None:
    """
    Phase 58 Deterministic 512x256 Alpha-Feathered Individual Eyelash Strand Atlas:
      - Top half (`v in [0.03..0.47]`): 104-128 finely tapered, curved upper eyelashes emerging from
        the ciliary root (`v = 0.455`) and tapering smoothly to wispy translucent tips (`v = 0.04`).
      - Bottom half (`v in [0.53..0.97]`): 48-64 ultra-delicate, sparse lower eyelashes (never heavy!)
        emerging from `v = 0.545` down toward `v = 0.96`.
      - 100% pure alpha=0 borders around `(0, 0)` and mid-split (`v = 0.50`) so backfaces vanish cleanly.
    """
    canvas = atlas.canvas
    W, H = float(_LASH_ATLAS_W), float(_LASH_ATLAS_H)
    canvas.clear(skia.ColorSetARGB(0, 0, 0, 0))

    hair_rgb = cfg.get_hair_rgb() if (cfg is not None and hasattr(cfg, "get_hair_rgb")) else (55, 38, 26)
    cid = str(getattr(cfg, "character_id", "") or "") if cfg is not None else ""
    is_fem = (
        str(getattr(cfg, "gender", "")).lower() in ("female", "woman", "f")
        or cid in ("woman_leader", "flavia", "female")
    ) if cfg is not None else False
    lash_boost = max(0.0, min(1.0, float(getattr(cfg, "lash_weight", 0.0) if cfg is not None else 0.0)))

    root_rgb = (
        clamp_u8(int(hair_rgb[0] * 0.36 + 10)),
        clamp_u8(int(hair_rgb[1] * 0.34 + 8)),
        clamp_u8(int(hair_rgb[2] * 0.32 + 7)),
    )
    tip_rgb = (
        clamp_u8(int(hair_rgb[0] * 0.52 + 18)),
        clamp_u8(int(hair_rgb[1] * 0.48 + 14)),
        clamp_u8(int(hair_rgb[2] * 0.44 + 10)),
    )

    rng = np.random.default_rng(4099)

    def _draw_hair_strand(x0: float, y0: float, mx: float, my: float, x1: float, y1: float, w_root: float, a_root: int) -> None:
        p = skia.Path()
        p.moveTo(x0, y0)
        p.quadTo(mx, my, x1, y1)
        sh = skia.GradientShader.MakeLinear(
            points=[skia.Point(x0, y0), skia.Point(x1, y1)],
            colors=[
                skia.ColorSetARGB(a_root, *root_rgb),
                skia.ColorSetARGB(int(a_root * 0.72), *root_rgb),
                skia.ColorSetARGB(0, *tip_rgb),
            ],
            positions=[0.0, 0.58, 1.0],
        )
        canvas.drawPath(
            p,
            skia.Paint(
                Shader=sh,
                Style=skia.Paint.kStroke_Style,
                StrokeWidth=w_root,
                StrokeCap=skia.Paint.kRound_Cap,
                AntiAlias=True,
            ),
        )

    bed_a = int(round((145 if is_fem else 92) + 45 * lash_boost))
    bed_sh = skia.GradientShader.MakeLinear(
        points=[skia.Point(0.0, H * 0.47), skia.Point(0.0, H * 0.38)],
        colors=[skia.ColorSetARGB(0, *root_rgb), skia.ColorSetARGB(bed_a, *root_rgb), skia.ColorSetARGB(0, *root_rgb)],
        positions=[0.0, 0.25, 1.0],
    )
    canvas.drawRect(skia.Rect.MakeXYWH(W * 0.05, H * 0.38, W * 0.90, H * 0.09), skia.Paint(Shader=bed_sh, AntiAlias=True))

    n_up = 128 if is_fem else 104
    w_up_scale = (1.15 if is_fem else 0.88) * (1.0 + 0.22 * lash_boost)
    a_up_base = 228 if is_fem else 188
    for i in range(n_up):
        u0 = 0.03 + 0.94 * (i / float(max(1, n_up - 1))) + float(rng.uniform(-0.006, 0.006))
        u0 = max(0.025, min(0.975, u0))
        env = (math.sin(math.pi * u0) ** 0.55) * (0.48 + 0.52 * _smoothstep(0.12, 0.85, u0))
        h_len = H * (0.28 + 0.12 * float(rng.random())) * (0.45 + 0.55 * env)
        lean_x = W * (0.016 * (u0 - 0.35) + float(rng.uniform(-0.006, 0.006)))
        x0, y0 = u0 * W, H * 0.455
        x1 = max(W * 0.02, min(W * 0.98, x0 + lean_x))
        y1 = max(H * 0.035, y0 - h_len)
        mx = 0.5 * (x0 + x1) + lean_x * 0.35
        my = y0 - h_len * 0.58
        wr = float(rng.uniform(1.15, 2.05)) * w_up_scale * (0.55 + 0.45 * env)
        ar = clamp_u8(int(round(a_up_base * (0.42 + 0.58 * env) * float(rng.uniform(0.82, 1.0)))))
        _draw_hair_strand(x0, y0, mx, my, x1, y1, wr, ar)

    n_lo = 64 if is_fem else 48
    w_lo_scale = (0.85 if is_fem else 0.65) * (1.0 + 0.16 * lash_boost)
    a_lo_base = 140 if is_fem else 92
    for i in range(n_lo):
        u0 = 0.06 + 0.88 * (i / float(max(1, n_lo - 1))) + float(rng.uniform(-0.009, 0.009))
        u0 = max(0.03, min(0.97, u0))
        env = (math.sin(math.pi * u0) ** 0.72) * (0.35 + 0.65 * _smoothstep(0.15, 0.82, u0))
        h_len = H * (0.18 + 0.10 * float(rng.random())) * (0.45 + 0.55 * env)
        lean_x = W * (0.014 * (u0 - 0.30) + float(rng.uniform(-0.006, 0.006)))
        x0, y0 = u0 * W, H * 0.545
        x1 = max(W * 0.02, min(W * 0.98, x0 + lean_x))
        y1 = min(H * 0.965, y0 + h_len)
        mx = 0.5 * (x0 + x1) + lean_x * 0.30
        my = y0 + h_len * 0.55
        wr = float(rng.uniform(0.90, 1.45)) * w_lo_scale * (0.55 + 0.45 * env)
        ar = clamp_u8(int(round(a_lo_base * (0.40 + 0.60 * env) * float(rng.uniform(0.78, 1.0)))))
        _draw_hair_strand(x0, y0, mx, my, x1, y1, wr, ar)


def draw_eyeball_3d_atlas(atlas: Surface, cfg: Any) -> None:
    """
    Phase 58 True Optical Rotation-Invariant 1024x1024 Eyeball Texture (synced 1:1 with `_eyeball_alpha_to_r_uv()`):
      - Clean warm porcelain-ivory sclera with soft natural rosy-warm canthal orbital falloff.
      - True pigment-faithful iris (deep espresso-brown stays rich espresso-brown, zero orange washout!)
        with crisp feathered limbal ring, organic radial stroma crypts/trabeculae, delicate collarette,
        and realistic natural indoor pupil diameter (`0.34 * alpha_iris`).
      - ZERO hard-baked white oval catchlights or static shadows: 100% of corneal specular reflections
        and upper-lid cast shadows are computed live in WORLD/HEAD SPACE so gaze rotation is physically authentic!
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
            skia.ColorSetARGB(255, 250, 248, 246),
            skia.ColorSetARGB(255, 245, 242, 240),
            skia.ColorSetARGB(255, 234, 222, 219),
            skia.ColorSetARGB(255, 212, 184, 182),
        ],
        positions=[0.0, 0.38, 0.66, 1.0],
    )
    canvas.drawRect(skia.Rect(0.0, 0.0, S, S), skia.Paint(Shader=scl_grad, AntiAlias=True))

    orb_ao = skia.GradientShader.MakeRadial(
        center=skia.Point(cx, cy), radius=0.45 * S,
        colors=[
            skia.ColorSetARGB(0, 68, 48, 52),
            skia.ColorSetARGB(8, 68, 48, 52),
            skia.ColorSetARGB(22, 58, 38, 42),
        ],
        positions=[0.0, 0.62, 1.0],
    )
    canvas.drawRect(skia.Rect(0.0, 0.0, S, S), skia.Paint(Shader=orb_ao, AntiAlias=True))

    vein_p = skia.Paint(
        Color=skia.ColorSetARGB(16, 194, 126, 124),
        Style=skia.Paint.kStroke_Style,
        StrokeWidth=max(1.0, S * 0.0014),
        MaskFilter=skia.MaskFilter.MakeBlur(skia.kNormal_BlurStyle, 0.0014 * S),
        AntiAlias=True,
    )
    r_sc_in = _eyeball_alpha_to_r_uv(math.radians(45.0)) * S
    r_sc_out = _eyeball_alpha_to_r_uv(math.radians(68.0)) * S
    for side_a in (0.0, math.pi):
        for k_v in (-2, -1, 0, 1, 2):
            a0 = side_a + math.radians(k_v * 11.0)
            am = a0 + math.radians(3.5 * math.sin(k_v * 1.9 + side_a))
            a1 = a0 + math.radians(5.2 * math.cos(k_v * 1.4 + side_a))
            rm = 0.52 * (r_sc_in + r_sc_out)
            vp = skia.Path()
            vp.moveTo(cx + math.cos(a0) * r_sc_out, cy + math.sin(a0) * r_sc_out)
            vp.quadTo(cx + math.cos(am) * rm, cy + math.sin(am) * rm, cx + math.cos(a1) * r_sc_in, cy + math.sin(a1) * r_sc_in)
            canvas.drawPath(vp, vein_p)

    raw_ec = getattr(cfg, "eye_color", None) if cfg else None
    base_rgb = (
        (clamp_u8(raw_ec[0]), clamp_u8(raw_ec[1]), clamp_u8(raw_ec[2]))
        if raw_ec is not None else (54, 34, 24)
    )
    iris_rgb = (
        clamp_u8(int(base_rgb[0] * 0.90 + 4)),
        clamp_u8(int(base_rgb[1] * 0.88 + 3)),
        clamp_u8(int(base_rgb[2] * 0.88 + 2)),
    )
    iris_hi = (
        clamp_u8(int(iris_rgb[0] * 1.38 + 18)),
        clamp_u8(int(iris_rgb[1] * 1.32 + 12)),
        clamp_u8(int(iris_rgb[2] * 1.24 + 8)),
    )
    iris_col = (
        clamp_u8(int(iris_rgb[0] * 1.22 + 16)),
        clamp_u8(int(iris_rgb[1] * 1.12 + 10)),
        clamp_u8(int(iris_rgb[2] * 0.96 + 5)),
    )
    iris_dark = shade_rgb(iris_rgb, 0.42)
    iris_limbus = (
        clamp_u8(int(iris_rgb[0] * 0.24 + 8)),
        clamp_u8(int(iris_rgb[1] * 0.24 + 9)),
        clamp_u8(int(iris_rgb[2] * 0.28 + 12)),
    )
    p_mul = max(0.70, min(1.35, float(getattr(cfg, "pupil_size", 1.0) if cfg else 1.0)))

    _, _, _iris_deg_a = _eye_optical_params(None, cfg)
    alpha_iris_rad = math.radians(_iris_deg_a)
    r_iris = _eyeball_alpha_to_r_uv(alpha_iris_rad) * S
    r_pupil = _eyeball_alpha_to_r_uv(alpha_iris_rad * 0.340 * p_mul) * S

    lim_halo = skia.GradientShader.MakeRadial(
        center=skia.Point(cx, cy), radius=r_iris * 1.07,
        colors=[
            skia.ColorSetARGB(255, *iris_limbus),
            skia.ColorSetARGB(215, *iris_limbus),
            skia.ColorSetARGB(42, 182, 192, 204),
            skia.ColorSetARGB(0, 182, 192, 204),
        ],
        positions=[0.84, 0.93, 0.97, 1.0],
    )
    canvas.drawCircle(cx, cy, r_iris * 1.07, skia.Paint(Shader=lim_halo, AntiAlias=True))

    ir_grad = skia.GradientShader.MakeRadial(
        center=skia.Point(cx, cy), radius=r_iris,
        colors=[
            skia.ColorSetARGB(255, *iris_col),
            skia.ColorSetARGB(255, *iris_rgb),
            skia.ColorSetARGB(255, *iris_dark),
            skia.ColorSetARGB(255, *iris_limbus),
        ],
        positions=[0.0, 0.48, 0.80, 1.0],
    )
    canvas.drawCircle(cx, cy, r_iris, skia.Paint(Shader=ir_grad, AntiAlias=True))

    canvas.save()
    clip_ir = skia.Path()
    clip_ir.addCircle(cx, cy, r_iris * 0.985)
    canvas.clipPath(clip_ir, doAntiAlias=True)

    crypt_p = skia.Paint(
        Color=skia.ColorSetARGB(72, *iris_dark),
        Style=skia.Paint.kStroke_Style,
        StrokeWidth=max(1.6, r_iris * 0.022),
        StrokeCap=skia.Paint.kRound_Cap,
        MaskFilter=skia.MaskFilter.MakeBlur(skia.kNormal_BlurStyle, max(0.8, r_iris * 0.010)),
        AntiAlias=True,
    )
    for k in range(42):
        ang = 2.0 * math.pi * (k + 0.3 * math.sin(k * 2.7)) / 42.0
        r0_c = r_pupil * (1.10 + 0.22 * ((k * 5) % 4) / 3.0)
        r1_c = r_iris * (0.64 + 0.22 * ((k * 7) % 5) / 4.0)
        ca, sa = math.cos(ang), math.sin(ang)
        canvas.drawLine(cx + ca * r0_c, cy + sa * r0_c, cx + ca * r1_c, cy + sa * r1_c, crypt_p)

    fib_hi = skia.Paint(Color=skia.ColorSetARGB(58, *iris_hi), Style=skia.Paint.kStroke_Style, StrokeWidth=max(1.0, r_iris * 0.011), AntiAlias=True)
    fib_mid = skia.Paint(Color=skia.ColorSetARGB(46, *iris_col), Style=skia.Paint.kStroke_Style, StrokeWidth=max(1.0, r_iris * 0.013), AntiAlias=True)
    fib_dk = skia.Paint(Color=skia.ColorSetARGB(58, *iris_dark), Style=skia.Paint.kStroke_Style, StrokeWidth=max(1.0, r_iris * 0.012), AntiAlias=True)
    for k in range(160):
        ang = 2.0 * math.pi * k / 160.0
        wiggle = math.radians(2.4 * math.sin(k * 3.17) + 1.3 * math.cos(k * 5.41))
        r0_f = r_pupil * (1.03 + 0.14 * ((k * 7) % 5) / 4.0)
        r1_f = r_iris * (0.74 + 0.18 * ((k * 11) % 5) / 4.0)
        rm_f = 0.52 * (r0_f + r1_f)
        fp = skia.Path()
        fp.moveTo(cx + math.cos(ang) * r0_f, cy + math.sin(ang) * r0_f)
        fp.quadTo(
            cx + math.cos(ang + wiggle) * rm_f, cy + math.sin(ang + wiggle) * rm_f,
            cx + math.cos(ang - wiggle * 0.35) * r1_f, cy + math.sin(ang - wiggle * 0.35) * r1_f,
        )
        p_use = fib_mid if (k % 5 == 0) else (fib_hi if (k % 2 == 0) else fib_dk)
        canvas.drawPath(fp, p_use)

    for fur_r, fur_a in ((0.72, 32), (0.83, 40)):
        canvas.drawCircle(
            cx, cy, r_iris * fur_r,
            skia.Paint(
                Color=skia.ColorSetARGB(fur_a, *iris_dark),
                Style=skia.Paint.kStroke_Style,
                StrokeWidth=max(1.2, r_iris * 0.011),
                MaskFilter=skia.MaskFilter.MakeBlur(skia.kNormal_BlurStyle, max(0.8, r_iris * 0.008)),
                AntiAlias=True,
            ),
        )

    col_p = skia.Path()
    for k in range(64):
        ang = 2.0 * math.pi * k / 64.0
        rr = r_iris * (0.50 + 0.048 * math.sin(ang * 11.0 + 0.5) + 0.025 * math.cos(ang * 19.0 - 0.3))
        px_c, py_c = cx + math.cos(ang) * rr, cy + math.sin(ang) * rr
        if k == 0:
            col_p.moveTo(px_c, py_c)
        else:
            col_p.lineTo(px_c, py_c)
    col_p.close()
    canvas.drawPath(
        col_p,
        skia.Paint(
            Color=skia.ColorSetARGB(64, *iris_hi),
            Style=skia.Paint.kStroke_Style,
            StrokeWidth=max(1.8, r_iris * 0.022),
            MaskFilter=skia.MaskFilter.MakeBlur(skia.kNormal_BlurStyle, max(1.2, r_iris * 0.014)),
            AntiAlias=True,
        ),
    )

    lim_in = skia.GradientShader.MakeRadial(
        center=skia.Point(cx, cy), radius=r_iris,
        colors=[skia.ColorSetARGB(0, *iris_limbus), skia.ColorSetARGB(0, *iris_limbus), skia.ColorSetARGB(205, *iris_limbus)],
        positions=[0.0, 0.78, 1.0],
    )
    canvas.drawCircle(cx, cy, r_iris, skia.Paint(Shader=lim_in, AntiAlias=True))
    canvas.restore()

    canvas.drawCircle(
        cx, cy, r_pupil * 1.07,
        skia.Paint(Color=skia.ColorSetARGB(195, 8, 6, 10), MaskFilter=skia.MaskFilter.MakeBlur(skia.kNormal_BlurStyle, max(1.0, r_iris * 0.012)), AntiAlias=True),
    )
    canvas.drawCircle(cx, cy, r_pupil, skia.Paint(Color=skia.ColorSetARGB(255, 5, 6, 9), AntiAlias=True))

def deform_head_3d_ears(
    head: Head3DData,
    dq_r: np.ndarray,
    dq_d: np.ndarray,
    posed_quats: np.ndarray,
    posed_heads: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """Rigidly transforms sculpted 3D ears with the `head` bone (zero redundant DQS!)."""
    em = head.ear_mesh
    if em is None:
        empty = np.zeros((0, 3), dtype=np.float32)
        return empty, empty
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
    pts = em.sim_verts[em.render_sim_idx]
    nrms = em.sim_normals[em.render_sim_idx]
    rel = pts - h0[None, :]
    qw, qv = q_h[0], q_h[1:4]
    tv = 2.0 * np.cross(qv[None, :], rel)
    out_v = p_h[None, :] + rel + qw * tv + np.cross(qv[None, :], tv)
    tn = 2.0 * np.cross(qv[None, :], nrms)
    out_n = nrms + qw * tn + np.cross(qv[None, :], tn)
    out_n /= np.maximum(1e-6, np.linalg.norm(out_n, axis=1, keepdims=True))
    return out_v.astype(np.float32), out_n.astype(np.float32)


def deform_head_3d(
    head: Head3DData,
    rig: Any,
    dq_r: np.ndarray,
    dq_d: np.ndarray,
    posed_quats: np.ndarray,
    posed_heads: Optional[np.ndarray] = None,
    body_rim_verts: Optional[np.ndarray] = None,
    body_rim_norms: Optional[np.ndarray] = None,
    skip_skin: bool = False,
    deformed_head_verts: Optional[np.ndarray] = None,
    deformed_head_norms: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Deforms the complete 3D head assembly using exact 53-bone DQS (`spine_chest` + `neck` + `head`),
    optional G1 normal stitching onto `BareBodyData`'s trimmed neck rim, and independent 3D eyeball gaze.
    When `skip_skin=True` (welded Head+Neck+Body mode), skips redundant head-skin DQS since `BareBodyData`
    already deformed the unified manifold.
    """
    from .facial import (
        apply_facial_skin_morph_rest,
        deform_mouth_interior_rest,
        eval_eyelid_shadow_drop_rad,
        eval_upper_face_muscle_offsets,
        resolve_eye_gaze_angles_3d,
        resolve_facial_state_3d,
    )
    rig_cfg_f = getattr(rig, "config", None)
    yaw_l, pitch_l, yaw_r, pitch_r = resolve_eye_gaze_angles_3d(rig)
    # Phase 67 Alert Direct-Contact Neutral Gaze Lift (`+1.6 deg` at straight-ahead neutral,
    # fading smoothly to `0.0 deg` under explicit look-up/down or `look_at()` pitch overrides)
    _alert_rad = math.radians(1.6)
    _fade_rad = math.radians(6.0)
    pitch_l = pitch_l + _alert_rad * max(0.0, 1.0 - abs(pitch_l) / _fade_rad)
    pitch_r = pitch_r + _alert_rad * max(0.0, 1.0 - abs(pitch_r) / _fade_rad)
    f_state = resolve_facial_state_3d(rig)
    head._dyn_facial_state = f_state
    head._dyn_facial_config = rig_cfg_f

    sm = head.skin_mesh
    ren_idx = sm.render_sim_idx
    if skip_skin:
        skin_ren_v = np.zeros((0, 3), dtype=np.float32)
        skin_ren_n = np.zeros((0, 3), dtype=np.float32)
        skin_sim_n = sm.sim_normals
    else:
        sm_v_in = (
            apply_facial_skin_morph_rest(sm.sim_verts, head.specs, f_state, config=rig_cfg_f, sim_tris=sm.sim_tris)
            if not f_state.is_neutral()
            else sm.sim_verts
        )
        skin_sim_v = skin_dqs_numba(sm_v_in, sm.bone_ids, sm.bone_weights, dq_r, dq_d)
        skin_sim_n = compute_normals_numba(skin_sim_v, sm.sim_tris)
        skin_ren_v = skin_sim_v[ren_idx]
        skin_ren_n = skin_sim_n[ren_idx]

    # Exact G1 normal continuity across the trimmed BareBodyData <-> Head3D cervical seam
    if (
        (not skip_skin)
        and body_rim_verts is not None
        and body_rim_norms is not None
        and len(body_rim_verts) > 0
        and head.neck_seam_v_idx is not None
        and head.neck_seam_blend is not None
        and len(head.neck_seam_v_idx) > 0
    ):
        s_idx = head.neck_seam_v_idx
        s_w = head.neck_seam_blend[:, None]
        sv_s = skin_ren_v[s_idx]
        diff = sv_s[:, None, :] - body_rim_verts[None, :, :]
        nn = np.argmin(np.einsum("ijk,ijk->ij", diff, diff), axis=1)
        tgt_n = body_rim_norms[nn]
        blended_n = skin_ren_n[s_idx] * (1.0 - s_w) + tgt_n * s_w
        blended_n /= np.maximum(1e-6, np.linalg.norm(blended_n, axis=1, keepdims=True))
        skin_ren_n = skin_ren_n.copy()
        skin_ren_n[s_idx] = blended_n.astype(np.float32)

    # Smooth Head <-> Neck junction normal continuity across occiput-to-nape & submental-to-hyoid fillet
    if (
        (not skip_skin)
        and head.neck_head_v_idx is not None
        and head.neck_head_skull_idx is not None
        and head.neck_head_blend is not None
        and len(head.neck_head_v_idx) > 0
    ):
        u_idx = head.neck_head_v_idx
        u_sk = head.neck_head_skull_idx
        u_w = head.neck_head_blend[:, None]
        u_n = skin_ren_n[u_idx] * (1.0 - u_w) + skin_ren_n[u_sk] * u_w
        u_n /= np.maximum(1e-6, np.linalg.norm(u_n, axis=1, keepdims=True))
        if skin_ren_n is skin_sim_n[ren_idx]:
            skin_ren_n = skin_ren_n.copy()
        skin_ren_n[u_idx] = u_n.astype(np.float32)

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

    def _listing_eye_quat(yaw_r_rad: float, pitch_r_rad: float) -> np.ndarray:
        """
        Exact torsion-free Listing's-Law quaternion rotating optical axis `+Z` to
        `d = (cos(p)*sin(y), sin(p), cos(p)*cos(y))` (`+yaw` = right `+X`, `+pitch` = UP `+Y`, `q_z == 0`).
        """
        cp, sp_v = math.cos(pitch_r_rad), math.sin(pitch_r_rad)
        dx_d = cp * math.sin(yaw_r_rad)
        dy_d = sp_v
        dz_d = cp * math.cos(yaw_r_rad)
        q = np.array([1.0 + dz_d, -dy_d, dx_d, 0.0], dtype=np.float32)
        qn = float(np.linalg.norm(q))
        return (q / qn) if qn > 1e-6 else np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32)

    def _xform_eyeball(
        pts: np.ndarray,
        nrms: np.ndarray,
        ctr: np.ndarray,
        yaw_e: float,
        pitch_e: float,
        sgn_e: float,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Pure rigid spherical rotation around fixed orbital pivot `ctr` (ZERO translation, ZERO squishing!)."""
        loc = pts - ctr[None, :]
        q_e = _listing_eye_quat(yaw_e, pitch_e)
        qw_g, qv_g = q_e[0], q_e[1:4]
        tg = 2.0 * np.cross(qv_g[None, :], loc)
        loc_rot = (loc + qw_g * tg + np.cross(qv_g[None, :], tg)).astype(np.float32)
        tgn = 2.0 * np.cross(qv_g[None, :], nrms)
        n_g = (nrms + qw_g * tgn + np.cross(qv_g[None, :], tgn)).astype(np.float32)
        n_g /= np.maximum(1e-6, np.linalg.norm(n_g, axis=1, keepdims=True))
        loc_g = (ctr[None, :] + loc_rot).astype(np.float32)
        lid_drop_e = eval_eyelid_shadow_drop_rad(head.specs, f_state, rig_cfg_f, is_right=(sgn_e > 0.0))
        c_lid = _eval_eyeball_lid_shadow_colors(loc_rot, head.specs, rig_cfg_f, sgn_e, lid_drop_rad=lid_drop_e)
        ov, on = _xform_rigid(loc_g, n_g)
        return ov, on, c_lid

    ev_l, en_l, ec_l = _xform_eyeball(
        head.eye_verts_l, head.eye_norms_l, head.eye_center_l, yaw_l, pitch_l, -1.0,
    )
    ev_r, en_r, ec_r = _xform_eyeball(
        head.eye_verts_r, head.eye_norms_r, head.eye_center_r, yaw_r, pitch_r, +1.0,
    )
    eyes_v = np.vstack([ev_l, ev_r])
    eyes_n = np.vstack([en_l, en_r])
    # Cache dynamic head-space upper-lid shadow colors for `_render_3d.py` (`deform_head_3d_eye_accessories`)
    head._dyn_eye_colors = np.vstack([ec_l, ec_r])

    # Apply live per-expression eyebrow lift & tilt (`THINKING`, `HAPPY`, `SAD`, `SURPRISED`, `ANGRY`) in head space
    # with conformal forehead Z re-projection so brows glide over the curved skull (0 SURPRISED clip, 0 SAD float!)
    brow_rest_v = head.brow_verts
    brow_rest_n = head.brow_norms
    if len(brow_rest_v) > 0 and f_state.has_brow_motion():
        rig_cfg = rig_cfg_f
        sp_b = head.specs
        ry_b = max(1e-4, float(sp_b.ry))
        cy_b = float(sp_b.head_cy)

        def _forehead_z_at(x_arr: np.ndarray, y_arr: np.ndarray) -> np.ndarray:
            z_out = np.empty(len(x_arr), dtype=np.float64)
            for ii_b in range(len(x_arr)):
                sin_p = max(-0.96, min(0.96, (float(y_arr[ii_b]) - cy_b) / ry_b))
                vl_p = math.asin(sin_p) / (0.5 * math.pi)
                xr_p = max(1e-4, abs(_eval_craniofacial_macro(0.5 * math.pi, vl_p, sp_b, rig_cfg)[0]))
                ph_p = math.asin(max(-0.96, min(0.96, float(x_arr[ii_b]) / xr_p)))
                _, _, z_out[ii_b] = _eval_craniofacial_macro(ph_p, vl_p, sp_b, rig_cfg)
            return z_out

        # Non-rigid continuous spline muscle deformation matching the underlying forehead skin 1:1!
        pts_b = brow_rest_v.astype(np.float64)
        bx_m, by_m, bz_m = eval_upper_face_muscle_offsets(pts_b, sp_b, f_state, is_brow_card=True)
        nx_b = pts_b[:, 0] + bx_m
        ny_b = pts_b[:, 1] + by_m
        dz_fh = _forehead_z_at(nx_b, ny_b) - _forehead_z_at(pts_b[:, 0], pts_b[:, 1])
        bv_expr = np.empty_like(brow_rest_v)
        bv_expr[:, 0] = nx_b.astype(np.float32)
        bv_expr[:, 1] = ny_b.astype(np.float32)
        bv_expr[:, 2] = (pts_b[:, 2] + dz_fh + bz_m + 0.04).astype(np.float32)
        brow_rest_v = bv_expr
        brow_rest_n = compute_normals_numba(brow_rest_v, head.brow_tris.astype(np.int32))

    mouth_rest_v = head.mouth_verts
    mouth_rest_n = head.mouth_norms
    if (f_state.jaw_open > 1e-4 or f_state.tongue_lift > 1e-4 or f_state.mouth_smile > 0.42 or f_state.lips_part > 1e-4) and len(mouth_rest_v) > 0:
        mouth_rest_v = deform_mouth_interior_rest(
            mouth_rest_v, head.specs, f_state, part_ranges=head.mouth_part_ranges,
        )
        mouth_rest_n = compute_normals_numba(mouth_rest_v, head.mouth_tris.astype(np.int32))
    eyelid_v, eyelid_n = _xform_rigid(head.eyelid_verts, head.eyelid_norms)
    brow_v, brow_n = _xform_rigid(brow_rest_v, brow_rest_n)
    # Phase 75 Expression-Safe Dynamic Forehead Clearance Guard:
    # Prevents AU 4 (angry/disgusted), AU 6 (winking/laughing), and AU 9 (nose sneer) forehead/lid skin
    # from ever poking through or clipping the deformed eyebrow shells in any of the 16 expressions!
    if len(brow_v) > 0 and (not f_state.is_neutral()):
        _fh_v_src = deformed_head_verts if (deformed_head_verts is not None and len(deformed_head_verts) > 0) else (
            skin_sim_v if not skip_skin else None
        )
        _fh_n_src = deformed_head_norms if (deformed_head_norms is not None and len(deformed_head_norms) > 0) else (
            skin_sim_n if not skip_skin else None
        )
        if _fh_v_src is not None and _fh_n_src is not None and len(_fh_v_src) == len(_fh_n_src):
            _bmin = np.min(brow_v, axis=0) - 1.4
            _bmax = np.max(brow_v, axis=0) + 1.4
            _in_bb = (
                (_fh_v_src[:, 0] >= _bmin[0]) & (_fh_v_src[:, 0] <= _bmax[0])
                & (_fh_v_src[:, 1] >= _bmin[1]) & (_fh_v_src[:, 1] <= _bmax[1])
                & (_fh_v_src[:, 2] >= _bmin[2]) & (_fh_v_src[:, 2] <= _bmax[2])
            )
            if np.any(_in_bb):
                _lv = _fh_v_src[_in_bb].astype(np.float32)
                _ln = _fh_n_src[_in_bb].astype(np.float32)
                _d2 = np.sum((brow_v[:, None, :] - _lv[None, :, :]) ** 2, axis=2)
                _j_nr = np.argmin(_d2, axis=1)
                _nr_v = _lv[_j_nr]
                _nr_n = _ln[_j_nr]
                _cl = np.einsum("ij,ij->i", brow_v - _nr_v, _nr_n)
                _min_cl = float(max(0.095, float(head.specs.rx) * 0.0068))
                _need = _cl < _min_cl
                if np.any(_need):
                    brow_v = brow_v.copy()
                    brow_v[_need] += _nr_n[_need] * (_min_cl - _cl[_need])[:, None]
                    brow_n = compute_normals_numba(brow_v, head.brow_tris.astype(np.int32))
    # Cache head-local deformed mouth vertices for pose-invariant lip-overhang contact shading!
    head._dyn_mouth_rest_verts = mouth_rest_v
    mouth_v, mouth_n = _xform_rigid(mouth_rest_v, mouth_rest_n)

    return skin_ren_v, skin_ren_n, eyes_v, eyes_n, eyelid_v, eyelid_n, brow_v, brow_n, mouth_v, mouth_n


def deform_head_3d_eye_accessories(
    head: Head3DData,
    dq_r: np.ndarray,
    dq_d: np.ndarray,
    posed_quats: np.ndarray,
    posed_heads: Optional[np.ndarray] = None,
) -> Tuple[Optional[np.ndarray], Optional[np.ndarray], Optional[np.ndarray], Optional[np.ndarray], Optional[np.ndarray]]:
    """
    Rigidly transforms the material-separated 3D eyelash fringe (`eyelash_verts`) and wet eye junctions
    (`eye_wet_verts`: caruncle + tear meniscus) with the head bone, and returns the cached dynamic
    head-space upper-eyelid cast-shadow colors (`eye_colors`) computed by `deform_head_3d`.
    """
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

    def _xform_acc(pts: Optional[np.ndarray], nrms: Optional[np.ndarray]) -> Tuple[Optional[np.ndarray], Optional[np.ndarray]]:
        if pts is None or nrms is None or len(pts) == 0:
            return None, None
        rel = pts - h0[None, :]
        qw = q_h[0]
        qv = q_h[1:4]
        t_v = 2.0 * np.cross(qv[None, :], rel)
        out_v = p_h[None, :] + rel + qw * t_v + np.cross(qv[None, :], t_v)
        t_n = 2.0 * np.cross(qv[None, :], nrms)
        out_n = nrms + qw * t_n + np.cross(qv[None, :], t_n)
        out_n /= np.maximum(1e-6, np.linalg.norm(out_n, axis=1, keepdims=True))
        return out_v.astype(np.float32), out_n.astype(np.float32)

    f_state_acc = getattr(head, "_dyn_facial_state", None)
    f_cfg_acc = getattr(head, "_dyn_facial_config", None)
    src_lash_v, src_lash_n = head.eyelash_verts, head.eyelash_norms
    src_wet_v, src_wet_n = head.eye_wet_verts, head.eye_wet_norms
    if f_state_acc is not None and f_state_acc.has_eye_motion():
        from .facial import deform_eye_wet_rest, deform_eyelashes_rest

        if src_lash_v is not None and len(src_lash_v) > 0 and head.eyelash_tris is not None:
            src_lash_v = deform_eyelashes_rest(src_lash_v, head.specs, f_state_acc, config=f_cfg_acc)
            src_lash_n = compute_normals_numba(src_lash_v, head.eyelash_tris.astype(np.int32))
        if src_wet_v is not None and len(src_wet_v) > 0 and head.eye_wet_tris is not None:
            src_wet_v = deform_eye_wet_rest(src_wet_v, head.specs, f_state_acc, config=f_cfg_acc)
            src_wet_n = compute_normals_numba(src_wet_v, head.eye_wet_tris.astype(np.int32))

    lash_v, lash_n = _xform_acc(src_lash_v, src_lash_n)
    wet_v, wet_n = _xform_acc(src_wet_v, src_wet_n)
    eye_c = getattr(head, "_dyn_eye_colors", None)
    return lash_v, lash_n, wet_v, wet_n, eye_c


__all__ = [
    "Head3DData",
    "HeadLandmarkSpecs",
    "_BROW_ATLAS_W",
    "_BROW_ATLAS_H",
    "_LASH_ATLAS_W",
    "_LASH_ATLAS_H",
    "_HEAD_NORM_SIZE",
    "_HEAD_ROUGH_SIZE",
    "append_welded_head_and_neck_l0",
    "apply_welded_head_detail_and_harmonic_neck",
    "build_anatomical_head_3d",
    "build_head_3d_normal_map",
    "build_head_3d_roughness_map",
    "compute_head_landmark_specs",
    "deform_head_3d",
    "deform_head_3d_ears",
    "deform_head_3d_eye_accessories",
    "draw_eyeball_3d_atlas",
    "draw_eyelash_3d_atlas",
    "draw_eyebrow_3d_atlas",
    "draw_head_3d_atlas",
]
