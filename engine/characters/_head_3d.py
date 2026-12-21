"""
Sculpted Bare 3D Anatomical Head Manifold (`_head_3d.py`) — Phase B of Pure-3D Characters.

Builds a studio-grade, watertight, stylized 3D anatomical head assembly docked seamlessly
onto `BareBodyData`'s cervical neck column (`ring_nk_top`):
  1. Cranium + Face + Nose + Sculpted Eyelids + Lips + Submental Cervical Collar (`skin_mesh`):
     - Regular 48x36 non-uniform anatomical quad cage -> Catmull-Clark subdivided (0 bowties,
       0 non-manifold edges, 0 boundary edges, exact L/R mirror symmetry).
     - Driven parametrically by `_eval_face_shape_mod` across all 5 `FaceShape` archetypes
       (`OVAL`, `ROUND`, `SQUARE`, `DIAMOND`, `HEART`) and all craniofacial DNA sliders.
     - True sculpted 3D orbital sockets + eyelid rims, protruding 3D nose bridge/tip/alae/nostrils,
       Cupid's-bow 3D lips + philtrum + chin eminence, and smooth submental/occipital taper into
       the 3D cervical neck (`BONE_INDEX["neck"] -> BONE_INDEX["head"]` smooth DQS blend).
  2. Sculpted 3D Anatomical Ears (L & R):
     - Watertight C-curved helix rim, recessed concha bowl, tragus, and rounded earlobe anchored
       solidly into the temporal skull at authentic posterior inclination.
  3. Glossy 3D Eyeball Spheres (L & R):
     - Seated concentrically inside the sculpted orbital sockets with high-gloss clearcoat PBR
       and crisp optical-axis UV iris/sclera/pupil atlas, supporting independent 3D gaze rotation.
  4. Conformal 3D Sculpted Eyebrows (L & R):
     - Watertight tapered 3D brow ribbons projected onto the supraorbital forehead surface with
       guaranteed positive clearance across all `FaceShape`s & `brow_arch` values.
  5. 3D Inner Oral Cavity + Upper/Lower Dental Arches:
     - Nested cleanly behind the sculpted 3D lips ready for Phase-C viseme & jaw articulation.
"""

from dataclasses import dataclass
import math
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import skia

from engine.core.surface import Surface
from ._geom_math import EAR_CREST_RATIO, _eval_face_shape_mod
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


def compute_head_landmark_specs(
    rest: SkeletonRestPose,
    config: Any,
    torso_w_2d: float,
    torso_h_2d: float,
    neck_base_y: float,
    neck_top_y: float,
) -> HeadLandmarkSpecs:
    """Computes exact 1:1 Y-UP craniofacial & landmark metrics matching `PuppetHead` & `BareBodyData`."""
    sf = float(rest.scale_factor)
    bp = config.get_body_params() if (config is not None and hasattr(config, "get_body_params")) else {
        "torso_w": 1.0, "torso_h": 1.0, "head_scale": 1.0, "arm_len": 1.0, "leg_len": 1.0, "limb_thick": 1.0,
    }
    h_sc = float(bp.get("head_scale", 1.0)) * float(getattr(config, "head_scale", 1.0) if config else 1.0)
    f_w = float(getattr(config, "face_width", 1.0) if config else 1.0)
    f_h = float(getattr(config, "face_height", 1.0) if config else 1.0)

    # Exact match to `_rig_builder.py:70-71` (`0.446 * sf`, `0.482 * sf`)
    hw = 0.446 * sf * h_sc * f_w
    hh = 0.482 * sf * h_sc * f_h
    rx = hw * 0.50
    ry = hh * 0.50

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
    chin_y = float(torso_h_2d) * 0.50 + float(vis_neck)
    head_cy = chin_y + ry * max(0.85, float(chin_y_term))
    # Position cranium slightly anterior to cervical spine axis (natural human C1/atlas pivot!)
    head_cz = nk_zc + rx * 0.08

    # Eyes (matching `_rig_builder.py:134-137, 454`)
    face_mod = 0.60 * f_w + 0.40 * f_h
    sf_head = sf * 0.79 * h_sc * (0.45 + 0.55 * face_mod)
    eye_sz = float(getattr(config, "eye_size", 0.86) if config else 0.86)
    eye_sp = float(getattr(config, "eye_spacing", 1.0) if config else 1.0)
    eye_x = 0.218 * hw * eye_sp
    eye_y = head_cy - 0.040 * hh
    eye_base_r = 0.057 * sf_head * eye_sz
    eye_open_rx = eye_base_r * 1.16
    eye_open_ry = eye_base_r * 0.84
    eye_r = max(eye_open_rx * 1.18, rx * 0.215 * (0.75 + 0.25 * eye_sz))
    eye_tilt = float(getattr(config, "eye_tilt", 0.0) if config else 0.0)
    eye_tilt_rad = max(-0.35, min(0.35, eye_tilt)) * 0.45

    sin_pe = min(0.75, eye_x / max(1e-4, rx))
    cos_pe = math.sqrt(max(0.1, 1.0 - sin_pe * sin_pe))
    z_face_eye = head_cz + rx * 0.90 * cos_pe
    eye_cz = z_face_eye - eye_r * 0.56

    # Nose
    nose_len = float(getattr(config, "nose_length", 1.0) if config else 1.0)
    nose_sc = float(getattr(config, "nose_scale", 1.0) if config else 1.0)
    nose_w_mul = float(getattr(config, "nose_width", 1.0) if config else 1.0)
    nose_style = str(getattr(config, "nose_style", "sculpted") if config else "sculpted").lower()
    nose_drop = (0.148 if nose_style == "button" else 0.168) * hh * nose_len
    nose_tip_y = head_cy - nose_drop
    nose_protrude = (0.135 if nose_style == "button" else 0.178) * rx * nose_sc
    nose_tip_z = head_cz + rx * 0.91 + nose_protrude
    nose_w = 0.095 * hw * nose_w_mul

    # Mouth (matching `_rig_builder.py:436`)
    m_y_off = float(getattr(config, "mouth_y_offset", 0.0) if config else 0.0)
    m_w_mul = max(0.75, min(1.30, float(getattr(config, "mouth_width", 1.0) if config else 1.0)))
    lip_full = max(0.65, min(1.45, float(getattr(config, "lip_fullness", 1.0) if config else 1.0)))
    mouth_y = head_cy - hh * (0.315 + m_y_off)
    mouth_half_w = 0.152 * hw * m_w_mul

    # Ears (matching `_prim_face.py:389-402`)
    ear_w = hw * 0.135
    ear_h = hh * 0.255
    hinge_ref_y = eye_y + hh * 0.05
    ear_y = (hinge_ref_y + ear_h * EAR_CREST_RATIO) - ear_h * 0.50
    ear_z = head_cz - rx * 0.10

    # Eyebrows (matching `_rig_builder.py:145-153`)
    prof = get_eyebrow_profile(config) if config is not None else {"width_factor": 1.0, "height_factor": 1.0}
    brow_sp = float(getattr(config, "brow_spacing", 1.0) if config else 1.0)
    brow_y_off = float(getattr(config, "brow_y_offset", 0.0) if config else 0.0)
    brow_arch = float(getattr(config, "brow_arch", 0.35) if config else 0.35)
    brow_th = float(getattr(config, "brow_thickness", 1.0) if config else 1.0)
    brow_w = 0.145 * sf_head * float(prof.get("width_factor", 1.0))
    brow_h = 0.032 * sf_head * float(prof.get("height_factor", 1.0)) * brow_th
    brow_x = eye_x * brow_sp
    brow_y = eye_y + eye_open_ry * 1.92 - brow_y_off * hh

    return HeadLandmarkSpecs(
        head_w=hw, head_h=hh, rx=rx, ry=ry,
        head_cy=head_cy, head_cz=head_cz, chin_y=chin_y,
        neck_top_y=float(neck_top_y), neck_base_y=float(neck_base_y),
        neck_rx=float(nk_r_x), neck_rz=float(nk_r_z), neck_zc=float(nk_zc),
        eye_x=eye_x, eye_y=eye_y, eye_cz=eye_cz, eye_r=eye_r,
        eye_open_rx=eye_open_rx, eye_open_ry=eye_open_ry, eye_tilt_rad=eye_tilt_rad,
        nose_tip_y=nose_tip_y, nose_tip_z=nose_tip_z, nose_w=nose_w,
        mouth_y=mouth_y, mouth_half_w=mouth_half_w, lip_full=lip_full,
        ear_y=ear_y, ear_z=ear_z, ear_h=ear_h, ear_w=ear_w,
        brow_y=brow_y, brow_x=brow_x, brow_w=brow_w, brow_h=brow_h, brow_arch=brow_arch,
    )


def _eval_craniofacial_surface(
    phi: float,
    v_lat: float,
    sp: HeadLandmarkSpecs,
    config: Any,
) -> Tuple[float, float, float, float]:
    """
    Evaluates a single point `(x, y, z, ao)` on the sculpted stylized 3D head surface.

    Parameters
    ----------
    phi : azimuth in `[-pi, +pi]` (`0` = front center `+Z`, `+pi/2` = right ear `+X`, `±pi` = back `-Z`).
    v_lat : normalized vertical latitude in `[-1.0, +1.0]` (`-1.0` = chin/submental pole, `+1.0` = crown).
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
    sin_p = math.sin(psi)   # +1 at crown, -1 at chin
    cos_p = math.cos(psi)   # 0 at poles, +1 at equator
    sin_phi = math.sin(phi)
    cos_phi = math.cos(phi)

    st_dn = -sin_p
    w_mod, y_term_dn = _eval_face_shape_mod(
        shape_name, st_dn, cos_p,
        jaw_width=jaw_w, chin_length=chin_l, cheek_fullness=cheek_f,
        forehead_height=fore_h, jaw_angle=jaw_a,
    )

    x_rad = sp.rx * cos_p * w_mod
    y = sp.head_cy - sp.ry * y_term_dn

    back_w = max(0.0, -cos_phi)
    front_w = max(0.0, cos_phi)

    z_rad_front = sp.rx * (0.935 - 0.055 * (max(0.0, st_dn) ** 1.6)) * (0.65 + 0.35 * w_mod)
    occ_bulge = 1.06 + 0.06 * _gauss(sin_p - 0.16, 0.42)
    nape_taper = 1.0 - 0.34 * (_smoothstep(0.05, 0.92, st_dn) ** 1.35)
    z_rad_back = sp.rx * occ_bulge * nape_taper
    if front_w + back_w > 1e-6:
        z_rad = (z_rad_front * front_w + z_rad_back * back_w) / (front_w + back_w)
    else:
        z_rad = 0.5 * (z_rad_front + z_rad_back)

    if back_w > 0.0 and st_dn > 0.05:
        x_rad *= 1.0 - 0.24 * (back_w ** 1.4) * (_smoothstep(0.05, 0.95, st_dn) ** 1.3)

    x = x_rad * sin_phi
    z = sp.head_cz + (z_rad * cos_p) * cos_phi

    ao = 1.0
    if cos_phi > 0.05:
        f_mask = _smoothstep(0.05, 0.55, cos_phi)
        dx_f = x
        dy_f = y - sp.head_cy

        # 1. Soft stylized zygomatic cheekbones & supraorbital brow ridge
        cheek_g = _gauss(abs(dx_f) - sp.rx * 0.54, sp.rx * 0.28) * _gauss(dy_f + sp.ry * 0.22, sp.ry * 0.22)
        z += f_mask * sp.rx * 0.052 * cheek_f * cheek_g

        brow_ridge = _gauss(dy_f - (sp.brow_y - sp.head_cy), sp.ry * 0.11) * _gauss(abs(dx_f) - sp.eye_x * 0.85, sp.rx * 0.34)
        z += f_mask * sp.rx * 0.036 * brow_ridge

        # 2. Recessed 3D Eye Sockets & Sculpted Eyelid Rims (L & R)
        ct_e = math.cos(sp.eye_tilt_rad)
        st_e = math.sin(sp.eye_tilt_rad)
        for sgn_e in (-1.0, 1.0):
            ex_c = sgn_e * sp.eye_x
            ex_d = dx_f - ex_c
            ey_d = y - sp.eye_y
            lx_e = (ex_d * sgn_e) * ct_e + ey_d * st_e
            ly_e = -(ex_d * sgn_e) * st_e + ey_d * ct_e

            r_orb = math.hypot(ex_d / max(1e-4, sp.eye_open_rx * 1.85), (ey_d - sp.eye_open_ry * 0.10) / max(1e-4, sp.eye_open_ry * 1.95))
            orb_dip = math.exp(-0.5 * r_orb * r_orb)
            z -= f_mask * sp.rx * 0.115 * orb_dip
            ao -= 0.06 * orb_dip * f_mask

            u_ap = lx_e / max(1e-4, sp.eye_open_rx * 1.06)
            almond_h = max(0.22, 1.0 - 0.58 * min(1.0, u_ap * u_ap))
            v_ap = ly_e / max(1e-4, sp.eye_open_ry * 1.04 * almond_h)
            r_ap = math.hypot(u_ap, v_ap)

            if r_ap < 1.95:
                # Smooth C2 recessed socket (strictly monotonic radial gradient -> 0 diagonal bowties!)
                w_open = 1.0 - _smoothstep(0.45, 1.26, r_ap)
                if w_open > 1e-4:
                    z_back_socket = sp.eye_cz + sp.eye_r * 0.06
                    z = z * (1.0 - w_open) + min(z, z_back_socket) * w_open
                    ao -= 0.16 * w_open
                # Gentle rounded eyelid cushion around the orbital aperture (`r_ap ~ 1.30`)
                w_lid = _gauss(r_ap - 1.32, 0.34)
                if w_lid > 1e-4:
                    lid_lift = sp.rx * (0.044 if ly_e >= 0.0 else 0.028)
                    z += f_mask * lid_lift * w_lid
                # Delicate supratarsal upper eyelid crease (`ly_e > 0`, `r_ap ~ 1.62`)
                if ly_e > 0.0:
                    w_cr = _gauss(r_ap - 1.62, 0.18) * _smoothstep(0.15, 0.55, ly_e / max(1e-4, sp.eye_open_ry))
                    z -= f_mask * sp.rx * 0.018 * w_cr
                    ao -= 0.045 * w_cr

        # 3. Sculpted Stylized 3D Nose (bridge -> rounded tip -> alar wings -> subtle nostril recesses)
        y_nasion = sp.eye_y + sp.ry * 0.06
        y_ntip = sp.nose_tip_y
        nose_h = max(1e-4, y_nasion - y_ntip)
        t_br = (y_nasion - y) / nose_h
        if -0.25 < t_br < 1.45 and abs(dx_f) < sp.nose_w * 2.2:
            t_cl = max(0.0, min(1.0, t_br))
            br_w = sp.nose_w * (0.44 + 0.34 * (t_cl ** 1.25))
            w_br_y = _smoothstep(-0.20, 0.18, t_br) * (1.0 - _smoothstep(0.88, 1.22, t_br))
            w_br_x = _gauss(dx_f, br_w)
            br_prof = (0.35 + 0.65 * (t_cl ** 0.85)) * w_br_y * w_br_x
            protrude_base = (0.132 if nose_style == "button" else 0.172) * sp.rx * nose_sc
            z += f_mask * protrude_base * br_prof

            tip_sig_x = sp.nose_w * (0.58 if nose_style == "button" else 0.52)
            tip_sig_y = nose_h * (0.28 if nose_style == "button" else 0.25)
            w_tip = _gauss(dx_f, tip_sig_x) * _gauss(y - y_ntip, tip_sig_y)
            z += f_mask * protrude_base * 0.52 * w_tip

            ala_x = sp.nose_w * 0.62 * nose_w_mul
            ala_y = y_ntip - nose_h * 0.06
            w_ala = _gauss(abs(dx_f) - ala_x, sp.nose_w * 0.30) * _gauss(y - ala_y, nose_h * 0.19)
            z += f_mask * protrude_base * 0.36 * w_ala

            nos_x = sp.nose_w * 0.36 * nose_w_mul
            nos_y = y_ntip - nose_h * 0.15
            w_nos = _gauss(abs(dx_f) - nos_x, sp.nose_w * 0.16) * _gauss(y - nos_y, nose_h * 0.10)
            z -= f_mask * sp.rx * 0.032 * w_nos
            ao -= 0.14 * w_nos

        # 4. Philtrum, Sculpted 3D Cupid's-Bow Lips, Lip Parting Line, & Chin Eminence
        dy_m = y - sp.mouth_y
        u_m = dx_f / max(1e-4, sp.mouth_half_w)
        if abs(u_m) < 1.65 and abs(dy_m) < sp.ry * 0.42:
            y_phil = 0.5 * (y_ntip - nose_h * 0.14 + sp.mouth_y + sp.ry * 0.09)
            w_phil = _gauss(dx_f, sp.mouth_half_w * 0.19) * _gauss(y - y_phil, sp.ry * 0.09)
            z -= f_mask * sp.rx * 0.020 * w_phil

            u_m_cl = max(-1.2, min(1.2, u_m))
            part_y = sp.mouth_y + sp.ry * 0.016 * (u_m_cl * u_m_cl)
            d_part = y - part_y
            env_m = max(0.0, 1.0 - (u_m * u_m) * 0.78) ** 1.25
            lip_h_up = sp.ry * 0.072 * sp.lip_full * (0.45 + 0.55 * env_m)
            lip_h_lo = sp.ry * 0.088 * sp.lip_full * (0.42 + 0.58 * env_m)

            cupid = 1.0 + 0.18 * _gauss(abs(u_m) - 0.24, 0.20) - 0.14 * _gauss(u_m, 0.12)
            w_up = _gauss(d_part - lip_h_up * 0.52 * cupid, max(0.35, lip_h_up * 0.52)) * env_m
            z += f_mask * sp.rx * 0.058 * sp.lip_full * w_up

            w_lo = _gauss(d_part + lip_h_lo * 0.54, max(0.35, lip_h_lo * 0.54)) * env_m
            z += f_mask * sp.rx * 0.068 * sp.lip_full * w_lo

            w_line = _gauss(d_part, max(0.28, sp.ry * 0.022)) * (env_m ** 0.7)
            z -= f_mask * sp.rx * 0.032 * w_line
            ao -= 0.15 * w_line
            w_comm = _gauss(abs(u_m) - 0.96, 0.16) * _gauss(d_part, sp.ry * 0.045)
            z -= f_mask * sp.rx * 0.022 * w_comm
            ao -= 0.08 * w_comm

            w_ment = _gauss(d_part + lip_h_lo * 1.48, sp.ry * 0.065) * _gauss(u_m, 0.58)
            z -= f_mask * sp.rx * 0.030 * w_ment
            ao -= 0.05 * w_ment

        w_chin = _gauss(dx_f, sp.rx * 0.34) * _gauss(y - (sp.chin_y + sp.ry * 0.11), sp.ry * 0.12)
        z += f_mask * sp.rx * 0.042 * w_chin

    return x, y, z, max(0.72, min(1.0, ao))


def _add_sculpted_3d_ear(
    builder: _QuadCageBuilder,
    sp: HeadLandmarkSpecs,
    is_left: bool,
    w_head: Dict[int, float],
    uv_center: Tuple[float, float],
    uv_rad: float,
) -> None:
    """
    Appends a closed, watertight sculpted 3D anatomical ear (helix rim, recessed concha bowl,
    rounded earlobe) anchored cleanly into the temporal skull on `L (-X)` or `R (+X)`.
    """
    sx = -1.0 if is_left else 1.0
    x_root = sx * (sp.rx * 0.89)
    y_c = sp.ear_y
    z_c = sp.ear_z
    eh = sp.ear_h
    ew = sp.ear_w

    yaw_e = math.radians(18.0) * sx
    cy_e = math.cos(yaw_e)
    pitch_e = math.radians(-7.0)
    cp_e, sp_e = math.cos(pitch_e), math.sin(pitch_e)

    def _ear_pt(out_u: float, up_v: float, fwd_w: float) -> Tuple[float, float, float]:
        u_p = up_v * cp_e - fwd_w * sp_e
        w_p = up_v * sp_e + fwd_w * cp_e
        dx = sx * (out_u * cy_e)
        dz = w_p - out_u * math.sin(math.radians(24.0))
        return (x_root + dx, y_c + u_p, z_c + dz)

    n_ang = 12
    profile_2d: List[Tuple[float, float]] = []
    for k in range(n_ang):
        ang = 2.0 * math.pi * k / float(n_ang)
        ca, sa = math.cos(ang), math.sin(ang)
        lobe_taper = 0.78 if sa < 0.0 else 1.00
        fwd_loc = ca * (eh * 0.34 * lobe_taper) - 0.08 * eh * (1.0 - sa * sa)
        up_loc = sa * (eh * 0.50)
        profile_2d.append((up_loc, fwd_loc))

    ear_rings_spec = (
        (0.00, 0.74, 0.86),
        (0.52, 0.94, 0.96),
        (1.00, 1.00, 1.00),
        (0.76, 0.74, 0.94),
        (0.36, 0.44, 0.80),
    )
    rings_e: List[List[int]] = []
    for out_f, sc_2d, ao_e in ear_rings_spec:
        r_ids: List[int] = []
        for k, (up_l, fwd_l) in enumerate(profile_2d):
            ang = 2.0 * math.pi * k / float(n_ang)
            ant_tuck = 1.0 - 0.58 * max(0.0, math.cos(ang))
            out_u = ew * 1.15 * out_f * (0.35 + 0.65 * ant_tuck)
            pt = _ear_pt(out_u, up_l * sc_2d, fwd_l * sc_2d)
            r_ids.append(builder.add_vert(pt, dict(w_head), tether=1.0, ao=ao_e))
        rings_e.append(r_ids)

    uc_e, vc_e = uv_center

    def _ear_uv(ring_idx: int, k_idx: int) -> Tuple[float, float]:
        ang = 2.0 * math.pi * k_idx / float(n_ang)
        r_n = (0.95 - 0.20 * ring_idx) * uv_rad
        return (uc_e + math.cos(ang) * r_n, vc_e - math.sin(ang) * r_n)

    # Connect rings with exact outward-facing CCW winding (verified via positive signed volume!)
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

    # All-quad 4x2 grid cap for both 12-gon ends (zero triangles, zero bowties!)
    perim_coords = [
        (0, 0), (1, 0), (2, 0), (3, 0), (4, 0),
        (4, 1), (4, 2),
        (3, 2), (2, 2), (1, 2), (0, 2),
        (0, 1),
    ]
    for cap_ring_i, ao_cap, flip_cap in ((0, 0.82, not is_left), (4, 0.76, is_left)):
        ring12 = rings_e[cap_ring_i]
        g_ear = [[-1] * 3 for _ in range(5)]
        for idx_p, (gi, gj) in enumerate(perim_coords):
            g_ear[gi][gj] = ring12[idx_p]
        for gi in (1, 2, 3):
            p_a = np.asarray(builder.verts[g_ear[gi][0]], dtype=np.float64)
            p_b = np.asarray(builder.verts[g_ear[gi][2]], dtype=np.float64)
            p_m = 0.5 * (p_a + p_b)
            g_ear[gi][1] = builder.add_vert((float(p_m[0]), float(p_m[1]), float(p_m[2])), dict(w_head), tether=1.0, ao=ao_cap)
        for gi in range(4):
            for gj in range(2):
                v00, v10, v11, v01 = g_ear[gi][gj], g_ear[gi + 1][gj], g_ear[gi + 1][gj + 1], g_ear[gi][gj + 1]
                q_c = (v00, v01, v11, v10) if flip_cap else (v00, v10, v11, v01)
                builder.add_quad(*q_c, zone="head_ear", uvs=[(uc_e, vc_e)] * 4, is_skin=True)


def _build_3d_eyeball_mesh(
    center: Tuple[float, float, float],
    radius: float,
    n_mer: int = 24,
    n_lat: int = 16,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Builds a closed watertight 3D eyeball sphere with optical pole along `+Z` (front cornea)
    so the circular iris/pupil/sclera UV texture maps concentrically with ZERO pole distortion!
    """
    cx, cy, cz = center
    verts: List[Tuple[float, float, float]] = []
    norms: List[Tuple[float, float, float]] = []
    uvs: List[Tuple[float, float]] = []

    # True watertight indexing: single front-pole vertex (0), rings 1..n_lat-1 (with seam dup for UV), single back-pole vertex!
    verts.append((cx, cy, cz + radius))
    norms.append((0.0, 0.0, 1.0))
    uvs.append((0.5, 0.5))

    for j in range(1, n_lat):
        alpha = math.pi * (j / float(n_lat))
        sa = math.sin(alpha)
        ca = math.cos(alpha)
        r_uv = min(0.49, (alpha / math.pi) * 0.49)
        for i in range(n_mer):
            beta = 2.0 * math.pi * (i / float(n_mer))
            cb, sb = math.cos(beta), math.sin(beta)
            nx, ny, nz = sa * cb, sa * sb, ca
            verts.append((cx + radius * nx, cy + radius * ny, cz + radius * nz))
            norms.append((nx, ny, nz))
            uvs.append((0.5 + r_uv * cb, 0.5 - r_uv * sb))

    back_pole = len(verts)
    verts.append((cx, cy, cz - radius))
    norms.append((0.0, 0.0, -1.0))
    uvs.append((0.5, 0.99))

    tris: List[Tuple[int, int, int]] = []
    # Front cap around pole 0 (outward CCW viewed from +Z)
    for i in range(n_mer):
        inxt = (i + 1) % n_mer
        tris.append((0, 1 + i, 1 + inxt))
    # Middle latitude bands
    for j in range(n_lat - 2):
        r0 = 1 + j * n_mer
        r1 = 1 + (j + 1) * n_mer
        for i in range(n_mer):
            inxt = (i + 1) % n_mer
            tris.append((r0 + i, r1 + i, r1 + inxt))
            tris.append((r0 + i, r1 + inxt, r0 + inxt))
    # Back cap around back_pole
    r_last = 1 + (n_lat - 2) * n_mer
    for i in range(n_mer):
        inxt = (i + 1) % n_mer
        tris.append((r_last + i, back_pole, r_last + inxt))

    v_arr = np.asarray(verts, dtype=np.float32)
    n_arr = np.asarray(norms, dtype=np.float32)
    uv_arr = np.asarray(uvs, dtype=np.float32)
    t_arr = np.asarray(tris, dtype=np.uint32)
    c_arr = np.ones((len(v_arr), 4), dtype=np.float32)
    return v_arr, n_arr, uv_arr, t_arr, c_arr


def _build_3d_eyebrows(
    sp: HeadLandmarkSpecs,
    config: Any,
    skin_verts: np.ndarray,
    skin_norms: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Builds watertight 3D sculpted pillow eyebrow ribbons (L & R) projected conformally onto
    the supraorbital forehead surface with guaranteed positive clearance (`> 0`).
    """
    hair_rgb = tuple(int(c) for c in getattr(config, "hair_color_rgb", (60, 40, 25))[:3]) if config else (60, 40, 25)
    brow_rgba = (
        max(0.0, min(1.0, (hair_rgb[0] * 0.86) / 255.0)),
        max(0.0, min(1.0, (hair_rgb[1] * 0.84) / 255.0)),
        max(0.0, min(1.0, (hair_rgb[2] * 0.82) / 255.0)),
        1.0,
    )
    fh_mask = (skin_verts[:, 2] > sp.head_cz) & (skin_verts[:, 1] > sp.eye_y) & (skin_verts[:, 1] < sp.head_cy + sp.ry * 0.85)
    fh_v = skin_verts[fh_mask].astype(np.float64)
    fh_n = skin_norms[fh_mask].astype(np.float64)

    all_v: List[Tuple[float, float, float]] = []
    all_t: List[Tuple[int, int, int]] = []
    all_c: List[Tuple[float, float, float, float]] = []

    n_seg = 10
    n_ring = 8
    clear_base = max(0.42, sp.rx * 0.022)
    thick_z = max(0.42, sp.brow_h * 0.36)

    for sgn in (-1.0, 1.0):
        ring_starts: List[int] = []
        for i in range(n_seg + 1):
            t = i / float(n_seg)
            x_loc = sgn * (sp.brow_x + (t - 0.48) * sp.brow_w)
            arch_h = sp.brow_h * (0.45 + 1.45 * sp.brow_arch)
            y_arch = math.sin(math.pi * (t ** 0.82)) * arch_h - 0.30 * arch_h * (t ** 2.2)
            y_loc = sp.brow_y + y_arch
            h_loc = sp.brow_h * 0.56 * (0.45 + 0.55 * math.sin(math.pi * (0.08 + 0.84 * t))) * (1.0 - 0.55 * (t ** 2.4))
            tz_loc = thick_z * (0.42 + 0.58 * math.sin(math.pi * (0.08 + 0.84 * t)))

            d2 = (fh_v[:, 0] - x_loc) ** 2 + (fh_v[:, 1] - y_loc) ** 2
            best = int(np.argmin(d2))
            p_surf = fh_v[best]
            n_surf = fh_n[best]
            n_surf = n_surf / max(1e-6, float(np.linalg.norm(n_surf)))
            # Center lifted by `clear_base + tz_loc` so even the back face (`-tz_loc`) clears forehead strictly!
            c_pt = np.array([x_loc, y_loc, p_surf[2]], dtype=np.float64) + n_surf * (clear_base + tz_loc)
            up_vec = np.array([0.0, 1.0, 0.0], dtype=np.float64)
            up_vec -= n_surf * float(np.dot(up_vec, n_surf))
            up_vec /= max(1e-6, float(np.linalg.norm(up_vec)))

            ring_starts.append(len(all_v))
            for k in range(n_ring):
                ang = 2.0 * math.pi * k / float(n_ring)
                pt = c_pt + up_vec * (math.sin(ang) * h_loc) + n_surf * (math.cos(ang) * tz_loc)
                all_v.append((float(pt[0]), float(pt[1]), float(pt[2])))
                shade = 0.88 + 0.12 * max(0.0, math.cos(ang))
                all_c.append((brow_rgba[0] * shade, brow_rgba[1] * shade, brow_rgba[2] * shade, 1.0))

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
            all_c.append(brow_rgba)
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
    """
    Builds curved 3D upper & lower ivory dental arches + dark oral backing seated cleanly
    inside the oral cavity behind the sculpted 3D lips (ready for Phase-C jaw/viseme opening).
    """
    verts: List[Tuple[float, float, float]] = []
    tris: List[Tuple[int, int, int]] = []
    cols: List[Tuple[float, float, float, float]] = []

    z_mouth_back = sp.head_cz + sp.rx * 0.62
    r_arch = sp.mouth_half_w * 0.96

    def _add_arch_strip(y_top: float, y_bot: float, rad_x: float, rad_z: float, col: Tuple[float, float, float, float]) -> None:
        base = len(verts)
        n_s = 12
        for i in range(n_s + 1):
            ang = math.radians(-68.0 + 136.0 * (i / float(n_s)))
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
    _add_arch_strip(sp.mouth_y + sp.ry * 0.055, sp.mouth_y + sp.ry * 0.005, r_arch * 0.92, sp.rx * 0.14, ivory)
    _add_arch_strip(sp.mouth_y - sp.ry * 0.008, sp.mouth_y - sp.ry * 0.055, r_arch * 0.86, sp.rx * 0.12, ivory)

    cav_col = (0.20, 0.07, 0.08, 1.0)
    _add_arch_strip(sp.mouth_y + sp.ry * 0.09, sp.mouth_y - sp.ry * 0.09, r_arch * 1.02, sp.rx * 0.04, cav_col)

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
    Constructs a closed watertight stylized 3D anatomical head assembly docked seamlessly onto
    `body` (`BareBodyData`), including sculpted skin + ears, glossy 3D eyeballs, conformal 3D
    eyebrows, and inner oral dental cavity.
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

    n_mer = 48
    phi_vals: List[float] = []
    for i in range(n_mer):
        u_m = i / float(n_mer)
        s_m = (u_m - 0.5) * 2.0
        phi_i = math.pi * (0.62 * s_m + 0.38 * (s_m ** 3))
        phi_vals.append(phi_i)

    face_lats = np.concatenate([
        np.linspace(-0.93, -0.52, 8, endpoint=False),
        np.linspace(-0.52, -0.18, 9, endpoint=False),
        np.linspace(-0.18, +0.20, 10, endpoint=False),
        np.linspace(+0.20, +0.94, 7),
    ])

    # Strictly monotonic cervical-to-submental docking rings (`y_dock0 < y_dock1 < y_dock2 < face_rings[0]`)
    # tucked cleanly into `BareBodyData`'s neck column (zero submental fold inversion!)
    neck_rings: List[List[int]] = []
    y_dock0 = min(sp.neck_base_y, sp.chin_y - sp.ry * 0.14)
    y_dock2 = sp.chin_y - sp.ry * 0.015
    y_dock1 = 0.50 * (y_dock0 + y_dock2)
    for y_dk, rx_m, rz_m, zc_m, w_h_dk, ao_dk in (
        (y_dock0, sp.neck_rx * 0.995, sp.neck_rz * 0.990, sp.neck_zc, 0.08, 0.94),
        (y_dock1, sp.neck_rx * 1.020, sp.neck_rz * 1.020, sp.neck_zc + sp.rx * 0.018, 0.42, 0.90),
        (y_dock2, sp.neck_rx * 1.120, sp.neck_rz * 1.150, sp.neck_zc + sp.rx * 0.050, 0.78, 0.85),
    ):
        w_dk = {b_neck: 1.0 - w_h_dk, b_head: w_h_dk}
        r_ids: List[int] = []
        for phi_i in phi_vals:
            px = rx_m * math.sin(phi_i)
            pz = zc_m + rz_m * math.cos(phi_i)
            r_ids.append(builder.add_vert((px, y_dk, pz), w_dk, tether=1.0, ao=ao_dk))
        neck_rings.append(r_ids)

    face_rings: List[List[int]] = []
    for v_lat in face_lats:
        r_ids = []
        w_nk_f = 0.14 * (1.0 - _smoothstep(-0.96, -0.76, float(v_lat)))
        w_f = {b_head: 1.0 - w_nk_f, b_neck: w_nk_f} if w_nk_f > 1e-3 else dict(w_head)
        for phi_i in phi_vals:
            px, py, pz, ao_v = _eval_craniofacial_surface(phi_i, float(v_lat), sp, config)
            r_ids.append(builder.add_vert((px, py, pz), w_f, tether=1.0, ao=ao_v))
        face_rings.append(r_ids)

    all_rings = neck_rings + face_rings
    n_rings = len(all_rings)

    def _head_uv(r_idx: int, m_idx: int) -> Tuple[float, float]:
        phi_i = phi_vals[m_idx % n_mer]
        u_raw = 0.5 + (phi_i / (2.0 * math.pi))
        u = 0.04 + 0.92 * max(0.0, min(1.0, u_raw))
        if r_idx < len(neck_rings):
            v = 0.88 + 0.06 * (1.0 - r_idx / max(1.0, float(len(neck_rings))))
        else:
            v_lat_i = float(face_lats[r_idx - len(neck_rings)])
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

    def _cap_48gon(ring48: Sequence[int], w_cap: Dict[int, float], upward: bool, uv_c: Tuple[float, float], ao_c: float) -> None:
        g_sz = 13
        grid = [[-1] * g_sz for _ in range(g_sz)]
        perim: List[Tuple[int, int]] = []
        for k in range(12):
            perim.append((k, 0))
        for k in range(12):
            perim.append((12, k))
        for k in range(12):
            perim.append((12 - k, 12))
        for k in range(12):
            perim.append((0, 12 - k))
        for idx_p, (gi, gj) in enumerate(perim):
            grid[gi][gj] = ring48[idx_p]

        def _pt(vid: int) -> np.ndarray:
            return np.asarray(builder.verts[vid], dtype=np.float64)

        p00, p10, p01, p11 = _pt(grid[0][0]), _pt(grid[12][0]), _pt(grid[0][12]), _pt(grid[12][12])
        for gi in range(1, 12):
            u_g = gi / 12.0
            pu0, pu1 = _pt(grid[gi][0]), _pt(grid[gi][12])
            for gj in range(1, 12):
                v_g = gj / 12.0
                p0v, p1v = _pt(grid[0][gj]), _pt(grid[12][gj])
                p_c = (
                    (1.0 - v_g) * pu0 + v_g * pu1
                    + (1.0 - u_g) * p0v + u_g * p1v
                    - (1.0 - u_g) * (1.0 - v_g) * p00
                    - u_g * (1.0 - v_g) * p10
                    - (1.0 - u_g) * v_g * p01
                    - u_g * v_g * p11
                )
                if upward:
                    r_n = math.hypot((u_g - 0.5) * 2.0, (v_g - 0.5) * 2.0)
                    p_c[1] += max(0.0, 1.0 - r_n * r_n) * (sp.ry * 0.045)
                grid[gi][gj] = builder.add_vert((float(p_c[0]), float(p_c[1]), float(p_c[2])), dict(w_cap), tether=1.0, ao=ao_c)

        for gi in range(12):
            for gj in range(12):
                v00, v10, v11, v01 = grid[gi][gj], grid[gi + 1][gj], grid[gi + 1][gj + 1], grid[gi][gj + 1]
                q = (v00, v10, v11, v01) if upward else (v00, v01, v11, v10)
                builder.add_quad(*q, zone="head_skin", uvs=[uv_c] * 4, is_skin=True)

    _cap_48gon(all_rings[0], {b_neck: 1.0}, upward=False, uv_c=(0.50, 0.94), ao_c=0.90)
    _cap_48gon(all_rings[-1], w_head, upward=True, uv_c=(0.50, 0.05), ao_c=1.00)

    _add_sculpted_3d_ear(builder, sp, is_left=True, w_head=w_head, uv_center=(0.14, 0.945), uv_rad=0.045)
    _add_sculpted_3d_ear(builder, sp, is_left=False, w_head=w_head, uv_center=(0.86, 0.945), uv_rad=0.045)

    skin_mesh = _compile_quad_manifold_data(builder, rest, subdiv_levels=subdiv_levels, smooth_interior_uvs=False)

    eye_ctr_l = (-sp.eye_x, sp.eye_y, sp.eye_cz)
    eye_ctr_r = (+sp.eye_x, sp.eye_y, sp.eye_cz)
    ev_l, en_l, euv_l, et_l, ec_l = _build_3d_eyeball_mesh(eye_ctr_l, sp.eye_r)
    ev_r, en_r, euv_r, et_r, ec_r = _build_3d_eyeball_mesh(eye_ctr_r, sp.eye_r)

    bv, bn, bt, bc = _build_3d_eyebrows(sp, config, skin_mesh.sim_verts, skin_mesh.sim_normals)
    mv, mn, mt, mc = _build_3d_mouth_interior(sp)

    return Head3DData(
        specs=sp,
        skin_mesh=skin_mesh,
        eye_verts_l=ev_l, eye_norms_l=en_l, eye_uvs_l=euv_l, eye_tris_l=et_l, eye_colors_l=ec_l,
        eye_verts_r=ev_r, eye_norms_r=en_r, eye_uvs_r=euv_r, eye_tris_r=et_r, eye_colors_r=ec_r,
        eye_center_l=np.asarray(eye_ctr_l, dtype=np.float32),
        eye_center_r=np.asarray(eye_ctr_r, dtype=np.float32),
        brow_verts=bv, brow_norms=bn, brow_tris=bt, brow_colors=bc,
        mouth_verts=mv, mouth_norms=mn, mouth_tris=mt, mouth_colors=mc,
        head_rest_anchor=rest.bone_heads[b_head].astype(np.float32).copy(),
        neck_rest_anchor=rest.bone_heads[b_neck].astype(np.float32).copy(),
    )


def draw_head_3d_atlas(atlas: Surface, head: Head3DData, cfg: Any) -> None:
    """Bakes studio-grade stylized face skin albedo onto a 1024x1024 UV atlas."""
    canvas = atlas.canvas
    S = float(_HEAD_ATLAS_SIZE)
    skin_rgb = cfg.get_skin() if (cfg and hasattr(cfg, "get_skin")) else (245, 212, 182)
    neck_rgb = cfg.get_neck_color() if (cfg and hasattr(cfg, "get_neck_color")) else shade_rgb(skin_rgb, 0.94)
    sp = head.specs

    canvas.clear(skia.ColorSetARGB(255, *skin_rgb[:3]))

    neck_grad = skia.GradientShader.MakeLinear(
        points=[skia.Point(0.0, 0.84 * S), skia.Point(0.0, 0.96 * S)],
        colors=[skia.ColorSetARGB(0, *neck_rgb[:3]), skia.ColorSetARGB(140, *neck_rgb[:3])],
        positions=[0.0, 1.0],
    )
    canvas.drawRect(skia.Rect(0.0, 0.84 * S, S, S), skia.Paint(Shader=neck_grad, AntiAlias=True))

    def _face_xy_to_uv_px(x_w: float, y_w: float) -> Tuple[float, float]:
        sin_ph = max(-0.96, min(0.96, x_w / max(1e-4, sp.rx)))
        phi = math.asin(sin_ph)
        sin_ps = max(-0.98, min(0.98, (y_w - sp.head_cy) / max(1e-4, sp.ry)))
        v_lat = math.asin(sin_ps) / (0.5 * math.pi)
        u_n = 0.04 + 0.92 * (0.5 + phi / (2.0 * math.pi))
        v_n = 0.06 + 0.82 * (0.5 * (1.0 - v_lat))
        return u_n * S, v_n * S

    blush_int = float(getattr(cfg, "blush_intensity", 0.0) if cfg else 0.0)
    blush_raw = getattr(cfg, "blush_color", None) if cfg else None
    blush_rgb = (
        (clamp_u8(blush_raw[0]), clamp_u8(blush_raw[1]), clamp_u8(blush_raw[2]))
        if blush_raw is not None
        else (min(255, int(skin_rgb[0] * 0.98 + 24)), max(0, int(skin_rgb[1] * 0.72)), max(0, int(skin_rgb[2] * 0.68)))
    )
    blush_a = int(round((28 + 56 * max(0.0, min(1.0, blush_int)))))
    for sgn in (-1.0, 1.0):
        bx, by = _face_xy_to_uv_px(sgn * sp.rx * 0.52, sp.head_cy - sp.ry * 0.22)
        br = S * 0.068
        bg = skia.GradientShader.MakeRadial(
            center=skia.Point(bx, by), radius=br,
            colors=[skia.ColorSetARGB(blush_a, *blush_rgb), skia.ColorSetARGB(0, *blush_rgb)],
            positions=[0.0, 1.0],
        )
        canvas.drawCircle(bx, by, br, skia.Paint(Shader=bg, AntiAlias=True))

    nx, ny = _face_xy_to_uv_px(0.0, sp.nose_tip_y)
    nr_warm = S * 0.028
    ng = skia.GradientShader.MakeRadial(
        center=skia.Point(nx, ny), radius=nr_warm,
        colors=[skia.ColorSetARGB(26, *blush_rgb), skia.ColorSetARGB(0, *blush_rgb)],
        positions=[0.0, 1.0],
    )
    canvas.drawCircle(nx, ny, nr_warm, skia.Paint(Shader=ng, AntiAlias=True))

    nos_sh = shade_rgb(skin_rgb, 0.52)
    for sgn in (-1.0, 1.0):
        nsx, nsy = _face_xy_to_uv_px(sgn * sp.nose_w * 0.36, sp.nose_tip_y - sp.ry * 0.045)
        canvas.drawOval(
            skia.Rect.MakeXYWH(nsx - S * 0.006, nsy - S * 0.0035, S * 0.012, S * 0.007),
            skia.Paint(Color=skia.ColorSetARGB(120, *nos_sh), MaskFilter=skia.MaskFilter.MakeBlur(skia.kNormal_BlurStyle, 2.2), AntiAlias=True),
        )

    lash_w = float(getattr(cfg, "lash_weight", 0.0) if cfg else 0.0)
    eliner = float(getattr(cfg, "eyeliner_intensity", 0.0) if cfg else 0.0)
    lash_alpha = int(round(170 + 75 * max(lash_w, eliner)))
    lash_sw = max(2.4, S * (0.0042 + 0.0028 * max(lash_w, eliner)))
    for sgn in (-1.0, 1.0):
        e_pts_up: List[Tuple[float, float]] = []
        e_pts_lo: List[Tuple[float, float]] = []
        for k in range(17):
            u_e = -1.0 + 2.0 * (k / 16.0)
            almond = max(0.0, 1.0 - 0.58 * u_e * u_e)
            ey_arc = math.sqrt(max(0.0, 1.0 - u_e * u_e)) * sp.eye_open_ry * 1.06 * almond
            x_e = sgn * sp.eye_x + u_e * sp.eye_open_rx * 1.08
            e_pts_up.append(_face_xy_to_uv_px(x_e, sp.eye_y + ey_arc))
            e_pts_lo.append(_face_xy_to_uv_px(x_e, sp.eye_y - ey_arc))
        p_up = skia.Path()
        p_up.moveTo(*e_pts_up[0])
        for pt in e_pts_up[1:]:
            p_up.lineTo(*pt)
        canvas.drawPath(
            p_up,
            skia.Paint(
                Color=skia.ColorSetARGB(lash_alpha, 28, 22, 20),
                Style=skia.Paint.kStroke_Style,
                StrokeWidth=lash_sw,
                StrokeCap=skia.Paint.kRound_Cap,
                MaskFilter=skia.MaskFilter.MakeBlur(skia.kNormal_BlurStyle, 1.0),
                AntiAlias=True,
            ),
        )
        p_lo = skia.Path()
        p_lo.moveTo(*e_pts_lo[0])
        for pt in e_pts_lo[1:]:
            p_lo.lineTo(*pt)
        lo_c = shade_rgb(skin_rgb, 0.72)
        canvas.drawPath(
            p_lo,
            skia.Paint(
                Color=skia.ColorSetARGB(95, *lo_c),
                Style=skia.Paint.kStroke_Style,
                StrokeWidth=lash_sw * 0.55,
                StrokeCap=skia.Paint.kRound_Cap,
                AntiAlias=True,
            ),
        )

    up_lip_rgb, part_rgb, lo_lip_rgb = _lip_palette((180, 95, 92), cfg)
    n_lip = 24
    up_top: List[Tuple[float, float]] = []
    mid_ln: List[Tuple[float, float]] = []
    lo_bot: List[Tuple[float, float]] = []
    for k in range(n_lip + 1):
        u_m = -1.0 + 2.0 * (k / float(n_lip))
        env = max(0.0, 1.0 - (u_m * u_m) * 0.86) ** 1.15
        cupid = 1.0 + 0.20 * _gauss(abs(u_m) - 0.24, 0.20) - 0.16 * _gauss(u_m, 0.12)
        xw = u_m * sp.mouth_half_w
        y_mid = sp.mouth_y + sp.ry * 0.016 * (u_m * u_m)
        y_up = y_mid + sp.ry * 0.078 * sp.lip_full * env * cupid
        y_lo = y_mid - sp.ry * 0.094 * sp.lip_full * env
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
            Color=skia.ColorSetARGB(225, *up_lip_rgb),
            MaskFilter=skia.MaskFilter.MakeBlur(skia.kNormal_BlurStyle, 1.4),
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
            Color=skia.ColorSetARGB(215, *lo_lip_rgb),
            MaskFilter=skia.MaskFilter.MakeBlur(skia.kNormal_BlurStyle, 1.4),
            AntiAlias=True,
        ),
    )

    p_part = skia.Path()
    p_part.moveTo(*mid_ln[0])
    for pt in mid_ln[1:]:
        p_part.lineTo(*pt)
    canvas.drawPath(
        p_part,
        skia.Paint(
            Color=skia.ColorSetARGB(175, *part_rgb),
            Style=skia.Paint.kStroke_Style,
            StrokeWidth=max(1.8, S * 0.0028),
            StrokeCap=skia.Paint.kRound_Cap,
            AntiAlias=True,
        ),
    )

    ear_concha = shade_rgb(skin_rgb, 0.80)
    for ux_e in (0.14 * S, 0.86 * S):
        uy_e = 0.945 * S
        er_e = 0.036 * S
        eg = skia.GradientShader.MakeRadial(
            center=skia.Point(ux_e, uy_e), radius=er_e,
            colors=[skia.ColorSetARGB(110, *ear_concha), skia.ColorSetARGB(0, *ear_concha)],
            positions=[0.0, 1.0],
        )
        canvas.drawCircle(ux_e, uy_e, er_e, skia.Paint(Shader=eg, AntiAlias=True))


def draw_eyeball_3d_atlas(atlas: Surface, cfg: Any) -> None:
    """Bakes a crisp 512x512 optical-pole 3D eyeball texture (sclera, limbal ring, radial iris, pupil, catchlights)."""
    canvas = atlas.canvas
    S = float(_EYE_ATLAS_SIZE)
    cx = cy = 0.5 * S

    scl_grad = skia.GradientShader.MakeRadial(
        center=skia.Point(cx, cy), radius=0.49 * S,
        colors=[
            skia.ColorSetARGB(255, 252, 253, 255),
            skia.ColorSetARGB(255, 246, 245, 246),
            skia.ColorSetARGB(255, 224, 212, 208),
        ],
        positions=[0.0, 0.58, 1.0],
    )
    canvas.drawRect(skia.Rect(0.0, 0.0, S, S), skia.Paint(Shader=scl_grad, AntiAlias=True))

    raw_ec = getattr(cfg, "eye_color", None) if cfg else None
    iris_rgb = (
        (clamp_u8(raw_ec[0]), clamp_u8(raw_ec[1]), clamp_u8(raw_ec[2]))
        if raw_ec is not None else (76, 52, 36)
    )
    iris_hi = (min(255, int(iris_rgb[0] * 1.48 + 26)), min(255, int(iris_rgb[1] * 1.48 + 24)), min(255, int(iris_rgb[2] * 1.48 + 20)))
    iris_dark = shade_rgb(iris_rgb, 0.44)
    p_mul = max(0.70, min(1.35, float(getattr(cfg, "pupil_size", 1.0) if cfg else 1.0)))

    r_iris = 0.145 * S
    r_pupil = r_iris * 0.48 * p_mul

    ir_grad = skia.GradientShader.MakeRadial(
        center=skia.Point(cx, cy), radius=r_iris * 1.05,
        colors=[
            skia.ColorSetARGB(255, *iris_rgb),
            skia.ColorSetARGB(255, *iris_hi),
            skia.ColorSetARGB(255, *iris_rgb),
            skia.ColorSetARGB(255, *iris_dark),
        ],
        positions=[0.0, 0.52, 0.82, 1.0],
    )
    canvas.drawCircle(cx, cy, r_iris, skia.Paint(Shader=ir_grad, AntiAlias=True))

    fib_p = skia.Paint(Color=skia.ColorSetARGB(46, *iris_hi), Style=skia.Paint.kStroke_Style, StrokeWidth=1.4, AntiAlias=True)
    for k in range(32):
        ang = 2.0 * math.pi * k / 32.0
        ca, sa = math.cos(ang), math.sin(ang)
        canvas.drawLine(cx + ca * r_pupil * 1.05, cy + sa * r_pupil * 1.05, cx + ca * r_iris * 0.86, cy + sa * r_iris * 0.86, fib_p)

    bounce_g = skia.GradientShader.MakeRadial(
        center=skia.Point(cx, cy + r_iris * 0.36), radius=r_iris * 0.56,
        colors=[skia.ColorSetARGB(88, *iris_hi), skia.ColorSetARGB(0, *iris_hi)],
        positions=[0.0, 1.0],
    )
    canvas.drawCircle(cx, cy + r_iris * 0.36, r_iris * 0.56, skia.Paint(Shader=bounce_g, AntiAlias=True))

    canvas.drawCircle(cx, cy, r_pupil, skia.Paint(Color=skia.ColorSetARGB(255, 12, 14, 18), AntiAlias=True))
    canvas.drawCircle(cx - r_iris * 0.28, cy - r_iris * 0.30, r_iris * 0.16, skia.Paint(Color=skia.ColorSetARGB(245, 255, 255, 255), AntiAlias=True))
    canvas.drawCircle(cx + r_iris * 0.26, cy + r_iris * 0.28, r_iris * 0.065, skia.Paint(Color=skia.ColorSetARGB(170, 255, 252, 248), AntiAlias=True))


def deform_head_3d(
    head: Head3DData,
    rig: Any,
    dq_r: np.ndarray,
    dq_d: np.ndarray,
    posed_quats: np.ndarray,
    posed_heads: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Deforms the complete 3D head assembly using exact 53-bone DQS (`neck` + `head`) and true
    3D independent eyeball gaze rotation.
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

    brow_v, brow_n = _xform_rigid(head.brow_verts, head.brow_norms)
    mouth_v, mouth_n = _xform_rigid(head.mouth_verts, head.mouth_norms)

    return skin_ren_v, skin_ren_n, eyes_v, eyes_n, brow_v, brow_n, mouth_v, mouth_n


__all__ = [
    "Head3DData",
    "HeadLandmarkSpecs",
    "build_anatomical_head_3d",
    "compute_head_landmark_specs",
    "deform_head_3d",
    "draw_eyeball_3d_atlas",
    "draw_head_3d_atlas",
]
