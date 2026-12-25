"""
Reference-Image to `CharacterDNA` Pipeline (`engine.characters.from_reference`).

Implements a studio-grade hybrid Analysis-by-Synthesis pipeline:
1. Deterministic Extraction: Uses bundled MediaPipe Face/Pose landmarkers
   (`assets/models/mediapipe/*.task`) and white-balanced regional median RGB
   sampling to measure facial/body ratios and skin/eye/lip/hair/garment colors.
2. Structured VLM Mapping: Feeds the reference portrait + deterministic priors
   + `dna_json_schema()` to a multimodal model (Gemini via `google.genai` or any
   pluggable `vlm_fn` callback) to synthesize semantic details (hair texture/bangs,
   clothing layers, glasses, facial hair, jewelry).
3. Analysis-by-Synthesis Critique Loop: Renders a 3-panel studio turnaround sheet
   (Reference | Face Front & 3/4 Yaw | Full-Body Neutral) via `PuppetCharacter`,
   compares it against the reference image, and applies minimal clamped JSON deltas.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
import json
import math
import os
from pathlib import Path
import re
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple, Union

import numpy as np

from .dna import (
    BodyDNA,
    CharacterDNA,
    DNA_ENUM_CHOICES,
    DNA_FLOAT_BOUNDS,
    FaceDNA,
    HairDNA,
    SkinDNA,
    WardrobeDNA,
    clamp_dna,
    dna_json_schema,
    validate_dna,
)
from .mocap import DEFAULT_MEDIAPIPE_MODELS_DIR
from .types import BodyType, Expression, FaceShape, HairStyle, ShirtStyle

RGB = Tuple[int, int, int]
VLMCallable = Callable[[str, Sequence[Path]], str]

# Canonical MediaPipe FaceMesh 478-landmark indices
_MP_FOREHEAD_TOP = 10
_MP_CHIN_BOT = 152
_MP_CHEEK_L = 234
_MP_CHEEK_R = 454
_MP_JAW_L = 172
_MP_JAW_R = 397
_MP_TEMPLE_L = 54
_MP_TEMPLE_R = 284
_MP_EYE_L_OUT = 33
_MP_EYE_L_IN = 133
_MP_EYE_L_TOP = 159
_MP_EYE_L_BOT = 145
_MP_EYE_R_IN = 362
_MP_EYE_R_OUT = 263
_MP_EYE_R_TOP = 386
_MP_EYE_R_BOT = 374
_MP_IRIS_L = (468, 469, 470, 471, 472)
_MP_IRIS_R = (473, 474, 475, 476, 477)
_MP_BROW_L_MID = 105
_MP_BROW_R_MID = 334
_MP_BROW_L_IN = 107
_MP_BROW_L_OUT = 70
_MP_BROW_R_IN = 336
_MP_BROW_R_OUT = 300
_MP_NOSE_BRIDGE = 168
_MP_NOSE_TIP = 1
_MP_NOSE_ALAR_L = 129
_MP_NOSE_ALAR_R = 358
_MP_MOUTH_L = 61
_MP_MOUTH_R = 291
_MP_LIP_TOP = 0
_MP_LIP_MID = 13
_MP_LIP_BOT = 17

# Canonical MediaPipe Pose 33-landmark indices
_POSE_SHOULDER_L = 11
_POSE_SHOULDER_R = 12
_POSE_ELBOW_L = 13
_POSE_ELBOW_R = 14
_POSE_WRIST_L = 15
_POSE_WRIST_R = 16
_POSE_HIP_L = 23
_POSE_HIP_R = 24
_POSE_KNEE_L = 25
_POSE_KNEE_R = 26
_POSE_ANKLE_L = 27
_POSE_ANKLE_R = 28


@dataclass(frozen=True)
class ReferencePriors:
    """Deterministic anatomical measurements and color samples extracted from a reference image."""

    source_image: str = ""
    face_detected: bool = False
    pose_detected: bool = False
    measurements: Dict[str, float] = field(default_factory=dict)
    sampled_colors: Dict[str, RGB] = field(default_factory=dict)
    inferred_face_shape: str = "oval"
    inferred_body_type: str = "average"
    seed_dna: CharacterDNA = field(default_factory=CharacterDNA)
    warnings: Tuple[str, ...] = ()

    def to_dict(self) -> Dict[str, Any]:
        """Serializes priors to a JSON-friendly dictionary."""
        return {
            "source_image": self.source_image,
            "face_detected": self.face_detected,
            "pose_detected": self.pose_detected,
            "measurements": {k: round(float(v), 4) for k, v in self.measurements.items()},
            "sampled_colors": {k: [int(c) for c in rgb] for k, rgb in self.sampled_colors.items()},
            "inferred_face_shape": self.inferred_face_shape,
            "inferred_body_type": self.inferred_body_type,
            "seed_dna": self.seed_dna.to_dict(),
            "warnings": list(self.warnings),
        }


@dataclass(frozen=True)
class ReferenceFitResult:
    """Output bundle from `create_character_from_reference`."""

    dna: CharacterDNA
    priors: ReferencePriors
    dna_path: Optional[Path] = None
    sheet_path: Optional[Path] = None
    priors_path: Optional[Path] = None
    passes_completed: int = 0
    clamping_adjustments: Tuple[str, ...] = ()
    critique_history: Tuple[Dict[str, Any], ...] = ()


def gray_world_white_balance(img_rgb: np.ndarray, strength: float = 0.55) -> np.ndarray:
    """Applies gentle gray-world white balance to reduce warm/cool ambient color casts before sampling."""
    arr = np.asarray(img_rgb, dtype=np.float32)
    if arr.ndim != 3 or arr.shape[2] < 3 or arr.size == 0:
        return np.asarray(img_rgb, dtype=np.uint8)
    rgb = arr[:, :, :3]
    # Trim extreme specular/shadow pixels when estimating scene illuminant
    lum = 0.299 * rgb[:, :, 0] + 0.587 * rgb[:, :, 1] + 0.114 * rgb[:, :, 2]
    valid = (lum >= 18.0) & (lum <= 242.0)
    if int(np.sum(valid)) < 32:
        means = rgb.reshape(-1, 3).mean(axis=0)
    else:
        means = rgb[valid].mean(axis=0)
    gray = float(np.mean(means))
    if gray <= 1e-3:
        return np.clip(rgb, 0, 255).astype(np.uint8)
    gains = np.clip(gray / np.maximum(1.0, means), 0.78, 1.28)
    s = max(0.0, min(1.0, float(strength)))
    eff_gains = 1.0 + (gains - 1.0) * s
    balanced = np.clip(rgb * eff_gains[None, None, :], 0.0, 255.0)
    return balanced.astype(np.uint8)


def _sample_patch_median_rgb(
    img_rgb: np.ndarray,
    cx_norm: float,
    cy_norm: float,
    rad_norm: float = 0.02,
    *,
    exclude_dark_below: float = 0.0,
    exclude_bright_above: float = 255.0,
) -> Optional[RGB]:
    """Samples the median RGB inside a normalized circular patch around `(cx_norm, cy_norm)`."""
    h, w = img_rgb.shape[:2]
    if h < 4 or w < 4:
        return None
    cx = int(round(cx_norm * w))
    cy = int(round(cy_norm * h))
    r = max(2, int(round(rad_norm * min(w, h))))
    x0, x1 = max(0, cx - r), min(w, cx + r + 1)
    y0, y1 = max(0, cy - r), min(h, cy + r + 1)
    if x1 <= x0 or y1 <= y0:
        return None
    patch = img_rgb[y0:y1, x0:x1, :3].reshape(-1, 3).astype(np.float32)
    if len(patch) == 0:
        return None
    lum = 0.299 * patch[:, 0] + 0.587 * patch[:, 1] + 0.114 * patch[:, 2]
    mask = (lum >= exclude_dark_below) & (lum <= exclude_bright_above)
    pts = patch[mask] if int(np.sum(mask)) >= max(4, len(patch) // 8) else patch
    med = np.median(pts, axis=0)
    return (
        max(0, min(255, int(round(float(med[0]))))),
        max(0, min(255, int(round(float(med[1]))))),
        max(0, min(255, int(round(float(med[2]))))),
    )


def _lm_xy(lm: Sequence[Any], idx: int, aspect_w_over_h: float = 1.0) -> Tuple[float, float]:
    """Reads `(x_iso, y_iso)` in aspect-corrected isotropic coordinates from a landmark sequence."""
    pt = lm[idx]
    if isinstance(pt, Mapping):
        x, y = float(pt["x"]), float(pt["y"])
    elif hasattr(pt, "x") and hasattr(pt, "y"):
        x, y = float(pt.x), float(pt.y)
    else:
        x, y = float(pt[0]), float(pt[1])
    return (x * aspect_w_over_h, y)


def _dist2(a: Tuple[float, float], b: Tuple[float, float]) -> float:
    return math.hypot(a[0] - b[0], a[1] - b[1])


def _clamp_range(val: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, float(val)))


def priors_from_landmarks(
    face_landmarks: Optional[Sequence[Any]] = None,
    pose_landmarks: Optional[Sequence[Any]] = None,
    img_rgb: Optional[np.ndarray] = None,
    *,
    aspect_w_over_h: Optional[float] = None,
    source_image: str = "",
    character_id: str = "",
    display_name: str = "",
) -> ReferencePriors:
    """
    Computes deterministic `ReferencePriors` and a valid baseline `CharacterDNA`
    from MediaPipe Face (468/478 pts) and/or Pose (33 pts) landmarks and an optional RGB image.
    """
    if aspect_w_over_h is None:
        if img_rgb is not None and img_rgb.ndim >= 2 and img_rgb.shape[0] > 0:
            aspect_w_over_h = float(img_rgb.shape[1]) / float(img_rgb.shape[0])
        else:
            aspect_w_over_h = 1.0

    bal_rgb = gray_world_white_balance(img_rgb) if img_rgb is not None else None
    measurements: Dict[str, float] = {}
    sampled_colors: Dict[str, RGB] = {}
    warnings: List[str] = []

    face_kwargs: Dict[str, Any] = {}
    body_kwargs: Dict[str, Any] = {}
    skin_kwargs: Dict[str, Any] = {}
    hair_kwargs: Dict[str, Any] = {}
    wardrobe_kwargs: Dict[str, Any] = {}
    inferred_shape = FaceShape.OVAL
    inferred_body = BodyType.AVERAGE

    has_face = face_landmarks is not None and len(face_landmarks) >= 468
    if has_face and face_landmarks is not None:
        fl = face_landmarks
        p_top = _lm_xy(fl, _MP_FOREHEAD_TOP, aspect_w_over_h)
        p_chin = _lm_xy(fl, _MP_CHIN_BOT, aspect_w_over_h)
        p_chk_l = _lm_xy(fl, _MP_CHEEK_L, aspect_w_over_h)
        p_chk_r = _lm_xy(fl, _MP_CHEEK_R, aspect_w_over_h)
        p_jaw_l = _lm_xy(fl, _MP_JAW_L, aspect_w_over_h)
        p_jaw_r = _lm_xy(fl, _MP_JAW_R, aspect_w_over_h)
        p_tmp_l = _lm_xy(fl, _MP_TEMPLE_L, aspect_w_over_h)
        p_tmp_r = _lm_xy(fl, _MP_TEMPLE_R, aspect_w_over_h)

        face_h = max(1e-4, _dist2(p_top, p_chin))
        cheek_w = max(1e-4, _dist2(p_chk_l, p_chk_r))
        jaw_w = max(1e-4, _dist2(p_jaw_l, p_jaw_r))
        temple_w = max(1e-4, _dist2(p_tmp_l, p_tmp_r))

        aspect_wh = cheek_w / face_h          # canonical human oval ~0.78..0.82
        jaw_ratio = jaw_w / cheek_w           # canonical oval ~0.78, square ~0.88, heart/diamond ~0.68
        forehead_ratio = temple_w / cheek_w   # canonical ~0.85

        measurements["face_wh_ratio"] = aspect_wh
        measurements["jaw_to_cheek_ratio"] = jaw_ratio
        measurements["forehead_to_cheek_ratio"] = forehead_ratio

        # Heuristic face shape classification from geometric ratios
        if aspect_wh >= 0.88 and jaw_ratio >= 0.80:
            inferred_shape = FaceShape.ROUND if jaw_ratio < 0.86 else FaceShape.SQUARE
        elif jaw_ratio >= 0.85:
            inferred_shape = FaceShape.SQUARE
        elif jaw_ratio <= 0.72 and forehead_ratio >= 0.87:
            inferred_shape = FaceShape.HEART
        elif jaw_ratio <= 0.73 and forehead_ratio < 0.83:
            inferred_shape = FaceShape.DIAMOND
        else:
            inferred_shape = FaceShape.OVAL

        # Map ratios into calibrated CharacterDNA multipliers around canonical baselines
        face_width_mul = _clamp_range(aspect_wh / 0.80, 0.84, 1.18)
        face_height_mul = _clamp_range(0.80 / max(0.55, aspect_wh), 0.86, 1.16)
        jaw_width_mul = _clamp_range(jaw_ratio / 0.79, 0.78, 1.22)
        jaw_angle_val = _clamp_range(0.50 + (jaw_ratio - 0.79) * 3.0, 0.10, 0.92)
        cheek_full_mul = _clamp_range(1.0 + (aspect_wh - 0.80) * 1.1, 0.84, 1.18)

        # Eyes & Canthal tilt
        p_el_o = _lm_xy(fl, _MP_EYE_L_OUT, aspect_w_over_h)
        p_el_i = _lm_xy(fl, _MP_EYE_L_IN, aspect_w_over_h)
        p_el_t = _lm_xy(fl, _MP_EYE_L_TOP, aspect_w_over_h)
        p_el_b = _lm_xy(fl, _MP_EYE_L_BOT, aspect_w_over_h)
        p_er_i = _lm_xy(fl, _MP_EYE_R_IN, aspect_w_over_h)
        p_er_o = _lm_xy(fl, _MP_EYE_R_OUT, aspect_w_over_h)
        p_er_t = _lm_xy(fl, _MP_EYE_R_TOP, aspect_w_over_h)
        p_er_b = _lm_xy(fl, _MP_EYE_R_BOT, aspect_w_over_h)

        el_c = (0.5 * (p_el_o[0] + p_el_i[0]), 0.5 * (p_el_o[1] + p_el_i[1]))
        er_c = (0.5 * (p_er_o[0] + p_er_i[0]), 0.5 * (p_er_o[1] + p_er_i[1]))
        eye_dist = _dist2(el_c, er_c)
        eye_w_avg = 0.5 * (_dist2(p_el_o, p_el_i) + _dist2(p_er_o, p_er_i))
        eye_h_avg = 0.5 * (_dist2(p_el_t, p_el_b) + _dist2(p_er_t, p_er_b))
        eye_spacing_ratio = eye_dist / cheek_w  # canonical ~0.44
        eye_size_ratio = (eye_w_avg * 0.55 + eye_h_avg * 1.15) / cheek_w  # canonical ~0.20

        # Upward tilt when outer canthus is higher (smaller Y) than inner canthus
        tilt_l = (p_el_i[1] - p_el_o[1]) / max(1e-4, _dist2(p_el_o, p_el_i))
        tilt_r = (p_er_i[1] - p_er_o[1]) / max(1e-4, _dist2(p_er_o, p_er_i))
        eye_tilt_val = _clamp_range(0.5 * (tilt_l + tilt_r) * 1.4, -0.30, 0.30)

        measurements["eye_spacing_ratio"] = eye_spacing_ratio
        measurements["eye_size_ratio"] = eye_size_ratio
        measurements["eye_tilt"] = eye_tilt_val

        # Brows
        p_bl_m = _lm_xy(fl, _MP_BROW_L_MID, aspect_w_over_h)
        p_br_m = _lm_xy(fl, _MP_BROW_R_MID, aspect_w_over_h)
        p_bl_in = _lm_xy(fl, _MP_BROW_L_IN, aspect_w_over_h)
        p_bl_out = _lm_xy(fl, _MP_BROW_L_OUT, aspect_w_over_h)
        p_br_in = _lm_xy(fl, _MP_BROW_R_IN, aspect_w_over_h)
        p_br_out = _lm_xy(fl, _MP_BROW_R_OUT, aspect_w_over_h)
        eye_y_mid = 0.5 * (el_c[1] + er_c[1])
        brow_y_mid = 0.5 * (p_bl_m[1] + p_br_m[1])
        brow_gap = (eye_y_mid - brow_y_mid) / face_h  # canonical ~0.11
        brow_y_off = _clamp_range((0.11 - brow_gap) * 0.55, -0.05, 0.05)

        arch_l = (0.5 * (p_bl_in[1] + p_bl_out[1]) - p_bl_m[1]) / max(1e-4, _dist2(p_bl_in, p_bl_out))
        arch_r = (0.5 * (p_br_in[1] + p_br_out[1]) - p_br_m[1]) / max(1e-4, _dist2(p_br_in, p_br_out))
        brow_arch_val = _clamp_range(0.35 + (0.5 * (arch_l + arch_r) - 0.10) * 3.5, 0.05, 0.92)
        measurements["brow_gap_ratio"] = brow_gap
        measurements["brow_arch"] = brow_arch_val

        # Nose
        p_nb = _lm_xy(fl, _MP_NOSE_BRIDGE, aspect_w_over_h)
        p_nt = _lm_xy(fl, _MP_NOSE_TIP, aspect_w_over_h)
        p_nl = _lm_xy(fl, _MP_NOSE_ALAR_L, aspect_w_over_h)
        p_nr = _lm_xy(fl, _MP_NOSE_ALAR_R, aspect_w_over_h)
        nose_w_ratio = _dist2(p_nl, p_nr) / cheek_w   # canonical ~0.25
        nose_l_ratio = _dist2(p_nb, p_nt) / face_h    # canonical ~0.28
        measurements["nose_width_ratio"] = nose_w_ratio
        measurements["nose_length_ratio"] = nose_l_ratio

        # Mouth & lips
        p_ml = _lm_xy(fl, _MP_MOUTH_L, aspect_w_over_h)
        p_mr = _lm_xy(fl, _MP_MOUTH_R, aspect_w_over_h)
        p_lt = _lm_xy(fl, _MP_LIP_TOP, aspect_w_over_h)
        p_lm = _lm_xy(fl, _MP_LIP_MID, aspect_w_over_h)
        p_lb = _lm_xy(fl, _MP_LIP_BOT, aspect_w_over_h)
        mouth_w_ratio = _dist2(p_ml, p_mr) / cheek_w  # canonical ~0.38
        lip_h_ratio = _dist2(p_lt, p_lb) / face_h     # canonical ~0.095
        chin_drop_ratio = max(0.05, (p_chin[1] - p_lm[1]) / face_h)  # canonical ~0.22
        measurements["mouth_width_ratio"] = mouth_w_ratio
        measurements["lip_height_ratio"] = lip_h_ratio
        measurements["chin_drop_ratio"] = chin_drop_ratio

        face_kwargs.update({
            "face_shape": inferred_shape,
            "face_width": round(face_width_mul, 3),
            "face_height": round(face_height_mul, 3),
            "jaw_width": round(jaw_width_mul, 3),
            "jaw_angle": round(jaw_angle_val, 3),
            "chin_length": round(_clamp_range(chin_drop_ratio / 0.22, 0.82, 1.20), 3),
            "cheek_fullness": round(cheek_full_mul, 3),
            "eye_size": round(_clamp_range(0.86 * (eye_size_ratio / 0.20), 0.72, 1.15), 3),
            "eye_spacing": round(_clamp_range(eye_spacing_ratio / 0.44, 0.86, 1.16), 3),
            "eye_tilt": round(eye_tilt_val, 3),
            "brow_y_offset": round(brow_y_off, 4),
            "brow_arch": round(brow_arch_val, 3),
            "nose_width": round(_clamp_range(nose_w_ratio / 0.25, 0.76, 1.26), 3),
            "nose_length": round(_clamp_range(nose_l_ratio / 0.28, 0.80, 1.22), 3),
            "mouth_width": round(_clamp_range(mouth_w_ratio / 0.38, 0.82, 1.22), 3),
            "lip_fullness": round(_clamp_range(lip_h_ratio / 0.095, 0.75, 1.38), 3),
        })

        # Color sampling in normalized image coordinates (un-scaled X)
        if bal_rgb is not None:
            def _raw_xy(idx: int) -> Tuple[float, float]:
                pt = fl[idx]
                if isinstance(pt, Mapping):
                    return (float(pt["x"]), float(pt["y"]))
                if hasattr(pt, "x") and hasattr(pt, "y"):
                    return (float(pt.x), float(pt.y))
                return (float(pt[0]), float(pt[1]))

            # Skin: average left & right malar cheek patches
            c_l = _raw_xy(_MP_CHEEK_L)
            c_r = _raw_xy(_MP_CHEEK_R)
            n_t = _raw_xy(_MP_NOSE_TIP)
            cheek_l_pt = (c_l[0] * 0.42 + n_t[0] * 0.58, c_l[1] * 0.55 + n_t[1] * 0.45)
            cheek_r_pt = (c_r[0] * 0.42 + n_t[0] * 0.58, c_r[1] * 0.55 + n_t[1] * 0.45)
            sk_l = _sample_patch_median_rgb(bal_rgb, cheek_l_pt[0], cheek_l_pt[1], 0.022, exclude_dark_below=30.0, exclude_bright_above=248.0)
            sk_r = _sample_patch_median_rgb(bal_rgb, cheek_r_pt[0], cheek_r_pt[1], 0.022, exclude_dark_below=30.0, exclude_bright_above=248.0)
            if sk_l and sk_r:
                skin_rgb = (
                    int(round(0.5 * (sk_l[0] + sk_r[0]))),
                    int(round(0.5 * (sk_l[1] + sk_r[1]))),
                    int(round(0.5 * (sk_l[2] + sk_r[2]))),
                )
            else:
                skin_rgb = sk_l or sk_r
            if skin_rgb is not None:
                sampled_colors["skin_color"] = skin_rgb
                skin_kwargs["skin_tone"] = "custom"
                skin_kwargs["skin_color"] = skin_rgb

            # Lips: sample lower lip pillow midpoint
            lt_r, lm_r, lb_r = _raw_xy(_MP_LIP_TOP), _raw_xy(_MP_LIP_MID), _raw_xy(_MP_LIP_BOT)
            lip_rgb = _sample_patch_median_rgb(
                bal_rgb,
                0.5 * (lm_r[0] + lb_r[0]),
                0.35 * lm_r[1] + 0.65 * lb_r[1],
                0.010,
                exclude_dark_below=20.0,
            )
            if lip_rgb is not None:
                sampled_colors["lip_color"] = lip_rgb
                face_kwargs["lip_color"] = lip_rgb

            # Iris: sample from MediaPipe iris landmarks if 478-point mesh is present
            if len(fl) >= 478:
                il_pts = [_raw_xy(k) for k in _MP_IRIS_L]
                ir_pts = [_raw_xy(k) for k in _MP_IRIS_R]
                il_c = (sum(p[0] for p in il_pts) / len(il_pts), sum(p[1] for p in il_pts) / len(il_pts))
                ir_c = (sum(p[0] for p in ir_pts) / len(ir_pts), sum(p[1] for p in ir_pts) / len(ir_pts))
                ec_l = _sample_patch_median_rgb(bal_rgb, il_c[0], il_c[1], 0.006, exclude_dark_below=15.0, exclude_bright_above=210.0)
                ec_r = _sample_patch_median_rgb(bal_rgb, ir_c[0], ir_c[1], 0.006, exclude_dark_below=15.0, exclude_bright_above=210.0)
                eye_rgb = (
                    (int(round(0.5 * (ec_l[0] + ec_r[0]))), int(round(0.5 * (ec_l[1] + ec_r[1]))), int(round(0.5 * (ec_l[2] + ec_r[2]))))
                    if (ec_l and ec_r) else (ec_l or ec_r)
                )
                if eye_rgb is not None:
                    sampled_colors["eye_color"] = eye_rgb
                    face_kwargs["eye_color"] = eye_rgb

            # Hair: sample crown band just above forehead top landmark
            ft_r = _raw_xy(_MP_FOREHEAD_TOP)
            cb_r = _raw_xy(_MP_CHIN_BOT)
            fh_norm = max(0.05, cb_r[1] - ft_r[1])
            hair_y = max(0.02, ft_r[1] - fh_norm * 0.16)
            hair_rgb = _sample_patch_median_rgb(bal_rgb, ft_r[0], hair_y, 0.025, exclude_bright_above=245.0)
            if hair_rgb is not None:
                sampled_colors["hair_color_rgb"] = hair_rgb
                hair_kwargs["hair_color"] = "custom"
                hair_kwargs["hair_color_rgb"] = hair_rgb

    has_pose = pose_landmarks is not None and len(pose_landmarks) >= 29
    if has_pose and pose_landmarks is not None:
        pl = pose_landmarks
        p_sh_l = _lm_xy(pl, _POSE_SHOULDER_L, aspect_w_over_h)
        p_sh_r = _lm_xy(pl, _POSE_SHOULDER_R, aspect_w_over_h)
        p_hp_l = _lm_xy(pl, _POSE_HIP_L, aspect_w_over_h)
        p_hp_r = _lm_xy(pl, _POSE_HIP_R, aspect_w_over_h)
        sh_w = max(1e-4, _dist2(p_sh_l, p_sh_r))
        hip_w = max(1e-4, _dist2(p_hp_l, p_hp_r))
        sh_mid = (0.5 * (p_sh_l[0] + p_sh_r[0]), 0.5 * (p_sh_l[1] + p_sh_r[1]))
        hip_mid = (0.5 * (p_hp_l[0] + p_hp_r[0]), 0.5 * (p_hp_l[1] + p_hp_r[1]))
        torso_h = max(1e-4, _dist2(sh_mid, hip_mid))

        sh_to_th = sh_w / torso_h  # canonical average ~0.72
        hip_to_sh = hip_w / sh_w   # canonical average ~0.64
        measurements["shoulder_to_torso_ratio"] = sh_to_th
        measurements["hip_to_shoulder_ratio"] = hip_to_sh

        if sh_to_th >= 0.84:
            inferred_body = BodyType.STOCKY
        elif sh_to_th <= 0.62:
            inferred_body = BodyType.SLIM
        else:
            inferred_body = BodyType.AVERAGE

        body_kwargs["body_type"] = inferred_body
        body_kwargs["shoulder_width"] = round(_clamp_range(sh_to_th / 0.72, 0.86, 1.20), 3)
        body_kwargs["hip_width"] = round(_clamp_range(hip_to_sh / 0.64, 0.84, 1.20), 3)

        # Sample upper-torso garment color
        if bal_rgb is not None:
            def _raw_p(idx: int) -> Tuple[float, float]:
                pt = pl[idx]
                if isinstance(pt, Mapping):
                    return (float(pt["x"]), float(pt["y"]))
                if hasattr(pt, "x") and hasattr(pt, "y"):
                    return (float(pt.x), float(pt.y))
                return (float(pt[0]), float(pt[1]))

            sl_r, sr_r = _raw_p(_POSE_SHOULDER_L), _raw_p(_POSE_SHOULDER_R)
            hl_r, hr_r = _raw_p(_POSE_HIP_L), _raw_p(_POSE_HIP_R)
            chest_x = 0.5 * (sl_r[0] + sr_r[0])
            chest_y = 0.65 * (0.5 * (sl_r[1] + sr_r[1])) + 0.35 * (0.5 * (hl_r[1] + hr_r[1]))
            if 0.02 <= chest_x <= 0.98 and 0.02 <= chest_y <= 0.98:
                shirt_rgb = _sample_patch_median_rgb(bal_rgb, chest_x, chest_y, 0.035)
                if shirt_rgb is not None:
                    sampled_colors["shirt_color"] = shirt_rgb
                    wardrobe_kwargs["shirt_color"] = shirt_rgb

            kl_r, kr_r = _raw_p(_POSE_KNEE_L), _raw_p(_POSE_KNEE_R)
            leg_x = 0.5 * (hl_r[0] + kl_r[0])
            leg_y = 0.5 * (hl_r[1] + kl_r[1])
            if 0.02 <= leg_x <= 0.98 and 0.02 <= leg_y <= 0.98:
                pants_rgb = _sample_patch_median_rgb(bal_rgb, leg_x, leg_y, 0.025)
                if pants_rgb is not None:
                    sampled_colors["pants_color"] = pants_rgb
                    wardrobe_kwargs["pants_color"] = pants_rgb

    if not has_face:
        warnings.append("No face landmarks detected; facial proportions left at neutral defaults.")
    if not has_pose:
        warnings.append("No full-body pose landmarks detected; body proportions left at neutral defaults.")

    seed = CharacterDNA(
        character_id=str(character_id or ""),
        display_name=str(display_name or ""),
        body=BodyDNA(**body_kwargs),
        face=FaceDNA(**face_kwargs),
        skin=SkinDNA(**skin_kwargs),
        hair=HairDNA(**hair_kwargs),
        wardrobe=WardrobeDNA(**wardrobe_kwargs),
    )
    seed_clean, _ = clamp_dna(seed)
    return ReferencePriors(
        source_image=str(source_image),
        face_detected=has_face,
        pose_detected=has_pose,
        measurements=measurements,
        sampled_colors=sampled_colors,
        inferred_face_shape=inferred_shape.value,
        inferred_body_type=inferred_body.value,
        seed_dna=seed_clean,
        warnings=tuple(warnings),
    )


def extract_reference_priors(
    image_path: Union[str, Path],
    *,
    models_dir: Optional[Union[str, Path]] = None,
    character_id: str = "",
    display_name: str = "",
) -> ReferencePriors:
    """
    Loads `image_path`, runs bundled MediaPipe Face & Pose landmarkers in IMAGE mode,
    and returns deterministic `ReferencePriors` + a clamped baseline `CharacterDNA`.
    """
    import cv2

    img_p = Path(image_path)
    if not img_p.is_file():
        raise FileNotFoundError(f"Reference image not found: {img_p}")

    bgr = cv2.imread(str(img_p), cv2.IMREAD_COLOR)
    if bgr is None:
        raise ValueError(f"Unable to decode reference image: {img_p}")
    img_rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)

    face_lms: Optional[Sequence[Any]] = None
    pose_lms: Optional[Sequence[Any]] = None
    extra_warnings: List[str] = []

    try:
        import mediapipe as mp
        from mediapipe.tasks.python.core import base_options
        from mediapipe.tasks.python import vision

        m_dir = Path(models_dir) if models_dir else DEFAULT_MEDIAPIPE_MODELS_DIR
        mp_img = mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(img_rgb))

        face_model = m_dir / "face_landmarker.task"
        if face_model.is_file():
            f_opts = vision.FaceLandmarkerOptions(
                base_options=base_options.BaseOptions(model_asset_path=str(face_model)),
                running_mode=vision.RunningMode.IMAGE,
                num_faces=1,
            )
            with vision.FaceLandmarker.create_from_options(f_opts) as landmarker:
                res = landmarker.detect(mp_img)
                if res.face_landmarks:
                    face_lms = res.face_landmarks[0]
        else:
            extra_warnings.append(f"Face landmarker model not found at {face_model}")

        pose_model = m_dir / "pose_landmarker_lite.task"
        if pose_model.is_file():
            p_opts = vision.PoseLandmarkerOptions(
                base_options=base_options.BaseOptions(model_asset_path=str(pose_model)),
                running_mode=vision.RunningMode.IMAGE,
                num_poses=1,
            )
            with vision.PoseLandmarker.create_from_options(p_opts) as pose_lm:
                p_res = pose_lm.detect(mp_img)
                if p_res.pose_landmarks:
                    pose_lms = p_res.pose_landmarks[0]
        else:
            extra_warnings.append(f"Pose landmarker model not found at {pose_model}")
    except ImportError:
        extra_warnings.append("mediapipe not installed; skipping landmark detection (install optional `mocap` deps).")

    priors = priors_from_landmarks(
        face_landmarks=face_lms,
        pose_landmarks=pose_lms,
        img_rgb=img_rgb,
        source_image=str(img_p),
        character_id=character_id or img_p.stem,
        display_name=display_name,
    )
    if extra_warnings:
        return ReferencePriors(
            source_image=priors.source_image,
            face_detected=priors.face_detected,
            pose_detected=priors.pose_detected,
            measurements=priors.measurements,
            sampled_colors=priors.sampled_colors,
            inferred_face_shape=priors.inferred_face_shape,
            inferred_body_type=priors.inferred_body_type,
            seed_dna=priors.seed_dna,
            warnings=priors.warnings + tuple(extra_warnings),
        )
    return priors


def extract_json_object(raw_text: str) -> Dict[str, Any]:
    """Extracts and parses the first JSON object from a raw or markdown-fenced LLM response."""
    txt = str(raw_text or "").strip()
    if not txt:
        raise ValueError("Empty VLM response; expected a JSON object.")

    # Strip ```json ... ``` or ``` ... ``` fences if present
    fenced = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", txt, flags=re.DOTALL | re.IGNORECASE)
    if fenced:
        txt = fenced.group(1).strip()

    try:
        parsed = json.loads(txt)
        if isinstance(parsed, dict):
            return parsed
    except json.JSONDecodeError:
        pass

    # Fallback: balanced brace scan from the first '{'
    start = txt.find("{")
    if start < 0:
        raise ValueError(f"No JSON object found in VLM response: {txt[:200]!r}")
    depth = 0
    in_str = False
    esc = False
    for idx in range(start, len(txt)):
        ch = txt[idx]
        if in_str:
            if esc:
                esc = False
            elif ch == "\\":
                esc = True
            elif ch == '"':
                in_str = False
        else:
            if ch == '"':
                in_str = True
            elif ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
                if depth == 0:
                    parsed = json.loads(txt[start:idx + 1])
                    if isinstance(parsed, dict):
                        return parsed
                    break
    raise ValueError(f"Malformed JSON object in VLM response: {txt[:200]!r}")


def _compact_schema_guide() -> Dict[str, Any]:
    """Returns a token-efficient summary of valid enums and slider bounds for VLM prompting."""
    return {
        "enums": {k: list(v) for k, v in DNA_ENUM_CHOICES.items()},
        "float_bounds": {k: [lo, hi] for k, (lo, hi, _, _) in DNA_FLOAT_BOUNDS.items()},
    }


def build_initial_dna_prompt(priors: ReferencePriors) -> str:
    """Constructs the structured prompt asking a multimodal VLM to map a reference image to `CharacterDNA`."""
    guide = _compact_schema_guide()
    return (
        "You are a senior character technical director for a stylized 2.5D/3D animation studio.\n"
        "Study the attached reference portrait/photo and produce a single JSON object conforming to `CharacterDNA`.\n\n"
        "Rules:\n"
        "1. Output ONLY valid JSON (no prose, no markdown commentary outside the JSON).\n"
        "2. Stay strictly within the allowed enums and [min, max] float bounds below.\n"
        "3. Trust the deterministic landmark priors for facial/body ratios and sampled RGBs unless lighting/angle clearly skewed them.\n"
        "4. Focus heavily on semantic details landmarks cannot see: `hair` (hair_style, texture, length, part_position, bangs, volume, highlight_color), "
        "`face` (brow_thickness, lash_weight, eyeliner_intensity, blush_intensity, facial_hair_style/density/length, nose_style), "
        "`wardrobe` (outer_layer, outer_layer_color, inner_top_neckline, inner_top_color, inner_top_pattern, sleeve_length, bottom_style, shoe_style), "
        "and `accessories` (glasses/style/color, hat, tie/bowtie, earrings_style/color, necklace_style/color).\n"
        "5. Keep `custom_layers` empty (`{}`) and `hair.suppress_base_hair` set to `false`.\n\n"
        f"Deterministic Priors:\n{json.dumps(priors.to_dict(), indent=2)}\n\n"
        f"Allowed Enums & Bounds:\n{json.dumps(guide, indent=2)}\n"
    )


def build_critique_delta_prompt(current_dna: CharacterDNA, priors: ReferencePriors) -> str:
    """Constructs the Analysis-by-Synthesis critique prompt comparing the reference photo against the rendered sheet."""
    guide = _compact_schema_guide()
    return (
        "You are reviewing a rendered character turnaround sheet against the original reference photo.\n"
        "Image 1 is the ORIGINAL REFERENCE PHOTO. Image 2 is the CURRENT ENGINE RENDER.\n\n"
        "Inspect likeness across face silhouette, jaw, eyes/brows, nose, lips, skin tone, hair silhouette/texture/length/part, "
        "clothing layers/neckline/colors, and accessories (glasses, earrings, necklace, facial hair).\n"
        "Return ONLY a minimal nested JSON delta containing ONLY the fields that should change to improve likeness "
        "(or `{}` if the match is already spot-on). Stay strictly within the allowed enums and bounds.\n\n"
        f"Current CharacterDNA:\n{current_dna.to_json(indent=2)}\n\n"
        f"Deterministic Measurements:\n{json.dumps(priors.measurements, indent=2)}\n\n"
        f"Allowed Enums & Bounds:\n{json.dumps(guide, indent=2)}\n"
    )


def make_gemini_vlm_callable(
    model: str = "gemini-2.5-flash",
    *,
    api_key: Optional[str] = None,
    vertexai: Optional[bool] = None,
    project: Optional[str] = None,
    location: str = "us-central1",
) -> VLMCallable:
    """Creates a `VLMCallable` backed by `google.genai` (API key or Vertex AI)."""
    from google import genai
    from google.genai import types

    eff_key = api_key or os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")
    eff_project = project or os.environ.get("GOOGLE_CLOUD_PROJECT")
    use_vertex = bool(vertexai) if vertexai is not None else (not eff_key and bool(eff_project))

    if use_vertex:
        client = genai.Client(vertexai=True, project=eff_project, location=location)
    elif eff_key:
        client = genai.Client(api_key=eff_key)
    else:
        raise RuntimeError(
            "No Gemini credentials found. Set GEMINI_API_KEY (or GOOGLE_API_KEY / GOOGLE_CLOUD_PROJECT), "
            "pass a custom `vlm_fn`, or run with `--no-vlm` / `--dump-prompt`."
        )

    def _call(prompt: str, image_paths: Sequence[Path]) -> str:
        contents: List[Any] = [prompt]
        for p in image_paths:
            data = Path(p).read_bytes()
            ext = Path(p).suffix.lower()
            mime = "image/png" if ext == ".png" else ("image/webp" if ext == ".webp" else "image/jpeg")
            contents.append(types.Part.from_bytes(data=data, mime_type=mime))
        resp = client.models.generate_content(
            model=model,
            contents=contents,
            config=types.GenerateContentConfig(
                temperature=0.2,
                response_mime_type="application/json",
            ),
        )
        return str(getattr(resp, "text", "") or "")

    return _call


def render_dna_verification_sheet(
    dna: CharacterDNA,
    out_path: Union[str, Path],
    *,
    reference_image_path: Optional[Union[str, Path]] = None,
    use_gl: bool = True,
) -> Path:
    """
    Renders a 3-panel verification sheet comparing the reference photo against
    close-up face (front + 3/4 yaw) and full-body neutral renders of `dna`.
    """
    import skia
    from engine.camera import Camera2D
    from engine.graphics import GraphicCanvas
    from .two_d.rig import PuppetCharacter

    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)

    W, H = 1680, 760
    graphic = GraphicCanvas(width=W, height=H, bg_color=(18, 22, 32))
    canvas = graphic.canvas
    font_hdr = skia.Font(skia.Typeface("Arial", skia.FontStyle.Bold()), 18.0)
    font_lbl = skia.Font(skia.Typeface("Arial", skia.FontStyle.Bold()), 14.0)
    p_txt = skia.Paint(Color=skia.ColorSetARGB(255, 236, 240, 248), AntiAlias=True)
    p_card = skia.Paint(Color=skia.ColorSetARGB(255, 28, 34, 48), AntiAlias=True)
    p_border = skia.Paint(Color=skia.ColorSetARGB(255, 62, 74, 102), Style=skia.Paint.kStroke_Style, StrokeWidth=1.4, AntiAlias=True)

    title = f"CharacterDNA Verification — {dna.display_name or dna.character_id or 'unnamed'}"
    canvas.drawString(title, 28.0, 34.0, font_hdr, p_txt)

    # Panel rects: Reference (left), Face Front+3/4 (middle), Full Body (right)
    panels = [
        ("Reference Image", skia.Rect.MakeXYWH(28.0, 56.0, 480.0, 676.0)),
        ("Face Front (0.0)", skia.Rect.MakeXYWH(532.0, 56.0, 340.0, 326.0)),
        ("Face 3/4 (+0.45)", skia.Rect.MakeXYWH(532.0, 406.0, 340.0, 326.0)),
        ("Full-Body Neutral", skia.Rect.MakeXYWH(896.0, 56.0, 756.0, 676.0)),
    ]
    for lbl, r in panels:
        rr = skia.RRect.MakeRectXY(r, 12.0, 12.0)
        canvas.drawRRect(rr, p_card)
        canvas.drawRRect(rr, p_border)
        canvas.drawString(lbl, r.left() + 14.0, r.top() + 24.0, font_lbl, p_txt)

    # 1. Draw Reference Image (letterboxed)
    if reference_image_path and Path(reference_image_path).is_file():
        img = skia.Image.MakeFromEncoded(skia.Data.MakeWithCopy(Path(reference_image_path).read_bytes()))
        if img is not None:
            r_ref = panels[0][1]
            inner = skia.Rect.MakeLTRB(r_ref.left() + 12.0, r_ref.top() + 36.0, r_ref.right() - 12.0, r_ref.bottom() - 12.0)
            sc = min(inner.width() / max(1.0, float(img.width())), inner.height() / max(1.0, float(img.height())))
            dw, dh = img.width() * sc, img.height() * sc
            dx = inner.left() + 0.5 * (inner.width() - dw)
            dy = inner.top() + 0.5 * (inner.height() - dh)
            canvas.drawImageRect(img, skia.Rect.MakeXYWH(dx, dy, dw, dh), skia.SamplingOptions(skia.FilterMode.kLinear))

    # 2. Render Character Panels
    cam = Camera2D()
    off = GraphicCanvas(width=1280, height=1280, bg_color=(28, 34, 48))
    cfg = dna.to_config(clamp=True)
    rig = PuppetCharacter(scale_factor=520.0, pos=(0.0, 0.0), config=cfg, use_gl=use_gl)
    try:
        # Face Front & Face 3/4 crops
        for panel_idx, yaw_val in ((1, 0.0), (2, 0.45)):
            off.surface.clear((28, 34, 48))
            rig.reset_pose()
            rig.pos = (0.0, -float(rig.body_parts["head"].pos[1]))
            rig.set_expression(Expression.NEUTRAL, force=True)
            rig.set_yaw(head_yaw=yaw_val, body_yaw=0.0)
            rig.update(0.0)
            rig.draw(off.surface, cam)
            head_part = rig.body_parts["head"]
            hx, hy, sc = head_part.resolve_screen_transform(off.surface, cam)
            hw_px = rig._head_w * sc
            crop_w = max(48.0, hw_px * 1.95)
            r_dst = panels[panel_idx][1]
            inner = skia.Rect.MakeLTRB(r_dst.left() + 10.0, r_dst.top() + 34.0, r_dst.right() - 10.0, r_dst.bottom() - 10.0)
            crop_h = crop_w * (inner.height() / max(1.0, inner.width()))
            src_r = skia.Rect.MakeXYWH(hx - crop_w * 0.5, hy - crop_h * 0.48, crop_w, crop_h)
            snap = off.surface.snapshot()
            canvas.drawImageRect(snap, src_r, inner, skia.SamplingOptions(skia.FilterMode.kLinear))

        # Full-body neutral panel
        rig_full = PuppetCharacter(scale_factor=270.0, pos=(0.0, -25.0), config=cfg, use_gl=use_gl)
        try:
            off.surface.clear((28, 34, 48))
            rig_full.reset_pose()
            rig_full.set_expression(Expression.NEUTRAL, force=True)
            rig_full.set_yaw(head_yaw=0.0, body_yaw=0.0)
            rig_full.update(0.0)
            rig_full.draw(off.surface, cam)
            r_fb = panels[3][1]
            inner_fb = skia.Rect.MakeLTRB(r_fb.left() + 12.0, r_fb.top() + 34.0, r_fb.right() - 12.0, r_fb.bottom() - 12.0)
            src_fb = skia.Rect.MakeXYWH(190.0, 120.0, 900.0, 900.0 * (inner_fb.height() / max(1.0, inner_fb.width())))
            canvas.drawImageRect(off.surface.snapshot(), src_fb, inner_fb, skia.SamplingOptions(skia.FilterMode.kLinear))
        finally:
            rig_full.release()
    finally:
        rig.release()

    graphic.save(str(out))
    return out


def create_character_from_reference(
    image_path: Union[str, Path],
    *,
    out_dir: Optional[Union[str, Path]] = None,
    character_id: str = "",
    display_name: str = "",
    vlm_fn: Optional[VLMCallable] = None,
    use_vlm: bool = True,
    model: str = "gemini-2.5-flash",
    critique_passes: int = 1,
    render_sheet: bool = True,
    render_fn: Optional[Callable[[CharacterDNA, Path, Path], Path]] = None,
    models_dir: Optional[Union[str, Path]] = None,
    save_priors: bool = False,
    use_gl: bool = True,
) -> ReferenceFitResult:
    """
    End-to-end studio pipeline converting a reference portrait/photo into a validated `CharacterDNA`.

    Steps:
    1. Extracts deterministic facial/body priors & white-balanced colors (`extract_reference_priors`).
    2. If `use_vlm=True`, invokes `vlm_fn` (or `make_gemini_vlm_callable(model)`) to map semantic
       attributes (hair texture/bangs, wardrobe layers, eyewear, facial hair, jewelry) into JSON.
    3. Optionally renders a 3-panel verification sheet and runs `critique_passes` Analysis-by-Synthesis
       delta refinement iterations.
    4. Clamps through `clamp_dna`, validates with `validate_dna(..., strict=True)`, and writes `.dna.json`.
    """
    img_p = Path(image_path)
    stem = re.sub(r"[^a-z0-9_]+", "_", str(character_id or img_p.stem).lower()).strip("_") or "character"
    priors = extract_reference_priors(
        img_p,
        models_dir=models_dir,
        character_id=stem,
        display_name=display_name or stem.replace("_", " ").title(),
    )

    dna = priors.seed_dna
    all_adjustments: List[str] = []
    critique_history: List[Dict[str, Any]] = []
    passes_done = 0

    active_vlm = vlm_fn
    if use_vlm and active_vlm is None:
        active_vlm = make_gemini_vlm_callable(model=model)

    if active_vlm is not None:
        init_prompt = build_initial_dna_prompt(priors)
        raw_init = active_vlm(init_prompt, [img_p])
        init_payload = extract_json_object(raw_init)
        # Never allow VLM to set legacy custom_layers or suppress_base_hair
        init_payload.pop("custom_layers", None)
        if isinstance(init_payload.get("hair"), dict):
            init_payload["hair"]["suppress_base_hair"] = False
        dna_raw = CharacterDNA.from_dict(init_payload, base=priors.seed_dna, clamp=False)
        dna, adj = clamp_dna(dna_raw)
        all_adjustments.extend(adj)

    out_base = Path(out_dir) if out_dir is not None else img_p.parent
    out_base.mkdir(parents=True, exist_ok=True)
    sheet_path: Optional[Path] = None
    eff_render = render_fn or (
        lambda d, sp, rp: render_dna_verification_sheet(d, sp, reference_image_path=rp, use_gl=use_gl)
    )

    if render_sheet:
        sheet_path = out_base / f"{stem}_sheet.png"
        eff_render(dna, sheet_path, img_p)

    if active_vlm is not None and render_sheet and sheet_path is not None and critique_passes > 0:
        for p_idx in range(int(critique_passes)):
            crit_prompt = build_critique_delta_prompt(dna, priors)
            raw_delta = active_vlm(crit_prompt, [img_p, sheet_path])
            delta = extract_json_object(raw_delta)
            delta.pop("custom_layers", None)
            if isinstance(delta.get("hair"), dict):
                delta["hair"]["suppress_base_hair"] = False
            critique_history.append(delta)
            passes_done = p_idx + 1
            if not delta:
                break
            next_raw = dna.apply_delta(delta, clamp=False)
            dna, adj = clamp_dna(next_raw)
            all_adjustments.extend(adj)
            eff_render(dna, sheet_path, img_p)

    validate_dna(dna, strict=True)
    dna_path = dna.save_json(out_base / f"{stem}.dna.json")
    priors_path: Optional[Path] = None
    if save_priors:
        priors_path = out_base / f"{stem}_priors.json"
        priors_path.write_text(json.dumps(priors.to_dict(), indent=2) + "\n", encoding="utf-8")

    return ReferenceFitResult(
        dna=dna,
        priors=priors,
        dna_path=dna_path,
        sheet_path=sheet_path,
        priors_path=priors_path,
        passes_completed=passes_done,
        clamping_adjustments=tuple(all_adjustments),
        critique_history=tuple(critique_history),
    )


__all__ = [
    "ReferenceFitResult",
    "ReferencePriors",
    "VLMCallable",
    "build_critique_delta_prompt",
    "build_initial_dna_prompt",
    "create_character_from_reference",
    "extract_json_object",
    "extract_reference_priors",
    "gray_world_white_balance",
    "make_gemini_vlm_callable",
    "priors_from_landmarks",
    "render_dna_verification_sheet",
]
