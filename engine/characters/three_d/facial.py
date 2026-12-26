"""
3D Facial Animation, Eyelid Blink/Squint/Gaze-Follow & Lip-Sync Visemes (`facial.py`).

Pure NumPy 3D facial deformation layer for the welded studio 3D head (`head.py`)
with zero imports from `engine.characters.two_d`:
  - `FacialState3D`: normalized facial blendshape & gaze state driven seamlessly by
    `SkeletonPose3D.blendshapes` (canonical + ARKit camelCase aliases), `Character3D`
    convenience setters, or legacy `PuppetCharacter` / `SpeechSync` talk-state fields.
  - `VISEME_BLENDSHAPES`: exact parametric mapping of all 9 Rhubarb/SpeechSync visemes
    (`X`, `A`, `B`, `C`, `D`, `E`, `F`, `G`, `H`) into 3D jaw & lip-shape targets.
  - Spherical-shell eyelid blink, wink, squint, widen, and vertical gaze lid-follow
    gated strictly to anterior eyelid vertices (`r_rest >= 0.96 * eye_r`) with hard
    corneal-clearance projection (`r >= eye_r * (1.022 + c_dome_gaze)`), keeping deep
    conjunctival socket-floor vertices tucked behind the eyeball while guaranteeing
    ZERO eyeball or corneal-dome clipping at every blink and gaze combination.
  - Synchronized 3D eyelash fringe (`deform_eyelashes_rest`), wet tear meniscus
    (`deform_eye_wet_rest`), dynamic head-space upper-lid shadow drop
    (`eval_eyelid_shadow_drop_rad`), conformal eyebrow blendshapes, and TMJ-pivoted
    3D jaw + lower dental arch (`deform_mouth_interior_rest`).
"""

from dataclasses import dataclass
import math
from typing import Any, Dict, Mapping, Optional, Tuple

import numpy as np

from ..types import Expression


# Rhubarb / SpeechSync viseme letters -> (jaw_open, funnel, pucker, wide, press, lip_tuck, smile)
VISEME_BLENDSHAPES: Dict[str, Tuple[float, float, float, float, float, float, float]] = {
    "X": (0.00, 0.00, 0.00, 0.00, 0.00, 0.00, 0.00),  # Neutral closed rest
    "A": (0.00, 0.00, 0.00, 0.00, 0.85, 0.10, 0.00),  # Bilabial pressed M / B / P
    "B": (0.22, 0.00, 0.00, 0.56, 0.00, 0.00, 0.42),  # Tight wide EE / S / T / K
    "C": (0.50, 0.10, 0.00, 0.34, 0.00, 0.00, 0.22),  # Mid open EH / AE
    "D": (0.82, 0.18, 0.00, 0.12, 0.00, 0.00, 0.10),  # Wide open AA / AH
    "E": (0.52, 0.76, 0.34, 0.00, 0.00, 0.00, 0.00),  # Rounded mid O / ER
    "F": (0.16, 0.58, 0.96, 0.00, 0.00, 0.02, 0.00),  # Tight pursed circular OO / UW / W
    "G": (0.16, 0.00, 0.00, 0.12, 0.06, 0.82, 0.08),  # Labiodental F / V (lower lip tucked under upper incisors)
    "H": (0.44, 0.06, 0.00, 0.24, 0.00, 0.00, 0.16),  # Alveolar L / TH (anterior tongue raised behind upper incisors)
}

# Standard ARKit / MediaPipe / Blender Rigify shape-key alias normalization -> canonical key
ARKIT_TO_CANONICAL_BLENDSHAPE: Dict[str, str] = {
    "eyeblinkleft": "blink_L",
    "eyeblinkright": "blink_R",
    "eyesquintleft": "squint_L",
    "eyesquintright": "squint_R",
    "eyewideleft": "eye_wide_L",
    "eyewideright": "eye_wide_R",
    "browouterupleft": "brow_up_L",
    "browouterupright": "brow_up_R",
    "browdownleft": "brow_down_L",
    "browdownright": "brow_down_R",
    "browinnerup": "brow_inner_up",
    "browinnerupleft": "brow_inner_up_L",
    "browinnerupright": "brow_inner_up_R",
    "jawopen": "jaw_open",
    "mouthsmileleft": "mouth_smile_L",
    "mouthsmileright": "mouth_smile_R",
    "mouthfrownleft": "mouth_frown_L",
    "mouthfrownright": "mouth_frown_R",
    "mouthdimpleleft": "mouth_dimple_L",
    "mouthdimpleright": "mouth_dimple_R",
    "mouthfunnel": "mouth_funnel",
    "mouthpucker": "mouth_pucker",
    "mouthstretchleft": "mouth_stretch",
    "mouthstretchright": "mouth_stretch",
    "mouthpressleft": "mouth_press",
    "mouthpressright": "mouth_press",
    "mouthrolllower": "lip_tuck",
    "mouthclose": "mouth_press",
    "cheeksquintleft": "cheek_squint_L",
    "cheeksquintright": "cheek_squint_R",
    "mouthupperupleft": "lip_upper_up_L",
    "mouthupperupright": "lip_upper_up_R",
    "mouthleft": "mouth_left",
    "mouthright": "mouth_right",
    "mouthshift": "mouth_shift",
    "mouthlowerdownleft": "lip_lower_down",
    "mouthlowerdownright": "lip_lower_down",
    "nosesneerleft": "nose_sneer",
    "nosesneerright": "nose_sneer",
    "nosewrinkle": "nose_sneer",
    "mouthshruglower": "chin_raise",
    "lidtightleft": "lid_tight_L",
    "lidtightright": "lid_tight_R",
    "liddroopleft": "lid_droop_L",
    "liddroopright": "lid_droop_R",
    "lipspart": "lips_part",
    "mouthtight": "mouth_tight",
}

# Phase 66 Reference-Calibrated 16-Expression FACS Matrix (1:1 matched to 4x4 realistic expression sheet)
# Coordinate convention: L = character left (`-X`, viewer left), R = character right (`+X`, viewer right).
FACS_MATRIX_16_SPECS: Tuple[Tuple[str, str, str, Dict[str, float]], ...] = (
    # ── Row 1: Neutral & Joy Spectrum (Phase 76: Natural Relaxed Brows, Dual-Arch Teeth & Duchenne Eyes!) ──
    ("01_neutral", "01. NEUTRAL", "AU: None", {}),
    ("02_happy", "02. HAPPY", "AU 6 + 12 + 25 + 16", {
        "mouth_smile_L": 0.83, "mouth_smile_R": 0.87,
        "lip_upper_up": 0.46, "lip_lower_down": 0.54, "lips_part": 0.56, "jaw_open": 0.05,
        "cheek_squint_L": 0.62, "cheek_squint_R": 0.65, "squint_L": 0.36, "squint_R": 0.38,
        "nose_sneer": 0.10,
    }),
    ("03_smiling", "03. SMILING", "AU 6 + 12 + 25 + 16", {
        "mouth_smile_L": 0.88, "mouth_smile_R": 0.92,
        "lip_upper_up": 0.50, "lip_lower_down": 0.64, "lips_part": 0.68, "jaw_open": 0.06,
        "cheek_squint_L": 0.56, "cheek_squint_R": 0.60, "squint_L": 0.28, "squint_R": 0.30,
        "brow_up_L": 0.02, "brow_up_R": 0.03, "nose_sneer": 0.10,
    }),
    ("04_laughing", "04. LAUGHING", "AU 6 + 12 + 25 + 26", {
        "jaw_open": 0.50, "lips_part": 0.90,
        "mouth_smile_L": 0.97, "mouth_smile_R": 0.99, "mouth_wide": 0.28,
        "lip_upper_up": 0.66, "lip_lower_down": 0.72,
        "cheek_squint_L": 0.95, "cheek_squint_R": 0.96, "squint_L": 0.92, "squint_R": 0.92,
        "nose_sneer": 0.24, "brow_up_L": 0.04, "brow_up_R": 0.05,
    }),
    # ── Row 2: Core Negative & High-Arousal States ──
    ("05_sad", "05. SAD", "AU 1 + 4 + 15 + 17", {
        "brow_inner_up_L": 0.92, "brow_inner_up_R": 0.92, "brow_down_L": 0.58, "brow_down_R": 0.58,
        "lid_droop_L": 0.20, "lid_droop_R": 0.20,
        "mouth_frown_L": 0.88, "mouth_frown_R": 0.88, "chin_raise": 0.52, "mouth_press": 0.24,
    }),
    ("06_angry", "06. ANGRY", "AU 4 + 7 + 9 + 10 + 16 + 23", {
        "brow_down_L": 0.98, "brow_down_R": 0.98,
        "lid_tight_L": 0.72, "lid_tight_R": 0.72, "squint_L": 0.26, "squint_R": 0.26,
        "nose_sneer": 0.64, "mouth_tight": 0.76, "lips_part": 0.46, "jaw_open": 0.15,
        "lip_upper_up": 0.66, "lip_lower_down": 0.74,
        "mouth_frown_L": 0.36, "mouth_frown_R": 0.36,
    }),
    ("07_surprised", "07. SURPRISED", "AU 1 + 2 + 5 + 26", {
        "brow_inner_up_L": 0.90, "brow_inner_up_R": 0.90, "brow_up_L": 0.92, "brow_up_R": 0.92,
        "eye_wide_L": 0.78, "eye_wide_R": 0.78,
        "jaw_open": 0.52, "lips_part": 0.84, "mouth_funnel": 0.58,
    }),
    ("08_shocked", "08. SHOCKED", "AU 1 + 2 + 5++ + 26++", {
        "brow_inner_up_L": 0.98, "brow_inner_up_R": 0.98, "brow_up_L": 1.00, "brow_up_R": 1.00,
        "eye_wide_L": 1.00, "eye_wide_R": 1.00,
        "jaw_open": 0.64, "lips_part": 0.94, "mouth_funnel": 0.64, "lip_lower_down": 0.30,
    }),
    # ── Row 3: Cognitive & Asymmetric Nuance ──
    ("09_confused", "09. CONFUSED", "AU 1R + 2R + 4L + 25", {
        "brow_down_L": 0.62, "brow_inner_up_L": 0.36,
        "brow_inner_up_R": 0.64, "brow_up_R": 0.54,
        "lid_tight_L": 0.28, "lid_tight_R": 0.12,
        "lips_part": 0.36, "jaw_open": 0.14,
        "mouth_frown_L": 0.44, "mouth_frown_R": 0.24, "mouth_shift": -0.18,
    }),
    ("10_thinking", "10. THINKING", "AU 2R + 17 + 24 + Shift", {
        "brow_up_R": 0.28, "brow_inner_up_R": 0.18, "brow_down_L": 0.16,
        "mouth_press": 0.56, "chin_raise": 0.44, "mouth_pucker": 0.18,
        "mouth_shift": 0.68, "mouth_smile_R": 0.14,
    }),
    ("11_skeptical", "11. SKEPTICAL", "AU 2R + 4L + 7L + 14R + Shift", {
        "brow_down_L": 0.78, "brow_up_R": 0.86, "brow_inner_up_R": 0.28,
        "lid_tight_L": 0.58, "squint_L": 0.36, "eye_wide_R": 0.16,
        "mouth_shift": 0.64, "mouth_smile_R": 0.36, "mouth_dimple_R": 0.58,
        "mouth_frown_L": 0.26, "mouth_press": 0.42,
    }),
    ("12_worried", "12. WORRIED", "AU 1 + 4 + 15 + 20 + 25", {
        "brow_inner_up_L": 0.88, "brow_inner_up_R": 0.88, "brow_down_L": 0.52, "brow_down_R": 0.52,
        "eye_wide_L": 0.22, "eye_wide_R": 0.22, "lid_tight_L": 0.18, "lid_tight_R": 0.18,
        "mouth_frown_L": 0.54, "mouth_frown_R": 0.54, "mouth_stretch": 0.24,
        "lips_part": 0.26, "jaw_open": 0.10, "chin_raise": 0.24,
    }),
    # ── Row 4: Expressive Peak, Aversion, Resolve & Playfulness ──
    ("13_excited", "13. EXCITED", "AU 1 + 2 + 5 + 6 + 12 + 26", {
        "brow_inner_up_L": 0.78, "brow_inner_up_R": 0.78, "brow_up_L": 0.84, "brow_up_R": 0.84,
        "eye_wide_L": 0.62, "eye_wide_R": 0.62,
        "cheek_squint_L": 0.52, "cheek_squint_R": 0.52,
        "mouth_smile_L": 0.96, "mouth_smile_R": 0.96, "mouth_wide": 0.22,
        "jaw_open": 0.56, "lips_part": 0.94, "lip_upper_up": 0.66, "lip_lower_down": 0.74,
    }),
    ("14_disgusted", "14. DISGUSTED", "AU 4 + 6 + 9 + 10L/R + 15", {
        "nose_sneer": 1.00, "brow_down_L": 0.80, "brow_down_R": 0.72,
        "cheek_squint_L": 0.72, "cheek_squint_R": 0.62,
        "squint_L": 0.66, "squint_R": 0.58, "lid_tight_L": 0.54, "lid_tight_R": 0.50,
        "lip_upper_up_L": 0.96, "lip_upper_up_R": 0.68,
        "lips_part": 0.36, "jaw_open": 0.14,
        "mouth_frown_L": 0.66, "mouth_frown_R": 0.56, "chin_raise": 0.42,
    }),
    ("15_determined", "15. DETERMINED", "AU 4 + 7 + 17 + 23 + 24", {
        "brow_down_L": 0.82, "brow_down_R": 0.82,
        "lid_tight_L": 0.56, "lid_tight_R": 0.56, "squint_L": 0.16, "squint_R": 0.16,
        "mouth_press": 0.84, "mouth_tight": 0.64, "chin_raise": 0.36,
        "mouth_frown_L": 0.18, "mouth_frown_R": 0.18,
    }),
    ("16_winking", "16. WINKING", "AU 43L + 6 + 12 (Closed)", {
        "blink_L": 1.0, "squint_R": 0.24,
        "brow_down_L": 0.28, "brow_up_R": 0.32,
        "cheek_squint_L": 0.72, "cheek_squint_R": 0.38,
        "mouth_smile_L": 0.72, "mouth_smile_R": 0.56,
        "mouth_press": 0.30, "mouth_dimple_L": 0.32,
    }),
)

# Coupled natural head attitude & eye gaze per expression:
#   (head_pitch_deg [+chin_down], head_yaw_deg [+right], head_roll_deg [+tilt_left], gaze_yaw_deg [+right], gaze_pitch_deg [+up])
EXPRESSION_HEAD_ATTITUDE_3D: Dict[str, Tuple[float, float, float, float, float]] = {
    "01_neutral":    (0.0,  0.0,  0.0,  0.0,  0.0),
    "02_happy":      (0.0,  0.0,  0.0,  0.0,  0.0),
    "03_smiling":    (0.0,  0.0, -1.5,  0.0,  0.0),
    "04_laughing":   (-3.5, 0.0,  0.0,  0.0,  0.0),
    "05_sad":        (3.5,  0.0,  1.5,  0.0,  3.0),
    "06_angry":      (4.5,  0.0,  0.0,  0.0,  4.5),
    "07_surprised":  (-1.5, 0.0,  0.0,  0.0, -1.0),
    "08_shocked":    (-2.0, 0.0,  0.0,  0.0, -1.5),
    "09_confused":   (1.5,  0.0,  7.5,  0.0,  1.5),
    "10_thinking":   (-2.5, 3.0,  8.5, 19.0, 14.0),
    "11_skeptical":  (1.5, -4.5,  4.5,  5.5,  1.5),
    "12_worried":    (2.0,  0.0,  0.0,  0.0,  2.0),
    "13_excited":    (-2.0, 0.0, -1.5,  0.0, -1.5),
    "14_disgusted":  (-1.5, 2.0,  2.0, -2.0, -1.0),
    "15_determined": (4.5,  0.0,  0.0,  0.0,  4.5),
    "16_winking":    (0.5, -2.0, -4.5,  2.5,  0.5),
}
EXPRESSION_HEAD_ATTITUDE_3D.update({
    "neutral":    EXPRESSION_HEAD_ATTITUDE_3D["01_neutral"],
    "happy":      EXPRESSION_HEAD_ATTITUDE_3D["02_happy"],
    "smiling":    EXPRESSION_HEAD_ATTITUDE_3D["03_smiling"],
    "laugh":      EXPRESSION_HEAD_ATTITUDE_3D["04_laughing"],
    "laughing":   EXPRESSION_HEAD_ATTITUDE_3D["04_laughing"],
    "sad":        EXPRESSION_HEAD_ATTITUDE_3D["05_sad"],
    "angry":      EXPRESSION_HEAD_ATTITUDE_3D["06_angry"],
    "surprised":  EXPRESSION_HEAD_ATTITUDE_3D["07_surprised"],
    "shocked":    EXPRESSION_HEAD_ATTITUDE_3D["08_shocked"],
    "confused":   EXPRESSION_HEAD_ATTITUDE_3D["09_confused"],
    "thinking":   EXPRESSION_HEAD_ATTITUDE_3D["10_thinking"],
    "skeptical":  EXPRESSION_HEAD_ATTITUDE_3D["11_skeptical"],
    "worried":    EXPRESSION_HEAD_ATTITUDE_3D["12_worried"],
    "excited":    EXPRESSION_HEAD_ATTITUDE_3D["13_excited"],
    "disgust":    EXPRESSION_HEAD_ATTITUDE_3D["14_disgusted"],
    "disgusted":  EXPRESSION_HEAD_ATTITUDE_3D["14_disgusted"],
    "determined": EXPRESSION_HEAD_ATTITUDE_3D["15_determined"],
    "wink":       EXPRESSION_HEAD_ATTITUDE_3D["16_winking"],
    "winking":    EXPRESSION_HEAD_ATTITUDE_3D["16_winking"],
    "wink_smile": EXPRESSION_HEAD_ATTITUDE_3D["16_winking"],
})

EXPRESSION_PRESETS_3D: Dict[str, Dict[str, float]] = {
    key: dict(weights) for key, _, _, weights in FACS_MATRIX_16_SPECS
}
EXPRESSION_PRESETS_3D.update({
    "neutral": dict(EXPRESSION_PRESETS_3D["01_neutral"]),
    "happy": dict(EXPRESSION_PRESETS_3D["02_happy"]),
    "smiling": dict(EXPRESSION_PRESETS_3D["03_smiling"]),
    "polite_smile": {"mouth_smile_L": 0.44, "mouth_smile_R": 0.44, "cheek_squint_L": 0.22, "cheek_squint_R": 0.22, "mouth_press": 0.16},
    "duchenne_smile": dict(EXPRESSION_PRESETS_3D["02_happy"]),
    "laugh": dict(EXPRESSION_PRESETS_3D["04_laughing"]),
    "laughing": dict(EXPRESSION_PRESETS_3D["04_laughing"]),
    "sad": dict(EXPRESSION_PRESETS_3D["05_sad"]),
    "angry": dict(EXPRESSION_PRESETS_3D["06_angry"]),
    "surprised": dict(EXPRESSION_PRESETS_3D["07_surprised"]),
    "shocked": dict(EXPRESSION_PRESETS_3D["08_shocked"]),
    "confused": dict(EXPRESSION_PRESETS_3D["09_confused"]),
    "thinking": dict(EXPRESSION_PRESETS_3D["10_thinking"]),
    "pensive": {
        "brow_inner_up_L": 0.34, "brow_inner_up_R": 0.34, "brow_down_L": 0.42, "brow_down_R": 0.42,
        "lid_tight_L": 0.16, "lid_tight_R": 0.16,
        "chin_raise": 0.52, "mouth_press": 0.48, "mouth_pucker": 0.14,
    },
    "skeptical": dict(EXPRESSION_PRESETS_3D["11_skeptical"]),
    "worried": dict(EXPRESSION_PRESETS_3D["12_worried"]),
    "excited": dict(EXPRESSION_PRESETS_3D["13_excited"]),
    "disgust": dict(EXPRESSION_PRESETS_3D["14_disgusted"]),
    "disgusted": dict(EXPRESSION_PRESETS_3D["14_disgusted"]),
    "determined": dict(EXPRESSION_PRESETS_3D["15_determined"]),
    "wink": dict(EXPRESSION_PRESETS_3D["16_winking"]),
    "winking": dict(EXPRESSION_PRESETS_3D["16_winking"]),
    "wink_smile": dict(EXPRESSION_PRESETS_3D["16_winking"]),
    # Additional extended FACS presets retained for full animation range
    "crying": {
        "brow_inner_up_L": 0.96, "brow_inner_up_R": 0.96, "brow_down_L": 0.82, "brow_down_R": 0.82,
        "cheek_squint_L": 0.70, "cheek_squint_R": 0.70, "squint_L": 0.60, "squint_R": 0.60,
        "mouth_frown_L": 0.96, "mouth_frown_R": 0.96, "chin_raise": 0.86,
        "lips_part": 0.28, "jaw_open": 0.14, "lip_lower_down": 0.20,
    },
    "tired": {
        "lid_droop_L": 0.80, "lid_droop_R": 0.80,
        "brow_inner_up_L": 0.26, "brow_inner_up_R": 0.26,
        "jaw_open": 0.28, "lips_part": 0.46, "mouth_funnel": 0.22,
    },
    "pain": {
        "blink_L": 1.0, "blink_R": 1.0,
        "brow_down_L": 0.92, "brow_down_R": 0.92,
        "cheek_squint_L": 0.92, "cheek_squint_R": 0.92, "nose_sneer": 0.82,
        "mouth_stretch": 0.92, "lips_part": 0.70, "jaw_open": 0.24,
        "lip_upper_up": 0.56, "lip_lower_down": 0.52,
    },
    "fear": {
        "brow_inner_up_L": 0.92, "brow_inner_up_R": 0.92, "brow_up_L": 0.62, "brow_up_R": 0.62,
        "brow_down_L": 0.68, "brow_down_R": 0.68,
        "eye_wide_L": 0.98, "eye_wide_R": 0.98, "lid_tight_L": 0.24, "lid_tight_R": 0.24,
        "mouth_stretch": 0.88, "jaw_open": 0.52, "lips_part": 0.86,
        "mouth_frown_L": 0.46, "mouth_frown_R": 0.46, "lip_lower_down": 0.40,
    },
    "contempt": {
        "mouth_smile_L": 0.74, "mouth_smile_R": 0.04,
        "mouth_dimple_L": 0.84, "mouth_dimple_R": 0.0,
        "cheek_squint_L": 0.28, "cheek_squint_R": 0.0,
        "mouth_press": 0.38, "brow_up_L": 0.20, "lid_tight_R": 0.18,
    },
})

def _clamp01(v: float) -> float:
    return max(0.0, min(1.0, float(v)))


def _smoothstep_arr(edge0: float, edge1: float, x: np.ndarray) -> np.ndarray:
    t = np.clip((x - edge0) / max(1e-6, edge1 - edge0), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def _smootherstep_arr(edge0: float, edge1: float, x: np.ndarray) -> np.ndarray:
    t = np.clip((x - edge0) / max(1e-6, edge1 - edge0), 0.0, 1.0)
    return t * t * t * (10.0 + t * (-15.0 + 6.0 * t))


def _eval_eye_u_ap_vec(
    dx_eye_local: np.ndarray,
    sgn: float,
    sp: Any,
) -> np.ndarray:
    """
    Phase 60 C-infinity Z-invariant asymmetric horizontal palpebral coordinate `u_ap in [-1, +1]`:
      - `-1`: medial canthus (`dx * sgn = -1.025 * eye_open_rx`)
      - `+1`: lateral canthus (`dx * sgn = +1.155 * eye_open_rx`)
    Because `u_ap` depends strictly on horizontal `dx` (independent of `+Z` depth), forward-bridged
    medial `ring_3` tarsal skin and inner `ring_4` waterline rotate in exact 1:1 lockstep with ZERO
    medial corner scissoring or X-fold artifacts!
    """
    dx_loc = dx_eye_local * sgn
    open_rx = max(1e-4, float(sp.eye_open_rx))
    rx_med, rx_lat = 1.025, 1.155
    rx_mid = 0.5 * (rx_med + rx_lat)
    rx_half = 0.5 * (rx_lat - rx_med)
    denom_x = open_rx * (rx_mid + rx_half * np.tanh(dx_loc / (0.36 * open_rx)))
    return np.clip(dx_loc / denom_x, -1.0, 1.0)


def _eval_palpebral_opening_vec(
    u_ap: np.ndarray,
    up_deg: float,
    lo_deg: float,
    eye_tilt_rad: float,
) -> Tuple[np.ndarray, np.ndarray]:
    """Vectorized L2-calibrated palpebral opening curve for smooth airtight eyelid articulation."""
    u = np.clip(u_ap, -1.0, 1.0)
    t_pos = 0.5 * (u + 1.0)
    s_u = 4.0 * (np.maximum(0.0, t_pos) ** 0.84) * (np.maximum(0.0, 1.0 - t_pos) ** 1.18)
    s_l = 4.0 * (np.maximum(0.0, t_pos) ** 1.18) * (np.maximum(0.0, 1.0 - t_pos) ** 0.84)
    env_u = np.clip(s_u / 0.965, 0.0, 1.0) ** 0.78
    env_l = np.clip(s_l / 0.965, 0.0, 1.0) ** 0.74
    med_dip = -math.radians(2.2) * (np.maximum(0.0, 1.0 - t_pos) ** 2.6)
    canthal_y = float(eye_tilt_rad) * 0.42 * u + med_dip
    ay_u = math.radians(up_deg) * env_u + canthal_y
    ay_l = -math.radians(lo_deg) * env_l + canthal_y
    return ay_u, ay_l


@dataclass(frozen=True)
class FacialState3D:
    """Resolved per-frame 3D FACS facial animation state (28 bilateral Action Units)."""

    blink_L: float = 0.0
    blink_R: float = 0.0
    squint_L: float = 0.0
    squint_R: float = 0.0
    eye_wide_L: float = 0.0
    eye_wide_R: float = 0.0
    lid_tight_L: float = 0.0
    lid_tight_R: float = 0.0
    lid_droop_L: float = 0.0
    lid_droop_R: float = 0.0
    brow_up_L: float = 0.0
    brow_up_R: float = 0.0
    brow_down_L: float = 0.0
    brow_down_R: float = 0.0
    brow_inner_up: float = 0.0
    brow_inner_up_L: float = 0.0
    brow_inner_up_R: float = 0.0
    jaw_open: float = 0.0
    lips_part: float = 0.0
    mouth_smile: float = 0.0
    mouth_smile_L: float = 0.0
    mouth_smile_R: float = 0.0
    mouth_dimple_L: float = 0.0
    mouth_dimple_R: float = 0.0
    mouth_frown: float = 0.0
    mouth_frown_L: float = 0.0
    mouth_frown_R: float = 0.0
    mouth_funnel: float = 0.0
    mouth_pucker: float = 0.0
    mouth_wide: float = 0.0
    mouth_stretch: float = 0.0
    mouth_tight: float = 0.0
    mouth_press: float = 0.0
    lip_tuck: float = 0.0
    tongue_lift: float = 0.0
    gaze_pitch_rad: float = 0.0
    gaze_yaw_L: float = 0.0
    gaze_pitch_L: float = 0.0
    gaze_yaw_R: float = 0.0
    gaze_pitch_R: float = 0.0
    cheek_squint_L: float = 0.0
    cheek_squint_R: float = 0.0
    lip_upper_up: float = 0.0
    lip_upper_up_L: float = 0.0
    lip_upper_up_R: float = 0.0
    lip_lower_down: float = 0.0
    mouth_shift: float = 0.0
    nose_sneer: float = 0.0
    chin_raise: float = 0.0

    def is_neutral(self, tol: float = 1e-4) -> bool:
        """Fast check enabling exact 0.00ms bypass when no facial animation is active."""
        return not (self.has_eye_motion(tol) or self.has_brow_motion(tol) or self.has_mouth_motion(tol))

    def has_eye_motion(self, tol: float = 1e-4) -> bool:
        return (
            max(
                abs(self.blink_L), abs(self.blink_R),
                abs(self.squint_L), abs(self.squint_R),
                abs(self.eye_wide_L), abs(self.eye_wide_R),
                abs(self.lid_tight_L), abs(self.lid_tight_R),
                abs(self.lid_droop_L), abs(self.lid_droop_R),
                abs(self.gaze_pitch_rad),
                abs(self.gaze_yaw_L), abs(self.gaze_pitch_L),
                abs(self.gaze_yaw_R), abs(self.gaze_pitch_R),
            )
            >= tol
        )

    def has_brow_motion(self, tol: float = 1e-4) -> bool:
        return (
            max(
                abs(self.brow_up_L), abs(self.brow_up_R),
                abs(self.brow_down_L), abs(self.brow_down_R),
                abs(self.brow_inner_up), abs(self.brow_inner_up_L), abs(self.brow_inner_up_R),
            )
            >= tol
        )

    def has_mouth_motion(self, tol: float = 1e-4) -> bool:
        return (
            max(
                abs(self.jaw_open), abs(self.lips_part),
                abs(self.mouth_smile), abs(self.mouth_smile_L), abs(self.mouth_smile_R),
                abs(self.mouth_dimple_L), abs(self.mouth_dimple_R),
                abs(self.mouth_frown), abs(self.mouth_frown_L), abs(self.mouth_frown_R),
                abs(self.mouth_funnel), abs(self.mouth_pucker),
                abs(self.mouth_wide), abs(self.mouth_stretch),
                abs(self.mouth_tight), abs(self.mouth_press),
                abs(self.lip_tuck), abs(self.tongue_lift),
                abs(self.cheek_squint_L), abs(self.cheek_squint_R),
                abs(self.lip_upper_up), abs(self.lip_upper_up_L), abs(self.lip_upper_up_R),
                abs(self.lip_lower_down), abs(self.mouth_shift),
                abs(self.nose_sneer), abs(self.chin_raise),
            )
            >= tol
        )

def _normalize_blendshape_dict(raw_bs: Optional[Mapping[str, float]]) -> Dict[str, float]:
    """Normalizes canonical + ARKit camelCase + viseme blendshape keys."""
    if not raw_bs:
        return {}
    out: Dict[str, float] = {}
    _CANON = {
        "blink", "blink_L", "blink_R",
        "squint", "squint_L", "squint_R",
        "eye_wide", "eye_wide_L", "eye_wide_R",
        "lid_tight", "lid_tight_L", "lid_tight_R",
        "lid_droop", "lid_droop_L", "lid_droop_R",
        "brow_up", "brow_up_L", "brow_up_R",
        "brow_down", "brow_down_L", "brow_down_R",
        "brow_inner_up", "brow_inner_up_L", "brow_inner_up_R",
        "jaw_open", "mouth_open", "lips_part",
        "mouth_smile", "mouth_smile_L", "mouth_smile_R",
        "mouth_dimple", "mouth_dimple_L", "mouth_dimple_R",
        "mouth_frown", "mouth_frown_L", "mouth_frown_R",
        "mouth_funnel", "mouth_pucker", "mouth_wide", "mouth_stretch",
        "mouth_tight", "mouth_press", "lip_tuck", "tongue_lift",
        "cheek_squint", "cheek_squint_L", "cheek_squint_R",
        "lip_upper_up", "lip_lower_down", "nose_sneer", "nose_wrinkle", "chin_raise",
    }
    for k, val in raw_bs.items():
        fv = float(val)
        ks = str(k).strip()
        if not ks:
            continue
        low_c = ks.lower().replace("_", "").replace("-", "").replace(" ", "")
        if ks in _CANON:
            dst_k = "nose_sneer" if ks == "nose_wrinkle" else ks
            out[dst_k] = max(out.get(dst_k, 0.0), fv)
        elif ks.lower().startswith("viseme_"):
            v_let = ks.split("_", 1)[1].upper()
            if v_let in VISEME_BLENDSHAPES:
                out[f"viseme_{v_let}"] = max(out.get(f"viseme_{v_let}", 0.0), fv)
        elif low_c in ARKIT_TO_CANONICAL_BLENDSHAPE:
            canon = ARKIT_TO_CANONICAL_BLENDSHAPE[low_c]
            out[canon] = max(out.get(canon, 0.0), fv)
        else:
            out[ks] = fv
    return out


def resolve_eye_gaze_angles_3d(rig: Any) -> Tuple[float, float, float, float]:
    """
    Single-source-of-truth bilateral eye rotation resolver returning
    `(yaw_L, pitch_L, yaw_R, pitch_R)` in radians:
      - `+yaw` = look toward `+X` (right), `-yaw` = look toward `-X` (left)
      - `+pitch` = look UP (`+Y`), `-pitch` = look DOWN (`-Y`)
    """
    if rig is None:
        return 0.0, 0.0, 0.0, 0.0
    pose_obj = getattr(rig, "pose", None)
    max_y = math.radians(32.0)
    min_p, max_p = math.radians(-22.0), math.radians(25.0)

    def _get_f(attr: str) -> float:
        if hasattr(rig, attr):
            return float(getattr(rig, attr) or 0.0)
        if pose_obj is not None and hasattr(pose_obj, attr):
            return float(getattr(pose_obj, attr) or 0.0)
        return 0.0

    ey_l, ep_l = _get_f("eye_yaw_L"), _get_f("eye_pitch_L")
    ey_r, ep_r = _get_f("eye_yaw_R"), _get_f("eye_pitch_R")
    if max(abs(ey_l), abs(ep_l), abs(ey_r), abs(ep_r)) > 1e-5:
        return (
            max(-max_y, min(max_y, ey_l)),
            max(min_p, min(max_p, ep_l)),
            max(-max_y, min(max_y, ey_r)),
            max(min_p, min(max_p, ep_r)),
        )

    gx_raw, gy_raw = getattr(rig, "_gaze_offset", getattr(rig, "gaze_offset", (0.0, 0.0)))
    tgx, tgy = getattr(rig, "_talk_gaze_offset", (0.0, 0.0))
    egx, egy = getattr(rig, "_expr_gaze", (0.0, 0.0))
    sf_g = max(20.0, float(getattr(rig, "scale_factor", 100.0))) / 100.0
    gx_eff = (float(gx_raw) + float(tgx)) / sf_g
    gy_eff = (float(gy_raw) + float(tgy)) / sf_g
    yaw = max(-max_y, min(max_y, gx_eff * 0.08 + float(egx) * 0.145))
    pitch = max(min_p, min(max_p, -gy_eff * 0.08 - float(egy) * 0.125))
    return yaw, pitch, yaw, pitch


def resolve_facial_state_3d(
    rig: Any,
    *,
    gaze_pitch_rad: Optional[float] = None,
) -> FacialState3D:
    """
    Resolves a unified 28-AU `FacialState3D` from `SkeletonPose3D`, `Character3D`, or `PuppetCharacter`.
    """
    if rig is None:
        return FacialState3D()

    pose_obj = getattr(rig, "pose", None)
    raw_bs: Optional[Mapping[str, float]] = None
    if hasattr(rig, "blendshapes") and isinstance(getattr(rig, "blendshapes"), Mapping):
        raw_bs = getattr(rig, "blendshapes")
    elif pose_obj is not None and hasattr(pose_obj, "blendshapes") and isinstance(pose_obj.blendshapes, Mapping):
        raw_bs = pose_obj.blendshapes
    bs = _normalize_blendshape_dict(raw_bs)

    # 1. Bilateral 3D eye gaze angles (`+yaw` = right, `+pitch` = UP, `-pitch` = DOWN)
    gy_l, gp_l, gy_r, gp_r = resolve_eye_gaze_angles_3d(rig)
    if gaze_pitch_rad is not None:
        gp_ov = max(math.radians(-22.0), min(math.radians(25.0), float(gaze_pitch_rad)))
        gp_l = gp_ov
        gp_r = gp_ov
    g_pitch = 0.5 * (gp_l + gp_r)

    # 2. Eyes & brows (bilateral L/R with symmetric shorthand fallback)
    blink_sym = max(bs.get("blink", 0.0), float(getattr(rig, "blink_amount", 0.0) or 0.0))
    blink_l = _clamp01(max(blink_sym, bs.get("blink_L", 0.0)))
    blink_r = _clamp01(max(blink_sym, bs.get("blink_R", 0.0)))
    squint_sym = bs.get("squint", 0.0)
    squint_l = _clamp01(max(squint_sym, bs.get("squint_L", 0.0)))
    squint_r = _clamp01(max(squint_sym, bs.get("squint_R", 0.0)))
    wide_sym = bs.get("eye_wide", 0.0)
    wide_l = _clamp01(max(wide_sym, bs.get("eye_wide_L", 0.0)))
    wide_r = _clamp01(max(wide_sym, bs.get("eye_wide_R", 0.0)))
    lt_sym = bs.get("lid_tight", 0.0)
    lid_tight_l = _clamp01(max(lt_sym, bs.get("lid_tight_L", 0.0)))
    lid_tight_r = _clamp01(max(lt_sym, bs.get("lid_tight_R", 0.0)))
    ld_sym = bs.get("lid_droop", 0.0)
    lid_droop_l = _clamp01(max(ld_sym, bs.get("lid_droop_L", 0.0)))
    lid_droop_r = _clamp01(max(ld_sym, bs.get("lid_droop_R", 0.0)))

    bup_sym = bs.get("brow_up", 0.0)
    brow_up_l = _clamp01(max(bup_sym, bs.get("brow_up_L", 0.0)))
    brow_up_r = _clamp01(max(bup_sym, bs.get("brow_up_R", 0.0)))
    bdn_sym = bs.get("brow_down", 0.0)
    brow_dn_l = _clamp01(max(bdn_sym, bs.get("brow_down_L", 0.0)))
    brow_dn_r = _clamp01(max(bdn_sym, bs.get("brow_down_R", 0.0)))
    bin_sym = bs.get("brow_inner_up", 0.0)
    brow_in_l = _clamp01(max(bin_sym, bs.get("brow_inner_up_L", 0.0)))
    brow_in_r = _clamp01(max(bin_sym, bs.get("brow_inner_up_R", 0.0)))

    # 3. Mouth, visemes & bilateral FACS channels
    jaw = max(bs.get("jaw_open", 0.0), bs.get("mouth_open", 0.0))
    lips_part = bs.get("lips_part", 0.0)
    funnel = bs.get("mouth_funnel", 0.0)
    pucker = bs.get("mouth_pucker", 0.0)
    m_wide = bs.get("mouth_wide", 0.0)
    m_stretch = bs.get("mouth_stretch", 0.0)
    m_tight = bs.get("mouth_tight", 0.0)
    press = bs.get("mouth_press", 0.0)
    tuck = bs.get("lip_tuck", 0.0)
    tongue_l = bs.get("tongue_lift", 0.0)

    sm_sym = bs.get("mouth_smile", 0.0)
    smile_l = max(sm_sym, bs.get("mouth_smile_L", 0.0))
    smile_r = max(sm_sym, bs.get("mouth_smile_R", 0.0))
    dm_sym = bs.get("mouth_dimple", 0.0)
    dimple_l = max(dm_sym, bs.get("mouth_dimple_L", 0.0))
    dimple_r = max(dm_sym, bs.get("mouth_dimple_R", 0.0))
    fr_sym = bs.get("mouth_frown", 0.0)
    frown_l = max(fr_sym, bs.get("mouth_frown_L", 0.0))
    frown_r = max(fr_sym, bs.get("mouth_frown_R", 0.0))

    for v_let, (vj, vf, vp, vw, vpr, vt, vs) in VISEME_BLENDSHAPES.items():
        wv = _clamp01(bs.get(f"viseme_{v_let}", 0.0))
        if wv > 1e-4:
            jaw = max(jaw, wv * vj)
            funnel = max(funnel, wv * vf)
            pucker = max(pucker, wv * vp)
            m_wide = max(m_wide, wv * vw)
            press = max(press, wv * vpr)
            tuck = max(tuck, wv * vt)
            smile_l = max(smile_l, wv * vs)
            smile_r = max(smile_r, wv * vs)
            if v_let == "H":
                tongue_l = max(tongue_l, wv * 0.85)

    m_open_leg = getattr(rig, "mouth_open", None)
    v_from = getattr(rig, "mouth_viseme_from", None)
    v_to = getattr(rig, "mouth_viseme_to", None)
    v_blend = _clamp01(float(getattr(rig, "mouth_viseme_blend", 0.0) or 0.0))
    if v_from is not None or v_to is not None:
        p_a = VISEME_BLENDSHAPES.get(str(v_from or "X").upper(), VISEME_BLENDSHAPES["X"])
        p_b = VISEME_BLENDSHAPES.get(str(v_to or v_from or "X").upper(), p_a)
        vp_m = tuple((1.0 - v_blend) * a + v_blend * b for a, b in zip(p_a, p_b))
        jaw = max(jaw, vp_m[0])
        funnel = max(funnel, vp_m[1])
        pucker = max(pucker, vp_m[2])
        m_wide = max(m_wide, vp_m[3])
        press = max(press, vp_m[4])
        tuck = max(tuck, vp_m[5])
        smile_l = max(smile_l, vp_m[6])
        smile_r = max(smile_r, vp_m[6])
        if str(v_from or "").upper() == "H":
            tongue_l = max(tongue_l, (1.0 - v_blend) * 0.85)
        if str(v_to or "").upper() == "H":
            tongue_l = max(tongue_l, v_blend * 0.85)

    if m_open_leg is not None:
        jaw = max(jaw, _clamp01(float(m_open_leg)))
    m_tuck_leg = float(getattr(rig, "mouth_lip_tuck", 0.0) or 0.0)
    if m_tuck_leg > 1e-4:
        tuck = max(tuck, _clamp01(m_tuck_leg))
    m_w_leg = getattr(rig, "mouth_width", None)
    if m_w_leg is not None:
        mw_f = float(m_w_leg)
        if mw_f > 1.02:
            m_wide = max(m_wide, _clamp01((mw_f - 1.0) / 0.30))
        elif mw_f < 0.95:
            pucker = max(pucker, _clamp01((1.0 - mw_f) / 0.30))
    m_sm_leg = getattr(rig, "mouth_smile", None)
    if m_sm_leg is not None:
        ms_f = float(m_sm_leg)
        if ms_f > 0.0:
            smile_l = max(smile_l, _clamp01(ms_f))
            smile_r = max(smile_r, _clamp01(ms_f))
        elif ms_f < 0.0:
            frown_l = max(frown_l, _clamp01(-ms_f))
            frown_r = max(frown_r, _clamp01(-ms_f))

    chk_sq_sym = bs.get("cheek_squint", 0.0)
    chk_sq_l = _clamp01(max(chk_sq_sym, bs.get("cheek_squint_L", 0.0)))
    chk_sq_r = _clamp01(max(chk_sq_sym, bs.get("cheek_squint_R", 0.0)))
    lip_up_sym = bs.get("lip_upper_up", 0.0)
    lip_up_l = _clamp01(max(lip_up_sym, bs.get("lip_upper_up_L", 0.0)))
    lip_up_r = _clamp01(max(lip_up_sym, bs.get("lip_upper_up_R", 0.0)))
    lip_up_u = max(lip_up_l, lip_up_r)
    lip_lo_d = _clamp01(bs.get("lip_lower_down", 0.0))
    m_shift_raw = float(bs.get("mouth_shift", 0.0)) + float(bs.get("mouth_right", 0.0)) - float(bs.get("mouth_left", 0.0))
    m_shift = max(-1.0, min(1.0, m_shift_raw))
    n_sneer = _clamp01(bs.get("nose_sneer", 0.0))
    ch_raise = _clamp01(bs.get("chin_raise", 0.0))

    # 4. Phase 55 Calibrated Whole-Face Expression Enum Coupling
    expr = getattr(rig, "expression", None)
    if expr is None and pose_obj is not None:
        expr = getattr(pose_obj, "expression", None)
    if expr == Expression.HAPPY:
        smile_l = max(smile_l, 0.83); smile_r = max(smile_r, 0.87)
        lip_up_l = max(lip_up_l, 0.46); lip_up_r = max(lip_up_r, 0.46); lip_up_u = max(lip_up_u, 0.46)
        lip_lo_d = max(lip_lo_d, 0.54); lips_part = max(lips_part, 0.56); jaw = max(jaw, 0.05)
        chk_sq_l = max(chk_sq_l, 0.62); chk_sq_r = max(chk_sq_r, 0.65)
        squint_l = max(squint_l, 0.36); squint_r = max(squint_r, 0.38)
    elif expr == Expression.SURPRISED:
        wide_l = max(wide_l, 0.78); wide_r = max(wide_r, 0.78)
        brow_up_l = max(brow_up_l, 0.92); brow_up_r = max(brow_up_r, 0.92)
        brow_in_l = max(brow_in_l, 0.90); brow_in_r = max(brow_in_r, 0.90)
        jaw = max(jaw, 0.52); lips_part = max(lips_part, 0.84); funnel = max(funnel, 0.58)
    elif expr == Expression.ANGRY:
        brow_dn_l = max(brow_dn_l, 0.98); brow_dn_r = max(brow_dn_r, 0.98)
        lid_tight_l = max(lid_tight_l, 0.72); lid_tight_r = max(lid_tight_r, 0.72)
        squint_l = max(squint_l, 0.26); squint_r = max(squint_r, 0.26)
        n_sneer = max(n_sneer, 0.62); m_tight = max(m_tight, 0.76)
        lips_part = max(lips_part, 0.44); jaw = max(jaw, 0.18)
        lip_up_l = max(lip_up_l, 0.72); lip_up_r = max(lip_up_r, 0.72); lip_up_u = max(lip_up_u, 0.72)
        lip_lo_d = max(lip_lo_d, 0.62)
        frown_l = max(frown_l, 0.36); frown_r = max(frown_r, 0.36)
    elif expr == Expression.SAD:
        brow_in_l = max(brow_in_l, 0.92); brow_in_r = max(brow_in_r, 0.92)
        brow_dn_l = max(brow_dn_l, 0.58); brow_dn_r = max(brow_dn_r, 0.58)
        lid_droop_l = max(lid_droop_l, 0.20); lid_droop_r = max(lid_droop_r, 0.20)
        frown_l = max(frown_l, 0.88); frown_r = max(frown_r, 0.88)
        ch_raise = max(ch_raise, 0.52); press = max(press, 0.24)
    elif expr == Expression.THINKING:
        brow_dn_l = max(brow_dn_l, 0.22); brow_up_r = max(brow_up_r, 0.34)
        brow_in_r = max(brow_in_r, 0.22)
        press = max(press, 0.56); ch_raise = max(ch_raise, 0.44); pucker = max(pucker, 0.18)
        if abs(m_shift) < 1e-4:
            m_shift = 0.64

    # Automatic side-matched Duchenne AU6 cheek raiser on smiles (`> 0.25`) — brings eyes & cheeks alive!
    if smile_l > 0.25:
        _t_l = max(0.0, min(1.0, (smile_l - 0.25) / 0.68))
        chk_sq_l = max(chk_sq_l, 0.58 * (_t_l * _t_l * (3.0 - 2.0 * _t_l)))
    if smile_r > 0.25:
        _t_r = max(0.0, min(1.0, (smile_r - 0.25) / 0.68))
        chk_sq_r = max(chk_sq_r, 0.58 * (_t_r * _t_r * (3.0 - 2.0 * _t_r)))
    sm_max = max(smile_l, smile_r)
    if sm_max > 0.52:
        n_sneer = max(n_sneer, 0.16 * max(0.0, min(1.0, (sm_max - 0.52) / 0.45)))

    # Couple AU6 cheek raiser into lower-lid Duchenne squint (moderated when `eye_wide` is intentionally high like Excited!)
    if chk_sq_l > 0.05:
        squint_l = max(squint_l, 0.62 * chk_sq_l * (1.0 - 0.78 * wide_l))
    if chk_sq_r > 0.05:
        squint_r = max(squint_r, 0.62 * chk_sq_r * (1.0 - 0.78 * wide_r))

    return FacialState3D(
        blink_L=_clamp01(blink_l),
        blink_R=_clamp01(blink_r),
        squint_L=_clamp01(squint_l),
        squint_R=_clamp01(squint_r),
        eye_wide_L=_clamp01(wide_l),
        eye_wide_R=_clamp01(wide_r),
        lid_tight_L=_clamp01(lid_tight_l),
        lid_tight_R=_clamp01(lid_tight_r),
        lid_droop_L=_clamp01(lid_droop_l),
        lid_droop_R=_clamp01(lid_droop_r),
        brow_up_L=_clamp01(brow_up_l),
        brow_up_R=_clamp01(brow_up_r),
        brow_down_L=_clamp01(brow_dn_l),
        brow_down_R=_clamp01(brow_dn_r),
        brow_inner_up=_clamp01(max(brow_in_l, brow_in_r)),
        brow_inner_up_L=_clamp01(brow_in_l),
        brow_inner_up_R=_clamp01(brow_in_r),
        jaw_open=_clamp01(jaw),
        lips_part=_clamp01(lips_part),
        mouth_smile=_clamp01(max(smile_l, smile_r)),
        mouth_smile_L=_clamp01(smile_l),
        mouth_smile_R=_clamp01(smile_r),
        mouth_dimple_L=_clamp01(dimple_l),
        mouth_dimple_R=_clamp01(dimple_r),
        mouth_frown=_clamp01(max(frown_l, frown_r)),
        mouth_frown_L=_clamp01(frown_l),
        mouth_frown_R=_clamp01(frown_r),
        mouth_funnel=_clamp01(funnel),
        mouth_pucker=_clamp01(pucker),
        mouth_wide=_clamp01(m_wide),
        mouth_stretch=_clamp01(m_stretch),
        mouth_tight=_clamp01(m_tight),
        mouth_press=_clamp01(press),
        lip_tuck=_clamp01(tuck),
        tongue_lift=_clamp01(tongue_l),
        gaze_pitch_rad=float(g_pitch),
        gaze_yaw_L=float(gy_l),
        gaze_pitch_L=float(gp_l),
        gaze_yaw_R=float(gy_r),
        gaze_pitch_R=float(gp_r),
        cheek_squint_L=_clamp01(chk_sq_l),
        cheek_squint_R=_clamp01(chk_sq_r),
        lip_upper_up=_clamp01(max(lip_up_u, lip_up_l, lip_up_r)),
        lip_upper_up_L=_clamp01(lip_up_l),
        lip_upper_up_R=_clamp01(lip_up_r),
        lip_lower_down=_clamp01(lip_lo_d),
        mouth_shift=max(-1.0, min(1.0, float(m_shift))),
        nose_sneer=_clamp01(n_sneer),
        chin_raise=_clamp01(ch_raise),
    )

def _compute_lid_angular_deltas(
    sp: Any,
    state: FacialState3D,
    config: Any,
    is_right: bool,
) -> Tuple[float, float, float, float]:
    """
    Returns `(d_up_rad, d_lo_rad, up_deg, lo_deg)` at the eye center (`u_ap = 0`):
      - `AU 43` (`blink`): full airtight closure
      - `AU 41` (`lid_droop`): heavy relaxed upper-lid fatigue droop
      - `AU 5` (`eye_wide`): strong upper-lid retraction revealing sclera above iris (`Surprised`, `Fear`)
      - `AU 7` (`lid_tight`): taut straightened lower-lid raise + subtle upper glare (`Angry`, `Determined`)
      - `AU 6` (`squint`): warm curved Duchenne lower-lid cheek push
    """
    from .head import _eye_optical_params

    up_deg, lo_deg, _ = _eye_optical_params(sp, config)
    open_span = math.radians(up_deg * 1.155 + lo_deg * 1.115)
    blink = state.blink_R if is_right else state.blink_L
    squint = state.squint_R if is_right else state.squint_L
    wide = state.eye_wide_R if is_right else state.eye_wide_L
    l_tight = state.lid_tight_R if is_right else state.lid_tight_L
    l_droop = state.lid_droop_R if is_right else state.lid_droop_L

    gp_e = (state.gaze_pitch_R if is_right else state.gaze_pitch_L)
    if abs(gp_e) < 1e-6 and abs(state.gaze_pitch_rad) > 1e-6:
        gp_e = state.gaze_pitch_rad
    gaze_up_follow = (0.30 * gp_e if gp_e >= 0.0 else 0.50 * gp_e) * (1.0 - blink)
    gaze_lo_follow = (0.08 * gp_e if gp_e >= 0.0 else 0.18 * gp_e) * (1.0 - blink)
    chk_sq = state.cheek_squint_R if is_right else state.cheek_squint_L
    close_frac = 0.14 + 0.16 * chk_sq
    d_up_raw = (
        -blink * ((1.0 - close_frac) * open_span)
        - squint * (0.24 * open_span) * (1.0 - blink)
        - l_droop * (0.44 * open_span) * (1.0 - blink)
        - l_tight * (0.14 * open_span) * (1.0 - blink) * (1.0 - 0.85 * wide)
        + wide * (0.56 * open_span) * (1.0 - blink)
        + gaze_up_follow
    )
    d_lo_raw = (
        +blink * (close_frac * open_span)
        + squint * (0.48 * open_span) * (1.0 - blink)
        + l_tight * (0.28 * open_span) * (1.0 - blink)
        - l_droop * (0.04 * open_span) * (1.0 - blink)
        - wide * (0.14 * open_span) * (1.0 - blink) * (1.0 - 0.70 * l_tight)
        + gaze_lo_follow
    )
    max_close = 1.01 * open_span
    if (-d_up_raw + d_lo_raw) > max_close:
        sc = max_close / max(1e-6, -d_up_raw + d_lo_raw)
        d_up_raw *= sc
        d_lo_raw *= sc
    return float(d_up_raw), float(d_lo_raw), float(up_deg), float(lo_deg)


def _eval_exact_lid_deltas_at_u(
    u_ap: np.ndarray,
    sp: Any,
    state: FacialState3D,
    config: Any,
    is_right: bool,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Computes exact station-by-station eyelid margin angular shifts `(d_up_u, d_lo_u, ay_u, ay_l)`
    for every horizontal coordinate `u_ap in [-1, +1]`:
      - Guarantees EXACT 0.000 deg closed-fissure curve closure at `blink = 1.0` across ALL `u_ap`.
      - Models distinct anatomical profiles for `AU 5` (wide), `AU 6` (curved squint),
        `AU 7` (flat tightened glare), and `AU 41` (heavy fatigue droop).
    """
    from .head import _eye_optical_params

    up_deg, lo_deg, _ = _eye_optical_params(sp, config)
    ay_u, ay_l = _eval_palpebral_opening_vec(u_ap, up_deg * 1.160, lo_deg * 1.130, float(sp.eye_tilt_rad))
    span_u = np.maximum(0.0, ay_u - ay_l)

    blink = state.blink_R if is_right else state.blink_L
    squint = state.squint_R if is_right else state.squint_L
    wide = state.eye_wide_R if is_right else state.eye_wide_L
    l_tight = state.lid_tight_R if is_right else state.lid_tight_L
    l_droop = state.lid_droop_R if is_right else state.lid_droop_L

    chk_sq = state.cheek_squint_R if is_right else state.cheek_squint_L
    t_pos = 0.5 * (np.clip(u_ap, -1.0, 1.0) + 1.0)
    sin_env = np.clip(np.sin(math.pi * t_pos), 0.0, 1.0)
    # Neutral blink closes low (`0.14 * span_u`); smiling wink arches gently upward into a happy crescent!
    wink_arch = (0.18 * chk_sq) * (sin_env ** 0.85)
    ay_close = ay_l + (0.14 + wink_arch) * span_u
    seal_rad = math.radians(1.75) * (sin_env ** 0.65)

    open_norm = span_u / max(1e-5, math.radians(up_deg * 1.155 + lo_deg * 1.115))
    gp_e = (state.gaze_pitch_R if is_right else state.gaze_pitch_L)
    if abs(gp_e) < 1e-6 and abs(state.gaze_pitch_rad) > 1e-6:
        gp_e = state.gaze_pitch_rad
    gaze_up_follow = (0.30 * gp_e if gp_e >= 0.0 else 0.50 * gp_e) * (1.0 - blink)
    gaze_lo_follow = (0.08 * gp_e if gp_e >= 0.0 else 0.18 * gp_e) * (1.0 - blink)
    sq_arc = (sin_env ** 0.68) * (0.90 + 0.20 * t_pos)
    tight_flat = sin_env ** 0.48
    droop_prof = (0.86 + 0.26 * t_pos)

    d_up_u = (
        -blink * (ay_u - ay_close + seal_rad)
        - squint * (0.24 * span_u) * (1.0 - blink)
        - l_droop * (0.44 * span_u) * droop_prof * (1.0 - blink)
        - l_tight * (0.14 * span_u) * (1.0 - blink) * (1.0 - 0.85 * wide)
        + wide * (0.56 * span_u) * (1.0 - blink)
        + gaze_up_follow * open_norm
    )
    d_lo_u = (
        +blink * (ay_close - ay_l)
        + squint * (0.48 * span_u) * sq_arc * (1.0 - blink)
        + l_tight * (0.28 * span_u) * tight_flat * (1.0 - blink)
        - l_droop * (0.04 * span_u) * (1.0 - blink)
        - wide * (0.14 * span_u) * (1.0 - blink) * (1.0 - 0.70 * l_tight)
        + gaze_lo_follow * open_norm
    )
    max_close_u = span_u + seal_rad
    close_sum = -d_up_u + d_lo_u
    over = close_sum > max_close_u
    if np.any(over):
        sc = max_close_u[over] / np.maximum(1e-6, close_sum[over])
        d_up_u = np.array(d_up_u, dtype=np.float64, copy=True)
        d_lo_u = np.array(d_lo_u, dtype=np.float64, copy=True)
        d_up_u[over] *= sc
        d_lo_u[over] *= sc
    return d_up_u, d_lo_u, ay_u, ay_l


def eval_eyelid_shadow_drop_rad(
    sp: Any,
    state: FacialState3D,
    config: Any = None,
    *,
    is_right: bool = False,
) -> float:
    """Returns angular downward shift (radians, >0 = shadow drops down) for head-space corneal shading."""
    if not state.has_eye_motion():
        return 0.0
    d_up, _, _, _ = _compute_lid_angular_deltas(sp, state, config, is_right=is_right)
    return float(-d_up)


def eval_brow_blendshape_offsets(state: FacialState3D) -> Tuple[float, float, float, float]:
    """
    Converts `brow_up_L/R`, `brow_down_L/R`, `brow_inner_up_L/R` into `(d_lift_L, d_lift_R, d_rot_L, d_rot_R)`.
    """
    in_l = max(float(state.brow_inner_up), float(state.brow_inner_up_L))
    in_r = max(float(state.brow_inner_up), float(state.brow_inner_up_R))
    lift_l = -0.012 * state.brow_up_L + 0.011 * state.brow_down_L - 0.008 * in_l
    lift_r = -0.012 * state.brow_up_R + 0.011 * state.brow_down_R - 0.008 * in_r
    rot_l = -8.0 * in_l + 9.0 * state.brow_down_L - 5.0 * state.brow_up_L
    rot_r = +8.0 * in_r - 9.0 * state.brow_down_R + 5.0 * state.brow_up_R
    return float(lift_l), float(lift_r), float(rot_l), float(rot_r)


def eval_upper_face_muscle_offsets(
    pts: np.ndarray,
    sp: Any,
    state: FacialState3D,
    *,
    is_brow_card: bool = False,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Phase 55 Unified Continuous Forehead, Glabella & Non-Rigid Spline Eyebrow Muscle Field:
      - `AU 1` (`brow_inner_up_L/R`): Medial Frontalis lifts inner brow head upward (`+Y`) & slightly inward.
      - `AU 2` (`brow_up_L/R`): Lateral Frontalis lifts mid-to-outer brow arch upward (`+Y`).
      - `AU 4` (`brow_down_L/R`): Corrugator Supercilii + Procerus pulls medial/inner-mid brow downward (`-Y`)
        and inward (`-|X|`) while projecting the glabellar hood softly forward (`+Z`).
      - Combining `AU 1 + AU 4` (`05. SAD`, `06. CRYING`, `14. FEAR`) automatically bends both forehead skin
        AND eyebrow cards into authentic oblique inverted-V grief/terror splines!
    """
    n = len(pts)
    dx = np.zeros(n, dtype=np.float64)
    dy = np.zeros(n, dtype=np.float64)
    dz = np.zeros(n, dtype=np.float64)
    if n == 0 or not state.has_brow_motion():
        return dx, dy, dz

    rx = max(1e-4, float(sp.rx))
    ry = max(1e-4, float(sp.ry))
    cz = float(sp.head_cz)
    eye_x = max(1e-4, float(sp.eye_x))
    eye_y = float(sp.eye_y)
    eye_ory = max(1e-4, float(sp.eye_open_ry))
    brow_y = float(sp.brow_y)

    px = pts[:, 0].astype(np.float64)
    py = pts[:, 1].astype(np.float64)
    pz = pts[:, 2].astype(np.float64)
    abs_x = np.abs(px)
    sgn_x = px / np.hypot(px, 0.16 * eye_x)

    # Smooth bilateral weights (character Left = -X, Right = +X)
    w_r = _smootherstep_arr(-0.18 * eye_x, +0.18 * eye_x, px)
    w_l = 1.0 - w_r

    au1_l = max(float(state.brow_inner_up_L), float(state.brow_inner_up) if state.brow_inner_up_R < 1e-4 and state.brow_inner_up_L < 1e-4 else 0.0)
    au1_r = max(float(state.brow_inner_up_R), float(state.brow_inner_up) if state.brow_inner_up_R < 1e-4 and state.brow_inner_up_L < 1e-4 else 0.0)
    au1 = w_l * au1_l + w_r * au1_r
    au2 = w_l * float(state.brow_up_L) + w_r * float(state.brow_up_R)
    au4 = w_l * float(state.brow_down_L) + w_r * float(state.brow_down_R)

    # Vertical envelope: on forehead skin, vanish strictly above upper eyelid crease (`eye_y + 1.05 * eye_ory`)
    # so spherical eyelid closure stays 100% decoupled; on brow cards, peak cleanly right on the brow band!
    if is_brow_card:
        w_front = np.ones(n, dtype=np.float64)
        w_y_band = np.ones(n, dtype=np.float64)
        w_y_corr = np.ones(n, dtype=np.float64)
    else:
        w_front = _smootherstep_arr(cz + 0.10 * rx, cz + 0.45 * rx, pz)
        w_above_eye = _smootherstep_arr(eye_y + eye_ory * 0.98, brow_y - ry * 0.015, py)
        w_top_fade = 1.0 - _smootherstep_arr(brow_y + ry * 0.34, brow_y + ry * 0.62, py)
        w_y_band = w_above_eye * w_top_fade
        w_y_corr = w_above_eye * (1.0 - _smootherstep_arr(brow_y + ry * 0.16, brow_y + ry * 0.44, py))

    # Horizontal anatomical profiles along the brow arch (`abs_x / eye_x`):
    #   - Inner brow head (`AU 1` medial frontalis): peaks at `0.38 * eye_x`, vanishes past `1.05 * eye_x`
    #   - Outer brow arch (`AU 2` lateral frontalis): peaks at `1.12 * eye_x`, vanishes medially
    #   - Corrugator (`AU 4` brow lowerer/knitter): peaks across inner-mid brow `0.48 * eye_x`
    u_ex = abs_x / eye_x
    w_inner = np.exp(-(((u_ex - 0.36) / 0.46) ** 2))
    w_outer = np.exp(-(((u_ex - 1.12) / 0.56) ** 2)) * _smootherstep_arr(0.22, 0.72, u_ex)
    w_corr = np.exp(-(((u_ex - 0.46) / 0.58) ** 2))
    w_outer_dn = np.exp(-(((u_ex - 0.92) / 0.52) ** 2)) * _smootherstep_arr(0.30, 0.78, u_ex)

    # AU 1 (Inner Brow Raiser): strong upward pull at medial head + subtle medial knit
    dy += au1 * (0.072 * ry) * w_inner * w_y_band * w_front
    dx += -au1 * (0.016 * rx) * sgn_x * w_inner * w_y_band * w_front

    # AU 2 (Outer Brow Raiser): smooth parabolic lift across mid-outer brow arch
    dy += au2 * (0.078 * ry) * w_outer * w_y_band * w_front

    # AU 4 (Corrugator + Procerus): pulls medial/inner-mid brow DOWN & IN, projecting brow hood forward!
    # When AU 1 is also active (`05. SAD`, `06. CRYING`, `14. FEAR`), inner brow rises into oblique grief arch
    # while mid-outer brow pulls down and medial heads knit strongly inward!
    au4_dn_scale = 1.0 - 0.62 * np.minimum(1.0, au1)
    dy += -au4 * (0.068 * ry) * (w_corr * au4_dn_scale + 0.42 * w_outer_dn) * w_y_corr * w_front
    dx += -au4 * (0.052 * rx) * sgn_x * w_corr * w_y_corr * w_front
    dz += au4 * (0.022 * rx) * w_corr * w_y_corr * w_front

    return dx, dy, dz


def _rotate_eye_vertices_spherical(
    pts: np.ndarray,
    ctr: np.ndarray,
    eye_r: float,
    d_ay: np.ndarray,
    *,
    min_r_ratio: float = 1.022,
    cornea_bulge: float = 0.060,
    unfold_w: Optional[np.ndarray] = None,
    target_dome_ratio: float = 1.088,
    gaze_yaw: float = 0.0,
    gaze_pitch: float = 0.0,
) -> np.ndarray:
    """
    Rotates points `pts` around eye globe center `ctr` along local meridians by `d_ay` (radians)
    while strictly enforcing gaze-safe corneal dome spherical clearance (`>= eye_r * (min_r_ratio + c_dome)`).
    When `unfold_w` is supplied (during blinking), smoothly unfolds the indented supratarsal crease
    radially onto the smooth convex spherical eyelid dome so ZERO double-crease line appears!
    """
    rel = pts - ctr[None, :]
    r_orig = np.maximum(1e-6, np.linalg.norm(rel, axis=1))
    ax = np.arctan2(rel[:, 0], np.maximum(1e-5, rel[:, 2]))
    ay = np.arcsin(np.clip(rel[:, 1] / r_orig, -1.0, 1.0))

    ay_new = np.clip(ay + d_ay, -math.radians(78.0), math.radians(78.0))
    ca = np.cos(ay_new)
    sa = np.sin(ay_new)
    nx = ca * np.sin(ax)
    ny = sa
    nz = ca * np.cos(ax)

    cp_g, sp_g = math.cos(gaze_pitch), math.sin(gaze_pitch)
    gx_d, gy_d, gz_d = cp_g * math.sin(gaze_yaw), sp_g, cp_g * math.cos(gaze_yaw)
    cos_ang_cor = np.clip(nx * gx_d + ny * gy_d + nz * gz_d, -1.0, 1.0)
    ang_cor = np.arccos(cos_ang_cor)
    c_live = cornea_bulge * ((1.0 - _smoothstep_arr(0.0, math.radians(28.0), ang_cor)) ** 1.15)
    u_cor = np.hypot(np.abs(ax) / math.radians(44.0), np.abs(ay_new) / math.radians(33.0))
    c_base = (cornea_bulge * 0.72) * (1.0 - _smoothstep_arr(0.55, 1.08, u_cor))
    c_dome = np.maximum(c_live, c_base)
    r_safe = eye_r * (min_r_ratio + c_dome)
    r_eff = np.maximum(r_orig, r_safe)

    if unfold_w is not None:
        # Strictly OUTWARD-only supratarsal crease unfolding onto the smooth convex lid dome
        # (NEVER sucks forward medial-canthal, sub-brow, or nasal-sidewall skin inward!)
        r_dome = eye_r * (target_dome_ratio + 0.85 * c_dome)
        r_out = np.maximum(r_eff, np.maximum(r_safe, r_dome))
        r_eff = r_eff * (1.0 - unfold_w) + r_out * unfold_w

    out = np.empty_like(pts)
    out[:, 0] = ctr[0] + r_eff * nx
    out[:, 1] = ctr[1] + r_eff * ny
    out[:, 2] = ctr[2] + r_eff * nz
    return out



def _solve_harmonic_field_on_subgraph(
    n_h: int,
    L_full: Any,
    src_e: np.ndarray,
    dst_e: np.ndarray,
    e_wts: np.ndarray,
    w_sum: np.ndarray,
    pin_mask: np.ndarray,
    pin_vals: np.ndarray,
    relax_mask: np.ndarray,
    n_relax: int = 12,
) -> np.ndarray:
    """
    Solves exact Discrete Harmonic Laplace equation `L w = 0` on the welded head subgraph
    using sparse direct LU (`scipy.sparse.linalg.spsolve`, with C-vectorized NumPy Jacobi fallback),
    followed by `n_relax` boundary-preserving C2 smoothing passes across `relax_mask`.
    """
    w = pin_vals.astype(np.float64, copy=True)
    free_idx = np.nonzero(~pin_mask)[0]
    if free_idx.size > 0:
        if L_full is not None:
            from scipy.sparse.linalg import spsolve

            pin_idx = np.nonzero(pin_mask)[0]
            L_ff = L_full[free_idx][:, free_idx]
            rhs = -(L_full[free_idx][:, pin_idx] @ w[pin_idx])
            w[free_idx] = np.clip(spsolve(L_ff, rhs), 0.0, 1.0)
        else:
            for _ in range(220):
                avg = np.bincount(src_e, weights=e_wts * w[dst_e], minlength=n_h) / w_sum
                w[free_idx] = avg[free_idx]

    if n_relax > 0 and np.any(relax_mask):
        r_idx = np.nonzero(relax_mask)[0]
        for _ in range(n_relax):
            avg = np.bincount(src_e, weights=e_wts * w[dst_e], minlength=n_h) / w_sum
            w[r_idx] = 0.55 * w[r_idx] + 0.45 * avg[r_idx]
    return w


def build_facial_harmonic_weights(
    sim_verts: np.ndarray,
    sim_quads: np.ndarray,
    sp: Any,
    body_region_id: np.ndarray,
    mouth_vert_role: Optional[np.ndarray],
) -> Optional[np.ndarray]:
    """
    Precomputes 6 exact C2-smooth Discrete Harmonic Facial Basis fields `(N_sim, 6)` float32
    on the welded head mesh manifold (`L W = 0` with inverse-edge-length cotangent-like weights):
      - `col 0: w_jaw`       (TMJ mandible/chin/lower-lip hinge; 0 on upper lip/cranium, smooth through commissures)
      - `col 1: w_lip_up`    (Upper lip Cupid's-bow levator arch; 0 on lower lip & nose)
      - `col 2: w_lip_lo`    (Lower lip depressor/labiodental tuck; 0 on upper lip & chin base)
      - `col 3: w_corner`    (Commissure zygomaticus/risorius/depressor cheek field; 0 on nose/eyes/ears/chin base)
      - `col 4: w_sphincter` (Orbicularis oris radial contraction for circular OO/O; 0 on nose/eyes/ears/chin base)
      - `col 5: w_protrude`  (Localized vermilion trumpet eversion & bilabial press)

    Guarantees:
      - Zero discontinuous role-boundary jumps (`max_ext_grad` drops >6x vs analytical masks).
      - Zero hard bounding-box cutoffs anywhere on the face (strictly 0 on eyes, nose, ears, back skull & neck).
      - Mesh-resolution independent across Catmull-Clark `subdiv_levels = 0, 1, 2`.
    """
    n_sv = len(sim_verts)
    if mouth_vert_role is None or len(mouth_vert_role) != n_sv or len(sim_quads) == 0:
        return None
    h_idx = np.nonzero(body_region_id == 5)[0]
    n_h = len(h_idx)
    if n_h == 0 or not bool(np.any(mouth_vert_role[h_idx] > 0)):
        return None

    g2l = np.full(n_sv, -1, dtype=np.int32)
    g2l[h_idx] = np.arange(n_h, dtype=np.int32)

    q = np.asarray(sim_quads, dtype=np.int32)
    e_pairs = np.vstack([q[:, [0, 1]], q[:, [1, 2]], q[:, [2, 3]], q[:, [3, 0]]])
    l0 = g2l[e_pairs[:, 0]]
    l1 = g2l[e_pairs[:, 1]]
    valid = (l0 >= 0) & (l1 >= 0) & (l0 != l1)
    if not np.any(valid):
        return None
    l0, l1 = l0[valid], l1[valid]
    u_min = np.minimum(l0, l1)
    u_max = np.maximum(l0, l1)
    keys = u_min.astype(np.int64) * n_h + u_max.astype(np.int64)
    _, uniq_i = np.unique(keys, return_index=True)
    u_e, v_e = u_min[uniq_i], u_max[uniq_i]

    hv = sim_verts[h_idx].astype(np.float64)
    d_e = np.maximum(0.08, np.linalg.norm(hv[v_e] - hv[u_e], axis=1))
    w_undir = 1.0 / d_e
    src_e = np.concatenate([u_e, v_e]).astype(np.int32)
    dst_e = np.concatenate([v_e, u_e]).astype(np.int32)
    e_wts = np.concatenate([w_undir, w_undir])
    w_sum = np.maximum(1e-12, np.bincount(src_e, weights=e_wts, minlength=n_h))

    L_full = None
    try:
        from scipy.sparse import csc_matrix

        diag_idx = np.arange(n_h, dtype=np.int32)
        L_full = csc_matrix(
            (np.concatenate([w_sum, -e_wts]), (np.concatenate([diag_idx, src_e]), np.concatenate([diag_idx, dst_e]))),
            shape=(n_h, n_h),
        )
    except Exception:
        L_full = None

    vx, vy, vz = hv[:, 0], hv[:, 1], hv[:, 2]
    abs_x = np.abs(vx)
    rh = mouth_vert_role[h_idx]

    m_y = float(sp.mouth_y)
    m_hw = max(1e-4, float(sp.mouth_half_w))
    rx, ry = float(sp.rx), float(sp.ry)
    cz, rzf = float(sp.head_cz), float(sp.rz_front)
    chin_y = float(sp.chin_y)
    nose_by = float(sp.nose_base_y)
    nose_w = float(sp.nose_w)
    eye_y = float(sp.eye_y)
    eye_ory = float(sp.eye_open_ry)

    is_upper_cranium = vy >= (eye_y - eye_ory * 0.95)
    is_nose_cone = (vy >= (nose_by - ry * 0.015)) & (abs_x <= nose_w * 1.28)
    is_back_skull = vz <= (cz + rx * 0.00)
    is_lower_neck = vy <= (chin_y - ry * 0.14)
    is_outer_zero = is_upper_cranium | is_back_skull | is_lower_neck

    is_up_lip = (rh == 1) | (rh == 4)
    is_lo_lip = (rh == 2) | (rh == 5)
    is_comm = (rh == 3)
    is_bk_cav = (rh == 6)

    W_h = np.zeros((n_h, 6), dtype=np.float64)

    # 0. w_jaw: upper lip midline = 0, lower lip midline & anterior chin = 1, commissures & cheeks harmonic!
    pin0 = is_outer_zero | (is_up_lip & (abs_x <= m_hw * 0.78)) | is_nose_cone | (vy >= nose_by + ry * 0.06) | (vz <= cz - rx * 0.06)
    pin1 = (~pin0) & (
        (is_lo_lip & (abs_x <= m_hw * 0.65))
        | ((rh == 0) & (abs_x <= rx * 0.44) & (vy >= chin_y + ry * 0.02) & (vy <= m_y - ry * 0.12) & (vz > cz + rzf * 0.42))
    )
    pv = np.zeros(n_h, dtype=np.float64)
    pv[pin1] = 1.0
    W_h[:, 0] = _solve_harmonic_field_on_subgraph(
        n_h, L_full, src_e, dst_e, e_wts, w_sum, pin0 | pin1, pv,
        (~is_outer_zero) & (~is_nose_cone) & (~(is_up_lip & (abs_x <= m_hw * 0.70))) & (~(is_lo_lip & (abs_x <= m_hw * 0.45))),
        n_relax=14,
    )

    # 1. w_lip_up: upper lip midline = 1, lower lip & nose = 0, philtrum & upper corners harmonic!
    pin0 = is_outer_zero | (is_lo_lip & (abs_x <= m_hw * 0.85)) | is_bk_cav | is_nose_cone | (abs_x >= m_hw * 1.90) | (vy <= chin_y + ry * 0.08) | (vz <= cz + rzf * 0.20)
    pin1 = (~pin0) & is_up_lip & (abs_x <= m_hw * 0.52)
    pv = np.zeros(n_h, dtype=np.float64)
    pv[pin1] = 1.0
    W_h[:, 1] = _solve_harmonic_field_on_subgraph(n_h, L_full, src_e, dst_e, e_wts, w_sum, pin0 | pin1, pv, ~pin0, n_relax=12)

    # 2. w_lip_lo: lower lip midline = 1, upper lip & chin base = 0, sulcus & lower corners harmonic!
    pin0 = is_outer_zero | (is_up_lip & (abs_x <= m_hw * 0.85)) | is_bk_cav | is_nose_cone | (abs_x >= m_hw * 1.90) | (vy <= chin_y + ry * 0.06) | (vy >= nose_by - ry * 0.02) | (vz <= cz + rzf * 0.20)
    pin1 = (~pin0) & is_lo_lip & (abs_x <= m_hw * 0.52)
    pv = np.zeros(n_h, dtype=np.float64)
    pv[pin1] = 1.0
    W_h[:, 2] = _solve_harmonic_field_on_subgraph(n_h, L_full, src_e, dst_e, e_wts, w_sum, pin0 | pin1, pv, ~pin0, n_relax=12)

    # 3. w_corner: commissures = 1, lip midline = 0.08, outer cranium/masseter/jawline/nose/eyes/chin base = 0!
    # Pinning `vz <= cz + rzf * 0.28` ensures the C2 discrete harmonic field decays smoothly to 0 ahead of the
    # outer cheek silhouette (eliminating any vertical cheek ridge or normal cliff during wide mouth extensions!).
    pin0 = is_outer_zero | is_nose_cone | is_bk_cav | (vy <= chin_y + ry * 0.04) | (vz <= cz + rzf * 0.28)
    pin_mid = (~pin0) & (is_up_lip | is_lo_lip) & (abs_x <= m_hw * 0.16)
    pin1 = (~pin0) & (is_comm | (((rh == 1) | (rh == 2)) & (abs_x >= m_hw * 0.84)))
    pv = np.zeros(n_h, dtype=np.float64)
    pv[pin_mid] = 0.08
    pv[pin1] = 1.0
    W_h[:, 3] = _solve_harmonic_field_on_subgraph(n_h, L_full, src_e, dst_e, e_wts, w_sum, pin0 | pin_mid | pin1, pv, ~pin0, n_relax=18)

    # 4. w_sphincter: entire vermilion ring (`role in 1,2,3`) = 1, outer skull/eyes/nose/chin = 0; silky cheek decay!
    pin0 = is_outer_zero | is_nose_cone | is_bk_cav | (vy <= chin_y + ry * 0.02)
    pin1 = (~pin0) & ((rh == 1) | (rh == 2) | (rh == 3))
    pv = np.zeros(n_h, dtype=np.float64)
    pv[pin1] = 1.0
    W_h[:, 4] = _solve_harmonic_field_on_subgraph(n_h, L_full, src_e, dst_e, e_wts, w_sum, pin0 | pin1, pv, (~pin0) & (~pin1), n_relax=24)

    # 5. w_protrude: front vermilion pillows (`role in 1,2`) = 1, outside perioral zone = 0!
    pin0 = is_outer_zero | is_nose_cone | is_bk_cav | (abs_x >= m_hw * 1.80) | (vy <= chin_y + ry * 0.10) | (vy >= nose_by - ry * 0.01) | (vz <= cz + rzf * 0.30)
    pin1 = (~pin0) & ((rh == 1) | (rh == 2)) & (abs_x <= m_hw * 0.78)
    pv = np.zeros(n_h, dtype=np.float64)
    pv[pin1] = 1.0
    W_h[:, 5] = _solve_harmonic_field_on_subgraph(n_h, L_full, src_e, dst_e, e_wts, w_sum, pin0 | pin1, pv, ~pin0, n_relax=14)

    W = np.zeros((n_sv, 6), dtype=np.float32)
    W[h_idx] = W_h.astype(np.float32)
    return W



def apply_facial_skin_morph_rest(
    sim_verts: np.ndarray,
    sp: Any,
    state: FacialState3D,
    *,
    config: Any = None,
    head_mask: Optional[np.ndarray] = None,
    mouth_vert_role: Optional[np.ndarray] = None,
    facial_harmonic_weights: Optional[np.ndarray] = None,
    sim_tris: Optional[np.ndarray] = None,
) -> np.ndarray:
    """
    Applies mathematically monotonic 3D eyelid blink/squint/widen/gaze-follow (with supratarsal
    crease unfolding), TMJ jaw opening, and continuum C-infinity lip-sync viseme deformations in
    rest head space onto `sim_verts`.

    Returns a new float32 `(N, 3)` array (or `sim_verts` unchanged if `state.is_neutral()`).
    """
    if state.is_neutral():
        return sim_verts

    out = sim_verts.astype(np.float64, copy=True)
    if head_mask is not None:
        h_idx = np.nonzero(head_mask)[0]
    else:
        h_idx = np.arange(len(out), dtype=np.int32)
    if h_idx.size == 0:
        return sim_verts

    hv = out[h_idx]
    eye_r = float(sp.eye_r)

    # ── 1. Phase 60 Z-Invariant Radius-Compensated Smooth Spherical Eyelid Articulation ──
    if state.has_eye_motion():
        for is_r, sgn in ((False, -1.0), (True, 1.0)):
            d_up_c, d_lo_c, _, _ = _compute_lid_angular_deltas(sp, state, config, is_right=is_r)
            gy_s = state.gaze_yaw_R if is_r else state.gaze_yaw_L
            gp_s = state.gaze_pitch_R if is_r else state.gaze_pitch_L
            if max(abs(d_up_c), abs(d_lo_c), abs(gy_s), abs(gp_s)) < 1e-5:
                continue
            blink_s = state.blink_R if is_r else state.blink_L
            squint_s = state.squint_R if is_r else state.squint_L
            ctr = np.array([sgn * float(sp.eye_x), float(sp.eye_y), float(sp.eye_cz)], dtype=np.float64)
            rel = hv - ctr[None, :]
            r_all = np.linalg.norm(rel, axis=1)
            # Gate strictly to anterior eyelid shell (`r >= 0.96 * eye_r`) so deep recessed
            # conjunctival socket-floor vertices (`0.66..0.90 * eye_r`) stay tucked behind the eyeball!
            side_m = (hv[:, 0] >= 0.0) if is_r else (hv[:, 0] < 0.0)
            in_box = (
                side_m
                & (r_all >= eye_r * 0.96)
                & (rel[:, 2] > eye_r * 0.10)
                & (np.abs(rel[:, 0]) < float(sp.eye_open_rx) * 1.65)
                & (np.abs(rel[:, 1]) < float(sp.eye_open_ry) * 3.45)
            )
            loc_sel = np.nonzero(in_box)[0]
            if loc_sel.size == 0:
                continue

            pts_e = hv[loc_sel]
            rel_e = pts_e - ctr[None, :]
            r_e = np.maximum(1e-6, r_all[loc_sel])
            ay_e = np.arcsin(np.clip(rel_e[:, 1] / r_e, -1.0, 1.0))

            # Z-invariant horizontal aperture coordinate (`ring_3` medial bridge & `ring_4` waterline lock 1:1!)
            u_ap = _eval_eye_u_ap_vec(rel_e[:, 0], sgn, sp)
            d_up_u, d_lo_u, ay_u, ay_l = _eval_exact_lid_deltas_at_u(u_ap, sp, state, config, is_right=is_r)
            ay_mid = 0.5 * (ay_u + ay_l)
            is_upper = ay_e >= ay_mid

            # Radius-compensated vertical lockstep (`min(1.0, 1.06*R/r_e)`) + tight radial fade (`1.26..1.52*R`)
            # prevents forward-bridged medial `ring_3` from overshooting below the lower lid OR dragging nasal-bridge bone!
            r_comp = np.minimum(1.0, (eye_r * 1.06) / r_e)
            w_r_fade = (1.0 - _smootherstep_arr(eye_r * 1.26, eye_r * 1.60, r_e)) * r_comp

            s_up = np.clip((ay_e - (ay_u + math.radians(4.2))) / math.radians(30.0), 0.0, 1.0)
            s_lo = np.clip(((ay_l - math.radians(3.0)) - ay_e) / math.radians(34.0), 0.0, 1.0)
            w_rad_up = (1.0 - s_up) ** 1.48
            w_rad_lo = (1.0 - s_lo) ** 1.48

            d_ay_up = d_up_u * w_rad_up * w_r_fade
            d_ay_lo = d_lo_u * w_rad_lo * w_r_fade
            d_ay_split = np.where(is_upper, d_ay_up, d_ay_lo)

            # Smooth monotone non-crossing blend strictly inside the joined canthal tips (`|u_ap| > 0.84`)
            ay_u_tgt = ay_u + d_up_u * w_r_fade
            ay_l_tgt = ay_l + d_lo_u * w_r_fade
            ay_u_gap = np.maximum(ay_u_tgt, ay_l_tgt)
            tau_gap = np.clip((ay_e - ay_l) / np.maximum(1e-5, ay_u - ay_l), 0.0, 1.0)
            d_ay_gap = ((1.0 - tau_gap) * ay_l_tgt + tau_gap * ay_u_gap) - ay_e
            d_ay_mono = np.where(ay_e >= ay_u, d_ay_up, np.where(ay_e <= ay_l, d_ay_lo, d_ay_gap))
            w_corner = _smootherstep_arr(0.84, 0.98, np.abs(u_ap))
            d_ay = d_ay_split * (1.0 - w_corner) + d_ay_mono * w_corner

            active = (np.abs(d_ay) > 1e-5) | ((max(abs(gy_s), abs(gp_s)) > 1e-4) & (r_e < eye_r * 1.15))
            if np.any(active):
                act_idx = loc_sel[active]
                pts_rot = _rotate_eye_vertices_spherical(
                    hv[act_idx],
                    ctr,
                    eye_r,
                    d_ay[active],
                    min_r_ratio=1.022,
                    cornea_bulge=0.060,
                    gaze_yaw=gy_s,
                    gaze_pitch=gp_s,
                )
                # Damp artificial `+Z` bulge during blink:
                #   - Upper lid: damp large-radius medial/sub-brow skin (`r > 1.18R`)
                #   - Lower lid (Phase 68): smoothly ramp `+Z` damping along `s_lo` (`0.05..0.55`) so the
                #     lower eyelid glides cleanly into the cheek plane without forming a horizontal shelf!
                if blink_s > 1e-4:
                    dz_gain = pts_rot[:, 2] - hv[act_idx, 2]
                    w_zcap_up = _smootherstep_arr(eye_r * 1.18, eye_r * 1.32, r_e[active]) * (0.75 * blink_s)
                    w_zcap_lo = _smootherstep_arr(0.05, 0.55, s_lo[active]) * (0.95 * blink_s)
                    w_zcap = np.where(is_upper[active], w_zcap_up, w_zcap_lo)
                    pts_rot[:, 2] -= np.maximum(0.0, dz_gain) * w_zcap
                    rv_c = pts_rot - ctr[None, :]
                    rn_c = np.maximum(1e-6, np.linalg.norm(rv_c, axis=1))
                    ax_c = np.arctan2(np.abs(rv_c[:, 0]), np.maximum(1e-5, rv_c[:, 2]))
                    ay_c = np.arcsin(np.clip(np.abs(rv_c[:, 1]) / rn_c, 0.0, 1.0))
                    u_cc = np.hypot(ax_c / math.radians(44.0), ay_c / math.radians(33.0))
                    c_dc = 0.060 * (1.0 - _smoothstep_arr(0.55, 1.08, u_cc))
                    r_min = eye_r * (1.024 + c_dc)
                    need_p = rn_c < r_min
                    if np.any(need_p):
                        pts_rot[need_p] = ctr[None, :] + rv_c[need_p] * (r_min[need_p, None] / rn_c[need_p, None])
                hv[act_idx] = pts_rot

            # Phase 61/68 Decoupled Periorbital Blink Smoothing (`blink_s > 0`):
            #   (A) Upper eyelid: radial-only spherical dome smoothing (`r(ax, ay)` only -> 0 px sclera leak!)
            #   (B) Lower eyelid: delta-Z-only harmonic fairing (smooths ONLY blink `dz = z - z_rest` along the
            #       planar cheek instead of radial `r`, eliminating the puffy under-eye shelf & horizontal shadow cut!)
            if blink_s > 1e-4:
                t_pos = 0.5 * (u_ap + 1.0)
                w_canth_s = np.clip(np.sin(math.pi * t_pos), 0.0, 1.0) ** 0.45
                w_band_up = _smootherstep_arr(0.01, 0.08, s_up) * (1.0 - _smootherstep_arr(0.55, 0.95, s_up))
                w_r_up = _smootherstep_arr(eye_r * 1.03, eye_r * 1.07, r_e) * (1.0 - _smootherstep_arr(eye_r * 1.28, eye_r * 1.46, r_e))
                w_sm_up = np.where(is_upper, blink_s * w_canth_s * w_band_up * w_r_up, 0.0)

                w_canth_lo = np.clip(np.sin(math.pi * t_pos), 0.0, 1.0) ** 0.25
                w_band_lo = _smootherstep_arr(0.005, 0.06, s_lo) * (1.0 - _smootherstep_arr(0.70, 0.99, s_lo))
                w_r_lo = _smootherstep_arr(eye_r * 1.03, eye_r * 1.07, r_e) * (1.0 - _smootherstep_arr(eye_r * 1.44, eye_r * 1.68, r_e))
                w_sm_lo = np.where(~is_upper, blink_s * w_canth_lo * w_band_lo * w_r_lo, 0.0)

                if float(w_sm_up.max()) > 1e-4 or float(w_sm_lo.max()) > 1e-4:
                    rel_cur = hv[loc_sel] - ctr[None, :]
                    r_cur = np.maximum(1e-6, np.linalg.norm(rel_cur, axis=1))
                    dirs_cur = rel_cur / r_cur[:, None]
                    ax_c = np.arctan2(np.abs(dirs_cur[:, 0]), np.maximum(1e-5, dirs_cur[:, 2]))
                    ay_c = np.arcsin(np.clip(np.abs(dirs_cur[:, 1]), 0.0, 1.0))
                    u_cc = np.hypot(ax_c / math.radians(44.0), ay_c / math.radians(33.0))
                    c_dc = 0.060 * (1.0 - _smoothstep_arr(0.55, 1.08, u_cc))
                    r_min = eye_r * (1.024 + c_dc)
                    r_sm = r_cur.copy()

                    used_tris = False
                    if sim_tris is not None and len(sim_tris) > 0:
                        g_sel = h_idx[loc_sel]
                        ant_m = np.zeros(len(out), dtype=bool)
                        ant_m[g_sel] = r_e >= eye_r * 1.00
                        t_eye = sim_tris[ant_m[sim_tris[:, 0]] & ant_m[sim_tris[:, 1]] & ant_m[sim_tris[:, 2]]]
                        if len(t_eye) > 0:
                            loc_map = np.full(len(out), -1, dtype=np.int32)
                            loc_map[g_sel] = np.arange(len(loc_sel), dtype=np.int32)
                            tl = loc_map[t_eye]
                            valid_t = (tl[:, 0] >= 0) & (tl[:, 1] >= 0) & (tl[:, 2] >= 0)
                            tl = tl[valid_t]
                            if len(tl) > 0:
                                e_src = np.concatenate([tl[:, 0], tl[:, 1], tl[:, 1], tl[:, 2], tl[:, 2], tl[:, 0]])
                                e_dst = np.concatenate([tl[:, 1], tl[:, 0], tl[:, 2], tl[:, 1], tl[:, 0], tl[:, 2]])
                                n_loc = len(loc_sel)
                                deg = np.bincount(e_src, minlength=n_loc).astype(np.float64)
                                has_nb = deg > 0.5
                                # (A) Upper eyelid radial dome smoothing
                                ws_up = np.where(has_nb, 0.60 * w_sm_up, 0.0)
                                for _ in range(10):
                                    r_sum = np.bincount(e_src, weights=r_sm[e_dst], minlength=n_loc)
                                    r_avg = np.where(has_nb, r_sum / np.maximum(1.0, deg), r_sm)
                                    r_sm = np.maximum(r_min, r_sm + ws_up * (r_avg - r_sm))
                                hv[loc_sel] = ctr[None, :] + dirs_cur * r_sm[:, None]
                                # (B) Lower eyelid delta-Z harmonic fairing into anterior cheek plane
                                if float(w_sm_lo.max()) > 1e-4:
                                    dz_cur = hv[loc_sel, 2] - pts_e[:, 2]
                                    rel_xy2 = (hv[loc_sel, 0] - ctr[0]) ** 2 + (hv[loc_sel, 1] - ctr[1]) ** 2
                                    z_floor = ctr[2] + np.sqrt(np.maximum(0.0, r_min * r_min - rel_xy2))
                                    dz_floor = z_floor - pts_e[:, 2]
                                    ws_lo = np.where(has_nb, 0.58 * w_sm_lo, 0.0)
                                    for _ in range(14):
                                        dz_sum = np.bincount(e_src, weights=dz_cur[e_dst], minlength=n_loc)
                                        dz_avg = np.where(has_nb, dz_sum / np.maximum(1.0, deg), dz_cur)
                                        dz_cur = np.maximum(dz_floor, dz_cur + ws_lo * (dz_avg - dz_cur))
                                    hv[loc_sel, 2] = pts_e[:, 2] + dz_cur
                                used_tris = True

                    if not used_tris:
                        ant_i = np.nonzero(r_e >= eye_r * 1.00)[0]
                        if ant_i.size > 4:
                            d_ant = dirs_cur[ant_i]
                            cos_m = np.clip(d_ant @ d_ant.T, -1.0, 1.0)
                            sig_ang = math.radians(10.5)
                            W_k = np.exp(-np.maximum(0.0, 1.0 - cos_m) / (sig_ang * sig_ang))
                            W_k /= np.maximum(1e-8, np.sum(W_k, axis=1, keepdims=True))
                            r_a = r_sm[ant_i]
                            ws_a = 0.72 * w_sm_up[ant_i]
                            r_min_a = r_min[ant_i]
                            for _ in range(4):
                                r_a = np.maximum(r_min_a, r_a + ws_a * (W_k @ r_a - r_a))
                            r_sm[ant_i] = r_a
                        hv[loc_sel] = ctr[None, :] + dirs_cur * r_sm[:, None]

            # Subtle natural Duchenne infraorbital cheek cushion lift when squinting (`squint_s > 0`)
            if squint_s > 1e-4:
                w_sq_chk = (
                    np.exp(-(((rel_e[:, 0] * sgn - float(sp.eye_open_rx) * 0.15) / max(1e-4, float(sp.eye_open_rx) * 1.15)) ** 2))
                    * np.exp(-(((rel_e[:, 1] + float(sp.eye_open_ry) * 1.85) / max(1e-4, float(sp.eye_open_ry) * 1.25)) ** 2))
                    * _smootherstep_arr(eye_r * 0.45, eye_r * 0.90, rel_e[:, 2])
                )
                hv[loc_sel, 1] += squint_s * (0.28 * float(sp.eye_open_ry)) * w_sq_chk
                hv[loc_sel, 2] += squint_s * (0.045 * eye_r) * w_sq_chk

    # ── 1b. Phase 55 Coupled Forehead, Glabella & Brow-Ridge Skin Deformation (`AU 1`, `AU 2`, `AU 4`) ──
    if state.has_brow_motion():
        bx_f, by_f, bz_f = eval_upper_face_muscle_offsets(hv, sp, state, is_brow_card=False)
        hv[:, 0] += bx_f
        hv[:, 1] += by_f
        hv[:, 2] += bz_f

    # ── 2. Phase 55 Full Bilateral FACS Lower-Face + Cylindrical Arch-Sliding + Volume-Preserving Lips + Nasolabial PSD ──
    if state.has_mouth_motion():
        m_y = float(sp.mouth_y)
        m_hw = max(1e-4, float(sp.mouth_half_w))
        ry = float(sp.ry)
        rx = float(sp.rx)
        cz = float(sp.head_cz)
        chin_y = float(sp.chin_y)
        nose_by = float(sp.nose_base_y)
        nose_w = float(sp.nose_w)
        lf = float(getattr(sp, "lip_full", 1.0))
        hv_rest = hv.copy()

        # Resolve per-side bilateral smile/frown/dimple (respecting direct symmetric `FacialState3D(mouth_smile=...)` too!)
        sm_l = max(float(state.mouth_smile_L), float(state.mouth_smile) if state.mouth_smile_L < 1e-4 and state.mouth_smile_R < 1e-4 else 0.0)
        sm_r = max(float(state.mouth_smile_R), float(state.mouth_smile) if state.mouth_smile_L < 1e-4 and state.mouth_smile_R < 1e-4 else 0.0)
        fr_l = max(float(state.mouth_frown_L), float(state.mouth_frown) if state.mouth_frown_L < 1e-4 and state.mouth_frown_R < 1e-4 else 0.0)
        fr_r = max(float(state.mouth_frown_R), float(state.mouth_frown) if state.mouth_frown_L < 1e-4 and state.mouth_frown_R < 1e-4 else 0.0)
        dm_l = float(state.mouth_dimple_L)
        dm_r = float(state.mouth_dimple_R)
        sm_sym_min = min(sm_l, sm_r)
        sm_max = max(sm_l, sm_r)

        # Smooth bilateral masks (`x < 0` = Left, `x > 0` = Right) with smooth midline crossover
        w_side_r = _smootherstep_arr(-0.22 * m_hw, +0.22 * m_hw, hv_rest[:, 0])
        w_side_l = 1.0 - w_side_r
        sm_v = w_side_l * sm_l + w_side_r * sm_r
        fr_v = w_side_l * fr_l + w_side_r * fr_r
        dm_v = w_side_l * dm_l + w_side_r * dm_r

        # Smooth beaming open-teeth smile release (`both sides > 0.42`, suppressed by press/pucker/tuck/unilateral smirk!)
        _t_smo = max(0.0, min(1.0, (sm_sym_min - 0.42) / 0.46))
        smile_open = (
            (_t_smo * _t_smo * _t_smo * (10.0 + _t_smo * (-15.0 + 6.0 * _t_smo)))
            * (1.0 - min(1.0, float(state.mouth_press) * 1.4))
            * (1.0 - min(1.0, float(state.mouth_pucker) * 1.2 + float(state.lip_tuck)))
        )

        jaw = float(state.jaw_open)
        l_part = float(state.lips_part)
        m_str = float(state.mouth_stretch)
        m_tgh = float(state.mouth_tight)
        n_snr = float(state.nose_sneer)
        # Phase 76 Dual-Arch Smile Balance: gentle smile jaw drop (`0.11`) keeps lower incisors high near the
        # biting line, restrained upper-lip hoist (`0.44`) prevents flashing gums/tall tooth wall, and fuller
        # lower-lip depression (`0.56`) naturally reveals ~30-40% of the lower teeth alongside ~65-70% of upper teeth!
        jaw_eff = max(jaw, 0.06 * smile_open, 0.05 * l_part)
        protrude = min(1.0, 0.46 * state.mouth_funnel + 0.94 * state.mouth_pucker)
        narrow = min(1.0, 0.52 * state.mouth_funnel + 0.98 * state.mouth_pucker)
        lu_l = max(float(state.lip_upper_up_L), float(state.lip_upper_up) if state.lip_upper_up_L < 1e-4 and state.lip_upper_up_R < 1e-4 else 0.0)
        lu_r = max(float(state.lip_upper_up_R), float(state.lip_upper_up) if state.lip_upper_up_L < 1e-4 and state.lip_upper_up_R < 1e-4 else 0.0)
        au10_v = np.maximum(w_side_l * lu_l + w_side_r * lu_r, 0.48 * smile_open)
        au10_eff = float(max(lu_l, lu_r, 0.48 * smile_open))
        au16_eff = max(float(state.lip_lower_down), 0.56 * smile_open)
        stretch_h_v = np.minimum(1.0, np.maximum(sm_v, max(float(state.mouth_wide), m_str)) * (1.0 - 0.85 * narrow))

        has_harm = (facial_harmonic_weights is not None) and (len(facial_harmonic_weights) == len(out))
        if has_harm:
            W = facial_harmonic_weights[h_idx].astype(np.float64)
            w_jaw = W[:, 0]
            w_up = W[:, 1]
            w_lo = W[:, 2]
            w_co = W[:, 3]
            w_sph = W[:, 4]
            w_pro = W[:, 5]
        else:
            x_n_fb = hv_rest[:, 0] / m_hw
            abs_xn_fb = np.abs(x_n_fb)
            dy_fb = hv_rest[:, 1] - m_y
            w_fr_fb = _smootherstep_arr(cz - 0.05 * rx, cz + 0.40 * rx, hv_rest[:, 2])
            w_jaw = (
                (1.0 - _smootherstep_arr(-0.015 * ry, +0.055 * ry, dy_fb))
                * (1.0 - _smootherstep_arr(rx * 0.58, rx * 1.02, np.abs(hv_rest[:, 0])))
                * _smootherstep_arr(chin_y - 0.10 * ry, chin_y + 0.04 * ry, hv_rest[:, 1])
                * w_fr_fb
            )
            w_up = _smootherstep_arr(-0.01 * ry, 0.04 * ry, dy_fb) * np.exp(-((np.maximum(0.0, dy_fb - 0.04 * ry) / (0.12 * ry)) ** 2)) * np.exp(-((abs_xn_fb / 0.85) ** 2)) * w_fr_fb
            w_lo = _smootherstep_arr(-0.01 * ry, 0.04 * ry, -dy_fb) * np.exp(-((np.maximum(0.0, -dy_fb - 0.04 * ry) / (0.12 * ry)) ** 2)) * np.exp(-((abs_xn_fb / 0.85) ** 2)) * w_fr_fb
            w_co = np.exp(-(((abs_xn_fb - 0.98) / 0.82) ** 2)) * np.exp(-((dy_fb / (1.50 * m_hw)) ** 2)) * w_fr_fb
            w_sph = np.exp(-(np.hypot(hv_rest[:, 0] / (1.85 * m_hw), dy_fb / (1.85 * m_hw)) ** 2)) * w_fr_fb
            w_pro = np.exp(-(np.hypot(hv_rest[:, 0] / (1.15 * m_hw), dy_fb / (0.85 * m_hw)) ** 2)) * w_fr_fb

        # 2a. Exact Harmonic TMJ Jaw Hinge Rotation (`15.0 deg` max speech/laugh/shock opening)
        if jaw_eff > 1e-4:
            p_tmj = np.array([0.0, float(sp.ear_y) - 0.16 * ry, float(sp.ear_z) + 0.04 * rx], dtype=np.float64)
            jaw_rad = math.radians(15.5 * jaw_eff)
            j_sel = np.nonzero(w_jaw > 1e-4)[0]
            if j_sel.size > 0:
                ang_v = jaw_rad * w_jaw[j_sel]
                ca = np.cos(ang_v)
                sa = np.sin(ang_v)
                dy_j = hv[j_sel, 1] - p_tmj[1]
                dz_j = hv[j_sel, 2] - p_tmj[2]
                hv[j_sel, 1] = p_tmj[1] + dy_j * ca - dz_j * sa
                hv[j_sel, 2] = p_tmj[2] + dy_j * sa + dz_j * ca

        # 2b. Bilateral Surface-Conformal Cylindrical Arch Sliding + FACS Muscle Displacements
        dx = np.zeros(len(hv), dtype=np.float64)
        dy = np.zeros(len(hv), dtype=np.float64)
        dz = np.zeros(len(hv), dtype=np.float64)

        sgn_x = hv_rest[:, 0] / np.hypot(hv_rest[:, 0], 0.22 * m_hw)
        x_orb = m_hw * np.tanh(hv_rest[:, 0] / m_hw)
        w_sub_orb = 1.0 - _smootherstep_arr(
            float(sp.eye_y) - float(sp.eye_open_ry) * 2.15,
            float(sp.eye_y) - float(sp.eye_open_ry) * 0.95,
            hv_rest[:, 1],
        )
        w_front_h = _smootherstep_arr(cz, cz + 0.45 * rx, hv_rest[:, 2])

        x_n_r = hv_rest[:, 0] / m_hw
        u_cl_r = np.clip(x_n_r, -1.08, 1.08)
        part_y_r = m_y - ry * 0.008 * np.exp(-((x_n_r / 0.18) ** 2)) + ry * 0.015 * (u_cl_r * u_cl_r)
        dy_p_r = hv_rest[:, 1] - part_y_r
        lip_h_u_r = max(0.55, ry * 0.060 * lf)
        lip_h_l_r = max(0.55, ry * 0.072 * lf)

        # Phase 64 C2-Smooth Surface-Conformal Cylindrical Arch Rotation around true cranial center `(0, cz)`:
        # Pivot sits cleanly behind the `w_corner` zero-boundary (`cz + 0.28 * rz_front`) so NO Z-cutoff ever
        # shears across the outer cheek silhouette during wide smiles, laughs, fear, pain, or speech visemes!
        z_arch_c = cz
        arch_dx = hv_rest[:, 0]
        arch_dz = hv_rest[:, 2] - z_arch_c
        w_cyl_front = _smootherstep_arr(0.04 * float(sp.rz_front), 0.26 * float(sp.rz_front), arch_dz)

        if jaw > 1e-4:
            up_lift_f = 0.036 * (1.0 - 0.72 * narrow)
            lo_drop_f = 0.015 * (1.0 - 0.45 * narrow)
            dy += jaw * (up_lift_f * ry * w_up - lo_drop_f * ry * w_lo)
            dx += -jaw * 0.12 * x_orb * w_sph

        # AU 25 (Lips Part): decoupled clean central upper/lower lip parting (exposes teeth on Angry/Disgust/Pain/Happy!)
        if l_part > 1e-4:
            dy += l_part * (0.032 * ry * w_up - 0.026 * ry * w_lo)

        # Bilateral AU 12 (Zygomaticus Major) + AU 20 (Risorius / Lip Stretcher) + Wide: C2 Harmonic Cylindrical Wrap!
        # Lever-arm scaled (`0.090 / 0.082 / 0.094`) to preserve exact expressive commissure width with silky cheek falloff.
        sweep_v = np.minimum(0.74, sm_v * 0.090 + float(state.mouth_wide) * 0.082 + m_str * 0.094)
        if float(sweep_v.max()) > 1e-4:
            d_theta = sweep_v * np.tanh(arch_dx / (0.42 * m_hw)) * w_co * w_cyl_front
            cd = np.cos(d_theta)
            sd = np.sin(d_theta)
            dx += (arch_dx * cd + arch_dz * sd - arch_dx)
            dz += (-arch_dx * sd + arch_dz * cd - arch_dz)
            dz += -np.maximum(sm_v, m_str) * (0.016 * rx) * (w_co ** 1.35) * np.abs(sgn_x) * w_cyl_front

        if sm_max > 1e-4:
            # Jaw-compensated Zygomaticus corner lift: keeps LAUGHING & EXCITED corners high & joyful
            # even at deep jaw opening (`jaw_eff -> 0.78`), while staying gentle on closed/half smiles!
            dy += sm_v * (0.032 + 0.052 * jaw_eff) * ry * w_co

        # Phase 66 Surface-Conformal Cylindrical Lateral Mouth Shift (`THINKING`, `SKEPTICAL`, `CONFUSED`):
        # Slides the perioral mouth assembly smoothly along the cranial cylinder `(0, z_arch_c)` with ZERO cheek crease!
        if abs(state.mouth_shift) > 1e-4:
            d_th_sh = float(state.mouth_shift) * 0.105 * (w_sph ** 1.15) * w_cyl_front
            cs_h = np.cos(d_th_sh)
            ss_h = np.sin(d_th_sh)
            dx += (arch_dx * cs_h + arch_dz * ss_h - arch_dx)
            dz += (-arch_dx * ss_h + arch_dz * cs_h - arch_dz)

        # AU 14 (Buccinator Dimpler — `16. CONTEMPT / SMIRK`): pulls corner slightly taut & indents cheek dimple!
        if max(dm_l, dm_r) > 1e-4:
            w_dimp = (
                np.exp(-(((np.abs(hv_rest[:, 0]) - 1.22 * m_hw) / (0.34 * m_hw)) ** 2))
                * np.exp(-(((hv_rest[:, 1] - (m_y + 0.015 * ry)) / (0.068 * ry)) ** 2))
                * w_front_h
                * w_sub_orb
            )
            dz += -dm_v * (0.034 * rx) * w_dimp
            dx += -dm_v * (0.025 * m_hw) * sgn_x * w_co
            dy += dm_v * (0.018 * ry) * w_co

        # AU 20 (Lip Stretcher — `11. PAIN`, `14. FEAR`): slight downward corner pull + tense horizontal stretch!
        if m_str > 1e-4:
            dy += -m_str * (0.022 * ry) * w_co

        # Phase 81 Bilateral AU 10 (Levator Labii Superioris) with Anatomical Central-Incisor Bell Drape:
        # Lifts cleanly over the central/lateral incisors (`|x| < 0.65 * m_hw`) while tapering softly toward the
        # outer commissures so the upper lip forms a graceful bow rather than an upturned flat bar with gummy sides!
        if au10_eff > 1e-4:
            w_au10_bow = 0.38 + 0.62 * np.exp(-((hv_rest[:, 0] / (0.64 * m_hw)) ** 2))
            dy += au10_v * (0.075 * ry) * (w_up ** 1.05) * w_au10_bow
            dz += au10_v * (0.014 * rx) * w_up

        # Phase 81 Consonant Smile-Arc AU 16 (Depressor Labii Inferioris):
        # Smoothly bows downward in the center to mirror the upper incisal smile arc and frame lower teeth cleanly!
        if au16_eff > 1e-4:
            w_au16_arc = 0.64 + 0.36 * np.exp(-((hv_rest[:, 0] / (0.76 * m_hw)) ** 2))
            dy += -au16_eff * (0.048 * ry) * (w_lo ** 1.05) * w_au16_arc
            dz += -au16_eff * (0.010 * rx) * w_lo

        # Volume-preserving incompressible lip thinning (`lambda_n = lambda_t^-nu`) during stretch/smile + AU 23 tightening!
        thin_v = np.minimum(1.0, stretch_h_v + 0.85 * m_tgh)
        if float(thin_v.max()) > 1e-4:
            dy_up_band = np.clip(dy_p_r, 0.0, lip_h_u_r * 1.35)
            dy_lo_band = np.clip(-dy_p_r, 0.0, lip_h_l_r * 1.35)
            dy += -thin_v * 0.16 * dy_up_band * w_up
            dy += +thin_v * 0.13 * dy_lo_band * w_lo
            dz += -(stretch_h_v * 0.016 + m_tgh * 0.026) * rx * w_pro

        # AU 6 (Orbicularis Oculi / Duchenne Malar Cheek Pad Raise): bilateral independent L/R support!
        if state.cheek_squint_L > 1e-4 or state.cheek_squint_R > 1e-4:
            au6_v = w_side_l * float(state.cheek_squint_L) + w_side_r * float(state.cheek_squint_R)
            w_malar = (
                np.exp(-(((np.abs(hv_rest[:, 0]) - 1.20 * m_hw) / (0.86 * m_hw)) ** 2))
                * np.exp(-(((hv_rest[:, 1] - (m_y + 0.86 * m_hw)) / (0.95 * m_hw)) ** 2))
                * _smootherstep_arr(m_y + 0.04 * m_hw, m_y + 0.42 * m_hw, hv_rest[:, 1])
                * w_front_h
                * w_sub_orb
            )
            dy += au6_v * (0.062 * ry) * w_malar
            dz += au6_v * (0.052 * rx) * w_malar
            # Smooth 3D nasolabial cheek-cushion fullness when smiling/laughing (pure C2 geometry, zero wrinkle maps!)
            if sm_max > 0.25:
                w_naso = (
                    np.exp(-(((np.abs(hv_rest[:, 0]) - 1.05 * m_hw) / (0.58 * m_hw)) ** 2))
                    * np.exp(-(((hv_rest[:, 1] - (m_y + 0.56 * m_hw)) / (0.64 * m_hw)) ** 2))
                    * _smootherstep_arr(m_y + 0.14 * m_hw, m_y + 0.44 * m_hw, hv_rest[:, 1])
                    * w_front_h
                    * w_sub_orb
                )
                dz += (au6_v * sm_v) * (0.038 * rx) * w_naso
                dy += (au6_v * sm_v) * (0.024 * ry) * w_naso

        # AU 9 (Levator Labii Alaeque Nasi — Nose Wrinkler / Alar Flare for `12. DISGUST`, `11. PAIN`, `09. ANGRY`)
        flare_drive = min(1.0, 0.32 * sm_max + 0.32 * au10_eff + 0.92 * n_snr)
        if flare_drive > 1e-4:
            abs_x_h = np.abs(hv_rest[:, 0])
            w_ala = (
                np.exp(-(((abs_x_h - 0.72 * nose_w) / (0.38 * nose_w)) ** 2))
                * np.exp(-(((hv_rest[:, 1] - (nose_by + 0.025 * ry)) / (0.055 * ry)) ** 2))
                * _smootherstep_arr(0.25 * nose_w, 0.60 * nose_w, abs_x_h)
                * _smootherstep_arr(cz + 0.45 * rx, cz + 0.72 * rx, hv_rest[:, 2])
                * w_sub_orb
            )
            dx += flare_drive * (0.078 * nose_w) * np.sign(hv_rest[:, 0]) * w_ala
            dy += flare_drive * (0.028 * ry) * w_ala
            if n_snr > 1e-4:
                # Upper nasal sidewall scrunch (lifting skin toward medial canthus)
                w_nside = (
                    np.exp(-(((abs_x_h - 0.52 * nose_w) / (0.42 * nose_w)) ** 2))
                    * np.exp(-(((hv_rest[:, 1] - (nose_by + 0.14 * ry)) / (0.095 * ry)) ** 2))
                    * _smootherstep_arr(cz + 0.45 * rx, cz + 0.75 * rx, hv_rest[:, 2])
                    * w_sub_orb
                )
                dy += n_snr * (0.034 * ry) * w_nside
                dz += n_snr * (0.016 * rx) * w_nside

        # Bilateral AU 15 (Depressor Anguli Oris — Sad / Crying / Disgust / Confused)
        if max(fr_l, fr_r) > 1e-4:
            dy += -fr_v * (0.068 * ry) * w_co + fr_v * (0.008 * ry) * (w_lo + w_up)
            dx += -fr_v * (0.060 * m_hw) * sgn_x * w_co
            dz += fr_v * (0.016 * rx) * w_lo

        # AU 17 (Mentalis — Chin Raise / Grief / Pensive / Determined)
        if state.chin_raise > 1e-4:
            cr = float(state.chin_raise)
            w_ment = (
                np.exp(-((hv_rest[:, 0] / (0.85 * m_hw)) ** 2))
                * np.exp(-(((hv_rest[:, 1] - (m_y - 0.14 * ry)) / (0.11 * ry)) ** 2))
                * w_front_h
            )
            dy += cr * (0.032 * ry) * (0.46 * w_lo + 0.44 * w_up + 0.50 * w_ment)
            dz += cr * (0.028 * rx) * (0.45 * w_lo + 0.18 * w_up + 0.60 * w_ment)

        if narrow > 1e-4:
            dx += -narrow * 0.44 * x_orb * (w_sph ** 1.65)
            dy += narrow * (0.016 * ry * w_up - 0.016 * ry * w_lo)

        if protrude > 1e-4:
            dz += protrude * (0.138 * rx * w_pro + 0.032 * rx * (w_sph ** 1.45))

        if state.mouth_press > 1e-4:
            pr = state.mouth_press
            dy += pr * (-0.006 * ry * w_up + 0.006 * ry * w_lo)
            dz += -pr * (0.038 * rx) * w_pro

        if state.lip_tuck > 1e-4:
            lt = state.lip_tuck
            dz += -lt * (0.140 * rx) * w_lo
            dy += lt * (0.038 * ry * w_lo + 0.040 * ry * w_up)

        hv[:, 0] += dx
        hv[:, 1] += dy
        hv[:, 2] += dz

    out[h_idx] = hv
    return out.astype(np.float32)


def deform_eyelashes_rest(
    lash_verts: np.ndarray,
    sp: Any,
    state: FacialState3D,
    *,
    config: Any = None,
) -> np.ndarray:
    """
    Rotates upper & lower 3D eyelash cards spherically in 1:1 Z-invariant lockstep with the exact
    eyelid margin curves (`_eval_eye_u_ap_vec` + `_eval_exact_lid_deltas_at_u`) so closed eyelashes
    converge seamlessly onto the single closed lid seam with ZERO double-line split or medial crossing!
    """
    if not state.has_eye_motion() or len(lash_verts) == 0:
        return lash_verts

    out = lash_verts.astype(np.float64, copy=True)
    eye_r = float(sp.eye_r)

    for is_r, sgn in ((False, -1.0), (True, 1.0)):
        d_up_c, d_lo_c, _, _ = _compute_lid_angular_deltas(sp, state, config, is_right=is_r)
        if max(abs(d_up_c), abs(d_lo_c)) < 1e-5:
            continue
        blink_s = state.blink_R if is_r else state.blink_L
        side_idx = np.nonzero((out[:, 0] >= 0.0) if is_r else (out[:, 0] < 0.0))[0]
        if side_idx.size == 0:
            continue

        ctr = np.array([sgn * float(sp.eye_x), float(sp.eye_y), float(sp.eye_cz)], dtype=np.float64)
        rel = out[side_idx] - ctr[None, :]
        r = np.maximum(1e-6, np.linalg.norm(rel, axis=1))
        ay = np.arcsin(np.clip(rel[:, 1] / r, -1.0, 1.0))

        u_ap = _eval_eye_u_ap_vec(rel[:, 0], sgn, sp)
        d_up_u, d_lo_u, ay_u, ay_l = _eval_exact_lid_deltas_at_u(u_ap, sp, state, config, is_right=is_r)
        ay_mid = 0.5 * (ay_u + ay_l)
        is_up_l = ay >= ay_mid

        r_comp = np.minimum(1.0, (eye_r * 1.06) / r)
        tip_w = _smoothstep_arr(eye_r * 1.14, eye_r * 1.26, r)
        up_relax = -blink_s * math.radians(2.2) * tip_w
        lo_tuck = +blink_s * math.radians(1.6) * tip_w
        d_ay = np.where(is_up_l, d_up_u * r_comp + up_relax, d_lo_u * r_comp + lo_tuck)

        out[side_idx] = _rotate_eye_vertices_spherical(
            out[side_idx], ctr, eye_r, d_ay, min_r_ratio=1.048, cornea_bulge=0.056,
        )
    return out.astype(np.float32)


def deform_eye_wet_rest(
    wet_verts: np.ndarray,
    sp: Any,
    state: FacialState3D,
    *,
    config: Any = None,
) -> np.ndarray:
    """
    Smoothly elevates the lower tear meniscus in exact Z-invariant lockstep with `_eval_exact_lid_deltas_at_u`
    and tucks BOTH the lower meniscus and medial lacrimal caruncle cleanly behind closed eyelid skin during blink
    while strictly honoring `>= 1.022 * eye_r` globe clearance!
    """
    if not state.has_eye_motion() or len(wet_verts) == 0:
        return wet_verts

    out = wet_verts.astype(np.float64, copy=True)
    eye_r = float(sp.eye_r)

    for is_r, sgn in ((False, -1.0), (True, 1.0)):
        _, d_lo_c, _, _ = _compute_lid_angular_deltas(sp, state, config, is_right=is_r)
        if abs(d_lo_c) < 1e-5:
            continue
        side_idx = np.nonzero((out[:, 0] >= 0.0) if is_r else (out[:, 0] < 0.0))[0]
        if side_idx.size == 0:
            continue

        ctr = np.array([sgn * float(sp.eye_x), float(sp.eye_y), float(sp.eye_cz)], dtype=np.float64)
        rel = out[side_idx] - ctr[None, :]
        u_ap = _eval_eye_u_ap_vec(rel[:, 0], sgn, sp)
        _, d_lo_u, _, _ = _eval_exact_lid_deltas_at_u(u_ap, sp, state, config, is_right=is_r)
        w_men = _smootherstep_arr(-0.82, -0.45, u_ap)
        d_ay = d_lo_u * w_men
        blink_s = state.blink_R if is_r else state.blink_L
        active = (np.abs(d_ay) > 1e-5) | (blink_s > 1e-4)
        if np.any(active):
            act_i = side_idx[active]
            rot_w = _rotate_eye_vertices_spherical(
                out[act_i], ctr, eye_r, d_ay[active], min_r_ratio=1.022, cornea_bulge=0.056,
            )
            if blink_s > 1e-4:
                rel_w = rot_w - ctr[None, :]
                r_w = np.maximum(1e-6, np.linalg.norm(rel_w, axis=1, keepdims=True))
                tuck_r = (0.045 * eye_r) * blink_s
                r_tucked = np.maximum(eye_r * 1.022, r_w - tuck_r)
                rot_w = ctr[None, :] + rel_w * (r_tucked / r_w)
            out[act_i] = rot_w
    return out.astype(np.float32)


def compute_mouth_interior_colors(
    base_colors: np.ndarray,
    state: FacialState3D,
    *,
    part_ranges: Optional[Mapping[str, Tuple[int, int]]] = None,
    mouth_verts: Optional[np.ndarray] = None,
    sp: Optional[Any] = None,
) -> np.ndarray:
    """
    Modulates 3D mouth interior vertex colors by real intra-oral light admission AND
    Phase 78 per-vertex overhanging-lip contact shadows:
      - Closed lips (`jaw_open ~ 0`): deep oral occlusion (`x 0.16`) so zero white enamel pixel can ever
        bleed through a grazing sub-pixel edge.
      - Pursed `"OO"` (`mouth_pucker -> 1`): shadowed interior (`x 0.30`).
      - Open smiles, laughs & speech: when `mouth_verts` (head-local deformed oral mesh) and `sp`
        (`HeadLandmarkSpecs`) are provided, evaluates the active upper/lower lip aperture curves
        `y_up_lip(x)` & `y_lo_lip(x)` and casts a smooth, warm burgundy contact shadow immediately
        beneath the overhanging upper lip (`0.34 -> 1.00` over `0.62u`) and above the lower lip
        (`0.64 -> 1.00` over `0.36u`), permanently preventing gums from ever glowing brighter than
        or dissolving into the foreground lips!
    """
    if len(base_colors) == 0:
        return base_colors

    _t_o = max(0.0, min(1.0, (float(state.jaw_open) - 0.06) / (0.52 - 0.06)))
    open_l = _t_o * _t_o * _t_o * (10.0 + _t_o * (-15.0 + 6.0 * _t_o))
    sm_l_c = max(float(state.mouth_smile_L), float(state.mouth_smile) if state.mouth_smile_L < 1e-4 and state.mouth_smile_R < 1e-4 else 0.0)
    sm_r_c = max(float(state.mouth_smile_R), float(state.mouth_smile) if state.mouth_smile_L < 1e-4 and state.mouth_smile_R < 1e-4 else 0.0)
    _t_sm = max(0.0, min(1.0, (min(sm_l_c, sm_r_c) - 0.42) / 0.46))
    smile_l = (
        (_t_sm * _t_sm * _t_sm * (10.0 + _t_sm * (-15.0 + 6.0 * _t_sm)))
        * (1.0 - min(1.0, float(state.mouth_press) * 1.4))
    )
    part_l = max(0.0, min(1.0, (float(state.lips_part) - 0.14) / 0.52)) * 0.90
    tuck_l = max(0.0, min(1.0, (float(state.lip_tuck) - 0.20) / 0.55)) * 0.85
    pucker_occl = 1.0 - 0.82 * min(1.0, float(state.mouth_pucker) + 0.32 * float(state.mouth_funnel))
    light_in = max(0.0, min(1.0, max(open_l, 0.92 * smile_l, part_l, tuck_l) * pucker_occl))

    out_c = base_colors.astype(np.float32, copy=True)
    if not part_ranges:
        s_all = 0.16 + 0.80 * light_in
        out_c[:, :3] *= np.float32(s_all)
        return out_c

    # Warm chroma-preserving oral bounce attenuation: light inside a human mouth picks up warm
    # coral/red bounce from lips, cheeks & tongue (never cool grey linear scaling!).
    # Phase 84 Matched Upper/Lower Enamel Shading: both arches share the same intrinsic ivory
    # light scale (`0.81` vs `0.79`) with gentle warm-neutral shadow exponents (`0.93/0.98/1.03`)
    # so lower teeth match upper teeth hue instead of shifting yellow-brown!
    part_scales = {
        "upper_teeth": 0.16 + 0.81 * light_in,
        "upper_gums":  0.16 + 0.78 * light_in,
        "lower_teeth": 0.16 + 0.79 * light_in,
        "lower_gums":  0.15 + 0.74 * light_in,
        "tongue":      0.14 + 0.72 * light_in,
        "backdrop":    0.20 + 0.30 * light_in,
    }
    for pname, sc in part_scales.items():
        if pname in part_ranges:
            s0, s1 = part_ranges[pname]
            if pname in ("upper_teeth", "lower_teeth"):
                s_r = np.float32(sc ** 0.93)
                s_g = np.float32(sc ** 0.98)
                s_b = np.float32(sc ** 1.03)
                out_c[s0:s1, 0] *= s_r
                out_c[s0:s1, 1] *= s_g
                out_c[s0:s1, 2] *= s_b
            else:
                out_c[s0:s1, :3] *= np.float32(sc)

    # Phase 78 Analytical Overhanging-Lip Contact Shadow (head-local & rotation-invariant!):
    # Darkens gums & cervical tooth necks right behind/under the overhanging upper lip edge and
    # right above the lower lip edge, guaranteeing crisp physical lip-to-gum separation in every expression!
    if mouth_verts is not None and sp is not None and len(mouth_verts) == len(out_c):
        ry = max(1e-4, float(sp.ry))
        rx = max(1e-4, float(sp.rx))
        m_y = float(sp.mouth_y)
        m_hw = max(1e-4, float(sp.mouth_half_w))
        mv = mouth_verts.astype(np.float64)

        # Compute exact analytical deformed upper/lower lip aperture edges `y_up_lip(x)` & `y_lo_lip(x)`
        # synchronized 1:1 with `apply_facial_skin_morph_rest`!
        jaw = float(state.jaw_open)
        l_part = float(state.lips_part)
        jaw_eff = max(jaw, 0.06 * smile_l, 0.05 * l_part)
        lu_l = max(float(state.lip_upper_up_L), float(state.lip_upper_up) if state.lip_upper_up_L < 1e-4 and state.lip_upper_up_R < 1e-4 else 0.0)
        lu_r = max(float(state.lip_upper_up_R), float(state.lip_upper_up) if state.lip_upper_up_L < 1e-4 and state.lip_upper_up_R < 1e-4 else 0.0)
        au10_l = max(lu_l, 0.48 * smile_l)
        au10_r = max(lu_r, 0.48 * smile_l)
        au16_e = max(float(state.lip_lower_down), 0.56 * smile_l)
        sm_sym = 0.5 * (sm_l_c + sm_r_c)

        # Effective smiling mouth half-width (`m_hw` expands with AU 12 / wide)
        m_hw_eff = m_hw * (1.0 + 0.18 * sm_sym + 0.12 * float(state.mouth_wide))

        # Approximate vertical TMJ jaw drop at the mouth midline (`~16u * sin(15.5 deg * jaw_eff)`)
        p_tmj_z = float(sp.ear_z) + 0.04 * rx
        lever_z = max(10.0, (float(sp.head_cz) + float(sp.rz_front)) - p_tmj_z)
        jaw_drop_y = lever_z * math.sin(math.radians(15.5 * jaw_eff))

        # Base upper-lip bottom edge lift & lower-lip top edge drop at midline
        dy_up_base = (
            l_part * (0.032 * ry)
            + jaw * (0.014 * ry)
            - float(state.mouth_press) * (0.006 * ry)
        )
        dy_lo_base = (
            -jaw_drop_y
            - l_part * (0.026 * ry)
            - jaw * (0.022 * ry)
            - au16_e * (0.044 * ry)
            + float(state.chin_raise) * (0.018 * ry)
        )

        # Apply smooth contact shadow to gums & teeth (preserving warm coral/ivory chroma!)
        for pname in ("upper_gums", "upper_teeth", "lower_teeth", "lower_gums"):
            if pname not in part_ranges:
                continue
            s0, s1 = part_ranges[pname]
            px = mv[s0:s1, 0]
            py = mv[s0:s1, 1]
            u_x = np.clip(px / m_hw_eff, -1.0, 1.0)
            w_r_x = _smootherstep_arr(-0.18, +0.18, u_x)
            au10_x = (1.0 - w_r_x) * au10_l + w_r_x * au10_r
            # Rest Cupid's-bow seam contour + smile corner elevation
            part_y_x = m_y - ry * 0.008 * np.exp(-((u_x / 0.18) ** 2)) + ry * 0.015 * (u_x * u_x)
            arch_env = np.maximum(0.0, 1.0 - (u_x * u_x)) ** 0.55
            corner_lift = sm_sym * (0.032 + 0.052 * jaw_eff) * ry * (np.abs(u_x) ** 1.4)

            y_up_lip_x = part_y_x + (dy_up_base + au10_x * (0.075 * ry) * (0.38 + 0.62 * np.exp(-((px / (0.64 * m_hw)) ** 2)))) * (0.35 + 0.65 * arch_env) + corner_lift
            y_lo_lip_x = part_y_x + dy_lo_base * (0.28 + 0.72 * arch_env) + corner_lift * 0.75

            # 1. Phase 79 Soft Natural Upper-Lip Overhang Contact Shadow:
            # Creates a gentle physical depth step below the overhanging upper lip WITHOUT crushing gums black!
            d_below_up = y_up_lip_x - py
            t_up_sh = _smootherstep_arr(-0.04, 0.52, d_below_up)
            if pname == "upper_gums":
                # Subtle warm crease right under lip rim (`0.60`), warming cleanly to healthy coral (`0.94`) on papillae!
                sh_up = 0.60 + 0.34 * t_up_sh
            elif pname == "upper_teeth":
                # Gentle cervical shadow (`0.68 -> 1.00`) so tooth crowns gleam naturally below the gumline!
                sh_up = 0.68 + 0.32 * t_up_sh
            elif pname == "lower_teeth":
                # Avoid double-darkening lower mid-crown (let `sh_overbite` cast the subtle upper-incisal shadow!)
                sh_up = 0.94 + 0.06 * _smootherstep_arr(0.10, 1.15, d_below_up)
            else:
                sh_up = 0.82 + 0.18 * _smootherstep_arr(0.10, 1.15, d_below_up)

            # 2. Gentle lower-lip contact shadow (keeps lower teeth closely matched to upper teeth!)
            d_above_lo = py - y_lo_lip_x
            t_lo_sh = _smootherstep_arr(-0.04, 0.40, d_above_lo)
            if pname == "lower_gums":
                sh_lo = 0.64 + 0.32 * t_lo_sh
            elif pname == "lower_teeth":
                sh_lo = 0.88 + 0.12 * t_lo_sh
            else:
                sh_lo = np.ones_like(py)

            # 3. Phase 84 Subtle Upper-Arch-on-Lower-Teeth Overhang Cast Shadow:
            # Keeps natural ~8-12% depth dimness & narrow incisal shadow right under the upper biting edge
            # without darkening or browning the entire lower tooth crown!
            if pname == "lower_teeth" and "upper_teeth" in part_ranges:
                u_a_l = np.clip(np.abs(px) / max(1e-4, m_hw * 0.96), 0.0, 1.0)
                y_up_bite_x = (m_y - ry * 0.029) + ry * 0.028 * (u_a_l ** 1.55)
                d_below_ut = y_up_bite_x - py
                close_w = 1.0 - _smootherstep_arr(0.18, 0.45, np.full_like(py, jaw_eff))
                sh_overbite = 1.0 - close_w * 0.22 * (1.0 - _smootherstep_arr(-0.08, 0.26, d_below_ut))
            else:
                sh_overbite = np.ones_like(py)

            # 4. Gentle lateral mouth-corner pocket occlusion (`|u_x| -> 1.0`)
            sh_corner = 1.0 - 0.22 * _smootherstep_arr(0.72, 1.04, np.abs(u_x))

            sh_tot = np.clip(sh_up * sh_lo * sh_overbite * sh_corner, 0.38, 1.0)
            if pname in ("upper_teeth", "lower_teeth"):
                # Warm-neutral enamel shadow exponents (preserves identical clean ivory hue across both arches!)
                out_c[s0:s1, 0] *= (sh_tot ** 0.94).astype(np.float32)
                out_c[s0:s1, 1] *= (sh_tot ** 0.98).astype(np.float32)
                out_c[s0:s1, 2] *= (sh_tot ** 1.03).astype(np.float32)
            else:
                # Chroma-preserving warm coral-rose shadow on gums
                out_c[s0:s1, 0] *= (sh_tot ** 0.82).astype(np.float32)
                out_c[s0:s1, 1] *= (sh_tot ** 0.96).astype(np.float32)
                out_c[s0:s1, 2] *= (sh_tot ** 1.06).astype(np.float32)

    return out_c


def deform_mouth_interior_rest(
    mouth_verts: np.ndarray,
    sp: Any,
    state: FacialState3D,
    *,
    part_ranges: Optional[Mapping[str, Tuple[int, int]]] = None,
) -> np.ndarray:
    """
    Articulates the Phase 44 studio 3D oral assembly in head space:
      - `upper_gums` & `upper_teeth`: stay rigidly anchored to the maxilla.
      - `lower_gums` & `lower_teeth`: pivot cleanly around the anatomical TMJ condyle (`22 deg * jaw_open`).
      - `tongue`: follows 82% of the TMJ jaw drop, lifts its anterior tip toward the upper alveolar ridge
        on alveolar `H` (`L`/`TH`, `state.tongue_lift > 0`), and retracts slightly on pursed `F` (`OO`/`UW`).
      - `backdrop`: expands downward softly with the lower jaw so no throat gap ever appears.
    """
    if (state.jaw_open < 1e-4 and state.tongue_lift < 1e-4 and state.mouth_smile < 0.42 and state.lips_part < 1e-4) or len(mouth_verts) == 0:
        return mouth_verts

    out = mouth_verts.astype(np.float64, copy=True)
    ry = float(sp.ry)
    rx = float(sp.rx)
    p_tmj = np.array([0.0, float(sp.ear_y) - 0.16 * ry, float(sp.ear_z) + 0.04 * rx], dtype=np.float64)

    def _rot_tmj(idx_slice: slice, rad: float) -> None:
        if rad <= 1e-6:
            return
        ca, sa = math.cos(rad), math.sin(rad)
        dy_l = out[idx_slice, 1] - p_tmj[1]
        dz_l = out[idx_slice, 2] - p_tmj[2]
        out[idx_slice, 1] = p_tmj[1] + dy_l * ca - dz_l * sa
        out[idx_slice, 2] = p_tmj[2] + dy_l * sa + dz_l * ca

    sm_l_i = max(float(state.mouth_smile_L), float(state.mouth_smile) if state.mouth_smile_L < 1e-4 and state.mouth_smile_R < 1e-4 else 0.0)
    sm_r_i = max(float(state.mouth_smile_R), float(state.mouth_smile) if state.mouth_smile_L < 1e-4 and state.mouth_smile_R < 1e-4 else 0.0)
    _t_smo_i = max(0.0, min(1.0, (min(sm_l_i, sm_r_i) - 0.42) / 0.46))
    _sm_open_i = (
        (_t_smo_i * _t_smo_i * _t_smo_i * (10.0 + _t_smo_i * (-15.0 + 6.0 * _t_smo_i)))
        * (1.0 - min(1.0, float(state.mouth_press) * 1.4))
        * (1.0 - min(1.0, float(state.mouth_pucker) * 1.2 + float(state.lip_tuck)))
    )
    jaw_rad = math.radians(15.5 * max(float(state.jaw_open), 0.06 * _sm_open_i, 0.05 * float(state.lips_part)))
    if part_ranges:
        # Phase 80 Rigify-Style Posterior-Gum Dental Hinge + Anatomical Condylar Glide:
        # Pivots `lower_gums` & `lower_teeth` around an intra-oral hinge seated right behind the rear ends
        # of the lower gum arch (`z_pivot = z_molar_back - 0.16 * rx`, `y_pivot = mouth_y + 0.04 * ry`).
        # For normal smiles/speech, pure hinge rotation drops front incisors 1:1 with the chin while molars
        # drop only ~48% as much (`gap_front > gap_molar`); for extreme wide openings (`Viseme D AA`, `SHOCKED`),
        # caps hinge tilt at `21 deg` (keeping labial normals forward) and adds smooth condylar vertical glide
        # (`dy_glide`) so front lower teeth stay 100% locked to the lower lip!
        p_dental = p_tmj
        dental_rad = jaw_rad
        dy_glide = 0.0
        if jaw_rad > 1e-6 and "lower_teeth" in part_ranges:
            lt0_h, lt1_h = part_ranges["lower_teeth"]
            lt_pts = out[lt0_h:lt1_h]
            z_front_lt = float(lt_pts[:, 2].max())
            z_back_lt = float(lt_pts[:, 2].min())
            y_front_lt = float(lt_pts[int(np.argmax(lt_pts[:, 2])), 1])
            p_dental = np.array([0.0, float(sp.mouth_y) + 0.04 * ry, z_back_lt - 0.16 * rx], dtype=np.float64)
            ca_t, sa_t = math.cos(jaw_rad), math.sin(jaw_rad)
            y_tmj_new = p_tmj[1] + (y_front_lt - p_tmj[1]) * ca_t - (z_front_lt - p_tmj[2]) * sa_t
            dy_target = max(0.0, y_front_lt - y_tmj_new)
            dy0_d = y_front_lt - p_dental[1]
            dz0_d = max(1.0, z_front_lt - p_dental[2])
            max_dental_rad = math.radians(21.0)
            dental_rad = min(max_dental_rad, math.asin(max(0.0, min(0.85, dy_target / dz0_d))))
            for _ in range(2):
                cd_i, sd_i = math.cos(dental_rad), math.sin(dental_rad)
                y_cur = p_dental[1] + dy0_d * cd_i - dz0_d * sd_i
                err = y_cur - (y_front_lt - dy_target)
                deriv = -dy0_d * sd_i - dz0_d * cd_i
                if abs(deriv) > 1e-6:
                    dental_rad = max(0.0, min(max_dental_rad, dental_rad - err / deriv))
            cd_f, sd_f = math.cos(dental_rad), math.sin(dental_rad)
            dy_achieved = y_front_lt - (p_dental[1] + dy0_d * cd_f - dz0_d * sd_f)
            dy_glide = max(0.0, dy_target - dy_achieved)

        def _rot_dental(idx_slice: slice, rad: float, glide_scale: float = 1.0) -> None:
            if rad <= 1e-6 and dy_glide <= 1e-6:
                return
            ca, sa = math.cos(rad), math.sin(rad)
            dy_l = out[idx_slice, 1] - p_dental[1]
            dz_l = out[idx_slice, 2] - p_dental[2]
            out[idx_slice, 1] = p_dental[1] + dy_l * ca - dz_l * sa - dy_glide * glide_scale
            out[idx_slice, 2] = p_dental[2] + dy_l * sa + dz_l * ca

        for key in ("lower_gums", "lower_teeth"):
            if key in part_ranges:
                s0, s1 = part_ranges[key]
                _rot_dental(slice(s0, s1), dental_rad, 1.0)

        if "tongue" in part_ranges:
            t0, t1 = part_ranges["tongue"]
            _rot_dental(slice(t0, t1), dental_rad * 0.82, 0.82)
            pts_t = out[t0:t1]
            z_max_t = float(pts_t[:, 2].max())
            z_min_t = float(pts_t[:, 2].min())
            t_tip = np.clip((pts_t[:, 2] - z_min_t) / max(1e-4, z_max_t - z_min_t), 0.0, 1.0)
            if state.tongue_lift > 1e-4:
                w_tip = t_tip ** 1.45
                out[t0:t1, 1] += state.tongue_lift * (0.125 * ry) * w_tip
                out[t0:t1, 2] += state.tongue_lift * (0.075 * rx) * w_tip
            if state.mouth_pucker > 1e-4:
                out[t0:t1, 2] -= state.mouth_pucker * (0.045 * rx) * t_tip

        if "backdrop" in part_ranges and jaw_rad > 1e-6:
            b0, b1 = part_ranges["backdrop"]
            m_low = out[b0:b1, 1] < float(sp.mouth_y)
            if np.any(m_low):
                ca, sa = math.cos(jaw_rad * 0.55), math.sin(jaw_rad * 0.55)
                sub = out[b0:b1]
                dy_b = sub[m_low, 1] - p_tmj[1]
                dz_b = sub[m_low, 2] - p_tmj[2]
                sub[m_low, 1] = p_tmj[1] + dy_b * ca - dz_b * sa
                sub[m_low, 2] = p_tmj[2] + dy_b * sa + dz_b * ca
    elif len(out) >= 52:
        _rot_tmj(slice(26, 52), jaw_rad)

    return out.astype(np.float32)


__all__ = [
    "ARKIT_TO_CANONICAL_BLENDSHAPE",
    "EXPRESSION_HEAD_ATTITUDE_3D",
    "EXPRESSION_PRESETS_3D",
    "FACS_MATRIX_16_SPECS",
    "FacialState3D",
    "VISEME_BLENDSHAPES",
    "apply_facial_skin_morph_rest",
    "build_facial_harmonic_weights",
    "compute_mouth_interior_colors",
    "deform_eye_wet_rest",
    "deform_eyelashes_rest",
    "deform_mouth_interior_rest",
    "eval_brow_blendshape_offsets",
    "eval_eyelid_shadow_drop_rad",
    "eval_upper_face_muscle_offsets",
    "resolve_eye_gaze_angles_3d",
    "resolve_facial_state_3d",
]
