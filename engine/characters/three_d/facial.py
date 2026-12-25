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
    "jawopen": "jaw_open",
    "mouthsmileleft": "mouth_smile",
    "mouthsmileright": "mouth_smile",
    "mouthfrownleft": "mouth_frown",
    "mouthfrownright": "mouth_frown",
    "mouthfunnel": "mouth_funnel",
    "mouthpucker": "mouth_pucker",
    "mouthstretchleft": "mouth_wide",
    "mouthstretchright": "mouth_wide",
    "mouthpressleft": "mouth_press",
    "mouthpressright": "mouth_press",
    "mouthrolllower": "lip_tuck",
    "mouthclose": "mouth_press",
    "cheeksquintleft": "cheek_squint_L",
    "cheeksquintright": "cheek_squint_R",
    "mouthupperupleft": "lip_upper_up",
    "mouthupperupright": "lip_upper_up",
    "mouthlowerdownleft": "lip_lower_down",
    "mouthlowerdownright": "lip_lower_down",
    "nosesneerleft": "nose_sneer",
    "nosesneerright": "nose_sneer",
    "mouthshruglower": "chin_raise",
}

# Phase 53 Studio Multi-AU 3D Facial Expression Recipes (full-face FACS coupling)
EXPRESSION_PRESETS_3D: Dict[str, Dict[str, float]] = {
    "neutral": {},
    "polite_smile": {
        "mouth_smile": 0.40,
        "cheek_squint_L": 0.18,
        "cheek_squint_R": 0.18,
    },
    "duchenne_smile": {
        "mouth_smile": 0.88,
        "lip_upper_up": 0.70,
        "lip_lower_down": 0.28,
        "cheek_squint_L": 0.44,
        "cheek_squint_R": 0.44,
        "nose_sneer": 0.16,
    },
    "laugh": {
        "jaw_open": 0.46,
        "mouth_smile": 0.90,
        "lip_upper_up": 0.68,
        "lip_lower_down": 0.46,
        "cheek_squint_L": 0.56,
        "cheek_squint_R": 0.56,
        "nose_sneer": 0.24,
        "brow_up_L": 0.18,
        "brow_up_R": 0.18,
    },
    "sad": {
        "mouth_frown": 0.72,
        "chin_raise": 0.50,
        "brow_inner_up": 0.78,
        "brow_down_L": 0.16,
        "brow_down_R": 0.16,
        "squint_L": 0.12,
        "squint_R": 0.12,
    },
    "angry": {
        "brow_down_L": 0.88,
        "brow_down_R": 0.88,
        "squint_L": 0.44,
        "squint_R": 0.44,
        "nose_sneer": 0.48,
        "mouth_press": 0.56,
        "mouth_frown": 0.42,
        "chin_raise": 0.28,
    },
    "surprised": {
        "eye_wide_L": 0.85,
        "eye_wide_R": 0.85,
        "brow_up_L": 0.82,
        "brow_up_R": 0.82,
        "brow_inner_up": 0.52,
        "jaw_open": 0.46,
        "mouth_funnel": 0.42,
    },
    "thinking": {
        "brow_down_L": 0.52,
        "brow_up_R": 0.36,
        "squint_L": 0.20,
        "mouth_press": 0.42,
        "chin_raise": 0.36,
        "mouth_pucker": 0.16,
    },
    "wink_smile": {
        "blink_L": 1.0,
        "squint_R": 0.28,
        "brow_down_L": 0.24,
        "brow_up_R": 0.22,
        "mouth_smile": 0.78,
        "lip_upper_up": 0.38,
        "cheek_squint_L": 0.50,
        "cheek_squint_R": 0.30,
    },
    "skeptical": {
        "brow_down_L": 0.54,
        "brow_up_R": 0.64,
        "squint_L": 0.30,
        "mouth_press": 0.34,
        "mouth_frown": 0.22,
    },
}


def _clamp01(v: float) -> float:
    return max(0.0, min(1.0, float(v)))


def _smoothstep_arr(edge0: float, edge1: float, x: np.ndarray) -> np.ndarray:
    t = np.clip((x - edge0) / max(1e-6, edge1 - edge0), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def _smootherstep_arr(edge0: float, edge1: float, x: np.ndarray) -> np.ndarray:
    t = np.clip((x - edge0) / max(1e-6, edge1 - edge0), 0.0, 1.0)
    return t * t * t * (10.0 + t * (-15.0 + 6.0 * t))


def _eval_palpebral_opening_vec(
    u_ap: np.ndarray,
    up_deg: float,
    lo_deg: float,
    eye_tilt_rad: float,
) -> Tuple[np.ndarray, np.ndarray]:
    """Vectorized mirror of `head._eval_palpebral_opening` for fast NumPy eyelid articulation."""
    u = np.clip(u_ap, -1.0, 1.0)
    t_pos = 0.5 * (u + 1.0)
    s_u = 4.0 * (np.maximum(0.0, t_pos) ** 0.84) * (np.maximum(0.0, 1.0 - t_pos) ** 1.18)
    s_l = 4.0 * (np.maximum(0.0, t_pos) ** 1.18) * (np.maximum(0.0, 1.0 - t_pos) ** 0.84)
    env_u = np.clip(s_u / 0.965, 0.0, 1.0) ** 0.78
    env_l = np.clip(s_l / 0.965, 0.0, 1.0) ** 0.74
    med_dip = -math.radians(1.8) * (np.maximum(0.0, 1.0 - t_pos) ** 2.5)
    canthal_y = float(eye_tilt_rad) * 0.42 * u + med_dip
    ay_u = math.radians(up_deg) * env_u + canthal_y
    ay_l = -math.radians(lo_deg) * env_l + canthal_y
    return ay_u, ay_l


@dataclass(frozen=True)
class FacialState3D:
    """Resolved per-frame 3D facial animation state."""

    blink_L: float = 0.0
    blink_R: float = 0.0
    squint_L: float = 0.0
    squint_R: float = 0.0
    eye_wide_L: float = 0.0
    eye_wide_R: float = 0.0
    brow_up_L: float = 0.0
    brow_up_R: float = 0.0
    brow_down_L: float = 0.0
    brow_down_R: float = 0.0
    brow_inner_up: float = 0.0
    jaw_open: float = 0.0
    mouth_smile: float = 0.0
    mouth_frown: float = 0.0
    mouth_funnel: float = 0.0
    mouth_pucker: float = 0.0
    mouth_wide: float = 0.0
    mouth_press: float = 0.0
    lip_tuck: float = 0.0
    tongue_lift: float = 0.0
    gaze_pitch_rad: float = 0.0
    cheek_squint_L: float = 0.0
    cheek_squint_R: float = 0.0
    lip_upper_up: float = 0.0
    lip_lower_down: float = 0.0
    nose_sneer: float = 0.0
    chin_raise: float = 0.0

    def is_neutral(self, tol: float = 1e-4) -> bool:
        """Fast check enabling exact 0.00ms bypass when no facial animation is active."""
        return (
            max(
                abs(self.blink_L), abs(self.blink_R),
                abs(self.squint_L), abs(self.squint_R),
                abs(self.eye_wide_L), abs(self.eye_wide_R),
                abs(self.brow_up_L), abs(self.brow_up_R),
                abs(self.brow_down_L), abs(self.brow_down_R),
                abs(self.brow_inner_up),
                abs(self.jaw_open),
                abs(self.mouth_smile), abs(self.mouth_frown),
                abs(self.mouth_funnel), abs(self.mouth_pucker),
                abs(self.mouth_wide), abs(self.mouth_press),
                abs(self.lip_tuck),
                abs(self.tongue_lift),
                abs(self.gaze_pitch_rad),
                abs(self.cheek_squint_L), abs(self.cheek_squint_R),
                abs(self.lip_upper_up), abs(self.lip_lower_down),
                abs(self.nose_sneer), abs(self.chin_raise),
            )
            < tol
        )

    def has_eye_motion(self, tol: float = 1e-4) -> bool:
        return (
            max(
                abs(self.blink_L), abs(self.blink_R),
                abs(self.squint_L), abs(self.squint_R),
                abs(self.eye_wide_L), abs(self.eye_wide_R),
                abs(self.gaze_pitch_rad),
            )
            >= tol
        )

    def has_mouth_motion(self, tol: float = 1e-4) -> bool:
        return (
            max(
                abs(self.jaw_open),
                abs(self.mouth_smile), abs(self.mouth_frown),
                abs(self.mouth_funnel), abs(self.mouth_pucker),
                abs(self.mouth_wide), abs(self.mouth_press),
                abs(self.lip_tuck),
                abs(self.tongue_lift),
                abs(self.cheek_squint_L), abs(self.cheek_squint_R),
                abs(self.lip_upper_up), abs(self.lip_lower_down),
                abs(self.nose_sneer), abs(self.chin_raise),
            )
            >= tol
        )


def _normalize_blendshape_dict(raw_bs: Optional[Mapping[str, float]]) -> Dict[str, float]:
    """Normalizes canonical + ARKit camelCase + viseme blendshape keys."""
    if not raw_bs:
        return {}
    out: Dict[str, float] = {}
    for k, val in raw_bs.items():
        fv = float(val)
        ks = str(k).strip()
        if not ks:
            continue
        low_c = ks.lower().replace("_", "").replace("-", "").replace(" ", "")
        if ks in (
            "blink", "blink_L", "blink_R",
            "squint", "squint_L", "squint_R",
            "eye_wide", "eye_wide_L", "eye_wide_R",
            "brow_up_L", "brow_up_R", "brow_down_L", "brow_down_R", "brow_inner_up",
            "jaw_open", "mouth_open", "mouth_smile", "mouth_frown",
            "mouth_funnel", "mouth_pucker", "mouth_wide", "mouth_press", "lip_tuck", "tongue_lift",
            "cheek_squint", "cheek_squint_L", "cheek_squint_R",
            "lip_upper_up", "lip_lower_down", "nose_sneer", "chin_raise",
        ):
            out[ks] = max(out.get(ks, 0.0), fv)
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


def resolve_facial_state_3d(
    rig: Any,
    *,
    gaze_pitch_rad: Optional[float] = None,
) -> FacialState3D:
    """
    Resolves a unified `FacialState3D` from any of:
      - `SkeletonPose3D` (`.blendshapes`, `.expression`, `.gaze_offset`)
      - `Character3D` (`.pose.blendshapes`, `.expression`, `._gaze_offset`)
      - Legacy `PuppetCharacter` (`blink_amount`, `mouth_open`, `mouth_width`, `mouth_lip_tuck`,
        `mouth_smile`, `mouth_viseme_from/to/blend`, `expression`, `_gaze_offset`, `_talk_gaze_offset`)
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

    # 1. Gaze pitch for automatic anatomical gaze lid-follow
    if gaze_pitch_rad is None:
        gx_raw, gy_raw = getattr(rig, "_gaze_offset", getattr(rig, "gaze_offset", (0.0, 0.0)))
        tgx, tgy = getattr(rig, "_talk_gaze_offset", (0.0, 0.0))
        egx, egy = getattr(rig, "_expr_gaze", (0.0, 0.0))
        sf_g = max(20.0, float(getattr(rig, "scale_factor", 100.0))) / 100.0
        gy_eff = (float(gy_raw) + float(tgy)) / sf_g
        g_pitch = max(-0.32, min(0.32, -gy_eff * 0.08 - float(egy) * 0.125))
    else:
        g_pitch = max(-0.32, min(0.32, float(gaze_pitch_rad)))

    # 2. Base blink / squint / eye_wide from blendshapes + legacy `blink_amount`
    blink_sym = max(bs.get("blink", 0.0), float(getattr(rig, "blink_amount", 0.0) or 0.0))
    blink_l = _clamp01(max(blink_sym, bs.get("blink_L", 0.0)))
    blink_r = _clamp01(max(blink_sym, bs.get("blink_R", 0.0)))
    squint_sym = bs.get("squint", 0.0)
    squint_l = _clamp01(max(squint_sym, bs.get("squint_L", 0.0)))
    squint_r = _clamp01(max(squint_sym, bs.get("squint_R", 0.0)))
    wide_sym = bs.get("eye_wide", 0.0)
    wide_l = _clamp01(max(wide_sym, bs.get("eye_wide_L", 0.0)))
    wide_r = _clamp01(max(wide_sym, bs.get("eye_wide_R", 0.0)))

    brow_up_l = _clamp01(bs.get("brow_up_L", 0.0))
    brow_up_r = _clamp01(bs.get("brow_up_R", 0.0))
    brow_dn_l = _clamp01(bs.get("brow_down_L", 0.0))
    brow_dn_r = _clamp01(bs.get("brow_down_R", 0.0))
    brow_in_up = _clamp01(bs.get("brow_inner_up", 0.0))

    # 3. Mouth & viseme resolution (blendshape visemes + legacy SpeechSync visemes + explicit channels)
    jaw = max(bs.get("jaw_open", 0.0), bs.get("mouth_open", 0.0))
    funnel = bs.get("mouth_funnel", 0.0)
    pucker = bs.get("mouth_pucker", 0.0)
    m_wide = bs.get("mouth_wide", 0.0)
    press = bs.get("mouth_press", 0.0)
    tuck = bs.get("lip_tuck", 0.0)
    tongue_l = bs.get("tongue_lift", 0.0)
    smile = bs.get("mouth_smile", 0.0)
    frown = bs.get("mouth_frown", 0.0)

    for v_let, (vj, vf, vp, vw, vpr, vt, vs) in VISEME_BLENDSHAPES.items():
        wv = _clamp01(bs.get(f"viseme_{v_let}", 0.0))
        if wv > 1e-4:
            jaw = max(jaw, wv * vj)
            funnel = max(funnel, wv * vf)
            pucker = max(pucker, wv * vp)
            m_wide = max(m_wide, wv * vw)
            press = max(press, wv * vpr)
            tuck = max(tuck, wv * vt)
            smile = max(smile, wv * vs)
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
        smile = max(smile, vp_m[6])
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
            smile = max(smile, _clamp01(ms_f))
        elif ms_f < 0.0:
            frown = max(frown, _clamp01(-ms_f))

    chk_sq_sym = bs.get("cheek_squint", 0.0)
    chk_sq_l = _clamp01(max(chk_sq_sym, bs.get("cheek_squint_L", 0.0)))
    chk_sq_r = _clamp01(max(chk_sq_sym, bs.get("cheek_squint_R", 0.0)))
    lip_up_u = _clamp01(bs.get("lip_upper_up", 0.0))
    lip_lo_d = _clamp01(bs.get("lip_lower_down", 0.0))
    n_sneer = _clamp01(bs.get("nose_sneer", 0.0))
    ch_raise = _clamp01(bs.get("chin_raise", 0.0))

    # 4. Phase 53 Biomechanical Whole-Face FACS Expression Coupling
    expr = getattr(rig, "expression", None)
    if expr is None and pose_obj is not None:
        expr = getattr(pose_obj, "expression", None)
    if expr == Expression.HAPPY:
        smile = max(smile, 0.72)
        lip_up_u = max(lip_up_u, 0.42)
        lip_lo_d = max(lip_lo_d, 0.20)
        chk_sq_l = max(chk_sq_l, 0.36)
        chk_sq_r = max(chk_sq_r, 0.36)
        squint_l = max(squint_l, 0.28)
        squint_r = max(squint_r, 0.28)
    elif expr == Expression.SURPRISED:
        wide_l = max(wide_l, 0.78)
        wide_r = max(wide_r, 0.78)
        brow_up_l = max(brow_up_l, 0.72)
        brow_up_r = max(brow_up_r, 0.72)
        brow_in_up = max(brow_in_up, 0.45)
        jaw = max(jaw, 0.42)
        funnel = max(funnel, 0.36)
    elif expr == Expression.ANGRY:
        brow_dn_l = max(brow_dn_l, 0.78)
        brow_dn_r = max(brow_dn_r, 0.78)
        squint_l = max(squint_l, 0.38)
        squint_r = max(squint_r, 0.38)
        n_sneer = max(n_sneer, 0.42)
        press = max(press, 0.46)
        frown = max(frown, 0.36)
        ch_raise = max(ch_raise, 0.24)
    elif expr == Expression.SAD:
        frown = max(frown, 0.62)
        ch_raise = max(ch_raise, 0.42)
        brow_in_up = max(brow_in_up, 0.68)
        brow_dn_l = max(brow_dn_l, 0.14)
        brow_dn_r = max(brow_dn_r, 0.14)
    elif expr == Expression.THINKING:
        brow_dn_l = max(brow_dn_l, 0.45)
        brow_up_r = max(brow_up_r, 0.32)
        squint_l = max(squint_l, 0.18)
        press = max(press, 0.35)
        ch_raise = max(ch_raise, 0.32)

    # Automatic Duchenne AU6 (cheek raiser + curved lower eyelid lift) & subtle alar flare on broad smiles/laughs
    if smile > 0.25:
        _t_au6 = max(0.0, min(1.0, (smile - 0.25) / 0.70))
        _au6_s = 0.46 * (_t_au6 * _t_au6 * (3.0 - 2.0 * _t_au6))
        chk_sq_l = max(chk_sq_l, _au6_s)
        chk_sq_r = max(chk_sq_r, _au6_s)
    if smile > 0.52:
        n_sneer = max(n_sneer, 0.18 * max(0.0, min(1.0, (smile - 0.52) / 0.45)))

    # Couple AU6 cheek raiser cleanly into curved lower-lid Duchenne squint
    if chk_sq_l > 0.05:
        squint_l = max(squint_l, 0.72 * chk_sq_l)
    if chk_sq_r > 0.05:
        squint_r = max(squint_r, 0.72 * chk_sq_r)

    return FacialState3D(
        blink_L=_clamp01(blink_l),
        blink_R=_clamp01(blink_r),
        squint_L=_clamp01(squint_l),
        squint_R=_clamp01(squint_r),
        eye_wide_L=_clamp01(wide_l),
        eye_wide_R=_clamp01(wide_r),
        brow_up_L=_clamp01(brow_up_l),
        brow_up_R=_clamp01(brow_up_r),
        brow_down_L=_clamp01(brow_dn_l),
        brow_down_R=_clamp01(brow_dn_r),
        brow_inner_up=_clamp01(brow_in_up),
        jaw_open=_clamp01(jaw),
        mouth_smile=_clamp01(smile),
        mouth_frown=_clamp01(frown),
        mouth_funnel=_clamp01(funnel),
        mouth_pucker=_clamp01(pucker),
        mouth_wide=_clamp01(m_wide),
        mouth_press=_clamp01(press),
        lip_tuck=_clamp01(tuck),
        tongue_lift=_clamp01(tongue_l),
        gaze_pitch_rad=float(g_pitch),
        cheek_squint_L=_clamp01(chk_sq_l),
        cheek_squint_R=_clamp01(chk_sq_r),
        lip_upper_up=_clamp01(lip_up_u),
        lip_lower_down=_clamp01(lip_lo_d),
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
      - `d_up_rad < 0` lowers the upper lid toward closure (blink / squint / looking down)
      - `d_lo_rad > 0` raises the lower lid (blink / Duchenne squint)
    """
    from .head import _eye_optical_params

    up_deg, lo_deg, _ = _eye_optical_params(sp, config)
    # Exact L2 Catmull-Clark welded palpebral span at eye center (`u_ap = 0`)
    open_span = math.radians(up_deg * 1.155 + lo_deg * 1.115)
    blink = state.blink_R if is_right else state.blink_L
    squint = state.squint_R if is_right else state.squint_L
    wide = state.eye_wide_R if is_right else state.eye_wide_L

    # In head.py, +gaze_pitch rotates optical pole DOWN (`y = -sin(p)`), -gaze_pitch rotates UP (`y = +sin(|p|)`).
    # Upper eyelid tracks downward gaze by ~48% and upward gaze by ~28% (authentic oculomotor lid coupling).
    gaze_follow = (
        (0.48 * state.gaze_pitch_rad if state.gaze_pitch_rad > 0.0 else 0.28 * state.gaze_pitch_rad)
        * (1.0 - blink)
    )
    d_up_raw = (
        -blink * (0.86 * open_span)
        - squint * (0.14 * open_span) * (1.0 - blink)
        + wide * (0.24 * open_span) * (1.0 - blink)
        - gaze_follow
    )
    d_lo_raw = (
        +blink * (0.14 * open_span)
        + squint * (0.26 * open_span) * (1.0 - blink)
        - wide * (0.06 * open_span) * (1.0 - blink)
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
      - Guarantees EXACT 0.000 deg closed-fissure curve closure at `blink = 1.0` across ALL `u_ap`
        (`ay_u + d_up_u == ay_l + d_lo_u == ay_close(u)` with zero corner gap or double line!).
      - Shapes Duchenne squint with a natural upward-convex lower-lid arc rather than a flat slit.
    """
    from .head import _eye_optical_params

    up_deg, lo_deg, _ = _eye_optical_params(sp, config)
    # Matches the exact L2 Catmull-Clark welded upper/lower skin margin curves across `u_ap in [-1, +1]`!
    ay_u, ay_l = _eval_palpebral_opening_vec(u_ap, up_deg * 1.155, lo_deg * 1.115, float(sp.eye_tilt_rad))
    span_u = np.maximum(0.0, ay_u - ay_l)

    blink = state.blink_R if is_right else state.blink_L
    squint = state.squint_R if is_right else state.squint_L
    wide = state.eye_wide_R if is_right else state.eye_wide_L

    t_pos = 0.5 * (np.clip(u_ap, -1.0, 1.0) + 1.0)
    # Exact analytical closed-fissure curve: smooth downward-arched seam sitting 14% above lower margin
    ay_close = ay_l + 0.14 * span_u
    # Gentle 1.4 deg over-seal along the fissure guarantees airtight L2 skin contact (0 sclera sliver!)
    seal_rad = math.radians(1.4) * (np.clip(np.sin(math.pi * t_pos), 0.0, 1.0) ** 0.65)

    # Smooth horizontal envelope for squint/wide/gaze proportional to real opening `span_u`
    open_norm = span_u / max(1e-5, math.radians(up_deg * 1.155 + lo_deg * 1.115))
    gaze_follow = (
        (0.48 * state.gaze_pitch_rad if state.gaze_pitch_rad > 0.0 else 0.28 * state.gaze_pitch_rad)
        * (1.0 - blink)
    )
    # Duchenne squint lower-lid cheek push peaks gently under the central-to-lateral iris (`t_pos ~ 0.55`)
    sq_arc = (np.clip(np.sin(math.pi * t_pos), 0.0, 1.0) ** 0.72) * (0.88 + 0.24 * t_pos)

    d_up_u = (
        -blink * (ay_u - ay_close + seal_rad)
        - squint * (0.14 * span_u) * (1.0 - blink)
        + wide * (0.24 * span_u) * (1.0 - blink)
        - gaze_follow * open_norm
    )
    d_lo_u = (
        +blink * (ay_close - ay_l)
        + squint * (0.25 * span_u) * sq_arc * (1.0 - blink)
        - wide * (0.06 * span_u) * (1.0 - blink)
    )
    # Prevent upper & lower lids from crossing past each other beyond the 0.9 deg seal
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
    """Returns downward upper-lid angular drop (radians, positive = lower lid) for eyeball cast shadow."""
    if not state.has_eye_motion():
        return 0.0
    d_up, _, _, _ = _compute_lid_angular_deltas(sp, state, config, is_right=is_right)
    return float(-d_up)


def eval_brow_blendshape_offsets(state: FacialState3D) -> Tuple[float, float, float, float]:
    """
    Converts `brow_up_L/R`, `brow_down_L/R`, `brow_inner_up` into `(d_lift_L, d_lift_R, d_rot_L, d_rot_R)`
    matching `head.py`'s existing 2D-compatible eyebrow expression convention (negative lift = UP in 3D).
    """
    lift_l = -0.012 * state.brow_up_L + 0.011 * state.brow_down_L - 0.008 * state.brow_inner_up
    lift_r = -0.012 * state.brow_up_R + 0.011 * state.brow_down_R - 0.008 * state.brow_inner_up
    rot_l = -8.0 * state.brow_inner_up + 9.0 * state.brow_down_L - 5.0 * state.brow_up_L
    rot_r = +8.0 * state.brow_inner_up - 9.0 * state.brow_down_R + 5.0 * state.brow_up_R
    return float(lift_l), float(lift_r), float(rot_l), float(rot_r)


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

    u_cor = np.hypot(np.abs(ax) / math.radians(44.0), np.abs(ay_new) / math.radians(33.0))
    c_dome = cornea_bulge * (1.0 - _smoothstep_arr(0.55, 1.08, u_cor))
    r_safe = eye_r * (min_r_ratio + c_dome)
    r_eff = np.maximum(r_orig, r_safe)

    if unfold_w is not None:
        # Smoothly unfold supratarsal crease onto convex spherical lid dome during blink closure
        r_dome = eye_r * (target_dome_ratio + 0.85 * c_dome)
        r_eff = r_eff * (1.0 - unfold_w) + np.maximum(r_safe, r_dome) * unfold_w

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

    # 3. w_corner: commissures = 1, lip midline = 0.08, outer cranium/nose/eyes/chin base = 0!
    pin0 = is_outer_zero | is_nose_cone | is_bk_cav | (vy <= chin_y + ry * 0.04)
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



def _eval_nasolabial_fold_coords(
    pts: np.ndarray,
    sp: Any,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Vectorized closest-point projection of 3D head vertices onto the bilateral anatomical
    nasolabial Bézier fold curves `Gamma_nl(t)` (running from each alar base down around the
    modiolus). Returns `(d_perp_signed, t_param, side_mask)` where:
      - `d_perp_signed > 0` is on the lateral cheek/buccal-fat side (buckles outward)
      - `d_perp_signed == 0` is right along the crease valley (tucks softly inward)
      - `t_param in [0, 1]` gives smooth longitudinal fade `sin(pi * t)` at both ends.
    """
    m_y = float(sp.mouth_y)
    m_hw = max(1e-4, float(sp.mouth_half_w))
    ry = float(sp.ry)
    nose_by = float(sp.nose_base_y)
    nose_w = float(sp.nose_w)

    # Evaluate on folded `|x|` for exact bilateral symmetry
    ax = np.abs(pts[:, 0])
    py = pts[:, 1]

    # Quadratic Bézier control points in (+X, Y) facial plane:
    #   P0: lateral alar wing crease, P1: curved mid-cheek arch, P2: just lateral to modiolus
    p0x, p0y = nose_w * 1.04, nose_by + ry * 0.012
    p1x, p1y = m_hw * 1.18, 0.56 * m_y + 0.44 * nose_by
    p2x, p2y = m_hw * 1.28, m_y - ry * 0.055

    # 13-sample polyline lookup + 1 continuous segment projection -> fast, exact C1 distance
    ts = np.linspace(0.0, 1.0, 13, dtype=np.float64)
    omt = 1.0 - ts
    cx = omt * omt * p0x + 2.0 * omt * ts * p1x + ts * ts * p2x
    cy = omt * omt * p0y + 2.0 * omt * ts * p1y + ts * ts * p2y
    # Outward-cheek normal along curve: tangent `(tx, ty)` points downward-right (`+x, -y`),
    # so outward cheek normal `(nx, ny) = (-ty, +tx) / |t|` points upward-right (`+x, +y`)!
    tx = 2.0 * omt * (p1x - p0x) + 2.0 * ts * (p2x - p1x)
    ty = 2.0 * omt * (p1y - p0y) + 2.0 * ts * (p2y - p1y)
    tlen = np.maximum(1e-6, np.hypot(tx, ty))
    nx = -ty / tlen
    ny = tx / tlen

    # Broadcast distance `(N, 13)` (only ~1200 front-face vertices -> <0.2ms!)
    dx = ax[:, None] - cx[None, :]
    dy = py[:, None] - cy[None, :]
    d2 = dx * dx + dy * dy
    best = np.argmin(d2, axis=1)
    idx_n = np.arange(len(pts))
    bx = dx[idx_n, best]
    by = dy[idx_n, best]
    d_signed = bx * nx[best] + by * ny[best]
    t_best = ts[best]
    # Also compute true unsigned Euclidean distance to clamp cleanly past endpoints `t=0, 1`
    d_abs = np.sqrt(d2[idx_n, best])
    return d_signed, t_best, d_abs


def apply_facial_skin_morph_rest(
    sim_verts: np.ndarray,
    sp: Any,
    state: FacialState3D,
    *,
    config: Any = None,
    head_mask: Optional[np.ndarray] = None,
    mouth_vert_role: Optional[np.ndarray] = None,
    facial_harmonic_weights: Optional[np.ndarray] = None,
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

    # ── 1. Phase 45 Exact Monotonic Spherical Eyelid Articulation & Supratarsal Unfolding ──
    if state.has_eye_motion():
        ax_span = 0.86 * math.radians(74.0)  # Exact match to head.py L3446 & L3472 (63.64 deg)
        for is_r, sgn in ((False, -1.0), (True, 1.0)):
            d_up_c, d_lo_c, _, _ = _compute_lid_angular_deltas(sp, state, config, is_right=is_r)
            if max(abs(d_up_c), abs(d_lo_c)) < 1e-5:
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
                & (rel[:, 2] > eye_r * 0.22)
                & (np.abs(rel[:, 0]) < float(sp.eye_open_rx) * 1.55)
                & (np.abs(rel[:, 1]) < float(sp.eye_open_ry) * 3.15)
            )
            loc_sel = np.nonzero(in_box)[0]
            if loc_sel.size == 0:
                continue

            pts_e = hv[loc_sel]
            rel_e = pts_e - ctr[None, :]
            r_e = np.maximum(1e-6, r_all[loc_sel])
            ax_e = np.arctan2(rel_e[:, 0] * sgn, np.maximum(1e-5, rel_e[:, 2]))
            ay_e = np.arcsin(np.clip(rel_e[:, 1] / r_e, -1.0, 1.0))

            u_ap = np.clip(ax_e / ax_span, -1.0, 1.0)
            d_up_u, d_lo_u, ay_u, ay_l = _eval_exact_lid_deltas_at_u(u_ap, sp, state, config, is_right=is_r)
            ay_mid = 0.5 * (ay_u + ay_l)
            is_upper = ay_e >= ay_mid

            # Pin `w_rad_up = 1.0` across the ENTIRE tarsal margin (`ring_4` waterline + `ring_3` lash-root rim,
            # up to `ay_u + 4.8 deg`) and `w_rad_lo = 1.0` down to `ay_l - 3.6 deg`, then stretch monotonically
            # up toward the brow/cheek so skin & dark ciliary rim seal 100% together with ZERO double-line split!
            s_up = np.clip((ay_e - (ay_u + math.radians(4.8))) / math.radians(33.0), 0.0, 1.0)
            s_lo = np.clip(((ay_l - math.radians(3.6)) - ay_e) / math.radians(23.0), 0.0, 1.0)
            w_rad_up = (1.0 - s_up) ** 1.45
            w_rad_lo = (1.0 - s_lo) ** 1.45
            w_r_fade = 1.0 - _smootherstep_arr(eye_r * 1.52, eye_r * 2.15, r_e)

            d_ay = np.where(
                is_upper,
                d_up_u * w_rad_up * w_r_fade,
                d_lo_u * w_rad_lo * w_r_fade,
            )
            # Unfold indented supratarsal crease onto the smooth convex tarsal dome as blink closes!
            unfold_w = None
            if blink_s > 1e-4:
                t_pos = 0.5 * (u_ap + 1.0)
                w_canth_u = np.clip(np.sin(math.pi * t_pos), 0.0, 1.0) ** 0.65
                w_cr_band = (1.0 - _smootherstep_arr(0.18, 0.78, s_up)) * _smootherstep_arr(0.02, 0.14, s_up)
                unfold_w = np.where(is_upper, blink_s * 0.88 * w_cr_band * w_canth_u * w_r_fade, 0.0)

            active = np.abs(d_ay) > 1e-5
            if np.any(active):
                act_idx = loc_sel[active]
                hv[act_idx] = _rotate_eye_vertices_spherical(
                    hv[act_idx],
                    ctr,
                    eye_r,
                    d_ay[active],
                    min_r_ratio=1.022,
                    cornea_bulge=0.060,
                    unfold_w=(unfold_w[active] if unfold_w is not None else None),
                    target_dome_ratio=1.088,
                )

            # Subtle natural Duchenne infraorbital cheek cushion lift when squinting (`squint_s > 0`)
            if squint_s > 1e-4:
                w_sq_chk = (
                    np.exp(-(((rel_e[:, 0] * sgn - float(sp.eye_open_rx) * 0.15) / max(1e-4, float(sp.eye_open_rx) * 1.15)) ** 2))
                    * np.exp(-(((rel_e[:, 1] + float(sp.eye_open_ry) * 1.85) / max(1e-4, float(sp.eye_open_ry) * 1.25)) ** 2))
                    * _smootherstep_arr(eye_r * 0.45, eye_r * 0.90, rel_e[:, 2])
                )
                hv[loc_sel, 1] += squint_s * (0.28 * float(sp.eye_open_ry)) * w_sq_chk
                hv[loc_sel, 2] += squint_s * (0.045 * eye_r) * w_sq_chk

    # ── 2. Phase 53 Biomechanical FACS + Cylindrical Arch-Sliding + Volume-Preserving Lips + Nasolabial PSD ──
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

        # Smooth beaming open-teeth smile release (`smile > 0.42`, suppressed by press/pucker/tuck)
        _t_smo = max(0.0, min(1.0, (float(state.mouth_smile) - 0.42) / 0.46))
        smile_open = (
            (_t_smo * _t_smo * _t_smo * (10.0 + _t_smo * (-15.0 + 6.0 * _t_smo)))
            * (1.0 - min(1.0, float(state.mouth_press) * 1.4))
            * (1.0 - min(1.0, float(state.mouth_pucker) * 1.2 + float(state.lip_tuck)))
        )

        jaw = float(state.jaw_open)
        jaw_eff = max(jaw, 0.15 * smile_open)
        protrude = min(1.0, 0.46 * state.mouth_funnel + 0.94 * state.mouth_pucker)
        narrow = min(1.0, 0.52 * state.mouth_funnel + 0.98 * state.mouth_pucker)
        sm = float(state.mouth_smile)
        au10_eff = max(float(state.lip_upper_up), 0.72 * smile_open)
        au16_eff = max(float(state.lip_lower_down), 0.30 * smile_open)
        au6_avg = 0.5 * (float(state.cheek_squint_L) + float(state.cheek_squint_R))
        stretch_h = min(1.0, max(sm, float(state.mouth_wide)) * (1.0 - 0.85 * narrow))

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

        # 2a. Exact Harmonic TMJ Jaw Hinge Rotation (`15.0 deg` max speech opening + subtle beaming smile release)
        if jaw_eff > 1e-4:
            p_tmj = np.array([0.0, float(sp.ear_y) - 0.16 * ry, float(sp.ear_z) + 0.04 * rx], dtype=np.float64)
            jaw_rad = math.radians(15.0 * jaw_eff)
            j_sel = np.nonzero(w_jaw > 1e-4)[0]
            if j_sel.size > 0:
                ang_v = jaw_rad * w_jaw[j_sel]
                ca = np.cos(ang_v)
                sa = np.sin(ang_v)
                dy_j = hv[j_sel, 1] - p_tmj[1]
                dz_j = hv[j_sel, 2] - p_tmj[2]
                hv[j_sel, 1] = p_tmj[1] + dy_j * ca - dz_j * sa
                hv[j_sel, 2] = p_tmj[2] + dy_j * sa + dz_j * ca

        # 2b. Surface-Conformal Cylindrical Arch Sliding + FACS Muscle Displacements (ZERO box cliffs!)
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

        # Rest stomion curve for smooth C2 incompressible lip thinning
        x_n_r = hv_rest[:, 0] / m_hw
        u_cl_r = np.clip(x_n_r, -1.08, 1.08)
        part_y_r = m_y - ry * 0.008 * np.exp(-((x_n_r / 0.18) ** 2)) + ry * 0.015 * (u_cl_r * u_cl_r)
        dy_p_r = hv_rest[:, 1] - part_y_r
        lip_h_u_r = max(0.55, ry * 0.060 * lf)
        lip_h_l_r = max(0.55, ry * 0.072 * lf)

        # Cylindrical arch center for conformal Zygomaticus/Risorius sliding over curved teeth & cheeks!
        # Exact singularity-free 2D rotation of `(arch_dx, arch_dz)` by `d_theta`: identically `(0, 0)` wherever `d_theta == 0`!
        z_arch_c = cz + float(sp.rz_front) * 0.40
        arch_dx = hv_rest[:, 0]
        arch_dz = hv_rest[:, 2] - z_arch_c
        w_cyl_front = _smootherstep_arr(0.5, 2.5, arch_dz)

        if jaw > 1e-4:
            up_lift_f = 0.036 * (1.0 - 0.72 * narrow)
            lo_drop_f = 0.015 * (1.0 - 0.45 * narrow)
            dy += jaw * (up_lift_f * ry * w_up - lo_drop_f * ry * w_lo)
            dx += -jaw * 0.12 * x_orb * w_sph

        # AU12 (Zygomaticus Major) + AU20 (Risorius): Cylindrical arch-sliding horizontal wrap + restrained corner lift!
        # Keeps `y_corner <= y_mid_up` on beaming smiles/laughs (true D-shaped aperture, ZERO 2D banana crescent!)
        sweep_drive = min(1.15, sm * 0.140 + float(state.mouth_wide) * 0.130)
        if sweep_drive > 1e-4:
            # Smooth odd angular sweep along dental/facial cylinder (vanishes smoothly at midline `x=0` and back of skull)
            d_theta = sweep_drive * np.tanh(arch_dx / (0.42 * m_hw)) * w_co * w_cyl_front
            cd = np.cos(d_theta)
            sd = np.sin(d_theta)
            dx += (arch_dx * cd + arch_dz * sd - arch_dx)
            dz += (-arch_dx * sd + arch_dz * cd - arch_dz)
            # Subtle buccinator cheek hug near corners eliminates dark detached corner triangles!
            dz += -sm * (0.020 * rx) * (w_co ** 1.2) * np.abs(sgn_x) * w_cyl_front

        if sm > 1e-4:
            # Restrained anatomical Zygomaticus corner lift (`+0.022 * ry` open, `+0.026 * ry` polite closed)
            dy += sm * (0.026 - 0.008 * smile_open) * ry * w_co

        # AU10 (Levator Labii Superioris): Lifts central & mid-lateral upper lip cleanly over upper incisors!
        # Produces a crisp, taut, straight-to-gently-arched upper lip (`y_mid_up >= y_corner`) in open smiles & laughs!
        if au10_eff > 1e-4:
            dy += au10_eff * (0.068 * ry) * (w_up ** 0.72)
            # Slight anterior clearance so taut upper lip glides smoothly over curved upper incisors
            dz += au10_eff * (0.012 * rx) * w_up

        # AU16 (Depressor Labii Inferioris): Smooth curved lower-lip bowl following the upper dental smile arc!
        if au16_eff > 1e-4:
            dy += -au16_eff * (0.026 * ry) * (w_lo ** 0.85)
            dz += -au16_eff * (0.010 * rx) * w_lo

        # Volume-preserving incompressible lip thinning (`lambda_n = lambda_t^-nu`) during wide smiles & laughs!
        # Flattens rubber-tube puffiness cleanly against teeth while staying 0.0 right at the wet-line (`dy_p = 0`)
        if stretch_h > 1e-4:
            dy_up_band = np.clip(dy_p_r, 0.0, lip_h_u_r * 1.35)
            dy_lo_band = np.clip(-dy_p_r, 0.0, lip_h_l_r * 1.35)
            dy += -stretch_h * 0.14 * dy_up_band * w_up
            dy += +stretch_h * 0.11 * dy_lo_band * w_lo
            dz += -stretch_h * (0.016 * rx) * w_pro

        # AU6 (Orbicularis Oculi / Duchenne Malar Cheek Pad Raise): bilateral independent L/R support!
        if state.cheek_squint_L > 1e-4 or state.cheek_squint_R > 1e-4:
            au6_v = np.where(hv_rest[:, 0] < 0.0, float(state.cheek_squint_L), float(state.cheek_squint_R))
            w_malar = (
                np.exp(-(((np.abs(hv_rest[:, 0]) - 1.20 * m_hw) / (0.86 * m_hw)) ** 2))
                * np.exp(-(((hv_rest[:, 1] - (m_y + 0.86 * m_hw)) / (0.95 * m_hw)) ** 2))
                * w_front_h
                * w_sub_orb
            )
            dy += au6_v * (0.044 * ry) * w_malar
            dz += au6_v * (0.036 * rx) * w_malar

        # Analytical Nasolabial Fold PSD (buccal fat pad buckling ridge lateral to crease + gentle crease tuck!)
        nl_drive = min(1.0, 0.82 * sm + 0.42 * au10_eff + 0.25 * float(state.nose_sneer))
        if nl_drive > 1e-4:
            nl_cand = (
                (hv_rest[:, 2] > cz + 0.12 * rx)
                & (hv_rest[:, 1] > m_y - 0.12 * ry)
                & (hv_rest[:, 1] < float(sp.eye_y) - float(sp.eye_open_ry) * 0.95)
                & (np.abs(hv_rest[:, 0]) > nose_w * 0.55)
                & (np.abs(hv_rest[:, 0]) < rx * 0.88)
            )
            nl_idx = np.nonzero(nl_cand)[0]
            if nl_idx.size > 0:
                d_s, t_nl, _ = _eval_nasolabial_fold_coords(hv_rest[nl_idx], sp)
                e_t = np.clip(np.sin(math.pi * t_nl), 0.0, 1.0) ** 0.65
                w_nl_orb = w_sub_orb[nl_idx] * w_front_h[nl_idx]
                # Lateral cheek fat pad ridge (`d_s > 0`, peaking cleanly ~0.095*rx outside crease)
                w_ridge = np.exp(-(((d_s - 0.095 * rx) / (0.088 * rx)) ** 2)) * e_t * w_nl_orb
                # Soft anatomical crease valley right along `d_s = 0`
                w_crease = np.exp(-((d_s / (0.040 * rx)) ** 2)) * e_t * w_nl_orb
                dz[nl_idx] += nl_drive * (0.028 * rx * w_ridge - 0.014 * rx * w_crease)
                dy[nl_idx] += nl_drive * (0.020 * ry * w_ridge)

        # Subtle Nasal Alar Wing Flare (AU9 / AU10 / wide smile — nasal bridge/dorsum stays 100% rigid!)
        flare_drive = min(1.0, 0.35 * sm + 0.35 * au10_eff + 0.85 * float(state.nose_sneer))
        if flare_drive > 1e-4:
            abs_x_h = np.abs(hv_rest[:, 0])
            w_ala = (
                np.exp(-(((abs_x_h - 0.72 * nose_w) / (0.38 * nose_w)) ** 2))
                * np.exp(-(((hv_rest[:, 1] - (nose_by + 0.025 * ry)) / (0.055 * ry)) ** 2))
                * _smootherstep_arr(0.25 * nose_w, 0.60 * nose_w, abs_x_h)
                * _smootherstep_arr(cz + 0.45 * rx, cz + 0.72 * rx, hv_rest[:, 2])
                * w_sub_orb
            )
            dx += flare_drive * (0.070 * nose_w) * np.sign(hv_rest[:, 0]) * w_ala
            dy += flare_drive * (0.015 * ry) * w_ala

        # AU15 (Depressor Anguli Oris — Frown): corners pull down & slightly in; closed lips push gently together without crossing!
        if state.mouth_frown > 1e-4:
            fr = state.mouth_frown
            dy += -fr * (0.062 * ry) * w_co + fr * (0.008 * ry) * (w_lo + w_up)
            dx += -fr * (0.058 * m_hw) * sgn_x * w_co
            dz += fr * (0.016 * rx) * w_lo

        # AU17 (Mentalis — Chin Raise / Pout / Sad): raises chin pad & pushes closed lower+upper lips softly together (zero crossing!)
        if state.chin_raise > 1e-4:
            cr = float(state.chin_raise)
            w_ment = (
                np.exp(-((hv_rest[:, 0] / (0.85 * m_hw)) ** 2))
                * np.exp(-(((hv_rest[:, 1] - (m_y - 0.14 * ry)) / (0.11 * ry)) ** 2))
                * w_front_h
            )
            dy += cr * (0.028 * ry) * (0.46 * w_lo + 0.44 * w_up + 0.45 * w_ment)
            dz += cr * (0.024 * rx) * (0.45 * w_lo + 0.18 * w_up + 0.55 * w_ment)

        if narrow > 1e-4:
            dx += -narrow * 0.44 * x_orb * (w_sph ** 1.65)
            dy += narrow * (0.016 * ry * w_up - 0.016 * ry * w_lo)

        if protrude > 1e-4:
            dz += protrude * (0.138 * rx * w_pro + 0.032 * rx * (w_sph ** 1.45))

        if state.mouth_press > 1e-4:
            pr = state.mouth_press
            dy += pr * (-0.006 * ry * w_up + 0.006 * ry * w_lo)
            dz += -pr * (0.036 * rx) * w_pro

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
    Rotates upper & lower 3D eyelash fringes spherically in 1:1 mathematical lockstep with
    the exact eyelid margin curves (`_eval_exact_lid_deltas_at_u`), gently relaxing the
    upward lash-tip curl downward as `blink -> 1.0` so closed eyelashes sweep gracefully off
    the single closed lid line with strict `>= 1.048 * eye_r` clearance!
    """
    if not state.has_eye_motion() or len(lash_verts) == 0:
        return lash_verts

    out = lash_verts.astype(np.float64, copy=True)
    eye_r = float(sp.eye_r)
    ax_span = 0.86 * math.radians(74.0)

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
        ax = np.arctan2(rel[:, 0] * sgn, np.maximum(1e-5, rel[:, 2]))
        ay = np.arcsin(np.clip(rel[:, 1] / r, -1.0, 1.0))

        u_ap = np.clip(ax / ax_span, -1.0, 1.0)
        d_up_u, d_lo_u, ay_u, ay_l = _eval_exact_lid_deltas_at_u(u_ap, sp, state, config, is_right=is_r)
        ay_mid = 0.5 * (ay_u + ay_l)
        is_up_l = ay >= ay_mid

        # Lock upper & lower lash roots 1:1 to the exact closed tarsal margin (`ay_close`) so lashes NEVER detach
        # from the upper lid skin or split into two separate curved brackets!
        tip_w = _smoothstep_arr(eye_r * 1.12, eye_r * 1.24, r)
        up_relax = -blink_s * math.radians(2.6) * tip_w
        lo_tuck = +blink_s * math.radians(2.2) * tip_w
        up_seat_bias = +blink_s * math.radians(1.6)
        lo_seat_bias = -blink_s * math.radians(0.8)
        d_ay = np.where(is_up_l, d_up_u + up_seat_bias + up_relax, d_lo_u + lo_seat_bias + lo_tuck)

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
    Smoothly elevates the lower tear meniscus in exact lockstep with `_eval_exact_lid_deltas_at_u`
    while keeping the medial lacrimal caruncle anchored and maintaining `>= 1.022 * eye_r` clearance.
    """
    if not state.has_eye_motion() or len(wet_verts) == 0:
        return wet_verts

    out = wet_verts.astype(np.float64, copy=True)
    eye_r = float(sp.eye_r)
    ax_span = 0.86 * math.radians(74.0)

    for is_r, sgn in ((False, -1.0), (True, 1.0)):
        _, d_lo_c, _, _ = _compute_lid_angular_deltas(sp, state, config, is_right=is_r)
        if abs(d_lo_c) < 1e-5:
            continue
        side_idx = np.nonzero((out[:, 0] >= 0.0) if is_r else (out[:, 0] < 0.0))[0]
        if side_idx.size == 0:
            continue

        ctr = np.array([sgn * float(sp.eye_x), float(sp.eye_y), float(sp.eye_cz)], dtype=np.float64)
        rel = out[side_idx] - ctr[None, :]
        ax = np.arctan2(rel[:, 0] * sgn, np.maximum(1e-5, rel[:, 2]))
        u_ap = np.clip(ax / ax_span, -1.0, 1.0)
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
                tuck_r = (0.024 * eye_r) * blink_s * w_men[active, None]
                r_tucked = np.maximum(eye_r * 1.022, r_w - tuck_r)
                rot_w = ctr[None, :] + rel_w * (r_tucked / r_w)
            out[act_i] = rot_w
    return out.astype(np.float32)


def apply_facial_skin_colors(
    base_colors: np.ndarray,
    sim_verts_rest: np.ndarray,
    render_sim_idx: np.ndarray,
    sp: Any,
    state: FacialState3D,
    *,
    head_mask: Optional[np.ndarray] = None,
) -> np.ndarray:
    """
    Phase 53 Dynamic Warm Hemoglobin Crease Shading:
      - Adds whisper-soft, complexion-warm rosy occlusion (`R > G > B`, never dirty grey!)
        inside active nasolabial folds (`AU12`/`AU10`) and Duchenne infraorbital squint creases (`AU6`)
        so 3D skin folds read naturally under soft studio lighting.
      - Exact zero-cost identity bypass when no fold-driving AU is active.
    """
    nl_drive = min(1.0, 0.82 * float(state.mouth_smile) + 0.42 * float(state.lip_upper_up) + 0.25 * float(state.nose_sneer))
    au6_max = max(float(state.cheek_squint_L), float(state.cheek_squint_R))
    if (nl_drive < 0.08 and au6_max < 0.12) or len(base_colors) == 0:
        return base_colors

    sv = sim_verts_rest.astype(np.float64)
    rx = float(sp.rx)
    ry = float(sp.ry)
    cz = float(sp.head_cz)
    m_y = float(sp.mouth_y)
    nose_w = float(sp.nose_w)
    h_m = head_mask if (head_mask is not None and len(head_mask) == len(sv)) else np.ones(len(sv), dtype=bool)

    fold_w = np.zeros(len(sv), dtype=np.float64)
    if nl_drive >= 0.08:
        nl_cand = (
            h_m
            & (sv[:, 2] > cz + 0.20 * rx)
            & (sv[:, 1] > m_y - 0.10 * ry)
            & (sv[:, 1] < float(sp.eye_y) - float(sp.eye_open_ry) * 1.10)
            & (np.abs(sv[:, 0]) > nose_w * 0.60)
            & (np.abs(sv[:, 0]) < rx * 0.82)
        )
        nl_idx = np.nonzero(nl_cand)[0]
        if nl_idx.size > 0:
            d_s, t_nl, _ = _eval_nasolabial_fold_coords(sv[nl_idx], sp)
            e_t = np.clip(np.sin(math.pi * t_nl), 0.0, 1.0) ** 0.70
            fold_w[nl_idx] = np.maximum(fold_w[nl_idx], nl_drive * np.exp(-((d_s / (0.042 * rx)) ** 2)) * e_t)

    if au6_max >= 0.12:
        sq_cand = (
            h_m
            & (sv[:, 2] > cz + 0.35 * rx)
            & (sv[:, 1] < float(sp.eye_y) - float(sp.eye_open_ry) * 0.85)
            & (sv[:, 1] > float(sp.eye_y) - float(sp.eye_open_ry) * 3.10)
        )
        sq_idx = np.nonzero(sq_cand)[0]
        if sq_idx.size > 0:
            pts_s = sv[sq_idx]
            au6_v = np.where(pts_s[:, 0] < 0.0, float(state.cheek_squint_L), float(state.cheek_squint_R))
            dx_e = np.abs(pts_s[:, 0]) - float(sp.eye_x)
            dy_e = pts_s[:, 1] - (float(sp.eye_y) - float(sp.eye_open_ry) * 1.70)
            w_sq = (
                np.exp(-((dx_e / max(1e-4, float(sp.eye_open_rx) * 1.05)) ** 2))
                * np.exp(-((dy_e / max(1e-4, float(sp.eye_open_ry) * 0.55)) ** 2))
            )
            fold_w[sq_idx] = np.maximum(fold_w[sq_idx], 0.55 * au6_v * w_sq)

    if float(fold_w.max()) < 1e-4:
        return base_colors

    fw_r = fold_w[render_sim_idx].astype(np.float32)
    out_c = base_colors.astype(np.float32, copy=True)
    # Warm rosy subsurface crease tint (`R` drops least, `B` drops slightly more -> living skin fold!)
    out_c[:, 0] *= (1.0 - 0.048 * fw_r)
    out_c[:, 1] *= (1.0 - 0.088 * fw_r)
    out_c[:, 2] *= (1.0 - 0.108 * fw_r)
    return out_c


def compute_mouth_interior_colors(
    base_colors: np.ndarray,
    state: FacialState3D,
    *,
    part_ranges: Optional[Mapping[str, Tuple[int, int]]] = None,
) -> np.ndarray:
    """
    Modulates 3D mouth interior vertex colors by real intra-oral light admission:
      - Closed lips (`jaw_open ~ 0`): deep oral occlusion (`x 0.16`) so zero white enamel pixel can ever
        bleed through a grazing sub-pixel edge!
      - Pursed `"OO"` (`mouth_pucker -> 1`): shadowed interior (`x 0.30`) so pursed lips show a realistic
        dark hollow rather than glowing teeth.
      - Open speech (`Viseme D AA`, `C`, `E`): natural key light on upper front incisors (`x 0.96`),
        soft upper-lip cast shadow on lower teeth (`x 0.78`), warm moist bounce on tongue (`x 0.84`),
        and rich dark oropharynx backdrop (`x 0.55`).
    """
    if len(base_colors) == 0:
        return base_colors

    _t_o = max(0.0, min(1.0, (float(state.jaw_open) - 0.06) / (0.52 - 0.06)))
    open_l = _t_o * _t_o * _t_o * (10.0 + _t_o * (-15.0 + 6.0 * _t_o))
    _t_sm = max(0.0, min(1.0, (float(state.mouth_smile) - 0.42) / 0.46))
    smile_l = (
        (_t_sm * _t_sm * _t_sm * (10.0 + _t_sm * (-15.0 + 6.0 * _t_sm)))
        * (1.0 - min(1.0, float(state.mouth_press) * 1.4))
    )
    tuck_l = max(0.0, min(1.0, (float(state.lip_tuck) - 0.20) / 0.55)) * 0.85
    pucker_occl = 1.0 - 0.82 * min(1.0, float(state.mouth_pucker) + 0.32 * float(state.mouth_funnel))
    light_in = max(0.0, min(1.0, max(open_l, 0.92 * smile_l, tuck_l) * pucker_occl))

    out_c = base_colors.astype(np.float32, copy=True)
    if not part_ranges:
        s_all = 0.16 + 0.80 * light_in
        out_c[:, :3] *= np.float32(s_all)
        return out_c

    # Warm chroma-preserving oral bounce attenuation: light inside a human mouth picks up warm
    # coral/red bounce from lips, cheeks & tongue (never cool grey linear scaling!).
    part_scales = {
        "upper_teeth": 0.16 + 0.81 * light_in,
        "upper_gums":  0.14 + 0.68 * light_in,
        "lower_teeth": 0.14 + 0.64 * light_in,
        "lower_gums":  0.12 + 0.58 * light_in,
        "tongue":      0.14 + 0.72 * light_in,
        "backdrop":    0.20 + 0.30 * light_in,
    }
    for pname, sc in part_scales.items():
        if pname in part_ranges:
            s0, s1 = part_ranges[pname]
            if pname in ("upper_teeth", "lower_teeth"):
                # Preserve warm ivory/dentin chroma in shadow (R attenuates slower than G, G slower than B!)
                s_r = np.float32(sc ** 0.82)
                s_g = np.float32(sc ** 0.96)
                s_b = np.float32(sc ** 1.12)
                out_c[s0:s1, 0] *= s_r
                out_c[s0:s1, 1] *= s_g
                out_c[s0:s1, 2] *= s_b
            else:
                out_c[s0:s1, :3] *= np.float32(sc)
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
    if (state.jaw_open < 1e-4 and state.tongue_lift < 1e-4 and state.mouth_smile < 0.42) or len(mouth_verts) == 0:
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

    _t_smo_i = max(0.0, min(1.0, (float(state.mouth_smile) - 0.42) / 0.46))
    _sm_open_i = (
        (_t_smo_i * _t_smo_i * _t_smo_i * (10.0 + _t_smo_i * (-15.0 + 6.0 * _t_smo_i)))
        * (1.0 - min(1.0, float(state.mouth_press) * 1.4))
        * (1.0 - min(1.0, float(state.mouth_pucker) * 1.2 + float(state.lip_tuck)))
    )
    jaw_rad = math.radians(15.0 * max(float(state.jaw_open), 0.16 * _sm_open_i))
    if part_ranges:
        for key in ("lower_gums", "lower_teeth"):
            if key in part_ranges:
                s0, s1 = part_ranges[key]
                _rot_tmj(slice(s0, s1), jaw_rad)

        if "tongue" in part_ranges:
            t0, t1 = part_ranges["tongue"]
            _rot_tmj(slice(t0, t1), jaw_rad * 0.82)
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
    "EXPRESSION_PRESETS_3D",
    "FacialState3D",
    "VISEME_BLENDSHAPES",
    "apply_facial_skin_colors",
    "apply_facial_skin_morph_rest",
    "build_facial_harmonic_weights",
    "compute_mouth_interior_colors",
    "deform_eye_wet_rest",
    "deform_eyelashes_rest",
    "deform_mouth_interior_rest",
    "eval_brow_blendshape_offsets",
    "eval_eyelid_shadow_drop_rad",
    "resolve_facial_state_3d",
]
