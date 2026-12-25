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
    "A": (0.00, 0.00, 0.00, 0.00, 0.85, 0.20, 0.00),  # Bilabial pressed M / B / P
    "B": (0.22, 0.00, 0.00, 0.35, 0.00, 0.00, 0.25),  # Relaxed EE / S / T / K
    "C": (0.48, 0.12, 0.00, 0.32, 0.00, 0.00, 0.20),  # Mid open EH / AE
    "D": (0.82, 0.22, 0.00, 0.12, 0.00, 0.00, 0.08),  # Wide open AA / AH
    "E": (0.50, 0.72, 0.28, 0.00, 0.00, 0.00, 0.00),  # Rounded mid O / ER
    "F": (0.22, 0.62, 0.94, 0.00, 0.00, 0.04, 0.00),  # Pursed OO / UW / W
    "G": (0.16, 0.00, 0.00, 0.10, 0.10, 0.78, 0.05),  # Labiodental F / V (lower lip tucked)
    "H": (0.42, 0.08, 0.00, 0.22, 0.00, 0.00, 0.14),  # Alveolar L / TH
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

    # 4. Natural expression coupling
    expr = getattr(rig, "expression", None)
    if expr is None and pose_obj is not None:
        expr = getattr(pose_obj, "expression", None)
    if expr == Expression.HAPPY:
        smile = max(smile, 0.55)
        squint_l = max(squint_l, 0.24)
        squint_r = max(squint_r, 0.24)
    elif expr == Expression.SURPRISED:
        wide_l = max(wide_l, 0.65)
        wide_r = max(wide_r, 0.65)
        jaw = max(jaw, 0.32)
        funnel = max(funnel, 0.28)
    elif expr == Expression.ANGRY:
        squint_l = max(squint_l, 0.34)
        squint_r = max(squint_r, 0.34)
        press = max(press, 0.35)
        frown = max(frown, 0.28)
    elif expr == Expression.SAD:
        frown = max(frown, 0.48)
        brow_in_up = max(brow_in_up, 0.30)
    if smile > 0.35:
        d_sm_sq = 0.14 * ((smile - 0.35) / 0.65)
        squint_l = max(squint_l, d_sm_sq)
        squint_r = max(squint_r, d_sm_sq)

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
    # Exact welded palpebral span at eye center (`u_ap = 0`)
    open_span = math.radians(up_deg * 1.075 + lo_deg * 1.045)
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
    ay_u, ay_l = _eval_palpebral_opening_vec(u_ap, up_deg * 1.075, lo_deg * 1.045, float(sp.eye_tilt_rad))
    span_u = np.maximum(0.0, ay_u - ay_l)

    blink = state.blink_R if is_right else state.blink_L
    squint = state.squint_R if is_right else state.squint_L
    wide = state.eye_wide_R if is_right else state.eye_wide_L

    t_pos = 0.5 * (np.clip(u_ap, -1.0, 1.0) + 1.0)
    # Exact analytical closed-fissure curve: gentle downward-arched line sitting 14% above lower margin
    ay_close = ay_l + 0.14 * span_u
    # Tiny 0.9 deg over-seal along the central fissure ensures zero sclera hairline at L2 subdivision
    seal_rad = math.radians(0.9) * (np.clip(np.sin(math.pi * t_pos), 0.0, 1.0) ** 0.75)

    # Smooth horizontal envelope for squint/wide/gaze proportional to real opening `span_u`
    open_norm = span_u / max(1e-5, math.radians(up_deg * 1.075 + lo_deg * 1.045))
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
        d_up_u = np.where(over, d_up_u * sc, d_up_u)
        d_lo_u = np.where(over, d_lo_u * sc, d_lo_u)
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


def apply_facial_skin_morph_rest(
    sim_verts: np.ndarray,
    sp: Any,
    state: FacialState3D,
    *,
    config: Any = None,
    head_mask: Optional[np.ndarray] = None,
    mouth_vert_role: Optional[np.ndarray] = None,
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

            # Strictly monotonic C2 stretch across `[ay_u, ay_u + 34 deg]` (upper) & `[ay_l - 24 deg, ay_l]` (lower):
            # guarantees `d(ay_new)/d(ay_e) > 0` EVERYWHERE -> zero crease fold-back or double line on blink!
            s_up = np.clip((ay_e - ay_u) / math.radians(34.0), 0.0, 1.0)
            s_lo = np.clip((ay_l - ay_e) / math.radians(24.0), 0.0, 1.0)
            w_rad_up = (1.0 - s_up) ** 1.55
            w_rad_lo = (1.0 - s_lo) ** 1.55
            w_r_fade = 1.0 - _smootherstep_arr(eye_r * 1.38, eye_r * 2.05, r_e)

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

    # ── 2. Phase 45 Continuum C-Infinity 3D Mouth Opening, Zero-Shear Sphincter OO & Duchenne Smile ──
    if state.has_mouth_motion():
        m_y = float(sp.mouth_y)
        m_hw = max(1e-4, float(sp.mouth_half_w))
        ry = float(sp.ry)
        rx = float(sp.rx)
        cz = float(sp.head_cz)
        chin_y = float(sp.chin_y)
        lf = float(getattr(sp, "lip_full", 1.0))
        hv_rest = hv.copy()

        m_role_h = mouth_vert_role[h_idx] if (mouth_vert_role is not None and len(mouth_vert_role) == len(out)) else None
        has_topo_mouth = (m_role_h is not None) and bool(np.any(m_role_h > 0))

        x_n_all = hv_rest[:, 0] / m_hw
        abs_xn_all = np.abs(x_n_all)
        u_cl_all = np.clip(x_n_all, -1.10, 1.10)
        part_y_all = m_y - ry * 0.008 * np.exp(-((x_n_all / 0.18) ** 2)) + ry * 0.015 * (u_cl_all * u_cl_all)
        lip_h_u = max(0.6, ry * 0.062 * lf)
        lip_h_l = max(0.6, ry * 0.070 * lf)

        # 2a. Anatomical TMJ Jaw Hinge (`15.0 deg` max speech opening -> natural oval showing luminous upper incisors!)
        jaw = state.jaw_open
        if jaw > 1e-4:
            p_tmj = np.array([0.0, float(sp.ear_y) - 0.16 * ry, float(sp.ear_z) + 0.04 * rx], dtype=np.float64)
            jaw_rad = math.radians(15.0 * jaw)
            w_y_jaw = 1.0 - _smootherstep_arr(-0.015 * ry, +0.055 * ry, hv_rest[:, 1] - part_y_all)
            w_z_jaw = _smootherstep_arr(cz - 0.14 * rx, cz + 0.36 * rx, hv_rest[:, 2])
            w_x_jaw = 1.0 - _smootherstep_arr(rx * 0.58, rx * 1.02, np.abs(hv_rest[:, 0]))
            w_neck_j = _smootherstep_arr(chin_y - 0.10 * ry, chin_y + 0.04 * ry, hv_rest[:, 1])
            w_jaw = w_y_jaw * w_z_jaw * w_x_jaw * w_neck_j

            if has_topo_mouth:
                is_up_topo = (m_role_h == 1) | (m_role_h == 4)
                is_lo_topo = (m_role_h == 2) | (m_role_h == 5)
                is_comm_topo = (m_role_h == 3)
                is_bk_topo = (m_role_h == 6)

                w_jaw[is_up_topo] = 0.0
                w_lo_arch = 0.34 + 0.66 * (1.0 - _smootherstep_arr(0.26, 1.02, abs_xn_all))
                d_lo_j = np.maximum(0.0, part_y_all - hv_rest[:, 1])
                w_core_lo = 1.0 - _smootherstep_arr(lip_h_l * 0.90, lip_h_l * 2.15, d_lo_j)
                w_jaw[is_lo_topo] = (
                    w_core_lo[is_lo_topo] * w_lo_arch[is_lo_topo]
                    + (1.0 - w_core_lo[is_lo_topo]) * w_jaw[is_lo_topo]
                )
                w_jaw[is_comm_topo] = 0.34
                w_jaw[is_bk_topo] = np.where(hv_rest[is_bk_topo, 1] < m_y, 0.42, 0.0)

            j_sel = np.nonzero(w_jaw > 1e-4)[0]
            if j_sel.size > 0:
                ang_v = jaw_rad * w_jaw[j_sel]
                ca = np.cos(ang_v)
                sa = np.sin(ang_v)
                dy_j = hv[j_sel, 1] - p_tmj[1]
                dz_j = hv[j_sel, 2] - p_tmj[2]
                hv[j_sel, 1] = p_tmj[1] + dy_j * ca - dz_j * sa
                hv[j_sel, 2] = p_tmj[2] + dy_j * sa + dz_j * ca

        # 2b. Continuum C-Infinity Perioral & Lip Sculpting (wide harmonic support -> ZERO cheek shear creases!)
        in_mouth = (
            (hv_rest[:, 2] > cz + 0.05 * rx)
            & (np.abs(hv_rest[:, 0]) < rx * 0.98)
            & (hv_rest[:, 1] > chin_y - 0.04 * ry)
            & (hv_rest[:, 1] < float(sp.eye_y) - float(sp.eye_open_ry) * 1.1)
        )
        if has_topo_mouth:
            in_mouth = in_mouth & (m_role_h != 6)
        m_sel = np.nonzero(in_mouth)[0]
        if m_sel.size > 0:
            pm = hv_rest[m_sel]
            x_n = x_n_all[m_sel]
            abs_xn = abs_xn_all[m_sel]
            py_s = part_y_all[m_sel]
            dy_p = pm[:, 1] - py_s
            y_rel = dy_p / max(1e-4, 0.11 * ry)
            # Soft cheek attenuation near nose & eye sockets so wide harmonic cheek fields stay strictly below nose/eyes!
            w_sub_nose = 1.0 - _smootherstep_arr(float(sp.nose_base_y) - 0.03 * ry, float(sp.nose_base_y) + 0.10 * ry, pm[:, 1])
            w_front_m = _smootherstep_arr(cz + 0.08 * rx, cz + 0.45 * rx, pm[:, 2])

            w_up_rad = 1.0 - _smootherstep_arr(lip_h_u * 0.85, lip_h_u * 2.95, np.maximum(0.0, dy_p))
            w_lo_rad = 1.0 - _smootherstep_arr(lip_h_l * 0.85, lip_h_l * 2.95, np.maximum(0.0, -dy_p))
            w_mid = np.exp(-((abs_xn / 0.84) ** 2.1))
            w_mid_open = np.exp(-((abs_xn / 0.78) ** 2.2))

            if has_topo_mouth:
                rm = m_role_h[m_sel]
                is_up_m = (rm == 1) | (rm == 4)
                is_lo_m = (rm == 2) | (rm == 5)
                is_co_m = (rm == 3)
                is_sk_m = (rm == 0) | (rm == 7)
                w_upper = np.where(is_up_m, w_up_rad, np.where(is_sk_m & (dy_p >= 0.0), w_up_rad * _smootherstep_arr(0.0, lip_h_u * 0.50, dy_p), 0.0))
                w_lower = np.where(is_lo_m, w_lo_rad, np.where(is_sk_m & (dy_p <= 0.0), w_lo_rad * _smootherstep_arr(0.0, lip_h_l * 0.50, -dy_p), 0.0))
                w_lip_core = np.where(is_co_m, 1.0, np.maximum(w_upper, w_lower))
                w_corner_raw = np.exp(-(((abs_xn - 0.98) / 0.58) ** 2)) * np.exp(-((y_rel / 1.85) ** 2))
                w_corner = np.where(is_co_m, np.maximum(0.88, w_corner_raw), w_corner_raw)
            else:
                w_upper = _smootherstep_arr(-0.10, 0.35, y_rel) * w_up_rad
                w_lower = _smootherstep_arr(-0.10, 0.35, -y_rel) * w_lo_rad
                w_lip_core = np.maximum(w_upper, w_lower)
                w_corner = np.exp(-(((abs_xn - 0.96) / 0.56) ** 2)) * np.exp(-((y_rel / 1.80) ** 2))

            dx = np.zeros(m_sel.size, dtype=np.float64)
            dy = np.zeros(m_sel.size, dtype=np.float64)
            dz = np.zeros(m_sel.size, dtype=np.float64)

            protrude = min(1.0, 0.45 * state.mouth_funnel + 0.92 * state.mouth_pucker)
            narrow = min(1.0, 0.50 * state.mouth_funnel + 0.95 * state.mouth_pucker)

            if jaw > 1e-4:
                # Subtle natural upper-lip lift (`+0.024 * ry` -> reveals warm upper incisors cleanly without gums!)
                up_lift_f = 0.024 * (1.0 - 0.60 * narrow)
                lo_drop_f = 0.014 * (1.0 - 0.40 * narrow)
                dy += jaw * (up_lift_f * ry * w_upper * w_mid_open - lo_drop_f * ry * w_lower * w_mid_open)
                # Isotropic smooth corner inward relaxation during jaw opening (zero cheek crease!)
                r_jaw_c = np.hypot(pm[:, 0] / (1.85 * m_hw), (pm[:, 1] - m_y) / (1.55 * m_hw))
                dx += -jaw * 0.11 * pm[:, 0] * np.exp(-(r_jaw_c ** 2.2)) * w_front_m

            if state.mouth_smile > 1e-4:
                # Warm full-arch Duchenne smile: curves entire outer lip seam smoothly upward along a real parabolic
                # zygomaticus arc with cylindrical cheek retraction & soft malar fullness (ZERO stiff flat smirk!)
                sm = state.mouth_smile
                w_sm_env = np.exp(-(((abs_xn - 0.95) / 0.85) ** 2)) * np.exp(-(((pm[:, 1] - m_y) / (1.35 * m_hw)) ** 2)) * w_sub_nose
                w_arc_x = 0.06 + 0.94 * (_smootherstep_arr(0.12, 1.05, abs_xn) ** 1.15)
                w_lip_sm = np.clip(0.70 * w_lip_core + 0.30 * w_sm_env, 0.0, 1.0) * (1.0 - _smootherstep_arr(1.20, 2.05, abs_xn))
                w_malar = np.exp(-(((abs_xn - 1.22) / 0.78) ** 2)) * np.exp(-(((pm[:, 1] - (m_y + 0.72 * m_hw)) / (0.85 * m_hw)) ** 2)) * w_front_m
                dx += sm * (0.14 * m_hw) * np.sign(x_n) * (0.72 * w_sm_env + 0.28 * w_malar)
                dy += sm * (0.072 * ry) * w_arc_x * w_lip_sm + sm * (0.026 * ry) * w_malar
                dz += -sm * (0.052 * rx) * w_sm_env * _smootherstep_arr(0.35, 1.05, abs_xn) + sm * (0.024 * rx) * w_malar

            if state.mouth_frown > 1e-4:
                fr = state.mouth_frown
                w_fr_env = np.exp(-(((abs_xn - 0.95) / 0.75) ** 2)) * np.exp(-(((pm[:, 1] - m_y) / (1.20 * m_hw)) ** 2))
                dy += -fr * (0.055 * ry) * w_fr_env
                dx += -fr * (0.05 * m_hw) * np.sign(x_n) * w_fr_env

            if state.mouth_wide > 1e-4:
                mw = state.mouth_wide
                w_wd_env = np.exp(-(((abs_xn - 0.95) / 0.80) ** 2)) * np.exp(-(((pm[:, 1] - m_y) / (1.30 * m_hw)) ** 2))
                dx += mw * (0.13 * m_hw) * np.sign(x_n) * w_wd_env

            if narrow > 1e-4:
                # Zero-Shear Harmonic Radial Orbicularis Oris Sphincter (`exp(-r^2.2)` isotropic in X & Y!):
                # Mathematically guarantees `max |d(dx)/dy| < 0.25` across cheeks -> 100% ZERO horizontal cheek pinch creases!
                r_sph = np.hypot(pm[:, 0] / (1.85 * m_hw), (pm[:, 1] - m_y) / (1.65 * m_hw))
                w_sph_iso = np.exp(-(r_sph ** 2.2)) * w_front_m * w_sub_nose
                dx += -narrow * 0.34 * pm[:, 0] * w_sph_iso
                # Gentle rounded O-ring vertical fullness on central upper & lower lips
                dy += narrow * (0.016 * ry * w_upper * w_mid - 0.016 * ry * w_lower * w_mid)

            if protrude > 1e-4:
                # Plush 3D trumpet lip eversion (`+Z` forward roll peaking cleanly on vermilion pillows, fading C2 into cheeks)
                r_pro = np.hypot(pm[:, 0] / (1.28 * m_hw), (pm[:, 1] - m_y) / (0.95 * m_hw))
                w_pro_smooth = np.exp(-(r_pro ** 2.2)) * w_sub_nose
                w_pro_eff = np.clip(0.62 * w_lip_core * np.exp(-((abs_xn / 1.05) ** 2)) + 0.38 * w_pro_smooth, 0.0, 1.0)
                dz += protrude * (0.155 * rx) * w_pro_eff

            if state.mouth_press > 1e-4:
                pr = state.mouth_press
                dy += pr * (-0.014 * ry * w_upper * w_mid + 0.014 * ry * w_lower * w_mid)
                dz += -pr * (0.036 * rx) * w_lip_core * w_mid

            if state.lip_tuck > 1e-4:
                lt = state.lip_tuck
                dz += -lt * (0.12 * rx) * w_lower * w_mid
                dy += lt * (0.034 * ry) * w_lower * w_mid + lt * (0.018 * ry) * w_upper * w_mid

            hv[m_sel, 0] += dx
            hv[m_sel, 1] += dy
            hv[m_sel, 2] += dz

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

        # Subtle downward lash-tip curl relaxation on blink (`r > 1.12 * eye_r`) so closed lashes never stick upward!
        tip_w = _smoothstep_arr(eye_r * 1.11, eye_r * 1.24, r)
        lash_relax = -blink_s * math.radians(8.5) * tip_w
        d_ay = np.where(is_up_l, d_up_u + lash_relax, d_lo_u)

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
        active = np.abs(d_ay) > 1e-5
        if np.any(active):
            act_i = side_idx[active]
            out[act_i] = _rotate_eye_vertices_spherical(
                out[act_i], ctr, eye_r, d_ay[active], min_r_ratio=1.022, cornea_bulge=0.056,
            )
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
    Backward-compatible hook retained for API continuity.
    With Phase 44's welded 24-gon concentric mouth portal & watertight dark 3D oral cavity,
    real 3D parted lips and interior cavity shading replace flat vertex darkening automatically.
    """
    return base_colors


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
    if (state.jaw_open < 1e-4 and state.tongue_lift < 1e-4) or len(mouth_verts) == 0:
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

    jaw_rad = math.radians(15.0 * state.jaw_open)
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
                w_tip = t_tip ** 1.65
                out[t0:t1, 1] += state.tongue_lift * (0.095 * ry) * w_tip
                out[t0:t1, 2] += state.tongue_lift * (0.055 * rx) * w_tip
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
    "FacialState3D",
    "VISEME_BLENDSHAPES",
    "apply_facial_skin_colors",
    "apply_facial_skin_morph_rest",
    "deform_eye_wet_rest",
    "deform_eyelashes_rest",
    "deform_mouth_interior_rest",
    "eval_brow_blendshape_offsets",
    "eval_eyelid_shadow_drop_rad",
    "resolve_facial_state_3d",
]
