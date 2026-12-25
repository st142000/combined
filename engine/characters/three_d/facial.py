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
    "F": (0.28, 0.65, 0.88, 0.00, 0.00, 0.06, 0.00),  # Pursed OO / UW / W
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
    s_l = 4.0 * (np.maximum(0.0, t_pos) ** 1.15) * (np.maximum(0.0, 1.0 - t_pos) ** 0.88)
    env_u = np.clip(s_u / 0.965, 0.0, 1.0) ** 0.78
    env_l = np.clip(s_l / 0.965, 0.0, 1.0) ** 0.82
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
            "mouth_funnel", "mouth_pucker", "mouth_wide", "mouth_press", "lip_tuck",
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
        gaze_pitch_rad=float(g_pitch),
    )


def _compute_lid_angular_deltas(
    sp: Any,
    state: FacialState3D,
    config: Any,
    is_right: bool,
) -> Tuple[float, float, float, float]:
    """
    Returns `(d_up_rad, d_lo_rad, up_deg, lo_deg)` for one eye:
      - `d_up_rad < 0` lowers the upper lid toward closure (blink / squint / looking down)
      - `d_lo_rad > 0` raises the lower lid (blink / Duchenne squint)
    """
    from .head import _eye_optical_params

    up_deg, lo_deg, _ = _eye_optical_params(sp, config)
    # Welded eyelids open to `1.075 * up_deg + 1.045 * lo_deg`; adding 2.5 deg seal ensures zero sclera sliver at blink=1.0!
    open_span = math.radians(up_deg * 1.075 + lo_deg * 1.045 + 2.5)
    blink = state.blink_R if is_right else state.blink_L
    squint = state.squint_R if is_right else state.squint_L
    wide = state.eye_wide_R if is_right else state.eye_wide_L

    gaze_follow = (
        (0.55 * state.gaze_pitch_rad if state.gaze_pitch_rad > 0.0 else 0.35 * state.gaze_pitch_rad)
        * (1.0 - blink)
    )
    d_up_raw = (
        -blink * (0.86 * open_span)
        - squint * (0.18 * open_span) * (1.0 - blink)
        + wide * (0.26 * open_span) * (1.0 - blink)
        - gaze_follow
    )
    d_lo_raw = (
        +blink * (0.14 * open_span)
        + squint * (0.34 * open_span) * (1.0 - blink)
        - wide * (0.08 * open_span) * (1.0 - blink)
    )
    max_close = 1.00 * open_span
    if (-d_up_raw + d_lo_raw) > max_close:
        sc = max_close / max(1e-6, -d_up_raw + d_lo_raw)
        d_up_raw *= sc
        d_lo_raw *= sc
    return float(d_up_raw), float(d_lo_raw), float(up_deg), float(lo_deg)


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
) -> np.ndarray:
    """
    Rotates points `pts` around eye globe center `ctr` along local meridians by `d_ay` (radians)
    while strictly enforcing gaze-safe corneal dome spherical clearance (`>= eye_r * (min_r_ratio + c_dome)`).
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
) -> np.ndarray:
    """
    Applies 3D eyelid blink/squint/widen/gaze-follow, TMJ jaw opening, and lip-sync viseme
    deformations in rest head space onto `sim_verts` (either welded `body.mesh.sim_verts`
    or standalone `head.skin_mesh.sim_verts`).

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

    # ── 1. Bilateral Spherical Eyelid Articulation (Blink, Squint, Widen, Gaze Lid-Follow) ──
    if state.has_eye_motion():
        ang_x_max = math.radians(66.0)
        for is_r, sgn in ((False, -1.0), (True, 1.0)):
            d_up, d_lo, up_deg, lo_deg = _compute_lid_angular_deltas(sp, state, config, is_right=is_r)
            if max(abs(d_up), abs(d_lo)) < 1e-5:
                continue
            ctr = np.array([sgn * float(sp.eye_x), float(sp.eye_y), float(sp.eye_cz)], dtype=np.float64)
            rel = hv - ctr[None, :]
            r_all = np.linalg.norm(rel, axis=1)
            # Gate strictly to anterior eyelid shell (`r >= 0.96 * eye_r`) so deep recessed
            # conjunctival socket-floor vertices (`0.66..0.90 * eye_r`) stay tucked behind the eyeball!
            side_m = (hv[:, 0] >= 0.0) if is_r else (hv[:, 0] < 0.0)
            in_box = (
                side_m
                & (r_all >= eye_r * 0.96)
                & (rel[:, 2] > eye_r * 0.25)
                & (np.abs(rel[:, 0]) < float(sp.eye_open_rx) * 1.48)
                & (np.abs(rel[:, 1]) < float(sp.eye_open_ry) * 2.95)
            )
            loc_sel = np.nonzero(in_box)[0]
            if loc_sel.size == 0:
                continue

            pts_e = hv[loc_sel]
            rel_e = pts_e - ctr[None, :]
            r_e = np.maximum(1e-6, r_all[loc_sel])
            ax_e = np.arctan2(rel_e[:, 0] * sgn, np.maximum(1e-5, rel_e[:, 2]))
            ay_e = np.arcsin(np.clip(rel_e[:, 1] / r_e, -1.0, 1.0))

            u_ap = np.clip(ax_e / (0.88 * ang_x_max), -1.0, 1.0)
            t_pos = 0.5 * (u_ap + 1.0)
            w_canth = np.clip(np.sin(math.pi * t_pos), 0.0, 1.0) ** 0.62

            ay_u, ay_l = _eval_palpebral_opening_vec(u_ap, up_deg * 1.075, lo_deg * 1.045, float(sp.eye_tilt_rad))
            ay_mid = 0.5 * (ay_u + ay_l)
            is_upper = ay_e >= ay_mid

            dist_up = np.maximum(0.0, ay_e - ay_u)
            dist_lo = np.maximum(0.0, ay_l - ay_e)
            w_rad_up = 1.0 - _smootherstep_arr(math.radians(3.0), math.radians(30.0), dist_up)
            w_rad_lo = 1.0 - _smootherstep_arr(math.radians(3.0), math.radians(24.0), dist_lo)
            w_r_fade = 1.0 - _smootherstep_arr(eye_r * 1.24, eye_r * 1.85, r_e)

            d_ay = np.where(
                is_upper,
                d_up * w_canth * w_rad_up * w_r_fade,
                d_lo * w_canth * w_rad_lo * w_r_fade,
            )
            active = np.abs(d_ay) > 1e-5
            if np.any(active):
                act_idx = loc_sel[active]
                hv[act_idx] = _rotate_eye_vertices_spherical(
                    hv[act_idx], ctr, eye_r, d_ay[active], min_r_ratio=1.022, cornea_bulge=0.060,
                )

    # ── 2. TMJ Jaw Opening, Lip-Parting Aperture & Viseme Sculpting ──
    if state.has_mouth_motion():
        m_y = float(sp.mouth_y)
        m_hw = max(1e-4, float(sp.mouth_half_w))
        ry = float(sp.ry)
        rx = float(sp.rx)
        cz = float(sp.head_cz)
        chin_y = float(sp.chin_y)

        # 2a. Anatomical TMJ Jaw Hinge Rotation (condyle right anterior to tragus: ear_z + 0.04 * rx)
        jaw = state.jaw_open
        if jaw > 1e-4:
            p_tmj = np.array([0.0, float(sp.ear_y) - 0.16 * ry, float(sp.ear_z) + 0.04 * rx], dtype=np.float64)
            jaw_rad = math.radians(21.0 * jaw)
            w_y_jaw = 1.0 - _smootherstep_arr(m_y - 0.015 * ry, m_y + 0.055 * ry, hv[:, 1])
            w_z_jaw = _smootherstep_arr(cz - 0.18 * rx, cz + 0.35 * rx, hv[:, 2])
            w_x_jaw = 1.0 - _smootherstep_arr(rx * 0.58, rx * 1.02, np.abs(hv[:, 0]))
            w_neck_j = _smootherstep_arr(chin_y - 0.14 * ry, chin_y + 0.04 * ry, hv[:, 1])
            w_jaw = w_y_jaw * w_z_jaw * w_x_jaw * w_neck_j
            j_sel = np.nonzero(w_jaw > 1e-4)[0]
            if j_sel.size > 0:
                ang_v = jaw_rad * w_jaw[j_sel]
                ca = np.cos(ang_v)
                sa = np.sin(ang_v)
                dy_j = hv[j_sel, 1] - p_tmj[1]
                dz_j = hv[j_sel, 2] - p_tmj[2]
                hv[j_sel, 1] = p_tmj[1] + dy_j * ca - dz_j * sa
                hv[j_sel, 2] = p_tmj[2] + dy_j * sa + dz_j * ca

        # 2b. Localized Lip-Parting & Viseme Shaping
        in_mouth = (
            (hv[:, 2] > cz + 0.20 * rx)
            & (np.abs(hv[:, 0]) < m_hw * 2.15)
            & (hv[:, 1] > chin_y - 0.04 * ry)
            & (hv[:, 1] < float(sp.nose_base_y) + 0.06 * ry)
        )
        m_sel = np.nonzero(in_mouth)[0]
        if m_sel.size > 0:
            pm = hv[m_sel]
            x_n = pm[:, 0] / m_hw
            abs_xn = np.abs(x_n)
            y_rel = (pm[:, 1] - m_y) / max(1e-4, 0.11 * ry)

            w_mid = np.exp(-((abs_xn / 0.88) ** 2.2))
            w_lip_band = np.exp(-((y_rel / 1.45) ** 2))
            w_upper = _smootherstep_arr(-0.12, 0.35, y_rel) * np.exp(-((np.maximum(0.0, y_rel - 0.45) / 1.15) ** 2))
            w_lower = _smootherstep_arr(-0.12, 0.35, -y_rel) * np.exp(-((np.maximum(0.0, -y_rel - 0.45) / 1.15) ** 2))
            w_corner = np.exp(-(((abs_xn - 0.92) / 0.48) ** 2)) * np.exp(-((y_rel / 1.35) ** 2))

            dx = np.zeros(m_sel.size, dtype=np.float64)
            dy = np.zeros(m_sel.size, dtype=np.float64)
            dz = np.zeros(m_sel.size, dtype=np.float64)

            protrude = min(1.0, 0.48 * state.mouth_funnel + 0.85 * state.mouth_pucker)
            if jaw > 1e-4:
                dy += jaw * (0.060 * ry * w_upper * w_mid - 0.042 * ry * w_lower * w_mid)
                dx += -jaw * (0.10 * m_hw) * np.sign(x_n) * w_corner
                w_ap_x = np.exp(-((abs_xn / max(0.38, 0.74 - 0.30 * protrude)) ** 2.4))
                w_seam = np.exp(-((y_rel / 0.48) ** 2)) * w_ap_x
                dz += -jaw * (1.0 - 0.55 * protrude) * (0.28 * rx) * w_seam

            if state.mouth_smile > 1e-4:
                sm = state.mouth_smile
                dx += sm * (0.16 * m_hw) * np.sign(x_n) * w_corner
                dy += sm * (0.068 * ry) * w_corner + sm * (0.015 * ry) * w_upper * w_mid
                dz += -sm * (0.045 * rx) * w_corner

            if state.mouth_frown > 1e-4:
                fr = state.mouth_frown
                dy += -fr * (0.058 * ry) * w_corner
                dx += -fr * (0.05 * m_hw) * np.sign(x_n) * w_corner

            if state.mouth_wide > 1e-4:
                mw = state.mouth_wide
                dx += mw * (0.14 * m_hw) * np.sign(x_n) * w_corner

            narrow = min(1.0, 0.55 * state.mouth_funnel + 0.95 * state.mouth_pucker)
            if narrow > 1e-4:
                dx += -narrow * (0.28 * m_hw) * np.sign(x_n) * (0.55 * w_corner + 0.45 * w_lip_band * np.minimum(1.0, abs_xn))
            if protrude > 1e-4:
                w_rim_p = np.clip(w_upper + w_lower, 0.0, 1.0)
                dz += protrude * (0.13 * rx) * (0.72 * w_rim_p + 0.28 * w_lip_band) * w_mid
                dy += state.mouth_funnel * (0.030 * ry * w_upper * w_mid - 0.030 * ry * w_lower * w_mid)

            if state.mouth_press > 1e-4:
                pr = state.mouth_press
                dy += pr * (-0.022 * ry * w_upper * w_mid + 0.022 * ry * w_lower * w_mid)
                dz += -pr * (0.045 * rx) * w_lip_band * w_mid

            if state.lip_tuck > 1e-4:
                lt = state.lip_tuck
                dz += -lt * (0.12 * rx) * w_lower * w_mid
                dy += lt * (0.032 * ry) * w_lower * w_mid + lt * (0.020 * ry) * w_upper * w_mid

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
    Rotates upper & lower 3D eyelash fringes spherically in lockstep with the eyelid blink,
    squint, widen, and gaze lid-follow while preserving strict `>= 1.048 * eye_r` globe clearance!
    """
    if not state.has_eye_motion() or len(lash_verts) == 0:
        return lash_verts

    out = lash_verts.astype(np.float64, copy=True)
    eye_r = float(sp.eye_r)
    ang_x_max = math.radians(66.0)

    for is_r, sgn in ((False, -1.0), (True, 1.0)):
        d_up, d_lo, up_deg, lo_deg = _compute_lid_angular_deltas(sp, state, config, is_right=is_r)
        if max(abs(d_up), abs(d_lo)) < 1e-5:
            continue
        side_idx = np.nonzero((out[:, 0] >= 0.0) if is_r else (out[:, 0] < 0.0))[0]
        if side_idx.size == 0:
            continue

        ctr = np.array([sgn * float(sp.eye_x), float(sp.eye_y), float(sp.eye_cz)], dtype=np.float64)
        rel = out[side_idx] - ctr[None, :]
        r = np.maximum(1e-6, np.linalg.norm(rel, axis=1))
        ax = np.arctan2(rel[:, 0] * sgn, np.maximum(1e-5, rel[:, 2]))
        ay = np.arcsin(np.clip(rel[:, 1] / r, -1.0, 1.0))

        u_ap = np.clip(ax / (0.86 * ang_x_max), -1.0, 1.0)
        t_pos = 0.5 * (u_ap + 1.0)
        w_canth = np.clip(np.sin(math.pi * t_pos), 0.0, 1.0) ** 0.62

        ay_u, ay_l = _eval_palpebral_opening_vec(u_ap, up_deg * 1.075, lo_deg * 1.045, float(sp.eye_tilt_rad))
        ay_mid = 0.5 * (ay_u + ay_l)
        d_ay = np.where(ay >= ay_mid, d_up * w_canth, d_lo * w_canth)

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
    Smoothly elevates the lower tear meniscus with lower-lid squint/blink while keeping
    the medial lacrimal caruncle anchored and maintaining `>= 1.022 * eye_r` clearance.
    """
    if not state.has_eye_motion() or len(wet_verts) == 0:
        return wet_verts

    out = wet_verts.astype(np.float64, copy=True)
    eye_r = float(sp.eye_r)
    ang_x_max = math.radians(66.0)

    for is_r, sgn in ((False, -1.0), (True, 1.0)):
        _, d_lo, _, _ = _compute_lid_angular_deltas(sp, state, config, is_right=is_r)
        if abs(d_lo) < 1e-5:
            continue
        side_idx = np.nonzero((out[:, 0] >= 0.0) if is_r else (out[:, 0] < 0.0))[0]
        if side_idx.size == 0:
            continue

        ctr = np.array([sgn * float(sp.eye_x), float(sp.eye_y), float(sp.eye_cz)], dtype=np.float64)
        rel = out[side_idx] - ctr[None, :]
        ax = np.arctan2(rel[:, 0] * sgn, np.maximum(1e-5, rel[:, 2]))
        u_ap = np.clip(ax / (0.86 * ang_x_max), -1.0, 1.0)
        w_men = _smootherstep_arr(-0.82, -0.45, u_ap) * (np.clip(np.sin(math.pi * 0.5 * (u_ap + 1.0)), 0.0, 1.0) ** 0.62)
        d_ay = d_lo * w_men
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
    Modulates per-vertex skin colors on open visemes (`jaw_open > 0.04`) so the recessed
    inner lip-seam aperture shades smoothly into a dark burgundy-black 3D oral cavity instead
    of a flat stretched-skin dimple, while keeping crisp vermilion upper & lower lip rims.
    """
    if state.jaw_open < 0.04:
        return base_colors

    sv = sim_verts_rest.astype(np.float64)
    if head_mask is not None:
        h_idx = np.nonzero(head_mask)[0]
    else:
        h_idx = np.arange(len(sv), dtype=np.int32)
    if h_idx.size == 0:
        return base_colors

    m_y = float(sp.mouth_y)
    m_hw = max(1e-4, float(sp.mouth_half_w))
    ry = float(sp.ry)
    rx = float(sp.rx)
    cz = float(sp.head_cz)
    protrude = min(1.0, 0.48 * state.mouth_funnel + 0.85 * state.mouth_pucker)

    hv = sv[h_idx]
    in_m = (
        (hv[:, 2] > cz + 0.45 * rx)
        & (np.abs(hv[:, 0]) < m_hw * 1.15)
        & (np.abs(hv[:, 1] - m_y) < 0.14 * ry)
    )
    loc = np.nonzero(in_m)[0]
    if loc.size == 0:
        return base_colors

    pm = hv[loc]
    x_n = np.abs(pm[:, 0]) / m_hw
    y_rel = np.abs(pm[:, 1] - m_y) / max(1e-4, 0.11 * ry)
    half_x = max(0.34, 0.72 - 0.30 * protrude)
    half_y = 0.38 + 0.22 * state.jaw_open
    rad_oval = np.hypot(x_n / half_x, y_rel / half_y)
    w_cav = (1.0 - _smootherstep_arr(0.52, 1.04, rad_oval)) * min(1.0, (state.jaw_open - 0.03) / 0.22)
    if float(w_cav.max()) < 1e-4:
        return base_colors

    sim_dark = np.zeros(len(sv), dtype=np.float32)
    sim_dark[h_idx[loc]] = w_cav.astype(np.float32)
    ren_dark = sim_dark[render_sim_idx]
    if float(ren_dark.max()) < 1e-4:
        return base_colors

    out_c = base_colors.astype(np.float32, copy=True)
    w = ren_dark
    out_c[:, 0] = out_c[:, 0] * (1.0 - w * 0.86)
    out_c[:, 1] = out_c[:, 1] * (1.0 - w * 0.94)
    out_c[:, 2] = out_c[:, 2] * (1.0 - w * 0.93)
    return out_c


def deform_mouth_interior_rest(
    mouth_verts: np.ndarray,
    sp: Any,
    state: FacialState3D,
) -> np.ndarray:
    """
    Articulates the 3D lower dental arch (`verts[26:52]`) & lower oral cavity (`verts[52:78]`)
    around the anatomical TMJ jaw pivot when `jaw_open > 0`, keeping the upper teeth fixed
    to the maxilla and strictly hidden behind closed lips at rest!
    """
    if state.jaw_open < 1e-4 or len(mouth_verts) < 52:
        return mouth_verts

    out = mouth_verts.astype(np.float64, copy=True)
    ry = float(sp.ry)
    rx = float(sp.rx)
    p_tmj = np.array([0.0, float(sp.ear_y) - 0.16 * ry, float(sp.ear_z) + 0.04 * rx], dtype=np.float64)
    jaw_rad = math.radians(21.0 * state.jaw_open)
    ca, sa = math.cos(jaw_rad), math.sin(jaw_rad)

    lo_idx = slice(26, 52)
    dy_l = out[lo_idx, 1] - p_tmj[1]
    dz_l = out[lo_idx, 2] - p_tmj[2]
    out[lo_idx, 1] = p_tmj[1] + dy_l * ca - dz_l * sa
    out[lo_idx, 2] = p_tmj[2] + dy_l * sa + dz_l * ca

    if len(out) >= 78:
        cav_bot = np.arange(53, 78, 2)
        dy_c = out[cav_bot, 1] - p_tmj[1]
        dz_c = out[cav_bot, 2] - p_tmj[2]
        out[cav_bot, 1] = p_tmj[1] + dy_c * ca - dz_c * sa
        out[cav_bot, 2] = p_tmj[2] + dy_c * sa + dz_c * ca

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
