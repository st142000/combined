"""
Shared Anatomical Proportion & Lip Palette Specifications (`_anatomy_specs.py`).

Single source of truth for neck proportions, shoulder/torso silhouette ratios, and
skin-harmonized lip palettes shared by both `engine.characters.two_d` and
`engine.characters.three_d` (eliminating cross-dependencies between 2D and 3D).
"""

from typing import Any, Optional, Tuple

from ._opts import clamp_u8
from .config import CharacterConfig
from .types import BodyType, FaceShape


# True anatomical human neck proportions expressed directly as fractions of actual rendered head size
# (`head_w = 0.446 * sf * head_scale * face_width`, `head_h = 0.482 * sf * head_scale * face_height`):
#   - `w_frac` (~0.34..0.42 of head_w): full, sturdy human neck thickness
#   - `h_frac` (~0.020..0.030 of head_h): compact, natural human chin-to-collar height (never a giraffe neck!)
#   - `w_col = w_mid / 0.835`: rest shirt collar opening (`2 * 0.432 * w_col = 1.035 * w_mid`) frames the neck cleanly
_NECK_HEAD_RATIOS = {
    "athlete":           (0.388, 0.025),
    "child":             (0.338, 0.020),
    "software_engineer": (0.415, 0.025),
    "gridnum_host":      (0.415, 0.025),
    "scientist":         (0.402, 0.026),
    "dev":               (0.415, 0.025),
    "student":           (0.392, 0.026),
    "woman_leader":      (0.368, 0.030),
    "punk":              (0.385, 0.026),
    "businessman":       (0.412, 0.026),
    "gentleman":         (0.402, 0.026),
}

_FACE_JAW_FLARE = {
    FaceShape.SQUARE: 1.090,
    FaceShape.ROUND: 1.084,
    FaceShape.OVAL: 1.080,
    FaceShape.DIAMOND: 1.070,
    FaceShape.HEART: 1.064,
}


def _resolve_neck_head_ratios(cid: str, body: Any, face: Any) -> Tuple[float, float]:
    """Resolves `(w_mid / head_w, vis_neck / head_h)` human neck ratios from character id, body, and face."""
    if cid in _NECK_HEAD_RATIOS:
        return _NECK_HEAD_RATIOS[cid]
    if body == BodyType.STOCKY:
        return _NECK_HEAD_RATIOS["athlete"]
    if body == BodyType.CHILD:
        return _NECK_HEAD_RATIOS["child"]
    if body == BodyType.TALL:
        return _NECK_HEAD_RATIOS["scientist"]
    if body == BodyType.SLIM:
        return _NECK_HEAD_RATIOS["punk"] if face == FaceShape.DIAMOND else _NECK_HEAD_RATIOS["student"]
    if face in (FaceShape.SQUARE, FaceShape.HEART):
        return _NECK_HEAD_RATIOS["businessman"]
    if face == FaceShape.DIAMOND:
        return _NECK_HEAD_RATIOS["punk"]
    return (0.402, 0.026)


def get_neck_specs(sf: float, config: Optional[CharacterConfig]) -> Tuple[float, float, float, float, float]:
    """Returns `(w_mid, w_jaw, w_col, w_bot, vis_neck)` human neck dimensions locked to rendered head size."""
    cid = getattr(config, "character_id", "") if config else ""
    body = getattr(config, "body_type", BodyType.AVERAGE) if config else BodyType.AVERAGE
    face = getattr(config, "face_shape", FaceShape.OVAL) if config else FaceShape.OVAL
    bp = config.get_body_params() if (config is not None and hasattr(config, "get_body_params")) else {}
    head_sc = max(0.70, min(1.35, float(bp.get("head_scale", getattr(config, "head_scale", 0.92) if config else 0.92))))
    face_w = max(0.75, min(1.30, float(getattr(config, "face_width", 1.0) if config else 1.0)))
    face_h = max(0.75, min(1.30, float(getattr(config, "face_height", 1.0) if config else 1.0)))
    hw = 0.446 * sf * head_sc * face_w
    hh = 0.482 * sf * head_sc * face_h
    w_frac, h_frac = _resolve_neck_head_ratios(cid, body, face)
    neck_w_mul = max(0.75, min(1.30, float(getattr(config, "neck_width", 1.0)) if config else 1.0))
    neck_l_mul = max(0.75, min(1.35, float(getattr(config, "neck_length", 1.0)) if config else 1.0))
    # Soften extreme face_width sliders so neck stays anatomical on ultra-wide or narrow faces
    w_mid = w_frac * hw * (0.65 + 0.35 / face_w) * neck_w_mul
    w_jaw = w_mid * _FACE_JAW_FLARE.get(face, 1.070)
    w_col = w_mid / 0.835
    w_bot = w_mid * 1.24
    vis_neck = h_frac * hh * neck_l_mul
    return w_mid, w_jaw, w_col, w_bot, vis_neck


_SHOULDER_CID_SPECS = {
    "athlete": (0.042, 0.22, 0.420, 0.92, 0.98, 0.05, 0.04, 0.024),
    "child": (0.025, 0.20, 0.398, 0.96, 1.00, 0.06, 0.0, 0.015),
    "woman_leader": (0.036, 0.20, 0.402, 0.91, 1.00, 0.05, 0.03, 0.025),
    "software_engineer": (0.036, 0.205, 0.410, 0.95, 1.00, 0.05, 0.03, 0.024),
    "scientist": (0.036, 0.205, 0.408, 0.93, 0.99, 0.05, 0.03, 0.025),
}


def _resolve_shoulder_ratios(cid: str, body: Any) -> Tuple[float, ...]:
    """Resolves dimensionless shoulder and torso ratios for an archetype."""
    if cid in _SHOULDER_CID_SPECS:
        return _SHOULDER_CID_SPECS[cid]
    if body == BodyType.STOCKY:
        return _SHOULDER_CID_SPECS["athlete"]
    if body == BodyType.CHILD:
        return _SHOULDER_CID_SPECS["child"]
    if body == BodyType.SLIM and cid != "punk":
        return _SHOULDER_CID_SPECS["woman_leader"]
    if body == BodyType.TALL:
        return _SHOULDER_CID_SPECS["scientist"]
    return (0.038, 0.21, 0.408, 0.93, 0.99, 0.05, 0.03, 0.025)


def _get_shoulder_specs(w: float, h: float, cr: float = 0.0, config: Optional[CharacterConfig] = None) -> Tuple[float, ...]:
    """Returns shared shoulder slope and torso silhouette ratios across renderers and kinematics."""
    cid = getattr(config, "character_id", "") if config else ""
    body = getattr(config, "body_type", None) if config else None
    sd, nh, sx, wr, hr, rb, tc, ha = _resolve_shoulder_ratios(cid, body)
    if config is not None:
        sh_mul = max(0.75, min(1.35, float(getattr(config, "shoulder_width", 1.0))))
        w_mul = max(0.70, min(1.35, float(getattr(config, "waist_width", 1.0))))
        h_mul = max(0.75, min(1.35, float(getattr(config, "hip_width", 1.0))))
        sx = sx * sh_mul
        if abs(w_mul - 1.0) > 1e-5 or abs(sh_mul - 1.0) > 1e-5:
            wr = max(0.62, min(1.22, wr * (w_mul / sh_mul)))
        if abs(h_mul - 1.0) > 1e-5 or abs(sh_mul - 1.0) > 1e-5:
            hr = max(0.68, min(1.25, hr * (h_mul / sh_mul)))
    return sd * h, nh * w, sx * w, wr, hr, max(cr, rb * w), tc, ha * h


def _lip_palette(
    color: Any,
    config: Optional[Any] = None,
) -> Tuple[Tuple[int, int, int], Tuple[int, int, int], Tuple[int, int, int]]:
    """Derives natural skin-harmonized lip vermilion, warm rose-umber parting tone, and soft lower-lip tone (never chalky white)."""
    custom_lip = getattr(config, "lip_color", None) if config is not None else None
    if custom_lip is not None and len(custom_lip) >= 3:
        lr, lg, lb = int(custom_lip[0]), int(custom_lip[1]), int(custom_lip[2])
        muted = (clamp_u8(lr), clamp_u8(lg), clamp_u8(lb))
        seam = (clamp_u8(lr * 0.56), clamp_u8(lg * 0.42), clamp_u8(lb * 0.44))
        lower_warm = (clamp_u8(lr * 0.94 + 14), clamp_u8(lg * 0.92 + 10), clamp_u8(lb * 0.92 + 12))
        return muted, seam, lower_warm

    skin = None
    if config is not None and hasattr(config, "get_skin"):
        try:
            skin = config.get_skin()
        except Exception:
            skin = None

    if skin is not None and len(skin) >= 3:
        sr, sg, sb = int(skin[0]), int(skin[1]), int(skin[2])
        lum = (0.299 * sr + 0.587 * sg + 0.114 * sb) / 255.0
        muted = (
            clamp_u8(sr * 0.72 + 44.0 * (0.30 + 0.70 * lum)),
            clamp_u8(sg * 0.52 + 24.0 * (0.30 + 0.70 * lum)),
            clamp_u8(sb * 0.50 + 24.0 * (0.30 + 0.70 * lum)),
        )
        # Healthy natural lower-lip tone (slightly warmer/fuller than shaded upper lip, blended toward skin—never white paste)
        lower_warm = (
            clamp_u8(muted[0] * 0.68 + sr * 0.32 + 6.0 * lum),
            clamp_u8(muted[1] * 0.68 + sg * 0.32 + 4.0 * lum),
            clamp_u8(muted[2] * 0.68 + sb * 0.32 + 3.0 * lum),
        )
    else:
        r, g, b = int(color[0]), int(color[1]), int(color[2])
        muted = (
            clamp_u8(r * 0.45 + 110),
            clamp_u8(g * 0.45 + 88),
            clamp_u8(b * 0.45 + 82),
        )
        lower_warm = (
            clamp_u8(muted[0] + 12),
            clamp_u8(muted[1] + 9),
            clamp_u8(muted[2] + 8),
        )

    # Warm rose-umber interior seam/corner tone (intentionally NEVER black)
    seam = (
        clamp_u8(muted[0] * 0.60),
        clamp_u8(muted[1] * 0.46),
        clamp_u8(muted[2] * 0.46),
    )
    return muted, seam, lower_warm


def _gum_palette(config: Optional[Any] = None) -> Tuple[float, float, float]:
    """
    Phase 79 Complexion- & Lip-Harmonized Gingival RGB `(r, g, b)` in `[0, 1]`:
    Derives natural healthy gingiva directly from the character's skin melanin luminance and
    `_lip_palette()` vermilion undertone:
      - Pale/light complexions -> soft coral-pink gums
      - Warm/medium/olive complexions -> warm terracotta-rose gums matched to skin & lips
      - Brown/deep complexions -> natural melanin-warm dusky rose-coral (never neon pink, never black!)
    """
    up_lip, _, _ = _lip_palette((180, 95, 92), config)
    lr, lg, lb = up_lip[0] / 255.0, up_lip[1] / 255.0, up_lip[2] / 255.0

    skin = None
    if config is not None and hasattr(config, "get_skin"):
        try:
            skin = config.get_skin()
        except Exception:
            skin = None
    if skin is not None and len(skin) >= 3:
        sr, sg, sb = float(skin[0]) / 255.0, float(skin[1]) / 255.0, float(skin[2]) / 255.0
    else:
        sr, sg, sb = 0.92, 0.78, 0.64

    lum = 0.299 * sr + 0.587 * sg + 0.114 * sb
    mel = 0.62 + 0.38 * lum  # smooth melanin coupling: ~0.72 (deep) .. ~0.97 (pale)
    # Blend character's own lip vermilion & skin warmth with living vascular coral mucosa
    g_r = min(0.94, max(0.50, 0.48 * lr + 0.14 * sr + 0.38 * (0.91 * mel)))
    g_g = min(0.66, max(0.25, 0.46 * lg + 0.12 * sg + 0.42 * (0.49 * mel)))
    g_b = min(0.64, max(0.24, 0.46 * lb + 0.12 * sb + 0.42 * (0.47 * mel)))
    # Keep healthy warm rose-coral hue on every complexion (never purple-grey!)
    g_b = min(g_b, g_g + 0.015)
    return float(g_r), float(g_g), float(g_b)


__all__ = [
    "_FACE_JAW_FLARE",
    "_NECK_HEAD_RATIOS",
    "_SHOULDER_CID_SPECS",
    "_get_shoulder_specs",
    "_gum_palette",
    "_lip_palette",
    "_resolve_neck_head_ratios",
    "_resolve_shoulder_ratios",
    "get_neck_specs",
]
