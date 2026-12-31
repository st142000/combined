"""
Composable Character DNA Schema, Bounds Validator, and JSON Schema Exporter.

Separates pure character identity & wardrobe (`CharacterDNA`) from per-shot
camera, lighting, yaw, and render-pipeline settings on `CharacterConfig`.
Designed so multimodal AI models and deterministic landmark extractors can
author, validate, clamp, and iteratively refine characters purely via JSON.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field, fields, replace
import json
import math
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple, Union

from .config import CharacterConfig, _coerce_bool, _coerce_enum, _coerce_rgb, _coerce_str_tuple
from .palettes import HAIR_COLORS, SKIN_TONES
from .types import BodyType, FaceShape, HairStyle, ShirtStyle

RGB = Tuple[int, int, int]

DNA_SCHEMA_VERSION: str = "1.0"

# Declarative single source of truth for continuous parameter bounds:
#   "section.field": (min_value, max_value, default_value, description)
DNA_FLOAT_BOUNDS: Dict[str, Tuple[float, float, float, str]] = {
    # Body proportions (active + Phase 2 decoupled controls)
    "body.height_factor":     (0.80, 1.25, 1.00, "Global stature multiplier."),
    "body.width_factor":      (0.78, 1.30, 1.00, "Global torso and limb width multiplier."),
    "body.limb_thickness":    (0.78, 1.35, 1.00, "Shared arm and leg thickness multiplier."),
    "body.arm_thickness":     (0.80, 1.25, 1.00, "Arm-specific thickness multiplier."),
    "body.leg_thickness":     (0.80, 1.25, 1.00, "Leg-specific thickness multiplier."),
    "body.shoulder_width":    (0.84, 1.22, 1.00, "Independent biacromial shoulder span multiplier."),
    "body.chest_width":       (0.84, 1.20, 1.00, "Independent upper-torso / chest breadth multiplier."),
    "body.waist_width":       (0.76, 1.22, 1.00, "Independent waist taper multiplier."),
    "body.hip_width":         (0.80, 1.22, 1.00, "Independent pelvis / hip width multiplier."),
    "body.neck_length":       (0.80, 1.30, 1.00, "Independent neck vertical length multiplier."),
    "body.neck_width":        (0.80, 1.25, 1.00, "Independent neck diameter multiplier."),
    "body.arm_length":        (0.85, 1.20, 1.00, "Independent arm length multiplier."),
    "body.leg_length":        (0.85, 1.20, 1.00, "Independent leg length multiplier."),
    "body.muscle_definition": (0.00, 1.00, 0.00, "Subtle anatomical muscle sculpting intensity (0..1)."),
    "body.bust_size":         (0.00, 1.00, 0.48, "Optional female bust projection (0=flat, 0.48=natural studio baseline, 1=full; null=auto)."),
    "body.bust_fullness":     (0.00, 1.00, 0.50, "Female bust vertical fullness distribution (0=tapered teardrop, 1=fuller upper pole)."),
    "body.bust_spacing":      (0.00, 1.00, 0.50, "Female bust medial-to-lateral splay (0=closer sternal valley, 1=wider lateral splay)."),
    # Face proportions & identity sliders
    "face.head_scale":          (0.75, 1.25, 1.00, "Overall head scale relative to torso."),
    "face.face_width":          (0.78, 1.25, 1.00, "Horizontal facial breadth multiplier."),
    "face.face_height":         (0.80, 1.25, 1.00, "Vertical facial height multiplier."),
    "face.jaw_width":           (0.70, 1.30, 1.00, "Lower jaw / gonial width multiplier."),
    "face.jaw_angle":           (0.00, 1.00, 0.50, "Jaw contour angularity (0=soft/round, 1=sharp/square)."),
    "face.chin_length":         (0.75, 1.30, 1.00, "Chin vertical drop multiplier."),
    "face.cheek_fullness":      (0.75, 1.30, 1.00, "Mid-face / zygomatic cheek fullness multiplier."),
    "face.forehead_height":     (0.80, 1.25, 1.00, "Upper cranial vault height multiplier."),
    "face.eye_size":            (0.65, 1.35, 0.86, "Eye radius multiplier."),
    "face.pupil_size":          (0.70, 1.35, 1.00, "Pupil / iris radius multiplier."),
    "face.eye_spacing":         (0.80, 1.25, 1.00, "Inter-ocular distance multiplier."),
    "face.eye_tilt":            (-0.35, 0.35, 0.00, "Canthal tilt (-downward, +upward)."),
    "face.lash_weight":         (0.00, 1.00, 0.00, "Upper eyelash thickness / prominence (0..1)."),
    "face.brow_spacing":        (0.80, 1.25, 1.00, "Horizontal spacing between eyebrows."),
    "face.brow_y_offset":       (-0.08, 0.08, 0.00, "Vertical eyebrow shift as fraction of head height."),
    "face.brow_arch":           (0.00, 1.00, 0.35, "Eyebrow arch curvature (0=flat, 1=high arch)."),
    "face.brow_thickness":      (0.55, 1.60, 1.00, "Eyebrow stroke thickness multiplier."),
    "face.mouth_y_offset":      (-0.08, 0.08, 0.00, "Vertical mouth shift as fraction of head height."),
    "face.mouth_width":         (0.75, 1.30, 1.00, "Resting mouth width multiplier."),
    "face.lip_fullness":        (0.65, 1.50, 1.00, "Lip volume / fullness multiplier."),
    "face.nose_scale":          (0.65, 1.40, 1.00, "Overall nose prominence multiplier."),
    "face.nose_width":          (0.65, 1.40, 1.00, "Nose bridge / alar width multiplier."),
    "face.nose_length":         (0.70, 1.35, 1.00, "Nose bridge length multiplier."),
    "face.face_border_width":   (0.50, 2.00, 1.00, "Boundary stroke width multiplier when face_border is enabled."),
    "face.blush_intensity":     (0.00, 1.00, 0.00, "Zygomatic cheek blush opacity (0=off, 1=strong)."),
    "face.eyeliner_intensity":  (0.00, 1.00, 0.00, "Upper lash-line eyeliner intensity (0=off, 1=strong)."),
    "face.facial_hair_density": (0.00, 1.00, 0.00, "Facial hair coverage opacity (0..1)."),
    "face.facial_hair_length":  (0.00, 1.00, 0.00, "Facial hair fullness / length (0..1)."),
    # Skin
    "skin.undertone_shift": (-0.15, 0.15, 0.00, "Warm/cool hue shift applied when deriving skin triad."),
    # Hair
    "hair.length":        (0.00, 1.00, 0.35, "Optional normalized hair length override (0=buzz, 1=waist-length)."),
    "hair.part_position": (-1.00, 1.00, 0.00, "Hair part position (-1=far left, 0=center, +1=far right)."),
    "hair.volume":        (0.60, 1.60, 1.00, "Hair silhouette crown / drape volume multiplier."),
    # Wardrobe
    "wardrobe.chest_logo_scale":    (0.30, 2.50, 1.00, "Scale multiplier for optional chest logo graphic."),
    "wardrobe.chest_logo_offset_x": (-0.50, 0.50, 0.00, "Horizontal chest logo offset in torso-width fraction."),
    "wardrobe.chest_logo_offset_y": (-0.50, 0.50, 0.00, "Vertical chest logo offset in torso-height fraction."),
    # Accessories
    "accessories.glasses_scale":        (0.75, 1.40, 1.00, "Uniform glasses frame scale multiplier."),
    "accessories.glasses_width_scale":  (0.75, 1.35, 1.00, "Glasses lens width multiplier."),
    "accessories.glasses_height_scale": (0.65, 1.35, 1.00, "Glasses lens height multiplier."),
}

DNA_ENUM_CHOICES: Dict[str, Tuple[str, ...]] = {
    "body.body_type":             tuple(m.value for m in BodyType),
    "body.body_sex":              ("auto", "male", "female", "neutral"),
    "face.face_shape":            tuple(m.value for m in FaceShape),
    "face.nose_style":            ("sculpted", "button"),
    "face.facial_hair_style":     ("none", "stubble", "mustache", "goatee", "short_beard", "full_beard"),
    "skin.skin_tone":             tuple(SKIN_TONES.keys()) + ("custom",),
    "hair.hair_style":            tuple(m.value for m in HairStyle),
    "hair.hair_color":            tuple(HAIR_COLORS.keys()) + ("custom",),
    "hair.texture":               ("straight", "wavy", "curly", "coily"),
    "hair.bangs":                 ("none", "side_sweep", "curtain", "straight", "spiky"),
    "wardrobe.shirt_style":       tuple(m.value for m in ShirtStyle),
    "wardrobe.inner_top_neckline": ("auto", "crew", "vneck", "scoop", "collared", "turtleneck", "lace_vneck"),
    "wardrobe.inner_top_pattern": ("solid", "stripe", "subtle_lace"),
    "wardrobe.outer_layer":       ("auto", "none", "blazer", "open_blazer", "hoodie", "jacket", "cardigan", "vest"),
    "wardrobe.sleeve_length":     ("auto", "sleeveless", "cap", "short", "three_quarter", "long", "rolled"),
    "wardrobe.bottom_style":      ("trousers", "jeans", "shorts", "skirt_short", "skirt_midi", "skirt_long"),
    "wardrobe.shoe_style":        ("default", "sneaker", "dress_shoe", "boot", "heel", "sandal"),
    "accessories.glasses_style":  ("round", "square", "rounded_square", "aviator"),
    "accessories.hat_style":      ("cap", "beanie", "top_hat"),
    "accessories.tie_style":      ("classic", "slim"),
    "accessories.earrings_style": ("none", "stud", "hoop", "drop"),
    "accessories.necklace_style": ("none", "chain", "pendant", "collar"),
}

_DNA_SECTION_KEYS = frozenset({
    "body", "face", "skin", "hair", "wardrobe", "accessories", "custom_layers",
})


def _clamp_finite(val: float, lo: float, hi: float, default: float) -> Tuple[float, bool]:
    """Clamps `val` to `[lo, hi]`, falling back to `default` if non-finite."""
    try:
        fv = float(val)
    except (TypeError, ValueError):
        return default, True
    if not math.isfinite(fv):
        return default, True
    clamped = max(lo, min(hi, fv))
    return clamped, (clamped != fv)


def _coerce_finite_float(val: Any, default: float) -> float:
    if val is None:
        return default
    fv = float(val)
    if not math.isfinite(fv):
        raise ValueError(f"Non-finite float value: {val!r}")
    return fv


def _coerce_choice(val: Any, choices: Sequence[str], default: str) -> str:
    if val is None:
        return default
    if hasattr(val, "value"):
        s = str(val.value).strip().lower()
    else:
        s = str(val).strip().lower().replace("-", "_").replace(" ", "_")
    return s if s in choices else default


def _is_valid_rgb(val: Any) -> bool:
    if not isinstance(val, (tuple, list)) or len(val) != 3:
        return False
    return all(isinstance(c, (int, float)) and not isinstance(c, bool) and 0 <= c <= 255 for c in val)


@dataclass(frozen=True)
class BodyDNA:
    """Anatomical stature and torso/limb proportion parameters."""

    body_type: BodyType = BodyType.AVERAGE
    height_factor: float = 1.0
    width_factor: float = 1.0
    limb_thickness: float = 1.0
    arm_thickness: float = 1.0
    leg_thickness: float = 1.0
    # Decoupled proportion controls (neutral defaults preserve Phase 1 parity)
    shoulder_width: float = 1.0
    chest_width: float = 1.0
    waist_width: float = 1.0
    hip_width: float = 1.0
    neck_length: float = 1.0
    neck_width: float = 1.0
    arm_length: float = 1.0
    leg_length: float = 1.0
    muscle_definition: float = 0.0
    body_sex: str = "auto"
    bust_size: Optional[float] = None
    bust_fullness: float = 0.50
    bust_spacing: float = 0.50


@dataclass(frozen=True)
class FaceDNA:
    """Cranial silhouette, facial feature proportions, makeup, and facial hair parameters."""

    face_shape: FaceShape = FaceShape.OVAL
    head_scale: float = 1.0
    face_width: float = 1.0
    face_height: float = 1.0
    jaw_width: float = 1.0
    jaw_angle: float = 0.5
    chin_length: float = 1.0
    cheek_fullness: float = 1.0
    forehead_height: float = 1.0
    eye_size: float = 0.86
    pupil_size: float = 1.0
    eye_spacing: float = 1.0
    eye_tilt: float = 0.0
    lash_weight: float = 0.0
    eye_color: Optional[RGB] = None
    brow_spacing: float = 1.0
    brow_y_offset: float = 0.0
    brow_arch: float = 0.35
    brow_thickness: float = 1.0
    mouth_y_offset: float = 0.0
    mouth_width: float = 1.0
    lip_fullness: float = 1.0
    lip_color: Optional[RGB] = None
    nose_style: str = "sculpted"
    nose_scale: float = 1.0
    nose_width: float = 1.0
    nose_length: float = 1.0
    face_border: bool = False
    face_border_color: Optional[RGB] = None
    face_border_width: float = 1.0
    # Cosmetics & facial hair (neutral defaults preserve Phase 1 parity)
    blush_intensity: float = 0.0
    blush_color: Optional[RGB] = None
    eyeliner_intensity: float = 0.0
    facial_hair_style: str = "none"
    facial_hair_density: float = 0.0
    facial_hair_length: float = 0.0
    facial_hair_color: Optional[RGB] = None


@dataclass(frozen=True)
class SkinDNA:
    """Complexion palette and optional neck/limb triad overrides."""

    skin_tone: str = "light"
    skin_color: RGB = (255, 224, 189)
    neck_color: Optional[RGB] = None
    limb_skin_color: Optional[RGB] = None
    undertone_shift: float = 0.0


@dataclass(frozen=True)
class HairDNA:
    """Hairstyle silhouette, color, and parametric groom descriptors."""

    hair_style: HairStyle = HairStyle.SHORT
    hair_color: str = "dark_brown"
    hair_color_rgb: RGB = (60, 40, 25)
    suppress_base_hair: bool = False
    # Parametric groom controls (Phase 3 renderer hooks; None/neutral preserves Phase 1 parity)
    texture: str = "straight"
    length: Optional[float] = None
    part_position: float = 0.0
    bangs: str = "none"
    volume: float = 1.0
    highlight_color: Optional[RGB] = None


@dataclass(frozen=True)
class WardrobeDNA:
    """Compositional clothing layers, colors, and branding placements."""

    shirt_style: ShirtStyle = ShirtStyle.T_SHIRT
    shirt_color: RGB = (65, 105, 225)
    pants_color: RGB = (50, 50, 50)
    shoes_color: RGB = (20, 20, 20)
    open_suit_front: bool = False
    chest_logo_path: Optional[str] = None
    chest_logo_scale: float = 1.0
    chest_logo_offset: Tuple[float, float] = (0.0, 0.0)
    # Compositional wardrobe controls ("auto"/"default" defers to shirt_style)
    inner_top_neckline: str = "auto"
    inner_top_color: Optional[RGB] = None
    inner_top_pattern: str = "solid"
    outer_layer: str = "auto"
    outer_layer_color: Optional[RGB] = None
    sleeve_length: str = "auto"
    bottom_style: str = "trousers"
    shoe_style: str = "default"


@dataclass(frozen=True)
class AccessoriesDNA:
    """Socketed eyewear, headwear, neckwear, and jewelry parameters."""

    glasses: bool = False
    glasses_style: str = "round"
    glasses_color: RGB = (40, 40, 40)
    glasses_scale: float = 1.0
    glasses_width_scale: float = 1.0
    glasses_height_scale: float = 1.0
    hat: bool = False
    hat_style: str = "cap"
    hat_color: RGB = (40, 40, 60)
    bowtie: bool = False
    bowtie_color: RGB = (180, 30, 30)
    tie: bool = False
    tie_style: str = "classic"
    tie_color: RGB = (215, 35, 45)
    # Socketed jewelry (Phase 3 renderer hooks)
    earrings_style: str = "none"
    earrings_color: Optional[RGB] = None
    necklace_style: str = "none"
    necklace_color: Optional[RGB] = None


@dataclass(frozen=True)
class CustomLayersDNA:
    """Optional registered Skia custom-layer hook identifiers for legacy client extensions."""

    face: Tuple[str, ...] = ()
    head: Tuple[str, ...] = ()
    torso: Tuple[str, ...] = ()


@dataclass(frozen=True)
class CharacterDNA:
    """
    Structured, serializable character identity & wardrobe specification.

    Excludes shot-specific state (yaw, lighting angle, drop shadows, GL toggle)
    so the same `CharacterDNA` can be dropped into any scene, pose, or lighting rig.
    """

    schema_version: str = DNA_SCHEMA_VERSION
    character_id: str = ""
    display_name: str = ""
    notes: str = ""
    body: BodyDNA = field(default_factory=BodyDNA)
    face: FaceDNA = field(default_factory=FaceDNA)
    skin: SkinDNA = field(default_factory=SkinDNA)
    hair: HairDNA = field(default_factory=HairDNA)
    wardrobe: WardrobeDNA = field(default_factory=WardrobeDNA)
    accessories: AccessoriesDNA = field(default_factory=AccessoriesDNA)
    custom_layers: CustomLayersDNA = field(default_factory=CustomLayersDNA)

    @classmethod
    def from_config(cls, cfg: CharacterConfig, *, display_name: str = "", notes: str = "") -> "CharacterDNA":
        """Extracts a pure `CharacterDNA` from an existing flat `CharacterConfig`."""
        return cls(
            schema_version=DNA_SCHEMA_VERSION,
            character_id=str(cfg.character_id or ""),
            display_name=str(display_name or ""),
            notes=str(notes or ""),
            body=BodyDNA(
                body_type=cfg.body_type,
                height_factor=float(cfg.height_factor),
                width_factor=float(cfg.width_factor),
                limb_thickness=float(cfg.limb_thickness),
                arm_thickness=float(cfg.arm_thickness),
                leg_thickness=float(cfg.leg_thickness),
                shoulder_width=float(getattr(cfg, "shoulder_width", 1.0)),
                chest_width=float(getattr(cfg, "chest_width", 1.0)),
                waist_width=float(getattr(cfg, "waist_width", 1.0)),
                hip_width=float(getattr(cfg, "hip_width", 1.0)),
                neck_length=float(getattr(cfg, "neck_length", 1.0)),
                neck_width=float(getattr(cfg, "neck_width", 1.0)),
                arm_length=float(getattr(cfg, "arm_length", 1.0)),
                leg_length=float(getattr(cfg, "leg_length", 1.0)),
                muscle_definition=float(getattr(cfg, "muscle_definition", 0.0)),
                body_sex=str(getattr(cfg, "body_sex", "auto")),
                bust_size=(
                    None if getattr(cfg, "bust_size", None) is None else float(getattr(cfg, "bust_size"))
                ),
                bust_fullness=float(getattr(cfg, "bust_fullness", 0.50)),
                bust_spacing=float(getattr(cfg, "bust_spacing", 0.50)),
            ),
            face=FaceDNA(
                face_shape=cfg.face_shape,
                head_scale=float(cfg.head_scale),
                face_width=float(cfg.face_width),
                face_height=float(cfg.face_height),
                jaw_width=float(cfg.jaw_width),
                jaw_angle=float(getattr(cfg, "jaw_angle", 0.5)),
                chin_length=float(cfg.chin_length),
                cheek_fullness=float(cfg.cheek_fullness),
                forehead_height=float(cfg.forehead_height),
                eye_size=float(cfg.eye_size),
                pupil_size=float(cfg.pupil_size),
                eye_spacing=float(cfg.eye_spacing),
                eye_tilt=float(getattr(cfg, "eye_tilt", 0.0)),
                lash_weight=float(getattr(cfg, "lash_weight", 0.0)),
                eye_color=tuple(cfg.eye_color[:3]) if cfg.eye_color is not None else None,  # type: ignore[arg-type]
                brow_spacing=float(cfg.brow_spacing),
                brow_y_offset=float(cfg.brow_y_offset),
                brow_arch=float(getattr(cfg, "brow_arch", 0.35)),
                brow_thickness=float(getattr(cfg, "brow_thickness", 1.0)),
                mouth_y_offset=float(cfg.mouth_y_offset),
                mouth_width=float(getattr(cfg, "mouth_width", 1.0)),
                lip_fullness=float(getattr(cfg, "lip_fullness", 1.0)),
                lip_color=tuple(cfg.lip_color[:3]) if cfg.lip_color is not None else None,  # type: ignore[arg-type]
                nose_style=str(cfg.nose_style),
                nose_scale=float(cfg.nose_scale),
                nose_width=float(cfg.nose_width),
                nose_length=float(cfg.nose_length),
                face_border=bool(cfg.face_border),
                face_border_color=(
                    tuple(cfg.face_border_color[:3]) if cfg.face_border_color is not None else None  # type: ignore[arg-type]
                ),
                face_border_width=float(cfg.face_border_width),
                blush_intensity=float(getattr(cfg, "blush_intensity", 0.0)),
                blush_color=(
                    tuple(cfg.blush_color[:3]) if getattr(cfg, "blush_color", None) is not None else None  # type: ignore[arg-type]
                ),
                eyeliner_intensity=float(getattr(cfg, "eyeliner_intensity", 0.0)),
                facial_hair_style=str(getattr(cfg, "facial_hair_style", "none")),
                facial_hair_density=float(getattr(cfg, "facial_hair_density", 0.0)),
                facial_hair_length=float(getattr(cfg, "facial_hair_length", 0.0)),
                facial_hair_color=(
                    tuple(cfg.facial_hair_color[:3]) if getattr(cfg, "facial_hair_color", None) is not None else None  # type: ignore[arg-type]
                ),
            ),
            skin=SkinDNA(
                skin_tone=str(cfg.skin_tone),
                skin_color=tuple(cfg.skin_color[:3]),  # type: ignore[arg-type]
                neck_color=tuple(cfg.neck_color[:3]) if cfg.neck_color is not None else None,  # type: ignore[arg-type]
                limb_skin_color=(
                    tuple(cfg.limb_skin_color[:3]) if cfg.limb_skin_color is not None else None  # type: ignore[arg-type]
                ),
                undertone_shift=float(getattr(cfg, "undertone_shift", 0.0)),
            ),
            hair=HairDNA(
                hair_style=cfg.hair_style,
                hair_color=str(cfg.hair_color),
                hair_color_rgb=tuple(cfg.hair_color_rgb[:3]),  # type: ignore[arg-type]
                suppress_base_hair=bool(cfg.suppress_base_hair),
                texture=str(getattr(cfg, "hair_texture", "straight")),
                length=(
                    None if getattr(cfg, "hair_length", None) is None else float(getattr(cfg, "hair_length"))
                ),
                part_position=float(getattr(cfg, "hair_part_position", 0.0)),
                bangs=str(getattr(cfg, "hair_bangs", "none")),
                volume=float(getattr(cfg, "hair_volume", 1.0)),
                highlight_color=(
                    tuple(cfg.hair_highlight_color[:3])
                    if getattr(cfg, "hair_highlight_color", None) is not None
                    else None  # type: ignore[arg-type]
                ),
            ),
            wardrobe=WardrobeDNA(
                shirt_style=cfg.shirt_style,
                shirt_color=tuple(cfg.shirt_color[:3]),  # type: ignore[arg-type]
                pants_color=tuple(cfg.pants_color[:3]),  # type: ignore[arg-type]
                shoes_color=tuple(cfg.shoes_color[:3]),  # type: ignore[arg-type]
                open_suit_front=bool(cfg.open_suit_front),
                chest_logo_path=cfg.chest_logo_path,
                chest_logo_scale=float(cfg.chest_logo_scale),
                chest_logo_offset=(float(cfg.chest_logo_offset[0]), float(cfg.chest_logo_offset[1])),
                inner_top_neckline=str(getattr(cfg, "inner_top_neckline", "auto")),
                inner_top_color=(
                    tuple(cfg.inner_top_color[:3])
                    if getattr(cfg, "inner_top_color", None) is not None
                    else None  # type: ignore[arg-type]
                ),
                inner_top_pattern=str(getattr(cfg, "inner_top_pattern", "solid")),
                outer_layer=str(getattr(cfg, "outer_layer", "auto")),
                outer_layer_color=(
                    tuple(cfg.outer_layer_color[:3])
                    if getattr(cfg, "outer_layer_color", None) is not None
                    else None  # type: ignore[arg-type]
                ),
                sleeve_length=str(getattr(cfg, "sleeve_length", "auto")),
                bottom_style=str(getattr(cfg, "bottom_style", "trousers")),
                shoe_style=str(getattr(cfg, "shoe_style", "default")),
            ),
            accessories=AccessoriesDNA(
                glasses=bool(cfg.glasses),
                glasses_style=str(cfg.glasses_style),
                glasses_color=tuple(cfg.glasses_color[:3]),  # type: ignore[arg-type]
                glasses_scale=float(cfg.glasses_scale),
                glasses_width_scale=float(cfg.glasses_width_scale),
                glasses_height_scale=float(cfg.glasses_height_scale),
                hat=bool(cfg.hat),
                hat_style=str(cfg.hat_style),
                hat_color=tuple(cfg.hat_color[:3]),  # type: ignore[arg-type]
                bowtie=bool(cfg.bowtie),
                bowtie_color=tuple(cfg.bowtie_color[:3]),  # type: ignore[arg-type]
                tie=bool(cfg.tie),
                tie_style=str(cfg.tie_style),
                tie_color=tuple(cfg.tie_color[:3]),  # type: ignore[arg-type]
                earrings_style=str(getattr(cfg, "earrings_style", "none")),
                earrings_color=(
                    tuple(cfg.earrings_color[:3])
                    if getattr(cfg, "earrings_color", None) is not None
                    else None  # type: ignore[arg-type]
                ),
                necklace_style=str(getattr(cfg, "necklace_style", "none")),
                necklace_color=(
                    tuple(cfg.necklace_color[:3])
                    if getattr(cfg, "necklace_color", None) is not None
                    else None  # type: ignore[arg-type]
                ),
            ),
            custom_layers=CustomLayersDNA(
                face=tuple(cfg.custom_face_layers),
                head=tuple(cfg.custom_head_layers),
                torso=tuple(cfg.custom_torso_layers),
            ),
        )

    def to_config(
        self,
        base: Optional[CharacterConfig] = None,
        *,
        clamp: bool = True,
    ) -> CharacterConfig:
        """
        Compiles this `CharacterDNA` into a runtime `CharacterConfig`.

        If `base` is provided, shot-level rendering settings (yaw, lighting,
        GL flags, drop shadow) from `base` are preserved while all identity
        and wardrobe fields are overwritten from this DNA.
        """
        src = clamp_dna(self)[0] if clamp else self
        seed = replace(base) if base is not None else CharacterConfig()
        return replace(
            seed,
            character_id=src.character_id,
            # Body
            body_type=src.body.body_type,
            height_factor=src.body.height_factor,
            width_factor=src.body.width_factor,
            limb_thickness=src.body.limb_thickness,
            arm_thickness=src.body.arm_thickness,
            leg_thickness=src.body.leg_thickness,
            shoulder_width=src.body.shoulder_width,
            chest_width=src.body.chest_width,
            waist_width=src.body.waist_width,
            hip_width=src.body.hip_width,
            neck_length=src.body.neck_length,
            neck_width=src.body.neck_width,
            arm_length=src.body.arm_length,
            leg_length=src.body.leg_length,
            muscle_definition=src.body.muscle_definition,
            body_sex=src.body.body_sex,
            bust_size=src.body.bust_size,
            bust_fullness=src.body.bust_fullness,
            bust_spacing=src.body.bust_spacing,
            # Face
            face_shape=src.face.face_shape,
            head_scale=src.face.head_scale,
            face_width=src.face.face_width,
            face_height=src.face.face_height,
            jaw_width=src.face.jaw_width,
            jaw_angle=src.face.jaw_angle,
            chin_length=src.face.chin_length,
            cheek_fullness=src.face.cheek_fullness,
            forehead_height=src.face.forehead_height,
            eye_size=src.face.eye_size,
            pupil_size=src.face.pupil_size,
            eye_spacing=src.face.eye_spacing,
            eye_tilt=src.face.eye_tilt,
            lash_weight=src.face.lash_weight,
            eye_color=src.face.eye_color,
            brow_spacing=src.face.brow_spacing,
            brow_y_offset=src.face.brow_y_offset,
            brow_arch=src.face.brow_arch,
            brow_thickness=src.face.brow_thickness,
            mouth_y_offset=src.face.mouth_y_offset,
            mouth_width=src.face.mouth_width,
            lip_fullness=src.face.lip_fullness,
            lip_color=src.face.lip_color,
            nose_style=src.face.nose_style,
            nose_scale=src.face.nose_scale,
            nose_width=src.face.nose_width,
            nose_length=src.face.nose_length,
            face_border=src.face.face_border,
            face_border_color=src.face.face_border_color,
            face_border_width=src.face.face_border_width,
            blush_intensity=src.face.blush_intensity,
            blush_color=src.face.blush_color,
            eyeliner_intensity=src.face.eyeliner_intensity,
            facial_hair_style=src.face.facial_hair_style,
            facial_hair_density=src.face.facial_hair_density,
            facial_hair_length=src.face.facial_hair_length,
            facial_hair_color=src.face.facial_hair_color,
            # Skin
            skin_tone=src.skin.skin_tone,
            skin_color=src.skin.skin_color,
            neck_color=src.skin.neck_color,
            limb_skin_color=src.skin.limb_skin_color,
            undertone_shift=src.skin.undertone_shift,
            # Hair
            hair_style=src.hair.hair_style,
            hair_color=src.hair.hair_color,
            hair_color_rgb=src.hair.hair_color_rgb,
            suppress_base_hair=src.hair.suppress_base_hair,
            hair_texture=src.hair.texture,
            hair_length=src.hair.length,
            hair_part_position=src.hair.part_position,
            hair_bangs=src.hair.bangs,
            hair_volume=src.hair.volume,
            hair_highlight_color=src.hair.highlight_color,
            # Wardrobe
            shirt_style=src.wardrobe.shirt_style,
            shirt_color=src.wardrobe.shirt_color,
            pants_color=src.wardrobe.pants_color,
            shoes_color=src.wardrobe.shoes_color,
            open_suit_front=src.wardrobe.open_suit_front,
            chest_logo_path=src.wardrobe.chest_logo_path,
            chest_logo_scale=src.wardrobe.chest_logo_scale,
            chest_logo_offset=src.wardrobe.chest_logo_offset,
            inner_top_neckline=src.wardrobe.inner_top_neckline,
            inner_top_color=src.wardrobe.inner_top_color,
            inner_top_pattern=src.wardrobe.inner_top_pattern,
            outer_layer=src.wardrobe.outer_layer,
            outer_layer_color=src.wardrobe.outer_layer_color,
            sleeve_length=src.wardrobe.sleeve_length,
            bottom_style=src.wardrobe.bottom_style,
            shoe_style=src.wardrobe.shoe_style,
            # Accessories
            glasses=src.accessories.glasses,
            glasses_style=src.accessories.glasses_style,
            glasses_color=src.accessories.glasses_color,
            glasses_scale=src.accessories.glasses_scale,
            glasses_width_scale=src.accessories.glasses_width_scale,
            glasses_height_scale=src.accessories.glasses_height_scale,
            hat=src.accessories.hat,
            hat_style=src.accessories.hat_style,
            hat_color=src.accessories.hat_color,
            bowtie=src.accessories.bowtie,
            bowtie_color=src.accessories.bowtie_color,
            tie=src.accessories.tie,
            tie_style=src.accessories.tie_style,
            tie_color=src.accessories.tie_color,
            earrings_style=src.accessories.earrings_style,
            earrings_color=src.accessories.earrings_color,
            necklace_style=src.accessories.necklace_style,
            necklace_color=src.accessories.necklace_color,
            # Legacy custom Skia hooks
            custom_face_layers=src.custom_layers.face,
            custom_head_layers=src.custom_layers.head,
            custom_torso_layers=src.custom_layers.torso,
        )

    def to_dict(self) -> Dict[str, Any]:
        """Serializes this `CharacterDNA` into a clean, JSON-friendly nested dictionary."""
        def _convert(obj: Any) -> Any:
            if hasattr(obj, "value") and isinstance(obj, (BodyType, FaceShape, HairStyle, ShirtStyle)):
                return obj.value
            if isinstance(obj, tuple):
                return [_convert(x) for x in obj]
            if isinstance(obj, dict):
                return {k: _convert(v) for k, v in obj.items()}
            return obj

        return _convert(asdict(self))

    def to_json(self, *, indent: Optional[int] = 2) -> str:
        """Serializes this `CharacterDNA` to a formatted JSON string."""
        return json.dumps(self.to_dict(), indent=indent)

    def save_json(self, path: Union[str, Path], *, indent: int = 2) -> Path:
        """Writes this `CharacterDNA` as UTF-8 JSON to `path`."""
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(self.to_json(indent=indent) + "\n", encoding="utf-8")
        return out

    @classmethod
    def from_dict(
        cls,
        data: Optional[Mapping[str, Any]],
        base: Optional["CharacterDNA"] = None,
        *,
        clamp: bool = False,
    ) -> "CharacterDNA":
        """
        Parses a nested `CharacterDNA` mapping (or flat `CharacterConfig`-style dict)
        with optional `base` DNA or `preset` name.
        """
        if not data and base is None:
            return cls()
        payload = dict(data or {})
        preset_name = payload.pop("preset", None)

        if base is not None:
            seed = base
        elif preset_name:
            from .presets import CharacterPresets

            seed = cls.from_config(CharacterPresets.get(str(preset_name)))
        else:
            seed = cls()

        # Transparent fallback if a flat legacy CharacterConfig dict was supplied
        if not is_dna_mapping(payload) and payload:
            cfg = CharacterConfig.from_dict(payload, base=seed.to_config(clamp=False))
            result = cls.from_config(cfg, display_name=seed.display_name, notes=seed.notes)
            return clamp_dna(result)[0] if clamp else result

        body = _parse_section(BodyDNA, payload.get("body"), seed.body)
        face = _parse_section(FaceDNA, payload.get("face"), seed.face)
        skin = _parse_section(SkinDNA, payload.get("skin"), seed.skin)
        hair = _parse_section(HairDNA, payload.get("hair"), seed.hair)
        wardrobe = _parse_section(WardrobeDNA, payload.get("wardrobe"), seed.wardrobe)
        accessories = _parse_section(AccessoriesDNA, payload.get("accessories"), seed.accessories)
        custom_layers = _parse_custom_layers(payload.get("custom_layers"), seed.custom_layers)

        # Auto-select "custom" skin_tone / hair_color if caller gave RGB without explicitly setting tone/color key
        skin_raw = payload.get("skin")
        if isinstance(skin_raw, Mapping) and "skin_color" in skin_raw and "skin_tone" not in skin_raw:
            skin = replace(skin, skin_tone="custom")
        hair_raw = payload.get("hair")
        if isinstance(hair_raw, Mapping) and "hair_color_rgb" in hair_raw and "hair_color" not in hair_raw:
            hair = replace(hair, hair_color="custom")

        result = cls(
            schema_version=str(payload.get("schema_version", seed.schema_version) or DNA_SCHEMA_VERSION),
            character_id=str(payload.get("character_id", seed.character_id) or ""),
            display_name=str(payload.get("display_name", seed.display_name) or ""),
            notes=str(payload.get("notes", seed.notes) or ""),
            body=body,
            face=face,
            skin=skin,
            hair=hair,
            wardrobe=wardrobe,
            accessories=accessories,
            custom_layers=custom_layers,
        )
        return clamp_dna(result)[0] if clamp else result

    def apply_delta(self, delta: Mapping[str, Any], *, clamp: bool = True) -> "CharacterDNA":
        """Returns a new `CharacterDNA` with a partial nested delta applied (ideal for VLM refinement)."""
        return CharacterDNA.from_dict(delta, base=self, clamp=clamp)

    @classmethod
    def from_json(cls, raw_json: str, *, base: Optional["CharacterDNA"] = None, clamp: bool = False) -> "CharacterDNA":
        """Parses a JSON string into a `CharacterDNA` instance."""
        data = json.loads(raw_json)
        if not isinstance(data, Mapping):
            raise ValueError("CharacterDNA JSON root must be an object.")
        return cls.from_dict(data, base=base, clamp=clamp)

    @classmethod
    def load_json(
        cls,
        path: Union[str, Path],
        *,
        base: Optional["CharacterDNA"] = None,
        clamp: bool = False,
    ) -> "CharacterDNA":
        """Loads a `CharacterDNA` from a JSON file on disk."""
        raw = Path(path).read_text(encoding="utf-8")
        return cls.from_json(raw, base=base, clamp=clamp)


def is_dna_mapping(data: Mapping[str, Any]) -> bool:
    """Returns True when `data` looks like a nested `CharacterDNA` object rather than a flat `CharacterConfig` dict."""
    if "schema_version" in data:
        return True
    for k in _DNA_SECTION_KEYS:
        if k in data and isinstance(data[k], Mapping):
            return True
    return False


_SECTION_ENUM_FIELDS: Dict[str, Any] = {
    "body_type": BodyType,
    "face_shape": FaceShape,
    "hair_style": HairStyle,
    "shirt_style": ShirtStyle,
}

_REQUIRED_RGB_FIELDS = frozenset({
    "skin_color", "hair_color_rgb", "shirt_color", "pants_color", "shoes_color",
    "glasses_color", "hat_color", "bowtie_color", "tie_color",
})

_OPTIONAL_RGB_FIELDS = frozenset({
    "eye_color", "lip_color", "face_border_color", "blush_color", "facial_hair_color",
    "neck_color", "limb_skin_color", "highlight_color",
    "inner_top_color", "outer_layer_color", "earrings_color", "necklace_color",
})

_STRING_CHOICE_FIELDS = frozenset({
    "body_sex",
    "nose_style", "facial_hair_style", "skin_tone", "hair_color", "texture", "bangs",
    "inner_top_neckline", "inner_top_pattern", "outer_layer", "sleeve_length",
    "bottom_style", "shoe_style", "glasses_style", "hat_style", "tie_style",
    "earrings_style", "necklace_style",
})


def _parse_section(section_cls: Any, raw: Any, seed_obj: Any) -> Any:
    if not isinstance(raw, Mapping):
        return seed_obj
    updates: Dict[str, Any] = {}
    valid = {f.name: f for f in fields(section_cls)}
    for key, val in raw.items():
        if key not in valid:
            continue
        cur = getattr(seed_obj, key)
        if key in _SECTION_ENUM_FIELDS:
            updates[key] = _coerce_enum(_SECTION_ENUM_FIELDS[key], val, cur)
        elif key in _REQUIRED_RGB_FIELDS:
            if val is None:
                raise ValueError(f"Required RGB field {key!r} cannot be None.")
            updates[key] = _coerce_rgb(val)
        elif key in _OPTIONAL_RGB_FIELDS:
            updates[key] = _coerce_rgb(val)
        elif key == "chest_logo_offset":
            if val is None:
                updates[key] = (0.0, 0.0)
            elif isinstance(val, (list, tuple)) and len(val) >= 2:
                updates[key] = (
                    _coerce_finite_float(val[0], 0.0),
                    _coerce_finite_float(val[1], 0.0),
                )
            else:
                raise ValueError(f"Invalid chest_logo_offset value: {val!r}")
        elif key == "length":
            updates[key] = None if val is None else _coerce_finite_float(val, 0.35)
        elif key == "bust_size":
            updates[key] = None if val is None else _coerce_finite_float(val, 0.48)
        elif key == "chest_logo_path":
            updates[key] = None if val is None or not str(val).strip() else str(val).strip()
        elif key in _STRING_CHOICE_FIELDS:
            if val is not None and str(val).strip():
                updates[key] = str(val).strip().lower().replace("-", "_").replace(" ", "_")
        elif isinstance(cur, bool):
            updates[key] = _coerce_bool(val)
        elif isinstance(cur, float):
            if val is not None:
                updates[key] = _coerce_finite_float(val, cur)
        elif isinstance(cur, int):
            if val is not None:
                updates[key] = int(val)
        else:
            updates[key] = val
    return replace(seed_obj, **updates) if updates else seed_obj


def _parse_custom_layers(raw: Any, seed_obj: CustomLayersDNA) -> CustomLayersDNA:
    if not isinstance(raw, Mapping):
        return seed_obj
    return CustomLayersDNA(
        face=_coerce_str_tuple(raw["face"]) if "face" in raw else seed_obj.face,
        head=_coerce_str_tuple(raw["head"]) if "head" in raw else seed_obj.head,
        torso=_coerce_str_tuple(raw["torso"]) if "torso" in raw else seed_obj.torso,
    )


@dataclass(frozen=True)
class DNAValidationIssue:
    """Single validation finding against `CharacterDNA` bounds or enum contracts."""

    path: str
    severity: str  # "error" or "warning"
    message: str


@dataclass(frozen=True)
class DNAValidationReport:
    """Structured report produced by `validate_dna`."""

    issues: Tuple[DNAValidationIssue, ...] = ()

    @property
    def ok(self) -> bool:
        """True when there are no error-level issues."""
        return not any(i.severity == "error" for i in self.issues)

    @property
    def errors(self) -> Tuple[DNAValidationIssue, ...]:
        return tuple(i for i in self.issues if i.severity == "error")

    @property
    def warnings(self) -> Tuple[DNAValidationIssue, ...]:
        return tuple(i for i in self.issues if i.severity == "warning")

    def summary(self) -> str:
        if not self.issues:
            return "CharacterDNA valid (0 issues)."
        lines = [f"[{i.severity.upper()}] {i.path}: {i.message}" for i in self.issues]
        return "\n".join(lines)


def validate_dna(dna: CharacterDNA, *, strict: bool = False) -> DNAValidationReport:
    """
    Validates every bounded float, enum choice, RGB color, and coherence rule on `dna`.

    If `strict=True`, raises `ValueError` when any error-level issue is present.
    """
    issues: List[DNAValidationIssue] = []

    # 1. Float bounds
    for path, (lo, hi, _default, _desc) in DNA_FLOAT_BOUNDS.items():
        sec_name, field_name = path.split(".", 1)
        sec = getattr(dna, sec_name)
        if path == "wardrobe.chest_logo_offset_x":
            val = sec.chest_logo_offset[0]
        elif path == "wardrobe.chest_logo_offset_y":
            val = sec.chest_logo_offset[1]
        else:
            val = getattr(sec, field_name)
        if val is None and path in ("hair.length", "body.bust_size"):
            continue
        if not isinstance(val, (int, float)) or isinstance(val, bool) or not math.isfinite(float(val)):
            issues.append(DNAValidationIssue(path, "error", f"Expected finite number, got {val!r}."))
        elif float(val) < lo or float(val) > hi:
            issues.append(DNAValidationIssue(path, "error", f"Value {float(val):.4g} out of bounds [{lo}, {hi}]."))

    # 2. Enum / string choices
    for path, choices in DNA_ENUM_CHOICES.items():
        sec_name, field_name = path.split(".", 1)
        sec = getattr(dna, sec_name)
        raw_val = getattr(sec, field_name)
        str_val = raw_val.value if hasattr(raw_val, "value") else str(raw_val)
        if str_val not in choices:
            issues.append(
                DNAValidationIssue(path, "error", f"Unsupported choice {str_val!r}; allowed: {', '.join(choices)}.")
            )

    # 3. RGB fields
    rgb_checks = [
        ("face.eye_color", dna.face.eye_color, True),
        ("face.lip_color", dna.face.lip_color, True),
        ("face.face_border_color", dna.face.face_border_color, True),
        ("face.blush_color", dna.face.blush_color, True),
        ("face.facial_hair_color", dna.face.facial_hair_color, True),
        ("skin.skin_color", dna.skin.skin_color, False),
        ("skin.neck_color", dna.skin.neck_color, True),
        ("skin.limb_skin_color", dna.skin.limb_skin_color, True),
        ("hair.hair_color_rgb", dna.hair.hair_color_rgb, False),
        ("hair.highlight_color", dna.hair.highlight_color, True),
        ("wardrobe.shirt_color", dna.wardrobe.shirt_color, False),
        ("wardrobe.pants_color", dna.wardrobe.pants_color, False),
        ("wardrobe.shoes_color", dna.wardrobe.shoes_color, False),
        ("wardrobe.inner_top_color", dna.wardrobe.inner_top_color, True),
        ("wardrobe.outer_layer_color", dna.wardrobe.outer_layer_color, True),
        ("accessories.glasses_color", dna.accessories.glasses_color, False),
        ("accessories.hat_color", dna.accessories.hat_color, False),
        ("accessories.bowtie_color", dna.accessories.bowtie_color, False),
        ("accessories.tie_color", dna.accessories.tie_color, False),
        ("accessories.earrings_color", dna.accessories.earrings_color, True),
        ("accessories.necklace_color", dna.accessories.necklace_color, True),
    ]
    for path, val, optional in rgb_checks:
        if val is None:
            if not optional:
                issues.append(DNAValidationIssue(path, "error", "Required RGB color cannot be None."))
        elif not _is_valid_rgb(val):
            issues.append(DNAValidationIssue(path, "error", f"Invalid RGB tuple {val!r}; expected 3 ints in 0..255."))

    # 4. Coherence warnings
    if dna.accessories.tie and dna.accessories.bowtie:
        issues.append(
            DNAValidationIssue(
                "accessories.tie",
                "warning",
                "Both tie and bowtie are enabled simultaneously; consider enabling only one.",
            )
        )
    if dna.wardrobe.open_suit_front and dna.wardrobe.shirt_style != ShirtStyle.SUIT and dna.wardrobe.outer_layer == "auto":
        issues.append(
            DNAValidationIssue(
                "wardrobe.open_suit_front",
                "warning",
                "open_suit_front=True only applies when shirt_style is 'suit' or outer_layer is 'open_blazer'.",
            )
        )

    report = DNAValidationReport(issues=tuple(issues))
    if strict and not report.ok:
        raise ValueError("Invalid CharacterDNA:\n" + report.summary())
    return report


def _clamp_rgb(val: Optional[RGB], fallback: RGB) -> RGB:
    if val is None or not isinstance(val, (tuple, list)) or len(val) < 3:
        return fallback
    return (
        max(0, min(255, int(round(float(val[0]))))),
        max(0, min(255, int(round(float(val[1]))))),
        max(0, min(255, int(round(float(val[2]))))),
    )


def clamp_dna(dna: CharacterDNA) -> Tuple[CharacterDNA, List[str]]:
    """
    Returns `(clamped_dna, adjustments)` where every out-of-range float, invalid
    enum choice, and out-of-range RGB channel is sanitized into guaranteed-safe bounds.
    """
    adjustments: List[str] = []

    def _cf(path: str, val: float) -> float:
        lo, hi, default, _ = DNA_FLOAT_BOUNDS[path]
        nv, changed = _clamp_finite(val, lo, hi, default)
        if changed:
            adjustments.append(f"{path}: {val!r} -> {nv}")
        return nv

    def _ce(path: str, val: str, default: str) -> str:
        choices = DNA_ENUM_CHOICES[path]
        nv = _coerce_choice(val, choices, default)
        if nv != val:
            adjustments.append(f"{path}: {val!r} -> {nv!r}")
        return nv

    def _crgb(path: str, val: Optional[RGB], fallback: Optional[RGB]) -> Optional[RGB]:
        if val is None:
            if fallback is None:
                return None
            adjustments.append(f"{path}: None -> {fallback}")
            return fallback
        nv = _clamp_rgb(val, fallback or (128, 128, 128))
        if nv != tuple(val):
            adjustments.append(f"{path}: {val!r} -> {nv}")
        return nv

    bust_sz = None if dna.body.bust_size is None else _cf("body.bust_size", dna.body.bust_size)
    body = replace(
        dna.body,
        body_type=_coerce_enum(BodyType, dna.body.body_type, BodyType.AVERAGE),
        height_factor=_cf("body.height_factor", dna.body.height_factor),
        width_factor=_cf("body.width_factor", dna.body.width_factor),
        limb_thickness=_cf("body.limb_thickness", dna.body.limb_thickness),
        arm_thickness=_cf("body.arm_thickness", dna.body.arm_thickness),
        leg_thickness=_cf("body.leg_thickness", dna.body.leg_thickness),
        shoulder_width=_cf("body.shoulder_width", dna.body.shoulder_width),
        chest_width=_cf("body.chest_width", dna.body.chest_width),
        waist_width=_cf("body.waist_width", dna.body.waist_width),
        hip_width=_cf("body.hip_width", dna.body.hip_width),
        neck_length=_cf("body.neck_length", dna.body.neck_length),
        neck_width=_cf("body.neck_width", dna.body.neck_width),
        arm_length=_cf("body.arm_length", dna.body.arm_length),
        leg_length=_cf("body.leg_length", dna.body.leg_length),
        muscle_definition=_cf("body.muscle_definition", dna.body.muscle_definition),
        body_sex=_ce("body.body_sex", dna.body.body_sex, "auto"),
        bust_size=bust_sz,
        bust_fullness=_cf("body.bust_fullness", dna.body.bust_fullness),
        bust_spacing=_cf("body.bust_spacing", dna.body.bust_spacing),
    )

    face = replace(
        dna.face,
        face_shape=_coerce_enum(FaceShape, dna.face.face_shape, FaceShape.OVAL),
        head_scale=_cf("face.head_scale", dna.face.head_scale),
        face_width=_cf("face.face_width", dna.face.face_width),
        face_height=_cf("face.face_height", dna.face.face_height),
        jaw_width=_cf("face.jaw_width", dna.face.jaw_width),
        jaw_angle=_cf("face.jaw_angle", dna.face.jaw_angle),
        chin_length=_cf("face.chin_length", dna.face.chin_length),
        cheek_fullness=_cf("face.cheek_fullness", dna.face.cheek_fullness),
        forehead_height=_cf("face.forehead_height", dna.face.forehead_height),
        eye_size=_cf("face.eye_size", dna.face.eye_size),
        pupil_size=_cf("face.pupil_size", dna.face.pupil_size),
        eye_spacing=_cf("face.eye_spacing", dna.face.eye_spacing),
        eye_tilt=_cf("face.eye_tilt", dna.face.eye_tilt),
        lash_weight=_cf("face.lash_weight", dna.face.lash_weight),
        eye_color=_crgb("face.eye_color", dna.face.eye_color, None),
        brow_spacing=_cf("face.brow_spacing", dna.face.brow_spacing),
        brow_y_offset=_cf("face.brow_y_offset", dna.face.brow_y_offset),
        brow_arch=_cf("face.brow_arch", dna.face.brow_arch),
        brow_thickness=_cf("face.brow_thickness", dna.face.brow_thickness),
        mouth_y_offset=_cf("face.mouth_y_offset", dna.face.mouth_y_offset),
        mouth_width=_cf("face.mouth_width", dna.face.mouth_width),
        lip_fullness=_cf("face.lip_fullness", dna.face.lip_fullness),
        lip_color=_crgb("face.lip_color", dna.face.lip_color, None),
        nose_style=_ce("face.nose_style", dna.face.nose_style, "sculpted"),
        nose_scale=_cf("face.nose_scale", dna.face.nose_scale),
        nose_width=_cf("face.nose_width", dna.face.nose_width),
        nose_length=_cf("face.nose_length", dna.face.nose_length),
        face_border_color=_crgb("face.face_border_color", dna.face.face_border_color, None),
        face_border_width=_cf("face.face_border_width", dna.face.face_border_width),
        blush_intensity=_cf("face.blush_intensity", dna.face.blush_intensity),
        blush_color=_crgb("face.blush_color", dna.face.blush_color, None),
        eyeliner_intensity=_cf("face.eyeliner_intensity", dna.face.eyeliner_intensity),
        facial_hair_style=_ce("face.facial_hair_style", dna.face.facial_hair_style, "none"),
        facial_hair_density=_cf("face.facial_hair_density", dna.face.facial_hair_density),
        facial_hair_length=_cf("face.facial_hair_length", dna.face.facial_hair_length),
        facial_hair_color=_crgb("face.facial_hair_color", dna.face.facial_hair_color, None),
    )

    skin = replace(
        dna.skin,
        skin_tone=_ce("skin.skin_tone", dna.skin.skin_tone, "light"),
        skin_color=_crgb("skin.skin_color", dna.skin.skin_color, (255, 224, 189)),  # type: ignore[arg-type]
        neck_color=_crgb("skin.neck_color", dna.skin.neck_color, None),
        limb_skin_color=_crgb("skin.limb_skin_color", dna.skin.limb_skin_color, None),
        undertone_shift=_cf("skin.undertone_shift", dna.skin.undertone_shift),
    )

    hair_len = None if dna.hair.length is None else _cf("hair.length", dna.hair.length)
    hair = replace(
        dna.hair,
        hair_style=_coerce_enum(HairStyle, dna.hair.hair_style, HairStyle.SHORT),
        hair_color=_ce("hair.hair_color", dna.hair.hair_color, "dark_brown"),
        hair_color_rgb=_crgb("hair.hair_color_rgb", dna.hair.hair_color_rgb, (60, 40, 25)),  # type: ignore[arg-type]
        texture=_ce("hair.texture", dna.hair.texture, "straight"),
        length=hair_len,
        part_position=_cf("hair.part_position", dna.hair.part_position),
        bangs=_ce("hair.bangs", dna.hair.bangs, "none"),
        volume=_cf("hair.volume", dna.hair.volume),
        highlight_color=_crgb("hair.highlight_color", dna.hair.highlight_color, None),
    )

    off_x = _cf("wardrobe.chest_logo_offset_x", dna.wardrobe.chest_logo_offset[0])
    off_y = _cf("wardrobe.chest_logo_offset_y", dna.wardrobe.chest_logo_offset[1])
    wardrobe = replace(
        dna.wardrobe,
        shirt_style=_coerce_enum(ShirtStyle, dna.wardrobe.shirt_style, ShirtStyle.T_SHIRT),
        shirt_color=_crgb("wardrobe.shirt_color", dna.wardrobe.shirt_color, (65, 105, 225)),  # type: ignore[arg-type]
        pants_color=_crgb("wardrobe.pants_color", dna.wardrobe.pants_color, (50, 50, 50)),  # type: ignore[arg-type]
        shoes_color=_crgb("wardrobe.shoes_color", dna.wardrobe.shoes_color, (20, 20, 20)),  # type: ignore[arg-type]
        chest_logo_scale=_cf("wardrobe.chest_logo_scale", dna.wardrobe.chest_logo_scale),
        chest_logo_offset=(off_x, off_y),
        inner_top_neckline=_ce("wardrobe.inner_top_neckline", dna.wardrobe.inner_top_neckline, "auto"),
        inner_top_color=_crgb("wardrobe.inner_top_color", dna.wardrobe.inner_top_color, None),
        inner_top_pattern=_ce("wardrobe.inner_top_pattern", dna.wardrobe.inner_top_pattern, "solid"),
        outer_layer=_ce("wardrobe.outer_layer", dna.wardrobe.outer_layer, "auto"),
        outer_layer_color=_crgb("wardrobe.outer_layer_color", dna.wardrobe.outer_layer_color, None),
        sleeve_length=_ce("wardrobe.sleeve_length", dna.wardrobe.sleeve_length, "auto"),
        bottom_style=_ce("wardrobe.bottom_style", dna.wardrobe.bottom_style, "trousers"),
        shoe_style=_ce("wardrobe.shoe_style", dna.wardrobe.shoe_style, "default"),
    )

    accessories = replace(
        dna.accessories,
        glasses_style=_ce("accessories.glasses_style", dna.accessories.glasses_style, "round"),
        glasses_color=_crgb("accessories.glasses_color", dna.accessories.glasses_color, (40, 40, 40)),  # type: ignore[arg-type]
        glasses_scale=_cf("accessories.glasses_scale", dna.accessories.glasses_scale),
        glasses_width_scale=_cf("accessories.glasses_width_scale", dna.accessories.glasses_width_scale),
        glasses_height_scale=_cf("accessories.glasses_height_scale", dna.accessories.glasses_height_scale),
        hat_style=_ce("accessories.hat_style", dna.accessories.hat_style, "cap"),
        hat_color=_crgb("accessories.hat_color", dna.accessories.hat_color, (40, 40, 60)),  # type: ignore[arg-type]
        bowtie_color=_crgb("accessories.bowtie_color", dna.accessories.bowtie_color, (180, 30, 30)),  # type: ignore[arg-type]
        tie_style=_ce("accessories.tie_style", dna.accessories.tie_style, "classic"),
        tie_color=_crgb("accessories.tie_color", dna.accessories.tie_color, (215, 35, 45)),  # type: ignore[arg-type]
        earrings_style=_ce("accessories.earrings_style", dna.accessories.earrings_style, "none"),
        earrings_color=_crgb("accessories.earrings_color", dna.accessories.earrings_color, None),
        necklace_style=_ce("accessories.necklace_style", dna.accessories.necklace_style, "none"),
        necklace_color=_crgb("accessories.necklace_color", dna.accessories.necklace_color, None),
    )

    return (
        replace(
            dna,
            body=body,
            face=face,
            skin=skin,
            hair=hair,
            wardrobe=wardrobe,
            accessories=accessories,
        ),
        adjustments,
    )


def _rgb_schema(*, nullable: bool = False) -> Dict[str, Any]:
    arr_schema: Dict[str, Any] = {
        "type": "array",
        "items": {"type": "integer", "minimum": 0, "maximum": 255},
        "minItems": 3,
        "maxItems": 3,
    }
    if nullable:
        return {"anyOf": [arr_schema, {"type": "null"}]}
    return arr_schema


def _float_schema(path: str, *, nullable: bool = False) -> Dict[str, Any]:
    lo, hi, default, desc = DNA_FLOAT_BOUNDS[path]
    num: Dict[str, Any] = {
        "type": "number",
        "minimum": lo,
        "maximum": hi,
        "default": default,
        "description": desc,
    }
    if nullable:
        return {"anyOf": [num, {"type": "null"}], "description": desc}
    return num


def _enum_schema(path: str, default: str) -> Dict[str, Any]:
    return {"type": "string", "enum": list(DNA_ENUM_CHOICES[path]), "default": default}


def dna_json_schema() -> Dict[str, Any]:
    """
    Exports a Draft 2020-12 JSON Schema for `CharacterDNA`.

    Intended for structured-output prompts with multimodal LLMs when generating
    or refining character definitions from reference portraits.
    """
    return {
        "$schema": "https://json-schema.org/draft/2020-12/schema",
        "title": "CharacterDNA",
        "type": "object",
        "additionalProperties": False,
        "properties": {
            "schema_version": {"type": "string", "default": DNA_SCHEMA_VERSION},
            "character_id": {"type": "string", "default": ""},
            "display_name": {"type": "string", "default": ""},
            "notes": {"type": "string", "default": ""},
            "body": {
                "type": "object",
                "additionalProperties": False,
                "properties": {
                    "body_type": _enum_schema("body.body_type", "average"),
                    "height_factor": _float_schema("body.height_factor"),
                    "width_factor": _float_schema("body.width_factor"),
                    "limb_thickness": _float_schema("body.limb_thickness"),
                    "arm_thickness": _float_schema("body.arm_thickness"),
                    "leg_thickness": _float_schema("body.leg_thickness"),
                    "shoulder_width": _float_schema("body.shoulder_width"),
                    "chest_width": _float_schema("body.chest_width"),
                    "waist_width": _float_schema("body.waist_width"),
                    "hip_width": _float_schema("body.hip_width"),
                    "neck_length": _float_schema("body.neck_length"),
                    "neck_width": _float_schema("body.neck_width"),
                    "arm_length": _float_schema("body.arm_length"),
                    "leg_length": _float_schema("body.leg_length"),
                    "muscle_definition": _float_schema("body.muscle_definition"),
                    "body_sex": _enum_schema("body.body_sex", "auto"),
                    "bust_size": _float_schema("body.bust_size", nullable=True),
                    "bust_fullness": _float_schema("body.bust_fullness"),
                    "bust_spacing": _float_schema("body.bust_spacing"),
                },
            },
            "face": {
                "type": "object",
                "additionalProperties": False,
                "properties": {
                    "face_shape": _enum_schema("face.face_shape", "oval"),
                    "head_scale": _float_schema("face.head_scale"),
                    "face_width": _float_schema("face.face_width"),
                    "face_height": _float_schema("face.face_height"),
                    "jaw_width": _float_schema("face.jaw_width"),
                    "jaw_angle": _float_schema("face.jaw_angle"),
                    "chin_length": _float_schema("face.chin_length"),
                    "cheek_fullness": _float_schema("face.cheek_fullness"),
                    "forehead_height": _float_schema("face.forehead_height"),
                    "eye_size": _float_schema("face.eye_size"),
                    "pupil_size": _float_schema("face.pupil_size"),
                    "eye_spacing": _float_schema("face.eye_spacing"),
                    "eye_tilt": _float_schema("face.eye_tilt"),
                    "lash_weight": _float_schema("face.lash_weight"),
                    "eye_color": _rgb_schema(nullable=True),
                    "brow_spacing": _float_schema("face.brow_spacing"),
                    "brow_y_offset": _float_schema("face.brow_y_offset"),
                    "brow_arch": _float_schema("face.brow_arch"),
                    "brow_thickness": _float_schema("face.brow_thickness"),
                    "mouth_y_offset": _float_schema("face.mouth_y_offset"),
                    "mouth_width": _float_schema("face.mouth_width"),
                    "lip_fullness": _float_schema("face.lip_fullness"),
                    "lip_color": _rgb_schema(nullable=True),
                    "nose_style": _enum_schema("face.nose_style", "sculpted"),
                    "nose_scale": _float_schema("face.nose_scale"),
                    "nose_width": _float_schema("face.nose_width"),
                    "nose_length": _float_schema("face.nose_length"),
                    "face_border": {"type": "boolean", "default": False},
                    "face_border_color": _rgb_schema(nullable=True),
                    "face_border_width": _float_schema("face.face_border_width"),
                    "blush_intensity": _float_schema("face.blush_intensity"),
                    "blush_color": _rgb_schema(nullable=True),
                    "eyeliner_intensity": _float_schema("face.eyeliner_intensity"),
                    "facial_hair_style": _enum_schema("face.facial_hair_style", "none"),
                    "facial_hair_density": _float_schema("face.facial_hair_density"),
                    "facial_hair_length": _float_schema("face.facial_hair_length"),
                    "facial_hair_color": _rgb_schema(nullable=True),
                },
            },
            "skin": {
                "type": "object",
                "additionalProperties": False,
                "properties": {
                    "skin_tone": _enum_schema("skin.skin_tone", "light"),
                    "skin_color": _rgb_schema(nullable=False),
                    "neck_color": _rgb_schema(nullable=True),
                    "limb_skin_color": _rgb_schema(nullable=True),
                    "undertone_shift": _float_schema("skin.undertone_shift"),
                },
            },
            "hair": {
                "type": "object",
                "additionalProperties": False,
                "properties": {
                    "hair_style": _enum_schema("hair.hair_style", "short"),
                    "hair_color": _enum_schema("hair.hair_color", "dark_brown"),
                    "hair_color_rgb": _rgb_schema(nullable=False),
                    "suppress_base_hair": {"type": "boolean", "default": False},
                    "texture": _enum_schema("hair.texture", "straight"),
                    "length": _float_schema("hair.length", nullable=True),
                    "part_position": _float_schema("hair.part_position"),
                    "bangs": _enum_schema("hair.bangs", "none"),
                    "volume": _float_schema("hair.volume"),
                    "highlight_color": _rgb_schema(nullable=True),
                },
            },
            "wardrobe": {
                "type": "object",
                "additionalProperties": False,
                "properties": {
                    "shirt_style": _enum_schema("wardrobe.shirt_style", "t_shirt"),
                    "shirt_color": _rgb_schema(nullable=False),
                    "pants_color": _rgb_schema(nullable=False),
                    "shoes_color": _rgb_schema(nullable=False),
                    "open_suit_front": {"type": "boolean", "default": False},
                    "chest_logo_path": {"anyOf": [{"type": "string"}, {"type": "null"}]},
                    "chest_logo_scale": _float_schema("wardrobe.chest_logo_scale"),
                    "chest_logo_offset": {
                        "type": "array",
                        "items": {"type": "number", "minimum": -0.5, "maximum": 0.5},
                        "minItems": 2,
                        "maxItems": 2,
                        "default": [0.0, 0.0],
                    },
                    "inner_top_neckline": _enum_schema("wardrobe.inner_top_neckline", "auto"),
                    "inner_top_color": _rgb_schema(nullable=True),
                    "inner_top_pattern": _enum_schema("wardrobe.inner_top_pattern", "solid"),
                    "outer_layer": _enum_schema("wardrobe.outer_layer", "auto"),
                    "outer_layer_color": _rgb_schema(nullable=True),
                    "sleeve_length": _enum_schema("wardrobe.sleeve_length", "auto"),
                    "bottom_style": _enum_schema("wardrobe.bottom_style", "trousers"),
                    "shoe_style": _enum_schema("wardrobe.shoe_style", "default"),
                },
            },
            "accessories": {
                "type": "object",
                "additionalProperties": False,
                "properties": {
                    "glasses": {"type": "boolean", "default": False},
                    "glasses_style": _enum_schema("accessories.glasses_style", "round"),
                    "glasses_color": _rgb_schema(nullable=False),
                    "glasses_scale": _float_schema("accessories.glasses_scale"),
                    "glasses_width_scale": _float_schema("accessories.glasses_width_scale"),
                    "glasses_height_scale": _float_schema("accessories.glasses_height_scale"),
                    "hat": {"type": "boolean", "default": False},
                    "hat_style": _enum_schema("accessories.hat_style", "cap"),
                    "hat_color": _rgb_schema(nullable=False),
                    "bowtie": {"type": "boolean", "default": False},
                    "bowtie_color": _rgb_schema(nullable=False),
                    "tie": {"type": "boolean", "default": False},
                    "tie_style": _enum_schema("accessories.tie_style", "classic"),
                    "tie_color": _rgb_schema(nullable=False),
                    "earrings_style": _enum_schema("accessories.earrings_style", "none"),
                    "earrings_color": _rgb_schema(nullable=True),
                    "necklace_style": _enum_schema("accessories.necklace_style", "none"),
                    "necklace_color": _rgb_schema(nullable=True),
                },
            },
            "custom_layers": {
                "type": "object",
                "additionalProperties": False,
                "properties": {
                    "face": {"type": "array", "items": {"type": "string"}, "default": []},
                    "head": {"type": "array", "items": {"type": "string"}, "default": []},
                    "torso": {"type": "array", "items": {"type": "string"}, "default": []},
                },
            },
        },
    }


__all__ = [
    "AccessoriesDNA",
    "BodyDNA",
    "CharacterDNA",
    "CustomLayersDNA",
    "DNAValidationIssue",
    "DNAValidationReport",
    "DNA_ENUM_CHOICES",
    "DNA_FLOAT_BOUNDS",
    "DNA_SCHEMA_VERSION",
    "FaceDNA",
    "HairDNA",
    "SkinDNA",
    "WardrobeDNA",
    "clamp_dna",
    "dna_json_schema",
    "is_dna_mapping",
    "validate_dna",
]
