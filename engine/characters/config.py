"""
Character configuration dataclass defining all anatomical and aesthetic properties.
"""

from dataclasses import asdict, dataclass, fields
from typing import Any, Dict, Mapping, Optional, Tuple

from .types import FaceShape, BodyType, HairStyle, ShirtStyle
from .palettes import SKIN_TONES, SKIN_TRIADS, HAIR_COLORS, apply_skin_undertone, derive_skin_triad


def _coerce_enum(enum_cls: Any, val: Any, default: Any) -> Any:
    """Coerces a string value/name or enum instance into `enum_cls`."""
    if isinstance(val, enum_cls):
        return val
    if isinstance(val, str):
        s = val.strip()
        for member in enum_cls:
            if member.value.lower() == s.lower() or member.name.lower() == s.lower():
                return member
    return default


def _coerce_rgb(val: Any) -> Optional[Tuple[int, int, int]]:
    """Coerces an RGB list/tuple or '#rgb'/'#rrggbb' hex string into a clamped 3-int tuple."""
    if val is None:
        return None
    if isinstance(val, str):
        s = val.strip().lstrip("#")
        if len(s) == 3:
            s = "".join(ch * 2 for ch in s)
        if len(s) == 6:
            return tuple(max(0, min(255, int(s[i:i + 2], 16))) for i in (0, 2, 4))  # type: ignore[return-value]
        raise ValueError(f"Invalid hex color string: {val!r}")
    if isinstance(val, (list, tuple)) and len(val) >= 3:
        return tuple(max(0, min(255, int(val[i]))) for i in range(3))  # type: ignore[return-value]
    raise ValueError(f"Invalid RGB color value: {val!r}")


def _coerce_str_tuple(val: Any) -> Tuple[str, ...]:
    """Coerces a string or iterable of strings into a hashable tuple of layer IDs."""
    if val is None:
        return ()
    if isinstance(val, str):
        return (val,) if val.strip() else ()
    return tuple(str(x) for x in val if str(x).strip())


def _coerce_bool(val: Any) -> bool:
    """Coerces booleans and JSON-style strings ('true'/'false'/'1'/'0') safely."""
    if isinstance(val, bool):
        return val
    if isinstance(val, str):
        s = val.strip().lower()
        if s in ("true", "1", "yes", "on"):
            return True
        if s in ("false", "0", "no", "off", ""):
            return False
        raise ValueError(f"Invalid boolean string: {val!r}")
    return bool(val)


@dataclass
class CharacterConfig:
    """All parameters to define a unique character."""
    # Body
    body_type: BodyType = BodyType.AVERAGE
    height_factor: float = 1.0        # multiplier on total height
    width_factor: float = 1.0         # multiplier on torso/limb width
    limb_thickness: float = 1.0       # multiplier on limb thickness
    arm_thickness: float = 1.0        # multiplier on arm thickness specifically
    leg_thickness: float = 1.0        # multiplier on leg thickness specifically
    shoulder_width: float = 1.0       # independent biacromial shoulder span multiplier
    chest_width: float = 1.0          # independent upper-torso / chest breadth multiplier
    waist_width: float = 1.0          # independent waist taper multiplier
    hip_width: float = 1.0            # independent pelvis / hip width multiplier
    neck_length: float = 1.0          # independent neck vertical length multiplier
    neck_width: float = 1.0           # independent neck diameter multiplier
    arm_length: float = 1.0           # independent arm length multiplier
    leg_length: float = 1.0           # independent leg length multiplier
    muscle_definition: float = 0.0    # anatomical muscle sculpting boost (0.0 = archetype default)
    body_sex: str = "auto"            # "auto", "male", "female", "neutral" (anatomical body morphology)
    bust_size: Optional[float] = None # None = auto (0.48 adult female, 0.0 male/child); 0.0..1.0 explicit override
    bust_fullness: float = 0.50       # female bust vertical fullness (0.0 = tapered teardrop, 1.0 = fuller upper pole)
    bust_spacing: float = 0.50        # female bust medial-to-lateral splay (0.0 = closer sternum, 1.0 = wider splay)

    # Face
    face_shape: FaceShape = FaceShape.OVAL
    head_scale: float = 1.0           # multiplier on cranial + facial feature size
    face_width: float = 1.0           # multiplier
    face_height: float = 1.0          # multiplier
    jaw_width: float = 1.0            # multiplier on lower-jaw / gonial contour width
    jaw_angle: float = 0.5            # jaw contour angularity (0=soft/round, 0.5=shape default, 1=sharp/square)
    chin_length: float = 1.0          # multiplier on chin vertical drop
    cheek_fullness: float = 1.0       # multiplier on mid-face / cheekbone width
    forehead_height: float = 1.0      # multiplier on upper cranial vault height
    eye_size: float = 0.86            # multiplier on eye radius
    pupil_size: float = 1.0           # multiplier on pupil radius
    eye_spacing: float = 1.0          # multiplier on distance between eyes
    eye_tilt: float = 0.0             # canthal tilt (-0.35 downward .. +0.35 upward)
    lash_weight: float = 0.0          # upper eyelash prominence boost (0.0..1.0)
    eye_color: Optional[Tuple[int, int, int]] = None  # None = warm natural hazel/chestnut (65, 45, 32)
    brow_spacing: float = 1.0         # multiplier on distance between eyebrows
    brow_y_offset: float = 0.0        # shift eyebrows up/down (negative = up)
    brow_arch: float = 0.35           # eyebrow arch curvature (0=flat, 0.35=default, 1=high arch)
    brow_thickness: float = 1.0       # eyebrow thickness multiplier
    mouth_y_offset: float = 0.0       # shift mouth up/down (multiplier of head height)
    mouth_width: float = 1.0          # resting mouth width multiplier
    lip_fullness: float = 1.0         # lip thickness / fullness multiplier
    lip_color: Optional[Tuple[int, int, int]] = None  # None = natural skin-harmonized lip tone
    nose_style: str = "sculpted"      # "sculpted" or "button"
    nose_scale: float = 1.0           # multiplier on overall nose prominence
    nose_width: float = 1.0           # multiplier on alar/bridge width
    nose_length: float = 1.0          # multiplier on bridge length
    face_border: bool = False          # boundary stroke separating face from neck and ears
    face_border_color: Optional[Tuple[int, int, int]] = None  # None = dynamic warm skin shadow tone
    face_border_width: float = 1.0    # multiplier on default proportional border width
    blush_intensity: float = 0.0      # zygomatic cheek blush opacity boost (0.0..1.0)
    blush_color: Optional[Tuple[int, int, int]] = None  # None = skin-harmonized warm rose
    eyeliner_intensity: float = 0.0   # upper lash-line eyeliner intensity (0.0..1.0)
    facial_hair_style: str = "none"   # "none", "stubble", "mustache", "goatee", "short_beard", "full_beard"
    facial_hair_density: float = 0.0  # facial hair opacity (0.0..1.0; 0 with non-"none" style auto-defaults to 0.72)
    facial_hair_length: float = 0.0   # facial hair fullness / drop (0.0..1.0)
    facial_hair_color: Optional[Tuple[int, int, int]] = None  # None = character hair RGB

    # Skin (3-tier harmonious skin colors: face, neck, and arms/hands)
    skin_tone: str = "light"          # key into SKIN_TONES or "custom"
    skin_color: Tuple[int, int, int] = (255, 224, 189)  # used when skin_tone="custom"
    neck_color: Optional[Tuple[int, int, int]] = None  # None = dynamic warm neck shadow tone
    limb_skin_color: Optional[Tuple[int, int, int]] = None  # None = matched warm hands/arms skin tone
    undertone_shift: float = 0.0      # subtle warm/cool undertone shift (-0.15..+0.15)

    # Clothing & Compositional Wardrobe
    shirt_style: ShirtStyle = ShirtStyle.T_SHIRT
    shirt_color: Tuple[int, int, int] = (65, 105, 225)
    pants_color: Tuple[int, int, int] = (50, 50, 50)
    shoes_color: Tuple[int, int, int] = (20, 20, 20)
    inner_top_neckline: str = "auto"  # "auto", "crew", "vneck", "scoop", "collared", "turtleneck", "lace_vneck"
    inner_top_color: Optional[Tuple[int, int, int]] = None
    inner_top_pattern: str = "solid"  # "solid", "stripe", "subtle_lace"
    outer_layer: str = "auto"         # "auto", "none", "blazer", "open_blazer", "hoodie", "jacket", "cardigan", "vest"
    outer_layer_color: Optional[Tuple[int, int, int]] = None
    sleeve_length: str = "auto"       # "auto", "sleeveless", "cap", "short", "three_quarter", "long", "rolled"
    bottom_style: str = "trousers"    # "trousers", "jeans", "shorts", "skirt_short", "skirt_midi", "skirt_long"
    shoe_style: str = "default"       # "default", "sneaker", "dress_shoe", "boot", "heel", "sandal"

    # Hair & Parametric Groom
    hair_style: HairStyle = HairStyle.SHORT
    hair_color: str = "dark_brown"            # key into HAIR_COLORS or "custom"
    hair_color_rgb: Tuple[int, int, int] = (60, 40, 25)  # used when hair_color="custom"
    suppress_base_hair: bool = False          # skip built-in front hair when replaced by custom_head_layers
    hair_texture: str = "straight"            # "straight", "wavy", "curly", "coily"
    hair_length: Optional[float] = None       # None = hair_style default; 0.0..1.0 normalized length override
    hair_part_position: float = 0.0           # -1.0 (far left) .. 0.0 (center) .. +1.0 (far right)
    hair_bangs: str = "none"                  # "none", "side_sweep", "curtain", "straight", "spiky"
    hair_volume: float = 1.0                  # 0.60..1.60 silhouette volume multiplier
    hair_highlight_color: Optional[Tuple[int, int, int]] = None

    # Accessories & Socketed Jewelry
    glasses: bool = False
    glasses_color: Tuple[int, int, int] = (40, 40, 40)
    glasses_style: str = "round"      # "round", "square", "rounded_square", "aviator"
    glasses_scale: float = 1.0
    glasses_width_scale: float = 1.0
    glasses_height_scale: float = 1.0
    hat: bool = False
    hat_color: Tuple[int, int, int] = (40, 40, 60)
    hat_style: str = "cap"            # "cap", "beanie", "top_hat"
    bowtie: bool = False
    bowtie_color: Tuple[int, int, int] = (180, 30, 30)
    tie: bool = False
    tie_color: Tuple[int, int, int] = (215, 35, 45)
    tie_style: str = "classic"
    earrings_style: str = "none"      # "none", "stud", "hoop", "drop"
    earrings_color: Optional[Tuple[int, int, int]] = None
    necklace_style: str = "none"      # "none", "chain", "pendant", "collar"
    necklace_color: Optional[Tuple[int, int, int]] = None
    open_suit_front: bool = False     # True hides inner dress-shirt triangle/collar on suits for custom open-blazer tops
    direction_back: bool = False      # true if facing away from camera
    character_id: str = ""
    use_gl: bool = True
    composite_layer: bool = False
    drop_shadow: bool = False
    shadow_opacity: float = 0.25
    shadow_scale: float = 1.0
    shadow_offset_y: float = 0.0

    # 2.5D Volumetric Depth, Lighting & Orientation
    enable_25d: bool = True
    enable_3d_body: bool = True       # Procedural watertight 3D DQS + XPBD body via ModernGL
    bare_body_preview: bool = False   # Phase-1 opt-in canonical bare anatomical 3D body preview
    layered_garments: bool = True     # Default independent open-hemmed 3D cloth shell over bare anatomical body
    head_3d: bool = False             # Phase-B opt-in sculpted bare 3D anatomical head (replaces 2.5D head)
    head_yaw: float = 0.0             # -1.0 (left 3/4 turn) .. 0.0 (front) .. +1.0 (right 3/4 turn)
    body_yaw: float = 0.0             # -1.0 (left 3/4 turn) .. 0.0 (front) .. +1.0 (right 3/4 turn)
    head_follow_body_yaw: bool = True # True: body_yaw turns head & neck with body; False: head & neck yaw independently
    head_yaw_follow_ratio: float = 0.68 # Calibrated head-to-body yaw coupling ratio so 2.5D head matches 3D torso turn visually
    eye_contact_camera: bool = True   # Keep pupils locked onto camera lens (VOR) while talking/anchoring; non-talking yawing looks in the turned direction
    light_angle: float = -42.0        # studio key light direction in degrees (-42 = upper-left)
    depth_intensity: float = 1.0      # multiplier for 2.5D shading, rim light & cast shadows

    # Client-Specific Custom Assets & Layer Hooks (all hashable for stamp caching)
    chest_logo_path: Optional[str] = None
    chest_logo_scale: float = 1.0
    chest_logo_offset: Tuple[float, float] = (0.0, 0.0)
    custom_face_layers: Tuple[str, ...] = ()
    custom_head_layers: Tuple[str, ...] = ()
    custom_torso_layers: Tuple[str, ...] = ()

    def get_skin(self) -> Tuple[int, int, int]:
        """Returns the resolved face skin RGB color tuple (with optional undertone shift)."""
        raw = self.skin_color if self.skin_tone == "custom" else SKIN_TONES.get(self.skin_tone, SKIN_TONES["light"])
        shift = float(getattr(self, "undertone_shift", 0.0))
        return apply_skin_undertone(raw, shift) if abs(shift) > 1e-6 else raw

    def get_neck_color(self) -> Tuple[int, int, int]:
        """Return a harmonious, realistic subtle ambient shade of face skin tone for the neck."""
        if self.neck_color is not None:
            return self.neck_color[:3]
        if abs(float(getattr(self, "undertone_shift", 0.0))) <= 1e-6 and self.skin_tone != "custom" and self.skin_tone in SKIN_TRIADS:
            return SKIN_TRIADS[self.skin_tone]["neck"]
        return derive_skin_triad(self.get_skin())["neck"]

    def get_limb_skin_color(self) -> Tuple[int, int, int]:
        """Return the base skin tone for bare arms and hands (unified with Skin_Base unless overridden)."""
        if self.limb_skin_color is not None:
            return self.limb_skin_color[:3]
        if abs(float(getattr(self, "undertone_shift", 0.0))) <= 1e-6 and self.skin_tone != "custom" and self.skin_tone in SKIN_TRIADS:
            return SKIN_TRIADS[self.skin_tone]["limb"]
        return derive_skin_triad(self.get_skin())["limb"]

    def get_skin_line_color(self) -> Tuple[int, int, int]:
        """Return the warm contour stroke color (`Skin_Line`) for hand/skin boundary separation."""
        if self.face_border_color is not None:
            return self.face_border_color[:3]
        if abs(float(getattr(self, "undertone_shift", 0.0))) <= 1e-6 and self.skin_tone != "custom" and self.skin_tone in SKIN_TRIADS:
            return SKIN_TRIADS[self.skin_tone]["line"]
        return derive_skin_triad(self.get_skin())["line"]

    def get_skin_triad(self) -> Dict[str, Tuple[int, int, int]]:
        """Return the studio skin color ramp: `{'face', 'neck', 'limb', 'line'}`."""
        return {
            "face": self.get_skin(),
            "neck": self.get_neck_color(),
            "limb": self.get_limb_skin_color(),
            "line": self.get_skin_line_color(),
        }

    def get_hair_rgb(self) -> Tuple[int, int, int]:
        """Returns the resolved hair RGB color tuple."""
        if self.hair_color == "custom":
            return self.hair_color_rgb
        return HAIR_COLORS.get(self.hair_color, HAIR_COLORS["dark_brown"])

    def effective_shirt_style(self) -> ShirtStyle:
        """Resolves compositional `outer_layer` + `inner_top_neckline` into a base `ShirtStyle`."""
        ol = str(getattr(self, "outer_layer", "auto") or "auto").strip().lower()
        if ol == "auto":
            return self.shirt_style
        if ol in ("blazer", "open_blazer", "jacket", "cardigan"):
            return ShirtStyle.SUIT
        if ol == "hoodie":
            return ShirtStyle.HOODIE
        if ol == "vest":
            return ShirtStyle.TANK_TOP
        if ol == "none":
            nk = str(getattr(self, "inner_top_neckline", "auto") or "auto").strip().lower()
            slv = str(getattr(self, "sleeve_length", "auto") or "auto").strip().lower()
            if slv == "sleeveless":
                return ShirtStyle.TANK_TOP
            if nk == "collared":
                return ShirtStyle.DRESS_SHIRT
            return ShirtStyle.T_SHIRT
        return self.shirt_style

    def is_open_blazer(self) -> bool:
        """True when an open-front blazer/cardigan/jacket reveals a custom inner top neckline."""
        if bool(getattr(self, "open_suit_front", False)):
            return True
        ol = str(getattr(self, "outer_layer", "auto") or "auto").strip().lower()
        return ol in ("open_blazer", "cardigan", "jacket")

    def effective_outer_color(self) -> Tuple[int, int, int]:
        """Returns the primary outer-garment RGB color (`outer_layer_color` override or `shirt_color`)."""
        olc = getattr(self, "outer_layer_color", None)
        if olc is not None:
            return tuple(int(c) for c in olc[:3])  # type: ignore[return-value]
        return tuple(int(c) for c in self.shirt_color[:3])  # type: ignore[return-value]

    def get_body_params(self) -> dict:
        """Return body proportion multipliers based on body_type."""
        base = {
            BodyType.AVERAGE: {"torso_w": 1.0,  "torso_h": 1.0,  "arm_len": 1.0,  "leg_len": 1.0,  "head_scale": 1.0,  "limb_thick": 1.0},
            BodyType.SLIM:    {"torso_w": 0.84, "torso_h": 1.03, "arm_len": 1.02, "leg_len": 1.02, "head_scale": 0.96, "limb_thick": 0.93},
            BodyType.STOCKY:  {"torso_w": 1.16, "torso_h": 0.96, "arm_len": 0.96, "leg_len": 0.96, "head_scale": 0.96, "limb_thick": 1.0},
            BodyType.CHILD:   {"torso_w": 0.82, "torso_h": 0.72, "arm_len": 0.76, "leg_len": 0.72, "head_scale": 0.86, "limb_thick": 1.0},
            BodyType.TALL:    {"torso_w": 0.86, "torso_h": 1.06, "arm_len": 1.04, "leg_len": 1.05, "head_scale": 0.96, "limb_thick": 0.95},
        }
        p = base.get(self.body_type, base[BodyType.AVERAGE]).copy()
        p["torso_w"] *= self.width_factor
        p["torso_h"] *= self.height_factor
        p["arm_len"] *= self.height_factor * float(getattr(self, "arm_length", 1.0))
        p["leg_len"] *= self.height_factor * float(getattr(self, "leg_length", 1.0))
        p["head_scale"] *= self.head_scale
        return p

    def to_dict(self) -> Dict[str, Any]:
        """Serializes this configuration to a JSON-friendly plain dictionary."""
        raw = asdict(self)
        for key in ("body_type", "face_shape", "hair_style", "shirt_style"):
            val = raw.get(key)
            if hasattr(val, "value"):
                raw[key] = val.value
        for key, val in list(raw.items()):
            if isinstance(val, tuple):
                raw[key] = list(val)
        return raw

    def to_dna(self, *, display_name: str = "", notes: str = "") -> Any:
        """Converts this flat `CharacterConfig` into a composable `CharacterDNA`."""
        from .dna import CharacterDNA

        return CharacterDNA.from_config(self, display_name=display_name, notes=notes)

    @classmethod
    def from_dna(
        cls,
        dna: Any,
        base: Optional["CharacterConfig"] = None,
        *,
        clamp: bool = True,
    ) -> "CharacterConfig":
        """Compiles a `CharacterDNA` (or nested DNA dict) into a `CharacterConfig`."""
        from .dna import CharacterDNA

        if isinstance(dna, CharacterDNA):
            return dna.to_config(base=base, clamp=clamp)
        if isinstance(dna, Mapping):
            base_dna = CharacterDNA.from_config(base) if base is not None else None
            return CharacterDNA.from_dict(dna, base=base_dna, clamp=clamp).to_config(base=base, clamp=clamp)
        raise TypeError(f"Expected CharacterDNA or mapping, got {type(dna).__name__}")

    @classmethod
    def from_dict(cls, data: Optional[Mapping[str, Any]], base: Optional["CharacterConfig"] = None) -> "CharacterConfig":
        """Constructs a `CharacterConfig` from a flat dict or nested `CharacterDNA` dict."""
        if not data and base is None:
            return cls()
        payload = dict(data or {})
        from .dna import is_dna_mapping

        if is_dna_mapping(payload):
            return cls.from_dna(payload, base=base, clamp=False)
        preset_name = payload.pop("preset", None)
        if base is not None:
            cfg_dict = asdict(base)
        elif preset_name:
            from .presets import CharacterPresets

            cfg_dict = asdict(CharacterPresets.get(str(preset_name)))
        else:
            cfg_dict = asdict(cls())

        enum_fields = {
            "body_type": BodyType,
            "face_shape": FaceShape,
            "hair_style": HairStyle,
            "shirt_style": ShirtStyle,
        }
        optional_rgb_fields = {
            "eye_color", "lip_color", "face_border_color", "neck_color", "limb_skin_color",
            "blush_color", "facial_hair_color", "hair_highlight_color",
            "inner_top_color", "outer_layer_color", "earrings_color", "necklace_color",
        }
        required_rgb_fields = {
            "skin_color", "shirt_color", "pants_color", "shoes_color", "hair_color_rgb",
            "glasses_color", "hat_color", "bowtie_color", "tie_color",
        }
        rgb_fields = optional_rgb_fields | required_rgb_fields
        layer_fields = {"custom_face_layers", "custom_head_layers", "custom_torso_layers"}
        lower_str_fields = {
            "body_sex",
            "skin_tone", "hair_color", "glasses_style", "hat_style", "nose_style", "tie_style",
            "facial_hair_style", "hair_texture", "hair_bangs",
            "inner_top_neckline", "inner_top_pattern", "outer_layer", "sleeve_length",
            "bottom_style", "shoe_style", "earrings_style", "necklace_style",
        }
        field_objs = {f.name: f for f in fields(cls)}
        valid_fields = set(field_objs)

        for key, val in payload.items():
            if key not in valid_fields:
                continue
            default_val = getattr(cls, key, None)
            if key in enum_fields:
                cfg_dict[key] = _coerce_enum(enum_fields[key], val, cfg_dict[key])
            elif key in rgb_fields:
                if key in required_rgb_fields and val is None:
                    raise ValueError(f"Required RGB field {key!r} cannot be None.")
                cfg_dict[key] = _coerce_rgb(val)
                if key == "skin_color" and "skin_tone" not in payload and val is not None:
                    cfg_dict["skin_tone"] = "custom"
                elif key == "hair_color_rgb" and "hair_color" not in payload and val is not None:
                    cfg_dict["hair_color"] = "custom"
            elif key == "chest_logo_offset":
                if val is None:
                    cfg_dict[key] = (0.0, 0.0)
                elif isinstance(val, (list, tuple)) and len(val) >= 2:
                    cfg_dict[key] = (float(val[0]), float(val[1]))
                else:
                    raise ValueError(f"Invalid chest_logo_offset value: {val!r}")
            elif key in layer_fields:
                cfg_dict[key] = _coerce_str_tuple(val)
            elif key in ("hair_length", "bust_size"):
                cfg_dict[key] = None if val is None else float(val)
            elif key in lower_str_fields:
                if val is not None and str(val).strip():
                    cfg_dict[key] = str(val).strip().lower().replace("-", "_").replace(" ", "_")
            elif type(default_val) is bool:
                cfg_dict[key] = _coerce_bool(val)
            elif type(default_val) is float:
                if val is not None:
                    cfg_dict[key] = float(val)
            elif type(default_val) is int:
                if val is not None:
                    cfg_dict[key] = int(val)
            else:
                cfg_dict[key] = val

        return cls(**cfg_dict)


def resolve_body_sex(config: Optional[Any]) -> str:
    """
    Resolves canonical anatomical body sex (`'male'`, `'female'`, or `'neutral'`) from `config`.

    Always returns `'neutral'` for child builds. When `body_sex == 'auto'`, falls back cleanly to
    any legacy `gender` attribute or known female preset IDs (`woman_leader`, `flavia`, `female`).
    """
    if config is None:
        return "male"
    bt = getattr(config, "body_type", None)
    bt_val = str(getattr(bt, "value", bt or "")).strip().lower()
    cid = str(getattr(config, "character_id", "") or "").strip().lower()
    if bt == BodyType.CHILD or bt_val == "child" or cid == "child":
        return "neutral"

    bs = str(getattr(config, "body_sex", "auto") or "auto").strip().lower()
    if bs in ("female", "woman", "f"):
        return "female"
    if bs in ("male", "man", "m"):
        return "male"
    if bs == "neutral":
        return "neutral"

    g_raw = str(getattr(config, "gender", "") or "").strip().lower()
    if g_raw in ("female", "woman", "f"):
        return "female"
    if g_raw in ("male", "man", "m"):
        return "male"
    if g_raw == "neutral":
        return "neutral"
    if cid in ("woman_leader", "flavia", "female"):
        return "female"
    return "male"


def resolve_bust_params(config: Optional[Any]) -> Tuple[float, float, float]:
    """
    Returns `(bust_size, bust_fullness, bust_spacing)` clamped to `[0.0, 1.0]`.

    Non-female and child characters always resolve to `(0.0, 0.50, 0.50)`.
    Adult female characters with `bust_size=None` default to a natural studio baseline (`0.48`).
    """
    if resolve_body_sex(config) != "female":
        return (0.0, 0.50, 0.50)
    raw_sz = getattr(config, "bust_size", None)
    sz = 0.48 if raw_sz is None else max(0.0, min(1.0, float(raw_sz)))
    full = max(0.0, min(1.0, float(getattr(config, "bust_fullness", 0.50))))
    spc = max(0.0, min(1.0, float(getattr(config, "bust_spacing", 0.50))))
    return (sz, full, spc)


__all__ = ["CharacterConfig", "resolve_body_sex", "resolve_bust_params"]
