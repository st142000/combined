"""
Engine Characters Package
Contains shared character identity/DNA/presets plus separated 2D and 3D character engines.
Subpackages:
  - two_d: 2D Skia rigged puppet characters, vector primitives, clothing, and hair
  - three_d: 3D procedural DQS/XPBD/ModernGL humanoids, heads, hair, garments, and legs
"""

from .types import (
    FaceShape,
    BodyType,
    HairStyle,
    ShirtStyle,
    Expression,
    HandPose,
)

from .palettes import (
    SKIN_TONES,
    SKIN_TRIADS,
    HAIR_COLORS,
    derive_skin_triad,
)

from .config import (
    CharacterConfig,
)

from .dna import (
    AccessoriesDNA,
    BodyDNA,
    CharacterDNA,
    CustomLayersDNA,
    DNAValidationIssue,
    DNAValidationReport,
    DNA_ENUM_CHOICES,
    DNA_FLOAT_BOUNDS,
    DNA_SCHEMA_VERSION,
    FaceDNA,
    HairDNA,
    SkinDNA,
    WardrobeDNA,
    clamp_dna,
    dna_json_schema,
    is_dna_mapping,
    validate_dna,
)

from .from_reference import (
    ReferenceFitResult,
    ReferencePriors,
    VLMCallable,
    build_critique_delta_prompt,
    build_initial_dna_prompt,
    create_character_from_reference,
    extract_json_object,
    extract_reference_priors,
    gray_world_white_balance,
    make_gemini_vlm_callable,
    priors_from_landmarks,
    render_dna_verification_sheet,
)

from .presets import (
    CharacterPresets,
)

from .registry import (
    STUDIO_GLASSES_PEWTER,
    CharacterLayerContext,
    CharacterLayerFn,
    apply_video_wardrobe,
    clamp_wardrobe_chroma,
    derive_wardrobe_accent,
    get_character_layer,
    list_character_layers,
    list_client_characters,
    load_client_characters,
    register_character_layer,
    resolve_character_config,
    validate_client_characters,
)

from ._geom_math import (
    get_face_points,
    get_cap_crown_width,
    EAR_CREST_RATIO,
    _bezier_pts,
    _draw_smooth_line,
    _px,
    _eff_sc,
    _draw_circle_alpha,
    _draw_ellipse_alpha,
)

from . import two_d, three_d

from .two_d._prim_base import (
    WHITE,
    FEATURE_COLOR,
    MOUTH_COLOR,
    PivotObject,
    PuppetSegment,
    PuppetCircle,
    PuppetEllipse,
)
from .two_d._prim_face import PuppetEye, PuppetEyebrow, PuppetHead, PuppetNose
from .two_d._prim_torso import (
    PuppetNeck,
    get_neck_specs,
    get_torso_path,
    get_shoulder_slope_y,
    get_arm_clearance_mask,
    PuppetTorso,
)
from .two_d._prim_mouths import (
    PuppetSmile,
    PuppetFrown,
    PuppetPill,
    PuppetOpenMouth,
    PuppetSmirk,
    PuppetTalkingMouth,
)

from .two_d.hair import (
    _draw_head_mask,
    _draw_hair_back_drape,
    _draw_hair,
)

from .two_d.accessories import (
    _draw_accessories,
)

from .two_d.clothing import (
    _draw_bowtie,
    _make_ribbon_polygon,
    _draw_shirt_and_neckwear,
    _get_shirt_mods,
)

from .two_d.hands import (
    render_character_arm_and_hand,
)
from .two_d.feet import (
    render_character_leg_and_foot,
)

from .three_d.body import (
    BareBodyData,
    build_bare_anatomical_body,
    deform_bare_body_3d,
)
from .three_d.garment import (
    GarmentShellData,
    build_garment_shell,
    compute_body_occlusion_tri_mask,
)
from .three_d.cloth_solver import (
    deform_layered_garment_3d,
)
from .three_d.pose import (
    SkeletonPose3D,
)
from .three_d.character import (
    Character3D,
    DeformedCharacter3D,
)
from .three_d.ik import (
    ReverseFootTarget,
)
from .three_d.locomotion import (
    LocomotionController,
    WalkCycleConfig,
)
from .three_d.motion_clip import (
    MotionClip3D,
    load_bvh,
)
from .three_d.facial import (
    ARKIT_TO_CANONICAL_BLENDSHAPE,
    EXPRESSION_HEAD_ATTITUDE_3D,
    EXPRESSION_PRESETS_3D,
    FACS_MATRIX_16_SPECS,
    FacialState3D,
    VISEME_BLENDSHAPES,
)
from .three_d.studio_renderer import (
    Character3DRenderer,
    make_character_studio_camera,
    make_character_studio_lights,
    render_character_3d,
)
from .three_d.viewer import (
    CharacterViewer3D,
    CharacterViewerConfig,
    JointAxisSpec,
    JointBendSpec,
    JointInspectorState,
    OrbitCameraState,
    ResolvedCharacterTarget,
    preview_character_3d,
    resolve_character_target,
)
from .two_d.rig import PuppetCharacter
from .studio_comp import draw_studio_composited_character
from .mocap import (
    DEFAULT_MEDIAPIPE_MODELS_DIR,
    MocapClip,
    MocapSample,
    extract_mocap_from_video,
    record_mocap_from_webcam,
)

from .archetypes import (
    ManCharacter,
    WomanCharacter,
)

__all__ = [
    # Enums
    "FaceShape",
    "BodyType",
    "HairStyle",
    "ShirtStyle",
    "Expression",
    "HandPose",
    # Palettes
    "SKIN_TONES",
    "SKIN_TRIADS",
    "HAIR_COLORS",
    "derive_skin_triad",
    "WHITE",
    "FEATURE_COLOR",
    "MOUTH_COLOR",
    # Config, DNA & Presets
    "CharacterConfig",
    "CharacterDNA",
    "BodyDNA",
    "FaceDNA",
    "SkinDNA",
    "HairDNA",
    "WardrobeDNA",
    "AccessoriesDNA",
    "CustomLayersDNA",
    "DNA_SCHEMA_VERSION",
    "DNA_FLOAT_BOUNDS",
    "DNA_ENUM_CHOICES",
    "DNAValidationIssue",
    "DNAValidationReport",
    "validate_dna",
    "clamp_dna",
    "dna_json_schema",
    "is_dna_mapping",
    # Reference Image -> CharacterDNA Pipeline
    "ReferencePriors",
    "ReferenceFitResult",
    "VLMCallable",
    "gray_world_white_balance",
    "priors_from_landmarks",
    "extract_reference_priors",
    "extract_json_object",
    "build_initial_dna_prompt",
    "build_critique_delta_prompt",
    "make_gemini_vlm_callable",
    "render_dna_verification_sheet",
    "create_character_from_reference",
    "CharacterPresets",
    # Client Registry & Custom Layers
    "STUDIO_GLASSES_PEWTER",
    "CharacterLayerContext",
    "CharacterLayerFn",
    "apply_video_wardrobe",
    "clamp_wardrobe_chroma",
    "derive_wardrobe_accent",
    "register_character_layer",
    "get_character_layer",
    "list_character_layers",
    "load_client_characters",
    "list_client_characters",
    "resolve_character_config",
    "validate_client_characters",
    # Geometry
    "get_face_points",
    "get_cap_crown_width",
    "EAR_CREST_RATIO",
    "_bezier_pts",
    "_draw_smooth_line",
    "_px",
    "_eff_sc",
    "_draw_circle_alpha",
    "_draw_ellipse_alpha",
    # Primitives
    "PivotObject",
    "PuppetSegment",
    "PuppetCircle",
    "PuppetEllipse",
    "PuppetEye",
    "PuppetEyebrow",
    "PuppetHead",
    "PuppetNose",
    "PuppetNeck",
    "get_neck_specs",
    "get_torso_path",
    "get_shoulder_slope_y",
    "get_arm_clearance_mask",
    "PuppetTorso",
    "PuppetSmile",
    "PuppetFrown",
    "PuppetPill",
    "PuppetOpenMouth",
    "PuppetSmirk",
    "PuppetTalkingMouth",
    # Renderers & Caches
    "draw_studio_composited_character",
    "_draw_head_mask",
    "_draw_hair_back_drape",
    "_draw_hair",
    "_draw_accessories",
    "_draw_bowtie",
    "_make_ribbon_polygon",
    "_draw_shirt_and_neckwear",
    "_get_shirt_mods",
    "render_character_arm_and_hand",
    "render_character_leg_and_foot",
    # Rig, Mocap & Archetypes
    "BareBodyData",
    "build_bare_anatomical_body",
    "deform_bare_body_3d",
    "GarmentShellData",
    "build_garment_shell",
    "compute_body_occlusion_tri_mask",
    "deform_layered_garment_3d",
    "two_d",
    "three_d",
    "PuppetCharacter",
    "Character3D",
    "DeformedCharacter3D",
    "SkeletonPose3D",
    "ReverseFootTarget",
    "WalkCycleConfig",
    "LocomotionController",
    "MotionClip3D",
    "load_bvh",
    "ARKIT_TO_CANONICAL_BLENDSHAPE",
    "EXPRESSION_HEAD_ATTITUDE_3D",
    "EXPRESSION_PRESETS_3D",
    "FACS_MATRIX_16_SPECS",
    "FacialState3D",
    "VISEME_BLENDSHAPES",
    "Character3DRenderer",
    "make_character_studio_camera",
    "make_character_studio_lights",
    "render_character_3d",
    "CharacterViewer3D",
    "CharacterViewerConfig",
    "JointAxisSpec",
    "JointBendSpec",
    "JointInspectorState",
    "OrbitCameraState",
    "ResolvedCharacterTarget",
    "preview_character_3d",
    "resolve_character_target",
    "DEFAULT_MEDIAPIPE_MODELS_DIR",
    "MocapClip",
    "MocapSample",
    "extract_mocap_from_video",
    "record_mocap_from_webcam",
    "ManCharacter",
    "WomanCharacter",
]
