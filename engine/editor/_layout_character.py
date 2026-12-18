"""Character property synchronization and rig rebuild helpers for SceneLayout."""

from typing import Any, Dict, Tuple

from engine.characters import (
    BodyType,
    CharacterPresets,
    Expression,
    FaceShape,
    HairStyle,
    ShirtStyle,
)

__all__ = ["sync_character_property", "extract_character_default_props"]

_EXPRESSION_ORDER = (
    Expression.NEUTRAL, Expression.HAPPY, Expression.SAD,
    Expression.SURPRISED, Expression.ANGRY, Expression.THINKING,
)

_PRESET_ORDER = (
    CharacterPresets.default, CharacterPresets.software_engineer, CharacterPresets.scientist,
    CharacterPresets.businessman, CharacterPresets.athlete, CharacterPresets.student,
    CharacterPresets.child, CharacterPresets.punk, CharacterPresets.gentleman,
    CharacterPresets.casual, CharacterPresets.aviator, CharacterPresets.woman_leader,
    CharacterPresets.classic_man,
)

_HAIR_ORDER = (
    HairStyle.BALD, HairStyle.SHORT, HairStyle.MEDIUM, HairStyle.LONG,
    HairStyle.MOHAWK, HairStyle.BUN, HairStyle.SPIKY, HairStyle.SIDE_PART,
)

_FACE_ORDER = (FaceShape.OVAL, FaceShape.ROUND, FaceShape.SQUARE, FaceShape.DIAMOND, FaceShape.HEART)
_BODY_ORDER = (BodyType.AVERAGE, BodyType.SLIM, BodyType.STOCKY, BodyType.CHILD, BodyType.TALL)
_SHIRT_ORDER = (ShirtStyle.T_SHIRT, ShirtStyle.DRESS_SHIRT, ShirtStyle.HOODIE, ShirtStyle.TANK_TOP, ShirtStyle.SUIT)
_GLASSES_STYLES = ("round", "square", "rounded_square", "aviator")
_HAT_STYLES = ("cap", "beanie", "top_hat")
_TIE_STYLES = ("classic",)

_JOINT_ANGLE_MAP = {
    "arm_l_angle": "shoulder_L", "arm_r_angle": "shoulder_R",
    "elbow_l_angle": "elbow_L", "elbow_r_angle": "elbow_R",
    "leg_l_angle": "hip_L", "leg_r_angle": "hip_R",
    "knee_l_angle": "knee_L", "knee_r_angle": "knee_R",
}

_REBUILD_FLOAT_CFG = {
    "arm_thickness", "limb_thickness", "height_factor", "width_factor",
    "face_width", "face_height", "eye_size", "pupil_size", "eye_spacing",
}

_SIMPLE_FLOAT_CFG = {
    "jaw_width", "chin_length", "cheek_fullness", "forehead_height",
    "glasses_scale", "glasses_width_scale", "glasses_height_scale",
    "shadow_opacity", "shadow_scale", "shadow_offset_y",
}

_EXPR_FLOAT_CFG = {"brow_spacing", "brow_y_offset", "mouth_y_offset"}
_BOOL_CFG = {"glasses", "hat", "bowtie", "tie", "drop_shadow"}

_COLOR_REBUILD_PROPS = {"skin_color", "shirt_color", "pants_color", "shoes_color"}
_COLOR_PROPS = _COLOR_REBUILD_PROPS | {"hair_color_rgb", "glasses_color", "hat_color", "bowtie_color", "tie_color"}

_CACHE_INVALIDATING_PROPS = {
    "hair_style_idx", "glasses_style_idx", "hat_style_idx", "tie_style_idx",
    "glasses", "hat", "bowtie", "tie", "glasses_scale", "glasses_width_scale",
    "glasses_height_scale", "hair_color_rgb", "glasses_color", "hat_color",
    "bowtie_color", "tie_color", "shirt_style_idx", "shirt_color", "direction_back",
}


def extract_character_default_props(char_obj: Any, scale_factor: float) -> Dict[str, Any]:
    """Extracts default tunable layout properties from a PuppetCharacter instance."""
    props: Dict[str, Any] = {"scale_factor": scale_factor}
    cfg = getattr(char_obj, "config", None) if char_obj is not None else None
    if cfg is not None:
        for k in (
            "arm_thickness", "limb_thickness", "height_factor", "width_factor",
            "face_width", "face_height", "jaw_width", "chin_length", "cheek_fullness", "forehead_height",
            "eye_size", "pupil_size", "eye_spacing",
            "brow_spacing", "brow_y_offset", "mouth_y_offset", "glasses_scale",
            "glasses_width_scale", "glasses_height_scale", "shadow_opacity",
            "shadow_scale", "shadow_offset_y",
        ):
            props.setdefault(k, getattr(cfg, k, 1.0 if "offset" not in k else 0.0))
        for k in ("glasses", "hat", "bowtie", "tie", "direction_back", "drop_shadow"):
            props.setdefault(k, getattr(cfg, k, False))
        props.setdefault("shirt_color", list(getattr(cfg, "shirt_color", (65, 105, 225))))
        props.setdefault("pants_color", list(getattr(cfg, "pants_color", (50, 50, 50))))
        props.setdefault("shoes_color", list(getattr(cfg, "shoes_color", (20, 20, 20))))
        if hasattr(cfg, "get_skin"):
            props.setdefault("skin_color", list(cfg.get_skin()))
        if hasattr(cfg, "get_hair_rgb"):
            props.setdefault("hair_color_rgb", list(cfg.get_hair_rgb()))
    if char_obj is not None:
        props.setdefault("idle_breathing", getattr(char_obj, "idle_breathing", False))
        props.setdefault("idle_speed", getattr(char_obj, "idle_speed", 1.0))
        props.setdefault("gaze_tracking", getattr(char_obj, "gaze_tracking", False))
        props.setdefault("show_eyeline", getattr(char_obj, "show_eyeline", False))
        gx, gy = getattr(char_obj, "_gaze_offset", (0.0, 0.0))
        props.setdefault("gaze_x", gx)
        props.setdefault("gaze_y", gy)
    return props


def _apply_enum_prop(inst: Any, cfg: Any, prop: str, idx: int) -> Tuple[bool, bool]:
    """Applies indexed enum selector property; returns (handled, needs_rebuild)."""
    if prop == "expression_idx" and 0 <= idx < len(_EXPRESSION_ORDER) and hasattr(inst, "set_expression"):
        inst.set_expression(_EXPRESSION_ORDER[idx], force=True)
        return True, False
    if prop == "preset_idx" and 0 <= idx < len(_PRESET_ORDER):
        inst.config = _PRESET_ORDER[idx]()
        return True, True
    enum_targets = (
        ("hair_style_idx", "hair_style", _HAIR_ORDER, False),
        ("face_shape_idx", "face_shape", _FACE_ORDER, True),
        ("body_type_idx", "body_type", _BODY_ORDER, True),
        ("shirt_style_idx", "shirt_style", _SHIRT_ORDER, True),
        ("glasses_style_idx", "glasses_style", _GLASSES_STYLES, False),
        ("hat_style_idx", "hat_style", _HAT_STYLES, False),
        ("tie_style_idx", "tie_style", _TIE_STYLES, False),
    )
    for key, attr, table, rebuild in enum_targets:
        if prop == key and 0 <= idx < len(table):
            setattr(cfg, attr, table[idx])
            return True, rebuild
    return False, False


def _apply_joint_or_gaze(inst: Any, prop: str, value: Any) -> bool:
    """Applies joint angle override or manual gaze coordinates."""
    if prop in _JOINT_ANGLE_MAP or prop == "head_angle":
        if not hasattr(inst, "joint_angles"):
            return True
        if prop in _JOINT_ANGLE_MAP:
            j_key, f_val = _JOINT_ANGLE_MAP[prop], float(value)
            inst.joint_angles[j_key] = f_val
            overrides = getattr(inst, "_pose_override_joints", None)
            defaults = getattr(inst, "DEFAULT_JOINT_ANGLES", None)
            if isinstance(overrides, set) and isinstance(defaults, dict):
                (overrides.add if abs(f_val - defaults.get(j_key, f_val)) > 0.01 else overrides.discard)(j_key)
        else:
            inst.joint_angles["head"] = -90.0 + float(value)
        if hasattr(inst, "_apply_initial_rotations"):
            inst._apply_initial_rotations()
        if hasattr(inst, "update_pose"):
            inst.update_pose()
        return True
    if prop in ("gaze_x", "gaze_y"):
        gx, gy = getattr(inst, "_gaze_offset", (0.0, 0.0))
        inst._gaze_offset = (float(value), gy) if prop == "gaze_x" else (gx, float(value))
        return True
    return False


def _rebuild_character(inst: Any, cfg: Any) -> None:
    """Reconstructs puppet body geometry and restores expression/joint rotations."""
    if hasattr(inst, "rebuild"):
        inst.rebuild()
    elif hasattr(inst, "build_body"):
        inst.children.clear()
        inst._body_params = cfg.get_body_params()
        inst.build_body()
        if hasattr(inst, "set_expression"):
            inst.set_expression(getattr(inst, "expression", Expression.NEUTRAL), force=True)
        if hasattr(inst, "_apply_initial_rotations"):
            inst._apply_initial_rotations()
        if hasattr(inst, "update_pose"):
            inst.update_pose()


def _apply_scalar_or_expr_prop(inst: Any, cfg: Any, prop: str, value: Any, item: Dict[str, Any]) -> Tuple[bool, bool]:
    """Applies scalar/float/bool/expression properties; returns (handled, needs_rebuild)."""
    if prop == "scale_factor":
        inst.scale_factor = float(value)
        item["base_w"] = item["logical_w"] = 0.70 * inst.scale_factor
        item["base_h"] = item["logical_h"] = 1.10 * inst.scale_factor
        return True, True
    if prop in _REBUILD_FLOAT_CFG:
        setattr(cfg, prop, float(value))
        return True, True
    if prop in _SIMPLE_FLOAT_CFG:
        setattr(cfg, prop, float(value))
        return True, False
    if prop in _EXPR_FLOAT_CFG:
        setattr(cfg, prop, float(value))
        if hasattr(inst, "set_expression"):
            inst.set_expression(getattr(inst, "expression", Expression.NEUTRAL), force=True)
        return True, False
    if prop in _BOOL_CFG:
        setattr(cfg, prop, bool(value))
        return True, False
    return False, False


def _apply_toggle_or_color_prop(inst: Any, cfg: Any, prop: str, value: Any) -> bool:
    """Applies view toggles or RGB color properties; returns True if body rebuild is needed."""
    if prop == "direction_back":
        b_val = bool(value)
        cfg.direction_back = b_val
        inst.direction_back = b_val
        inst.direction = "back" if b_val else "front"
        inst.is_back_view = b_val
        return False
    if prop in ("idle_breathing", "gaze_tracking", "show_eyeline"):
        setattr(inst, prop, bool(value))
        return False
    if prop == "idle_speed":
        setattr(inst, prop, float(value))
        return False
    if _apply_joint_or_gaze(inst, prop, value) or prop not in _COLOR_PROPS:
        return False
    col = tuple(value) if isinstance(value, (tuple, list)) else (255, 255, 255)
    setattr(cfg, prop, col)
    if prop == "skin_color":
        cfg.skin_tone = "custom"
    elif prop == "hair_color_rgb":
        cfg.hair_color = "custom"
    return prop in _COLOR_REBUILD_PROPS


def sync_character_property(inst: Any, prop: str, value: Any, item: Dict[str, Any]) -> None:
    """Dispatches interactive property adjustments into a PuppetCharacter instance."""
    cfg = getattr(inst, "config", None)
    if cfg is None:
        return
    handled_enum, needs_rebuild = _apply_enum_prop(inst, cfg, prop, int(round(value))) if isinstance(value, (int, float)) else (False, False)
    if not handled_enum:
        handled_scalar, needs_rebuild = _apply_scalar_or_expr_prop(inst, cfg, prop, value, item)
        if not handled_scalar:
            needs_rebuild = _apply_toggle_or_color_prop(inst, cfg, prop, value)

    if needs_rebuild:
        _rebuild_character(inst, cfg)
