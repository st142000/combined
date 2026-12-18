"""Callable signature and MRO class parameter introspection for FloatingInspector."""

import inspect
from typing import Any, Dict, List, Optional, Tuple

from engine.characters import (
    BodyType,
    CharacterConfig,
    Expression,
    FaceShape,
    HairStyle,
    PuppetCharacter,
    ShirtStyle,
)
from engine.editor._widget_metadata import EXCLUDED_PARAMS
from engine.geometry.three_d import Cube3D
from engine.geometry.two_d import Star2D
from engine.graphs import Axes

__all__ = ["extract_all_parameters"]

_SYNONYM_PAIRS = (("tick_thickness", "tick_width"), ("axis_thickness", "axis_width"))

_CHAR_KEYWORDS = (
    "character", "puppet", "actor", "engineer", "scientist", "businessman", "person",
    "speaker", "char", "student", "athlete", "child", "punk", "gentleman", "casual",
)

_PRESET_KEYS = (
    "default", "software_engineer", "scientist", "businessman", "athlete", "student",
    "child", "punk", "gentleman", "casual", "aviator", "woman_leader", "classic_man",
)

_EXPR_ORDER = (
    Expression.NEUTRAL, Expression.HAPPY, Expression.SAD,
    Expression.SURPRISED, Expression.ANGRY, Expression.THINKING,
)

_HAIR_ORDER = (
    HairStyle.BALD, HairStyle.SHORT, HairStyle.MEDIUM, HairStyle.LONG,
    HairStyle.MOHAWK, HairStyle.BUN, HairStyle.SPIKY, HairStyle.SIDE_PART,
)

_FACE_ORDER = (FaceShape.OVAL, FaceShape.ROUND, FaceShape.SQUARE, FaceShape.DIAMOND, FaceShape.HEART)
_BODY_ORDER = (BodyType.AVERAGE, BodyType.SLIM, BodyType.STOCKY, BodyType.CHILD, BodyType.TALL)
_SHIRT_ORDER = (ShirtStyle.T_SHIRT, ShirtStyle.DRESS_SHIRT, ShirtStyle.HOODIE, ShirtStyle.TANK_TOP, ShirtStyle.SUIT)


def _is_synonym_present(name: str, extracted: Dict[str, Any]) -> bool:
    """Returns True if name or a registered alias already exists in extracted."""
    if name in extracted:
        return True
    for s1, s2 in _SYNONYM_PAIRS:
        if (name == s1 and s2 in extracted) or (name == s2 and s1 in extracted):
            return True
    return False


def _collect_signature_params(
    callable_obj: Any, source_label: Any, extracted: Dict[str, Tuple[str, Any, Any, Any]], skip_synonyms: bool = False
) -> None:
    """Inspects callable_obj signature and merges uncovered parameters into extracted."""
    try:
        sig = inspect.signature(callable_obj)
    except (ValueError, TypeError):
        return
    for p_name, param in sig.parameters.items():
        if p_name in EXCLUDED_PARAMS or p_name in ("self", "cls", "args", "kwargs"):
            continue
        if skip_synonyms and _is_synonym_present(p_name, extracted):
            continue
        default = param.default if param.default is not inspect.Parameter.empty else None
        extracted[p_name] = (p_name, default, param.annotation, source_label)


def _populate_character_props(inst: Any, item: Dict[str, Any]) -> None:
    """Populates live PuppetCharacter config and pose properties on item."""
    cfg = getattr(inst, "config", None)
    props = item.setdefault("properties", {})
    props.setdefault("scale_factor", getattr(inst, "scale_factor", 100.0))

    curr_expr = getattr(inst, "expression", Expression.NEUTRAL)
    props.setdefault("expression_idx", _EXPR_ORDER.index(curr_expr) if curr_expr in _EXPR_ORDER else 0)
    cid = getattr(cfg, "character_id", "") if cfg else ""
    props.setdefault("preset_idx", _PRESET_KEYS.index(cid) if cid in _PRESET_KEYS else 0)

    if cfg:
        g_styles, h_styles, t_styles = ("round", "square", "rounded_square", "aviator"), ("cap", "beanie", "top_hat"), ("classic",)
        enum_bindings = (
            ("hair_style_idx", cfg.hair_style, _HAIR_ORDER, 1),
            ("face_shape_idx", cfg.face_shape, _FACE_ORDER, 0),
            ("body_type_idx", cfg.body_type, _BODY_ORDER, 0),
            ("shirt_style_idx", cfg.shirt_style, _SHIRT_ORDER, 0),
            ("glasses_style_idx", cfg.glasses_style, g_styles, 0),
            ("hat_style_idx", cfg.hat_style, h_styles, 0),
            ("tie_style_idx", cfg.tie_style, t_styles, 0),
        )
        for pkey, cur_v, table, fallback in enum_bindings:
            props.setdefault(pkey, table.index(cur_v) if cur_v in table else fallback)
        for attr in (
            "arm_thickness", "limb_thickness", "height_factor", "width_factor",
            "face_width", "face_height", "jaw_width", "chin_length", "cheek_fullness", "forehead_height",
            "eye_size", "pupil_size", "eye_spacing", "brow_spacing", "brow_y_offset", "mouth_y_offset",
            "glasses", "glasses_scale", "glasses_width_scale", "glasses_height_scale",
            "hat", "bowtie", "tie", "direction_back", "drop_shadow", "shadow_opacity", "shadow_scale", "shadow_offset_y",
        ):
            props.setdefault(attr, getattr(cfg, attr, 0.0))
        props.setdefault("shirt_color", list(getattr(cfg, "shirt_color", (65, 105, 225))))
        props.setdefault("pants_color", list(getattr(cfg, "pants_color", (50, 50, 50))))
        props.setdefault("shoes_color", list(getattr(cfg, "shoes_color", (20, 20, 20))))
        if hasattr(cfg, "get_skin"):
            props.setdefault("skin_color", list(cfg.get_skin()))
        if hasattr(cfg, "get_hair_rgb"):
            props.setdefault("hair_color_rgb", list(cfg.get_hair_rgb()))

    props.setdefault("idle_breathing", getattr(inst, "idle_breathing", False))
    props.setdefault("idle_speed", getattr(inst, "idle_speed", 1.0))
    props.setdefault("gaze_tracking", getattr(inst, "gaze_tracking", False))
    props.setdefault("show_eyeline", getattr(inst, "show_eyeline", False))
    gx, gy = getattr(inst, "_gaze_offset", (0.0, 0.0))
    props.setdefault("gaze_x", gx)
    props.setdefault("gaze_y", gy)

    if hasattr(inst, "joint_angles"):
        idle = getattr(inst, "DEFAULT_JOINT_ANGLES", PuppetCharacter.DEFAULT_JOINT_ANGLES)
        for key, joint in (
            ("arm_l_angle", "shoulder_L"), ("arm_r_angle", "shoulder_R"),
            ("elbow_l_angle", "elbow_L"), ("elbow_r_angle", "elbow_R"),
            ("leg_l_angle", "hip_L"), ("leg_r_angle", "hip_R"),
            ("knee_l_angle", "knee_L"), ("knee_r_angle", "knee_R"),
        ):
            props.setdefault(key, inst.joint_angles.get(joint, idle[joint]))
        props.setdefault("head_angle", inst.joint_angles.get("head", -90.0) + 90.0)


def _gather_candidate_classes(func: Any, item: Optional[Dict[str, Any]]) -> List[Any]:
    """Collects class hierarchy candidates from callable, item metadata, and semantic hints."""
    classes: List[Any] = []
    if inspect.isclass(func):
        classes.append(func)
    elif hasattr(func, "__self__"):
        bound_self = getattr(func, "__self__")
        if inspect.isclass(bound_self):
            classes.append(bound_self)
        elif hasattr(bound_self, "__class__") and bound_self.__class__.__name__.startswith("M"):
            classes.append(bound_self.__class__)
    elif func is not None and hasattr(func, "__class__") and not inspect.isfunction(func) and not inspect.ismethod(func):
        classes.append(func.__class__)

    if not item:
        return classes

    for key in ("cls", "class", "target_class", "inherits_from"):
        c = item.get(key)
        if inspect.isclass(c) and c not in classes:
            classes.append(c)
    inst = item.get("instance") or item.get("target") or item.get("obj") or item.get("mobject")
    if inst is not None and hasattr(inst, "__class__") and inst.__class__ not in classes:
        classes.append(inst.__class__)

    raw_name, raw_asset = item.get("name") or "", item.get("asset_type") or ""
    name_l = f"{raw_name} {raw_asset}".lower()
    if ("graph" in name_l or "axes" in name_l) and not any("Axes" in c.__name__ or "Graph" in c.__name__ for c in classes):
        classes.append(Axes)
    elif "star" in name_l and not any("Star" in c.__name__ for c in classes):
        classes.append(Star2D)
    elif "cube" in name_l and not any("Cube" in c.__name__ for c in classes):
        classes.append(Cube3D)
    if (any(k in name_l for k in _CHAR_KEYWORDS) or raw_asset in ("character", "puppet")) and not any(
        "PuppetCharacter" in getattr(c, "__name__", "") or "CharacterConfig" in getattr(c, "__name__", "") for c in classes
    ):
        classes.extend([PuppetCharacter, CharacterConfig])

    if inst is not None and (hasattr(inst, "config") or hasattr(inst, "joint_angles")):
        _populate_character_props(inst, item)
    return classes


def extract_all_parameters(func: Any, item: Optional[Dict[str, Any]] = None, scene: Any = None) -> List[Tuple[str, Any, Any, Any]]:
    """Exhaustively extracts tunable parameters across callable signatures and __mro__."""
    del scene
    extracted: Dict[str, Tuple[str, Any, Any, Any]] = {}
    if callable(func) and not inspect.isclass(func):
        _collect_signature_params(func, func, extracted, skip_synonyms=False)

    for cls in _gather_candidate_classes(func, item):
        if not hasattr(cls, "__mro__"):
            continue
        for base in cls.__mro__:
            if base is not object and base.__dict__.get("__init__"):
                _collect_signature_params(base.__dict__["__init__"], base, extracted, skip_synonyms=True)

    if item and isinstance(item.get("properties"), dict):
        for prop_name, prop_val in item["properties"].items():
            if prop_name not in EXCLUDED_PARAMS and not _is_synonym_present(prop_name, extracted):
                extracted[prop_name] = (prop_name, prop_val, type(prop_val), "properties")
    return list(extracted.values())
