"""Bounding-box discovery and property synchronization helpers for SceneLayout."""

import math
from typing import Any, Callable, Dict, Tuple

from engine.core.rect import Rect

__all__ = [
    "discover_scene_items",
    "apply_property_to_instance",
    "apply_item_geometry",
]

_EXCLUDED_SCENE_ATTRS = {
    "screen", "camera", "layout", "post_processor", "bg_grid", "canvas",
    "video_writer", "font_title", "font_hud", "font_body", "font_mono",
    "font_display", "mobjects", "audio_events", "bg_system", "ui", "optics_scene",
}

_PRIMITIVE_TYPES = {"int", "float", "str", "bool", "list", "dict", "tuple", "SkiaFont", "Surface"}

_TUNABLE_ATTRS = (
    "stiffness", "k", "rest_length", "coils", "coil_width", "damping", "c",
    "mass", "mass1", "mass2", "arm_length", "arm2_length", "L1", "L2",
    "angle", "angle2", "angle_vel", "angle2_vel", "bob_radius", "bob2_radius",
    "gravity", "vx", "vy", "restitution", "trail_len", "n_masses", "stroke",
    "focal_length", "height", "thickness", "n2", "show_focal", "n_rays",
    "spacing", "divergence", "max_length", "max_bounces", "radius", "width",
    "amplitude", "wavelength", "speed", "sigma", "phase", "fill", "fill_alpha",
    "count", "emit_rate", "show_trail", "show_force", "color", "result_color",
    "bob_color", "bob2_color", "border_color", "border_width",
)

_INT_PROPS = {"n_masses", "coils", "n_rays", "count", "max_bounces", "resolution", "trail_len", "points", "emit_rate"}

_PHYSICS_SYNONYMS = {
    "stiffness": ("k", "stiffness"), "k": ("k", "stiffness"),
    "damping": ("c", "damping"), "c": ("c", "damping"),
    "rest_length": ("rest_len", "rest_length"), "rest_len": ("rest_len", "rest_length"),
    "arm_length": ("L1", "arm_length"), "L1": ("L1", "arm_length"),
    "arm2_length": ("L2", "arm2_length"), "L2": ("L2", "arm2_length"),
    "angle": ("th1", "angle"), "th1": ("th1", "angle"),
    "angle2": ("th2", "angle2"), "th2": ("th2", "angle2"),
    "angle_vel": ("w1", "angle_vel"), "w1": ("w1", "angle_vel"),
    "angle2_vel": ("w2", "angle2_vel"), "w2": ("w2", "angle2_vel"),
    "mass1": ("m1", "mass1"), "m1": ("m1", "mass1"),
    "mass2": ("m2", "mass2"), "m2": ("m2", "mass2"),
}


def _safe_float(setter_target: Any, attr: str, pv: Any) -> None:
    """Safely assigns float(pv) onto attribute if present."""
    try:
        setattr(setter_target, attr, float(pv))
    except (TypeError, ValueError, AttributeError):
        pass


def _apply_gravity_prop(obj: Any, value: Any) -> None:
    """Applies scalar or vertical-component gravity update onto an object."""
    if not hasattr(obj, "gravity"):
        return
    if isinstance(obj.gravity, (tuple, list)):
        gx = obj.gravity[0] if obj.gravity else 0.0
        try:
            obj.gravity = (gx, float(value))
        except (TypeError, ValueError):
            pass
    else:
        _safe_float(obj, "gravity", value)


def _apply_saved_props(obj: Any, saved: Dict[str, Any]) -> None:
    """Applies persisted layout dictionary properties onto a newly discovered object."""
    syn_map = {"stiffness": "k", "damping": "c", "rest_length": "rest_len"}
    for pk, pv in saved.items():
        if pk in ("x", "y", "w", "h"):
            continue
        if hasattr(obj, pk):
            try:
                setattr(obj, pk, pv)
            except (TypeError, ValueError, AttributeError):
                pass
        if pk in syn_map and hasattr(obj, syn_map[pk]):
            _safe_float(obj, syn_map[pk], pv)
        elif pk == "gravity":
            _apply_gravity_prop(obj, pv)


def _pendulum_bounds(obj: Any) -> Tuple[float, float, float, float, float, float]:
    """Computes world bounding box enclosing pivot and pendulum bobs."""
    pts = [[float(obj.pivot[0]), float(obj.pivot[1])]]
    for fn_name, cond in (("_bob1_pos", True), ("_bob2_pos", getattr(obj, "_double", False))):
        if cond and hasattr(obj, fn_name):
            try:
                b = getattr(obj, fn_name)()
                pts.append([float(b[0]), float(b[1])])
            except (TypeError, ValueError, IndexError, AttributeError):
                pass
    pad = float(max(getattr(obj, "bob_radius", 20.0), getattr(obj, "bob2_radius", 16.0))) + 18.0
    xs, ys = [p[0] for p in pts], [p[1] for p in pts]
    min_wx, max_wx, min_wy, max_wy = min(xs) - pad, max(xs) + pad, min(ys) - pad, max(ys) + pad
    return min_wx, max_wx, min_wy, max_wy, (min_wx + max_wx) * 0.5, (min_wy + max_wy) * 0.5


def _world_bounds_for_object(obj: Any, cls_name: str) -> Tuple[float, float, float, float, float, float]:
    """Computes (min_wx, max_wx, min_wy, max_wy, cx, cy) in world coordinates."""
    if hasattr(obj, "anchor_a") and hasattr(obj, "anchor_b") and not hasattr(obj, "_pos"):
        ax, ay = float(obj.anchor_a[0]), float(obj.anchor_a[1])
        bx, by = float(obj.anchor_b[0]), float(obj.anchor_b[1])
        pad = float(getattr(obj, "coil_width", 24.0)) + 14.0
        return min(ax, bx) - pad, max(ax, bx) + pad, min(ay, by) - pad, max(ay, by) + pad, (ax + bx) * 0.5, (ay + by) * 0.5
    if hasattr(obj, "pivot") and (hasattr(obj, "L1") or hasattr(obj, "arm_length")):
        return _pendulum_bounds(obj)
    if hasattr(obj, "anchor_a") and hasattr(obj, "_pos"):
        pts = [[float(obj.anchor_a[0]), float(obj.anchor_a[1])], [float(obj.anchor_b[0]), float(obj.anchor_b[1])]]
        pts.extend([float(p[0]), float(p[1])] for p in getattr(obj, "_pos", []))
        pad = float(getattr(obj, "bob_radius", 14.0)) + 16.0
        xs, ys = [p[0] for p in pts], [p[1] for p in pts]
        return min(xs) - pad, max(xs) + pad, min(ys) - pad, max(ys) + pad, (min(xs) + max(xs)) * 0.5, (min(ys) + max(ys)) * 0.5
    if "wave" in cls_name.lower() and hasattr(obj, "width") and (hasattr(obj, "waves") or hasattr(obj, "amplitude")):
        w = float(obj.width)
        amp = sum(float(getattr(wv, "amplitude", 40.0)) for wv in getattr(obj, "waves", [])) or float(getattr(obj, "amplitude", 80.0)) or 80.0
        min_wx, max_wx = float(obj.x) - 12.0, float(obj.x) + w + 12.0
        return min_wx, max_wx, float(obj.y) - amp - 24.0, float(obj.y) + amp + 24.0, (min_wx + max_wx) * 0.5, float(obj.y)
    if cls_name == "Lens" or (hasattr(obj, "height") and hasattr(obj, "focal_length")):
        th, h = float(getattr(obj, "thickness", 30.0)) + 20.0, float(getattr(obj, "height", 300.0))
        return float(obj.x) - th, float(obj.x) + th, float(obj.y) - h * 0.5 - 18.0, float(obj.y) + h * 0.5 + 18.0, float(obj.x), float(obj.y)
    if cls_name == "Mirror" or (hasattr(obj, "mirror_type") and hasattr(obj, "width")):
        ap = float(getattr(obj, "width", 280.0))
        return float(obj.x) - 45.0, float(obj.x) + 45.0, float(obj.y) - ap * 0.5 - 18.0, float(obj.y) + ap * 0.5 + 18.0, float(obj.x), float(obj.y)
    if cls_name == "RayBundle" or (hasattr(obj, "n_rays") and hasattr(obj, "max_length")):
        ang = math.radians(float(getattr(obj, "angle", 0.0)))
        mlen = float(getattr(obj, "max_length", 800.0))
        spread_h = float(getattr(obj, "n_rays", 7) - 1) * float(getattr(obj, "spacing", 30.0))
        rx, ry = float(obj.x) + math.cos(ang) * mlen, float(obj.y) + math.sin(ang) * mlen
        mnx, mxx = min(float(obj.x), rx) - 20.0, max(float(obj.x), rx) + 20.0
        mny, mxy = min(float(obj.y) - spread_h * 0.5, ry - spread_h * 0.5) - 20.0, max(float(obj.y) + spread_h * 0.5, ry + spread_h * 0.5) + 20.0
        return mnx, mxx, mny, mxy, (mnx + mxx) * 0.5, (mny + mxy) * 0.5
    if hasattr(obj, "get_bounding_box"):
        bx, by, bw, bh = obj.get_bounding_box()
        return bx - 8.0, bx + bw + 8.0, by - 8.0, by + bh + 8.0, bx + bw * 0.5, by + bh * 0.5
    ox = float(getattr(obj, "x", getattr(obj, "pos", [0, 0])[0] if hasattr(obj, "pos") else 0.0))
    oy = float(getattr(obj, "y", getattr(obj, "pos", [0, 0])[1] if hasattr(obj, "pos") else 0.0))
    if cls_name in ("Explosion", "Trail", "ParticleSystem") or hasattr(obj, "emit_burst") or hasattr(obj, "particle_count"):
        br = 180.0 if "expl" in cls_name.lower() else 90.0
        return ox - br, ox + br, oy - br, oy + br, ox, oy
    r_val = float(getattr(obj, "radius", getattr(obj, "bob_radius", 30.0)))
    bw = max(48.0, float(getattr(obj, "body_w", getattr(obj, "width", getattr(obj, "rest_length", r_val * 2.0)))) + 20.0)
    bh = max(48.0, float(getattr(obj, "body_h", getattr(obj, "height", r_val * 2.0))) + 20.0)
    return ox - bw * 0.5, ox + bw * 0.5, oy - bh * 0.5, oy + bh * 0.5, ox, oy


def _infer_icon(attr_name: str, cls_name: str) -> str:
    """Returns UI outliner badge emoji matching physics/scene object category."""
    low = cls_name.lower()
    if "ball" in attr_name or "rigid" in low:
        return "⚽"
    if "spring" in attr_name:
        return "🌀"
    if "pend" in attr_name:
        return "⏳"
    if "lens" in attr_name:
        return "🔍"
    if "mirror" in attr_name:
        return "🪞"
    if "wave" in attr_name:
        return "🌊"
    if "expl" in attr_name:
        return "💥"
    if "char" in attr_name or "puppet" in low:
        return "👤"
    return "📦"


def _project_rect(bounds: Tuple[float, float, float, float, float, float], cam: Any, sc: float, scene: Any) -> Rect:
    """Projects world-space bounding box into a clamped screen-space Rect."""
    min_wx, max_wx, min_wy, max_wy, _, _ = bounds
    if cam and hasattr(cam, "transform"):
        try:
            sx1, sy1 = cam.transform(min_wx, min_wy)
            sx2, sy2 = cam.transform(max_wx, max_wy)
            s_left, s_right, s_top, s_bottom = min(sx1, sx2), max(sx1, sx2), min(sy1, sy2), max(sy1, sy2)
        except (TypeError, ValueError, ZeroDivisionError, AttributeError):
            s_left, s_right = min_wx * sc + scene.width / 2.0, max_wx * sc + scene.width / 2.0
            s_top, s_bottom = min_wy * sc + scene.height / 2.0, max_wy * sc + scene.height / 2.0
    else:
        s_left, s_right, s_top, s_bottom = min_wx * sc, max_wx * sc, min_wy * sc, max_wy * sc
    return Rect(int(round(s_left)), int(round(s_top)), max(24, int(round(s_right - s_left))), max(24, int(round(s_bottom - s_top))))


def _is_discoverable_obj(attr_name: str, obj: Any) -> bool:
    """Returns True if scene attribute looks like an interactive mobject/rig."""
    if attr_name.startswith("_") or attr_name in _EXCLUDED_SCENE_ATTRS or not hasattr(obj, "__class__"):
        return False
    cls_name = obj.__class__.__name__
    if cls_name in _PRIMITIVE_TYPES:
        return False
    return (
        cls_name.startswith("M") or cls_name.endswith(("Character", "Rig"))
        or any(hasattr(obj, a) for a in ("draw", "update", "stiffness", "radius", "color", "x"))
    )


def discover_scene_items(scene: Any, data: Dict[str, Any], registered_items: Dict[str, Dict[str, Any]], sc: float) -> None:
    """Discovers interactive scene elements and populates registered_items."""
    if not scene:
        return
    cam = getattr(scene, "camera", None)
    for attr_name, obj in list(scene.__dict__.items()):
        if not _is_discoverable_obj(attr_name, obj):
            continue
        if attr_name in registered_items:
            registered_items[attr_name]["instance"] = obj
            continue
        cls_name = obj.__class__.__name__
        if attr_name in data and isinstance(data[attr_name], dict):
            _apply_saved_props(obj, data[attr_name])
        bounds = _world_bounds_for_object(obj, cls_name)
        min_wx, max_wx, min_wy, max_wy, wx, wy = bounds
        props_dict = {}
        for k in _TUNABLE_ATTRS:
            if hasattr(obj, k):
                val = getattr(obj, k)
                if isinstance(val, (int, float, tuple, list, bool)):
                    props_dict[k] = float(val[1]) if (k == "gravity" and isinstance(val, (tuple, list)) and len(val) >= 2) else val
        registered_items[attr_name] = {
            "name": attr_name,
            "label": f"{_infer_icon(attr_name, cls_name)} {attr_name.replace('_', ' ').title()}",
            "type": "object",
            "asset_type": cls_name.lower(),
            "instance": obj,
            "func": obj.__init__ if hasattr(obj, "__init__") else obj,
            "logical_x": wx, "logical_y": wy,
            "logical_w": max_wx - min_wx, "logical_h": max_wy - min_wy,
            "screen_rect": _project_rect(bounds, cam, sc, scene),
            "space": "world", "camera": cam, "properties": props_dict,
        }


def apply_item_geometry(item: Dict[str, Any], logical_x: float, logical_y: float, dx: float, dy: float, record: bool, sc: float) -> None:
    """Applies moved/resized logical geometry onto a live object instance."""
    inst = item.get("instance") or item.get("target") or item.get("obj") or item.get("mobject")
    if inst is None:
        return
    if record and (dx != 0 or dy != 0):
        if hasattr(inst, "anchor_a") and hasattr(inst, "anchor_b"):
            inst.anchor_a = [inst.anchor_a[0] + dx, inst.anchor_a[1] + dy]
            inst.anchor_b = [inst.anchor_b[0] + dx, inst.anchor_b[1] + dy]
        if hasattr(inst, "pivot") and isinstance(inst.pivot, (list, tuple)):
            inst.pivot = [inst.pivot[0] + dx, inst.pivot[1] + dy]
        if hasattr(inst, "_pos") and isinstance(inst._pos, list):
            for p in inst._pos:
                p[0] += dx
                p[1] += dy
    if hasattr(inst, "x") and hasattr(inst, "y"):
        is_world = item.get("space") == "world"
        inst.x = float(logical_x) if is_world else float(logical_x) * sc
        inst.y = float(logical_y) if is_world else float(logical_y) * sc
        if hasattr(inst, "update_pose"):
            inst.update_pose()


def _propagate_wave_or_ray_rebuild(inst: Any, prop: str, value: Any) -> None:
    """Propagates wave parameter changes or rebuilds optical rays when needed."""
    if prop in ("amplitude", "wavelength", "speed") and hasattr(inst, "waves"):
        for w in getattr(inst, "waves", []):
            if hasattr(w, prop):
                _safe_float(w, prop, value)
    if prop in ("n_rays", "spacing", "angle", "max_length", "divergence", "max_bounces", "color", "stroke") and hasattr(inst, "_build_rays"):
        try:
            inst._rays = inst._build_rays()
        except (RuntimeError, ValueError, TypeError):
            pass


def apply_property_to_instance(
    inst: Any, prop: str, value: Any, item: Dict[str, Any], sync_char_fn: Callable[..., None]
) -> None:
    """Applies a tuned property value onto a physics, optics, wave, or character object."""
    is_char = item.get("asset_type") in ("character", "puppet") or hasattr(inst, "set_expression") or hasattr(inst, "joint_angles")
    if is_char:
        sync_char_fn(inst, prop, value, item)
        return
    if hasattr(inst, prop):
        try:
            setattr(inst, prop, value)
        except (TypeError, ValueError, AttributeError):
            pass
    if prop == "rotation":
        for r_attr in ("rotation", "rot", "angle", "rotation_deg"):
            if hasattr(inst, r_attr):
                _safe_float(inst, r_attr, value)
    for syn_attr in _PHYSICS_SYNONYMS.get(prop, ()):
        if hasattr(inst, syn_attr):
            _safe_float(inst, syn_attr, value)
    if prop == "n_masses" and hasattr(inst, "reset_masses"):
        try:
            inst.reset_masses()
        except (RuntimeError, ValueError, TypeError):
            pass
    elif prop == "gravity":
        _apply_gravity_prop(inst, value)
    else:
        _propagate_wave_or_ray_rebuild(inst, prop, value)


def coerce_int_prop_if_needed(prop: str, inst: Any, value: Any) -> Any:
    """Coerces value to int when target property holds an integer setting."""
    is_int_target = prop in _INT_PROPS or (
        inst is not None and isinstance(getattr(inst, prop, None), int) and not isinstance(getattr(inst, prop, None), bool)
    )
    if not is_int_target:
        return value
    try:
        return int(round(float(value)))
    except (TypeError, ValueError):
        return value
