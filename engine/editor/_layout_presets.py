"""Easing curves, generic value interpolation, and layout asset presets."""

from typing import Any, Callable, Dict

__all__ = [
    "ease_linear",
    "ease_in_quad",
    "ease_out_quad",
    "ease_in_out_quad",
    "ease_in_cubic",
    "ease_out_cubic",
    "ease_in_out_cubic",
    "ease_smoothstep",
    "EASING_MAP",
    "interpolate_value",
    "ASSET_PRESETS",
]


def ease_linear(t: float) -> float:
    """Linear easing identity curve."""
    return t


def ease_in_quad(t: float) -> float:
    """Quadratic ease-in curve."""
    return t * t


def ease_out_quad(t: float) -> float:
    """Quadratic ease-out curve."""
    return t * (2.0 - t)


def ease_in_out_quad(t: float) -> float:
    """Quadratic ease-in-out curve."""
    return 2.0 * t * t if t < 0.5 else -1.0 + (4.0 - 2.0 * t) * t


def ease_in_cubic(t: float) -> float:
    """Cubic ease-in curve."""
    return t * t * t


def ease_out_cubic(t: float) -> float:
    """Cubic ease-out curve."""
    t1 = t - 1.0
    return t1 * t1 * t1 + 1.0


def ease_in_out_cubic(t: float) -> float:
    """Cubic ease-in-out curve."""
    return 4.0 * t * t * t if t < 0.5 else (t - 1.0) * (2.0 * t - 2.0) * (2.0 * t - 2.0) + 1.0


def ease_smoothstep(t: float) -> float:
    """Hermite smoothstep curve."""
    return t * t * (3.0 - 2.0 * t)


EASING_MAP: Dict[str, Callable[[float], float]] = {
    "linear": ease_linear,
    "easein": ease_in_quad,
    "easeinquad": ease_in_quad,
    "easeout": ease_out_quad,
    "easeoutquad": ease_out_quad,
    "easeinout": ease_in_out_quad,
    "easeinoutquad": ease_in_out_quad,
    "easeincubic": ease_in_cubic,
    "easeoutcubic": ease_out_cubic,
    "easeinoutcubic": ease_in_out_cubic,
    "smoothstep": ease_smoothstep,
}


def interpolate_value(val_a: Any, val_b: Any, t: float) -> Any:
    """Interpolates numeric or equal-length sequence values between val_a and val_b at t."""
    if isinstance(val_a, (int, float)) and isinstance(val_b, (int, float)):
        res = val_a + (val_b - val_a) * t
        return int(round(res)) if (isinstance(val_a, int) and isinstance(val_b, int)) else float(res)
    if isinstance(val_a, (list, tuple)) and isinstance(val_b, (list, tuple)) and len(val_a) == len(val_b):
        res = [interpolate_value(a, b, t) for a, b in zip(val_a, val_b)]
        return tuple(res) if isinstance(val_a, tuple) else res
    return val_a if t < 0.5 else val_b


ASSET_PRESETS: Dict[str, Dict[str, Any]] = {
    "rocket": {
        "size": (96.0, 160.0), "offset": (0.0, -14.0), "anchor": "center",
        "description": "Full rocket (fuselage, red delta fins, nose cone apex, engine nozzle)",
    },
    "rocket_with_flame": {
        "size": (96.0, 212.0), "offset": (0.0, 12.0), "anchor": "center",
        "description": "Full rocket with ignited supersonic exhaust plume",
    },
    "car": {
        "size": (114.0, 52.0), "offset": (1.0, 3.4), "anchor": "center",
        "description": "Automotive car chassis with filleted roof, bumpers, and wheels",
    },
    "monitor": {
        "size": (350.0, 318.0), "offset": (0.0, 49.0), "anchor": "center",
        "description": "Workstation monitor display (screen, stand, and base)",
    },
    "blackboard": {
        "size": (740.0, 760.0), "offset": (0.0, 0.0), "anchor": "top_left",
        "description": "Academic blackboard lecture frame",
    },
    "cube": {
        "size": (120.0, 120.0), "offset": (0.0, 0.0), "anchor": "center",
        "description": "3D Perspective Rotating Cube",
    },
    "star": {
        "size": (54.0, 54.0), "offset": (0.0, 0.0), "anchor": "center",
        "description": "2D Vector Star Emblem",
    },
    "probe": {
        "size": (48.0, 48.0), "offset": (0.0, 0.0), "anchor": "center",
        "description": "Interactive Coordinate Tangent Probe",
    },
    "character": {
        "size": (115.0, 245.0), "offset": (0.0, 10.0), "anchor": "center",
        "description": "Rigged 2D Puppet Character (head, torso, limbs)",
    },
    "puppet": {
        "size": (115.0, 245.0), "offset": (0.0, 10.0), "anchor": "center",
        "description": "Rigged 2D Puppet Character (head, torso, limbs)",
    },
}
