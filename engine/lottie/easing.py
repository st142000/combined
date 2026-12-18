"""
Google Skia Lottie Engine — Bézier Easing Curves and Tangents.
Standard and custom easing curves for Bodymovin / Lottie keyframe interpolation.
"""

from typing import Dict, Any, Tuple, List, Union

__all__ = [
    "EASING_TANGENTS",
    "build_scalar_keyframes",
    "build_vector_keyframes",
    "cubic_bezier",
    "resolve_tangents",
]


EASING_TANGENTS: Dict[str, Dict[str, Dict[str, List[float]]]] = {
    "linear": {
        "o": {"x": [0.0], "y": [0.0]},
        "i": {"x": [1.0], "y": [1.0]},
    },
    "easeInOut": {
        "o": {"x": [0.42], "y": [0.0]},
        "i": {"x": [0.58], "y": [1.0]},
    },
    "easeIn": {
        "o": {"x": [0.42], "y": [0.0]},
        "i": {"x": [1.0], "y": [1.0]},
    },
    "easeOut": {
        "o": {"x": [0.0], "y": [0.0]},
        "i": {"x": [0.58], "y": [1.0]},
    },
    "spring": {
        "o": {"x": [0.175], "y": [0.885]},
        "i": {"x": [0.32], "y": [1.275]},
    },
    "overshoot": {
        "o": {"x": [0.34], "y": [1.56]},
        "i": {"x": [0.64], "y": [1.0]},
    },
    "anticipate": {
        "o": {"x": [0.36], "y": [0.0]},
        "i": {"x": [0.66], "y": [-0.56]},
    },
    "bounce": {
        "o": {"x": [0.2], "y": [1.4]},
        "i": {"x": [0.4], "y": [1.0]},
    },
    "slowMotion": {
        "o": {"x": [0.1], "y": [1.0]},
        "i": {"x": [0.9], "y": [0.0]},
    },
}


def cubic_bezier(x1: float, y1: float, x2: float, y2: float) -> Dict[str, Dict[str, List[float]]]:
    """
    Creates custom cubic Bézier easing tangents for Lottie keyframes.
    
    Args:
        x1: First control point X (clamped to 0.0 to 1.0)
        y1: First control point Y (typically 0.0 to 1.0, can overshoot)
        x2: Second control point X (clamped to 0.0 to 1.0)
        y2: Second control point Y (typically 0.0 to 1.0, can overshoot)
    """
    cx1 = max(0.0, min(1.0, float(x1)))
    cx2 = max(0.0, min(1.0, float(x2)))
    return {
        "o": {"x": [round(cx1, 4)], "y": [round(float(y1), 4)]},
        "i": {"x": [round(cx2, 4)], "y": [round(float(y2), 4)]},
    }


def _norm_tangent_axis(val: Any, clamp_x: bool = False) -> List[float]:
    """Normalizes scalar or list tangent coordinates, clamping X components to ``[0.0, 1.0]``."""
    items = [float(v) for v in val] if isinstance(val, (list, tuple)) else [float(val)]
    if not items:
        items = [0.0]
    if clamp_x:
        return [round(max(0.0, min(1.0, v)), 4) for v in items]
    return [round(v, 4) for v in items]


def _fit_axis(arr: List[float], dimension: int) -> List[float]:
    """Pads a partial tangent axis with its final value or slices to ``dimension``."""
    if len(arr) >= dimension:
        return arr[:dimension]
    return arr + [arr[-1]] * (dimension - len(arr))


def _copy_tangents(tangents: Dict[str, Dict[str, Any]], dimension: int = 1) -> Dict[str, Dict[str, List[float]]]:
    """Returns a deep-copied Bodymovin easing tangent dictionary optionally matched to ``dimension``."""
    ox = _norm_tangent_axis(tangents["o"]["x"], clamp_x=True)
    oy = _norm_tangent_axis(tangents["o"]["y"], clamp_x=False)
    ix = _norm_tangent_axis(tangents["i"]["x"], clamp_x=True)
    iy = _norm_tangent_axis(tangents["i"]["y"], clamp_x=False)
    if dimension > 1:
        ox = _fit_axis(ox, dimension)
        oy = _fit_axis(oy, dimension)
        ix = _fit_axis(ix, dimension)
        iy = _fit_axis(iy, dimension)
    return {
        "o": {"x": ox, "y": oy},
        "i": {"x": ix, "y": iy},
    }


def resolve_tangents(ease: Union[str, Dict[str, Any]]) -> Dict[str, Dict[str, List[float]]]:
    """Resolves an easing name or dictionary into a fresh copy of valid Lottie tangents."""
    if isinstance(ease, dict) and "o" in ease and "i" in ease:
        return _copy_tangents(ease)
    if isinstance(ease, str):
        # Normalize casing (e.g. "ease_in_out" -> "easeInOut")
        key = ease.strip()
        lower = key.lower().replace("-", "").replace("_", "")
        for k in EASING_TANGENTS:
            if k.lower() == lower:
                return _copy_tangents(EASING_TANGENTS[k])
    return _copy_tangents(EASING_TANGENTS["easeInOut"])


def build_scalar_keyframes(
    keyframes: List[Tuple[float, float]],
    ease: Union[str, Dict[str, Any]] = "easeInOut"
) -> List[Dict[str, Any]]:
    """
    Builds compliant Bodymovin scalar keyframes.
    keyframes: [(frame, value), (frame, value), ...]
    """
    if len(keyframes) < 2:
        return []

    ordered = sorted(keyframes, key=lambda kv: float(kv[0]))
    tangents = resolve_tangents(ease)
    k_list = []
    for i in range(len(ordered) - 1):
        f_cur, val_cur = ordered[i]
        _, val_next = ordered[i + 1]
        copied = _copy_tangents(tangents)
        k_list.append({
            "t": float(f_cur),
            "s": [float(val_cur)],
            "e": [float(val_next)],
            "i": copied["i"],
            "o": copied["o"],
        })
    last_f, last_val = ordered[-1]
    k_list.append({
        "t": float(last_f),
        "s": [float(last_val)],
    })
    return k_list


def _pad_vector(vec: Union[Tuple[float, ...], List[float]], dimension: int, default_z: float) -> List[float]:
    """Pads or truncates a coordinate vector to the target Bodymovin dimension."""
    v = [float(x) for x in vec]
    if len(v) < dimension:
        v.extend([default_z] * (dimension - len(v)))
    return v[:dimension]


def build_vector_keyframes(
    keyframes: List[Tuple[float, Union[Tuple[float, ...], List[float]]]],
    ease: Union[str, Dict[str, Any]] = "easeInOut",
    dimension: int = 2,
    default_z: float = 0.0,
    spatial: bool = False,
) -> List[Dict[str, Any]]:
    """
    Builds compliant Bodymovin multi-dimensional vector keyframes (e.g. 2D/3D points, scale).
    keyframes: [(frame, (x, y)), ...]
    """
    if len(keyframes) < 2:
        return []

    ordered = sorted(keyframes, key=lambda kv: float(kv[0]))
    tangents = resolve_tangents(ease)
    t_dim = 1 if spatial else max(1, int(dimension))
    k_list = []
    for i in range(len(ordered) - 1):
        f_cur, val_cur = ordered[i]
        _, val_next = ordered[i + 1]
        copied = _copy_tangents(tangents, dimension=t_dim)
        k_list.append({
            "t": float(f_cur),
            "s": _pad_vector(val_cur, dimension, default_z),
            "e": _pad_vector(val_next, dimension, default_z),
            "i": copied["i"],
            "o": copied["o"],
        })
    last_f, last_val = ordered[-1]
    k_list.append({
        "t": float(last_f),
        "s": _pad_vector(last_val, dimension, default_z),
    })
    return k_list

