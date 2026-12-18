"""
Shared option validation, color clamping, and bounded caching helpers for `engine.characters`.
"""

import inspect
from typing import Any, Callable, Dict, Tuple


_MAX_CHAR_CACHE_ENTRIES: int = 256


def clamp_u8(val: float) -> int:
    """Clamps a numeric channel value to an 8-bit integer `[0, 255]`."""
    return max(0, min(255, int(round(val))))


def rgb_luminance(col: Tuple[int, ...]) -> float:
    """Computes Rec.601 perceived luminance in `[0.0, 255.0]` for an RGB/RGBA tuple."""
    return 0.299 * col[0] + 0.587 * col[1] + 0.114 * col[2]


def shade_rgb(col: Tuple[int, ...], factor: float, lift: float = 0.0) -> Tuple[int, int, int]:
    """Scales and lifts an RGB tuple linearly within `[0, 255]`."""
    return (
        clamp_u8(col[0] * factor + lift),
        clamp_u8(col[1] * factor + lift),
        clamp_u8(col[2] * factor + lift),
    )


def shade_rgba(col: Tuple[int, ...], factor: float, lift: float = 0.0, alpha: int = 255) -> Tuple[int, int, int, int]:
    """Scales and lifts an RGB tuple linearly within `[0, 255]` and appends an alpha channel."""
    return (*shade_rgb(col, factor, lift), clamp_u8(alpha))


def hoodie_rib_palette(col: Tuple[int, ...]) -> Dict[str, Any]:
    """Returns harmonious luminance-adaptive rib-knit stops, seam, rib stroke, and edge shadow alpha."""
    rgb = (int(col[0]), int(col[1]), int(col[2]))
    lum = rgb_luminance(rgb)
    if lum < 45.0:
        return {
            "stops": (shade_rgb(rgb, 1.0, 10), shade_rgb(rgb, 1.0, 22), shade_rgb(rgb, 1.0, 6)),
            "rib": shade_rgb(rgb, 1.0, -8),
            "seam": shade_rgb(rgb, 1.0, -14),
            "hi": shade_rgb(rgb, 1.0, 28),
            "edge_a": 42,
        }
    if lum > 180.0:
        return {
            "stops": (shade_rgb(rgb, 0.92), shade_rgb(rgb, 0.975), shade_rgb(rgb, 0.90)),
            "rib": shade_rgb(rgb, 0.85),
            "seam": shade_rgb(rgb, 0.74),
            "hi": (255, 255, 255),
            "edge_a": 26,
        }
    return {
        "stops": (shade_rgb(rgb, 0.86), shade_rgb(rgb, 0.96), shade_rgb(rgb, 0.81)),
        "rib": shade_rgb(rgb, 0.72),
        "seam": shade_rgb(rgb, 0.60),
        "hi": shade_rgb(rgb, 1.14, 10),
        "edge_a": 44,
    }


def extract_opts(opts: Dict[str, Any], defaults: Dict[str, Any], fn_name: str) -> Dict[str, Any]:
    """Extracts known optional keyword arguments with defaults and rejects unknown keys."""
    unknown = set(opts) - set(defaults)
    if unknown:
        raise TypeError(f"{fn_name}() got unexpected keyword argument(s): {', '.join(sorted(unknown))}")
    return {key: opts.get(key, default) for key, default in defaults.items()}


def expose_opts_signature(fn: Callable[..., Any], defaults: Dict[str, Any]) -> None:
    """Updates `fn.__signature__` to expose `defaults` as keyword-only parameters."""
    sig = inspect.signature(fn)
    params = [p for p in sig.parameters.values() if p.kind != inspect.Parameter.VAR_KEYWORD]
    existing = {p.name for p in params}
    for key, val in defaults.items():
        if key not in existing:
            params.append(inspect.Parameter(key, inspect.Parameter.KEYWORD_ONLY, default=val))
    fn.__signature__ = sig.replace(parameters=params)


def store_bounded(cache: Dict[Any, Any], key: Any, value: Any, max_entries: int = _MAX_CHAR_CACHE_ENTRIES) -> Any:
    """Stores `value` in `cache` with FIFO eviction at `max_entries`."""
    if len(cache) >= max_entries and key not in cache:
        cache.pop(next(iter(cache)))
    cache[key] = value
    return value


def tank_trim_palette(cid: str, body: Any, fill_rgb: Tuple[int, ...]) -> Tuple[Tuple[int, int, int, int], Tuple[int, int, int, int]]:
    """Returns `(trim_fill, trim_edge)` RGBA colors for sleeveless tank-top collar and armhole binding."""
    if cid == "athlete" or str(body).endswith("STOCKY"):
        return (255, 255, 255, 255), (205, 210, 220, 215)
    if cid == "punk":
        return (255, 92, 168, 255), (175, 38, 105, 225)
    return shade_rgba(fill_rgb, 1.14), shade_rgba(fill_rgb, 0.72, alpha=205)


__all__ = [
    "clamp_u8",
    "expose_opts_signature",
    "extract_opts",
    "hoodie_rib_palette",
    "rgb_luminance",
    "shade_rgb",
    "shade_rgba",
    "store_bounded",
    "tank_trim_palette",
]
