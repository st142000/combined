"""
Engine Assets Base Module
Provides foundational classes, bounding geometry specifications,
fillet/bezier algorithms, projection resolution, and caching mechanisms.
"""

from dataclasses import dataclass
import math
from typing import Any, Dict, List, Optional, Tuple

from engine.core.rect import compute_viewport_fit
from engine.core.surface import Surface as Surface
from engine.nodes import Node


_MAX_ASSET_CACHE_ENTRIES: int = 256
_GLOBAL_ASSET_SURFACE_CACHE: Dict[str, Any] = {}


def _is_dummy_camera(camera: Any) -> bool:
    """Returns True if `camera` is a placeholder or identity camera rather than an active viewport camera."""
    if camera is None or camera is False or camera is True:
        return False
    cam_name = camera.__class__.__name__.lower()
    return (
        "dummy" in cam_name
        or cam_name == "identitycamera"
        or getattr(camera, "_is_dummy", False)
        or getattr(camera, "is_dummy", False)
        or (not hasattr(camera, "base_zoom") and not hasattr(camera, "screen_w"))
    )


def _resolve_surface_and_canon_dims(
    surface: Optional[Surface],
    scene: Optional[Any],
) -> Tuple[int, int, float, float]:
    """Resolves render surface pixel dimensions and canonical logical reference dimensions."""
    if surface is not None and hasattr(surface, "get_size"):
        sw, sh = surface.get_size()
    elif scene is not None:
        sw = getattr(scene, "render_width", getattr(scene, "width", 1920))
        sh = getattr(scene, "render_height", getattr(scene, "height", 1080))
    else:
        sw, sh = 1920, 1080

    default_cw = 1080.0 if sh > sw else 1920.0
    default_ch = 1920.0 if sh > sw else 1080.0
    if scene is not None:
        cw = float(getattr(scene, "canonical_logical_w", default_cw))
        ch = float(getattr(scene, "canonical_logical_h", default_ch))
        return sw, sh, cw, ch
    return sw, sh, default_cw, default_ch


def _is_canvas_logical_scaled(surface: Optional[Surface], res_sc: float) -> bool:
    """Returns True if the target canvas already has logical-to-pixel resolution scaling applied."""
    canvas = getattr(surface, "canvas", None) if surface is not None else None
    is_logical = bool(
        (surface is not None and getattr(surface, "_is_logical_scaled", False))
        or (canvas is not None and getattr(canvas, "_is_logical_scaled", False))
    )
    if not is_logical and canvas is not None and hasattr(canvas, "getTotalMatrix") and abs(res_sc - 1.0) > 1e-4:
        mat = canvas.getTotalMatrix()
        if abs(mat.getScaleX() - res_sc) < 1e-3 and abs(mat.getScaleY() - res_sc) < 1e-3:
            is_logical = True
    return is_logical


def resolve_asset_space(
    x: float,
    y: float,
    scale: float = 1.0,
    surface: Optional[Surface] = None,
    camera: Optional[Any] = None,
    scene: Optional[Any] = None,
) -> Tuple[Optional[Surface], float, float, float, float, bool]:
    """
    Unified projection & resolution-scaling helper for procedural asset drawers.

    Returns `(surface, sx, sy, eff_scale, res_scale, is_screen_direct)`.
    """
    if surface is None and scene is not None:
        surface = getattr(scene, "screen", None)
    if camera is None and scene is not None:
        camera = getattr(scene, "camera", None)
    if scene is None and surface is not None:
        scene = getattr(surface, "scene", None)

    sw, sh, canon_w, canon_h = _resolve_surface_and_canon_dims(surface, scene)
    res_sc, vx, vy, _, _ = compute_viewport_fit(float(sw), float(sh), canon_w, canon_h)
    is_logical = _is_canvas_logical_scaled(surface, res_sc)
    eff_res_sc = 1.0 if is_logical else res_sc
    eff_vx = 0.0 if is_logical else vx
    eff_vy = 0.0 if is_logical else vy

    is_screen = (
        camera is False
        or bool(getattr(x, "_is_screen_space", False))
        or bool(getattr(y, "_is_screen_space", False))
    )
    if is_screen:
        return surface, float(x), float(y), float(scale) * eff_res_sc, eff_res_sc, True

    if camera is not None and camera is not True and hasattr(camera, "transform") and not _is_dummy_camera(camera):
        sx, sy = camera.transform(float(x), float(y))
        cam_zoom = float(getattr(camera, "zoom", 1.0))
        return surface, float(sx), float(sy), float(scale) * cam_zoom, eff_res_sc, False

    return (
        surface,
        eff_vx + float(x) * eff_res_sc,
        eff_vy + float(y) * eff_res_sc,
        float(scale) * eff_res_sc,
        eff_res_sc,
        False,
    )


def ensure_straight_alpha(surf: Optional[Surface]) -> Optional[Surface]:
    """Identity helper retained for API parity; Skia surfaces store straight alpha natively."""
    return surf


@dataclass
class AssetBounds:
    """Physical bounding box specifications for scene layout positioning and selection gizmos."""

    size: Tuple[float, float]
    offset: Tuple[float, float] = (0.0, 0.0)
    anchor: str = "center"
    description: str = ""

    def to_dict(self) -> Dict[str, Any]:
        """Serializes bounding metadata to a plain dictionary."""
        return {
            "size": self.size,
            "offset": self.offset,
            "anchor": self.anchor,
            "description": self.description,
        }


def fillet_polyline(points: List[Tuple[float, float]], radii_dict: Dict[int, float]) -> List[Tuple[float, float]]:
    """Subdivides sharp polyline corners into smooth arc fillets using quadratic Bezier curves."""
    n = len(points)
    if n < 3:
        return list(points)

    out_pts: List[Tuple[float, float]] = []
    for i in range(n):
        p_prev, p_curr, p_next = points[(i - 1) % n], points[i], points[(i + 1) % n]
        r = radii_dict.get(i, 0.0)
        if r <= 0.1:
            out_pts.append(p_curr)
            continue

        v1 = (p_prev[0] - p_curr[0], p_prev[1] - p_curr[1])
        v2 = (p_next[0] - p_curr[0], p_next[1] - p_curr[1])
        len1, len2 = math.hypot(*v1), math.hypot(*v2)
        if len1 < 1e-4 or len2 < 1e-4:
            out_pts.append(p_curr)
            continue

        r_actual = min(r, min(len1, len2) * 0.45)
        start_pt = (p_curr[0] + (v1[0] / len1) * r_actual, p_curr[1] + (v1[1] / len1) * r_actual)
        end_pt = (p_curr[0] + (v2[0] / len2) * r_actual, p_curr[1] + (v2[1] / len2) * r_actual)

        steps = max(16, min(64, int(r_actual * 1.5)))
        for t_i in range(steps + 1):
            t = t_i / float(steps)
            bx = (1.0 - t) ** 2 * start_pt[0] + 2.0 * (1.0 - t) * t * p_curr[0] + (t ** 2) * end_pt[0]
            by = (1.0 - t) ** 2 * start_pt[1] + 2.0 * (1.0 - t) * t * p_curr[1] + (t ** 2) * end_pt[1]
            out_pts.append((bx, by))
    return out_pts


class AssetBase(Node):
    """Abstract base class for all engine visual assets."""

    def __init__(
        self,
        x: float = 0.0,
        y: float = 0.0,
        scale: float = 1.0,
        opacity: int = 255,
        color: Tuple[int, int, int] = (255, 255, 255),
        **kwargs,
    ):
        """Initialize instance state."""
        super().__init__(x=x, y=y, color=color, opacity=opacity, scale=scale, **kwargs)

    def get_bounds(self) -> AssetBounds:
        """Returns the logical bounding box specifications for this asset."""
        return AssetBounds(size=(100.0, 100.0), offset=(0.0, 0.0), anchor="center")

    def get_width(self) -> float:
        """Returns effective logical width scaled by self.scale."""
        return self.get_bounds().size[0] * self.scale

    def get_height(self) -> float:
        """Returns effective logical height scaled by self.scale."""
        return self.get_bounds().size[1] * self.scale


def get_asset_surface_cache() -> Dict[str, Any]:
    """Returns the shared global cache dictionary for pre-rendered asset visuals."""
    return _GLOBAL_ASSET_SURFACE_CACHE


def cache_asset_picture(cache_key: str, picture: Any) -> Any:
    """Stores a pre-recorded asset picture with FIFO eviction at `_MAX_ASSET_CACHE_ENTRIES`."""
    if len(_GLOBAL_ASSET_SURFACE_CACHE) >= _MAX_ASSET_CACHE_ENTRIES and cache_key not in _GLOBAL_ASSET_SURFACE_CACHE:
        _GLOBAL_ASSET_SURFACE_CACHE.pop(next(iter(_GLOBAL_ASSET_SURFACE_CACHE)))
    _GLOBAL_ASSET_SURFACE_CACHE[cache_key] = picture
    return picture


def clear_all_asset_caches() -> None:
    """Clears all pre-rendered asset surfaces across all modules."""
    _GLOBAL_ASSET_SURFACE_CACHE.clear()


__all__ = [
    "AssetBase",
    "AssetBounds",
    "cache_asset_picture",
    "clear_all_asset_caches",
    "ensure_straight_alpha",
    "fillet_polyline",
    "get_asset_surface_cache",
    "resolve_asset_space",
]
