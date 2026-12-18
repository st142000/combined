"""
Engine Assets - Option Validation & Picture Caching Helpers
"""

from typing import Any, Callable, Dict, Iterable, Optional, Tuple
import skia

from engine.assets.base import (
    cache_asset_picture,
    get_asset_surface_cache,
)
from engine.core.surface import Surface as Surface
from engine.utils.opts import (
    expose_opts_signature,
    extract_opts,
    mirror_opts_signature,
    split_opts,
)


def split_asset_opts(
    kwargs: Dict[str, Any],
    defaults: Dict[str, Any],
    mobject_keys: Iterable[str] = ("pos", "color", "opacity", "scale", "rotation"),
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """Splits asset-specific keyword defaults from `Node` base kwargs."""
    return split_opts(kwargs, defaults, passthrough_keys=mobject_keys)


def get_or_record_picture(
    cache_key: str,
    width: float,
    height: float,
    draw_fn: Callable[[skia.Canvas], None],
) -> skia.Picture:
    """Returns a cached `skia.Picture`, recording and FIFO-evicting on cache miss."""
    cache = get_asset_surface_cache()
    if cache_key in cache:
        return cache[cache_key]
    recorder = skia.PictureRecorder()
    canvas = recorder.beginRecording(float(width), float(height))
    draw_fn(canvas)
    return cache_asset_picture(cache_key, recorder.finishRecordingAsPicture())


def draw_cached_picture(
    surface: Optional[Surface],
    picture: skia.Picture,
    tx: float,
    ty: float,
    alpha: int = 255,
    rotation: float = 0.0,
    pivot: Optional[Tuple[float, float]] = None,
) -> None:
    """Composites a recorded `skia.Picture` onto `surface` at `(tx, ty)` with optional alpha and rotation."""
    if surface is None or alpha <= 0:
        return
    can = surface.canvas
    can.save()
    if abs(float(rotation)) > 1e-4:
        px, py = pivot if pivot is not None else (float(tx), float(ty))
        can.translate(float(px), float(py))
        can.rotate(float(rotation))
        can.translate(float(tx - px), float(ty - py))
    else:
        can.translate(float(tx), float(ty))
    if alpha < 255:
        can.saveLayerAlpha(picture.cullRect(), max(0, min(255, int(alpha))))
        can.drawPicture(picture)
        can.restore()
    else:
        can.drawPicture(picture)
    can.restore()


__all__ = [
    "draw_cached_picture",
    "expose_opts_signature",
    "extract_opts",
    "get_or_record_picture",
    "mirror_opts_signature",
    "split_asset_opts",
]
