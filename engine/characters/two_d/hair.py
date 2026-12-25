"""
Procedural vector hair renderers for rigged 2D characters.
Facade re-exporting front, back, spiky/mohawk, and cache helpers.
"""

import skia

from engine.core.surface import Surface
from ._hair_back import (
    _build_back_cranium,
    _build_long_hair_back_polygon,
    _draw_bun_back_view,
    _draw_hair_back_drape,
    _draw_hair_back_view,
    _draw_head_mask,
)
from ._hair_front import (
    _draw_hair_front_view,
    _get_hair_front_path,
    _get_hair_shades,
    _get_hat_hair_cutout_paths,
)
from ._hair_spikes import (
    SPIKY_TUFTS,
    _draw_mohawk_back_view,
    _draw_mohawk_spikes,
    _draw_spiky_back_view,
)
from ..config import CharacterConfig
from ..types import HairStyle


def _draw_hair(
    surface: Surface, cx: float, cy: float, head_w: float, head_h: float, sc: float,
    config: CharacterConfig, opacity: int, back_view: bool = False, head_yaw: float = 0.0,
) -> None:
    """Draws front or back hair over the head silhouette with optional hat cutouts and 2.5D yaw parallax."""
    eff_op = max(0, min(255, int(opacity)))
    if config.hair_style == HairStyle.BALD or eff_op <= 0:
        return
    yaw = max(-1.0, min(1.0, float(head_yaw)))
    hw, hh = float(head_w * sc), float(head_h * sc)
    if hw <= 0.0 or hh <= 0.0:
        return
    # Pass true head center `cx` and un-foreshortened `hw` to front hair so `_get_hair_front_path` handles 3D yaw cleanly
    parallax_shift = yaw * hw * (-0.022 if back_view else 0.0)
    icx, icy = float(cx) + parallax_shift, float(cy)
    hw_yaw = max(2.0, hw * (1.0 - 0.056 * (yaw ** 2))) if back_view else hw

    head_top4 = icy - hh * 0.5
    hair_rgb = config.get_hair_rgb()
    hc = (*hair_rgb, 255)
    canvas = getattr(surface, "canvas", surface)
    canvas.save()

    if config.hat:
        hat_icx = float(cx) + yaw * hw * (-0.022 if back_view else 0.022)
        hat_hw = max(2.0, hw * (1.0 - 0.056 * (yaw ** 2)))
        p_sky, clear_rect = _get_hat_hair_cutout_paths(
            hat_icx, hat_hw, hh, head_top4,
            config.hat_style, back_view, config.hair_style,
        )
        if p_sky:
            canvas.clipPath(p_sky, skia.ClipOp.kDifference, doAntiAlias=True)
        if clear_rect:
            canvas.clipRect(clear_rect, skia.ClipOp.kDifference, doAntiAlias=True)

    needs_alpha = eff_op < 255
    if needs_alpha:
        canvas.saveLayerAlpha(skia.Rect(float(icx - hw * 2.5), float(head_top4 - hh * 1.2), float(icx + hw * 2.5), float(icy + hh * 3.5)), eff_op)

    if back_view:
        _draw_hair_back_view(surface, icx, hw_yaw, hh, head_top4, config, hair_rgb, hc, head_yaw=yaw)
    elif not getattr(config, "suppress_base_hair", False):
        _draw_hair_front_view(surface, icx, hw_yaw, hh, head_top4, config, hair_rgb, head_yaw=yaw)

    if needs_alpha:
        canvas.restore()
    canvas.restore()


__all__ = [
    "SPIKY_TUFTS",
    "_build_back_cranium",
    "_build_long_hair_back_polygon",
    "_draw_bun_back_view",
    "_draw_hair",
    "_draw_hair_back_drape",
    "_draw_hair_back_view",
    "_draw_hair_front_view",
    "_draw_head_mask",
    "_draw_mohawk_back_view",
    "_draw_mohawk_spikes",
    "_draw_spiky_back_view",
    "_get_hair_front_path",
    "_get_hair_shades",
    "_get_hat_hair_cutout_paths",
]
