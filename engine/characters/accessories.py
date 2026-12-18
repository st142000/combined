"""
Procedural facial accessories (glasses, aviators, baseball caps, beanies, top hats) for characters.
"""

import math
import skia

from engine.core.surface import Surface
from ._acc_glasses import _build_aviator_lens_path, _draw_glasses, _draw_lens_glass_effect
from ._acc_hats import _draw_baseball_cap, _draw_knit_beanie, _draw_top_hat
from .config import CharacterConfig


def _draw_accessories(
    surface: Surface, cx: float, cy: float, head_w: float, head_h: float, sc: float,
    config: CharacterConfig, opacity: int, back_view: bool = False,
    draw_glasses: bool = True, draw_hat: bool = True, head_yaw: float = 0.0,
    ear_pitch_dy: float = 0.0,
) -> None:
    """Draws glasses and/or hat accessories for a rigged character head with 2.5D yaw parallax."""
    eff_op = max(0, min(255, int(opacity)))
    if eff_op <= 0:
        return
    has_glasses = config.glasses and not back_view and draw_glasses
    has_hat = config.hat and draw_hat
    if not has_glasses and not has_hat:
        return
    yaw = max(-1.0, min(1.0, float(head_yaw)))
    hw, hh = float(head_w * sc), float(head_h * sc)
    if hw <= 0.0 or hh <= 0.0:
        return
    cx_f, cy_f = float(cx), float(cy)

    canvas = getattr(surface, "canvas", surface)
    needs_alpha = eff_op < 255
    if needs_alpha:
        canvas.saveLayerAlpha(skia.Rect(cx_f - hw * 2.2, cy_f - hh * 2.2, cx_f + hw * 2.2, cy_f + hh * 1.8), eff_op)

    if has_glasses:
        # Match cranial brow/eye plane (`z_glasses = 0.325 * hw`) and foreshortening (`cos(yaw * 0.48)`)
        yaw_rad = yaw * 0.48
        gx_shift = (0.325 * hw) * math.sin(yaw_rad)
        g_scale_x = max(0.76, math.cos(yaw_rad))
        canvas.save()
        canvas.translate(cx_f + gx_shift, cy_f)
        canvas.scale(float(g_scale_x), 1.0)
        canvas.translate(-cx_f, -cy_f)
        _draw_glasses(surface, cx_f, cy_f, head_w, head_h, sc, config, head_yaw=yaw, gx_shift=gx_shift, g_scale_x=g_scale_x, ear_pitch_dy=ear_pitch_dy)
        canvas.restore()
    if has_hat:
        hx_shift = yaw * hw * (-0.022 if back_view else 0.022)
        hat_hw = max(2.0, hw * (1.0 - 0.056 * (yaw ** 2)))
        hat_cx = cx_f + hx_shift
        head_top4 = cy_f - hh * 0.5
        hat_drawers = {"top_hat": _draw_top_hat, "cap": _draw_baseball_cap, "beanie": _draw_knit_beanie}
        drawer = hat_drawers.get(config.hat_style)
        if drawer is not None:
            drawer(surface, hat_cx, hat_hw, hh, head_top4, config, back_view=back_view)

    if needs_alpha:
        canvas.restore()


__all__ = [
    "_build_aviator_lens_path",
    "_draw_accessories",
    "_draw_baseball_cap",
    "_draw_knit_beanie",
    "_draw_lens_glass_effect",
    "_draw_top_hat",
]
