"""
Studio Film-Grade Character Compositor.

Integrates rigged 3D + 2.5D PuppetCharacters seamlessly into cinema-lit scenes
with Rec.709 film saturation/exposure grading, obsidian shadow-toe matching,
directional key/fill rim light-wrap, and grounded lower-stage ambient depth.
Uses SIMD Skia ColorFilters and gradient shaders (zero slow 2D ImageFilter blurs).
"""

from typing import Any, Optional, Tuple
import skia


RGBColor = Tuple[int, int, int]


def _clamp01(val: float) -> float:
    return max(0.0, min(1.0, float(val)))


def _build_film_grade_matrix(
    saturation: float,
    exposure: float,
    ambient_rgb: RGBColor,
    ambient_lift: float,
    tint_rgb: Tuple[float, float, float] = (0.98, 0.99, 1.02),
) -> skia.ColorFilter:
    """Constructs a Rec.709 filmic color-grading matrix with subtle cool shadow-toe matching."""
    s = max(0.0, float(saturation))
    inv_s = 1.0 - s
    rw, gw, bw = 0.2126 * inv_s, 0.7152 * inv_s, 0.0722 * inv_s
    e = max(0.1, float(exposure))
    tr, tg, tb = float(tint_rgb[0]), float(tint_rgb[1]), float(tint_rgb[2])
    lift = _clamp01(ambient_lift)
    off_r = (float(ambient_rgb[0]) / 255.0) * lift
    off_g = (float(ambient_rgb[1]) / 255.0) * lift
    off_b = (float(ambient_rgb[2]) / 255.0) * lift
    return skia.ColorFilters.Matrix([
        (rw + s) * e * tr, gw * e * tr,       bw * e * tr,       0.0, off_r,
        rw * e * tg,       (gw + s) * e * tg, bw * e * tg,       0.0, off_g,
        rw * e * tb,       gw * e * tb,       (bw + s) * e * tb, 0.0, off_b,
        0.0,               0.0,               0.0,               1.0, 0.0,
    ])


def draw_studio_composited_character(
    character: Any,
    surface: Any,
    camera: Any = None,
    *,
    opacity: float = 1.0,
    saturation: float = 0.84,
    exposure: float = 0.92,
    ambient_rgb: RGBColor = (12, 16, 26),
    ambient_lift: float = 0.22,
    key_rim_color: Optional[RGBColor] = (104, 198, 222),
    key_rim_alpha: int = 98,
    key_rim_offset: Tuple[float, float] = (3.4, -0.8),
    fill_rim_color: Optional[RGBColor] = (92, 146, 214),
    fill_rim_alpha: int = 48,
    fill_rim_offset: Tuple[float, float] = (-2.6, -1.2),
    bottom_fade_frac: float = 0.22,
    bottom_fade_alpha: int = 165,
    backdrop_shadow_alpha: int = 105,
    tint_rgb: Tuple[float, float, float] = (0.97, 0.99, 1.03),
) -> None:
    """
    Renders a ``PuppetCharacter`` seamlessly integrated into the active scene lighting.

    Combines Rec.709 filmic saturation/exposure grading, shadow-toe black-point matching,
    directional dual-rim light-wrap matching nearby luminous elements, and a
    grounded lower-stage atmospheric falloff at full multi-worker rendering speed.
    """
    if character is None or not getattr(character, "visible", True):
        return
    char_op = _clamp01(float(getattr(character, "opacity", 255)) / 255.0)
    eff_op = _clamp01(opacity)
    if eff_op <= 0.01 or char_op <= 0.01:
        return
    canvas = getattr(surface, "canvas", None)
    if canvas is None:
        character.draw(surface, camera=camera)
        return

    character.update_pose()
    bx, by, bw, bh = character.get_bounding_box()
    sx0, sy0 = character.resolve_point(bx, by, surface, camera)
    sx1, sy1 = character.resolve_point(bx + bw, by + bh, surface, camera)
    rx0, ry0 = min(sx0, sx1), min(sy0, sy1)
    rx1, ry1 = max(sx0, sx1), max(sy0, sy1)
    cw, ch_px = max(4.0, rx1 - rx0), max(4.0, ry1 - ry0)
    pad = max(24.0, 0.08 * max(cw, ch_px))
    bounds = skia.Rect.MakeLTRB(float(rx0 - pad), float(ry0 - pad), float(rx1 + pad), float(ry1 + pad))

    # 1. Soft radial backdrop depth halo behind torso/head (SIMD radial shader — zero Gaussian stall)
    drop_a = max(0, min(255, int(round(backdrop_shadow_alpha * eff_op * char_op))))
    if drop_a > 2:
        scx, scy = 0.5 * (rx0 + rx1), 0.5 * (ry0 + ry1)
        srx, sry = max(8.0, cw * 0.58), max(8.0, ch_px * 0.54)
        sh_rad = skia.GradientShader.MakeRadial(
            center=skia.Point(0.0, 0.0),
            radius=float(srx),
            colors=[
                skia.ColorSetARGB(drop_a, 4, 6, 12),
                skia.ColorSetARGB(int(drop_a * 0.45), 4, 6, 12),
                skia.ColorSetARGB(0, 4, 6, 12),
            ],
            positions=[0.0, 0.52, 1.0],
        )
        canvas.save()
        canvas.translate(float(scx), float(scy))
        canvas.scale(1.0, float(sry / srx))
        canvas.drawCircle(0.0, 0.0, float(srx), skia.Paint(Shader=sh_rad, AntiAlias=True))
        canvas.restore()

    # 2. Fast Rec.709 color-graded character layer
    grade_cf = _build_film_grade_matrix(saturation, exposure, ambient_rgb, ambient_lift, tint_rgb=tint_rgb)
    layer_paint = skia.Paint(ColorFilter=grade_cf, Alphaf=float(eff_op))
    canvas.saveLayer(bounds, layer_paint)
    try:
        character.draw(surface, camera=camera)

        # 3. Directional grazing key/fill rim wrap & subtle shadow side strictly inside character alpha (kSrcATop)
        kr = key_rim_color or ambient_rgb
        fr = fill_rim_color or ambient_rgb
        k_a = max(0, min(255, int(round(key_rim_alpha * 0.45)))) if key_rim_color else 0
        f_a = max(0, min(255, int(round(fill_rim_alpha * 0.50)))) if fill_rim_color else 0
        kx, ky = float(key_rim_offset[0]), float(key_rim_offset[1])
        fx, fy = float(fill_rim_offset[0]), float(fill_rim_offset[1])
        key_on_left = kx < 0.0
        fill_on_left = fx < 0.0 if abs(fx) > 1e-4 else (not key_on_left)
        p_fill_x = float(rx0 if fill_on_left else rx1)
        p_key_x = float(rx0 if key_on_left else rx1)
        if abs(p_fill_x - p_key_x) < 1e-3:
            p_fill_x = float(rx1 if key_on_left else rx0)
        mid_y = float(0.5 * (ry0 + ry1))
        p_fill_y = mid_y + max(-0.25, min(0.25, fy * 0.08)) * ch_px
        p_key_y = mid_y + max(-0.25, min(0.25, ky * 0.08)) * ch_px
        dir_grad = skia.GradientShader.MakeLinear(
            points=[skia.Point(p_fill_x, p_fill_y), skia.Point(p_key_x, p_key_y)],
            colors=[
                skia.ColorSetARGB(f_a, int(fr[0]), int(fr[1]), int(fr[2])),
                skia.ColorSetARGB(26, int(ambient_rgb[0]), int(ambient_rgb[1]), int(ambient_rgb[2])),
                skia.ColorSetARGB(0, 0, 0, 0),
                skia.ColorSetARGB(int(k_a * 0.35), int(kr[0]), int(kr[1]), int(kr[2])),
                skia.ColorSetARGB(k_a, int(kr[0]), int(kr[1]), int(kr[2])),
            ],
            positions=[0.0, 0.14, 0.54, 0.86, 1.0],
        )
        canvas.drawRect(bounds, skia.Paint(Shader=dir_grad, BlendMode=skia.BlendMode.kSrcATop, AntiAlias=True))

        # Overhead or underlit rim catchlight guided by key_rim_offset[1]
        if key_rim_color is not None and k_a > 2 and abs(ky) > 1e-4:
            if ky < 0.0:
                v_p0, v_p1 = skia.Point(0.0, float(ry0)), skia.Point(0.0, float(ry0 + ch_px * 0.24))
            else:
                v_p0, v_p1 = skia.Point(0.0, float(ry1)), skia.Point(0.0, float(ry1 - ch_px * 0.24))
            top_grad = skia.GradientShader.MakeLinear(
                points=[v_p0, v_p1],
                colors=[
                    skia.ColorSetARGB(int(k_a * 0.48), int(kr[0]), int(kr[1]), int(kr[2])),
                    skia.ColorSetARGB(0, int(kr[0]), int(kr[1]), int(kr[2])),
                ],
                positions=[0.0, 1.0],
            )
            canvas.drawRect(bounds, skia.Paint(Shader=top_grad, BlendMode=skia.BlendMode.kSrcATop, AntiAlias=True))

        # 4. Grounded lower-stage atmospheric vignette blending waist smoothly into dark floor
        if bottom_fade_alpha > 2 and bottom_fade_frac > 0.01:
            y_fade_top = ry1 - ch_px * min(0.45, float(bottom_fade_frac))
            bot_grad = skia.GradientShader.MakeLinear(
                points=[skia.Point(0.0, float(y_fade_top)), skia.Point(0.0, float(ry1 + 4.0))],
                colors=[
                    skia.ColorSetARGB(0, int(ambient_rgb[0]), int(ambient_rgb[1]), int(ambient_rgb[2])),
                    skia.ColorSetARGB(max(0, min(255, int(bottom_fade_alpha))), int(ambient_rgb[0]), int(ambient_rgb[1]), int(ambient_rgb[2])),
                ],
                positions=[0.0, 1.0],
            )
            canvas.drawRect(bounds, skia.Paint(Shader=bot_grad, BlendMode=skia.BlendMode.kSrcATop, AntiAlias=True))
    finally:
        canvas.restore()


__all__ = ["draw_studio_composited_character"]
