"""Tactile archival paper and newsprint background presets and baker."""

import math
from typing import Any, Dict, List, Optional
import numpy as np
import skia

from ._bg_base import AnimatedBackground, _resolve_surface_size
from engine.shaders.grain import draw_film_grain, generate_blue_noise_matrix

__all__ = ["PAPER_PRESETS", "PaperBackground"]

PAPER_PRESETS: Dict[str, Dict[str, Any]] = {
    "newsprint": {
        "base": (246, 243, 235),
        "vignette": (40, 35, 30),
        "fiber_alpha": 0.04,
        "grid_color": (160, 155, 145),
    },
    "parchment": {
        "base": (240, 234, 218),
        "vignette": (50, 42, 32),
        "fiber_alpha": 0.06,
        "grid_color": (150, 140, 125),
    },
    "editorial_dark": {
        "base": (18, 22, 30),
        "vignette": (4, 6, 10),
        "fiber_alpha": 0.05,
        "grid_color": (50, 65, 85),
    },
    "clean_cream": {
        "base": (252, 250, 245),
        "vignette": (30, 30, 30),
        "fiber_alpha": 0.03,
        "grid_color": (180, 175, 170),
    },
}


class PaperBackground(AnimatedBackground):
    """Tactile, archival paper & newsprint background for investigative visual journalism."""

    def __init__(
        self,
        width: int = 1920,
        height: int = 1080,
        preset: str = "newsprint",
        vignette: bool = True,
        vignette_intensity: float = 0.22,
        crosshairs: bool = True,
        dot_grid: bool = False,
        key_light: bool = True,
        live_grain: bool = False,
        grain_intensity: float = 0.010,
        scale: Optional[float] = None,
    ):
        """Pre-bakes archival paper tone, Blue-Noise fiber grain, studio key light, and registration marks."""
        super().__init__(width, height, scale=scale)
        self.preset_name = preset.lower()
        self.preset = PAPER_PRESETS.get(self.preset_name, PAPER_PRESETS["newsprint"])
        self.vignette = vignette
        self.vignette_intensity = max(0.0, min(1.0, float(vignette_intensity)))
        self.crosshairs = crosshairs
        self.dot_grid = dot_grid
        self.key_light = bool(key_light)
        self.live_grain = bool(live_grain)
        self.grain_intensity = max(0.0, float(grain_intensity))
        self._backdrop_img: Optional[skia.Image] = None
        self._bake()

    def _draw_paper_grain_and_vignette(self, bake_surf: skia.Surface, w: float, h: float) -> None:
        """Applies soft studio key wash, corner vignette, and tiled Blue-Noise + fiber texture."""
        bake_canvas = bake_surf.getCanvas()
        if self.key_light:
            base_c = self.preset["base"]
            is_dark = (base_c[0] + base_c[1] + base_c[2]) < 380
            spot_c = (
                (min(255, base_c[0] + 22), min(255, base_c[1] + 26), min(255, base_c[2] + 34))
                if is_dark
                else (min(255, base_c[0] + 8), min(255, base_c[1] + 7), min(255, base_c[2] + 5))
            )
            key_sh = skia.GradientShader.MakeRadial(
                skia.Point(w * 0.38, h * 0.34),
                math.hypot(w, h) * 0.68,
                [skia.ColorSetARGB(165 if is_dark else 190, *spot_c), skia.ColorSetARGB(0, *spot_c)],
            )
            bake_canvas.drawPaint(skia.Paint(Shader=key_sh, AntiAlias=True))

        if self.vignette and self.vignette_intensity > 0.01:
            vig_col = self.preset["vignette"]
            shader = skia.GradientShader.MakeRadial(
                skia.Point(w * 0.5, h * 0.5), math.hypot(w, h) * 0.65,
                [skia.ColorSetARGB(0, *vig_col), skia.ColorSetARGB(int(self.vignette_intensity * 255.0), *vig_col)],
            )
            bake_canvas.drawPaint(skia.Paint(Shader=shader, AntiAlias=True, BlendMode=skia.BlendMode.kMultiply))

        fiber_a = self.preset.get("fiber_alpha", 0.04)
        if fiber_a > 0.0:
            raw_snap = bake_surf.makeImageSnapshot()
            arr = np.array(raw_snap, copy=True)
            ih, iw = arr.shape[0], arr.shape[1]
            # Deterministic periodic Blue-Noise micro-grain + subtle woven paper fiber modulation
            bn = generate_blue_noise_matrix(size=128, seed=107)
            tiled_bn = np.tile(bn, (math.ceil(ih / 128), math.ceil(iw / 128)))[:ih, :iw]
            yy, xx = np.mgrid[0:ih, 0:iw]
            fiber_wave = 0.25 * (np.sin((xx + yy) * 0.45) * 0.5 + np.cos((xx - yy) * 0.38) * 0.5)
            delta = (tiled_bn * 0.85 + fiber_wave * 0.15)[:, :, None] * (fiber_a * 165.0)
            arr[:, :, :3] = np.clip(arr[:, :, :3].astype(np.float32) + delta, 0, 255).astype(np.uint8)
            bake_canvas.drawImage(skia.Image.fromarray(arr, raw_snap.colorType()), 0.0, 0.0)

    def _draw_registration_marks(self, bake_canvas: skia.Canvas, w: float, h: float) -> None:
        """Draws archival corner registration crosshairs and optional dot matrix."""
        gc = self.preset["grid_color"]
        if self.crosshairs:
            p_cross = skia.Paint(Color=skia.ColorSetARGB(110, *gc), StrokeWidth=1.0, AntiAlias=True)
            margin, arm = 48.0 * self.scale, 8.0 * self.scale
            for px, py in ((margin, margin), (w - margin, margin), (margin, h - margin), (w - margin, h - margin)):
                bake_canvas.drawLine(px - arm, py, px + arm, py, p_cross)
                bake_canvas.drawLine(px, py - arm, px, py + arm, p_cross)

        if self.dot_grid:
            p_dot = skia.Paint(
                Color=skia.ColorSetARGB(75, *gc), AntiAlias=True,
                StrokeWidth=2.0 * self.scale, StrokeCap=skia.Paint.kRound_Cap,
            )
            step = 60.0 * self.scale
            dots: List[skia.Point] = []
            x = step
            while x < w:
                y = step
                while y < h:
                    dots.append(skia.Point(x, y))
                    y += step
                x += step
            if dots:
                bake_canvas.drawPoints(skia.Canvas.kPoints_PointMode, dots, p_dot)

    def _bake(self) -> None:
        """Compiles static paper image snapshot."""
        w, h = float(self.width), float(self.height)
        bake_surf = skia.Surface(int(round(w)), int(round(h)))
        bake_surf.getCanvas().drawColor(skia.ColorSetARGB(255, *self.preset["base"]))
        self._draw_paper_grain_and_vignette(bake_surf, w, h)
        self._draw_registration_marks(bake_surf.getCanvas(), w, h)
        self._backdrop_img = bake_surf.makeImageSnapshot()

    def draw(self, surface: Any, frame: int = 0, time_sec: Optional[float] = None) -> None:
        """Blits the pre-baked paper snapshot onto ``surface`` with optional subtle live grain."""
        canvas = getattr(surface, "canvas", surface)
        surf_w, surf_h = _resolve_surface_size(surface, self.width, self.height)
        if self._backdrop_img is None:
            self._bake()
        if surf_w == self._backdrop_img.width() and surf_h == self._backdrop_img.height():
            canvas.drawImage(self._backdrop_img, 0.0, 0.0)
        else:
            canvas.drawImageRect(
                self._backdrop_img,
                skia.Rect.MakeWH(float(surf_w), float(surf_h)),
                skia.SamplingOptions(skia.FilterMode.kLinear),
            )
        if self.live_grain and self.grain_intensity > 0.0001:
            t_s = float(time_sec) if time_sec is not None else (float(frame) / 30.0)
            draw_film_grain(
                canvas,
                rect=skia.Rect.MakeWH(float(surf_w), float(surf_h)),
                intensity=self.grain_intensity,
                time_sec=t_s,
                monochrome=True,
            )
