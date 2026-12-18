"""Composite layered atmospheric backdrop combining substrates, grids, lighting, particles, and film grain."""

import math
from typing import Any, Dict, Optional, Tuple, Union
import skia

from engine.core._surface_glow import make_smooth_radial_glow_shader
from engine.core.surface import Surface
from engine.shaders.grain import draw_film_grain
from engine.utils.opts import expose_opts_signature, extract_opts
from ._bg_base import AnimatedBackground, STUDIO_THEMES, _resolve_surface_size
from ._bg_fields import GradientBackground, ParticleField
from ._bg_grid import MathGridBackground
from ._bg_paper import PaperBackground

__all__ = ["LayeredAtmosphere"]

_ATMOS_OPT_DEFAULTS: Dict[str, Any] = {
    "theme": "midnight",
    "substrate": "gradient",          # "gradient" or "paper"
    "paper_preset": "editorial_dark",
    "bg_color": None,
    "focal_color": None,
    "grid": True,
    "grid_style": "lines",            # "lines", "dots", "crosses"
    "grid_cell_size": 64,
    "grid_opacity": 0.24,
    "particles": "dust",              # "dust", "bokeh", "stars", or None/"none"
    "particle_count": 48,
    "particle_speed": 0.14,
    "lighting": True,
    "key_pos": (0.45, 0.38),
    "key_alpha": 0.12,
    "key_color": None,
    "grain_preset": "subtle",         # "deband_only", "subtle", "35mm", "16mm", or None
    "grain_intensity": None,
    "scale": None,
}


class LayeredAtmosphere(AnimatedBackground):
    """
    Studio-grade multi-layer atmospheric stage:
      1. Textured substrate (dithered gradient stage or Blue-Noise paper stock)
      2. Transparent mathematical grid / dot matrix overlay
      3. Parallax ambient dust or soft out-of-focus bokeh particles
      4. Screen-space radial key-light wash
      5. Low-intensity procedural Blue-Noise film grain for zero banding & living static frames
    """

    def __init__(self, width: int = 1920, height: int = 1080, **opts: Any):
        """Constructs stacked background layers using the requested studio theme."""
        st = extract_opts(opts, _ATMOS_OPT_DEFAULTS, "LayeredAtmosphere")
        super().__init__(width, height, st["scale"])
        th = STUDIO_THEMES.get(st["theme"], STUDIO_THEMES["midnight"])
        self.theme_name = st["theme"]

        if str(st["substrate"]).lower() == "paper":
            self.substrate: AnimatedBackground = PaperBackground(
                width=self.width,
                height=self.height,
                preset=st["paper_preset"],
                vignette=True,
                key_light=True,
                live_grain=False,
                scale=self.scale,
            )
            default_line = self.substrate.preset["grid_color"]
        else:
            self.substrate = GradientBackground(
                width=self.width,
                height=self.height,
                mode="spotlight",
                theme=st["theme"],
                color_a=st["focal_color"] or th["focal"],
                color_b=st["bg_color"] or th["bg"],
                vignette=True,
                scale=self.scale,
            )
            default_line = th["primary"]

        self.grid_layer: Optional[MathGridBackground] = None
        if st["grid"]:
            base_op = max(0.02, min(1.0, float(st["grid_opacity"])))
            self.grid_layer = MathGridBackground(
                width=self.width,
                height=self.height,
                style=st["grid_style"],
                theme=st["theme"],
                line_color=default_line,
                cell_size=st["grid_cell_size"],
                minor_opacity=base_op * 0.65,
                major_opacity=base_op,
                transparent=True,
                scale=self.scale,
            )

        self.particle_layer: Optional[ParticleField] = None
        p_style = str(st["particles"]).lower() if st["particles"] else "none"
        if p_style not in ("none", "off", "false"):
            self.particle_layer = ParticleField(
                width=self.width,
                height=self.height,
                style=p_style,
                theme=st["theme"],
                count=int(st["particle_count"]),
                speed=float(st["particle_speed"]),
                transparent=True,
                scale=self.scale,
            )

        self.lighting = bool(st["lighting"])
        self.key_pos = tuple(float(v) for v in st["key_pos"][:2])
        self.key_alpha = max(0.0, float(st["key_alpha"]))
        self.key_color = st["key_color"] or th["accent"]
        self.grain_preset = st["grain_preset"]
        self.grain_intensity = st["grain_intensity"]

        self._key_paint: Optional[skia.Paint] = None
        if self.lighting and self.key_alpha > 0.002:
            kx = self.width * self.key_pos[0]
            ky = self.height * self.key_pos[1]
            kr = math.hypot(self.width, self.height) * 0.55
            _, self._key_paint = make_smooth_radial_glow_shader(
                center=(kx, ky),
                radius=kr,
                color=self.key_color,
                alpha=self.key_alpha,
                falloff="smootherstep",
                n_stops=64,
            )

    expose_opts_signature(__init__, _ATMOS_OPT_DEFAULTS)

    def draw(self, surface: Union[Surface, skia.Canvas], frame: int = 0, time_sec: Optional[float] = None) -> None:
        """Composites substrate, grid, particles, studio lighting wash, and subtle Blue-Noise grain."""
        canvas = getattr(surface, "canvas", surface)
        surf_w, surf_h = _resolve_surface_size(surface, self.width, self.height)

        self.substrate.draw(surface, frame=frame, time_sec=time_sec)
        if self.grid_layer is not None:
            self.grid_layer.draw(surface, frame=frame, time_sec=time_sec)
        if self.particle_layer is not None:
            self.particle_layer.draw(surface, frame=frame, time_sec=time_sec)
        if self._key_paint is not None:
            if surf_w == self.width and surf_h == self.height:
                canvas.drawRect(skia.Rect.MakeWH(float(surf_w), float(surf_h)), self._key_paint)
            else:
                canvas.save()
                canvas.scale(float(surf_w) / float(self.width), float(surf_h) / float(self.height))
                canvas.drawRect(skia.Rect.MakeWH(float(self.width), float(self.height)), self._key_paint)
                canvas.restore()

        gp_norm = str(self.grain_preset).strip().lower() if self.grain_preset is not None else "none"
        should_grain = (self.grain_intensity is not None) or (gp_norm not in ("none", "off", "false", ""))
        if should_grain:
            t_s = float(time_sec) if time_sec is not None else (float(frame) / 30.0)
            draw_film_grain(
                canvas,
                rect=skia.Rect.MakeWH(float(surf_w), float(surf_h)),
                intensity=self.grain_intensity,
                preset=self.grain_preset,
                time_sec=t_s,
                monochrome=True,
            )
