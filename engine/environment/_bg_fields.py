"""Gradient, neural synaptic flow, particle field, and starfield animated backgrounds."""

import math
import random
from typing import Any, Dict, List, Optional, Tuple, Union
import skia

from engine.core.surface import Surface
from engine.shaders.grain import draw_film_grain
from engine.utils.opts import expose_opts_signature, extract_opts
from ._bg_base import AnimatedBackground, STUDIO_THEMES, _bake_dithered_backdrop, _resolve_surface_size

__all__ = [
    "GradientBackground",
    "NeuralNetworkBackground",
    "ParticleField",
    "StarField",
]

_GRADIENT_OPT_DEFAULTS: Dict[str, Any] = {
    "mode": "spotlight",
    "theme": "midnight",
    "color_a": None,
    "color_b": None,
    "center": (0.5, 0.45),
    "radius": 0.65,
    "direction": "vertical",
    "pulse_speed": 0.02,
    "pulse_amount": 0.04,
    "vignette": True,
    "vignette_amount": 0.35,
    "hue_shift": False,
    "cycle_speed": 600,
    "aurora_blooms": None,
    "grain_alpha": 0.0,
    "scale": None,
}

_NEURAL_OPT_DEFAULTS: Dict[str, Any] = {
    "layer_sizes": None,
    "theme": "midnight",
    "bg_color": None,
    "node_color": None,
    "edge_color": None,
    "pulse_color": None,
    "node_radius": 3.2,
    "edge_width": 0.85,
    "edge_opacity": 0.22,
    "node_opacity": 0.45,
    "pulse_radius": 2.2,
    "pulse_speed": 0.006,
    "pulse_density": 0.45,
    "center_clearance": 0.35,
    "count": None,
    "flow_speed": 0.55,
    "transparent": False,
    "scale": None,
}

_PARTICLE_OPT_DEFAULTS: Dict[str, Any] = {
    "style": "dust",
    "theme": "midnight",
    "colors": None,
    "bg_color": None,
    "count": 70,
    "speed": 0.15,
    "max_radius": None,
    "opacity_multiplier": 1.0,
    "center_clearance": 0.25,
    "transparent": False,
    "scale": None,
}


class GradientBackground(AnimatedBackground):
    """Studio presentation backdrop with dithered stage lighting and subtle breathing."""

    def __init__(self, width: int, height: int, **opts: Any):
        """Pre-bakes gradient lighting stage and optional perimeter lens vignette."""
        st = extract_opts(opts, _GRADIENT_OPT_DEFAULTS, "GradientBackground")
        super().__init__(width, height, st["scale"])
        th = STUDIO_THEMES.get(st["theme"], STUDIO_THEMES["midnight"])
        self.mode = st["mode"].lower()
        self.color_a = st["color_a"] or th["focal"]
        self.color_b = st["color_b"] or th["bg"]
        self.center, self.radius = st["center"], st["radius"]
        self.direction = st["direction"]
        self.pulse_speed, self.pulse_amount = st["pulse_speed"], st["pulse_amount"]
        self.has_vignette, self.vignette_amount = st["vignette"], st["vignette_amount"]
        self.hue_shift, self.cycle_speed = st["hue_shift"], st["cycle_speed"]

        c_core = skia.ColorSetARGB(255, *self.color_a)
        c_edge = skia.ColorSetARGB(255, *self.color_b)
        if self.mode == "aurora_mesh":
            shader = skia.GradientShader.MakeLinear(
                [skia.Point(0.0, 0.0), skia.Point(float(self.width), float(self.height))],
                [c_edge, c_core],
                [0.0, 1.0],
            )
        elif self.mode == "spotlight":
            shader = skia.GradientShader.MakeRadial(
                skia.Point(float(self.width * self.center[0]), float(self.height * self.center[1])),
                float(math.hypot(self.width, self.height) * self.radius),
                [c_core, c_edge], [0.0, 1.0], skia.TileMode.kClamp,
            )
        elif self.mode == "horizon" or self.direction == "vertical":
            shader = skia.GradientShader.MakeLinear([skia.Point(0.0, 0.0), skia.Point(0.0, float(self.height))], [c_edge, c_core], [0.0, 1.0])
        else:
            shader = skia.GradientShader.MakeLinear([skia.Point(0.0, 0.0), skia.Point(float(self.width), 0.0)], [c_edge, c_core], [0.0, 1.0])

        self._base_paint = skia.Paint(Shader=shader)
        self._tint_paint = skia.Paint(BlendMode=skia.BlendMode.kPlus)
        self._hue_paint = skia.Paint()
        self._vignette_paint = None
        if self.has_vignette:
            v_shader = skia.GradientShader.MakeRadial(
                skia.Point(self.width * 0.5, self.height * 0.5),
                float(math.hypot(self.width * 0.5, self.height * 0.5)),
                [skia.ColorSetARGB(0, 0, 0, 0), skia.ColorSetARGB(int(255.0 * self.vignette_amount), 0, 0, 0)],
                [0.45, 1.0], skia.TileMode.kClamp,
            )
            self._vignette_paint = skia.Paint(Shader=v_shader)

        baked_surf = _bake_dithered_backdrop(
            width=int(round(self.width)), height=int(round(self.height)),
            base_paint=self._base_paint, vignette_paint=None if self.mode == "aurora_mesh" else self._vignette_paint, dither=True,
        )
        b_cvs = baked_surf.getCanvas()
        if self.mode == "aurora_mesh":
            blooms = st["aurora_blooms"]
            if blooms is None:
                blooms = (
                    ((0.16, 0.22), th["focal"], 0.62, 0.36),
                    ((0.84, 0.78), th["accent"], 0.58, 0.20),
                    ((0.76, 0.16), th["primary"], 0.50, 0.16),
                )
            diag_dim = float(math.hypot(self.width, self.height))
            full_rect = skia.Rect.MakeWH(float(self.width), float(self.height))
            for (nx, ny), col, rad_ratio, alpha in blooms:
                a_i = max(0, min(255, int(round(float(alpha) * 255.0))))
                if a_i <= 1:
                    continue
                bx = float(self.width) * float(nx)
                by = float(self.height) * float(ny)
                br = max(16.0, diag_dim * float(rad_ratio))
                cr, cg, cb = int(col[0]), int(col[1]), int(col[2])
                bp = skia.Paint(BlendMode=skia.BlendMode.kScreen, AntiAlias=True)
                bp.setShader(skia.GradientShader.MakeRadial(
                    skia.Point(bx, by),
                    br,
                    [skia.ColorSetARGB(a_i, cr, cg, cb), skia.ColorSetARGB(0, cr, cg, cb)],
                    [0.0, 1.0],
                    skia.TileMode.kClamp,
                ))
                b_cvs.drawRect(full_rect, bp)
            if self._vignette_paint is not None:
                b_cvs.drawRect(full_rect, self._vignette_paint)
        grain_a = float(st["grain_alpha"])
        if grain_a > 0.002:
            draw_film_grain(
                b_cvs,
                rect=skia.Rect.MakeWH(float(self.width), float(self.height)),
                intensity=grain_a * 0.5,
                blend_mode=skia.BlendMode.kSoftLight,
            )
        self._backdrop_img = baked_surf.makeImageSnapshot()

    expose_opts_signature(__init__, _GRADIENT_OPT_DEFAULTS)

    def draw(self, surface: Union[Surface, skia.Canvas], frame: int = 0, time_sec: Optional[float] = None) -> None:
        """Blits pre-baked dithered gradient backdrop and subtle ambient pulse / hue cycling."""
        canvas = getattr(surface, "canvas", surface)
        surf_w, surf_h = _resolve_surface_size(surface, self.width, self.height)
        eff_frame = float(time_sec) * 60.0 if time_sec is not None else float(frame)

        blit_paint: Optional[skia.Paint] = None
        if self.hue_shift:
            angle = (eff_frame / max(1.0, float(self.cycle_speed))) * math.tau
            c_h, s_h = math.cos(angle), math.sin(angle)
            one_third = 1.0 / 3.0
            s_term = s_h / math.sqrt(3.0)
            diag = one_third + (2.0 / 3.0) * c_h
            hi = one_third * (1.0 - c_h) - s_term
            lo = one_third * (1.0 - c_h) + s_term
            hue_mat = [
                diag, hi, lo, 0.0, 0.0,
                lo, diag, hi, 0.0, 0.0,
                hi, lo, diag, 0.0, 0.0,
                0.0, 0.0, 0.0, 1.0, 0.0,
            ]
            self._hue_paint.setColorFilter(skia.ColorFilters.Matrix(hue_mat))
            blit_paint = self._hue_paint

        if surf_w == self._backdrop_img.width() and surf_h == self._backdrop_img.height():
            canvas.drawImage(self._backdrop_img, 0.0, 0.0, paint=blit_paint)
        else:
            canvas.drawImageRect(
                self._backdrop_img,
                skia.Rect.MakeWH(float(surf_w), float(surf_h)),
                skia.SamplingOptions(skia.FilterMode.kLinear),
                paint=blit_paint,
            )

        if self.pulse_speed > 0.0:
            blend = (math.sin(eff_frame * self.pulse_speed) + 1.0) * 0.5
            tr = max(0, min(255, int(self.color_a[0] * blend * self.pulse_amount)))
            tg = max(0, min(255, int(self.color_a[1] * blend * self.pulse_amount)))
            tb = max(0, min(255, int(self.color_a[2] * blend * self.pulse_amount)))
            if tr or tg or tb:
                self._tint_paint.setColor(skia.ColorSetARGB(255, tr, tg, tb))
                canvas.drawPaint(self._tint_paint)


def _stage_clearance_factor(px: float, py: float, cx: float, cy: float, r_screen: float, clearance: float) -> float:
    """Computes smoothstep center attenuation factor keeping central subjects readable."""
    if clearance <= 0.0:
        return 1.0
    clamped = min(1.0, math.hypot(px - cx, py - cy) / (r_screen * clearance))
    return 0.20 + 0.80 * (clamped * clamped * (3.0 - 2.0 * clamped))


class NeuralNetworkBackground(AnimatedBackground):
    """Fluid synaptic/quantum flow field with parallax depth and pre-baked halo stamps."""

    def __init__(self, width: int, height: int, **opts: Any):
        """Initializes particle streamlines and bakes glowing halo sprite stamps."""
        st = extract_opts(opts, _NEURAL_OPT_DEFAULTS, "NeuralNetworkBackground")
        super().__init__(width, height, st["scale"])
        th = STUDIO_THEMES.get(st["theme"], STUDIO_THEMES["midnight"])
        self.bg_color = None if st["transparent"] else (st["bg_color"] or th["bg"])
        self.node_color = st["node_color"] or th["primary"]
        self.pulse_color = st["pulse_color"] or th["accent"]
        self.secondary_color = st["edge_color"] or th["secondary"]
        self.node_radius = max(1.5, st["node_radius"] * self.scale)
        self.node_opacity = max(0.1, min(1.0, st["node_opacity"]))
        self.center_clearance = max(0.0, min(0.9, st["center_clearance"]))
        self.flow_speed = st["flow_speed"]

        self.cx_mid, self.cy_mid = self.width * 0.5, self.height * 0.5
        self.r_screen = math.hypot(self.cx_mid, self.cy_mid)
        count, layers = st["count"], st["layer_sizes"]
        n_dots = max(30, count) if count is not None else (max(80, sum(layers) * 2) if layers else 85)
        self.dots = self._init_flow_dots(n_dots)
        self._bake_halo_stamp()

    expose_opts_signature(__init__, _NEURAL_OPT_DEFAULTS)

    def _init_flow_dots(self, n_dots: int) -> List[Dict[str, Any]]:
        """Generates deterministic flow-field dots with depth parallax and wave motion."""
        rng = random.Random(42)
        dots = []
        for _ in range(n_dots):
            z = rng.uniform(0.35, 1.25)
            rv = rng.random()
            color = self.pulse_color if rv < 0.55 else (self.node_color if rv < 0.88 else (220, 240, 255))
            dots.append({
                "x0": rng.uniform(0.0, float(self.width)),
                "y0": rng.uniform(0.0, float(self.height)),
                "z": z,
                "vx": -self.flow_speed * (0.50 + 0.75 * z) * self.scale,
                "vy": rng.uniform(-0.06, 0.06) * self.scale,
                "wave_amp": rng.uniform(14.0, 32.0) * z * self.scale,
                "wave_freq_x": rng.uniform(0.002, 0.0045),
                "wave_freq_t": rng.uniform(0.012, 0.028),
                "phase": rng.uniform(0.0, 2.0 * math.pi),
                "twinkle_f": rng.uniform(0.02, 0.045),
                "twinkle_p": rng.uniform(0.0, 2.0 * math.pi),
                "r": max(1.2, self.node_radius * (0.55 + 0.55 * z)),
                "color": color,
            })
        return dots

    def _bake_halo_stamp(self) -> None:
        """Pre-bakes additive glow stamp and master paints for zero per-frame allocation."""
        halo_r = self.node_radius * 4.2
        self._halo_dim = int(math.ceil(halo_r * 2.0)) + 2
        self._halo_half = self._halo_dim / 2.0
        h_surf = skia.Surface(self._halo_dim, self._halo_dim)
        sh = skia.GradientShader.MakeRadial(
            skia.Point(self._halo_half, self._halo_half), halo_r,
            [skia.ColorSetARGB(255, *self.pulse_color), skia.ColorSetARGB(0, *self.pulse_color)],
        )
        h_surf.getCanvas().drawCircle(self._halo_half, self._halo_half, halo_r, skia.Paint(Shader=sh))
        self._halo_img = h_surf.makeImageSnapshot()
        self._p_aura = skia.Paint(BlendMode=skia.BlendMode.kPlus)
        self._p_core = skia.Paint(AntiAlias=True, Style=skia.Paint.kFill_Style)
        self._p_spec = skia.Paint(AntiAlias=True, Style=skia.Paint.kFill_Style)

    def _get_clearance_factor(self, px: float, py: float) -> float:
        """Returns smoothstep stage clearance multiplier at ``(px, py)``."""
        return _stage_clearance_factor(px, py, self.cx_mid, self.cy_mid, self.r_screen, self.center_clearance)

    def draw(self, surface: Union[Surface, skia.Canvas], frame: int = 0, time_sec: Optional[float] = None) -> None:
        """Draws flowing parallax synaptic dots onto ``surface``."""
        canvas = getattr(surface, "canvas", surface)
        surf_w, surf_h = _resolve_surface_size(surface, self.width, self.height)
        if self.bg_color is not None:
            canvas.drawColor(skia.ColorSetARGB(255, *self.bg_color))
        eff_frame = float(time_sec) * 60.0 if time_sec is not None else float(frame)
        scaled = (surf_w != self.width or surf_h != self.height)
        if scaled:
            canvas.save()
            canvas.scale(float(surf_w) / float(self.width), float(surf_h) / float(self.height))
        span_w, span_h = self.width + 120.0, self.height + 120.0
        for d in self.dots:
            px = ((d["x0"] + d["vx"] * eff_frame + 60.0) % span_w) - 60.0
            wave = math.sin(px * d["wave_freq_x"] + eff_frame * d["wave_freq_t"] + d["phase"]) * d["wave_amp"]
            py = ((d["y0"] + d["vy"] * eff_frame + wave + 60.0) % span_h) - 60.0
            cf = self._get_clearance_factor(px, py)
            twinkle = 0.80 + 0.20 * math.sin(eff_frame * d["twinkle_f"] + d["twinkle_p"])
            alpha = max(0, min(255, int(255.0 * self.node_opacity * min(1.0, d["z"] / 1.15) * cf * twinkle)))
            if alpha <= 3:
                continue
            if d["z"] > 0.68:
                self._p_aura.setAlpha(max(0, min(255, int(alpha * 0.45))))
                canvas.drawImage(self._halo_img, px - self._halo_half, py - self._halo_half, paint=self._p_aura)
            self._p_core.setColor(skia.ColorSetARGB(alpha, *d["color"]))
            canvas.drawCircle(px, py, d["r"], self._p_core)
            if d["z"] > 0.88:
                self._p_spec.setColor(skia.ColorSetARGB(max(0, min(255, int(alpha * 0.85))), 255, 255, 255))
                canvas.drawCircle(px, py, d["r"] * 0.38, self._p_spec)
        if scaled:
            canvas.restore()


class ParticleField(AnimatedBackground):
    """Cinematic ambient dust, bokeh, or starfield particle atmosphere."""

    def __init__(self, width: int, height: int, **opts: Any):
        """Seeds drifting multi-depth particles with style-calibrated radii and colors."""
        st = extract_opts(opts, _PARTICLE_OPT_DEFAULTS, "ParticleField")
        super().__init__(width, height, st["scale"])
        th = STUDIO_THEMES.get(st["theme"], STUDIO_THEMES["midnight"])
        self.style = st["style"].lower()
        self.bg_color = None if st["transparent"] else (st["bg_color"] if st["bg_color"] is not None else th["bg"])
        self.speed = st["speed"]
        self.opacity_multiplier = max(0.1, min(2.0, st["opacity_multiplier"]))
        self.center_clearance = max(0.0, min(0.9, st["center_clearance"]))

        if st["colors"]:
            palette = st["colors"]
        elif self.style == "stars":
            palette = [(220, 230, 255), (255, 255, 255), (180, 205, 245), (255, 245, 220)]
        elif self.style == "bokeh":
            palette = [th["focal"], th["secondary"], th["primary"]]
        else:
            palette = [th["accent"], (220, 230, 245), th["primary"]]

        max_r = st["max_radius"]
        r_max = float(max_r * self.scale) if max_r is not None else (18.0 if self.style == "bokeh" else (2.0 if self.style == "stars" else 3.5)) * self.scale
        r_min = (8.0 if self.style == "bokeh" else 1.0) * self.scale
        rng = random.Random(42)
        self._particles: List[Dict[str, Any]] = []
        for _ in range(st["count"]):
            depth = rng.uniform(0.3, 1.0)
            self._particles.append({
                "x": rng.uniform(0.0, float(self.width)), "y": rng.uniform(0.0, float(self.height)),
                "vx": rng.uniform(-0.35, 0.35) * self.speed * depth * self.scale,
                "vy": rng.uniform(-0.6, -0.1) * self.speed * depth * self.scale,
                "r": rng.uniform(r_min, r_max) * depth, "depth": depth,
                "phase": rng.uniform(0.0, math.tau), "color": rng.choice(palette),
            })
        self._core_paint = skia.Paint(AntiAlias=True, Style=skia.Paint.kFill_Style)
        self._glow_paint = skia.Paint(AntiAlias=True, BlendMode=skia.BlendMode.kPlus)

    expose_opts_signature(__init__, _PARTICLE_OPT_DEFAULTS)

    def _draw_single_particle(self, canvas: skia.Canvas, p: Dict[str, Any], eff_frame: float, t: float, geom: Tuple[float, float, float, float, float]) -> None:
        """Renders one drifting dust, bokeh, or star particle."""
        w_f, h_f, cx, cy, r_screen = geom
        x, y = (p["x"] + p["vx"] * eff_frame) % w_f, (p["y"] + p["vy"] * eff_frame) % h_f
        cf = _stage_clearance_factor(x, y, cx, cy, r_screen, self.center_clearance)
        if self.style == "bokeh":
            alpha = max(0, min(255, int((28.0 + 18.0 * math.sin(t * 1.5 + p["phase"])) * cf * self.opacity_multiplier)))
            if alpha <= 0:
                return
            halo_a = max(0, min(255, int(alpha * 0.5)))
            halo_r = p["r"] * 2.5
            self._glow_paint.setShader(skia.GradientShader.MakeRadial(skia.Point(x, y), halo_r, [skia.ColorSetARGB(halo_a, *p["color"]), skia.ColorSetARGB(0, *p["color"])]))
            canvas.drawCircle(x, y, halo_r, self._glow_paint)
            return
        if self.style == "stars":
            alpha = max(0, min(255, int((40.0 + 140.0 * (0.5 + 0.5 * math.sin(t * 2.0 + p["phase"]))) * p["depth"] * self.opacity_multiplier)))
            if alpha <= 0:
                return
            self._core_paint.setColor(skia.ColorSetARGB(alpha, *p["color"]))
            canvas.drawCircle(x, y, p["r"], self._core_paint)
            return
        alpha = max(0, min(255, int((35.0 + 35.0 * math.sin(t * 1.8 + p["phase"])) * p["depth"] * cf * self.opacity_multiplier)))
        if alpha <= 0:
            return
        if p["r"] > 2.0 * self.scale:
            halo_r = p["r"] * 3.0
            halo_a = max(0, min(255, int(alpha * 0.35)))
            self._glow_paint.setShader(skia.GradientShader.MakeRadial(skia.Point(x, y), halo_r, [skia.ColorSetARGB(halo_a, *p["color"]), skia.ColorSetARGB(0, *p["color"])]))
            canvas.drawCircle(x, y, halo_r, self._glow_paint)
        self._core_paint.setColor(skia.ColorSetARGB(alpha, *p["color"]))
        canvas.drawCircle(x, y, p["r"], self._core_paint)

    def draw(self, surface: Union[Surface, skia.Canvas], frame: int = 0, time_sec: Optional[float] = None) -> None:
        """Draws drifting particle field onto ``surface``."""
        canvas = getattr(surface, "canvas", surface)
        surf_w, surf_h = _resolve_surface_size(surface, self.width, self.height)
        if self.bg_color is not None:
            canvas.drawColor(skia.ColorSetARGB(255, *self.bg_color))
        eff_frame = float(time_sec) * 60.0 if time_sec is not None else float(frame)
        scaled = (surf_w != self.width or surf_h != self.height)
        if scaled:
            canvas.save()
            canvas.scale(float(surf_w) / float(self.width), float(surf_h) / float(self.height))
        w_f, h_f = float(self.width), float(self.height)
        geom = (w_f, h_f, w_f * 0.5, h_f * 0.5, math.hypot(w_f * 0.5, h_f * 0.5))
        for p in self._particles:
            self._draw_single_particle(canvas, p, eff_frame, eff_frame * 0.03, geom)
        if scaled:
            canvas.restore()


class StarField(ParticleField):
    """Subtle, elegant celestial starfield with calm drifting pinpoints and twinkling."""

    def __init__(
        self,
        width: int,
        height: int,
        color: Optional[Tuple[int, int, int]] = None,
        count: int = 140,
        speed: float = 0.12,
        scale: Optional[float] = None,
        **kwargs,
    ):
        """Initializes a starfield preset wrapping ``ParticleField``."""
        if color is not None and "colors" not in kwargs:
            kwargs["colors"] = [color]
        super().__init__(width=width, height=height, style="stars", theme="midnight", count=count, speed=speed, scale=scale, **kwargs)
