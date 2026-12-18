"""
Physics-based optics simulator for ray tracing light rays through lenses, mirrors, and wavefronts.
Accelerated with Numba geometric intersection kernels and Skia/GL2D curve ribbons.
"""

import math
from typing import Any, Dict, List

import skia

from engine.core.surface import Surface
from engine.nodes import Node
from engine.utils.opts import expose_opts_signature, split_opts
from ._optics_elements import Lens, Mirror, Wavefront
from ._optics_kernels import _clamp, _reflect, _refract

__all__ = [
    "Lens",
    "Mirror",
    "OpticsScene",
    "Ray",
    "RayBundle",
    "Wavefront",
]

_RAY_DEFAULTS: Dict[str, Any] = {
    "color": (255, 220, 60), "max_length": 1200, "max_bounces": 6, "stroke": 2,
    "fade": True, "n_medium": 1.0, "surfaces": None, "glow": True, "glow_width": 4, "glow_alpha": 40,
}

_BUNDLE_DEFAULTS: Dict[str, Any] = {
    "color": (255, 220, 60), "color_spread": False, "max_length": 1200, "max_bounces": 6,
    "stroke": 2, "fade": True, "glow": True, "surfaces": None,
}


class Ray(Node):
    """Single directed light ray tracing reflections and refractions across optical surfaces."""

    def __init__(self, origin=(-500, 0), angle=0.0, scale: float = 1.0, **kwargs: Any):
        """Initializes ray origin, direction angle, path limits, medium index, and glow styling."""
        st, node_kw = split_opts(kwargs, _RAY_DEFAULTS, passthrough_keys=("x", "y", "pos", "opacity", "rotation"))
        ox, oy = float(origin[0]), float(origin[1])
        super().__init__(x=ox, y=oy, scale=scale, color=st["color"], **node_kw)
        self.origin = [ox, oy]
        self.angle = float(angle)
        self.max_length, self.max_bounces = float(st["max_length"]), int(st["max_bounces"])
        self.stroke, self.fade, self.n_medium = st["stroke"], st["fade"], st["n_medium"]
        self.surfaces = st["surfaces"] or []
        self.glow, self.glow_width, self.glow_alpha = st["glow"], st["glow_width"], st["glow_alpha"]
        self._path: List[tuple] = []

    def set_origin(self, x: float, y: float) -> "Ray":
        """Updates ray origin coordinates."""
        self.origin = [float(x), float(y)]
        self.x, self.y = float(x), float(y)
        return self

    def set_angle(self, deg: float) -> "Ray":
        """Updates ray propagation angle in degrees."""
        self.angle = float(deg)
        return self

    def trace(self) -> None:
        """Traces ray reflections and refractions through ``self.surfaces`` into ``self._path``."""
        rad = math.radians(self.angle)
        dx, dy = math.cos(rad), math.sin(rad)
        ox, oy = self.origin[0], self.origin[1]
        remaining, n_cur = self.max_length, self.n_medium
        path = [(ox, oy)]

        for _ in range(self.max_bounces + 1):
            best_t, best_hit = remaining, None
            for surf in self.surfaces:
                result = surf._intersect_ray(ox, oy, dx, dy)
                if result is not None and 1e-4 < result[0] < best_t:
                    best_t, best_hit = result[0], (result[0], result[1], result[2], surf)
            hx, hy = ox + dx * best_t, oy + dy * best_t
            path.append((hx, hy))
            remaining -= best_t
            if best_hit is None or remaining <= 0:
                break
            _, nx, ny, surf = best_hit
            ox, oy = hx, hy
            if surf.optics_type == "mirror":
                dx, dy = _reflect(dx, dy, nx, ny)
            elif surf.optics_type == "refractor":
                n2 = surf.n2 if (dx * nx + dy * ny) < 0 else 1.0
                dx, dy, tir = _refract(dx, dy, nx, ny, n_cur, n2)
                if not tir:
                    n_cur = n2
            elif surf.optics_type == "absorber":
                break
        self._path = path

    def draw(self, surface: Surface, camera=None) -> None:
        """Draws traced light ray path and optional outer glow halo."""
        if not self.visible or self.opacity <= 0 or len(self._path) < 2:
            return
        zoom = self.resolve_zoom(surface, camera)
        alpha = _clamp(self.opacity, 0, 255)
        stroke = max(1.0, float(self.stroke * zoom))
        pts_s = [self.resolve_point(p[0], p[1], surface, camera) for p in self._path]
        path = skia.Path()
        path.moveTo(float(pts_s[0][0]), float(pts_s[0][1]))
        for p in pts_s[1:]:
            path.lineTo(float(p[0]), float(p[1]))
        if self.glow:
            surface.canvas.drawPath(path, skia.Paint(Color=skia.ColorSetARGB(int(alpha * 0.35), *self.color[:3]), Style=skia.Paint.kStroke_Style, StrokeWidth=float(stroke * 2.8), StrokeCap=skia.Paint.kRound_Cap, StrokeJoin=skia.Paint.kRound_Join, AntiAlias=True))
        surface.canvas.drawPath(path, skia.Paint(Color=skia.ColorSetARGB(alpha, *self.color[:3]), Style=skia.Paint.kStroke_Style, StrokeWidth=float(stroke), StrokeCap=skia.Paint.kRound_Cap, StrokeJoin=skia.Paint.kRound_Join, AntiAlias=True))


expose_opts_signature(Ray.__init__, _RAY_DEFAULTS)


class RayBundle(Node):
    """Parallel or diverging bundle of ``Ray`` instances sharing optical surfaces."""

    def __init__(self, x=-500, y=0, angle=0.0, n_rays=7, spacing=30, divergence=0.0, scale: float = 1.0, **kwargs: Any):
        """Initializes bundle emitter geometry, ray count, divergence, and styling."""
        st, node_kw = split_opts(kwargs, _BUNDLE_DEFAULTS, passthrough_keys=("pos", "opacity", "rotation"))
        super().__init__(x=x, y=y, scale=scale, color=st["color"], **node_kw)
        self._n_rays = max(1, int(round(float(n_rays))))
        self._spacing, self._divergence, self._angle = float(spacing), float(divergence), float(angle)
        self.color_spread = st["color_spread"]
        self._max_length, self._max_bounces = float(st["max_length"]), int(round(float(st["max_bounces"])))
        self.stroke, self.fade, self.glow = st["stroke"], st["fade"], st["glow"]
        self.surfaces = st["surfaces"] or []
        self._rays = self._build_rays()

    @property
    def angle(self) -> float:
        """Central bundle propagation direction in degrees."""
        return self._angle

    @angle.setter
    def angle(self, deg: float) -> None:
        """Updates central propagation angle and rebuilds component rays."""
        self._angle = float(deg)
        self._rays = self._build_rays()

    @property
    def n_rays(self) -> int:
        """Number of rays in the bundle."""
        return self._n_rays

    @n_rays.setter
    def n_rays(self, n: int) -> None:
        """Updates ray count and rebuilds component rays."""
        self._n_rays = max(1, int(round(float(n))))
        self._rays = self._build_rays()

    @property
    def spacing(self) -> float:
        """Perpendicular spacing between adjacent rays."""
        return self._spacing

    @spacing.setter
    def spacing(self, s: float) -> None:
        """Updates perpendicular spacing and rebuilds component rays."""
        self._spacing = float(s)
        self._rays = self._build_rays()

    @property
    def divergence(self) -> float:
        """Total fan divergence angle in degrees."""
        return self._divergence

    @divergence.setter
    def divergence(self, d: float) -> None:
        """Updates bundle divergence and rebuilds component rays."""
        self._divergence = float(d)
        self._rays = self._build_rays()

    @property
    def max_length(self) -> float:
        """Maximum ray trace distance passed to each child ray."""
        return self._max_length

    @max_length.setter
    def max_length(self, ml: float) -> None:
        """Updates maximum trace distance and rebuilds child rays."""
        self._max_length = float(ml)
        self._rays = self._build_rays()

    @property
    def max_bounces(self) -> int:
        """Maximum surface interactions allowed per ray."""
        return self._max_bounces

    @max_bounces.setter
    def max_bounces(self, mb: int) -> None:
        """Updates maximum bounce limit and rebuilds child rays."""
        self._max_bounces = max(0, int(round(float(mb))))
        self._rays = self._build_rays()

    def _spectral_color(self, i: int, n: int):
        """Maps ray index ``i`` across a rainbow hue spectrum."""
        hue = i / max(1, n - 1)
        return (int(255 * abs(math.sin(math.pi * hue))), int(255 * abs(math.sin(math.pi * (hue + 0.33)))), int(255 * abs(math.sin(math.pi * (hue + 0.67)))))

    def _build_rays(self) -> List[Ray]:
        """Constructs ``Ray`` children matching bundle spacing and angular fan."""
        rad = math.radians(self.angle)
        px, py = -math.sin(rad), math.cos(rad)
        half = (self.n_rays - 1) / 2.0
        rays = []
        for i in range(self.n_rays):
            offset = (i - half) * self.spacing
            ray_angle = self.angle + (((i - half) / max(1, half)) * self.divergence * 0.5 if self.divergence > 0 else 0.0)
            col = self._spectral_color(i, self.n_rays) if self.color_spread else self.color
            rays.append(Ray(origin=(self.x + px * offset, self.y + py * offset), angle=ray_angle, color=col, max_length=self.max_length, max_bounces=self.max_bounces, stroke=self.stroke, fade=self.fade, glow=self.glow, surfaces=self.surfaces))
        return rays

    def set_surfaces(self, surfaces) -> None:
        """Updates shared optical surfaces reference across all child rays."""
        self.surfaces = surfaces
        for r in self._rays:
            r.surfaces = surfaces

    @property
    def rays(self) -> List[Ray]:
        """List of child ``Ray`` objects."""
        return self._rays

    def set_angle(self, deg: float) -> "RayBundle":
        """Sets propagation angle in degrees and rebuilds child rays."""
        self.angle = float(deg)
        self._rays = self._build_rays()
        return self

    def trace(self) -> None:
        """Traces every ray in the bundle."""
        for r in self._rays:
            r.trace()

    def draw(self, surface: Surface, camera=None) -> None:
        """Propagates opacity and renders each ray in the bundle."""
        if not self.visible or self.opacity <= 0:
            return
        for r in self._rays:
            r.opacity = self.opacity
            r.draw(surface, camera)


expose_opts_signature(RayBundle.__init__, _BUNDLE_DEFAULTS)


class OpticsScene(Node):
    """Container pairing optical elements (``Lens``, ``Mirror``) with ``Ray``/``RayBundle`` emitters."""

    def __init__(self, **kwargs):
        """Initializes empty surface, ray, bundle, and extra wavefront registries."""
        super().__init__(**kwargs)
        self._surfaces, self._rays, self._bundles, self._extras = [], [], [], []

    def add(self, *items) -> "OpticsScene":
        """Registers optical elements, rays, ray bundles, or wavefronts."""
        for item in items:
            if isinstance(item, (Lens, Mirror)):
                self.add_surface(item)
            elif isinstance(item, Ray):
                self.add_ray(item)
            elif isinstance(item, RayBundle):
                self.add_ray_bundle(item)
            else:
                self.add_extra(item)
        return self

    @property
    def objects(self) -> list:
        """Combined list of all surfaces, rays, bundles, and extra wavefront objects."""
        return self._surfaces + self._rays + self._bundles + self._extras

    def add_surface(self, *surfaces) -> "OpticsScene":
        """Adds lens/mirror surfaces and updates ray surface lists."""
        for s in surfaces:
            self._surfaces.append(s)
            for r in self._rays:
                r.surfaces = self._surfaces
            for b in self._bundles:
                b.set_surfaces(self._surfaces)
        return self

    def add_ray(self, *rays) -> "OpticsScene":
        """Adds single ``Ray`` objects bound to ``self._surfaces``."""
        for r in rays:
            r.surfaces = self._surfaces
            self._rays.append(r)
        return self

    def add_ray_bundle(self, *bundles) -> "OpticsScene":
        """Adds ``RayBundle`` objects bound to ``self._surfaces``."""
        for b in bundles:
            b.set_surfaces(self._surfaces)
            self._bundles.append(b)
        return self

    def add_extra(self, *extras) -> "OpticsScene":
        """Adds auxiliary optical MObjects such as ``Wavefront``."""
        self._extras.extend(extras)
        return self

    def remove_surface(self, surface) -> "OpticsScene":
        """Removes a registered optical surface if present."""
        if surface in self._surfaces:
            self._surfaces.remove(surface)
        return self

    def update(self, dt: float) -> None:
        """Re-traces rays and updates auxiliary animated elements."""
        super().update(dt)
        for r in self._rays:
            r.trace()
        for b in self._bundles:
            b.trace()
        for e in self._extras:
            e.update(dt)

    def draw(self, surface: Surface, camera=None) -> None:
        """Traces rays and renders surfaces, rays, bundles, and extras in optical order."""
        if not self.visible or self.opacity <= 0:
            return
        for r in self._rays:
            r.trace()
        for b in self._bundles:
            b.trace()
        for item in self._surfaces + self._rays + self._bundles + self._extras:
            item.opacity = self.opacity
            item.draw(surface, camera)
