"""Optical elements: thin lenses, spherical/flat mirrors, and Huygens wavefronts."""

import math
from typing import Any, Dict, List, Tuple
import skia

from engine.core.surface import Surface
from engine.nodes import Node
from engine.shaders.gl2d import get_shared_gl2d_renderer
from engine.utils.opts import expose_opts_signature, split_opts
from ._optics_kernels import (
    _clamp,
    _normalize,
    _ray_circle_intersect,
    _ray_segment_intersect,
)

__all__ = ["Lens", "Mirror", "Wavefront"]

_LENS_DEFAULTS: Dict[str, Any] = {
    "color": (100, 200, 255), "fill_color": (60, 120, 200), "fill_alpha": 30,
    "show_focal": True, "focal_color": (255, 180, 60), "label_font": None, "stroke": 2,
}

_MIRROR_DEFAULTS: Dict[str, Any] = {
    "color": (200, 220, 255), "backing_color": (80, 90, 120), "stroke": 3,
    "show_focal": True, "focal_color": (255, 180, 60), "label_font": None,
}

_WAVEFRONT_DEFAULTS: Dict[str, Any] = {
    "color": (0, 200, 255), "stroke": 2, "fade_out": True, "max_radius": 700,
}


def _draw_focal_marker(surface: Surface, fsx: float, fsy: float, focal_color, zoom: float, alpha: float, label_font) -> None:
    """Draws a glowing focal-point circle reticle and optional ``F`` label."""
    r_f = max(4, int(7 * zoom))
    surface.draw_circle((int(round(fsx)), int(round(fsy))), r_f, focal_color, alpha=alpha / 255.0)
    surface.draw_circle((int(round(fsx)), int(round(fsy))), r_f + 4, focal_color, width=1, alpha=alpha / 255.0)
    if label_font:
        lbl = label_font.render("F", fgcolor=focal_color)[0]
        lbl.set_alpha(alpha)
        surface.blit(lbl, (float(fsx) - lbl.get_width() * 0.5, float(fsy) + float(r_f) + 4.0 * zoom))


class Lens(Node):
    """Thin converging/diverging optical lens that deflects rays toward its focal plane."""

    optics_type = "refractor"

    def __init__(self, x=0, y=0, focal_length=200, height=300, thickness=20, n2=1.5, scale: float = 1.0, **kwargs: Any):
        """Initializes lens optical center, focal length, aperture height, index, and style."""
        st, node_kw = split_opts(kwargs, _LENS_DEFAULTS, passthrough_keys=("pos", "opacity", "rotation"))
        super().__init__(x=x, y=y, scale=scale, color=st["color"], **node_kw)
        self.focal_length, self.height, self.thickness, self.n2 = float(focal_length), float(height), float(thickness), float(n2)
        self.fill_color, self.fill_alpha = st["fill_color"], st["fill_alpha"]
        self.show_focal, self.focal_color = st["show_focal"], st["focal_color"]
        self.label_font, self.stroke = st["label_font"], st["stroke"]

    def _intersect_ray(self, ox: float, oy: float, dx: float, dy: float):
        """Tests vertical thin-lens plane intersection within aperture height."""
        if abs(dx) < 1e-6:
            return None
        t = (self.x - ox) / dx
        if t <= 1e-4 or abs((oy + dy * t) - self.y) > self.height * 0.5:
            return None
        return t, (-1.0 if dx > 0 else 1.0), 0.0

    def _refract_ray_thin_lens(self, iy: float, dx: float, dy: float) -> Tuple[float, float]:
        """Applies thin-lens deflection angle proportional to ray height above optical axis."""
        if abs(self.focal_length) < 1e-3:
            return dx, dy
        angle_out = math.atan2(dy, dx) - ((iy - self.y) / self.focal_length)
        mag = math.hypot(dx, dy)
        return mag * math.cos(angle_out), mag * math.sin(angle_out)

    def _arc_points(self, side: int, surface: Surface, camera) -> List[Tuple[float, float]]:
        """Samples screen-space lens surface arc for left/right biconvex or biconcave profile."""
        pts = []
        for i in range(41):
            frac = i / 40.0
            ly = self.y - self.height * 0.5 + frac * self.height
            lx = self.x + side * (self.thickness * 0.5 * (1 - (2 * frac - 1) ** 2))
            sx, sy = self.resolve_point(lx, ly, surface, camera)
            pts.append((float(sx), float(sy)))
        return pts

    def draw(self, surface: Surface, camera=None) -> None:
        """Draws the filled lens body, outline, optical axis, and focal markers."""
        if not self.visible or self.opacity <= 0:
            return
        zoom = self.resolve_zoom(surface, camera)
        alpha = _clamp(self.opacity, 0, 255)
        stroke = max(1.0, float(self.stroke * zoom))
        left_arc = self._arc_points(-1 if self.focal_length > 0 else 1, surface, camera)
        right_arc = self._arc_points(1 if self.focal_length > 0 else -1, surface, camera)
        poly = right_arc + list(reversed(left_arc))

        if len(poly) >= 3:
            path = skia.Path()
            path.moveTo(poly[0][0], poly[0][1])
            for p in poly[1:]:
                path.lineTo(p[0], p[1])
            path.close()
            if self.fill_color is not None and self.fill_alpha > 0:
                eff_fill_a = int((self.fill_alpha / 255.0) * (alpha / 255.0) * 255)
                surface.canvas.drawPath(path, skia.Paint(Color=skia.ColorSetARGB(eff_fill_a, *self.fill_color[:3]), Style=skia.Paint.kFill_Style, AntiAlias=True))
            surface.canvas.drawPath(path, skia.Paint(Color=skia.ColorSetARGB(alpha, *self.color[:3]), Style=skia.Paint.kStroke_Style, StrokeWidth=stroke, AntiAlias=True))

        if self.show_focal:
            ax_l = self.resolve_point(self.x - 500, self.y, surface, camera)
            ax_r = self.resolve_point(self.x + 500, self.y, surface, camera)
            surface.draw_line((int(ax_l[0]), int(ax_l[1])), (int(ax_r[0]), int(ax_r[1])), (*self.focal_color[:3], int(alpha * 0.3)), width=max(1, int(round(stroke - 1))))
            for sign in (-1, 1):
                fx, fy = self.resolve_point(self.x + sign * self.focal_length, self.y, surface, camera)
                _draw_focal_marker(surface, fx, fy, self.focal_color, zoom, alpha, self.label_font)


expose_opts_signature(Lens.__init__, _LENS_DEFAULTS)


class Mirror(Node):
    """Reflective flat, concave, or convex mirror surface with optional backing hatches."""

    optics_type = "mirror"

    def __init__(self, x=0, y=0, mirror_type="flat", width=300, radius=400, angle=0.0, scale: float = 1.0, **kwargs: Any):
        """Initializes mirror center, curvature type, aperture width, radius, and orientation."""
        st, node_kw = split_opts(kwargs, _MIRROR_DEFAULTS, passthrough_keys=("pos", "opacity", "rotation"))
        super().__init__(x=x, y=y, scale=scale, color=st["color"], **node_kw)
        self.mirror_type, self.width, self.radius, self.angle = mirror_type, float(width), float(radius), float(angle)
        self.backing_color, self.stroke = st["backing_color"], st["stroke"]
        self.show_focal, self.focal_color, self.label_font = st["show_focal"], st["focal_color"], st["label_font"]

    def _surface_normal_at(self, hx: float, hy: float) -> Tuple[float, float]:
        """Returns outward unit surface normal at world coordinate ``(hx, hy)``."""
        if self.mirror_type == "flat":
            rad = math.radians(self.angle)
            return math.cos(rad), math.sin(rad)
        cx = self.x + self.radius * math.cos(math.radians(self.angle + 180))
        cy = self.y + self.radius * math.sin(math.radians(self.angle + 180))
        return _normalize(hx - cx, hy - cy)

    def _intersect_ray(self, ox: float, oy: float, dx: float, dy: float):
        """Intersects ray with mirror segment or circular arc; returns ``(t, nx, ny)`` or ``None``."""
        rad = math.radians(self.angle)
        nx_s, ny_s = math.cos(rad), math.sin(rad)
        tx, ty = -ny_s, nx_s
        if self.mirror_type == "flat":
            res = _ray_segment_intersect(ox, oy, dx, dy, self.x - tx * self.width * 0.5, self.y - ty * self.width * 0.5, self.x + tx * self.width * 0.5, self.y + ty * self.width * 0.5)
            return None if res is None else (res[0], res[2], res[3])
        sign = 1 if self.mirror_type == "concave" else -1
        cx, cy = self.x + sign * self.radius * nx_s, self.y + sign * self.radius * ny_s
        res = _ray_circle_intersect(ox, oy, dx, dy, cx, cy, self.radius)
        if res is None:
            return None
        t, _, _ = res
        hx, hy = ox + dx * t, oy + dy * t
        if abs((hx - self.x) * tx + (hy - self.y) * ty) > self.width * 0.5:
            return None
        mnx, mny = _normalize(hx - cx, hy - cy)
        return (t, -mnx, -mny) if self.mirror_type == "concave" else (t, mnx, mny)

    def _flat_mirror_geometry(self, surface: Surface, camera, zoom: float, nx_s: float, ny_s: float, tx: float, ty: float):
        """Returns screen-space flat mirror face points and backing hatch segment pairs."""
        p1_s = self.resolve_point(self.x - tx * 0.5 * self.width, self.y - ty * 0.5 * self.width, surface, camera)
        p2_s = self.resolve_point(self.x + tx * 0.5 * self.width, self.y + ty * 0.5 * self.width, surface, camera)
        hatch_count, hatch_len = int(self.width * zoom / 20), 12 * zoom
        hatch_pairs = []
        for i in range(hatch_count + 1):
            frac = i / max(1, hatch_count)
            sx, sy = self.resolve_point(self.x + tx * (frac - 0.5) * self.width, self.y + ty * (frac - 0.5) * self.width, surface, camera)
            hatch_pairs.append(((sx, sy), (sx + (-nx_s - tx) * hatch_len * 0.7, sy + (-ny_s - ty) * hatch_len * 0.7)))
        return [p1_s, p2_s], hatch_pairs

    def _curved_mirror_points(self, surface: Surface, camera, nx_s: float, ny_s: float) -> List[Tuple[float, float]]:
        """Samples screen-space circular arc vertices for concave/convex mirrors."""
        sign = 1 if self.mirror_type == "concave" else -1
        cx, cy = self.x + sign * self.radius * nx_s, self.y + sign * self.radius * ny_s
        half_angle = math.asin(_clamp(self.width * 0.5 / self.radius, 0, 1))
        base_angle = math.atan2(self.y - cy, self.x - cx)
        return [
            self.resolve_point(cx + self.radius * math.cos(base_angle - half_angle + 2 * half_angle * i / 40), cy + self.radius * math.sin(base_angle - half_angle + 2 * half_angle * i / 40), surface, camera)
            for i in range(41)
        ]

    def draw(self, surface: Surface, camera=None) -> None:
        """Draws reflective mirror arc, flat backing hatches, and optional focal point."""
        if not self.visible or self.opacity <= 0:
            return
        zoom = self.resolve_zoom(surface, camera)
        alpha = _clamp(self.opacity, 0, 255)
        stroke = max(1.0, float(self.stroke * zoom))
        rad = math.radians(self.angle)
        nx_s, ny_s = math.cos(rad), math.sin(rad)
        if self.mirror_type == "flat":
            face_pts, hatch_pairs = self._flat_mirror_geometry(surface, camera, zoom, nx_s, ny_s, -ny_s, nx_s)
        else:
            face_pts, hatch_pairs = self._curved_mirror_points(surface, camera, nx_s, ny_s), []

        if len(face_pts) >= 2:
            path = skia.Path()
            path.moveTo(float(face_pts[0][0]), float(face_pts[0][1]))
            for p in face_pts[1:]:
                path.lineTo(float(p[0]), float(p[1]))
            surface.canvas.drawPath(
                path,
                skia.Paint(Color=skia.ColorSetARGB(alpha, *self.color[:3]), Style=skia.Paint.kStroke_Style, StrokeWidth=stroke + 2.0, StrokeCap=skia.Paint.kRound_Cap, StrokeJoin=skia.Paint.kRound_Join, AntiAlias=True),
            )
        back_a = (*self.backing_color[:3], int(alpha * 0.6))
        for (sx, sy), (hx, hy) in hatch_pairs:
            surface.draw_line((int(round(sx)), int(round(sy))), (int(round(hx)), int(round(hy))), back_a, width=max(1, int(round(stroke - 1))))

        if self.show_focal and self.mirror_type != "flat":
            sign = 1 if self.mirror_type == "concave" else -1
            fsx, fsy = self.resolve_point(self.x - sign * (self.radius * 0.5) * nx_s, self.y - sign * (self.radius * 0.5) * ny_s, surface, camera)
            _draw_focal_marker(surface, fsx, fsy, self.focal_color, zoom, alpha, self.label_font)


expose_opts_signature(Mirror.__init__, _MIRROR_DEFAULTS)


class Wavefront(Node):
    """Huygens expanding circular wavefront arcs radiating from a point source."""

    def __init__(self, x=0, y=0, speed=150, n_fronts=6, wavelength=120, angle_range=(-180, 180), scale: float = 1.0, **kwargs: Any):
        """Initializes emitter origin, wavefront speed, spacing, angular aperture, and styling."""
        st, node_kw = split_opts(kwargs, _WAVEFRONT_DEFAULTS, passthrough_keys=("pos", "opacity", "rotation"))
        super().__init__(x=x, y=y, scale=scale, color=st["color"], **node_kw)
        self.speed, self.n_fronts, self.wavelength, self.angle_range = speed, n_fronts, wavelength, angle_range
        self.stroke, self.fade_out, self.max_radius = st["stroke"], st["fade_out"], st["max_radius"]
        self._time = 0.0

    def set_time(self, t: float) -> "Wavefront":
        """Sets explicit wavefront propagation timestamp in seconds."""
        self._time = t
        return self

    def update(self, dt: float) -> None:
        """Advances wavefront propagation time by ``dt`` seconds."""
        super().update(dt)
        self._time += dt

    def draw(self, surface: Surface, camera=None) -> None:
        """Renders expanding circular arc wavefronts onto ``surface``."""
        if not self.visible or self.opacity <= 0:
            return
        zoom, alpha = self.resolve_zoom(surface, camera), _clamp(self.opacity, 0, 255)
        stroke = max(1.0, float(self.stroke * zoom))
        sx, sy = self.resolve_point(self.x, self.y, surface, camera)
        phase = (self.speed * self._time) % self.wavelength
        a_start, a_end = math.radians(self.angle_range[0]), math.radians(self.angle_range[1])
        gl2d = get_shared_gl2d_renderer(require=False)

        for i in range(self.n_fronts):
            r_world = phase + i * self.wavelength
            if r_world <= 0 or r_world > self.max_radius:
                continue
            r_screen = r_world * zoom
            arc_a = int(alpha * (1.0 - (r_world / self.max_radius) * 0.85)) if self.fade_out else alpha
            steps = max(16, int(r_screen * 0.4))
            arc_pts = [(sx + r_screen * math.cos(a_start + (a_end - a_start) * s / steps), sy + r_screen * math.sin(a_start + (a_end - a_start) * s / steps)) for s in range(steps + 1)]
            if len(arc_pts) < 2:
                continue
            pad = max(4, int(math.ceil(stroke * 0.5)) + 4)
            min_x, max_x = min(p[0] for p in arc_pts), max(p[0] for p in arc_pts)
            min_y, max_y = min(p[1] for p in arc_pts), max(p[1] for p in arc_pts)
            origin_x, origin_y = int(math.floor(min_x)) - pad, int(math.floor(min_y)) - pad
            arc_surf = gl2d.render_curve_ribbon(
                width=max(1, int(math.ceil(max_x - min_x)) + pad * 2),
                height=max(1, int(math.ceil(max_y - min_y)) + pad * 2),
                points=[(p[0] - origin_x, p[1] - origin_y) for p in arc_pts],
                thickness=stroke,
                color=self.color,
                alpha=arc_a / 255.0,
            )
            if arc_surf is not None:
                surface.blit(arc_surf, (origin_x, origin_y))


expose_opts_signature(Wavefront.__init__, _WAVEFRONT_DEFAULTS)
