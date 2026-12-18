"""
Generates and animates sinusoidal waves, wave superpositions, standing waves, and wave packets.
Accelerated with Numba JIT sampling kernels and native Google Skia vector ribbons.
"""

import math
from typing import Any, Dict
import numpy as np

from engine.core.surface import Surface
from engine.nodes import Node
from engine.utils.opts import expose_opts_signature, split_opts
from ._wave_kernels import (
    _clamp,
    _draw_area_fill,
    _draw_marker_dots,
    _draw_polyline_stroke,
    _sample_sine_wave_kernel,
    _sample_standing_wave_kernel,
    _sample_superposition_kernel,
    _sample_wave_packet_kernel,
)

__all__ = [
    "SineWave",
    "StandingWave",
    "WaveAxis",
    "WavePacket",
    "WaveSuperposition",
]

_SINE_DEFAULTS: Dict[str, Any] = {
    "speed": 150, "phase": 0.0, "color": (0, 200, 255), "stroke": 3,
    "resolution": 200, "fill": False, "fill_alpha": 40, "dash": False, "dash_len": 20,
}
_SUPERPOSITION_DEFAULTS: Dict[str, Any] = {
    "show_components": True, "ghost_alpha": 80, "result_color": (255, 215, 0),
    "stroke": 4, "ghost_stroke": 2, "resolution": 300, "fill": True, "fill_alpha": 35,
}
_PACKET_DEFAULTS: Dict[str, Any] = {
    "wavelength": 120, "speed": 200, "phase": 0.0, "color": (50, 255, 180),
    "stroke": 3, "resolution": 400, "show_envelope": True, "envelope_color": None,
}
_STANDING_DEFAULTS: Dict[str, Any] = {
    "color": (0, 200, 255), "node_color": (255, 80, 80), "antinode_color": (50, 255, 120),
    "show_nodes": True, "show_antinodes": True, "stroke": 4, "resolution": 300, "label_font": None,
}


class SineWave(Node):
    """A propagating or static sine wave rendered as a smooth Skia polyline ribbon."""

    def __init__(self, x=-400, y=0, width=800, amplitude=100, wavelength=200, scale: float = 1.0, **kwargs: Any):
        """Initializes sine wave bounds, amplitude, wavelength, propagation speed, and fill styling."""
        st, node_kw = split_opts(kwargs, _SINE_DEFAULTS, passthrough_keys=("pos", "opacity", "rotation"))
        super().__init__(x=x, y=y, scale=scale, color=st["color"], **node_kw)
        self.width, self.amplitude, self.wavelength = width, amplitude, wavelength
        self.speed, self.phase = st["speed"], st["phase"]
        self.stroke, self.resolution = st["stroke"], st["resolution"]
        self.fill, self.fill_alpha = st["fill"], st["fill_alpha"]
        self.dash, self.dash_len = st["dash"], st["dash_len"]
        self._time = 0.0

    def set_time(self, t: float) -> "SineWave":
        """Sets explicit wave evaluation timestamp in seconds."""
        self._time = t
        return self

    def update(self, dt: float) -> "SineWave":
        """Advances wave propagation time by ``dt`` seconds."""
        super().update(dt)
        self._time += dt
        return self

    def _sample(self, surface: Surface, camera):
        """Evaluates world-to-screen wave polyline points using the JIT kernel."""
        xs, ys = _sample_sine_wave_kernel(
            float(self.x), float(self.width), int(self.resolution),
            float(self._time), float(self.amplitude), float(self.wavelength),
            float(self.speed), float(self.phase), float(self.y),
        )
        return [self.resolve_point(xs[i], ys[i], surface, camera) for i in range(len(xs))]

    def draw(self, surface: Surface, camera=None) -> None:
        """Draws optional area fill and smooth sine wave ribbon onto ``surface``."""
        if not self.visible or self.opacity <= 0:
            return
        zoom = self.resolve_zoom(surface, camera)
        alpha = _clamp(self.opacity, 0, 255)
        pts = self._sample(surface, camera)
        if len(pts) < 2:
            return
        _, axis_sy = self.resolve_point(self.x, self.y, surface, camera)
        if self.fill and self.fill_alpha > 0:
            fill_a = int((self.fill_alpha / 255.0) * (alpha / 255.0) * 255)
            _draw_area_fill(surface, pts, axis_sy, self.color, fill_a)
        dash_px = max(4.0, float(self.dash_len * zoom)) if self.dash else None
        _draw_polyline_stroke(surface, pts, self.color, int(alpha), max(1.0, float(self.stroke * zoom)), dash_px)


expose_opts_signature(SineWave.__init__, _SINE_DEFAULTS)


class WaveSuperposition(Node):
    """Draws N component harmonic waves alongside their summed superposition curve."""

    def __init__(self, x=-400, y=0, width=800, waves=None, scale: float = 1.0, **kwargs: Any):
        """Initializes component waves list and visual styling options."""
        st, node_kw = split_opts(kwargs, _SUPERPOSITION_DEFAULTS, passthrough_keys=("pos", "opacity", "rotation"))
        super().__init__(x=x, y=y, scale=scale, color=st["result_color"], **node_kw)
        self.width, self.waves = width, waves or []
        self.show_components = st["show_components"]
        self.ghost_alpha = st["ghost_alpha"]
        self.result_color = st["result_color"]
        self.stroke, self.ghost_stroke = st["stroke"], st["ghost_stroke"]
        self.resolution = st["resolution"]
        self.fill, self.fill_alpha = st["fill"], st["fill_alpha"]
        self._time = 0.0

    def set_time(self, t: float) -> "WaveSuperposition":
        """Sets explicit wave evaluation timestamp in seconds."""
        self._time = t
        return self

    def _scale_component_attr(self, attr: str, val: float) -> None:
        """Scales component wave attribute ``attr`` proportionally relative to component 0."""
        if not self.waves:
            return
        base = getattr(self.waves[0], attr, 1.0) or 1.0
        ratio = float(val) / base if abs(base) > 1e-5 else 1.0
        for w in self.waves:
            if hasattr(w, attr):
                setattr(w, attr, float(getattr(w, attr)) * ratio)
            elif isinstance(w, dict) and attr in w:
                w[attr] = float(w[attr]) * ratio

    @property
    def amplitude(self) -> float:
        """Amplitude of the primary wave component."""
        return float(self.waves[0].amplitude) if self.waves and hasattr(self.waves[0], "amplitude") else 80.0

    @amplitude.setter
    def amplitude(self, val: float) -> None:
        """Proportionally scales amplitudes across all superposed component waves."""
        self._scale_component_attr("amplitude", val)

    @property
    def wavelength(self) -> float:
        """Wavelength of the primary wave component."""
        return float(self.waves[0].wavelength) if self.waves and hasattr(self.waves[0], "wavelength") else 200.0

    @wavelength.setter
    def wavelength(self, val: float) -> None:
        """Proportionally scales wavelengths across all superposed component waves."""
        self._scale_component_attr("wavelength", val)

    @property
    def speed(self) -> float:
        """Propagation speed of the primary wave component."""
        return float(self.waves[0].speed) if self.waves and hasattr(self.waves[0], "speed") else 120.0

    @speed.setter
    def speed(self, val: float) -> None:
        """Proportionally scales propagation speeds across all superposed component waves."""
        self._scale_component_attr("speed", val)

    def update(self, dt: float) -> "WaveSuperposition":
        """Advances wave superposition phase time by ``dt`` seconds."""
        super().update(dt)
        self._time += dt
        return self

    def _extract_wave_arrays(self):
        """Extracts component parameter arrays ``(amps, wls, spds, phs)``."""
        return tuple(
            np.array(
                [
                    float(getattr(w, k, None) if getattr(w, k, None) is not None else w.get(k, default))
                    for w in self.waves
                ],
                dtype=np.float64,
            )
            for k, default in (("amplitude", 80), ("wavelength", 200), ("speed", 120), ("phase", 0.0))
        )

    def draw(self, surface: Surface, camera=None) -> None:
        """Draws ghosted component waves, area fill, and summed resultant ribbon."""
        if not self.visible or self.opacity <= 0 or not self.waves:
            return
        zoom = self.resolve_zoom(surface, camera)
        alpha = _clamp(self.opacity, 0, 255)
        amps, wls, spds, phs = self._extract_wave_arrays()
        xs, comp_ys, result_ys = _sample_superposition_kernel(
            float(self.x), float(self.width), int(self.resolution), float(self._time),
            amps, wls, spds, phs, float(self.y), len(self.waves),
        )
        _, axis_sy = self.resolve_point(self.x, self.y, surface, camera)
        result_pts = [self.resolve_point(xs[i], result_ys[i], surface, camera) for i in range(len(xs))]

        rot = float(getattr(self, "rotation", 0.0))
        if rot != 0.0:
            mid_x = float(self.x) + float(self.width) / 2.0
            pivot = camera.transform(mid_x, float(self.y)) if camera is not None else (mid_x, float(self.y))
            surface.canvas.save()
            surface.canvas.rotate(rot, float(pivot[0]), float(pivot[1]))

        if self.show_components:
            g_alpha = int((self.ghost_alpha / 255.0) * (alpha / 255.0) * 255)
            g_stroke = max(1.0, float(self.ghost_stroke * zoom))
            if g_alpha > 0:
                for w_idx, w in enumerate(self.waves):
                    c_pts = [self.resolve_point(xs[i], comp_ys[w_idx, i], surface, camera) for i in range(len(xs))]
                    w_col = (getattr(w, "color", None) or w.get("color", (180, 180, 180)))[:3]
                    _draw_polyline_stroke(surface, c_pts, w_col, g_alpha, g_stroke)

        if self.fill and self.fill_alpha > 0:
            _draw_area_fill(surface, result_pts, axis_sy, self.result_color, int((self.fill_alpha / 255.0) * (alpha / 255.0) * 255))
        _draw_polyline_stroke(surface, result_pts, self.result_color, int(alpha), max(1.0, float(self.stroke * zoom)))
        if rot != 0.0:
            surface.canvas.restore()


expose_opts_signature(WaveSuperposition.__init__, _SUPERPOSITION_DEFAULTS)


class WavePacket(Node):
    """Gaussian-enveloped traveling wave packet."""

    def __init__(self, x=-600, y=0, width=1200, centre=0.0, sigma=150, amplitude=120, scale: float = 1.0, **kwargs: Any):
        """Initializes wave packet window bounds, Gaussian width, carrier amplitude, and options."""
        st, node_kw = split_opts(kwargs, _PACKET_DEFAULTS, passthrough_keys=("pos", "opacity", "rotation"))
        super().__init__(x=x, y=y, scale=scale, color=st["color"], **node_kw)
        self.width, self._centre, self.sigma, self.amplitude = width, float(centre), sigma, amplitude
        self.wavelength, self.speed, self.phase = st["wavelength"], st["speed"], st["phase"]
        self.stroke, self.resolution = st["stroke"], st["resolution"]
        self.show_envelope = st["show_envelope"]
        self.envelope_color = st["envelope_color"] or st["color"]
        self._time = 0.0

    def set_time(self, t: float) -> "WavePacket":
        """Sets explicit wave packet evaluation time in seconds."""
        self._time = t
        return self

    @property
    def centre(self) -> float:
        """Instantaneous horizontal wave packet center coordinate."""
        return self._centre + self.speed * self._time

    @centre.setter
    def centre(self, val: float) -> None:
        """Sets base wave packet center coordinate."""
        self._centre = float(val)

    def update(self, dt: float) -> "WavePacket":
        """Advances wave packet motion by ``dt`` seconds."""
        super().update(dt)
        self._time += dt
        return self

    def draw(self, surface: Surface, camera=None) -> None:
        """Draws optional Gaussian envelopes and carrier wave curve onto ``surface``."""
        if not self.visible or self.opacity <= 0:
            return
        zoom = self.resolve_zoom(surface, camera)
        alpha = _clamp(self.opacity, 0, 255)
        stroke = max(1.0, float(self.stroke * zoom))
        cx = float(self.centre)
        xs, ys_wave, ys_pos, ys_neg = _sample_wave_packet_kernel(
            float(self.x), float(self.width), int(self.resolution), float(self._time),
            cx, float(self.sigma), float(self.amplitude), float(self.wavelength),
            float(self.speed), float(self.phase), float(self.y),
        )
        rot = float(getattr(self, "rotation", 0.0))
        if rot != 0.0:
            pivot = self.resolve_point(cx, float(self.y), surface, camera)
            surface.canvas.save()
            surface.canvas.rotate(rot, float(pivot[0]), float(pivot[1]))

        if self.show_envelope:
            env_a = int((alpha / 255.0) * 0.45 * 255)
            env_stroke = max(1.0, stroke - 1.0)
            pts_pos = [self.resolve_point(xs[i], ys_pos[i], surface, camera) for i in range(len(xs))]
            pts_neg = [self.resolve_point(xs[i], ys_neg[i], surface, camera) for i in range(len(xs))]
            _draw_polyline_stroke(surface, pts_pos, self.envelope_color, env_a, env_stroke)
            _draw_polyline_stroke(surface, pts_neg, self.envelope_color, env_a, env_stroke)

        pts_wave = [self.resolve_point(xs[i], ys_wave[i], surface, camera) for i in range(len(xs))]
        _draw_polyline_stroke(surface, pts_wave, self.color, int(alpha), stroke)
        if rot != 0.0:
            surface.canvas.restore()


expose_opts_signature(WavePacket.__init__, _PACKET_DEFAULTS)


class StandingWave(Node):
    """Standing wave ``y(x,t) = 2A * cos(omega*t) * sin(k*x)`` with node and antinode markers."""

    def __init__(self, x=-400, y=0, width=800, n_modes=1, amplitude=120, frequency=1.0, scale: float = 1.0, **kwargs: Any):
        """Initializes standing wave bounds, harmonic mode count, amplitude, and markers."""
        st, node_kw = split_opts(kwargs, _STANDING_DEFAULTS, passthrough_keys=("pos", "opacity", "rotation"))
        super().__init__(x=x, y=y, scale=scale, color=st["color"], **node_kw)
        self.width, self.n_modes, self.amplitude, self.frequency = width, n_modes, amplitude, frequency
        self.node_color, self.antinode_color = st["node_color"], st["antinode_color"]
        self.show_nodes, self.show_antinodes = st["show_nodes"], st["show_antinodes"]
        self.stroke, self.resolution, self.label_font = st["stroke"], st["resolution"], st["label_font"]
        self._time = 0.0

    def set_time(self, t: float) -> "StandingWave":
        """Sets explicit oscillation timestamp in seconds."""
        self._time = t
        return self

    @property
    def nodes(self) -> list:
        """World-space X coordinates of standing wave zero-displacement nodes."""
        k = self.n_modes * math.pi / self.width
        return [self.x + m * math.pi / k for m in range(self.n_modes + 1)]

    @property
    def antinodes(self) -> list:
        """World-space X coordinates of standing wave peak-displacement antinodes."""
        k = self.n_modes * math.pi / self.width
        return [self.x + (m + 0.5) * math.pi / k for m in range(self.n_modes)]

    def update(self, dt: float) -> "StandingWave":
        """Advances standing wave oscillation phase by ``dt`` seconds."""
        super().update(dt)
        self._time += dt
        return self

    @property
    def centre(self) -> float:
        """Drifting center position when a wave speed attribute is attached."""
        return self._centre + self.speed * self._time

    @centre.setter
    def centre(self, val: float) -> None:
        """Sets base center position."""
        self._centre = float(val)

    def draw(self, surface: Surface, camera=None) -> None:
        """Renders standing wave ribbon, nodal baseline, node dots, and antinode dots."""
        if not self.visible or self.opacity <= 0:
            return
        zoom = self.resolve_zoom(surface, camera)
        alpha = _clamp(self.opacity, 0, 255)
        stroke = max(1.0, float(self.stroke * zoom))
        omega = float(2 * math.pi * self.frequency)
        k = float(self.n_modes * math.pi / self.width)
        xs, ys = _sample_standing_wave_kernel(
            float(self.x), float(self.width), int(self.resolution), float(self._time),
            float(self.amplitude), omega, k, float(self.y),
        )
        pts = [self.resolve_point(xs[i], ys[i], surface, camera) for i in range(len(xs))]
        _draw_polyline_stroke(surface, pts, self.color, int(alpha), stroke)

        ax_l = self.resolve_point(self.x, self.y, surface, camera)
        ax_r = self.resolve_point(self.x + self.width, self.y, surface, camera)
        surface.draw_line((*self.color[:3], int(alpha * 0.25)), (float(ax_l[0]), float(ax_l[1])), (float(ax_r[0]), float(ax_r[1])), max(1.0, float(stroke * 0.5)))

        r = max(5.0, float(10.0 * zoom))
        if self.show_nodes:
            node_pts = [self.resolve_point(self.x + m * math.pi / k, self.y, surface, camera) for m in range(self.n_modes + 1)]
            _draw_marker_dots(surface, node_pts, self.node_color, alpha, r, self.label_font, "N", False)
        if self.show_antinodes:
            anti_pts = [self.resolve_point(self.x + (2 * m + 1) * math.pi / (2 * k), self.y, surface, camera) for m in range(self.n_modes)]
            _draw_marker_dots(surface, anti_pts, self.antinode_color, alpha, r, self.label_font, "AN", True)


expose_opts_signature(StandingWave.__init__, _STANDING_DEFAULTS)


class WaveAxis(Node):
    """Coordinate X/Y axis frame placed behind wave objects."""

    def __init__(self, x=-400, y=0, width=800, y_range=(-150, 150), x_label="x", y_label="A", font=None, tick_count=8, color=(80, 100, 120), scale: float = 1.0, **kwargs: Any):
        """Initializes horizontal width, vertical range, tick count, and optional labels."""
        super().__init__(x=x, y=y, scale=scale, color=color, **kwargs)
        self.width, self.y_range = width, (y_range[0], y_range[1])
        self.x_label, self.y_label = x_label, y_label
        self.font, self.tick_count = font, tick_count

    def draw(self, surface: Surface, camera=None) -> None:
        """Draws X/Y axes, tick marks, and axis labels directly onto ``surface``."""
        if not self.visible or self.opacity <= 0:
            return
        zoom = self.resolve_zoom(surface, camera)
        alpha = _clamp(self.opacity, 0, 255)
        col_a, tick_h = (*self.color[:3], alpha), max(3, int(8 * zoom))
        axis_stroke = max(1, int(round(2 * zoom)))

        xl_x, xl_y = self.resolve_point(self.x, self.y, surface, camera)
        xr_x, xr_y = self.resolve_point(self.x + self.width, self.y, surface, camera)
        yt_x, yt_y = self.resolve_point(self.x, self.y + self.y_range[1], surface, camera)
        yb_x, yb_y = self.resolve_point(self.x, self.y + self.y_range[0], surface, camera)
        surface.draw_line(col_a, (int(xl_x), int(xl_y)), (int(xr_x), int(xr_y)), axis_stroke)
        surface.draw_line(col_a, (int(yt_x), int(yt_y)), (int(yb_x), int(yb_y)), axis_stroke)

        for i in range(self.tick_count + 1):
            tx, ty = self.resolve_point(self.x + (i / self.tick_count) * self.width, self.y, surface, camera)
            surface.draw_line(col_a, (int(tx), int(ty) - tick_h), (int(tx), int(ty) + tick_h), axis_stroke)
        for i in range(-4, 5):
            ly = self.y + (i / 4) * (self.y_range[1] - self.y_range[0]) / 2
            tx, ty = self.resolve_point(self.x, ly, surface, camera)
            surface.draw_line(col_a, (int(tx) - tick_h, int(ty)), (int(tx) + tick_h, int(ty)), axis_stroke)

        if self.font:
            lbl = self.font.render(self.x_label, fgcolor=self.color)[0]
            lbl.set_alpha(alpha)
            surface.blit(lbl, (int(xr_x) + int(12 * zoom), int(xr_y) - int(12 * zoom)))
            lbl2 = self.font.render(self.y_label, fgcolor=self.color)[0]
            lbl2.set_alpha(alpha)
            surface.blit(lbl2, (int(yt_x) + int(12 * zoom), int(yt_y) - int(24 * zoom)))
