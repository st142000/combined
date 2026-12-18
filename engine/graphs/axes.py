"""
Resolution-independent pedagogical coordinate axes system.
Supports linear and logarithmic scales, custom ticks, arrows, and Google Skia vector rendering.
"""

import importlib
import math
from typing import Callable, List, Optional, Tuple

from engine.core.surface import Surface
from engine.nodes import Node
from ._axes_helpers import (
    calculate_arrowhead_points as _helper_calc_arrowhead_points,
    compute_auto_step as _helper_auto_step,
    compute_linear_ticks as _helper_linear_ticks,
    compute_log_ticks as _helper_log_ticks,
    draw_axes_legend as _helper_draw_axes_legend,
    draw_axis_arrow as _helper_draw_axis_arrow,
    format_axis_tick as _helper_format_tick,
    get_arrowhead_length as _helper_get_arrowhead_length,
    is_in_arrowhead as _helper_is_in_arrowhead,
    scale_axis_forward as _helper_scale_forward,
    scale_axis_inverse as _helper_scale_inverse,
)
from ._axes_render import _AxesRenderMixin
from .palettes import _GraphProgressMixin


class Axes(_GraphProgressMixin, _AxesRenderMixin, Node):
    """Mathematical coordinate axes system with linear/log scales, ticks, and child factories."""

    _strict_progress_reset = True
    formula_duration = 0.0
    formula_size = 38
    _current_surface = axis_extend_x = axis_extend_x_right = axis_extend_y_top = None
    _drawn_full_on_disappear = True
    _WIDGET_FACTORIES: dict = {}
    _FACTORY_MODULES = {
        "LineGraph": ".functions", "Tangent": ".functions", "Secant": ".functions",
        "ProjectionLines": ".functions", "RiemannArea": ".riemann",
    }

    @classmethod
    def register_widget_factory(cls, name: str, widget_cls: type) -> None:
        """Register widget factory."""
        cls._WIDGET_FACTORIES[name] = widget_cls

    @classmethod
    def _get_widget_factory(cls, name: str) -> type:
        """Return widget factory."""
        if name not in cls._WIDGET_FACTORIES and name in cls._FACTORY_MODULES:
            importlib.import_module(cls._FACTORY_MODULES[name], package=__package__)
        return cls._WIDGET_FACTORIES[name]

    def __init__(self, x_min: float = -5.0, x_max: float = 5.0, y_min: float = -5.0, y_max: float = 5.0, width: int = 900, height: int = 1300, title: str = "", **kwargs):
        """Initialize instance state."""
        self.axes_duration = kwargs.pop("axes_duration", 0.8)
        self.graph_duration = kwargs.pop("graph_duration", 1.2)
        self.axes_progress: Optional[float] = kwargs.pop("axes_progress", None)
        self.graph_progress: Optional[float] = kwargs.pop("graph_progress", None)
        mobject_kwargs = {k: kwargs.pop(k) for k in ("x", "y", "pos", "color", "opacity", "scale", "rotation") if k in kwargs}
        super().__init__(**mobject_kwargs)
        use_gl = kwargs.pop("use_gl", None)
        self.use_gl = True if use_gl is None else bool(use_gl)
        self.axes_letter = kwargs.pop("axes_letter", False)
        self.title = title
        self.exclude_negative = kwargs.pop("exclude_negative", False)
        self.width, self.height = width, height
        self._init_reveal_state(
            progress=kwargs.pop("progress", None),
            animate=kwargs.pop("animate", None),
            start_time=kwargs.pop("start_time", None),
            duration=kwargs.pop("duration", None),
        )

        cfg = {
            "x_min": x_min, "x_max": x_max, "y_min": y_min, "y_max": y_max,
            "x_step": kwargs.pop("x_step", None), "y_step": kwargs.pop("y_step", None),
            "width": width, "height": height,
            "equal_aspect": kwargs.pop("equal_aspect", False),
            "axis_color": kwargs.pop("axis_color", (200, 210, 230)),
            "show_arrows": kwargs.pop("show_arrows", True),
            "x_label": kwargs.pop("x_label", ""), "y_label": kwargs.pop("y_label", ""),
            "show_labels": kwargs.pop("show_labels", True),
            "show_tick_labels": kwargs.pop("show_tick_labels", True),
        }
        self._init_ranges_and_steps(cfg, kwargs)
        self._init_tick_config(cfg, kwargs)
        self._init_labels_and_frame(cfg, kwargs)
        if kwargs:
            unknown = ", ".join(sorted(kwargs))
            raise TypeError(f"{self.__class__.__name__}() got unexpected keyword argument(s): {unknown}")

    def _init_ranges_and_steps(self, cfg: dict, opts: dict) -> None:
        """Internal helper to init ranges and steps."""
        self.x_min, self.x_max = cfg['x_min'], cfg['x_max']
        self.y_min, self.y_max = cfg['y_min'], cfg['y_max']
        self.z_min, self.z_max = opts.pop('z_min', -5.0), opts.pop('z_max', 5.0)
        x_scale, y_scale = opts.pop('x_scale', 'linear'), opts.pop('y_scale', 'linear')
        self.x_scale = x_scale if x_scale in ("linear", "log") else "linear"
        self.y_scale = y_scale if y_scale in ("linear", "log") else "linear"
        self.equal_aspect = cfg['equal_aspect']
        if self.x_scale == "log":
            self.x_min = max(self.x_min, 1e-9)
        if self.y_scale == "log":
            self.y_min = max(self.y_min, 1e-9)
        self.auto_scale = max(0.3, min(1.0, math.hypot(cfg['width'], cfg['height']) / math.hypot(900, 1300)))
        x_step, y_step, z_step = cfg['x_step'], cfg['y_step'], opts.pop('z_step', None)
        self.x_step = x_step if x_step is not None else (None if self.x_scale == "log" else self._auto_step(self.x_min, self.x_max))
        self.y_step = y_step if y_step is not None else (None if self.y_scale == "log" else self._auto_step(self.y_min, self.y_max))
        self.z_step = z_step if z_step is not None else self._auto_step(self.z_min, self.z_max)
        self.xticks, self.yticks, self.zticks = opts.pop('xticks', None), opts.pop('yticks', None), opts.pop('zticks', None)
        self.x_minor, self.y_minor = opts.pop('x_minor', 0), opts.pop('y_minor', 0)

    def _init_tick_config(self, cfg: dict, opts: dict) -> None:
        """Internal helper to init tick config."""
        self.axis_color = cfg['axis_color']
        self.axis_width = max(1.0, float(opts.pop('axis_width', 3.8)))
        self.tick_length = max(1.0, float(opts.pop('tick_length', 8.5)))
        self.tick_minor_length = max(1.0, float(opts.pop('tick_minor_length', 4.0)))
        tw = opts.pop('tick_width', None)
        self.tick_width = float(tw) if tw is not None else float(self.axis_width)
        self.tick_side = opts.pop('tick_side', 'both')
        self.show_tick_labels = cfg['show_tick_labels']
        self.tick_label_offset = max(2, int(opts.pop('tick_label_offset', 14)))
        xo, yo = opts.pop('x_tick_label_offset', None), opts.pop('y_tick_label_offset', None)
        self.x_tick_label_offset = int(xo) if xo is not None else None
        self.y_tick_label_offset = int(yo) if yo is not None else None
        self.tick_label_decimals = opts.pop('tick_label_decimals', 0)
        self.skip_zero_label = opts.pop('skip_zero_label', True)
        self.skip_zero_tick = opts.pop('skip_zero_tick', True)
        self.x_tick_formatter = opts.pop('x_tick_formatter', None)
        self.y_tick_formatter = opts.pop('y_tick_formatter', None)
        self.sci_threshold = opts.pop('sci_threshold', 1e5)
        tc = opts.pop('tick_color', None)
        self.tick_color = tc if tc is not None else self.axis_color
        self.tick_label_color = opts.pop('tick_label_color', (215, 228, 248))
        self.tick_font_size = max(9, int(opts.pop('tick_font_size', 28)))
        self.tick_alpha = opts.pop('tick_alpha', 1.0)

    def _init_labels_and_frame(self, cfg: dict, opts: dict) -> None:
        """Internal helper to init labels and frame."""
        self.show_x_axis = opts.pop('show_x_axis', True)
        self.show_y_axis = opts.pop('show_y_axis', True)
        self.axis_extend = max(0, int(opts.pop('axis_extend', 16)))
        self.axis_extend_negative = opts.pop('axis_extend_negative', None)
        self.axis_extend_x = opts.pop('axis_extend_x', None)
        self.axis_extend_x_left = opts.pop('axis_extend_x_left', None)
        self.axis_extend_x_right = opts.pop('axis_extend_x_right', None)
        self.axis_extend_y_top = opts.pop('axis_extend_y_top', None)
        self.axis_extend_y_bottom = opts.pop('axis_extend_y_bottom', None)
        self.show_arrows = cfg['show_arrows']
        self.arrow_size = max(6, int(opts.pop('arrow_size', 12)))
        self.x_label, self.y_label, self.z_label = cfg['x_label'], cfg['y_label'], opts.pop('z_label', '')
        self.label_color = opts.pop('label_color', (220, 230, 255))
        self.label_font_size = max(10, int(opts.pop('label_font_size', 34)))
        label_offset = opts.pop('label_offset', 12)
        if isinstance(label_offset, (tuple, list)) and len(label_offset) == 2:
            self.x_label_offset, self.y_label_offset = max(0, int(label_offset[0])), max(0, int(label_offset[1]))
            self.label_offset = self.x_label_offset
        else:
            off_val = max(0, int(float(label_offset)))
            self.x_label_offset = self.y_label_offset = self.label_offset = off_val
        self.show_labels = cfg['show_labels']
        self.origin_dot = opts.pop('origin_dot', True)
        self.origin_dot_radius = max(2, int(opts.pop('origin_dot_radius', 4)))
        odc = opts.pop('origin_dot_color', None)
        self.origin_dot_color = odc if odc is not None else self.axis_color
        self.origin_label = opts.pop('origin_label', '')
        self.show_z = opts.pop('show_z', False)
        self.z_angle = opts.pop('z_angle', 225.0)
        self.z_length_scale = opts.pop('z_length_scale', 0.6)
        self.box_mode = opts.pop('box_mode', False)
        bc = opts.pop('box_color', None)
        self.box_color = bc if bc is not None else self.axis_color
        bw = opts.pop('box_width', None)
        self.box_width = float(bw) if bw is not None else float(self.axis_width)
        self.x_axis_position = opts.pop('x_axis_position', 'origin')
        self.y_axis_position = opts.pop('y_axis_position', 'origin')
        self._init_grid_config(opts)

    def _init_grid_config(self, opts: dict) -> None:
        """Initializes opt-in Cartesian gridlines and styling defaults."""
        show_grid = bool(opts.pop('show_grid', False))
        sxg = opts.pop('show_x_grid', None)
        syg = opts.pop('show_y_grid', None)
        self.show_x_grid = bool(show_grid if sxg is None else sxg)
        self.show_y_grid = bool(show_grid if syg is None else syg)
        gc = opts.pop('grid_color', (45, 65, 100))
        self.grid_color = tuple(gc) if gc is not None else (45, 65, 100)
        self.grid_alpha = max(0.0, min(1.0, float(opts.pop('grid_alpha', 0.35))))
        self.grid_width = max(0.5, float(opts.pop('grid_width', 1.0)))
        gs = str(opts.pop('grid_style', 'solid')).strip().lower()
        self.grid_style = gs if gs in ('solid', 'dashed', 'dotted') else 'solid'
        self._grid_drawn_in_pass = False

    @property
    def show_grid(self) -> bool:
        """Whether X or Y Cartesian gridlines are enabled."""
        return bool(self.show_x_grid or self.show_y_grid)

    @show_grid.setter
    def show_grid(self, value: bool) -> None:
        enabled = bool(value)
        self.show_x_grid = enabled
        self.show_y_grid = enabled

    # ────────────────────────────────────────────────────────────────
    # Scale transforms (linear / log)
    # ────────────────────────────────────────────────────────────────

    @staticmethod
    def _scale_forward(v: float, v_min: float, v_max: float, scale: str) -> float:
        """Internal helper to scale forward."""
        return _helper_scale_forward(v, v_min, v_max, scale)

    @staticmethod
    def _scale_inverse(t: float, v_min: float, v_max: float, scale: str) -> float:
        """Internal helper to scale inverse."""
        return _helper_scale_inverse(t, v_min, v_max, scale)

    def _to_px(self, vx: float, vy: float, tl_x: float, tl_y: float, w_px: float, h_px: float) -> Tuple[int, int]:
        """Internal helper to to px."""
        tx = self._scale_forward(vx, self.x_min, self.x_max, self.x_scale)
        ty = self._scale_forward(vy, self.y_min, self.y_max, self.y_scale)
        return (int(round(tl_x + tx * w_px)), int(round(tl_y + h_px - ty * h_px)))

    def _to_px_float(self, vx: float, vy: float, tl_x: float, tl_y: float, w_px: float, h_px: float) -> Tuple[float, float]:
        """Internal helper to to px float."""
        tx = self._scale_forward(vx, self.x_min, self.x_max, self.x_scale)
        ty = self._scale_forward(vy, self.y_min, self.y_max, self.y_scale)
        return (float(tl_x + tx * w_px), float(tl_y + h_px - ty * h_px))

    def _compute_plot_rect(self, cx: float, cy: float, sc: float) -> Tuple[float, float, float, float]:
        """Returns (tl_x, tl_y, w_px, h_px), applying equal_aspect if enabled."""
        w_px, h_px = self.width * sc, self.height * sc
        if self.equal_aspect and self.x_scale == "linear" and self.y_scale == "linear":
            x_span = max(1e-9, self.x_max - self.x_min)
            y_span = max(1e-9, self.y_max - self.y_min)
            unit = min(w_px / x_span, h_px / y_span)
            w_px, h_px = unit * x_span, unit * y_span
        tl_x, tl_y = cx - w_px / 2, cy - h_px / 2
        return tl_x, tl_y, w_px, h_px

    def coords_to_world(self, vx: float, vy: float) -> Tuple[float, float]:
        """
        Converts data coordinates (vx, vy) to World Space coordinates (wx, wy).
        This position is in canonical World Space, completely independent of camera pan/zoom.
        """
        tl_x, tl_y, w_px, h_px = self._compute_plot_rect(self.x, self.y, self.scale)
        return self._to_px_float(vx, vy, tl_x, tl_y, w_px, h_px)

    def coords_to_px(self, vx: float, vy: float, camera=None, surface=None) -> Tuple[int, int]:
        """Coords to px."""
        fx, fy = self.coords_to_px_float(vx, vy, camera=camera, surface=surface)
        return int(round(fx)), int(round(fy))

    def coords_to_px_float(self, vx: float, vy: float, camera=None, surface=None) -> Tuple[float, float]:
        """Coords to px float."""
        eff_surface = surface if surface is not None else self._current_surface
        cx, cy, sc = self.resolve_screen_transform(eff_surface, camera)
        tl_x, tl_y, w_px, h_px = self._compute_plot_rect(cx, cy, sc)
        return self._to_px_float(vx, vy, tl_x, tl_y, w_px, h_px)

    def batch_coords_to_px_float(self, pts: List[Tuple[float, float]], camera=None, surface=None) -> List[Tuple[float, float]]:
        """High-performance batch coordinate projection: computes camera transform and scale factors once."""
        if not pts:
            return []
        eff_surface = surface if surface is not None else self._current_surface
        cx, cy, sc = self.resolve_screen_transform(eff_surface, camera)
        tl_x, tl_y, w_px, h_px = self._compute_plot_rect(cx, cy, sc)

        if self.x_scale == "linear" and self.y_scale == "linear":
            x_span = max(1e-9, self.x_max - self.x_min)
            y_span = max(1e-9, self.y_max - self.y_min)
            x_factor = w_px / x_span
            y_factor = h_px / y_span
            x_min = self.x_min
            y_min = self.y_min
            base_y = tl_y + h_px
            return [(tl_x + (vx - x_min) * x_factor, base_y - (vy - y_min) * y_factor) for vx, vy in pts]

        return [self._to_px_float(vx, vy, tl_x, tl_y, w_px, h_px) for vx, vy in pts]

    def px_to_coords(self, px: float, py: float, camera=None, surface=None) -> Tuple[float, float]:
        """Inverse of coords_to_px — convert screen pixels back to data coordinates."""
        eff_surface = surface if surface is not None else self._current_surface
        if camera is not None and camera is not False and hasattr(camera, "inverse_transform") and hasattr(camera, "base_zoom"):
            wx, wy = camera.inverse_transform(px, py)
            tl_x, tl_y, w_px, h_px = self._compute_plot_rect(self.x, self.y, self.scale)
            tx = (wx - tl_x) / w_px if w_px else 0.0
            ty = (tl_y + h_px - wy) / h_px if h_px else 0.0
        else:
            cx, cy, sc = self.resolve_screen_transform(eff_surface, camera)
            tl_x, tl_y, w_px, h_px = self._compute_plot_rect(cx, cy, sc)
            tx = (px - tl_x) / w_px if w_px else 0.0
            ty = (tl_y + h_px - py) / h_px if h_px else 0.0
        vx = self._scale_inverse(tx, self.x_min, self.x_max, self.x_scale)
        vy = self._scale_inverse(ty, self.y_min, self.y_max, self.y_scale)
        return vx, vy

    # ────────────────────────────────────────────────────────────────
    # Styled arrow primitives
    # ────────────────────────────────────────────────────────────────

    @staticmethod
    def _calculate_arrowhead_points(tip_x, tip_y, angle, size):
        """Internal helper to calculate arrowhead points."""
        return _helper_calc_arrowhead_points(tip_x, tip_y, angle, size)

    @staticmethod
    def get_arrowhead_length(arrowhead_size: float) -> float:
        """Returns the axial length of the arrowhead for a given size."""
        return _helper_get_arrowhead_length(arrowhead_size)

    @staticmethod
    def is_in_arrowhead(pos: float, start_pos: float, end_pos: float, arrowhead_size: float,
                         bidirectional: bool = False, pad: float = 2.0) -> bool:
        """Is in arrowhead."""
        return _helper_is_in_arrowhead(pos, start_pos, end_pos, arrowhead_size, bidirectional, pad)

    @staticmethod
    def draw_arrow(surface: Surface, start_x, start_y, end_x, end_y, color=(0, 255, 255), alpha=255,
                   thickness=5, arrowhead_size=20, progress=1.0, bidirectional=False):
        """Draw arrow."""
        return _helper_draw_axis_arrow(surface, start_x, start_y, end_x, end_y, color, alpha, thickness, arrowhead_size, progress, bidirectional)

    def _get_total_duration(self):
        """Return total duration."""
        return self.axes_duration + self.graph_duration + self.formula_duration

    def _get_reveal_duration(self) -> float:
        """Returns reveal duration for bare ``Axes`` (axes only) or full staged subclasses."""
        if self._reveal_duration is not None:
            return max(0.0, self._reveal_duration)
        if type(self) is Axes:
            return max(0.0, float(self.axes_duration))
        return max(0.0, float(self._get_total_duration()))

    def _stage_prog(self, start_dur: float, end_dur: Optional[float], zero_floor: bool) -> float:
        """Internal helper to stage prog."""
        p = max(0.0, min(1.0, float(self.progress)))
        if self._is_disappearing:
            return p
        total = self._get_total_duration()
        if total <= 0:
            return 1.0
        lo, hi = start_dur / total, (1.0 if end_dur is None else end_dur / total)
        if zero_floor and p <= lo:
            return 0.0
        if p >= hi:
            return 1.0
        return max(0.0, min(1.0, (p - lo) / (hi - lo))) if hi > lo else 1.0

    def _get_axes_prog(self):
        """Return axes prog."""
        if not self._is_disappearing and self.axes_progress is not None:
            return max(0.0, min(1.0, float(self.axes_progress)))
        if type(self) is Axes:
            return max(0.0, min(1.0, float(self.progress)))
        return self._stage_prog(0.0, self.axes_duration, zero_floor=False)

    def _get_graph_prog(self):
        """Return graph drawing progress, honoring explicit ``graph_progress`` when set."""
        if not self._is_disappearing and self.graph_progress is not None:
            return max(0.0, min(1.0, float(self.graph_progress)))
        return self._stage_prog(self.axes_duration, self.axes_duration + self.graph_duration, zero_floor=True)

    def _get_formula_prog(self):
        """Return formula prog."""
        return self._stage_prog(self.axes_duration + self.graph_duration, None, zero_floor=True)

    # ────────────────────────────────────────────────────────────────
    # Tick generation — linear + log
    # ────────────────────────────────────────────────────────────────

    def _ticks_for_axis(self, v_min: float, v_max: float, step: float, minor: int, explicit_ticks: list = None):
        """Internal helper to ticks for axis."""
        return _helper_linear_ticks(v_min, v_max, step, minor, explicit_ticks)

    def _ticks_for_axis_log(self, v_min: float, v_max: float, explicit_ticks: list = None):
        """Internal helper to ticks for axis log."""
        return _helper_log_ticks(v_min, v_max, explicit_ticks)

    def _format_tick(self, v: float, axis: str) -> str:
        """Formats axis tick value via shared formatter helper."""
        return _helper_format_tick(self, v, axis)

    # ────────────────────────────────────────────────────────────────
    # Legend — reusable across Axes, LineGraph, BarChart, ScatterPlot
    # ────────────────────────────────────────────────────────────────

    def draw_legend(self, surface: Surface, items: List[Tuple[str, Tuple]], camera=None,
                     anchor: str = "top-right", font_size: int = 22, box_size: int = 16,
                     spacing: int = 34, padding: int = 20, bg: bool = True):
        """Draw legend."""
        return _helper_draw_axes_legend(self, surface, items, camera, anchor, font_size, box_size, spacing, padding, bg)

    # ────────────────────────────────────────────────────────────────
    # Twin axes — secondary x/y axis factories
    # ────────────────────────────────────────────────────────────────

    def _child_reveal_kwargs(self, overrides: dict, child_progress: float, child_duration: Optional[float]) -> dict:
        """Resolves inherited reveal timing without clobbering explicit child opt-ins."""
        if overrides.get("start_time") is not None and "animate" not in overrides:
            child_animate = None
        elif self._auto_animate:
            child_animate = True
        elif getattr(self, "_animate_locked", False):
            child_animate = False
        else:
            child_animate = None
        res = {
            "animate": child_animate,
            "start_time": self._reveal_start_time,
            "duration": child_duration,
        }
        if (
            not self._auto_animate
            and "progress" not in overrides
            and not overrides.get("animate")
            and overrides.get("start_time") is None
            and (child_progress < 1.0 or getattr(self, "_is_disappearing", False))
        ):
            res["progress"] = child_progress
        return res

    def _make_twin(self, axis_color: Tuple, tick_label_color: Tuple, overrides: dict, **specific) -> "Axes":
        """Internal helper to make twin."""
        twin_dur = self._reveal_duration
        if twin_dur is not None and type(self) is not Axes:
            total = self._get_total_duration()
            twin_dur = twin_dur * (self.axes_duration / total) if total > 0 else 0.0

        params = dict(
            x=self.x, y=self.y, width=self.width, height=self.height, tick_side="positive",
            axis_color=axis_color, tick_color=axis_color, tick_label_color=tick_label_color,
            equal_aspect=self.equal_aspect, origin_dot=False, show_arrows=self.show_arrows,
            scale=self.scale, axes_duration=self.axes_duration,
            **self._child_reveal_kwargs(overrides, self._get_axes_prog(), twin_dur),
            **specific,
        )
        params.update(overrides)
        return Axes(**params)

    def twin_y(self, y_min: float, y_max: float, y_step: float = None,
               axis_color: Tuple = (255, 150, 80), tick_label_color: Tuple = (255, 150, 80),
               label: str = "", **overrides) -> "Axes":
        """Secondary y-axis sharing this axes' x-range on the right."""
        return self._make_twin(
            axis_color, tick_label_color, overrides,
            x_min=self.x_min, x_max=self.x_max, x_scale=self.x_scale,
            y_min=y_min, y_max=y_max, y_step=y_step, y_scale="linear",
            show_x_axis=False, y_axis_position="right", y_label=label,
        )

    def twin_x(self, x_min: float, x_max: float, x_step: float = None,
               axis_color: Tuple = (255, 150, 80), tick_label_color: Tuple = (255, 150, 80),
               label: str = "", **overrides) -> "Axes":
        """Secondary x-axis sharing this axes' y-range on top."""
        return self._make_twin(
            axis_color, tick_label_color, overrides,
            y_min=self.y_min, y_max=self.y_max, y_scale=self.y_scale,
            x_min=x_min, x_max=x_max, x_step=x_step, x_scale="linear",
            show_y_axis=False, x_axis_position="top", x_label=label,
        )

    # ────────────────────────────────────────────────────────────────
    # Axis ticks, gridlines & child plot factories
    # ────────────────────────────────────────────────────────────────

    @staticmethod
    def _auto_step(v_min: float, v_max: float, max_ticks: int = 8) -> float:
        """Internal helper to auto step."""
        return _helper_auto_step(v_min, v_max, max_ticks)

    def _get_axis_ticks_cached(self, axis: str):
        """Return (majors, minors) for 'x' or 'y', memoized across frames."""
        if axis == "x":
            v_min, v_max, step, minor = self.x_min, self.x_max, self.x_step, self.x_minor
            explicit, scale = self.xticks, self.x_scale
            key_attr, val_attr = "_cached_ticks_x_key", "_cached_ticks_x"
        else:
            v_min, v_max, step, minor = self.y_min, self.y_max, self.y_step, self.y_minor
            explicit, scale = self.yticks, self.y_scale
            key_attr, val_attr = "_cached_ticks_y_key", "_cached_ticks_y"

        explicit_key = tuple(explicit) if explicit is not None else None
        cache_key = (v_min, v_max, step, minor, explicit_key, scale)
        if getattr(self, key_attr, None) == cache_key:
            return getattr(self, val_attr)

        if scale == "log":
            ticks = self._ticks_for_axis_log(v_min, v_max, explicit)
        else:
            ticks = self._ticks_for_axis(v_min, v_max, step, minor, explicit)
        setattr(self, key_attr, cache_key)
        setattr(self, val_attr, ticks)
        return ticks

    def _compute_tick_offsets(self, tl: float, tls: float) -> Tuple[float, ...]:
        """Internal helper to compute tick offsets."""
        if self.tick_side == "both":
            return (-tl, tl, -tl, tl, -tls, tls, -tls, tls)
        if self.tick_side == "positive":
            return (-tl, 0, 0, tl, -tls, 0, 0, tls)
        return (0, tl, -tl, 0, 0, tls, -tls, 0)

    def input_to_graph_point(self, x: float, func: Callable[[float], float], camera=None) -> Tuple[int, int]:
        """Maps an analytical input x to its projected screen point (px, py) on the curve f(x)."""
        return self.coords_to_px(x, func(x), camera)

    def _child_axes_kwargs(self, **overrides) -> dict:
        """Internal helper to build child widget coordinate kwargs."""
        is_bare_with_dur = (type(self) is Axes) and (self._reveal_duration is not None)
        merged = {
            "x": self.x, "y": self.y, "width": self.width, "height": self.height,
            "x_min": self.x_min, "x_max": self.x_max, "y_min": self.y_min, "y_max": self.y_max,
            "x_scale": self.x_scale, "y_scale": self.y_scale, "equal_aspect": self.equal_aspect, "scale": self.scale,
            "axes_duration": self._reveal_duration if is_bare_with_dur else self.axes_duration,
            "graph_duration": self.graph_duration,
            "show_grid": self.show_grid,
            "show_x_grid": self.show_x_grid if "show_grid" not in overrides else overrides["show_grid"],
            "show_y_grid": self.show_y_grid if "show_grid" not in overrides else overrides["show_grid"],
            "grid_color": self.grid_color,
            "grid_alpha": self.grid_alpha,
            "grid_width": self.grid_width,
            "grid_style": self.grid_style,
            **self._child_reveal_kwargs(overrides, self.progress, None if is_bare_with_dur else self._reveal_duration),
        }
        merged.update(overrides)
        return merged

    _SERIES_ONLY_PLOT_KEYS = ("label", "palette", "fill_colors", "formula", "formula_glow", "preamble", "setup")

    def _build_plot_series(self, base: dict, color: Optional[Tuple], default_color: Tuple, kwargs: dict) -> dict:
        """Pops series-only keys from ``kwargs`` and resolves explicit or fallback series styling."""
        s = dict(base)
        for k in self._SERIES_ONLY_PLOT_KEYS:
            if k in kwargs:
                val = kwargs.pop(k)
                if k == "palette" and val is None:
                    continue
                s[k] = val
        if color is not None:
            s["color"] = color
        elif "palette" not in s:
            s["color"] = default_color
        s.update({k: v for k, v in kwargs.items() if k in ("line_width", "glow")})
        return s

    def plot(self, func: Callable[[float], float], color: Optional[Tuple] = None, **kwargs):
        """Creates a continuous curve line graph conforming to this coordinate system."""
        s = self._build_plot_series({"func": func}, color, (0, 240, 255), kwargs)
        return self._get_widget_factory("LineGraph")(**self._child_axes_kwargs(series=[s], **kwargs))

    def plot_derivative(self, func: Callable[[float], float], h: float = 1e-5, color: Optional[Tuple] = None, **kwargs):
        """Numerically plots the derivative f'(x) using central differences."""
        if color is None and kwargs.get("palette") is None:
            color = (255, 120, 220)
        return self.plot(lambda x: (func(x + h) - func(x - h)) / (2.0 * h), color=color, **kwargs)

    def plot_parametric(self, x_func: Callable[[float], float], y_func: Callable[[float], float],
                        t_min: Optional[float] = None, t_max: Optional[float] = None,
                        color: Optional[Tuple] = None, **kwargs):
        """Plots a parametric curve (x(t), y(t)) over [t_min, t_max]."""
        base = {
            "parametric": True, "x_func": x_func, "y_func": y_func,
            "t_min": t_min if t_min is not None else self.x_min,
            "t_max": t_max if t_max is not None else self.x_max,
        }
        s = self._build_plot_series(base, color, (255, 200, 50), kwargs)
        return self._get_widget_factory("LineGraph")(**self._child_axes_kwargs(series=[s], **kwargs))

    def get_tangent(self, series_index: int = 0, x_target: float = 0.0, **kwargs):
        """Factory for differential tangent lines."""
        return self._get_widget_factory("Tangent")(series_index=series_index, x_target=x_target, **kwargs)

    def get_secant(self, series_index: int = 0, x1: float = 0.0, x2: float = 1.0, **kwargs):
        """Factory for secant slope groups with right triangle and labels."""
        return self._get_widget_factory("Secant")(series_index=series_index, x1=x1, x2=x2, **kwargs)

    def get_riemann_area(self, func: Callable[[float], float], a: float, b: float, n: float = 10.0, **kwargs):
        """Factory for definite integral Riemann sum slabs and trapezoids."""
        return self._get_widget_factory("RiemannArea")(func=func, a=a, b=b, n=n, **self._child_axes_kwargs(**kwargs))

    def get_projection_lines(self, x_target: float, series_index: int = 0, **kwargs):
        """Factory for projection drop lines to the axes."""
        return self._get_widget_factory("ProjectionLines")(series_index=series_index, x_target=x_target, **kwargs)

__all__ = ["Axes"]


