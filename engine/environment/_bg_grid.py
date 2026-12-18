"""Studio mathematical graph paper and coordinate plane background generator."""

import math
from typing import Any, Callable, Dict, List, Optional, Tuple, Union
import skia

from engine.core.surface import Surface
from engine.utils.opts import expose_opts_signature, extract_opts
from ._bg_base import AnimatedBackground, STUDIO_THEMES, _bake_dithered_backdrop, _resolve_surface_size

__all__ = ["MathGridBackground"]

_GRID_OPT_DEFAULTS: Dict[str, Any] = {
    "style": "lines",
    "theme": "midnight",
    "bg_color": None,
    "line_color": None,
    "cell_size": 60,
    "subdivisions": 3,
    "major_every": 4,
    "micro_opacity": None,
    "minor_opacity": 0.42,
    "major_opacity": 0.75,
    "show_axes": False,
    "show_ticks": False,
    "axis_opacity": 0.85,
    "pulse_speed": 0.015,
    "pulse_amount": 0.03,
    "vignette": False,
    "vignette_amount": 0.45,
    "vignette_inner": 0.45,
    "spotlight": False,
    "spotlight_pos": (0.5, 0.5),
    "transparent": False,
    "scale": None,
}


class MathGridBackground(AnimatedBackground):
    """Refined studio mathematical graph paper and coordinate plane backdrop."""

    def __init__(self, width: int, height: int, **opts: Any):
        """Precomputes grid paths/points and bakes static or pulsing grid layers."""
        st = extract_opts(opts, _GRID_OPT_DEFAULTS, "MathGridBackground")
        super().__init__(width, height, st["scale"])
        th = STUDIO_THEMES.get(st["theme"], STUDIO_THEMES["midnight"])
        self.style = st["style"].lower()
        self.bg_color = st["bg_color"] or th["bg"]
        self.line_color = st["line_color"] or th["primary"]
        minor_op = st["minor_opacity"]
        micro_op = st["micro_opacity"] if st["micro_opacity"] is not None else max(0.01, min(1.0, minor_op * 0.45))

        self.subdivisions = max(1, st["subdivisions"])
        self.major_every = max(1, st["major_every"])
        self.micro_opacity = max(0.01, min(1.0, micro_op))
        self.minor_opacity = max(0.01, min(1.0, minor_op))
        self.major_opacity = max(0.02, min(1.0, st["major_opacity"]))
        self.axis_opacity = max(0.05, min(1.0, st["axis_opacity"]))
        self.show_axes = st["show_axes"]
        self.show_ticks = st["show_ticks"]
        self.pulse_speed = st["pulse_speed"]
        self.pulse_amount = st["pulse_amount"]
        self.has_vignette = st["vignette"]
        self.has_spotlight = st["spotlight"]
        self.transparent = bool(st["transparent"])

        self.cell_size = max(4.0, float(st["cell_size"] * (1.0 + (self.scale - 1.0) * 0.25)))
        self.cx, self.cy = float(self.width) * 0.5, float(self.height) * 0.5
        self._init_paints_and_stage(th, st["spotlight_pos"], st["vignette_amount"], st["vignette_inner"])
        self._build_grid_geometry()
        self._finalize_baked_layers()

    expose_opts_signature(__init__, _GRID_OPT_DEFAULTS)

    def _init_paints_and_stage(
        self,
        th: Dict[str, Tuple[int, int, int]],
        spotlight_pos: Tuple[float, float],
        vignette_amount: float,
        vignette_inner: float,
    ) -> None:
        """Initializes spotlight, vignette, and line/dot Skia paints."""
        if self.has_spotlight:
            sp = skia.Point(float(self.width * spotlight_pos[0]), float(self.height * spotlight_pos[1]))
            spot_shader = skia.GradientShader.MakeRadial(
                sp, float(math.hypot(self.width, self.height) * 0.65),
                [skia.ColorSetARGB(255, *th["focal"]), skia.ColorSetARGB(255, *self.bg_color)],
                [0.0, 1.0], skia.TileMode.kClamp,
            )
            self._spotlight_paint = skia.Paint(Shader=spot_shader)

        if self.has_vignette:
            v_shader = skia.GradientShader.MakeRadial(
                skia.Point(self.cx, self.cy), float(math.hypot(self.cx, self.cy)),
                [skia.ColorSetARGB(0, 0, 0, 0), skia.ColorSetARGB(int(255.0 * vignette_amount), 0, 0, 0)],
                [vignette_inner, 1.0], skia.TileMode.kClamp,
            )
            self._vignette_paint = skia.Paint(Shader=v_shader)

        sc = self.scale
        self._micro_paint = skia.Paint(AntiAlias=True, Style=skia.Paint.kStroke_Style, StrokeWidth=max(0.5, 0.70 * sc))
        self._minor_paint = skia.Paint(AntiAlias=True, Style=skia.Paint.kStroke_Style, StrokeWidth=max(0.8, 1.05 * sc))
        self._major_paint = skia.Paint(AntiAlias=True, Style=skia.Paint.kStroke_Style, StrokeWidth=max(1.2, 1.50 * sc))
        self._axis_paint = skia.Paint(AntiAlias=True, Style=skia.Paint.kStroke_Style, StrokeWidth=max(1.4, 1.80 * sc))
        self._ticks_paint = skia.Paint(AntiAlias=True, Style=skia.Paint.kStroke_Style, StrokeWidth=max(1.2, 1.50 * sc))

    def _build_point_grid(self, crosses: bool) -> None:
        """Builds point/cross geometry anchored at stage center."""
        cs, cx, cy = self.cell_size, self.cx, self.cy
        dot_rad = max(1.0, 1.4 * self.scale)
        self._minor_dot_paint = skia.Paint(
            AntiAlias=True, StrokeWidth=(max(1.0, 1.5 * self.scale) if crosses else dot_rad * 2.0), StrokeCap=skia.Paint.kRound_Cap,
        )
        self._major_dot_paint = skia.Paint(AntiAlias=True, StrokeWidth=dot_rad * 3.2, StrokeCap=skia.Paint.kRound_Cap)
        arm = max(2.5, 4.0 * self.scale)

        for kx in range(math.floor((0.0 - cx) / cs), math.ceil((float(self.width) - cx) / cs) + 1):
            xf = cx + kx * cs
            if not (0.0 <= xf <= float(self.width)):
                continue
            is_mc = (kx % self.major_every == 0)
            for ky in range(math.floor((0.0 - cy) / cs), math.ceil((float(self.height) - cy) / cs) + 1):
                yf = cy + ky * cs
                if not (0.0 <= yf <= float(self.height)):
                    continue
                if is_mc and (ky % self.major_every == 0):
                    if crosses:
                        self._major_path.moveTo(xf - arm, yf)
                        self._major_path.lineTo(xf + arm, yf)
                        self._major_path.moveTo(xf, yf - arm)
                        self._major_path.lineTo(xf, yf + arm)
                    else:
                        self._major_dots.append(skia.Point(xf, yf))
                else:
                    self._minor_dots.append(skia.Point(xf, yf))

    def _build_line_grid_axis(self, horizontal: bool) -> None:
        """Populates vertical or horizontal lines outward from stage center."""
        subdiv, cs = self.subdivisions, self.cell_size
        micro_step = cs / float(subdiv)
        major_idx = subdiv * self.major_every
        center = self.cy if horizontal else self.cx
        span = float(self.height if horizontal else self.width)
        other_span = float(self.width if horizontal else self.height)
        other_c = self.cx if horizontal else self.cy
        minor_t, major_t = 4.0 * self.scale, 8.0 * self.scale

        for idx in range(math.floor((0.0 - center) / micro_step), math.ceil((span - center) / micro_step) + 1):
            coord = center + idx * micro_step
            if not (0.0 <= coord <= span):
                continue
            if idx == 0 and self.show_axes:
                self._axis_path.moveTo(0.0 if horizontal else coord, coord if horizontal else 0.0)
                self._axis_path.lineTo(other_span if horizontal else coord, coord if horizontal else other_span)
                continue
            target_path = None
            tick_len = 0.0
            if idx % major_idx == 0:
                target_path, tick_len = self._major_path, major_t
            elif idx % subdiv == 0:
                target_path, tick_len = self._minor_path, minor_t
            elif subdiv > 1:
                target_path = self._micro_path
            if target_path is not None:
                target_path.moveTo(0.0 if horizontal else coord, coord if horizontal else 0.0)
                target_path.lineTo(other_span if horizontal else coord, coord if horizontal else other_span)
            if tick_len > 0.0 and self.show_ticks and self.show_axes:
                self._ticks_path.moveTo(other_c - tick_len if horizontal else coord, coord if horizontal else other_c - tick_len)
                self._ticks_path.lineTo(other_c + tick_len if horizontal else coord, coord if horizontal else other_c + tick_len)

    def _build_grid_geometry(self) -> None:
        """Builds paths and point lists according to the configured grid style."""
        self._micro_path, self._minor_path = skia.Path(), skia.Path()
        self._major_path, self._axis_path, self._ticks_path = skia.Path(), skia.Path(), skia.Path()
        self._minor_dots: List[skia.Point] = []
        self._major_dots: List[skia.Point] = []

        if self.style == "dots":
            self._build_point_grid(crosses=False)
        elif self.style == "crosses":
            self._build_point_grid(crosses=True)
        else:
            self._build_line_grid_axis(horizontal=False)
            self._build_line_grid_axis(horizontal=True)

    def _finalize_baked_layers(self) -> None:
        """Pre-bakes backdrop image and optional pulsing grid tier images."""
        w_int, h_int = max(1, int(round(self.width))), max(1, int(round(self.height)))
        if self.transparent:
            backdrop_surf = skia.Surface(w_int, h_int)
            backdrop_surf.getCanvas().clear(skia.ColorTRANSPARENT)
        else:
            backdrop_surf = _bake_dithered_backdrop(
                width=w_int, height=h_int,
                base_paint=self._spotlight_paint if self.has_spotlight else None,
                vignette_paint=self._vignette_paint if self.has_vignette else None,
                bg_color=self.bg_color, dither=(self.has_spotlight or self.has_vignette),
            )
        self._grid_layer_paint = skia.Paint(AntiAlias=False)
        self._grid_layers: Optional[Dict[str, Optional[skia.Image]]] = None
        if self.pulse_speed <= 0.0:
            self._draw_grid_geometry(
                backdrop_surf.getCanvas(),
                int(255.0 * self.micro_opacity), int(255.0 * self.minor_opacity),
                int(255.0 * self.major_opacity), int(255.0 * self.axis_opacity),
            )
            self._backdrop_img = backdrop_surf.makeImageSnapshot()
        else:
            self._backdrop_img = None if self.transparent else backdrop_surf.makeImageSnapshot()
            self._grid_layers = self._bake_pulsing_grid_layers(w_int, h_int)

    def _bake_single_layer(self, w: int, h: int, draw_fn: Callable[[skia.Canvas], None]) -> Optional[skia.Image]:
        """Rasters one transparent layer image using ``draw_fn``."""
        surf = skia.Surface(w, h)
        c = surf.getCanvas()
        c.clear(skia.ColorTRANSPARENT)
        draw_fn(c)
        return surf.makeImageSnapshot()

    def _draw_dots_layer(self, canvas: skia.Canvas, points: List[skia.Point], paint: skia.Paint, col: int) -> None:
        """Draws a point list with explicit color."""
        paint.setColor(col)
        canvas.drawPoints(skia.Canvas.kPoints_PointMode, points, paint)

    def _draw_path_layer(self, canvas: skia.Canvas, path: skia.Path, paint: skia.Paint, col: int) -> None:
        """Draws a path layer with explicit color."""
        paint.setColor(col)
        canvas.drawPath(path, paint)

    def _draw_axis_bundle(self, canvas: skia.Canvas, full_col: int) -> None:
        """Draws axes, optional tick marks, and center origin indicator."""
        self._draw_path_layer(canvas, self._axis_path, self._axis_paint, full_col)
        if self.show_ticks:
            self._draw_path_layer(canvas, self._ticks_path, self._ticks_paint, full_col)
        canvas.drawCircle(float(self.cx), float(self.cy), 3.5 * self.scale, self._axis_paint)

    def _bake_pulsing_grid_layers(self, w: int, h: int) -> Dict[str, Optional[skia.Image]]:
        """Pre-bakes separate micro/minor/major/axis tier images for per-frame breathing alpha."""
        full_col = skia.ColorSetARGB(255, *self.line_color)
        layers: Dict[str, Optional[skia.Image]] = {"micro": None, "minor": None, "major": None, "axis": None}
        if self.style in ("dots", "crosses") and self._minor_dots:
            layers["minor"] = self._bake_single_layer(w, h, lambda c: self._draw_dots_layer(c, self._minor_dots, self._minor_dot_paint, full_col))
        if self.style == "dots" and self._major_dots:
            layers["major"] = self._bake_single_layer(w, h, lambda c: self._draw_dots_layer(c, self._major_dots, self._major_dot_paint, full_col))
        elif self.style == "crosses":
            layers["major"] = self._bake_single_layer(w, h, lambda c: self._draw_path_layer(c, self._major_path, self._major_paint, full_col))
        elif self.style not in ("dots", "crosses"):
            if self.subdivisions > 1:
                layers["micro"] = self._bake_single_layer(w, h, lambda c: self._draw_path_layer(c, self._micro_path, self._micro_paint, full_col))
            layers["minor"] = self._bake_single_layer(w, h, lambda c: self._draw_path_layer(c, self._minor_path, self._minor_paint, full_col))
            layers["major"] = self._bake_single_layer(w, h, lambda c: self._draw_path_layer(c, self._major_path, self._major_paint, full_col))
            if self.show_axes:
                layers["axis"] = self._bake_single_layer(w, h, lambda c: self._draw_axis_bundle(c, full_col))
        return layers

    def _draw_grid_geometry(self, canvas: skia.Canvas, micro_a: int, minor_a: int, major_a: int, axis_a: int) -> None:
        """Fallback vector stroke path for non-native canvas resolutions."""
        col = self.line_color
        if self.style == "dots":
            if self._minor_dots:
                self._draw_dots_layer(canvas, self._minor_dots, self._minor_dot_paint, skia.ColorSetARGB(minor_a, *col))
            if self._major_dots:
                self._draw_dots_layer(canvas, self._major_dots, self._major_dot_paint, skia.ColorSetARGB(major_a, *col))
            return
        if self.style == "crosses":
            if self._minor_dots:
                self._draw_dots_layer(canvas, self._minor_dots, self._minor_dot_paint, skia.ColorSetARGB(minor_a, *col))
            self._draw_path_layer(canvas, self._major_path, self._major_paint, skia.ColorSetARGB(major_a, *col))
            return
        if self.subdivisions > 1:
            self._draw_path_layer(canvas, self._micro_path, self._micro_paint, skia.ColorSetARGB(micro_a, *col))
        self._draw_path_layer(canvas, self._minor_path, self._minor_paint, skia.ColorSetARGB(minor_a, *col))
        self._draw_path_layer(canvas, self._major_path, self._major_paint, skia.ColorSetARGB(major_a, *col))
        if self.show_axes:
            self._draw_axis_bundle(canvas, skia.ColorSetARGB(axis_a, *col))

    def draw(self, surface: Union[Surface, skia.Canvas], frame: int = 0, time_sec: Optional[float] = None) -> None:
        """Draws baked grid backdrop and composited breathing tiers onto ``surface``."""
        canvas = getattr(surface, "canvas", surface)
        surf_w, surf_h = _resolve_surface_size(surface, self.width, self.height)
        exact_res = (self._backdrop_img is not None and surf_w == self._backdrop_img.width() and surf_h == self._backdrop_img.height()) or (self._backdrop_img is None and surf_w == self.width and surf_h == self.height)
        if self._backdrop_img is not None:
            if exact_res:
                canvas.drawImage(self._backdrop_img, 0.0, 0.0)
            else:
                canvas.drawImageRect(
                    self._backdrop_img,
                    skia.Rect.MakeWH(float(surf_w), float(surf_h)),
                    skia.SamplingOptions(skia.FilterMode.kLinear),
                )
        if self._grid_layers is None:
            return

        eff_frame = float(time_sec) * 60.0 if time_sec is not None else float(frame)
        pulse = math.sin(eff_frame * self.pulse_speed) * self.pulse_amount if self.pulse_speed > 0.0 else 0.0
        alphas = {
            "micro": int(255.0 * max(0.01, min(1.0, self.micro_opacity + pulse * 0.4))),
            "minor": int(255.0 * max(0.01, min(1.0, self.minor_opacity + pulse * 0.8))),
            "major": int(255.0 * max(0.02, min(1.0, self.major_opacity + pulse * 1.2))),
            "axis": int(255.0 * max(0.05, min(1.0, self.axis_opacity + pulse * 0.6))),
        }
        if exact_res:
            for name, alpha in alphas.items():
                layer = self._grid_layers.get(name)
                if layer is not None and alpha > 0:
                    self._grid_layer_paint.setAlpha(alpha)
                    canvas.drawImage(layer, 0.0, 0.0, paint=self._grid_layer_paint)
            return
        canvas.save()
        canvas.scale(float(surf_w) / float(self.width), float(surf_h) / float(self.height))
        self._draw_grid_geometry(canvas, alphas["micro"], alphas["minor"], alphas["major"], alphas["axis"])
        canvas.restore()
