"""Overlay specification classes for line graphs: tangents, secants, projections, and intersections."""

from typing import Optional, Tuple


class _OverlayHighlightMixin:
    """Shared synchronized highlight state and setter for graph overlays."""

    def _init_highlight_opts(self, opts: dict) -> None:
        self.tag: Optional[str] = opts.pop("tag", None)
        self.highlight_intensity: float = max(0.0, float(opts.pop("highlight_intensity", 0.0)))
        self.highlight_color: Optional[Tuple[int, ...]] = opts.pop("highlight_color", None)
        self.highlight_part: str = str(opts.pop("highlight_part", "all"))

    def set_highlight(self, intensity: float, color=None, part: Optional[str] = None):
        """Sets synchronized highlight/pulse intensity, optional color, and sub-part."""
        self.highlight_intensity = max(0.0, float(intensity))
        if color is not None:
            self.highlight_color = tuple(color[:3])
        if part is not None:
            self.highlight_part = str(part)
        return self


def _validate_opts(cls_name: str, opts: dict) -> None:
    """Internal helper to validate opts."""
    if opts:
        unknown = ", ".join(sorted(opts))
        raise TypeError(f"{cls_name}() got unexpected keyword argument(s): {unknown}")


class Tangent(_OverlayHighlightMixin):
    """
    Differential tangent line for mathematical curve analysis.
    Supports animated target x_target, indicator contact dot, and dynamic slope readout HUD.
    """
    def __init__(
        self,
        series_index: int = 0,
        x_target: float = 0.0,
        length: int = 100,
        color=(255, 255, 255),
        **opts,
    ):
        """Initialize instance state."""
        self.series_index = series_index
        self.x_target = x_target
        self.length = length
        self.color = color
        self.line_width = opts.pop("line_width", 2.8)
        self.show_dot = opts.pop("show_dot", True)
        self.dot_radius = opts.pop("dot_radius", 5.0)
        self.dot_color = opts.pop("dot_color", None) or color
        self.show_slope = opts.pop("show_slope", False)
        self.slope_format = opts.pop("slope_format", "m = {slope:+.2f}")
        self.label_offset = opts.pop("label_offset", (14, -14))
        self.label_color = opts.pop("label_color", (255, 255, 255))
        self.font_size = opts.pop("font_size", 18)
        self.show_projections = opts.pop("show_projections", False)
        self._init_highlight_opts(opts)
        _validate_opts("Tangent", opts)


class Secant(_OverlayHighlightMixin):
    """
    Pedagogical secant line with delta-x, delta-y right triangle and secant slope readout.
    Constructs secant slope group with Δx, Δy right triangle and secant line.
    """
    def __init__(
        self,
        series_index: int = 0,
        x1: float = 0.0,
        x2: float = 1.0,
        color: Tuple = (255, 200, 50),
        **opts,
    ):
        """Initialize instance state."""
        self.series_index = series_index
        self.x1 = x1
        self.x2 = x2
        self.length = opts.pop("length", None)
        self.color = color
        self.line_width = opts.pop("line_width", 2.5)
        self.show_dots = opts.pop("show_dots", True)
        self.dot_radius = opts.pop("dot_radius", 5.0)
        self.show_triangle = opts.pop("show_triangle", True)
        self.triangle_color = opts.pop("triangle_color", (255, 180, 50))
        self.triangle_alpha = opts.pop("triangle_alpha", 0.25)
        self.show_slope = opts.pop("show_slope", True)
        self.slope_format = opts.pop("slope_format", "Δy/Δx = {slope:+.2f}")
        self.show_dx_dy_labels = opts.pop("show_dx_dy_labels", True)
        self.label_offset = opts.pop("label_offset", (16, -18))
        self.font_size = opts.pop("font_size", 18)
        self._init_highlight_opts(opts)
        _validate_opts("Secant", opts)


class ProjectionLines(_OverlayHighlightMixin):
    """
    Pedagogical projection drop lines from a point (x, f(x)) to the coordinate axes.
    Draws orthogonal guidelines from function curve to coordinate axes.
    """
    def __init__(
        self,
        series_index: int = 0,
        x_target: float = 0.0,
        color: Tuple = (180, 200, 230),
        **opts,
    ):
        """Initialize instance state."""
        self.series_index = series_index
        self.x_target = x_target
        self.show_x_line = opts.pop("show_x_line", True)
        self.show_y_line = opts.pop("show_y_line", True)
        self.color = color
        self.line_width = opts.pop("line_width", 1.5)
        self.dashed = opts.pop("dashed", True)
        self.show_dot = opts.pop("show_dot", True)
        self.dot_radius = opts.pop("dot_radius", 5.0)
        self.show_coordinates = opts.pop("show_coordinates", True)
        self.coord_format = opts.pop("coord_format", "({x:.2f}, {y:.2f})")
        self.label_offset = opts.pop("label_offset", (8, -16))
        self.font_size = opts.pop("font_size", 18)
        self._init_highlight_opts(opts)
        _validate_opts("ProjectionLines", opts)


class IntersectionMarker(_OverlayHighlightMixin):
    """Marker and optional coordinate HUD badge highlighting where two series intersect."""

    def __init__(
        self,
        s1: int,
        s2: int,
        color=(255, 255, 255),
        radius: int = 8,
        show_coordinates: bool = False,
        label_offset: Tuple[int, int] = (8, -16),
        font_size: int = 18,
        **opts,
    ):
        """Initialize instance state."""
        self.s1 = s1
        self.s2 = s2
        self.color = color
        self.radius = radius
        self.show_coordinates = show_coordinates
        self.label_offset = label_offset
        self.font_size = font_size
        self._init_highlight_opts(opts)
        _validate_opts("IntersectionMarker", opts)


__all__ = [
    "Tangent",
    "Secant",
    "ProjectionLines",
    "IntersectionMarker",
]
