"""Color, fill, stroke, edge, and grid mutator API mixin for _Shape3DBase."""

from typing import Any, Optional, Tuple

from .mesh import _clamp


class _Shape3DStyleMixin:
    """Provides fluent face, stroke, edge, and grid styling setters for 3D shapes."""

    def set_color(self, color: Tuple[int, int, int]) -> "_Shape3DStyleMixin":
        """Set both face and edge color simultaneously."""
        self.color = color
        self.fill_color = color
        self.edge_color = color
        self.grid_color = color
        if self.material is not None:
            r, g, b = [c / 255.0 for c in color[:3]]
            self.material.color = (r, g, b, self.material.color[3] if len(self.material.color) > 3 else 1.0)
            self.material.wire_color = (r, g, b, self.material.wire_color[3] if len(self.material.wire_color) > 3 else 1.0)
        self._geometry_dirty = True
        self._miter_dirty = True
        self._tube_dirty = True
        return self

    def set_fill(self, color: Optional[Tuple[int, int, int]] = None, opacity: Optional[float] = None) -> "_Shape3DStyleMixin":
        """Face fill configurator."""
        self.show_faces = True
        if color is not None:
            self.fill_color = color
            if self.material is not None:
                r, g, b = [c / 255.0 for c in color[:3]]
                self.material.color = (r, g, b, self.material.color[3] if len(self.material.color) > 3 else 1.0)
        if opacity is not None:
            self.face_alpha = int(_clamp(opacity * 255, 0, 255))
            if self.material is not None:
                self.material.opacity = float(opacity)
                self.material.base_opacity = float(opacity)
        self._geometry_dirty = True
        return self

    def set_stroke(self, color: Optional[Tuple[int, int, int]] = None, width: Optional[float] = None, opacity: Optional[float] = None) -> "_Shape3DStyleMixin":
        """Wireframe edge stroke configurator."""
        self.show_wireframe = True
        if color is not None:
            self.edge_color = color
            self.grid_color = color
            if self.material is not None:
                r, g, b = [c / 255.0 for c in color[:3]]
                self.material.wire_color = (r, g, b, self.material.wire_color[3] if len(self.material.wire_color) > 3 else 1.0)
        if width is not None:
            self.stroke_width = float(width)
            self.grid_width = float(width)
            if self.material is not None:
                self.material.wire_width = float(width)
        if opacity is not None:
            self.edge_alpha = int(_clamp(opacity * 255, 0, 255))
            self.grid_alpha = int(_clamp(opacity * 255, 0, 255))
            if self.material is not None and len(self.material.wire_color) >= 4:
                self.material.wire_color = (*self.material.wire_color[:3], float(opacity))
        self._geometry_dirty = True
        self._miter_dirty = True
        self._tube_dirty = True
        return self

    def set_edges(self, show: bool = True, color: Optional[Any] = None, colors: Optional[Any] = None, width: Optional[float] = None) -> "_Shape3DStyleMixin":
        """Decides whether or not to add edges for 3D shapes."""
        self.show_edges = show
        if colors is not None:
            self.set_edge_colors(colors)
        elif color is not None:
            self.set_edge_color(color)
        if width is not None:
            self.stroke_width = float(width)
            if self.material is not None:
                self.material.wire_width = float(width)
        self._geometry_dirty = True
        self._miter_dirty = True
        self._tube_dirty = True
        return self

    def set_grid(self, show: bool = True, color: Optional[Tuple[int, int, int]] = None, alpha: Optional[int] = None, width: Optional[float] = None, step: Optional[int] = None) -> "_Shape3DStyleMixin":
        """Decides whether or not to add grid for spheres and curved shapes."""
        self.show_grid = show
        if color is not None:
            self.set_grid_color(color)
        if alpha is not None:
            self.grid_alpha = int(alpha)
            self.edge_alpha = int(alpha)
        if width is not None:
            self.stroke_width = float(width)
            self.grid_width = float(width)
            if self.material is not None:
                self.material.wire_width = float(width)
        if step is not None:
            self.grid_step = max(1, int(step))
            self.lat_step = self.grid_step
            self.lon_step = self.grid_step
            self._rebuild()
        self._geometry_dirty = True
        return self

    def set_edge_color(self, color: Any) -> "_Shape3DStyleMixin":
        """Sets the edge color (RGB tuple, sequence of colors, or preset)."""
        if isinstance(color, (list, dict, str)) or callable(color):
            return self.set_edge_colors(color)
        self.edge_color = color
        self.grid_color = color
        self.edge_colors = None
        if self.material is not None:
            r, g, b = [c / 255.0 for c in color[:3]]
            self.material.wire_color = (r, g, b, self.material.wire_color[3] if len(self.material.wire_color) > 3 else 1.0)
        self._geometry_dirty = True
        self._miter_dirty = True
        self._tube_dirty = True
        return self

    def set_edge_colors(self, colors: Any) -> "_Shape3DStyleMixin":
        """Sets per-edge colors (list, 'rainbow'/'axes' preset, dict, or callable)."""
        self.edge_colors = colors
        self._geometry_dirty = True
        return self

    def set_grid_color(self, color: Tuple[int, int, int]) -> "_Shape3DStyleMixin":
        """Sets the grid color for curved shapes."""
        self.grid_color = color
        self.edge_color = color
        if self.material is not None:
            r, g, b = [c / 255.0 for c in color[:3]]
            self.material.wire_color = (r, g, b, self.material.wire_color[3] if len(self.material.wire_color) > 3 else 1.0)
        self._geometry_dirty = True
        self._miter_dirty = True
        self._tube_dirty = True
        return self


__all__ = ["_Shape3DStyleMixin"]
