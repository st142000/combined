"""
Engine 2D Geometry Package
Modular, procedural 2D geometric shapes divided mathematically into:
  - circles: Circles, dots, and concentric rings
  - ellipses: Axis-aligned & rotated ellipses
  - arcs: Circular arcs, pie wedges, and annular sectors
  - rectangles: Rectangles, squares, rounded rectangles, surrounding boxes
  - triangles: Arbitrary and right triangles
  - polygons: Regular n-gons, stars, and arbitrary polygons
  - base: Shared _Shape2DBase class, antialiasing, polygon draw pipeline, and helpers
"""

from .base import _Shape2DBase
from engine.utils.math import clamp as _clamp, lerp_color as _lerp_color
from ._geom_helpers import (
    _alpha,
    _arc_points,
    compute_polygon_area,
    polygon_point_from_proportion,
)

from .circles import Circle2D
from .rings import Dot2D, Ring2D
from .ellipses import Ellipse2D
from .arcs import Arc2D
from .sectors import AnnularSector2D, Sector2D
from .rectangles import Rect2D
from .square import Square2D
from .rounded_rects import (
    RoundRect2D,
    SurroundingRect2D,
)
from .triangles import Triangle2D
from .right_triangle import RightTriangle2D
from .polygons import (
    RegularPolygon2D,
    Polygon2D,
)
from .stars import Star2D

__all__ = [
    # Base & Helpers
    "_Shape2DBase",
    "_clamp",
    "_alpha",
    "_lerp_color",
    "_arc_points",
    "compute_polygon_area",
    "polygon_point_from_proportion",
    # Curves & Conics
    "Circle2D",
    "Dot2D",
    "Ellipse2D",
    "Arc2D",
    "Sector2D",
    "AnnularSector2D",
    "Ring2D",
    # Planar Polygons
    "Rect2D",
    "Square2D",
    "RoundRect2D",
    "Triangle2D",
    "RightTriangle2D",
    "RegularPolygon2D",
    "Star2D",
    "Polygon2D",
    "SurroundingRect2D",
]
