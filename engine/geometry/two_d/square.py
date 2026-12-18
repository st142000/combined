"""2D square shape: Square2D."""

import math
from typing import Any, Optional

from .circles import Circle2D
from .rectangles import Rect2D


class Square2D(Rect2D):
    """Equal-sided rectangle (square) inheriting full stroke/fill, incircle, and corner label pipeline."""

    def __init__(
        self,
        side_length: Optional[float] = None,
        side: Optional[float] = None,
        width: Optional[float] = None,
        height: Optional[float] = None,
        **kwargs,
    ):
        """Initialize instance state."""
        s = 160.0
        if side_length is not None:
            s = float(side_length)
        elif side is not None:
            s = float(side)
        elif width is not None:
            s = float(width)
        elif height is not None:
            s = float(height)
        super().__init__(width=s, height=s, **kwargs)

    @property
    def side_length(self) -> float:
        """Side length."""
        return self._width

    @side_length.setter
    def side_length(self, val: float):
        """Side length."""
        v = float(val)
        self._width = v
        self._height = v

    @property
    def side(self) -> float:
        """Returns square side length."""
        return self._width

    @side.setter
    def side(self, val: float):
        """Sets uniform square side length."""
        self.side_length = val

    @property
    def width(self) -> float:
        """Returns square width (equal to side length)."""
        return self._width

    @width.setter
    def width(self, val: float):
        """Updates uniform square side length from width."""
        v = float(val)
        self._width = v
        self._height = v

    @property
    def height(self) -> float:
        """Returns square height (equal to side length)."""
        return self._height

    @height.setter
    def height(self, val: float):
        """Updates uniform square side length from height."""
        v = float(val)
        self._width = v
        self._height = v

    @property
    def inradius(self) -> float:
        """Inradius of the square (distance from center to midpoints of edges)."""
        return self._width / 2.0

    @property
    def circumradius(self) -> float:
        """Circumradius of the square (distance from center to vertices)."""
        return self._width * math.sqrt(2) / 2.0

    def get_inradius(self) -> float:
        """Return inradius."""
        return self.inradius

    def get_circumradius(self) -> float:
        """Return circumradius."""
        return self.circumradius

    def get_incircle(self, **kwargs) -> Any:
        """Returns the inscribed Circle2D tangent to all 4 edges."""
        params = {
            "x": self.x,
            "y": self.y,
            "radius": self.inradius,
            "scale": self.scale,
            "stroke_color": self.stroke_color,
            "stroke_width": self.stroke_width * 0.75,
        }
        params.update(kwargs)
        return Circle2D(**params)

    def get_circumcircle(self, **kwargs) -> Any:
        """Returns the circumscribed Circle2D passing through all 4 corners."""
        params = {
            "x": self.x,
            "y": self.y,
            "radius": self.circumradius,
            "scale": self.scale,
            "stroke_color": self.stroke_color,
            "stroke_width": self.stroke_width * 0.75,
        }
        params.update(kwargs)
        return Circle2D(**params)

    def surround(self, mobject: Any, buffer_factor: float = 1.2, buff: Optional[float] = None) -> "Square2D":
        """Surround."""
        super().surround(mobject, buffer_factor=buffer_factor, buff=buff)
        s = max(self._width, self._height)
        self._width = s
        self._height = s
        return self


__all__ = ["Square2D"]
