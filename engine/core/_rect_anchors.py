"""Property and subpixel positional anchor accessors for ``Rect``."""

from typing import Tuple

__all__ = ["RECT_ANCHOR_ATTRS", "_RectAnchorsMixin"]

RECT_ANCHOR_ATTRS = frozenset({
    "x", "y", "center", "centerx", "centery",
    "left", "right", "top", "bottom",
    "topleft", "topright", "bottomleft", "bottomright",
    "midtop", "midbottom", "midleft", "midright",
})


class _RectAnchorsMixin:
    """Mixin providing subpixel float coordinate and anchor properties on ``Rect``."""

    __slots__ = ()

    @property
    def x(self) -> float:
        """Left x-coordinate."""
        return self._x

    @x.setter
    def x(self, val: float) -> None:
        """Set left x-coordinate."""
        self._x = float(val)

    @property
    def y(self) -> float:
        """Top y-coordinate."""
        return self._y

    @y.setter
    def y(self, val: float) -> None:
        """Set top y-coordinate."""
        self._y = float(val)

    @property
    def w(self) -> float:
        """Rectangle width clamped to non-negative."""
        return self._w

    @w.setter
    def w(self, val: float) -> None:
        """Set rectangle width (clamped >= 0)."""
        self._w = max(0.0, float(val))

    @property
    def h(self) -> float:
        """Rectangle height clamped to non-negative."""
        return self._h

    @h.setter
    def h(self, val: float) -> None:
        """Set rectangle height (clamped >= 0)."""
        self._h = max(0.0, float(val))

    @property
    def width(self) -> float:
        """Alias for ``w``."""
        return self._w

    @width.setter
    def width(self, val: float) -> None:
        """Set width via alias ``width``."""
        self._w = max(0.0, float(val))

    @property
    def height(self) -> float:
        """Alias for ``h``."""
        return self._h

    @height.setter
    def height(self, val: float) -> None:
        """Set height via alias ``height``."""
        self._h = max(0.0, float(val))

    @property
    def left(self) -> float:
        """Left edge x-coordinate."""
        return self._x

    @left.setter
    def left(self, val: float) -> None:
        """Shift left edge without changing width."""
        self._x = float(val)

    @property
    def right(self) -> float:
        """Right edge x-coordinate."""
        return self._x + self._w

    @right.setter
    def right(self, val: float) -> None:
        """Shift right edge without changing width."""
        self._x = float(val) - self._w

    @property
    def top(self) -> float:
        """Top edge y-coordinate."""
        return self._y

    @top.setter
    def top(self, val: float) -> None:
        """Shift top edge without changing height."""
        self._y = float(val)

    @property
    def bottom(self) -> float:
        """Bottom edge y-coordinate."""
        return self._y + self._h

    @bottom.setter
    def bottom(self, val: float) -> None:
        """Shift bottom edge without changing height."""
        self._y = float(val) - self._h

    @property
    def centerx(self) -> float:
        """Horizontal center x-coordinate."""
        return self._x + self._w * 0.5

    @centerx.setter
    def centerx(self, val: float) -> None:
        """Center horizontally around ``val``."""
        self._x = float(val) - self._w * 0.5

    @property
    def centery(self) -> float:
        """Vertical center y-coordinate."""
        return self._y + self._h * 0.5

    @centery.setter
    def centery(self, val: float) -> None:
        """Center vertically around ``val``."""
        self._y = float(val) - self._h * 0.5

    @property
    def center(self) -> Tuple[float, float]:
        """Center point ``(centerx, centery)``."""
        return (self.centerx, self.centery)

    @center.setter
    def center(self, val: Tuple[float, float]) -> None:
        """Move rect so center aligns with ``val``."""
        self.centerx = float(val[0])
        self.centery = float(val[1])

    @property
    def topleft(self) -> Tuple[float, float]:
        """Top-left corner ``(x, y)``."""
        return (self._x, self._y)

    @topleft.setter
    def topleft(self, val: Tuple[float, float]) -> None:
        """Move top-left corner to ``val``."""
        self._x = float(val[0])
        self._y = float(val[1])

    @property
    def bottomleft(self) -> Tuple[float, float]:
        """Bottom-left corner ``(x, bottom)``."""
        return (self._x, self._y + self._h)

    @bottomleft.setter
    def bottomleft(self, val: Tuple[float, float]) -> None:
        """Move bottom-left corner to ``val``."""
        self._x = float(val[0])
        self._y = float(val[1]) - self._h

    @property
    def topright(self) -> Tuple[float, float]:
        """Top-right corner ``(right, y)``."""
        return (self._x + self._w, self._y)

    @topright.setter
    def topright(self, val: Tuple[float, float]) -> None:
        """Move top-right corner to ``val``."""
        self._x = float(val[0]) - self._w
        self._y = float(val[1])

    @property
    def bottomright(self) -> Tuple[float, float]:
        """Bottom-right corner ``(right, bottom)``."""
        return (self._x + self._w, self._y + self._h)

    @bottomright.setter
    def bottomright(self, val: Tuple[float, float]) -> None:
        """Move bottom-right corner to ``val``."""
        self._x = float(val[0]) - self._w
        self._y = float(val[1]) - self._h

    @property
    def midtop(self) -> Tuple[float, float]:
        """Midpoint of top edge."""
        return (self._x + self._w * 0.5, self._y)

    @midtop.setter
    def midtop(self, val: Tuple[float, float]) -> None:
        """Align midpoint of top edge to ``val``."""
        self.centerx = float(val[0])
        self._y = float(val[1])

    @property
    def midbottom(self) -> Tuple[float, float]:
        """Midpoint of bottom edge."""
        return (self._x + self._w * 0.5, self._y + self._h)

    @midbottom.setter
    def midbottom(self, val: Tuple[float, float]) -> None:
        """Align midpoint of bottom edge to ``val``."""
        self.centerx = float(val[0])
        self._y = float(val[1]) - self._h

    @property
    def midleft(self) -> Tuple[float, float]:
        """Midpoint of left edge."""
        return (self._x, self._y + self._h * 0.5)

    @midleft.setter
    def midleft(self, val: Tuple[float, float]) -> None:
        """Align midpoint of left edge to ``val``."""
        self._x = float(val[0])
        self.centery = float(val[1])

    @property
    def midright(self) -> Tuple[float, float]:
        """Midpoint of right edge."""
        return (self._x + self._w, self._y + self._h * 0.5)

    @midright.setter
    def midright(self, val: Tuple[float, float]) -> None:
        """Align midpoint of right edge to ``val``."""
        self._x = float(val[0]) - self._w
        self.centery = float(val[1])

    @property
    def size(self) -> Tuple[float, float]:
        """Size tuple ``(w, h)``."""
        return (self._w, self._h)

    @size.setter
    def size(self, val: Tuple[float, float]) -> None:
        """Set width and height from ``(w, h)``."""
        self._w = max(0.0, float(val[0]))
        self._h = max(0.0, float(val[1]))
