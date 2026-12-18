"""
Pure Subpixel Floating-Point Geometric Rect Implementation for Google Skia.
Provides 100% vector-first 2D bounding box math with native Skia interoperability
and subpixel floating-point accuracy (no integer quantization or jitter).
"""

from typing import Any, Dict, Iterator, List, Optional, Tuple, Union
import skia

from ._rect_anchors import _RectAnchorsMixin

__all__ = ["Rect", "ScreenPoint", "canvas_ui_scale", "compute_viewport_fit"]


def _parse_rect_args(args: Tuple[Any, ...]) -> Tuple[float, float, float, float]:
    """Normalize 1-, 2-, or 4-argument Rect constructor forms into ``(x, y, w, h)``."""
    if len(args) == 4:
        return (float(args[0]), float(args[1]), max(0.0, float(args[2])), max(0.0, float(args[3])))
    if len(args) == 2:
        return (float(args[0][0]), float(args[0][1]), max(0.0, float(args[1][0])), max(0.0, float(args[1][1])))
    if len(args) != 1:
        raise TypeError(f"Rect() takes 1, 2, or 4 arguments ({len(args)} given)")
    arg = args[0]
    if isinstance(arg, Rect):
        return (float(arg._x), float(arg._y), float(arg._w), float(arg._h))
    if isinstance(arg, skia.Rect):
        return (float(arg.x()), float(arg.y()), max(0.0, float(arg.width())), max(0.0, float(arg.height())))
    if isinstance(arg, (tuple, list)) and len(arg) == 4:
        return (float(arg[0]), float(arg[1]), max(0.0, float(arg[2])), max(0.0, float(arg[3])))
    if isinstance(arg, (tuple, list)) and len(arg) == 2:
        return (float(arg[0][0]), float(arg[0][1]), max(0.0, float(arg[1][0])), max(0.0, float(arg[1][1])))
    raise TypeError(f"Cannot construct Rect from {type(arg)}: {arg}")


class Rect(_RectAnchorsMixin):
    """
    Mutable 2D axis-aligned floating-point bounding box (x, y, width, height).
    Provides subpixel geometric protocols (anchors, clamping, collision, inflation)
    and zero-overhead interoperability with skia.Rect and skia.RRect.
    """

    __slots__ = ("_x", "_y", "_w", "_h")

    def __init__(self, *args):
        """Initialize Rect from ``(x, y, w, h)``, ``((x, y), (w, h))``, ``Rect``, or ``skia.Rect``."""
        self._x, self._y, self._w, self._h = _parse_rect_args(args)

    def copy(self) -> "Rect":
        """Return a shallow duplicate of this rectangle."""
        return Rect(self._x, self._y, self._w, self._h)

    def move(self, dx: float, dy: float) -> "Rect":
        """Return a new rectangle translated by ``(dx, dy)``."""
        return Rect(self._x + float(dx), self._y + float(dy), self._w, self._h)

    def move_ip(self, dx: float, dy: float) -> None:
        """Translate this rectangle in place by ``(dx, dy)``."""
        self._x += float(dx)
        self._y += float(dy)

    def inflate(self, dx: float, dy: float) -> "Rect":
        """Return a new rectangle resized around the same center by ``(dx, dy)``."""
        fdx, fdy = float(dx), float(dy)
        new_w, new_h = max(0.0, self._w + fdx), max(0.0, self._h + fdy)
        return Rect(self._x - (new_w - self._w) * 0.5, self._y - (new_h - self._h) * 0.5, new_w, new_h)

    def inflate_ip(self, dx: float, dy: float) -> None:
        """Resize this rectangle in place around the same center by ``(dx, dy)``."""
        fdx, fdy = float(dx), float(dy)
        new_w, new_h = max(0.0, self._w + fdx), max(0.0, self._h + fdy)
        self._x -= (new_w - self._w) * 0.5
        self._y -= (new_h - self._h) * 0.5
        self._w, self._h = new_w, new_h

    def clamp(self, other: "Rect") -> "Rect":
        """Return a copy moved to fit inside ``other``."""
        res = self.copy()
        res.clamp_ip(other)
        return res

    def clamp_ip(self, other: Any) -> None:
        """Move this rectangle in place so it remains inside ``other``."""
        if not isinstance(other, Rect):
            other = Rect(other)
        if self._w >= other._w:
            self.centerx = other.centerx
        elif self.left < other.left:
            self.left = other.left
        elif self.right > other.right:
            self.right = other.right

        if self._h >= other._h:
            self.centery = other.centery
        elif self.top < other.top:
            self.top = other.top
        elif self.bottom > other.bottom:
            self.bottom = other.bottom

    def clip(self, other: Any) -> "Rect":
        """Return the intersection rectangle, or zero-size rect if disjoint."""
        if not isinstance(other, Rect):
            other = Rect(other)
        nx = max(self._x, other._x)
        ny = max(self._y, other._y)
        nr = min(self._x + self._w, other._x + other._w)
        nb = min(self._y + self._h, other._y + other._h)
        if nr < nx or nb < ny:
            return Rect(self._x, self._y, 0.0, 0.0)
        return Rect(nx, ny, nr - nx, nb - ny)

    def union(self, other: Any) -> "Rect":
        """Return the smallest rectangle enclosing both ``self`` and ``other``."""
        if not isinstance(other, Rect):
            other = Rect(other)
        nx = min(self._x, other._x)
        ny = min(self._y, other._y)
        nr = max(self._x + self._w, other._x + other._w)
        nb = max(self._y + self._h, other._y + other._h)
        return Rect(nx, ny, nr - nx, nb - ny)

    def collidepoint(self, *args) -> bool:
        """Return True if point ``(x, y)`` lies inside or on the boundary."""
        if len(args) == 1:
            px, py = float(args[0][0]), float(args[0][1])
        elif len(args) == 2:
            px, py = float(args[0]), float(args[1])
        else:
            raise TypeError("collidepoint() takes (x, y) or ((x, y))")
        return (self._x <= px <= self._x + self._w) and (self._y <= py <= self._y + self._h)

    def colliderect(self, other: Any) -> bool:
        """Return True if this rectangle overlaps ``other``."""
        if not isinstance(other, Rect):
            other = Rect(other)
        return not (
            other._x >= self._x + self._w
            or other._x + other._w <= self._x
            or other._y >= self._y + self._h
            or other._y + other._h <= self._y
        )

    def collidelist(self, rect_list: List[Any]) -> int:
        """Return index of first colliding rect in ``rect_list``, or ``-1``."""
        for idx, other in enumerate(rect_list):
            if self.colliderect(other):
                return idx
        return -1

    def collidelistall(self, rect_list: List[Any]) -> List[int]:
        """Return indices of all colliding rects in ``rect_list``."""
        return [idx for idx, other in enumerate(rect_list) if self.colliderect(other)]

    def collidedict(self, rect_dict: Dict[Any, Any], values: bool = False) -> Optional[Tuple[Any, Any]]:
        """Return first ``(key, value)`` entry colliding with ``self``, or ``None``."""
        for k, v in rect_dict.items():
            if self.colliderect(v if values else k):
                return (k, v)
        return None

    def collidedictall(self, rect_dict: Dict[Any, Any], values: bool = False) -> List[Tuple[Any, Any]]:
        """Return list of all ``(key, value)`` entries colliding with ``self``."""
        return [(k, v) for k, v in rect_dict.items() if self.colliderect(v if values else k)]

    def contains(self, other: "Rect") -> bool:
        """Return True if ``other`` lies completely inside ``self``."""
        if not isinstance(other, Rect):
            other = Rect(other)
        return (
            self._x <= other._x
            and self._y <= other._y
            and self._x + self._w >= other._x + other._w
            and self._y + self._h >= other._y + other._h
        )

    def to_skia(self) -> skia.Rect:
        """Converts to native skia.Rect MakeXYWH(x, y, width, height)."""
        return skia.Rect.MakeXYWH(self._x, self._y, self._w, self._h)

    def to_skia_rrect(self, rx: float, ry: Optional[float] = None) -> skia.RRect:
        """Converts to native skia.RRect with corner radii."""
        if ry is None:
            ry = rx
        return skia.RRect.MakeRectXY(self.to_skia(), float(rx), float(ry))

    def to_skia_stroke_rrect(self, stroke_width: float, rx: float, ry: Optional[float] = None) -> skia.RRect:
        """Converts to inset skia.RRect for stroke drawing to eliminate corner pinching and outer bleed."""
        if ry is None:
            ry = rx
        half_sw = float(stroke_width) * 0.5
        inset_rect = self.to_skia().makeInset(half_sw, half_sw)
        return skia.RRect.MakeRectXY(inset_rect, max(0.0, float(rx) - half_sw), max(0.0, float(ry) - half_sw))

    @classmethod
    def from_skia(cls, r: skia.Rect) -> "Rect":
        """Constructs a Rect from a native skia.Rect."""
        return cls(r.x(), r.y(), r.width(), r.height())

    def __iter__(self) -> Iterator[float]:
        """Yield ``x, y, w, h`` in order."""
        yield self._x
        yield self._y
        yield self._w
        yield self._h

    def __getitem__(self, index: int) -> float:
        """Index rectangle components ``(x, y, w, h)``."""
        return (self._x, self._y, self._w, self._h)[index]

    def __len__(self) -> int:
        """Return component count ``4``."""
        return 4

    def __repr__(self) -> str:
        """Return readable string representation."""
        return f"<Rect({self._x:g}, {self._y:g}, {self._w:g}, {self._h:g})>"

    def __eq__(self, other: Any) -> bool:
        """Compare component-wise within floating tolerance ``1e-6``."""
        if isinstance(other, (Rect, tuple, list)) and len(other) == 4:
            return (
                abs(self._x - float(other[0])) < 1e-6
                and abs(self._y - float(other[1])) < 1e-6
                and abs(self._w - float(other[2])) < 1e-6
                and abs(self._h - float(other[3])) < 1e-6
            )
        if isinstance(other, skia.Rect):
            return (
                abs(self._x - other.x()) < 1e-6
                and abs(self._y - other.y()) < 1e-6
                and abs(self._w - other.width()) < 1e-6
                and abs(self._h - other.height()) < 1e-6
            )
        return False


class ScreenPoint(tuple):
    """
    A 2-tuple `(x, y)` tagged as already projected into physical screen pixels.
    Behaves identically to a standard 2-tuple for indexing, unpacking, and math,
    while letting Scene coordinate helpers avoid double-scaling outputs from
    `SceneLayout.pos()` or screen-space queries.
    """

    _is_screen_space: bool = True

    def __new__(cls, x: Union[float, int, Tuple[Any, Any], List[Any]], y: Optional[Union[float, int]] = None):
        """Construct a ScreenPoint from ``(x, y)`` or ``((x, y))``."""
        px, py = (x[0], x[1]) if y is None else (x, y)
        return super().__new__(cls, (px, py))

    @property
    def x(self):
        """Physical screen x-coordinate."""
        return self[0]

    @property
    def y(self):
        """Physical screen y-coordinate."""
        return self[1]

    def __repr__(self) -> str:
        """Return readable ScreenPoint representation."""
        return f"ScreenPoint({self[0]}, {self[1]})"


def compute_viewport_fit(
    screen_w: float,
    screen_h: float,
    logical_w: Optional[float] = None,
    logical_h: Optional[float] = None,
) -> Tuple[float, float, float, float, float]:
    """
    Computes uniform aspect-preserving resolution scale and centering viewport offsets.
    Returns ``(scale, offset_x, offset_y, canon_w, canon_h)``.
    """
    sw = max(1.0, float(screen_w))
    sh = max(1.0, float(screen_h))
    if logical_w is None or logical_h is None:
        is_portrait = sh > sw
        cw = 1080.0 if is_portrait else 1920.0
        ch = 1920.0 if is_portrait else 1080.0
    else:
        cw = max(1.0, float(logical_w))
        ch = max(1.0, float(logical_h))

    scale = min(sw / cw, sh / ch)
    offset_x = (sw - cw * scale) * 0.5
    offset_y = (sh - ch * scale) * 0.5
    return (scale, offset_x, offset_y, cw, ch)


def canvas_ui_scale(canvas: Any) -> float:
    """
    Returns the target UI pixel scale factor for direct Skia ``canvas`` helpers.
    Divides out any active canvas matrix scale so ``logical_canvas()`` callers receive ``1.0``.
    """
    if canvas is None:
        return 1.0
    try:
        sz = canvas.getBaseLayerSize()
        bw, bh = float(sz.width()), float(sz.height())
        if bw <= 0.0 or bh <= 0.0:
            return 1.0
        res_sc = compute_viewport_fit(bw, bh)[0]
        mat = canvas.getTotalMatrix()
        mat_sc = (abs(float(mat.getScaleX())) + abs(float(mat.getScaleY()))) * 0.5
        if abs(mat_sc - 1.0) > 1e-3 and mat_sc > 1e-4:
            return max(0.25, res_sc / mat_sc)
        return res_sc
    except (AttributeError, RuntimeError, TypeError, ValueError):
        return 1.0
