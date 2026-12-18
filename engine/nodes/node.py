"""
engine.nodes.node
~~~~~~~~~~~~~~~~~
High-performance Scene Graph Node architecture for Google Skia & ModernGL.

Every persistent entity in the scene graph inherits from Node,
providing unified spatial transforms (position, scale, rotation), hierarchical
grouping, opacity blending, z-indexing, and frame lifecycle (update/draw).
"""

from __future__ import annotations

import math
from typing import Tuple, List, Any, Optional, Union

from engine.constants import ORIGIN
from engine.core.rect import compute_viewport_fit
from engine.core.surface import Surface

__all__ = ["Animation", "Node", "NodeGroup", "normalize_opacity"]


def normalize_opacity(opacity: Union[int, float]) -> float:
    """Normalizes ``int`` (0..255) or normalized ``float`` (0.0..1.0) opacity into ``[0.0, 1.0]``."""
    if isinstance(opacity, float) and opacity <= 1.0:
        return max(0.0, opacity)
    return max(0.0, min(1.0, float(opacity) / 255.0))


def _is_dummy_camera(camera: Optional[Any]) -> bool:
    """Return True when ``camera`` is a placeholder or identity camera stub."""
    if camera is None:
        return True
    cam_name = camera.__class__.__name__.lower()
    return (
        cam_name.startswith("_dummy")
        or cam_name.startswith("dummy")
        or cam_name == "identitycamera"
        or getattr(camera, "_is_dummy", False)
        or getattr(camera, "is_dummy", False)
        or (not hasattr(camera, "base_zoom") and not hasattr(camera, "screen_w"))
    )


def _canvas_has_resolution_matrix(canvas: Optional[Any], res_sc: float) -> bool:
    """Return True when ``canvas`` already has the uniform viewport scale applied."""
    if canvas is None or not hasattr(canvas, "getTotalMatrix"):
        return False
    mat = canvas.getTotalMatrix()
    return (
        abs(res_sc - 1.0) > 1e-4
        and abs(mat.getScaleX() - res_sc) < 1e-3
        and abs(mat.getScaleY() - res_sc) < 1e-3
    )


class Node:
    """
    Fundamental Scene Graph Entity.
    Provides standard 2D/3D spatial transforms, alpha compositing,
    depth z-indexing, and scene lifecycle callbacks.
    """

    def __init__(
        self,
        x: Optional[float] = None,
        y: Optional[float] = None,
        pos: Optional[Tuple[float, float]] = None,
        color: Tuple[int, int, int] = (255, 255, 255),
        opacity: int = 255,
        scale: float = 1.0,
        rotation: float = 0.0,
    ):
        """Initialize instance state."""
        init_x = float(pos[0]) if pos is not None else (ORIGIN[0] if x is None else float(x))
        init_y = float(pos[1]) if pos is not None else (ORIGIN[1] if y is None else float(y))
        self._x = init_x
        self._y = init_y
        self._scale = 1.0
        self._rotation = 0.0

        self.color = color
        self.opacity = opacity
        self.visible = True
        self._z_index = 0

        self.scale = scale
        self.rotation = rotation

    @property
    def x(self) -> float:
        """Logical X coordinate."""
        return self._x

    @x.setter
    def x(self, val: float):
        """Set logical X coordinate."""
        self._x = float(val)

    @property
    def y(self) -> float:
        """Logical Y coordinate."""
        return self._y

    @y.setter
    def y(self, val: float):
        """Set logical Y coordinate."""
        self._y = float(val)

    @property
    def scale(self) -> float:
        """Uniform node scale multiplier."""
        return self._scale

    @scale.setter
    def scale(self, val: float):
        """Set uniform node scale multiplier."""
        self._scale = float(val)

    @property
    def rotation(self) -> float:
        """Node rotation in degrees."""
        return self._rotation

    @rotation.setter
    def rotation(self, val: float):
        """Set node rotation in degrees."""
        self._rotation = float(val)

    @property
    def pos(self) -> Tuple[float, float]:
        """Logical ``(x, y)`` position tuple."""
        return (self.x, self.y)

    @pos.setter
    def pos(self, value: Tuple[float, float]):
        """Set logical ``(x, y)`` position from a 2-element sequence."""
        self.x, self.y = float(value[0]), float(value[1])

    def resolve_screen_transform(
        self,
        surface: Optional[Surface] = None,
        camera: Optional[Any] = None,
        x: Optional[float] = None,
        y: Optional[float] = None,
        scale: Optional[float] = None,
        auto_res_scale: bool = True,
    ) -> Tuple[float, float, float]:
        """
        Unified resolution-invariant spatial transform resolver.
        Converts logical World Space (x, y, scale) into physical Screen Space coordinates.

        Guarantees 100% mathematical invariance across SD, HD, FHD, 2K, 4K, and 9:16 Shorts.
        Includes automatic canvas matrix detection to prevent double scaling.

        Returns:
            (screen_x, screen_y, effective_scale)
        """
        px = self._x if x is None else float(x)
        py = self._y if y is None else float(y)
        sc = self._scale if scale is None else float(scale)

        if camera is not None and hasattr(camera, "transform") and not _is_dummy_camera(camera):
            sx, sy = camera.transform(px, py)
            return sx, sy, sc * getattr(camera, "zoom", 1.0)

        if surface is None or not auto_res_scale or getattr(surface, "_is_logical_scaled", False):
            return px, py, sc
        canvas = getattr(surface, "canvas", None)
        if canvas is not None and getattr(canvas, "_is_logical_scaled", False):
            return px, py, sc

        sw = float(getattr(surface, "width", 1920))
        sh = float(getattr(surface, "height", 1080))
        scene = getattr(surface, "scene", None)
        canon_w = float(getattr(scene, "canonical_logical_w", 1080.0 if sh > sw else 1920.0)) if scene else (1080.0 if sh > sw else 1920.0)
        canon_h = float(getattr(scene, "canonical_logical_h", 1920.0 if sh > sw else 1080.0)) if scene else (1920.0 if sh > sw else 1080.0)

        res_sc, vx, vy, _, _ = compute_viewport_fit(sw, sh, canon_w, canon_h)
        if _canvas_has_resolution_matrix(canvas, res_sc):
            return px, py, sc
        return vx + px * res_sc, vy + py * res_sc, sc * res_sc

    def resolve_point(
        self,
        lx: float,
        ly: float,
        surface: Optional[Surface] = None,
        camera: Optional[Any] = None,
    ) -> Tuple[float, float]:
        """Projects an arbitrary logical 2D point `(lx, ly)` to physical screen coordinates."""
        sx, sy, _ = self.resolve_screen_transform(surface, camera, x=lx, y=ly, scale=1.0)
        return (sx, sy)

    def resolve_zoom(
        self,
        surface: Optional[Surface] = None,
        camera: Optional[Any] = None,
    ) -> float:
        """Returns the effective viewport/camera zoom factor for this object."""
        _, _, zoom = self.resolve_screen_transform(surface, camera, x=0.0, y=0.0, scale=1.0)
        return zoom

    def draw(self, surface: Surface, camera=None):
        """Override in specialized node subclasses."""
        pass

    def update(self, dt: float):
        """Base per-frame update lifecycle callback."""
        pass


class NodeGroup(Node):
    """
    Hierarchical container of Scene Graph Nodes.
    Transformations (translation, scaling, rotation) applied to the group
    are propagated to all child nodes in real-time.
    """

    def __init__(self, *children: Node, **kwargs):
        """Initialize instance state."""
        self.children: List[Node] = []
        self._scale_snapshot = None
        init_scale = kwargs.pop("scale", 1.0)
        init_rotation = kwargs.pop("rotation", 0.0)
        super().__init__(scale=1.0, rotation=0.0, **kwargs)
        self.children = list(children)
        if float(init_scale) != 1.0:
            self.scale = float(init_scale)
        if float(init_rotation) != 0.0:
            self.rotation = float(init_rotation)

    @property
    def x(self) -> float:
        """Group origin X coordinate."""
        return self._x

    @x.setter
    def x(self, val: float):
        """Translate group and children horizontally to ``val``."""
        diff = float(val) - self._x
        self._x = float(val)
        for child in self.children:
            child.x += diff

    @property
    def y(self) -> float:
        """Group origin Y coordinate."""
        return self._y

    @y.setter
    def y(self, val: float):
        """Translate group and children vertically to ``val``."""
        diff = float(val) - self._y
        self._y = float(val)
        for child in self.children:
            child.y += diff

    @property
    def scale(self) -> float:
        """Group scale factor."""
        return self._scale

    @scale.setter
    def scale(self, val: float):
        """Scale group and orbit children proportionally around the group anchor."""
        val = max(0.0, float(val))
        if val == 0.0:
            if self._scale > 0.0:
                inv = 1.0 / self._scale
                self._scale_snapshot = {
                    id(c): ((c.x - self._x) * inv, (c.y - self._y) * inv, c.scale * inv)
                    for c in self.children
                }
                for c in self.children:
                    c.x = self._x
                    c.y = self._y
                    c.scale = 0.0
            self._scale = 0.0
            return
        if self._scale == 0.0:
            snap = self._scale_snapshot
            self._scale_snapshot = None
            if snap:
                for child in self.children:
                    rec = snap.get(id(child))
                    if rec is not None:
                        bdx, bdy, bsc = rec
                        child.x = self._x + bdx * val
                        child.y = self._y + bdy * val
                        child.scale = bsc * val
            self._scale = val
            return
        ratio = val / self._scale
        self._scale = val
        for child in self.children:
            dx = child.x - self._x
            dy = child.y - self._y
            child.x = self._x + dx * ratio
            child.y = self._y + dy * ratio
            child.scale *= ratio

    @property
    def rotation(self) -> float:
        """Group rotation in degrees."""
        return self._rotation

    @rotation.setter
    def rotation(self, val: float):
        """Rotate group and children around the group anchor in degrees."""
        diff = float(val) - self._rotation
        self._rotation = float(val)
        rad = math.radians(diff)
        cos_a = math.cos(rad)
        sin_a = math.sin(rad)
        if self._scale == 0.0 and self._scale_snapshot:
            for cid, (bdx, bdy, bsc) in list(self._scale_snapshot.items()):
                self._scale_snapshot[cid] = (bdx * cos_a - bdy * sin_a, bdx * sin_a + bdy * cos_a, bsc)
            for child in self.children:
                child.rotation += diff
            return
        for child in self.children:
            dx = child.x - self._x
            dy = child.y - self._y
            child.x = self._x + dx * cos_a - dy * sin_a
            child.y = self._y + dx * sin_a + dy * cos_a
            child.rotation += diff

    def add(self, *objs: Node) -> NodeGroup:
        """Append child nodes to this group if not already present."""
        for obj in objs:
            if obj not in self.children:
                self.children.append(obj)
        return self

    def remove(self, *objs: Node) -> NodeGroup:
        """Remove specified child nodes from this group."""
        for o in objs:
            if o in self.children:
                self.children.remove(o)
        return self

    def get_center(self) -> Tuple[float, float]:
        """Return the average (x, y) center of all children, or group anchor if empty."""
        if not self.children:
            return (self._x, self._y)
        xs = [c.x for c in self.children]
        ys = [c.y for c in self.children]
        return (sum(xs) / len(xs), sum(ys) / len(ys))

    def draw(self, surface: Surface, camera=None):
        """Draw visible child nodes sorted by z-index with inherited opacity."""
        if not self.visible or self.opacity <= 0 or self._scale <= 0.0:
            return
        grp_alpha = normalize_opacity(self.opacity)
        for child in sorted(self.children, key=lambda c: getattr(c, "_z_index", 0)):
            orig_opacity = child.opacity
            try:
                child.opacity = (
                    orig_opacity * grp_alpha
                    if (isinstance(orig_opacity, float) and orig_opacity <= 1.0)
                    else int(round(orig_opacity * grp_alpha))
                )
                child.draw(surface, camera)
            finally:
                child.opacity = orig_opacity


class Animation:
    """
    Base class for node property interpolation over time.
    """

    def __init__(self, target: Any = None, duration: float = 1.0, ease: str = "linear", **kwargs):
        """Initialize instance state."""
        self.target = target
        self.duration = max(1e-4, float(duration))
        self.ease = ease
        self.kwargs = kwargs

    def start(self):
        """Initialize animation state when playback begins."""
        pass

    def interpolate(self, t: float):
        """Apply interpolated animation state for normalized progress ``t``."""
        pass

    def finish(self):
        """Finalize animation state when playback completes."""
        pass

