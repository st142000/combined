"""
Engine 3D Scene Hierarchy & Animation Primitives
Provides:
  - Group3D: Hierarchical 3D transform pivot container for _Shape3DBase / GL3DMesh children
  - Rotate3D, Orient3D, Move3D, Scale3D: Quaternion-SLERP and 3D transform animations
  - OrbitCamera3D, FlyCamera3D: Smooth 3D camera choreography animations
  - MaterialPulse3D: PBR emissive & opacity animation
"""

from typing import Any, List, Optional, Tuple, Union
import numpy as np

from engine.core.surface import Surface
from engine.nodes import Animation, Node
from engine.utils.easing import Easing
from engine.camera.camera_3d import Quaternion, Camera3D
from engine.shaders import is_moderngl_available
from .gl_camera import GL3DCamera, GL3DLight
from .gl_mesh import GL3DMesh
from .gl_renderer import get_shared_gl3d_renderer


def _eval_ease(ease: Union[str, Any], t: float) -> float:
    """Internal helper to eval ease."""
    t = max(0.0, min(1.0, float(t)))
    fn = ease if callable(ease) else Easing.get(str(ease))
    return float(fn(t))


def _reject_unexpected_kwargs(cls_name: str, kwargs: dict) -> None:
    """Internal helper to reject unexpected kwargs."""
    if kwargs:
        raise TypeError(f"{cls_name}() got unexpected keyword argument(s): {', '.join(sorted(kwargs))}")


def _resolve_rot_quat(obj: Any) -> Quaternion:
    """Internal helper to resolve rot quat."""
    q = getattr(obj, "quaternion", None)
    if q is not None:
        return q.normalized()
    rm = getattr(obj, "rot_mat", None)
    if rm is None:
        rm = getattr(obj, "_rot_mat", None)
    if rm is not None:
        return Quaternion.from_matrix(np.asarray(rm, dtype=np.float64))
    rot = getattr(obj, "rot", None)
    if rot is not None:
        return Quaternion.from_euler(rot[0], rot[1], rot[2], order="zyx")
    return Quaternion.identity()


class Group3D(Node):
    """
    Hierarchical 3D group / pivot node.
    Owns a root GL3DMesh transform so all attached _Shape3DBase / GL3DMesh children
    inherit its world translation, quaternion rotation, and scale simultaneously.
    """

    def __init__(
        self,
        *items: Any,
        pos3d: Tuple[float, float, float] = (0.0, 0.0, 0.0),
        scale: Union[float, Tuple[float, float, float]] = 1.0,
        camera: Optional[Any] = None,
        light_dir: Tuple[float, float, float] = (0.5, 1.0, -0.8),
        light_color: Tuple[float, float, float] = (1.0, 1.0, 1.0),
        lights: Optional[List[GL3DLight]] = None,
        **kwargs,
    ):
        """Initialize instance state."""
        super().__init__(**kwargs)
        s = (float(scale), float(scale), float(scale)) if isinstance(scale, (int, float)) else tuple(float(v) for v in scale)
        self.pos3d: List[float] = [float(pos3d[0]), float(pos3d[1]), float(pos3d[2])]
        self.quaternion: Quaternion = Quaternion.identity()
        self.scale_3d: List[float] = list(s)
        self.cam = camera
        self.light_dir = light_dir
        self.light_color = light_color
        self.lights = lights

        self._root_mesh = GL3DMesh(
            verts=np.zeros((0, 3), dtype=np.float32),
            normals=np.zeros((0, 3), dtype=np.float32),
            colors=np.zeros((0, 4), dtype=np.float32),
            indices=np.zeros((0,), dtype=np.uint32),
            pos=self.pos3d,
            scale=s,
            quaternion=self.quaternion,
        )
        self.children_3d: List[Any] = []
        if items:
            self.add(*items)

    def add(self, *items: Any) -> "Group3D":
        """Adds one or more child 3D items to the group."""
        for item in items:
            if item not in self.children_3d:
                self.children_3d.append(item)
                if isinstance(item, GL3DMesh):
                    self._root_mesh.add_child(item)
                elif hasattr(item, "parent_to"):
                    item.parent_to(self._root_mesh)
        return self

    def _detach_item_meshes(self, item: Any) -> None:
        """Internal helper to detach item meshes."""
        targets = [item]
        inner = getattr(item, "_mesh", None)
        if inner is not None:
            targets.append(inner)
        for tgt in targets:
            for attr in ("_cached_gl_mesh", "_cached_tube_mesh", "_cached_miter_mesh"):
                gm = getattr(tgt, attr, None)
                if isinstance(gm, GL3DMesh) and gm.parent is self._root_mesh:
                    self._root_mesh.remove_child(gm)
        if hasattr(item, "parent_to"):
            item.parent_to(None)

    def remove(self, *items: Any) -> "Group3D":
        """Removes child 3D items from the group."""
        for item in items:
            if item not in self.children_3d:
                continue
            self.children_3d.remove(item)
            if isinstance(item, GL3DMesh):
                self._root_mesh.remove_child(item)
            else:
                self._detach_item_meshes(item)
        return self

    def set_pos3d(self, x: float, y: float, z: float) -> "Group3D":
        """Set pos3d."""
        self.pos3d = [float(x), float(y), float(z)]
        self._root_mesh.pos = list(self.pos3d)
        return self

    def set_quaternion(self, q: Quaternion) -> "Group3D":
        """Set quaternion."""
        self.quaternion = q.normalized()
        self._root_mesh.set_quaternion(self.quaternion)
        return self

    def rotate(self, axis: Tuple[float, float, float], angle_deg: float) -> "Group3D":
        """Rotates the group incrementally around ``axis`` by ``angle_deg``."""
        dq = Quaternion.from_axis_angle(axis, angle_deg)
        return self.set_quaternion(dq * self.quaternion)

    def set_scale_3d(self, sx: float, sy: Optional[float] = None, sz: Optional[float] = None) -> "Group3D":
        """Set scale 3d."""
        sy = sx if sy is None else sy
        sz = sx if sz is None else sz
        self.scale_3d = [float(sx), float(sy), float(sz)]
        self._root_mesh.set_scale(*self.scale_3d)
        return self

    def to_gl_mesh(self) -> GL3DMesh:
        """To gl mesh."""
        self._root_mesh.pos = list(self.pos3d)
        self._root_mesh.set_quaternion(self.quaternion)
        self._root_mesh.set_scale(*self.scale_3d)
        # Re-sync shape children so each child's local GL3DMesh is updated & attached
        active_child_meshes = {item for item in self.children_3d if isinstance(item, GL3DMesh)}
        for item in self.children_3d:
            if hasattr(item, "to_gl_mesh") and not isinstance(item, GL3DMesh):
                gm = item.to_gl_mesh()
                if gm is not None:
                    active_child_meshes.add(gm)
                    if gm not in self._root_mesh.children:
                        self._root_mesh.add_child(gm)
        for stale in [ch for ch in self._root_mesh.children if ch not in active_child_meshes]:
            if not any(
                stale is getattr(getattr(item, attr, None), "__self__", getattr(item, attr, None))
                for item in self.children_3d
                for attr in ("_cached_tube_mesh", "_cached_miter_mesh")
            ):
                self._root_mesh.remove_child(stale)
        return self._root_mesh

    @staticmethod
    def _gather_mesh_tree(node: GL3DMesh, collect: List[GL3DMesh], visited: set) -> None:
        """Internal helper to gather mesh tree."""
        if id(node) in visited:
            return
        visited.add(id(node))
        if len(node.verts) > 0:
            collect.append(node)
        for ch in node.children:
            Group3D._gather_mesh_tree(ch, collect, visited)

    def _collect_item_overlay_wires(self, item: Any, collect: List[GL3DMesh], visited: set) -> None:
        """Internal helper to collect item overlay wires."""
        if not getattr(item, "show_wireframe", False):
            return
        mode = getattr(item, "wire_mode", "lines")
        gm_item = getattr(item, "_cached_gl_mesh", None)
        if mode == "tubes" and hasattr(item, "to_tube_mesh"):
            extra = item.to_tube_mesh()
        elif mode in ("miter", "cad", "mitered", "miter_ribbons", "ribbons") and hasattr(item, "to_miter_mesh"):
            extra = item.to_miter_mesh()
        else:
            return
        if extra is not None:
            if gm_item is not None and gm_item.material is not None:
                gm_item.material.show_wireframe = False
            self._gather_mesh_tree(extra, collect, visited)

    def draw(self, surface: Surface, camera=None):
        """Renders all grouped 3D children with group opacity."""
        if not self.visible or self.opacity <= 0:
            return
        w, h = surface.get_size()
        is_moderngl_available(require=True)
        renderer = get_shared_gl3d_renderer(w, h, require=True)
        cam_3d = self.cam or camera
        if cam_3d is None:
            cam_3d = Camera3D(pos=(0.0, 0.0, -800.0), look_at=(0.0, 0.0, 0.0), screen_w=w, screen_h=h)
        gl_cam = GL3DCamera.from_perspective_camera(cam_3d)

        self.to_gl_mesh()
        collect: List[GL3DMesh] = []
        visited: set = set()
        self._gather_mesh_tree(self._root_mesh, collect, visited)
        for item in self.children_3d:
            self._collect_item_overlay_wires(item, collect, visited)

        gl_surf = renderer.render(collect, gl_cam, light_dir=self.light_dir, light_color=self.light_color, lights=self.lights)
        if gl_surf is not None:
            zoom = self.resolve_zoom(surface, camera)
            surface.blit(gl_surf, (float(self.x) * zoom, float(self.y) * zoom), alpha=max(0.0, min(1.0, self.opacity / 255.0)))

    def release(self):
        """Releases GPU buffer resources held by group meshes."""
        self._root_mesh.release()
        for ch in self.children_3d:
            if hasattr(ch, "release"):
                ch.release()


class Rotate3D(Animation):
    """Quaternion axis-angle 3D rotation animation over time."""

    def __init__(
        self,
        target: Any,
        axis: Tuple[float, float, float] = (0.0, 1.0, 0.0),
        angle_deg: float = 360.0,
        duration: float = 1.0,
        ease: str = "smooth",
        **kwargs,
    ):
        """Initialize instance state."""
        _reject_unexpected_kwargs("Rotate3D", kwargs)
        super().__init__(target=target, duration=duration, ease=ease)
        self.axis = tuple(float(v) for v in axis)
        self.angle_deg = float(angle_deg)
        self._start_q: Quaternion = Quaternion.identity()

    def start(self):
        """Captures initial target orientation at animation start."""
        self._start_q = _resolve_rot_quat(self.target)

    def interpolate(self, t: float):
        """Interpolate."""
        e = _eval_ease(self.ease, t)
        dq = Quaternion.from_axis_angle(self.axis, self.angle_deg * e)
        q = (dq * self._start_q).normalized()
        if hasattr(self.target, "set_quaternion"):
            self.target.set_quaternion(q)

    def finish(self):
        """Applies final animation state at ``t = 1.0``."""
        self.interpolate(1.0)


class Orient3D(Animation):
    """Smooth shortest-arc Quaternion SLERP orientation animation."""

    def __init__(
        self,
        target: Any,
        end_quaternion: Union[Quaternion, Tuple[float, float, float]],
        duration: float = 1.0,
        ease: str = "smooth",
        order: str = "xyz",
        **kwargs,
    ):
        """Initialize instance state."""
        _reject_unexpected_kwargs("Orient3D", kwargs)
        super().__init__(target=target, duration=duration, ease=ease)
        if isinstance(end_quaternion, Quaternion):
            self.end_q = end_quaternion.normalized()
        else:
            self.end_q = Quaternion.from_euler(end_quaternion[0], end_quaternion[1], end_quaternion[2], order=order)
        self._start_q: Quaternion = Quaternion.identity()

    def start(self):
        """Captures initial target orientation at animation start."""
        self._start_q = _resolve_rot_quat(self.target)

    def interpolate(self, t: float):
        """Interpolate."""
        e = _eval_ease(self.ease, t)
        q = Quaternion.slerp(self._start_q, self.end_q, e)
        if hasattr(self.target, "set_quaternion"):
            self.target.set_quaternion(q)

    def finish(self):
        """Applies final animation state at ``t = 1.0``."""
        self.interpolate(1.0)


class Move3D(Animation):
    """Smooth 3D translation animation interpolating `pos3d` (or GL3DMesh `pos`)."""

    def __init__(
        self,
        target: Any,
        end_pos: Tuple[float, float, float],
        start_pos: Optional[Tuple[float, float, float]] = None,
        duration: float = 1.0,
        ease: str = "smooth",
        **kwargs,
    ):
        """Initialize instance state."""
        _reject_unexpected_kwargs("Move3D", kwargs)
        super().__init__(target=target, duration=duration, ease=ease)
        self.end_pos = tuple(float(v) for v in end_pos[:3])
        self._start_pos = tuple(float(v) for v in start_pos[:3]) if start_pos is not None else None

    def start(self):
        """Captures initial position on animation start."""
        if self._start_pos is None:
            p = getattr(self.target, "pos3d", getattr(self.target, "pos", (0.0, 0.0, 0.0)))
            self._start_pos = (float(p[0]), float(p[1]), float(p[2]))

    def interpolate(self, t: float):
        """Interpolate."""
        if self._start_pos is None:
            self.start()
        e = _eval_ease(self.ease, t)
        nx = self._start_pos[0] + (self.end_pos[0] - self._start_pos[0]) * e
        ny = self._start_pos[1] + (self.end_pos[1] - self._start_pos[1]) * e
        nz = self._start_pos[2] + (self.end_pos[2] - self._start_pos[2]) * e
        if hasattr(self.target, "set_pos3d"):
            self.target.set_pos3d(nx, ny, nz)
        elif hasattr(self.target, "set_pos"):
            self.target.set_pos(nx, ny, nz)

    def finish(self):
        """Applies final animation state at ``t = 1.0``."""
        self.interpolate(1.0)


class Scale3D(Animation):
    """Smooth uniform or non-uniform 3D scaling animation."""

    def __init__(
        self,
        target: Any,
        end_scale: Union[float, Tuple[float, float, float]],
        start_scale: Optional[Union[float, Tuple[float, float, float]]] = None,
        duration: float = 1.0,
        ease: str = "smooth",
        **kwargs,
    ):
        """Initialize instance state."""
        _reject_unexpected_kwargs("Scale3D", kwargs)
        super().__init__(target=target, duration=duration, ease=ease)
        self.end_s = (
            (float(end_scale), float(end_scale), float(end_scale))
            if isinstance(end_scale, (int, float))
            else tuple(float(v) for v in end_scale[:3])
        )
        self._start_s = (
            (
                (float(start_scale), float(start_scale), float(start_scale))
                if isinstance(start_scale, (int, float))
                else tuple(float(v) for v in start_scale[:3])
            )
            if start_scale is not None
            else None
        )

    def start(self):
        """Captures initial scale vector on animation start."""
        if self._start_s is None:
            cur = getattr(self.target, "scale_3d", None)
            if cur is None:
                cur = getattr(self.target, "scale", 1.0)
            if isinstance(cur, (int, float)):
                self._start_s = (float(cur), float(cur), float(cur))
            elif hasattr(cur, "__len__") and len(cur) >= 3:
                self._start_s = (float(cur[0]), float(cur[1]), float(cur[2]))
            else:
                self._start_s = (1.0, 1.0, 1.0)

    def interpolate(self, t: float):
        """Interpolate."""
        if self._start_s is None:
            self.start()
        e = _eval_ease(self.ease, t)
        sx = self._start_s[0] + (self.end_s[0] - self._start_s[0]) * e
        sy = self._start_s[1] + (self.end_s[1] - self._start_s[1]) * e
        sz = self._start_s[2] + (self.end_s[2] - self._start_s[2]) * e
        if hasattr(self.target, "set_scale_3d"):
            self.target.set_scale_3d(sx, sy, sz)
        elif hasattr(self.target, "set_scale"):
            if isinstance(self.target, GL3DMesh):
                self.target.set_scale(sx, sy, sz)
            else:
                self.target.set_scale((sx, sy, sz))

    def finish(self):
        """Applies final animation state at ``t = 1.0``."""
        self.interpolate(1.0)


from .camera_animations import OrbitCamera3D, FlyCamera3D, SplineCamera3D, WhipPanCamera3D, MaterialPulse3D


__all__ = [
    "Group3D",
    "Rotate3D",
    "Orient3D",
    "Move3D",
    "Scale3D",
    "OrbitCamera3D",
    "FlyCamera3D",
    "SplineCamera3D",
    "WhipPanCamera3D",
    "MaterialPulse3D",
]
