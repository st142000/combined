"""
High-Level 3D Scene Node (GL3DScene) compositing GPU 3D meshes and 2D billboard overlays.
"""

import math
from typing import Any, List, Optional, Tuple

from engine.core.surface import Surface
from engine.nodes import Node
from engine.shaders import is_moderngl_available
from engine.utils.opts import expose_opts_signature, split_opts
from .gl_camera import GL3DCamera, GL3DLight
from .gl_mesh import GL3DMesh
from .gl_renderer import GL3DRenderer

_GL3D_SCENE_OPT_DEFAULTS = {
    "shadows": False,
    "shadow_map_size": 1024,
    "shadow_bias": 0.0025,
    "shadow_ortho_size": None,
    "dof": False,
    "dof_focus_dist": None,
    "dof_focal_range": 180.0,
    "dof_falloff_range": 450.0,
    "dof_max_blur": 12.0,
    "dof_bokeh_boost": 1.4,
    "dof_aperture_blades": 6,
    "fog": False,
    "fog_color": (12, 16, 26),
    "fog_density": 0.0012,
    "fog_start": 650.0,
    "contact_shadow": False,
    "ground_y": None,
    "contact_shadow_alpha": 0.48,
}


class _SceneOverlayCamProxy:
    """Projects 3D world points into Skia scene pixel space accounting for camera pan/zoom."""

    def __init__(self, base_cam: GL3DCamera, proj_w: float, proj_h: float, ox: float = 0.0, oy: float = 0.0):
        """Initialize instance state."""
        self._base = base_cam
        self.screen_w = proj_w
        self.screen_h = proj_h
        self._ox = ox
        self._oy = oy
        view = base_cam.get_view_matrix()
        self.pos = list(base_cam.pos)
        self.look_at = list(base_cam.look_at)
        self._right = [float(view[0, 0]), float(view[0, 1]), float(view[0, 2])]
        self._up = [float(view[1, 0]), float(view[1, 1]), float(view[1, 2])]
        self._fwd = [-float(view[2, 0]), -float(view[2, 1]), -float(view[2, 2])]
        self._f = 1.0 / max(1e-6, math.tan(math.radians(float(base_cam.fov)) * 0.5))
        self.near = float(base_cam.near)
        self.far = float(base_cam.far)

    def project(self, x: float, y: float, z: float) -> Optional[Tuple[float, float, float]]:
        """Projects world coordinates to scaled overlay pixel coordinates."""
        res = self._base.project(x, y, z, screen_w=self.screen_w, screen_h=self.screen_h)
        if res is None:
            return None
        return (res[0] + self._ox, res[1] + self._oy, res[2])


class GL3DScene(Node):
    """
    Hardware-accelerated 3D scene node that inherits from Node.
    Composites 3D meshes onto Skia canvas with genuine ModernGL depth testing,
    multi-light GGX PBR shading, hierarchical transforms, and 2D billboard overlays.
    """

    def __init__(
        self,
        width: int = 1920,
        height: int = 1080,
        camera: Optional[Any] = None,
        light_dir: Tuple[float, float, float] = (0.5, 1.0, -0.8),
        light_color: Tuple[float, float, float] = (1.0, 1.0, 1.0),
        lights: Optional[List[GL3DLight]] = None,
        meshes: Optional[List[Any]] = None,
        **kwargs,
    ):
        """Initialize instance state."""
        st, node_kw = split_opts(kwargs, _GL3D_SCENE_OPT_DEFAULTS, passthrough_keys=("x", "y", "pos", "color", "opacity", "scale", "rotation"))
        super().__init__(**node_kw)
        self.width = int(width)
        self.height = int(height)
        self._source_camera = None
        self.set_camera(camera if camera is not None else GL3DCamera(pos=(0.0, 0.0, -750.0), look_at=(0.0, 0.0, 0.0)))
        self.light_dir = light_dir
        self.light_color = light_color
        self.lights: Optional[List[GL3DLight]] = list(lights) if lights is not None else None
        self.meshes: List[Any] = list(meshes) if meshes else []
        self.shadows = bool(st["shadows"])
        self.shadow_map_size = int(st["shadow_map_size"])
        self.shadow_bias = float(st["shadow_bias"])
        self.shadow_ortho_size = float(st["shadow_ortho_size"]) if st["shadow_ortho_size"] is not None else None
        self.dof = bool(st["dof"])
        self.dof_focus_dist = float(st["dof_focus_dist"]) if st["dof_focus_dist"] is not None else None
        self.dof_focal_range = float(st["dof_focal_range"])
        self.dof_falloff_range = float(st["dof_falloff_range"])
        self.dof_max_blur = float(st["dof_max_blur"])
        self.dof_bokeh_boost = float(st["dof_bokeh_boost"])
        self.dof_aperture_blades = int(st["dof_aperture_blades"])
        self.fog = bool(st["fog"])
        self.fog_color = tuple(st["fog_color"][:3])
        self.fog_density = float(st["fog_density"])
        self.fog_start = float(st["fog_start"])
        self.contact_shadow = bool(st["contact_shadow"])
        self.ground_y = float(st["ground_y"]) if st["ground_y"] is not None else None
        self.contact_shadow_alpha = float(st["contact_shadow_alpha"])

        is_moderngl_available(require=True)
        self.renderer: Optional[GL3DRenderer] = GL3DRenderer(self.width, self.height)

    expose_opts_signature(__init__, _GL3D_SCENE_OPT_DEFAULTS)

    def set_camera(self, camera: Any) -> "GL3DScene":
        """Set camera."""
        if isinstance(camera, GL3DCamera):
            self._source_camera = None
            self.camera = camera
        elif hasattr(camera, "project"):
            self._source_camera = camera
            self.camera = GL3DCamera.from_perspective_camera(camera)
        else:
            self._source_camera = None
            self.camera = camera
        return self

    def set_dof(
        self,
        enabled: bool = True,
        focus_dist: Optional[float] = None,
        focal_range: float = 180.0,
        falloff_range: float = 450.0,
        max_blur: float = 12.0,
        bokeh_boost: float = 1.4,
        aperture_blades: int = 6,
    ) -> "GL3DScene":
        """Configures hardware 3D depth-buffer Depth of Field (DoF) for this 3D scene."""
        self.dof = bool(enabled)
        self.dof_focus_dist = float(focus_dist) if focus_dist is not None else None
        self.dof_focal_range = float(focal_range)
        self.dof_falloff_range = float(falloff_range)
        self.dof_max_blur = float(max_blur)
        self.dof_bokeh_boost = float(bokeh_boost)
        self.dof_aperture_blades = int(aperture_blades)
        return self

    def set_atmosphere(
        self,
        fog: bool = True,
        fog_color: Tuple[float, float, float] = (12, 16, 26),
        fog_density: float = 0.0012,
        fog_start: float = 650.0,
        contact_shadow: bool = True,
        ground_y: Optional[float] = None,
        contact_shadow_alpha: float = 0.48,
    ) -> "GL3DScene":
        """Configures exponential 3D depth fog and procedural floor contact shadows."""
        self.fog = bool(fog)
        self.fog_color = tuple(fog_color[:3])
        self.fog_density = float(fog_density)
        self.fog_start = float(fog_start)
        self.contact_shadow = bool(contact_shadow)
        self.ground_y = float(ground_y) if ground_y is not None else None
        self.contact_shadow_alpha = float(contact_shadow_alpha)
        return self

    def add(self, *items: Any) -> "GL3DScene":
        """Adds one or more meshes or objects to the 3D scene."""
        for item in items:
            if item not in self.meshes:
                self.meshes.append(item)
        return self

    def add_mesh(self, *items: Any) -> "GL3DScene":
        """Add mesh."""
        return self.add(*items)

    def remove(self, *items: Any) -> "GL3DScene":
        """Removes one or more meshes or objects from the 3D scene."""
        for item in items:
            if item in self.meshes:
                self.meshes.remove(item)
        return self

    def clear(self) -> "GL3DScene":
        """Clears all registered meshes and overlay objects from the scene."""
        self.meshes.clear()
        return self

    def update(self, dt: float) -> None:
        """Advances scene animations and child objects by ``dt`` seconds."""
        super().update(dt)
        for m in self.meshes:
            if hasattr(m, "update") and callable(m.update):
                m.update(dt)

    def _collect_shape_gl_meshes(self, item: Any, gl_m: GL3DMesh, out: List[GL3DMesh], visited: set) -> None:
        """Internal helper to collect shape gl meshes."""
        faces, edges = getattr(item, "_faces", None), getattr(item, "_edges", None)
        if faces is None or edges is None:
            self._collect_gl_meshes(gl_m, out, visited)
            return
        mode = getattr(item, "wire_mode", "lines")
        is_tubes = (mode == "tubes")
        is_miter = mode in ("miter", "cad", "mitered", "miter_ribbons", "ribbons")
        if getattr(item, "show_faces", True) and len(faces) > 0:
            if (is_tubes or is_miter) and gl_m.material is not None:
                gl_m.material.show_wireframe = False
            self._collect_gl_meshes(gl_m, out, visited)

        if not (getattr(item, "show_wireframe", True) and (len(edges) > 0 or len(faces) > 0)):
            return
        wire_m = (
            item.to_tube_mesh() if (is_tubes and hasattr(item, "to_tube_mesh")) else
            item.to_miter_mesh() if (is_miter and hasattr(item, "to_miter_mesh")) else
            None
        )
        if wire_m is not None:
            self._collect_gl_meshes(wire_m, out, visited)
            return
        if (is_tubes or is_miter) and gl_m.material is not None:
            gl_m.material.show_wireframe = True
        self._collect_gl_meshes(gl_m, out, visited)

    def _collect_gl_meshes(self, item: Any, out: List[GL3DMesh], visited: set) -> None:
        """Internal helper to collect gl meshes."""
        if isinstance(item, GL3DMesh):
            if id(item) in visited:
                return
            visited.add(id(item))
            out.append(item)
            for child in getattr(item, "children", ()):
                self._collect_gl_meshes(child, out, visited)
            return
        if hasattr(item, "to_gl_mesh"):
            gl_m = item.to_gl_mesh()
            if gl_m is not None:
                self._collect_shape_gl_meshes(item, gl_m, out, visited)
            return
        if hasattr(item, "_verts") or hasattr(item, "verts"):
            self._collect_gl_meshes(GL3DMesh.from_mesh3d(item), out, visited)

    def _build_overlay_proxy_cam(
        self, cam_2d: Any, w: int, h: int, dest_x: float, dest_y: float, has_gl_surf: bool
    ) -> Optional[_SceneOverlayCamProxy]:
        """Internal helper to build overlay proxy cam."""
        if self.camera is None:
            return None
        cam2d_zoom = float(getattr(cam_2d, "zoom", 1.0) or 1.0) if cam_2d is not None else 1.0
        if cam_2d is not None and hasattr(cam_2d, "transform"):
            proj_w, proj_h = float(w) / max(1e-5, cam2d_zoom), float(h) / max(1e-5, cam2d_zoom)
            ox, oy = float(self.x), float(self.y)
        else:
            proj_w, proj_h = float(w), float(h)
            ox = float(dest_x) if has_gl_surf else float(self.x)
            oy = float(dest_y) if has_gl_surf else float(self.y)
        return _SceneOverlayCamProxy(self.camera, proj_w, proj_h, ox, oy)

    def _draw_overlay_item(
        self, m: Any, surface: Surface, cam_2d: Any, scene_alpha: float, get_proxy_cam: Any
    ) -> None:
        """Draws per-item 2D annotations or billboard overlays with temporary camera & opacity binding."""
        is_overlay = hasattr(m, "_draw_overlay_annotations")
        is_billboard = (
            not is_overlay
            and not isinstance(m, GL3DMesh)
            and not hasattr(m, "to_gl_mesh")
            and not hasattr(m, "_verts")
            and not hasattr(m, "verts")
            and hasattr(m, "draw")
        )
        if not (is_overlay or is_billboard):
            return
        bind_cam = hasattr(m, "cam") and getattr(m, "cam", None) is None and self.camera is not None
        if bind_cam:
            m.cam = get_proxy_cam()
        orig_op = getattr(m, "opacity", 255)
        changed_op = scene_alpha < 0.999 and isinstance(orig_op, (int, float))
        if changed_op:
            m.opacity = int(round(orig_op * scene_alpha))
        try:
            if is_overlay:
                m._draw_overlay_annotations(surface, camera_2d=cam_2d)
            else:
                m.draw(surface, camera=cam_2d)
        finally:
            if changed_op:
                m.opacity = orig_op
            if bind_cam:
                m.cam = None

    def draw(self, surface: Surface, camera=None) -> None:
        """Renders all 3D meshes via GPU ModernGL in a shared depth buffer pass."""
        if not self.visible or self.opacity <= 0:
            return
        w, h = surface.get_size()
        is_moderngl_available(require=True)
        if self.renderer is None:
            self.renderer = GL3DRenderer(w, h)
        elif self.renderer.is_active and (w != self.renderer.width or h != self.renderer.height):
            self.renderer.resize(w, h)
        if not self.renderer.is_active:
            raise RuntimeError("ModernGL GL3DRenderer is inactive; hardware/OpenGL 3.3 context required.")

        if self._source_camera is not None:
            self.camera = GL3DCamera.from_perspective_camera(self._source_camera)

        scene_alpha = max(0.0, min(1.0, float(self.opacity) / 255.0))
        active_meshes: List[GL3DMesh] = []
        visited: set = set()
        for m in self.meshes:
            if getattr(m, "visible", True):
                self._collect_gl_meshes(m, active_meshes, visited)

        gl_surf = self.renderer.render(
            active_meshes, self.camera, light_dir=self.light_dir, light_color=self.light_color,
            lights=self.lights, shadows=self.shadows, shadow_map_size=self.shadow_map_size,
            shadow_bias=self.shadow_bias, shadow_ortho_size=self.shadow_ortho_size,
            dof=self.dof, dof_focus_dist=self.dof_focus_dist,
            dof_focal_range=self.dof_focal_range, dof_falloff_range=self.dof_falloff_range,
            dof_max_blur=self.dof_max_blur, dof_bokeh_boost=self.dof_bokeh_boost,
            dof_aperture_blades=self.dof_aperture_blades,
            fog=self.fog, fog_color=self.fog_color,
            fog_density=self.fog_density, fog_start=self.fog_start,
            contact_shadow=self.contact_shadow, ground_y=self.ground_y,
            contact_shadow_alpha=self.contact_shadow_alpha,
        )
        dest_x, dest_y = float(self.x), float(self.y)
        if gl_surf is not None:
            zoom = self.resolve_zoom(surface, camera)
            if camera is not None and hasattr(camera, "transform"):
                bx, by = camera.transform(float(self.x), float(self.y))
                cx0, cy0 = camera.transform(0.0, 0.0)
                dest_x, dest_y = float(bx - cx0), float(by - cy0)
            else:
                dest_x, dest_y = float(self.x) * zoom, float(self.y) * zoom
            surface.blit(gl_surf, (dest_x, dest_y), alpha=scene_alpha)

        cam_2d = camera if (camera is not None and not (hasattr(camera, "screen_w") and hasattr(camera, "pos"))) else None
        proxy_cache = [None]
        get_proxy = lambda: proxy_cache[0] if proxy_cache[0] is not None else proxy_cache.__setitem__(0, self._build_overlay_proxy_cam(cam_2d, w, h, dest_x, dest_y, gl_surf is not None)) or proxy_cache[0]

        for m in self.meshes:
            if getattr(m, "visible", True):
                self._draw_overlay_item(m, surface, cam_2d, scene_alpha, get_proxy)

    def destroy(self) -> None:
        """Releases GPU mesh resources and OpenGL offscreen buffers."""
        for m in self.meshes:
            if isinstance(m, GL3DMesh) or hasattr(m, "release"):
                m.release()
        if self.renderer is not None:
            self.renderer.destroy()
            self.renderer = None


__all__ = ["GL3DScene"]
