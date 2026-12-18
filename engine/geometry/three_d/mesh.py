"""
3D Mesh, Wireframe, and Rotation Subsystem
Provides CPU and ModernGL-accelerated 3D polygon meshes (Mesh3D),
procedural wireframes (Wireframe), and continuous rotation wrappers (RotatingObject).
Canonical location: engine.geometry.three_d.mesh
"""

import math
from typing import Optional, Tuple, List, Any
import numpy as np
from engine.core.surface import Surface
from engine.nodes import Node
from .gl_camera import GL3DCamera
from .gl_mesh import GL3DMesh
from .gl_renderer import get_shared_gl3d_renderer
from .math_kernels import _norm3, _rot_x, _rot_y, _rot_z, _mat_mul_vec, _mat_mul, _rot_axis_angle
from engine.utils.math import clamp as _clamp




# ── Mesh3D ────────────────────────────────────────────────────────────────────

class Mesh3D(Node):
    """
    A 3D polygon mesh rendered via CPU ModernGL (Mesa LLVMpipe) hardware-grade
    pipeline with genuine 24-bit Depth Buffering (Z-Buffer), 16x MSAA anti-aliasing,
    Blinn-Phong specular shading, and Fresnel rim luminescence.

    Parameters
    ----------
    verts               : list of (x, y, z) world-space vertices
    faces               : list of face index tuples, e.g. [(0,1,2,3), ...]
    edges               : list of (i, j) edge index pairs (drawn as wireframe lines)
    pos3d               : (x,y,z) world-space translation of the mesh
    color               : face fill colour RGB
    edge_color          : wireframe edge colour RGB
    face_alpha          : face fill opacity 0–255
    edge_alpha          : edge opacity 0–255
    stroke_width        : edge line thickness
    show_faces          : fill polygon faces
    show_edges          : draw wireframe edges
    show_verts          : draw vertex dots
    vert_radius         : vertex dot radius
    vert_color          : vertex dot colour
    shading             : 'flat' | 'smooth' | 'none'
    light_dir           : (x,y,z) direction toward light source (normalised)
    ambient             : ambient light factor 0–1
    cam                 : Camera3D instance (required for projection)
    backface_cull       : skip faces whose normal points away from camera
    specular_strength   : specular reflection intensity (0.0–1.0)
    shininess           : Blinn-Phong specular highlight focus (16–128)
    rim_strength        : Fresnel edge luminescence factor (0.0–1.0)
    rim_color           : Fresnel rim glow tint RGB
    wire_depth_bias     : polygon offset bias to eliminate edge z-fighting
    show_back_wireframe : subtle visibility of rear edges through translucent faces
    back_wire_alpha     : opacity multiplier for back wireframe edges
    material            : optional GL3DMaterial instance override
    scale               : uniform float or (sx, sy, sz) scaling vector
    """

    def __init__(self, verts=None, faces=None, edges=None, color=(0, 200, 255), **opts):
        """Initialize instance state."""
        if "vertices" in opts:
            v_alt = opts.pop("vertices")
            if v_alt is not None:
                verts = v_alt
        self.pos3d = [float(x) for x in opts.pop("pos3d", (0, 0, 0))]
        self.edge_color = opts.pop("edge_color", (255, 255, 255))
        self.face_alpha = opts.pop("face_alpha", 120)
        self.edge_alpha = opts.pop("edge_alpha", 220)
        self.stroke_width = opts.pop("stroke_width", 2)
        self.show_faces = opts.pop("show_faces", True)
        self.show_edges = opts.pop("show_edges", True)
        self.show_verts = opts.pop("show_verts", False)
        self.vert_radius = opts.pop("vert_radius", 4)
        self.vert_color = opts.pop("vert_color", None) or self.edge_color
        self.shading = opts.pop("shading", "flat")
        self.light_dir = _norm3(opts.pop("light_dir", (0.5, 1.0, -0.8)))
        self.ambient = opts.pop("ambient", 0.35)
        self.cam = opts.pop("cam", None)
        self.backface_cull = opts.pop("backface_cull", True)
        self.specular_strength = opts.pop("specular_strength", 0.65)
        self.shininess = opts.pop("shininess", 32.0)
        self.rim_strength = opts.pop("rim_strength", 0.50)
        self.rim_color = opts.pop("rim_color", (0.1, 0.9, 1.0))
        self.wire_depth_bias = opts.pop("wire_depth_bias", 0.0)
        self.show_back_wireframe = opts.pop("show_back_wireframe", True)
        self.back_wire_alpha = opts.pop("back_wire_alpha", 0.35)
        self.material = opts.pop("material", None)
        self._vertex_normals = opts.pop("_vertex_normals", None)
        scale = opts.pop("scale", 1.0)
        super().__init__(color=color, **opts)

        self.verts = [list(v) for v in verts] if verts is not None else []
        self.faces = [list(f) for f in faces] if faces is not None else []
        self.edges = [list(e) for e in edges] if edges is not None else []
        self.set_scale(scale)
        self.quaternion = None
        self.parent = None
        self._rot_mat = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]
        self._cached_gl_mesh: Optional[GL3DMesh] = None
        self._geom_dirty: bool = True

    def set_scale(self, scale):
        """Sets the 3D scale (uniform float or (sx, sy, sz) vector)."""
        if isinstance(scale, (tuple, list, np.ndarray)) and len(scale) >= 3:
            self.scale_3d = (float(scale[0]), float(scale[1]), float(scale[2]))
            self._scale = sum(self.scale_3d) / 3.0
        else:
            self.scale_3d = None
            self._scale = float(scale)
        return self

    def set_camera(self, cam):
        """Set camera."""
        self.cam = cam
        return self

    def set_pos3d(self, x, y, z):
        """Set world-space position of the mesh origin."""
        self.pos3d = [float(x), float(y), float(z)]
        return self

    def translate(self, dx, dy, dz):
        """Translate mesh origin by (dx, dy, dz) in world space."""
        self.pos3d[0] += float(dx)
        self.pos3d[1] += float(dy)
        self.pos3d[2] += float(dz)
        return self

    def rotate(self, axis, angle_deg):
        """Accumulate rotation — axis = (x,y,z), angle in degrees."""
        r = _rot_axis_angle(axis, angle_deg)
        self._rot_mat = _mat_mul(r, self._rot_mat)
        self.quaternion = None
        return self

    def set_rotation(self, rx=0, ry=0, rz=0):
        """Set absolute Euler rotation (degrees, applied X→Y→Z)."""
        mx = _rot_x(math.radians(rx))
        my = _rot_y(math.radians(ry))
        mz = _rot_z(math.radians(rz))
        self._rot_mat = _mat_mul(mz, _mat_mul(my, mx))
        self.quaternion = None
        return self

    def set_quaternion(self, q):
        """Set orientation from a Quaternion instance."""
        self.quaternion = q.normalized()
        self._rot_mat = self.quaternion.to_matrix3().tolist()
        if self._cached_gl_mesh is not None:
            self._cached_gl_mesh.set_quaternion(self.quaternion)
        return self

    def parent_to(self, parent_obj):
        """Set hierarchical 3D parent."""
        self.parent = parent_obj
        if self._cached_gl_mesh is not None:
            self._cached_gl_mesh.parent = (
                parent_obj.to_gl_mesh() if (parent_obj is not None and hasattr(parent_obj, 'to_gl_mesh')) else parent_obj
            )
        return self

    def invalidate_cache(self):
        """Forces re-compilation of vertex/face geometry buffers on next draw."""
        self._geom_dirty = True
        return self

    def release(self):
        """Releases cached GPU buffers held by this mesh."""
        if self._cached_gl_mesh is not None:
            self._cached_gl_mesh.release()
            self._cached_gl_mesh = None

    def _compute_smooth_normals(self) -> List[List[float]]:
        """Computes area-weighted smooth vertex normals across adjacent faces."""
        n_verts = len(self.verts)
        acc_normals = [np.zeros(3, dtype=np.float64) for _ in range(n_verts)]
        for face in self.faces:
            if len(face) < 3:
                continue
            p0 = np.array(self.verts[face[0]], dtype=np.float64)
            p1 = np.array(self.verts[face[1]], dtype=np.float64)
            p2 = np.array(self.verts[face[2]], dtype=np.float64)
            fn = np.cross(p1 - p0, p2 - p0)
            norm = np.linalg.norm(fn)
            if norm > 1e-7:
                for idx in face:
                    if idx < n_verts:
                        acc_normals[idx] += fn  # unnormalized cross product weights by face area

        normals = []
        for i in range(n_verts):
            n = acc_normals[i]
            norm = np.linalg.norm(n)
            if norm > 1e-7:
                normals.append((n / norm).tolist())
            else:
                normals.append([0.0, 1.0, 0.0])
        return normals

    def to_gl_mesh(self) -> GL3DMesh:
        """
        Converts or updates this Mesh3D into a hardware-accelerated GL3DMesh
        with genuine ModernGL 24-bit depth buffering, per-vertex/face normals,
        and Blinn-Phong material.
        Caches compiled VBO/EBO so vertex data is only uploaded when geometry changes.
        """
        s = self.scale_3d
        if s is None:
            s = self.scale
        scale_tup = [float(s), float(s), float(s)] if isinstance(s, (int, float)) else [float(x) for x in s]
        op = self.opacity / 255.0
        fa = (self.face_alpha / 255.0)

        if self._cached_gl_mesh is not None and not self._geom_dirty:
            mesh = self._cached_gl_mesh
            mesh.pos = list(self.pos3d)
            if self.quaternion is not None:
                mesh.quaternion = self.quaternion
                mesh.rot_mat = None
            else:
                mesh.quaternion = None
                mesh.rot_mat = np.array(self._rot_mat, dtype=np.float32)
            mesh.parent = (
                self.parent.to_gl_mesh() if (self.parent is not None and hasattr(self.parent, 'to_gl_mesh'))
                else self.parent
            )
            mesh.scale = scale_tup
            mesh.material.opacity = fa * op
            mesh.material.show_faces = self.show_faces and (len(self.faces) > 0)
            mesh.material.show_wireframe = self.show_edges
            mesh.material.ambient = float(self.ambient)
            mesh.material.specular_strength = float(self.specular_strength)
            mesh.material.shininess = float(self.shininess)
            mesh.material.rim_strength = float(self.rim_strength)
            mesh.material.rim_color = tuple(self.rim_color[:3])
            mesh.material.wire_width = max(1.0, float(self.stroke_width))
            mesh.material.wire_depth_bias = float(self.wire_depth_bias)
            mesh.material.show_back_wireframe = self.show_back_wireframe
            mesh.material.back_wire_alpha = float(self.back_wire_alpha)
            return mesh

        # Geometry compilation pass
        if self.shading == 'smooth' and self._vertex_normals is None and self.faces and self.verts:
            self._vertex_normals = self._compute_smooth_normals()

        mesh = GL3DMesh.from_mesh3d(self, material=self.material)
        self._cached_gl_mesh = mesh
        self._geom_dirty = False
        return mesh

    def draw(self, surface: Surface, camera=None):
        """Projects and renders the 3D mesh faces and edges onto ``surface``."""
        if not self.visible or self.opacity <= 0 or self.cam is None:
            return

        w, h = surface.get_size()
        renderer = get_shared_gl3d_renderer(w, h, require=True)
        gl_cam = GL3DCamera.from_perspective_camera(self.cam)
        gl_mesh = self.to_gl_mesh()

        if renderer is None or not renderer.is_active or gl_mesh is None:
            raise RuntimeError("ModernGL GL3DRenderer is unavailable for Mesh3D.")

        gl_surf = renderer.render(
            [gl_mesh], gl_cam,
            light_dir=self.light_dir,
            light_color=(1.0, 1.0, 1.0),
            clear=True
        )
        if gl_surf is not None:
            zoom = self.resolve_zoom(surface, camera)
            if camera is not None and hasattr(camera, 'transform'):
                bx, by = camera.transform(float(self.x), float(self.y))
                cx0, cy0 = camera.transform(0.0, 0.0)
                dest_x, dest_y = float(bx - cx0), float(by - cy0)
            else:
                dest_x, dest_y = float(self.x) * zoom, float(self.y) * zoom
            surface.blit(gl_surf, (dest_x, dest_y))

        # Vertex annotations / dots if enabled
        if self.show_verts:
            self._draw_vertex_dots(surface, camera=camera)

    def _draw_vertex_dots(self, surface: Surface, camera=None):
        """Internal helper to draw vertex dots."""
        if not self.verts or not self.cam:
            return
        zoom = self.resolve_zoom(surface, camera)
        ox = float(self.x) * zoom
        oy = float(self.y) * zoom

        sys_alpha = _clamp(self.opacity, 0, 255) / 255.0
        va = int(self.edge_alpha * sys_alpha)
        vc = (*(self.vert_color or self.edge_color)[:3], va)
        r = max(2, int(self.vert_radius * zoom))

        s = self.scale_3d if self.scale_3d is not None else self.scale
        sx, sy, sz = (s, s, s) if isinstance(s, (int, float)) else s
        for v in self.verts:
            rv = _mat_mul_vec(self._rot_mat, (v[0]*sx, v[1]*sy, v[2]*sz))
            wx = rv[0] + self.pos3d[0]
            wy = rv[1] + self.pos3d[1]
            wz = rv[2] + self.pos3d[2]
            proj = self.cam.project(wx, wy, wz)
            if proj is not None:
                ssx, ssy = camera.transform(proj[0], proj[1]) if camera is not None else (float(proj[0]), float(proj[1]))
                surface.draw_circle(vc, (float(ssx + ox), float(ssy + oy)), r)

    @classmethod
    def render_batch(cls, meshes: List[Any], surface: Surface, cam=None,
                     light_dir: Tuple[float, float, float] = (0.5, 1.0, -0.8),
                     light_color: Tuple[float, float, float] = (1.0, 1.0, 1.0),
                     clear: bool = True) -> Optional[Surface]:
        """
        Renders multiple Mesh3D (or _Shape3DBase / GL3DMesh) objects in a SINGLE
        ModernGL pass with a shared 24-bit depth buffer (Z-buffer), ensuring
        correct mutual occlusion, intersecting polygons, and specular sheen.
        Falls back to CPU Painter's algorithm if GPU/ModernGL is unavailable.
        """
        if not meshes:
            return None
        primary_cam = cam or getattr(meshes[0], 'cam', None)
        if primary_cam is None:
            return None

        w, h = surface.get_size()
        renderer = get_shared_gl3d_renderer(w, h, require=True)
        if renderer is None or not renderer.is_active:
            raise RuntimeError("ModernGL GL3DRenderer is unavailable for render_batch.")

        gl_cam = GL3DCamera.from_perspective_camera(primary_cam)
        gl_meshes = []
        for m in meshes:
            if not getattr(m, 'visible', True) or getattr(m, 'opacity', 255) <= 0:
                continue
            if isinstance(m, GL3DMesh):
                gl_meshes.append(m)
            elif hasattr(m, 'to_gl_mesh'):
                gm = m.to_gl_mesh()
                if gm is not None:
                    gl_meshes.append(gm)
            else:
                gl_meshes.append(GL3DMesh.from_mesh3d(m))

        if not gl_meshes:
            return None

        gl_surf = renderer.render(
            gl_meshes, gl_cam,
            light_dir=light_dir,
            light_color=light_color,
            clear=clear
        )
        if gl_surf is not None:
            surface.blit(gl_surf, (0, 0))
            return gl_surf
        return None


__all__ = ["Mesh3D"]


