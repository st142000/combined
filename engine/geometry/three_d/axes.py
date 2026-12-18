"""
3D Coordinate Axes Subsystem
Provides Axes3D for rendering 3D coordinate frames with solid shafts,
arrowheads, tick marks, and billboard labels.
Canonical location: engine.geometry.three_d.axes
"""

import math
from typing import Optional, Tuple, List
import numpy as np
from engine.core.surface import Surface
from engine.core.font import get_font
from engine.nodes import Node
from engine.camera.camera_3d import Quaternion
from engine.utils.math import clamp as _clamp
from engine.shaders import is_moderngl_available
from .gl_camera import GL3DCamera
from .gl_material import GL3DMaterial
from .gl_mesh import GL3DMesh
from .gl_renderer import get_shared_gl3d_renderer


# ── Axes3D ────────────────────────────────────────────────────────────────────

class Axes3D(Node):
    """
    Hardware-accelerated 3D coordinate axes (X=red, Y=green, Z=blue) with solid
    3D shafts, conical arrowheads, and billboard labels.
    Compatible with ModernGL depth testing and Blinn-Phong specular shading.

    Parameters
    ----------
    length            : axis length in logical px
    stroke_width      : shaft thickness in px
    head_len          : arrowhead length in logical px
    labels            : (x_label, y_label, z_label)
    label_font        : SkiaFont or None
    cam               : Camera3D
    pos3d             : (x,y,z) world origin of the axes
    show_labels       : whether to draw billboard labels (X, Y, Z)
    show_shafts       : whether to render solid 3D shafts
    show_arrows       : whether to render 3D conical arrowheads
    specular_strength : Blinn-Phong specular intensity
    shininess         : specular exponent
    rim_strength      : Fresnel rim glow intensity
    """

    def __init__(self, length=150, stroke_width=3, head_len=20, labels=("X", "Y", "Z"), cam=None, pos3d=(0, 0, 0), **opts):
        """Initialize instance state."""
        x_range = opts.pop("x_range", None)
        y_range = opts.pop("y_range", None)
        z_range = opts.pop("z_range", None)
        opts.pop("axis_config", None)
        length = opts.pop("size", length)
        if x_range is not None and length == 150:
            span = abs(x_range[1] - x_range[0])
            if span > 0:
                length = float(span * 25.0) if span < 20 else float(span)
        self.x_range, self.y_range, self.z_range = x_range, y_range, z_range
        self.length = float(length)
        self.stroke_width = float(stroke_width)
        self.head_len = float(head_len)
        self.labels = labels
        self.label_font = opts.pop("label_font", None)
        self.cam = cam
        self.pos3d = [float(x) for x in pos3d]
        self.show_labels = opts.pop("show_labels", True)
        self.show_shafts = opts.pop("show_shafts", True)
        self.show_arrows = opts.pop("show_arrows", True)
        self.specular_strength = opts.pop("specular_strength", 0.75)
        self.shininess = opts.pop("shininess", 32.0)
        self.rim_strength = opts.pop("rim_strength", 0.40)
        super().__init__(**opts)
        self.quaternion: Optional[Quaternion] = None
        self._rot_mat = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]
        self.scale_3d: Optional[Tuple[float, float, float]] = None
        self.parent = None
        self._cached_gl_mesh = None
        self._geom_dirty = True

    def set_camera(self, cam):
        """Set camera."""
        self.cam = cam
        return self

    def set_pos3d(self, x, y, z):
        """Set pos3d."""
        self.pos3d = [float(x), float(y), float(z)]
        if self._cached_gl_mesh is not None:
            self._cached_gl_mesh.pos = list(self.pos3d)
        return self

    def set_quaternion(self, q: Quaternion):
        """Set quaternion."""
        self.quaternion = q.normalized()
        self._rot_mat = self.quaternion.to_matrix3().tolist()
        if self._cached_gl_mesh is not None:
            self._cached_gl_mesh.set_quaternion(self.quaternion)
        return self

    def rotate(self, axis, angle_deg: float):
        """Applies incremental quaternion rotation around ``axis``."""
        dq = Quaternion.from_axis_angle(axis, angle_deg)
        base_q = self.quaternion if self.quaternion is not None else Quaternion.from_matrix(np.asarray(self._rot_mat, dtype=np.float64))
        return self.set_quaternion(dq * base_q)

    def set_rotation(self, rx: float = 0.0, ry: float = 0.0, rz: float = 0.0):
        """Set rotation."""
        q = Quaternion.from_euler(rx, ry, rz, order="xyz")
        return self.set_quaternion(q)

    def set_scale_3d(self, sx: float, sy: Optional[float] = None, sz: Optional[float] = None):
        """Set scale 3d."""
        sy = sx if sy is None else sy
        sz = sx if sz is None else sz
        self.scale_3d = (float(sx), float(sy), float(sz))
        self._scale = (float(sx) + float(sy) + float(sz)) / 3.0
        if self._cached_gl_mesh is not None:
            self._cached_gl_mesh.set_scale(*self.scale_3d)
        return self

    def parent_to(self, parent_obj):
        """Parent to."""
        self.parent = parent_obj
        if self._cached_gl_mesh is not None:
            self._cached_gl_mesh.parent = (
                parent_obj.to_gl_mesh() if (parent_obj is not None and hasattr(parent_obj, 'to_gl_mesh')) else parent_obj
            )
        return self

    def _resolve_scale_tuple(self) -> Tuple[float, float, float]:
        """Internal helper to resolve scale tuple."""
        s = getattr(self, 'scale_3d', None)
        if s is None:
            s = getattr(self, 'scale', 1.0)
        return (float(s), float(s), float(s)) if isinstance(s, (int, float)) else (float(s[0]), float(s[1]), float(s[2]))

    def _sync_gl_mesh_transforms(self, mesh: GL3DMesh) -> None:
        """Internal helper to sync gl mesh transforms."""
        mesh.pos = list(self.pos3d)
        mesh.scale = list(self._resolve_scale_tuple())
        if self.quaternion is not None:
            mesh.quaternion = self.quaternion
            mesh.rot_mat = None
        else:
            mesh.quaternion = None
            mesh.rot_mat = np.array(self._rot_mat, dtype=np.float32)
        if self.parent is not None:
            mesh.parent = self.parent.to_gl_mesh() if hasattr(self.parent, 'to_gl_mesh') else self.parent
        else:
            mesh.parent = None

    def _append_axis_mesh_geometry(
        self, axis_idx: int, col: Tuple[float, float, float], a: float,
        dims: Tuple[float, float, float, float], buffers: Tuple[List, List, List, List],
    ) -> None:
        """Appends a cylindrical shaft and conical arrowhead along one coordinate axis."""
        shaft_r, shaft_l, head_r, head_l = dims
        verts, normals, colors, indices = buffers
        DIV = 8
        r, g, b = col
        bases = (
            (np.array([0.0, 1.0, 0.0]), np.array([0.0, 0.0, 1.0]), np.array([1.0, 0.0, 0.0])),
            (np.array([1.0, 0.0, 0.0]), np.array([0.0, 0.0, 1.0]), np.array([0.0, 1.0, 0.0])),
            (np.array([1.0, 0.0, 0.0]), np.array([0.0, 1.0, 0.0]), np.array([0.0, 0.0, 1.0])),
        )
        u_vec, v_vec, d_vec = bases[axis_idx]

        if self.show_shafts:
            base_idx = len(verts)
            for i in range(DIV):
                ang = 2.0 * math.pi * i / DIV
                rad_n = math.cos(ang) * u_vec + math.sin(ang) * v_vec
                verts.extend([(rad_n * shaft_r).tolist(), (rad_n * shaft_r + d_vec * shaft_l).tolist()])
                normals.extend([rad_n.tolist(), rad_n.tolist()])
                colors.extend([[r, g, b, a], [r, g, b, a]])
            for i in range(DIV):
                ni = (i + 1) % DIV
                i0, i1, i2, i3 = base_idx + i * 2, base_idx + i * 2 + 1, base_idx + ni * 2 + 1, base_idx + ni * 2
                indices.extend([i0, i1, i2, i0, i2, i3])

        if self.show_arrows:
            cone_base_idx = len(verts)
            for i in range(DIV):
                ang = 2.0 * math.pi * i / DIV
                rad_n = math.cos(ang) * u_vec + math.sin(ang) * v_vec
                cone_n = rad_n * 0.8 + d_vec * 0.6
                cone_n /= np.linalg.norm(cone_n)
                verts.append((rad_n * head_r + d_vec * shaft_l).tolist())
                normals.append(cone_n.tolist())
                colors.append([r, g, b, a])
            apex_idx = len(verts)
            verts.append((d_vec * (shaft_l + head_l)).tolist())
            normals.append(d_vec.tolist())
            colors.append([r, g, b, a])
            for i in range(DIV):
                indices.extend([cone_base_idx + i, cone_base_idx + ((i + 1) % DIV), apex_idx])

    def to_gl_mesh(self) -> GL3DMesh:
        """Builds a hardware 3D mesh of X, Y, Z axes with shafts and conical arrowheads."""
        if self._cached_gl_mesh is not None and not self._geom_dirty:
            self._sync_gl_mesh_transforms(self._cached_gl_mesh)
            self._cached_gl_mesh.material.opacity = self.opacity / 255.0
            return self._cached_gl_mesh

        verts, normals, colors, indices = [], [], [], []
        shaft_r, head_r = max(1.5, self.stroke_width * 0.6), max(5.0, self.head_len * 0.35)
        shaft_l, head_l = max(1.0, self.length - self.head_len), float(self.head_len)
        a = self.opacity / 255.0
        for axis_idx, col in ((0, (1.0, 0.25, 0.25)), (1, (0.25, 0.90, 0.25)), (2, (0.25, 0.50, 1.00))):
            self._append_axis_mesh_geometry(axis_idx, col, 1.0, (shaft_r, shaft_l, head_r, head_l), (verts, normals, colors, indices))

        mat = GL3DMaterial(
            color=(1.0, 1.0, 1.0, a), ambient=0.45,
            specular_strength=float(self.specular_strength), shininess=float(self.shininess),
            rim_strength=float(self.rim_strength), opacity=a, show_faces=True, show_wireframe=False,
        )
        mesh = GL3DMesh(
            np.array(verts, dtype=np.float32), np.array(normals, dtype=np.float32),
            np.array(colors, dtype=np.float32), np.array(indices, dtype=np.uint32),
            None, material=mat, pos=self.pos3d, scale=self._resolve_scale_tuple(),
            quaternion=self.quaternion,
            rot_mat=None if self.quaternion is not None else np.array(self._rot_mat, dtype=np.float32),
        )
        self._sync_gl_mesh_transforms(mesh)
        self._cached_gl_mesh = mesh
        self._geom_dirty = False
        return mesh

    def release(self):
        """Releases cached GPU axis mesh buffers."""
        if self._cached_gl_mesh is not None:
            self._cached_gl_mesh.release()
            self._cached_gl_mesh = None

    def _draw_overlay_annotations(self, surface: Surface, camera_2d=None,
                                  off_x: Optional[float] = None, off_y: Optional[float] = None) -> None:
        """Draws billboard X/Y/Z axis tip labels aligned with world transforms."""
        if not (self.show_labels and self.labels) or not self.visible or self.opacity <= 0 or self.cam is None:
            return

        zoom = self.resolve_zoom(surface, camera_2d)
        if off_x is None or off_y is None:
            if camera_2d is not None and hasattr(camera_2d, 'transform'):
                bx, by = camera_2d.transform(float(self.x), float(self.y))
                cx0, cy0 = camera_2d.transform(0.0, 0.0)
                off_x = float(bx - cx0)
                off_y = float(by - cy0)
            else:
                off_x = float(self.x) * zoom
                off_y = float(self.y) * zoom

        alpha = _clamp(self.opacity, 0, 255)
        off = int(16 * zoom)
        gl_mesh = self.to_gl_mesh()
        world_mat = gl_mesh.get_world_matrix()

        axis_tips = [
            ((self.length + 15, 0.0, 0.0), (255, 90, 90)),
            ((0.0, self.length + 15, 0.0), (90, 235, 90)),
            ((0.0, 0.0, self.length + 15), (90, 150, 255)),
        ]

        font = self.label_font
        if font is None:
            font = get_font("Inter_24pt-Bold.ttf", max(12, int(round(22 * zoom))))

        for idx, (tip3d, col) in enumerate(axis_tips):
            if idx >= len(self.labels):
                break
            wt = world_mat @ np.array([tip3d[0], tip3d[1], tip3d[2], 1.0], dtype=np.float32)
            tp = self.cam.project(float(wt[0]), float(wt[1]), float(wt[2]))
            if tp is None:
                continue
            tsx, tsy = camera_2d.transform(tp[0], tp[1]) if camera_2d is not None else (float(tp[0]), float(tp[1]))
            tsx += float(off_x)
            tsy += float(off_y)

            label_str = self.labels[idx]
            sk_canvas = surface.canvas if hasattr(surface, "canvas") else surface
            if hasattr(font, "draw_to_canvas"):
                font.draw_to_canvas(sk_canvas, label_str, (tsx + off, tsy - off), color=(*col, alpha), anchor='center')
            elif hasattr(font, "render"):
                lbl_res = font.render(label_str, fgcolor=(*col, alpha))
                lbl = lbl_res[0] if isinstance(lbl_res, tuple) else lbl_res
                surface.blit(lbl, (tsx + off - lbl.get_width() * 0.5, tsy - off - lbl.get_height() * 0.5))

    def draw(self, surface: Surface, camera=None):
        """Renders the 3D coordinate axes and labels onto ``surface``."""
        if not self.visible or self.opacity <= 0 or self.cam is None:
            return

        w, h = surface.get_size()
        is_moderngl_available(require=True)
        renderer = get_shared_gl3d_renderer(w, h, require=True)
        gl_cam = GL3DCamera.from_perspective_camera(self.cam)
        gl_mesh = self.to_gl_mesh()

        if renderer is None or not renderer.is_active or gl_mesh is None:
            raise RuntimeError("ModernGL GL3DRenderer is unavailable for Axes3D.")

        gl_surf = renderer.render(
            [gl_mesh], gl_cam,
            light_dir=(0.5, 1.0, -0.8),
            light_color=(1.0, 1.0, 1.0),
            clear=True
        )
        zoom = self.resolve_zoom(surface, camera)
        if camera is not None and hasattr(camera, 'transform'):
            bx, by = camera.transform(float(self.x), float(self.y))
            cx0, cy0 = camera.transform(0.0, 0.0)
            ox_px, oy_px = float(bx - cx0), float(by - cy0)
        else:
            ox_px, oy_px = float(self.x) * zoom, float(self.y) * zoom

        if gl_surf is not None:
            surface.blit(gl_surf, (ox_px, oy_px))

        self._draw_overlay_annotations(surface, camera_2d=camera, off_x=ox_px, off_y=oy_px)


__all__ = ["Axes3D"]


