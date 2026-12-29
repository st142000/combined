"""
Hardware 3D Mesh Data Structure, GPU Buffer Ownership, and Procedural Generators.
"""

from typing import Any, List, Optional, Tuple
import numpy as np
import skia

from engine.camera.camera_3d import Quaternion
from engine.shaders import shared_gl_context
from .gl_camera import _euler_model_matrix
from .gl_material import GL3DMaterial, _GL_RELEASE_ERRS
from .gl_primitives import _GL3DPrimitiveMixin


def _compute_smooth_vertex_normals(verts: np.ndarray, indices: np.ndarray) -> np.ndarray:
    """Computes area-weighted smooth vertex normals for triangle index buffer."""
    n_verts = len(verts)
    normals = np.zeros((n_verts, 3), dtype=np.float32)
    if len(indices) < 3 or n_verts == 0:
        return normals
    tris = indices.reshape(-1, 3)
    v0, v1, v2 = verts[tris[:, 0]], verts[tris[:, 1]], verts[tris[:, 2]]
    fn = np.cross(v1 - v0, v2 - v0)
    np.add.at(normals, tris[:, 0], fn)
    np.add.at(normals, tris[:, 1], fn)
    np.add.at(normals, tris[:, 2], fn)
    lengths = np.linalg.norm(normals, axis=1, keepdims=True)
    return np.where(lengths > 1e-7, normals / lengths, np.array([0.0, 1.0, 0.0], dtype=np.float32)).astype(np.float32)


def _normalize_scale_center(verts: np.ndarray, scale: float, center: bool) -> np.ndarray:
    """Internal helper to normalize scale center."""
    if len(verts) == 0:
        return verts
    out = verts.astype(np.float32, copy=True)
    if center:
        out -= (np.min(out, axis=0) + np.max(out, axis=0)) * 0.5
    if scale != 1.0:
        out *= float(scale)
    return out


def _skia_image_to_unpremul_rgba(sk_img: Any) -> Optional[np.ndarray]:
    """Reads a skia.Image as straight (unpremultiplied) RGBA uint8 array for OpenGL texture upload."""
    if sk_img is None:
        return None
    w_img, h_img = int(sk_img.width()), int(sk_img.height())
    if w_img <= 0 or h_img <= 0:
        return None
    info = skia.ImageInfo.Make(
        w_img, h_img, skia.ColorType.kRGBA_8888_ColorType, skia.AlphaType.kUnpremul_AlphaType
    )
    buf = bytearray(w_img * h_img * 4)
    if sk_img.readPixels(info, buf, w_img * 4, 0, 0):
        return np.frombuffer(buf, dtype=np.uint8).reshape((h_img, w_img, 4)).copy()
    return None


def _pack_mesh3d_buffers(
    raw_verts, raw_faces, raw_edges, raw_normals, raw_uvs, rgba: Tuple[float, float, float, float]
) -> Tuple[List, List, List, List, List, List]:
    """Internal helper to pack mesh3d buffers."""
    r, g, b, a = rgba
    verts, normals, colors, uvs, indices, wire_indices = [], [], [], [], [], []
    if len(raw_faces) > 0:
        vert_offset = 0
        for face in raw_faces:
            if len(face) < 3:
                continue
            pts = [raw_verts[i] for i in face]
            fn = np.cross(np.subtract(pts[1], pts[0]), np.subtract(pts[2], pts[0]))
            n_norm = np.linalg.norm(fn)
            fn = fn / max(1e-7, n_norm) if n_norm > 1e-7 else np.array([0.0, 1.0, 0.0])
            base_i = vert_offset
            for idx, p in zip(face, pts):
                verts.append(list(p))
                normals.append(list(raw_normals[idx]) if (raw_normals is not None and idx < len(raw_normals)) else fn.tolist())
                uvs.append(list(raw_uvs[idx][:2]) if (raw_uvs is not None and idx < len(raw_uvs)) else [0.0, 0.0])
                colors.append([r, g, b, a])
                vert_offset += 1
            for k in range(1, len(face) - 1):
                indices.extend([base_i, base_i + k, base_i + k + 1])
            for k in range(len(face)):
                wire_indices.extend([base_i + k, base_i + ((k + 1) % len(face))])
    elif len(raw_edges) > 0:
        for idx, v in enumerate(raw_verts):
            verts.append(list(v))
            normals.append(list(raw_normals[idx]) if (raw_normals is not None and idx < len(raw_normals)) else [0.0, 1.0, 0.0])
            uvs.append(list(raw_uvs[idx][:2]) if (raw_uvs is not None and idx < len(raw_uvs)) else [0.0, 0.0])
            colors.append([r, g, b, a])
        for e in raw_edges:
            wire_indices.extend([e[0], e[1]])
    return verts, normals, colors, uvs, indices, wire_indices


class GL3DMesh(_GL3DPrimitiveMixin):
    """
    Hardware-accelerated 3D polygon mesh with ModernGL VBO/VAO caching,
    optional UV coordinates, quaternion rotation, and hierarchical parenting.
    """

    def __init__(
        self,
        verts: np.ndarray,
        normals: np.ndarray,
        colors: np.ndarray,
        indices: np.ndarray,
        wire_indices: Optional[np.ndarray] = None,
        **opts,
    ):
        """Initialize instance state."""
        wire_colors = opts.pop("wire_colors", None)
        wire_verts = opts.pop("wire_verts", None)
        wire_normals_a = opts.pop("wire_normals_a", None)
        wire_normals_b = opts.pop("wire_normals_b", None)
        uvs = opts.pop("uvs", None)
        rot_mat = opts.pop("rot_mat", None)
        parent = opts.pop("parent", None)

        self.verts = np.ascontiguousarray(verts, dtype=np.float32)
        self.normals = np.ascontiguousarray(normals, dtype=np.float32)
        self.colors = np.ascontiguousarray(colors, dtype=np.float32)
        self.indices = np.ascontiguousarray(indices, dtype=np.uint32)
        self.uvs = np.ascontiguousarray(uvs, dtype=np.float32) if (uvs is not None and len(uvs) == len(self.verts)) else np.zeros((len(self.verts), 2), dtype=np.float32)
        self.wire_indices = np.ascontiguousarray(wire_indices, dtype=np.uint32) if wire_indices is not None else None
        self.wire_colors = np.ascontiguousarray(wire_colors, dtype=np.float32) if wire_colors is not None else None
        self.wire_verts = np.ascontiguousarray(wire_verts, dtype=np.float32) if wire_verts is not None else None
        self.wire_normals_a = np.ascontiguousarray(wire_normals_a, dtype=np.float32) if wire_normals_a is not None else None
        self.wire_normals_b = np.ascontiguousarray(wire_normals_b, dtype=np.float32) if wire_normals_b is not None else None

        self.material = opts.pop("material", None) or GL3DMaterial()
        self.pos = list(opts.pop("pos", (0.0, 0.0, 0.0)))
        self.rot = list(opts.pop("rot", (0.0, 0.0, 0.0)))
        self.scale = list(opts.pop("scale", (1.0, 1.0, 1.0)))
        self.rot_mat = np.array(rot_mat, dtype=np.float32) if rot_mat is not None else None
        self.quaternion: Optional[Quaternion] = opts.pop("quaternion", None)
        self.parent: Optional["GL3DMesh"] = None
        self.children: List["GL3DMesh"] = []
        if parent is not None:
            parent.add_child(self)
        self._local_centroid = np.mean(self.verts, axis=0, dtype=np.float32) if len(self.verts) > 0 else np.zeros(3, dtype=np.float32)

        self.clip_plane: Optional[Tuple[float, float, float, float]] = opts.pop("clip_plane", None)
        self.clip_rim_width: float = float(opts.pop("clip_rim_width", 1.8))
        self.clip_rim_color: Tuple[float, float, float] = tuple(opts.pop("clip_rim_color", (0.28, 0.78, 1.0)))

        for attr in ("_vbo_solid", "_ebo_solid", "_vao_solid", "_vao_shadow", "_vbo_wire", "_ebo_wire", "_vao_wire", "_ebo_point", "_vao_point"):
            setattr(self, attr, None)
        self._vbo_solid_bytes = self._ebo_solid_bytes = 0
        self._gl_initialized = False
        self._has_opaque_verts: bool = True
        self._has_translucent_verts: bool = False
        self._has_hidden_verts: bool = False
        self.refresh_alpha_flags()
        if opts:
            unknown = ", ".join(sorted(opts))
            raise TypeError(f"GL3DMesh() got unexpected keyword argument(s): {unknown}")

    def refresh_alpha_flags(self) -> None:
        """Caches per-vertex alpha pass flags (opaque, translucent, hidden) from ``self.colors``."""
        if len(self.colors) == 0:
            self._has_opaque_verts = True
            self._has_translucent_verts = False
            self._has_hidden_verts = False
            return
        a = self.colors[:, 3]
        self._has_opaque_verts = bool(np.any(a >= 0.98))
        self._has_translucent_verts = bool(np.any((a > 0.004) & (a < 0.98)))
        self._has_hidden_verts = bool(np.any(a <= 0.004))

    def add_child(self, child: "GL3DMesh") -> "GL3DMesh":
        """Add child."""
        if child.parent is not None and child.parent is not self:
            child.parent.remove_child(child)
        child.parent = self
        if child not in self.children:
            self.children.append(child)
        return self

    def remove_child(self, child: "GL3DMesh") -> "GL3DMesh":
        """Remove child."""
        if child in self.children:
            self.children.remove(child)
        if child.parent is self:
            child.parent = None
        return self

    @property
    def vertices(self) -> np.ndarray:
        """Vertices."""
        return self.verts

    def set_pos(self, x: float, y: float, z: float) -> "GL3DMesh":
        """Sets the mesh translation coordinates ``(x, y, z)``."""
        self.pos = [float(x), float(y), float(z)]
        return self

    def translate(self, dx: float, dy: float, dz: float) -> "GL3DMesh":
        """Translate."""
        self.pos[0] += float(dx)
        self.pos[1] += float(dy)
        self.pos[2] += float(dz)
        return self

    def set_rotation(self, rx: float = 0.0, ry: float = 0.0, rz: float = 0.0) -> "GL3DMesh":
        """Set rotation."""
        self.rot = [float(rx), float(ry), float(rz)]
        self.rot_mat = None
        self.quaternion = None
        return self

    def set_quaternion(self, q: Quaternion) -> "GL3DMesh":
        """Set quaternion."""
        self.quaternion = q.normalized()
        self.rot_mat = None
        return self

    def rotate_axis_angle(self, axis: Tuple[float, float, float], angle_deg: float) -> "GL3DMesh":
        """Rotate axis angle."""
        dq = Quaternion.from_axis_angle(axis, angle_deg)
        if self.quaternion is not None:
            self.quaternion = (dq * self.quaternion).normalized()
        elif self.rot_mat is not None:
            self.quaternion = (dq * Quaternion.from_matrix(self.rot_mat)).normalized()
            self.rot_mat = None
        else:
            self.quaternion = (dq * Quaternion.from_euler(*self.rot, order="zyx")).normalized()
        return self

    def rotate(self, drx: float = 0.0, dry: float = 0.0, drz: float = 0.0) -> "GL3DMesh":
        """Increments mesh Euler rotation angles ``(drx, dry, drz)`` in degrees."""
        self.rot[0] += float(drx)
        self.rot[1] += float(dry)
        self.rot[2] += float(drz)
        self.rot_mat = None
        self.quaternion = None
        return self

    def set_scale(self, sx: float, sy: Optional[float] = None, sz: Optional[float] = None) -> "GL3DMesh":
        """Set scale."""
        self.scale = [float(sx), float(sy if sy is not None else sx), float(sz if sz is not None else sx)]
        return self

    def get_local_matrix(self) -> np.ndarray:
        """Return local matrix."""
        if self.quaternion is not None or self.rot_mat is not None:
            M = np.eye(4, dtype=np.float32)
            R = self.quaternion.to_matrix3() if self.quaternion is not None else self.rot_mat
            M[:3, :3] = R @ np.diag(self.scale).astype(np.float32)
            M[:3, 3] = self.pos
            return M
        return _euler_model_matrix(self.pos, self.rot, self.scale)

    def get_world_matrix(self) -> np.ndarray:
        """Return world matrix."""
        local = self.get_local_matrix()
        return (self.parent.get_world_matrix() @ local) if self.parent is not None else local

    def get_model_matrix(self) -> np.ndarray:
        """Return model matrix."""
        return self.get_world_matrix()

    def get_world_center(self) -> np.ndarray:
        """Return world center."""
        p = self.get_world_matrix() @ np.array([*self._local_centroid, 1.0], dtype=np.float32)
        return p[:3]

    def _build_interleaved_solid(self) -> np.ndarray:
        """Internal helper to build interleaved solid."""
        n_verts = len(self.verts)
        interleaved = np.empty((n_verts, 12), dtype=np.float32)
        interleaved[:, 0:3] = self.verts
        interleaved[:, 3:6] = self.normals
        interleaved[:, 6:10] = self.colors
        interleaved[:, 10:12] = self.uvs if (self.uvs is not None and len(self.uvs) == n_verts) else 0.0
        return interleaved

    def update_geometry(
        self,
        verts: Optional[np.ndarray] = None,
        normals: Optional[np.ndarray] = None,
        colors: Optional[np.ndarray] = None,
        uvs: Optional[np.ndarray] = None,
        indices: Optional[np.ndarray] = None,
    ) -> "GL3DMesh":
        """Updates CPU arrays and writes GPU VBO/EBO in-place without leaking buffers."""
        vert_changed = False
        if verts is not None:
            self.verts = np.ascontiguousarray(verts, dtype=np.float32)
            self._local_centroid = (
                np.mean(self.verts, axis=0, dtype=np.float32) if len(self.verts) > 0 else np.zeros(3, dtype=np.float32)
            )
            vert_changed = True
        if normals is not None:
            self.normals = np.ascontiguousarray(normals, dtype=np.float32)
            vert_changed = True
        if colors is not None:
            self.colors = np.ascontiguousarray(colors, dtype=np.float32)
            self.refresh_alpha_flags()
            vert_changed = True
        if uvs is not None:
            self.uvs = np.ascontiguousarray(uvs, dtype=np.float32)
            vert_changed = True
        if indices is not None:
            self.indices = np.ascontiguousarray(indices, dtype=np.uint32)

        has_vbo_upd = bool(vert_changed and self._gl_initialized and self._vbo_solid is not None and len(self.verts) > 0)
        has_ebo_upd = bool(indices is not None and self._gl_initialized and self._ebo_solid is not None)
        if has_vbo_upd or has_ebo_upd:
            with shared_gl_context():
                if has_vbo_upd:
                    raw_bytes = self._build_interleaved_solid().tobytes()
                    if len(raw_bytes) == self._vbo_solid_bytes:
                        self._vbo_solid.write(raw_bytes)
                        if (
                            verts is not None
                            and self._vbo_wire is not None
                            and self.wire_verts is None
                            and self.wire_indices is not None
                            and (self.wire_colors is None or len(self.wire_indices) != len(self.wire_colors))
                        ):
                            interleaved_w = np.empty((len(self.verts), 13), dtype=np.float32)
                            interleaved_w[:, 0:3] = self.verts
                            interleaved_w[:, 3:7] = 1.0
                            interleaved_w[:, 7:13] = 0.0
                            raw_w = interleaved_w.tobytes()
                            if len(raw_w) == self._vbo_wire.size:
                                self._vbo_wire.write(raw_w)
                    else:
                        self._release_geometry_buffers()
                        return self
                if has_ebo_upd:
                    raw_idx = self.indices.tobytes()
                    if len(raw_idx) == self._ebo_solid_bytes and len(raw_idx) > 0:
                        self._ebo_solid.write(raw_idx)
                    else:
                        self._release_geometry_buffers()
        return self

    def _release_geometry_buffers(self) -> None:
        """Releases ModernGL VBO/EBO/VAO geometry handles while preserving uploaded material textures."""
        attrs = ("_vao_solid", "_vao_shadow", "_vao_wire", "_vao_point", "_vbo_solid", "_ebo_solid", "_vbo_wire", "_ebo_wire", "_ebo_point")
        has_gl = any(getattr(self, attr, None) is not None for attr in attrs)
        if has_gl:
            with shared_gl_context():
                for attr in attrs:
                    res = getattr(self, attr, None)
                    if res is not None:
                        try:
                            res.release()
                        except _GL_RELEASE_ERRS:
                            res = None
                        setattr(self, attr, None)
        self._vbo_solid_bytes = 0
        self._ebo_solid_bytes = 0
        self._gl_initialized = False

    def release(self) -> None:
        """Releases all ModernGL buffers, VAOs, and owned material textures."""
        self._release_geometry_buffers()
        if self.material is not None and hasattr(self.material, "release"):
            self.material.release()

    @classmethod
    def from_mesh3d(cls, mesh_obj: Any, material: Optional[GL3DMaterial] = None, **kwargs) -> "GL3DMesh":
        """Converts any CPU Mesh3D or _Shape3DBase instance into a hardware GL3DMesh."""
        raw_verts = getattr(mesh_obj, "_verts", getattr(mesh_obj, "verts", []))
        raw_faces = getattr(mesh_obj, "_faces", getattr(mesh_obj, "faces", []))
        raw_edges = getattr(mesh_obj, "_edges", getattr(mesh_obj, "edges", []))
        raw_normals = getattr(mesh_obj, "_vertex_normals", None)
        raw_uvs = getattr(mesh_obj, "_uvs", getattr(mesh_obj, "uvs", None))

        c_base = getattr(mesh_obj, "fill_color", getattr(mesh_obj, "color", (80, 180, 255)))
        r, g, b = [c / 255.0 for c in c_base[:3]]
        op = getattr(mesh_obj, "opacity", 255) / 255.0
        a = (getattr(mesh_obj, "face_alpha", 255) / 255.0) * op

        verts, normals, colors, uvs, indices, wire_indices = _pack_mesh3d_buffers(
            raw_verts, raw_faces, raw_edges, raw_normals, raw_uvs, (r, g, b, 1.0)
        )
        ec = getattr(mesh_obj, "edge_color", (255, 255, 255))
        er, eg, eb = [c / 255.0 for c in ec[:3]]
        ea = (getattr(mesh_obj, "edge_alpha", 220) / 255.0) * op
        mat = material or getattr(mesh_obj, "material", None) or GL3DMaterial(
            color=(r, g, b, a), ambient=getattr(mesh_obj, "ambient", 0.35),
            specular_strength=getattr(mesh_obj, "specular_strength", 0.6),
            shininess=getattr(mesh_obj, "shininess", 32.0), rim_strength=getattr(mesh_obj, "rim_strength", 0.5),
            rim_color=getattr(mesh_obj, "rim_color", (1.0, 1.0, 1.0)), opacity=a,
            show_faces=getattr(mesh_obj, "show_faces", True) if len(raw_faces) > 0 else False,
            show_wireframe=getattr(mesh_obj, "show_edges", getattr(mesh_obj, "show_wireframe", True)),
            wire_color=(er, eg, eb, ea), wire_width=getattr(mesh_obj, "stroke_width", 1.5),
        )

        scale_val = getattr(mesh_obj, "scale_3d", None)
        if scale_val is None:
            scale_val = getattr(mesh_obj, "scale", 1.0)
        scale_tup = (scale_val, scale_val, scale_val) if isinstance(scale_val, (int, float)) else scale_val
        raw_parent = getattr(mesh_obj, "parent", None)
        parent_gl = raw_parent.to_gl_mesh() if (raw_parent is not None and hasattr(raw_parent, "to_gl_mesh")) else raw_parent
        if parent_gl is not None and "parent" not in kwargs:
            kwargs["parent"] = parent_gl

        return cls(
            np.array(verts, "f4"), np.array(normals, "f4"), np.array(colors, "f4"),
            np.array(indices, "u4") if indices else np.zeros((0,), dtype=np.uint32),
            np.array(wire_indices, "u4") if wire_indices else None,
            material=mat, pos=getattr(mesh_obj, "pos3d", (0.0, 0.0, 0.0)),
            scale=scale_tup, rot_mat=getattr(mesh_obj, "_rot_mat", None),
            quaternion=getattr(mesh_obj, "quaternion", None),
            uvs=np.array(uvs, "f4") if uvs else None, **kwargs,
        )


__all__ = ["GL3DMesh"]
