"""Tube lattice and CAD mitered wireframe GL3DMesh compilation mixin for _Shape3DBase."""

from typing import Any, List, Optional, Tuple
import numpy as np

from engine.utils.math import clamp as _clamp
from .gl_material import GL3DMaterial
from .gl_mesh import GL3DMesh
from ._helpers import _build_tube_cylinder, _build_tube_sphere


class _Shape3DWireMixin:
    """Provides 3D tube-and-sphere and CAD mitered wireframe GL3DMesh compilation."""

    def _build_wireframe_tubes_and_spheres(
        self, radius: float, divs: int = 12, lat_divs: int = 8
    ) -> Tuple[List, List, List, List]:
        """Builds 3D cylindrical tubes along edges and spherical ball joints at vertices."""
        if not self._verts or not self._edges:
            return [], [], [], []
        all_verts, all_normals, all_indices, all_colors = [], [], [], []
        edge_vert_incident_colors = {}
        for edge_idx, e in enumerate(self._edges):
            c = self._get_edge_color(edge_idx, e[0], e[1])
            col_norm = [c[0] / 255.0, c[1] / 255.0, c[2] / 255.0, 1.0]
            edge_vert_incident_colors.setdefault(e[0], []).append(col_norm)
            edge_vert_incident_colors.setdefault(e[1], []).append(col_norm)
            v, n, idx = _build_tube_cylinder(self._verts[e[0]], self._verts[e[1]], radius, divs=divs, base_offset=len(all_verts))
            all_verts.extend(v)
            all_normals.extend(n)
            all_indices.extend(idx)
            all_colors.extend([col_norm] * len(v))

        for v_idx, inc_colors in edge_vert_incident_colors.items():
            avg_c = np.mean(inc_colors, axis=0).tolist() if inc_colors else [1.0, 1.0, 1.0, 1.0]
            v, n, idx = _build_tube_sphere(self._verts[v_idx], radius, divs=divs, lat_divs=lat_divs, base_offset=len(all_verts))
            all_verts.extend(v)
            all_normals.extend(n)
            all_indices.extend(idx)
            all_colors.extend([avg_c] * len(v))
        return all_verts, all_normals, all_indices, all_colors

    def _build_wireframe_tubes(self, radius: float) -> Tuple[List, List, List, List]:
        """Internal helper to build wireframe tubes."""
        return self._build_wireframe_tubes_and_spheres(radius=radius)

    def _sync_wire_mesh_dynamic(self, wire_mesh: GL3DMesh, ep: float) -> None:
        """Internal helper to sync wire mesh dynamic."""
        self._sync_gl_mesh_transform(wire_mesh, ep)
        if wire_mesh.material is not None:
            sys_alpha = _clamp(self.opacity, 0, 255) / 255.0
            ep_factor = ep if ep < 0.999 else 1.0
            wire_mesh.material.opacity = _clamp((self.edge_alpha / 255.0) * sys_alpha * ep_factor, 0.0, 1.0)

    def to_tube_mesh(self, radius: Optional[float] = None, material: Optional[Any] = None) -> Optional[GL3DMesh]:
        """Converts wireframe edges and vertices to a 3D tube & sphere GL3DMesh."""
        if not self._verts:
            return None
        r_val = float(radius) if radius is not None else (float(self.edge_radius) if self.edge_radius is not None else max(0.5, float(self.stroke_width) * 0.5))
        if self._geometry_dirty:
            self._rebuild()

        if self._cached_tube_mesh is None or self._tube_dirty:
            if self._cached_tube_mesh is not None:
                self._cached_tube_mesh.release()
            tube_data = self._build_wireframe_tubes(radius=r_val)
            if not tube_data or not tube_data[0]:
                return None
            ea = self.edge_alpha / 255.0
            if len(tube_data) >= 4:
                t_verts, t_normals, t_indices, t_colors = tube_data[:4]
                colors = np.array(t_colors, dtype=np.float32)
            else:
                t_verts, t_normals, t_indices = tube_data[:3]
                r, g, b = [c / 255.0 for c in self.edge_color[:3]]
                colors = np.full((len(t_verts), 4), [r, g, b, 1.0], dtype=np.float32)
            mat = material or self.edge_material or GL3DMaterial.neon((255, 255, 255))
            mat.show_faces, mat.show_wireframe, mat.is_wireframe, mat.opacity = True, False, True, ea
            s = self.scale
            scale_tup = (s, s, s) if isinstance(s, (int, float)) else tuple(s)
            self._cached_tube_mesh = GL3DMesh(
                verts=np.array(t_verts, dtype=np.float32), normals=np.array(t_normals, dtype=np.float32),
                colors=colors, indices=np.array(t_indices, dtype=np.uint32),
                material=mat, pos=list(self.pos3d), rot_mat=self._rot_mat, scale=scale_tup,
            )
            self._tube_dirty = False

        self._sync_wire_mesh_dynamic(self._cached_tube_mesh, self._eased())
        return self._cached_tube_mesh

    def _compute_face_and_vertex_normals(self, raw_v: List[np.ndarray]) -> Tuple[List[np.ndarray], List[np.ndarray]]:
        """Computes outward face normals and averaged vertex normals for miter offsets."""
        face_normals = []
        vert_normals = [np.zeros(3, dtype=np.float64) for _ in raw_v]
        for face in self._faces:
            if len(face) < 3:
                face_normals.append(np.array([0.0, 1.0, 0.0]))
                continue
            pts = [raw_v[i] for i in face[:3]]
            fn = np.cross(pts[1] - pts[0], pts[2] - pts[0])
            fn_len = np.linalg.norm(fn)
            fn = fn / fn_len if fn_len > 1e-7 else np.array([0.0, 1.0, 0.0])
            face_normals.append(fn)
            for vi in face:
                vert_normals[vi] += fn
        for vi, vn in enumerate(vert_normals):
            vn_len = np.linalg.norm(vn)
            vert_normals[vi] = vn / vn_len if vn_len > 1e-7 else np.array([0.0, 1.0, 0.0])
        return face_normals, vert_normals

    @staticmethod
    def _compute_miter_inner_ring(pts: List[np.ndarray], fn: np.ndarray, w: float) -> List[np.ndarray]:
        """Computes inward miter-offset corner points along a polygonal face loop."""
        k = len(pts)
        inner_pts = []
        for i in range(k):
            e_in = pts[i] - pts[(i - 1) % k]
            l_in = np.linalg.norm(e_in)
            e_in = e_in / l_in if l_in > 1e-7 else np.array([1.0, 0.0, 0.0])
            e_out = pts[(i + 1) % k] - pts[i]
            l_out = np.linalg.norm(e_out)
            e_out = e_out / l_out if l_out > 1e-7 else np.array([1.0, 0.0, 0.0])
            u_in, u_out = np.cross(fn, e_in), np.cross(fn, e_out)
            m_raw = u_in + u_out
            m_len = np.linalg.norm(m_raw)
            if m_len < 1e-6:
                m_vec, dist = u_out, w
            else:
                m_vec = m_raw / m_len
                dist = min(4.0 * w, w / max(0.1, float(np.dot(u_out, m_vec))))
            inner_pts.append(pts[i] + dist * m_vec)
        return inner_pts

    def _build_wireframe_miter(self, stroke_width: float) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Builds a watertight CAD mitered wireframe mesh along all polygonal face perimeters."""
        if not self._verts or not self._faces:
            return (
                np.zeros((0, 3), dtype=np.float32), np.zeros((0, 3), dtype=np.float32),
                np.zeros((0,), dtype=np.uint32), np.zeros((0, 4), dtype=np.float32),
            )
        raw_v = [np.array(pt, dtype=np.float64) for pt in self._verts]
        w = max(0.2, float(stroke_width))
        face_normals, vert_normals = self._compute_face_and_vertex_normals(raw_v)
        normal_offset = 0.35
        edge_map = {(min(e[0], e[1]), max(e[0], e[1])): idx for idx, e in enumerate(self._edges)}

        miter_verts, miter_normals, miter_indices, miter_colors = [], [], [], []
        base_idx = 0
        for f_idx, face in enumerate(self._faces):
            k = len(face)
            if k < 3:
                continue
            pts = [raw_v[i] for i in face]
            fn = face_normals[f_idx]
            inner_pts = self._compute_miter_inner_ring(pts, fn, w)
            for i in range(k):
                nxt = (i + 1) % k
                u_idx, v_idx = face[i], face[nxt]
                p0 = pts[i] + vert_normals[u_idx] * normal_offset
                p1 = pts[nxt] + vert_normals[v_idx] * normal_offset
                q1 = inner_pts[nxt] + fn * normal_offset
                q0 = inner_pts[i] + fn * normal_offset
                edge_i = edge_map.get((min(u_idx, v_idx), max(u_idx, v_idx)), 0)
                c = self._get_edge_color(edge_i, u_idx, v_idx)
                col_norm = [c[0] / 255.0, c[1] / 255.0, c[2] / 255.0, 1.0]
                miter_verts.extend([p0, p1, q1, q0])
                miter_normals.extend([fn, fn, fn, fn])
                miter_colors.extend([col_norm, col_norm, col_norm, col_norm])
                miter_indices.extend([base_idx, base_idx + 1, base_idx + 2, base_idx, base_idx + 2, base_idx + 3])
                base_idx += 4

        return (
            np.array(miter_verts, dtype=np.float32), np.array(miter_normals, dtype=np.float32),
            np.array(miter_indices, dtype=np.uint32), np.array(miter_colors, dtype=np.float32),
        )

    def to_miter_mesh(self, stroke_width: Optional[float] = None, material: Optional[Any] = None) -> Optional[GL3DMesh]:
        """Converts polyhedron wireframe edges and faces to a CAD mitered GL3DMesh."""
        if not self._verts or not self._faces:
            return None
        w_val = max(0.5, float(stroke_width if stroke_width is not None else self.stroke_width))
        if self._geometry_dirty:
            self._rebuild()

        if self._cached_miter_mesh is None or self._miter_dirty:
            if self._cached_miter_mesh is not None:
                self._cached_miter_mesh.release()
            miter_data = self._build_wireframe_miter(stroke_width=w_val)
            if not miter_data or len(miter_data[0]) == 0:
                return None
            m_verts, m_normals, m_indices, m_colors = miter_data
            mat = material or self.edge_material or GL3DMaterial.neon((255, 255, 255))
            mat.show_faces, mat.show_wireframe, mat.is_wireframe = True, False, True
            mat.opacity = _clamp((self.edge_alpha / 255.0) * (_clamp(self.opacity, 0, 255) / 255.0), 0.0, 1.0)
            mat.wire_depth_bias = max(0.0018, float(self.wire_depth_bias if self.wire_depth_bias else mat.wire_depth_bias))
            s = self.scale
            scale_tup = (s, s, s) if isinstance(s, (int, float)) else tuple(s)
            self._cached_miter_mesh = GL3DMesh(
                verts=m_verts, normals=m_normals, colors=m_colors, indices=m_indices,
                material=mat, pos=list(self.pos3d), rot_mat=self._rot_mat, scale=scale_tup,
            )
            self._cached_miter_mesh.is_closed = bool(self.show_faces and len(self._faces) > 0)
            self._cached_miter_mesh.is_wireframe_mesh = True
            self._miter_dirty = False

        self._sync_wire_mesh_dynamic(self._cached_miter_mesh, self._eased())
        return self._cached_miter_mesh


__all__ = ["_Shape3DWireMixin"]
