"""
GPU Mesh Compilation Mixin (_Shape3DMeshMixin) for _Shape3DBase:
Curved UV seam fixing, polyhedral triangulation, CAD mitered wireframes, and 3D tube lattices.
"""

import math
from typing import Any, Dict, List, Optional, Tuple
import numpy as np

from engine.utils.math import clamp as _clamp
from .gl_material import GL3DMaterial
from .gl_mesh import GL3DMesh
from ._helpers import _normalize_corner_caps
from .gl_wire_builder import _Shape3DWireMixin


def _dup_seam_vertex(
    orig_idx: int,
    v_list: List,
    n_list: List,
    c_list: List,
    u_list: List,
    seam_cache: Dict[int, int],
) -> int:
    """Duplicates a longitude seam vertex with `u + 1.0` to eliminate wraparound streaks."""
    dup_idx = seam_cache.get(orig_idx)
    if dup_idx is not None:
        return dup_idx
    dup_idx = len(v_list)
    v_list.append(v_list[orig_idx])
    n_list.append(n_list[orig_idx])
    c_list.append(c_list[orig_idx])
    u_list.append([u_list[orig_idx][0] + 1.0, u_list[orig_idx][1]])
    seam_cache[orig_idx] = dup_idx
    return dup_idx


class _Shape3DMeshMixin(_Shape3DWireMixin):
    """Provides ModernGL solid, tube, and CAD miter mesh compilation for _Shape3DBase."""

    @staticmethod
    def _fix_seam_uvs(
        verts: np.ndarray,
        normals: np.ndarray,
        colors: np.ndarray,
        indices: List[int],
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, Optional[np.ndarray]]:
        """Computes spherical/cylindrical UVs with duplicated wraparound seam and polar vertices."""
        if len(verts) == 0:
            return verts, normals, colors, None
        bmin, bmax = np.min(verts, axis=0), np.max(verts, axis=0)
        rel = verts - 0.5 * (bmin + bmax)
        xz_r = np.hypot(rel[:, 0], rel[:, 2])
        is_axis = (xz_r < (1e-4 * max(1e-5, float(np.max(xz_r))))).tolist()
        y_span = max(1e-5, float(bmax[1] - bmin[1]))
        uvs = np.stack([
            0.5 + np.arctan2(rel[:, 2], rel[:, 0]) / (2.0 * math.pi),
            1.0 - np.clip((verts[:, 1] - bmin[1]) / y_span, 0.0, 1.0),
        ], axis=1).astype(np.float32)
        if not indices:
            return verts, normals, colors, uvs

        v_list, n_list, c_list, u_list = verts.tolist(), normals.tolist(), colors.tolist(), uvs.tolist()
        seam_cache: Dict[int, int] = {}
        mutated = False
        orig_n = len(is_axis)

        for k in range(0, len(indices), 3):
            tri = [indices[k], indices[k + 1], indices[k + 2]]
            axis_slots = [off for off, idx_v in enumerate(tri) if idx_v < orig_n and is_axis[idx_v]]
            if len(axis_slots) == 1:
                _Shape3DMeshMixin._fix_polar_tri_uv(k, tri, axis_slots[0], indices, v_list, n_list, c_list, u_list, seam_cache)
                mutated = True
                continue
            u0, u1, u2 = u_list[tri[0]][0], u_list[tri[1]][0], u_list[tri[2]][0]
            if max(u0, u1, u2) - min(u0, u1, u2) <= 0.5:
                continue
            for offset, orig_idx, u_orig in ((0, tri[0], u0), (1, tri[1], u1), (2, tri[2], u2)):
                if u_orig < 0.5:
                    indices[k + offset] = _dup_seam_vertex(orig_idx, v_list, n_list, c_list, u_list, seam_cache)
                    mutated = True
        if mutated:
            return (
                np.array(v_list, dtype=np.float32),
                np.array(n_list, dtype=np.float32),
                np.array(c_list, dtype=np.float32),
                np.array(u_list, dtype=np.float32),
            )
        return verts, normals, colors, uvs

    @staticmethod
    def _fix_polar_tri_uv(
        k: int, tri: List[int], ax_off: int, indices: List[int],
        v_list: List, n_list: List, c_list: List, u_list: List, seam_cache: Dict[int, int],
    ) -> None:
        """Internal helper to fix polar tri uv."""
        ax_idx = tri[ax_off]
        o1, o2 = (off for off in (0, 1, 2) if off != ax_off)
        i1, i2 = tri[o1], tri[o2]
        ua, ub = u_list[i1][0], u_list[i2][0]
        if abs(ua - ub) > 0.5:
            if ua < 0.5:
                i1 = _dup_seam_vertex(i1, v_list, n_list, c_list, u_list, seam_cache)
                indices[k + o1] = i1
                ua = u_list[i1][0]
            if ub < 0.5:
                i2 = _dup_seam_vertex(i2, v_list, n_list, c_list, u_list, seam_cache)
                indices[k + o2] = i2
                ub = u_list[i2][0]
        indices[k + ax_off] = len(v_list)
        v_list.append(v_list[ax_idx])
        n_list.append(n_list[ax_idx])
        c_list.append(c_list[ax_idx])
        u_list.append([0.5 * (ua + ub), u_list[ax_idx][1]])

    def _build_edge_wire_buffers(self, raw_verts: List) -> Tuple[Optional[np.ndarray], Optional[np.ndarray], List[int]]:
        """Builds wire vertex/color/index buffers for `self._edges`."""
        if self.edge_colors is not None and len(self._edges) > 0 and len(raw_verts) > 0:
            w_verts_list, w_colors_list = [], []
            for edge_i, e in enumerate(self._edges):
                c = self._get_edge_color(edge_i, e[0], e[1])
                ea = (c[3] / 255.0) if len(c) > 3 else (self.edge_alpha / 255.0)
                col_norm = [c[0] / 255.0, c[1] / 255.0, c[2] / 255.0, ea]
                w_verts_list.extend([raw_verts[e[0]], raw_verts[e[1]]])
                w_colors_list.extend([col_norm, col_norm])
            return np.array(w_verts_list, dtype=np.float32), np.array(w_colors_list, dtype=np.float32), list(range(len(w_verts_list)))
        wire_indices = []
        for e in self._edges:
            wire_indices.extend([e[0], e[1]])
        return None, None, wire_indices

    def _build_curved_gl_mesh(self, mat: GL3DMaterial) -> GL3DMesh:
        """Internal helper to build curved gl mesh."""
        verts = np.array(self._verts, dtype=np.float32) if self._verts else np.zeros((0, 3), dtype=np.float32)
        if self._vertex_normals and len(self._vertex_normals) == len(self._verts):
            normals = np.array(self._vertex_normals, dtype=np.float32)
        else:
            normals = np.array(self._compute_default_normals(), dtype=np.float32) if self._verts else np.zeros((0, 3), dtype=np.float32)

        r, g, b = (
            [float(c) for c in mat.color[:3]] if (mat is not None and getattr(mat, "color", None) is not None)
            else [c / 255.0 for c in self.fill_color[:3]]
        )
        fa = 1.0
        colors = np.full((len(verts), 4), [r, g, b, fa], dtype=np.float32) if len(verts) > 0 else np.zeros((0, 4), dtype=np.float32)

        indices = []
        for face in self._faces:
            for k in range(1, len(face) - 1):
                indices.extend([face[0], face[k], face[k + 1]])

        wire_verts, wire_colors, wire_indices = self._build_edge_wire_buffers(self._verts)
        s = self.scale_3d if self.scale_3d is not None else self.scale
        scale_tup = (s, s, s) if isinstance(s, (int, float)) else tuple(s)

        raw_uvs = self._uvs
        if raw_uvs is not None and len(raw_uvs) == len(verts):
            uvs = np.array(raw_uvs, dtype=np.float32)
        else:
            verts, normals, colors, uvs = self._fix_seam_uvs(verts, normals, colors, indices)

        return GL3DMesh(
            verts=verts, normals=normals, colors=colors,
            indices=np.array(indices, dtype=np.uint32) if indices else np.zeros((0,), dtype=np.uint32),
            wire_indices=np.array(wire_indices, dtype=np.uint32) if wire_indices else None,
            wire_colors=wire_colors, wire_verts=wire_verts, uvs=uvs, material=mat,
            pos=list(self.pos3d), rot_mat=self._rot_mat, scale=scale_tup,
        )

    def _triangulate_polyhedral_faces(self, raw_verts: List, r: float, g: float, b: float, fa: float):
        """Expands polygonal faces into flat-shaded triangles with planar per-face UVs."""
        verts, normals, colors, indices, uvs_out = [], [], [], [], []
        raw_arr = np.array(raw_verts, dtype=np.float64) if raw_verts else np.zeros((0, 3), dtype=np.float64)
        span_all = max(1e-5, float(np.max(np.ptp(raw_arr, axis=0))) if len(raw_arr) > 0 else 1.0)
        vert_idx = 0
        for face in self._faces:
            if len(face) < 3:
                continue
            pts = [raw_verts[i] for i in face]
            ab, ac = np.subtract(pts[1], pts[0]), np.subtract(pts[2], pts[0])
            fn = np.cross(ab, ac)
            n_norm = np.linalg.norm(fn)
            fn = fn / max(1e-7, n_norm) if n_norm > 1e-7 else np.array([0.0, 1.0, 0.0])
            ab_len = float(np.linalg.norm(ab))
            t_u = ab / ab_len if ab_len > 1e-7 else np.array([1.0, 0.0, 0.0])
            t_v = np.cross(fn, t_u)
            tv_len = float(np.linalg.norm(t_v))
            t_v = t_v / tv_len if tv_len > 1e-7 else np.array([0.0, 1.0, 0.0])
            f_center = np.mean(np.array(pts, dtype=np.float64), axis=0)
            u_vals = [float(np.dot(np.subtract(p, f_center), t_u)) for p in pts]
            v_vals = [float(np.dot(np.subtract(p, f_center), t_v)) for p in pts]
            f_span = max(span_all, max(u_vals) - min(u_vals), max(v_vals) - min(v_vals), 1e-5)

            base_i = vert_idx
            for p, uu, vv in zip(pts, u_vals, v_vals):
                verts.append(p)
                normals.append(fn.tolist())
                colors.append([r, g, b, fa])
                uvs_out.append([0.5 + uu / f_span, 0.5 - vv / f_span])
                vert_idx += 1
            for k in range(1, len(face) - 1):
                indices.extend([base_i, base_i + k, base_i + k + 1])
        return verts, normals, colors, indices, uvs_out

    def _build_polyhedral_wireframe(self, raw_verts: List):
        """Builds polyhedral wireframe buffers and adjacent face normals for silhouette culling."""
        if len(self._edges) > 0:
            edge_to_faces, face_normals = {}, []
            for fi, face in enumerate(self._faces):
                if len(face) < 3:
                    face_normals.append([0.0, 1.0, 0.0])
                    continue
                pts = [raw_verts[i] for i in face[:3]]
                fn = np.cross(np.subtract(pts[1], pts[0]), np.subtract(pts[2], pts[0]))
                n_norm = np.linalg.norm(fn)
                face_normals.append((fn / max(1e-7, n_norm) if n_norm > 1e-7 else np.array([0.0, 1.0, 0.0])).tolist())
                for k in range(len(face)):
                    edge_to_faces.setdefault(tuple(sorted((face[k], face[(k + 1) % len(face)]))), []).append(fi)

            w_verts_list, w_colors_list, w_normals_a, w_normals_b = [], [], [], []
            for edge_i, e in enumerate(self._edges):
                c = self._get_edge_color(edge_i, e[0], e[1])
                ea = (c[3] / 255.0) if len(c) > 3 else (self.edge_alpha / 255.0)
                col_norm = [c[0] / 255.0, c[1] / 255.0, c[2] / 255.0, ea]
                w_verts_list.extend([np.array(raw_verts[e[0]], dtype=np.float32).tolist(), np.array(raw_verts[e[1]], dtype=np.float32).tolist()])
                w_colors_list.extend([col_norm, col_norm])
                flist = edge_to_faces.get(tuple(sorted(e)), [])
                na = face_normals[flist[0]] if flist else [0.0, 0.0, 0.0]
                nb = face_normals[flist[1]] if len(flist) > 1 else na
                w_normals_a.extend([na, na])
                w_normals_b.extend([nb, nb])
            return (
                np.array(w_verts_list, dtype=np.float32), np.array(w_colors_list, dtype=np.float32),
                np.arange(len(w_verts_list), dtype=np.uint32),
                np.array(w_normals_a, dtype=np.float32), np.array(w_normals_b, dtype=np.float32),
            )

        seen_edges, w_verts_list = set(), []
        c = self.edge_color or (0, 240, 255)
        col_norm = [c[0] / 255.0, c[1] / 255.0, c[2] / 255.0, self.edge_alpha / 255.0]
        for face in self._faces:
            for k in range(len(face)):
                u, v = face[k], face[(k + 1) % len(face)]
                ek = (min(u, v), max(u, v))
                if ek not in seen_edges:
                    seen_edges.add(ek)
                    w_verts_list.extend([np.array(raw_verts[u], dtype=np.float32).tolist(), np.array(raw_verts[v], dtype=np.float32).tolist()])
        if not w_verts_list:
            return None, None, None, None, None
        return (
            np.array(w_verts_list, dtype=np.float32), np.full((len(w_verts_list), 4), col_norm, dtype=np.float32),
            np.arange(len(w_verts_list), dtype=np.uint32), None, None,
        )

    def _build_polyhedral_gl_mesh(self, mat: GL3DMaterial) -> GL3DMesh:
        """Internal helper to build polyhedral gl mesh."""
        raw_verts = self._verts
        r, g, b = (
            [float(c) for c in mat.color[:3]] if (mat is not None and getattr(mat, "color", None) is not None)
            else [c / 255.0 for c in self.fill_color[:3]]
        )
        fa = 1.0
        s = self.scale_3d if self.scale_3d is not None else self.scale
        scale_tup = (s, s, s) if isinstance(s, (int, float)) else tuple(s)

        if len(self._faces) == 0 and len(self._edges) > 0:
            verts = np.array(raw_verts, dtype=np.float32) if raw_verts else np.zeros((0, 3), dtype=np.float32)
            normals = np.zeros_like(verts)
            colors = np.full((len(verts), 4), [r, g, b, fa], dtype=np.float32) if len(verts) > 0 else np.zeros((0, 4), dtype=np.float32)
            wire_verts, wire_colors, wire_indices = self._build_edge_wire_buffers(raw_verts)
            return GL3DMesh(
                verts=verts, normals=normals, colors=colors, indices=np.zeros((0,), dtype=np.uint32),
                wire_indices=np.array(wire_indices, dtype=np.uint32) if wire_indices else None,
                wire_colors=wire_colors, wire_verts=wire_verts,
                material=mat, pos=list(self.pos3d), rot_mat=self._rot_mat, scale=scale_tup,
            )

        verts, normals, colors, indices, uvs_out = self._triangulate_polyhedral_faces(raw_verts, r, g, b, fa)
        wire_verts, wire_colors, wire_indices, wire_normals_a, wire_normals_b = self._build_polyhedral_wireframe(raw_verts)
        return GL3DMesh(
            verts=np.array(verts, dtype=np.float32) if verts else np.zeros((0, 3), dtype=np.float32),
            normals=np.array(normals, dtype=np.float32) if normals else np.zeros((0, 3), dtype=np.float32),
            colors=np.array(colors, dtype=np.float32) if colors else np.zeros((0, 4), dtype=np.float32),
            indices=np.array(indices, dtype=np.uint32) if indices else np.zeros((0,), dtype=np.uint32),
            wire_indices=wire_indices, wire_colors=wire_colors, wire_verts=wire_verts,
            uvs=np.array(uvs_out, dtype=np.float32) if uvs_out else None,
            wire_normals_a=wire_normals_a, wire_normals_b=wire_normals_b,
            material=mat, pos=list(self.pos3d), rot_mat=self._rot_mat, scale=scale_tup,
        )

    def _sync_gl_mesh_transform(self, mesh: GL3DMesh, ep: float) -> None:
        """Syncs position, rotation/quaternion, parent link, and animated scale onto `mesh`."""
        s = self.scale_3d if self.scale_3d is not None else self.scale
        base_s = [float(s), float(s), float(s)] if isinstance(s, (int, float)) else [float(x) for x in s]
        mesh.scale = [x * ep for x in base_s] if ep < 0.999 else base_s
        mesh.pos = list(self.pos3d)
        if self.quaternion is not None:
            mesh.quaternion = self.quaternion
            mesh.rot_mat = None
        else:
            mesh.quaternion = None
            mesh.rot_mat = np.array(self._rot_mat, dtype=np.float32)
        parent = self.parent
        mesh.parent = (parent.to_gl_mesh() if hasattr(parent, "to_gl_mesh") else parent) if parent is not None else None

    def _sync_gl_mesh_material(self, material: Optional[Any], ep: float) -> None:
        """Syncs opacity, wireframe styling, and PBR surface attributes onto `_cached_gl_mesh.material`."""
        mat = self._cached_gl_mesh.material
        if mat is None:
            return
        sys_alpha = _clamp(self.opacity, 0, 255) / 255.0
        ep_factor = ep if ep < 0.999 else 1.0
        if self.material is not None:
            base_op = getattr(self.material, "base_opacity", None) or self._material_base_opacity
            if base_op is None:
                base_op = getattr(self.material, "opacity", 1.0)
                self.material.base_opacity = float(base_op)
            mat_base_op = float(base_op)
        else:
            mat_base_op = self.face_alpha / 255.0
        mat.base_opacity = mat_base_op
        fa = _clamp(mat_base_op * sys_alpha * ep_factor, 0.0, 1.0)
        mat.opacity = fa
        mat.color = (*mat.color[:3], fa)

        is_curved = self._is_curved_solid()
        c_wire = self.grid_color if (is_curved and self.grid_color is not None) else self.edge_color
        a_wire = self.grid_alpha if (is_curved and self.grid_alpha is not None) else self.edge_alpha
        w_wire = self.grid_width if (is_curved and self.grid_width is not None) else self.stroke_width
        if c_wire is not None and not isinstance(c_wire, (str, list, dict)) and not callable(c_wire):
            wr, wg, wb = [c / 255.0 for c in c_wire[:3]]
        else:
            base_wire_col = getattr(mat, "wire_color", None)
            wr, wg, wb = base_wire_col[:3] if (base_wire_col is not None and len(base_wire_col) >= 3) else (0.0, 0.94, 1.0)

        ea = _clamp(((a_wire if a_wire is not None else 220) / 255.0) * sys_alpha * ep_factor, 0.0, 1.0)
        mat.wire_color = (wr, wg, wb, ea)
        mat.wire_width = float(w_wire if w_wire is not None else 1.5)
        if is_curved:
            mat.show_back_wireframe = True
            mat.back_wire_alpha = float(self.back_wire_alpha if self.back_wire_alpha is not None else 0.25)
            mat.wire_depth_bias = max(0.0012, float(self.wire_depth_bias if self.wire_depth_bias else mat.wire_depth_bias))
            mat.corner_caps = False
        else:
            mat.show_back_wireframe = bool(self.show_back_wireframe)
            mat.back_wire_alpha = float(self.back_wire_alpha if self.back_wire_alpha is not None else 0.40)
            mat.wire_depth_bias = max(0.0015, float(self.wire_depth_bias if self.wire_depth_bias else mat.wire_depth_bias))
            mat.corner_caps = _normalize_corner_caps(self.corner_caps, default=False)
        mat.corner_cap_size = float(self.corner_cap_size if self.corner_cap_size is not None else self.stroke_width)

        effective_mat = self.material if self.material is not None else material
        mat_show_faces = getattr(effective_mat, "show_faces", True) if effective_mat is not None else True
        mat.show_faces = bool(self.show_faces and mat_show_faces and len(self._faces) > 0)
        mat.show_wireframe = bool(self.show_wireframe and (len(self._edges) > 0 or len(self._faces) > 0))

        src = self.material if self.material is not None else self
        for attr in ("roughness", "metallic", "env_strength", "wrap_diffuse"):
            val = getattr(src, attr, None)
            if val is not None and not callable(val) and isinstance(val, (int, float)):
                setattr(mat, attr, float(val))

    def to_gl_mesh(self, material: Optional[Any] = None) -> GL3DMesh:
        """Converts this shape to a hardware-accelerated GL3DMesh with cached GPU buffers."""
        if self._geometry_dirty:
            self._rebuild()
        if self._cached_gl_mesh is None or self._gl_dirty:
            if self._cached_gl_mesh is not None:
                self._cached_gl_mesh.release()
            mat = material or self.material or self._build_default_gl_material()
            self._cached_gl_mesh = self._build_curved_gl_mesh(mat) if self._is_curved_solid() else self._build_polyhedral_gl_mesh(mat)
            self._gl_dirty = False
        elif material is not None:
            self._cached_gl_mesh.material = material

        ep = self._eased()
        self._sync_gl_mesh_transform(self._cached_gl_mesh, ep)
        self._cached_gl_mesh.is_closed = not self.is_open_surface
        self._sync_gl_mesh_material(material, ep)
        return self._cached_gl_mesh


__all__ = ["_Shape3DMeshMixin"]
