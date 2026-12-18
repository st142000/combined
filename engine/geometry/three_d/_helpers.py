"""Shared mesh geometry, tube construction, face-winding, and projection helpers for 3D shapes."""

import math
from typing import Tuple, List, Optional, Union, Any
import numpy as np

from engine.core.font import get_font, SkiaFont
from engine.camera import Camera3D
from .math_kernels import (
    _dot3,
    _face_normal,
    _face_centroid,
    _batch_transform_and_project_kernel,
)


def _append_polar_cap(
    verts: List[Tuple[float, float, float]],
    normals: List[Tuple[float, float, float]],
    faces: List[List[int]],
    y: float,
    radius: float,
    div: int,
    cap_rings: int,
    normal_y: float,
    flip_winding: bool = False,
) -> Tuple[int, List[int]]:
    """Appends a flat concentric polar cap disc (center + rings) and returns (center_idx, ring_starts)."""
    center_idx = len(verts)
    verts.append((0.0, y, 0.0))
    normals.append((0.0, normal_y, 0.0))

    ring_starts = []
    for k in range(1, cap_rings + 1):
        rk = (k / cap_rings) * radius
        ring_starts.append(len(verts))
        for i in range(div):
            ang = 2.0 * math.pi * i / div
            verts.append((rk * math.cos(ang), y, rk * math.sin(ang)))
            normals.append((0.0, normal_y, 0.0))

    r1 = ring_starts[0]
    for i in range(div):
        ni = (i + 1) % div
        faces.append([center_idx, r1 + ni, r1 + i] if flip_winding else [center_idx, r1 + i, r1 + ni])

    for k in range(cap_rings - 1):
        curr_r, next_r = ring_starts[k], ring_starts[k + 1]
        for i in range(div):
            ni = (i + 1) % div
            faces.append(
                [curr_r + i, curr_r + ni, next_r + ni, next_r + i]
                if flip_winding else
                [curr_r + i, next_r + i, next_r + ni, curr_r + ni]
            )
    return center_idx, ring_starts


def _append_polar_cap_edges(
    edges: List[Tuple[int, int]],
    center_idx: int,
    ring_starts: List[int],
    div: int,
    cap_rings: int,
    cap_s: int,
    spoke_s: int,
    include_outer_ring: bool = False,
) -> None:
    """Appends concentric rings and radial spoke edges for a polar cap disc."""
    n_rings = cap_rings if include_outer_ring else max(0, cap_rings - 1)
    for k in range(n_rings):
        if (k + 1) % cap_s == 0:
            r_start = ring_starts[k]
            for i in range(div):
                edges.append((r_start + i, r_start + ((i + 1) % div)))
    for i in range(0, div, spoke_s):
        edges.append((center_idx, ring_starts[0] + i))
        for k in range(cap_rings - 1):
            edges.append((ring_starts[k] + i, ring_starts[k + 1] + i))


def _assign_cap_config(obj: Any, opts: dict, default_rings: int) -> None:
    """Resolve and assign circular cap ring/spoke subdivision attributes onto a curved solid."""
    resolved = None
    for k in ("cap_rings", "r_div", "cap_div"):
        v = opts.pop(k, None)
        if resolved is None and v is not None:
            resolved = max(1, int(v))
    if resolved is None:
        resolved = max(1, int(default_rings))
    obj.cap_rings = obj.cap_div = obj.r_div = resolved
    obj.cap_step = opts.pop("cap_step", None)
    spoke_val = None
    for k in ("cap_spoke_step", "spoke_step", "cap_spokes_step", "cap_lon_step"):
        v = opts.pop(k, None)
        if spoke_val is None and v is not None:
            spoke_val = v
    obj.cap_spoke_step = spoke_val


def _get_shape_font(name: str, pixel_size: int) -> SkiaFont:
    """Loads and caches antialiased SkiaFont for 3D overlay annotations."""
    return get_font(name, pixel_size)


def _ensure_outward_faces(
    verts: List,
    faces: List,
    center: Optional[Union[Tuple, List, np.ndarray]] = None,
) -> List:
    """Guarantee all face normals point outward for convex polyhedra and closed solids."""
    out = []
    if center is None:
        if verts:
            xs = sum(v[0] for v in verts) / len(verts)
            ys = sum(v[1] for v in verts) / len(verts)
            zs = sum(v[2] for v in verts) / len(verts)
            cx, cy, cz = xs, ys, zs
        else:
            cx, cy, cz = 0.0, 0.0, 0.0
    else:
        cx, cy, cz = float(center[0]), float(center[1]), float(center[2])
    for face in faces:
        if len(face) < 3:
            out.append(face)
            continue
        c = _face_centroid(verts, face)
        rel_c = (c[0] - cx, c[1] - cy, c[2] - cz)
        n = _face_normal(verts, face)
        if _dot3(rel_c, n) < 0:
            out.append(list(reversed(face)))
        else:
            out.append(face)
    return out


def _orthonormal_frame(axis_vec: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Builds an orthonormal basis (u, v) perpendicular to a unit direction vector."""
    up = np.array([0, 1, 0], dtype=np.float32) if abs(axis_vec[1]) < 0.9 else np.array([1, 0, 0], dtype=np.float32)
    u = np.cross(axis_vec, up)
    u_norm = float(np.linalg.norm(u))
    if u_norm < 1e-6:
        up = np.array([0, 0, 1], dtype=np.float32)
        u = np.cross(axis_vec, up)
        u_norm = float(np.linalg.norm(u))
    u /= max(1e-6, u_norm)
    v = np.cross(axis_vec, u)
    return u, v


def _build_tube_cylinder(
    p1: Union[np.ndarray, Tuple, List],
    p2: Union[np.ndarray, Tuple, List],
    radius: float,
    divs: int = 12,
    base_offset: int = 0,
) -> Tuple[List, List, List]:
    """Builds a 3D cylindrical tube between p1 and p2."""
    p1_arr = np.array(p1, dtype=np.float32)
    p2_arr = np.array(p2, dtype=np.float32)
    axis = p2_arr - p1_arr
    length = float(np.linalg.norm(axis))
    if length < 1e-6:
        return [], [], []
    d = axis / length
    u, v = _orthonormal_frame(d)

    verts, normals, indices = [], [], []
    for k in range(divs):
        ang = 2.0 * math.pi * k / divs
        n = math.cos(ang) * u + math.sin(ang) * v
        normals.append(n.tolist())
        normals.append(n.tolist())
        verts.append((p1_arr + radius * n).tolist())
        verts.append((p2_arr + radius * n).tolist())

    for k in range(divs):
        k_next = (k + 1) % divs
        v0 = base_offset + k * 2
        v1 = base_offset + k * 2 + 1
        v2 = base_offset + k_next * 2 + 1
        v3 = base_offset + k_next * 2
        indices.extend([v0, v1, v2, v0, v2, v3])
    return verts, normals, indices


def _build_tube_sphere(
    center: Union[np.ndarray, Tuple, List],
    radius: float,
    divs: int = 12,
    lat_divs: int = 8,
    base_offset: int = 0,
) -> Tuple[List, List, List]:
    """Builds a 3D spherical joint at center."""
    c_arr = np.array(center, dtype=np.float32)
    verts, normals, indices = [], [], []
    for i in range(lat_divs + 1):
        theta = math.pi * (-0.5 + i / float(lat_divs))
        cos_t, sin_t = math.cos(theta), math.sin(theta)
        for j in range(divs):
            phi = 2.0 * math.pi * j / float(divs)
            n = [cos_t * math.cos(phi), sin_t, cos_t * math.sin(phi)]
            normals.append(n)
            verts.append((c_arr + radius * np.array(n, dtype=np.float32)).tolist())

    for i in range(lat_divs):
        for j in range(divs):
            a_idx = base_offset + i * divs + j
            b_idx = base_offset + i * divs + (j + 1) % divs
            c_idx = base_offset + (i + 1) * divs + (j + 1) % divs
            d_idx = base_offset + (i + 1) * divs + j
            indices.extend([a_idx, b_idx, c_idx, a_idx, c_idx, d_idx])
    return verts, normals, indices


def _build_tube_ring(
    center: Union[np.ndarray, Tuple, List],
    normal_axis: Union[np.ndarray, Tuple, List],
    major_radius: float,
    tube_radius: float,
    circle_div: int = 64,
    tube_div: int = 12,
    base_offset: int = 0,
) -> Tuple[List, List, List]:
    """Builds a smooth continuous 3D toroidal tube ring."""
    n_ax = np.array(normal_axis, dtype=np.float32)
    norm_len = float(np.linalg.norm(n_ax))
    n_ax = np.array([0, 1, 0], dtype=np.float32) if norm_len < 1e-6 else (n_ax / norm_len)
    u, v = _orthonormal_frame(n_ax)

    c_base = np.array(center, dtype=np.float32)
    verts, normals, indices = [], [], []

    for i in range(circle_div):
        theta = 2.0 * math.pi * i / circle_div
        cos_t, sin_t = math.cos(theta), math.sin(theta)
        rad_dir = cos_t * u + sin_t * v
        c_pos = c_base + major_radius * rad_dir
        for j in range(tube_div):
            phi = 2.0 * math.pi * j / tube_div
            n = math.cos(phi) * rad_dir + math.sin(phi) * n_ax
            verts.append((c_pos + tube_radius * n).tolist())
            normals.append(n.tolist())

    for i in range(circle_div):
        ni = (i + 1) % circle_div
        for j in range(tube_div):
            nj = (j + 1) % tube_div
            v0 = base_offset + i * tube_div + j
            v1 = base_offset + i * tube_div + nj
            v2 = base_offset + ni * tube_div + nj
            v3 = base_offset + ni * tube_div + j
            indices.extend([v0, v1, v2, v0, v2, v3])

    return verts, normals, indices


def _project_verts(
    verts: List[Tuple[float, float, float]],
    cam: Camera3D,
    pos3d: Tuple[float, float, float],
    rot_mat,
    camera_2d=None,
) -> dict:
    """
    Rotate -> translate -> project each vertex using compiled JIT kernel.
    Returns {index: (sx, sy, depth)} for visible verts only.
    """
    if not verts or cam is None:
        return {}
    verts_arr = np.array(verts, dtype=np.float64)
    rot_arr = np.array(rot_mat, dtype=np.float64)
    pos_arr = np.array(pos3d, dtype=np.float64)
    cam_basis = np.array([cam.pos, cam._right, cam._up, cam._fwd], dtype=np.float64)
    cam_params = np.array(
        [float(cam._f), float(cam.near), float(cam.far), float(cam.screen_w / cam.screen_h), float(cam.screen_w), float(cam.screen_h)],
        dtype=np.float64,
    )

    _, proj_arr, valid_mask = _batch_transform_and_project_kernel(
        verts_arr, rot_arr, pos_arr, cam_basis, cam_params
    )

    already_screen = False
    if camera_2d is not None and hasattr(camera_2d, 'screen_w'):
        if abs(cam.screen_w - camera_2d.screen_w) < 2:
            already_screen = True

    proj = {}
    for i in range(len(verts_arr)):
        if valid_mask[i]:
            if camera_2d is not None and not already_screen:
                sx, sy = camera_2d.transform(proj_arr[i, 0], proj_arr[i, 1])
            else:
                sx, sy = float(proj_arr[i, 0]), float(proj_arr[i, 1])
            proj[i] = (sx, sy, proj_arr[i, 2])
    return proj


def _normalize_corner_caps(val: Any, default: Union[bool, str] = False) -> Union[bool, str]:
    """Internal helper to normalize corner caps."""
    if val is None:
        return default
    if isinstance(val, str) and val.lower() == "square":
        return "square"
    return bool(val)


__all__ = [
    "_get_shape_font",
    "_ensure_outward_faces",
    "_build_tube_cylinder",
    "_build_tube_sphere",
    "_build_tube_ring",
    "_project_verts",
    "_normalize_corner_caps",
]
