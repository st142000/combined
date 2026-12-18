"""
Engine 3D Asset Loaders
Zero-external-dependency hardware-ready 3D asset importers supporting:
  - Wavefront OBJ (.obj + .mtl + diffuse texture maps)
  - Binary & ASCII STL (.stl) with optional vertex welding & smooth normals
  - glTF 2.0 (.glb / .gltf) via `engine.geometry.three_d.gltf_loader`
"""

import math
import os
import struct
from typing import Any, Dict, List, Optional, Tuple
import numpy as np

from .gl_material import GL3DMaterial
from .gl_mesh import GL3DMesh, _compute_smooth_vertex_normals, _normalize_scale_center
from .gltf_loader import load_gltf


def _mtl_flush_material(
    materials: Dict[str, GL3DMaterial],
    cur_name: Optional[str],
    cur_data: Dict[str, Any],
) -> None:
    """Commits an accumulated .mtl block into `materials`."""
    if cur_name is None:
        return
    kd = cur_data.get("Kd", (0.8, 0.8, 0.85))
    ke = cur_data.get("Ke", (0.0, 0.0, 0.0))
    d = float(cur_data.get("d", 1.0))
    ns = float(cur_data.get("Ns", 96.0))
    rough = max(0.06, min(0.95, 1.0 - math.sqrt(min(max(ns, 0.0), 1000.0) / 1000.0)))
    materials[cur_name] = GL3DMaterial(
        color=(kd[0], kd[1], kd[2], d),
        opacity=d,
        roughness=rough,
        metallic=0.05,
        emissive=ke,
        emissive_strength=1.0 if max(ke) > 1e-4 else 0.0,
        albedo_texture=cur_data.get("map_Kd", None),
        show_faces=True,
        show_wireframe=False,
    )


def _mtl_apply_line(
    parts: List[str], base_dir: str, materials: Dict[str, GL3DMaterial],
    cur_name: Optional[str], cur_data: Dict[str, Any],
) -> Tuple[Optional[str], Dict[str, Any]]:
    """Internal helper to mtl apply line."""
    cmd = parts[0]
    if cmd == "newmtl" and len(parts) >= 2:
        _mtl_flush_material(materials, cur_name, cur_data)
        return parts[1], {}
    if cmd in ("Kd", "Ke") and len(parts) >= 4:
        cur_data[cmd] = (float(parts[1]), float(parts[2]), float(parts[3]))
        return cur_name, cur_data
    if cmd in ("Ns", "d") and len(parts) >= 2:
        cur_data[cmd] = float(parts[1])
        return cur_name, cur_data
    if cmd == "Tr" and len(parts) >= 2:
        cur_data["d"] = 1.0 - float(parts[1])
        return cur_name, cur_data
    if cmd == "map_Kd" and len(parts) >= 2:
        tex_rel = " ".join(parts[1:])
        tex_abs = tex_rel if os.path.isabs(tex_rel) else os.path.join(base_dir, tex_rel)
        if os.path.isfile(tex_abs):
            cur_data["map_Kd"] = tex_abs
    return cur_name, cur_data


def _parse_mtl(mtl_path: str) -> Dict[str, GL3DMaterial]:
    """Parses Wavefront .mtl material library into GL3DMaterial presets."""
    materials: Dict[str, GL3DMaterial] = {}
    if not os.path.isfile(mtl_path):
        return materials
    base_dir = os.path.dirname(mtl_path)
    cur_name: Optional[str] = None
    cur_data: Dict[str, Any] = {}

    with open(mtl_path, "r", encoding="utf-8", errors="ignore") as f:
        for raw_line in f:
            line = raw_line.strip()
            if line and not line.startswith("#"):
                cur_name, cur_data = _mtl_apply_line(line.split(), base_dir, materials, cur_name, cur_data)
    _mtl_flush_material(materials, cur_name, cur_data)
    return materials


def _obj_resolve_idx(raw_str: str, length: int) -> int:
    """Internal helper to obj resolve idx."""
    if not raw_str:
        return -1
    idx = int(raw_str)
    return (length + idx) if idx < 0 else (idx - 1)


def _obj_parse_face(
    parts: List[str],
    bucket: Dict[str, Any],
    positions: List[Tuple[float, float, float]],
    texcoords: List[Tuple[float, float]],
    normals_src: List[Tuple[float, float, float]],
    vc_rgba: Tuple[float, float, float, float],
) -> None:
    """Triangulates an OBJ `f` polygon record into a material bucket."""
    b_verts, b_norms, b_uvs, b_cols, b_idx, b_cache = (
        bucket["verts"], bucket["norms"], bucket["uvs"],
        bucket["cols"], bucket["indices"], bucket["cache"],
    )
    face_indices: List[int] = []
    for tok in parts[1:]:
        comps = tok.split("/")
        vi = _obj_resolve_idx(comps[0], len(positions))
        ti = _obj_resolve_idx(comps[1], len(texcoords)) if len(comps) > 1 else -1
        ni = _obj_resolve_idx(comps[2], len(normals_src)) if len(comps) > 2 else -1
        key = (vi, ti, ni)
        if key in b_cache:
            face_indices.append(b_cache[key])
        else:
            new_i = len(b_verts)
            b_verts.append(positions[vi] if 0 <= vi < len(positions) else (0.0, 0.0, 0.0))
            b_uvs.append(texcoords[ti] if 0 <= ti < len(texcoords) else (0.0, 0.0))
            b_norms.append(normals_src[ni] if 0 <= ni < len(normals_src) else (0.0, 0.0, 0.0))
            b_cols.append((float(vc_rgba[0]), float(vc_rgba[1]), float(vc_rgba[2]), float(vc_rgba[3])))
            b_cache[key] = new_i
            face_indices.append(new_i)
    for k in range(1, len(face_indices) - 1):
        b_idx.extend([face_indices[0], face_indices[k], face_indices[k + 1]])


def _obj_build_meshes(
    buckets: Dict[Optional[str], Dict[str, Any]],
    positions: List[Tuple[float, float, float]],
    has_src_normals: bool,
    mtl_map: Dict[str, GL3DMaterial],
    material: Optional[GL3DMaterial],
    scale: float,
    center: bool,
) -> List[GL3DMesh]:
    """Converts parsed OBJ material buckets into scaled/centered GL3DMesh objects."""
    if center and positions:
        pos_arr = np.array(positions, dtype=np.float32)
        obj_center = 0.5 * (np.min(pos_arr, axis=0) + np.max(pos_arr, axis=0))
    else:
        obj_center = np.zeros(3, dtype=np.float32)

    built_meshes: List[GL3DMesh] = []
    for mname, b in buckets.items():
        v_arr = np.array(b["verts"], dtype=np.float32)
        if len(v_arr) > 0:
            if center:
                v_arr = v_arr - obj_center
            if scale != 1.0:
                v_arr = v_arr * float(scale)
        i_arr = np.array(b["indices"], dtype=np.uint32)
        n_arr = np.array(b["norms"], dtype=np.float32)
        if len(n_arr) > 0:
            if not has_src_normals:
                n_arr = _compute_smooth_vertex_normals(v_arr, i_arr)
            else:
                zero_mask = np.linalg.norm(n_arr, axis=1) < 1e-6
                if np.any(zero_mask):
                    n_arr[zero_mask] = _compute_smooth_vertex_normals(v_arr, i_arr)[zero_mask]
        u_arr = np.array(b["uvs"], dtype=np.float32) if b["uvs"] else None
        c_arr = np.array(b["cols"], dtype=np.float32)

        if material is not None:
            chosen_mat = material.clone()
            if getattr(material, "color", None) is not None and len(c_arr) > 0:
                c_arr[:, 0:3] = [float(c) for c in material.color[:3]]
                c_arr[:, 3] = 1.0
        elif mname and mname in mtl_map:
            chosen_mat = mtl_map[mname].clone()
            chosen_mat.color = (1.0, 1.0, 1.0, chosen_mat.opacity)
        else:
            chosen_mat = GL3DMaterial.realistic()

        built_meshes.append(GL3DMesh(
            verts=v_arr, normals=n_arr, colors=c_arr, indices=i_arr, uvs=u_arr, material=chosen_mat,
        ))
    return built_meshes


def _obj_process_line(
    parts: List[str], base_dir: str, flip_uv_v: bool,
    positions: list, texcoords: list, normals_src: list,
    mtl_map: Dict[str, GL3DMaterial], buckets: dict, active_mtl_name: Optional[str],
) -> Optional[str]:
    """Internal helper to obj process line."""
    cmd = parts[0]
    if cmd == "mtllib" and len(parts) >= 2:
        mtl_rel = " ".join(parts[1:])
        mtl_map.update(_parse_mtl(mtl_rel if os.path.isabs(mtl_rel) else os.path.join(base_dir, mtl_rel)))
        return active_mtl_name
    if cmd == "usemtl" and len(parts) >= 2:
        return parts[1]
    if cmd == "v" and len(parts) >= 4:
        positions.append((float(parts[1]), float(parts[2]), float(parts[3])))
        return active_mtl_name
    if cmd == "vt" and len(parts) >= 3:
        texcoords.append((float(parts[1]), 1.0 - float(parts[2]) if flip_uv_v else float(parts[2])))
        return active_mtl_name
    if cmd == "vn" and len(parts) >= 4:
        normals_src.append((float(parts[1]), float(parts[2]), float(parts[3])))
        return active_mtl_name
    if cmd == "f" and len(parts) >= 4:
        bucket = buckets.setdefault(active_mtl_name, {"verts": [], "norms": [], "uvs": [], "cols": [], "indices": [], "cache": {}})
        mtl_obj = mtl_map.get(active_mtl_name) if active_mtl_name else None
        vc_rgba = (*mtl_obj.color[:3], 1.0) if mtl_obj is not None else (1.0, 1.0, 1.0, 1.0)
        _obj_parse_face(parts, bucket, positions, texcoords, normals_src, vc_rgba)
    return active_mtl_name


def load_obj(
    path: str,
    scale: float = 1.0,
    center: bool = True,
    flip_uv_v: bool = True,
    material: Optional[GL3DMaterial] = None,
) -> GL3DMesh:
    """
    Loads a Wavefront .obj file (with optional .mtl & multiple textured material groups)
    into a single GL3DMesh or hierarchical parent GL3DMesh tree.
    """
    if not os.path.isfile(path):
        raise FileNotFoundError(f"OBJ file not found: {path}")

    base_dir = os.path.dirname(path)
    positions: List[Tuple[float, float, float]] = []
    texcoords: List[Tuple[float, float]] = []
    normals_src: List[Tuple[float, float, float]] = []
    mtl_map: Dict[str, GL3DMaterial] = {}
    active_mtl_name: Optional[str] = None
    buckets: Dict[Optional[str], Dict[str, Any]] = {}

    with open(path, "r", encoding="utf-8", errors="ignore") as f:
        for raw_line in f:
            line = raw_line.strip()
            if line and not line.startswith("#"):
                active_mtl_name = _obj_process_line(
                    line.split(), base_dir, flip_uv_v, positions, texcoords, normals_src, mtl_map, buckets, active_mtl_name,
                )

    if not buckets:
        return GL3DMesh(
            verts=np.zeros((0, 3), dtype=np.float32), normals=np.zeros((0, 3), dtype=np.float32),
            colors=np.zeros((0, 4), dtype=np.float32), indices=np.zeros((0,), dtype=np.uint32),
            material=material or GL3DMaterial.realistic(),
        )

    built_meshes = _obj_build_meshes(buckets, positions, bool(normals_src), mtl_map, material, scale, center)
    if len(built_meshes) == 1:
        return built_meshes[0]

    root_mesh = GL3DMesh(
        verts=np.zeros((0, 3), dtype=np.float32), normals=np.zeros((0, 3), dtype=np.float32),
        colors=np.zeros((0, 4), dtype=np.float32), indices=np.zeros((0,), dtype=np.uint32),
        material=GL3DMaterial(show_faces=False, show_wireframe=False),
    )
    for child_m in built_meshes:
        root_mesh.add_child(child_m)
    return root_mesh


def _parse_stl_raw(raw: bytes) -> Tuple[np.ndarray, np.ndarray]:
    """Parses raw binary or ASCII STL bytes into un-welded (verts, norms) arrays."""
    is_ascii = raw.lstrip()[:5].lower() == b"solid"
    if is_ascii and len(raw) >= 84:
        n_hdr = struct.unpack_from("<I", raw, 80)[0]
        if n_hdr > 0 and 84 + n_hdr * 50 <= len(raw) and b"facet" not in raw[80:512].lower():
            is_ascii = False
    if is_ascii:
        tri_verts: List[Tuple[float, float, float]] = []
        tri_norms: List[Tuple[float, float, float]] = []
        cur_n = (0.0, 1.0, 0.0)
        for line in raw.decode("utf-8", errors="ignore").splitlines():
            s = line.strip().split()
            if not s:
                continue
            if s[0] == "facet" and len(s) >= 5 and s[1] == "normal":
                cur_n = (float(s[2]), float(s[3]), float(s[4]))
            elif s[0] == "vertex" and len(s) >= 4:
                tri_verts.append((float(s[1]), float(s[2]), float(s[3])))
                tri_norms.append(cur_n)
        if not tri_verts:
            return np.zeros((0, 3), dtype=np.float32), np.zeros((0, 3), dtype=np.float32)
        return np.array(tri_verts, dtype=np.float32), np.array(tri_norms, dtype=np.float32)

    if len(raw) < 84:
        return np.zeros((0, 3), dtype=np.float32), np.zeros((0, 3), dtype=np.float32)
    n_tris = struct.unpack_from("<I", raw, 80)[0]
    count = min(int(n_tris), (len(raw) - 84) // 50)
    dtype = np.dtype([("normal", "<f4", 3), ("v0", "<f4", 3), ("v1", "<f4", 3), ("v2", "<f4", 3), ("attr", "<u2")])
    arr = np.frombuffer(raw[84:], dtype=dtype, count=count)
    verts_raw = np.empty((len(arr) * 3, 3), dtype=np.float32)
    verts_raw[0::3], verts_raw[1::3], verts_raw[2::3] = arr["v0"], arr["v1"], arr["v2"]
    return verts_raw, np.repeat(arr["normal"], 3, axis=0).astype(np.float32)


def load_stl(
    path: str,
    scale: float = 1.0,
    center: bool = True,
    color: Tuple[int, int, int] = (200, 210, 225),
    material: Optional[GL3DMaterial] = None,
    weld_normals: bool = True,
) -> GL3DMesh:
    """
    Loads a binary or ASCII .stl mesh into a GL3DMesh with smooth or flat normals.
    """
    if not os.path.isfile(path):
        raise FileNotFoundError(f"STL file not found: {path}")

    with open(path, "rb") as f:
        verts_raw, norms_raw = _parse_stl_raw(f.read())

    if weld_normals and len(verts_raw) > 0:
        rounded = np.round(verts_raw, decimals=5)
        _, uniq_idx, inverse = np.unique(rounded, axis=0, return_index=True, return_inverse=True)
        verts_arr = _normalize_scale_center(verts_raw[uniq_idx], scale=scale, center=center)
        idx_arr = inverse.astype(np.uint32)
        norms_arr = _compute_smooth_vertex_normals(verts_arr, idx_arr)
    else:
        verts_arr = _normalize_scale_center(verts_raw, scale=scale, center=center)
        idx_arr = np.arange(len(verts_arr), dtype=np.uint32)
        norms_arr = norms_raw
        if len(norms_arr) > 0 and np.any(np.linalg.norm(norms_arr, axis=1) < 1e-6):
            norms_arr = _compute_smooth_vertex_normals(verts_arr, idx_arr)

    if material is not None and getattr(material, "color", None) is not None:
        r, g, b = [float(c) for c in material.color[:3]]
    else:
        r, g, b = [c / 255.0 for c in color[:3]]
    cols_arr = np.tile([r, g, b, 1.0], (len(verts_arr), 1)).astype(np.float32)
    mat = material.clone() if material is not None else GL3DMaterial.realistic(color=color)
    return GL3DMesh(verts=verts_arr, normals=norms_arr, colors=cols_arr, indices=idx_arr, material=mat)


def load_mesh(path: str, **kwargs) -> GL3DMesh:
    """
    Unified 3D asset importer supporting .obj, .stl, .glb, and .gltf.
    """
    ext = os.path.splitext(path)[1].lower()
    if ext == ".obj":
        return load_obj(path, **kwargs)
    if ext == ".stl":
        return load_stl(path, **kwargs)
    if ext in (".glb", ".gltf"):
        return load_gltf(path, **kwargs)
    raise ValueError(f"Unsupported 3D asset extension '{ext}' for path: {path}")


__all__ = [
    "load_obj",
    "load_stl",
    "load_gltf",
    "load_mesh",
]
