"""
Engine glTF 2.0 3D Asset Loader (.glb binary and .gltf JSON + PBR materials/textures).
"""

import base64
import json
import os
import struct
from typing import Any, Dict, List, Optional, Tuple
import numpy as np
import skia

from engine.camera.camera_3d import Quaternion
from engine.core.surface import Surface
from .gl_material import GL3DMaterial
from .gl_mesh import (
    GL3DMesh,
    _compute_smooth_vertex_normals,
    _normalize_scale_center,
    _skia_image_to_unpremul_rgba,
)

_GLTF_COMPONENT_TYPES = {
    5120: np.int8,
    5121: np.uint8,
    5122: np.int16,
    5123: np.uint16,
    5125: np.uint32,
    5126: np.float32,
}
_GLTF_TYPE_COUNTS = {
    "SCALAR": 1,
    "VEC2": 2,
    "VEC3": 3,
    "VEC4": 4,
    "MAT4": 16,
}


def _gltf_parse_container(path: str) -> Tuple[Dict[str, Any], List[bytes]]:
    """Reads a .glb or .gltf asset into (json_dict, bin_chunks)."""
    with open(path, "rb") as f:
        raw = f.read()
    bin_chunks: List[bytes] = []
    if raw[:4] != b"glTF":
        return json.loads(raw.decode("utf-8")), bin_chunks
    offset = 12
    gltf = None
    while offset + 8 <= len(raw):
        chunk_len, chunk_type = struct.unpack_from("<II", raw, offset)
        offset += 8
        chunk_data = raw[offset:offset + chunk_len]
        offset += chunk_len
        if chunk_type == 0x4E4F534A:
            gltf = json.loads(chunk_data.decode("utf-8"))
        elif chunk_type == 0x004E4942:
            bin_chunks.append(chunk_data)
    if gltf is None:
        raise ValueError(f"Invalid GLB container (missing JSON chunk): {path}")
    return gltf, bin_chunks


def _gltf_resolve_buffers(gltf: Dict[str, Any], bin_chunks: List[bytes], base_dir: str) -> List[bytes]:
    """Resolves glTF binary chunks, data URIs, and external buffer files."""
    buffers: List[bytes] = []
    for i, buf in enumerate(gltf.get("buffers", [])):
        uri = buf.get("uri")
        if uri is None:
            buffers.append(bin_chunks[i] if i < len(bin_chunks) else b"")
        elif uri.startswith("data:"):
            buffers.append(base64.b64decode(uri.split(",", 1)[1]))
        else:
            buf_path = uri if os.path.isabs(uri) else os.path.join(base_dir, uri)
            with open(buf_path, "rb") as bf:
                buffers.append(bf.read())
    return buffers


def _gltf_read_accessor(
    gltf: Dict[str, Any], buffers: List[bytes], acc_idx: int
) -> np.ndarray:
    """Decodes a typed, optionally strided and normalized glTF accessor into NumPy."""
    acc = gltf["accessors"][acc_idx]
    bv = gltf["bufferViews"][acc["bufferView"]]
    buf = buffers[bv.get("buffer", 0)]
    dtype = _GLTF_COMPONENT_TYPES[acc["componentType"]]
    n_comp = _GLTF_TYPE_COUNTS[acc["type"]]
    count = int(acc["count"])
    elem_size = np.dtype(dtype).itemsize * n_comp
    stride = int(bv.get("byteStride", elem_size))
    start = int(bv.get("byteOffset", 0)) + int(acc.get("byteOffset", 0))
    if stride == elem_size:
        arr = np.frombuffer(buf, dtype=dtype, count=count * n_comp, offset=start)
        arr = arr.reshape((count, n_comp)) if n_comp > 1 else arr
    else:
        arr = np.empty((count, n_comp) if n_comp > 1 else (count,), dtype=dtype)
        for k in range(count):
            row = np.frombuffer(buf, dtype=dtype, count=n_comp, offset=start + k * stride)
            arr[k] = row if n_comp > 1 else row[0]
    if acc.get("normalized", False) and np.issubdtype(arr.dtype, np.integer):
        arr = arr.astype(np.float32) / float(np.iinfo(arr.dtype).max)
    return arr


def _gltf_read_image_bytes(
    gltf: Dict[str, Any], buffers: List[bytes], base_dir: str, img_def: Dict[str, Any],
) -> Optional[bytes]:
    """Internal helper to gltf read image bytes."""
    if "bufferView" in img_def:
        bv = gltf["bufferViews"][img_def["bufferView"]]
        buf = buffers[bv.get("buffer", 0)]
        off = int(bv.get("byteOffset", 0))
        return buf[off:off + int(bv["byteLength"])]
    uri = img_def.get("uri")
    if not uri:
        return None
    if uri.startswith("data:"):
        return base64.b64decode(uri.split(",", 1)[1])
    img_path = uri if os.path.isabs(uri) else os.path.join(base_dir, uri)
    if os.path.isfile(img_path):
        with open(img_path, "rb") as imf:
            return imf.read()
    return None


def _gltf_decode_texture(
    gltf: Dict[str, Any], buffers: List[bytes], base_dir: str, tex_idx: int
) -> Optional[np.ndarray]:
    """Decodes an embedded or external glTF image into an unpremultiplied RGBA array."""
    tex_list = gltf.get("textures", [])
    imgs = gltf.get("images", [])
    if tex_idx < 0 or tex_idx >= len(tex_list):
        return None
    src_idx = tex_list[tex_idx].get("source")
    if src_idx is None or src_idx >= len(imgs):
        return None
    img_bytes = _gltf_read_image_bytes(gltf, buffers, base_dir, imgs[src_idx])
    if not img_bytes:
        return None
    sk_img = skia.Image.MakeFromEncoded(skia.Data.MakeWithCopy(img_bytes))
    arr = _skia_image_to_unpremul_rgba(sk_img)
    if arr is not None:
        return arr
    if sk_img is None:
        return None
    tmp = Surface(sk_img.width(), sk_img.height())
    tmp.canvas.drawImage(sk_img, 0, 0)
    return tmp.to_numpy().copy()


def _gltf_build_materials(
    gltf: Dict[str, Any], buffers: List[bytes], base_dir: str
) -> List[GL3DMaterial]:
    """Builds GL3DMaterial definitions from glTF PBR metallic-roughness entries."""
    gltf_mats = []
    for gm in gltf.get("materials", []):
        pbr = gm.get("pbrMetallicRoughness", {})
        bcf = pbr.get("baseColorFactor", [1.0, 1.0, 1.0, 1.0])
        emissive = tuple(float(c) for c in gm.get("emissiveFactor", [0.0, 0.0, 0.0])[:3])
        albedo_tex = _gltf_decode_texture(gltf, buffers, base_dir, int(pbr["baseColorTexture"]["index"])) if "baseColorTexture" in pbr else None
        mr_tex = _gltf_decode_texture(gltf, buffers, base_dir, int(pbr["metallicRoughnessTexture"]["index"])) if "metallicRoughnessTexture" in pbr else None
        nt = gm.get("normalTexture")
        norm_tex = _gltf_decode_texture(gltf, buffers, base_dir, int(nt["index"])) if nt else None
        norm_scale = float(nt.get("scale", 1.0)) if nt else 1.0
        gltf_mats.append(GL3DMaterial(
            color=(float(bcf[0]), float(bcf[1]), float(bcf[2]), float(bcf[3])),
            opacity=float(bcf[3]),
            metallic=float(pbr.get("metallicFactor", 0.0)),
            roughness=float(pbr.get("roughnessFactor", 0.4)),
            emissive=emissive,
            emissive_strength=1.0 if max(emissive) > 1e-4 else 0.0,
            albedo_texture=albedo_tex,
            normal_texture=norm_tex,
            normal_scale=norm_scale,
            metallic_roughness_texture=mr_tex,
            show_faces=True,
            show_wireframe=False,
        ))
    return gltf_mats


def _gltf_build_primitive(
    gltf: Dict[str, Any],
    buffers: List[bytes],
    gltf_mats: List[GL3DMaterial],
    prim: Dict[str, Any],
    material: Optional[GL3DMaterial],
) -> GL3DMesh:
    """Converts a single glTF primitive dictionary into a GL3DMesh."""
    attrs = prim.get("attributes", {})
    verts = _gltf_read_accessor(gltf, buffers, attrs["POSITION"]).astype(np.float32)
    mode = int(prim.get("mode", 4))
    raw_idx = (
        _gltf_read_accessor(gltf, buffers, prim["indices"]).astype(np.uint32).reshape(-1)
        if "indices" in prim else np.arange(len(verts), dtype=np.uint32)
    )
    if mode == 5 and len(raw_idx) >= 3:
        tris = []
        for k in range(len(raw_idx) - 2):
            a, b, c = int(raw_idx[k]), int(raw_idx[k + 1]), int(raw_idx[k + 2])
            if a != b and b != c and a != c:
                tris.extend([a, b, c] if (k % 2 == 0) else [a, c, b])
        indices = np.array(tris, dtype=np.uint32)
    elif mode == 6 and len(raw_idx) >= 3:
        c0 = int(raw_idx[0])
        indices = np.array([v for k in range(1, len(raw_idx) - 1) for v in (c0, int(raw_idx[k]), int(raw_idx[k + 1]))], dtype=np.uint32)
    else:
        indices = raw_idx

    normals = _gltf_read_accessor(gltf, buffers, attrs["NORMAL"]).astype(np.float32) if "NORMAL" in attrs else _compute_smooth_vertex_normals(verts, indices)
    uvs = _gltf_read_accessor(gltf, buffers, attrs["TEXCOORD_0"]).astype(np.float32) if "TEXCOORD_0" in attrs else None
    mat_obj = material.clone() if material is not None else (
        gltf_mats[prim["material"]].clone() if ("material" in prim and prim["material"] < len(gltf_mats)) else GL3DMaterial.realistic()
    )
    if "COLOR_0" in attrs:
        cols_raw = _gltf_read_accessor(gltf, buffers, attrs["COLOR_0"]).astype(np.float32)
        cols = np.concatenate([cols_raw, np.ones((len(cols_raw), 1), dtype=np.float32)], axis=1) if cols_raw.shape[1] == 3 else cols_raw
    else:
        cols = np.tile((*mat_obj.color[:3], 1.0), (len(verts), 1)).astype(np.float32)
    return GL3DMesh(verts=verts, normals=normals, colors=cols, indices=indices, uvs=uvs, material=mat_obj)


def _gltf_build_node(
    gltf: Dict[str, Any],
    buffers: List[bytes],
    gltf_mats: List[GL3DMaterial],
    node_idx: int,
    built_nodes: Dict[int, GL3DMesh],
    material: Optional[GL3DMaterial],
) -> GL3DMesh:
    """Recursively builds a glTF scene node and attaches its primitives and children."""
    if node_idx in built_nodes:
        return built_nodes[node_idx]
    nd = gltf.get("nodes", [])[node_idx]
    meshes_def = gltf.get("meshes", [])
    pos = tuple(float(v) for v in nd.get("translation", [0.0, 0.0, 0.0])[:3])
    scl = tuple(float(v) for v in nd.get("scale", [1.0, 1.0, 1.0])[:3])
    quat = None
    if "rotation" in nd:
        qx, qy, qz, qw = nd["rotation"]
        quat = Quaternion(qw, qx, qy, qz).normalized()
    rot_mat = None
    if "matrix" in nd:
        m4 = np.array(nd["matrix"], dtype=np.float32).reshape(4, 4).T
        pos = (float(m4[0, 3]), float(m4[1, 3]), float(m4[2, 3]))
        sx, sy, sz = float(np.linalg.norm(m4[:3, 0])), float(np.linalg.norm(m4[:3, 1])), float(np.linalg.norm(m4[:3, 2]))
        scl = (sx or 1.0, sy or 1.0, sz or 1.0)
        rot_mat = np.column_stack([m4[:3, 0] / scl[0], m4[:3, 1] / scl[1], m4[:3, 2] / scl[2]]).astype(np.float32)

    nd_name = str(nd.get("name", ""))
    prim_meshes = [
        _gltf_build_primitive(gltf, buffers, gltf_mats, prim, material)
        for prim in (meshes_def[nd["mesh"]].get("primitives", []) if "mesh" in nd else ())
    ]
    if len(prim_meshes) == 1:
        node_mesh = prim_meshes[0]
        node_mesh.name = nd_name
        node_mesh.pos, node_mesh.scale, node_mesh.quaternion, node_mesh.rot_mat = list(pos), list(scl), quat, rot_mat
    else:
        node_mesh = GL3DMesh(
            verts=np.zeros((0, 3), dtype=np.float32), normals=np.zeros((0, 3), dtype=np.float32),
            colors=np.zeros((0, 4), dtype=np.float32), indices=np.zeros((0,), dtype=np.uint32),
            material=material or GL3DMaterial(show_faces=False, show_wireframe=False),
            pos=pos, scale=scl, quaternion=quat, rot_mat=rot_mat,
        )
        node_mesh.name = nd_name
        for pm in prim_meshes:
            pm.name = nd_name
            node_mesh.add_child(pm)

    for ch_idx in nd.get("children", []):
        node_mesh.add_child(_gltf_build_node(gltf, buffers, gltf_mats, int(ch_idx), built_nodes, material))
    built_nodes[node_idx] = node_mesh
    return node_mesh


def _gltf_gather_world_pts(m: GL3DMesh, out: List[np.ndarray]) -> None:
    """Appends transformed world-space vertices of a GL3DMesh hierarchy."""
    if len(m.verts) > 0:
        M = m.get_world_matrix()
        ones = np.ones((len(m.verts), 1), dtype=np.float32)
        out.append((M @ np.hstack([m.verts, ones]).T).T[:, :3])
    for ch in m.children:
        _gltf_gather_world_pts(ch, out)


def load_gltf(
    path: str,
    scale: float = 1.0,
    center: bool = True,
    material: Optional[GL3DMaterial] = None,
) -> GL3DMesh:
    """
    Loads a glTF 2.0 (.glb binary or .gltf JSON) asset with PBR materials, UVs,
    embedded/external textures, and scene node hierarchy into a GL3DMesh tree.
    """
    if not os.path.isfile(path):
        raise FileNotFoundError(f"glTF file not found: {path}")

    base_dir = os.path.dirname(path)
    gltf, bin_chunks = _gltf_parse_container(path)
    buffers = _gltf_resolve_buffers(gltf, bin_chunks, base_dir)
    gltf_mats = _gltf_build_materials(gltf, buffers, base_dir)

    built_nodes: Dict[int, GL3DMesh] = {}
    root_mesh = GL3DMesh(
        verts=np.zeros((0, 3), dtype=np.float32), normals=np.zeros((0, 3), dtype=np.float32),
        colors=np.zeros((0, 4), dtype=np.float32), indices=np.zeros((0,), dtype=np.uint32),
        material=GL3DMaterial(show_faces=False, show_wireframe=False),
        scale=(float(scale), float(scale), float(scale)),
    )
    root_mesh.name = ""

    scenes = gltf.get("scenes", [])
    meshes_def = gltf.get("meshes", [])
    if scenes:
        for ni in scenes[int(gltf.get("scene", 0))].get("nodes", []):
            root_mesh.add_child(_gltf_build_node(gltf, buffers, gltf_mats, int(ni), built_nodes, material))
    elif meshes_def:
        for m_def in meshes_def:
            for prim in m_def.get("primitives", []):
                root_mesh.add_child(_gltf_build_primitive(gltf, buffers, gltf_mats, prim, material))

    if len(root_mesh.children) == 1 and len(root_mesh.children[0].children) == 0 and root_mesh.children[0].pos == [0.0, 0.0, 0.0]:
        leaf = root_mesh.children[0]
        leaf.parent = None
        leaf.verts = _normalize_scale_center(leaf.verts, scale=scale, center=center)
        leaf._local_centroid = np.mean(leaf.verts, axis=0, dtype=np.float32) if len(leaf.verts) > 0 else np.zeros(3, dtype=np.float32)
        return leaf

    if center:
        world_pts: List[np.ndarray] = []
        _gltf_gather_world_pts(root_mesh, world_pts)
        if world_pts:
            all_wp = np.concatenate(world_pts, axis=0)
            wc = 0.5 * (np.min(all_wp, axis=0) + np.max(all_wp, axis=0))
            root_mesh.pos = [-float(wc[0]), -float(wc[1]), -float(wc[2])]
    return root_mesh


__all__ = ["load_gltf"]
