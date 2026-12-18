"""
Clinical 3D Complete Human Anatomy Builder & Multi-System Assembly Engine
Canonical location: engine.biology.human_anatomy.builder

Assembles, decimates, and compiles authentic NBDC BodyParts3D Release 4.0 (CC BY 4.0)
CT/MRI OBJ segmentations into continuous ``.npz`` patient anatomy assets.
"""

import os
import time
import urllib.error
import urllib.request
import zipfile
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple, Union

import numpy as np

from ._builder_specs import get_full_anatomy_structure_specs, get_standalone_organ_specs

__all__ = [
    "BP3D_ATTRIBUTION",
    "BP3D_LICENSE",
    "BP3D_SOURCE_URL",
    "GLOBAL_CANONICAL_SCALE",
    "GLOBAL_PATIENT_CENTER",
    "GLOBAL_PATIENT_HEIGHT",
    "R_CANONICAL",
    "SOURCE_BP3D_DIR",
    "build_all_clinical_assets",
    "build_connected_full_body",
    "build_connected_skeleton",
    "build_standalone_organ",
    "compile_anatomical_mesh",
    "compute_smooth_normals",
    "decimate_spatial_clustering",
    "get_full_anatomy_structure_specs",
    "get_standalone_organ_specs",
    "parse_obj_mesh",
]

_MODULE_DIR = os.path.dirname(__file__)
ASSETS_DIR = os.path.join(_MODULE_DIR, "assets")
SOURCE_BP3D_DIR = os.path.join(_MODULE_DIR, "source_bp3d")
os.makedirs(ASSETS_DIR, exist_ok=True)

BP3D_SOURCE_URL = "https://dbarchive.biosciencedbc.jp/data/bodyparts3d/LATEST/"
BP3D_LICENSE = "CC BY 4.0"
BP3D_ATTRIBUTION = (
    "BodyParts3D, © The Database Center for Life Science licensed under CC Attribution 4.0 International"
)

R_CANONICAL = np.array([[1.0, 0.0, 0.0], [0.0, 0.0, 1.0], [0.0, -1.0, 0.0]], dtype=np.float32)
GLOBAL_PATIENT_CENTER = np.array([0.0, -90.0, 817.5], dtype=np.float32)
GLOBAL_PATIENT_HEIGHT = 1635.0
GLOBAL_CANONICAL_SCALE = 290.0 / GLOBAL_PATIENT_HEIGHT


def _ensure_bp3d_source_file(filename: str, source_dir: Optional[str] = None) -> str:
    """Returns local path to an NBDC BodyParts3D 4.0 source file, downloading if missing."""
    s_dir = source_dir or SOURCE_BP3D_DIR
    os.makedirs(s_dir, exist_ok=True)
    path = os.path.join(s_dir, filename)
    if os.path.isfile(path):
        return path

    url = f"{BP3D_SOURCE_URL}{filename}"
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    for attempt in range(4):
        try:
            with urllib.request.urlopen(req, timeout=60) as resp:
                data = resp.read()
            with open(path, "wb") as f:
                f.write(data)
            return path
        except (OSError, urllib.error.URLError, TimeoutError, ValueError):
            if attempt == 3:
                raise
            time.sleep(1.0 + attempt * 1.5)
    raise RuntimeError(f"Unreachable download retry loop exited for {filename}")


def parse_obj_mesh(raw: bytes) -> np.ndarray:
    """Parses Wavefront OBJ buffer into triangle vertex array ``(M*3, 3)`` in millimeters."""
    verts: List[Tuple[float, float, float]] = []
    tri_indices: List[int] = []
    text = raw.decode("utf-8", errors="replace")
    for line in text.splitlines():
        if not line:
            continue
        if line.startswith("v "):
            parts = line.split()
            if len(parts) >= 4:
                verts.append((float(parts[1]), float(parts[2]), float(parts[3])))
        elif line.startswith("f "):
            parts = line.split()[1:]
            if len(parts) < 3:
                continue
            n_v = len(verts)
            face_idx = []
            for tok in parts:
                idx = int(tok.split("/")[0])
                face_idx.append(idx - 1 if idx > 0 else n_v + idx)
            v0 = face_idx[0]
            for k in range(1, len(face_idx) - 1):
                tri_indices.extend((v0, face_idx[k], face_idx[k + 1]))

    if not verts or not tri_indices:
        return np.zeros((0, 3), dtype=np.float32)
    v_arr = np.asarray(verts, dtype=np.float32)
    return v_arr[np.asarray(tri_indices, dtype=np.int64)]


def decimate_spatial_clustering(verts: np.ndarray, voxel_size: float) -> Tuple[np.ndarray, np.ndarray]:
    """Decimates a 3D triangle mesh via Rossignac-Borrel spatial grid clustering."""
    if len(verts) == 0:
        return np.zeros((0, 3), dtype=np.float32), np.zeros((0, 3), dtype=np.uint32)
    b_min = np.min(verts, axis=0)
    quantized = np.floor((verts - b_min) / voxel_size).astype(np.int64)
    kx, ky, kz = quantized[:, 0], quantized[:, 1], quantized[:, 2]
    max_x, max_y = int(np.max(kx) + 1), int(np.max(ky) + 1)
    hash_keys = kx + ky * max_x + kz * (max_x * max_y)

    unique_keys, inverse, counts = np.unique(hash_keys, return_inverse=True, return_counts=True)
    cluster_verts = np.zeros((len(unique_keys), 3), dtype=np.float32)
    for col in range(3):
        np.add.at(cluster_verts[:, col], inverse, verts[:, col])
    cluster_verts /= counts[:, None]

    tri_cells = inverse.reshape(-1, 3)
    valid = (tri_cells[:, 0] != tri_cells[:, 1]) & (tri_cells[:, 1] != tri_cells[:, 2]) & (tri_cells[:, 0] != tri_cells[:, 2])
    return cluster_verts, tri_cells[valid].astype(np.uint32)


def compute_smooth_normals(verts: np.ndarray, faces: np.ndarray) -> np.ndarray:
    """Computes area-weighted vertex normals for Gouraud/Phong smooth PBR shading."""
    face_normals = np.cross(verts[faces[:, 1]] - verts[faces[:, 0]], verts[faces[:, 2]] - verts[faces[:, 0]])
    vert_normals = np.zeros_like(verts, dtype=np.float32)
    for col in range(3):
        np.add.at(vert_normals, faces[:, col], face_normals)
    norms = np.linalg.norm(vert_normals, axis=1, keepdims=True)
    out = np.broadcast_to(np.array([0.0, 1.0, 0.0], dtype=np.float32), vert_normals.shape).copy()
    np.divide(vert_normals, norms, out=out, where=(norms > 1e-7))
    return out


class _BP3DArchiveResolver:
    """Resolves FMA Concept IDs to Wavefront OBJ bytes from local NBDC BP3D 4.0 archives."""

    def __init__(self, source_dir: Optional[str] = None):
        self.source_dir = source_dir or SOURCE_BP3D_DIR
        self._trees: List[Tuple[zipfile.ZipFile, Dict[str, str], Dict[str, List[str]]]] = []
        for elem_txt, zip_name in (
            ("partof_element_parts.txt", "partof_BP3D_4.0_obj_99.zip"),
            ("isa_element_parts.txt", "isa_BP3D_4.0_obj_99.zip"),
        ):
            elem_path = _ensure_bp3d_source_file(elem_txt, self.source_dir)
            zip_path = _ensure_bp3d_source_file(zip_name, self.source_dir)
            zf = zipfile.ZipFile(zip_path, "r")
            fj_to_entry: Dict[str, str] = {}
            for entry in zf.namelist():
                if entry.endswith(".obj"):
                    fj_to_entry[os.path.basename(entry)[:-4]] = entry
            cid_to_fjs: Dict[str, List[str]] = {}
            with open(elem_path, "r", encoding="utf-8", errors="replace") as f:
                for ln in f.read().splitlines()[1:]:
                    parts = ln.split("\t")
                    if len(parts) >= 3:
                        cid, fj = parts[0].strip(), parts[2].strip()
                        if fj in fj_to_entry:
                            cid_to_fjs.setdefault(cid, []).append(fj)
            self._trees.append((zf, fj_to_entry, cid_to_fjs))

    def close(self) -> None:
        for zf, _, _ in self._trees:
            zf.close()

    def _resolve_single_fma(self, fma: str) -> List[Tuple[zipfile.ZipFile, str]]:
        for zf, fj_to_entry, cid_to_fjs in self._trees:
            fjs = cid_to_fjs.get(fma)
            if fjs:
                return [(zf, fj_to_entry[fj]) for fj in fjs if fj in fj_to_entry]
        return []

    def load_merged_triangles(self, fma_spec: Union[str, Sequence[str]]) -> np.ndarray:
        """Loads and concatenates raw millimeter triangles for one or more Concept IDs."""
        cids: Iterable[str] = (fma_spec,) if isinstance(fma_spec, str) else fma_spec
        seen_entries = set()
        chunks: List[np.ndarray] = []
        for cid in cids:
            resolved = self._resolve_single_fma(cid)
            if not resolved:
                print(f"  [WARN] Concept ID {cid} not found in NBDC BP3D 4.0 archives")
                continue
            for zf, entry in resolved:
                key = os.path.basename(entry)
                if key in seen_entries:
                    continue
                seen_entries.add(key)
                tri_verts = parse_obj_mesh(zf.read(entry))
                if len(tri_verts) > 0:
                    chunks.append(tri_verts)
        return np.vstack(chunks) if chunks else np.zeros((0, 3), dtype=np.float32)


def _normalize_oriented_verts(
    merged_verts: np.ndarray,
    target_scale: float,
    use_global_patient_register: bool,
) -> Tuple[np.ndarray, float]:
    """Centers, scales, and rotates merged mm vertices into canonical 3D engine orientation; returns ``(verts, mm_per_unit)``."""
    if use_global_patient_register:
        scale_units_per_mm = float(target_scale) / GLOBAL_PATIENT_HEIGHT
        normalized = (merged_verts - GLOBAL_PATIENT_CENTER) * scale_units_per_mm
    else:
        b_min, b_max = np.min(merged_verts, axis=0), np.max(merged_verts, axis=0)
        center = (b_min + b_max) * 0.5
        max_dim = max(1e-4, float(np.max(b_max - b_min)))
        scale_units_per_mm = float(target_scale) / max_dim
        normalized = (merged_verts - center) * scale_units_per_mm
    mm_per_unit = float(1.0 / max(1e-9, scale_units_per_mm))
    return (normalized @ R_CANONICAL.T).astype(np.float32), mm_per_unit


def compile_anatomical_mesh(
    part_specs: List[Dict[str, Any]],
    output_npz_path: str,
    target_scale: float = 290.0,
    use_global_patient_register: bool = True,
    source_dir: Optional[str] = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Assembles, decimates, and compiles NBDC BP3D 4.0 OBJ structures into a calibrated ``.npz`` mesh."""
    resolver = _BP3DArchiveResolver(source_dir)
    all_verts, all_faces, all_colors, all_part_ids = [], [], [], []
    vert_offset = 0
    try:
        for spec in part_specs:
            tri_verts = resolver.load_merged_triangles(spec["fma"])
            if len(tri_verts) == 0:
                continue
            c_verts, c_faces = decimate_spatial_clustering(tri_verts, spec["voxel"])
            if len(c_verts) == 0 or len(c_faces) == 0:
                continue
            all_verts.append(c_verts)
            all_faces.append(c_faces + vert_offset)
            all_colors.append(np.tile(np.array(spec["color"], dtype=np.float32), (len(c_verts), 1)))
            all_part_ids.append(np.full(len(c_verts), spec["part_id"], dtype=np.int32))
            vert_offset += len(c_verts)
    finally:
        resolver.close()

    if not all_verts:
        raise RuntimeError(f"No vertices compiled for {output_npz_path}!")

    merged_faces = np.vstack(all_faces)
    merged_colors = np.vstack(all_colors)
    merged_pids = np.concatenate(all_part_ids)
    oriented_verts, mm_per_unit = _normalize_oriented_verts(
        np.vstack(all_verts), target_scale, use_global_patient_register
    )
    normals = compute_smooth_normals(oriented_verts, merged_faces)

    os.makedirs(os.path.dirname(os.path.abspath(output_npz_path)), exist_ok=True)
    np.savez_compressed(
        output_npz_path,
        verts=oriented_verts,
        faces=merged_faces.astype(np.uint32),
        normals=normals,
        colors=merged_colors.astype(np.float32),
        part_ids=merged_pids.astype(np.int32),
        mm_per_unit=np.array(mm_per_unit, dtype=np.float32),
        source_license=np.array(BP3D_LICENSE),
        attribution=np.array(BP3D_ATTRIBUTION),
    )
    return oriented_verts, merged_faces, merged_colors, merged_pids


def build_connected_skeleton(out_path: Optional[str] = None) -> str:
    """Builds and compiles the continuous head-to-toe human skeleton into ``skeleton.npz``."""
    dest = out_path or os.path.join(ASSETS_DIR, "skeleton.npz")
    skeleton_specs, _ = get_full_anatomy_structure_specs()
    compile_anatomical_mesh(skeleton_specs, dest, target_scale=290.0, use_global_patient_register=True)
    return dest


def build_connected_full_body(out_path: Optional[str] = None) -> str:
    """Builds and compiles the 220-structure connected human body into ``full_body.npz``."""
    dest = out_path or os.path.join(ASSETS_DIR, "full_body.npz")
    _, full_body_specs = get_full_anatomy_structure_specs()
    compile_anatomical_mesh(full_body_specs, dest, target_scale=290.0, use_global_patient_register=True)
    return dest


def build_standalone_organ(organ: str, out_path: Optional[str] = None, target_scale: float = 180.0) -> str:
    """Builds and compiles a standalone clinical organ asset (``heart``, ``brain``, ``skull``, ``lungs``, ``abdomen``, ``kidneys``)."""
    key = organ.strip().lower()
    dest = out_path or os.path.join(ASSETS_DIR, f"{key}.npz")
    specs = get_standalone_organ_specs(key)
    compile_anatomical_mesh(specs, dest, target_scale=target_scale, use_global_patient_register=False)
    return dest


def build_all_clinical_assets() -> Dict[str, str]:
    """Rebuilds all 8 clinical anatomy ``.npz`` archives from NBDC BodyParts3D Release 4.0 (CC BY 4.0)."""
    built: Dict[str, str] = {}
    for organ in ("heart", "brain", "skull", "lungs", "abdomen", "kidneys"):
        built[organ] = build_standalone_organ(organ)
    built["skeleton"] = build_connected_skeleton()
    built["full_body"] = build_connected_full_body()
    return built
