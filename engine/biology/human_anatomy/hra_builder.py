"""
HuBMAP Human Reference Atlas (HRA v2.5, CC BY 4.0) 3D Organ & FTU Compiler.
Canonical location: engine.biology.human_anatomy.hra_builder

Downloads individual reference organ & 3D FTU GLBs from the official HRA v2.5 CDN,
maps GLB nodes to Uberon/FMA/CL ontology IDs via the ASCT+B crosswalk, decimates
adaptively in millimeter patient space, and compiles unified `.npz` clinical assets.
"""

import csv
import os
import re
import time
import urllib.error
import urllib.request
from typing import Any, Dict, List, Optional, Sequence, Tuple
import numpy as np

from engine.biology.human_anatomy.builder import compute_smooth_normals, decimate_spatial_clustering
from engine.geometry.three_d.gltf_loader import load_gltf

__all__ = [
    "HRA_ATTRIBUTION",
    "HRA_CROSSWALK_URL",
    "HRA_GLOMERULUS_URL",
    "HRA_LICENSE",
    "HRA_MANIFEST_URL",
    "HRA_ORGAN_PACKS",
    "HRA_SOURCE_URL",
    "MAX_HRA_TRIANGLES",
    "SOURCE_HRA_DIR",
    "build_all_hra_assets",
    "build_hra_organ",
    "get_hra_pack_specs",
    "load_hra_crosswalk",
    "parse_hra_manifest",
]

_MODULE_DIR = os.path.dirname(__file__)
ASSETS_DIR = os.path.join(_MODULE_DIR, "assets")
SOURCE_HRA_DIR = os.path.join(_MODULE_DIR, "source_hra")
os.makedirs(ASSETS_DIR, exist_ok=True)

HRA_MANIFEST_URL = "https://humanatlas.io/assets/content/3d-reference-library-page/data.yaml"
HRA_CROSSWALK_URL = (
    "https://cdn.humanatlas.io/digital-objects/ref-organ/"
    "asct-b-3d-models-crosswalk/v1.10/assets/asct-b-3d-models-crosswalk.csv"
)
HRA_GLOMERULUS_URL = (
    "https://cdn.humanatlas.io/digital-objects/3d-ftu/glomerulus/v1.0/assets/glomerulus.glb"
)
HRA_SOURCE_URL = "https://humanatlas.io/3d-reference-library"
HRA_LICENSE = "CC BY 4.0"
HRA_ATTRIBUTION = (
    "HuBMAP Human Reference Atlas (HRA v2.5) · humanatlas.io/3d-reference-library · Modified · CC BY 4.0"
)
MAX_HRA_TRIANGLES = 120_000

HRA_ORGAN_PACKS: Dict[str, Tuple[str, ...]] = {
    "uterus": (
        "uterus-female",
        "ovary-female-left",
        "ovary-female-right",
        "fallopian-tube-female-left",
        "fallopian-tube-female-right",
    ),
    "placenta": ("placenta-full-term-female",),
    "breast": ("mammary-gland-female-left", "mammary-gland-female-right"),
    "male_reproductive": ("prostate-male",),
    "eye": ("eye-female-left",),
    "spinal_cord": ("spinal-cord-female", "intervertebral-disk-female"),
    "knee": ("knee-female-left",),
    "small_intestine": ("small-intestine-female",),
    "mouth_larynx": ("mouth-female", "larynx-female"),
    "skin_layers": ("skin-female",),
    "vasculature_hra": ("blood-vasculature-female",),
    "glomerulus": (HRA_GLOMERULUS_URL,),
}

_FTU_FALLBACK_ONTOLOGY: Tuple[Tuple[str, Tuple[str, str]], ...] = (
    ("afferent_arteriole", ("Afferent arteriole", "UBERON:0004639")),
    ("efferent_arteriole", ("Efferent arteriole", "UBERON:0004640")),
    ("podocyte", ("Glomerular visceral epithelial cell (podocyte)", "CL:0000653")),
    ("capillar", ("Glomerular capillary", "UBERON:0004191")),
    ("glomerul", ("Renal glomerulus", "UBERON:0000074")),
)

_FTU_PHYSICAL_EXTENT_MM: Dict[str, float] = {
    "glomerulus": 0.20,  # Micro-scale human renal corpuscle (~200 µm diameter; GLB authored at macro display scale)
}

_GLB_SLUG_RE = re.compile(r"https://cdn\.humanatlas\.io/digital-objects/ref-organ/([a-z0-9-]+)/v[^/\s'\"]+/assets/[^/\s'\"]+\.glb")


def _download_cached(url: str, filename: str, source_dir: Optional[str] = None, validate_glb: bool = False) -> str:
    """Streams ``url`` cleanly to ``<cache>/<filename>`` via ``.tmp`` + optional GLB header check."""
    s_dir = source_dir or SOURCE_HRA_DIR
    os.makedirs(s_dir, exist_ok=True)
    dest = os.path.join(s_dir, filename)
    if os.path.isfile(dest):
        if not validate_glb:
            return dest
        with open(dest, "rb") as f:
            if f.read(4) == b"glTF":
                return dest

    tmp_path = f"{dest}.tmp"
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    for attempt in range(4):
        try:
            with urllib.request.urlopen(req, timeout=120) as resp:
                first_chunk = resp.read(65536)
                if validate_glb and first_chunk[:4] != b"glTF":
                    raise ValueError(f"Invalid GLB magic header from {url}: {first_chunk[:8]!r}")
                with open(tmp_path, "wb") as out_f:
                    out_f.write(first_chunk)
                    while True:
                        chunk = resp.read(65536)
                        if not chunk:
                            break
                        out_f.write(chunk)
            os.replace(tmp_path, dest)
            return dest
        except (OSError, urllib.error.URLError, TimeoutError, ValueError):
            if os.path.isfile(tmp_path):
                try:
                    os.remove(tmp_path)
                except OSError:
                    pass
            if attempt == 3:
                raise
            time.sleep(1.0 + attempt * 1.5)
    raise RuntimeError(f"Download retry loop exited unexpectedly for {url}")


def parse_hra_manifest(source_dir: Optional[str] = None) -> Dict[str, str]:
    """Parses HRA v2.5 ``data.yaml`` with stdlib ``re`` and returns ``{organ_slug: glb_url}``."""
    yaml_path = _download_cached(HRA_MANIFEST_URL, "hra_v25_data.yaml", source_dir=source_dir)
    with open(yaml_path, "r", encoding="utf-8", errors="replace") as f:
        yaml_txt = f.read()
    blocks = yaml_txt.split("  - version:")
    v25_block = next(
        (b for b in blocks[1:] if re.search(r"label:\s*[^\n]*v2\.5\b", b)),
        blocks[1] if len(blocks) > 1 else yaml_txt,
    )
    slug_map: Dict[str, str] = {}
    for m in _GLB_SLUG_RE.finditer(v25_block):
        url = m.group(0)
        slug = m.group(1)
        if "united" in os.path.basename(url).lower():
            continue
        slug_map.setdefault(slug, url)
    slug_map["glomerulus"] = HRA_GLOMERULUS_URL
    return slug_map


def load_hra_crosswalk(source_dir: Optional[str] = None) -> Dict[str, Tuple[str, str]]:
    """Parses the ASCT+B 3D Models Crosswalk CSV and returns ``{node_name_lower: (label, ontology_id)}``."""
    csv_path = _download_cached(HRA_CROSSWALK_URL, "asct-b-3d-models-crosswalk.csv", source_dir=source_dir)
    mapping: Dict[str, Tuple[str, str]] = {}
    with open(csv_path, "r", encoding="utf-8", errors="replace", newline="") as f:
        reader = csv.reader(f)
        header_idx: Optional[Dict[str, int]] = None
        for row in reader:
            if header_idx is None:
                cleaned_cols = [c.strip() for c in row]
                if "node_name" in cleaned_cols:
                    header_idx = {col: i for i, col in enumerate(cleaned_cols)}
                continue
            ni = header_idx["node_name"]
            if len(row) <= ni:
                continue
            node_name = row[ni].strip()
            if not node_name or node_name == "-":
                continue
            li = header_idx.get("label", -1)
            oi = header_idx.get("OntologyID", -1)
            label = row[li].strip() if (0 <= li < len(row) and row[li].strip() not in ("", "-")) else ""
            ont_id = row[oi].strip() if (0 <= oi < len(row) and row[oi].strip() not in ("", "-")) else ""
            mapping[node_name.lower()] = (label, ont_id)
    return mapping


def _resolve_node_metadata(raw_name: str, crosswalk: Dict[str, Tuple[str, str]]) -> Tuple[str, str]:
    """Resolves human-readable anatomical name and ontology ID for a GLB node."""
    clean = str(raw_name or "").strip()
    hit = crosswalk.get(clean.lower())
    if hit is not None:
        lbl, oid = hit
        if not lbl:
            lbl = re.sub(r"^(?:VH_[FM]_|Allen_|NIH_|SBU_)", "", clean).replace("_", " ").strip()
        return lbl or clean, oid or ""
    low = clean.lower()
    for pat, (lbl, oid) in _FTU_FALLBACK_ONTOLOGY:
        if pat in low:
            pretty = lbl if low.startswith(pat) and "_" not in low else clean.replace("_", " ").title()
            return pretty, oid
    pretty = re.sub(r"^(?:VH_[FM]_|Allen_|NIH_|SBU_)", "", clean).replace("_", " ").strip() or "Anatomical Structure"
    return pretty, ""


def _resolve_pack_urls(pack_key: str, manifest: Optional[Dict[str, str]] = None) -> List[Tuple[str, str]]:
    """Resolves a configured pack entry into ``[(slug_or_name, glb_url), ...]``."""
    key = pack_key.strip().lower()
    if key not in HRA_ORGAN_PACKS:
        raise KeyError(f"Unknown HRA organ pack '{pack_key}'. Available: {sorted(HRA_ORGAN_PACKS.keys())}")
    man = manifest if manifest is not None else parse_hra_manifest()
    out: List[Tuple[str, str]] = []
    for item in HRA_ORGAN_PACKS[key]:
        if item.startswith("https://") or item.startswith("http://"):
            out.append((os.path.basename(item)[:-4], item))
        else:
            if item not in man:
                raise KeyError(f"HRA manifest missing v2.5 GLB slug '{item}' for pack '{key}'.")
            out.append((item, man[item]))
    return out


def get_hra_pack_specs() -> Dict[str, Tuple[str, ...]]:
    """Returns configured HRA v2.5 organ pack slug definitions."""
    return dict(HRA_ORGAN_PACKS)


def _sample_material_rgba(mesh: Any, idx: np.ndarray) -> np.ndarray:
    """Extracts per-triangle-vertex RGBA float32 colors, sampling any glTF albedo texture via UVs."""
    mat = getattr(mesh, "material", None)
    base_rgba = np.array(tuple(getattr(mat, "color", (0.85, 0.72, 0.72, 1.0))[:4]), dtype=np.float32) if mat is not None else np.array((0.85, 0.72, 0.72, 1.0), dtype=np.float32)
    albedo_tex = getattr(mat, "albedo_texture", None) if mat is not None else None
    uvs = getattr(mesh, "uvs", None)
    if albedo_tex is not None and uvs is not None and len(uvs) == len(mesh.verts):
        tex_arr = albedo_tex.to_numpy() if hasattr(albedo_tex, "to_numpy") else (
            albedo_tex if isinstance(albedo_tex, np.ndarray) else None
        )
        if tex_arr is not None and tex_arr.ndim >= 3 and tex_arr.shape[0] > 0 and tex_arr.shape[1] > 0:
            th, tw = tex_arr.shape[0], tex_arr.shape[1]
            tri_uv = uvs[idx]
            ui = np.clip(np.round(np.mod(tri_uv[:, 0], 1.0) * (tw - 1)).astype(np.int32), 0, tw - 1)
            vi = np.clip(np.round(np.mod(tri_uv[:, 1], 1.0) * (th - 1)).astype(np.int32), 0, th - 1)
            sampled = tex_arr[vi, ui, :4].astype(np.float32)
            if tex_arr.dtype != np.float32 and tex_arr.dtype != np.float64 or float(np.max(sampled)) > 1.001:
                sampled /= 255.0
            if sampled.shape[1] == 3:
                sampled = np.concatenate([sampled, np.ones((len(sampled), 1), dtype=np.float32)], axis=1)
            if len(mesh.colors) == len(mesh.verts):
                return np.clip(sampled * mesh.colors[idx, :4], 0.0, 1.0).astype(np.float32)
            return np.clip(sampled * base_rgba[None, :], 0.0, 1.0).astype(np.float32)
    if len(mesh.colors) == len(mesh.verts) and len(mesh.colors) > 0:
        return np.clip(mesh.colors[idx, :4], 0.0, 1.0).astype(np.float32)
    return np.tile(base_rgba, (len(idx), 1))


def _collect_glb_leaf_parts(
    node: Any,
    inherited_name: str,
    crosswalk: Dict[str, Tuple[str, str]],
    out: List[Dict[str, Any]],
) -> None:
    """Walks a ``load_gltf`` tree, bakes world matrices in mm, and expands indexed triangles."""
    own_name = str(getattr(node, "name", "") or "").strip()
    eff_name = own_name or inherited_name
    if len(node.verts) > 0 and node.indices is not None and len(node.indices) >= 3:
        idx = np.asarray(node.indices, dtype=np.int64).reshape(-1)
        idx = idx[: (len(idx) // 3) * 3]
        if len(idx) >= 3:
            M = node.get_world_matrix()
            ones = np.ones((len(node.verts), 1), dtype=np.float32)
            v_mm = (M @ np.hstack([node.verts, ones]).T).T[:, :3].astype(np.float32)
            tri_verts = np.ascontiguousarray(v_mm[idx], dtype=np.float32)
            tri_colors = _sample_material_rgba(node, idx)
            lbl, oid = _resolve_node_metadata(eff_name, crosswalk)
            out.append({
                "node_name": eff_name or f"node_{len(out) + 1}",
                "part_name": lbl,
                "ontology_id": oid,
                "tri_verts": tri_verts,
                "tri_colors": tri_colors,
            })
    for ch in getattr(node, "children", ()) or ():
        _collect_glb_leaf_parts(ch, eff_name, crosswalk, out)


def _decimate_colored_part(tri_verts: np.ndarray, tri_colors: np.ndarray, voxel_size: float) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Runs ``decimate_spatial_clustering`` and computes matching per-cluster RGBA colors locally."""
    c_verts, c_faces = decimate_spatial_clustering(tri_verts, float(voxel_size))
    if len(c_verts) == 0 or len(c_faces) == 0:
        return c_verts, c_faces, np.zeros((0, 4), dtype=np.float32)
    c_ptp = np.ptp(tri_colors, axis=0)
    if float(np.max(c_ptp)) <= 0.02:
        mean_col = np.mean(tri_colors, axis=0, dtype=np.float32)
        return c_verts, c_faces, np.tile(mean_col, (len(c_verts), 1))

    # Quantize identically to builder.decimate_spatial_clustering to average per-vertex colors safely
    b_min = np.min(tri_verts, axis=0)
    quantized = np.floor((tri_verts - b_min) / float(voxel_size)).astype(np.int64)
    kx, ky, kz = quantized[:, 0], quantized[:, 1], quantized[:, 2]
    max_x, max_y = int(np.max(kx) + 1), int(np.max(ky) + 1)
    hash_keys = kx + ky * max_x + kz * (max_x * max_y)
    unique_keys, inverse, counts = np.unique(hash_keys, return_inverse=True, return_counts=True)
    cluster_cols = np.zeros((len(unique_keys), 4), dtype=np.float32)
    for col in range(4):
        np.add.at(cluster_cols[:, col], inverse, tri_colors[:, col])
    cluster_cols /= counts[:, None]
    return c_verts, c_faces, np.clip(cluster_cols, 0.0, 1.0).astype(np.float32)


def _assemble_decimated_pack(
    leaf_parts: List[Dict[str, Any]],
    max_tris: int = MAX_HRA_TRIANGLES,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, List[Tuple[int, str, str]]]:
    """Adaptively decimates merged HRA structures relative to ``max_dim`` under ``max_tris``."""
    all_raw = np.vstack([p["tri_verts"] for p in leaf_parts])
    b_min, b_max = np.min(all_raw, axis=0), np.max(all_raw, axis=0)
    max_dim = max(1e-3, float(np.max(b_max - b_min)))
    base_voxel = max_dim / 260.0

    # Group leaf primitives sharing identical ontology node names so connected submeshes stay compact
    grouped_order: List[str] = []
    grouped: Dict[str, Dict[str, Any]] = {}
    for p in leaf_parts:
        key = f"{p['part_name']}||{p['ontology_id']}"
        if key not in grouped:
            grouped_order.append(key)
            grouped[key] = {
                "part_name": p["part_name"],
                "ontology_id": p["ontology_id"],
                "tri_verts": [p["tri_verts"]],
                "tri_colors": [p["tri_colors"]],
            }
        else:
            grouped[key]["tri_verts"].append(p["tri_verts"])
            grouped[key]["tri_colors"].append(p["tri_colors"])

    merged_groups: List[Dict[str, Any]] = []
    for k in grouped_order:
        g = grouped[k]
        tv = np.vstack(g["tri_verts"])
        tc = np.vstack(g["tri_colors"])
        g_dim = max(1e-6, float(np.max(np.max(tv, axis=0) - np.min(tv, axis=0))))
        merged_groups.append({
            "part_name": g["part_name"],
            "ontology_id": g["ontology_id"],
            "tri_verts": tv,
            "tri_colors": tc,
            "max_dim": g_dim,
        })

    raw_tri_count = sum(len(g["tri_verts"]) // 3 for g in merged_groups)
    f_start = max(1.0, (raw_tri_count / float(max(1, max_tris))) ** 0.45)
    factors = tuple(f_start * s for s in (1.0, 1.35, 1.85, 2.5, 3.5, 5.0))
    for i_f, factor in enumerate(factors):
        all_v, all_f, all_c, all_p = [], [], [], []
        part_entries: List[Tuple[int, str, str]] = []
        v_off = 0
        for idx_g, g in enumerate(merged_groups, start=1):
            part_voxel = min(base_voxel * factor, max(g["max_dim"] / 14.0, base_voxel * 0.25))
            cv, cf, cc = _decimate_colored_part(g["tri_verts"], g["tri_colors"], part_voxel)
            if len(cv) == 0 or len(cf) == 0:
                continue
            all_v.append(cv)
            all_f.append(cf + v_off)
            all_c.append(cc)
            all_p.append(np.full(len(cv), idx_g, dtype=np.int32))
            part_entries.append((idx_g, g["part_name"], g["ontology_id"]))
            v_off += len(cv)
        total_tris = sum(len(f) for f in all_f)
        if all_v and (total_tris <= max_tris or i_f == len(factors) - 1):
            return np.vstack(all_v), np.vstack(all_f), np.vstack(all_c), np.concatenate(all_p), part_entries

    raise RuntimeError("Failed to decimate HRA pack into valid non-empty triangles.")


def build_hra_organ(
    organ: str,
    out_path: Optional[str] = None,
    target_scale: float = 180.0,
    max_tris: int = MAX_HRA_TRIANGLES,
    source_dir: Optional[str] = None,
) -> str:
    """Downloads, aligns in mm patient space, decimates, and compiles an HRA v2.5 ``.npz`` pack."""
    key = organ.strip().lower()
    manifest = parse_hra_manifest(source_dir=source_dir)
    crosswalk = load_hra_crosswalk(source_dir=source_dir)
    pack_urls = _resolve_pack_urls(key, manifest=manifest)

    leaf_parts: List[Dict[str, Any]] = []
    for slug, url in pack_urls:
        fname = os.path.basename(url)
        glb_path = _download_cached(url, fname, source_dir=source_dir, validate_glb=True)
        root = load_gltf(glb_path, scale=1000.0, center=False)
        before = len(leaf_parts)
        _collect_glb_leaf_parts(root, slug, crosswalk, leaf_parts)
        if len(leaf_parts) == before:
            print(f"  [WARN] No non-empty triangles extracted from HRA GLB {fname}")

    if not leaf_parts:
        raise RuntimeError(f"No valid 3D geometry extracted for HRA pack '{key}'.")

    raw_verts, faces, colors, part_ids, part_entries = _assemble_decimated_pack(leaf_parts, max_tris=max_tris)
    b_min, b_max = np.min(raw_verts, axis=0), np.max(raw_verts, axis=0)
    center = (b_min + b_max) * 0.5
    max_dim = max(1e-4, float(np.max(b_max - b_min)))
    scale_units_per_mm = float(target_scale) / max_dim
    # HRA GLBs are authored natively in unified patient space (+X=Left, +Y=Superior, +Z=Anterior).
    norm_verts = ((raw_verts - center) * scale_units_per_mm).astype(np.float32)
    true_extent_mm = _FTU_PHYSICAL_EXTENT_MM.get(key)
    mm_per_unit = float(true_extent_mm / max(1e-6, float(target_scale))) if true_extent_mm else float(1.0 / max(1e-9, scale_units_per_mm))
    normals = compute_smooth_normals(norm_verts, faces.astype(np.uint32))
    norm_verts = np.nan_to_num(norm_verts, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)
    normals = np.nan_to_num(normals, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)

    pid_keys = np.array([e[0] for e in part_entries], dtype=np.int32)
    part_names = np.array([e[1] for e in part_entries])
    ontology_ids = np.array([e[2] for e in part_entries])

    dest = out_path or os.path.join(ASSETS_DIR, f"{key}.npz")
    os.makedirs(os.path.dirname(os.path.abspath(dest)), exist_ok=True)
    np.savez_compressed(
        dest,
        verts=norm_verts,
        faces=faces.astype(np.uint32),
        normals=normals,
        colors=np.clip(colors, 0.0, 1.0).astype(np.float32),
        part_ids=part_ids.astype(np.int32),
        part_id_keys=pid_keys,
        part_names=part_names,
        ontology_ids=ontology_ids,
        mm_per_unit=np.array(mm_per_unit, dtype=np.float32),
        source_license=np.array(HRA_LICENSE),
        attribution=np.array(HRA_ATTRIBUTION),
    )
    return dest


def build_all_hra_assets(organs: Optional[Sequence[str]] = None, source_dir: Optional[str] = None) -> Dict[str, str]:
    """Compiles all (or selected) HRA v2.5 organ & FTU packs into ``assets/*.npz``."""
    targets = tuple(organs) if organs is not None else tuple(HRA_ORGAN_PACKS.keys())
    built: Dict[str, str] = {}
    for org in targets:
        built[org] = build_hra_organ(org, source_dir=source_dir)
    return built
