"""
Stage-2 Unified Edge-Loop 3D Studio Head & Blendshape `.npz` Asset Pipeline (`_head_asset_3d.py`).

Follows the exact zero-dependency binary `.npz` pattern established by `engine/biology/human_anatomy/assets/*.npz`.
When `engine/characters/assets/head_base.npz` (or `config.head_asset_path`) is present on disk, this module:
  1. Loads a single continuous studio-sculpted quad/tri edge-loop head-and-neck manifold (welded ears,
     concentric eye/mouth/nasolabial loops, continuous cervical neck column).
  2. Applies additive linear blendshape morphs for all 5 `FaceShape`s (`ROUND`, `SQUARE`, `DIAMOND`, `HEART`),
     archetypes (`female`, `athlete`, `child`), `CharacterConfig` DNA sliders (`jaw_width`, `cheek_fullness`,
     `chin_length`, `nose_length`, `nose_width`, `lip_fullness`), and optional expression/viseme weights.
  3. Docks and scales the loaded head 1:1 onto `BareBodyData`'s exact `neck_top_y`, `neck_rx`, `neck_rz`,
     `neck_zc`, and `chin_y` with smooth cervical-to-head DQS skinning weights so it plugs straight into
     Stage-1 Studio Skin PBR (`normal_texture`, `roughness_texture`, feathered brows) and `deform_head_3d()`.
"""

from __future__ import annotations

import json
import os
from typing import Any, Dict, Mapping, Optional, Tuple

import numpy as np

from .manifold import WatertightHumanoidData
from .skinning import BONE_INDEX, compute_normals_numba

_DEFAULT_HEAD_ASSET_PATH = os.path.join(
    os.path.dirname(os.path.dirname(__file__)), "assets", "head_base.npz",
)

CANONICAL_MORPH_KEYS: Tuple[str, ...] = (
    "morph_round",
    "morph_square",
    "morph_diamond",
    "morph_heart",
    "morph_female",
    "morph_athlete",
    "morph_child",
    "morph_jaw_width",
    "morph_cheek_fullness",
    "morph_chin_length",
    "morph_nose_length",
    "morph_nose_width",
    "morph_lip_fullness",
    "expr_blink",
    "expr_smile",
    "viseme_aa",
    "viseme_oo",
    "viseme_ee",
)


def resolve_head_asset_path(config: Any = None) -> Optional[str]:
    """Returns path to an existing studio head `.npz` asset if available, else `None`."""
    override = getattr(config, "head_asset_path", None) if config is not None else None
    if override and isinstance(override, str) and os.path.isfile(override):
        return override
    if os.path.isfile(_DEFAULT_HEAD_ASSET_PATH):
        return _DEFAULT_HEAD_ASSET_PATH
    return None


def resolve_head_morph_weights(config: Any = None) -> Dict[str, float]:
    """Maps `CharacterConfig` (`FaceShape`, archetype, gender, DNA sliders) into additive `.npz` blendshape weights."""
    weights: Dict[str, float] = {}
    if config is None:
        return weights

    shape_name = (
        config.face_shape.value
        if hasattr(config, "face_shape") and hasattr(config.face_shape, "value")
        else str(getattr(config, "face_shape", "oval")).lower()
    )
    if "round" in shape_name:
        weights["morph_round"] = 1.0
    elif "square" in shape_name:
        weights["morph_square"] = 1.0
    elif "diamond" in shape_name:
        weights["morph_diamond"] = 1.0
    elif "heart" in shape_name:
        weights["morph_heart"] = 1.0

    cid = str(getattr(config, "character_id", "") or "").lower()
    bt_val = str(getattr(getattr(config, "body_type", None), "value", "")).lower()
    if cid == "child" or bt_val == "child":
        weights["morph_child"] = 1.0
    if cid == "athlete" or bt_val in ("stocky", "athletic", "muscular"):
        weights["morph_athlete"] = 1.0
    if str(getattr(config, "gender", "")).lower() in ("female", "woman", "f") or cid in ("woman_leader", "flavia", "female"):
        weights["morph_female"] = 1.0

    for cfg_attr, morph_key in (
        ("jaw_width", "morph_jaw_width"),
        ("cheek_fullness", "morph_cheek_fullness"),
        ("chin_length", "morph_chin_length"),
        ("nose_length", "morph_nose_length"),
        ("nose_width", "morph_nose_width"),
        ("lip_fullness", "morph_lip_fullness"),
    ):
        val = float(getattr(config, cfg_attr, 1.0))
        if abs(val - 1.0) > 1e-4:
            weights[morph_key] = max(-1.5, min(1.5, val - 1.0))

    return weights


def save_studio_head_npz(
    path: str,
    base_verts: np.ndarray,
    tris: np.ndarray,
    uvs: np.ndarray,
    *,
    quads: Optional[np.ndarray] = None,
    ao: Optional[np.ndarray] = None,
    morphs: Optional[Mapping[str, np.ndarray]] = None,
    landmarks: Optional[Mapping[str, Any]] = None,
) -> str:
    """
    Serializes a studio edge-loop head mesh + blendshape morph deltas into a validated compressed `.npz` asset.
    Vertices are stored in canonical Y-UP, `+Z` forward, centered at `X = 0` coordinates.
    """
    v = np.ascontiguousarray(np.asarray(base_verts, dtype=np.float32))
    t = np.ascontiguousarray(np.asarray(tris, dtype=np.int32))
    uv = np.ascontiguousarray(np.asarray(uvs, dtype=np.float32))
    if v.ndim != 2 or v.shape[1] != 3 or len(v) < 12:
        raise ValueError(f"Invalid base_verts shape {v.shape}")
    if t.ndim != 2 or t.shape[1] != 3 or len(t) < 4:
        raise ValueError(f"Invalid tris shape {t.shape}")
    if uv.shape != (len(v), 2):
        raise ValueError(f"uvs shape {uv.shape} must match (V, 2) = ({len(v)}, 2)")

    payload: Dict[str, Any] = {
        "schema_version": np.asarray([2], dtype=np.int32),
        "base_verts": v,
        "tris": t,
        "uvs": uv,
    }
    if quads is not None and len(quads) > 0:
        payload["quads"] = np.ascontiguousarray(np.asarray(quads, dtype=np.int32))
    if ao is not None:
        ao_arr = np.ascontiguousarray(np.asarray(ao, dtype=np.float32))
        if ao_arr.shape != (len(v),):
            raise ValueError(f"ao shape {ao_arr.shape} must match ({len(v)},)")
        payload["ao"] = ao_arr
    if morphs:
        for mk, delta in morphs.items():
            d_arr = np.ascontiguousarray(np.asarray(delta, dtype=np.float32))
            if d_arr.shape != v.shape:
                raise ValueError(f"Morph '{mk}' shape {d_arr.shape} != base_verts {v.shape}")
            payload[str(mk)] = d_arr
    if landmarks is not None:
        payload["landmarks_json"] = np.asarray(json.dumps(dict(landmarks)), dtype=np.str_)

    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    np.savez_compressed(path, **payload)
    return path


def load_studio_head_skin_npz(
    path: str,
    body: Any,
    sp: Any,
    config: Any = None,
    extra_morphs: Optional[Mapping[str, float]] = None,
) -> WatertightHumanoidData:
    """
    Loads a unified edge-loop studio head `.npz`, evaluates additive blendshape deltas for `config`,
    docks & scales the mesh 1:1 onto `sp` (`head_h`, `chin_y`, `head_cz`, `neck_base_y`), and builds
    smooth `neck` -> `head` DQS skinning weights + warm studio skin AO vertex colors.
    """
    with np.load(path, allow_pickle=False) as data:
        v = np.asarray(data["base_verts"], dtype=np.float32).copy()
        tris = np.asarray(data["tris"], dtype=np.int32)
        uvs = np.asarray(data["uvs"], dtype=np.float32)
        quads = np.asarray(data["quads"], dtype=np.int32) if "quads" in data.files else np.zeros((0, 4), dtype=np.int32)
        ao_arr = np.asarray(data["ao"], dtype=np.float32) if "ao" in data.files else np.ones((len(v),), dtype=np.float32)

        weights = resolve_head_morph_weights(config)
        if extra_morphs:
            for k, wv in extra_morphs.items():
                weights[str(k)] = float(wv)
        for mk, mw in weights.items():
            if abs(mw) > 1e-5 and mk in data.files:
                v += np.asarray(data[mk], dtype=np.float32) * float(mw)

        lm: Dict[str, Any] = {}
        if "landmarks_json" in data.files:
            try:
                lm = json.loads(str(data["landmarks_json"].item()))
            except Exception:
                lm = {}

    y_crown_src = float(lm.get("crown_y", float(v[:, 1].max())))
    y_chin_src = float(lm.get("chin_y", float(np.percentile(v[:, 1], 14.0))))
    z_ctr_src = float(lm.get("head_cz", float(0.5 * (v[:, 2].min() + v[:, 2].max()))))
    h_src = max(1e-4, y_crown_src - y_chin_src)
    scale_u = float(sp.head_h) / h_src

    v[:, 0] *= scale_u
    v[:, 1] = float(sp.chin_y) + (v[:, 1] - y_chin_src) * scale_u
    v[:, 2] = float(sp.head_cz) + (v[:, 2] - z_ctr_src) * scale_u

    # Smooth anatomical `neck` -> `head` DQS bone weighting across cervical column (`neck_base_y .. chin_y + 0.14*ry`)
    b_head = BONE_INDEX["head"]
    b_neck = BONE_INDEX["neck"]
    n_v = len(v)
    bone_ids = np.zeros((n_v, 4), dtype=np.int32)
    bone_w = np.zeros((n_v, 4), dtype=np.float32)
    y_nk0 = float(sp.neck_base_y)
    y_nk1 = float(sp.chin_y) + float(sp.ry) * 0.14
    t_h = np.clip((v[:, 1] - y_nk0) / max(1e-4, y_nk1 - y_nk0), 0.0, 1.0).astype(np.float32)
    t_h = t_h * t_h * (3.0 - 2.0 * t_h)
    bone_ids[:, 0] = b_head
    bone_ids[:, 1] = b_neck
    bone_w[:, 0] = t_h
    bone_w[:, 1] = 1.0 - t_h

    # Warm studio skin vertex AO tinting (matches `_manifold_3d.py` skin curve)
    occ = np.clip(1.0 - ao_arr, 0.0, 1.0)
    ren_cols = np.column_stack([
        1.0 - occ * 0.62,
        1.0 - occ * 0.86,
        1.0 - occ * 0.96,
        np.ones_like(occ),
    ]).astype(np.float32)

    sim_normals = compute_normals_numba(v, tris)
    ren_idx = np.arange(n_v, dtype=np.int32)
    ren_tris = tris[:, [0, 2, 1]].astype(np.uint32)

    # Compute exact undirected edge arrays & manifold integrity counts from `tris`
    e_dir = np.concatenate([tris[:, [0, 1]], tris[:, [1, 2]], tris[:, [2, 0]]], axis=0)
    e_lo = np.minimum(e_dir[:, 0], e_dir[:, 1])
    e_hi = np.maximum(e_dir[:, 0], e_dir[:, 1])
    e_key = e_lo.astype(np.int64) * max(1, n_v) + e_hi.astype(np.int64)
    uniq_k, first_idx, counts = np.unique(e_key, return_index=True, return_counts=True)
    edge_pairs = np.column_stack([e_lo[first_idx], e_hi[first_idx]]).astype(np.int32)
    edge_rest_len = np.linalg.norm(v[edge_pairs[:, 1]] - v[edge_pairs[:, 0]], axis=1).astype(np.float32)
    edge_compliance = np.full((len(edge_pairs),), 1e-4, dtype=np.float32)

    dir_key = e_dir[:, 0].astype(np.int64) * max(1, n_v) + e_dir[:, 1].astype(np.int64)
    _, dir_counts = np.unique(dir_key, return_counts=True)
    non_manifold_edges = int(np.sum(dir_counts > 1))
    boundary_edges = int(np.sum(counts == 1))

    rest = body.mesh.rest_pose if hasattr(body, "mesh") else body.rest_pose
    return WatertightHumanoidData(
        rest_pose=rest,
        sim_verts=v,
        sim_normals=sim_normals,
        sim_quads=quads,
        sim_tris=tris,
        edge_pairs=edge_pairs,
        edge_rest_len=edge_rest_len,
        edge_compliance=edge_compliance,
        bone_ids=bone_ids,
        bone_weights=bone_w,
        tether_stiffness=np.ones((n_v,), dtype=np.float32),
        bulge_weights=np.zeros((n_v, 4), dtype=np.float32),
        render_sim_idx=ren_idx,
        render_uvs=uvs,
        render_colors=ren_cols,
        render_tris=ren_tris,
        boundary_edges=boundary_edges,
        non_manifold_edges=non_manifold_edges,
    )


__all__ = [
    "CANONICAL_MORPH_KEYS",
    "resolve_head_asset_path",
    "resolve_head_morph_weights",
    "save_studio_head_npz",
    "load_studio_head_skin_npz",
]
