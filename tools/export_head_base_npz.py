"""
Stage-2 Studio Head `.npz` Exporter (`tools/export_head_base_npz.py`).

Converts a clean sculpted edge-loop 3D head mesh (either a Wavefront `.obj` + optional morph `.obj`s,
or a Blender `.blend` file with Shape Keys run via `blender -b head.blend -P tools/export_head_base_npz.py`)
into `engine/characters/assets/head_base.npz` ready for zero-config loading by `engine/characters/_head_3d.py`.

Usage (standalone OBJ + morphs):
    python tools/export_head_base_npz.py \
        --base path/to/head_oval.obj \
        --morph morph_square=path/to/head_square.obj \
        --morph morph_round=path/to/head_round.obj \
        --morph morph_diamond=path/to/head_diamond.obj \
        --morph morph_heart=path/to/head_heart.obj \
        --morph morph_female=path/to/head_female.obj \
        --morph morph_athlete=path/to/head_athlete.obj \
        --morph morph_child=path/to/head_child.obj \
        --out engine/characters/assets/head_base.npz

Usage (inside Blender 4.x with Shape Keys named `morph_square`, `morph_child`, etc.):
    blender -b path/to/studio_head.blend -P tools/export_head_base_npz.py -- \
        --mesh-name StudioHead --out engine/characters/assets/head_base.npz
"""

from __future__ import annotations

import argparse
import os
import sys
from typing import Dict, List, Tuple

import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from engine.characters.three_d.head_asset import save_studio_head_npz


def _load_obj_simple(path: str) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Minimal zero-dependency Wavefront OBJ loader preserving vertex order for exact morph deltas."""
    verts: List[Tuple[float, float, float]] = []
    uvs_raw: List[Tuple[float, float]] = []
    tris: List[Tuple[int, int, int]] = []
    quads: List[Tuple[int, int, int, int]] = []
    v_to_uv: Dict[int, Tuple[float, float]] = {}

    with open(path, "r", encoding="utf-8") as f:
        for raw in f:
            line = raw.strip()
            if not line or line.startswith("#"):
                continue
            parts = line.split()
            tag = parts[0]
            if tag == "v" and len(parts) >= 4:
                verts.append((float(parts[1]), float(parts[2]), float(parts[3])))
            elif tag == "vt" and len(parts) >= 3:
                uvs_raw.append((float(parts[1]), 1.0 - float(parts[2])))
            elif tag == "f" and len(parts) >= 4:
                f_v: List[int] = []
                for tok in parts[1:]:
                    sub = tok.split("/")
                    vi = int(sub[0]) - 1
                    if vi < 0:
                        vi += len(verts)
                    f_v.append(vi)
                    if len(sub) >= 2 and sub[1]:
                        ti = int(sub[1]) - 1
                        if ti < 0:
                            ti += len(uvs_raw)
                        if 0 <= ti < len(uvs_raw) and vi not in v_to_uv:
                            v_to_uv[vi] = uvs_raw[ti]
                if len(f_v) == 4:
                    quads.append((f_v[0], f_v[1], f_v[2], f_v[3]))
                    tris.append((f_v[0], f_v[1], f_v[2]))
                    tris.append((f_v[0], f_v[2], f_v[3]))
                else:
                    for k in range(1, len(f_v) - 1):
                        tris.append((f_v[0], f_v[k], f_v[k + 1]))

    v_arr = np.asarray(verts, dtype=np.float32)
    uv_arr = np.zeros((len(v_arr), 2), dtype=np.float32)
    for vi, uv in v_to_uv.items():
        uv_arr[vi] = uv
    t_arr = np.asarray(tris, dtype=np.int32)
    q_arr = np.asarray(quads, dtype=np.int32) if quads else np.zeros((0, 4), dtype=np.int32)
    return v_arr, t_arr, q_arr, uv_arr


def _export_from_blender(mesh_name: str, out_path: str) -> None:
    import bpy  # type: ignore

    obj = bpy.data.objects.get(mesh_name) or next((o for o in bpy.data.objects if o.type == "MESH"), None)
    if obj is None:
        raise RuntimeError(f"No mesh object '{mesh_name}' found in .blend file")
    me = obj.data
    n_v = len(me.vertices)
    # Convert Blender Z-UP (`X, Y_back, Z_up`) -> Engine Y-UP (`X, Z_up, -Y_back`)
    b_co = np.array([[v.co.x, v.co.z, -v.co.y] for v in me.vertices], dtype=np.float32)

    uv_arr = np.zeros((n_v, 2), dtype=np.float32)
    if me.uv_layers.active is not None:
        uv_data = me.uv_layers.active.data
        for poly in me.polygons:
            for li in poly.loop_indices:
                vi = me.loops[li].vertex_index
                u_v = uv_data[li].uv
                uv_arr[vi] = (float(u_v.x), 1.0 - float(u_v.y))

    tris, quads = [], []
    for poly in me.polygons:
        vs = list(poly.vertices)
        if len(vs) == 4:
            quads.append(tuple(vs))
            tris.append((vs[0], vs[1], vs[2]))
            tris.append((vs[0], vs[2], vs[3]))
        else:
            for k in range(1, len(vs) - 1):
                tris.append((vs[0], vs[k], vs[k + 1]))

    morphs: Dict[str, np.ndarray] = {}
    if me.shape_keys is not None:
        for kb in me.shape_keys.key_blocks[1:]:
            k_co = np.array([[p.co.x, p.co.z, -p.co.y] for p in kb.data], dtype=np.float32)
            morphs[kb.name] = k_co - b_co

    save_studio_head_npz(
        out_path, b_co, np.asarray(tris, dtype=np.int32), uv_arr,
        quads=np.asarray(quads, dtype=np.int32) if quads else None,
        morphs=morphs,
    )
    print(f"Exported Blender studio head -> {out_path} ({n_v} verts, {len(tris)} tris, {len(morphs)} morphs)")


def main() -> None:
    argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else sys.argv[1:]
    ap = argparse.ArgumentParser(description="Export sculpted studio head + blendshapes to head_base.npz")
    ap.add_argument("--base", type=str, default="", help="Base Wavefront .obj path (Y-up, +Z front)")
    ap.add_argument("--morph", action="append", default=[], help="Morph target as key=path/to/morph.obj")
    ap.add_argument("--mesh-name", type=str, default="StudioHead", help="Blender mesh object name (when run in Blender)")
    ap.add_argument("--out", type=str, default="engine/characters/assets/head_base.npz", help="Output .npz path")
    args = ap.parse_args(argv)

    if not args.base:
        _export_from_blender(args.mesh_name, args.out)
        return

    base_v, tris, quads, uvs = _load_obj_simple(args.base)
    morphs: Dict[str, np.ndarray] = {}
    for spec in args.morph:
        if "=" not in spec:
            raise ValueError(f"Expected --morph key=path.obj, got: {spec}")
        mk, mp = spec.split("=", 1)
        mv, _, _, _ = _load_obj_simple(mp)
        if mv.shape != base_v.shape:
            raise ValueError(f"Morph '{mk}' vertex count {len(mv)} != base {len(base_v)}")
        morphs[mk.strip()] = mv - base_v

    save_studio_head_npz(args.out, base_v, tris, uvs, quads=quads if len(quads) else None, morphs=morphs)
    print(f"Exported OBJ studio head -> {args.out} ({len(base_v)} verts, {len(tris)} tris, {len(morphs)} morphs)")


if __name__ == "__main__":
    main()
