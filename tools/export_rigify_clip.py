"""
Offline Blender Rigify (`DEF-*`) Action -> `MotionClip3D` Exporter (`tools/export_rigify_clip.py`).

Run headless inside Blender to bake any Rigify character action (with optional ARKit/viseme
shape keys) into a compact `.json` clip ready for `MotionClip3D.load(...)`:

    blender -b my_rigify_scene.blend --python tools/export_rigify_clip.py -- \
        --armature rig --output walk_rigify.json --fps 30 --start 1 --end 60

Zero runtime dependency on Blender (`bpy`) in the main Python engine: pure-Python helper
functions (`build_rigify_bake_payload`, `rotmat_3x3_to_quat_wxyz`) can also be imported
and unit-tested outside Blender.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import sys
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np


# Standard Rigify deformation bone names exported by default
RIGIFY_DEF_BONES: Tuple[str, ...] = (
    "root",
    "DEF-spine",
    "DEF-spine.001",
    "DEF-spine.002",
    "DEF-spine.003",
    "DEF-spine.004",
    "DEF-spine.005",
    "DEF-spine.006",
    "DEF-shoulder.L",
    "DEF-upper_arm.L",
    "DEF-upper_arm.L.001",
    "DEF-forearm.L",
    "DEF-forearm.L.001",
    "DEF-hand.L",
    "DEF-palm.03.L",
    "DEF-thumb.01.L",
    "DEF-thumb.02.L",
    "DEF-thumb.03.L",
    "DEF-f_index.01.L",
    "DEF-f_index.02.L",
    "DEF-f_index.03.L",
    "DEF-f_middle.01.L",
    "DEF-f_middle.02.L",
    "DEF-f_middle.03.L",
    "DEF-f_ring.01.L",
    "DEF-f_ring.02.L",
    "DEF-f_ring.03.L",
    "DEF-f_pinky.01.L",
    "DEF-f_pinky.02.L",
    "DEF-f_pinky.03.L",
    "DEF-shoulder.R",
    "DEF-upper_arm.R",
    "DEF-upper_arm.R.001",
    "DEF-forearm.R",
    "DEF-forearm.R.001",
    "DEF-hand.R",
    "DEF-palm.03.R",
    "DEF-thumb.01.R",
    "DEF-thumb.02.R",
    "DEF-thumb.03.R",
    "DEF-f_index.01.R",
    "DEF-f_index.02.R",
    "DEF-f_index.03.R",
    "DEF-f_middle.01.R",
    "DEF-f_middle.02.R",
    "DEF-f_middle.03.R",
    "DEF-f_ring.01.R",
    "DEF-f_ring.02.R",
    "DEF-f_ring.03.R",
    "DEF-f_pinky.01.R",
    "DEF-f_pinky.02.R",
    "DEF-f_pinky.03.R",
    "DEF-thigh.L",
    "DEF-thigh.L.001",
    "DEF-shin.L",
    "DEF-foot.L",
    "DEF-toe.L",
    "DEF-thigh.R",
    "DEF-thigh.R.001",
    "DEF-shin.R",
    "DEF-foot.R",
    "DEF-toe.R",
)


def rotmat_3x3_to_quat_wxyz(mat: Sequence[Sequence[float]]) -> List[float]:
    """Converts a 3x3 proper rotation matrix into unit `[w, x, y, z]` list."""
    m = np.asarray(mat, dtype=np.float64)[:3, :3]
    tr = float(m[0, 0] + m[1, 1] + m[2, 2])
    if tr > 0.0:
        s = math.sqrt(tr + 1.0) * 2.0
        w = 0.25 * s
        x = (m[2, 1] - m[1, 2]) / s
        y = (m[0, 2] - m[2, 0]) / s
        z = (m[1, 0] - m[0, 1]) / s
    elif m[0, 0] > m[1, 1] and m[0, 0] > m[2, 2]:
        s = math.sqrt(max(1e-12, 1.0 + m[0, 0] - m[1, 1] - m[2, 2])) * 2.0
        w = (m[2, 1] - m[1, 2]) / s
        x = 0.25 * s
        y = (m[0, 1] + m[1, 0]) / s
        z = (m[0, 2] + m[2, 0]) / s
    elif m[1, 1] > m[2, 2]:
        s = math.sqrt(max(1e-12, 1.0 + m[1, 1] - m[0, 0] - m[2, 2])) * 2.0
        w = (m[0, 2] - m[2, 0]) / s
        x = (m[0, 1] + m[1, 0]) / s
        y = 0.25 * s
        z = (m[1, 2] + m[2, 1]) / s
    else:
        s = math.sqrt(max(1e-12, 1.0 + m[2, 2] - m[0, 0] - m[1, 1])) * 2.0
        w = (m[1, 0] - m[0, 1]) / s
        x = (m[0, 2] + m[2, 0]) / s
        y = (m[1, 2] + m[2, 1]) / s
        z = 0.25 * s
    q = np.array([w, x, y, z], dtype=np.float64)
    n = float(np.linalg.norm(q))
    if n < 1e-8:
        return [1.0, 0.0, 0.0, 0.0]
    q /= n
    return [float(q[0]), float(q[1]), float(q[2]), float(q[3])]


def build_rigify_bake_payload(
    *,
    name: str,
    fps: float,
    rest_heads: Mapping[str, Sequence[float]],
    rest_world_quats: Mapping[str, Sequence[float]],
    frames_world_quats: Mapping[str, Sequence[Sequence[float]]],
    root_positions: Sequence[Sequence[float]],
    pelvis_offsets: Optional[Sequence[Sequence[float]]] = None,
    blendshapes: Optional[Mapping[str, Sequence[float]]] = None,
    coordinate_system: str = "blender_z_up",
) -> Dict[str, Any]:
    """Assembles a JSON-serializable `rigify_bake_v1` payload consumable by `MotionClip3D.from_rigify_dict`."""
    r_pos = np.asarray(root_positions, dtype=np.float64)
    n_f = int(r_pos.shape[0])
    p_off = (
        np.asarray(pelvis_offsets, dtype=np.float64).reshape(n_f, 3)
        if pelvis_offsets is not None
        else np.zeros((n_f, 3), dtype=np.float64)
    )

    src_leg = 0.0
    if "DEF-thigh.L" in rest_heads and "DEF-shin.L" in rest_heads and "DEF-foot.L" in rest_heads:
        t_p = np.asarray(rest_heads["DEF-thigh.L"], dtype=np.float64)
        s_p = np.asarray(rest_heads["DEF-shin.L"], dtype=np.float64)
        f_p = np.asarray(rest_heads["DEF-foot.L"], dtype=np.float64)
        src_leg = float(np.linalg.norm(s_p - t_p) + np.linalg.norm(f_p - s_p))

    return {
        "schema": "rigify_bake_v1",
        "name": str(name),
        "fps": float(fps),
        "coordinate_system": str(coordinate_system),
        "source_leg_length": float(src_leg if src_leg > 1e-4 else 1.0),
        "rest_heads": {k: [float(v[0]), float(v[1]), float(v[2])] for k, v in rest_heads.items()},
        "rest_world_quats": {k: [float(v[0]), float(v[1]), float(v[2]), float(v[3])] for k, v in rest_world_quats.items()},
        "frames_world_quats": {
            k: [[float(q[0]), float(q[1]), float(q[2]), float(q[3])] for q in seq]
            for k, seq in frames_world_quats.items()
        },
        "root_positions": r_pos.tolist(),
        "pelvis_offsets": p_off.tolist(),
        "blendshapes": {str(k): [float(x) for x in v] for k, v in (blendshapes or {}).items()},
    }


def export_rigify_action_in_blender(
    armature_name: str,
    output_path: str,
    *,
    frame_start: Optional[int] = None,
    frame_end: Optional[int] = None,
    fps: Optional[float] = None,
    shape_key_mesh: Optional[str] = None,
) -> Path:
    """Samples a Rigify armature inside Blender (`bpy`) and writes a `rigify_bake_v1` JSON file."""
    import bpy  # type: ignore[import-not-found]

    scene = bpy.context.scene
    arm_obj = bpy.data.objects.get(armature_name)
    if arm_obj is None or arm_obj.type != "ARMATURE":
        raise ValueError(f"Armature object not found in Blender scene: {armature_name!r}")

    f0 = int(scene.frame_start if frame_start is None else frame_start)
    f1 = int(scene.frame_end if frame_end is None else frame_end)
    out_fps = float((scene.render.fps / max(1e-4, scene.render.fps_base)) if fps is None else fps)

    present_bones = [bn for bn in RIGIFY_DEF_BONES if bn in arm_obj.pose.bones]
    rest_heads: Dict[str, List[float]] = {}
    rest_world_quats: Dict[str, List[float]] = {}
    arm_mw = arm_obj.matrix_world
    for bn in present_bones:
        db = arm_obj.data.bones[bn]
        m_rest = arm_mw @ db.matrix_local
        rest_heads[bn] = [float(m_rest.translation[0]), float(m_rest.translation[1]), float(m_rest.translation[2])]
        rest_world_quats[bn] = rotmat_3x3_to_quat_wxyz(m_rest.to_3x3().normalized())

    frames_quats: Dict[str, List[List[float]]] = {bn: [] for bn in present_bones}
    root_positions: List[List[float]] = []
    pelvis_offsets: List[List[float]] = []

    sk_obj = bpy.data.objects.get(shape_key_mesh) if shape_key_mesh else None
    sk_blocks = (
        [kb for kb in sk_obj.data.shape_keys.key_blocks if kb.name != "Basis"]
        if (sk_obj is not None and getattr(sk_obj.data, "shape_keys", None) is not None)
        else []
    )
    blendshapes: Dict[str, List[float]] = {kb.name: [] for kb in sk_blocks}

    r_rest = np.asarray(rest_heads.get("root", [0.0, 0.0, 0.0]), dtype=np.float64)
    p_rest = np.asarray(rest_heads.get("DEF-spine", [0.0, 0.0, 0.0]), dtype=np.float64)

    for fr in range(f0, f1 + 1):
        scene.frame_set(fr)
        bpy.context.view_layer.update()
        mw = arm_obj.matrix_world

        r_cur = r_rest.copy()
        if "root" in arm_obj.pose.bones:
            mr = mw @ arm_obj.pose.bones["root"].matrix
            r_cur = np.array([float(mr.translation[0]), float(mr.translation[1]), float(mr.translation[2])], dtype=np.float64)
        p_cur = p_rest.copy()
        if "DEF-spine" in arm_obj.pose.bones:
            mp = mw @ arm_obj.pose.bones["DEF-spine"].matrix
            p_cur = np.array([float(mp.translation[0]), float(mp.translation[1]), float(mp.translation[2])], dtype=np.float64)

        root_delta = r_cur - r_rest
        pel_delta = (p_cur - p_rest) - root_delta
        root_positions.append(root_delta.tolist())
        pelvis_offsets.append(pel_delta.tolist())

        for bn in present_bones:
            pb = arm_obj.pose.bones[bn]
            m_pose = mw @ pb.matrix
            frames_quats[bn].append(rotmat_3x3_to_quat_wxyz(m_pose.to_3x3().normalized()))

        for kb in sk_blocks:
            blendshapes[kb.name].append(float(kb.value))

    payload = build_rigify_bake_payload(
        name=Path(output_path).stem,
        fps=out_fps,
        rest_heads=rest_heads,
        rest_world_quats=rest_world_quats,
        frames_world_quats=frames_quats,
        root_positions=root_positions,
        pelvis_offsets=pelvis_offsets,
        blendshapes=blendshapes,
        coordinate_system="blender_z_up",
    )
    out_p = Path(output_path)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return out_p


def _parse_cli_args(argv: Sequence[str]) -> argparse.Namespace:
    if "--" in argv:
        argv = argv[argv.index("--") + 1:]
    parser = argparse.ArgumentParser(description="Export Blender Rigify DEF-* action to MotionClip3D JSON.")
    parser.add_argument("--armature", default="rig", help="Name of the Rigify Armature object.")
    parser.add_argument("--output", required=True, help="Destination .json file path.")
    parser.add_argument("--start", type=int, default=None, help="Start frame (default: scene.frame_start).")
    parser.add_argument("--end", type=int, default=None, help="End frame (default: scene.frame_end).")
    parser.add_argument("--fps", type=float, default=None, help="Override export FPS.")
    parser.add_argument("--shape-mesh", default=None, help="Optional head mesh name for facial shape keys.")
    return parser.parse_args(list(argv))


if __name__ == "__main__":
    args = _parse_cli_args(sys.argv[1:])
    out_file = export_rigify_action_in_blender(
        args.armature,
        args.output,
        frame_start=args.start,
        frame_end=args.end,
        fps=args.fps,
        shape_key_mesh=args.shape_mesh,
    )
    print(f"Exported Rigify clip -> {out_file}")
