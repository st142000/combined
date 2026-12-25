"""
Rigify / Mixamo / BVH 3D Motion Clip Importer, Retargeter & Player (`motion_clip.py`).

Pure NumPy/stdlib 60-bone 3D animation clip pipeline decoupled from `two_d`:
  - `MotionClip3D`: compact 60-bone local-quaternion clip container (`local_quats[F, 60, 4]`,
    `root_positions[F, 3]`, `pelvis_offsets[F, 3]`, optional `blendshapes` & `foot_contacts`)
    with smooth SLERP playback, `.json` / `.npz` I/O, and procedural baking (`from_procedural`).
  - Proportion-invariant cross-archetype retargeting (`sample_retargeted`) scaling root travel
    and pelvis bob by `target_leg_len / source_leg_length`, with optional floor-locked
    Reverse-Foot IK (`lock_feet_to_floor=True`) so clips authored on one build replay cleanly
    on `businessman`, `athlete`, `woman_leader`, and `child` with zero floor sinking.
  - Full pure-Python BVH parser (`parse_bvh`, `load_bvh`) supporting arbitrary Euler channel
    orders (`ZXY`, `XYZ`, `YXZ`, `ZYX`, `XZY`, `YZX`), Mixamo (`mixamorig:*`), Rigify (`DEF-*`),
    and generic humanoid naming, with automatic physical-side (`+X`/`-X`) alignment AND
    T-pose-to-A-pose rest-limb offset compensation (`retarget_world_deltas_to_clip`).
  - `from_rigify_dict`: direct loader for Blender Rigify `DEF-*` baked clips exported by
    `tools/export_rigify_clip.py` (with exact `SO(3)` Z-up to Y-up coordinate conversion).
"""

from dataclasses import dataclass, field
import json
import math
from pathlib import Path
import re
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple, Union

import numpy as np

from .ik import (
    ReverseFootTarget,
    compute_foot_contact_metrics,
    solve_reverse_foot_ik,
)
from .manifold import (
    BONE_INDEX,
    BONE_NAMES,
    BONE_PARENT_IDS,
    BONE_TOPO_ORDER,
    NUM_BONES,
    SkeletonRestPose,
)
from .pose import (
    SkeletonPose3D,
    evaluate_skeleton_pose_3d_world,
    normalize_quat,
    quat_conj,
    quat_mul,
    quat_rotate_vec,
    slerp_quat,
)


# Proper SO(3) conversion matrix from Blender Z-up (`+X` right, `-Y` forward, `+Z` up)
# to canonical Y-up (`+X` screen-right, `+Y` up, `+Z` forward): det(C) = +1 (zero mirror!)
BLENDER_TO_CANONICAL_MAT = np.array(
    [
        [1.0, 0.0, 0.0],
        [0.0, 0.0, 1.0],
        [0.0, -1.0, 0.0],
    ],
    dtype=np.float64,
)

# Canonical limb chains where source rest pose (e.g. T-pose arms) may differ from canonical A-pose
_LIMB_REST_OFFSET_BONES = frozenset({
    "upper_arm_L", "lower_arm_L", "hand_L",
    "upper_arm_R", "lower_arm_R", "hand_R",
    "thigh_L", "shin_L",
    "thigh_R", "shin_R",
})

# ------------------------------------------------------------------------------
# Standardized Bone Name Maps: Blender Rigify (`DEF-*`) & Mixamo (`mixamorig:*`)
# Note: These maps preserve nominal L/R labels (`DEF-*.L` -> `*_L`, `Left*` -> `*_L`).
# Physical side reconciliation (`+X` vs `-X`, since Blender/Mixamo put anatomical Left
# at `+X` while canonical puts screen-left `_L` at `-X`) is handled automatically during
# retargeting via `swap_lr` / rest-head X detection!
# ------------------------------------------------------------------------------
RIGIFY_TO_CANONICAL: Dict[str, str] = {
    "root": "root",
    "def-spine": "pelvis",
    "def-spine.001": "spine_lower",
    "def-spine.002": "spine_lower",
    "def-spine.003": "spine_chest",
    "def-spine.004": "neck",
    "def-spine.005": "neck",
    "def-spine.006": "head",
    # Arms & hands (Left)
    "def-shoulder.l": "clavicle_L",
    "def-upper_arm.l": "upper_arm_L",
    "def-upper_arm.l.001": "upper_arm_twist_L",
    "def-forearm.l": "lower_arm_L",
    "def-forearm.l.001": "forearm_twist_L",
    "def-hand.l": "hand_L",
    "def-palm.03.l": "metacarpal_ulnar_L",
    "def-palm.04.l": "metacarpal_ulnar_L",
    "def-thumb.01.l": "thumb_cmc_L",
    "def-thumb.02.l": "thumb_L",
    "def-thumb.03.l": "thumb_tip_L",
    "def-f_index.01.l": "index_L",
    "def-f_index.02.l": "index_pip_L",
    "def-f_index.03.l": "index_tip_L",
    "def-f_middle.01.l": "middle_L",
    "def-f_middle.02.l": "middle_pip_L",
    "def-f_middle.03.l": "middle_tip_L",
    "def-f_ring.01.l": "ring_L",
    "def-f_ring.02.l": "ring_pip_L",
    "def-f_ring.03.l": "ring_tip_L",
    "def-f_pinky.01.l": "pinky_L",
    "def-f_pinky.02.l": "pinky_pip_L",
    "def-f_pinky.03.l": "pinky_tip_L",
    # Arms & hands (Right)
    "def-shoulder.r": "clavicle_R",
    "def-upper_arm.r": "upper_arm_R",
    "def-upper_arm.r.001": "upper_arm_twist_R",
    "def-forearm.r": "lower_arm_R",
    "def-forearm.r.001": "forearm_twist_R",
    "def-hand.r": "hand_R",
    "def-palm.03.r": "metacarpal_ulnar_R",
    "def-palm.04.r": "metacarpal_ulnar_R",
    "def-thumb.01.r": "thumb_cmc_R",
    "def-thumb.02.r": "thumb_R",
    "def-thumb.03.r": "thumb_tip_R",
    "def-f_index.01.r": "index_R",
    "def-f_index.02.r": "index_pip_R",
    "def-f_index.03.r": "index_tip_R",
    "def-f_middle.01.r": "middle_R",
    "def-f_middle.02.r": "middle_pip_R",
    "def-f_middle.03.r": "middle_tip_R",
    "def-f_ring.01.r": "ring_R",
    "def-f_ring.02.r": "ring_pip_R",
    "def-f_ring.03.r": "ring_tip_R",
    "def-f_pinky.01.r": "pinky_R",
    "def-f_pinky.02.r": "pinky_pip_R",
    "def-f_pinky.03.r": "pinky_tip_R",
    # Legs & feet
    "def-thigh.l": "thigh_L",
    "def-thigh.l.001": "thigh_twist_L",
    "def-shin.l": "shin_L",
    "def-foot.l": "foot_L",
    "def-toe.l": "toe_L",
    "def-thigh.r": "thigh_R",
    "def-thigh.r.001": "thigh_twist_R",
    "def-shin.r": "shin_R",
    "def-foot.r": "foot_R",
    "def-toe.r": "toe_R",
}

MIXAMO_TO_CANONICAL: Dict[str, str] = {
    "root": "root",
    "hips": "pelvis",
    "pelvis": "pelvis",
    "spine": "spine_lower",
    "spine1": "spine_lower",
    "lowerback": "spine_lower",
    "spine2": "spine_chest",
    "chest": "spine_chest",
    "upperchest": "spine_chest",
    "neck": "neck",
    "neck1": "neck",
    "head": "head",
    # Left arm & hand
    "leftshoulder": "clavicle_L",
    "leftarm": "upper_arm_L",
    "leftupperarm": "upper_arm_L",
    "leftforearm": "lower_arm_L",
    "leftlowerarm": "lower_arm_L",
    "lefthand": "hand_L",
    "lefthandthumb1": "thumb_cmc_L",
    "lefthandthumb2": "thumb_L",
    "lefthandthumb3": "thumb_tip_L",
    "lefthandindex1": "index_L",
    "lefthandindex2": "index_pip_L",
    "lefthandindex3": "index_tip_L",
    "lefthandmiddle1": "middle_L",
    "lefthandmiddle2": "middle_pip_L",
    "lefthandmiddle3": "middle_tip_L",
    "lefthandring1": "ring_L",
    "lefthandring2": "ring_pip_L",
    "lefthandring3": "ring_tip_L",
    "lefthandpinky1": "pinky_L",
    "lefthandpinky2": "pinky_pip_L",
    "lefthandpinky3": "pinky_tip_L",
    # Right arm & hand
    "rightshoulder": "clavicle_R",
    "rightarm": "upper_arm_R",
    "rightupperarm": "upper_arm_R",
    "rightforearm": "lower_arm_R",
    "rightlowerarm": "lower_arm_R",
    "righthand": "hand_R",
    "righthandthumb1": "thumb_cmc_R",
    "righthandthumb2": "thumb_R",
    "righthandthumb3": "thumb_tip_R",
    "righthandindex1": "index_R",
    "righthandindex2": "index_pip_R",
    "righthandindex3": "index_tip_R",
    "righthandmiddle1": "middle_R",
    "righthandmiddle2": "middle_pip_R",
    "righthandmiddle3": "middle_tip_R",
    "righthandring1": "ring_R",
    "righthandring2": "ring_pip_R",
    "righthandring3": "ring_tip_R",
    "righthandpinky1": "pinky_R",
    "righthandpinky2": "pinky_pip_R",
    "righthandpinky3": "pinky_tip_R",
    # Legs & feet
    "leftupleg": "thigh_L",
    "leftthigh": "thigh_L",
    "leftleg": "shin_L",
    "leftshin": "shin_L",
    "leftcalf": "shin_L",
    "leftfoot": "foot_L",
    "lefttoebase": "toe_L",
    "lefttoe": "toe_L",
    "rightupleg": "thigh_R",
    "rightthigh": "thigh_R",
    "rightleg": "shin_R",
    "rightshin": "shin_R",
    "rightcalf": "shin_R",
    "rightfoot": "foot_R",
    "righttoebase": "toe_R",
    "righttoe": "toe_R",
}

_CANONICAL_LOWER_MAP: Dict[str, str] = {name.lower(): name for name in BONE_NAMES}


def _swap_bone_lr(bone_name: str) -> str:
    if bone_name.endswith("_L"):
        return bone_name[:-2] + "_R"
    if bone_name.endswith("_R"):
        return bone_name[:-2] + "_L"
    return bone_name


def resolve_canonical_bone_name(raw_name: str, *, swap_lr: bool = False) -> Optional[str]:
    """Resolves a Rigify, Mixamo, BVH, or canonical bone name to our 60-bone `BONE_NAMES` key."""
    s = str(raw_name).strip()
    if not s:
        return None
    if ":" in s:
        s = s.split(":")[-1]
    if "|" in s:
        s = s.split("|")[-1]
    low = s.lower()

    out: Optional[str] = None
    if low in _CANONICAL_LOWER_MAP:
        out = _CANONICAL_LOWER_MAP[low]
    elif low in RIGIFY_TO_CANONICAL:
        out = RIGIFY_TO_CANONICAL[low]
    else:
        compact = re.sub(r"[\s_\-\.]+", "", low)
        if compact in MIXAMO_TO_CANONICAL:
            out = MIXAMO_TO_CANONICAL[compact]

    if out is not None and swap_lr:
        out = _swap_bone_lr(out)
    return out


def _rotmat_to_quat(R: np.ndarray) -> np.ndarray:
    """Converts a 3x3 proper rotation matrix into unit `(w, x, y, z)` float32 quaternion."""
    m = np.asarray(R, dtype=np.float64)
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
    return normalize_quat(np.array([w, x, y, z], dtype=np.float32))


def _quat_to_rotmat(q: np.ndarray) -> np.ndarray:
    """Converts unit `(w, x, y, z)` quaternion into 3x3 float64 rotation matrix."""
    qn = normalize_quat(q).astype(np.float64)
    w, x, y, z = float(qn[0]), float(qn[1]), float(qn[2]), float(qn[3])
    return np.array(
        [
            [1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y - w * z), 2.0 * (x * z + w * y)],
            [2.0 * (x * y + w * z), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z - w * x)],
            [2.0 * (x * z - w * y), 2.0 * (y * z + w * x), 1.0 - 2.0 * (x * x + y * y)],
        ],
        dtype=np.float64,
    )


def _min_arc_quat(u_from: np.ndarray, u_to: np.ndarray) -> np.ndarray:
    """Shortest-arc unit quaternion rotating unit vector `u_from` onto `u_to`."""
    a = np.asarray(u_from, dtype=np.float64).reshape(3)
    b = np.asarray(u_to, dtype=np.float64).reshape(3)
    a /= max(1e-9, float(np.linalg.norm(a)))
    b /= max(1e-9, float(np.linalg.norm(b)))
    dot = float(np.clip(np.dot(a, b), -1.0, 1.0))
    if dot > 0.999999:
        return np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32)
    if dot < -0.999999:
        ortho = np.cross(a, np.array([0.0, 0.0, 1.0], dtype=np.float64))
        if float(np.linalg.norm(ortho)) < 1e-4:
            ortho = np.cross(a, np.array([0.0, 1.0, 0.0], dtype=np.float64))
        ortho /= max(1e-9, float(np.linalg.norm(ortho)))
        return np.array([0.0, ortho[0], ortho[1], ortho[2]], dtype=np.float32)
    c = np.cross(a, b)
    q = np.array([1.0 + dot, c[0], c[1], c[2]], dtype=np.float32)
    return normalize_quat(q)


def _axis_rotmat(axis: str, deg: float) -> np.ndarray:
    r = math.radians(float(deg))
    c, s = math.cos(r), math.sin(r)
    if axis == "X":
        return np.array([[1.0, 0.0, 0.0], [0.0, c, -s], [0.0, s, c]], dtype=np.float64)
    if axis == "Y":
        return np.array([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]], dtype=np.float64)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)


@dataclass
class MotionClip3D:
    """
    Reusable 60-bone 3D skeletal animation clip with proportion-invariant retargeting
    and floor-locked foot IK support.
    """

    name: str
    fps: float
    local_quats: np.ndarray  # (F, 60, 4) float32 unit (w, x, y, z)
    root_positions: np.ndarray  # (F, 3) float32
    pelvis_offsets: np.ndarray  # (F, 3) float32
    blendshapes: Dict[str, np.ndarray] = field(default_factory=dict)
    source_leg_length: float = 98.0
    source_rig: str = "canonical"
    foot_contacts: Optional[np.ndarray] = None  # (F, 2) float32 [L, R] in [0, 1]

    def __post_init__(self) -> None:
        self.fps = max(1e-3, float(self.fps))
        lq = np.asarray(self.local_quats, dtype=np.float32)
        if lq.ndim != 3 or lq.shape[1] != NUM_BONES or lq.shape[2] != 4:
            raise ValueError(f"local_quats must have shape (F, {NUM_BONES}, 4), got {lq.shape}")
        n_f = int(lq.shape[0])
        if n_f <= 0:
            raise ValueError("MotionClip3D requires at least 1 frame")
        self.local_quats = lq.copy()

        rp = np.asarray(self.root_positions, dtype=np.float32).reshape(n_f, 3)
        po = np.asarray(self.pelvis_offsets, dtype=np.float32).reshape(n_f, 3)
        self.root_positions = rp.copy()
        self.pelvis_offsets = po.copy()

        clean_bs: Dict[str, np.ndarray] = {}
        for k, v in self.blendshapes.items():
            arr = np.asarray(v, dtype=np.float32).reshape(n_f)
            clean_bs[str(k)] = arr.copy()
        self.blendshapes = clean_bs
        self.source_leg_length = max(1e-3, float(self.source_leg_length))

        if self.foot_contacts is not None:
            fc = np.asarray(self.foot_contacts, dtype=np.float32).reshape(n_f, 2)
            self.foot_contacts = np.clip(fc, 0.0, 1.0).copy()

    @property
    def num_frames(self) -> int:
        return int(self.local_quats.shape[0])

    @property
    def duration_s(self) -> float:
        return max(0.0, float(self.num_frames - 1) / self.fps)

    def _frame_indices_and_alpha(
        self, time_s: float, *, loop: bool = False, speed: float = 1.0,
    ) -> Tuple[int, int, float]:
        n_f = self.num_frames
        if n_f == 1:
            return 0, 0, 0.0
        t = float(time_s) * float(speed)
        dur = self.duration_s
        if loop and dur > 1e-6:
            t = t % dur
        else:
            t = max(0.0, min(dur, t))
        f_exact = t * self.fps
        i0 = int(math.floor(f_exact))
        if i0 >= n_f - 1:
            return n_f - 1, n_f - 1, 0.0
        i1 = i0 + 1
        alpha = max(0.0, min(1.0, f_exact - float(i0)))
        return i0, i1, alpha

    def sample(
        self,
        time_s: float,
        *,
        loop: bool = False,
        speed: float = 1.0,
    ) -> SkeletonPose3D:
        """Samples the clip at `time_s` using exact per-bone shortest-arc quaternion SLERP."""
        i0, i1, alpha = self._frame_indices_and_alpha(time_s, loop=loop, speed=speed)
        if i0 == i1 or alpha <= 1e-6:
            lq = self.local_quats[i0].copy()
            rpos = self.root_positions[i0].copy()
            poff = self.pelvis_offsets[i0].copy()
            bs = {k: float(v[i0]) for k, v in self.blendshapes.items()}
        elif alpha >= 1.0 - 1e-6:
            lq = self.local_quats[i1].copy()
            rpos = self.root_positions[i1].copy()
            poff = self.pelvis_offsets[i1].copy()
            bs = {k: float(v[i1]) for k, v in self.blendshapes.items()}
        else:
            lq = np.empty((NUM_BONES, 4), dtype=np.float32)
            for bi in range(NUM_BONES):
                lq[bi] = slerp_quat(self.local_quats[i0, bi], self.local_quats[i1, bi], alpha)
            rpos = ((1.0 - alpha) * self.root_positions[i0] + alpha * self.root_positions[i1]).astype(np.float32)
            poff = ((1.0 - alpha) * self.pelvis_offsets[i0] + alpha * self.pelvis_offsets[i1]).astype(np.float32)
            bs = {k: float((1.0 - alpha) * v[i0] + alpha * v[i1]) for k, v in self.blendshapes.items()}

        return SkeletonPose3D(
            root_pos=rpos,
            pelvis_offset=poff,
            local_quats=lq,
            blendshapes=bs,
        )

    def sample_contacts(
        self, time_s: float, *, loop: bool = False, speed: float = 1.0,
    ) -> Optional[Tuple[float, float]]:
        """Samples interpolated `[left_contact, right_contact]` weights if `foot_contacts` is present."""
        if self.foot_contacts is None:
            return None
        i0, i1, alpha = self._frame_indices_and_alpha(time_s, loop=loop, speed=speed)
        c = (1.0 - alpha) * self.foot_contacts[i0] + alpha * self.foot_contacts[i1]
        return float(c[0]), float(c[1])

    def detect_foot_contacts(
        self,
        rest: SkeletonRestPose,
        *,
        height_tol: Optional[float] = None,
        is_dress: bool = False,
    ) -> np.ndarray:
        """Automatically infers `(F, 2)` `[L, R]` floor-contact mask from FK sole heights."""
        fm = compute_foot_contact_metrics(rest, is_dress=is_dress)
        h_tol = (float(rest.leg_r) * 0.45) if height_tol is None else float(height_tol)
        n_f = self.num_frames
        contacts = np.zeros((n_f, 2), dtype=np.float32)
        b_fl, b_fr = BONE_INDEX["foot_L"], BONE_INDEX["foot_R"]
        for fi in range(n_f):
            p = SkeletonPose3D(
                root_pos=self.root_positions[fi],
                pelvis_offset=self.pelvis_offsets[fi],
                local_quats=self.local_quats[fi],
            )
            ph, _, _, _ = evaluate_skeleton_pose_3d_world(p, rest, auto_twist=False)
            for s_i, fb in enumerate((b_fl, b_fr)):
                sole_cur = float(ph[fb, 1]) - fm.ankle_height
                above = sole_cur - (fm.sole_y + float(self.root_positions[fi, 1]))
                if above <= h_tol:
                    contacts[fi, s_i] = max(0.0, min(1.0, 1.0 - max(0.0, above) / max(1e-4, h_tol)))
        self.foot_contacts = contacts
        return contacts

    def sample_retargeted(
        self,
        time_s: float,
        target_rest: SkeletonRestPose,
        *,
        loop: bool = False,
        speed: float = 1.0,
        lock_feet_to_floor: bool = False,
        floor_y: Optional[float] = None,
        is_dress: bool = False,
        contact_threshold: float = 0.35,
    ) -> SkeletonPose3D:
        """
        Retargets the clip at `time_s` onto `target_rest`:
          1. Preserves bone-space local quaternions across any limb proportion.
          2. Scales `root_pos` and `pelvis_offset` by `target_leg_len / source_leg_length`.
          3. When `lock_feet_to_floor=True`, grounds any planted foot cleanly onto `floor_y`
             via `solve_reverse_foot_ik` so adult clips never sink or float on `child`/`athlete`.
        """
        pose = self.sample(time_s, loop=loop, speed=speed)
        tgt_leg_len = float(target_rest.uleg_len + target_rest.lleg_len)
        scale = tgt_leg_len / max(1e-3, self.source_leg_length)
        pose.root_pos = (pose.root_pos * scale).astype(np.float32)
        pose.pelvis_offset = (pose.pelvis_offset * scale).astype(np.float32)

        if lock_feet_to_floor:
            fm = compute_foot_contact_metrics(target_rest, is_dress=is_dress)
            fy = fm.sole_y if floor_y is None else float(floor_y)
            ph, pq, _, _ = evaluate_skeleton_pose_3d_world(pose, target_rest, auto_twist=False)
            contacts = self.sample_contacts(time_s, loop=loop, speed=speed)

            for s_i, sfx in enumerate(("L", "R")):
                fb = BONE_INDEX[f"foot_{sfx}"]
                ank_w = ph[fb]
                sole_est_y = float(ank_w[1]) - fm.ankle_height
                if contacts is not None:
                    w_c = contacts[s_i]
                else:
                    above = sole_est_y - fy
                    tol = float(target_rest.leg_r) * 0.65
                    w_c = 1.0 if above <= 0.0 else max(0.0, 1.0 - above / max(1e-4, tol))
                if w_c >= contact_threshold or sole_est_y < fy:
                    f_fwd = quat_rotate_vec(pq[fb], np.array([0.0, 0.0, 1.0], dtype=np.float32))
                    yaw_deg = math.degrees(math.atan2(float(f_fwd[0]), float(f_fwd[2])))
                    horiz = math.hypot(float(f_fwd[0]), float(f_fwd[2]))
                    roll_deg = -math.degrees(math.atan2(float(f_fwd[1]), max(1e-5, horiz)))
                    floor_pt = np.array([float(ank_w[0]), fy, float(ank_w[2])], dtype=np.float32)
                    solve_reverse_foot_ik(
                        pose,
                        target_rest,
                        sfx,
                        ReverseFootTarget(
                            floor_pos=floor_pt,
                            yaw_deg=yaw_deg,
                            roll_deg=max(-25.0, min(35.0, roll_deg)),
                            weight=max(w_c, 1.0 if sole_est_y < fy else 0.0),
                        ),
                        is_dress=is_dress,
                    )
        return pose

    @classmethod
    def from_procedural(
        cls,
        rest: SkeletonRestPose,
        evaluator: Callable[[float], SkeletonPose3D],
        duration_s: float,
        *,
        fps: float = 30.0,
        name: str = "procedural_clip",
        detect_contacts: bool = True,
        is_dress: bool = False,
    ) -> "MotionClip3D":
        """Bakes any procedural pose function `t_sec -> SkeletonPose3D` into a `MotionClip3D`."""
        fps_f = max(1.0, float(fps))
        n_f = max(2, int(round(max(0.0, float(duration_s)) * fps_f)) + 1)
        lq = np.zeros((n_f, NUM_BONES, 4), dtype=np.float32)
        rp = np.zeros((n_f, 3), dtype=np.float32)
        po = np.zeros((n_f, 3), dtype=np.float32)
        bs_raw: Dict[str, List[float]] = {}

        for fi in range(n_f):
            t_s = float(fi) / fps_f
            p = evaluator(t_s)
            lq[fi] = p.local_quats
            rp[fi] = p.root_pos
            po[fi] = p.pelvis_offset
            for bk, bv in p.blendshapes.items():
                if bk not in bs_raw:
                    bs_raw[bk] = [0.0] * fi
                bs_raw[bk].append(float(bv))
            for bk in list(bs_raw.keys()):
                if len(bs_raw[bk]) <= fi:
                    bs_raw[bk].append(0.0)

        clip = cls(
            name=name,
            fps=fps_f,
            local_quats=lq,
            root_positions=rp,
            pelvis_offsets=po,
            blendshapes={k: np.asarray(v, dtype=np.float32) for k, v in bs_raw.items()},
            source_leg_length=float(rest.uleg_len + rest.lleg_len),
            source_rig="procedural",
        )
        if detect_contacts:
            clip.detect_foot_contacts(rest, is_dress=is_dress)
        return clip

    # ── Serialization (.json & .npz) ──────────────────────────────────────────

    def to_dict(self) -> Dict[str, Any]:
        """Serializes clip to a JSON-compatible dictionary."""
        out: Dict[str, Any] = {
            "schema": "motion_clip_3d_v1",
            "name": self.name,
            "fps": float(self.fps),
            "source_leg_length": float(self.source_leg_length),
            "source_rig": str(self.source_rig),
            "bone_names": list(BONE_NAMES),
            "root_positions": self.root_positions.tolist(),
            "pelvis_offsets": self.pelvis_offsets.tolist(),
            "local_quats": self.local_quats.tolist(),
            "blendshapes": {k: v.tolist() for k, v in self.blendshapes.items()},
        }
        if self.foot_contacts is not None:
            out["foot_contacts"] = self.foot_contacts.tolist()
        return out

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "MotionClip3D":
        """Deserializes a `MotionClip3D` from a dictionary created by `to_dict()`."""
        if str(data.get("schema", "")).startswith("rigify_bake"):
            return cls.from_rigify_dict(data)
        lq = np.asarray(data["local_quats"], dtype=np.float32)
        rp = np.asarray(data["root_positions"], dtype=np.float32)
        po = np.asarray(data.get("pelvis_offsets", np.zeros_like(rp)), dtype=np.float32)
        bs = {
            str(k): np.asarray(v, dtype=np.float32)
            for k, v in (data.get("blendshapes") or {}).items()
        }
        fc = data.get("foot_contacts")
        return cls(
            name=str(data.get("name", "clip")),
            fps=float(data.get("fps", 30.0)),
            local_quats=lq,
            root_positions=rp,
            pelvis_offsets=po,
            blendshapes=bs,
            source_leg_length=float(data.get("source_leg_length", 98.0)),
            source_rig=str(data.get("source_rig", "canonical")),
            foot_contacts=np.asarray(fc, dtype=np.float32) if fc is not None else None,
        )

    @classmethod
    def from_rigify_dict(
        cls,
        data: Mapping[str, Any],
        target_rest: Optional[SkeletonRestPose] = None,
        *,
        swap_lr: Optional[bool] = None,
    ) -> "MotionClip3D":
        """
        Loads a Blender Rigify `DEF-*` baked clip (exported by `tools/export_rigify_clip.py`)
        and converts it into a canonical 60-bone `MotionClip3D`.
        """
        fps = float(data.get("fps", 30.0))
        name = str(data.get("name", "rigify_clip"))
        coord_sys = str(data.get("coordinate_system", "canonical_y_up")).lower()
        c_mat = BLENDER_TO_CANONICAL_MAT if "blender" in coord_sys else np.eye(3, dtype=np.float64)

        rest_heads_raw: Mapping[str, Any] = data.get("rest_heads") or {}
        rest_quats_raw: Mapping[str, Any] = data.get("rest_world_quats") or {}
        frames_quats_raw: Mapping[str, Any] = data.get("frames_world_quats") or {}

        r_pos_raw = np.asarray(data.get("root_positions", [[0.0, 0.0, 0.0]]), dtype=np.float64)
        n_f = int(r_pos_raw.shape[0])
        p_off_raw = np.asarray(data.get("pelvis_offsets", np.zeros((n_f, 3))), dtype=np.float64)

        root_positions = (r_pos_raw @ c_mat.T).astype(np.float32)
        pelvis_offsets = (p_off_raw @ c_mat.T).astype(np.float32)

        if swap_lr is None:
            swap_lr = False
            for k_l in ("DEF-thigh.L", "DEF-upper_arm.L", "def-thigh.l", "def-upper_arm.l"):
                if k_l in rest_heads_raw:
                    h_can = c_mat @ np.asarray(rest_heads_raw[k_l], dtype=np.float64).reshape(3)
                    if h_can[0] > 0.0:
                        swap_lr = True
                    break

        src_world_deltas: Dict[str, np.ndarray] = {}
        src_rest_dirs_can: Dict[str, np.ndarray] = {}

        rest_heads_can: Dict[str, np.ndarray] = {}
        for raw_bn, pt in rest_heads_raw.items():
            cb = resolve_canonical_bone_name(raw_bn, swap_lr=bool(swap_lr))
            if cb is not None and cb not in rest_heads_can:
                rest_heads_can[cb] = c_mat @ np.asarray(pt, dtype=np.float64).reshape(3)

        _child_hint = {
            "upper_arm_L": "lower_arm_L", "lower_arm_L": "hand_L",
            "upper_arm_R": "lower_arm_R", "lower_arm_R": "hand_R",
            "thigh_L": "shin_L", "shin_L": "foot_L",
            "thigh_R": "shin_R", "shin_R": "foot_R",
        }
        for cb, ch_b in _child_hint.items():
            if cb in rest_heads_can and ch_b in rest_heads_can:
                dv = rest_heads_can[ch_b] - rest_heads_can[cb]
                dn = float(np.linalg.norm(dv))
                if dn > 1e-5:
                    src_rest_dirs_can[cb] = dv / dn

        for raw_bn, q_seq in frames_quats_raw.items():
            cb = resolve_canonical_bone_name(raw_bn, swap_lr=bool(swap_lr))
            if cb is None or cb in src_world_deltas:
                continue
            q_arr = np.asarray(q_seq, dtype=np.float32).reshape(n_f, 4)
            q_r0 = (
                normalize_quat(np.asarray(rest_quats_raw[raw_bn], dtype=np.float32))
                if raw_bn in rest_quats_raw
                else np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32)
            )
            r0_mat = _quat_to_rotmat(q_r0)
            deltas = np.empty((n_f, 4), dtype=np.float32)
            for fi in range(n_f):
                rf_mat = _quat_to_rotmat(q_arr[fi])
                r_delta_src = rf_mat @ r0_mat.T
                r_delta_can = c_mat @ r_delta_src @ c_mat.T
                deltas[fi] = _rotmat_to_quat(r_delta_can)
            src_world_deltas[cb] = deltas

        src_leg = float(data.get("source_leg_length", 0.0))
        if src_leg <= 1e-4:
            if "thigh_L" in rest_heads_can and "shin_L" in rest_heads_can and "foot_L" in rest_heads_can:
                src_leg = float(
                    np.linalg.norm(rest_heads_can["shin_L"] - rest_heads_can["thigh_L"])
                    + np.linalg.norm(rest_heads_can["foot_L"] - rest_heads_can["shin_L"])
                )
            else:
                src_leg = 98.0

        bs = {
            str(k): np.asarray(v, dtype=np.float32).reshape(n_f)
            for k, v in (data.get("blendshapes") or {}).items()
        }
        return retarget_world_deltas_to_clip(
            name=name,
            fps=fps,
            world_deltas=src_world_deltas,
            root_positions=root_positions,
            pelvis_offsets=pelvis_offsets,
            source_leg_length=src_leg,
            source_rig="rigify",
            source_rest_dirs_can=src_rest_dirs_can,
            target_rest=target_rest,
            blendshapes=bs,
        )

    def save_json(self, path: Union[str, Path]) -> Path:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(self.to_dict(), indent=2), encoding="utf-8")
        return p

    @classmethod
    def load_json(cls, path: Union[str, Path]) -> "MotionClip3D":
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls.from_dict(data)

    def save_npz(self, path: Union[str, Path]) -> Path:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        arrays: Dict[str, Any] = {
            "meta_json": np.array(json.dumps({
                "schema": "motion_clip_3d_v1",
                "name": self.name,
                "fps": float(self.fps),
                "source_leg_length": float(self.source_leg_length),
                "source_rig": str(self.source_rig),
                "blendshape_keys": sorted(self.blendshapes.keys()),
                "has_foot_contacts": self.foot_contacts is not None,
            })),
            "local_quats": self.local_quats.astype(np.float32),
            "root_positions": self.root_positions.astype(np.float32),
            "pelvis_offsets": self.pelvis_offsets.astype(np.float32),
        }
        if self.foot_contacts is not None:
            arrays["foot_contacts"] = self.foot_contacts.astype(np.float32)
        for bk, bv in self.blendshapes.items():
            arrays[f"bs__{bk}"] = bv.astype(np.float32)
        np.savez_compressed(str(p), **arrays)
        return p

    @classmethod
    def load_npz(cls, path: Union[str, Path]) -> "MotionClip3D":
        with np.load(str(path), allow_pickle=False) as npz:
            meta = json.loads(str(npz["meta_json"].item()))
            bs = {
                bk: npz[f"bs__{bk}"].astype(np.float32)
                for bk in meta.get("blendshape_keys", [])
                if f"bs__{bk}" in npz
            }
            fc = npz["foot_contacts"].astype(np.float32) if "foot_contacts" in npz else None
            return cls(
                name=str(meta.get("name", Path(path).stem)),
                fps=float(meta.get("fps", 30.0)),
                local_quats=npz["local_quats"].astype(np.float32),
                root_positions=npz["root_positions"].astype(np.float32),
                pelvis_offsets=npz["pelvis_offsets"].astype(np.float32),
                blendshapes=bs,
                source_leg_length=float(meta.get("source_leg_length", 98.0)),
                source_rig=str(meta.get("source_rig", "canonical")),
                foot_contacts=fc,
            )

    def save(self, path: Union[str, Path]) -> Path:
        p = Path(path)
        if p.suffix.lower() == ".json":
            return self.save_json(p)
        return self.save_npz(p)

    @classmethod
    def load(
        cls,
        path: Union[str, Path],
        *,
        target_rest: Optional[SkeletonRestPose] = None,
    ) -> "MotionClip3D":
        p = Path(path)
        ext = p.suffix.lower()
        if ext == ".bvh":
            return load_bvh(p, target_rest=target_rest)
        if ext == ".json":
            return cls.load_json(p)
        return cls.load_npz(p)


def retarget_world_deltas_to_clip(
    *,
    name: str,
    fps: float,
    world_deltas: Mapping[str, np.ndarray],
    root_positions: np.ndarray,
    pelvis_offsets: np.ndarray,
    source_leg_length: float,
    source_rig: str = "external",
    source_rest_dirs_can: Optional[Mapping[str, np.ndarray]] = None,
    target_rest: Optional[SkeletonRestPose] = None,
    blendshapes: Optional[Mapping[str, np.ndarray]] = None,
) -> MotionClip3D:
    """
    Converts canonical-space world delta quaternions `{bone_name: (F, 4)}` into a valid
    60-bone local-quaternion `MotionClip3D`, automatically compensating for T-pose vs A-pose
    rest limb offsets when `source_rest_dirs_can` and `target_rest` are supplied!
    """
    n_f = int(root_positions.shape[0])
    q_rest_off: Dict[int, np.ndarray] = {}
    if source_rest_dirs_can is not None and target_rest is not None:
        for bname, u_src in source_rest_dirs_can.items():
            if bname not in _LIMB_REST_OFFSET_BONES or bname not in BONE_INDEX:
                continue
            bi = BONE_INDEX[bname]
            u_dst = target_rest.bone_dirs[bi]
            q_off = _min_arc_quat(u_dst, u_src)
            ang = 2.0 * math.acos(min(1.0, abs(float(q_off[0]))))
            if ang > math.radians(1.5):
                q_rest_off[bi] = q_off

    world_q = np.zeros((n_f, NUM_BONES, 4), dtype=np.float32)
    world_q[:, :, 0] = 1.0
    local_q = np.zeros((n_f, NUM_BONES, 4), dtype=np.float32)
    local_q[:, :, 0] = 1.0

    for bi in BONE_TOPO_ORDER:
        bname = BONE_NAMES[bi]
        pi = BONE_PARENT_IDS[bi]
        if bname in world_deltas:
            wd = world_deltas[bname]
            if bi in q_rest_off:
                qo = q_rest_off[bi]
                for fi in range(n_f):
                    world_q[fi, bi] = normalize_quat(quat_mul(wd[fi], qo))
            else:
                world_q[:, bi] = wd
        elif pi >= 0:
            world_q[:, bi] = world_q[:, pi]

        if pi < 0:
            local_q[:, bi] = world_q[:, bi]
        else:
            for fi in range(n_f):
                local_q[fi, bi] = normalize_quat(quat_mul(quat_conj(world_q[fi, pi]), world_q[fi, bi]))

    return MotionClip3D(
        name=name,
        fps=fps,
        local_quats=local_q,
        root_positions=root_positions,
        pelvis_offsets=pelvis_offsets,
        blendshapes=dict(blendshapes or {}),
        source_leg_length=source_leg_length,
        source_rig=source_rig,
    )


# ==============================================================================
# Pure-Python BVH Parser & Mathematical Retargeter (`parse_bvh`, `load_bvh`)
# ==============================================================================
@dataclass
class _BVHJoint:
    name: str
    parent: int
    offset: np.ndarray
    channels: List[str]
    channel_start: int
    children: List[int] = field(default_factory=list)
    end_site: Optional[np.ndarray] = None


def _parse_bvh_raw(text: str) -> Tuple[List[_BVHJoint], np.ndarray, float]:
    """Parses BVH text into `(joints, motion_frames[F, C], fps)`."""
    tokens = text.replace("\r\n", "\n").replace("\r", "\n").splitlines()
    joints: List[_BVHJoint] = []
    stack: List[int] = []
    in_end_site = False
    total_channels = 0
    motion_idx = -1

    for line_no, raw in enumerate(tokens):
        line = raw.strip()
        if not line:
            continue
        if line.upper() == "MOTION":
            motion_idx = line_no + 1
            break
        parts = line.split()
        head = parts[0].upper()
        if head in ("ROOT", "JOINT"):
            jname = line[len(parts[0]):].strip()
            par = stack[-1] if stack else -1
            ji = len(joints)
            j = _BVHJoint(name=jname, parent=par, offset=np.zeros(3, dtype=np.float64), channels=[], channel_start=total_channels)
            joints.append(j)
            if par >= 0:
                joints[par].children.append(ji)
            stack.append(ji)
        elif head == "END" and len(parts) >= 2 and parts[1].upper() == "SITE":
            in_end_site = True
        elif head == "OFFSET":
            vals = np.array([float(parts[1]), float(parts[2]), float(parts[3])], dtype=np.float64)
            if in_end_site:
                joints[stack[-1]].end_site = vals
            elif stack:
                joints[stack[-1]].offset = vals
        elif head == "CHANNELS":
            cnt = int(parts[1])
            ch = parts[2:2 + cnt]
            joints[stack[-1]].channels = ch
            joints[stack[-1]].channel_start = total_channels
            total_channels += cnt
        elif head == "}":
            if in_end_site:
                in_end_site = False
            elif stack:
                stack.pop()

    if motion_idx < 0 or not joints:
        raise ValueError("Invalid BVH file: missing HIERARCHY or MOTION section")

    n_frames = 0
    frame_time = 1.0 / 30.0
    frame_rows: List[List[float]] = []
    for raw in tokens[motion_idx:]:
        line = raw.strip()
        if not line:
            continue
        low = line.lower()
        if low.startswith("frames:"):
            n_frames = int(line.split(":", 1)[1].strip())
        elif low.startswith("frame time:"):
            frame_time = max(1e-5, float(line.split(":", 1)[1].strip()))
        else:
            row = [float(x) for x in line.split()]
            if len(row) >= total_channels:
                frame_rows.append(row[:total_channels])

    if not frame_rows:
        raise ValueError("Invalid BVH file: no motion frames found")
    if n_frames > 0 and len(frame_rows) > n_frames:
        frame_rows = frame_rows[:n_frames]

    fps = 1.0 / frame_time
    return joints, np.asarray(frame_rows, dtype=np.float64), fps


def parse_bvh(
    bvh_text: str,
    *,
    name: str = "bvh_clip",
    target_rest: Optional[SkeletonRestPose] = None,
    swap_lr: Optional[bool] = None,
    source_up: str = "Y",
) -> MotionClip3D:
    """
    Parses a BVH string and retargets it mathematically onto our 60-bone `MotionClip3D`.

    Features:
      - Exact arbitrary-order Euler channel evaluation (`Xrotation`, `Yrotation`, `Zrotation`).
      - Automatic Mixamo (`mixamorig:*`), Rigify (`DEF-*`), and standard BVH bone resolution.
      - Automatic physical `+X`/`-X` side reconciliation so viewer-left/right matches 1:1.
      - Automatic T-pose -> canonical A-pose arm rest-offset compensation when `target_rest` is given.
    """
    joints, frames, fps = _parse_bvh_raw(bvh_text)
    n_j = len(joints)
    n_f = int(frames.shape[0])
    c_mat = BLENDER_TO_CANONICAL_MAT if str(source_up).upper() == "Z" else np.eye(3, dtype=np.float64)

    rest_pos_src = np.zeros((n_j, 3), dtype=np.float64)
    for ji, j in enumerate(joints):
        if j.parent >= 0:
            rest_pos_src[ji] = rest_pos_src[j.parent] + j.offset
        else:
            rest_pos_src[ji] = j.offset
    rest_pos_can = rest_pos_src @ c_mat.T

    if swap_lr is None:
        swap_lr = False
        for ji, j in enumerate(joints):
            cand = resolve_canonical_bone_name(j.name, swap_lr=False)
            if cand in ("thigh_L", "upper_arm_L") and abs(rest_pos_can[ji, 0]) > 1e-4:
                if rest_pos_can[ji, 0] > 0.0:
                    swap_lr = True
                break

    bvh_to_can: Dict[int, str] = {}
    can_to_bvh: Dict[str, int] = {}
    for ji, j in enumerate(joints):
        cb = resolve_canonical_bone_name(j.name, swap_lr=bool(swap_lr))
        if cb is not None and cb not in can_to_bvh:
            bvh_to_can[ji] = cb
            can_to_bvh[cb] = ji

    src_rest_dirs_can: Dict[str, np.ndarray] = {}
    for cb, ji in can_to_bvh.items():
        j = joints[ji]
        vec_c: Optional[np.ndarray] = None
        if j.children:
            ch_i = j.children[0]
            for ci in j.children:
                if ci in bvh_to_can:
                    ch_i = ci
                    break
            vec_c = rest_pos_can[ch_i] - rest_pos_can[ji]
        elif j.end_site is not None:
            vec_c = c_mat @ j.end_site
        if vec_c is not None and float(np.linalg.norm(vec_c)) > 1e-5:
            src_rest_dirs_can[cb] = vec_c / float(np.linalg.norm(vec_c))

    src_leg = 0.0
    if "thigh_L" in can_to_bvh and "shin_L" in can_to_bvh and "foot_L" in can_to_bvh:
        src_leg = float(
            np.linalg.norm(rest_pos_can[can_to_bvh["shin_L"]] - rest_pos_can[can_to_bvh["thigh_L"]])
            + np.linalg.norm(rest_pos_can[can_to_bvh["foot_L"]] - rest_pos_can[can_to_bvh["shin_L"]])
        )
    elif "thigh_R" in can_to_bvh and "shin_R" in can_to_bvh and "foot_R" in can_to_bvh:
        src_leg = float(
            np.linalg.norm(rest_pos_can[can_to_bvh["shin_R"]] - rest_pos_can[can_to_bvh["thigh_R"]])
            + np.linalg.norm(rest_pos_can[can_to_bvh["foot_R"]] - rest_pos_can[can_to_bvh["shin_R"]])
        )
    if src_leg <= 1e-3:
        y_span = float(rest_pos_can[:, 1].max() - rest_pos_can[:, 1].min())
        src_leg = max(1.0, y_span * 0.50)

    world_deltas: Dict[str, np.ndarray] = {cb: np.zeros((n_f, 4), dtype=np.float32) for cb in can_to_bvh}
    hip_j = can_to_bvh.get("pelvis", 0)
    hip_pos_can = np.zeros((n_f, 3), dtype=np.float64)

    for fi in range(n_f):
        row = frames[fi]
        w_mats: List[np.ndarray] = [np.eye(3, dtype=np.float64) for _ in range(n_j)]
        w_pos: List[np.ndarray] = [np.zeros(3, dtype=np.float64) for _ in range(n_j)]

        for ji, j in enumerate(joints):
            pos_loc = j.offset.copy()
            r_loc = np.eye(3, dtype=np.float64)
            c0 = j.channel_start
            for ci, cname in enumerate(j.channels):
                val = float(row[c0 + ci])
                cu = cname.upper()
                if cu == "XPOSITION":
                    pos_loc[0] = val
                elif cu == "YPOSITION":
                    pos_loc[1] = val
                elif cu == "ZPOSITION":
                    pos_loc[2] = val
                elif cu == "XROTATION":
                    r_loc = r_loc @ _axis_rotmat("X", val)
                elif cu == "YROTATION":
                    r_loc = r_loc @ _axis_rotmat("Y", val)
                elif cu == "ZROTATION":
                    r_loc = r_loc @ _axis_rotmat("Z", val)

            if j.parent < 0:
                w_mats[ji] = r_loc
                w_pos[ji] = pos_loc
            else:
                w_mats[ji] = w_mats[j.parent] @ r_loc
                w_pos[ji] = w_pos[j.parent] + w_mats[j.parent] @ pos_loc

            if ji == hip_j:
                hip_pos_can[fi] = c_mat @ w_pos[ji]
            if ji in bvh_to_can:
                cb = bvh_to_can[ji]
                r_can = c_mat @ w_mats[ji] @ c_mat.T
                world_deltas[cb][fi] = _rotmat_to_quat(r_can)

    hip_delta = hip_pos_can - hip_pos_can[0:1]
    root_positions = np.zeros((n_f, 3), dtype=np.float32)
    pelvis_offsets = np.zeros((n_f, 3), dtype=np.float32)
    root_positions[:, 0] = hip_delta[:, 0].astype(np.float32)
    root_positions[:, 2] = hip_delta[:, 2].astype(np.float32)
    pelvis_offsets[:, 1] = hip_delta[:, 1].astype(np.float32)

    return retarget_world_deltas_to_clip(
        name=name,
        fps=fps,
        world_deltas=world_deltas,
        root_positions=root_positions,
        pelvis_offsets=pelvis_offsets,
        source_leg_length=src_leg,
        source_rig="bvh",
        source_rest_dirs_can=src_rest_dirs_can,
        target_rest=target_rest,
    )


def load_bvh(
    path: Union[str, Path],
    *,
    target_rest: Optional[SkeletonRestPose] = None,
    swap_lr: Optional[bool] = None,
    source_up: str = "Y",
) -> MotionClip3D:
    """Loads and retargets a `.bvh` motion capture file into a canonical 60-bone `MotionClip3D`."""
    p = Path(path)
    return parse_bvh(
        p.read_text(encoding="utf-8", errors="ignore"),
        name=p.stem,
        target_rest=target_rest,
        swap_lr=swap_lr,
        source_up=source_up,
    )


__all__ = [
    "BLENDER_TO_CANONICAL_MAT",
    "MIXAMO_TO_CANONICAL",
    "MotionClip3D",
    "RIGIFY_TO_CANONICAL",
    "load_bvh",
    "parse_bvh",
    "resolve_canonical_bone_name",
    "retarget_world_deltas_to_clip",
]
