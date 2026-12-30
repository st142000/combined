"""
Standalone Procedural 3D Character (`engine.characters.three_d.character`).

Fully decoupled from legacy 2D `PuppetCharacter` (`engine.characters.two_d`),
providing the clean entry point for 60-bone 3D locomotion, 3D IK, Rigify/Mixamo
motion clip playback, layered garments, studio 3D heads, and 3D hair.
"""

from dataclasses import dataclass, replace
from typing import Any, Mapping, Optional, Sequence, Tuple

import math

import numpy as np

from ..config import CharacterConfig
from ..presets import CharacterPresets
from ..types import Expression
from .anatomy_tissue import TissueDynamicsState
from .body import BareBodyData, build_bare_anatomical_body, compute_body_skin_normals, deform_bare_body_3d
from .cloth_solver import deform_layered_garment_3d
from .garment import GarmentShellData, build_garment_shell
from .hair import Hair3DData, build_anatomical_hair_3d, deform_hair_3d
from .head import (
    Head3DData,
    build_anatomical_head_3d,
    deform_head_3d,
    deform_head_3d_ears,
    deform_head_3d_eye_accessories,
)
from .legs import ConnectedLegsData, build_connected_legs, deform_connected_legs
from .nails import Nails3DData, build_nails_3d, deform_nails_3d
from .ik import (
    ReverseFootTarget,
    solve_arm_ik_3d,
    solve_head_aim_3d,
    solve_leg_ik_3d,
    solve_reverse_foot_ik,
    solve_two_bone_ik_3d,
)
from .locomotion import (
    WalkCycleConfig,
    evaluate_crouch_pose,
    evaluate_idle_pose_3d,
    evaluate_sit_pose,
    evaluate_turn_in_place,
    evaluate_walk_cycle,
)
from .manifold import BONE_INDEX, SkeletonRestPose
from .motion_clip import MotionClip3D
from .pose import (
    SkeletonPose3D,
    evaluate_skeleton_pose_3d_world,
    extract_pose_3d_from_rig,
)
from .skinning import compute_normals_numba


@dataclass
class DeformedCharacter3D:
    """Complete single-frame deformed 3D character state sharing one 60-bone skeletal pass."""

    posed_heads: np.ndarray
    posed_quats: np.ndarray
    dq_r: np.ndarray
    dq_d: np.ndarray
    body_verts: np.ndarray
    body_norms: np.ndarray
    legs_verts: np.ndarray
    legs_norms: np.ndarray
    garment_verts: Optional[np.ndarray] = None
    garment_norms: Optional[np.ndarray] = None
    head_skin_verts: Optional[np.ndarray] = None
    head_skin_norms: Optional[np.ndarray] = None
    head_ear_verts: Optional[np.ndarray] = None
    head_ear_norms: Optional[np.ndarray] = None
    head_eye_verts: Optional[np.ndarray] = None
    head_eye_norms: Optional[np.ndarray] = None
    head_eye_colors: Optional[np.ndarray] = None
    head_eyelid_verts: Optional[np.ndarray] = None
    head_eyelid_norms: Optional[np.ndarray] = None
    head_eyelash_verts: Optional[np.ndarray] = None
    head_eyelash_norms: Optional[np.ndarray] = None
    head_eye_wet_verts: Optional[np.ndarray] = None
    head_eye_wet_norms: Optional[np.ndarray] = None
    head_brow_verts: Optional[np.ndarray] = None
    head_brow_norms: Optional[np.ndarray] = None
    head_mouth_verts: Optional[np.ndarray] = None
    head_mouth_norms: Optional[np.ndarray] = None
    hair_cap_verts: Optional[np.ndarray] = None
    hair_cap_norms: Optional[np.ndarray] = None
    hair_cards_verts: Optional[np.ndarray] = None
    hair_cards_norms: Optional[np.ndarray] = None
    nails_verts: Optional[np.ndarray] = None
    nails_norms: Optional[np.ndarray] = None


class Character3D:
    """
    Standalone 60-bone procedural 3D character decoupled from `engine.characters.two_d`.

    Owns one canonical `SkeletonPose3D` driving unified single-pass DQS deformation
    across the welded bare body+head, connected trousers+shoes, layered garments,
    studio 3D eyes/ears/brows/mouth, and 3D hair.
    """

    _is_character_3d: bool = True

    def __init__(
        self,
        config: Optional[CharacterConfig] = None,
        *,
        scale_factor: float = 100.0,
        subdiv_levels: int = 2,
        include_garment: bool = True,
        include_hair: bool = True,
        bare_body: bool = False,
        pose: Optional[SkeletonPose3D] = None,
    ) -> None:
        base_cfg = config if config is not None else CharacterPresets.businessman()
        self.config: CharacterConfig = replace(base_cfg, head_3d=True)
        self.scale_factor: float = float(scale_factor)
        self.subdiv_levels: int = int(subdiv_levels)
        self.bare_body: bool = bool(bare_body)
        self.include_garment: bool = False if self.bare_body else bool(include_garment)
        self.include_hair: bool = bool(include_hair)

        self.pose: SkeletonPose3D = pose.copy() if pose is not None else SkeletonPose3D.identity()
        self.expression: Expression = (
            self.pose.expression if isinstance(self.pose.expression, Expression) else Expression.NEUTRAL
        )
        self._gaze_offset: Tuple[float, float] = (
            float(self.pose.gaze_offset[0]),
            float(self.pose.gaze_offset[1]),
        )
        self._talk_gaze_offset: Tuple[float, float] = (0.0, 0.0)
        self._expr_gaze: Tuple[float, float] = (0.0, 0.0)

        self._body: Optional[BareBodyData] = None
        self._head: Optional[Head3DData] = None
        self._hair: Optional[Hair3DData] = None
        self._legs: Optional[ConnectedLegsData] = None
        self._garment: Optional[GarmentShellData] = None
        self._studio_renderer: Optional[Any] = None
        self._body_tissue_dyn: TissueDynamicsState = TissueDynamicsState()
        self._legs_tissue_dyn: TissueDynamicsState = TissueDynamicsState()

    @classmethod
    def from_preset(
        cls,
        preset_name: str,
        *,
        scale_factor: float = 100.0,
        subdiv_levels: int = 2,
        include_garment: bool = True,
        include_hair: bool = True,
        bare_body: bool = False,
    ) -> "Character3D":
        """Constructs a `Character3D` directly from any `CharacterPresets` factory name."""
        factory = getattr(CharacterPresets, str(preset_name), None)
        if not callable(factory):
            raise ValueError(f"Unknown CharacterPresets factory: {preset_name!r}")
        return cls(
            factory(),
            scale_factor=scale_factor,
            subdiv_levels=subdiv_levels,
            include_garment=include_garment,
            include_hair=include_hair,
            bare_body=bare_body,
        )

    def build_assets(self) -> "Character3D":
        """Builds all procedural 3D character meshes (welded full bare body OR torso+legs+garment)."""
        want_welded_legs = bool(self.bare_body)
        if self._body is None or bool(getattr(self._body, "has_welded_legs", False)) != want_welded_legs:
            self._body = build_bare_anatomical_body(
                self.config, scale_factor=self.scale_factor, subdiv_levels=self.subdiv_levels,
                include_legs=want_welded_legs,
            )
            self._head = None
            self._hair = None
            self._garment = None
        if self._head is None:
            self._head = build_anatomical_head_3d(
                self._body, self.config, subdiv_levels=max(1, min(2, self.subdiv_levels)),
            )
        if (not want_welded_legs) and (self._legs is None or bool(getattr(self._legs, "bare_mode", False)) != bool(self.bare_body)):
            self._legs = build_connected_legs(
                self.config, scale_factor=self.scale_factor, subdiv_levels=self.subdiv_levels,
                bare_mode=bool(self.bare_body),
            )
        if self.include_hair and self._hair is None:
            self._hair = build_anatomical_hair_3d(
                self._head, self._body.mesh.rest_pose, self.config,
            )
        if self.include_garment and self._garment is None:
            self._garment = build_garment_shell(
                self._body, self.config, subdiv_levels=self.subdiv_levels,
            )
        return self

    @property
    def body(self) -> BareBodyData:
        if self._body is None:
            self.build_assets()
        assert self._body is not None
        return self._body

    @property
    def head(self) -> Head3DData:
        if self._head is None:
            self.build_assets()
        assert self._head is not None
        return self._head

    @property
    def legs(self) -> ConnectedLegsData:
        if self._legs is None or bool(getattr(self._legs, "bare_mode", False)) != bool(self.bare_body):
            self._legs = build_connected_legs(
                self.config, scale_factor=self.scale_factor, subdiv_levels=self.subdiv_levels,
                bare_mode=bool(self.bare_body),
            )
        assert self._legs is not None
        return self._legs

    @property
    def hair(self) -> Optional[Hair3DData]:
        if self.include_hair and self._hair is None:
            self.build_assets()
        return self._hair

    @property
    def garment(self) -> Optional[GarmentShellData]:
        if self.include_garment and self._garment is None:
            self.build_assets()
        return self._garment

    @property
    def rest_pose(self) -> SkeletonRestPose:
        return self.body.mesh.rest_pose

    # ── Ergonomic 3D Locomotion & Articulation API ────────────────────────────

    def set_bare_body(self, enabled: bool) -> "Character3D":
        """Toggles unified welded full-body bare manifold mode (head -> torso -> pelvis -> legs -> bare feet)."""
        flag = bool(enabled)
        if self.bare_body == flag and (not flag or not self.include_garment):
            return self
        self.bare_body = flag
        if flag:
            self.include_garment = False
        self._body = None
        self._head = None
        self._hair = None
        self._garment = None
        self._legs = None
        self._body_tissue_dyn.reset()
        self._legs_tissue_dyn.reset()
        self.release_gpu()
        return self

    def reset_dynamics(self) -> "Character3D":
        """Clears stateful soft-tissue inertia & velocity buffers cleanly."""
        self._body_tissue_dyn.reset()
        self._legs_tissue_dyn.reset()
        return self

    def reset_pose(self) -> "Character3D":
        self.pose.reset()
        self.expression = Expression.NEUTRAL
        self._gaze_offset = (0.0, 0.0)
        self.reset_dynamics()
        return self

    def set_root_position(self, x: float = 0.0, y: float = 0.0, z: float = 0.0) -> "Character3D":
        """Sets world floor locomotion position `(x, y, z)` of the `root` bone."""
        self.pose.root_pos = np.array([float(x), float(y), float(z)], dtype=np.float32)
        return self

    def set_root_yaw(self, yaw_deg: float) -> "Character3D":
        """Sets world heading yaw around `+Y` on the `root` bone (degrees)."""
        self.pose.set_bone_axis_angle("root", (0.0, 1.0, 0.0), float(yaw_deg))
        return self

    def set_pelvis_offset(self, x: float = 0.0, y: float = 0.0, z: float = 0.0) -> "Character3D":
        """Sets local pelvis translation relative to `root` (e.g., walk bob, crouch/sit drop)."""
        self.pose.pelvis_offset = np.array([float(x), float(y), float(z)], dtype=np.float32)
        return self

    def set_breath(self, breath: float = 0.0) -> "Character3D":
        """Sets anatomical ribcage respiration phase `breath in [-1.0, +1.0]` (`0.0` = rest)."""
        self.pose.breath = float(max(-1.0, min(1.0, float(breath))))
        return self

    def set_bone_quat(self, bone: Any, q: Sequence[float]) -> "Character3D":
        self.pose.set_bone_quat(bone, q)
        return self

    def set_bone_axis_angle(self, bone: Any, axis: Sequence[float], angle_deg: float) -> "Character3D":
        self.pose.set_bone_axis_angle(bone, axis, angle_deg)
        return self

    def set_bone_euler(
        self, bone: Any, rx_deg: float = 0.0, ry_deg: float = 0.0, rz_deg: float = 0.0,
    ) -> "Character3D":
        self.pose.set_bone_euler(bone, rx_deg=rx_deg, ry_deg=ry_deg, rz_deg=rz_deg)
        return self

    def set_expression(self, expression: Expression) -> "Character3D":
        self.expression = expression
        self.pose.expression = expression
        return self

    def set_gaze(self, gx: float = 0.0, gy: float = 0.0) -> "Character3D":
        """Sets screen-space gaze offset (`+gx` = right, `+gy` = down) and clears explicit angular override."""
        self._gaze_offset = (float(gx), float(gy))
        self.pose.gaze_offset = self._gaze_offset
        self.pose.eye_yaw_L = 0.0
        self.pose.eye_pitch_L = 0.0
        self.pose.eye_yaw_R = 0.0
        self.pose.eye_pitch_R = 0.0
        return self

    def set_gaze_angles(
        self,
        yaw_deg: float = 0.0,
        pitch_deg: float = 0.0,
        *,
        vergence_deg: float = 0.0,
    ) -> "Character3D":
        """
        Directly aims both 3D eyeballs via right-handed anatomical angles (degrees):
          - `+yaw_deg` = look toward `+X` (right), `-yaw_deg` = look toward `-X` (left)
          - `+pitch_deg` = look UP (`+Y`), `-pitch_deg` = look DOWN (`-Y`)
          - `vergence_deg > 0` converges left & right eyes symmetrically inward toward a near point.
        """
        max_y = math.radians(32.0)
        min_p, max_p = math.radians(-22.0), math.radians(25.0)
        y_rad = math.radians(float(yaw_deg))
        p_rad = max(min_p, min(max_p, math.radians(float(pitch_deg))))
        v_half = math.radians(0.5 * max(0.0, min(20.0, float(vergence_deg))))
        self.pose.eye_yaw_L = max(-max_y, min(max_y, y_rad + v_half))
        self.pose.eye_yaw_R = max(-max_y, min(max_y, y_rad - v_half))
        self.pose.eye_pitch_L = p_rad
        self.pose.eye_pitch_R = p_rad
        self._gaze_offset = (0.0, 0.0)
        self.pose.gaze_offset = (0.0, 0.0)
        return self

    def look_at(
        self,
        target_world: Sequence[float],
        *,
        weight: float = 1.0,
    ) -> "Character3D":
        """
        Aims left and right eyeballs independently at a 3D world-space point `(x, y, z)`,
        computing exact physical binocular convergence (vergence) in the live posed head frame!
        """
        if self.head is None:
            return self
        w = max(0.0, min(1.0, float(weight)))
        tgt = np.asarray(target_world, dtype=np.float64).reshape(3)
        posed_h, _, _, posed_q = evaluate_skeleton_pose_3d_world(self.pose, self.rest_pose)
        b_h = BONE_INDEX["head"]
        p_h = posed_h[b_h].astype(np.float64)
        q_h = posed_q[b_h].astype(np.float32)
        h0 = self.head.head_rest_anchor.astype(np.float64)

        q_inv = np.array([q_h[0], -q_h[1], -q_h[2], -q_h[3]], dtype=np.float32)
        rel_w = (tgt - p_h).astype(np.float32)
        t_v = 2.0 * np.cross(q_inv[1:4], rel_w)
        p_head = h0 + (rel_w + q_inv[0] * t_v + np.cross(q_inv[1:4], t_v)).astype(np.float64)

        max_y = math.radians(32.0)
        min_p, max_p = math.radians(-22.0), math.radians(25.0)
        ang_out = []
        for ctr_e in (self.head.eye_center_l, self.head.eye_center_r):
            d_vec = p_head - ctr_e.astype(np.float64)
            dn = float(np.linalg.norm(d_vec))
            if dn < 1e-4:
                ang_out.append((0.0, 0.0))
                continue
            d_vec /= dn
            yaw_i = math.atan2(float(d_vec[0]), max(1e-4, float(d_vec[2])))
            pitch_i = math.asin(max(-0.98, min(0.98, float(d_vec[1]))))
            ang_out.append((max(-max_y, min(max_y, yaw_i)) * w, max(min_p, min(max_p, pitch_i)) * w))

        (self.pose.eye_yaw_L, self.pose.eye_pitch_L), (self.pose.eye_yaw_R, self.pose.eye_pitch_R) = ang_out
        self._gaze_offset = (0.0, 0.0)
        self.pose.gaze_offset = (0.0, 0.0)
        return self

    def set_blendshape(self, name: str, value: float) -> "Character3D":
        self.pose.blendshapes[str(name)] = float(value)
        return self

    def set_facial_blendshapes(self, weights: Mapping[str, float]) -> "Character3D":
        """Updates multiple facial blendshape weights in `self.pose.blendshapes`."""
        for k, v in weights.items():
            self.pose.blendshapes[str(k)] = float(v)
        return self

    def clear_facial_blendshapes(self) -> "Character3D":
        """Clears all facial blendshapes & talk-state overrides back to neutral."""
        self.pose.blendshapes.clear()
        return self

    def apply_expression_preset(
        self,
        name: str,
        *,
        include_head_attitude: bool = True,
        strength: float = 1.0,
    ) -> "Character3D":
        """
        Applies a Phase 66 reference-calibrated 3D FACS expression preset by name
        (e.g., `"happy"`, `"laughing"`, `"thinking"`, `"skeptical"`, `"winking"`, or `"01_neutral"`..`"16_winking"`),
        optionally coupling natural subtle neck/head attitude and eye gaze!
        """
        from .facial import EXPRESSION_HEAD_ATTITUDE_3D, EXPRESSION_PRESETS_3D

        key = str(name or "neutral").strip().lower()
        weights = EXPRESSION_PRESETS_3D.get(key)
        if weights is None:
            raise KeyError(f"Unknown 3D expression preset: {name!r}")
        s = max(0.0, min(1.2, float(strength)))
        self.pose.blendshapes.clear()
        self.expression = Expression.NEUTRAL
        self.pose.expression = Expression.NEUTRAL
        for k, v in weights.items():
            self.pose.blendshapes[str(k)] = float(v) * s
        if include_head_attitude:
            hp, hy, hr, gy, gp = EXPRESSION_HEAD_ATTITUDE_3D.get(key, (0.0, 0.0, 0.0, 0.0, 0.0))
            if max(abs(hp), abs(hy), abs(hr)) > 1e-4:
                self.set_bone_euler("neck", rx_deg=hp * 0.35 * s, ry_deg=hy * 0.35 * s, rz_deg=hr * 0.35 * s)
                self.set_bone_euler("head", rx_deg=hp * 0.65 * s, ry_deg=hy * 0.65 * s, rz_deg=hr * 0.65 * s)
            if max(abs(gy), abs(gp)) > 1e-4:
                self.set_gaze_angles(gy * s, gp * s)
            else:
                self.set_gaze_angles(0.0, 0.0)
        return self

    def set_blink(
        self,
        amount: float = 1.0,
        *,
        left: Optional[float] = None,
        right: Optional[float] = None,
    ) -> "Character3D":
        """Sets symmetric blink (`amount`) or independent left/right winking."""
        bl = float(amount if left is None else left)
        br = float(amount if right is None else right)
        self.pose.blendshapes.pop("blink", None)
        self.pose.blendshapes["blink_L"] = max(0.0, min(1.0, bl))
        self.pose.blendshapes["blink_R"] = max(0.0, min(1.0, br))
        return self

    def set_squint(
        self,
        amount: float = 0.5,
        *,
        left: Optional[float] = None,
        right: Optional[float] = None,
    ) -> "Character3D":
        """Sets symmetric or independent left/right eye squint."""
        sl = float(amount if left is None else left)
        sr = float(amount if right is None else right)
        self.pose.blendshapes.pop("squint", None)
        self.pose.blendshapes["squint_L"] = max(0.0, min(1.0, sl))
        self.pose.blendshapes["squint_R"] = max(0.0, min(1.0, sr))
        return self

    def set_viseme(
        self,
        viseme: str = "X",
        weight: float = 1.0,
        *,
        blend_to: Optional[str] = None,
        blend: float = 0.0,
    ) -> "Character3D":
        """Sets active Rhubarb/SpeechSync viseme (`A`..`H`, `X`) with optional crossfade to `blend_to`."""
        for k in list(self.pose.blendshapes.keys()):
            if k.lower().startswith("viseme_"):
                del self.pose.blendshapes[k]
        w = max(0.0, min(1.0, float(weight)))
        va = str(viseme or "X").upper()
        if blend_to is not None:
            b = max(0.0, min(1.0, float(blend)))
            vb = str(blend_to).upper()
            self.pose.blendshapes[f"viseme_{va}"] = w * (1.0 - b)
            self.pose.blendshapes[f"viseme_{vb}"] = max(self.pose.blendshapes.get(f"viseme_{vb}", 0.0), w * b)
        else:
            self.pose.blendshapes[f"viseme_{va}"] = w
        return self

    def set_talk_state(
        self,
        openness: Optional[float] = 0.0,
        width: float = 1.0,
        blink: float = 0.0,
        lip_tuck: float = 0.0,
        smile: Optional[float] = None,
        viseme_from: Optional[str] = None,
        viseme_to: Optional[str] = None,
        viseme_blend: float = 0.0,
    ) -> "Character3D":
        """SpeechSync-compatible talk-state setter writing directly into `SkeletonPose3D.blendshapes`."""
        self.set_blink(blink)
        if openness is None:
            self.pose.blendshapes.pop("jaw_open", None)
        else:
            self.pose.blendshapes["jaw_open"] = max(0.0, min(1.0, float(openness)))
        self.pose.blendshapes["lip_tuck"] = max(0.0, min(1.0, float(lip_tuck)))
        mw = float(width)
        self.pose.blendshapes["mouth_wide"] = max(0.0, min(1.0, (mw - 1.0) / 0.30)) if mw > 1.0 else 0.0
        self.pose.blendshapes["mouth_pucker"] = max(0.0, min(1.0, (1.0 - mw) / 0.30)) if mw < 1.0 else 0.0
        if smile is not None:
            sf = float(smile)
            self.pose.blendshapes["mouth_smile"] = max(0.0, min(1.0, sf))
            self.pose.blendshapes["mouth_frown"] = max(0.0, min(1.0, -sf))
        if viseme_from is not None or viseme_to is not None:
            self.set_viseme(
                viseme_from or "X",
                weight=1.0,
                blend_to=viseme_to,
                blend=viseme_blend,
            )
        return self

    def apply_pose(self, pose: SkeletonPose3D) -> "Character3D":
        """Replaces the active pose with a copy of `pose`."""
        self.pose = pose.copy()
        self._gaze_offset = (float(self.pose.gaze_offset[0]), float(self.pose.gaze_offset[1]))
        if isinstance(self.pose.expression, Expression):
            self.expression = self.pose.expression
        return self

    def blend_to(self, target_pose: SkeletonPose3D, alpha: float) -> "Character3D":
        """SLERP-blends the active pose toward `target_pose` by `alpha in [0, 1]`."""
        return self.apply_pose(self.pose.slerp(target_pose, alpha))

    def copy_pose_from_rig(self, legacy_rig: Any) -> "Character3D":
        """Imports a pose from a legacy `PuppetCharacter` into `self.pose`."""
        return self.apply_pose(extract_pose_3d_from_rig(legacy_rig, self.rest_pose))

    def evaluate_skeleton(
        self, *, auto_twist: bool = True,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Evaluates `(posed_heads, posed_quats, dq_r, dq_d)` for the current 60-bone pose."""
        return evaluate_skeleton_pose_3d_world(self.pose, self.rest_pose, auto_twist=auto_twist)

    def get_bone_world_position(self, bone: Any) -> np.ndarray:
        """Returns the world-space 3D pivot position of `bone` in the current pose."""
        bi = self.pose._resolve_bone_index(bone)
        posed_heads, _, _, _ = self.evaluate_skeleton()
        return posed_heads[bi].copy()

    def get_bone_world_quat(self, bone: Any) -> np.ndarray:
        """Returns the world-space orientation quaternion `(w, x, y, z)` of `bone`."""
        bi = self.pose._resolve_bone_index(bone)
        _, posed_quats, _, _ = self.evaluate_skeleton()
        return posed_quats[bi].copy()

    # ── Phase 40: 3D Pole-Vector IK, Reverse-Foot Roll & Full-Body Locomotion ─

    def _is_dress_shoe(self) -> bool:
        from ..types import ShirtStyle
        return getattr(self.config, "shirt_style", ShirtStyle.T_SHIRT) in (
            ShirtStyle.SUIT, ShirtStyle.DRESS_SHIRT,
        )

    def solve_two_bone_ik(
        self,
        upper_bone: str,
        lower_bone: str,
        end_bone: str,
        target_world: Sequence[float],
        *,
        pole_world: Optional[Sequence[float]] = None,
        rest_pole_dir: Sequence[float] = (0.0, 0.0, 1.0),
        soft_ratio: float = 0.996,
        weight: float = 1.0,
    ) -> "Character3D":
        """Solves 3D analytic two-bone IK directly onto `self.pose`."""
        solve_two_bone_ik_3d(
            self.pose, self.rest_pose, upper_bone, lower_bone, end_bone, target_world,
            pole_world=pole_world, rest_pole_dir=rest_pole_dir, soft_ratio=soft_ratio, weight=weight,
        )
        return self

    def solve_leg_ik(
        self,
        side: str,
        ankle_world: Sequence[float],
        *,
        pole_world: Optional[Sequence[float]] = None,
        soft_ratio: float = 0.996,
        weight: float = 1.0,
    ) -> "Character3D":
        """Solves 3D two-bone leg IK (`thigh -> shin -> foot`) onto `self.pose`."""
        solve_leg_ik_3d(
            self.pose, self.rest_pose, side, ankle_world,
            pole_world=pole_world, soft_ratio=soft_ratio, weight=weight,
        )
        return self

    def solve_arm_ik(
        self,
        side: str,
        wrist_world: Sequence[float],
        *,
        pole_world: Optional[Sequence[float]] = None,
        soft_ratio: float = 0.994,
        weight: float = 1.0,
    ) -> "Character3D":
        """Solves 3D two-bone arm IK (`upper_arm -> lower_arm -> hand`) onto `self.pose`."""
        solve_arm_ik_3d(
            self.pose, self.rest_pose, side, wrist_world,
            pole_world=pole_world, soft_ratio=soft_ratio, weight=weight,
        )
        return self

    def solve_foot_ik(
        self,
        side: str,
        target: ReverseFootTarget,
        *,
        soft_ratio: float = 0.996,
    ) -> "Character3D":
        """Solves Rigify-style reverse-foot floor-locked IK (`heel -> ball -> toe -> bank`)."""
        solve_reverse_foot_ik(
            self.pose, self.rest_pose, side, target,
            is_dress=self._is_dress_shoe(), soft_ratio=soft_ratio,
        )
        return self

    def look_at_3d(
        self,
        target_world: Sequence[float],
        *,
        weight: float = 1.0,
    ) -> "Character3D":
        """Orients `spine_chest`, `neck`, and `head` naturally toward a 3D world target."""
        solve_head_aim_3d(self.pose, self.rest_pose, target_world, weight=weight)
        return self

    def pose_idle_3d(
        self,
        phase: float = 0.0,
        *,
        floor_y: Optional[float] = None,
        start_pos: Sequence[float] = (0.0, 0.0, 0.0),
        heading_deg: float = 0.0,
    ) -> "Character3D":
        """Applies a floor-locked grounded breathing standing pose."""
        return self.apply_pose(
            evaluate_idle_pose_3d(
                self.rest_pose, phase=phase, floor_y=floor_y,
                start_pos=start_pos, heading_deg=heading_deg, is_dress=self._is_dress_shoe(),
            )
        )

    def pose_walk(
        self,
        phase: float,
        config: Optional[WalkCycleConfig] = None,
    ) -> "Character3D":
        """Applies a floor-locked bipedal walk (or run) cycle pose at `phase`."""
        return self.apply_pose(
            evaluate_walk_cycle(self.rest_pose, phase, config=config, is_dress=self._is_dress_shoe())
        )

    def pose_run(
        self,
        phase: float,
        *,
        heading_deg: float = 0.0,
        apply_root_motion: bool = True,
        start_pos: Tuple[float, float, float] = (0.0, 0.0, 0.0),
    ) -> "Character3D":
        """Applies a floor-locked bipedal running cycle pose at `phase`."""
        return self.pose_walk(
            phase,
            WalkCycleConfig(
                gait="run",
                heading_deg=heading_deg,
                apply_root_motion=apply_root_motion,
                start_pos=start_pos,
            ),
        )

    def pose_sit(
        self,
        seat_height: Optional[float] = None,
        progress: float = 1.0,
        *,
        floor_y: Optional[float] = None,
        start_pos: Sequence[float] = (0.0, 0.0, 0.0),
        heading_deg: float = 0.0,
        hands_on_lap: bool = True,
    ) -> "Character3D":
        """Applies a floor-locked stand-to-sit pose (`progress in [0, 1]`)."""
        return self.apply_pose(
            evaluate_sit_pose(
                self.rest_pose, seat_height=seat_height, progress=progress,
                floor_y=floor_y, start_pos=start_pos, heading_deg=heading_deg,
                hands_on_lap=hands_on_lap, is_dress=self._is_dress_shoe(),
            )
        )

    def pose_crouch(
        self,
        depth: float = 0.45,
        *,
        floor_y: Optional[float] = None,
        start_pos: Sequence[float] = (0.0, 0.0, 0.0),
        heading_deg: float = 0.0,
    ) -> "Character3D":
        """Applies a floor-locked athletic crouch pose (`depth in [0, 1]`)."""
        return self.apply_pose(
            evaluate_crouch_pose(
                self.rest_pose, depth=depth, floor_y=floor_y,
                start_pos=start_pos, heading_deg=heading_deg, is_dress=self._is_dress_shoe(),
            )
        )

    def pose_turn_in_place(
        self,
        progress: float,
        angle_deg: float = 90.0,
        *,
        floor_y: Optional[float] = None,
        start_pos: Sequence[float] = (0.0, 0.0, 0.0),
        start_heading_deg: float = 0.0,
    ) -> "Character3D":
        """Applies a two-step pivot turn-in-place pose (`progress in [0, 1]`)."""
        return self.apply_pose(
            evaluate_turn_in_place(
                self.rest_pose, progress=progress, angle_deg=angle_deg,
                floor_y=floor_y, start_pos=start_pos, start_heading_deg=start_heading_deg,
                is_dress=self._is_dress_shoe(),
            )
        )

    # ── Phase 41: MotionClip3D Playback & Procedural Baking ───────────────────

    def play_clip(
        self,
        clip: MotionClip3D,
        time_s: float,
        *,
        loop: bool = False,
        speed: float = 1.0,
        retarget: bool = True,
        lock_feet_to_floor: bool = False,
        floor_y: Optional[float] = None,
    ) -> "Character3D":
        """Samples a `MotionClip3D` (Rigify/Mixamo/BVH/baked) onto `self.pose`."""
        if retarget or lock_feet_to_floor:
            sampled = clip.sample_retargeted(
                time_s,
                self.rest_pose,
                loop=loop,
                speed=speed,
                lock_feet_to_floor=lock_feet_to_floor,
                floor_y=floor_y,
                is_dress=self._is_dress_shoe(),
            )
        else:
            sampled = clip.sample(time_s, loop=loop, speed=speed)
        return self.apply_pose(sampled)

    def bake_clip(
        self,
        evaluator: Any,
        duration_s: float,
        *,
        fps: float = 30.0,
        name: str = "baked_clip",
        detect_contacts: bool = True,
    ) -> MotionClip3D:
        """Bakes a procedural `t_sec -> SkeletonPose3D` callable into a reusable `MotionClip3D`."""
        return MotionClip3D.from_procedural(
            self.rest_pose,
            evaluator,
            duration_s,
            fps=fps,
            name=name,
            detect_contacts=detect_contacts,
            is_dress=self._is_dress_shoe(),
        )

    def deform(
        self,
        *,
        include_garment: Optional[bool] = None,
        include_hair: Optional[bool] = None,
        n_xpbd_iters: int = 4,
        dt: float = 0.0,
    ) -> DeformedCharacter3D:
        """
        Evaluates a single unified 60-bone skeletal pass and deforms all active 3D submeshes
        (bare body+welded head, legs+shoes, optional layered garment, head features, optional hair).
        """
        self.build_assets()
        assert self._body is not None and self._head is not None and (bool(getattr(self._body, "has_welded_legs", False)) or self._legs is not None)

        self._gaze_offset = (float(self.pose.gaze_offset[0]), float(self.pose.gaze_offset[1]))
        if isinstance(self.pose.expression, Expression):
            self.expression = self.pose.expression

        posed_heads, _, _, _ = evaluate_skeleton_pose_3d_world(self.pose, self.rest_pose)

        dt_f = float(dt)
        s_verts, posed_arm_pts, dq_r, dq_d, posed_quats, _, _ = deform_bare_body_3d(
            self._body, self, tilt_wrist_bone=True, apply_hand_psd=True,
            dt=dt_f, tissue_state=self._body_tissue_dyn,
        )
        s_norms = compute_body_skin_normals(s_verts, self._body)

        if bool(getattr(self._body, "has_welded_legs", False)):
            leg_v = np.zeros((0, 3), dtype=np.float32)
            leg_n = np.zeros((0, 3), dtype=np.float32)
        else:
            leg_v, leg_n = deform_connected_legs(
                self.legs, self, dq_r=dq_r, dq_d=dq_d, posed_quats=posed_quats,
                dt=dt_f, tissue_state=self._legs_tissue_dyn,
            )

        is_w_head = bool(getattr(self._head, "is_welded", False))
        _h_skin_m = (self._body.body_region_id == 5) if is_w_head else None
        hs_v, hs_n, he_v, he_n, hl_v, hl_n, hb_v, hb_n, hm_v, hm_n = deform_head_3d(
            self._head, self, dq_r, dq_d, posed_quats, skip_skin=is_w_head,
            deformed_head_verts=s_verts[_h_skin_m] if (_h_skin_m is not None and np.any(_h_skin_m)) else None,
            deformed_head_norms=s_norms[_h_skin_m] if (_h_skin_m is not None and np.any(_h_skin_m)) else None,
        )
        ear_v, ear_n = deform_head_3d_ears(self._head, dq_r, dq_d, posed_quats)
        lash_v, lash_n, wet_v, wet_n, he_c = deform_head_3d_eye_accessories(
            self._head, dq_r, dq_d, posed_quats,
        )

        use_grm = self.include_garment if include_garment is None else bool(include_garment)
        g_v, g_n = None, None
        if use_grm and self._garment is not None:
            g_sim_v = deform_layered_garment_3d(
                self._garment, self._body, s_verts, s_norms,
                dq_r, dq_d, posed_quats, posed_arm_pts, n_xpbd_iters=int(n_xpbd_iters),
            )
            g_sim_n = compute_normals_numba(g_sim_v, self._garment.mesh.sim_tris)
            g_v = g_sim_v[self._garment.mesh.render_sim_idx]
            g_n = g_sim_n[self._garment.mesh.render_sim_idx]

        use_hair = self.include_hair if include_hair is None else bool(include_hair)
        hcap_v, hcap_n, hcrd_v, hcrd_n = None, None, None, None
        if use_hair and self._hair is not None:
            hcap_v, hcap_n, hcrd_v, hcrd_n = deform_hair_3d(self._hair, dq_r, dq_d, posed_quats)

        # Phase 112: Barycentric surface-locked 3D sculpted clearcoat fingernails & toenails (all 20 digits)
        nails_v, nails_n = None, None
        nd_cur = getattr(self._body, "nails_data", None)
        if nd_cur is not None and len(nd_cur.rest_verts) > 0:
            nails_v, nails_n = deform_nails_3d(nd_cur, s_verts, s_norms)

        ren_idx = self._body.mesh.render_sim_idx
        return DeformedCharacter3D(
            posed_heads=posed_heads,
            posed_quats=posed_quats,
            dq_r=dq_r,
            dq_d=dq_d,
            body_verts=s_verts[ren_idx],
            body_norms=s_norms[ren_idx],
            legs_verts=leg_v,
            legs_norms=leg_n,
            garment_verts=g_v,
            garment_norms=g_n,
            head_skin_verts=None if is_w_head else hs_v,
            head_skin_norms=None if is_w_head else hs_n,
            head_ear_verts=ear_v,
            head_ear_norms=ear_n,
            head_eye_verts=he_v,
            head_eye_norms=he_n,
            head_eye_colors=he_c,
            head_eyelid_verts=hl_v,
            head_eyelid_norms=hl_n,
            head_eyelash_verts=lash_v,
            head_eyelash_norms=lash_n,
            head_eye_wet_verts=wet_v,
            head_eye_wet_norms=wet_n,
            head_brow_verts=hb_v,
            head_brow_norms=hb_n,
            head_mouth_verts=hm_v,
            head_mouth_norms=hm_n,
            hair_cap_verts=hcap_v,
            hair_cap_norms=hcap_n,
            hair_cards_verts=hcrd_v,
            hair_cards_norms=hcrd_n,
            nails_verts=nails_v,
            nails_norms=nails_n,
        )


    # ── Phase 43: Standalone ModernGL Studio Rendering ────────────────────────

    def _get_studio_renderer(self) -> Any:
        if self._studio_renderer is None:
            from .studio_renderer import Character3DRenderer
            self._studio_renderer = Character3DRenderer(self)
        return self._studio_renderer

    def get_gl_meshes(
        self,
        deformed: Optional[DeformedCharacter3D] = None,
        *,
        n_xpbd_iters: int = 4,
    ) -> Any:
        """Synchronizes and returns ordered GPU `GL3DMesh` list ready for any `GL3DScene`."""
        meshes, _ = self._get_studio_renderer().sync_meshes(
            deformed=deformed, n_xpbd_iters=n_xpbd_iters,
        )
        return meshes

    def render_to_surface(
        self,
        width: int = 640,
        height: int = 960,
        *,
        deformed: Optional[DeformedCharacter3D] = None,
        camera: Optional[Any] = None,
        mode: str = "full_body",
        azimuth_deg: Optional[float] = None,
        elevation_deg: Optional[float] = None,
        fov_deg: float = 26.0,
        ortho: bool = False,
        margin: float = 1.18,
        lights: Optional[Any] = None,
        bg_color: Optional[Tuple[int, int, int, int]] = None,
        shadows: bool = False,
        n_xpbd_iters: int = 4,
        sync_geometry: bool = True,
        target_offset: Tuple[float, float, float] = (0.0, 0.0, 0.0),
        distance_scale: float = 1.0,
        light_azimuth_deg: float = 0.0,
        shading_audit: Optional[str] = None,
        out_surface: Optional[Any] = None,
    ) -> Optional[Any]:
        """Renders this standalone 3D character directly to an offscreen `Surface`."""
        return self._get_studio_renderer().render_to_surface(
            width=width,
            height=height,
            deformed=deformed,
            camera=camera,
            mode=mode,
            azimuth_deg=azimuth_deg,
            elevation_deg=elevation_deg,
            fov_deg=fov_deg,
            ortho=ortho,
            margin=margin,
            lights=lights,
            bg_color=bg_color,
            shadows=shadows,
            n_xpbd_iters=n_xpbd_iters,
            sync_geometry=sync_geometry,
            target_offset=target_offset,
            distance_scale=distance_scale,
            light_azimuth_deg=light_azimuth_deg,
            shading_audit=shading_audit,
            out_surface=out_surface,
        )

    def preview(self, **kwargs: Any) -> None:
        """Launches the native GLFW + ModernGL 360-degree interactive studio viewer."""
        from .viewer import preview_character_3d
        preview_character_3d(self, **kwargs)

    def release_gpu(self) -> None:
        """Releases any cached ModernGL buffers & textures associated with this `Character3D`."""
        if self._studio_renderer is not None:
            self._studio_renderer.release()
            self._studio_renderer = None


__all__ = [
    "Character3D",
    "DeformedCharacter3D",
]
