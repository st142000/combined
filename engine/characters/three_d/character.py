"""
Standalone Procedural 3D Character (`engine.characters.three_d.character`).

Fully decoupled from legacy 2D `PuppetCharacter` (`engine.characters.two_d`),
providing the clean entry point for 60-bone 3D locomotion, 3D IK, Rigify/Mixamo
motion clip playback, layered garments, studio 3D heads, and 3D hair.
"""

from dataclasses import dataclass, replace
from typing import Any, Optional, Sequence, Tuple

import numpy as np

from ..config import CharacterConfig
from ..presets import CharacterPresets
from ..types import Expression
from .body import BareBodyData, build_bare_anatomical_body, deform_bare_body_3d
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
from .manifold import BONE_INDEX, SkeletonRestPose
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
        pose: Optional[SkeletonPose3D] = None,
    ) -> None:
        base_cfg = config if config is not None else CharacterPresets.businessman()
        self.config: CharacterConfig = replace(base_cfg, head_3d=True)
        self.scale_factor: float = float(scale_factor)
        self.subdiv_levels: int = int(subdiv_levels)
        self.include_garment: bool = bool(include_garment)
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

    @classmethod
    def from_preset(
        cls,
        preset_name: str,
        *,
        scale_factor: float = 100.0,
        subdiv_levels: int = 2,
        include_garment: bool = True,
        include_hair: bool = True,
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
        )

    def build_assets(self) -> "Character3D":
        """Builds all procedural 3D character meshes (body+welded head, legs, hair, garment)."""
        if self._body is None:
            self._body = build_bare_anatomical_body(
                self.config, scale_factor=self.scale_factor, subdiv_levels=self.subdiv_levels,
            )
        if self._head is None:
            self._head = build_anatomical_head_3d(
                self._body, self.config, subdiv_levels=max(1, min(2, self.subdiv_levels)),
            )
        if self._legs is None:
            self._legs = build_connected_legs(
                self.config, scale_factor=self.scale_factor, subdiv_levels=self.subdiv_levels,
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
        if self._legs is None:
            self.build_assets()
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

    def reset_pose(self) -> "Character3D":
        self.pose.reset()
        self.expression = Expression.NEUTRAL
        self._gaze_offset = (0.0, 0.0)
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
        self._gaze_offset = (float(gx), float(gy))
        self.pose.gaze_offset = self._gaze_offset
        return self

    def set_blendshape(self, name: str, value: float) -> "Character3D":
        self.pose.blendshapes[str(name)] = float(value)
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

    def deform(
        self,
        *,
        include_garment: Optional[bool] = None,
        include_hair: Optional[bool] = None,
        n_xpbd_iters: int = 4,
    ) -> DeformedCharacter3D:
        """
        Evaluates a single unified 60-bone skeletal pass and deforms all active 3D submeshes
        (bare body+welded head, legs+shoes, optional layered garment, head features, optional hair).
        """
        self.build_assets()
        assert self._body is not None and self._head is not None and self._legs is not None

        self._gaze_offset = (float(self.pose.gaze_offset[0]), float(self.pose.gaze_offset[1]))
        if isinstance(self.pose.expression, Expression):
            self.expression = self.pose.expression

        posed_heads, _, _, _ = evaluate_skeleton_pose_3d_world(self.pose, self.rest_pose)

        s_verts, posed_arm_pts, dq_r, dq_d, posed_quats, _, _ = deform_bare_body_3d(
            self._body, self, tilt_wrist_bone=True, apply_hand_psd=True,
        )
        s_norms = compute_normals_numba(s_verts, self._body.mesh.sim_tris)

        leg_v, leg_n = deform_connected_legs(self._legs, self, dq_r=dq_r, dq_d=dq_d)

        is_w_head = bool(getattr(self._head, "is_welded", False))
        hs_v, hs_n, he_v, he_n, hl_v, hl_n, hb_v, hb_n, hm_v, hm_n = deform_head_3d(
            self._head, self, dq_r, dq_d, posed_quats, skip_skin=is_w_head,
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
        )


__all__ = [
    "Character3D",
    "DeformedCharacter3D",
]
