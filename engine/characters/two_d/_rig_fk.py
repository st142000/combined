"""
Forward-kinematics (FK), gaze look-at, pointing, and named pose presets for PuppetCharacter.
"""

import math
import time as _time
from typing import Any, Dict, Optional, Tuple, Union

from engine.audio.analyzer import AudioAnalyzer, ProceduralVoiceSignal
from engine.audio.speech_sync import SpeechSyncTrack
from engine.core.surface import Surface
from ._prim_torso import _get_shoulder_specs
from ._rig_ik import solve_two_bone_soft_ik
from ..types import Expression, HandPose

_DIRECTION_MAP: Dict[str, Tuple[str, float, float]] = {
    "right": ("right", 8.0, -3.0),
    "r": ("right", 8.0, -3.0),
    "left": ("left", 172.0, 183.0),
    "l": ("left", 172.0, 183.0),
    "up_right": ("right", -22.0, -36.0),
    "up_left": ("left", -158.0, -144.0),
    "down_right": ("right", 40.0, 30.0),
    "down_left": ("left", 140.0, 150.0),
}


def _pick_arm_pref(arm_pref: str, fallback: str) -> str:
    """Resolves explicit left/right arm preference with fallback."""
    if arm_pref.startswith("l"):
        return "left"
    if arm_pref.startswith("r"):
        return "right"
    return fallback


class _RigFKMixin:
    """Mixin implementing FK joint manipulation, gaze aiming, and procedural pose setters."""

    DEFAULT_JOINT_ANGLES: Dict[str, float] = {
        "head": 0.0,
        "shoulder_L": 100.0,
        "shoulder_R": 80.0,
        "elbow_L": 93.0,
        "elbow_R": 87.0,
        "hip_L": 90.0,
        "hip_R": 90.0,
        "knee_L": 90.0,
        "knee_R": 90.0,
    }

    _JOINT_TO_PART: Dict[str, str] = {
        "head": "head",
        "shoulder_L": "upper_arm_L",
        "elbow_L": "lower_arm_L",
        "shoulder_R": "upper_arm_R",
        "elbow_R": "lower_arm_R",
        "hip_L": "upper_leg_L",
        "knee_L": "lower_leg_L",
        "hip_R": "upper_leg_R",
        "knee_R": "lower_leg_R",
    }

    @classmethod
    def get_idle_pose(cls) -> Dict[str, float]:
        """Returns a copy of the canonical neutral standing joint angles."""
        return dict(cls.DEFAULT_JOINT_ANGLES)

    @staticmethod
    def _lerp_angle_deg(start_deg: float, target_deg: float, weight: float) -> float:
        """Shortest-arc linear interpolation between two angles in degrees."""
        w = max(0.0, min(1.0, float(weight)))
        delta = ((float(target_deg) - float(start_deg) + 180.0) % 360.0) - 180.0
        return float(start_deg) + delta * w

    @staticmethod
    def _coerce_hand_pose(pose: Any) -> HandPose:
        """Converts string or enum pose names to a HandPose enum value."""
        if isinstance(pose, HandPose):
            return pose
        key = str(pose).strip().lower()
        for hp in HandPose:
            if hp.value == key or hp.name.lower() == key:
                return hp
        return HandPose.RELAXED

    def set_joint_angle(self, joint: str, angle: float, lock_override: Optional[bool] = None) -> "_RigFKMixin":
        """Sets a single joint angle in degrees (body-local relative to self.rotation)."""
        self.joint_angles[joint] = float(angle)
        if lock_override is True:
            self._pose_override_joints.add(joint)
        elif lock_override is False:
            self._pose_override_joints.discard(joint)
        part_name = self._JOINT_TO_PART.get(joint)
        if part_name and part_name in self.body_parts:
            self.body_parts[part_name].rotation = float(angle) + self.rotation
        self.update_pose()
        return self

    def get_joint_angle(self, joint: str) -> float:
        """Returns the current body-local angle of a specified joint in degrees."""
        return float(self.joint_angles.get(joint, 0.0))

    def set_hand_pose(self, left: Optional[Any] = None, right: Optional[Any] = None) -> "_RigFKMixin":
        """Sets the stylized hand gesture for left and/or right hands."""
        if not hasattr(self, "_manual_hand_poses"):
            self._manual_hand_poses = set()
        if left is not None:
            self.hand_pose_L = self._coerce_hand_pose(left)
            self.hand_open_L = None
            self._hand_blend_L = None
            self._manual_hand_poses.add("L")
        if right is not None:
            self.hand_pose_R = self._coerce_hand_pose(right)
            self.hand_open_R = None
            self._hand_blend_R = None
            self._manual_hand_poses.add("R")
        return self

    def set_pose(self, pose_dict: Dict[str, Any], lock_overrides: bool = True) -> "_RigFKMixin":
        """Bulk updates joint angles and optional hand poses, then refreshes FK transforms."""
        for joint, angle in pose_dict.items():
            if joint == "hand_L":
                self.hand_pose_L = self._coerce_hand_pose(angle)
                self.hand_open_L = None
                self._hand_blend_L = None
                if lock_overrides:
                    if not hasattr(self, "_manual_hand_poses"):
                        self._manual_hand_poses = set()
                    self._manual_hand_poses.add("L")
                    self._thinking_weight = 0.0
                continue
            if joint == "hand_R":
                self.hand_pose_R = self._coerce_hand_pose(angle)
                self.hand_open_R = None
                self._hand_blend_R = None
                if lock_overrides:
                    if not hasattr(self, "_manual_hand_poses"):
                        self._manual_hand_poses = set()
                    self._manual_hand_poses.add("R")
                continue
            self.joint_angles[joint] = float(angle)
            if lock_overrides and joint in self._JOINT_TO_PART:
                self._pose_override_joints.add(joint)
                if joint in ("shoulder_L", "elbow_L"):
                    self._thinking_weight = 0.0
            part_name = self._JOINT_TO_PART.get(joint)
            if part_name and part_name in self.body_parts:
                self.body_parts[part_name].rotation = float(angle) + self.rotation
        self.update_pose()
        return self

    def _reset_dynamic_pose_state(self, override_joints: Optional[set] = None) -> None:
        """Clears active procedural blend weights and sets joint override locks."""
        self._pointing_active = False
        self._pointing_weight = 0.0
        self._pointing_weight_manual = False
        self._pointing_target = None
        self._thinking_weight = 0.0
        self._hand_blend_L = None
        self._hand_blend_R = None
        self._pose_override_joints = set(override_joints) if override_joints else set()
        self._manual_hand_poses = set()
        self._thinking_arm_disabled = False
        self._continuous_smile_bias = None

    @property
    def head_follow_body_yaw(self) -> bool:
        """If True, changing ``body_yaw`` automatically yaws head and neck with the body."""
        return bool(getattr(self, "_head_follow_body_yaw", getattr(self.config, "head_follow_body_yaw", True)))

    @head_follow_body_yaw.setter
    def head_follow_body_yaw(self, val: bool) -> None:
        """Toggles whether head & neck automatically follow ``body_yaw``."""
        follow = bool(val)
        self._head_follow_body_yaw = follow
        if follow:
            self._head_yaw = max(-1.0, min(1.0, float(getattr(self, "_body_yaw", 0.0)) * self.head_yaw_follow_ratio))
        if getattr(self, "body_parts", None):
            self.update_pose()

    @property
    def head_yaw_follow_ratio(self) -> float:
        """Coupling multiplier in ``[0.0, 1.0]`` scaling ``head_yaw`` from ``body_yaw`` when ``head_follow_body_yaw`` is True."""
        raw = getattr(self, "_head_yaw_follow_ratio", getattr(self.config, "head_yaw_follow_ratio", 0.68))
        return max(0.0, min(1.0, float(raw)))

    @head_yaw_follow_ratio.setter
    def head_yaw_follow_ratio(self, val: float) -> None:
        """Sets clamped head-to-body yaw coupling ratio in ``[0.0, 1.0]`` and refreshes pose if following."""
        ratio = max(0.0, min(1.0, float(val)))
        self._head_yaw_follow_ratio = ratio
        if self.head_follow_body_yaw:
            self._head_yaw = max(-1.0, min(1.0, float(getattr(self, "_body_yaw", 0.0)) * ratio))
            if getattr(self, "body_parts", None):
                self.update_pose()

    @property
    def head_yaw(self) -> float:
        """Normalized 2.5D head yaw in ``[-1.0, 1.0]`` (negative = left, positive = right)."""
        return float(getattr(self, "_head_yaw", 0.0))

    @head_yaw.setter
    def head_yaw(self, val: float) -> None:
        """Sets clamped 2.5D head yaw in ``[-1.0, 1.0]`` and refreshes pose transforms."""
        self._head_yaw = max(-1.0, min(1.0, float(val)))
        if getattr(self, "body_parts", None):
            self.update_pose()

    @property
    def body_yaw(self) -> float:
        """Normalized 2.5D torso yaw in ``[-1.0, 1.0]`` (negative = left, positive = right)."""
        return float(getattr(self, "_body_yaw", 0.0))

    @body_yaw.setter
    def body_yaw(self, val: float) -> None:
        """Sets clamped 2.5D torso yaw in ``[-1.0, 1.0]``, syncing head/neck by ``head_yaw_follow_ratio`` if enabled."""
        clamped = max(-1.0, min(1.0, float(val)))
        self._body_yaw = clamped
        if self.head_follow_body_yaw:
            self._head_yaw = max(-1.0, min(1.0, clamped * self.head_yaw_follow_ratio))
        if getattr(self, "body_parts", None):
            self.update_pose()

    def set_yaw(
        self,
        head_yaw: Optional[float] = None,
        body_yaw: Optional[float] = None,
        *,
        follow_head: Optional[bool] = None,
        follow_ratio: Optional[float] = None,
    ) -> "_RigFKMixin":
        """Sets 2.5D head and/or torso yaw angles in ``[-1.0, 1.0]`` and updates transforms.

        When ``body_yaw`` is given without an explicit ``head_yaw``, the head and neck follow
        ``body_yaw * head_yaw_follow_ratio`` whenever ``follow_head`` (or ``self.head_follow_body_yaw``)
        is True. Pass ``follow_head=False`` (or an explicit ``head_yaw=0.0``) to keep the head fixed
        while rotating the body.
        """
        if follow_ratio is not None:
            self._head_yaw_follow_ratio = max(0.0, min(1.0, float(follow_ratio)))
        if follow_head is not None:
            self._head_follow_body_yaw = bool(follow_head)
        if body_yaw is not None:
            self._body_yaw = max(-1.0, min(1.0, float(body_yaw)))
            if head_yaw is None and self.head_follow_body_yaw:
                self._head_yaw = max(-1.0, min(1.0, self._body_yaw * self.head_yaw_follow_ratio))
        if head_yaw is not None:
            self._head_yaw = max(-1.0, min(1.0, float(head_yaw)))
        self.update_pose()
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
    ) -> "_RigFKMixin":
        """Sets talking-head mouth openness ``[0..1]`` (or ``None`` for static expression), width, lip tuck, blink, and visemes."""
        self.mouth_open = None if openness is None else max(0.0, min(1.0, float(openness)))
        self.mouth_width = max(0.65, min(1.35, float(width)))
        self.mouth_lip_tuck = max(0.0, min(1.0, float(lip_tuck)))
        self.mouth_smile = None if smile is None else float(smile)
        self.mouth_viseme_from = viseme_from
        self.mouth_viseme_to = viseme_to
        self.mouth_viseme_blend = max(0.0, min(1.0, float(viseme_blend)))
        self.blink_amount = max(0.0, min(1.0, float(blink)))
        self.update_pose()
        return self

    def stop_talking(self) -> "_RigFKMixin":
        """Restores static expression mouth and clears conversational nod, blink, brow, and gesture offsets."""
        self.mouth_open = None
        self.mouth_width = 1.0
        self.mouth_lip_tuck = 0.0
        self.mouth_smile = None
        self.mouth_viseme_from = None
        self.mouth_viseme_to = None
        self.mouth_viseme_blend = 0.0
        self.blink_amount = 0.0
        self._talk_pitch_offset = 0.0
        self._talk_yaw_offset = 0.0
        self._talk_brow_lift = 0.0
        self._talk_gaze_offset = (0.0, 0.0)
        self._mocap_eye_contact = None
        self._talk_arm_offsets = {}
        self._talk_wrist_offsets = {}
        self._talk_hips_offset = (0.0, 0.0)
        self._talk_pelvis_tilt = 0.0
        self._talk_chest_tilt = 0.0
        self._talk_head_pitch = 0.0
        self._talk_torso_yaw = 0.0
        self._talk_breath = 0.0
        self._talk_brow_asym = 0.0
        self._talk_hair_lag = 0.0
        self._hand_blend_L = None
        self._hand_blend_R = None
        self.update_pose()
        return self

    def set_lock_lower_body(self, locked: bool = True) -> "_RigFKMixin":
        """Locks pelvis, hips, knees, and feet rigidly below waist during presenter gestures."""
        self._lock_lower_body = bool(locked)
        if self._lock_lower_body:
            self._talk_hips_offset = (0.0, 0.0)
            self._talk_pelvis_tilt = 0.0
            self._talk_chest_tilt = 0.0
        self.update_pose()
        return self

    def _apply_upper_talk_channels(
        self, sample: Any, eff_int: float, nod: bool = True, yaw_sway: float = 0.14,
    ) -> None:
        """Applies speech-driven head roll/pitch/yaw, spine yaw, breathing, brow asymmetry, and hair lag."""
        self._talk_pitch_offset = float(getattr(sample, "pitch_nod", 0.0)) * min(1.25, eff_int) if nod else 0.0
        self._talk_head_pitch = float(getattr(sample, "head_pitch", 0.0)) * min(1.25, eff_int) if nod else 0.0
        self._talk_yaw_offset = (float(getattr(sample, "yaw_sway", 0.0)) * (float(yaw_sway) / 0.12)) if yaw_sway else 0.0
        self._talk_torso_yaw = (float(getattr(sample, "torso_yaw", 0.0)) * (float(yaw_sway) / 0.12)) if yaw_sway else 0.0
        self._talk_breath = float(getattr(sample, "breath", 0.0))
        self._talk_brow_lift = max(0.0, min(4.5, float(getattr(sample, "brow_lift", 0.0)) * 3.8 * eff_int))
        self._talk_brow_asym = float(getattr(sample, "brow_asym", 0.0)) * min(1.15, eff_int)
        self._talk_hair_lag = float(getattr(sample, "hair_lag", 0.0)) * min(1.25, eff_int) if (nod or yaw_sway) else 0.0

    def speak_at(
        self,
        time_sec: float,
        track: SpeechSyncTrack,
        intensity: float = 1.0,
        gestures: bool = True,
        nod: bool = True,
        blink: bool = True,
        yaw_sway: float = 0.14,
        lock_lower_body: bool = True,
        auto_expression: Optional[bool] = None,
    ) -> "_RigFKMixin":
        """Statelessly drives lip/viseme sync, jaw drop, blinks, narration-synced expressions, and gestures from ``SpeechSyncTrack``."""
        t = max(0.0, float(time_sec))
        manual_expr = bool(getattr(self, "_manual_expr_in_frame", False))
        self._manual_expr_in_frame = False
        use_auto_expr = (
            bool(auto_expression)
            if auto_expression is not None
            else (not manual_expr and bool(getattr(track, "has_phrases", False)))
        )
        if use_auto_expr and hasattr(track, "sample_expression") and hasattr(self, "set_continuous_expression"):
            expr_data = track.sample_expression(t)
            self.set_continuous_expression(
                weights=expr_data.get("weights"),
                smile_bias=expr_data.get("smile_bias"),
                lock_thinking_arm=True,
                _from_speak_at=True,
            )

        smp = track.sample(t)
        smp_lag = track.sample(max(0.0, t - 0.055))
        eff_int = max(0.0, float(intensity))
        op = max(0.0, min(1.0, smp.openness * eff_int))
        wf = max(0.65, min(1.35, 1.0 + (smp.width - 1.0) * min(1.3, eff_int)))
        tuck = max(0.0, min(1.0, smp.lip_tuck * min(1.2, eff_int)))
        self._lock_lower_body = bool(lock_lower_body)

        self._apply_upper_talk_channels(smp, eff_int, nod=nod, yaw_sway=yaw_sway)
        sf_head = float(getattr(self, "_sf_head", self.scale_factor * 0.79))
        eye_span_x = 0.024 * sf_head
        eye_span_y = 0.015 * sf_head
        g_scale_eye = min(1.2, eff_int)
        # Central camera-lens micro-fixations; update_pose() adds VOR counter-rotation while talking with eye_contact_camera=True
        self._talk_gaze_offset = (
            float(getattr(smp, "gaze_x", 0.0)) * eye_span_x * g_scale_eye,
            float(getattr(smp, "gaze_y", 0.0)) * eye_span_y * g_scale_eye - 0.02 * eye_span_y * smp.stress,
        )

        arm_offs: Dict[str, float] = {}
        wrist_offs: Dict[str, float] = {}
        if gestures and eff_int > 0.01:
            overrides = getattr(self, "_pose_override_joints", set())
            think_w = 0.0 if getattr(self, "_thinking_arm_disabled", False) else max(0.0, min(1.0, float(getattr(self, "_thinking_weight", 0.0))))
            point_w = max(0.0, min(1.0, float(getattr(self, "_pointing_weight", 0.0))))
            point_arm = getattr(self, "_pointing_resolved_arm", "right")
            g_scale = min(1.25, eff_int)

            # Attenuate gracefully if thinking or pointing occupies an arm
            l_free = 0.0 if ("shoulder_L" in overrides or "elbow_L" in overrides) else (1.0 - think_w) * (1.0 - point_w if point_arm == "left" else 1.0)
            r_free = 0.0 if ("shoulder_R" in overrides or "elbow_R" in overrides) else (1.0 - point_w if point_arm == "right" else 1.0)
            if l_free > 0.05:
                arm_offs["upper_arm_L"] = float(smp.sh_L_off) * g_scale * l_free
                arm_offs["lower_arm_L"] = float(smp.el_L_off) * g_scale * l_free
                wr_l = 0.45 * float(smp.wr_L_ext) + 0.55 * float(smp_lag.wr_L_ext)
                wrist_offs["hand_L"] = wr_l * g_scale * l_free
            if r_free > 0.05:
                arm_offs["upper_arm_R"] = float(smp.sh_R_off) * g_scale * r_free
                arm_offs["lower_arm_R"] = float(smp.el_R_off) * g_scale * r_free
                wr_r = 0.45 * float(smp.wr_R_ext) + 0.55 * float(smp_lag.wr_R_ext)
                wrist_offs["hand_R"] = wr_r * g_scale * r_free
            if not getattr(self, "_pointing_weight_manual", False):
                manual_h = getattr(self, "_manual_hand_poses", set())
                stress_v = max(0.0, min(1.0, float(getattr(smp, "stress", 0.0))))
                gest_e = max(0.0, min(1.0, float(getattr(smp, "gesture_energy", 0.0))))
                if r_free > 0.6 and "R" not in manual_h:
                    open_r = float(getattr(smp, "hand_R_open_amt", 1.0 if smp.hand_R_open else 0.0)) * r_free
                    self.hand_open_R = open_r
                    if stress_v > 0.72 and 0.25 <= open_r <= 0.68:
                        t_p = max(0.0, min(1.0, (stress_v - 0.72) / 0.22))
                        self.hand_pose_R = HandPose.PINCH if t_p >= 0.4 else HandPose.RELAXED
                        self._hand_blend_R = (HandPose.RELAXED, open_r, HandPose.PINCH, 0.0, t_p)
                    elif gest_e > 0.78 and open_r < 0.22:
                        t_g = max(0.0, min(1.0, (gest_e - 0.78) / 0.20))
                        self.hand_pose_R = HandPose.GRIP if t_g >= 0.4 else HandPose.RELAXED
                        self._hand_blend_R = (HandPose.RELAXED, open_r, HandPose.GRIP, 0.0, t_g)
                    else:
                        self._hand_blend_R = None
                        self.hand_pose_R = HandPose.OPEN if open_r >= 0.5 else HandPose.RELAXED
                if l_free > 0.6 and "L" not in manual_h:
                    open_l = float(getattr(smp, "hand_L_open_amt", 1.0 if smp.hand_L_open else 0.0)) * l_free
                    self.hand_open_L = open_l
                    if gest_e > 0.80 and open_l < 0.22:
                        t_gl = max(0.0, min(1.0, (gest_e - 0.80) / 0.18))
                        self.hand_pose_L = HandPose.GRIP if t_gl >= 0.4 else HandPose.RELAXED
                        self._hand_blend_L = (HandPose.RELAXED, open_l, HandPose.GRIP, 0.0, t_gl)
                    else:
                        self._hand_blend_L = None
                        self.hand_pose_L = HandPose.OPEN if open_l >= 0.5 else HandPose.RELAXED

            if lock_lower_body:
                self._talk_hips_offset = (0.0, 0.0)
                self._talk_pelvis_tilt = 0.0
                self._talk_chest_tilt = 0.0
            else:
                # Stateless contrapposto weight shift & thoracic tilt synchronized to phrase energy
                gest_amp = (0.25 + 0.75 * float(smp.gesture_energy)) * min(1.15, eff_int)
                w_shift = math.sin(t * 0.44 + 0.45) * 0.014 * gest_amp
                self._talk_hips_offset = (w_shift, 0.0)
                self._talk_pelvis_tilt = -w_shift * 135.0
                self._talk_chest_tilt = w_shift * 92.0 + 0.75 * float(smp.stress) * math.sin(t * 0.85)
        else:
            self._talk_hips_offset = (0.0, 0.0)
            self._talk_pelvis_tilt = 0.0
            self._talk_chest_tilt = 0.0
        self._talk_arm_offsets = arm_offs
        self._talk_wrist_offsets = wrist_offs

        v_from = smp.viseme_from if track.has_visemes else None
        v_to = smp.viseme_to if track.has_visemes else None
        v_blend = smp.viseme_blend if track.has_visemes else 0.0
        return self.set_talk_state(
            openness=op,
            width=wf,
            blink=smp.blink if blink else 0.0,
            lip_tuck=tuck,
            smile=smp.smile,
            viseme_from=v_from,
            viseme_to=v_to,
            viseme_blend=v_blend,
        )

    def apply_speech_sample(
        self,
        sample: Any,
        intensity: float = 1.0,
        nod: bool = True,
        yaw_sway: float = 0.14,
        lock_lower_body: bool = True,
    ) -> "_RigFKMixin":
        """Applies a single sampled ``SpeechSample`` frame to lips, visemes, blink, head nod/sway, and camera gaze."""
        eff_int = max(0.0, float(intensity))
        self._lock_lower_body = bool(lock_lower_body)
        self._apply_upper_talk_channels(sample, eff_int, nod=nod, yaw_sway=yaw_sway)
        sf_head = float(getattr(self, "_sf_head", self.scale_factor * 0.79))
        g_scale_eye = min(1.2, eff_int)
        self._talk_gaze_offset = (
            float(getattr(sample, "gaze_x", 0.0)) * (0.024 * sf_head) * g_scale_eye,
            float(getattr(sample, "gaze_y", 0.0)) * (0.015 * sf_head) * g_scale_eye,
        )
        return self.set_talk_state(
            openness=max(0.0, min(1.0, float(getattr(sample, "openness", 0.0)) * eff_int)),
            width=max(0.65, min(1.35, 1.0 + (float(getattr(sample, "width", 1.0)) - 1.0) * min(1.3, eff_int))),
            blink=float(getattr(sample, "blink", 0.0)),
            lip_tuck=max(0.0, min(1.0, float(getattr(sample, "lip_tuck", 0.0)) * min(1.2, eff_int))),
            viseme_from=getattr(sample, "viseme_from", getattr(sample, "viseme", None)),
            viseme_to=getattr(sample, "viseme_to", getattr(sample, "viseme", None)),
            viseme_blend=float(getattr(sample, "viseme_blend", 0.0)),
        )

    def apply_mocap_at(
        self,
        clip: Any,
        time_sec: float,
        lip_sync_track: Optional[SpeechSyncTrack] = None,
        lock_lower_body: bool = True,
        intensity: float = 1.0,
        drive_mouth: bool = True,
        eye_contact: Optional[bool] = None,
    ) -> "_RigFKMixin":
        """
        Statelessly drives upper-body arms, hands, head, brows, gaze, and blinks from a ``MocapClip``.

        In hybrid mode (when ``lip_sync_track`` is supplied), Rhubarb/SpeechSyncTrack drives mouth
        viseme shapes from narration audio while ``clip`` drives natural human face/upper-body acting.
        """
        smp = clip.sample(time_sec)
        eff = max(0.0, float(intensity))
        self._lock_lower_body = bool(lock_lower_body)
        if lock_lower_body:
            self._talk_hips_offset = (0.0, 0.0)
            self._talk_pelvis_tilt = 0.0
            self._talk_chest_tilt = 0.0

        self.head_yaw = max(-1.0, min(1.0, smp.head_yaw * eff))
        self._talk_pitch_offset = smp.head_roll * 0.45 * eff
        self._talk_head_pitch = max(-0.5, min(0.5, (float(getattr(smp, "head_pitch", 0.0)) / 14.0) * 0.5 * eff))
        self._talk_yaw_offset = 0.0
        self._talk_torso_yaw = max(-0.12, min(0.12, self.head_yaw * 0.24))
        self._talk_brow_lift = 0.0
        self._talk_brow_asym = 0.0
        # Finite-difference hair lag from mocap head turn/tilt angular velocity
        dt_m = 0.035
        sp_prev = clip.sample(max(0.0, float(time_sec) - dt_m))
        sp_next = clip.sample(float(time_sec) + dt_m)
        d_roll_m = (float(sp_next.head_roll) - float(sp_prev.head_roll)) * 0.45 * eff / (2.0 * dt_m)
        d_yaw_m = (float(sp_next.head_yaw) - float(sp_prev.head_yaw)) * eff / (2.0 * dt_m)
        self._talk_hair_lag = max(-1.8, min(1.8, -d_roll_m * 0.075 - d_yaw_m * 1.15))
        ls = lip_sync_track.sample(time_sec) if lip_sync_track is not None else None
        self._talk_breath = float(getattr(ls, "breath", 0.0)) if ls is not None else (math.sin(float(time_sec) * 1.5) * 0.65)

        self._mocap_eye_contact = None if eye_contact is None else bool(eye_contact)
        camera_lock = bool(getattr(self.config, "eye_contact_camera", True)) if eye_contact is None else bool(eye_contact)
        gaze_x_eff = max(-0.004, min(0.004, smp.gaze_x * eff)) if camera_lock else (smp.gaze_x * eff)
        gaze_y_eff = max(-0.006, min(0.004, smp.gaze_y * eff)) if camera_lock else (smp.gaze_y * eff)

        self.set_continuous_expression(
            weights={Expression.NEUTRAL: 1.0},
            brow_lift_L=smp.brow_lift_L * eff,
            brow_lift_R=smp.brow_lift_R * eff,
            brow_rot_L=smp.brow_rot_L * eff,
            brow_rot_R=smp.brow_rot_R * eff,
            gaze=(gaze_x_eff, gaze_y_eff),
            smile_bias=(smp.mouth_smile - 0.24) * eff,
            lock_thinking_arm=True,
        )

        idle = self.DEFAULT_JOINT_ANGLES
        cur_sh_l = float(self.joint_angles.get("shoulder_L", idle["shoulder_L"]))
        cur_el_l = float(self.joint_angles.get("elbow_L", idle["elbow_L"]))
        cur_sh_r = float(self.joint_angles.get("shoulder_R", idle["shoulder_R"]))
        cur_el_r = float(self.joint_angles.get("elbow_R", idle["elbow_R"]))
        self._gaze_offset = (0.0, 0.0)
        self._talk_arm_offsets = {
            "upper_arm_L": (((smp.shoulder_L - cur_sh_l + 180.0) % 360.0) - 180.0) * eff,
            "lower_arm_L": (((smp.elbow_L - cur_el_l + 180.0) % 360.0) - 180.0) * eff,
            "upper_arm_R": (((smp.shoulder_R - cur_sh_r + 180.0) % 360.0) - 180.0) * eff,
            "lower_arm_R": (((smp.elbow_R - cur_el_r + 180.0) % 360.0) - 180.0) * eff,
        }
        self._talk_wrist_offsets = {}
        self._hand_blend_L = None
        self._hand_blend_R = None
        self.hand_pose_L = self._coerce_hand_pose(smp.hand_L)
        self.hand_pose_R = self._coerce_hand_pose(smp.hand_R)
        for side_attr, open_attr, pose_val in (
            ("hand_L", "hand_open_L", self.hand_pose_L),
            ("hand_R", "hand_open_R", self.hand_pose_R),
        ):
            if pose_val in (HandPose.RELAXED, HandPose.OPEN):
                vals = []
                for dt in (-0.16, -0.08, 0.0, 0.08, 0.16):
                    sp = clip.sample(max(0.0, float(time_sec) + dt))
                    pv = self._coerce_hand_pose(getattr(sp, side_attr))
                    vals.append(1.0 if pv == HandPose.OPEN else 0.0)
                setattr(self, open_attr, sum(vals) / float(len(vals)))
            else:
                setattr(self, open_attr, None)

        blink_val = max(0.0, min(1.0, 0.5 * (smp.blink_L + smp.blink_R)))
        if ls is not None:
            return self.set_talk_state(
                openness=ls.openness,
                width=ls.width,
                blink=blink_val,
                lip_tuck=ls.lip_tuck,
                smile=smp.mouth_smile,
                viseme_from=ls.viseme_from if lip_sync_track.has_visemes else None,
                viseme_to=ls.viseme_to if lip_sync_track.has_visemes else None,
                viseme_blend=ls.viseme_blend if lip_sync_track.has_visemes else 0.0,
            )
        if drive_mouth:
            return self.set_talk_state(
                openness=smp.mouth_open,
                width=smp.mouth_width,
                blink=blink_val,
                lip_tuck=smp.mouth_pucker * 0.35,
                smile=smp.mouth_smile,
            )
        return self.set_talk_state(openness=None, blink=blink_val)

    def talk_at(
        self,
        time_sec: float,
        signal: Optional[Any] = None,
        intensity: float = 1.0,
        nod: bool = True,
        blink: bool = True,
        yaw_sway: float = 0.14,
        gestures: bool = False,
    ) -> "_RigFKMixin":
        """Statelessly drives 2.5D talking-head lip-sync from ``SpeechSyncTrack``, ``AudioAnalyzer``, or ``ProceduralVoiceSignal``."""
        if isinstance(signal, SpeechSyncTrack):
            return self.speak_at(
                time_sec, track=signal, intensity=intensity, gestures=gestures,
                nod=nod, blink=blink, yaw_sway=yaw_sway,
            )

        t = max(0.0, float(time_sec))
        sig = signal
        if sig is None:
            sig = getattr(self, "_default_voice_signal", None)
            if sig is None:
                sig = ProceduralVoiceSignal(seed=42)
                self._default_voice_signal = sig

        is_analyzer = isinstance(sig, AudioAnalyzer) or (hasattr(sig, "get_rms") and not hasattr(sig, "sample_rms"))
        # Stateless 5-tap neighborhood smoothing across ~80ms removes raw transient jitter while staying worker-deterministic
        taps = ((-0.040, 0.12), (-0.020, 0.22), (0.0, 0.32), (+0.020, 0.22), (+0.040, 0.12))
        rms_acc = 0.0
        f1_acc = 0.0
        f2_acc = 0.0
        spec_w = 0.0
        for dt_tap, w_tap in taps:
            tt = max(0.0, t + dt_tap)
            r_t = float(sig.get_rms(tt)) if is_analyzer else float(sig.sample_rms(tt))
            s_t = (
                sig.get_spectrum(tt, num_bands=16) if (is_analyzer and hasattr(sig, "get_spectrum"))
                else (sig.sample_spectrum(tt, num_bands=16) if hasattr(sig, "sample_spectrum") else None)
            )
            rms_acc += r_t * w_tap
            if s_t is not None and len(s_t) >= 12:
                f1_acc += float(sum(s_t[1:5]) / 4.0) * w_tap
                f2_acc += float(sum(s_t[6:10]) / 4.0) * w_tap
                spec_w += w_tap

        if spec_w > 0.5:
            f1 = f1_acc / spec_w
            f2 = f2_acc / spec_w
            raw_open = 0.65 * rms_acc + 0.45 * f1
            ratio = f2 / max(0.05, f1)
            width = max(0.74, min(1.24, 0.86 + 0.30 * min(1.3, ratio)))
        else:
            raw_open = rms_acc
            width = 1.0 + 0.14 * math.sin(t * 11.0)

        eff_int = max(0.0, float(intensity))
        # Smooth soft-knee activation around ~0.02 instead of hard binary jump at 0.03
        knee = max(0.0, min(1.0, (raw_open - 0.015) / 0.035))
        knee_s = knee * knee * (3.0 - 2.0 * knee)
        openness = max(0.0, min(1.0, max(0.0, raw_open - 0.015) * 1.45 * eff_int * knee_s))

        blink_amt = 0.0
        if blink:
            period = 3.4
            phase = (t + 0.7) % period
            if phase < 0.18:
                blink_amt = 0.5 * (1.0 - math.cos((phase / 0.18) * 2.0 * math.pi))

        self._talk_pitch_offset = (math.sin(t * 2.1) * 2.2 + math.sin(t * 5.3) * 1.1 * openness) if nod else 0.0
        self._talk_yaw_offset = (math.sin(t * 0.85) * float(yaw_sway)) if yaw_sway else 0.0
        self._talk_brow_lift = max(0.0, min(2.2, openness * 1.5))
        self._talk_gaze_offset = (0.0, 0.0)
        self._mocap_eye_contact = None
        self._talk_arm_offsets = {}
        self._talk_hips_offset = (0.0, 0.0)
        self._talk_pelvis_tilt = 0.0
        self._talk_chest_tilt = 0.0
        return self.set_talk_state(openness=openness, width=width, blink=blink_amt)

    def reset_pose(self) -> "_RigFKMixin":
        """Resets the character to the canonical neutral standing pose."""
        self.hand_pose_L = HandPose.RELAXED
        self.hand_pose_R = HandPose.RELAXED
        self.hand_open_L = None
        self.hand_open_R = None
        self._head_follow_body_yaw = bool(getattr(self.config, "head_follow_body_yaw", True))
        self._head_yaw_follow_ratio = max(0.0, min(1.0, float(getattr(self.config, "head_yaw_follow_ratio", 0.68))))
        self._body_yaw = max(-1.0, min(1.0, float(getattr(self.config, "body_yaw", 0.0))))
        _rst_hy = max(-1.0, min(1.0, float(getattr(self.config, "head_yaw", 0.0))))
        self._head_yaw = (
            max(-1.0, min(1.0, self._body_yaw * self._head_yaw_follow_ratio))
            if (self._head_follow_body_yaw and abs(_rst_hy) < 1e-6 and abs(self._body_yaw) > 1e-6)
            else _rst_hy
        )
        self.mouth_open = None
        self.mouth_width = 1.0
        self.mouth_lip_tuck = 0.0
        self.mouth_smile = None
        self.mouth_viseme_from = None
        self.mouth_viseme_to = None
        self.mouth_viseme_blend = 0.0
        self.blink_amount = 0.0
        self._talk_pitch_offset = 0.0
        self._talk_yaw_offset = 0.0
        self._talk_brow_lift = 0.0
        self._talk_arm_offsets = {}
        self._talk_wrist_offsets = {}
        if hasattr(self, "wrist_angles") and isinstance(self.wrist_angles, dict):
            self.wrist_angles.clear()
        self._mocap_eye_contact = None
        self._lock_lower_body = False
        self._thinking_arm_disabled = False
        self._manual_expr_in_frame = False
        self._continuous_smile_bias = None
        self._hand_blend_L = None
        self._hand_blend_R = None
        self._manual_hand_poses = set()
        if hasattr(self, "_base_uarm_len"):
            for uk in ("upper_arm_L", "upper_arm_R"):
                if uk in self.body_parts:
                    self.body_parts[uk].length = self._base_uarm_len
        if hasattr(self, "_base_larm_len"):
            for lk in ("lower_arm_L", "lower_arm_R"):
                if lk in self.body_parts:
                    self.body_parts[lk].length = self._base_larm_len
        if hasattr(self, "_init_rigify_state"):
            self._init_rigify_state()
        self._reset_dynamic_pose_state()
        return self.set_pose(dict(self.DEFAULT_JOINT_ANGLES), lock_overrides=False)

    def set_hips(
        self, dx: float = 0.0, dy: float = 0.0, tilt: float = 0.0, yaw: Optional[float] = None,
    ) -> "_RigFKMixin":
        """Shifts/tilts the pelvis (`dx, dy` in scale units) with spline waist bend & automatic foot pinning."""
        self._rig_hips_offset = (max(-0.35, min(0.35, float(dx))), max(-0.15, min(0.45, float(dy))))
        self._rig_pelvis_tilt = max(-25.0, min(25.0, float(tilt)))
        if yaw is not None:
            self._body_yaw = max(-1.0, min(1.0, float(yaw)))
            if self.head_follow_body_yaw:
                self._head_yaw = max(-1.0, min(1.0, self._body_yaw * self.head_yaw_follow_ratio))
        self.update_pose()
        return self

    def set_chest(self, tilt: float = 0.0, yaw: float = 0.0) -> "_RigFKMixin":
        """Tilts/twists the upper chest spine bone relative to the pelvis."""
        self._rig_chest_tilt = max(-25.0, min(25.0, float(tilt)))
        self._rig_chest_yaw = max(-1.0, min(1.0, float(yaw)))
        self.update_pose()
        return self

    def set_head_follow(self, weight: float = 0.35) -> "_RigFKMixin":
        """Sets Rigify-style `Head Follow` rotation isolation (`0.0`=horizon lock, `1.0`=follows chest)."""
        self._rig_head_follow = max(0.0, min(1.0, float(weight)))
        self.update_pose()
        return self

    def set_foot_ik(
        self, side: str = "both", target: Optional[Tuple[float, float]] = None,
        pinned: bool = True, roll: float = 0.0,
    ) -> "_RigFKMixin":
        """Pins foot ankle(s) to world floor or explicit coordinates with Soft-IK knees & heel/toe roll."""
        if not hasattr(self, "_foot_ik"):
            self._init_rigify_state()
        s_low = str(side).strip().lower()
        sides = ("L", "R") if s_low in ("both", "all") else (("L",) if s_low.startswith("l") else ("R",))
        for sk in sides:
            self._foot_ik[sk] = {"pinned": bool(pinned), "target": target, "roll": float(roll)}
        self.update_pose()
        return self

    def clear_foot_ik(self, side: str = "both") -> "_RigFKMixin":
        """Releases Foot IK pinning back to pure FK leg angles."""
        return self.set_foot_ik(side=side, target=None, pinned=False, roll=0.0)

    def set_arm_ik(
        self,
        side: str,
        target: Optional[Tuple[float, float]],
        weight: float = 1.0,
        soft: bool = True,
        wrist_mode: str = "local",
        wrist_deg: Optional[float] = None,
        pole_sign: Optional[float] = None,
    ) -> "_RigFKMixin":
        """Sets Soft-IK world target, FK/IK blend weight `[0..1]`, and `'local'|'world'` wrist isolation."""
        if not hasattr(self, "_arm_ik"):
            self._init_rigify_state()
        sk = "L" if str(side).strip().lower().startswith("l") else "R"
        mode = "world" if str(wrist_mode).strip().lower() == "world" else "local"
        self._arm_ik[sk] = {
            "target": target,
            "weight": max(0.0, min(1.0, float(weight))),
            "soft": bool(soft),
            "wrist_mode": mode,
            "wrist_deg": None if wrist_deg is None else float(wrist_deg),
            "pole_sign": None if pole_sign is None else (1.0 if float(pole_sign) >= 0.0 else -1.0),
        }
        self.update_pose()
        return self

    def clear_arm_ik(self, side: str = "both") -> "_RigFKMixin":
        """Releases Arm IK targets back to FK / procedural speech control."""
        if not hasattr(self, "_arm_ik"):
            self._init_rigify_state()
        s_low = str(side).strip().lower()
        sides = ("L", "R") if s_low in ("both", "all") else (("L",) if s_low.startswith("l") else ("R",))
        for sk in sides:
            self._arm_ik[sk] = {"target": None, "weight": 0.0, "soft": True, "wrist_mode": "local", "wrist_deg": None, "pole_sign": None}
        self.update_pose()
        return self

    def set_wrist(
        self,
        side: str = "both",
        flex_deg: Optional[float] = None,
        dev_deg: Optional[float] = None,
        pronate_deg: Optional[float] = None,
    ) -> "_RigFKMixin":
        """Sets anatomical 3D wrist curl, deviation, and/or forearm pronation (0-twist elliptical ROM clamped).

        Args:
            side: ``"left"``/``"L"``, ``"right"``/``"R"``, or ``"both"``.
            flex_deg: Palmar curl (``+`` up to ``+75°``) or dorsal extension (``-`` down to ``-70°``).
            dev_deg: Ulnar deviation toward pinky (``+`` up to ``+35°``) or radial toward thumb (``-`` down to ``-22°``).
            pronate_deg: Optional absolute forearm pronation/supination override in ``[-160°, +60°]``
                (``None`` keeps pose-driven automatic pronation).
        """
        if not hasattr(self, "_wrist_ctrl"):
            self._init_rigify_state()
        s_low = str(side).strip().lower()
        sides = ("L", "R") if s_low in ("both", "all") else (("L",) if s_low.startswith("l") else ("R",))
        for sk in sides:
            cur = self._wrist_ctrl.setdefault(sk, {"flex_deg": 0.0, "dev_deg": 0.0, "pronate_deg": None})
            if flex_deg is not None:
                cur["flex_deg"] = max(-70.0, min(75.0, float(flex_deg)))
            if dev_deg is not None:
                cur["dev_deg"] = max(-22.0, min(35.0, float(dev_deg)))
            if pronate_deg is not None:
                cur["pronate_deg"] = max(-160.0, min(60.0, float(pronate_deg)))
        return self

    def clear_wrist(self, side: str = "both") -> "_RigFKMixin":
        """Resets manual 3D wrist curl, deviation, and pronation overrides back to pose defaults."""
        if not hasattr(self, "_wrist_ctrl"):
            self._init_rigify_state()
        s_low = str(side).strip().lower()
        sides = ("L", "R") if s_low in ("both", "all") else (("L",) if s_low.startswith("l") else ("R",))
        for sk in sides:
            self._wrist_ctrl[sk] = {"flex_deg": 0.0, "dev_deg": 0.0, "pronate_deg": None}
        return self

    def _compute_gaze_offset(
        self,
        target_pos: Tuple[float, float],
        camera: Any,
        surface: Optional[Surface],
    ) -> Tuple[float, float]:
        """Computes clamped pupil travel offset toward a target coordinate in local eye space."""
        eye_l = self.facial_features.get("eye_L")
        eye_r = self.facial_features.get("eye_R")
        if eye_l and eye_r:
            ex = (eye_l.pos[0] + eye_r.pos[0]) * 0.5
            ey = (eye_l.pos[1] + eye_r.pos[1]) * 0.5
        else:
            ex, ey = self.x, self.y - self.scale_factor * 0.75 * self.scale

        use_resolved = (
            getattr(target_pos[0], "_is_screen_space", False)
            or getattr(target_pos[1], "_is_screen_space", False)
            or camera is not None
        )
        eff_sc = self.scale
        if use_resolved:
            ex, ey = self.resolve_point(ex, ey, surface, camera)
            _, _, eff_sc = self.resolve_screen_transform(surface, camera)

        dx = float(target_pos[0]) - float(ex)
        dy = float(target_pos[1]) - float(ey)
        head_p = self.body_parts.get("head")
        eff_head_rot = float(head_p.rotation) if head_p is not None else (self.rotation + float(self.joint_angles.get("head", 0.0)))
        if abs(eff_head_rot) > 1e-4:
            rad = math.radians(-eff_head_rot)
            cos_r, sin_r = math.cos(rad), math.sin(rad)
            dx, dy = dx * cos_r - dy * sin_r, dx * sin_r + dy * cos_r

        dist = math.hypot(dx, dy)
        if dist <= 1e-3:
            return (0.0, 0.0)

        eye_rx = getattr(eye_l, "rx", 0.064 * self.scale_factor) if eye_l else 0.064 * self.scale_factor
        eye_ry = getattr(eye_l, "ry", 0.048 * self.scale_factor) if eye_l else 0.048 * self.scale_factor
        pupil_r = self.facial_features["pupil_L"].radius if "pupil_L" in self.facial_features else 0.018 * self.scale_factor
        margin = max(1.2, 0.007 * self.scale_factor * 0.95)
        rx_lim = max(1.5, (eye_rx - pupil_r - margin) * 0.78)
        ry_lim = max(1.2, (eye_ry - pupil_r - margin) * 0.85)
        ux, uy = dx / dist, dy / dist
        ell_r = 1.0 / math.hypot(ux / rx_lim, uy / ry_lim)
        ref_dist = max(1.0, self.scale_factor * 1.5 * max(0.05, eff_sc))
        factor = min(1.0, dist / ref_dist)
        return (ux * ell_r * factor, uy * ell_r * factor)

    def look_at(
        self,
        target_pos: Optional[Tuple[float, float]],
        camera: Any = None,
        surface: Optional[Surface] = None,
        weight: Optional[float] = None,
        smooth: Union[bool, float] = False,
        speed: float = 12.0,
    ) -> "_RigFKMixin":
        """Directs eye gaze toward a target point with optional blending or smooth damping."""
        self.update_pose()
        target_offset = self._compute_gaze_offset(target_pos, camera, surface) if target_pos is not None else (0.0, 0.0)

        if weight is not None:
            w = max(0.0, min(1.0, float(weight)))
            self._gaze_offset = (target_offset[0] * w, target_offset[1] * w)
        elif smooth:
            if isinstance(smooth, (int, float)) and not isinstance(smooth, bool):
                alpha = max(0.0, min(1.0, float(smooth)))
            else:
                now = _time.monotonic()
                dt = min(0.1, max(1.0 / 120.0, now - self._last_gaze_time)) if self._last_gaze_time is not None else (1.0 / 30.0)
                self._last_gaze_time = now
                alpha = 1.0 - math.exp(-max(0.5, float(speed)) * dt)
            cur_x, cur_y = getattr(self, "_gaze_offset", (0.0, 0.0))
            self._gaze_offset = (
                cur_x + (target_offset[0] - cur_x) * alpha,
                cur_y + (target_offset[1] - cur_y) * alpha,
            )
        else:
            self._gaze_offset = target_offset

        self.update_pose()
        return self

    def _resolve_coord_pointing(
        self,
        target: Any,
        arm_pref: str,
        elbow_bend: float,
        camera: Any,
        surface: Optional[Surface],
    ) -> Tuple[str, float, float]:
        """Resolves arm side and pointing joint angles for a 2D coordinate target."""
        tx, ty = float(target[0]), float(target[1])
        use_resolved = (
            getattr(target[0], "_is_screen_space", False)
            or getattr(target[1], "_is_screen_space", False)
            or camera is not None
        )
        cx, cy = self.resolve_point(self.x, self.y, surface, camera) if use_resolved else (self.x, self.y)
        dx_body = tx - cx
        dy_body = ty - cy
        if abs(self.rotation) > 1e-4:
            rad = math.radians(-self.rotation)
            dx_loc = dx_body * math.cos(rad) - dy_body * math.sin(rad)
        else:
            dx_loc = dx_body
        chosen = _pick_arm_pref(arm_pref, "right" if dx_loc >= 0.0 else "left")

        is_right = chosen == "right"
        sh_part = self.body_parts.get("upper_arm_R" if is_right else "upper_arm_L")
        lo_part = self.body_parts.get("lower_arm_R" if is_right else "lower_arm_L")
        sx, sy = sh_part.pos if sh_part is not None else (self.x, self.y)
        if use_resolved:
            sx, sy = self.resolve_point(sx, sy, surface, camera)
        l1 = (sh_part.length * self.scale) if sh_part is not None else 0.0
        l2 = (lo_part.length * self.scale) if lo_part is not None else 0.0
        ang = math.degrees(math.atan2(ty - sy, tx - sx)) - self.rotation
        bend = float(elbow_bend) * (-1.0 if is_right else 1.0)
        max_reach = l1 + l2
        dist_pt = math.hypot(tx - sx, ty - sy)
        if l1 > 1e-3 and l2 > 1e-3 and dist_pt < max_reach * 0.98 and abs(elbow_bend) <= 1e-3 and not use_resolved:
            bend_s = (1.0 if is_right else -1.0) if abs(tx - sx) < 1e-3 else (1.0 if (tx - sx) >= 0.0 else -1.0)
            sh_w, el_w, _ = solve_two_bone_soft_ik((sx, sy), (tx, ty), l1, l2, bend_sign=bend_s, soft_ratio=0.90)
            sh_ik, el_ik = sh_w - self.rotation, el_w - self.rotation
            # Smoothly feather Soft-IK into straight pointing over [0.88..0.98] reach instead of snapping at 0.96
            edge = max(0.0, min(1.0, (dist_pt / max_reach - 0.88) / 0.10))
            t_fade = edge * edge * (3.0 - 2.0 * edge)
            if t_fade > 1e-4:
                return chosen, self._lerp_angle_deg(sh_ik, ang, t_fade), self._lerp_angle_deg(el_ik, ang + bend, t_fade)
            return chosen, sh_ik, el_ik
        return chosen, ang, ang + bend

    def _resolve_pointing_spec(
        self,
        target: Any = "right",
        arm: str = "auto",
        angles: Optional[Tuple[float, float]] = None,
        elbow_bend: float = 0.0,
        camera: Any = None,
        surface: Optional[Surface] = None,
    ) -> Tuple[str, float, float]:
        """Resolves pointing arm and target joint angles from point, string, or angle pair."""
        self.update_pose()
        arm_pref = str(arm).strip().lower()

        if angles is not None:
            sh_deg, el_deg = float(angles[0]), float(angles[1])
            norm = ((sh_deg + 180.0) % 360.0) - 180.0
            return _pick_arm_pref(arm_pref, "right" if -90.0 <= norm <= 90.0 else "left"), sh_deg, el_deg

        if isinstance(target, (tuple, list)) and len(target) >= 2:
            return self._resolve_coord_pointing(target, arm_pref, elbow_bend, camera, surface)

        if isinstance(target, (int, float)):
            ang = float(target) - self.rotation
            norm = ((ang + 180.0) % 360.0) - 180.0
            chosen = _pick_arm_pref(arm_pref, "right" if -90.0 <= norm <= 90.0 else "left")
            bend = float(elbow_bend) * (-1.0 if chosen == "right" else 1.0)
            return chosen, ang, ang + bend

        dir_str = str(target).strip().lower().replace("-", "_").replace(" ", "_")
        if dir_str == "up":
            return _pick_arm_pref(arm_pref, "right"), -90.0, -90.0
        if dir_str in _DIRECTION_MAP:
            default_arm, sh_deg, el_deg = _DIRECTION_MAP[dir_str]
            return _pick_arm_pref(arm_pref, default_arm), sh_deg, el_deg

        chosen = "left" if dir_str.startswith("l") or arm_pref.startswith("l") else "right"
        ang = 180.0 if chosen == "left" else 0.0
        return chosen, ang, ang

    def point_at(
        self,
        target: Any = "right",
        arm: str = "auto",
        weight: Optional[float] = None,
        angles: Optional[Tuple[float, float]] = None,
        elbow_bend: float = 0.0,
        camera: Any = None,
        surface: Optional[Surface] = None,
    ) -> "_RigFKMixin":
        """Smoothly or directly points an arm toward a point, direction string, or angles."""
        if target is None and angles is None:
            return self.stop_pointing(immediate=(weight is not None and float(weight) <= 0.0))

        chosen, target_sh, target_el = self._resolve_pointing_spec(
            target=target, arm=arm, angles=angles, elbow_bend=elbow_bend, camera=camera, surface=surface,
        )
        self._pointing_target = target
        self._pointing_arm = arm
        self._pointing_resolved_arm = chosen
        self._pointing_angles = (target_sh, target_el)
        self._pointing_elbow_bend = float(elbow_bend)
        self._pointing_camera = camera
        self._pointing_surface = surface

        sh_key = "shoulder_R" if chosen == "right" else "shoulder_L"
        el_key = "elbow_R" if chosen == "right" else "elbow_L"
        self._pose_override_joints.discard(sh_key)
        self._pose_override_joints.discard(el_key)

        if weight is not None:
            w = max(0.0, min(1.0, float(weight)))
            w_e = w * w * w * (10.0 + w * (-15.0 + 6.0 * w))
            self._pointing_weight = w
            self._pointing_weight_manual = True
            self._pointing_active = w > 0.0
            cur_sh = self._lerp_angle_deg(self.DEFAULT_JOINT_ANGLES[sh_key], target_sh, w)
            cur_el = self._lerp_angle_deg(self.DEFAULT_JOINT_ANGLES[el_key], target_el, w)
            hand_key = "hand_R" if chosen == "right" else "hand_L"
            blend_attr = "_hand_blend_R" if chosen == "right" else "_hand_blend_L"
            self.set_pose({sh_key: cur_sh, el_key: cur_el, hand_key: HandPose.POINT if w_e >= 0.5 else HandPose.RELAXED}, lock_overrides=False)
            if 1e-4 < w_e < 0.9999:
                setattr(self, blend_attr, (HandPose.RELAXED, None, HandPose.POINT, None, w_e))
            else:
                setattr(self, blend_attr, None)
        else:
            self._pointing_weight_manual = False
            self._pointing_active = True
        return self

    def stop_pointing(self, immediate: bool = False) -> "_RigFKMixin":
        """Stops pointing, returning smoothly to idle or immediately resetting the arm."""
        self._pointing_active = False
        self._pointing_weight_manual = False
        chosen = getattr(self, "_pointing_resolved_arm", "right")
        sh_key = "shoulder_R" if chosen == "right" else "shoulder_L"
        el_key = "elbow_R" if chosen == "right" else "elbow_L"
        hand_key = "hand_R" if chosen == "right" else "hand_L"
        self._pose_override_joints.discard(sh_key)
        self._pose_override_joints.discard(el_key)
        if immediate:
            self._pointing_weight = 0.0
            self._pointing_target = None
            self.set_pose({
                sh_key: self.DEFAULT_JOINT_ANGLES[sh_key],
                el_key: self.DEFAULT_JOINT_ANGLES[el_key],
                hand_key: HandPose.RELAXED,
            }, lock_overrides=False)
        return self

    def pose_thinking(self) -> "_RigFKMixin":
        """Positions left hand resting under chin in a contemplative thinking pose."""
        self._reset_dynamic_pose_state()
        self.set_expression(Expression.THINKING, force=True, weight=1.0)
        self.animate_idle(0.0, thinking_weight=1.0)
        self._last_idle_time = None
        self.update_pose()
        return self

    def pose_waving(self, arm: Any = "right") -> "_RigFKMixin":
        """Positions the specified arm in a friendly chest-to-head height waving gesture."""
        self._reset_dynamic_pose_state({"shoulder_L", "elbow_L", "shoulder_R", "elbow_R"})
        idle = self.DEFAULT_JOINT_ANGLES
        if str(arm).lower().startswith("r"):
            pose = {
                "shoulder_R": -14.0, "elbow_R": -102.0, "hand_R": HandPose.OPEN,
                "shoulder_L": idle["shoulder_L"], "elbow_L": idle["elbow_L"], "hand_L": HandPose.RELAXED,
            }
        else:
            pose = {
                "shoulder_L": -166.0, "elbow_L": -78.0, "hand_L": HandPose.OPEN,
                "shoulder_R": idle["shoulder_R"], "elbow_R": idle["elbow_R"], "hand_R": HandPose.RELAXED,
            }
        return self.set_pose(pose)

    def pose_explaining(self) -> "_RigFKMixin":
        """Positions both arms in an open forward-presenting gesture at lower-chest height."""
        self._reset_dynamic_pose_state({"shoulder_L", "elbow_L", "shoulder_R", "elbow_R"})
        return self.set_pose({
            "shoulder_L": 128.0, "elbow_L": 18.0, "hand_L": HandPose.OPEN,
            "shoulder_R": 52.0, "elbow_R": 162.0, "hand_R": HandPose.OPEN,
        })

    def _solve_hands_on_hips_angles(self) -> Tuple[float, float, float, float]:
        """Solves archetype-aware two-bone IK so both hands rest cleanly onto the lateral waist crest."""
        if not all(k in self.body_parts for k in ("upper_arm_L", "lower_arm_L", "upper_arm_R", "lower_arm_R")):
            return 152.0, 54.0, 28.0, 126.0
        l1_l = float(self.body_parts["upper_arm_L"].length) * self.scale
        l2_l = float(self.body_parts["lower_arm_L"].length) * self.scale
        l1_r = float(self.body_parts["upper_arm_R"].length) * self.scale
        l2_r = float(self.body_parts["lower_arm_R"].length) * self.scale
        if l1_l <= 1e-6 or l2_l <= 1e-6 or l1_r <= 1e-6 or l2_r <= 1e-6:
            return 152.0, 54.0, 28.0, 126.0
        tw = float(self._torso_w) * self.scale
        th = float(self._torso_h) * self.scale
        sh_x = self._get_shoulder_x(tw)
        sh_y = self._get_shoulder_y(th)
        from ..three_d.manifold import _compute_torso_profile_envelope
        t_specs = _get_shoulder_specs(tw, th, 0.0, self.config)
        td_b = max(tw * 0.34, th * 0.23)
        _, hw_w, hw_h, _, _, _, _, _, _, _, _, _ = _compute_torso_profile_envelope(
            self.config, float(t_specs[2]), td_b, cc_t=1.0,
        )
        flank_x = 0.60 * hw_w + 0.40 * hw_h
        ua_t = float(self.body_parts["upper_arm_L"].thickness) * self.scale
        hip_x = flank_x + ua_t * 0.14
        hip_y = 0.25 * th
        sh_l, el_l, _ = solve_two_bone_soft_ik((-sh_x, sh_y), (-hip_x, hip_y), l1_l, l2_l, bend_sign=1.0, soft_ratio=0.92)
        sh_r, el_r, _ = solve_two_bone_soft_ik((+sh_x, sh_y), (+hip_x, hip_y), l1_r, l2_r, bend_sign=-1.0, soft_ratio=0.92)
        return sh_l, el_l, sh_r, el_r

    def _solve_crossed_arms_angles(self) -> Tuple[float, float, float, float]:
        """Solves archetype-aware two-bone IK so crossed forearms hug the opposite inner bicep."""
        if not all(k in self.body_parts for k in ("upper_arm_L", "lower_arm_L", "upper_arm_R", "lower_arm_R")):
            return 94.0, -12.0, 86.0, 176.0
        l1_l = float(self.body_parts["upper_arm_L"].length) * self.scale
        l2_l = float(self.body_parts["lower_arm_L"].length) * self.scale
        l1_r = float(self.body_parts["upper_arm_R"].length) * self.scale
        l2_r = float(self.body_parts["lower_arm_R"].length) * self.scale
        if l1_l <= 1e-6 or l2_l <= 1e-6 or l1_r <= 1e-6 or l2_r <= 1e-6:
            return 94.0, -12.0, 86.0, 176.0
        tw = float(self._torso_w) * self.scale
        th = float(self._torso_h) * self.scale
        sh_x = self._get_shoulder_x(tw)
        sh_y = self._get_shoulder_y(th)
        arm_r_px = float(getattr(self.body_parts["upper_arm_L"], "cap_radius", 0.088 * self.scale_factor)) * self.scale
        # Stack Left (over) forearm snugly above Right (under) forearm scaled by actual sleeve/arm radius
        y_l = -0.045 * th
        y_r = y_l + max(0.068 * th, 1.06 * arm_r_px)
        cross_x_l = max(0.24 * tw, 0.56 * sh_x)
        cross_x_r = max(0.20 * tw, 0.48 * sh_x)
        sh_l, el_l, _ = solve_two_bone_soft_ik((-sh_x, sh_y), (+cross_x_l, y_l), l1_l, l2_l, bend_sign=1.0, soft_ratio=0.92)
        sh_r, el_r, _ = solve_two_bone_soft_ik((+sh_x, sh_y), (-cross_x_r, y_r), l1_r, l2_r, bend_sign=-1.0, soft_ratio=0.92)
        return sh_l, el_l, sh_r, el_r

    def pose_hands_on_hips(self) -> "_RigFKMixin":
        """Positions both hands akimbo cleanly onto the lateral waist/hip crest."""
        self._reset_dynamic_pose_state({"shoulder_L", "elbow_L", "shoulder_R", "elbow_R"})
        sh_l, el_l, sh_r, el_r = self._solve_hands_on_hips_angles()
        return self.set_pose({
            "shoulder_L": sh_l, "elbow_L": el_l, "hand_L": HandPose.FIST,
            "shoulder_R": sh_r, "elbow_R": el_r, "hand_R": HandPose.FIST,
        })

    def pose_pointing(
        self,
        direction: Any = "right",
        arm: str = "auto",
        weight: float = 1.0,
        camera: Any = None,
        surface: Optional[Surface] = None,
    ) -> "_RigFKMixin":
        """Extends an arm pointing from its true shoulder pivot toward a direction or target."""
        self._thinking_weight = 0.0
        chosen, _, _ = self._resolve_pointing_spec(direction, arm=arm, camera=camera, surface=surface)
        idle = self.DEFAULT_JOINT_ANGLES
        other_sh = "shoulder_L" if chosen == "right" else "shoulder_R"
        other_el = "elbow_L" if chosen == "right" else "elbow_R"
        other_hand = "hand_L" if chosen == "right" else "hand_R"
        self._pose_override_joints.discard(other_sh)
        self._pose_override_joints.discard(other_el)
        self.set_pose({
            other_sh: idle[other_sh],
            other_el: idle[other_el],
            other_hand: HandPose.RELAXED,
        }, lock_overrides=False)
        return self.point_at(direction, arm=arm, weight=weight, camera=camera, surface=surface)

    def pose_crossed_arms(self) -> "_RigFKMixin":
        """Folds both arms naturally in an asymmetric X-cross hugging opposite biceps."""
        self._reset_dynamic_pose_state({"shoulder_L", "elbow_L", "shoulder_R", "elbow_R"})
        sh_l, el_l, sh_r, el_r = self._solve_crossed_arms_angles()
        return self.set_pose({
            "shoulder_L": sh_l, "elbow_L": el_l, "hand_L": HandPose.RELAXED,
            "shoulder_R": sh_r, "elbow_R": el_r, "hand_R": HandPose.RELAXED,
        })

    def _pose_single_hand_preset(self, arm: str, sh_r: float, el_r: float, hand_pose: HandPose) -> "_RigFKMixin":
        """Shared single-arm preset helper mirroring upper-limb angles onto left or right."""
        side = _pick_arm_pref(str(arm).strip().lower(), "right")
        self._reset_dynamic_pose_state({"shoulder_L", "elbow_L", "shoulder_R", "elbow_R"})
        idle = self.DEFAULT_JOINT_ANGLES
        if side == "right":
            return self.set_pose({
                "shoulder_R": sh_r, "elbow_R": el_r, "hand_R": hand_pose,
                "shoulder_L": idle["shoulder_L"], "elbow_L": idle["elbow_L"], "hand_L": HandPose.RELAXED,
            })
        return self.set_pose({
            "shoulder_L": 180.0 - sh_r, "elbow_L": 180.0 - el_r if el_r >= 0.0 else -180.0 - el_r, "hand_L": hand_pose,
            "shoulder_R": idle["shoulder_R"], "elbow_R": idle["elbow_R"], "hand_R": HandPose.RELAXED,
        })

    def pose_thumbs_up(self, arm: str = "right") -> "_RigFKMixin":
        """Raises an arm cleanly at chest/shoulder height in a crisp thumbs-up approval gesture."""
        return self._pose_single_hand_preset(arm, 22.0, -38.0, HandPose.THUMBS_UP)

    def pose_peace(self, arm: str = "right") -> "_RigFKMixin":
        """Presents a raised V-sign victory/peace gesture with the opposite arm relaxed."""
        return self._pose_single_hand_preset(arm, 16.0, -54.0, HandPose.PEACE)

    def pose_pinch(self, arm: str = "right") -> "_RigFKMixin":
        """Raises a focused thumb-to-index precision pinch gesture at upper-chest height."""
        return self._pose_single_hand_preset(arm, 38.0, -24.0, HandPose.PINCH)

    def pose_grip(self, arm: str = "right") -> "_RigFKMixin":
        """Holds the arm at mid-torso height with a clean prop/handle grip hand."""
        return self._pose_single_hand_preset(arm, 48.0, -12.0, HandPose.GRIP)

    def _resolve_pose_spec(self, pose: Union[str, Dict[str, Any]]) -> Dict[str, Any]:
        """Resolves a pose name or partial joint dictionary into a canonical joint/hand pose dict."""
        idle = self.DEFAULT_JOINT_ANGLES
        if isinstance(pose, dict):
            return dict(pose)
        key = str(pose).strip().lower().replace("-", "_").replace(" ", "_")
        if key in ("neutral", "idle", "default", "rest"):
            return {**idle, "hand_L": HandPose.RELAXED, "hand_R": HandPose.RELAXED}
        if key in ("explaining", "explain", "open"):
            return {**idle, "shoulder_L": 128.0, "elbow_L": 18.0, "hand_L": HandPose.OPEN, "shoulder_R": 52.0, "elbow_R": 162.0, "hand_R": HandPose.OPEN}
        if key in ("waving", "wave", "wave_right"):
            return {**idle, "shoulder_R": -14.0, "elbow_R": -102.0, "hand_R": HandPose.OPEN, "hand_L": HandPose.RELAXED}
        if key in ("waving_left", "wave_left"):
            return {**idle, "shoulder_L": -166.0, "elbow_L": -78.0, "hand_L": HandPose.OPEN, "hand_R": HandPose.RELAXED}
        if key in ("hips", "hands_on_hips", "akimbo"):
            sh_l, el_l, sh_r, el_r = self._solve_hands_on_hips_angles()
            return {**idle, "shoulder_L": sh_l, "elbow_L": el_l, "hand_L": HandPose.FIST, "shoulder_R": sh_r, "elbow_R": el_r, "hand_R": HandPose.FIST}
        if key in ("crossed", "crossed_arms"):
            sh_l, el_l, sh_r, el_r = self._solve_crossed_arms_angles()
            return {**idle, "shoulder_L": sh_l, "elbow_L": el_l, "hand_L": HandPose.RELAXED, "shoulder_R": sh_r, "elbow_R": el_r, "hand_R": HandPose.RELAXED}
        if key in ("thumbs_up", "thumbs_up_right"):
            return {**idle, "shoulder_R": 22.0, "elbow_R": -38.0, "hand_R": HandPose.THUMBS_UP, "hand_L": HandPose.RELAXED}
        if key == "thumbs_up_left":
            return {**idle, "shoulder_L": 158.0, "elbow_L": -142.0, "hand_L": HandPose.THUMBS_UP, "hand_R": HandPose.RELAXED}
        if key in ("peace", "peace_right", "victory", "victory_right"):
            return {**idle, "shoulder_R": 16.0, "elbow_R": -54.0, "hand_R": HandPose.PEACE, "hand_L": HandPose.RELAXED}
        if key in ("peace_left", "victory_left"):
            return {**idle, "shoulder_L": 164.0, "elbow_L": -126.0, "hand_L": HandPose.PEACE, "hand_R": HandPose.RELAXED}
        if key in ("pinch", "pinch_right"):
            return {**idle, "shoulder_R": 38.0, "elbow_R": -24.0, "hand_R": HandPose.PINCH, "hand_L": HandPose.RELAXED}
        if key == "pinch_left":
            return {**idle, "shoulder_L": 142.0, "elbow_L": -156.0, "hand_L": HandPose.PINCH, "hand_R": HandPose.RELAXED}
        if key in ("grip", "grip_right"):
            return {**idle, "shoulder_R": 48.0, "elbow_R": -12.0, "hand_R": HandPose.GRIP, "hand_L": HandPose.RELAXED}
        if key == "grip_left":
            return {**idle, "shoulder_L": 132.0, "elbow_L": -168.0, "hand_L": HandPose.GRIP, "hand_R": HandPose.RELAXED}
        if key in ("thinking", "think"):
            th_up, th_lo = self._solve_thinking_left_arm_ik(tw_override=1.0) if hasattr(self, "_solve_thinking_left_arm_ik") else (112.0, 26.0)
            return {**idle, "shoulder_L": th_up, "elbow_L": th_lo, "hand_L": HandPose.THINKING, "hand_R": HandPose.RELAXED, "thinking_weight": 1.0}
        if key in ("point", "point_right", "pointing_right"):
            return {**idle, "shoulder_R": 8.0, "elbow_R": -3.0, "hand_R": HandPose.POINT, "hand_L": HandPose.RELAXED}
        if key in ("point_left", "pointing_left"):
            return {**idle, "shoulder_L": 172.0, "elbow_L": 183.0, "hand_L": HandPose.POINT, "hand_R": HandPose.RELAXED}
        return {**idle, "hand_L": HandPose.RELAXED, "hand_R": HandPose.RELAXED}

    def blend_poses(
        self,
        pose_a: Union[str, Dict[str, Any]],
        pose_b: Union[str, Dict[str, Any]],
        t: float,
        *,
        lock_overrides: bool = True,
    ) -> "_RigFKMixin":
        """Statelessly blends two named/dict poses via C2 quintic smoothstep ($6t^5 - 15t^4 + 10t^3$)."""
        x = max(0.0, min(1.0, float(t)))
        w = x * x * x * (10.0 + x * (-15.0 + 6.0 * x))
        pa = self._resolve_pose_spec(pose_a)
        pb = self._resolve_pose_spec(pose_b)
        idle = self.DEFAULT_JOINT_ANGLES

        blend_dict: Dict[str, Any] = {}
        for j_name in self._JOINT_TO_PART:
            if j_name in pa or j_name in pb:
                va = float(pa.get(j_name, idle.get(j_name, 0.0)))
                vb = float(pb.get(j_name, idle.get(j_name, 0.0)))
                blend_dict[j_name] = self._lerp_angle_deg(va, vb, w)

        has_hy_blend = ("head_yaw" in pa or "head_yaw" in pb)
        if has_hy_blend:
            ya = float(pa.get("head_yaw", self.head_yaw))
            yb = float(pb.get("head_yaw", ya))
            self._head_yaw = max(-1.0, min(1.0, ya + (yb - ya) * w))
        if "body_yaw" in pa or "body_yaw" in pb:
            ba = float(pa.get("body_yaw", self.body_yaw))
            bb = float(pb.get("body_yaw", ba))
            self._body_yaw = max(-1.0, min(1.0, ba + (bb - ba) * w))
            if not has_hy_blend and self.head_follow_body_yaw:
                self._head_yaw = max(-1.0, min(1.0, self._body_yaw * self.head_yaw_follow_ratio))

        self.set_pose(blend_dict, lock_overrides=lock_overrides)
        self._pointing_active = False
        self._pointing_weight_manual = False

        if "thinking_weight" in pa or "thinking_weight" in pb:
            twa = float(pa.get("thinking_weight", 1.0 if self._coerce_hand_pose(pa.get("hand_L", HandPose.RELAXED)) == HandPose.THINKING else 0.0))
            twb = float(pb.get("thinking_weight", 1.0 if self._coerce_hand_pose(pb.get("hand_L", HandPose.RELAXED)) == HandPose.THINKING else 0.0))
            self._thinking_weight = max(0.0, min(1.0, twa + (twb - twa) * w))

        for hk, blend_attr, open_attr, pose_attr in (
            ("hand_L", "_hand_blend_L", "hand_open_L", "hand_pose_L"),
            ("hand_R", "_hand_blend_R", "hand_open_R", "hand_pose_R"),
        ):
            ok = "hand_open_L" if hk == "hand_L" else "hand_open_R"
            ha = self._coerce_hand_pose(pa.get(hk, getattr(self, pose_attr, HandPose.RELAXED)))
            hb = self._coerce_hand_pose(pb.get(hk, ha))
            oa = pa.get(ok, 1.0 if ha == HandPose.OPEN else (0.0 if ha == HandPose.RELAXED else None))
            ob = pb.get(ok, 1.0 if hb == HandPose.OPEN else (0.0 if hb == HandPose.RELAXED else None))
            if ha != hb or oa != ob:
                setattr(self, pose_attr, hb if w >= 0.5 else ha)
                if {ha, hb} <= {HandPose.RELAXED, HandPose.OPEN}:
                    fa = 0.0 if oa is None else float(oa)
                    fb = 0.0 if ob is None else float(ob)
                    setattr(self, open_attr, max(0.0, min(1.0, fa + (fb - fa) * w)))
                    setattr(self, blend_attr, None)
                else:
                    setattr(self, open_attr, None)
                    setattr(self, blend_attr, (ha, oa, hb, ob, w))
            else:
                setattr(self, pose_attr, hb)
                setattr(self, open_attr, ob)
                setattr(self, blend_attr, None)

        self.update_pose()
        return self

    def blend_expressions(
        self,
        expr_a: Union[Expression, str, Dict[Expression, float]],
        expr_b: Union[Expression, str, Dict[Expression, float]],
        t: float,
        *,
        smile_bias: Optional[float] = None,
        lock_thinking_arm: bool = True,
    ) -> "_RigFKMixin":
        """Statelessly blends two expressions/weight maps via C2 quintic smoothstep ($6t^5 - 15t^4 + 10t^3$)."""
        # Rig L is screen-left (-X, sx_sign=-1), Rig R is screen-right (+X, sx_sign=+1)
        def _resolve_expr_enum(val: Union[Expression, str]) -> Expression:
            if isinstance(val, Expression):
                return val
            key = str(val).strip().upper()
            try:
                return Expression[key]
            except KeyError as exc:
                valid = ", ".join(e.name for e in Expression)
                raise ValueError(f"Unknown expression {val!r}. Valid options: {valid}") from exc

        def _coerce_expr_map(spec: Union[Expression, str, Dict[Expression, float]]) -> Dict[Expression, float]:
            if isinstance(spec, dict):
                out_m: Dict[Expression, float] = {}
                for ek, ev in spec.items():
                    out_m[_resolve_expr_enum(ek)] = float(ev)
                return out_m
            return {_resolve_expr_enum(spec): 1.0}

        x = max(0.0, min(1.0, float(t)))
        w = x * x * x * (10.0 + x * (-15.0 + 6.0 * x))
        ma = _coerce_expr_map(expr_a)
        mb = _coerce_expr_map(expr_b)
        blended: Dict[Expression, float] = {}
        for ex in set(ma) | set(mb):
            blended[ex] = ma.get(ex, 0.0) * (1.0 - w) + mb.get(ex, 0.0) * w
        return self.set_continuous_expression(
            weights=blended,
            smile_bias=smile_bias,
            lock_thinking_arm=lock_thinking_arm,
        )


__all__ = ["_RigFKMixin"]
