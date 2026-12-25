"""
Body part construction, forward-kinematics transform evaluation, expressions, and bounding boxes.
"""

import math
from typing import Any, Dict, List, Optional, Tuple

from .clothing import _get_shirt_mods
from ..palettes import derive_skin_triad
from .._geom_math import _eval_face_shape_mod
from ._prim_base import (
    FEATURE_COLOR,
    MOUTH_COLOR,
    PuppetCircle,
    PuppetEllipse,
    PuppetSegment,
    WHITE,
)
from ._prim_face import PuppetEye, PuppetEyebrow, PuppetHead, PuppetNose
from ._prim_mouths import PuppetFrown, PuppetOpenMouth, PuppetPill, PuppetSmile, PuppetSmirk, PuppetTalkingMouth
from ._prim_torso import PuppetNeck, PuppetTorso, _get_shoulder_specs, get_neck_specs
from ._rig_ik import clamp_bone_angle, evaluate_spine_spline, solve_two_bone_soft_ik
from .._rig_profiles import get_eyebrow_profile
from ..types import BodyType, Expression, HairStyle


def _rotate_2d(vx: float, vy: float, cos_r: float, sin_r: float) -> Tuple[float, float]:
    """Rotates a 2D vector by precomputed cosine and sine."""
    return (vx * cos_r - vy * sin_r, vx * sin_r + vy * cos_r)


class _RigBuilderMixin:
    """Mixin implementing puppet part hierarchy assembly, FK/IK pose solving, and expressions."""

    def _init_rigify_state(self) -> None:
        """Initializes Rigify-style spine, head-follow, foot-IK, and arm-IK rig state."""
        self._rig_hips_offset: Tuple[float, float] = (0.0, 0.0)
        self._rig_pelvis_tilt: float = 0.0
        self._rig_chest_tilt: float = 0.0
        self._rig_chest_yaw: float = 0.0
        self._rig_head_follow: float = 0.35
        self._foot_ik: Dict[str, Dict[str, Any]] = {
            "L": {"pinned": False, "target": None, "roll": 0.0},
            "R": {"pinned": False, "target": None, "roll": 0.0},
        }
        self._arm_ik: Dict[str, Dict[str, Any]] = {
            "L": {"target": None, "weight": 0.0, "soft": True, "wrist_mode": "local", "wrist_deg": None, "pole_sign": None},
            "R": {"target": None, "weight": 0.0, "soft": True, "wrist_mode": "local", "wrist_deg": None, "pole_sign": None},
        }
        self._wrist_ctrl: Dict[str, Dict[str, Optional[float]]] = {
            "L": {"flex_deg": 0.0, "dev_deg": 0.0, "pronate_deg": None},
            "R": {"flex_deg": 0.0, "dev_deg": 0.0, "pronate_deg": None},
        }
        self._resolved_foot_angles: Dict[str, Optional[float]] = {"L": None, "R": None}
        self._clavicle_L_deg: float = 0.0
        self._clavicle_R_deg: float = 0.0
        self._talk_hips_offset: Tuple[float, float] = (0.0, 0.0)
        self._talk_pelvis_tilt: float = 0.0
        self._talk_chest_tilt: float = 0.0
        self._talk_head_pitch: float = 0.0
        self._talk_torso_yaw: float = 0.0
        self._talk_breath: float = 0.0
        self._talk_brow_asym: float = 0.0
        self._talk_hair_lag: float = 0.0
        self._talk_wrist_offsets: Dict[str, float] = {}
        self._talk_gaze_offset: Tuple[float, float] = (0.0, 0.0)

    def _build_head_torso_neck(self, sf: float, cfg: Any, bp: Dict[str, Any], skin: Any) -> Tuple[float, float, float, float]:
        """Creates the head, torso, and neck primitives and returns their dimensions."""
        hw = 0.446 * sf * bp["head_scale"] * cfg.face_width
        hh = 0.482 * sf * bp["head_scale"] * cfg.face_height
        self._head_w, self._head_h = hw, hh
        self.body_parts["head"] = PuppetHead(
            width=hw, height=hh, face_shape=cfg.face_shape, color=skin, config=cfg,
        )

        tw = 0.58 * sf * bp["torso_w"]
        th = 0.76 * sf * bp["torso_h"]
        self._torso_w, self._torso_h = tw, th
        self.body_parts["torso"] = PuppetTorso(
            width=tw, height=th, border_radius=5.5 * sf / 100, color=cfg.shirt_color, config=cfg,
        )

        neck_skin = cfg.get_neck_color() if hasattr(cfg, "get_neck_color") else skin
        self.body_parts["neck"] = PuppetNeck(
            scale_factor=sf, config=cfg, head_w=hw, head_h=hh, torso_w=tw, torso_h=th, color=neck_skin,
        )
        return hw, hh, tw, th

    def _build_limb_parts(self, sf: float, cfg: Any, bp: Dict[str, Any], skin: Any, shirt_mods: Dict[str, Any]) -> None:
        """Creates paired arm and leg segments alongside hand and foot anchors."""
        limb_thick = 0.172 * sf * cfg.limb_thickness * bp.get("limb_thick", 1.0)
        is_child = getattr(cfg, "character_id", "") == "child" or cfg.body_type == BodyType.CHILD
        arm_mul = getattr(cfg, "arm_thickness", 1.0)
        if is_child and arm_mul == 1.0:
            arm_mul = 0.84
        leg_mul = getattr(cfg, "leg_thickness", 1.0)
        if is_child and leg_mul == 1.0:
            leg_mul = 0.80

        arm_thick = limb_thick * 1.02 * arm_mul
        arm_cap_r = arm_thick / 2.0
        hand_cap_r = arm_thick * 0.36
        leg_thick = limb_thick * 1.14 * leg_mul
        leg_cap_r = leg_thick / 2.0

        hand_skin = cfg.get_limb_skin_color() if hasattr(cfg, "get_limb_skin_color") else derive_skin_triad(skin)["limb"]
        arm_col = hand_skin if shirt_mods["sleeveless"] else self._get_arm_shade(cfg.shirt_color, False)
        shoe_col = getattr(cfg, "shoes_color", cfg.pants_color)

        uarm_len = 0.30 * sf * bp["arm_len"]
        larm_len = 0.40 * sf * bp["arm_len"]
        self._base_uarm_len, self._base_larm_len = uarm_len, larm_len
        for side in ("L", "R"):
            self.body_parts[f"upper_arm_{side}"] = PuppetSegment(
                length=uarm_len, thickness=arm_thick, cap_radius=arm_cap_r, color=arm_col,
            )
            self.body_parts[f"lower_arm_{side}"] = PuppetSegment(
                length=larm_len, thickness=arm_thick, cap_radius=arm_cap_r, color=arm_col,
            )
            self.body_parts[f"hand_{side}"] = PuppetCircle(radius=hand_cap_r, color=hand_skin)
            self.body_parts[f"upper_leg_{side}"] = PuppetSegment(
                length=0.50 * sf * bp["leg_len"], thickness=leg_thick, cap_radius=leg_cap_r, color=cfg.pants_color,
            )
            self.body_parts[f"lower_leg_{side}"] = PuppetSegment(
                length=0.48 * sf * bp["leg_len"], thickness=leg_thick, cap_radius=leg_cap_r, color=cfg.pants_color,
            )
            self.body_parts[f"foot_{side}"] = PuppetCircle(radius=leg_cap_r, color=shoe_col)

    def _build_facial_features(self, sf: float, cfg: Any, bp: Dict[str, Any]) -> None:
        """Creates eyes, pupils, eyebrows, and mouth nodes and binds pupil clipping."""
        self.facial_features = {}
        face_mod = 0.60 * cfg.face_width + 0.40 * cfg.face_height
        sf_head = sf * 0.79 * bp.get("head_scale", 1.0) * (0.45 + 0.55 * face_mod)
        self._sf_head = sf_head
        eye_base_r = 0.057 * sf_head * cfg.eye_size
        eye_rx, eye_ry = eye_base_r * 1.18, eye_base_r * 0.88
        self.facial_features["eye_L"] = PuppetEye(rx=eye_rx, ry=eye_ry, is_left=True, color=WHITE, config=cfg)
        self.facial_features["eye_R"] = PuppetEye(rx=eye_rx, ry=eye_ry, is_left=False, color=WHITE, config=cfg)

        pupil_r = 0.019 * sf_head * cfg.eye_size * getattr(cfg, "pupil_size", 1.0)
        self.facial_features["pupil_L"] = PuppetEllipse(rx=pupil_r, ry=pupil_r, color=FEATURE_COLOR, config=cfg)
        self.facial_features["pupil_R"] = PuppetEllipse(rx=pupil_r, ry=pupil_r, color=FEATURE_COLOR, config=cfg)

        prof = get_eyebrow_profile(cfg)
        brow_w = 0.12 * sf_head * prof.get("width_factor", 1.0)
        brow_h = 0.032 * sf_head * prof.get("height_factor", 1.0)
        self.facial_features["brow_L"] = PuppetEyebrow(
            width=brow_w, height=brow_h, is_left=True, color=FEATURE_COLOR, config=cfg,
        )
        self.facial_features["brow_R"] = PuppetEyebrow(
            width=brow_w, height=brow_h, is_left=False, color=FEATURE_COLOR, config=cfg,
        )
        mw_mul = max(0.75, min(1.30, float(getattr(cfg, "mouth_width", 1.0))))
        self.facial_features["mouth"] = PuppetPill(
            width=0.128 * sf_head * mw_mul, height=0.027 * sf_head, color=MOUTH_COLOR, config=cfg,
        )
        self.facial_features["nose"] = PuppetNose(
            head_w=self._head_w, head_h=self._head_h, color=cfg.get_skin(), config=cfg,
        )

        self.facial_features["eye_L"].pupil = self.facial_features["pupil_L"]
        self.facial_features["eye_R"].pupil = self.facial_features["pupil_R"]
        self.facial_features["pupil_L"].visible = False
        self.facial_features["pupil_R"].visible = False

        for part in self.facial_features.values():
            self.add(part)

    def build_body(self) -> None:
        """Builds all body parts and facial features aligned to current config and scale."""
        sf = self.scale_factor
        cfg = self.config
        bp = self._body_params
        skin = cfg.get_skin()
        shirt_mods = _get_shirt_mods(cfg.shirt_style)
        self.body_parts = {}

        self._build_head_torso_neck(sf, cfg, bp, skin)
        self._build_limb_parts(sf, cfg, bp, skin, shirt_mods)

        keys_order = (
            "neck", "upper_leg_L", "lower_leg_L", "foot_L", "upper_leg_R", "lower_leg_R", "foot_R",
            "torso", "head", "upper_arm_L", "lower_arm_L", "hand_L", "upper_arm_R", "lower_arm_R", "hand_R",
        )
        for key in keys_order:
            if key in self.body_parts:
                self.add(self.body_parts[key])
        for part in self.body_parts.values():
            if part not in self.children:
                self.add(part)

        self._build_facial_features(sf, cfg, bp)
        self.set_expression(Expression.NEUTRAL)

    def _apply_initial_rotations(self) -> None:
        """Applies stored joint_angles plus body rotation across all rigged segments."""
        rot = self.rotation
        if "head" in self.body_parts:
            self.body_parts["head"].rotation = self.joint_angles.get("head", 0.0) + rot
        for joint, part_name in self._JOINT_TO_PART.items():
            if joint != "head" and part_name in self.body_parts:
                self.body_parts[part_name].rotation = self.joint_angles[joint] + rot

    def _transform_point(self, local_x: float, local_y: float, cos_r: float, sin_r: float) -> Tuple[float, float]:
        """Transforms a torso-local coordinate into world space."""
        rx, ry = _rotate_2d(local_x, local_y, cos_r, sin_r)
        return self.x + rx, self.y + ry

    def _get_neck_and_head_y(self, th: float, hh: float, sf: float) -> Tuple[float, float]:
        """Calculates overlapping neck and head vertical offsets anchored to true chin bottom."""
        torso_top = -th * 0.50
        _, _, _, _, visible_neck = get_neck_specs(sf, self.config)
        chin_y = torso_top - visible_neck
        cfg = self.config
        shape_name = cfg.face_shape.value if hasattr(cfg.face_shape, "value") else str(getattr(cfg, "face_shape", "oval")).lower()
        _, chin_y_term = _eval_face_shape_mod(
            shape_name,
            1.0,
            0.0,
            jaw_width=float(getattr(cfg, "jaw_width", 1.0)),
            chin_length=float(getattr(cfg, "chin_length", 1.0)),
            cheek_fullness=float(getattr(cfg, "cheek_fullness", 1.0)),
            forehead_height=float(getattr(cfg, "forehead_height", 1.0)),
        )
        chin_bottom_half_h = hh * 0.50 * max(0.85, float(chin_y_term))
        return (chin_y + torso_top) / 2.0, chin_y - chin_bottom_half_h

    def _get_shoulder_x(self, tw: float) -> float:
        """Returns the lateral shoulder joint anchor offset in torso-local space."""
        return _get_shoulder_specs(tw, self._torso_h, 0.0, self.config)[2]

    def _get_shoulder_y(self, th: float) -> float:
        """Returns the vertical shoulder joint anchor offset in torso-local space."""
        slope_drop = _get_shoulder_specs(self._torso_w, th, 0.0, self.config)[0]
        y_sh_end = -th * 0.5 + slope_drop
        if "upper_arm_L" in self.body_parts and hasattr(self.body_parts["upper_arm_L"], "cap_radius"):
            cap_r = self.body_parts["upper_arm_L"].cap_radius * self.scale
        elif hasattr(self, "_arm_cap_r"):
            cap_r = self._arm_cap_r * self.scale
        else:
            bp = self.config.get_body_params() if hasattr(self.config, "get_body_params") else {}
            sf = getattr(self, "scale_factor", 100.0) * self.scale
            cap_r = (0.172 * sf * bp.get("limb_thick", 1.0) * 1.02) / 2.0
        return y_sh_end + cap_r

    def _resolve_arm_angles(self, upper_key: str, lower_key: str) -> Tuple[float, float]:
        """Resolves arm joint angles with an anatomical elbow-hinge constraint.

        Below/near horizontal, an elbow cannot bend backwards (opposite to anatomical
        flexion). Attempting to rotate the forearm past straight transfers the excess
        rotation onto the shoulder joint so the whole arm pivots cleanly from the shoulder,
        while overhead waves and horizontal biceps poses remain unconstrained.
        """
        upper = self.body_parts[upper_key]
        lower = self.body_parts[lower_key]
        side_k = "L" if upper_key.endswith("_L") else "R"
        aik = (getattr(self, "_arm_ik", None) or {}).get(side_k)
        w_ik = (
            max(0.0, min(1.0, float(aik.get("weight", 0.0))))
            if (aik and aik.get("target") is not None)
            else 0.0
        )
        ik_free = 1.0 - w_ik
        talk_off = getattr(self, "_talk_arm_offsets", None) or {}
        deg_up = upper.rotation + float(talk_off.get(upper_key, 0.0)) * ik_free
        deg_low = lower.rotation + float(talk_off.get(lower_key, 0.0)) * ik_free

        if upper_key in ("upper_arm_L", "upper_arm_R"):
            w_lin = max(0.0, min(1.0, math.sin(math.radians(deg_up - self.rotation)) / 0.32))
            w_hinge = w_lin * w_lin * (3.0 - 2.0 * w_lin)
            diff = ((deg_low - deg_up + 180.0) % 360.0) - 180.0
            inw_sign = -1.0 if upper_key == "upper_arm_L" else 1.0
            flex = diff * inw_sign
            if flex < 0.0 and w_hinge > 0.0:
                deg_up += flex * inw_sign * w_hinge
            elif flex > 168.0:
                deg_low -= (flex - 168.0) * inw_sign
        return deg_up, deg_low

    def _update_limb_pair(self, upper_key: str, lower_key: str, end_key: str, anchor_pos: Tuple[float, float]) -> None:
        """Solves FK positions for an upper/lower segment and terminal effector."""
        upper = self.body_parts[upper_key]
        lower = self.body_parts[lower_key]
        end_part = self.body_parts[end_key]
        upper.pos = anchor_pos
        upper.scale = self.scale

        deg_up, deg_low = self._resolve_arm_angles(upper_key, lower_key)
        ang_up = math.radians(deg_up)
        len_up = upper.length * self.scale
        mid_pos = (anchor_pos[0] + len_up * math.cos(ang_up), anchor_pos[1] + len_up * math.sin(ang_up))
        lower.pos = mid_pos
        lower.scale = self.scale

        ang_low = math.radians(deg_low)
        len_low = lower.length * self.scale
        end_part.pos = (mid_pos[0] + len_low * math.cos(ang_low), mid_pos[1] + len_low * math.sin(ang_low))
        end_part.scale = self.scale

    def _shoulder_compression(self, upper_key: str, is_left: bool) -> float:
        """Returns normalized ``[0..1]`` shoulder elevation and chest compression factor for an arm."""
        upper = self.body_parts.get(upper_key)
        if upper is None:
            return 0.0
        lower_key = "lower_arm_L" if is_left else "lower_arm_R"
        deg_up, _ = self._resolve_arm_angles(upper_key, lower_key)
        u_y = math.sin(math.radians(deg_up - self.rotation))
        abduct = max(0.0, min(1.0, (0.94 - u_y) / 0.94))
        overhead = max(0.0, -u_y)
        return max(0.0, min(1.0, 0.58 * (abduct ** 1.35) + 0.42 * overhead))

    def _apply_shoulder_rhythm(
        self, sh_x: float, sh_y: float, upper_key: str, is_left: bool, torso_h: float = 0.0,
    ) -> Tuple[float, float, float]:
        """Applies anatomical scapulohumeral elevation and inward clavicle compression matched to torso contour."""
        comp = self._shoulder_compression(upper_key, is_left=is_left)
        if comp <= 1e-5:
            return sh_x, sh_y, 0.0
        th_eff = torso_h if torso_h > 1.0 else (getattr(self, "_torso_h", 76.0) * getattr(self, "scale", 1.0))
        dy_lift = -(0.048 * th_eff * comp)
        inward = 1.0 if is_left else -1.0
        dx_tuck = inward * (abs(sh_x) * 0.085 * comp)
        return sh_x + dx_tuck, sh_y + dy_lift, comp

    def _effective_head_yaw(self) -> float:
        """Returns clamped combined head yaw (up to ``[-2.0, 2.0]`` for full 3D profile turnarounds)."""
        base = float(getattr(self, "_head_yaw", getattr(self.config, "head_yaw", 0.0)))
        sway = float(getattr(self, "_talk_yaw_offset", 0.0))
        lim = 2.0 if bool(getattr(getattr(self, "config", None), "head_3d", False)) else 1.0
        return max(-lim, min(lim, base + sway))

    def _arm_torso_coupling(self) -> Tuple[float, float, float, float]:
        """Returns arm elevation and forward-reach asymmetry ``(abd_l, abd_r, reach_l, reach_r)``."""
        def _side(u_key: str, l_key: str, is_left: bool) -> Tuple[float, float]:
            if u_key not in self.body_parts or l_key not in self.body_parts:
                return 0.0, 0.0
            deg_up, deg_low = self._resolve_arm_angles(u_key, l_key)
            arm_rad = math.radians(deg_up - self.rotation)
            u_y = math.sin(arm_rad)
            abd = max(0.0, min(1.0, (0.94 - u_y) / 0.94))
            flex = abs(((deg_low - deg_up + 180.0) % 360.0) - 180.0)
            low_rad = math.radians(deg_low - self.rotation)
            inw = math.cos(low_rad) if is_left else -math.cos(low_rad)
            reach = max(0.0, min(1.0, abd * 0.60 + max(0.0, inw) * 0.42 + min(1.0, flex / 95.0) * 0.22))
            return abd, reach

        abd_l, reach_l = _side("upper_arm_L", "lower_arm_L", True)
        abd_r, reach_r = _side("upper_arm_R", "lower_arm_R", False)
        return abd_l, abd_r, reach_l, reach_r

    def _effective_body_yaw(self) -> float:
        """Returns clamped torso yaw (up to ``[-2.0, 2.0]`` for full 3D profile turnarounds)."""
        base = float(getattr(self, "_body_yaw", getattr(self.config, "body_yaw", 0.0)))
        _, _, reach_l, reach_r = self._arm_torso_coupling()
        talk_y = float(getattr(self, "_talk_torso_yaw", 0.0))
        lim = 2.0 if bool(getattr(getattr(self, "config", None), "head_3d", False)) else 1.0
        return max(-lim, min(lim, base + (reach_l - reach_r) * 0.11 + talk_y))

    def _sync_talking_mouth(self, sf_head: float, m_y: float) -> None:
        """Swaps or updates the parametric 2.5D talking mouth and cranial jaw drop."""
        m_open = getattr(self, "mouth_open", None)
        head = self.body_parts.get("head")
        cur_mouth = self.facial_features.get("mouth")

        if m_open is None:
            if isinstance(cur_mouth, PuppetTalkingMouth):
                self.remove(cur_mouth)
                new_m = self._build_expression_mouth(getattr(self, "expression", Expression.NEUTRAL), sf_head, m_y)
                new_m.scale = self.scale
                self.facial_features["mouth"] = new_m
                self.add(new_m)
            if head is not None:
                head.jaw_drop = 0.0
            return

        op = max(0.0, min(1.0, float(m_open)))
        wf = max(0.65, min(1.35, float(getattr(self, "mouth_width", 1.0))))
        tuck = max(0.0, min(1.0, float(getattr(self, "mouth_lip_tuck", 0.0))))
        explicit_smile = getattr(self, "mouth_smile", None)
        cont_smile = getattr(self, "_continuous_smile_bias", None)
        if explicit_smile is not None and cont_smile is not None:
            emo_override = max(0.0, min(1.0, abs(float(cont_smile)) / 0.25))
            smile = float(explicit_smile) * (1.0 - 0.58 * emo_override) + float(cont_smile)
        elif explicit_smile is not None:
            smile = float(explicit_smile)
        elif cont_smile is not None:
            smile = 0.20 + float(cont_smile)
        else:
            smile = (
                0.58 if getattr(self, "expression", None) == Expression.HAPPY else (
                    -0.25 if getattr(self, "expression", None) in (Expression.SAD, Expression.ANGRY) else 0.36
                )
            )
        v_from = getattr(self, "mouth_viseme_from", None)
        v_to = getattr(self, "mouth_viseme_to", None)
        v_blend = float(getattr(self, "mouth_viseme_blend", 0.0))
        if not isinstance(cur_mouth, PuppetTalkingMouth):
            if cur_mouth is not None:
                self.remove(cur_mouth)
            mw_mul = max(0.75, min(1.30, float(getattr(self.config, "mouth_width", 1.0))))
            cur_mouth = PuppetTalkingMouth(
                width=0.130 * sf_head * mw_mul,
                height=0.056 * sf_head,
                openness=op,
                width_factor=wf,
                smile=smile,
                lip_tuck=tuck,
                viseme_from=v_from,
                viseme_to=v_to,
                viseme_blend=v_blend,
                color=MOUTH_COLOR,
                config=self.config,
            )
            cur_mouth.scale = self.scale
            self.facial_features["mouth"] = cur_mouth
            self.add(cur_mouth)
        else:
            cur_mouth.openness = op
            cur_mouth.width_factor = wf
            cur_mouth.smile = smile
            cur_mouth.lip_tuck = tuck
            cur_mouth.viseme_from = v_from
            cur_mouth.viseme_to = v_to
            cur_mouth.viseme_blend = v_blend
            cur_mouth.scale = self.scale

        self._mouth_offset = (0.0, m_y + (0.002 + op * 0.012) * sf_head)
        if head is not None:
            head.jaw_drop = op * 0.72
        neck = self.body_parts.get("neck")
        if neck is not None:
            neck.jaw_drop = op * 0.72

    def _resolve_mouth_baseline_y(self) -> float:
        """Computes logical mouth center Y aligned to studio 1/3 lower-third & philtrum proportions."""
        cfg = self.config
        return self._head_h * (0.315 + getattr(cfg, "mouth_y_offset", 0.0))

    def _update_face_features(self, eff_head_rot: float) -> None:
        """Updates facial feature world transforms with 2.5D dome parallax, blinks, and talking mouth."""
        head_pos = self.body_parts["head"].pos
        h_rad = math.radians(eff_head_rot)
        h_cos, h_sin = math.cos(h_rad), math.sin(h_rad)
        hw, hh = self._head_w * self.scale, self._head_h * self.scale
        sf_head = getattr(self, "_sf_head", self.scale_factor * 0.95)
        m_y = self._resolve_mouth_baseline_y()
        self._sync_talking_mouth(sf_head, m_y)

        eff_yaw = self._effective_head_yaw()
        eff_pitch = max(-0.5, min(0.5, float(getattr(self, "_talk_head_pitch", 0.0))))
        pitch_dy = -eff_pitch * (hh * 0.026)
        yaw_rad = eff_yaw * 0.48
        y_cos, y_sin = math.cos(yaw_rad), math.sin(yaw_rad)
        z_eye = hw * 0.285
        ex, ey = 0.218 * hw * self.config.eye_spacing, hh * 0.04 + pitch_dy
        ex_l = -ex * y_cos + z_eye * y_sin
        ex_r = ex * y_cos + z_eye * y_sin
        vl = _rotate_2d(ex_l, ey, h_cos, h_sin)
        vr = _rotate_2d(ex_r, ey, h_cos, h_sin)

        eye_L = self.facial_features["eye_L"]
        eye_R = self.facial_features["eye_R"]
        eye_L.pos = (head_pos[0] + vl[0], head_pos[1] + vl[1])
        eye_R.pos = (head_pos[0] + vr[0], head_pos[1] + vr[1])
        eye_L.rotation = eff_head_rot
        eye_R.rotation = eff_head_rot
        # True anatomical orbital-rim slant foreshortening (phi_orbit ~= 10.9 deg): C-infinity smooth with zero clamp kink
        phi_eye = 0.19 * max(0.80, min(1.15, float(self.config.eye_spacing)))
        cos_phi_e = max(0.5, math.cos(phi_eye))
        ys_l = max(0.60, min(1.04, math.cos(yaw_rad - phi_eye) / cos_phi_e))
        ys_r = max(0.60, min(1.04, math.cos(yaw_rad + phi_eye) / cos_phi_e))
        eye_L.yaw_scale = ys_l
        eye_R.yaw_scale = ys_r
        eye_L.head_yaw = eff_yaw
        eye_R.head_yaw = eff_yaw
        blink_amt = float(getattr(self, "blink_amount", 0.0))
        eye_L.blink = blink_amt
        eye_R.blink = blink_amt

        gaze_x, gaze_y = getattr(self, "_gaze_offset", (0.0, 0.0))
        has_explicit_gaze = abs(gaze_x) >= 1e-4 or abs(gaze_y) >= 1e-4
        cfg_obj = getattr(self, "config", None)
        mocap_ec = getattr(self, "_mocap_eye_contact", None)
        camera_lock = bool(mocap_ec) if mocap_ec is not None else (
            bool(getattr(cfg_obj, "eye_contact_camera", True)) if cfg_obj is not None else True
        )
        is_talking = getattr(self, "mouth_open", None) is not None
        if not has_explicit_gaze:
            talk_gx, talk_gy = getattr(self, "_talk_gaze_offset", (0.0, 0.0))
            gaze_x, gaze_y = float(talk_gx), float(talk_gy)
        expr_gx, expr_gy = getattr(self, "_expr_gaze", (0.0, 0.0))
        if camera_lock and is_talking and not has_explicit_gaze:
            # Solo talking presenters hold viewer eye contact even when subtle THINKING expression weights are blended
            expr_gx, expr_gy = 0.0, 0.0
        # Calibrated VOR eye-lock applies ONLY when talking/anchoring (or explicit mocap eye_contact=True);
        # general non-talking yawing keeps pupils centered so eyes look naturally in the head's turned direction
        use_vor = camera_lock and (is_talking or mocap_ec is True) and not has_explicit_gaze
        vor_base_x = (-y_sin * (0.019 * sf_head)) if use_vor else 0.0
        vor_base_y = (-pitch_dy / max(1e-4, self.scale) * 0.14) if use_vor else 0.0
        raw_gy = gaze_y + expr_gy + vor_base_y
        eye_rx = getattr(eye_L, "rx", getattr(eye_L, "radius", 1.0))
        eye_ry = getattr(eye_L, "ry", getattr(eye_L, "radius", 1.0))
        pupil_r = self.facial_features["pupil_L"].radius
        margin = max(1.2, 0.007 * sf_head)
        max_oy = max(0.1, eye_ry - pupil_r - margin)
        iris_sx_c = max(0.65, min(1.0, y_cos))
        # Subtle 3D corneal dome protrusion relative to recessed canthus midpoint when looking along head direction
        cornea_protr_x = (eye_rx * 0.14 * y_sin) if (not use_vor and not has_explicit_gaze) else 0.0
        for side_px, ys_side, pos_v in (("pupil_L", ys_l, vl), ("pupil_R", ys_r, vr)):
            max_ox_s = max(0.1, eye_rx * ys_side - max(pupil_r * 1.35, eye_ry * 0.56) * iris_sx_c - margin)
            gx_s, gy_s = gaze_x + expr_gx + vor_base_x * ys_side + cornea_protr_x, raw_gy
            nd_s = math.hypot(gx_s / max_ox_s, gy_s / max_oy)
            if nd_s > 1.0:
                gx_s /= nd_s
                gy_s /= nd_s
            gxr, gyr = _rotate_2d(gx_s * self.scale, gy_s * self.scale, h_cos, h_sin)
            self.facial_features[side_px].pos = (head_pos[0] + pos_v[0] + gxr, head_pos[1] + pos_v[1] + gyr)

        if hasattr(self, "_brow_L_offset"):
            brow_lift = float(getattr(self, "_talk_brow_lift", 0.0)) * self.scale
            brow_asym = float(getattr(self, "_talk_brow_asym", 0.0))
            asym_px = brow_asym * 2.4 * self.scale
            asym_rot = brow_asym * 1.40
            z_brow = hw * 0.295
            blx = self._brow_L_offset[0] * self.scale * y_cos + z_brow * y_sin
            brx = self._brow_R_offset[0] * self.scale * y_cos + z_brow * y_sin
            bl = _rotate_2d(blx, self._brow_L_offset[1] * self.scale - brow_lift - asym_px + pitch_dy * 0.92, h_cos, h_sin)
            br = _rotate_2d(brx, self._brow_R_offset[1] * self.scale - brow_lift + asym_px + pitch_dy * 0.92, h_cos, h_sin)
            self.facial_features["brow_L"].pos = (head_pos[0] + bl[0], head_pos[1] + bl[1])
            self.facial_features["brow_R"].pos = (head_pos[0] + br[0], head_pos[1] + br[1])
            self.facial_features["brow_L"].rotation = getattr(self, "_base_brow_L_rot", 0.0) - asym_rot - eff_head_rot
            self.facial_features["brow_R"].rotation = getattr(self, "_base_brow_R_rot", 0.0) + asym_rot * 0.45 - eff_head_rot
            self.facial_features["brow_L"].yaw_scale = ys_l
            self.facial_features["brow_R"].yaw_scale = ys_r

        if hasattr(self, "_mouth_offset"):
            z_mouth = hw * 0.335
            mx = self._mouth_offset[0] * self.scale * y_cos + z_mouth * y_sin
            vm = _rotate_2d(mx, self._mouth_offset[1] * self.scale + pitch_dy * 1.00, h_cos, h_sin)
            mouth_feat = self.facial_features["mouth"]
            mouth_feat.pos = (head_pos[0] + vm[0], head_pos[1] + vm[1])
            mouth_feat.rotation = eff_head_rot
            mouth_feat.yaw_scale = max(0.68, min(1.0, y_cos))
            mouth_feat.head_yaw = eff_yaw

        nose_feat = self.facial_features.get("nose")
        if nose_feat is not None:
            nose_feat.head_yaw = eff_yaw
            npx, npy = _rotate_2d(0.0, pitch_dy * 1.14, h_cos, h_sin)
            nose_feat.pos = (head_pos[0] + npx, head_pos[1] + npy)
            nose_feat.rotation = eff_head_rot
            nose_feat.scale = self.scale

    def update_pose(self) -> None:
        """Recalculates all part and facial feature positions from world and 2.5D yaw transforms."""
        # Reset all limb segments from stored FK joint_angles + world rotation before IK / lower-body locks
        for j_name, part_name in self._JOINT_TO_PART.items():
            if j_name != "head" and part_name in self.body_parts:
                self.body_parts[part_name].rotation = float(self.joint_angles.get(j_name, 90.0)) + self.rotation

        sf = self.scale_factor * self.scale
        rad = math.radians(self.rotation)
        cos_r, sin_r = math.cos(rad), math.sin(rad)

        eff_body_yaw = max(-1.0, min(1.0, self._effective_body_yaw() + float(getattr(self, "_rig_chest_yaw", 0.0))))
        eff_head_yaw = self._effective_head_yaw()
        tw_val = max(0.0, min(1.0, float(getattr(self, "_thinking_weight", 0.0))))
        by_rad = eff_body_yaw * 0.52
        by_cos, by_sin = math.cos(by_rad), math.sin(by_rad)

        hips_off = getattr(self, "_rig_hips_offset", (0.0, 0.0))
        t_hips = getattr(self, "_talk_hips_offset", (0.0, 0.0))
        hips_dx = (float(hips_off[0]) + float(t_hips[0])) * sf
        hips_dy = (float(hips_off[1]) + float(t_hips[1])) * sf
        pelvis_tilt = float(getattr(self, "_rig_pelvis_tilt", 0.0)) + float(getattr(self, "_talk_pelvis_tilt", 0.0))
        chest_tilt = float(getattr(self, "_rig_chest_tilt", 0.0)) + float(getattr(self, "_talk_chest_tilt", 0.0))
        head_follow = max(0.0, min(1.0, float(getattr(self, "_rig_head_follow", 0.35))))

        abd_l, abd_r, _, _ = self._arm_torso_coupling()
        arm_tilt = (abd_l - abd_r) * 1.15
        talk_pitch = float(getattr(self, "_talk_pitch_offset", 0.0))
        breath_v = float(getattr(self, "_talk_breath", 0.0))
        torso_tilt = (1.4 * tw_val) + 0.14 * talk_pitch + arm_tilt + chest_tilt + 0.22 * breath_v
        eff_torso_rot = self.rotation + torso_tilt
        t_rad = math.radians(eff_torso_rot)
        t_cos, t_sin = math.cos(t_rad), math.sin(t_rad)

        torso = self.body_parts["torso"]
        torso_comp = 1.0 - 0.018 * tw_val
        tw, th = self._torso_w * self.scale, self._torso_h * self.scale * torso_comp
        spine_bend, _, _ = evaluate_spine_spline(hips_dx, hips_dy, pelvis_tilt, chest_tilt, max(1.0, tw))
        chest_dx, chest_dy = _rotate_2d(hips_dx * 0.40, hips_dy - breath_v * (th * 0.0030), cos_r, sin_r)
        torso.pos = (
            self.x + chest_dx,
            self.y + chest_dy + (self._torso_h * self.scale * (1.0 - torso_comp) * 0.5),
        )
        torso.scale = self.scale
        torso.rotation = eff_torso_rot
        torso.body_yaw = eff_body_yaw
        torso.spine_bend = spine_bend
        torso.pelvis_tilt = pelvis_tilt

        def _torso_world(lx: float, ly: float) -> Tuple[float, float]:
            rx, ry = _rotate_2d(lx, ly, t_cos, t_sin)
            return torso.pos[0] + rx, torso.pos[1] + ry

        think_tilt = (-2.2 * tw_val) if "head" not in getattr(self, "_pose_override_joints", set()) else 0.0
        spine_counter = (1.0 - head_follow) * (chest_tilt + arm_tilt * 0.65)
        local_head_rot = float(self.joint_angles.get("head", 0.0)) + talk_pitch + think_tilt - spine_counter
        eff_head_rot = eff_torso_rot + local_head_rot

        hh = self._head_h * self.scale
        neck_y, head_local_y = self._get_neck_and_head_y(th, hh, sf)
        # Align neck base directly to the 3D torso collar socket center (matching _skinning_3d body_yaw * 0.52 rad)
        by3d_sin = math.sin(eff_body_yaw * 0.52)
        hy_sin_h = math.sin(eff_head_yaw * 0.48)
        neck_x = tw * 0.108 * by3d_sin
        neck = self.body_parts["neck"]
        head = self.body_parts["head"]
        # Keep cranium, eyes, and glasses grounded vertically during speech (lower jaw drops cleanly via chin_cy)
        m_open_val = getattr(self, "mouth_open", None)
        op_val = max(0.0, min(1.0, float(m_open_val))) if m_open_val is not None else 0.0
        neck.pos = _torso_world(neck_x, neck_y)
        neck.scale = self.scale
        neck.rotation = eff_torso_rot + 0.35 * local_head_rot
        neck._head_rel_rot = 0.65 * local_head_rot
        neck.head_yaw = eff_head_yaw
        neck.body_yaw = eff_body_yaw
        neck.jaw_drop = op_val * 0.72 if m_open_val is not None else float(getattr(head, "jaw_drop", 0.0))

        # Anchor cranium atop the aligned cervical column with gentle yaw-coupled pivot so chin stays centered over neck
        head_arc_dx = math.sin(math.radians(local_head_rot * 0.35)) * (hh * 0.14)
        hx_rel = neck_x + tw * 0.016 * hy_sin_h - (tw * 0.015 * tw_val) + head_arc_dx
        hy_rel = head_local_y
        head.pos = _torso_world(hx_rel, hy_rel)
        head.scale = self.scale
        head.rotation = eff_head_rot
        head.head_yaw = eff_head_yaw
        head.head_pitch = max(-0.5, min(0.5, float(getattr(self, "_talk_head_pitch", 0.0))))
        neck.head_pitch = head.head_pitch
        nr_rad = math.radians(-0.35 * local_head_rot)
        neck._head_offset_local = _rotate_2d(
            (hx_rel - neck_x) / max(1e-4, self.scale),
            (hy_rel - neck_y) / max(1e-4, self.scale),
            math.cos(nr_rad),
            math.sin(nr_rad),
        )

        sh_y, sh_x = self._get_shoulder_y(th), self._get_shoulder_x(tw)
        z_sh = sh_x * 0.34
        sh_x_l = -sh_x * by_cos + z_sh * by_sin
        sh_x_r = sh_x * by_cos + z_sh * by_sin
        sh_x_l, sh_y_l, comp_l = self._apply_shoulder_rhythm(sh_x_l, sh_y, "upper_arm_L", is_left=True, torso_h=th)
        sh_x_r, sh_y_r, comp_r = self._apply_shoulder_rhythm(sh_x_r, sh_y, "upper_arm_R", is_left=False, torso_h=th)
        breath_sh = max(-0.3, breath_v) * (th * 0.0042)
        sh_y_l -= breath_sh
        sh_y_r -= breath_sh
        torso.sh_lift_l = comp_l
        torso.sh_lift_r = comp_r
        self._clavicle_L_deg = clamp_bone_angle("clavicle_L", -14.0 * comp_l)
        self._clavicle_R_deg = clamp_bone_angle("clavicle_R", 14.0 * comp_r)

        arm_ik_cfg = getattr(self, "_arm_ik", None) or {}
        for side_k, is_l, u_k, l_k, h_k, sh_lx, sh_ly in (
            ("L", True, "upper_arm_L", "lower_arm_L", "hand_L", sh_x_l, sh_y_l),
            ("R", False, "upper_arm_R", "lower_arm_R", "hand_R", sh_x_r, sh_y_r),
        ):
            sh_w = _torso_world(sh_lx, sh_ly)
            aik = arm_ik_cfg.get(side_k)
            if aik and aik.get("target") is not None and float(aik.get("weight", 0.0)) > 1e-4:
                up_p, lo_p = self.body_parts[u_k], self.body_parts[l_k]
                tx_a = float(aik["target"][0]) - float(sh_w[0])
                arm_bend = float(aik["pole_sign"]) if aik.get("pole_sign") is not None else (1.0 if tx_a >= 0.0 else -1.0)
                ik_u, ik_l, _ = solve_two_bone_soft_ik(
                    sh_w, aik["target"], up_p.length * self.scale, lo_p.length * self.scale,
                    bend_sign=arm_bend, soft_ratio=(0.90 if aik.get("soft", True) else 0.995),
                )
                w_ik = max(0.0, min(1.0, float(aik["weight"])))
                up_p.rotation = clamp_bone_angle(
                    "upper_arm_L" if is_l else "upper_arm_R",
                    self._lerp_angle_deg(up_p.rotation, ik_u, w_ik) - self.rotation,
                ) + self.rotation
                lo_p.rotation = self._lerp_angle_deg(lo_p.rotation, ik_l, w_ik)
            self._update_limb_pair(u_k, l_k, h_k, sh_w)

        hip_y = (self._torso_h * self.scale) * 0.44
        is_child = getattr(self.config, "character_id", "") == "child" or self.config.body_type == BodyType.CHILD
        hip_x = tw * (0.212 if is_child else 0.222)
        z_hip = hip_x * 0.26
        pt_rad = math.radians(pelvis_tilt)
        pelvis_cx = spine_bend * tw
        hip_dy_l = -hip_x * math.sin(pt_rad) * 0.5
        hip_dy_r = hip_x * math.sin(pt_rad) * 0.5
        hip_w_l = _torso_world(pelvis_cx - hip_x * by_cos + z_hip * by_sin, hip_y + hip_dy_l)
        hip_w_r = _torso_world(pelvis_cx + hip_x * by_cos + z_hip * by_sin, hip_y + hip_dy_r)

        foot_ik_cfg = getattr(self, "_foot_ik", None) or {}
        lock_lower = bool(getattr(self, "_lock_lower_body", False))
        hips_active = (not lock_lower) and (
            abs(hips_dx) > 1e-3 or abs(hips_dy) > 1e-3 or abs(pelvis_tilt) > 1e-3 or abs(chest_tilt) > 1e-3
        )
        overrides = getattr(self, "_pose_override_joints", set())
        resolved_feet = getattr(self, "_resolved_foot_angles", {"L": None, "R": None})
        idle_angles = getattr(self, "DEFAULT_JOINT_ANGLES", {})
        for side_k, is_l, u_k, l_k, f_k, j_h, j_k, h_off, h_world in (
            ("L", True, "upper_leg_L", "lower_leg_L", "foot_L", "hip_L", "knee_L", -hip_x, hip_w_l),
            ("R", False, "upper_leg_R", "lower_leg_R", "foot_R", "hip_R", "knee_R", hip_x, hip_w_r),
        ):
            if lock_lower:
                rest_hx, rest_hy = _rotate_2d(h_off * by_cos + z_hip * by_sin, hip_y, cos_r, sin_r)
                h_anchor = (self.x + rest_hx, self.y + rest_hy)
                self.body_parts[u_k].rotation = float(idle_angles.get(j_h, 90.0)) + self.rotation
                self.body_parts[l_k].rotation = float(idle_angles.get(j_k, 90.0)) + self.rotation
                resolved_feet[side_k] = None
                self._update_limb_pair(u_k, l_k, f_k, h_anchor)
                continue
            fik = foot_ik_cfg.get(side_k, {})
            manual_fk = (j_h in overrides) or (j_k in overrides)
            use_fik = (not manual_fk) and (bool(fik.get("pinned", False)) or (fik.get("target") is not None) or hips_active)
            if use_fik:
                up_p, lo_p = self.body_parts[u_k], self.body_parts[l_k]
                leg_len = (up_p.length + lo_p.length) * self.scale
                if fik.get("target") is not None:
                    ankle_target = fik["target"]
                else:
                    rest_hx, rest_hy = _rotate_2d(h_off, hip_y, cos_r, sin_r)
                    ankle_target = (self.x + rest_hx - sin_r * leg_len, self.y + rest_hy + cos_r * leg_len)
                ik_u, ik_l, _ = solve_two_bone_soft_ik(
                    h_world, ankle_target, up_p.length * self.scale, lo_p.length * self.scale,
                    bend_sign=(1.0 if is_l else -1.0), soft_ratio=0.985,
                )
                up_p.rotation = ik_u
                lo_p.rotation = ik_l
                resolved_feet[side_k] = 90.0 + float(fik.get("roll", 0.0)) + self.rotation
            else:
                resolved_feet[side_k] = None
            self._update_limb_pair(u_k, l_k, f_k, h_world)
        self._resolved_foot_angles = resolved_feet

        self._update_face_features(eff_head_rot)

    @property
    def thinking_weight(self) -> float:
        """Normalized weight [0.0..1.0] of the thinking arm IK pose."""
        return getattr(self, "_thinking_weight", 1.0 if getattr(self, "expression", None) == Expression.THINKING else 0.0)

    @thinking_weight.setter
    def thinking_weight(self, val: float) -> None:
        """Clamps and stores the thinking arm IK blend weight in [0.0, 1.0]."""
        self._thinking_weight = max(0.0, min(1.0, float(val)))

    def _build_expression_mouth(self, expression: Expression, sf_head: float, m_y: float) -> Any:
        """Constructs the mouth node and computes its local offset for an expression."""
        cfg = self.config
        mw = max(0.75, min(1.30, float(getattr(cfg, "mouth_width", 1.0))))
        if expression == Expression.HAPPY:
            self._mouth_offset = (0, m_y + 0.002 * sf_head)
            return PuppetSmile(width=0.168 * sf_head * mw, height=0.064 * sf_head, open_mouth=True, color=MOUTH_COLOR, config=cfg)
        if expression == Expression.SAD:
            self._mouth_offset = (0, m_y + 0.003 * sf_head)
            return PuppetFrown(width=0.132 * sf_head * mw, height=0.030 * sf_head, thickness=0.023 * sf_head, color=MOUTH_COLOR, config=cfg)
        if expression == Expression.SURPRISED:
            self._mouth_offset = (0, m_y + 0.013 * sf_head)
            return PuppetOpenMouth(radius=0.039 * sf_head * (0.5 + 0.5 * mw), color=MOUTH_COLOR, config=cfg)
        if expression == Expression.ANGRY:
            self._mouth_offset = (0, m_y + 0.001 * sf_head)
            return PuppetPill(width=0.132 * sf_head * mw, height=0.025 * sf_head, tense=True, color=MOUTH_COLOR, config=cfg)
        if expression == Expression.THINKING:
            self._mouth_offset = (0.005 * sf_head, m_y + 0.001 * sf_head)
            self._expr_gaze = (0.016 * sf_head, -0.017 * sf_head)
            return PuppetSmirk(width=0.114 * sf_head * mw, height=0.031 * sf_head, color=MOUTH_COLOR, config=cfg)
        self._mouth_offset = (0, m_y + 0.002 * sf_head)
        return PuppetPill(width=0.128 * sf_head * mw, height=0.027 * sf_head, tense=False, color=MOUTH_COLOR, config=cfg)

    def set_expression(self, expression: Expression, force: bool = False, weight: Optional[float] = None) -> None:
        """Changes facial expression, brows, mouth geometry, and optional thinking weight."""
        if (
            getattr(self, "expression", None) == expression
            and not force
            and not getattr(self, "_continuous_expr_active", False)
            and not getattr(self, "_thinking_arm_disabled", False)
            and getattr(self, "_continuous_smile_bias", None) is None
        ):
            if weight is not None:
                self._thinking_weight = max(0.0, min(1.0, float(weight)))
                self.update_pose()
            return
        self._continuous_expr_active = False
        self._thinking_arm_disabled = False
        self._continuous_smile_bias = None
        self.expression = expression
        if weight is not None:
            self._thinking_weight = max(0.0, min(1.0, float(weight)))
        elif getattr(self, "_last_idle_time", None) is None:
            self._thinking_weight = 1.0 if expression == Expression.THINKING else 0.0

        expr_name = expression.name if hasattr(expression, "name") else str(expression).upper()
        for eye_key in ("eye_L", "eye_R"):
            if eye_key in self.facial_features:
                if hasattr(self.facial_features[eye_key], "expression"):
                    self.facial_features[eye_key].expression = expr_name
                if hasattr(self.facial_features[eye_key], "expr_mults"):
                    self.facial_features[eye_key].expr_mults = None

        self.remove(self.facial_features["mouth"])
        self._expr_gaze = (0, 0)
        hh, hw = self._head_h, self._head_w
        prof = get_eyebrow_profile(self.config)
        sf_head = getattr(self, "_sf_head", self.scale_factor * 0.95)
        brow_w = 0.12 * sf_head * prof.get("width_factor", 1.0)
        brow_h = 0.032 * sf_head * prof.get("height_factor", 1.0)
        for brow_key in ("brow_L", "brow_R"):
            self.facial_features[brow_key].width = brow_w
            self.facial_features[brow_key].height = brow_h

        eye_ry = 0.057 * sf_head * self.config.eye_size * 0.88
        base_gap = prof.get("base_gap", 0.006) * sf_head
        brow_base_y = hh * 0.04 - eye_ry - brow_h / 2.0 - base_gap + hh * self.config.brow_y_offset
        expr_cfg = prof["expressions"].get(expression, prof["expressions"][Expression.NEUTRAL])
        self._base_brow_L_rot = float(expr_cfg["rot_L"])
        self._base_brow_R_rot = float(expr_cfg["rot_R"])
        self.facial_features["brow_L"].rotation = self._base_brow_L_rot
        self.facial_features["brow_R"].rotation = self._base_brow_R_rot

        m_y = self._resolve_mouth_baseline_y()
        self.facial_features["mouth"] = self._build_expression_mouth(expression, sf_head, m_y)
        brow_x_off = 0.218 * hw * self.config.eye_spacing * self.config.brow_spacing * prof.get("spacing_mul", 1.0)
        self._brow_L_offset = (-brow_x_off, brow_base_y + expr_cfg["lift_L"] * sf_head)
        self._brow_R_offset = (brow_x_off, brow_base_y + expr_cfg["lift_R"] * sf_head)

        self.facial_features["mouth"].scale = self.scale
        self.add(self.facial_features["mouth"])
        self.update_pose()

    def set_continuous_expression(
        self,
        weights: Optional[Dict[Expression, float]] = None,
        brow_lift_L: float = 0.0,
        brow_lift_R: float = 0.0,
        brow_rot_L: float = 0.0,
        brow_rot_R: float = 0.0,
        gaze: Optional[Tuple[float, float]] = None,
        smile_bias: Optional[float] = None,
        lock_thinking_arm: bool = True,
        _from_speak_at: bool = False,
    ) -> "_RigBuilderMixin":
        """Continuously blends brow angles/offsets, gaze, and smile bias without 1-frame enum snaps."""
        if not _from_speak_at:
            self._manual_expr_in_frame = True
        self._continuous_expr_active = True
        self._thinking_arm_disabled = bool(lock_thinking_arm)
        if lock_thinking_arm:
            self._thinking_weight = 0.0

        prof = get_eyebrow_profile(self.config)
        expr_map = prof["expressions"]
        w_clean: Dict[Expression, float] = {}
        total_w = 0.0
        for k, v in (weights or {}).items():
            wv = max(0.0, float(v))
            if wv > 1e-5 and k in expr_map:
                w_clean[k] = wv
                total_w += wv
        if total_w <= 1e-5:
            w_clean = {Expression.NEUTRAL: 1.0}
            total_w = 1.0

        rot_l = 0.0
        rot_r = 0.0
        lift_l = 0.0
        lift_r = 0.0
        think_w = 0.0
        smile_w = 0.0
        for expr_k, wv in w_clean.items():
            nw = wv / total_w
            ec = expr_map[expr_k]
            rot_l += float(ec["rot_L"]) * nw
            rot_r += float(ec["rot_R"]) * nw
            lift_l += float(ec["lift_L"]) * nw
            lift_r += float(ec["lift_R"]) * nw
            if expr_k == Expression.THINKING:
                think_w += nw
                smile_w -= 0.14 * nw
            elif expr_k == Expression.HAPPY:
                smile_w += 0.36 * nw
            elif expr_k == Expression.SURPRISED:
                smile_w += 0.06 * nw
            elif expr_k == Expression.SAD:
                smile_w -= 0.46 * nw
            elif expr_k == Expression.ANGRY:
                smile_w -= 0.38 * nw
            else:
                smile_w += 0.02 * nw

        hh, hw = self._head_h, self._head_w
        sf_head = getattr(self, "_sf_head", self.scale_factor * 0.95)
        brow_w = 0.12 * sf_head * prof.get("width_factor", 1.0)
        brow_h = 0.032 * sf_head * prof.get("height_factor", 1.0)
        for brow_key in ("brow_L", "brow_R"):
            self.facial_features[brow_key].width = brow_w
            self.facial_features[brow_key].height = brow_h

        eye_ry = 0.057 * sf_head * self.config.eye_size * 0.88
        base_gap = prof.get("base_gap", 0.006) * sf_head
        brow_base_y = hh * 0.04 - eye_ry - brow_h / 2.0 - base_gap + hh * self.config.brow_y_offset
        brow_x_off = 0.218 * hw * self.config.eye_spacing * self.config.brow_spacing * prof.get("spacing_mul", 1.0)

        self._base_brow_L_rot = rot_l + float(brow_rot_L)
        self._base_brow_R_rot = rot_r + float(brow_rot_R)
        self.facial_features["brow_L"].rotation = self._base_brow_L_rot
        self.facial_features["brow_R"].rotation = self._base_brow_R_rot
        self._brow_L_offset = (-brow_x_off, brow_base_y + (lift_l - float(brow_lift_L)) * sf_head)
        self._brow_R_offset = (brow_x_off, brow_base_y + (lift_r - float(brow_lift_R)) * sf_head)

        if gaze is not None:
            expr_gaze = (float(gaze[0]) * sf_head, float(gaze[1]) * sf_head)
        else:
            expr_gaze = (0.014 * think_w * sf_head, -0.015 * think_w * sf_head)
        self._expr_gaze = expr_gaze

        self._continuous_smile_bias = smile_w if smile_bias is None else float(smile_bias)

        # Continuously morph eyelids from blended expression weights (zero discrete 1-frame snaps)
        from ._prim_face import blend_eye_expr_mults

        eye_mults = blend_eye_expr_mults(w_clean)
        dom_expr = max(w_clean.items(), key=lambda kv: kv[1])[0]
        self.expression = dom_expr
        dom_name = "NEUTRAL" if dom_expr == Expression.THINKING else dom_expr.name
        for eye_key in ("eye_L", "eye_R"):
            if eye_key in self.facial_features:
                eye_node = self.facial_features[eye_key]
                if hasattr(eye_node, "expression"):
                    eye_node.expression = dom_name
                if hasattr(eye_node, "expr_mults"):
                    eye_node.expr_mults = eye_mults

        if getattr(self, "mouth_open", None) is None and "mouth" in self.facial_features:
            old_m = self.facial_features["mouth"]
            if old_m is not None:
                self.remove(old_m)
            m_y = self._resolve_mouth_baseline_y()
            new_m = self._build_expression_mouth(dom_expr, sf_head, m_y)
            new_m.scale = self.scale
            self.facial_features["mouth"] = new_m
            self.add(new_m)
            # Re-apply continuous gaze in case _build_expression_mouth(THINKING) mutated _expr_gaze
            self._expr_gaze = expr_gaze

        self.update_pose()
        return self

    def _head_r(self, camera=None, surface=None) -> int:
        """Returns scaled pixel half-height of the head."""
        return max(1, int(self._head_h / 2 * self.resolve_screen_transform(surface, camera)[2]))

    def get_width(self) -> float:
        """Returns total visual width in logical world space."""
        return self.get_bounding_box()[2]

    def get_height(self) -> float:
        """Returns total visual height in logical world space."""
        return self.get_bounding_box()[3]

    def get_bounding_box(self) -> Tuple[float, float, float, float]:
        """Returns (min_x, min_y, width, height) in logical world space across the current pose."""
        self.update_pose()
        head = self.body_parts.get("head")
        sf = self.scale_factor * self.scale
        if not head:
            return (self.x - 0.5 * sf, self.y - sf, sf, 2.0 * sf)

        hh, hw = self._head_h * self.scale, self._head_w * self.scale
        cfg = getattr(self, "config", None)
        hat_extra = 0.70 if getattr(cfg, "hat_style", "") == "top_hat" and getattr(cfg, "hat", False) else (
            0.40 if getattr(cfg, "hair_style", None) in (HairStyle.MOHAWK, HairStyle.BUN) else 0.25
        )
        h_rad = math.radians(float(head.rotation))
        hc, hs = math.cos(h_rad), math.sin(h_rad)
        hcx, hcy = head.pos
        xs: List[float] = []
        ys: List[float] = []
        for lx in (-hw * 0.68, hw * 0.68):
            for ly in (-hh * (0.50 + hat_extra), hh * 0.50):
                rx, ry = _rotate_2d(lx, ly, hc, hs)
                xs.append(hcx + rx)
                ys.append(hcy + ry)

        arm_r, hand_reach, foot_r = 0.095 * sf, 0.25 * sf, 0.105 * sf
        for part_name in ("lower_arm_L", "lower_arm_R", "upper_arm_L", "upper_arm_R"):
            if part_name in self.body_parts:
                px, py = self.body_parts[part_name].pos
                xs.extend([px - arm_r, px + arm_r])
                ys.extend([py - arm_r, py + arm_r])
        for hand_name, arm_name, upper_name in (
            ("hand_L", "lower_arm_L", "upper_arm_L"),
            ("hand_R", "lower_arm_R", "upper_arm_R"),
        ):
            if hand_name in self.body_parts:
                px, py = self.body_parts[hand_name].pos
                xs.extend([px - arm_r, px + arm_r])
                ys.extend([py - arm_r, py + arm_r])
                if arm_name in self.body_parts and upper_name in self.body_parts:
                    _, deg_low = self._resolve_arm_angles(upper_name, arm_name)
                    ang = math.radians(deg_low)
                    tx, ty = px + hand_reach * math.cos(ang), py + hand_reach * math.sin(ang)
                    xs.extend([tx - arm_r * 0.6, tx + arm_r * 0.6])
                    ys.extend([ty - arm_r * 0.6, ty + arm_r * 0.6])
        for foot_name in ("foot_L", "foot_R", "lower_leg_L", "lower_leg_R", "upper_leg_L", "upper_leg_R"):
            if foot_name in self.body_parts:
                px, py = self.body_parts[foot_name].pos
                xs.extend([px - foot_r, px + foot_r])
                ys.extend([py - foot_r, py + foot_r])
        if "torso" in self.body_parts:
            tw, th = self._torso_w * self.scale, self._torso_h * self.scale
            torso_p = self.body_parts["torso"]
            tx, ty = torso_p.pos
            tc, ts = math.cos(math.radians(float(torso_p.rotation))), math.sin(math.radians(float(torso_p.rotation)))
            for lx in (-tw * 0.52, tw * 0.52):
                for ly in (-th * 0.52, th * 0.52):
                    rx, ry = _rotate_2d(lx, ly, tc, ts)
                    xs.append(tx + rx)
                    ys.append(ty + ry)

        pad = max(8.0, 0.08 * sf)
        min_x, max_x = min(xs) - pad, max(xs) + pad
        min_y, max_y = min(ys) - pad, max(ys) + pad
        return (min_x, min_y, max_x - min_x, max_y - min_y)


__all__ = ["_RigBuilderMixin"]
