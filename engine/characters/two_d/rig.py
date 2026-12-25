"""
Core puppet character rig combining FK joints, layered Skia rendering, and idle animation.
"""

from collections import OrderedDict
from dataclasses import replace
from typing import Any, Dict, Optional, Tuple

from engine.core.surface import Surface
from engine.nodes import NodeGroup
from ..config import CharacterConfig
from ..dna import CharacterDNA
from ..three_d.renderer import _release_hybrid_state
from ._rig_builder import _RigBuilderMixin
from ._rig_fk import _RigFKMixin
from ._rig_idle import _RigIdleMixin
from .._rig_profiles import CHARACTER_EYEBROW_PROFILES
from ._rig_render import _RigRenderMixin
from ._rig_stamps import _RigStampMixin
from ..types import Expression, HandPose


class PuppetCharacter(_RigFKMixin, _RigBuilderMixin, _RigRenderMixin, _RigStampMixin, _RigIdleMixin, NodeGroup):
    """Configurable puppet character with FK rigging, layered Skia drawing, and idle animation."""

    def __init__(
        self,
        scale_factor: float = 100,
        config: Optional[Any] = None,
        use_gl: bool = True,
        **kwargs,
    ):
        """Initialize instance state."""
        super().__init__(**kwargs)
        self.scale_factor = scale_factor
        self._use_gl = bool(use_gl)
        self.dna: Optional[CharacterDNA] = None
        if isinstance(config, CharacterDNA):
            self.dna = config
            self.config = config.to_config()
        elif config is not None:
            self.config = replace(config)
        else:
            self.config = CharacterConfig()
        self.config.use_gl = (self._use_gl and self.config.use_gl) if hasattr(self.config, "use_gl") else self._use_gl
        self._body_params = self.config.get_body_params()

        self.joint_angles: Dict[str, float] = dict(self.DEFAULT_JOINT_ANGLES)
        self.hand_pose_L: HandPose = HandPose.RELAXED
        self.hand_pose_R: HandPose = HandPose.RELAXED
        self.hand_open_L: Optional[float] = None
        self.hand_open_R: Optional[float] = None

        self._pointing_active: bool = False
        self._pointing_weight: float = 0.0
        self._pointing_weight_manual: bool = False
        self._pointing_target: Optional[Any] = None
        self._pointing_arm: str = "auto"
        self._pointing_resolved_arm: str = "right"
        self._pointing_angles: Tuple[float, float] = (
            self.DEFAULT_JOINT_ANGLES["shoulder_R"],
            self.DEFAULT_JOINT_ANGLES["elbow_R"],
        )
        self._pointing_elbow_bend: float = 0.0
        self._pointing_camera: Any = None
        self._pointing_surface: Any = None
        self._pose_override_joints: set = set()
        self._last_gaze_time: Optional[float] = None
        self._head_follow_body_yaw: bool = bool(getattr(self.config, "head_follow_body_yaw", True))
        self._head_yaw_follow_ratio: float = max(0.0, min(1.0, float(getattr(self.config, "head_yaw_follow_ratio", 0.68))))
        self._body_yaw: float = max(-1.0, min(1.0, float(getattr(self.config, "body_yaw", 0.0))))
        _cfg_hy = max(-1.0, min(1.0, float(getattr(self.config, "head_yaw", 0.0))))
        self._head_yaw: float = (
            max(-1.0, min(1.0, self._body_yaw * self._head_yaw_follow_ratio))
            if (self._head_follow_body_yaw and abs(_cfg_hy) < 1e-6 and abs(self._body_yaw) > 1e-6)
            else _cfg_hy
        )
        self.mouth_open: Optional[float] = None
        self.mouth_width: float = 1.0
        self.mouth_lip_tuck: float = 0.0
        self.mouth_smile: Optional[float] = None
        self.mouth_viseme_from: Optional[str] = None
        self.mouth_viseme_to: Optional[str] = None
        self.mouth_viseme_blend: float = 0.0
        self.blink_amount: float = 0.0
        self._talk_pitch_offset: float = 0.0
        self._talk_yaw_offset: float = 0.0
        self._talk_brow_lift: float = 0.0
        self._talk_arm_offsets: Dict[str, float] = {}
        self._hand_blend_L: Optional[Tuple[Any, Optional[float], Any, Optional[float], float]] = None
        self._hand_blend_R: Optional[Tuple[Any, Optional[float], Any, Optional[float], float]] = None
        self._lock_lower_body: bool = False
        self._thinking_arm_disabled: bool = False
        self._continuous_smile_bias: Optional[float] = None
        self._init_rigify_state()
        self._stamp_cache: OrderedDict = OrderedDict()
        self.enable_stamp_cache: bool = True

        self.build_body()
        self.set_expression(Expression.NEUTRAL)
        self._apply_initial_rotations()
        self.update_pose()
        self.right_forearm = self.body_parts["lower_arm_R"]
        self.left_forearm = self.body_parts["lower_arm_L"]

    def release(self) -> None:
        """Releases cached Skia stamps and GPU 3D mesh/atlas resources held by this character."""
        if hasattr(self, "_stamp_cache"):
            self._stamp_cache.clear()
        st3d = getattr(self, "_state_3d", None)
        if st3d is not None:
            if st3d.get("body_mesh") is not None:
                st3d["body_mesh"].release()
            if st3d.get("acc_state") is not None:
                for item in st3d["acc_state"].get("items", ()):
                    item["mesh"].release()
            self._state_3d = None
        st_hyb = getattr(self, "_state_hybrid_3d", None)
        if st_hyb is not None:
            _release_hybrid_state(st_hyb)
            self._state_hybrid_3d = None

    def rebuild(self, new_config: Optional[Any] = None) -> None:
        """Rebuilds the puppet hierarchy after changes to config/DNA or scale_factor."""
        if isinstance(new_config, CharacterDNA):
            self.dna = new_config
            self.config = new_config.to_config(base=self.config)
        elif new_config is not None:
            self.dna = None
            self.config = replace(new_config)
        use_gl_pref = getattr(self, "_use_gl", True)
        if hasattr(self.config, "use_gl"):
            self.config.use_gl = bool(use_gl_pref and self.config.use_gl)
        self.release()
        self.children.clear()
        self._body_params = self.config.get_body_params()
        self._head_follow_body_yaw = bool(getattr(self.config, "head_follow_body_yaw", True))
        self._head_yaw_follow_ratio = max(0.0, min(1.0, float(getattr(self.config, "head_yaw_follow_ratio", 0.68))))
        self._body_yaw = max(-1.0, min(1.0, float(getattr(self.config, "body_yaw", 0.0))))
        _rb_hy = max(-1.0, min(1.0, float(getattr(self.config, "head_yaw", 0.0))))
        self._head_yaw = (
            max(-1.0, min(1.0, self._body_yaw * self._head_yaw_follow_ratio))
            if (self._head_follow_body_yaw and abs(_rb_hy) < 1e-6 and abs(self._body_yaw) > 1e-6)
            else _rb_hy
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
        self._hand_blend_L = None
        self._hand_blend_R = None
        self._lock_lower_body = False
        self._thinking_arm_disabled = False
        self._continuous_smile_bias = None
        self._init_rigify_state()
        self._reset_dynamic_pose_state()
        self.build_body()
        self.set_expression(getattr(self, "expression", Expression.NEUTRAL), force=True)
        self._apply_initial_rotations()
        self.update_pose()
        self.right_forearm = self.body_parts.get("lower_arm_R")
        self.left_forearm = self.body_parts.get("lower_arm_L")


__all__ = [
    "CHARACTER_EYEBROW_PROFILES",
    "PuppetCharacter",
    "Surface",
]
