"""
Interactive 360-Degree Native GLFW + ModernGL Studio Viewer (`engine.characters.three_d.viewer`).

Zero-dependency real-time turnaround inspector for `Character3D`, `CharacterConfig`,
`CharacterDNA`, client characters, and built-in presets. Renders directly through
`Character3DRenderer` (exact studio PBR shaders, normal/roughness maps, and 3-point
lighting) with zero imports from `engine.characters.two_d`.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import gc
import importlib
import math
import os
from pathlib import Path
import sys
import time
from typing import Any, Callable, Dict, List, Optional, Tuple, Union

import numpy as np

try:
    import skia
except (ImportError, OSError):
    skia = None  # type: ignore[assignment]

from ..config import CharacterConfig
from ..dna import CharacterDNA
from ..presets import CharacterPresets
from ..registry import list_client_characters, resolve_character_config
from .character import Character3D
from .facial import EXPRESSION_PRESETS_3D, VISEME_BLENDSHAPES
from .locomotion import WalkCycleConfig
from .manifold import BONE_INDEX, SkeletonRestPose
from .pose import SkeletonPose3D, axis_angle_to_quat, normalize_quat, quat_mul


_BG_PRESETS: Tuple[Tuple[str, Tuple[int, int, int, int]], ...] = (
    ("Studio Charcoal", (24, 28, 36, 255)),
    ("Neutral Gray", (72, 76, 84, 255)),
    ("Daylight Cyclorama", (236, 240, 246, 255)),
    ("Deep Obsidian", (10, 12, 18, 255)),
)

_VIEW_PRESETS: Dict[str, Tuple[str, float, float, float, Tuple[float, float, float]]] = {
    "front": ("full_body", 0.0, 6.0, 1.0, (0.0, 0.0, 0.0)),
    "three_quarter": ("three_quarter", 35.0, 10.0, 1.0, (0.0, 0.0, 0.0)),
    "right": ("side_profile", 90.0, 6.0, 1.0, (0.0, 0.0, 0.0)),
    "back": ("full_body", 180.0, 6.0, 1.0, (0.0, 0.0, 0.0)),
    "left": ("side_profile", -90.0, 6.0, 1.0, (0.0, 0.0, 0.0)),
    "head": ("head_closeup", 0.0, 0.0, 1.0, (0.0, 0.0, 0.0)),
    "eyes": ("eyes", 0.0, 0.0, 1.0, (0.0, 0.0, 0.0)),
    "waist": ("three_quarter", 42.0, 4.0, 0.48, (0.0, -14.0, 0.0)),
    "legs": ("three_quarter", 42.0, 2.0, 0.62, (0.0, -52.0, 0.0)),
}

_SHADING_AUDIT_CYCLE: Tuple[str, ...] = ("skin", "clay", "clay_wire", "silhouette")
_SHADING_AUDIT_LABELS: Dict[str, str] = {
    "skin": "Skin",
    "clay": "Clay",
    "clay_wire": "Clay+Wire",
    "silhouette": "Silhouette",
}

_POSE_CYCLE: Tuple[str, ...] = (
    "rest",
    "idle",
    "walk_loop",
    "walk_stride",
    "run_loop",
    "run_stride",
    "sit",
    "crouch",
    "deep_crouch",
    "turn_90",
    "high_kick",
    "abduct_split",
    "rom_calisthenics",
)

_QUICK_POSE_CHIPS: Tuple[Tuple[str, str], ...] = (
    ("Rest", "rest"),
    ("Idle", "idle"),
    ("Walk", "walk_loop"),
    ("Run", "run_loop"),
    ("Sit", "sit"),
    ("Crouch", "crouch"),
    ("Kick", "high_kick"),
    ("ROM", "rom_calisthenics"),
)


@dataclass(frozen=True)
class JointAxisSpec:
    """Single anatomical degree-of-freedom descriptor for interactive joint bending."""

    label: str
    min_deg: float
    max_deg: float
    axis_mode: str


@dataclass(frozen=True)
class JointBendSpec:
    """Interactive joint inspection descriptor with physiological ROM & L/R mirror metadata."""

    bone: str
    label: str
    group: str
    axes: Tuple[JointAxisSpec, ...]
    mirror_bone: Optional[str] = None


_JOINT_SPECS: Tuple[JointBendSpec, ...] = (
    JointBendSpec("pelvis", "Pelvis", "Spine", (
        JointAxisSpec("Tilt", -30.0, 45.0, "x"),
        JointAxisSpec("Yaw", -45.0, 45.0, "y"),
        JointAxisSpec("Roll", -25.0, 25.0, "z"),
    )),
    JointBendSpec("spine_lower", "Lumbar", "Spine", (
        JointAxisSpec("Flex", -25.0, 45.0, "x"),
        JointAxisSpec("Twist", -40.0, 40.0, "y"),
        JointAxisSpec("Side", -25.0, 25.0, "z"),
    )),
    JointBendSpec("spine_chest", "Chest", "Spine", (
        JointAxisSpec("Flex", -25.0, 35.0, "x"),
        JointAxisSpec("Twist", -40.0, 40.0, "y"),
        JointAxisSpec("Side", -25.0, 25.0, "z"),
    )),
    JointBendSpec("neck", "Neck", "Head", (
        JointAxisSpec("Nod", -35.0, 40.0, "x"),
        JointAxisSpec("Turn", -55.0, 55.0, "y"),
        JointAxisSpec("Tilt", -30.0, 30.0, "z"),
    )),
    JointBendSpec("head", "Head", "Head", (
        JointAxisSpec("Nod", -30.0, 35.0, "x"),
        JointAxisSpec("Turn", -55.0, 55.0, "y"),
        JointAxisSpec("Tilt", -30.0, 30.0, "z"),
    )),
    JointBendSpec("thigh_L", "Hip L", "Legs", (
        JointAxisSpec("Flex", -32.0, 135.0, "-x"),
        JointAxisSpec("Abduct", -30.0, 52.0, "-z"),
        JointAxisSpec("Twist", -45.0, 45.0, "-y"),
    ), mirror_bone="thigh_R"),
    JointBendSpec("thigh_R", "Hip R", "Legs", (
        JointAxisSpec("Flex", -32.0, 135.0, "-x"),
        JointAxisSpec("Abduct", -30.0, 52.0, "z"),
        JointAxisSpec("Twist", -45.0, 45.0, "y"),
    ), mirror_bone="thigh_L"),
    JointBendSpec("shin_L", "Knee L", "Legs", (
        JointAxisSpec("Flex", 0.0, 145.0, "x"),
    ), mirror_bone="shin_R"),
    JointBendSpec("shin_R", "Knee R", "Legs", (
        JointAxisSpec("Flex", 0.0, 145.0, "x"),
    ), mirror_bone="shin_L"),
    JointBendSpec("foot_L", "Ankle L", "Legs", (
        JointAxisSpec("Dorsi", -55.0, 42.0, "-x"),
        JointAxisSpec("Yaw", -20.0, 20.0, "y"),
        JointAxisSpec("Bank", -24.0, 24.0, "z"),
    ), mirror_bone="foot_R"),
    JointBendSpec("foot_R", "Ankle R", "Legs", (
        JointAxisSpec("Dorsi", -55.0, 42.0, "-x"),
        JointAxisSpec("Yaw", -20.0, 20.0, "-y"),
        JointAxisSpec("Bank", -24.0, 24.0, "-z"),
    ), mirror_bone="foot_L"),
    JointBendSpec("toe_L", "Toe L", "Legs", (
        JointAxisSpec("Curl", -35.0, 45.0, "-x"),
    ), mirror_bone="toe_R"),
    JointBendSpec("toe_R", "Toe R", "Legs", (
        JointAxisSpec("Curl", -35.0, 45.0, "-x"),
    ), mirror_bone="toe_L"),
    JointBendSpec("upper_arm_L", "Shldr L", "Arms", (
        JointAxisSpec("Raise", -55.0, 130.0, "-z"),
        JointAxisSpec("Swing", -50.0, 140.0, "y"),
        JointAxisSpec("Roll", -90.0, 90.0, "bone_dir"),
    ), mirror_bone="upper_arm_R"),
    JointBendSpec("upper_arm_R", "Shldr R", "Arms", (
        JointAxisSpec("Raise", -55.0, 130.0, "z"),
        JointAxisSpec("Swing", -50.0, 140.0, "-y"),
        JointAxisSpec("Roll", -90.0, 90.0, "-bone_dir"),
    ), mirror_bone="upper_arm_L"),
    JointBendSpec("lower_arm_L", "Elbow L", "Arms", (
        JointAxisSpec("Flex", 0.0, 145.0, "elbow_flex_l"),
        JointAxisSpec("Pronate", -85.0, 85.0, "bone_dir"),
    ), mirror_bone="lower_arm_R"),
    JointBendSpec("lower_arm_R", "Elbow R", "Arms", (
        JointAxisSpec("Flex", 0.0, 145.0, "elbow_flex_r"),
        JointAxisSpec("Pronate", -85.0, 85.0, "-bone_dir"),
    ), mirror_bone="lower_arm_L"),
    JointBendSpec("hand_L", "Wrist L", "Arms", (
        JointAxisSpec("Flex", -65.0, 65.0, "elbow_flex_l"),
        JointAxisSpec("Dev", -35.0, 25.0, "z"),
    ), mirror_bone="hand_R"),
    JointBendSpec("hand_R", "Wrist R", "Arms", (
        JointAxisSpec("Flex", -65.0, 65.0, "elbow_flex_r"),
        JointAxisSpec("Dev", -35.0, 25.0, "-z"),
    ), mirror_bone="hand_L"),
)
_JOINT_SPEC_MAP: Dict[str, JointBendSpec] = {sp.bone: sp for sp in _JOINT_SPECS}


def _resolve_axis_vector(bone: str, axis_mode: str, rest: SkeletonRestPose) -> Tuple[float, float, float]:
    """Resolves a joint's anatomical local rotation axis unit vector from `rest.bone_dirs`."""
    if axis_mode == "x":
        return (1.0, 0.0, 0.0)
    if axis_mode == "-x":
        return (-1.0, 0.0, 0.0)
    if axis_mode == "y":
        return (0.0, 1.0, 0.0)
    if axis_mode == "-y":
        return (0.0, -1.0, 0.0)
    if axis_mode == "z":
        return (0.0, 0.0, 1.0)
    if axis_mode == "-z":
        return (0.0, 0.0, -1.0)
    d = rest.bone_dirs[BONE_INDEX[bone]].astype(np.float64)
    dn = float(np.linalg.norm(d))
    if dn > 1e-6:
        d = d / dn
    else:
        d = np.array([1.0, 0.0, 0.0], dtype=np.float64)
    if axis_mode == "bone_dir":
        return (float(d[0]), float(d[1]), float(d[2]))
    if axis_mode == "-bone_dir":
        return (float(-d[0]), float(-d[1]), float(-d[2]))
    if axis_mode in ("elbow_flex_l", "elbow_flex_r"):
        ax = np.cross(d, np.array([0.0, 0.0, 1.0], dtype=np.float64))
        an = float(np.linalg.norm(ax))
        if an < 1e-5:
            return (0.0, 1.0, 0.0)
        ax /= an
        return (float(ax[0]), float(ax[1]), float(ax[2]))
    return (1.0, 0.0, 0.0)


@dataclass
class JointInspectorState:
    """Pure mathematical interactive joint-bending & ROM sweep controller for `CharacterViewer3D`."""

    panel_visible: bool = False
    selected_idx: int = 5
    active_axis: int = 0
    mirror_lr: bool = False
    auto_sweep: bool = False
    sweep_phase: float = 0.0
    sweep_hz: float = 0.42
    angles_deg: Dict[str, List[float]] = field(default_factory=dict)

    @property
    def current_spec(self) -> JointBendSpec:
        return _JOINT_SPECS[self.selected_idx % len(_JOINT_SPECS)]

    def get_angles(self, bone: str) -> List[float]:
        spec = _JOINT_SPEC_MAP[bone]
        cur = self.angles_deg.get(bone)
        if cur is None or len(cur) != len(spec.axes):
            return [0.0] * len(spec.axes)
        return list(cur)

    def has_bone_override(self, bone: str) -> bool:
        cur = self.angles_deg.get(bone)
        return bool(cur) and any(abs(v) > 1e-3 for v in cur)

    def has_any_override(self) -> bool:
        return any(self.has_bone_override(b) for b in self.angles_deg)

    def select_joint(self, idx_or_bone: Union[int, str]) -> JointBendSpec:
        if isinstance(idx_or_bone, str):
            for i, sp in enumerate(_JOINT_SPECS):
                if sp.bone == idx_or_bone:
                    self.selected_idx = i
                    break
        else:
            self.selected_idx = int(idx_or_bone) % len(_JOINT_SPECS)
        self.active_axis = min(self.active_axis, len(self.current_spec.axes) - 1)
        return self.current_spec

    def step_joint(self, delta: int) -> JointBendSpec:
        return self.select_joint((self.selected_idx + int(delta)) % len(_JOINT_SPECS))

    def set_axis(self, axis_idx: int) -> int:
        n_ax = len(self.current_spec.axes)
        self.active_axis = max(0, min(n_ax - 1, int(axis_idx)))
        return self.active_axis

    def set_angle(self, bone: str, axis_idx: int, value_deg: float, *, apply_mirror: bool = True) -> float:
        spec = _JOINT_SPEC_MAP[bone]
        ai = max(0, min(len(spec.axes) - 1, int(axis_idx)))
        ax_sp = spec.axes[ai]
        clamped = max(ax_sp.min_deg, min(ax_sp.max_deg, float(value_deg)))
        vals = self.get_angles(bone)
        vals[ai] = clamped
        self.angles_deg[bone] = vals
        if apply_mirror and self.mirror_lr and spec.mirror_bone and spec.mirror_bone in _JOINT_SPEC_MAP:
            m_spec = _JOINT_SPEC_MAP[spec.mirror_bone]
            if ai < len(m_spec.axes):
                m_ax = m_spec.axes[ai]
                m_vals = self.get_angles(spec.mirror_bone)
                m_vals[ai] = max(m_ax.min_deg, min(m_ax.max_deg, clamped))
                self.angles_deg[spec.mirror_bone] = m_vals
        return clamped

    def adjust_active(self, delta_deg: float) -> float:
        spec = self.current_spec
        ai = min(self.active_axis, len(spec.axes) - 1)
        cur = self.get_angles(spec.bone)[ai]
        return self.set_angle(spec.bone, ai, cur + float(delta_deg))

    def step_sweep(self, dt_s: float) -> bool:
        """Advances continuous ROM auto-sweep oscillation on the active joint axis."""
        if not self.auto_sweep or dt_s <= 0.0:
            return False
        self.sweep_phase = (self.sweep_phase + float(dt_s) * self.sweep_hz) % 1.0
        spec = self.current_spec
        ai = min(self.active_axis, len(spec.axes) - 1)
        ax_sp = spec.axes[ai]
        mid = 0.5 * (ax_sp.min_deg + ax_sp.max_deg)
        amp = 0.5 * (ax_sp.max_deg - ax_sp.min_deg)
        val = mid + amp * math.sin(2.0 * math.pi * self.sweep_phase)
        self.set_angle(spec.bone, ai, val)
        return True

    def reset_selected(self) -> None:
        spec = self.current_spec
        self.angles_deg.pop(spec.bone, None)
        if self.mirror_lr and spec.mirror_bone:
            self.angles_deg.pop(spec.mirror_bone, None)

    def reset_all(self) -> None:
        self.angles_deg.clear()
        self.auto_sweep = False
        self.sweep_phase = 0.0

    def apply_to_pose(self, pose: SkeletonPose3D, rest: SkeletonRestPose) -> None:
        """Composes all active joint bend overrides cleanly onto `pose.local_quats`."""
        for bone, vals in self.angles_deg.items():
            spec = _JOINT_SPEC_MAP.get(bone)
            if spec is None or bone not in BONE_INDEX:
                continue
            q_delta = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32)
            moved = False
            for ax_sp, deg in zip(spec.axes, vals):
                if abs(deg) > 1e-4:
                    ax_vec = _resolve_axis_vector(bone, ax_sp.axis_mode, rest)
                    q_delta = normalize_quat(quat_mul(q_delta, axis_angle_to_quat(ax_vec, float(deg))))
                    moved = True
            if moved:
                bi = BONE_INDEX[bone]
                pose.local_quats[bi] = normalize_quat(quat_mul(pose.local_quats[bi], q_delta))
_EXPR_CYCLE: Tuple[str, ...] = tuple(
    k for k in (
        "neutral", "happy", "smiling", "thinking", "surprised",
        "angry", "sad", "skeptical", "determined", "wink",
    )
    if k in EXPRESSION_PRESETS_3D
) or ("neutral",)
_VISEME_CYCLE: Tuple[str, ...] = tuple(VISEME_BLENDSHAPES.keys())


@dataclass
class CharacterViewerConfig:
    """Window and initial inspection parameters for `CharacterViewer3D`."""

    width: int = 960
    height: int = 960
    title: Optional[str] = None
    mode: str = "full_body"
    azimuth_deg: float = 0.0
    elevation_deg: float = 6.0
    distance_scale: float = 1.0
    fov_deg: float = 26.0
    ortho: bool = False
    shadows: bool = False
    light_follow_camera: bool = True
    light_azimuth_deg: float = 0.0
    turntable_active: bool = False
    turntable_dps: float = 36.0
    bg_index: int = 0
    show_hud: bool = True
    pose: str = "rest"
    show_joints: bool = False
    subdiv_levels: int = 2
    n_xpbd_iters: int = 4
    fps_cap: int = 60
    watch: bool = False
    watch_interval_s: float = 0.30
    snapshot_dir: str = "."
    bare_body: bool = False
    shading_audit: str = "skin"


@dataclass
class OrbitCameraState:
    """Pure mathematical 360-degree camera & studio lighting orbit controller."""

    mode: str = "full_body"
    azimuth_deg: float = 0.0
    elevation_deg: float = 6.0
    distance_scale: float = 1.0
    pan_offset: Tuple[float, float, float] = (0.0, 0.0, 0.0)
    fov_deg: float = 26.0
    ortho: bool = False
    shadows: bool = False
    light_follow_camera: bool = True
    light_azimuth_deg: float = 0.0
    turntable_active: bool = False
    turntable_dps: float = 36.0
    bg_index: int = 0
    show_hud: bool = True
    show_help: bool = False
    drag_mode: str = "orbit"

    def effective_light_azimuth_deg(self) -> float:
        """Returns world-space `+Y` rotation (degrees) of the 3-point studio light rig."""
        base = self.azimuth_deg if self.light_follow_camera else 0.0
        return (base + self.light_azimuth_deg) % 360.0

    def orbit(self, dx_px: float, dy_px: float, viewport_w: int = 960, viewport_h: int = 960) -> None:
        """Orbits camera 360 deg horizontally and [-85, +85] deg vertically from mouse drag."""
        scale_x = 360.0 / max(240.0, float(viewport_w))
        scale_y = 180.0 / max(240.0, float(viewport_h))
        self.azimuth_deg = (self.azimuth_deg - float(dx_px) * scale_x) % 360.0
        self.elevation_deg = max(-85.0, min(85.0, self.elevation_deg + float(dy_px) * scale_y))

    def pan(self, dx_px: float, dy_px: float, viewport_h: int = 960, ref_span: float = 160.0) -> None:
        """Slides the character cleanly in screen space along the exact camera right & up axes."""
        px_to_world = (float(ref_span) * self.distance_scale) / max(200.0, float(viewport_h))
        az = math.radians(self.azimuth_deg)
        el = math.radians(self.elevation_deg)
        sin_az, cos_az = math.sin(az), math.cos(az)
        sin_el, cos_el = math.sin(el), math.cos(el)
        right_x, right_z = cos_az, -sin_az
        up_x, up_y, up_z = -sin_el * sin_az, cos_el, -sin_el * cos_az
        sx = float(dx_px) * px_to_world
        sy = float(dy_px) * px_to_world
        ox, oy, oz = self.pan_offset
        ox = max(-260.0, min(260.0, ox - sx * right_x + sy * up_x))
        oy = max(-260.0, min(260.0, oy + sy * up_y))
        oz = max(-260.0, min(260.0, oz - sx * right_z + sy * up_z))
        self.pan_offset = (ox, oy, oz)

    def slide_screen(self, dx_frac: float, dy_frac: float, ref_span: float = 165.0) -> None:
        """Slides the character by a screen-space fraction (`+dx` right, `+dy` down) scaled by zoom."""
        self.pan(dx_px=float(dx_frac) * 960.0, dy_px=float(dy_frac) * 960.0, viewport_h=960, ref_span=ref_span)

    def reset_pan(self) -> None:
        """Re-centers the character slide offset without resetting orbit angle or zoom."""
        self.pan_offset = (0.0, 0.0, 0.0)

    def toggle_drag_mode(self) -> str:
        """Switches primary Left-Drag between 360-degree `'orbit'` and 2D screen-space `'pan'` (slide)."""
        self.drag_mode = "pan" if self.drag_mode != "pan" else "orbit"
        return self.drag_mode

    def zoom(self, wheel_y: float) -> None:
        """Zooms smoothly toward/away from target on mouse scroll wheel."""
        factor = 0.88 ** float(wheel_y)
        self.distance_scale = max(0.22, min(3.5, self.distance_scale * factor))

    def orbit_light(self, dx_px: float, viewport_w: int = 960) -> None:
        """Rotates the 3-point studio lighting rig around the character."""
        delta = float(dx_px) * (360.0 / max(240.0, float(viewport_w)))
        self.light_azimuth_deg = (self.light_azimuth_deg + delta) % 360.0

    def step_angle(self, delta_deg: float) -> None:
        """Steps azimuth by an exact increment (e.g. +/-15 or +/-45 deg)."""
        self.azimuth_deg = (self.azimuth_deg + float(delta_deg)) % 360.0

    def step_turntable(self, dt_s: float) -> bool:
        """Advances auto-turntable spin by `dt_s`; returns True if azimuth changed."""
        if not self.turntable_active or dt_s <= 0.0:
            return False
        self.azimuth_deg = (self.azimuth_deg + self.turntable_dps * float(dt_s)) % 360.0
        return True

    def apply_preset(self, preset_key: str) -> None:
        """Jumps cleanly to a named inspection framing preset."""
        mode, az, el, d_scale, pan_off = _VIEW_PRESETS[preset_key]
        self.mode = mode
        self.azimuth_deg = az % 360.0
        self.elevation_deg = el
        self.distance_scale = d_scale
        self.pan_offset = pan_off

    def reset(self) -> None:
        """Resets camera framing, pan, zoom, and light offset to front full-body defaults."""
        self.apply_preset("front")
        self.ortho = False
        self.light_azimuth_deg = 0.0
        self.turntable_active = False
        self.drag_mode = "orbit"


@dataclass
class ResolvedCharacterTarget:
    """Resolved `Character3D` plus label and optional live `--watch` hot-reload metadata."""

    character: Character3D
    label: str
    watch_path: Optional[str] = None
    reloader: Optional[Callable[[], CharacterConfig]] = None
    roster_targets: Tuple[str, ...] = ()
    roster_index: int = 0


def _client_characters_file(client_name: str) -> Optional[str]:
    clean = str(client_name or "").strip()
    if not clean or "/" in clean or "\\" in clean or ".." in clean:
        return None
    repo_root = Path(__file__).resolve().parents[3]
    for candidate in (
        repo_root / "clients" / clean / "_brand" / "characters.py",
        repo_root / "clients" / clean / "characters.py",
    ):
        if candidate.is_file():
            return str(candidate)
    return None


def _reload_client_config(client_name: str, char_name: Optional[str]) -> CharacterConfig:
    for mod_name in (
        f"clients.{client_name}._brand.characters",
        f"clients.{client_name}.characters",
    ):
        sys.modules.pop(mod_name, None)
    importlib.invalidate_caches()
    return resolve_character_config(client_name, char_name)


def _build_client_roster_targets(client_slug: str, active_key: Optional[str]) -> Tuple[Tuple[str, ...], int]:
    """Builds `(roster_targets, active_idx)` for client character cycling in `CharacterViewer3D`."""
    try:
        names = list(list_client_characters(client_slug).keys())
    except Exception:
        names = []
    if not names:
        return (), 0
    targets = tuple(f"{client_slug}:{n}" for n in names)
    idx = names.index(active_key) if (active_key and active_key in names) else 0
    return targets, idx


def resolve_character_target(
    target: Union[str, Character3D, CharacterConfig, CharacterDNA, Any],
    *,
    client: Optional[str] = None,
    scale_factor: float = 100.0,
    subdiv_levels: int = 2,
    include_garment: bool = True,
    include_hair: bool = True,
    bare_body: bool = False,
) -> ResolvedCharacterTarget:
    """
    Resolves any character source into a standalone `Character3D` + optional hot-reload metadata.

    Accepts:
      - `Character3D` instance
      - `CharacterConfig` or `CharacterDNA`
      - Duck-typed legacy character rig (copies `config` & pose without importing `two_d`)
      - Path to a `.json` `CharacterDNA` file
      - `"client:name"` (e.g. `"flavia:flavia"`, `"gridnum:host"`) or client directory slug
      - Built-in `CharacterPresets` name (e.g. `"businessman"`, `"woman_leader"`)
    """
    if isinstance(target, Character3D):
        if bare_body and not target.bare_body:
            target.set_bare_body(True)
        return ResolvedCharacterTarget(
            character=target,
            label=getattr(target.config, "name", None) or "Character3D",
        )

    if isinstance(target, CharacterDNA):
        cfg = target.to_config()
        ch = Character3D(
            cfg,
            scale_factor=scale_factor,
            subdiv_levels=subdiv_levels,
            include_garment=include_garment,
            include_hair=include_hair,
            bare_body=bare_body,
        )
        return ResolvedCharacterTarget(
            character=ch,
            label=getattr(target, "name", None) or "CharacterDNA",
        )

    if isinstance(target, CharacterConfig):
        ch = Character3D(
            target,
            scale_factor=scale_factor,
            subdiv_levels=subdiv_levels,
            include_garment=include_garment,
            include_hair=include_hair,
            bare_body=bare_body,
        )
        return ResolvedCharacterTarget(character=ch, label="CharacterConfig")

    # Duck-typed legacy rig support with zero imports from `engine.characters.two_d`
    if hasattr(target, "config") and hasattr(target, "body_parts"):
        ch = Character3D(
            target.config,
            scale_factor=scale_factor,
            subdiv_levels=subdiv_levels,
            include_garment=include_garment,
            include_hair=include_hair,
            bare_body=bare_body,
        )
        ch.copy_pose_from_rig(target)
        return ResolvedCharacterTarget(character=ch, label=type(target).__name__)

    spec = str(target or "businessman").strip()

    # 1. Explicit CharacterDNA JSON file
    if spec.lower().endswith(".json") or os.path.isfile(spec):
        p = str(Path(spec).resolve())
        if not os.path.isfile(p):
            raise FileNotFoundError(f"Character DNA JSON not found: {p}")
        dna = CharacterDNA.load_json(p)
        ch = Character3D(
            dna.to_config(),
            scale_factor=scale_factor,
            subdiv_levels=subdiv_levels,
            include_garment=include_garment,
            include_hair=include_hair,
            bare_body=bare_body,
        )
        return ResolvedCharacterTarget(
            character=ch,
            label=Path(p).stem,
            watch_path=p,
            reloader=lambda path=p: CharacterDNA.load_json(path).to_config(),
        )

    # 2. Explicit "client:name" or `--client` option
    client_slug = client
    char_key: Optional[str] = None
    if ":" in spec:
        client_slug, raw_key = spec.split(":", 1)
        client_slug = client_slug.strip()
        char_key = raw_key.strip() or None
    elif client_slug:
        char_key = spec or None

    if client_slug:
        cfg = resolve_character_config(client_slug, char_key)
        watch_f = _client_characters_file(client_slug)
        lbl = f"{client_slug}:{char_key}" if char_key else f"{client_slug} (default)"
        roster_targets, roster_idx = _build_client_roster_targets(client_slug, char_key)
        ch = Character3D(
            cfg,
            scale_factor=scale_factor,
            subdiv_levels=subdiv_levels,
            include_garment=include_garment,
            include_hair=include_hair,
            bare_body=bare_body,
        )
        return ResolvedCharacterTarget(
            character=ch,
            label=lbl,
            watch_path=watch_f,
            reloader=lambda c=client_slug, n=char_key: _reload_client_config(c, n),
            roster_targets=roster_targets,
            roster_index=roster_idx,
        )

    # 3. Built-in CharacterPresets name
    all_presets = tuple(CharacterPresets.list_names())
    norm_key = spec.lower().replace("-", "_").replace(" ", "_")
    if norm_key in set(all_presets):
        cfg = CharacterPresets.get(norm_key)
        ch = Character3D(
            cfg,
            scale_factor=scale_factor,
            subdiv_levels=subdiv_levels,
            include_garment=include_garment,
            include_hair=include_hair,
            bare_body=bare_body,
        )
        return ResolvedCharacterTarget(
            character=ch,
            label=norm_key,
            roster_targets=all_presets,
            roster_index=all_presets.index(norm_key),
        )

    # 4. Bare client directory slug (e.g. "flavia", "gridnum")
    watch_f = _client_characters_file(spec)
    if watch_f is not None:
        cfg = resolve_character_config(spec, None)
        roster_targets, roster_idx = _build_client_roster_targets(spec, None)
        ch = Character3D(
            cfg,
            scale_factor=scale_factor,
            subdiv_levels=subdiv_levels,
            include_garment=include_garment,
            include_hair=include_hair,
            bare_body=bare_body,
        )
        return ResolvedCharacterTarget(
            character=ch,
            label=f"{spec} (default)",
            watch_path=watch_f,
            reloader=lambda c=spec: _reload_client_config(c, None),
            roster_targets=roster_targets,
            roster_index=roster_idx,
        )

    # 5. Let CharacterPresets.get raise a clear list of supported presets
    cfg = CharacterPresets.get(spec)
    ch = Character3D(
        cfg,
        scale_factor=scale_factor,
        subdiv_levels=subdiv_levels,
        include_garment=include_garment,
        include_hair=include_hair,
        bare_body=bare_body,
    )
    return ResolvedCharacterTarget(character=ch, label=spec)


class CharacterViewer3D:
    """Native GLFW + ModernGL 360-degree interactive studio character inspection viewport."""

    def __init__(
        self,
        target: Union[str, Character3D, CharacterConfig, CharacterDNA, Any],
        *,
        client: Optional[str] = None,
        config: Optional[CharacterViewerConfig] = None,
        scale_factor: float = 100.0,
        include_garment: bool = True,
        include_hair: bool = True,
        bare_body: Optional[bool] = None,
    ) -> None:
        self.cfg = config if config is not None else CharacterViewerConfig()
        self.scale_factor = float(scale_factor)
        eff_bare = bool(self.cfg.bare_body) if bare_body is None else bool(bare_body)
        eff_garment = False if eff_bare else bool(include_garment)
        self._resolved = resolve_character_target(
            target,
            client=client,
            scale_factor=self.scale_factor,
            subdiv_levels=int(self.cfg.subdiv_levels),
            include_garment=eff_garment,
            include_hair=include_hair,
            bare_body=eff_bare,
        )
        self.character: Character3D = self._resolved.character
        self._roster_targets: Tuple[str, ...] = tuple(self._resolved.roster_targets)
        self._roster_idx: int = int(self._resolved.roster_index)
        init_audit = str(self.cfg.shading_audit or "skin").strip().lower()
        self._shading_audit_idx: int = (
            _SHADING_AUDIT_CYCLE.index(init_audit) if init_audit in _SHADING_AUDIT_CYCLE else 0
        )
        self.camera = OrbitCameraState(
            mode=self.cfg.mode,
            azimuth_deg=self.cfg.azimuth_deg % 360.0,
            elevation_deg=max(-85.0, min(85.0, float(self.cfg.elevation_deg))),
            distance_scale=max(0.22, min(3.5, float(self.cfg.distance_scale))),
            fov_deg=float(self.cfg.fov_deg),
            ortho=bool(self.cfg.ortho),
            shadows=bool(self.cfg.shadows),
            light_follow_camera=bool(self.cfg.light_follow_camera),
            light_azimuth_deg=float(self.cfg.light_azimuth_deg),
            turntable_active=bool(self.cfg.turntable_active),
            turntable_dps=float(self.cfg.turntable_dps),
            bg_index=int(self.cfg.bg_index) % len(_BG_PRESETS),
            show_hud=bool(self.cfg.show_hud),
        )

        init_pose = str(self.cfg.pose or "rest").strip().lower()
        self._pose_idx = _POSE_CYCLE.index(init_pose) if init_pose in _POSE_CYCLE else 0
        self._expr_idx = 0
        self._viseme_idx = 0
        self._anim_phase = 0.0
        self._anim_paused = False
        self.joints = JointInspectorState(panel_visible=bool(self.cfg.show_joints))
        self._dragging_slider_axis: Optional[int] = None
        self._panel_hit_zones: List[Tuple[Tuple[float, float, float, float], str, Any]] = []
        self._toolbar_hit_zones: List[Tuple[Tuple[float, float, float, float], str, Any]] = []
        self._slider_rects: Dict[int, Tuple[float, float, float, float]] = {}
        self._geometry_dirty = True
        self._frame_dirty = True
        self._dragging_orbit = False
        self._dragging_pan = False
        self._light_drag_held = False
        self._last_fps = 0.0
        self._status_toast = ""
        self._status_toast_until = 0.0
        self._watch_mtime = self._read_watch_mtime()
        self._last_watch_check = time.perf_counter()
        self._reuse_surface: Optional[Any] = None
        self._hud_font: Optional[Any] = None
        self._hud_font_bold: Optional[Any] = None
        self._hud_font_sm: Optional[Any] = None
        if self._pose_idx != 0:
            self._apply_current_pose_and_face()

    def _read_watch_mtime(self) -> Optional[float]:
        wp = self._resolved.watch_path
        if wp and os.path.isfile(wp):
            try:
                return os.path.getmtime(wp)
            except OSError:
                return None
        return None

    def _set_toast(self, msg: str, duration_s: float = 2.4) -> None:
        self._status_toast = str(msg)
        self._status_toast_until = time.perf_counter() + float(duration_s)
        self._frame_dirty = True

    def _apply_current_pose_and_face(self) -> None:
        pose_name = _POSE_CYCLE[self._pose_idx]
        self.character.reset_pose()
        if pose_name == "idle":
            self.character.pose_idle_3d(phase=self._anim_phase)
        elif pose_name == "walk_loop":
            self.character.pose_walk(self._anim_phase, config=WalkCycleConfig(apply_root_motion=False))
        elif pose_name == "walk_stride":
            self.character.pose_walk(0.25, config=WalkCycleConfig(apply_root_motion=False))
        elif pose_name == "run_loop":
            self.character.pose_run(self._anim_phase, apply_root_motion=False)
        elif pose_name == "run_stride":
            self.character.pose_run(0.15, apply_root_motion=False)
        elif pose_name == "sit":
            self.character.pose_sit(progress=1.0)
        elif pose_name == "crouch":
            self.character.pose_crouch(depth=0.45)
        elif pose_name == "deep_crouch":
            self.character.pose_crouch(depth=0.78)
        elif pose_name == "turn_90":
            self.character.pose_turn_in_place(progress=1.0, angle_deg=90.0)
        elif pose_name == "high_kick":
            self.character.pose_idle_3d(phase=0.0)
            self.character.set_bone_euler("pelvis", rx_deg=-12.0)
            self.character.set_bone_euler("spine_lower", rx_deg=10.0)
            self.character.set_bone_euler("thigh_L", rx_deg=-112.0, rz_deg=-6.0)
            self.character.set_bone_euler("shin_L", rx_deg=24.0)
            self.character.set_bone_euler("foot_L", rx_deg=22.0)
        elif pose_name == "abduct_split":
            self.character.set_bone_euler("thigh_L", rz_deg=-42.0)
            self.character.set_bone_euler("thigh_R", rz_deg=42.0)
            self.character.set_bone_euler("shin_L", rx_deg=18.0)
            self.character.set_bone_euler("shin_R", rx_deg=18.0)
        elif pose_name == "rom_calisthenics":
            self._apply_rom_calisthenics_pose(self._anim_phase)

        if self.joints.has_any_override():
            self.joints.apply_to_pose(self.character.pose, self.character.rest_pose)

        expr_name = _EXPR_CYCLE[self._expr_idx]
        if expr_name != "neutral":
            self.character.apply_expression_preset(expr_name, include_head_attitude=True)
        viseme = _VISEME_CYCLE[self._viseme_idx]
        if viseme != "X":
            self.character.set_viseme(viseme, 1.0)
        self._geometry_dirty = True
        self._frame_dirty = True

    def _apply_rom_calisthenics_pose(self, phase: float) -> None:
        """Evaluates a smooth 5-stage Pixar-style deformation ROM loop across `[0.0, 1.0)`."""
        p = float(phase) % 1.0

        def _bell(t0: float, t1: float) -> float:
            if p <= t0 or p >= t1:
                return 0.0
            u = (p - t0) / max(1e-5, t1 - t0)
            return math.sin(math.pi * u) ** 2

        # Stage 1 (0.00..0.22): Overhead 155 deg shoulder abduction + clavicle elevation
        w_oh = _bell(0.00, 0.22)
        if w_oh > 1e-4:
            self.character.set_bone_euler("clavicle_L", rz_deg=-18.0 * w_oh)
            self.character.set_bone_euler("clavicle_R", rz_deg=18.0 * w_oh)
            self.character.set_bone_euler("upper_arm_L", rz_deg=-112.0 * w_oh, rx_deg=-10.0 * w_oh)
            self.character.set_bone_euler("upper_arm_R", rz_deg=112.0 * w_oh, rx_deg=-10.0 * w_oh)
            self.character.set_bone_euler("lower_arm_L", rx_deg=-20.0 * w_oh)
            self.character.set_bone_euler("lower_arm_R", rx_deg=-20.0 * w_oh)
            return

        # Stage 2 (0.22..0.42): Cross-chest arm reach + 120 deg elbow flexion
        w_el = _bell(0.22, 0.42)
        if w_el > 1e-4:
            self.character.set_bone_euler("clavicle_L", ry_deg=10.0 * w_el)
            self.character.set_bone_euler("clavicle_R", ry_deg=-10.0 * w_el)
            self.character.set_bone_euler("upper_arm_L", rx_deg=-68.0 * w_el, rz_deg=26.0 * w_el)
            self.character.set_bone_euler("upper_arm_R", rx_deg=-68.0 * w_el, rz_deg=-26.0 * w_el)
            self.character.set_bone_euler("lower_arm_L", rx_deg=-120.0 * w_el)
            self.character.set_bone_euler("lower_arm_R", rx_deg=-120.0 * w_el)
            return

        # Stage 3 (0.42..0.60): Lumbar & thoracic axial twist (+/-34 deg) + gentle lateral bend
        if 0.42 <= p < 0.60:
            u = (p - 0.42) / 0.18
            tw = math.sin(2.0 * math.pi * u)
            self.character.set_bone_euler("spine_lower", ry_deg=14.0 * tw, rz_deg=6.0 * tw)
            self.character.set_bone_euler("spine_chest", ry_deg=20.0 * tw, rz_deg=8.0 * tw)
            self.character.set_bone_euler("neck", ry_deg=-10.0 * tw)
            return

        # Stage 4 (0.60..0.80): 90 deg seated hip/glute/knee flexion
        w_sit = _bell(0.60, 0.80)
        if w_sit > 1e-4:
            self.character.pose_sit(progress=w_sit)
            return

        # Stage 5 (0.80..1.00): Deep anatomical crouch (115 deg knee/hip flexion)
        w_cr = _bell(0.80, 1.00)
        if w_cr > 1e-4:
            self.character.pose_crouch(depth=0.78 * w_cr)

    @property
    def cloth_mode_label(self) -> str:
        """Returns compact 3-state clothing inspection label: `FULL`, `NO-TOP`, or `BARE`."""
        if self.character.bare_body:
            return "BARE"
        return "FULL" if self.character.include_garment else "NO-TOP"

    @property
    def shading_audit_mode(self) -> str:
        return _SHADING_AUDIT_CYCLE[self._shading_audit_idx]

    def cycle_cloth_mode(self, delta: int = 1) -> str:
        """Cycles 3-state garment visibility: `Clothed -> Full Bare Body (no shirt/pants/shoes) -> No Shirt`."""
        states = (
            (True, False, "FULL", "Cloth: FULL (Clothed)"),
            (False, True, "BARE", "Cloth: FULL BARE (No Cloth / No Shoes)"),
            (False, False, "NO-TOP", "Cloth: NO-TOP (Bare Torso Only)"),
        )
        cur_idx = 1 if self.character.bare_body else (0 if self.character.include_garment else 2)
        nxt_idx = (cur_idx + int(delta)) % len(states)
        inc_grm, bare_b, tag, toast = states[nxt_idx]
        if self.character.bare_body != bare_b:
            self.character.set_bare_body(bare_b)
        self.character.include_garment = inc_grm
        self.character.release_gpu()
        self._geometry_dirty = True
        self._frame_dirty = True
        self._set_toast(toast)
        return tag

    def cycle_shading_audit(self, delta: int = 1) -> str:
        """Cycles lookdev deformation audit shaders (`Skin -> Clay -> Clay+Wire -> Silhouette`)."""
        self._shading_audit_idx = (self._shading_audit_idx + int(delta)) % len(_SHADING_AUDIT_CYCLE)
        mode = _SHADING_AUDIT_CYCLE[self._shading_audit_idx]
        self._frame_dirty = True
        self._set_toast(f"Audit Shader: {_SHADING_AUDIT_LABELS.get(mode, mode)}")
        return mode

    def step_roster(self, delta: int = 1) -> bool:
        """Cycles to the next/previous character in the active preset/client roster, preserving pose & bends."""
        if len(self._roster_targets) <= 1:
            self._set_toast("No roster available for this target")
            return False
        nxt_idx = (self._roster_idx + int(delta)) % len(self._roster_targets)
        nxt_spec = self._roster_targets[nxt_idx]
        old_char = self.character
        try:
            resolved = resolve_character_target(
                nxt_spec,
                scale_factor=self.scale_factor,
                subdiv_levels=int(self.cfg.subdiv_levels),
                include_garment=old_char.include_garment,
                include_hair=old_char.include_hair,
                bare_body=old_char.bare_body,
            )
            old_char.release_gpu()
            self._resolved = resolved
            self.character = resolved.character
            self._roster_idx = nxt_idx
            self._watch_mtime = self._read_watch_mtime()
            self._apply_current_pose_and_face()
            self._set_toast(f"Character [{nxt_idx + 1}/{len(self._roster_targets)}]: {resolved.label}")
            return True
        except Exception as exc:
            self._set_toast(f"Roster switch error: {exc}", duration_s=3.5)
            return False

    def _compute_panel_layout(self, width: int, height: int) -> Tuple[float, float, float, float]:
        pw = min(286.0, max(230.0, width * 0.29))
        px = float(width) - pw - 14.0
        py = 56.0
        ph = max(320.0, float(height) - 114.0)
        return px, py, pw, ph

    def _rebuild_panel_hit_zones(self, width: int, height: int) -> None:
        """Computes clickable hit rects for the Pose & Joint Inspector panel (pure math, works headless!)."""
        self._panel_hit_zones = []
        self._slider_rects = {}
        if not self.joints.panel_visible:
            return
        px, py, pw, ph = self._compute_panel_layout(width, height)
        pad = 10.0
        inner_w = pw - 2.0 * pad

        y_cur = py + 32.0
        chip_gap = 4.0
        chip_w = (inner_w - 3.0 * chip_gap) / 4.0
        chip_h = 22.0
        for idx, (_, p_key) in enumerate(_QUICK_POSE_CHIPS):
            col = idx % 4
            row = idx // 4
            rx = px + pad + col * (chip_w + chip_gap)
            ry = y_cur + row * (chip_h + chip_gap)
            self._panel_hit_zones.append(((rx, ry, rx + chip_w, ry + chip_h), "pose", p_key))
        y_cur += 2.0 * (chip_h + chip_gap) + 8.0

        j_gap = 4.0
        j_w = (inner_w - j_gap) * 0.5
        j_h = 19.0
        for idx, _sp in enumerate(_JOINT_SPECS):
            col = idx % 2
            row = idx // 2
            rx = px + pad + col * (j_w + j_gap)
            ry = y_cur + row * (j_h + 3.0)
            self._panel_hit_zones.append(((rx, ry, rx + j_w, ry + j_h), "joint", idx))
        n_rows = (len(_JOINT_SPECS) + 1) // 2
        y_cur += n_rows * (j_h + 3.0) + 12.0

        cur_sp = self.joints.current_spec
        for ai, _ax in enumerate(cur_sp.axes):
            sy = y_cur + ai * 34.0
            track_rect = (px + pad, sy + 14.0, px + pad + inner_w, sy + 30.0)
            self._slider_rects[ai] = track_rect
            self._panel_hit_zones.append(((px + pad, sy, px + pad + inner_w, sy + 32.0), "slider", ai))
        y_cur += len(cur_sp.axes) * 34.0 + 10.0

        btn_gap = 6.0
        btn_w = (inner_w - btn_gap) * 0.5
        btn_h = 24.0
        for act_key, col, row in (("toggle_mirror", 0, 0), ("toggle_sweep", 1, 0), ("reset_joint", 0, 1), ("reset_all", 1, 1)):
            bx = px + pad + col * (btn_w + btn_gap)
            by = y_cur + row * (btn_h + 5.0)
            self._panel_hit_zones.append(((bx, by, bx + btn_w, by + btn_h), "action", act_key))

    def _update_slider_from_x(self, axis_idx: int, mouse_x: float) -> None:
        rect = self._slider_rects.get(axis_idx)
        if rect is None:
            return
        x0, _, x1, _ = rect
        spec = self.joints.current_spec
        if axis_idx >= len(spec.axes):
            return
        ax_sp = spec.axes[axis_idx]
        t = max(0.0, min(1.0, (float(mouse_x) - x0) / max(1.0, x1 - x0)))
        val = ax_sp.min_deg + t * (ax_sp.max_deg - ax_sp.min_deg)
        self.joints.set_axis(axis_idx)
        self.joints.auto_sweep = False
        self.joints.set_angle(spec.bone, axis_idx, val)
        self._apply_current_pose_and_face()

    def _handle_panel_click(self, mx: float, my: float, width: int, height: int) -> bool:
        """Returns True if `(mx, my)` fell inside the Joint Inspector panel."""
        if not self.joints.panel_visible:
            return False
        self._rebuild_panel_hit_zones(width, height)
        px, py, pw, ph = self._compute_panel_layout(width, height)
        if not (px <= mx <= px + pw and py <= my <= py + ph):
            return False
        for (x0, y0, x1, y1), kind, payload in self._panel_hit_zones:
            if x0 <= mx <= x1 and y0 <= my <= y1:
                if kind == "pose":
                    if payload in _POSE_CYCLE:
                        self._pose_idx = _POSE_CYCLE.index(payload)
                        self._anim_paused = False
                        self._apply_current_pose_and_face()
                        self._set_toast(f"Pose: {payload}")
                elif kind == "joint":
                    sp = self.joints.select_joint(int(payload))
                    self._set_toast(f"Joint: {sp.label} ({sp.bone})")
                    self._frame_dirty = True
                elif kind == "slider":
                    self._dragging_slider_axis = int(payload)
                    self._update_slider_from_x(int(payload), mx)
                elif kind == "action":
                    if payload == "toggle_mirror":
                        self.joints.mirror_lr = not self.joints.mirror_lr
                        self._set_toast(f"Mirror L/R: {'ON' if self.joints.mirror_lr else 'OFF'}")
                    elif payload == "toggle_sweep":
                        self.joints.auto_sweep = not self.joints.auto_sweep
                        self._set_toast(f"Auto-Sweep: {'ON' if self.joints.auto_sweep else 'OFF'}")
                    elif payload == "reset_joint":
                        self.joints.reset_selected()
                        self._apply_current_pose_and_face()
                        self._set_toast(f"Reset {self.joints.current_spec.label}")
                    elif payload == "reset_all":
                        self.joints.reset_all()
                        self._apply_current_pose_and_face()
                        self._set_toast("Reset All Joint Bends")
                return True
        return True

    def _pan_ref_span(self) -> float:
        return 42.0 if self.camera.mode in ("head_closeup", "eyes") else 165.0

    def _rebuild_toolbar_hit_zones(self, width: int, height: int) -> None:
        """Computes clickable hit rects for the top-left Orbit / Slide toolbar (works headless!)."""
        del width, height
        self._toolbar_hit_zones = []
        if not self.camera.show_hud:
            return
        x_cur = 14.0
        y0 = 74.0
        h_btn = 24.0
        gap = 5.0
        items: Tuple[Tuple[str, str, float], ...] = (
            ("mode_orbit", "Orbit", 54.0),
            ("mode_pan", "Slide (D)", 72.0),
            ("slide_left", "<", 24.0),
            ("slide_up", "^", 24.0),
            ("slide_down", "v", 24.0),
            ("slide_right", ">", 24.0),
            ("reset_pan", "Center (0)", 76.0),
            ("cycle_cloth", f"Cloth:{self.cloth_mode_label}", 88.0),
            ("cycle_audit", f"{_SHADING_AUDIT_LABELS.get(self.shading_audit_mode, 'Skin')} (F2)", 92.0),
        )
        for act, lbl, bw in items:
            self._toolbar_hit_zones.append(((x_cur, y0, x_cur + bw, y0 + h_btn), act, lbl))
            x_cur += bw + gap

    def _handle_toolbar_click(self, mx: float, my: float, width: int, height: int) -> bool:
        """Returns True if `(mx, my)` clicked a button on the Orbit / Slide toolbar."""
        if not self.camera.show_hud:
            return False
        self._rebuild_toolbar_hit_zones(width, height)
        ref = self._pan_ref_span()
        for (x0, y0, x1, y1), act, _lbl in self._toolbar_hit_zones:
            if x0 <= mx <= x1 and y0 <= my <= y1:
                if act == "mode_orbit":
                    self.camera.drag_mode = "orbit"
                    self._set_toast("Drag Mode: ORBIT 360 deg")
                elif act == "mode_pan":
                    self.camera.drag_mode = "pan"
                    self._set_toast("Drag Mode: SLIDE / PAN (Left-Drag moves character)")
                elif act == "slide_left":
                    self.camera.slide_screen(-0.08, 0.0, ref_span=ref)
                    self._frame_dirty = True
                elif act == "slide_right":
                    self.camera.slide_screen(0.08, 0.0, ref_span=ref)
                    self._frame_dirty = True
                elif act == "slide_up":
                    self.camera.slide_screen(0.0, -0.08, ref_span=ref)
                    self._frame_dirty = True
                elif act == "slide_down":
                    self.camera.slide_screen(0.0, 0.08, ref_span=ref)
                    self._frame_dirty = True
                elif act == "reset_pan":
                    self.camera.reset_pan()
                    self._set_toast("Character Centered")
                elif act == "cycle_cloth":
                    self.cycle_cloth_mode(1)
                elif act == "cycle_audit":
                    self.cycle_shading_audit(1)
                self._frame_dirty = True
                return True
        return False

    def reload_character(self) -> bool:
        """Hot-reloads the character from disk while preserving camera & inspection state."""
        if self._resolved.reloader is None:
            self._set_toast("No reloadable source file attached")
            return False
        try:
            new_cfg = self._resolved.reloader()
            old_char = self.character
            new_char = Character3D(
                new_cfg,
                scale_factor=self.scale_factor,
                subdiv_levels=int(self.cfg.subdiv_levels),
                include_garment=old_char.include_garment,
                include_hair=old_char.include_hair,
                bare_body=old_char.bare_body,
            )
            old_char.release_gpu()
            self.character = new_char
            self._apply_current_pose_and_face()
            self._watch_mtime = self._read_watch_mtime()
            self._set_toast(f"Reloaded {self._resolved.label}")
            return True
        except Exception as exc:
            self._set_toast(f"Reload error: {exc}", duration_s=4.0)
            return False

    def _poll_watch_file(self, now: float) -> None:
        if not self.cfg.watch or self._resolved.watch_path is None:
            return
        if (now - self._last_watch_check) < self.cfg.watch_interval_s:
            return
        self._last_watch_check = now
        mtime = self._read_watch_mtime()
        if mtime is not None and self._watch_mtime is not None and mtime > self._watch_mtime + 1e-6:
            self.reload_character()

    def _save_snapshot(self, width: int, height: int) -> Optional[str]:
        surf = self.render_frame(width, height, with_hud=False)
        if surf is None:
            return None
        os.makedirs(self.cfg.snapshot_dir, exist_ok=True)
        safe = "".join(c if c.isalnum() or c in ("_", "-") else "_" for c in self._resolved.label).strip("_") or "character"
        fname = f"snapshot_{safe}_az{int(round(self.camera.azimuth_deg))}_el{int(round(self.camera.elevation_deg))}.png"
        out_path = os.path.join(self.cfg.snapshot_dir, fname)
        surf.save(out_path, "png")
        self._set_toast(f"Saved {fname}")
        return out_path

    def _save_turnaround_sheet(self, tile_w: int = 480, tile_h: int = 720) -> Optional[str]:
        if skia is None:
            return None
        from engine.core.surface import Surface

        angles = (0.0, 45.0, 90.0, 180.0)
        sheet = Surface(tile_w * len(angles), tile_h)
        bg = _BG_PRESETS[self.camera.bg_index][1]
        sheet.canvas.clear(skia.ColorSetARGB(bg[3], bg[0], bg[1], bg[2]))
        saved_az = self.camera.azimuth_deg
        try:
            for idx, az in enumerate(angles):
                self.camera.azimuth_deg = az
                tile = self.render_frame(tile_w, tile_h, with_hud=False)
                if tile is not None:
                    sheet.canvas.drawImage(tile.image, float(idx * tile_w), 0.0)
        finally:
            self.camera.azimuth_deg = saved_az
        os.makedirs(self.cfg.snapshot_dir, exist_ok=True)
        safe = "".join(c if c.isalnum() or c in ("_", "-") else "_" for c in self._resolved.label).strip("_") or "character"
        out_path = os.path.join(self.cfg.snapshot_dir, f"turnaround_{safe}.png")
        sheet.save(out_path, "png")
        self._set_toast(f"Saved turnaround_{safe}.png (0/45/90/180)")
        return out_path

    def _draw_hud(self, surf: Any) -> None:
        if not self.camera.show_hud or skia is None:
            return
        from engine.core.font import get_font

        w, h = surf.get_size()
        if self._hud_font is None:
            self._hud_font = get_font("Inter", 13)
            self._hud_font_bold = get_font("Inter", 14, bold=True)
            self._hud_font_sm = get_font("Inter", 11)
        c = surf.canvas
        bg_pill = skia.Paint(Color=skia.ColorSetARGB(185, 14, 18, 28), AntiAlias=True)
        border = skia.Paint(
            Color=skia.ColorSetARGB(95, 110, 145, 200),
            Style=skia.Paint.kStroke_Style,
            StrokeWidth=1.0,
            AntiAlias=True,
        )
        txt_main = skia.Paint(Color=skia.ColorSetARGB(245, 236, 242, 250), AntiAlias=True)
        txt_dim = skia.Paint(Color=skia.ColorSetARGB(205, 162, 180, 206), AntiAlias=True)
        txt_accent = skia.Paint(Color=skia.ColorSetARGB(255, 86, 214, 255), AntiAlias=True)

        top_r = skia.RRect.MakeRectXY(skia.Rect.MakeXYWH(14.0, 14.0, min(520.0, w - 28.0), 54.0), 10.0, 10.0)
        c.drawRRect(top_r, bg_pill)
        c.drawRRect(top_r, border)
        proj = "ORTHO" if self.camera.ortho else "PERSP"
        lmode = "CAM-LOCK" if self.camera.light_follow_camera else "WORLD"
        watch_tag = "  [WATCH]" if (self.cfg.watch and self._resolved.watch_path) else ""
        drag_tag = "  [SLIDE]" if self.camera.drag_mode == "pan" else ""
        line1 = f"{self._resolved.label}  |  {self.camera.mode.upper()}  ({proj}){drag_tag}{watch_tag}"
        px_o, py_o, pz_o = self.camera.pan_offset
        pan_tag = f"   PAN ({px_o:+.0f},{py_o:+.0f})" if (abs(px_o) > 0.4 or abs(py_o) > 0.4 or abs(pz_o) > 0.4) else ""
        line2 = (
            f"AZ {self.camera.azimuth_deg:5.1f} deg   EL {self.camera.elevation_deg:+5.1f} deg   "
            f"ZOOM {1.0 / self.camera.distance_scale:4.2f}x{pan_tag}   LIGHT {self.camera.light_azimuth_deg:3.0f} ({lmode})"
        )
        c.drawString(line1, 26.0, 35.0, self._hud_font_bold.skia_font, txt_main)
        c.drawString(line2, 26.0, 56.0, self._hud_font.skia_font, txt_accent)

        # Clickable Orbit / Slide toolbar directly under top-left HUD bar
        self._rebuild_toolbar_hit_zones(w, h)
        p_tb_bg = skia.Paint(Color=skia.ColorSetARGB(185, 22, 30, 46), AntiAlias=True)
        p_tb_act = skia.Paint(Color=skia.ColorSetARGB(230, 34, 128, 176), AntiAlias=True)
        for (x0, y0, x1, y1), act, lbl in self._toolbar_hit_zones:
            tr_btn = skia.RRect.MakeRectXY(skia.Rect.MakeXYWH(x0, y0, x1 - x0, y1 - y0), 6.0, 6.0)
            is_act = (act == "mode_orbit" and self.camera.drag_mode == "orbit") or (
                act == "mode_pan" and self.camera.drag_mode == "pan"
            )
            c.drawRRect(tr_btn, p_tb_act if is_act else p_tb_bg)
            c.drawRRect(tr_btn, border)
            tx_off = 8.0 if len(lbl) > 1 else 8.5
            c.drawString(lbl, x0 + tx_off, y0 + 16.0, self._hud_font_sm.skia_font, txt_main if is_act else txt_dim)

        bot_r = skia.RRect.MakeRectXY(skia.Rect.MakeXYWH(14.0, float(h - 46), float(w - 28), 32.0), 8.0, 8.0)
        c.drawRRect(bot_r, bg_pill)
        c.drawRRect(bot_r, border)
        sp_cur = self.joints.current_spec
        ax_cur = sp_cur.axes[min(self.joints.active_axis, len(sp_cur.axes) - 1)]
        ang_cur = self.joints.get_angles(sp_cur.bone)[min(self.joints.active_axis, len(sp_cur.axes) - 1)]
        p_tag = _POSE_CYCLE[self._pose_idx] + (" [PAUSED]" if self._anim_paused and _POSE_CYCLE[self._pose_idx] in ("walk_loop", "run_loop", "idle", "rom_calisthenics") else "")
        audit_lbl = _SHADING_AUDIT_LABELS.get(self.shading_audit_mode, self.shading_audit_mode)
        status = (
            f"Pose: {p_tag}   Joint(J): {sp_cur.label}.{ax_cur.label} {ang_cur:+.0f} deg   "
            f"Cloth(G): {self.cloth_mode_label}   Audit(F2): {audit_lbl}   "
            f"Hair(H): {'ON' if self.character.include_hair else 'OFF'}"
        )
        c.drawString(status, 24.0, float(h - 25), self._hud_font.skia_font, txt_dim)

        if self.joints.panel_visible:
            self._draw_joint_panel(c, w, h, bg_pill, border, txt_main, txt_dim, txt_accent)

        if self._status_toast and time.perf_counter() < self._status_toast_until:
            tr = skia.RRect.MakeRectXY(skia.Rect.MakeXYWH(float(w - 310), 14.0, 296.0, 32.0), 8.0, 8.0)
            c.drawRRect(tr, bg_pill)
            c.drawRRect(tr, border)
            c.drawString(self._status_toast, float(w - 298), 35.0, self._hud_font.skia_font, txt_accent)

        if self.camera.show_help:
            hw, hh = min(640.0, w - 40.0), 440.0
            hx, hy = (w - hw) * 0.5, (h - hh) * 0.5
            hr = skia.RRect.MakeRectXY(skia.Rect.MakeXYWH(hx, hy, hw, hh), 12.0, 12.0)
            c.drawRRect(hr, skia.Paint(Color=skia.ColorSetARGB(232, 12, 16, 24), AntiAlias=True))
            c.drawRRect(hr, border)
            help_lines = (
                "360-DEGREE STUDIO VIEWER & JOINT INSPECTOR CONTROLS",
                "Left Drag: Orbit 360 deg (or Slide when Slide mode ON)",
                "D: Toggle Orbit / Slide   |  Right / Mid / Shift+Left Drag: Slide",
                "Ctrl+Arrows (or Shift/Alt+Scroll): Slide   |  0: Center Character",
                "Scroll Wheel (or - / +): Zoom   |  L + Drag (or [ / ]): Orbit Light",
                "1..7: Front/3/4/R/Back/L/Head/Eyes  |  8: Waist/Hip  |  9: Legs/Knee",
                "Left/Right Arrows: Step +/-15 deg (Shift: +/-45 deg)",
                "Space: Auto-Turntable      |  O: Persp / Ortho   |  K: Light Lock",
                "P / Shift+P: Cycle Pose    |  F: Play/Pause Anim |  , / .: Scrub Phase",
                "J: Joint Bend Panel (Click/Drag Sliders!)  |  Tab/N: Next Joint",
                "Up/Down: Bend Joint +/-5 deg (Shift: +/-15)  |  X/Y/Z: Select Axis",
                "M: Mirror L/R  |  A: Auto-Sweep ROM  |  U/Bksp: Reset Joint (Shift: All)",
                "G: Cloth (Full -> Full Bare -> No-Top) | F2: Audit (Skin/Clay/Wire/Silh)",
                "PgUp/PgDn: Cycle Roster (keeps pose) | E: Expr | V: Viseme | H: Hair | T: Shadows | Esc",
            )
            for idx, ln in enumerate(help_lines):
                paint = txt_accent if idx == 0 else txt_main
                fnt = self._hud_font_bold.skia_font if idx == 0 else self._hud_font.skia_font
                c.drawString(ln, hx + 20.0, hy + 30.0 + idx * 28.0, fnt, paint)

    def _draw_joint_panel(
        self,
        c: Any,
        width: int,
        height: int,
        bg_pill: Any,
        border: Any,
        txt_main: Any,
        txt_dim: Any,
        txt_accent: Any,
    ) -> None:
        """Draws the interactive right-docked Pose & Joint Bending Inspector panel."""
        self._rebuild_panel_hit_zones(width, height)
        px, py, pw, ph = self._compute_panel_layout(width, height)
        pr = skia.RRect.MakeRectXY(skia.Rect.MakeXYWH(px, py, pw, ph), 10.0, 10.0)
        c.drawRRect(pr, skia.Paint(Color=skia.ColorSetARGB(208, 12, 16, 26), AntiAlias=True))
        c.drawRRect(pr, border)

        f_sm = self._hud_font_sm.skia_font
        f_bd = self._hud_font_bold.skia_font

        p_chip = skia.Paint(Color=skia.ColorSetARGB(170, 30, 40, 58), AntiAlias=True)
        p_active = skia.Paint(Color=skia.ColorSetARGB(220, 34, 122, 168), AntiAlias=True)
        p_warn = skia.Paint(Color=skia.ColorSetARGB(245, 255, 196, 72), AntiAlias=True)
        p_track = skia.Paint(Color=skia.ColorSetARGB(185, 36, 46, 66), AntiAlias=True)
        p_fill = skia.Paint(Color=skia.ColorSetARGB(235, 72, 198, 246), AntiAlias=True)
        p_knob = skia.Paint(Color=skia.ColorSetARGB(255, 240, 248, 255), AntiAlias=True)

        c.drawString("POSE & JOINT INSPECTOR  (J)", px + 12.0, py + 22.0, f_bd, txt_accent)

        cur_pose = _POSE_CYCLE[self._pose_idx]
        cur_spec = self.joints.current_spec
        cur_angles = self.joints.get_angles(cur_spec.bone)

        for (x0, y0, x1, y1), kind, payload in self._panel_hit_zones:
            rw, rh = x1 - x0, y1 - y0
            rr = skia.RRect.MakeRectXY(skia.Rect.MakeXYWH(x0, y0, rw, rh), 5.0, 5.0)
            if kind == "pose":
                is_sel = (payload == cur_pose)
                c.drawRRect(rr, p_active if is_sel else p_chip)
                lbl = next((lb for lb, pk in _QUICK_POSE_CHIPS if pk == payload), str(payload))
                c.drawString(lbl, x0 + 6.0, y0 + 15.0, f_sm, txt_main if is_sel else txt_dim)
            elif kind == "joint":
                idx = int(payload)
                sp = _JOINT_SPECS[idx]
                is_sel = (idx == self.joints.selected_idx)
                c.drawRRect(rr, p_active if is_sel else p_chip)
                c.drawString(sp.label, x0 + 7.0, y0 + 13.5, f_sm, txt_main if is_sel else txt_dim)
                if self.joints.has_bone_override(sp.bone):
                    c.drawCircle(x1 - 7.0, y0 + rh * 0.5, 3.0, p_warn)
            elif kind == "slider":
                ai = int(payload)
                if ai >= len(cur_spec.axes):
                    continue
                ax_sp = cur_spec.axes[ai]
                val = cur_angles[ai]
                is_ax = (ai == self.joints.active_axis)
                ax_lbl = f"{'XYZ'[ai]}: {ax_sp.label} ({ax_sp.min_deg:+.0f}..{ax_sp.max_deg:+.0f})"
                c.drawString(ax_lbl, x0, y0 + 10.5, f_sm, txt_accent if is_ax else txt_dim)
                c.drawString(f"{val:+5.1f} deg", x1 - 56.0, y0 + 10.5, f_sm, txt_main)

                tx0, ty0, tx1, ty1 = self._slider_rects[ai]
                ty_mid = 0.5 * (ty0 + ty1)
                c.drawRRect(skia.RRect.MakeRectXY(skia.Rect.MakeXYWH(tx0, ty_mid - 3.0, tx1 - tx0, 6.0), 3.0, 3.0), p_track)
                span = max(1e-4, ax_sp.max_deg - ax_sp.min_deg)
                t_val = max(0.0, min(1.0, (val - ax_sp.min_deg) / span))
                t_zero = max(0.0, min(1.0, (0.0 - ax_sp.min_deg) / span))
                xz = tx0 + t_zero * (tx1 - tx0)
                xv = tx0 + t_val * (tx1 - tx0)
                fx0, fx1 = (xz, xv) if xv >= xz else (xv, xz)
                if fx1 - fx0 > 1.0:
                    c.drawRRect(skia.RRect.MakeRectXY(skia.Rect.MakeXYWH(fx0, ty_mid - 3.0, fx1 - fx0, 6.0), 3.0, 3.0), p_fill)
                c.drawLine(xz, ty_mid - 5.0, xz, ty_mid + 5.0, txt_dim)
                c.drawCircle(xv, ty_mid, 5.5, p_knob)
            elif kind == "action":
                is_on = (payload == "toggle_mirror" and self.joints.mirror_lr) or (payload == "toggle_sweep" and self.joints.auto_sweep)
                c.drawRRect(rr, p_active if is_on else p_chip)
                labels = {
                    "toggle_mirror": f"Mirror L/R: {'ON' if self.joints.mirror_lr else 'OFF'}",
                    "toggle_sweep": f"Sweep (A): {'ON' if self.joints.auto_sweep else 'OFF'}",
                    "reset_joint": "Reset Joint (U)",
                    "reset_all": "Reset All",
                }
                c.drawString(labels.get(str(payload), str(payload)), x0 + 7.0, y0 + 16.0, f_sm, txt_main)

    def render_frame(self, width: int, height: int, *, with_hud: bool = True) -> Optional[Any]:
        """Renders the character at the current orbit state; skips geometry sync on camera-only moves."""
        from engine.core.surface import Surface

        w, h = max(128, int(width)), max(128, int(height))
        if self._reuse_surface is None or self._reuse_surface.get_size() != (w, h):
            self._reuse_surface = Surface(w, h)
        bg = _BG_PRESETS[self.camera.bg_index][1]
        out = self.character.render_to_surface(
            width=w,
            height=h,
            mode=self.camera.mode,
            azimuth_deg=self.camera.azimuth_deg,
            elevation_deg=self.camera.elevation_deg,
            fov_deg=self.camera.fov_deg,
            ortho=self.camera.ortho,
            shadows=self.camera.shadows,
            n_xpbd_iters=int(self.cfg.n_xpbd_iters),
            bg_color=bg,
            sync_geometry=self._geometry_dirty,
            target_offset=self.camera.pan_offset,
            distance_scale=self.camera.distance_scale,
            light_azimuth_deg=self.camera.effective_light_azimuth_deg(),
            shading_audit=self.shading_audit_mode,
            out_surface=self._reuse_surface if with_hud else None,
        )
        if out is None:
            return None
        self._geometry_dirty = False
        self._frame_dirty = False
        if with_hud:
            self._draw_hud(out)
        return out

    def handle_event(
        self,
        event: Any,
        width: int,
        height: int,
        *,
        win_mod: Optional[Any] = None,
        mods_override: Optional[int] = None,
    ) -> bool:
        """Processes a single `WindowManager` event; returns False to exit viewer."""
        if win_mod is None:
            import engine.core.window as win_mod

        etype = getattr(event, "type", None)
        if etype == win_mod.QUIT:
            return False

        if etype == win_mod.VIDEORESIZE:
            self._frame_dirty = True
            return True

        if etype == win_mod.MOUSEBUTTONDOWN:
            btn = getattr(event, "button", 1)
            pos = getattr(event, "pos", None)
            if btn == 1 and pos is not None:
                if self._handle_toolbar_click(float(pos[0]), float(pos[1]), width, height):
                    return True
                if self.joints.panel_visible and self._handle_panel_click(float(pos[0]), float(pos[1]), width, height):
                    return True
            if mods_override is not None:
                mods = mods_override
            else:
                ev_mod = getattr(event, "mod", None)
                mods = int(ev_mod) if ev_mod is not None else win_mod.window_manager.get_mods()
            kmod_ctrl = getattr(win_mod, "KMOD_CTRL", 64)
            kmod_alt = getattr(win_mod, "KMOD_ALT", 256)
            pan_mod = bool(mods & (win_mod.KMOD_SHIFT | kmod_ctrl))
            if btn in (2, 3):
                self._dragging_pan = True
            elif btn == 1:
                if self._light_drag_held:
                    self._dragging_orbit = True
                elif self.camera.drag_mode == "pan":
                    if mods & kmod_alt:
                        self._dragging_orbit = True
                    else:
                        self._dragging_pan = True
                elif pan_mod:
                    self._dragging_pan = True
                else:
                    self._dragging_orbit = True
            return True

        if etype == win_mod.MOUSEBUTTONUP:
            btn = getattr(event, "button", 1)
            if btn == 1:
                self._dragging_orbit = False
                self._dragging_pan = False
                self._dragging_slider_axis = None
            elif btn in (2, 3):
                self._dragging_pan = False
            return True

        if etype == win_mod.MOUSEMOTION:
            if self._dragging_slider_axis is not None:
                pos = getattr(event, "pos", None)
                if pos is not None:
                    self._update_slider_from_x(self._dragging_slider_axis, float(pos[0]))
                return True
            dx, dy = getattr(event, "rel", (0, 0))
            if dx == 0 and dy == 0:
                return True
            if self._dragging_orbit:
                if self._light_drag_held:
                    self.camera.orbit_light(dx, viewport_w=width)
                else:
                    self.camera.orbit(dx, dy, viewport_w=width, viewport_h=height)
                self._frame_dirty = True
            elif self._dragging_pan:
                self.camera.pan(dx, dy, viewport_h=height, ref_span=self._pan_ref_span())
                self._frame_dirty = True
            return True

        if etype == win_mod.MOUSEWHEEL:
            wx = float(getattr(event, "x", 0) or 0.0)
            wy = float(getattr(event, "y", 0) or 0.0)
            if mods_override is not None:
                wmods = mods_override
            else:
                ev_mod = getattr(event, "mod", None)
                wmods = int(ev_mod) if ev_mod is not None else win_mod.window_manager.get_mods()
            kmod_alt = getattr(win_mod, "KMOD_ALT", 256)
            ref = self._pan_ref_span()
            if wx != 0.0:
                self.camera.slide_screen(wx * 0.05, 0.0, ref_span=ref)
                self._frame_dirty = True
            if wy != 0.0:
                if wmods & win_mod.KMOD_SHIFT:
                    self.camera.slide_screen(0.0, wy * 0.06, ref_span=ref)
                elif wmods & kmod_alt:
                    self.camera.slide_screen(wy * 0.06, 0.0, ref_span=ref)
                else:
                    self.camera.zoom(wy)
                self._frame_dirty = True
            return True

        if etype == win_mod.KEYUP:
            if getattr(event, "key", None) == win_mod.K_l:
                self._light_drag_held = False
            return True

        if etype == win_mod.KEYDOWN:
            key = getattr(event, "key", None)
            mods = getattr(event, "mod", 0)
            shift = bool(mods & win_mod.KMOD_SHIFT)
            ctrl = bool(mods & getattr(win_mod, "KMOD_CTRL", 64))
            uni = getattr(event, "unicode", "")
            if key == win_mod.K_ESCAPE:
                return False
            if key == win_mod.K_l:
                self._light_drag_held = True
                return True
            if uni == "?" or (key == ord("/") and shift):
                self.camera.show_help = not self.camera.show_help
                self._frame_dirty = True
                return True

            preset_keys = {
                win_mod.K_1: "front",
                win_mod.K_2: "three_quarter",
                win_mod.K_3: "right",
                win_mod.K_4: "back",
                win_mod.K_5: "left",
                win_mod.K_6: "head",
                win_mod.K_7: "eyes",
                getattr(win_mod, "K_8", ord("8")): "waist",
                getattr(win_mod, "K_9", ord("9")): "legs",
            }
            if key in preset_keys:
                self.camera.apply_preset(preset_keys[key])
                self._frame_dirty = True
            elif key == win_mod.K_SPACE:
                self.camera.turntable_active = not self.camera.turntable_active
                self._frame_dirty = True
            elif key in (win_mod.K_LEFT, win_mod.K_q):
                if ctrl and key == win_mod.K_LEFT:
                    self.camera.slide_screen(-(0.14 if shift else 0.06), 0.0, ref_span=self._pan_ref_span())
                else:
                    self.camera.step_angle(-(45.0 if shift else 15.0))
                self._frame_dirty = True
            elif key in (win_mod.K_RIGHT, win_mod.K_w):
                if ctrl and key == win_mod.K_RIGHT:
                    self.camera.slide_screen(0.14 if shift else 0.06, 0.0, ref_span=self._pan_ref_span())
                else:
                    self.camera.step_angle(45.0 if shift else 15.0)
                self._frame_dirty = True
            elif key == win_mod.K_LEFTBRACKET:
                self.camera.light_azimuth_deg = (self.camera.light_azimuth_deg - 15.0) % 360.0
                self._frame_dirty = True
            elif key == win_mod.K_RIGHTBRACKET:
                self.camera.light_azimuth_deg = (self.camera.light_azimuth_deg + 15.0) % 360.0
                self._frame_dirty = True
            elif key == win_mod.K_o:
                self.camera.ortho = not self.camera.ortho
                self._frame_dirty = True
            elif key == win_mod.K_k:
                self.camera.light_follow_camera = not self.camera.light_follow_camera
                self._set_toast(
                    "Lighting: Camera-Follow" if self.camera.light_follow_camera else "Lighting: World-Locked"
                )
            elif key == win_mod.K_t:
                self.camera.shadows = not self.camera.shadows
                self._frame_dirty = True
            elif key == win_mod.K_b:
                self.camera.bg_index = (self.camera.bg_index + 1) % len(_BG_PRESETS)
                self._set_toast(f"Backdrop: {_BG_PRESETS[self.camera.bg_index][0]}")
            elif key == win_mod.K_i:
                self.camera.show_hud = not self.camera.show_hud
                self._frame_dirty = True
            elif key == win_mod.K_r:
                self.camera.reset()
                self._frame_dirty = True
            elif key == win_mod.K_g:
                self.cycle_cloth_mode(-1 if shift else 1)
            elif key == getattr(win_mod, "K_F2", 1073741883):
                self.cycle_shading_audit(-1 if shift else 1)
            elif key == getattr(win_mod, "K_PAGEUP", 1073741899):
                self.step_roster(-1)
            elif key == getattr(win_mod, "K_PAGEDOWN", 1073741902):
                self.step_roster(1)
            elif key == win_mod.K_h:
                self.character.include_hair = not self.character.include_hair
                self.character.release_gpu()
                self._geometry_dirty = True
                self._frame_dirty = True
            elif key == win_mod.K_p:
                self._pose_idx = (self._pose_idx + (-1 if shift else 1)) % len(_POSE_CYCLE)
                self._apply_current_pose_and_face()
            elif key == win_mod.K_e:
                self._expr_idx = (self._expr_idx + (-1 if shift else 1)) % len(_EXPR_CYCLE)
                self._apply_current_pose_and_face()
            elif key == win_mod.K_v:
                self._viseme_idx = (self._viseme_idx + (-1 if shift else 1)) % len(_VISEME_CYCLE)
                self._apply_current_pose_and_face()
            elif key == win_mod.K_s:
                self._save_snapshot(width, height)
            elif key == win_mod.K_c:
                self._save_turnaround_sheet()
            elif key == win_mod.K_F5:
                self.reload_character()
            elif key == getattr(win_mod, "K_j", ord("j")):
                self.joints.panel_visible = not self.joints.panel_visible
                self._set_toast(f"Joint Inspector: {'ON' if self.joints.panel_visible else 'OFF'}")
                self._frame_dirty = True
            elif key in (getattr(win_mod, "K_TAB", 9), getattr(win_mod, "K_n", ord("n"))):
                sp = self.joints.step_joint(-1 if shift else 1)
                self._set_toast(f"Joint: {sp.label} ({sp.bone})")
                self._frame_dirty = True
            elif key == getattr(win_mod, "K_UP", 1073741906):
                if ctrl:
                    self.camera.slide_screen(0.0, -(0.14 if shift else 0.06), ref_span=self._pan_ref_span())
                    self._frame_dirty = True
                else:
                    self.joints.auto_sweep = False
                    ang = self.joints.adjust_active(15.0 if shift else 5.0)
                    self._apply_current_pose_and_face()
                    sp = self.joints.current_spec
                    ax = sp.axes[self.joints.active_axis]
                    self._set_toast(f"{sp.label}.{ax.label}: {ang:+.1f} deg")
            elif key == getattr(win_mod, "K_DOWN", 1073741905):
                if ctrl:
                    self.camera.slide_screen(0.0, 0.14 if shift else 0.06, ref_span=self._pan_ref_span())
                    self._frame_dirty = True
                else:
                    self.joints.auto_sweep = False
                    ang = self.joints.adjust_active(-(15.0 if shift else 5.0))
                    self._apply_current_pose_and_face()
                    sp = self.joints.current_spec
                    ax = sp.axes[self.joints.active_axis]
                    self._set_toast(f"{sp.label}.{ax.label}: {ang:+.1f} deg")
            elif key == getattr(win_mod, "K_d", ord("d")):
                dm = self.camera.toggle_drag_mode()
                self._set_toast(
                    "Drag Mode: SLIDE / PAN (Left-Drag moves character)"
                    if dm == "pan"
                    else "Drag Mode: ORBIT 360 deg"
                )
            elif key in (getattr(win_mod, "K_0", ord("0")), getattr(win_mod, "K_KP0", 1073741912)):
                self.camera.reset_pan()
                self._set_toast("Character Centered")
            elif uni in ("-", "_") or key == ord("-"):
                self.camera.zoom(-1.0)
                self._frame_dirty = True
            elif uni in ("=", "+") or key == ord("="):
                self.camera.zoom(1.0)
                self._frame_dirty = True
            elif key == getattr(win_mod, "K_x", ord("x")):
                ai = self.joints.set_axis(0)
                self._set_toast(f"{self.joints.current_spec.label} Axis: {self.joints.current_spec.axes[ai].label}")
            elif key == getattr(win_mod, "K_y", ord("y")):
                ai = self.joints.set_axis(1)
                self._set_toast(f"{self.joints.current_spec.label} Axis: {self.joints.current_spec.axes[ai].label}")
            elif key == getattr(win_mod, "K_z", ord("z")):
                ai = self.joints.set_axis(2)
                self._set_toast(f"{self.joints.current_spec.label} Axis: {self.joints.current_spec.axes[ai].label}")
            elif key == getattr(win_mod, "K_m", ord("m")):
                self.joints.mirror_lr = not self.joints.mirror_lr
                self._set_toast(f"Mirror L/R: {'ON' if self.joints.mirror_lr else 'OFF'}")
            elif key == getattr(win_mod, "K_a", ord("a")):
                self.joints.auto_sweep = not self.joints.auto_sweep
                self._set_toast(f"Auto-Sweep {self.joints.current_spec.label}: {'ON' if self.joints.auto_sweep else 'OFF'}")
            elif key == getattr(win_mod, "K_f", ord("f")):
                self._anim_paused = not self._anim_paused
                self._set_toast(f"Animation: {'PAUSED' if self._anim_paused else 'PLAYING'}")
            elif uni in (",", "<") or key == ord(","):
                self._anim_paused = True
                self._anim_phase = (self._anim_phase - (0.10 if shift else 0.04)) % 1.0
                self._apply_current_pose_and_face()
                self._set_toast(f"Phase: {self._anim_phase:.2f} (paused)")
            elif uni in (".", ">") or key == ord("."):
                self._anim_paused = True
                self._anim_phase = (self._anim_phase + (0.10 if shift else 0.04)) % 1.0
                self._apply_current_pose_and_face()
                self._set_toast(f"Phase: {self._anim_phase:.2f} (paused)")
            elif key in (getattr(win_mod, "K_u", ord("u")), getattr(win_mod, "K_BACKSPACE", 8)):
                if shift:
                    self.joints.reset_all()
                    self._set_toast("Reset All Joint Bends")
                else:
                    self.joints.reset_selected()
                    self._set_toast(f"Reset {self.joints.current_spec.label}")
                self._apply_current_pose_and_face()
            return True

        return True

    def run(self) -> None:
        """Opens the native GLFW studio window and runs the zero-idle 360-degree event loop."""
        import engine.core.window as win

        os.environ.pop("SDL_VIDEODRIVER", None)
        mgr = win.window_manager
        mgr.quit()
        mgr.init()
        title = self.cfg.title or f"3D Character Studio Viewer — {self._resolved.label}"
        mgr.set_title(title)
        mgr.open((int(self.cfg.width), int(self.cfg.height)), resizable=True)

        print(
            f"[3D Viewer] Inspecting '{self._resolved.label}' | "
            "Drag: Orbit 360 | Scroll: Zoom | 1-7: Views | Space: Spin | ?: Help | Esc: Quit"
        )
        clock = win.FrameClock()
        last_t = time.perf_counter()
        running = True

        try:
            while running:
                now = time.perf_counter()
                dt = min(0.1, max(0.0, now - last_t))
                last_t = now

                w, h = max(128, int(mgr.width)), max(128, int(mgr.height))
                for event in mgr.poll_events():
                    if not self.handle_event(event, w, h, win_mod=win):
                        running = False
                        break
                if not running:
                    break

                self._poll_watch_file(now)

                if self.camera.step_turntable(dt):
                    self._frame_dirty = True

                pose_anim_tick = False
                cur_pose_nm = _POSE_CYCLE[self._pose_idx]
                if (not self._anim_paused) and cur_pose_nm in ("walk_loop", "run_loop", "idle", "rom_calisthenics"):
                    rate = (
                        0.10 if cur_pose_nm == "rom_calisthenics"
                        else (1.25 if cur_pose_nm == "run_loop" else (0.95 if cur_pose_nm == "walk_loop" else 0.35))
                    )
                    self._anim_phase = (self._anim_phase + dt * rate) % 1.0
                    pose_anim_tick = True
                if self.joints.step_sweep(dt):
                    pose_anim_tick = True
                if pose_anim_tick:
                    self._apply_current_pose_and_face()

                if self._frame_dirty or self._geometry_dirty:
                    surf = self.render_frame(w, h, with_hud=True)
                    if surf is not None:
                        mgr.present(surf)
                    clock.tick(max(15, int(self.cfg.fps_cap)))
                    self._last_fps = clock.get_fps()
                else:
                    time.sleep(0.008)
        finally:
            self.character.release_gpu()
            win.quit()
            gc.collect()


def preview_character_3d(
    target: Union[str, Character3D, CharacterConfig, CharacterDNA, Any] = "businessman",
    *,
    client: Optional[str] = None,
    width: int = 960,
    height: int = 960,
    mode: str = "full_body",
    azimuth_deg: float = 0.0,
    elevation_deg: float = 6.0,
    ortho: bool = False,
    shadows: bool = False,
    turntable: bool = False,
    pose: str = "rest",
    show_joints: bool = False,
    subdiv_levels: int = 2,
    watch: bool = False,
    include_garment: bool = True,
    include_hair: bool = True,
    bare_body: bool = False,
    shading_audit: str = "skin",
    scale_factor: float = 100.0,
) -> None:
    """One-call launcher for the interactive 360-degree 3D character studio viewer."""
    vcfg = CharacterViewerConfig(
        width=width,
        height=height,
        mode=mode,
        azimuth_deg=azimuth_deg,
        elevation_deg=elevation_deg,
        ortho=ortho,
        shadows=shadows,
        turntable_active=turntable,
        pose=pose,
        show_joints=show_joints,
        subdiv_levels=subdiv_levels,
        watch=watch,
        bare_body=bare_body,
        shading_audit=shading_audit,
    )
    viewer = CharacterViewer3D(
        target,
        client=client,
        config=vcfg,
        scale_factor=scale_factor,
        include_garment=include_garment,
        include_hair=include_hair,
        bare_body=bare_body,
    )
    viewer.run()


__all__ = [
    "CharacterViewer3D",
    "CharacterViewerConfig",
    "JointAxisSpec",
    "JointBendSpec",
    "JointInspectorState",
    "OrbitCameraState",
    "ResolvedCharacterTarget",
    "preview_character_3d",
    "resolve_character_target",
]
