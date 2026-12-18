"""Hardware OpenGL 3D camera and view/perspective matrix utilities."""

import math
from typing import Any, List, Optional, Tuple, Union
import numpy as np

from engine.camera.drift import CameraDrift, orbit_around_target, resolve_camera_drift_sample

__all__ = ["GL3DCamera", "_compute_basis", "_look_at_matrix", "_perspective_matrix"]


def _compute_basis(
    eye: Union[Tuple, List, np.ndarray],
    target: Union[Tuple, List, np.ndarray],
    up: Union[Tuple, List, np.ndarray] = (0.0, 1.0, 0.0),
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute normalized ``(fwd, right, true_up)`` orthonormal basis with vertical/collinear fallbacks."""
    eye_v = np.asarray(eye, dtype=np.float64)
    target_v = np.asarray(target, dtype=np.float64)
    up_v = np.asarray(up, dtype=np.float64)

    fwd = target_v - eye_v
    norm_fwd = float(np.linalg.norm(fwd))
    fwd = fwd / norm_fwd if norm_fwd >= 1e-7 else np.array([0.0, 0.0, 1.0], dtype=np.float64)

    right = np.cross(fwd, up_v)
    norm_right = float(np.linalg.norm(right))
    if norm_right < 1e-7:
        fallback_up = (
            np.array([0.0, 0.0, 1.0], dtype=np.float64)
            if abs(float(fwd[1])) > 0.9
            else np.array([0.0, 1.0, 0.0], dtype=np.float64)
        )
        right = np.cross(fwd, fallback_up)
        norm_right = float(np.linalg.norm(right))
        if norm_right < 1e-7:
            fallback_up = np.array([1.0, 0.0, 0.0], dtype=np.float64) if abs(float(fwd[0])) < 0.9 else np.array([0.0, 0.0, 1.0], dtype=np.float64)
            right = np.cross(fwd, fallback_up)
            norm_right = float(np.linalg.norm(right))
    right = right / max(1e-12, norm_right)

    true_up = np.cross(right, fwd)
    norm_up = float(np.linalg.norm(true_up))
    if norm_up < 1e-7:
        true_up = np.array([0.0, 1.0, 0.0], dtype=np.float64)
    else:
        true_up = true_up / norm_up
    return fwd, right, true_up


def _look_at_matrix(
    eye: Union[Tuple, List, np.ndarray],
    target: Union[Tuple, List, np.ndarray],
    up: Union[Tuple, List, np.ndarray] = (0.0, 1.0, 0.0),
) -> np.ndarray:
    """Construct an OpenGL 4x4 Look-At view matrix."""
    eye_v = np.asarray(eye, dtype=np.float64)
    fwd, right, true_up = _compute_basis(eye_v, target, up)
    m = np.eye(4, dtype=np.float32)
    m[0, :3] = right.astype(np.float32)
    m[1, :3] = true_up.astype(np.float32)
    m[2, :3] = (-fwd).astype(np.float32)
    m[0, 3] = -float(np.dot(right, eye_v))
    m[1, 3] = -float(np.dot(true_up, eye_v))
    m[2, 3] = float(np.dot(fwd, eye_v))
    return m


def _perspective_matrix(
    fov_deg: float, aspect: float, near: float, far: float
) -> np.ndarray:
    """Construct an OpenGL 4x4 perspective matrix with inverted Y for screen coordinates."""
    eff_fov = max(5.0, min(165.0, float(fov_deg)))
    near_f = float(near)
    far_f = float(far)
    diff = near_f - far_f
    if abs(diff) < 1e-5:
        diff = -1e-5 if far_f >= near_f else 1e-5
    f = 1.0 / math.tan(math.radians(eff_fov) * 0.5)
    nf = 1.0 / diff
    m = np.zeros((4, 4), dtype=np.float32)
    m[0, 0] = f / max(1e-4, aspect)
    m[1, 1] = -f
    m[2, 2] = (far_f + near_f) * nf
    m[2, 3] = 2.0 * far_f * near_f * nf
    m[3, 2] = -1.0
    return m


class GL3DCamera:
    """3D camera for hardware rendering computing view and perspective matrices."""

    def __init__(
        self,
        pos: Tuple[float, float, float] = (0.0, 0.0, -800.0),
        look_at: Tuple[float, float, float] = (0.0, 0.0, 0.0),
        up: Tuple[float, float, float] = (0.0, 1.0, 0.0),
        fov: float = 60.0,
        near: float = 10.0,
        far: float = 5000.0,
        ortho_height: Optional[float] = None,
    ):
        """Initialize the OpenGL camera pose and frustum intrinsics."""
        self.pos = [float(v) for v in pos]
        self.look_at = [float(v) for v in look_at]
        self.up = [float(v) for v in up]
        self.fov = max(5.0, min(165.0, float(fov)))
        self.near = float(near)
        self.far = float(far)
        self.ortho_height = None if ortho_height is None else float(ortho_height)
        self.time_sec: float = 0.0
        self.drift_enabled: bool = False
        self.drift: Optional[CameraDrift] = None
        self.drift_timeline: Optional[Any] = None

    def set_fov(self, fov: float) -> "GL3DCamera":
        """Sets vertical field of view in degrees."""
        self.fov = max(5.0, min(165.0, float(fov)))
        return self

    def enable_handheld_drift(
        self,
        enabled: bool = True,
        preset: str = "subtle",
        amplitude: float = 1.0,
        frequency: float = 1.0,
        roll_scale: float = 1.0,
        pitch_scale: float = 1.0,
        zoom_scale: float = 1.0,
        seed: int = 42,
        pause_gain: float = 0.75,
        orbit_yaw_deg: float = 0.0,
        orbit_pitch_deg: float = 0.0,
        orbit_frequency: float = 0.085,
        timeline: Optional[Any] = None,
    ) -> "GL3DCamera":
        """Enables organic procedural handheld/steadicam camera drift, ambient orbit, and lens breathing."""
        self.drift_enabled = bool(enabled)
        if timeline is not None:
            self.drift_timeline = timeline
        if enabled:
            self.drift = CameraDrift(
                preset=preset,
                amplitude=amplitude,
                frequency=frequency,
                roll_scale=roll_scale,
                pitch_scale=pitch_scale,
                zoom_scale=zoom_scale,
                seed=seed,
                pause_gain=pause_gain,
                orbit_yaw_deg=orbit_yaw_deg,
                orbit_pitch_deg=orbit_pitch_deg,
                orbit_frequency=orbit_frequency,
            )
        return self

    def bind_timeline(self, timeline: Any) -> "GL3DCamera":
        """Binds a ``SceneTimeline`` so GL camera drift & orbit swell gently during pauses."""
        self.drift_timeline = timeline
        return self

    def _resolve_drift_state(
        self, time_sec: Optional[float] = None
    ) -> Tuple[List[float], List[float], List[float], float, float]:
        """Resolve effective ``(pos, look_at, up, fov, dzoom)`` including CameraDrift if active."""
        if not self.drift_enabled or self.drift is None:
            return list(self.pos), list(self.look_at), list(self.up), float(self.fov), 0.0

        t = self.time_sec if time_sec is None else float(time_sec)
        sample, (orb_yaw, orb_pitch) = resolve_camera_drift_sample(self, t)
        base_pos = orbit_around_target(self.pos, self.look_at, orb_yaw, orb_pitch)
        _, right, up_v = _compute_basis(base_pos, self.look_at, self.up)

        pos_arr = np.asarray(base_pos, dtype=np.float64) + right * sample.dx + up_v * sample.dy
        look_arr = np.asarray(self.look_at, dtype=np.float64)
        if abs(sample.dpitch) > 1e-6:
            ang = math.radians(sample.dpitch)
            rel = look_arr - pos_arr
            c_a, s_a = math.cos(ang), math.sin(ang)
            rel = rel * c_a + np.cross(right, rel) * s_a + right * (np.dot(right, rel) * (1.0 - c_a))
            look_arr = pos_arr + rel
            up_v = up_v * c_a + np.cross(right, up_v) * s_a + right * (np.dot(right, up_v) * (1.0 - c_a))

        post_fwd, _, up_v = _compute_basis(pos_arr, look_arr, up_v)

        if abs(sample.droll) > 1e-6:
            ang_r = math.radians(sample.droll)
            c_r, s_r = math.cos(ang_r), math.sin(ang_r)
            up_v = up_v * c_r + np.cross(post_fwd, up_v) * s_r + post_fwd * (np.dot(post_fwd, up_v) * (1.0 - c_r))
            norm_up = float(np.linalg.norm(up_v))
            if norm_up >= 1e-7:
                up_v = up_v / norm_up

        eff_fov = max(5.0, min(165.0, float(self.fov) * max(0.05, 1.0 - sample.dzoom)))
        return pos_arr.tolist(), look_arr.tolist(), up_v.tolist(), eff_fov, float(sample.dzoom)

    def get_effective_pose(self, time_sec: Optional[float] = None) -> Tuple[List[float], List[float], List[float], float]:
        """Returns ``(pos, look_at, up, fov)`` with procedural CameraDrift applied when active."""
        eff_pos, eff_look, eff_up, eff_fov, _ = self._resolve_drift_state(time_sec=time_sec)
        return eff_pos, eff_look, eff_up, eff_fov

    def set_pos(self, x: float, y: float, z: float) -> "GL3DCamera":
        """Set camera world position."""
        self.pos = [float(x), float(y), float(z)]
        return self

    def set_look_at(self, x: float, y: float, z: float) -> "GL3DCamera":
        """Set camera world look-at target."""
        self.look_at = [float(x), float(y), float(z)]
        return self

    def orbit(
        self, d_yaw_deg: float, d_pitch_deg: float, radius: Optional[float] = None
    ) -> "GL3DCamera":
        """Orbits the camera around `look_at` by `(d_yaw_deg, d_pitch_deg)`."""
        lx, ly, lz = self.look_at
        dx, dy, dz = self.pos[0] - lx, self.pos[1] - ly, self.pos[2] - lz
        curr_radius = math.sqrt(dx * dx + dy * dy + dz * dz)
        target_radius = curr_radius if radius is None else max(1e-6, float(radius))
        yaw = math.atan2(dx, dz) + math.radians(d_yaw_deg)
        sin_p = max(-1.0, min(1.0, dy / max(curr_radius, 1e-6)))
        pitch = max(
            -math.pi / 2.0 + 0.05,
            min(math.pi / 2.0 - 0.05, math.asin(sin_p) + math.radians(d_pitch_deg)),
        )
        self.pos = [
            lx + target_radius * math.cos(pitch) * math.sin(yaw),
            ly + target_radius * math.sin(pitch),
            lz + target_radius * math.cos(pitch) * math.cos(yaw),
        ]
        return self

    @classmethod
    def from_perspective_camera(cls, cam: Any) -> "GL3DCamera":
        """Converts an Camera3D (including drift) or returns existing GL3DCamera."""
        if isinstance(cam, GL3DCamera):
            return cam
        if hasattr(cam, "get_effective_pose"):
            eff_pos, eff_look, eff_up, eff_fov = cam.get_effective_pose()
            return cls(
                pos=eff_pos,
                look_at=eff_look,
                up=eff_up,
                fov=eff_fov,
                near=float(getattr(cam, "near", 10.0)),
                far=float(getattr(cam, "far", 5000.0)),
            )
        return cls(
            pos=list(getattr(cam, "pos", (0.0, 0.0, -800.0))),
            look_at=list(getattr(cam, "look_at", (0.0, 0.0, 0.0))),
            up=list(getattr(cam, "up", (0.0, 1.0, 0.0))),
            fov=float(getattr(cam, "fov", 60.0)),
            near=float(getattr(cam, "near", 10.0)),
            far=float(getattr(cam, "far", 5000.0)),
        )

    def get_view_matrix(self, time_sec: Optional[float] = None) -> np.ndarray:
        """Compute the 4x4 OpenGL view matrix."""
        eff_pos, eff_look, eff_up, _ = self.get_effective_pose(time_sec=time_sec)
        return _look_at_matrix(eff_pos, eff_look, eff_up)

    def get_projection_matrix(self, width: int, height: int, time_sec: Optional[float] = None) -> np.ndarray:
        """Compute the 4x4 OpenGL projection matrix (perspective or Y-inverted orthographic)."""
        aspect = max(1e-4, width / float(max(1, height)))
        _, _, _, eff_fov, dzoom = self._resolve_drift_state(time_sec=time_sec)
        if self.ortho_height is not None:
            eff_ortho_h = float(self.ortho_height) * max(0.05, 1.0 - dzoom)
            half_h = max(1e-4, eff_ortho_h * 0.5)
            half_w = half_h * aspect
            denom = self.far - self.near
            nf = 1.0 / (denom if abs(denom) >= 1e-5 else (1e-5 if denom >= 0.0 else -1e-5))
            m = np.zeros((4, 4), dtype=np.float32)
            m[0, 0] = 1.0 / half_w
            m[1, 1] = -1.0 / half_h
            m[2, 2] = -2.0 * nf
            m[2, 3] = -(self.far + self.near) * nf
            m[3, 3] = 1.0
            return m
        return _perspective_matrix(eff_fov, aspect, self.near, self.far)

    def project(
        self,
        x: float,
        y: float,
        z: float,
        screen_w: float = 1920.0,
        screen_h: float = 1080.0,
        time_sec: Optional[float] = None,
    ) -> Optional[Tuple[float, float, float]]:
        """Projects a 3D world point to ``(sx, sy, depth)`` screen pixels."""
        view = self.get_view_matrix(time_sec=time_sec)
        proj = self.get_projection_matrix(int(max(1.0, screen_w)), int(max(1.0, screen_h)), time_sec=time_sec)
        view_pt = view @ np.array([float(x), float(y), float(z), 1.0], dtype=np.float32)
        cz = float(-view_pt[2])
        if cz < self.near or cz > self.far:
            return None
        clip = proj @ view_pt
        if abs(float(clip[3])) < 1e-6:
            return None
        return (
            (float(clip[0] / clip[3]) * 0.5 + 0.5) * float(screen_w),
            (float(clip[1] / clip[3]) * 0.5 + 0.5) * float(screen_h),
            cz,
        )
