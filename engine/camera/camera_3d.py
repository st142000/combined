"""
3D Perspective Camera & Quaternion Subsystem
Provides 6-DOF camera positioning, target tracking, spherical orbiting,
gimbal-lock-free quaternions with SLERP, perspective divide, frustum near/far
clipping, and 4x4 view/projection matrices.
"""

import math
from typing import Any, List, Optional, Tuple
import numpy as np

from engine.camera.drift import CameraDrift, orbit_around_target, resolve_camera_drift_sample
from engine.camera.gl_camera import GL3DCamera, _compute_basis, _look_at_matrix, _perspective_matrix

__all__ = ["Camera3D", "Quaternion"]


def _clamp(v: float, lo: float, hi: float) -> float:
    """Clamp ``v`` into the inclusive interval ``[lo, hi]``."""
    return max(lo, min(hi, v))


def _norm3(v: Tuple[float, float, float]) -> Tuple[float, float, float]:
    """Return unit-length 3-vector, or the zero vector for degenerate inputs."""
    d = math.sqrt(v[0]**2 + v[1]**2 + v[2]**2)
    if d < 1e-9:
        return (0.0, 0.0, 0.0)
    return (v[0] / d, v[1] / d, v[2] / d)


def _sub3(a: Tuple[float, float, float], b: Tuple[float, float, float]) -> Tuple[float, float, float]:
    """Return component-wise difference ``a - b``."""
    return (a[0] - b[0], a[1] - b[1], a[2] - b[2])


class Quaternion:
    """
    Unit quaternion (w, x, y, z) for gimbal-lock-free 3D rotations and SLERP interpolation.
    """
    __slots__ = ("w", "x", "y", "z")

    def __init__(self, w: float = 1.0, x: float = 0.0, y: float = 0.0, z: float = 0.0):
        """Initialize instance state."""
        self.w = float(w)
        self.x = float(x)
        self.y = float(y)
        self.z = float(z)

    @classmethod
    def identity(cls) -> "Quaternion":
        """Return the multiplicative identity quaternion."""
        return cls(1.0, 0.0, 0.0, 0.0)

    @classmethod
    def from_axis_angle(cls, axis: Tuple[float, float, float], angle_deg: float) -> "Quaternion":
        """Construct a unit quaternion from an axis vector and angle in degrees."""
        ax = _norm3((float(axis[0]), float(axis[1]), float(axis[2])))
        if ax == (0.0, 0.0, 0.0):
            return cls.identity()
        half = math.radians(float(angle_deg)) * 0.5
        s = math.sin(half)
        return cls(math.cos(half), ax[0] * s, ax[1] * s, ax[2] * s).normalized()

    @classmethod
    def from_euler(cls, rx_deg: float = 0.0, ry_deg: float = 0.0, rz_deg: float = 0.0, order: str = "xyz") -> "Quaternion":
        """Construct a unit quaternion from Euler angles in degrees and axis order."""
        qx = cls.from_axis_angle((1.0, 0.0, 0.0), rx_deg)
        qy = cls.from_axis_angle((0.0, 1.0, 0.0), ry_deg)
        qz = cls.from_axis_angle((0.0, 0.0, 1.0), rz_deg)
        mapping = {"x": qx, "y": qy, "z": qz}
        q = cls.identity()
        for ch in order.lower():
            if ch in mapping:
                q = mapping[ch] * q
        return q.normalized()

    @classmethod
    def from_matrix(cls, mat: np.ndarray) -> "Quaternion":
        """Extract a unit quaternion from a 3x3 or 4x4 rotation matrix."""
        m = np.asarray(mat, dtype=np.float64)
        trace = m[0, 0] + m[1, 1] + m[2, 2]
        if trace > 0.0:
            s = math.sqrt(max(1e-12, trace + 1.0)) * 2.0
            return cls(0.25 * s, (m[2, 1] - m[1, 2]) / s, (m[0, 2] - m[2, 0]) / s, (m[1, 0] - m[0, 1]) / s).normalized()
        if m[0, 0] > m[1, 1] and m[0, 0] > m[2, 2]:
            s = math.sqrt(max(1e-12, 1.0 + m[0, 0] - m[1, 1] - m[2, 2])) * 2.0
            return cls((m[2, 1] - m[1, 2]) / s, 0.25 * s, (m[0, 1] + m[1, 0]) / s, (m[0, 2] + m[2, 0]) / s).normalized()
        if m[1, 1] > m[2, 2]:
            s = math.sqrt(max(1e-12, 1.0 + m[1, 1] - m[0, 0] - m[2, 2])) * 2.0
            return cls((m[0, 2] - m[2, 0]) / s, (m[0, 1] + m[1, 0]) / s, 0.25 * s, (m[1, 2] + m[2, 1]) / s).normalized()
        s = math.sqrt(max(1e-12, 1.0 + m[2, 2] - m[0, 0] - m[1, 1])) * 2.0
        return cls((m[1, 0] - m[0, 1]) / s, (m[0, 2] + m[2, 0]) / s, (m[1, 2] + m[2, 1]) / s, 0.25 * s).normalized()

    def normalized(self) -> "Quaternion":
        """Return a unit-normalized copy of this quaternion."""
        n = math.sqrt(self.w * self.w + self.x * self.x + self.y * self.y + self.z * self.z)
        if n < 1e-12:
            return Quaternion.identity()
        inv = 1.0 / n
        return Quaternion(self.w * inv, self.x * inv, self.y * inv, self.z * inv)

    def conjugate(self) -> "Quaternion":
        """Return the quaternion conjugate (inverse for unit quaternions)."""
        return Quaternion(self.w, -self.x, -self.y, -self.z)

    def dot(self, other: "Quaternion") -> float:
        """Return the 4D scalar dot product with ``other``."""
        return self.w * other.w + self.x * other.x + self.y * other.y + self.z * other.z

    def __mul__(self, other: "Quaternion") -> "Quaternion":
        """Compose this quaternion rotation with ``other`` via Hamilton product."""
        w1, x1, y1, z1 = self.w, self.x, self.y, self.z
        w2, x2, y2, z2 = other.w, other.x, other.y, other.z
        return Quaternion(
            w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
            w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
            w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
            w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
        )

    @staticmethod
    def slerp(q1: "Quaternion", q2: "Quaternion", t: float) -> "Quaternion":
        """Spherical linear interpolation between two quaternions over ``t`` in [0, 1]."""
        t = _clamp(float(t), 0.0, 1.0)
        a = q1.normalized()
        b = q2.normalized()
        cos_theta = a.dot(b)
        if cos_theta < 0.0:
            b = Quaternion(-b.w, -b.x, -b.y, -b.z)
            cos_theta = -cos_theta
        if cos_theta > 0.9995:
            return Quaternion(
                a.w + t * (b.w - a.w),
                a.x + t * (b.x - a.x),
                a.y + t * (b.y - a.y),
                a.z + t * (b.z - a.z),
            ).normalized()
        theta_0 = math.acos(_clamp(cos_theta, -1.0, 1.0))
        theta = theta_0 * t
        sin_theta = math.sin(theta)
        sin_theta_0 = math.sin(theta_0)
        s0 = math.cos(theta) - cos_theta * sin_theta / sin_theta_0
        s1 = sin_theta / sin_theta_0
        return Quaternion(
            s0 * a.w + s1 * b.w,
            s0 * a.x + s1 * b.x,
            s0 * a.y + s1 * b.y,
            s0 * a.z + s1 * b.z,
        ).normalized()

    def to_matrix3(self) -> np.ndarray:
        """Convert this quaternion into a 3x3 float32 rotation matrix."""
        q = self.normalized()
        w, x, y, z = q.w, q.x, q.y, q.z
        xx, yy, zz = x * x, y * y, z * z
        xy, xz, yz = x * y, x * z, y * z
        wx, wy, wz = w * x, w * y, w * z
        return np.array([
            [1.0 - 2.0 * (yy + zz), 2.0 * (xy - wz),       2.0 * (xz + wy)],
            [2.0 * (xy + wz),       1.0 - 2.0 * (xx + zz), 2.0 * (yz - wx)],
            [2.0 * (xz - wy),       2.0 * (yz + wx),       1.0 - 2.0 * (xx + yy)],
        ], dtype=np.float32)

    def to_matrix4(self) -> np.ndarray:
        """Convert this quaternion into a 4x4 homogeneous rotation matrix."""
        m = np.eye(4, dtype=np.float32)
        m[:3, :3] = self.to_matrix3()
        return m

    def rotate_vec(self, v: Tuple[float, float, float]) -> Tuple[float, float, float]:
        """Rotate 3D vector ``v`` by this quaternion in full double precision."""
        q = self.normalized()
        qw, qx, qy, qz = q.w, q.x, q.y, q.z
        vx, vy, vz = float(v[0]), float(v[1]), float(v[2])
        tx = 2.0 * (qy * vz - qz * vy)
        ty = 2.0 * (qz * vx - qx * vz)
        tz = 2.0 * (qx * vy - qy * vx)
        return (
            vx + qw * tx + (qy * tz - qz * ty),
            vy + qw * ty + (qz * tx - qx * tz),
            vz + qw * tz + (qx * ty - qy * tx),
        )

    def __repr__(self) -> str:
        """Return developer string representation of quaternion components."""
        return f"Quaternion(w={self.w:.4f}, x={self.x:.4f}, y={self.y:.4f}, z={self.z:.4f})"


class Camera3D:
    """
    3D perspective camera for projection onto engine logical screen space.

    Parameters
    ----------
    pos           : Camera world position (x, y, z)
    look_at       : Target point camera faces (x, y, z)
    up            : Up vector (default (0, 1, 0))
    fov           : Vertical field of view in degrees (default 60)
    near, far     : Frustum clipping distances
    screen_w, h   : Logical screen dimensions in pixels
    """

    def __init__(self,
                 pos=(0, 0, -800),
                 look_at=(0, 0, 0),
                 target=None,
                 up=(0, 1, 0),
                 fov=60,
                 near=10,
                 far=5000,
                 screen_w=1920,
                 screen_h=1080):
        """Initialize instance state."""
        self.pos      = [float(x) for x in pos]
        self.look_at  = [float(x) for x in (target if target is not None else look_at)]
        self.up       = [float(x) for x in up]
        self.fov      = _clamp(float(fov), 5.0, 165.0)
        self.near     = float(near)
        self.far      = float(far)
        self.screen_w = int(screen_w)
        self.screen_h = int(screen_h)

        # Procedural handheld camera drift
        self.time_sec: float = 0.0
        self.drift_enabled: bool = False
        self.drift: Optional[Any] = None
        self.drift_timeline: Optional[Any] = None

        self._build_basis()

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
    ) -> "Camera3D":
        """
        Enables organic handheld / steadicam camera drift, ambient orbit, and lens breathing.
        Presets: 'subtle', 'handheld', 'cinematic', 'drone', 'wobble'.
        """
        self.drift_enabled = enabled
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

    def bind_timeline(self, timeline: Any) -> "Camera3D":
        """Binds a ``SceneTimeline`` so 3D drift & ambient orbit swell gently during pauses."""
        self.drift_timeline = timeline
        return self

    def _build_basis(self):
        """Recompute camera basis vectors from pos + look_at."""
        fwd, right, up = _compute_basis(self.pos, self.look_at, self.up)
        self._fwd   = (float(fwd[0]), float(fwd[1]), float(fwd[2]))
        self._right = (float(right[0]), float(right[1]), float(right[2]))
        self._up    = (float(up[0]), float(up[1]), float(up[2]))
        self._f     = 1.0 / math.tan(math.radians(_clamp(self.fov, 5.0, 165.0)) / 2.0)

    def set_pos(self, x: float, y: float, z: float) -> "Camera3D":
        """Set camera world position and rebuild the camera basis."""
        self.pos = [float(x), float(y), float(z)]
        self._build_basis()
        return self

    def set_look_at(self, x: float, y: float, z: float) -> "Camera3D":
        """Set camera look-at target and rebuild the camera basis."""
        self.look_at = [float(x), float(y), float(z)]
        self._build_basis()
        return self

    def set_fov(self, fov_deg: float) -> "Camera3D":
        """Clamp and set vertical field of view in degrees."""
        self.fov = _clamp(float(fov_deg), 5.0, 165.0)
        self._build_basis()
        return self

    def dolly(self, delta: float) -> "Camera3D":
        """Move camera toward/away from look_at along its view axis."""
        self._build_basis()
        dist = math.sqrt(sum((self.look_at[i] - self.pos[i]) ** 2 for i in range(3)))
        step = min(float(delta), max(0.0, dist - max(self.near + 1.0, 1.0))) if delta > 0 else float(delta)
        for i in range(3):
            self.pos[i] += self._fwd[i] * step
        self._build_basis()
        return self

    def pan(self, dx: float, dy: float) -> "Camera3D":
        """Translate both pos and look_at in the camera's local right/up plane."""
        self._build_basis()
        for i in range(3):
            delta = self._right[i] * float(dx) + self._up[i] * float(dy)
            self.pos[i] += delta
            self.look_at[i] += delta
        self._build_basis()
        return self

    def project(self, x: float, y: float, z: float, time_sec: Optional[float] = None) -> Optional[Tuple[float, float, float]]:
        """
        Project world point ``(x, y, z)`` to logical screen coordinates.
        Returns ``(sx, sy, depth)`` or ``None`` if clipped by near/far planes.
        ``sx, sy`` are top-left-origin logical screen pixels in ``[0, screen_w] x [0, screen_h]``
        with screen center at ``(screen_w * 0.5, screen_h * 0.5)``.
        """
        eff_pos, eff_look, eff_up, eff_fov = self.get_effective_pose(time_sec=time_sec)
        fwd, right, up = _compute_basis(eff_pos, eff_look, eff_up)
        f = 1.0 / math.tan(math.radians(_clamp(eff_fov, 5.0, 165.0)) * 0.5)

        dx, dy, dz = float(x) - eff_pos[0], float(y) - eff_pos[1], float(z) - eff_pos[2]
        cx = dx * float(right[0]) + dy * float(right[1]) + dz * float(right[2])
        cy = dx * float(up[0])    + dy * float(up[1])    + dz * float(up[2])
        cz = dx * float(fwd[0])   + dy * float(fwd[1])   + dz * float(fwd[2])

        if cz < self.near or cz > self.far or abs(cz) < 1e-6:
            return None

        aspect = self.screen_w / max(1.0, float(self.screen_h))
        half_w = self.screen_w * 0.5
        half_h = self.screen_h * 0.5
        sx =  (cx / (cz * aspect)) * f * half_w + half_w
        sy = -(cy / cz)            * f * half_h + half_h

        return sx, sy, cz

    def orbit(self, d_yaw_deg: float, d_pitch_deg: float, radius: Optional[float] = None) -> "Camera3D":
        """
        Orbit camera around look_at point by (d_yaw, d_pitch) degrees.
        Preserves current distance if radius is None.
        """
        lx, ly, lz = self.look_at
        px, py, pz = self.pos

        dx, dy, dz = px - lx, py - ly, pz - lz
        curr_radius = math.sqrt(dx * dx + dy * dy + dz * dz)
        target_radius = curr_radius if radius is None else max(1e-6, float(radius))

        yaw   = math.atan2(dx, dz) + math.radians(d_yaw_deg)
        pitch = math.asin(_clamp(dy / max(curr_radius, 1e-6), -1.0, 1.0))
        pitch = _clamp(pitch + math.radians(d_pitch_deg), -math.pi/2.0 + 0.05, math.pi/2.0 - 0.05)

        self.pos[0] = lx + target_radius * math.cos(pitch) * math.sin(yaw)
        self.pos[1] = ly + target_radius * math.sin(pitch)
        self.pos[2] = lz + target_radius * math.cos(pitch) * math.cos(yaw)
        self._build_basis()
        return self

    def get_effective_pose(self, time_sec: Optional[float] = None) -> Tuple[List[float], List[float], List[float], float]:
        """Returns (pos, look_at, up, fov) including procedural CameraDrift if enabled."""
        if not self.drift_enabled or self.drift is None:
            return list(self.pos), list(self.look_at), list(self.up), float(self.fov)

        t = self.time_sec if time_sec is None else float(time_sec)
        sample, (orb_yaw, orb_pitch) = resolve_camera_drift_sample(self, t)
        base_pos = orbit_around_target(self.pos, self.look_at, orb_yaw, orb_pitch)
        _, right, up_v = _compute_basis(base_pos, self.look_at, self.up)
        right_t = (float(right[0]), float(right[1]), float(right[2]))
        up_t = (float(up_v[0]), float(up_v[1]), float(up_v[2]))

        eff_pos = [
            base_pos[0] + right_t[0] * sample.dx + up_t[0] * sample.dy,
            base_pos[1] + right_t[1] * sample.dx + up_t[1] * sample.dy,
            base_pos[2] + right_t[2] * sample.dx + up_t[2] * sample.dy,
        ]
        eff_look = list(self.look_at)
        if abs(sample.dpitch) > 1e-6:
            q_pitch = Quaternion.from_axis_angle(right_t, sample.dpitch)
            rel = _sub3(tuple(eff_look), tuple(eff_pos))
            rot_rel = q_pitch.rotate_vec(rel)
            eff_look = [eff_pos[0] + rot_rel[0], eff_pos[1] + rot_rel[1], eff_pos[2] + rot_rel[2]]
            up_t = q_pitch.rotate_vec(up_t)

        post_fwd_v, _, post_up_v = _compute_basis(eff_pos, eff_look, up_t)
        post_fwd = (float(post_fwd_v[0]), float(post_fwd_v[1]), float(post_fwd_v[2]))
        up_t = (float(post_up_v[0]), float(post_up_v[1]), float(post_up_v[2]))

        eff_up = list(up_t)
        if abs(sample.droll) > 1e-6:
            q_roll = Quaternion.from_axis_angle(post_fwd, sample.droll)
            eff_up = list(_norm3(q_roll.rotate_vec(up_t)))

        eff_fov = _clamp(self.fov * max(0.05, 1.0 - sample.dzoom), 5.0, 165.0)
        return eff_pos, eff_look, eff_up, eff_fov

    def to_gl_camera(self, time_sec: Optional[float] = None):
        """Converts this Camera3D (including active drift) into a hardware GL3DCamera."""
        eff_pos, eff_look, eff_up, eff_fov = self.get_effective_pose(time_sec=time_sec)
        return GL3DCamera(
            pos=tuple(eff_pos),
            look_at=tuple(eff_look),
            up=tuple(eff_up),
            fov=eff_fov,
            near=self.near,
            far=self.far
        )

    def get_view_matrix(self, time_sec: Optional[float] = None) -> np.ndarray:
        """Constructs an OpenGL 4x4 Look-At view matrix, applying continuous procedural drift if enabled."""
        eff_pos, eff_look, eff_up, _ = self.get_effective_pose(time_sec=time_sec)
        return _look_at_matrix(eff_pos, eff_look, eff_up)

    def get_projection_matrix(self, width: Optional[int] = None, height: Optional[int] = None,
                              time_sec: Optional[float] = None) -> np.ndarray:
        """Constructs an OpenGL 4x4 perspective matrix with inverted Y, respecting drift zoom."""
        w = width if width is not None else self.screen_w
        h = height if height is not None else self.screen_h
        aspect = max(1e-4, float(w) / float(max(1, h)))
        _, _, _, eff_fov = self.get_effective_pose(time_sec=time_sec)
        return _perspective_matrix(eff_fov, aspect, self.near, self.far)

