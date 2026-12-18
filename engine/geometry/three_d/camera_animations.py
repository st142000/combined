"""3D camera choreography and PBR material pulse animations."""

import math
from typing import Any, List, Optional, Tuple

from engine.nodes import Animation
from engine.utils.easing import Easing
from .gl_mesh import GL3DMesh


def _eval_ease(ease: Any, t: float) -> float:
    """Internal helper to eval ease."""
    t = max(0.0, min(1.0, float(t)))
    fn = ease if callable(ease) else Easing.get(str(ease))
    return float(fn(t))


def _catmull_rom_eval(points: List[Tuple[float, float, float]], u: float, alpha: float = 0.5) -> Tuple[float, float, float]:
    """Evaluates a centripetal Catmull-Rom 3D spline across ``points`` at normalized ``u in [0, 1]``."""
    n = len(points)
    if n == 0:
        return (0.0, 0.0, 0.0)
    if n == 1:
        return points[0]
    if n == 2:
        t = max(0.0, min(1.0, float(u)))
        return (
            points[0][0] + (points[1][0] - points[0][0]) * t,
            points[0][1] + (points[1][1] - points[0][1]) * t,
            points[0][2] + (points[1][2] - points[0][2]) * t,
        )

    # Pad phantom endpoints linearly so curve enters/exits cleanly at endpoints
    p_start = (2 * points[0][0] - points[1][0], 2 * points[0][1] - points[1][1], 2 * points[0][2] - points[1][2])
    p_end = (2 * points[-1][0] - points[-2][0], 2 * points[-1][1] - points[-2][1], 2 * points[-1][2] - points[-2][2])
    pts = [p_start] + list(points) + [p_end]

    segs = n - 1
    scaled = max(0.0, min(float(segs), float(u) * segs))
    idx = min(segs - 1, int(math.floor(scaled)))
    local_u = scaled - idx

    p0, p1, p2, p3 = pts[idx], pts[idx + 1], pts[idx + 2], pts[idx + 3]

    def _tj(ti: float, pa: Tuple[float, float, float], pb: Tuple[float, float, float]) -> float:
        d = math.sqrt((pb[0] - pa[0]) ** 2 + (pb[1] - pa[1]) ** 2 + (pb[2] - pa[2]) ** 2)
        return ti + max(1e-4, d) ** alpha

    t0 = 0.0
    t1 = _tj(t0, p0, p1)
    t2 = _tj(t1, p1, p2)
    t3 = _tj(t2, p2, p3)
    t = t1 + (t2 - t1) * local_u

    def _lerp3(a: Tuple[float, float, float], b: Tuple[float, float, float], wa: float, wb: float) -> Tuple[float, float, float]:
        return (a[0] * wa + b[0] * wb, a[1] * wa + b[1] * wb, a[2] * wa + b[2] * wb)

    a1 = _lerp3(p0, p1, (t1 - t) / max(1e-5, t1 - t0), (t - t0) / max(1e-5, t1 - t0))
    a2 = _lerp3(p1, p2, (t2 - t) / max(1e-5, t2 - t1), (t - t1) / max(1e-5, t2 - t1))
    a3 = _lerp3(p2, p3, (t3 - t) / max(1e-5, t3 - t2), (t - t2) / max(1e-5, t3 - t2))
    b1 = _lerp3(a1, a2, (t2 - t) / max(1e-5, t2 - t0), (t - t0) / max(1e-5, t2 - t0))
    b2 = _lerp3(a2, a3, (t3 - t) / max(1e-5, t3 - t1), (t - t1) / max(1e-5, t3 - t1))
    return _lerp3(b1, b2, (t2 - t) / max(1e-5, t2 - t1), (t - t1) / max(1e-5, t2 - t1))


class OrbitCamera3D(Animation):
    """Smooth spherical 3D camera orbit animation around look_at."""

    def __init__(
        self,
        camera: Any,
        d_yaw_deg: float = 360.0,
        d_pitch_deg: float = 0.0,
        end_radius: Optional[float] = None,
        duration: float = 2.0,
        ease: str = "smooth",
        **kwargs,
    ):
        """Initialize instance state."""
        if kwargs:
            raise TypeError(f"OrbitCamera3D() got unexpected keyword argument(s): {', '.join(sorted(kwargs))}")
        super().__init__(target=camera, duration=duration, ease=ease)
        self.d_yaw = float(d_yaw_deg)
        self.d_pitch = float(d_pitch_deg)
        self.end_radius = float(end_radius) if end_radius is not None else None
        self._start_pos: List[float] = [0.0, 0.0, -800.0]
        self._start_radius: float = 800.0

    def start(self):
        """Captures starting camera position for orbital motion."""
        self._start_pos = list(self.target.pos)
        lx, ly, lz = self.target.look_at
        dx, dy, dz = self._start_pos[0] - lx, self._start_pos[1] - ly, self._start_pos[2] - lz
        self._start_radius = math.sqrt(dx * dx + dy * dy + dz * dz)

    def interpolate(self, t: float):
        """Interpolate."""
        e = _eval_ease(self.ease, t)
        self.target.pos = list(self._start_pos)
        if hasattr(self.target, "_build_basis"):
            self.target._build_basis()
        r = (
            self._start_radius + (self.end_radius - self._start_radius) * e
            if self.end_radius is not None
            else self._start_radius
        )
        self.target.orbit(self.d_yaw * e, self.d_pitch * e, radius=r)

    def finish(self):
        """Applies final animation state at ``t = 1.0``."""
        self.interpolate(1.0)


class FlyCamera3D(Animation):
    """Smooth 6-DOF 3D camera flight interpolating position, look_at, and FOV."""

    def __init__(
        self,
        camera: Any,
        end_pos: Optional[Tuple[float, float, float]] = None,
        end_look_at: Optional[Tuple[float, float, float]] = None,
        end_fov: Optional[float] = None,
        duration: float = 2.0,
        ease: str = "smooth",
        **kwargs,
    ):
        """Initialize instance state."""
        if kwargs:
            raise TypeError(f"FlyCamera3D() got unexpected keyword argument(s): {', '.join(sorted(kwargs))}")
        super().__init__(target=camera, duration=duration, ease=ease)
        self.end_pos = tuple(float(v) for v in end_pos[:3]) if end_pos is not None else None
        self.end_look_at = tuple(float(v) for v in end_look_at[:3]) if end_look_at is not None else None
        self.end_fov = float(end_fov) if end_fov is not None else None
        self._start_pos: Tuple[float, float, float] = (0.0, 0.0, -800.0)
        self._start_look: Tuple[float, float, float] = (0.0, 0.0, 0.0)
        self._start_fov: float = 60.0

    def start(self):
        """Captures initial camera coordinates before flying."""
        self._start_pos = tuple(float(v) for v in self.target.pos[:3])
        self._start_look = tuple(float(v) for v in self.target.look_at[:3])
        self._start_fov = float(getattr(self.target, "fov", 60.0))

    def interpolate(self, t: float):
        """Interpolate."""
        e = _eval_ease(self.ease, t)
        if self.end_pos is not None:
            px = self._start_pos[0] + (self.end_pos[0] - self._start_pos[0]) * e
            py = self._start_pos[1] + (self.end_pos[1] - self._start_pos[1]) * e
            pz = self._start_pos[2] + (self.end_pos[2] - self._start_pos[2]) * e
            self.target.set_pos(px, py, pz)
        if self.end_look_at is not None:
            lx = self._start_look[0] + (self.end_look_at[0] - self._start_look[0]) * e
            ly = self._start_look[1] + (self.end_look_at[1] - self._start_look[1]) * e
            lz = self._start_look[2] + (self.end_look_at[2] - self._start_look[2]) * e
            self.target.set_look_at(lx, ly, lz)
        if self.end_fov is not None and hasattr(self.target, "set_fov"):
            self.target.set_fov(self._start_fov + (self.end_fov - self._start_fov) * e)

    def finish(self):
        """Applies final animation state at ``t = 1.0``."""
        self.interpolate(1.0)


class MaterialPulse3D(Animation):
    """Smooth sinusoidal/eased PBR emissive and/or opacity pulse animation."""

    def __init__(
        self,
        target: Any,
        emissive_range: Tuple[float, float] = (0.2, 1.4),
        opacity_range: Optional[Tuple[float, float]] = None,
        cycles: float = 1.0,
        duration: float = 1.0,
        ease: str = "linear",
        **kwargs,
    ):
        """Initialize instance state."""
        if kwargs:
            raise TypeError(f"MaterialPulse3D() got unexpected keyword argument(s): {', '.join(sorted(kwargs))}")
        super().__init__(target=target, duration=duration, ease=ease)
        self.emissive_range = (float(emissive_range[0]), float(emissive_range[1]))
        self.opacity_range = (float(opacity_range[0]), float(opacity_range[1])) if opacity_range is not None else None
        self.cycles = float(cycles)

    def _get_mat(self):
        """Return mat."""
        if isinstance(self.target, GL3DMesh):
            return self.target.material
        if hasattr(self.target, "to_gl_mesh"):
            gm = self.target.to_gl_mesh()
            if gm is not None:
                return gm.material
        return getattr(self.target, "material", None)

    def interpolate(self, t: float):
        """Interpolate."""
        e = _eval_ease(self.ease, t)
        wave = 0.5 - 0.5 * math.cos(2.0 * math.pi * self.cycles * e)
        mat = self._get_mat()
        if mat is not None:
            e0, e1 = self.emissive_range
            mat.emissive_strength = e0 + (e1 - e0) * wave
            if self.opacity_range is not None:
                o0, o1 = self.opacity_range
                op = o0 + (o1 - o0) * wave
                mat.opacity = op
                mat.base_opacity = op

    def finish(self):
        """Applies final animation state at ``t = 1.0``."""
        self.interpolate(1.0)


class SplineCamera3D(Animation):
    """Smooth C^1 centripetal Catmull-Rom 3D camera trajectory across waypoints."""

    def __init__(
        self,
        camera: Any,
        waypoints: List[Tuple[float, float, float]],
        look_at_points: Optional[List[Tuple[float, float, float]]] = None,
        fov_points: Optional[List[float]] = None,
        duration: float = 3.0,
        ease: Any = "snappy",
        **kwargs,
    ):
        """Initialize multi-waypoint 3D spline trajectory."""
        if kwargs:
            raise TypeError(f"SplineCamera3D() got unexpected keyword argument(s): {', '.join(sorted(kwargs))}")
        super().__init__(target=camera, duration=duration, ease=ease)
        self.waypoints = [tuple(float(v) for v in p[:3]) for p in waypoints]
        self.look_at_points = [tuple(float(v) for v in p[:3]) for p in look_at_points] if look_at_points else None
        self.fov_points = [float(f) for f in fov_points] if fov_points else None
        self._start_pos: Tuple[float, float, float] = (0.0, 0.0, -800.0)

    def start(self):
        """Captures initial camera pose in case waypoints start from current position."""
        self._start_pos = tuple(float(v) for v in self.target.pos[:3])

    def interpolate(self, t: float):
        """Interpolate along the Catmull-Rom spline."""
        e = _eval_ease(self.ease, t)
        pts = self.waypoints if self.waypoints else [self._start_pos]
        px, py, pz = _catmull_rom_eval(pts, e)
        self.target.set_pos(px, py, pz)
        if self.look_at_points:
            lx, ly, lz = _catmull_rom_eval(self.look_at_points, e)
            self.target.set_look_at(lx, ly, lz)
        if self.fov_points and hasattr(self.target, "set_fov"):
            nf = len(self.fov_points)
            if nf == 1:
                self.target.set_fov(self.fov_points[0])
            else:
                u = max(0.0, min(float(nf - 1), e * (nf - 1)))
                idx = min(nf - 2, int(math.floor(u)))
                frac = u - idx
                self.target.set_fov(self.fov_points[idx] + (self.fov_points[idx + 1] - self.fov_points[idx]) * frac)

    def finish(self):
        """Applies final spline waypoint at ``t = 1.0``."""
        self.interpolate(1.0)


class WhipPanCamera3D(FlyCamera3D):
    """Asymmetric whip-pan 3D camera transition with subtle overshoot/settle."""

    def __init__(
        self,
        camera: Any,
        end_pos: Optional[Tuple[float, float, float]] = None,
        end_look_at: Optional[Tuple[float, float, float]] = None,
        end_fov: Optional[float] = None,
        duration: float = 0.75,
        ease: Any = "whip",
        overshoot: float = 0.0,
        **kwargs,
    ):
        """Initialize rapid whip-pan camera flight."""
        super().__init__(
            camera=camera, end_pos=end_pos, end_look_at=end_look_at,
            end_fov=end_fov, duration=duration, ease=ease, **kwargs,
        )
        self.overshoot = float(overshoot)

    def interpolate(self, t: float):
        """Interpolate with optional physical overshoot settle."""
        e = _eval_ease(self.ease, t)
        if abs(self.overshoot) > 1e-5 and 0.0 < t < 1.0:
            e = e + self.overshoot * math.sin(math.pi * max(0.0, min(1.0, t))) * (1.0 - t)
        if self.end_pos is not None:
            px = self._start_pos[0] + (self.end_pos[0] - self._start_pos[0]) * e
            py = self._start_pos[1] + (self.end_pos[1] - self._start_pos[1]) * e
            pz = self._start_pos[2] + (self.end_pos[2] - self._start_pos[2]) * e
            self.target.set_pos(px, py, pz)
        if self.end_look_at is not None:
            lx = self._start_look[0] + (self.end_look_at[0] - self._start_look[0]) * e
            ly = self._start_look[1] + (self.end_look_at[1] - self._start_look[1]) * e
            lz = self._start_look[2] + (self.end_look_at[2] - self._start_look[2]) * e
            self.target.set_look_at(lx, ly, lz)
        if self.end_fov is not None and hasattr(self.target, "set_fov"):
            self.target.set_fov(self._start_fov + (self.end_fov - self._start_fov) * e)


__all__ = ["OrbitCamera3D", "FlyCamera3D", "SplineCamera3D", "WhipPanCamera3D", "MaterialPulse3D"]
