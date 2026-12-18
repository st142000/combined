"""Particle emitter, one-shot explosion, trail, and ambient field ``Node`` components."""

import math
import random
from typing import Any, Callable, Dict, List, Optional, Tuple
import numpy as np

from engine.core.surface import Surface
from engine.nodes import Node
from engine.utils.opts import expose_opts_signature, extract_opts, split_opts
from ._particle_kernels import (
    _batch_update_particle_field_kernel,
    _batch_update_particles_kernel,
)
from ._solver_cache import SolverRollout

__all__ = ["Explosion", "PhysicsParticleField", "ParticleSystem", "Trail"]

_PARTICLE_SYSTEM_DEFAULTS: Dict[str, Any] = {
    "speed_range": (100, 200),
    "angle_range": (-180, 180),
    "gravity": (0, 0),
    "drag": 0.0,
    "color": (255, 200, 50),
    "color_end": (255, 50, 0),
    "alpha_start": 255,
    "alpha_end": 0,
    "size_range": (4, 10),
    "size_end_ratio": 0.0,
    "shape": "circle",
    "spin_range": (-90, 90),
    "max_particles": 600,
    "burst_only": False,
    "seed": None,
}

_FIELD_OPT_DEFAULTS: Dict[str, Any] = {
    "speed_range": (10, 40),
    "angle_range": (-180, 180),
    "color": (200, 220, 255),
    "alpha_range": (40, 160),
    "size_range": (1, 4),
    "twinkle": True,
    "twinkle_speed": 0.8,
    "seed": None,
}


def _clamp(v: float, lo: float, hi: float) -> float:
    """Clamps ``v`` to inclusive range ``[lo, hi]``."""
    return max(lo, min(hi, v))


def _lerp(a: float, b: float, t: float) -> float:
    """Linearly interpolates between ``a`` and ``b`` by fraction ``t``."""
    return a + (b - a) * t


def _lerp_color(a: Tuple[int, int, int], b: Tuple[int, int, int], t: float) -> Tuple[int, int, int]:
    """Linearly interpolates two 3-channel RGB color tuples."""
    return tuple(int(_lerp(a[i], b[i], t)) for i in range(3))


def _rand_range(lo: float, hi: float, rng: Any = random) -> float:
    """Samples a uniform float in ``[lo, hi)`` using ``rng``."""
    return lo + rng.random() * (hi - lo)


class _Particle:
    """Lightweight data container for a single live particle."""

    __slots__ = (
        "x", "y", "vx", "vy", "age", "lifetime",
        "size", "size_end", "color", "color_end",
        "alpha", "alpha_end", "angle", "spin", "shape",
    )

    def __init__(self, x: float, y: float, vel: Tuple[float, float], lifetime: float, **opts: Any):
        """Initializes particle kinematics, size/color/alpha endpoints, spin, and shape."""
        st = extract_opts(opts, {
            "size": 5.0, "size_end": 0.0, "color": (255, 200, 50), "color_end": (255, 50, 0),
            "alpha_start": 255, "alpha_end": 0, "spin": 0.0, "shape": "circle",
            "angle": None, "age": 0.0,
        }, "_Particle")
        self.x, self.y = x, y
        self.vx, self.vy = vel
        self.age = float(st["age"])
        self.lifetime = max(0.001, lifetime)
        self.size, self.size_end = st["size"], st["size_end"]
        self.color, self.color_end = st["color"], st["color_end"]
        self.alpha, self.alpha_end = st["alpha_start"], st["alpha_end"]
        self.angle = random.uniform(0, 360) if st["angle"] is None else float(st["angle"])
        self.spin = st["spin"]
        self.shape = st["shape"]

    def to_tuple(self) -> Tuple[Any, ...]:
        """Serializes particle fields into an immutable rollout snapshot tuple."""
        return (
            self.x, self.y, self.vx, self.vy, self.age, self.lifetime,
            self.size, self.size_end, self.color, self.color_end,
            self.alpha, self.alpha_end, self.angle, self.spin, self.shape,
        )

    @classmethod
    def from_tuple(cls, data: Tuple[Any, ...]) -> "_Particle":
        """Reconstructs a ``_Particle`` from a rollout snapshot tuple."""
        (x, y, vx, vy, age, lifetime, sz, sz_e, col, col_e, a0, a1, ang, sp, shp) = data
        return cls(
            x=x, y=y, vel=(vx, vy), lifetime=lifetime,
            size=sz, size_end=sz_e, color=col, color_end=col_e,
            alpha_start=a0, alpha_end=a1, spin=sp, shape=shp, angle=ang, age=age,
        )

    @property
    def t(self) -> float:
        """Normalized life progress ``0 -> 1``."""
        return _clamp(self.age / self.lifetime, 0.0, 1.0)

    @property
    def alive(self) -> bool:
        """True while the particle age is strictly below its lifetime."""
        return self.age < self.lifetime

    def update(self, dt: float, gravity: Tuple[float, float] = (0, 0), drag: float = 0.0) -> None:
        """Integrates velocity, drag, position, spin angle, and age for step ``dt``."""
        self.vx += gravity[0] * dt
        self.vy += gravity[1] * dt
        factor = max(0.0, 1.0 - drag * dt)
        self.vx *= factor
        self.vy *= factor
        self.x += self.vx * dt
        self.y += self.vy * dt
        self.angle += self.spin * dt
        self.age += dt

    def current_size(self) -> float:
        """Returns interpolated particle radius at current life fraction."""
        return max(0.5, _lerp(self.size, self.size_end, self.t))

    def current_color(self) -> Tuple[int, int, int]:
        """Returns interpolated RGB color tuple at current life fraction."""
        return _lerp_color(self.color, self.color_end, self.t)

    def current_alpha(self) -> int:
        """Returns interpolated integer opacity (0-255) at current life fraction."""
        return int(_clamp(_lerp(self.alpha, self.alpha_end, self.t), 0, 255))


class ParticleSystem(Node):
    """Continuous GPU/CPU particle emitter supporting cones, gravity, drag, and bursts."""

    def __init__(
        self,
        x: float = 0,
        y: float = 0,
        emit_rate: float = 20,
        lifetime: Any = (1.0, 2.0),
        scale: float = 1.0,
        **kwargs: Any,
    ):
        """Initializes emitter transform, emission rate, lifetime bounds, and styling."""
        st, node_kw = split_opts(kwargs, _PARTICLE_SYSTEM_DEFAULTS, passthrough_keys=("pos", "opacity", "rotation"))
        super().__init__(x=x, y=y, scale=scale, color=st["color"], **node_kw)
        self.emit_rate = emit_rate
        self.lifetime = lifetime if isinstance(lifetime, tuple) else (lifetime, lifetime)
        self.speed_range = st["speed_range"]
        self.angle_range = st["angle_range"]
        self.gravity = st["gravity"]
        self.drag = st["drag"]
        self.color_start = st["color"]
        self.color_end = st["color_end"]
        self.alpha_start = st["alpha_start"]
        self.alpha_end = st["alpha_end"]
        sr = st["size_range"]
        self.size_range = sr if isinstance(sr, tuple) else (sr, sr)
        self.size_end_ratio = st["size_end_ratio"]
        self.shape = st["shape"]
        self.spin_range = st["spin_range"]
        self.max_particles = st["max_particles"]
        self.burst_only = st["burst_only"]
        self.seed = st["seed"]
        self._rng = random.Random(int(self.seed)) if self.seed is not None else random
        self._particles: list[_Particle] = []
        self._emit_accum = 0.0
        self._active = True
        self._init_snapshot: Optional[Tuple[Any, ...]] = None
        self._rollout: Optional[SolverRollout[Tuple[Any, ...]]] = None

    expose_opts_signature(__init__, _PARTICLE_SYSTEM_DEFAULTS)

    def start(self) -> "ParticleSystem":
        """Resumes particle emission."""
        self._active = True
        return self

    def stop(self) -> "ParticleSystem":
        """Pauses emission while existing particles continue aging."""
        self._active = False
        return self

    def clear(self) -> "ParticleSystem":
        """Removes all active particles and resets the accumulator."""
        self._particles.clear()
        self._emit_accum = 0.0
        return self

    def emit_burst(self, count: int = 30) -> "ParticleSystem":
        """Immediately spawns ``count`` particles regardless of ``emit_rate``."""
        for _ in range(count):
            self._spawn_one()
        return self

    def move_emitter(self, x: float, y: float) -> "ParticleSystem":
        """Moves the emitter coordinates directly without animation."""
        self.x, self.y = x, y
        return self

    def update(self, dt: float) -> None:
        """Advances active particles via the JIT kernel and spawns new particles."""
        if self._particles:
            n = len(self._particles)
            xs = np.array([p.x for p in self._particles], dtype=np.float64)
            ys = np.array([p.y for p in self._particles], dtype=np.float64)
            vxs = np.array([p.vx for p in self._particles], dtype=np.float64)
            vys = np.array([p.vy for p in self._particles], dtype=np.float64)
            ages = np.array([p.age for p in self._particles], dtype=np.float64)
            angles = np.array([p.angle for p in self._particles], dtype=np.float64)
            spins = np.array([p.spin for p in self._particles], dtype=np.float64)
            _batch_update_particles_kernel(
                xs, ys, vxs, vys, ages, angles, spins,
                float(dt), float(self.gravity[0]), float(self.gravity[1]), float(self.drag),
            )
            alive: list[_Particle] = []
            for i, p in enumerate(self._particles):
                p.x, p.y, p.vx, p.vy, p.age, p.angle = xs[i], ys[i], vxs[i], vys[i], ages[i], angles[i]
                if ages[i] < p.lifetime:
                    alive.append(p)
            self._particles = alive

        if self._active and not self.burst_only:
            self._emit_accum += self.emit_rate * dt
            while self._emit_accum >= 1.0 and len(self._particles) < self.max_particles:
                self._spawn_one()
                self._emit_accum -= 1.0

    def _spawn_one(self) -> None:
        """Spawns a single randomized particle if under ``max_particles``."""
        if len(self._particles) >= self.max_particles:
            return
        rng = self._rng
        speed = _rand_range(*self.speed_range, rng=rng)
        angle = math.radians(_rand_range(*self.angle_range, rng=rng))
        sz = _rand_range(*self.size_range, rng=rng)
        self._particles.append(_Particle(
            x=self.x,
            y=self.y,
            vel=(speed * math.cos(angle), speed * math.sin(angle)),
            lifetime=_rand_range(*self.lifetime, rng=rng),
            size=sz,
            size_end=sz * self.size_end_ratio,
            color=self.color_start,
            color_end=self.color_end,
            alpha_start=self.alpha_start,
            alpha_end=self.alpha_end,
            spin=_rand_range(*self.spin_range, rng=rng),
            shape=self.shape,
            angle=rng.uniform(0, 360),
        ))

    def _snapshot_state(self) -> Tuple[Tuple[Tuple[Any, ...], ...], float, float, bool]:
        """Captures immutable particle list and emitter state for rollout storage."""
        return (
            tuple(p.to_tuple() for p in self._particles),
            float(self.x),
            float(self.y),
            bool(self._active),
        )

    def bake(
        self,
        duration: float,
        fps: float = 60.0,
        emitter_fn: Optional[Callable[[float], Tuple[float, float]]] = None,
    ) -> "ParticleSystem":
        """Precomputes a deterministic particle rollout over ``[0, duration]``.

        Args:
            duration: Total rollout duration in seconds.
            fps: Snapshot frame rate.
            emitter_fn: Optional callback ``(t) -> (x, y)`` moving the emitter over time.
        """
        if self._init_snapshot is None or self._rollout is None:
            rng_state = self._rng.getstate() if hasattr(self._rng, "getstate") else None
            self._init_snapshot = (
                tuple(p.to_tuple() for p in self._particles),
                float(self.x),
                float(self.y),
                bool(self._active),
                float(self._emit_accum),
                rng_state,
            )
        else:
            p_tup, ix, iy, act, accum, rng_state = self._init_snapshot
            self._particles = [_Particle.from_tuple(d) for d in p_tup]
            self.x, self.y, self._active, self._emit_accum = ix, iy, act, accum
            if rng_state is not None and hasattr(self._rng, "setstate"):
                self._rng.setstate(rng_state)

        dt = 1.0 / max(1e-3, float(fps))
        n_frames = max(1, int(math.ceil(max(0.0, float(duration)) * float(fps))))
        if emitter_fn is not None:
            self.move_emitter(*emitter_fn(0.0))
        states = [self._snapshot_state()]
        for i in range(n_frames):
            if emitter_fn is not None:
                self.move_emitter(*emitter_fn((i + 1) * dt))
            self.update(dt)
            states.append(self._snapshot_state())
        self._rollout = SolverRollout(dt, float(duration), states)
        return self.evaluate_at(0.0)

    def evaluate_at(self, t: float) -> "ParticleSystem":
        """Statelessly restores live particles and emitter position at time ``t`` seconds."""
        if self._rollout is None:
            self.bake(max(10.0, float(t) + 1.0))
        idx0, _, alpha = self._rollout.seek_index(t)
        p_snap, ex, ey, act = self._rollout.states[idx0]
        self.x, self.y, self._active = ex, ey, act
        sub_dt = alpha * self._rollout.dt
        particles = [_Particle.from_tuple(d) for d in p_snap]
        if sub_dt > 1e-6 and particles:
            alive: List[_Particle] = []
            for p in particles:
                p.update(sub_dt, self.gravity, self.drag)
                if p.alive:
                    alive.append(p)
            particles = alive
        self._particles = particles
        return self

    seek = evaluate_at

    def draw(self, surface: Surface, camera=None) -> None:
        """Draws all visible particles onto ``surface``."""
        if not self.visible or self.opacity <= 0 or not self._particles:
            return
        zoom = self.resolve_zoom(surface, camera)
        sys_alpha = _clamp(self.opacity, 0, 255) / 255.0
        for p in self._particles:
            a = max(0.0, min(1.0, (p.current_alpha() * sys_alpha) / 255.0))
            if a <= 0.01:
                continue
            sx, sy = self.resolve_point(p.x, p.y, surface, camera)
            r = max(1, int(round(max(1.0, p.current_size() * zoom))))
            surface.draw_circle((int(round(sx)), int(round(sy))), r, p.current_color(), alpha=float(a))

    @property
    def particle_count(self) -> int:
        """Current number of live particles."""
        return len(self._particles)


expose_opts_signature(ParticleSystem.__init__, _PARTICLE_SYSTEM_DEFAULTS)


class Explosion(ParticleSystem):
    """One-shot radial burst particle system."""

    def __init__(self, count: int = 60, auto_fire: bool = False, **kwargs: Any):
        """Configures burst-only defaults and optionally fires immediately."""
        kwargs.setdefault("emit_rate", 0)
        kwargs.setdefault("burst_only", True)
        kwargs.setdefault("angle_range", (-180, 180))
        kwargs.setdefault("size_end_ratio", 0.0)
        kwargs.setdefault("alpha_end", 0)
        super().__init__(**kwargs)
        self.count = count
        self._burst_times: List[float] = []
        if auto_fire:
            self._burst_times.append(0.0)
            self.emit_burst(self.count)

    @property
    def finished(self) -> bool:
        """True once all burst particles have died."""
        return self.burst_only and len(self._particles) == 0

    def cue_events(self, fps: int = 30, source: str = "Explosion") -> List[Dict[str, Any]]:
        """Converts burst fire events into CueSheet-ready dicts."""
        fps_i = max(1, int(fps))
        times = self._burst_times if self._burst_times else ([0.0] if (self._rollout is not None or self._particles) else [])
        return [
            {
                "frame": max(0, int(round(t_s * fps_i))),
                "time_s": float(t_s),
                "event_type": "physics_burst",
                "cue": "logo_land",
                "source": source,
                "label": f"burst_{self.count}",
                "gain_db": -9.0,
            }
            for t_s in times
        ]


class Trail(ParticleSystem):
    """Continuous ribbon trail of fading particles following a moving emitter."""

    def __init__(self, **kwargs: Any):
        """Configures smooth trail emission defaults on top of ``ParticleSystem``."""
        defaults = {
            "emit_rate": 40, "lifetime": (0.3, 0.7), "speed_range": (0, 20),
            "angle_range": (-180, 180), "gravity": (0, 0), "drag": 1.5,
            "color": (0, 200, 255), "color_end": (0, 50, 150),
            "alpha_start": 200, "alpha_end": 0, "size_range": (3, 7),
            "size_end_ratio": 0.0, "shape": "circle",
        }
        for key, val in defaults.items():
            kwargs.setdefault(key, val)
        super().__init__(**kwargs)


class PhysicsParticleField(Node):
    """Ambient drifting particles wrapping continuously across a rectangular region."""

    def __init__(
        self,
        x: float = -540,
        y: float = -960,
        width: float = 1080,
        height: float = 1920,
        count: int = 80,
        scale: float = 1.0,
        **kwargs: Any,
    ):
        """Initializes ambient particle region bounds, velocity distribution, and twinkle settings."""
        st, node_kw = split_opts(kwargs, _FIELD_OPT_DEFAULTS, passthrough_keys=("pos", "opacity", "rotation"))
        super().__init__(x=x, y=y, scale=scale, color=st["color"], **node_kw)
        self.width, self.height = width, height
        self.twinkle = st["twinkle"]
        self.twinkle_speed = st["twinkle_speed"]
        self._time = 0.0
        self._angle_range = st["angle_range"]
        self._speed_range = st["speed_range"]
        self.seed = st["seed"]
        self.pause_boost = 0.0
        self.energy = 0.0
        rng = random.Random(int(self.seed)) if self.seed is not None else random
        self._parts = []
        for _ in range(count):
            ang = math.radians(_rand_range(*self._angle_range, rng=rng))
            spd = _rand_range(*self._speed_range, rng=rng)
            px = x + rng.random() * width
            py = y + rng.random() * height
            self._parts.append({
                "x0": px,
                "y0": py,
                "x": px,
                "y": py,
                "vx": spd * math.cos(ang),
                "vy": spd * math.sin(ang),
                "size": _rand_range(*st["size_range"], rng=rng),
                "base_alpha": _rand_range(*st["alpha_range"], rng=rng),
                "phase": rng.uniform(0, math.pi * 2),
            })

    expose_opts_signature(__init__, _FIELD_OPT_DEFAULTS)

    def update(self, dt: float) -> None:
        """Advances drifting ambient particles with toroidal edge wrapping."""
        self._time += dt
        if not self._parts:
            return
        xs = np.array([p["x"] for p in self._parts], dtype=np.float64)
        ys = np.array([p["y"] for p in self._parts], dtype=np.float64)
        vxs = np.array([p["vx"] for p in self._parts], dtype=np.float64)
        vys = np.array([p["vy"] for p in self._parts], dtype=np.float64)
        _batch_update_particle_field_kernel(
            xs, ys, vxs, vys, float(dt),
            float(self.x), float(self.x + self.width),
            float(self.y), float(self.y + self.height),
        )
        for i, p in enumerate(self._parts):
            p["x"], p["y"] = xs[i], ys[i]

    def evaluate_at(
        self,
        t: float,
        pause_boost: float = 0.0,
        energy: float = 0.0,
    ) -> "PhysicsParticleField":
        """Statelessly evaluates toroidal particle positions and twinkle modulation at time ``t``."""
        t_val = float(t)
        self._time = t_val
        self.pause_boost = max(0.0, min(1.0, float(pause_boost)))
        self.energy = max(0.0, min(1.0, float(energy)))
        w = max(1e-6, float(self.width))
        h = max(1e-6, float(self.height))
        drift_gain = 1.0 + 0.35 * self.pause_boost + 0.25 * self.energy
        for p in self._parts:
            p["x"] = self.x + ((p["x0"] - self.x + p["vx"] * drift_gain * t_val) % w)
            p["y"] = self.y + ((p["y0"] - self.y + p["vy"] * drift_gain * t_val) % h)
        return self

    seek = evaluate_at

    def draw(
        self,
        surface: Surface,
        camera=None,
        pause_boost: Optional[float] = None,
        energy: Optional[float] = None,
    ) -> None:
        """Renders ambient field particles with optional twinkle + pause/vocal micro-pulse."""
        if not self.visible or self.opacity <= 0 or not self._parts:
            return
        zoom = self.resolve_zoom(surface, camera)
        sys_alpha = _clamp(self.opacity, 0, 255) / 255.0
        p_boost = self.pause_boost if pause_boost is None else max(0.0, min(1.0, float(pause_boost)))
        v_energy = self.energy if energy is None else max(0.0, min(1.0, float(energy)))
        eff_speed = self.twinkle_speed * (1.0 + 0.55 * p_boost + 0.35 * v_energy)
        alpha_boost = 1.0 + 0.35 * p_boost + 0.30 * v_energy
        col = (int(self.color[0]), int(self.color[1]), int(self.color[2]))
        for p in self._parts:
            pulse = (0.5 + 0.5 * math.sin(self._time * eff_speed * math.pi * 2 + p["phase"])) if self.twinkle else 1.0
            a = max(0.0, min(1.0, (p["base_alpha"] * pulse * sys_alpha * alpha_boost) / 255.0))
            if a <= 0.01:
                continue
            sx, sy = self.resolve_point(p["x"], p["y"], surface, camera)
            r = max(1, int(round(max(1.0, p["size"] * zoom))))
            surface.draw_circle((int(round(sx)), int(round(sy))), r, col, alpha=float(a))


expose_opts_signature(PhysicsParticleField.__init__, _FIELD_OPT_DEFAULTS)
