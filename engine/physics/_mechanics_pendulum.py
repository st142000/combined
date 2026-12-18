"""Pendulum, spring chain, and physics coordinate axes ``Node`` components."""

import math
from typing import Any, Dict, List, Optional, Tuple
import numpy as np

from engine.core.surface import Surface
from engine.nodes import Node
from engine.shaders.gl2d import get_shared_gl2d_renderer
from engine.utils.opts import expose_opts_signature, split_opts
from ._mechanics_kernels import (
    _clamp,
    _dist,
    _double_pendulum_deriv_jit,
    _draw_spring_segments,
    _rk4_double_jit,
    _spring_chain_step_kernel,
)
from ._solver_cache import SolverRollout, lerp_tuple

__all__ = ["Pendulum", "PhysicsAxes", "SpringChain"]

_PENDULUM_DEFAULTS: Dict[str, Any] = {
    "angle_vel": 0.0, "bob_radius": 20, "gravity": 400, "damping": 0.05,
    "color": (180, 180, 220), "bob_color": None, "arm2_length": 0, "angle2": 0.5,
    "angle2_vel": 0.0, "bob2_radius": 16, "bob2_color": None, "show_trail": True,
    "trail_len": 120, "trail_color": None, "mass1": 1.0, "mass2": 1.0,
}

_CHAIN_DEFAULTS: Dict[str, Any] = {
    "stiffness": 200, "damping": 4.0, "gravity": (0, 60), "rest_length": None,
    "bob_radius": 12, "color": (180, 180, 220), "bob_color": (0, 200, 255), "label_font": None,
}

_AXES_DEFAULTS: Dict[str, Any] = {
    "font": None, "tick_spacing": 100, "show_grid": True, "color": (80, 100, 130),
    "grid_color": (50, 70, 100), "grid_alpha": 60, "show_origin_dot": True,
}


class Pendulum(Node):
    """Single or double planar pendulum integrated with Euler / Lagrangian RK4 dynamics."""

    def __init__(self, pivot=(0, -400), arm_length=220, angle=0.4, scale: float = 1.0, **kwargs: Any):
        """Initializes pivot position, arm lengths, initial angles, gravity, and trail styling."""
        st, node_kw = split_opts(kwargs, _PENDULUM_DEFAULTS, passthrough_keys=("x", "y", "pos", "opacity", "rotation"))
        px, py = float(pivot[0]), float(pivot[1])
        super().__init__(x=px, y=py, scale=scale, color=st["color"], **node_kw)
        self.pivot = [px, py]
        self.L1, self.th1, self.dth1 = float(arm_length), float(angle), float(st["angle_vel"])
        self.bob_radius = float(st["bob_radius"])
        self.gravity, self.damping = float(st["gravity"]), float(st["damping"])
        self.bob_color = st["bob_color"] or st["color"]
        self.L2, self.th2, self.dth2 = float(st["arm2_length"]), float(st["angle2"]), float(st["angle2_vel"])
        self.bob2_radius = float(st["bob2_radius"])
        self.bob2_color = st["bob2_color"] or (255, 100, 100)
        self.show_trail, self.trail_len = st["show_trail"], st["trail_len"]
        tc = st["trail_color"]
        self.trail_color = tc or (self.bob2_color if self.L2 > 0 else (st["bob_color"] or st["color"]))
        self.m1, self.m2 = float(st["mass1"]), float(st["mass2"])
        self._trail: List[Tuple[float, float]] = []
        self._double = self.L2 > 0
        self._init_state: Optional[Tuple[float, float, float, float]] = None
        self._rollout: Optional[SolverRollout[Tuple[float, float, float, float]]] = None
        self._swing_events: List[Dict[str, float]] = []

    @property
    def angle(self) -> float:
        """Primary arm angle in radians (0 = hanging vertically down)."""
        return self.th1

    @angle.setter
    def angle(self, val: float) -> None:
        """Sets primary arm angle in radians."""
        self.th1 = float(val)

    @property
    def angle2(self) -> float:
        """Secondary arm angle in radians for double pendulum mode."""
        return self.th2

    @angle2.setter
    def angle2(self, val: float) -> None:
        """Sets secondary arm angle in radians."""
        self.th2 = float(val)

    def _bob1_pos(self) -> Tuple[float, float]:
        """Returns world-space center of bob 1."""
        return (self.pivot[0] + self.L1 * math.sin(self.th1), self.pivot[1] + self.L1 * math.cos(self.th1))

    def _bob2_pos(self) -> Tuple[float, float]:
        """Returns world-space center of bob 2."""
        b1x, b1y = self._bob1_pos()
        return (b1x + self.L2 * math.sin(self.th2), b1y + self.L2 * math.cos(self.th2))

    def _single_deriv(self, th1: float, w1: float) -> Tuple[float, float]:
        """Returns ``(dth1, ddth1)`` for single pendulum dynamics."""
        inv_l = 1.0 / max(1e-6, self.L1)
        return w1, -(self.gravity * inv_l) * math.sin(th1) - self.damping * w1

    def _rk4_single(self, th1: float, w1: float, dt: float) -> Tuple[float, float]:
        """Performs 4th-order Runge-Kutta step for single pendulum kinematics."""
        k1_th, k1_w = self._single_deriv(th1, w1)
        k2_th, k2_w = self._single_deriv(th1 + 0.5 * dt * k1_th, w1 + 0.5 * dt * k1_w)
        k3_th, k3_w = self._single_deriv(th1 + 0.5 * dt * k2_th, w1 + 0.5 * dt * k2_w)
        k4_th, k4_w = self._single_deriv(th1 + dt * k3_th, w1 + dt * k3_w)
        return (
            th1 + (dt / 6.0) * (k1_th + 2.0 * k2_th + 2.0 * k3_th + k4_th),
            w1 + (dt / 6.0) * (k1_w + 2.0 * k2_w + 2.0 * k3_w + k4_w),
        )

    def _step_dynamics(self, dt: float) -> Tuple[float, float]:
        """Advances one integration step and returns the active bob tip coordinate."""
        if not self._double:
            self.th1, self.dth1 = self._rk4_single(self.th1, self.dth1, dt)
            return self._bob1_pos()
        self.th1, self.dth1, self.th2, self.dth2 = self._rk4_double(self.th1, self.dth1, self.th2, self.dth2, dt)
        return self._bob2_pos()

    def update(self, dt: float) -> None:
        """Advances pendulum angles and optional trailing trace by ``dt`` seconds."""
        super().update(dt)
        tip = self._step_dynamics(dt)
        if self.show_trail:
            self._trail.append(tip)
            if len(self._trail) > self.trail_len:
                self._trail.pop(0)

    def _double_deriv(self, th1, dth1, th2, dth2):
        """Returns ``(dth1, ddth1, dth2, ddth2)`` for double pendulum dynamics."""
        return _double_pendulum_deriv_jit(th1, dth1, th2, dth2, self.gravity, self.L1, self.L2, self.m1, self.m2, self.damping)

    def _rk4_double(self, th1, w1, th2, w2, dt):
        """Performs 4th-order Runge-Kutta step for double pendulum kinematics."""
        return _rk4_double_jit(th1, w1, th2, w2, dt, self.gravity, self.L1, self.L2, self.m1, self.m2, self.damping)

    def reset_state(self) -> "Pendulum":
        """Restores the initial angles/velocities captured before baking and clears trail."""
        if self._init_state is not None:
            self.th1, self.dth1, self.th2, self.dth2 = self._init_state
        self._trail.clear()
        return self

    def bake(self, duration: float, fps: float = 60.0, substeps: int = 4) -> "Pendulum":
        """Precomputes a deterministic RK4 trajectory rollout over ``[0, duration]``."""
        if self._init_state is None or self._rollout is None:
            self._init_state = (self.th1, self.dth1, self.th2, self.dth2)
        self.reset_state()
        self._swing_events.clear()
        dt = 1.0 / max(1e-3, float(fps))
        n_frames = max(1, int(math.ceil(max(0.0, float(duration)) * float(fps))))
        n_sub = max(1, int(substeps))
        sub_dt = dt / n_sub
        states: List[Tuple[float, float, float, float]] = [(self.th1, self.dth1, self.th2, self.dth2)]
        trail: List[Tuple[float, float]] = [self._bob2_pos() if self._double else self._bob1_pos()]
        t = 0.0
        for _ in range(n_frames):
            for _ in range(n_sub):
                prev_th = self.th1
                tip = self._step_dynamics(sub_dt)
                t += sub_dt
                if prev_th * self.th1 <= 0.0 and abs(self.dth1) > 0.25:
                    if not self._swing_events or (t - self._swing_events[-1]["time_s"]) >= 0.12:
                        self._swing_events.append({"time_s": float(t), "angular_vel": float(abs(self.dth1))})
            states.append((self.th1, self.dth1, self.th2, self.dth2))
            trail.append(tip)
        self._rollout = SolverRollout(dt, float(duration), states, trail=trail)
        return self.evaluate_at(0.0)

    def get_swing_events(self) -> List[Dict[str, float]]:
        """Returns baked nadir crossing timestamps and angular speeds."""
        return list(self._swing_events)

    def cue_events(self, fps: int = 30, source: str = "Pendulum") -> List[Dict[str, Any]]:
        """Converts baked pendulum nadir crossings into CueSheet-ready dicts."""
        fps_i = max(1, int(fps))
        return [
            {
                "frame": max(0, int(round(ev["time_s"] * fps_i))),
                "time_s": ev["time_s"],
                "event_type": "physics_swing",
                "cue": "whoosh_soft",
                "source": source,
                "label": "nadir_pass",
                "gain_db": -16.0,
                "intensity": min(1.5, ev["angular_vel"] / 3.0),
            }
            for ev in self._swing_events
        ]

    def evaluate_at(self, t: float) -> "Pendulum":
        """Statelessly evaluates the pendulum at time ``t`` seconds from the baked rollout."""
        if self._rollout is None:
            self.bake(max(10.0, float(t) + 1.0))
        th1, dth1, th2, dth2 = self._rollout.sample_at(t, lerp_tuple)
        self.th1, self.dth1, self.th2, self.dth2 = th1, dth1, th2, dth2
        self._trail = self._rollout.trail_slice(t, self.trail_len) if self.show_trail else []
        return self

    seek = evaluate_at

    @property
    def kinetic_energy(self) -> float:
        """Instantaneous kinetic energy ``0.5 * m * v^2`` (summed over arms for double pendulum)."""
        v1_sq = (self.L1 * self.dth1) ** 2
        if not self._double:
            return 0.5 * self.m1 * v1_sq
        v2_sq = v1_sq + (self.L2 * self.dth2) ** 2 + 2.0 * self.L1 * self.L2 * self.dth1 * self.dth2 * math.cos(self.th1 - self.th2)
        return 0.5 * self.m1 * v1_sq + 0.5 * self.m2 * v2_sq

    @property
    def potential_energy(self) -> float:
        """Gravitational potential energy measured from the lowest hanging configuration."""
        y1_up = self.L1 * (1.0 - math.cos(self.th1))
        if not self._double:
            return self.m1 * self.gravity * y1_up
        y2_up = y1_up + self.L2 * (1.0 - math.cos(self.th2))
        return self.m1 * self.gravity * y1_up + self.m2 * self.gravity * y2_up

    @property
    def total_energy(self) -> float:
        """Total mechanical energy ``kinetic_energy + potential_energy``."""
        return self.kinetic_energy + self.potential_energy

    def energy_telemetry(self) -> Dict[str, float]:
        """Returns live kinetic, potential, total energy, and kinetic fraction."""
        ke, pe = self.kinetic_energy, self.potential_energy
        total = ke + pe
        return {
            "kinetic": ke,
            "potential": pe,
            "total": total,
            "kinetic_ratio": ke / total if total > 1e-9 else 0.0,
        }

    def draw(self, surface: Surface, camera=None) -> None:
        """Renders pendulum trail, pivot dot, rods, and bobs onto ``surface``."""
        if not self.visible or self.opacity <= 0:
            return
        zoom = self.resolve_zoom(surface, camera)
        alpha = _clamp(self.opacity, 0, 255)
        stroke = max(2, int(3 * zoom))
        px, py = self.resolve_point(*self.pivot, surface, camera)
        b1x, b1y = self.resolve_point(*self._bob1_pos(), surface, camera)

        if self.show_trail and len(self._trail) >= 2:
            trail_pts = [self.resolve_point(*pt, surface, camera) for pt in self._trail]
            _draw_spring_segments(surface, trail_pts, self.trail_color, int(alpha * 0.7), max(1, int(2.0 * zoom)))

        surface.draw_circle((int(px), int(py)), max(4, int(7 * zoom)), self.color, alpha=alpha / 255.0)
        surface.draw_line((int(px), int(py)), (int(b1x), int(b1y)), self.color, width=stroke, alpha=alpha / 255.0)
        r1 = max(4, int(self.bob_radius * zoom))
        surface.draw_circle((int(b1x), int(b1y)), r1, self.bob_color, alpha=alpha / 255.0)
        surface.draw_circle((int(b1x), int(b1y)), r1, self.color, width=max(1, int(2 * zoom)), alpha=alpha / 255.0)

        if self._double:
            b2x, b2y = self.resolve_point(*self._bob2_pos(), surface, camera)
            surface.draw_line((int(b1x), int(b1y)), (int(b2x), int(b2y)), self.color, width=stroke, alpha=alpha / 255.0)
            r2 = max(4, int(self.bob2_radius * zoom))
            surface.draw_circle((int(b2x), int(b2y)), r2, self.bob2_color, alpha=alpha / 255.0)
            surface.draw_circle((int(b2x), int(b2y)), r2, self.color, width=max(1, int(2 * zoom)), alpha=alpha / 255.0)


expose_opts_signature(Pendulum.__init__, _PENDULUM_DEFAULTS)


class SpringChain(Node):
    """N masses connected in series by damped Hooke springs between fixed anchors."""

    def __init__(self, anchor_a=(-400, 0), anchor_b=(400, 0), n_masses=4, mass=1.0, scale: float = 1.0, **kwargs: Any):
        """Initializes endpoint anchors, mass count, stiffness, damping, and visual styling."""
        st, node_kw = split_opts(kwargs, _CHAIN_DEFAULTS, passthrough_keys=("x", "y", "pos", "opacity", "rotation"))
        ax, ay = float(anchor_a[0]), float(anchor_a[1])
        super().__init__(x=ax, y=ay, scale=scale, color=st["color"], **node_kw)
        self.anchor_a, self.anchor_b = [ax, ay], [float(anchor_b[0]), float(anchor_b[1])]
        self.n_masses = max(1, int(round(float(n_masses))))
        self.mass, self.k, self.c = float(mass), float(st["stiffness"]), float(st["damping"])
        grav = st["gravity"]
        self.gravity = (float(grav[0]), float(grav[1]))
        self.bob_radius, self.bob_color, self.label_font = float(st["bob_radius"]), st["bob_color"], st["label_font"]
        self._custom_rest_len = st["rest_length"] is not None
        self.rest_len = float(st["rest_length"]) if self._custom_rest_len else _dist(*anchor_a, *anchor_b) / (self.n_masses + 1)
        self._pos: List[List[float]] = []
        self._vel: List[List[float]] = []
        self._init_chain: Optional[Tuple[List[List[float]], List[List[float]]]] = None
        self._rollout: Optional[SolverRollout[Tuple[Tuple[Tuple[float, float], ...], Tuple[Tuple[float, float], ...]]]] = None
        self.reset_masses()

    @property
    def stiffness(self) -> float:
        """Spring stiffness constant ``k``."""
        return self.k

    @stiffness.setter
    def stiffness(self, val: float) -> None:
        """Sets spring stiffness constant ``k``."""
        self.k = float(val)

    @property
    def damping(self) -> float:
        """Linear velocity damping coefficient ``c``."""
        return self.c

    @damping.setter
    def damping(self, val: float) -> None:
        """Sets linear velocity damping coefficient ``c``."""
        self.c = float(val)

    @property
    def rest_length(self) -> float:
        """Natural unstretched rest length per spring segment."""
        return self.rest_len

    @rest_length.setter
    def rest_length(self, val: float) -> None:
        """Sets explicit segment rest length and disables auto-computation."""
        self.rest_len = float(val)
        self._custom_rest_len = True

    def reset_masses(self) -> None:
        """Evenly distributes internal chain masses along the straight chord with zero velocity."""
        self.n_masses = max(1, int(round(float(self.n_masses))))
        if not getattr(self, "_custom_rest_len", False):
            self.rest_len = _dist(self.anchor_a[0], self.anchor_a[1], self.anchor_b[0], self.anchor_b[1]) / (self.n_masses + 1)
        self._pos, self._vel = [], []
        for i in range(1, self.n_masses + 1):
            t = i / (self.n_masses + 1)
            self._pos.append([self.anchor_a[0] + t * (self.anchor_b[0] - self.anchor_a[0]), self.anchor_a[1] + t * (self.anchor_b[1] - self.anchor_a[1])])
            self._vel.append([0.0, 0.0])
        self._init_chain = None
        self._rollout = None

    def update(self, dt: float) -> None:
        """Advances all chain masses via the sub-stepped Numba physics kernel."""
        super().update(dt)
        self.n_masses = max(1, int(round(float(self.n_masses))))
        if len(self._pos) != self.n_masses or len(self._vel) != self.n_masses:
            self.reset_masses()
        nodes_x = np.array([self.anchor_a[0]] + [p[0] for p in self._pos] + [self.anchor_b[0]], dtype=np.float64)
        nodes_y = np.array([self.anchor_a[1]] + [p[1] for p in self._pos] + [self.anchor_b[1]], dtype=np.float64)
        vel_x = np.array([v[0] for v in self._vel], dtype=np.float64)
        vel_y = np.array([v[1] for v in self._vel], dtype=np.float64)
        _spring_chain_step_kernel(
            nodes_x, nodes_y, vel_x, vel_y, int(self.n_masses),
            (float(self.k), float(self.c), float(self.mass), float(self.gravity[0]), float(self.gravity[1]), float(self.rest_len), float(dt)),
        )
        for idx in range(self.n_masses):
            self._pos[idx][0], self._pos[idx][1] = nodes_x[idx + 1], nodes_y[idx + 1]
            self._vel[idx][0], self._vel[idx][1] = vel_x[idx], vel_y[idx]

    def disturb(self, index: int, dx: float, dy: float) -> "SpringChain":
        """Nudges ``mass[index]`` by ``(dx, dy)`` in world coordinates."""
        if 0 <= index < self.n_masses:
            self._pos[index][0] += dx
            self._pos[index][1] += dy
            self._init_chain = None
            self._rollout = None
        return self

    def _snapshot_chain(self) -> Tuple[Tuple[Tuple[float, float], ...], Tuple[Tuple[float, float], ...]]:
        """Returns immutable ``(positions, velocities)`` tuples for rollout caching."""
        return (
            tuple((float(p[0]), float(p[1])) for p in self._pos),
            tuple((float(v[0]), float(v[1])) for v in self._vel),
        )

    def bake(self, duration: float, fps: float = 60.0) -> "SpringChain":
        """Precomputes a deterministic spring-chain trajectory rollout over ``[0, duration]``."""
        if self._init_chain is None or self._rollout is None:
            self._init_chain = ([list(p) for p in self._pos], [list(v) for v in self._vel])
        else:
            self._pos = [list(p) for p in self._init_chain[0]]
            self._vel = [list(v) for v in self._init_chain[1]]
        dt = 1.0 / max(1e-3, float(fps))
        n_frames = max(1, int(math.ceil(max(0.0, float(duration)) * float(fps))))
        states = [self._snapshot_chain()]
        for _ in range(n_frames):
            self.update(dt)
            states.append(self._snapshot_chain())
        self._rollout = SolverRollout(dt, float(duration), states)
        return self.evaluate_at(0.0)

    def evaluate_at(self, t: float) -> "SpringChain":
        """Statelessly evaluates chain node positions and velocities at time ``t`` seconds."""
        if self._rollout is None:
            self.bake(max(10.0, float(t) + 1.0))

        def _lerp_chain(s0, s1, alpha):
            pos = tuple(lerp_tuple(a, b, alpha) for a, b in zip(s0[0], s1[0]))
            vel = tuple(lerp_tuple(a, b, alpha) for a, b in zip(s0[1], s1[1]))
            return pos, vel

        pos, vel = self._rollout.sample_at(t, _lerp_chain)
        self._pos = [[p[0], p[1]] for p in pos]
        self._vel = [[v[0], v[1]] for v in vel]
        return self

    seek = evaluate_at

    @property
    def kinetic_energy(self) -> float:
        """Total translational kinetic energy summed across internal chain masses."""
        return 0.5 * self.mass * sum(v[0] * v[0] + v[1] * v[1] for v in self._vel)

    @property
    def elastic_energy(self) -> float:
        """Total Hookean elastic potential energy across all spring segments."""
        pts = [self.anchor_a] + self._pos + [self.anchor_b]
        return sum(
            0.5 * self.k * (_dist(pts[i][0], pts[i][1], pts[i + 1][0], pts[i + 1][1]) - self.rest_len) ** 2
            for i in range(len(pts) - 1)
        )

    @property
    def potential_energy(self) -> float:
        """Total elastic plus gravitational potential energy relative to ``anchor_a``."""
        gx, gy = self.gravity
        ax, ay = self.anchor_a
        grav = sum(-self.mass * (gx * (p[0] - ax) + gy * (p[1] - ay)) for p in self._pos)
        return self.elastic_energy + grav

    @property
    def total_energy(self) -> float:
        """Total mechanical energy ``kinetic_energy + potential_energy``."""
        return self.kinetic_energy + self.potential_energy

    def energy_telemetry(self) -> Dict[str, float]:
        """Returns live kinetic, elastic, total potential, and total mechanical energy."""
        ke, el, pe = self.kinetic_energy, self.elastic_energy, self.potential_energy
        return {"kinetic": ke, "elastic": el, "potential": pe, "total": ke + pe}

    def _draw_segment_coil(self, surface: Surface, camera, n0, n1, zoom: float, alpha: int, stroke: int) -> None:
        """Draws one zigzag helical spring segment between endpoints ``n0`` and ``n1``."""
        seg_len = _dist(n0[0], n0[1], n1[0], n1[1])
        if seg_len < 1e-3:
            return
        ax_, ay_ = self.resolve_point(n0[0], n0[1], surface, camera)
        bx_, by_ = self.resolve_point(n1[0], n1[1], surface, camera)
        ux, uy = (n1[0] - n0[0]) / seg_len, (n1[1] - n0[1]) / seg_len
        px_, py_ = -uy, ux
        end_l, coil_s, cw = min(10.0, seg_len * 0.1), seg_len - 2 * min(10.0, seg_len * 0.1), 8 * zoom
        e1x, e1y = n0[0] + ux * end_l, n0[1] + uy * end_l
        e1sx, e1sy = self.resolve_point(e1x, e1y, surface, camera)
        pts = [(float(ax_), float(ay_)), (float(e1sx), float(e1sy))]
        for s in range(11):
            wx = e1x + ux * coil_s * (s / 10) + px_ * (cw if s % 2 == 0 else -cw)
            wy = e1y + uy * coil_s * (s / 10) + py_ * (cw if s % 2 == 0 else -cw)
            sx_, sy_ = self.resolve_point(wx, wy, surface, camera)
            pts.append((float(sx_), float(sy_)))
        exsx, exsy = self.resolve_point(n0[0] + ux * (end_l + coil_s), n0[1] + uy * (end_l + coil_s), surface, camera)
        pts.extend([(float(exsx), float(exsy)), (float(bx_), float(by_))])
        clean_pts = [
            (max(-30000.0, min(30000.0, float(px))), max(-30000.0, min(30000.0, float(py))))
            for px, py in pts
            if not (math.isnan(px) or math.isnan(py) or math.isinf(px) or math.isinf(py))
        ]
        _draw_spring_segments(surface, clean_pts, self.color, int(alpha), stroke)

    def draw(self, surface: Surface, camera=None) -> None:
        """Draws all chain spring segments, mass dots, anchors, and mass indices."""
        if not self.visible or self.opacity <= 0:
            return
        zoom = self.resolve_zoom(surface, camera)
        alpha = int(_clamp(self.opacity, 0, 255))
        nodes = [self.anchor_a] + self._pos + [self.anchor_b]
        stroke = max(1, int(2 * zoom))
        for i in range(len(nodes) - 1):
            self._draw_segment_coil(surface, camera, nodes[i], nodes[i + 1], zoom, alpha, stroke)
        for i, (nx, ny) in enumerate(nodes):
            if math.isnan(nx) or math.isnan(ny) or math.isinf(nx) or math.isinf(ny):
                continue
            sx_, sy_ = self.resolve_point(nx, ny, surface, camera)
            if math.isnan(sx_) or math.isnan(sy_) or math.isinf(sx_) or math.isinf(sy_):
                continue
            sx_i, sy_i = int(max(-30000, min(30000, sx_))), int(max(-30000, min(30000, sy_)))
            is_anchor = i == 0 or i == len(nodes) - 1
            r = max(3, int((self.bob_radius * (0.7 if is_anchor else 1.0)) * zoom))
            surface.draw_circle((sx_i, sy_i), r, self.color if is_anchor else self.bob_color, alpha=alpha / 255.0)
            surface.draw_circle((sx_i, sy_i), r, self.color, width=max(1, int(2 * zoom)), alpha=alpha / 255.0)
            if self.label_font and not is_anchor:
                lbl = self.label_font.render(str(i), fgcolor=self.bob_color)[0]
                lbl.set_alpha(alpha)
                surface.blit(lbl, (float(sx_i) - lbl.get_width() * 0.5, float(sy_i) + float(r) + float(4.0 * zoom)))


expose_opts_signature(SpringChain.__init__, _CHAIN_DEFAULTS)


class PhysicsAxes(Node):
    """Labelled X/Y coordinate frame with optional grid and origin dot for physics diagrams."""

    def __init__(self, x=0, y=0, x_range=(-500, 500), y_range=(-400, 400), x_label="x", y_label="y", scale: float = 1.0, **kwargs: Any):
        """Initializes axis origin, world ranges, tick spacing, grid colors, and labels."""
        st, node_kw = split_opts(kwargs, _AXES_DEFAULTS, passthrough_keys=("pos", "opacity", "rotation"))
        super().__init__(x=x, y=y, scale=scale, color=st["color"], **node_kw)
        self.x_range, self.y_range = (x_range[0], x_range[1]), (y_range[0], y_range[1])
        self.x_label, self.y_label = x_label, y_label
        self.font, self.tick_spacing = st["font"], st["tick_spacing"]
        self.show_grid, self.grid_color, self.grid_alpha = st["show_grid"], st["grid_color"], st["grid_alpha"]
        self.show_origin_dot = st["show_origin_dot"]

    def _draw_grid(self, surface: Surface, camera, zoom: float, alpha: float) -> None:
        """Draws background coordinate grid lines across ``x_range`` and ``y_range``."""
        g_col = (*self.grid_color[:3], int(self.grid_alpha * alpha / 255))
        g_stroke = max(1, int(1 * zoom))
        _, y_top = self.resolve_point(self.x, self.y + self.y_range[1], surface, camera)
        _, y_bot = self.resolve_point(self.x, self.y + self.y_range[0], surface, camera)
        v = self.x_range[0]
        while v <= self.x_range[1] + 1e-3:
            sx, _ = self.resolve_point(self.x + v, self.y, surface, camera)
            surface.draw_line((int(sx), int(y_top)), (int(sx), int(y_bot)), g_col, width=g_stroke)
            v += self.tick_spacing
        x_left, _ = self.resolve_point(self.x + self.x_range[0], self.y, surface, camera)
        x_right, _ = self.resolve_point(self.x + self.x_range[1], self.y, surface, camera)
        v = self.y_range[0]
        while v <= self.y_range[1] + 1e-3:
            _, sy = self.resolve_point(self.x, self.y + v, surface, camera)
            surface.draw_line((int(x_left), int(sy)), (int(x_right), int(sy)), g_col, width=g_stroke)
            v += self.tick_spacing

    def _draw_ticks(self, surface: Surface, camera, zoom: float, alpha: float, col_a, ax_w: int, tick_h: int) -> None:
        """Draws X and Y axis tick marks and numeric tick value labels."""
        for axis_idx, rng in ((0, self.x_range), (1, self.y_range)):
            v = rng[0]
            while v <= rng[1] + 1e-3:
                px_w = (self.x + v, self.y) if axis_idx == 0 else (self.x, self.y + v)
                sx, sy = self.resolve_point(*px_w, surface, camera)
                p0 = (int(sx), int(sy) - tick_h) if axis_idx == 0 else (int(sx) - tick_h, int(sy))
                p1 = (int(sx), int(sy) + tick_h) if axis_idx == 0 else (int(sx) + tick_h, int(sy))
                surface.draw_line(p0, p1, col_a, width=ax_w)
                if self.font and v != 0:
                    lbl = self.font.render(str(int(v)), fgcolor=self.color)[0]
                    lbl.set_alpha(int(alpha * 0.7))
                    pos = (float(sx) - lbl.get_width() * 0.5, float(sy) + tick_h + 4.0 * zoom) if axis_idx == 0 else (float(sx) - lbl.get_width() - tick_h - 4.0 * zoom, float(sy) - lbl.get_height() * 0.5)
                    surface.blit(lbl, pos)
                v += self.tick_spacing

    def draw(self, surface: Surface, camera=None) -> None:
        """Draws coordinate grid, X/Y axes, tick marks, labels, and optional origin dot."""
        if not self.visible or self.opacity <= 0:
            return
        zoom = self.resolve_zoom(surface, camera)
        alpha = _clamp(self.opacity, 0, 255)
        col_a, ax_w, tick_h = (*self.color[:3], alpha), max(1, int(2 * zoom)), max(3, int(6 * zoom))
        ox, oy = self.resolve_point(self.x, self.y, surface, camera)
        xl, yl = self.resolve_point(self.x + self.x_range[0], self.y, surface, camera)
        xr, yr = self.resolve_point(self.x + self.x_range[1], self.y, surface, camera)
        xb, yb = self.resolve_point(self.x, self.y + self.y_range[0], surface, camera)
        xt, yt = self.resolve_point(self.x, self.y + self.y_range[1], surface, camera)

        if self.show_grid:
            self._draw_grid(surface, camera, zoom, alpha)
        surface.draw_line((int(xl), int(yl)), (int(xr), int(yr)), col_a, width=ax_w)
        surface.draw_line((int(xb), int(yb)), (int(xt), int(yt)), col_a, width=ax_w)
        self._draw_ticks(surface, camera, zoom, alpha, col_a, ax_w, tick_h)

        if self.font:
            xl_lbl = self.font.render(self.x_label, fgcolor=self.color)[0]
            xl_lbl.set_alpha(alpha)
            surface.blit(xl_lbl, (float(xr) + 12.0 * zoom, float(yr) - xl_lbl.get_height() * 0.5))
            yl_lbl = self.font.render(self.y_label, fgcolor=self.color)[0]
            yl_lbl.set_alpha(alpha)
            surface.blit(yl_lbl, (int(xt) + int(8 * zoom), int(yt) - int(24 * zoom)))

        if self.show_origin_dot:
            dot_surf = get_shared_gl2d_renderer(require=False).render_circle(radius=max(3, int(5 * zoom)), fill_color=self.color, fill_alpha=alpha / 255.0)
            if dot_surf is not None:
                dw, dh = dot_surf.get_size()
                surface.blit(dot_surf, (ox - dw * 0.5, oy - dh * 0.5))


expose_opts_signature(PhysicsAxes.__init__, _AXES_DEFAULTS)
