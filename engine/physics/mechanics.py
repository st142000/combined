"""
Simulates 2D Newtonian physics for rigid bodies, springs, pendulums, and kinematic chain systems.
Accelerated with Numba integration kernels and Skia/GL2D anti-aliased rendering.
"""

import math
from typing import Any, Callable, Dict, List, Optional, Tuple

from engine.core.surface import Surface
from engine.nodes import Node
from engine.utils.opts import expose_opts_signature, split_opts
from ._mechanics_kernels import _clamp, _dist, _draw_spring_segments, _lerp_color
from ._mechanics_pendulum import Pendulum, PhysicsAxes, SpringChain
from ._solver_cache import SolverRollout, lerp_tuple

__all__ = [
    "Pendulum",
    "PhysicsAxes",
    "RigidBody",
    "Spring",
    "SpringChain",
]

_SPRING_DEFAULTS: Dict[str, Any] = {
    "coil_width": 18, "color": (180, 180, 220), "color_compressed": (255, 100, 80),
    "color_stretched": (80, 220, 255), "stroke": 2, "end_len": 20,
    "show_force": False, "label_font": None, "stiffness": 100,
}

_RIGID_DEFAULTS: Dict[str, Any] = {
    "mass": 1.0, "shape": "circle", "radius": 24, "width": None, "height": None,
    "color": (0, 200, 255), "border_color": (255, 255, 255), "border_width": 2,
    "gravity": (0, 60), "damping": 1.0, "restitution": 0.8, "bounds": None,
    "label": None, "label_font": None, "label_color": (255, 255, 255),
    "trail_len": 0, "trail_color": None, "label_scale": 1.0,
}


class Spring(Node):
    """Animated helical spring drawn as a zigzag coil between two world points."""

    def __init__(self, anchor_a=(-200, 0), anchor_b=(200, 0), rest_length=300, coils=8, scale: float = 1.0, **kwargs: Any):
        """Initializes spring endpoints, natural length, coil geometry, and tension colors."""
        st, node_kw = split_opts(kwargs, _SPRING_DEFAULTS, passthrough_keys=("x", "y", "pos", "opacity", "rotation"))
        ax, ay = float(anchor_a[0]), float(anchor_a[1])
        super().__init__(x=ax, y=ay, scale=scale, color=st["color"], **node_kw)
        self.anchor_a, self.anchor_b = [ax, ay], [float(anchor_b[0]), float(anchor_b[1])]
        self.rest_length, self.coils = rest_length, coils
        self.coil_width = st["coil_width"]
        self.color_base = st["color"]
        self.color_compressed, self.color_stretched = st["color_compressed"], st["color_stretched"]
        self.stroke, self.end_len = st["stroke"], st["end_len"]
        self.show_force, self.label_font, self.stiffness = st["show_force"], st["label_font"], st["stiffness"]

    def set_anchor_a(self, x: float, y: float) -> "Spring":
        """Updates world-space start endpoint ``anchor_a``."""
        self.anchor_a = [float(x), float(y)]
        return self

    def set_anchor_b(self, x: float, y: float) -> "Spring":
        """Updates world-space end endpoint ``anchor_b``."""
        self.anchor_b = [float(x), float(y)]
        return self

    def get_extension(self) -> float:
        """Current length minus ``rest_length`` (negative indicates compression)."""
        return _dist(*self.anchor_a, *self.anchor_b) - self.rest_length

    @property
    def potential_energy(self) -> float:
        """Hookean elastic potential energy ``0.5 * k * x^2``."""
        ext = self.get_extension()
        return 0.5 * float(self.stiffness) * ext * ext

    @property
    def force_magnitude(self) -> float:
        """Magnitude of Hookean restoring force ``|k * x|``."""
        return abs(self.get_extension() * float(self.stiffness))

    def energy_telemetry(self) -> Dict[str, float]:
        """Returns extension, restoring force magnitude, and elastic potential energy."""
        ext = self.get_extension()
        return {
            "extension": ext,
            "force": abs(ext * float(self.stiffness)),
            "potential": 0.5 * float(self.stiffness) * ext * ext,
        }

    def _coil_color(self) -> Tuple[int, int, int]:
        """Computes color interpolation toward compressed or stretched tint."""
        ext = self.get_extension()
        t = _clamp(abs(ext) / max(1, self.rest_length * 0.5), 0.0, 1.0)
        if ext < 0:
            return _lerp_color(self.color_base, self.color_compressed, t)
        if ext > 0:
            return _lerp_color(self.color_base, self.color_stretched, t)
        return self.color_base

    def _build_coil_screen_pts(self, surface: Surface, camera, zoom: float) -> Tuple[List[Tuple[float, float]], Tuple[float, float], Tuple[float, float]]:
        """Builds screen-space polyline vertices from ``anchor_a`` to ``anchor_b``."""
        ax, ay = self.anchor_a
        bx, by = self.anchor_b
        length = _dist(ax, ay, bx, by)
        ux, uy = (bx - ax) / length, (by - ay) / length
        px_, py_ = -uy, ux
        end_len = min(self.end_len, length * 0.15)
        coil_span = length - 2 * end_len if (length - 2 * end_len) >= 1.0 else length
        segments, cw = self.coils * 2 + 1, self.coil_width * zoom
        sa_x, sa_y = self.resolve_point(ax, ay, surface, camera)
        sb_x, sb_y = self.resolve_point(bx, by, surface, camera)
        e1_x, e1_y = ax + ux * end_len, ay + uy * end_len
        e1_sx, e1_sy = self.resolve_point(e1_x, e1_y, surface, camera)
        all_pts = [(float(sa_x), float(sa_y)), (float(e1_sx), float(e1_sy))]
        for i in range(segments + 1):
            side = cw if i % 2 == 0 else -cw
            wx = e1_x + ux * coil_span * (i / segments) + px_ * side
            wy = e1_y + uy * coil_span * (i / segments) + py_ * side
            sx_, sy_ = self.resolve_point(wx, wy, surface, camera)
            all_pts.append((float(sx_), float(sy_)))
        ex_sx, ex_sy = self.resolve_point(ax + ux * (end_len + coil_span), ay + uy * (end_len + coil_span), surface, camera)
        all_pts.extend([(float(ex_sx), float(ex_sy)), (float(sb_x), float(sb_y))])
        return all_pts, (sa_x, sa_y), (sb_x, sb_y)

    def draw(self, surface: Surface, camera=None) -> None:
        """Renders the helical spring coil, endpoint anchors, and optional force readout."""
        if not self.visible or self.opacity <= 0 or _dist(*self.anchor_a, *self.anchor_b) < 1e-3:
            return
        zoom = self.resolve_zoom(surface, camera)
        alpha = _clamp(self.opacity, 0, 255)
        col = self._coil_color()
        all_pts, sa, sb = self._build_coil_screen_pts(surface, camera, zoom)
        _draw_spring_segments(surface, all_pts, col, int(alpha), max(1, int(self.stroke * zoom)))
        r_dot = max(3, int(5 * zoom))
        surface.draw_circle((int(sa[0]), int(sa[1])), r_dot, col, alpha=alpha / 255.0)
        surface.draw_circle((int(sb[0]), int(sb[1])), r_dot, col, alpha=alpha / 255.0)
        if self.show_force and self.label_font:
            force = abs(self.get_extension() * self.stiffness)
            lbl = self.label_font.render(f"F={force:.0f}", fgcolor=col)[0]
            lbl.set_alpha(alpha)
            surface.blit(lbl, ((sa[0] + sb[0]) * 0.5 - lbl.get_width() * 0.5, (sa[1] + sb[1]) * 0.5 - 30.0 * zoom - lbl.get_height() * 0.5))


expose_opts_signature(Spring.__init__, _SPRING_DEFAULTS)


class RigidBody(Node):
    """2D Newtonian rigid body supporting circles, rectangles, bounds bouncing, and motion trails."""

    def __init__(self, x=0, y=0, vx=0.0, vy=0.0, scale: float = 1.0, **kwargs: Any):
        """Initializes position, velocity, mass, shape, wall bounds, and appearance."""
        st, node_kw = split_opts(kwargs, _RIGID_DEFAULTS, passthrough_keys=("pos", "opacity", "rotation"))
        super().__init__(x=x, y=y, scale=scale, color=st["color"], **node_kw)
        self.vx, self.vy = float(vx), float(vy)
        self.mass = max(1e-6, float(st["mass"]))
        self.shape, self.radius = st["shape"], float(st["radius"])
        self.body_w = float(st["width"] if st["width"] is not None else self.radius * 2)
        self.body_h = float(st["height"] if st["height"] is not None else self.radius * 2)
        self.border_color, self.border_width = st["border_color"], st["border_width"]
        grav = st["gravity"]
        self.gravity = (float(grav[0]), float(grav[1]))
        self.damping, self.restitution, self.bounds = st["damping"], st["restitution"], st["bounds"]
        self.label, self.label_font, self.label_color = st["label"], st["label_font"], st["label_color"]
        self.trail_len = st["trail_len"]
        self.trail_color = st["trail_color"] or st["color"]
        self._trail: List[Tuple[float, float]] = []
        self._forces: List[Tuple[float, float]] = []
        self._init_state: Optional[Tuple[float, float, float, float]] = None
        self._rollout: Optional[SolverRollout[Tuple[float, float, float, float]]] = None
        self._collision_events: List[Dict[str, Any]] = []

    def apply_force(self, fx: float, fy: float) -> "RigidBody":
        """Applies a single-frame force cleared on the next ``update`` step."""
        self._forces.append((fx, fy))
        return self

    def apply_impulse(self, jx: float, jy: float) -> "RigidBody":
        """Instantly changes linear velocity by ``impulse / mass``."""
        self.vx += jx / self.mass
        self.vy += jy / self.mass
        return self

    def set_velocity(self, vx: float, vy: float) -> "RigidBody":
        """Sets linear velocity components directly."""
        self.vx, self.vy = float(vx), float(vy)
        return self

    def stop(self) -> "RigidBody":
        """Zeros linear velocity components."""
        self.vx, self.vy = 0.0, 0.0
        return self

    def _apply_bounds_bounce(self, sim_time: Optional[float] = None) -> None:
        """Resolves elastic/inelastic reflections against ``self.bounds`` when configured."""
        l, t, r, b = self.bounds
        hw = self.body_w * 0.5 if self.shape == "rect" else self.radius
        hh = self.body_h * 0.5 if self.shape == "rect" else self.radius
        impacts: List[Tuple[str, float]] = []
        if self.x - hw < l:
            spd = abs(self.vx)
            self.x, self.vx = l + hw, spd * self.restitution
            impacts.append(("left", spd))
        elif self.x + hw > r:
            spd = abs(self.vx)
            self.x, self.vx = r - hw, -spd * self.restitution
            impacts.append(("right", spd))
        if self.y - hh < t:
            spd = abs(self.vy)
            self.y, self.vy = t + hh, spd * self.restitution
            impacts.append(("top", spd))
        elif self.y + hh > b:
            spd = abs(self.vy)
            self.y, self.vy = b - hh, -spd * self.restitution
            impacts.append(("bottom", spd))
        if sim_time is not None and impacts:
            for wall, spd in impacts:
                if spd < 15.0:
                    continue
                if self._collision_events and abs(float(sim_time) - self._collision_events[-1]["time_s"]) < 0.06 and self._collision_events[-1]["wall"] == wall:
                    continue
                self._collision_events.append({
                    "time_s": float(sim_time),
                    "wall": wall,
                    "speed": float(spd),
                    "pos": (float(self.x), float(self.y)),
                })

    def update(self, dt: float, _sim_time: Optional[float] = None) -> None:
        """Integrates forces, damping, position, wall bounces, and trail history."""
        super().update(dt)
        fx = self.gravity[0] * self.mass + sum(f[0] for f in self._forces)
        fy = self.gravity[1] * self.mass + sum(f[1] for f in self._forces)
        self._forces.clear()
        self.vx = (self.vx + (fx / self.mass) * dt) * (self.damping ** dt)
        self.vy = (self.vy + (fy / self.mass) * dt) * (self.damping ** dt)
        self.x += self.vx * dt
        self.y += self.vy * dt
        if self.bounds is not None:
            self._apply_bounds_bounce(sim_time=_sim_time)
        if self.trail_len > 0:
            self._trail.append((self.x, self.y))
            if len(self._trail) > self.trail_len:
                self._trail.pop(0)

    def draw(self, surface: Surface, camera=None) -> None:
        """Draws optional trail dots, rigid body shape, border, and centered label."""
        if not self.visible or self.opacity <= 0:
            return
        zoom = self.resolve_zoom(surface, camera)
        alpha = _clamp(self.opacity, 0, 255)
        sx, sy = self.resolve_point(self.x, self.y, surface, camera)
        if self.trail_len > 0 and len(self._trail) >= 2:
            trail_pts = [self.resolve_point(*pt, surface, camera) for pt in self._trail]
            n_pts = len(trail_pts)
            for i in range(n_pts - 1):
                t_alpha = int(alpha * (i / n_pts) * 0.5)
                if t_alpha > 0:
                    surface.draw_circle((int(trail_pts[i][0]), int(trail_pts[i][1])), max(1, int(self.radius * zoom * 0.4 * (i / n_pts))), (*self.trail_color[:3], t_alpha))

        bw = max(1.0, float(self.border_width * zoom)) if (self.border_color and self.border_width > 0) else 0.0
        if self.shape == "circle":
            r = max(1, int(self.radius * zoom))
            surface.draw_circle((int(sx), int(sy)), r, self.color, alpha=alpha / 255.0)
            if bw > 0:
                surface.draw_circle((int(sx), int(sy)), r, self.border_color, width=int(round(bw)), alpha=alpha / 255.0)
        elif self.shape == "rect":
            hw, hh = self.body_w * zoom * 0.5, self.body_h * zoom * 0.5
            rect_coords, rad = (sx - hw, sy - hh, hw * 2.0, hh * 2.0), max(0.0, float(4.0 * zoom))
            surface.draw_rect(rect_coords, self.color, radius=rad, alpha=alpha / 255.0)
            if bw > 0:
                surface.draw_rect(rect_coords, self.border_color, width=bw, radius=rad, alpha=alpha / 255.0)

        if self.label and self.label_font:
            lbl = self.label_font.render(self.label, fgcolor=self.label_color)[0]
            lbl.set_alpha(alpha)
            surface.blit(lbl, (float(sx) - lbl.get_width() * 0.5, float(sy) - lbl.get_height() * 0.5))

    @property
    def speed(self) -> float:
        """Current Euclidean speed magnitude."""
        return math.hypot(self.vx, self.vy)

    @property
    def kinetic_energy(self) -> float:
        """Translational kinetic energy ``0.5 * mass * speed**2``."""
        return 0.5 * self.mass * (self.vx ** 2 + self.vy ** 2)

    def potential_energy(self, y_ref: float = 0.0) -> float:
        """Gravitational potential energy ``-m * dot(g, r - (0, y_ref))``."""
        return -self.mass * (self.gravity[0] * self.x + self.gravity[1] * (self.y - float(y_ref)))

    @property
    def total_energy(self) -> float:
        """Total mechanical energy ``kinetic_energy + potential_energy()``."""
        return self.kinetic_energy + self.potential_energy()

    def energy_telemetry(self, y_ref: float = 0.0) -> Dict[str, float]:
        """Returns live speed, kinetic, potential, and total mechanical energy."""
        ke = self.kinetic_energy
        pe = self.potential_energy(y_ref=y_ref)
        return {
            "speed": self.speed,
            "kinetic": ke,
            "potential": pe,
            "total": ke + pe,
        }

    def reset_state(self) -> "RigidBody":
        """Restores initial position and velocity captured before baking and clears trail."""
        if self._init_state is not None:
            self.x, self.y, self.vx, self.vy = self._init_state
        self._trail.clear()
        self._forces.clear()
        return self

    def bake(
        self,
        duration: float,
        fps: float = 60.0,
        substeps: int = 2,
        forces_fn: Optional[Callable[[float, float, float, float, float], Tuple[float, float]]] = None,
    ) -> "RigidBody":
        """Precomputes a deterministic trajectory rollout over ``[0, duration]``.

        Args:
            duration: Total rollout duration in seconds.
            fps: Sampling rate of cached snapshots.
            substeps: Integration substeps per frame interval.
            forces_fn: Optional callback ``(t, x, y, vx, vy) -> (fx, fy)`` evaluated at each substep.
        """
        if self._init_state is None or self._rollout is None:
            self._init_state = (self.x, self.y, self.vx, self.vy)
        self.reset_state()
        self._collision_events.clear()
        dt = 1.0 / max(1e-3, float(fps))
        n_frames = max(1, int(math.ceil(max(0.0, float(duration)) * float(fps))))
        n_sub = max(1, int(substeps))
        sub_dt = dt / n_sub
        saved_trail_len = self.trail_len
        self.trail_len = 0
        states: List[Tuple[float, float, float, float]] = [(self.x, self.y, self.vx, self.vy)]
        trail: List[Tuple[float, float]] = [(self.x, self.y)]
        try:
            t = 0.0
            for _ in range(n_frames):
                for _ in range(n_sub):
                    if forces_fn is not None:
                        fx, fy = forces_fn(t, self.x, self.y, self.vx, self.vy)
                        self.apply_force(fx, fy)
                    t += sub_dt
                    self.update(sub_dt, _sim_time=t)
                states.append((self.x, self.y, self.vx, self.vy))
                trail.append((self.x, self.y))
        finally:
            self.trail_len = saved_trail_len
        self._rollout = SolverRollout(dt, float(duration), states, trail=trail if saved_trail_len > 0 else None)
        return self.evaluate_at(0.0)

    def get_collision_events(self) -> List[Dict[str, Any]]:
        """Returns recorded wall-bounce collision events from the latest bake."""
        return list(self._collision_events)

    def cue_events(self, fps: int = 30, source: str = "RigidBody") -> List[Dict[str, Any]]:
        """Converts baked collision events into CueSheet-ready dicts."""
        fps_i = max(1, int(fps))
        out: List[Dict[str, Any]] = []
        for ev in self._collision_events:
            intensity = min(1.5, max(0.2, ev["speed"] / 300.0))
            gain = max(-22.0, min(-6.0, -16.0 + intensity * 6.0))
            out.append({
                "frame": max(0, int(round(ev["time_s"] * fps_i))),
                "time_s": ev["time_s"],
                "event_type": "physics_collision",
                "cue": "card_pop",
                "source": source,
                "label": self.label or f"bounce_{ev['wall']}",
                "gain_db": round(gain, 2),
                "intensity": round(intensity, 3),
            })
        return out

    def evaluate_at(self, t: float) -> "RigidBody":
        """Statelessly evaluates position, velocity, and optional trail at time ``t`` seconds."""
        if self._rollout is None:
            self.bake(max(10.0, float(t) + 1.0))
        self.x, self.y, self.vx, self.vy = self._rollout.sample_at(t, lerp_tuple)
        self._trail = self._rollout.trail_slice(t, self.trail_len) if self.trail_len > 0 else []
        return self

    seek = evaluate_at


expose_opts_signature(RigidBody.__init__, _RIGID_DEFAULTS)
