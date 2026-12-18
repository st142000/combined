"""Easing curve functions for keyframe and property interpolation."""

import math
from typing import Callable

__all__ = ["Easing"]


class Easing:
    """Library of easing functions. Each takes t in [0,1] and returns [0,1]."""

    @staticmethod
    def linear(t: float) -> float:
        """Linear identity interpolation."""
        return t

    @staticmethod
    def smooth_step(t: float) -> float:
        """Cubic Hermite smoothstep interpolation."""
        return t * t * (3 - 2 * t)

    @staticmethod
    def ease_in_quad(t: float) -> float:
        """Quadratic ease-in."""
        return t * t

    @staticmethod
    def ease_out_quad(t: float) -> float:
        """Quadratic ease-out."""
        return t * (2 - t)

    @staticmethod
    def ease_in_out_quad(t: float) -> float:
        """Quadratic ease-in-out."""
        return 2 * t * t if t < 0.5 else -1 + (4 - 2 * t) * t

    @staticmethod
    def ease_in_cubic(t: float) -> float:
        """Cubic ease-in."""
        return t * t * t

    @staticmethod
    def ease_out_cubic(t: float) -> float:
        """Cubic ease-out."""
        return 1 - (1 - t) ** 3

    @staticmethod
    def ease_in_out_cubic(t: float) -> float:
        """Cubic ease-in-out."""
        return 4 * t * t * t if t < 0.5 else 1 - (-2 * t + 2) ** 3 / 2

    @staticmethod
    def ease_in_quart(t: float) -> float:
        """Quartic ease-in."""
        return t * t * t * t

    @staticmethod
    def ease_out_quart(t: float) -> float:
        """Quartic ease-out (fast launch, smooth settle)."""
        return 1 - (1 - t) ** 4

    @staticmethod
    def ease_in_out_quart(t: float) -> float:
        """Quartic ease-in-out."""
        return 8 * t * t * t * t if t < 0.5 else 1 - ((-2 * t + 2) ** 4) / 2

    @staticmethod
    def ease_in_quint(t: float) -> float:
        """Quintic ease-in."""
        return t ** 5

    @staticmethod
    def ease_out_quint(t: float) -> float:
        """Quintic ease-out (snappy launch, long silky settle)."""
        return 1 - (1 - t) ** 5

    @staticmethod
    def ease_in_out_quint(t: float) -> float:
        """Quintic ease-in-out (dramatic whip acceleration)."""
        return 16 * (t ** 5) if t < 0.5 else 1 - ((-2 * t + 2) ** 5) / 2

    @staticmethod
    def ease_in_expo(t: float) -> float:
        """Exponential ease-in."""
        if t <= 0.0:
            return 0.0
        if t >= 1.0:
            return 1.0
        return 2.0 ** (10.0 * t - 10.0)

    @staticmethod
    def ease_out_expo(t: float) -> float:
        """Exponential ease-out (ultra-snappy reveal)."""
        if t <= 0.0:
            return 0.0
        if t >= 1.0:
            return 1.0
        return 1.0 - 2.0 ** (-10.0 * t)

    @staticmethod
    def ease_in_out_expo(t: float) -> float:
        """Exponential ease-in-out (classic cinema whip curve)."""
        if t <= 0.0:
            return 0.0
        if t >= 1.0:
            return 1.0
        if t < 0.5:
            return (2.0 ** (20.0 * t - 10.0)) * 0.5
        return (2.0 - 2.0 ** (-20.0 * t + 10.0)) * 0.5

    @staticmethod
    def ease_in_circ(t: float) -> float:
        """Circular ease-in."""
        t_c = max(0.0, min(1.0, t))
        return 1.0 - math.sqrt(max(0.0, 1.0 - t_c * t_c))

    @staticmethod
    def ease_out_circ(t: float) -> float:
        """Circular ease-out."""
        t_c = max(0.0, min(1.0, t)) - 1.0
        return math.sqrt(max(0.0, 1.0 - t_c * t_c))

    @staticmethod
    def ease_in_out_circ(t: float) -> float:
        """Circular ease-in-out."""
        t_c = max(0.0, min(1.0, t))
        if t_c < 0.5:
            return (1.0 - math.sqrt(max(0.0, 1.0 - (2.0 * t_c) ** 2))) * 0.5
        return (math.sqrt(max(0.0, 1.0 - (-2.0 * t_c + 2.0) ** 2)) + 1.0) * 0.5

    @staticmethod
    def cubic_bezier(x1: float, y1: float, x2: float, y2: float) -> Callable[[float], float]:
        """
        Returns a CSS/motion-design cubic Bezier easing function ``f(t) -> y``
        supporting asymmetric curves and overshoot (``y1, y2`` outside ``[0, 1]``).
        """
        x1_c = max(0.0, min(1.0, float(x1)))
        x2_c = max(0.0, min(1.0, float(x2)))
        cx = 3.0 * x1_c
        bx = 3.0 * (x2_c - x1_c) - cx
        ax = 1.0 - cx - bx
        cy = 3.0 * float(y1)
        by = 3.0 * (float(y2) - float(y1)) - cy
        ay = 1.0 - cy - by

        def _eval(t: float) -> float:
            if t <= 0.0:
                return 0.0
            if t >= 1.0:
                return 1.0
            u = float(t)
            for _ in range(6):
                x_u = ((ax * u + bx) * u + cx) * u - t
                if abs(x_u) < 1e-6:
                    break
                dx_u = (3.0 * ax * u + 2.0 * bx) * u + cx
                if abs(dx_u) < 1e-6:
                    break
                u -= x_u / dx_u
            if u < 0.0 or u > 1.0 or abs(((ax * u + bx) * u + cx) * u - t) > 1e-4:
                lo, hi = 0.0, 1.0
                u = float(t)
                for _ in range(20):
                    x_u = ((ax * u + bx) * u + cx) * u
                    if abs(x_u - t) < 1e-6:
                        break
                    if x_u < t:
                        lo = u
                    else:
                        hi = u
                    u = 0.5 * (lo + hi)
            return ((ay * u + by) * u + cy) * u

        return _eval

    @staticmethod
    def spring_damped(stiffness: float = 180.0, damping: float = 18.0, mass: float = 1.0) -> Callable[[float], float]:
        """
        Returns an analytical damped-spring easing function over ``t in [0, 1]``
        with natural physical overshoot and smooth settle at ``t = 1.0``.
        """
        k = max(1.0, float(stiffness))
        m = max(0.05, float(mass))
        c = max(0.1, float(damping))
        w0 = math.sqrt(k / m)
        zeta = c / (2.0 * math.sqrt(k * m))
        # Map t in [0, 1] across physical settle horizon (slow eigenvalue when overdamped)
        decay_rate = w0 * (zeta - math.sqrt(zeta * zeta - 1.0)) if zeta > 1.0 + 1e-5 else zeta * w0
        horizon = max(0.8, 5.5 / max(0.15, decay_rate))

        def _spring_raw(tau: float) -> float:
            if zeta < 1.0 - 1e-5:
                wd = w0 * math.sqrt(1.0 - zeta * zeta)
                env = math.exp(-zeta * w0 * tau)
                return 1.0 - env * (math.cos(wd * tau) + (zeta * w0 / wd) * math.sin(wd * tau))
            if zeta > 1.0 + 1e-5:
                s = math.sqrt(zeta * zeta - 1.0)
                r1 = -w0 * (zeta - s)
                r2 = -w0 * (zeta + s)
                return 1.0 - (r2 * math.exp(r1 * tau) - r1 * math.exp(r2 * tau)) / (r2 - r1)
            env = math.exp(-w0 * tau)
            return 1.0 - env * (1.0 + w0 * tau)

        end_val = max(1e-4, _spring_raw(horizon))

        def _eval(t: float) -> float:
            if t <= 0.0:
                return 0.0
            if t >= 1.0:
                return 1.0
            return _spring_raw(float(t) * horizon) / end_val

        return _eval

    @staticmethod
    def ease_in_back(t: float) -> float:
        """Overshooting back ease-in."""
        c = 1.70158
        return (c + 1) * t * t * t - c * t * t

    @staticmethod
    def ease_out_back(t: float) -> float:
        """Overshooting back ease-out."""
        c = 1.70158
        return 1 + (c + 1) * ((t - 1) ** 3) + c * ((t - 1) ** 2)

    @staticmethod
    def ease_in_out_back(t: float) -> float:
        """Overshooting back ease-in-out."""
        c = 1.70158 * 1.525
        if t < 0.5:
            return ((2 * t) ** 2 * ((c + 1) * 2 * t - c)) / 2
        return ((2 * t - 2) ** 2 * ((c + 1) * (2 * t - 2) + c) + 2) / 2

    @staticmethod
    def ease_out_bounce(t: float) -> float:
        """Bouncing ease-out curve."""
        if t < 1 / 2.75:
            return 7.5625 * t * t
        if t < 2 / 2.75:
            t -= 1.5 / 2.75
            return 7.5625 * t * t + 0.75
        if t < 2.5 / 2.75:
            t -= 2.25 / 2.75
            return 7.5625 * t * t + 0.9375
        t -= 2.625 / 2.75
        return 7.5625 * t * t + 0.984375

    @staticmethod
    def ease_in_bounce(t: float) -> float:
        """Bouncing ease-in curve."""
        return 1 - Easing.ease_out_bounce(1 - t)

    @staticmethod
    def ease_in_elastic(t: float) -> float:
        """Elastic spring ease-in curve."""
        if t <= 0.0:
            return 0.0
        if t >= 1.0:
            return 1.0
        return -(2 ** (10 * t - 10)) * math.sin((t * 10 - 10.75) * (2 * math.pi / 3))

    @staticmethod
    def ease_out_elastic(t: float) -> float:
        """Elastic spring ease-out curve."""
        if t <= 0.0:
            return 0.0
        if t >= 1.0:
            return 1.0
        return 2 ** (-10 * t) * math.sin((t * 10 - 0.75) * (2 * math.pi / 3)) + 1

    @staticmethod
    def snappy(t: float) -> float:
        """Asymmetric studio reveal: rapid launch, extended smooth settle (0.16, 1.0, 0.3, 1.0)."""
        return _SNAPPY_BEZIER(t)

    @staticmethod
    def whip(t: float) -> float:
        """Asymmetric whip-pan curve: sharp mid-transition velocity peak (0.77, 0.0, 0.175, 1.0)."""
        return _WHIP_BEZIER(t)

    @staticmethod
    def damped_spring(t: float) -> float:
        """Physical underdamped spring curve with subtle overshoot and natural settle."""
        return _DEFAULT_SPRING(t)

    @staticmethod
    def get(name: str) -> Callable:
        """Get easing function by name string (case- and whitespace-normalized)."""
        key = str(name).strip().lower()
        if key not in _EASING_REGISTRY:
            valid = ", ".join(f'"{k}"' for k in _EASING_REGISTRY)
            print(
                f'  ⚠ Easing.get(): unknown easing "{name}". '
                f'Defaulting to "smooth". Valid names: {valid}'
            )
            return Easing.smooth_step
        return _EASING_REGISTRY[key]


_SNAPPY_BEZIER = Easing.cubic_bezier(0.16, 1.0, 0.30, 1.0)
_WHIP_BEZIER = Easing.cubic_bezier(0.77, 0.0, 0.175, 1.0)
_DEFAULT_SPRING = Easing.spring_damped(stiffness=180.0, damping=16.0, mass=1.0)

_EASING_REGISTRY = {
    "linear":            Easing.linear,
    "smooth":            Easing.smooth_step,
    "smooth_step":       Easing.smooth_step,
    "ease_in":           Easing.ease_in_quad,
    "ease_out":          Easing.ease_out_quad,
    "ease_in_out":       Easing.ease_in_out_cubic,
    "ease_in_quad":      Easing.ease_in_quad,
    "ease_out_quad":     Easing.ease_out_quad,
    "ease_in_out_quad":  Easing.ease_in_out_quad,
    "ease_in_cubic":     Easing.ease_in_cubic,
    "ease_out_cubic":    Easing.ease_out_cubic,
    "ease_in_out_cubic": Easing.ease_in_out_cubic,
    "ease_in_quart":     Easing.ease_in_quart,
    "ease_out_quart":    Easing.ease_out_quart,
    "ease_in_out_quart": Easing.ease_in_out_quart,
    "ease_in_quint":     Easing.ease_in_quint,
    "ease_out_quint":    Easing.ease_out_quint,
    "ease_in_out_quint": Easing.ease_in_out_quint,
    "ease_in_expo":      Easing.ease_in_expo,
    "ease_out_expo":     Easing.ease_out_expo,
    "ease_in_out_expo":  Easing.ease_in_out_expo,
    "ease_in_circ":      Easing.ease_in_circ,
    "ease_out_circ":     Easing.ease_out_circ,
    "ease_in_out_circ":  Easing.ease_in_out_circ,
    "snappy":            Easing.snappy,
    "whip":              Easing.whip,
    "damped_spring":     Easing.damped_spring,
    "back_in":           Easing.ease_in_back,
    "back_out":          Easing.ease_out_back,
    "back_in_out":       Easing.ease_in_out_back,
    "ease_in_back":      Easing.ease_in_back,
    "ease_out_back":     Easing.ease_out_back,
    "ease_in_out_back":  Easing.ease_in_out_back,
    "bounce_in":         Easing.ease_in_bounce,
    "bounce_out":        Easing.ease_out_bounce,
    "ease_in_bounce":    Easing.ease_in_bounce,
    "ease_out_bounce":   Easing.ease_out_bounce,
    "elastic_in":        Easing.ease_in_elastic,
    "elastic_out":       Easing.ease_out_elastic,
    "ease_in_elastic":   Easing.ease_in_elastic,
    "ease_out_elastic":  Easing.ease_out_elastic,
}
