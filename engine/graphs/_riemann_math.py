"""Numerical quadrature and integral property mixin for RiemannArea."""

import math
from typing import Optional


class _RiemannMathMixin:
    """Provides composite Simpson exact integration and discrete slab approximation sums."""

    def _eval_extremum(self, xi: float, dx: float, pick_max: bool) -> Optional[float]:
        """Internal helper to eval extremum."""
        best_y = None
        for k in range(11):
            try:
                v_s = float(self.func(xi + dx * (k / 10.0)))
                if math.isfinite(v_s) and (best_y is None or (v_s > best_y if pick_max else v_s < best_y)):
                    best_y = v_s
            except (TypeError, ValueError, ZeroDivisionError, ArithmeticError, OverflowError):
                pass
        return best_y

    def _safe_eval(self, x: float) -> Optional[float]:
        """Evaluates ``self.func(x)`` returning a finite float, or ``None`` at poles/domain errors."""
        try:
            v = float(self.func(x))
        except (TypeError, ValueError, ZeroDivisionError, ArithmeticError, OverflowError):
            return None
        return v if math.isfinite(v) else None

    def compute_exact_integral(self, n_subdivisions: int = 1000) -> float:
        """High-precision composite Simpson quadrature of the definite integral."""
        n = max(100, n_subdivisions if n_subdivisions % 2 == 0 else n_subdivisions + 1)
        h = (self.b - self.a) / float(n)
        fa = self._safe_eval(self.a)
        fb = self._safe_eval(self.b)
        s = (fa if fa is not None else 0.0) + (fb if fb is not None else 0.0)
        for i in range(1, n, 2):
            fi = self._safe_eval(self.a + i * h)
            if fi is not None:
                s += 4.0 * fi
        for i in range(2, n, 2):
            fi = self._safe_eval(self.a + i * h)
            if fi is not None:
                s += 2.0 * fi
        return float(s * (h / 3.0))

    def _eval_slab_integral(self, xi: float, dx: float) -> float:
        """Internal helper to eval slab integral."""
        x_next = xi + dx
        if self.evaluation == "left":
            v = self._safe_eval(xi)
            return v * dx if v is not None else 0.0
        if self.evaluation == "right":
            v = self._safe_eval(x_next)
            return v * dx if v is not None else 0.0
        if self.evaluation == "trapezoid":
            v0, v1 = self._safe_eval(xi), self._safe_eval(x_next)
            return 0.5 * (v0 + v1) * dx if (v0 is not None and v1 is not None) else 0.0
        if self.evaluation == "simpson":
            v0, vm, v1 = self._safe_eval(xi), self._safe_eval(xi + dx * 0.5), self._safe_eval(x_next)
            if v0 is not None and vm is not None and v1 is not None:
                return (dx / 6.0) * (v0 + 4.0 * vm + v1)
            return vm * dx if vm is not None else 0.0
        if self.evaluation in ("upper", "lower"):
            v_ext = self._eval_extremum(xi, dx, pick_max=(self.evaluation == "upper"))
            return v_ext * dx if v_ext is not None else 0.0
        vm = self._safe_eval(xi + dx / 2.0)
        return vm * dx if vm is not None else 0.0

    def compute_approx_integral(self) -> float:
        """Evaluates the discrete approximation sum of the current slabs."""
        n_int = max(1, int(self.n))
        dx = (self.b - self.a) / float(n_int)
        return float(sum(self._eval_slab_integral(self.a + i * dx, dx) for i in range(n_int)))

    @property
    def exact_integral(self) -> float:
        """Exact integral."""
        return self.compute_exact_integral()

    @property
    def approx_integral(self) -> float:
        """Approx integral."""
        return self.compute_approx_integral()

    @property
    def error(self) -> float:
        """Returns absolute difference between exact and Riemann-sum integrals."""
        return abs(self.exact_integral - self.approx_integral)


__all__ = ["_RiemannMathMixin"]
