"""
Mathematical Extrema Discovery Mixin (`find_local_extrema`, `find_global_max`, `find_global_min`) for `LineGraph`.
Handles callable functions, parametric curves, and smoothed/discrete series across linear or log scales.
"""

from dataclasses import dataclass
import math
from typing import Callable, List, Literal, Optional, Sequence, Tuple

_INV_PHI = (math.sqrt(5.0) - 1.0) * 0.5
ExtremumKind = Literal["max", "min"]


@dataclass(frozen=True, slots=True)
class GraphExtremum:
    """Represents a mathematically refined local or global extremum on a `LineGraph`."""

    kind: ExtremumKind
    x: float
    y: float
    world: Tuple[float, float]
    series_index: int = 0
    is_endpoint: bool = False
    t: Optional[float] = None

    @property
    def xy(self) -> Tuple[float, float]:
        """Returns data-space ``(x, y)`` coordinates."""
        return (self.x, self.y)


def _safe_eval_y(fn: Callable[[float], float], u: float) -> Optional[float]:
    """Evaluates ``fn(u)`` safely, returning finite float or ``None``."""
    try:
        v = fn(u)
        if v is None:
            return None
        fv = float(v)
        return fv if math.isfinite(fv) else None
    except (TypeError, ValueError, ZeroDivisionError, ArithmeticError, OverflowError):
        return None


def _golden_section_extremum(
    fn: Callable[[float], Optional[float]],
    a: float,
    b: float,
    maximize: bool,
    tol: float,
    max_iter: int = 72,
) -> Optional[Tuple[float, float]]:
    """Refines a bracketed unimodal extremum on ``[a, b]`` via 1-eval/step golden-section search."""
    if b < a:
        a, b = b, a
    if (b - a) <= tol:
        xm = 0.5 * (a + b)
        ym = fn(xm)
        return (xm, ym) if ym is not None else None

    c = b - _INV_PHI * (b - a)
    d = a + _INV_PHI * (b - a)
    fc, fd = fn(c), fn(d)
    if fc is None or fd is None:
        xm = 0.5 * (a + b)
        ym = fn(xm)
        return (xm, ym) if ym is not None else None

    for _ in range(max_iter):
        if (b - a) <= tol:
            break
        go_left = (fc > fd) if maximize else (fc < fd)
        if go_left:
            b, d, fd = d, c, fc
            c = b - _INV_PHI * (b - a)
            fc = fn(c)
            if fc is None:
                return (d, fd)
        else:
            a, c, fc = c, d, fd
            d = a + _INV_PHI * (b - a)
            fd = fn(d)
            if fd is None:
                return (c, fc)

    x_mid = 0.5 * (a + b)
    y_mid = fn(x_mid)
    candidates = [(c, fc), (d, fd)]
    if y_mid is not None:
        candidates.append((x_mid, y_mid))
    return max(candidates, key=lambda p: p[1]) if maximize else min(candidates, key=lambda p: p[1])


def _find_bracketed_runs(
    us: Sequence[float],
    ys: Sequence[Optional[float]],
    want_max: bool,
    want_min: bool,
) -> List[Tuple[str, int, int, int]]:
    """
    Identifies plateau-aware interior extremum brackets ``(kind, i_left, i_mid, i_right)``.
    Handles tied peak/trough grid samples (e.g. symmetric curves over even sample counts).
    """
    n = len(ys)
    found: List[Tuple[str, int, int, int]] = []
    i = 1
    while i < n - 1:
        yi = ys[i]
        if yi is None:
            i += 1
            continue
        eps = 1e-12 * max(1.0, abs(yi))
        j = i
        while j + 1 < n - 1 and ys[j + 1] is not None and abs(ys[j + 1] - yi) <= eps:
            j += 1

        y_prev = ys[i - 1]
        y_next = ys[j + 1]
        mid_idx = (i + j) // 2
        if y_prev is not None and y_next is not None:
            if want_max and y_prev < yi - eps and y_next < ys[j] - eps:
                found.append(("max", i - 1, mid_idx, j + 1))
            elif want_min and y_prev > yi + eps and y_next > ys[j] + eps:
                found.append(("min", i - 1, mid_idx, j + 1))
        i = j + 1
    return found


class _LineGraphExtremaMixin:
    """Analytical/numerical maxima and minima discovery methods mixed into `LineGraph`."""

    @staticmethod
    def _validate_extrema_args(kind: str, valid_kinds: Tuple[str, ...]) -> None:
        if kind not in valid_kinds:
            raise ValueError(f"Expected kind in {valid_kinds!r}, got {kind!r}.")

    def _get_series(self, series_index: int) -> dict:
        if not (0 <= series_index < len(self.series)):
            raise IndexError(f"series_index {series_index} out of range for {len(self.series)} series.")
        return self.series[series_index]

    def _refine_func_extrema(
        self,
        fn: Callable[[float], float],
        u0: float,
        u1: float,
        kind: str,
        samples: int,
        tol: float,
        use_log: bool,
    ) -> List[Tuple[str, float, float]]:
        """Scans continuous segment ``[u0, u1]`` and refines local extrema via golden-section search."""
        n = max(16, int(samples))
        if use_log and u0 > 0.0 and u1 > u0:
            s_min, s_max = math.log10(u0), math.log10(u1)
            s_grid = [s_min + (s_max - s_min) * (k / (n - 1)) for k in range(n)]
            us = [10.0 ** sv for sv in s_grid]
            eval_s = lambda sv: _safe_eval_y(fn, 10.0 ** sv)
            s_tol = max(1e-9, tol / max(1e-9, abs(u1 - u0)) * abs(s_max - s_min))
            ys = [eval_s(sv) for sv in s_grid]
            runs = _find_bracketed_runs(s_grid, ys, kind in ("both", "max"), kind in ("both", "min"))
            refined: List[Tuple[str, float, float]] = []
            for ekind, il, _im, ir in runs:
                res = _golden_section_extremum(eval_s, s_grid[il], s_grid[ir], ekind == "max", s_tol)
                if res is not None:
                    u_star = 10.0 ** res[0]
                    refined.append((ekind, u_star, res[1]))
            return refined

        us = [u0 + (u1 - u0) * (k / (n - 1)) for k in range(n)]
        eval_u = lambda uv: _safe_eval_y(fn, uv)
        ys = [eval_u(uv) for uv in us]
        runs = _find_bracketed_runs(us, ys, kind in ("both", "max"), kind in ("both", "min"))
        refined = []
        for ekind, il, _im, ir in runs:
            res = _golden_section_extremum(eval_u, us[il], us[ir], ekind == "max", tol)
            if res is not None:
                refined.append((ekind, res[0], res[1]))
        return refined

    @staticmethod
    def _dedup_extrema(items: List[GraphExtremum], x_span: float) -> List[GraphExtremum]:
        """Merges duplicate turning points within numerical tolerance, ordered by x."""
        if not items:
            return items
        dedup_tol = 1e-4 * max(1.0, x_span)
        items.sort(key=lambda e: e.x)
        out: List[GraphExtremum] = []
        for cur in items:
            if out and out[-1].kind == cur.kind and abs(cur.x - out[-1].x) <= dedup_tol:
                keep_cur = (cur.y > out[-1].y) if cur.kind == "max" else (cur.y < out[-1].y)
                if keep_cur:
                    out[-1] = cur
            else:
                out.append(cur)
        return out

    def find_local_extrema(
        self,
        series_index: int = 0,
        x_range: Optional[Tuple[float, float]] = None,
        kind: str = "both",
        samples: int = 1000,
        tol: Optional[float] = None,
    ) -> List[GraphExtremum]:
        """
        Finds all local maxima and/or minima along a curve or discrete/smoothed data series.

        Returns refined ``GraphExtremum`` objects ordered by increasing ``x``, each populated
        with exact data coordinates ``(x, y)`` and World Space coordinates via ``coords_to_world()``.
        """
        self._validate_extrema_args(kind, ("both", "max", "min"))
        s = self._get_series(series_index)
        x0, x1 = (float(self.x_min), float(self.x_max)) if x_range is None else (float(x_range[0]), float(x_range[1]))
        if x1 < x0:
            x0, x1 = x1, x0
        x_span = max(1e-9, x1 - x0)
        eff_tol = float(tol) if tol is not None else 1e-7 * max(1.0, x_span)
        use_log = (getattr(self, "x_scale", "linear") == "log")

        func = s.get("func") or s.get("function")
        if func is not None:
            raw = self._refine_func_extrema(func, x0, x1, kind, samples, eff_tol, use_log)
            out = [
                GraphExtremum(kind=ek, x=xv, y=yv, world=self.coords_to_world(xv, yv), series_index=series_index)
                for ek, xv, yv in raw
            ]
            return self._dedup_extrema(out, x_span)

        if s.get("parametric") or ("x_func" in s and "y_func" in s):
            x_fn, y_fn = s.get("x_func"), s.get("y_func")
            if x_fn is None or y_fn is None:
                return []
            t0 = float(s.get("t_min", self.x_min))
            t1 = float(s.get("t_max", self.x_max))
            if t1 < t0:
                t0, t1 = t1, t0
            t_tol = 1e-7 * max(1.0, t1 - t0)
            raw_t = self._refine_func_extrema(y_fn, t0, t1, kind, samples, t_tol, False)
            out = []
            for ek, tv, yv in raw_t:
                xv = _safe_eval_y(x_fn, tv)
                if xv is not None and (x_range is None or x0 <= xv <= x1):
                    out.append(GraphExtremum(
                        kind=ek, x=xv, y=yv, world=self.coords_to_world(xv, yv),
                        series_index=series_index, t=tv,
                    ))
            return self._dedup_extrema(out, x_span)

        # Discrete/smoothed `values` series: evaluate rendered polyline segments
        out: List[GraphExtremum] = []
        want_max, want_min = kind in ("both", "max"), kind in ("both", "min")
        for seg in self._sample_series_segments(s):
            pts = [(px, py) for (px, py) in seg if x0 <= px <= x1]
            if len(pts) < 3:
                continue
            xs_seg = [p[0] for p in pts]
            ys_seg = [p[1] for p in pts]
            for ek, _il, im, _ir in _find_bracketed_runs(xs_seg, ys_seg, want_max, want_min):
                xv, yv = xs_seg[im], ys_seg[im]
                out.append(GraphExtremum(kind=ek, x=xv, y=yv, world=self.coords_to_world(xv, yv), series_index=series_index))
        return self._dedup_extrema(out, x_span)

    def _endpoint_extrema_candidates(
        self, s: dict, series_index: int, x0: float, x1: float, kind: str
    ) -> List[GraphExtremum]:
        """Collects valid boundary sample points at endpoints (or segment bounds) for global optimization."""
        out: List[GraphExtremum] = []
        func = s.get("func") or s.get("function")
        if func is not None:
            for xv in (x0, x1):
                yv = _safe_eval_y(func, xv)
                if yv is not None:
                    out.append(GraphExtremum(kind=kind, x=xv, y=yv, world=self.coords_to_world(xv, yv), series_index=series_index, is_endpoint=True))
            return out

        if s.get("parametric") or ("x_func" in s and "y_func" in s):
            x_fn, y_fn = s.get("x_func"), s.get("y_func")
            if x_fn is not None and y_fn is not None:
                for tv in (float(s.get("t_min", self.x_min)), float(s.get("t_max", self.x_max))):
                    xv, yv = _safe_eval_y(x_fn, tv), _safe_eval_y(y_fn, tv)
                    if xv is not None and yv is not None and x0 <= xv <= x1:
                        out.append(GraphExtremum(kind=kind, x=xv, y=yv, world=self.coords_to_world(xv, yv), series_index=series_index, is_endpoint=True, t=tv))
            return out

        for seg in self._sample_series_segments(s):
            pts = [(px, py) for (px, py) in seg if x0 <= px <= x1]
            if pts:
                for px, py in (pts[0], pts[-1]):
                    out.append(GraphExtremum(kind=kind, x=px, y=py, world=self.coords_to_world(px, py), series_index=series_index, is_endpoint=True))
        return out

    def find_global_extremum(
        self,
        series_index: int = 0,
        kind: str = "max",
        x_range: Optional[Tuple[float, float]] = None,
        include_endpoints: bool = True,
        samples: int = 1000,
    ) -> Optional[GraphExtremum]:
        """Returns the global maximum or minimum ``GraphExtremum`` on the series within ``x_range``."""
        self._validate_extrema_args(kind, ("max", "min"))
        s = self._get_series(series_index)
        x0, x1 = (float(self.x_min), float(self.x_max)) if x_range is None else (float(x_range[0]), float(x_range[1]))
        if x1 < x0:
            x0, x1 = x1, x0

        candidates = list(self.find_local_extrema(series_index=series_index, x_range=(x0, x1), kind=kind, samples=samples))
        if include_endpoints:
            candidates.extend(self._endpoint_extrema_candidates(s, series_index, x0, x1, kind))
        if not candidates:
            return None
        return max(candidates, key=lambda e: e.y) if kind == "max" else min(candidates, key=lambda e: e.y)

    def find_global_max(
        self,
        series_index: int = 0,
        x_range: Optional[Tuple[float, float]] = None,
        include_endpoints: bool = True,
        samples: int = 1000,
    ) -> Optional[GraphExtremum]:
        """Returns the global maximum ``GraphExtremum`` on the series."""
        return self.find_global_extremum(series_index=series_index, kind="max", x_range=x_range, include_endpoints=include_endpoints, samples=samples)

    def find_global_min(
        self,
        series_index: int = 0,
        x_range: Optional[Tuple[float, float]] = None,
        include_endpoints: bool = True,
        samples: int = 1000,
    ) -> Optional[GraphExtremum]:
        """Returns the global minimum ``GraphExtremum`` on the series."""
        return self.find_global_extremum(series_index=series_index, kind="min", x_range=x_range, include_endpoints=include_endpoints, samples=samples)


__all__ = ["GraphExtremum", "_LineGraphExtremaMixin"]
