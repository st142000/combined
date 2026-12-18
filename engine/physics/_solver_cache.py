"""Shared deterministic rollout cache for stateless physics evaluation."""

from __future__ import annotations

from typing import Callable, Generic, List, Optional, Sequence, Tuple, TypeVar

T = TypeVar("T")


def lerp_scalar(a: float, b: float, t: float) -> float:
    """Linearly interpolates between two scalar values."""
    return a + (b - a) * t


def lerp_tuple(a: Sequence[float], b: Sequence[float], t: float) -> Tuple[float, ...]:
    """Linearly interpolates element-wise between two numeric sequences."""
    return tuple(x + (y - x) * t for x, y in zip(a, b))


class SolverRollout(Generic[T]):
    """Fixed-timestep physics rollout cache supporting O(1) arbitrary-time lookup.

    Stores snapshots sampled at uniform ``dt = 1.0 / fps`` intervals over
    ``[0.0, duration]`` so scene renderers can scrub to any timestamp ``t``
    deterministically without depending on prior frame mutations.
    """

    def __init__(self, dt: float, duration: float, states: List[T], trail: Optional[List[Tuple[float, float]]] = None) -> None:
        self.dt = max(1e-6, float(dt))
        self.duration = max(0.0, float(duration))
        self.states = states
        self.trail = trail

    def __len__(self) -> int:
        return len(self.states)

    def seek_index(self, t: float) -> Tuple[int, int, float]:
        """Returns ``(idx0, idx1, alpha)`` for clamped time ``t``."""
        if not self.states:
            return 0, 0, 0.0
        clamped = min(max(float(t), 0.0), self.duration)
        exact = clamped / self.dt
        max_idx = len(self.states) - 1
        idx0 = min(int(math_floor(exact)), max_idx)
        idx1 = min(idx0 + 1, max_idx)
        alpha = (exact - idx0) if idx1 > idx0 else 0.0
        return idx0, idx1, alpha

    def sample_at(self, t: float, lerp_fn: Optional[Callable[[T, T, float], T]] = None) -> T:
        """Evaluates the rollout at time ``t``, interpolating if ``lerp_fn`` is given."""
        if not self.states:
            raise ValueError("SolverRollout has no baked states")
        idx0, idx1, alpha = self.seek_index(t)
        if lerp_fn is None or idx0 == idx1 or alpha <= 0.0:
            return self.states[idx0]
        return lerp_fn(self.states[idx0], self.states[idx1], alpha)

    def trail_slice(self, t: float, max_len: int) -> List[Tuple[float, float]]:
        """Returns the deterministic trailing slice ending at clamped time ``t``."""
        if not self.trail:
            return []
        idx0, idx1, alpha = self.seek_index(t)
        end_idx = (idx1 if alpha >= 0.5 else idx0) + 1
        start_idx = max(0, end_idx - max(1, int(max_len)))
        return list(self.trail[start_idx:end_idx])

    def series(self, getter: Callable[[T], float]) -> List[Tuple[float, float]]:
        """Extracts ``[(t, getter(state)), ...]`` across all baked timestamps."""
        return [(i * self.dt, float(getter(s))) for i, s in enumerate(self.states)]


def math_floor(x: float) -> int:
    """Fast integer floor without importing full math namespace overhead."""
    i = int(x)
    return i - 1 if x < i else i


__all__ = ["SolverRollout", "lerp_scalar", "lerp_tuple"]
