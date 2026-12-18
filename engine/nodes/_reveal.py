"""Shared reveal lifecycle, clock-driven progress sync, and disappear mixin for scene nodes."""

from typing import Optional


class _RevealMixin:
    """Shared ``progress``, auto-reveal clock sync, and ``is_disappearing`` lifecycle state."""

    _clamp_progress: bool = False
    _strict_progress_reset: bool = False
    _drawn_full_on_disappear: bool = False
    _default_reveal_duration: float = 1.5
    _is_disappearing: bool = False
    _progress: float = 1.0
    _drawn_full: bool = False
    _auto_animate: bool = False
    _animate_locked: bool = False
    _reveal_start_time: Optional[float] = None
    _reveal_duration: Optional[float] = None

    def _init_reveal_state(
        self,
        *,
        progress: Optional[float] = None,
        animate: Optional[bool] = None,
        start_time: Optional[float] = None,
        duration: Optional[float] = None,
    ) -> None:
        """Initializes progress state with tri-state ``animate`` (``None`` / ``False`` / ``True``)."""
        self._is_disappearing = False
        self._drawn_full = False
        self._reveal_start_time = float(start_time) if start_time is not None else None
        self._reveal_duration = float(duration) if duration is not None else None
        if progress is not None:
            p = float(progress)
            self._progress = max(0.0, min(1.0, p)) if self._clamp_progress else p
            self._auto_animate = False
            self._animate_locked = True
        elif animate is False:
            self._auto_animate = False
            self._animate_locked = True
            self._progress = 1.0
        elif animate is True or (animate is None and start_time is not None):
            self._auto_animate = True
            self._animate_locked = False
            self._progress = 0.0
        else:
            # Default static state (animate=None, no start_time): stampable by timeline helpers.
            self._auto_animate = False
            self._animate_locked = False
            self._progress = 1.0

    def _get_reveal_duration(self) -> float:
        """Returns the duration in seconds over which auto-reveal sweeps ``progress`` from 0 to 1."""
        if self._reveal_duration is not None:
            return max(0.0, self._reveal_duration)
        return max(0.0, float(self._default_reveal_duration))

    def _sync_auto_progress(self, surface) -> None:
        """Advances ``self._progress`` from ``surface._last_time_sec`` while auto-animating."""
        if not self._auto_animate or self._is_disappearing:
            return
        t = getattr(surface, "_last_time_sec", None)
        if t is None:
            # Unclocked static Surface (thumbnails / unit tests): render fully drawn.
            self._progress = 1.0
            self._drawn_full = True
            return
        t = float(t)
        if self._reveal_start_time is None:
            self._reveal_start_time = t
        dur = self._get_reveal_duration()
        p = 1.0 if dur <= 0.0 else max(0.0, min(1.0, (t - self._reveal_start_time) / dur))
        self._progress = p
        self._drawn_full = (p >= 1.0)

    def reset_animation(self, start_time: Optional[float] = None) -> None:
        """Restarts the automatic reveal on the next draw (or at ``start_time``)."""
        self._is_disappearing = False
        self._drawn_full = False
        self._auto_animate = True
        self._animate_locked = False
        self._reveal_start_time = float(start_time) if start_time is not None else None
        self._progress = 0.0

    @property
    def is_disappearing(self) -> bool:
        """Is disappearing."""
        return self._is_disappearing

    @is_disappearing.setter
    def is_disappearing(self, value: bool) -> None:
        """Is disappearing."""
        self._is_disappearing = bool(value)

    def disappear(self) -> None:
        """Puts this visualization into synchronized disappearance mode."""
        self._auto_animate = False
        self._animate_locked = True
        self._is_disappearing = True
        if self._drawn_full_on_disappear:
            self._drawn_full = True

    @property
    def progress(self) -> float:
        """Progress."""
        return self._progress

    @progress.setter
    def progress(self, value: float) -> None:
        """Progress."""
        self._auto_animate = False
        self._animate_locked = True
        new_val = float(value)
        if self._clamp_progress:
            new_val = max(0.0, min(1.0, new_val))
        old_val = self._progress
        reset = (new_val > old_val) if self._strict_progress_reset else (new_val >= old_val)
        if reset or new_val <= 0.0 or new_val >= 1.0:
            self._is_disappearing = False
        elif self._drawn_full and new_val < old_val:
            self._is_disappearing = True
        if new_val <= 0.0:
            self._drawn_full = False
        self._progress = new_val


__all__ = ["_RevealMixin"]
