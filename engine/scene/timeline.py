"""
Google Skia Video Engine — Declarative Action-Based Timeline Sequencer.
Replaces brittle frame-arithmetic conditionals (`if 30 <= f < 90`) with an intuitive,
declarative sequencing DSL that supports auto-accumulating acts, explicit tracks,
staggered choreography, and built-in easing interpolation.

Phase 1 — Narration Anchors:
  SceneTimeline now accepts a NarrationTimeline (or a path to narration_timeline.json)
  and exposes ``anchor(phrase, lead_sec)`` to convert spoken-word timestamps into
  exact frame numbers — eliminating all hardcoded ``T_X = int(2.5 * FPS)`` patterns.

  Usage::

      tl = SceneTimeline(fps=30)
      tl.load_narration("outputs/gridnum/q1/narration_timeline.json")

      T_HOOK   = tl.anchor("Welcome")          # frame of "Welcome" onset
      T_STAT   = tl.anchor("142,000", lead=12) # 12 frames before "142,000" is spoken
      T_OUTRO  = tl.anchor("Start your free")

  When no narration is loaded, ``anchor()`` raises a clear RuntimeError so the
  developer knows they forgot ``load_narration()``.
"""

from __future__ import annotations

import math
import os
from dataclasses import dataclass
from typing import TYPE_CHECKING, Dict, List, Optional, Union, Any, Sequence
from engine.utils import Easing, expose_opts_signature, extract_opts
from .cue_sheet import CueEvent, CueSheet

if TYPE_CHECKING:
    from engine.audio.narration_pipeline import NarrationTimeline

__all__ = ["ActionTrack", "CueEvent", "CueSheet", "ScheduledAnimation", "SceneTimeline", "stamp_reveal_start_time"]


def stamp_reveal_start_time(root: Any, start_sec: float, *, auto_enable: bool = False) -> None:
    """Recursively stamps ``_reveal_start_time`` on revealable MObjects while respecting ``_animate_locked``."""
    stack = [root]
    visited = set()
    while stack:
        obj = stack.pop()
        if obj is None or id(obj) in visited:
            continue
        visited.add(id(obj))
        if not getattr(obj, "_animate_locked", False):
            if getattr(obj, "_auto_animate", False):
                if getattr(obj, "_reveal_start_time", None) is None:
                    obj._reveal_start_time = float(start_sec)
            elif auto_enable and hasattr(obj, "_init_reveal_state"):
                obj._auto_animate = True
                obj._progress = 0.0
                obj._drawn_full = False
                if getattr(obj, "_reveal_start_time", None) is None:
                    obj._reveal_start_time = float(start_sec)
        for attr in ("children", "submobjects", "children_3d", "meshes"):
            nested = getattr(obj, attr, None)
            if nested:
                stack.extend(nested)
        single_mesh = getattr(obj, "mesh", None)
        if single_mesh is not None:
            stack.append(single_mesh)

_EASE_ALIASES = {
    "linear": Easing.linear,
    "none": Easing.linear,
    "easein": Easing.ease_in_quad,
    "easeinquad": Easing.ease_in_quad,
    "inquad": Easing.ease_in_quad,
    "easeout": Easing.ease_out_quad,
    "easeoutquad": Easing.ease_out_quad,
    "outquad": Easing.ease_out_quad,
    "easeinout": Easing.ease_in_out_quad,
    "easeinoutquad": Easing.ease_in_out_quad,
    "inoutquad": Easing.ease_in_out_quad,
    "easeincubic": Easing.ease_in_cubic,
    "incubic": Easing.ease_in_cubic,
    "easeoutcubic": Easing.ease_out_cubic,
    "outcubic": Easing.ease_out_cubic,
    "easeinoutcubic": Easing.ease_in_out_cubic,
    "inoutcubic": Easing.ease_in_out_cubic,
    "easeinquart": Easing.ease_in_quart,
    "easeoutquart": Easing.ease_out_quart,
    "easeinoutquart": Easing.ease_in_out_quart,
    "easeinquint": Easing.ease_in_quint,
    "easeoutquint": Easing.ease_out_quint,
    "easeinoutquint": Easing.ease_in_out_quint,
    "easeinexpo": Easing.ease_in_expo,
    "easeoutexpo": Easing.ease_out_expo,
    "easeinoutexpo": Easing.ease_in_out_expo,
    "easeincirc": Easing.ease_in_circ,
    "easeoutcirc": Easing.ease_out_circ,
    "easeinoutcirc": Easing.ease_in_out_circ,
    "snappy": Easing.snappy,
    "whip": Easing.whip,
    "dampedspring": Easing.damped_spring,
    "spring": Easing.ease_out_back,
    "easeoutback": Easing.ease_out_back,
    "overshoot": Easing.ease_out_back,
    "anticipate": Easing.ease_in_back,
    "easeinback": Easing.ease_in_back,
    "bounce": Easing.ease_out_bounce,
    "easeoutbounce": Easing.ease_out_bounce,
    "elastic": Easing.ease_out_elastic,
    "easeoutelastic": Easing.ease_out_elastic,
    "smoothstep": Easing.smooth_step,
    "smooth": Easing.smooth_step,
}


@dataclass
class ActionTrack:
    """Declarative named timeline act with start/end frame bounds and easing."""

    name: str
    start_frame: int
    duration_frames: int
    end_frame: int
    ease: str = "easeInOut"
    label: str = ""
    fps: int = 30

    @property
    def start_time(self) -> float:
        """Returns track start time in seconds using track ``fps``."""
        return self.start_frame / float(max(1, self.fps))

    @property
    def duration_seconds(self) -> float:
        """Returns track duration in seconds using track ``fps``."""
        return self.duration_frames / float(max(1, self.fps))

    @property
    def end_time(self) -> float:
        """Returns track end time in seconds using track ``fps``."""
        return self.end_frame / float(max(1, self.fps))


@dataclass
class ScheduledAnimation:
    """Runtime wrapper binding an animation object to a scheduled frame interval."""

    anim: Any
    start_frame: int
    duration_frames: int
    end_frame: int
    started: bool = False
    finished: bool = False


_SCHEDULE_OPT_DEFAULTS = {
    "track_name": None,
    "start_sec": None,
    "start_frame": None,
    "duration_sec": None,
    "duration_frames": None,
    "sfx": None,
    "event_type": None,
    "gain_db": None,
    "pan": 0.0,
}

_STAGGER_OPT_DEFAULTS = {
    "start_sec": None,
    "start_frame": None,
    "duration_per_item": None,
    "item_duration_sec": None,
    "stagger_delay": None,
    "delay_sec": None,
    "sfx": None,
    "event_type": None,
    "gain_db": None,
    "pan": 0.0,
}


class SceneTimeline:
    """
    Action-based timeline sequencer for GameScene animations.
    Allows authoring acts sequentially or scheduling parallel tracks and Animation objects.
    """

    def __init__(self, fps: int = 30):
        """Initializes an empty timeline sequencer at the given frame rate."""
        self.fps = max(1, int(fps))
        self.tracks: Dict[str, ActionTrack] = {}
        self.markers: Dict[str, int] = {}
        self.animations: List[ScheduledAnimation] = []
        self.cursor_frame: int = 0
        self.cut_markers: List[Tuple[int, str]] = []
        self.cue_sheet: CueSheet = CueSheet(fps=self.fps)
        self._narration: Optional["NarrationTimeline"] = None

    def _to_start_frame(self, val: Union[float, int]) -> int:
        """Converts float seconds or integer frames into a non-negative start frame index."""
        if isinstance(val, float):
            return max(0, int(round(val * self.fps)))
        return max(0, int(val))

    def _to_frames(self, val: Union[float, int]) -> int:
        """Converts float seconds or integer frames into a positive integer frame count."""
        if isinstance(val, float):
            return max(1, int(round(val * self.fps)))
        return max(1, int(val))

    def _resolve_ease(self, ease_name: str, t: float) -> float:
        """Resolves easing name to function and evaluates at progress t in [0, 1]."""
        norm_name = ease_name.lower().replace("_", "").replace("-", "")
        fn = _EASE_ALIASES.get(norm_name)
        if fn is not None:
            return fn(t)
        return Easing.get(ease_name)(t)

    # ── Action Scheduling ──────────────────────────────────────────────────────

    def add_action(
        self,
        name: str,
        duration: Union[float, int],
        ease: str = "easeInOut",
        label: str = "",
        sfx: Optional[str] = None,
        event_type: Optional[str] = None,
        gain_db: Optional[float] = None,
        pan: float = 0.0,
    ) -> ActionTrack:
        """
        Appends an act sequentially at the current cursor position.
        Automatically advances the timeline cursor to the end of this act.
        """
        dur_f = self._to_frames(duration)
        start_f = self.cursor_frame
        end_f = start_f + dur_f

        track = ActionTrack(
            name=name,
            start_frame=start_f,
            duration_frames=dur_f,
            end_frame=end_f,
            ease=ease,
            label=label or name,
            fps=self.fps,
        )
        self.tracks[name] = track
        self.cursor_frame = end_f
        if sfx is not None or event_type is not None:
            self.cue_sheet.add(
                start_f, event_type or "action", cue=sfx, source=name,
                label=label or name, gain_db=gain_db, pan=pan, duration_frames=dur_f,
            )
        return track

    def schedule(
        self,
        name: Optional[str] = None,
        start: Optional[Union[float, int]] = None,
        duration: Optional[Union[float, int]] = None,
        ease: str = "easeInOut",
        label: str = "",
        **kwargs,
    ) -> ActionTrack:
        """
        Schedules a parallel track at an explicit start time or frame.
        Does not advance the sequential cursor.
        """
        o = extract_opts(kwargs, _SCHEDULE_OPT_DEFAULTS, "SceneTimeline.schedule")
        name = name or o["track_name"] or "unnamed_track"
        if start is None:
            start = o["start_sec"] if o["start_sec"] is not None else (o["start_frame"] if o["start_frame"] is not None else 0.0)
        if duration is None:
            duration = o["duration_sec"] if o["duration_sec"] is not None else (o["duration_frames"] if o["duration_frames"] is not None else 1.0)

        start_f = self._to_start_frame(start)
        dur_f = self._to_frames(duration)
        end_f = start_f + dur_f

        track = ActionTrack(
            name=name,
            start_frame=start_f,
            duration_frames=dur_f,
            end_frame=end_f,
            ease=ease,
            label=label or name,
            fps=self.fps,
        )
        self.tracks[name] = track
        if o["sfx"] is not None or o["event_type"] is not None:
            self.cue_sheet.add(
                start_f, o["event_type"] or "action", cue=o["sfx"], source=name,
                label=label or name, gain_db=o["gain_db"], pan=float(o["pan"]), duration_frames=dur_f,
            )
        return track

    expose_opts_signature(schedule, _SCHEDULE_OPT_DEFAULTS)

    def stagger(
        self,
        name_prefix: Union[str, Sequence[str]],
        count: Optional[int] = None,
        start: Optional[Union[float, int]] = None,
        item_duration: Optional[Union[float, int]] = None,
        delay: Optional[Union[float, int]] = None,
        ease: str = "easeInOut",
        **kwargs,
    ) -> List[ActionTrack]:
        """
        Schedules a staggered cascade of sub-actions (e.g. cascading cards or list items).
        Creates tracks '{name_prefix}_{0}', '{name_prefix}_{1}', ..., with 'delay' between start times,
        or iterates through an explicit list of track names.
        """
        o = extract_opts(kwargs, _STAGGER_OPT_DEFAULTS, "SceneTimeline.stagger")
        if start is None:
            start = o["start_sec"] if o["start_sec"] is not None else (o["start_frame"] if o["start_frame"] is not None else 0.0)
        if item_duration is None:
            item_duration = o["duration_per_item"] if o["duration_per_item"] is not None else (o["item_duration_sec"] if o["item_duration_sec"] is not None else 1.0)
        if delay is None:
            delay = o["stagger_delay"] if o["stagger_delay"] is not None else (o["delay_sec"] if o["delay_sec"] is not None else 0.1)

        base_start_f = self._to_start_frame(start)
        dur_f = self._to_frames(item_duration)
        delay_f = self._to_frames(delay)

        tracks = []
        if isinstance(name_prefix, (list, tuple)):
            items = list(name_prefix)
            for i, item_name in enumerate(items):
                item_start = base_start_f + i * delay_f
                track = self.schedule(
                    name=item_name,
                    start=item_start,
                    duration=dur_f,
                    ease=ease,
                    label=item_name,
                    sfx=o["sfx"],
                    event_type=o["event_type"],
                    gain_db=o["gain_db"],
                    pan=o["pan"],
                )
                tracks.append(track)
        else:
            n = count if count is not None else 1
            for i in range(n):
                item_name = f"{name_prefix}_{i}"
                item_start = base_start_f + i * delay_f
                track = self.schedule(
                    name=item_name,
                    start=item_start,
                    duration=dur_f,
                    ease=ease,
                    label=f"{name_prefix} #{i+1}",
                    sfx=o["sfx"],
                    event_type=o["event_type"],
                    gain_db=o["gain_db"],
                    pan=o["pan"],
                )
                tracks.append(track)
        return tracks

    expose_opts_signature(stagger, _STAGGER_OPT_DEFAULTS)

    def add_marker(self, name: str, time_or_frame: Optional[Union[float, int]] = None) -> int:
        """Bookmarks a specific milestone / chapter timestamp."""
        if time_or_frame is None:
            f = self.cursor_frame
        elif isinstance(time_or_frame, float):
            f = int(round(time_or_frame * self.fps))
        else:
            f = int(time_or_frame)
        self.markers[name] = f
        return f

    # ── Evaluation Queries ─────────────────────────────────────────────────────

    def raw_progress(self, name: str, frame: int) -> float:
        """Returns linear normalized progress [0.0, 1.0] for the given track."""
        track = self.tracks.get(name)
        if not track:
            return 0.0
        if frame <= track.start_frame:
            return 0.0
        if frame >= track.end_frame:
            return 1.0
        return (frame - track.start_frame) / float(track.duration_frames)

    def progress(self, name: str, frame: int) -> float:
        """Returns normalized progress [0.0, 1.0] with the track's easing applied."""
        track = self.tracks.get(name)
        if not track:
            return 0.0
        t_raw = self.raw_progress(name, frame)
        if t_raw <= 0.0:
            return 0.0
        if t_raw >= 1.0:
            return 1.0
        return self._resolve_ease(track.ease, t_raw)

    def is_active(self, name: str, frame: int) -> bool:
        """Returns True if the current frame lies strictly within the track's duration."""
        track = self.tracks.get(name)
        if not track:
            return False
        return track.start_frame <= frame < track.end_frame

    def is_started(self, name: str, frame: int) -> bool:
        """Returns True if the track has started (frame >= start_frame)."""
        track = self.tracks.get(name)
        if not track:
            return False
        return frame >= track.start_frame

    def is_finished(self, name: str, frame: int) -> bool:
        """Returns True if the track has finished (frame >= end_frame)."""
        track = self.tracks.get(name)
        if not track:
            return False
        return frame >= track.end_frame

    def interpolate(
        self,
        name: str,
        start_val: float,
        end_val: float,
        frame: int,
        ease: Optional[str] = None,
    ) -> float:
        """
        Interpolates between start_val and end_val based on the track's progress.
        If 'ease' is specified, overrides the track's default easing.
        """
        if ease:
            raw = self.raw_progress(name, frame)
            p = self._resolve_ease(ease, raw)
        else:
            p = self.progress(name, frame)
        return start_val + (end_val - start_val) * p

    def stagger_progress(self, name_prefix: str, index: int, frame: int) -> float:
        """Returns eased progress for an item in a staggered sequence."""
        return self.progress(f"{name_prefix}_{index}", frame)

    def current_action(self, frame: int) -> Optional[str]:
        """Returns the name of the currently active action track."""
        for name, track in self.tracks.items():
            if track.start_frame <= frame < track.end_frame:
                return name
        return None

    def active_actions(self, frame: int) -> List[str]:
        """Returns all action tracks active at the current frame."""
        return [
            name for name, track in self.tracks.items()
            if track.start_frame <= frame < track.end_frame
        ]

    def add_animation(
        self,
        anim: Any,
        start: Optional[Union[float, int]] = None,
        duration: Optional[Union[float, int]] = None,
        advance_cursor: bool = False,
    ) -> ScheduledAnimation:
        """
        Schedules an Animation instance (e.g. Rotate3D, Move3D, OrbitCamera3D) on this timeline.
        """
        if start is None:
            start_f = self.cursor_frame
        elif isinstance(start, float):
            start_f = max(0, int(round(start * self.fps)))
        else:
            start_f = max(0, int(start))

        dur_val = duration if duration is not None else float(getattr(anim, "duration", 1.0))
        dur_f = self._to_frames(dur_val)
        end_f = start_f + dur_f
        sa = ScheduledAnimation(
            anim=anim,
            start_frame=start_f,
            duration_frames=dur_f,
            end_frame=end_f,
        )
        target = getattr(anim, "target", None)
        if target is not None:
            stamp_reveal_start_time(target, float(start_f) / float(max(1, self.fps)))
        self.animations.append(sa)
        if advance_cursor:
            self.cursor_frame = max(self.cursor_frame, end_f)
        return sa

    def play(
        self,
        *anims: Any,
        start: Optional[Union[float, int]] = None,
        duration: Optional[Union[float, int]] = None,
    ) -> "SceneTimeline":
        """
        Plays one or more Animation instances concurrently starting at `start` (or cursor_frame)
        and advances the timeline cursor past the longest animation.
        """
        base_start = (
            self.cursor_frame if start is None
            else (max(0, int(round(start * self.fps))) if isinstance(start, float) else max(0, int(start)))
        )
        max_end = base_start
        for anim in anims:
            sa = self.add_animation(anim, start=base_start, duration=duration, advance_cursor=False)
            max_end = max(max_end, sa.end_frame)
        self.cursor_frame = max(self.cursor_frame, max_end)
        return self

    def _step_scheduled_animation(self, sa: ScheduledAnimation, f_val: float) -> None:
        """Advances or completes a single ScheduledAnimation at fractional frame f_val."""
        if not sa.started:
            if hasattr(sa.anim, "start"):
                sa.anim.start()
            sa.started = True
        if f_val >= sa.end_frame:
            if not sa.finished:
                if hasattr(sa.anim, "finish"):
                    sa.anim.finish()
                elif hasattr(sa.anim, "interpolate"):
                    sa.anim.interpolate(1.0)
                sa.finished = True
            return
        sa.finished = False
        t = (f_val - sa.start_frame) / float(max(1, sa.duration_frames))
        if hasattr(sa.anim, "interpolate"):
            sa.anim.interpolate(max(0.0, min(1.0, t)))

    def update_animations(self, frame: Union[int, float]) -> None:
        """
        Evaluates all scheduled Animation objects at the current frame/subframe timestamp.
        Supports both forward playback and backward timeline scrubbing safely.
        """
        f_val = float(frame)

        # Unwind animations in reverse chronological order if scrubbing backward before start
        for sa in reversed(self.animations):
            if f_val < sa.start_frame and sa.started:
                if hasattr(sa.anim, "interpolate"):
                    sa.anim.interpolate(0.0)
                sa.started = False
                sa.finished = False

        for sa in self.animations:
            if f_val >= sa.start_frame:
                self._step_scheduled_animation(sa, f_val)

    # ── Narration Anchor System (Phase 1) ─────────────────────────────────────

    def load_narration(
        self,
        source: "Union[str, os.PathLike, NarrationTimeline]",
    ) -> "SceneTimeline":
        """
        Attach a NarrationTimeline to this SceneTimeline so that ``anchor()``
        can convert spoken-word timestamps into exact frame numbers.

        Args:
            source: Either a path to ``narration_timeline.json`` or a
                    ``NarrationTimeline`` instance already in memory.

        Returns:
            self — allows chaining: ``tl = SceneTimeline(fps=30).load_narration(...)``

        Raises:
            FileNotFoundError: If a path is given and the file does not exist.
        """
        from engine.audio.narration_pipeline import NarrationTimeline as _NT
        if isinstance(source, _NT):
            self._narration: Optional[_NT] = source
        else:
            path = str(source)
            if not os.path.exists(path):
                raise FileNotFoundError(
                    f"narration_timeline.json not found: {path}\n"
                    "Run NarrationPipeline.run() first to synthesize audio and alignment."
                )
            self._narration = _NT.load(path)
        return self

    def anchor(
        self,
        phrase: str,
        lead_sec: float = 0.08,
        lead: int = 0,
        fallback_frame: Optional[int] = None,
        after_sec: float = 0.0,
    ) -> int:
        """
        Return the frame number at which the first word matching ``phrase``
        begins in the narration audio, offset back by ``lead_sec`` seconds
        (default 80 ms perceptual lead) or ``lead`` frames of anticipation.
        """
        if not hasattr(self, "_narration") or self._narration is None:
            raise RuntimeError(
                "SceneTimeline.anchor() called without a narration. "
                "Call tl.load_narration('path/to/narration_timeline.json') first."
            )

        onset_sec = self._narration.find_phrase_onset(phrase, after_sec=after_sec)

        if onset_sec is None:
            if fallback_frame is not None:
                return max(0, int(fallback_frame))
            raise LookupError(
                f"SceneTimeline.anchor(): phrase not found in narration -> {phrase!r}\n"
                "Check the word exists in narration_timeline.json or use fallback_frame=."
            )

        total_lead_frames = (
            int(round(lead_sec * self.fps)) + int(lead)
        )
        frame = max(0, int(round(onset_sec * self.fps)) - total_lead_frames)
        return frame

    def anchor_phrase_span(
        self,
        phrase: str,
        lead_sec: float = 0.08,
        pad_after_sec: float = 0.0,
        after_sec: float = 0.0,
    ) -> Tuple[int, int]:
        """Returns ``(start_frame, duration_frames)`` locked to ``phrase`` with anticipation lead."""
        if self._narration is None:
            raise RuntimeError("SceneTimeline.anchor_phrase_span() called without a narration.")
        span = self._narration.find_phrase_span(phrase, after_sec=after_sec)
        if span is None:
            raise LookupError(f"SceneTimeline.anchor_phrase_span(): phrase not found -> {phrase!r}")
        start_s, end_s = span
        start_f = max(0, int(round((start_s - float(lead_sec)) * self.fps)))
        end_f = max(start_f + 1, int(round((end_s + float(pad_after_sec)) * self.fps)))
        return start_f, end_f - start_f

    def schedule_on_phrase(
        self,
        name: str,
        phrase: str,
        *,
        end_phrase: Optional[str] = None,
        duration: Optional[Union[float, int]] = None,
        lead_sec: float = 0.08,
        pad_after_sec: float = 0.0,
        after_sec: float = 0.0,
        ease: str = "easeInOut",
        label: str = "",
        fallback_start: Optional[Union[float, int]] = None,
        sfx: Optional[str] = None,
        event_type: Optional[str] = None,
        gain_db: Optional[float] = None,
        pan: float = 0.0,
    ) -> ActionTrack:
        """Schedules an ``ActionTrack`` locked directly to narration phrase timestamps.

        When ``end_phrase`` and ``duration`` are omitted, spans the matched ``phrase`` interval
        from ``onset - lead_sec`` through ``end + pad_after_sec``.
        """
        if self._narration is not None:
            span = self._narration.find_phrase_span(phrase, after_sec=after_sec)
        else:
            span = None

        if span is None:
            if fallback_start is None:
                raise LookupError(f"SceneTimeline.schedule_on_phrase(): phrase not found -> {phrase!r}")
            start_f = self._to_start_frame(fallback_start)
            dur_f = self._to_frames(duration if duration is not None else 1.0)
        else:
            start_s, end_s = span
            start_f = max(0, int(round((start_s - float(lead_sec)) * self.fps)))
            if duration is not None:
                dur_f = self._to_frames(duration)
            elif end_phrase is not None and self._narration is not None:
                end_span = self._narration.find_phrase_span(end_phrase, after_sec=start_s)
                if end_span is None:
                    raise LookupError(f"SceneTimeline.schedule_on_phrase(): end_phrase not found -> {end_phrase!r}")
                end_f = max(start_f + 1, int(round((end_span[1] + float(pad_after_sec)) * self.fps)))
                dur_f = end_f - start_f
            else:
                end_f = max(start_f + 1, int(round((end_s + float(pad_after_sec)) * self.fps)))
                dur_f = end_f - start_f

        return self.schedule(
            name=name, start=start_f, duration=dur_f, ease=ease, label=label,
            sfx=sfx, event_type=event_type, gain_db=gain_db, pan=pan,
        )

    def silence_gaps(self, min_gap_sec: float = 0.35) -> List[Tuple[int, int]]:
        """Returns ``[(start_frame, end_frame), ...]`` for narrator silence gaps >= ``min_gap_sec``."""
        if self._narration is None:
            return []
        out: List[Tuple[int, int]] = []
        for g in self._narration.silence_gaps:
            if g.duration() >= float(min_gap_sec):
                out.append((max(0, int(round(g.start * self.fps))), max(0, int(round(g.end * self.fps)))))
        return out

    def is_in_silence_gap(self, frame: Union[int, float], min_gap_sec: float = 0.35) -> bool:
        """Returns True when ``frame`` falls inside a narrator silence gap >= ``min_gap_sec``."""
        t_s = float(frame) / float(self.fps)
        if self._narration is None:
            return False
        return any(g.duration() >= float(min_gap_sec) and g.start <= t_s <= g.end for g in self._narration.silence_gaps)

    def silence_gap_envelope(
        self,
        frame: Union[int, float],
        min_gap_sec: float = 0.35,
        attack_sec: float = 0.25,
        release_sec: float = 0.20,
    ) -> float:
        """Returns smooth raised-cosine pause weight in ``[0.0, 1.0]`` during silence gaps."""
        if self._narration is None:
            return 0.0
        t_s = float(frame) / float(self.fps)
        att = max(1e-3, float(attack_sec))
        rel = max(1e-3, float(release_sec))
        best = 0.0
        for g in self._narration.silence_gaps:
            if g.duration() < float(min_gap_sec):
                continue
            if g.start <= t_s <= g.end:
                w_in = min(1.0, (t_s - g.start) / min(att, g.duration() * 0.45))
                w_out = min(1.0, (g.end - t_s) / min(rel, g.duration() * 0.45))
                u = min(w_in, w_out)
                best = max(best, 0.5 * (1.0 - math.cos(math.pi * u)))
        return best

    def register_cut(self, frame_or_time: Union[float, int], label: str = "cut") -> int:
        """Registers a scene cut or transition frame for pacing validation."""
        f = self._to_start_frame(frame_or_time)
        self.cut_markers.append((f, str(label)))
        return f

    def micro_motion_state(
        self,
        frame_or_time: Union[int, float],
        min_gap_sec: float = 0.35,
        analyzer: Any = None,
    ) -> Dict[str, Any]:
        """Returns deterministic pause, idle-pulse, camera-drift, and vocal-stress gains for ``frame_or_time``."""
        f = self._to_start_frame(frame_or_time) if isinstance(frame_or_time, float) else max(0, int(frame_or_time))
        t_s = float(f) / float(self.fps)
        pause_env = self.silence_gap_envelope(f, min_gap_sec=min_gap_sec)
        in_pause = self.is_in_silence_gap(f, min_gap_sec=min_gap_sec)
        idle_pulse = 0.5 + 0.5 * math.sin(t_s * (2.2 + 0.8 * pause_env))
        vocal_energy = float(analyzer.get_rms(t_s)) if analyzer is not None and hasattr(analyzer, "get_rms") else (0.08 if in_pause else 0.55)
        vocal_stress = float(analyzer.get_vocal_stress(t_s)) if analyzer is not None and hasattr(analyzer, "get_vocal_stress") else 0.0
        return {
            "frame": f,
            "time_s": round(t_s, 4),
            "in_pause": in_pause,
            "pause_envelope": round(pause_env, 4),
            "drift_scale": round(1.0 + 0.75 * pause_env, 4),
            "idle_pulse": round(idle_pulse, 4),
            "vocal_energy": round(vocal_energy, 4),
            "vocal_stress": round(vocal_stress, 4),
        }

    def log_cue(
        self,
        frame_or_time: Union[float, int],
        event_type: str,
        cue: Optional[str] = None,
        *,
        source: str = "",
        label: str = "",
        gain_db: Optional[float] = None,
        pan: float = 0.0,
        intensity: float = 1.0,
        duration: Union[float, int] = 1,
    ) -> CueEvent:
        """Logs a deterministic sound-design cue at ``frame_or_time`` into ``self.cue_sheet``."""
        f = self._to_start_frame(frame_or_time)
        dur_f = self._to_frames(duration) if isinstance(duration, float) or int(duration) > 1 else 1
        return self.cue_sheet.add(
            f, event_type, cue=cue, source=source, label=label,
            gain_db=gain_db, pan=pan, intensity=intensity, duration_frames=dur_f,
        )

    def log_spark_reveal(
        self,
        name: str,
        frame_or_time: Union[float, int],
        duration: Union[float, int] = 1.0,
        label: str = "",
    ) -> CueEvent:
        """Logs a formula/document spark-reveal cue at ``frame_or_time``."""
        return self.log_cue(frame_or_time, "spark_reveal", source=name, label=label or name, duration=duration)

    def log_popup(
        self,
        name: str,
        frame_or_time: Union[float, int],
        event_type: str = "popup",
        label: str = "",
    ) -> CueEvent:
        """Logs a UI popup or callout card reveal cue at ``frame_or_time``."""
        return self.log_cue(frame_or_time, event_type, source=name, label=label or name)

    def log_transition(
        self,
        transition_or_name: Any,
        frame_or_time: Union[float, int],
        duration: Union[float, int] = 15,
        label: str = "",
    ) -> CueEvent:
        """Logs a camera/scene transition cue and registers its cut frame for pacing validation."""
        f = self._to_start_frame(frame_or_time)
        lbl = label or (type(transition_or_name).__name__ if not isinstance(transition_or_name, str) else transition_or_name)
        self.register_cut(f, lbl)
        if hasattr(transition_or_name, "to_cue_dict"):
            d = transition_or_name.to_cue_dict(f, fps=self.fps, label=lbl)
            return self.cue_sheet.add(
                frame=d["frame"],
                event_type=d["event_type"],
                cue=d.get("cue"),
                source=d.get("source", ""),
                label=d.get("label", lbl),
                gain_db=d.get("gain_db"),
                pan=float(d.get("pan", 0.0)),
                intensity=float(d.get("intensity", 1.0)),
                duration_frames=int(d.get("duration_frames", 1)),
            )
        name_l = str(transition_or_name).lower().replace("-", "_")
        ev_type = "camera_transition"
        if "whip" in name_l or "swish" in name_l:
            ev_type = "transition_whip"
        elif "zoom" in name_l or "portal" in name_l:
            ev_type = "transition_zoom"
        elif "glitch" in name_l or "strobe" in name_l:
            ev_type = "transition_glitch"
        elif "slide" in name_l or "push" in name_l:
            ev_type = "transition_slide"
        elif "fade" in name_l or "dissolve" in name_l or "dip" in name_l:
            ev_type = "transition_fade"
        return self.log_cue(f, ev_type, source=lbl, label=lbl, duration=duration)

    def ingest_physics_events(self, *physics_objs: Any) -> int:
        """Ingests deterministic bounce/swing/burst cues from baked physics solvers."""
        count = 0
        for obj in physics_objs:
            if hasattr(obj, "cue_events"):
                evs = obj.cue_events(fps=self.fps)
                self.cue_sheet.extend(evs)
                count += len(evs)
        return count

    def export_cue_sheet(
        self,
        path: Optional[Union[str, os.PathLike]] = None,
        fmt: str = "auto",
        title: Optional[str] = None,
    ) -> CueSheet:
        """Optionally writes ``self.cue_sheet`` to JSON/EDL and returns it."""
        if title:
            self.cue_sheet.title = str(title)
        if path is not None:
            self.cue_sheet.save(path, fmt=fmt)
        return self.cue_sheet

    def validate_pacing(self, min_cue_spacing_sec: float = 0.12) -> Dict[str, Any]:
        """Validates timeline cuts against spoken phrase boundaries and dense cue clustering."""
        mid_phrase_cuts: List[Dict[str, Any]] = []
        dense_clusters: List[Dict[str, Any]] = []
        overhangs: List[str] = []

        if self._narration is not None:
            windows = self._narration.phrase_windows()
            margin = 0.04
            for cut_f, cut_lbl in self.cut_markers:
                cut_s = float(cut_f) / float(self.fps)
                for p_txt, ps, pe in windows:
                    if (ps + margin) < cut_s < (pe - margin):
                        mid_phrase_cuts.append({
                            "frame": cut_f,
                            "time_s": round(cut_s, 3),
                            "label": cut_lbl,
                            "phrase": p_txt,
                        })
            nar_end_f = self.narration_duration_frames()
            if nar_end_f > 0:
                for name, trk in self.tracks.items():
                    if trk.end_frame > nar_end_f + int(round(0.25 * self.fps)):
                        overhangs.append(name)

        min_frames = max(1, int(round(float(min_cue_spacing_sec) * self.fps)))
        sorted_tracks = sorted(self.tracks.values(), key=lambda t: t.start_frame)
        for idx in range(len(sorted_tracks) - 1):
            a, b = sorted_tracks[idx], sorted_tracks[idx + 1]
            delta = b.start_frame - a.start_frame
            if 0 <= delta < min_frames:
                dense_clusters.append({
                    "tracks": (a.name, b.name),
                    "delta_frames": delta,
                    "delta_sec": round(delta / float(self.fps), 3),
                })

        return {
            "ok": not mid_phrase_cuts and not overhangs,
            "mid_phrase_cuts": mid_phrase_cuts,
            "dense_clusters": dense_clusters,
            "overhangs": overhangs,
        }

    def anchor_end(self, phrase: str, fallback_frame: Optional[int] = None) -> int:
        """
        Return the frame number at which the first word matching ``phrase``
        ENDS — useful for scheduling something immediately after a word lands.
        """
        if not hasattr(self, "_narration") or self._narration is None:
            raise RuntimeError(
                "SceneTimeline.anchor_end() called without a narration. "
                "Call tl.load_narration(...) first."
            )
        entry = self._narration.find_word(phrase)
        if entry is None:
            if fallback_frame is not None:
                return max(0, int(fallback_frame))
            raise LookupError(f"SceneTimeline.anchor_end(): word not found → {phrase!r}")
        return max(0, int(round(entry.end * self.fps)))

    def narration_duration_frames(self) -> int:
        """Return total narration duration in frames (0 if no narration loaded)."""
        if not hasattr(self, "_narration") or self._narration is None:
            return 0
        return max(0, int(math.ceil(self._narration.total_duration() * self.fps)))

    @property
    def total_frames(self) -> int:
        """Total frame span required to play all scheduled actions and animations."""
        max_end = self.cursor_frame
        if self.tracks:
            max_end = max(max_end, max(t.end_frame for t in self.tracks.values()))
        if self.animations:
            max_end = max(max_end, max(a.end_frame for a in self.animations))
        return max_end

    @property
    def total_seconds(self) -> float:
        """Total duration in seconds."""
        return self.total_frames / float(self.fps)

