"""Deterministic sound-design cue sheet builder with JSON and CMX 3600 EDL export."""

from __future__ import annotations

import json
import os
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple, Union

__all__ = [
    "CueEvent",
    "CueSheet",
    "DEFAULT_EVENT_SFX_MAP",
    "emit_runtime_cue",
    "resolve_default_sfx",
]

DEFAULT_EVENT_SFX_MAP: Dict[str, Tuple[str, float]] = {
    "spark_reveal": ("data_reveal", -12.0),
    "token_reveal": ("counter_tick", -15.0),
    "popup": ("card_pop", -10.0),
    "definition_box": ("data_reveal", -11.0),
    "camera_transition": ("whoosh_soft", -13.0),
    "transition_whip": ("whoosh_soft", -12.0),
    "transition_zoom": ("logo_land", -10.0),
    "transition_glitch": ("ui_click", -12.0),
    "transition_slide": ("whoosh_soft", -14.0),
    "transition_fade": ("whoosh_soft", -16.0),
    "physics_collision": ("card_pop", -11.0),
    "physics_swing": ("whoosh_soft", -16.0),
    "physics_burst": ("logo_land", -9.0),
    "action": ("ui_click", -14.0),
}


def resolve_default_sfx(event_type: str, cue: Optional[str] = None, gain_db: Optional[float] = None) -> Tuple[str, float]:
    """Resolves a semantic ``event_type`` into ``(sfx_cue_name, default_gain_db)``."""
    mapped_cue, mapped_gain = DEFAULT_EVENT_SFX_MAP.get(str(event_type), ("ui_click", -12.0))
    return (str(cue) if cue else mapped_cue, float(gain_db) if gain_db is not None else mapped_gain)


def _frames_to_smpte(frame: int, fps: int) -> str:
    """Formats a non-negative frame index as CMX 3600 SMPTE ``HH:MM:SS:FF``."""
    fps_i = max(1, int(round(fps)))
    f = max(0, int(frame))
    ff = f % fps_i
    total_sec = f // fps_i
    ss = total_sec % 60
    mm = (total_sec // 60) % 60
    hh = total_sec // 3600
    return f"{hh:02d}:{mm:02d}:{ss:02d}:{ff:02d}"


@dataclass(frozen=True)
class CueEvent:
    """Single deterministic sound-design cue logged at an exact frame and timestamp."""

    frame: int
    time_s: float
    event_type: str
    cue: str
    source: str = ""
    label: str = ""
    gain_db: float = -10.0
    pan: float = 0.0
    intensity: float = 1.0
    duration_frames: int = 1
    clip_start_s: float = 0.0
    duration_s: Optional[float] = None
    fade_in_s: float = 0.0
    fade_out_s: float = 0.0


class CueSheet:
    """Deduplicated, deterministic collection of sound-design cues exportable to JSON/EDL."""

    def __init__(self, fps: int = 30, title: str = "SCENE_CUES") -> None:
        self.fps = max(1, int(fps))
        self.title = str(title)
        self._events: Dict[Tuple[int, str, str, str], CueEvent] = {}

    def __len__(self) -> int:
        return len(self._events)

    def clear(self) -> "CueSheet":
        """Removes all logged cues."""
        self._events.clear()
        return self

    def add(
        self,
        frame: int,
        event_type: str,
        cue: Optional[str] = None,
        *,
        source: str = "",
        label: str = "",
        gain_db: Optional[float] = None,
        pan: float = 0.0,
        intensity: float = 1.0,
        duration_frames: int = 1,
        clip_start_s: float = 0.0,
        duration_s: Optional[float] = None,
        fade_in_s: float = 0.0,
        fade_out_s: float = 0.0,
    ) -> CueEvent:
        """Logs (or deduplicates by ``(frame, event_type, source, label)``) a single cue event."""
        f_idx = max(0, int(frame))
        eff_cue, eff_gain = resolve_default_sfx(event_type, cue=cue, gain_db=gain_db)
        ev = CueEvent(
            frame=f_idx,
            time_s=round(f_idx / float(self.fps), 4),
            event_type=str(event_type),
            cue=eff_cue,
            source=str(source),
            label=str(label),
            gain_db=round(eff_gain, 2),
            pan=max(-1.0, min(1.0, float(pan))),
            intensity=max(0.0, float(intensity)),
            duration_frames=max(1, int(duration_frames)),
            clip_start_s=max(0.0, float(clip_start_s)),
            duration_s=None if duration_s is None else max(0.0, float(duration_s)),
            fade_in_s=max(0.0, float(fade_in_s)),
            fade_out_s=max(0.0, float(fade_out_s)),
        )
        key = (ev.frame, ev.event_type, ev.source, ev.label)
        self._events[key] = ev
        return ev

    def extend(self, events: Iterable[Union[CueEvent, Dict[str, Any]]]) -> "CueSheet":
        """Merges an iterable of ``CueEvent`` or event dicts into this cue sheet."""
        for item in events:
            if isinstance(item, CueEvent):
                self.add(
                    frame=item.frame, event_type=item.event_type, cue=item.cue,
                    source=item.source, label=item.label, gain_db=item.gain_db,
                    pan=item.pan, intensity=item.intensity, duration_frames=item.duration_frames,
                    clip_start_s=item.clip_start_s, duration_s=item.duration_s,
                    fade_in_s=item.fade_in_s, fade_out_s=item.fade_out_s,
                )
            elif isinstance(item, dict):
                f_val = int(item["frame"]) if "frame" in item else max(0, int(round(float(item.get("time_s", 0.0)) * self.fps)))
                self.add(
                    frame=f_val,
                    event_type=str(item.get("event_type", item.get("cue", "action"))),
                    cue=item.get("cue"),
                    source=str(item.get("source", "")),
                    label=str(item.get("label", item.get("reason", ""))),
                    gain_db=item.get("gain_db"),
                    pan=float(item.get("pan", 0.0)),
                    intensity=float(item.get("intensity", 1.0)),
                    duration_frames=int(item.get("duration_frames", 1)),
                    clip_start_s=float(item.get("clip_start_s", 0.0)),
                    duration_s=item.get("duration_s"),
                    fade_in_s=float(item.get("fade_in_s", 0.0)),
                    fade_out_s=float(item.get("fade_out_s", 0.0)),
                )
        return self

    def events(self, event_type: Optional[str] = None, source: Optional[str] = None) -> List[CueEvent]:
        """Returns chronologically sorted cues optionally filtered by ``event_type`` or ``source``."""
        items = sorted(self._events.values(), key=lambda e: (e.frame, e.event_type, e.source, e.label))
        if event_type is not None:
            items = [e for e in items if e.event_type == event_type]
        if source is not None:
            items = [e for e in items if e.source == source]
        return items

    def to_sfx_events(self) -> List[Any]:
        """Converts all logged cues into ``SFXCueEvent`` objects for ``SoundDirector``."""
        from engine.audio.sound_director import SFXCueEvent

        return [
            SFXCueEvent(
                cue=e.cue,
                time_s=e.time_s,
                gain_db=e.gain_db,
                pan=e.pan,
                reason=e.label or f"{e.event_type}:{e.source}".strip(":"),
                clip_start_s=e.clip_start_s,
                duration_s=e.duration_s,
                fade_in_s=e.fade_in_s,
                fade_out_s=e.fade_out_s,
            )
            for e in self.events()
        ]

    def to_dict(self) -> Dict[str, Any]:
        """Serializes cue sheet metadata and events into a JSON-compatible dict."""
        evs = self.events()
        return {
            "version": 1,
            "title": self.title,
            "fps": self.fps,
            "event_count": len(evs),
            "events": [asdict(e) for e in evs],
        }

    def to_json(self, indent: int = 2) -> str:
        """Serializes the cue sheet to formatted JSON."""
        return json.dumps(self.to_dict(), indent=indent)

    def to_edl(self, title: Optional[str] = None) -> str:
        """Formats the cue sheet as a standard CMX 3600 EDL audio decision list."""
        edl_title = (title or self.title or "SCENE_CUES").upper()[:70]
        lines = [f"TITLE: {edl_title}", "FCM: NON-DROP FRAME", ""]
        for idx, ev in enumerate(self.events(), start=1):
            rec_in = _frames_to_smpte(ev.frame, self.fps)
            rec_out = _frames_to_smpte(ev.frame + max(1, ev.duration_frames), self.fps)
            src_in = _frames_to_smpte(0, self.fps)
            src_out = _frames_to_smpte(max(1, ev.duration_frames), self.fps)
            reel = (ev.cue or "AX")[:8].upper().ljust(8)
            lines.append(f"{idx:03d}  {reel} A     C        {src_in} {src_out} {rec_in} {rec_out}")
            meta = f"{ev.event_type} | cue={ev.cue} | gain={ev.gain_db}dB"
            if ev.source:
                meta += f" | src={ev.source}"
            if ev.label:
                meta += f" | {ev.label}"
            lines.append(f"* FROM CLIP NAME: {ev.cue.upper()}")
            lines.append(f"* COMMENT: {meta}")
        return "\n".join(lines) + "\n"

    def save(self, path: Union[str, os.PathLike], fmt: str = "auto") -> Path:
        """Writes the cue sheet to disk as ``json`` or ``edl``."""
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        resolved = str(fmt).lower()
        if resolved == "auto":
            resolved = "edl" if p.suffix.lower() == ".edl" else "json"
        content = self.to_edl() if resolved == "edl" else self.to_json()
        p.write_text(content, encoding="utf-8")
        return p


def emit_runtime_cue(
    target: Any,
    frame: int,
    event_type: str,
    cue: Optional[str] = None,
    *,
    source: str = "",
    label: str = "",
    gain_db: Optional[float] = None,
    pan: float = 0.0,
    intensity: float = 1.0,
    duration_frames: int = 1,
) -> Optional[CueEvent]:
    """Logs a cue cleanly onto a ``CueSheet``, ``SceneTimeline``, or ``GameScene``."""
    if target is None:
        return None
    if isinstance(target, CueSheet):
        return target.add(
            frame, event_type, cue=cue, source=source, label=label,
            gain_db=gain_db, pan=pan, intensity=intensity, duration_frames=duration_frames,
        )
    if hasattr(target, "cue_sheet") and isinstance(target.cue_sheet, CueSheet):
        return target.cue_sheet.add(
            frame, event_type, cue=cue, source=source, label=label,
            gain_db=gain_db, pan=pan, intensity=intensity, duration_frames=duration_frames,
        )
    if hasattr(target, "timeline") and hasattr(target.timeline, "cue_sheet"):
        return target.timeline.cue_sheet.add(
            frame, event_type, cue=cue, source=source, label=label,
            gain_db=gain_db, pan=pan, intensity=intensity, duration_frames=duration_frames,
        )
    return None
