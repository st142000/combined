"""
engine/agents/video_compiler.py
Phase 3 — Declarative Video Spec Compiler.

Transforms a declarative ``video_spec.yaml`` (or dict) into an assembled
``VideoProject`` composed of parameterized ``GameScene`` blocks from
``engine.blocks``, locked to Phase 1 word-level narration anchors via
``SceneTimeline.anchor()``, and renders a master MP4 via Google Skia.
"""

from __future__ import annotations

import importlib
import importlib.util
import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Type

from engine.blocks import BlockSpec, get_block
from engine.scene.project import ContinuousStoryboardScene, VideoProject, _mux_project_audio
from engine.scene.scene import GameScene
from engine.scene.timeline import SceneTimeline
from engine.scene.transitions import resolve_transition

__all__ = [
    "VIDEO_FORMAT_PRESETS",
    "CompiledBeatInfo",
    "assemble_video_project",
    "compile_video_spec",
    "load_client_palette",
    "resolve_video_format",
]

# ── Format Presets ───────────────────────────────────────────────────────────

VIDEO_FORMAT_PRESETS: Dict[str, Tuple[int, int]] = {
    "16x9_4k": (3840, 2160),
    "4k": (3840, 2160),
    "uhd": (3840, 2160),
    "2160p": (3840, 2160),
    "16x9_2k": (2560, 1440),
    "2k": (2560, 1440),
    "qhd": (2560, 1440),
    "1440p": (2560, 1440),
    "16x9_1080p": (1920, 1080),
    "16x9_fhd": (1920, 1080),
    "fhd": (1920, 1080),
    "1080p": (1920, 1080),
    "16x9": (1920, 1080),
    "16x9_720p": (1280, 720),
    "hd": (1280, 720),
    "720p": (1280, 720),
    "16x9_480p": (854, 480),
    "480p": (854, 480),
    "sd": (854, 480),
    "9x16_reels": (1080, 1920),
    "9x16": (1080, 1920),
    "reels": (1080, 1920),
    "shorts": (1080, 1920),
    "tiktok": (1080, 1920),
    "vertical": (1080, 1920),
    "9x16_480p": (540, 960),
    "vertical_sd": (540, 960),
    "1x1_square": (1080, 1080),
    "1x1": (1080, 1080),
    "square": (1080, 1080),
}

_DEFAULT_PALETTE: Dict[str, Tuple[int, int, int]] = {
    "BG": (5, 8, 18),
    "BG_DEEP": (2, 4, 10),
    "SURFACE": (9, 13, 26),
    "CARD": (12, 18, 34),
    "BORDER": (28, 40, 68),
    "BORDER_HOT": (0, 229, 255),
    "ACCENT": (0, 229, 255),
    "SECONDARY": (56, 102, 255),
    "TERTIARY": (160, 85, 255),
    "GOLD": (255, 204, 51),
    "WHITE": (255, 255, 255),
    "TEXT_MAIN": (240, 246, 255),
    "TEXT_BODY": (212, 224, 244),
    "MUTED": (138, 160, 194),
}


@dataclass
class CompiledBeatInfo:
    """Resolved runtime metadata for a single compiled beat in a VideoProject."""

    beat_id: str
    block_name: str
    start_frame: int
    duration_frames: int
    anchor: Optional[str] = None
    transition_out: Optional[str] = None
    transition_frames: int = 0


# ── Helpers ──────────────────────────────────────────────────────────────────

def _normalize_rgb(val: Any, fallback: Tuple[int, int, int] = (200, 200, 200)) -> Tuple[int, int, int]:
    """Converts '#rrggbb' hex strings or 3-element sequences into (R, G, B) ints."""
    if isinstance(val, str):
        s = val.strip().lstrip("#")
        if len(s) == 6:
            return (int(s[0:2], 16), int(s[2:4], 16), int(s[4:6], 16))
        return fallback
    if isinstance(val, (tuple, list)) and len(val) >= 3:
        return (int(val[0]), int(val[1]), int(val[2]))
    return fallback


def resolve_video_format(
    fmt: Optional[str] = None,
    width: Optional[int] = None,
    height: Optional[int] = None,
) -> Tuple[int, int]:
    """Resolves a format preset slug or explicit width/height pair into pixel dimensions."""
    if width and height:
        return int(width), int(height)
    key = (fmt or "16x9_1080p").strip().lower().replace("-", "_")
    if key not in VIDEO_FORMAT_PRESETS:
        supported = ", ".join(sorted(VIDEO_FORMAT_PRESETS.keys()))
        raise ValueError(f"Unknown video format '{fmt}'. Supported presets: {supported}")
    return VIDEO_FORMAT_PRESETS[key]


def load_client_palette(
    client_name: Optional[str] = None,
    overrides: Optional[Dict[str, Any]] = None,
) -> Dict[str, Tuple[int, int, int]]:
    """
    Loads canonical brand tokens from ``clients/<client_name>/_brand/palette.py``.
    Falls back cleanly to the engine dark palette when omitted or unavailable, and
    merges optional ``overrides``.
    """
    palette = dict(_DEFAULT_PALETTE)
    if client_name:
        loaded = False
        repo_root = Path(__file__).resolve().parent.parent.parent
        candidate_files = [
            repo_root / "clients" / client_name / "_brand" / "palette.py",
            repo_root / "clients" / client_name / "palette.py",
        ]
        for fpath in candidate_files:
            if fpath.is_file():
                try:
                    spec = importlib.util.spec_from_file_location(
                        f"_client_palette_{client_name}", str(fpath)
                    )
                    if spec and spec.loader:
                        mod = importlib.util.module_from_spec(spec)
                        spec.loader.exec_module(mod)
                        client_dict = getattr(mod, "CLIENT_PALETTE", None)
                        if isinstance(client_dict, dict):
                            for k, v in client_dict.items():
                                palette[str(k)] = _normalize_rgb(v, palette.get(k, (200, 200, 200)))
                            loaded = True
                            break
                except Exception:
                    continue

        if not loaded:
            for mod_path in (f"clients.{client_name}._brand.palette", f"clients.{client_name}.palette"):
                try:
                    mod = importlib.import_module(mod_path)
                    client_dict = getattr(mod, "CLIENT_PALETTE", None)
                    if isinstance(client_dict, dict):
                        for k, v in client_dict.items():
                            palette[str(k)] = _normalize_rgb(v, palette.get(k, (200, 200, 200)))
                        loaded = True
                        break
                except ImportError:
                    continue
        if not loaded:
            print(f"[VideoCompiler] Warning: No palette found for client '{client_name}', using default tokens.")

    if overrides and isinstance(overrides, dict):
        for k, v in overrides.items():
            palette[str(k)] = _normalize_rgb(v, palette.get(k, (200, 200, 200)))
    return palette


def _load_registry_durations() -> Dict[str, float]:
    """Loads typical_duration_s defaults from engine/blocks/registry.json."""
    reg_path = Path(__file__).resolve().parent.parent / "blocks" / "registry.json"
    if not reg_path.exists():
        return {}
    try:
        with open(reg_path, "r", encoding="utf-8") as fh:
            data = json.load(fh)
        return {
            b["name"]: float(b.get("typical_duration_s", 3.0))
            for b in data.get("blocks", [])
            if isinstance(b, dict) and "name" in b
        }
    except (OSError, ValueError, KeyError):
        return {}


def _resolve_beat_timings(
    beats: List[Dict[str, Any]],
    fps: int,
    narration_path: Optional[str],
    target_duration_s: Optional[float],
    default_transition: Optional[str],
    default_trans_frames: int,
) -> List[CompiledBeatInfo]:
    """
    Resolves concrete start frames, durations, and transition overlaps for all beats.
    Uses Phase 1 SceneTimeline.anchor() whenever ``narration_path`` and ``anchor`` are present.
    """
    timeline: Optional[SceneTimeline] = None
    if narration_path:
        if not os.path.exists(narration_path):
            raise FileNotFoundError(f"Narration timeline file not found: {narration_path}")
        timeline = SceneTimeline(fps=fps).load_narration(narration_path)

    reg_durations = _load_registry_durations()
    n_beats = len(beats)
    resolved_starts: List[Optional[int]] = [None] * n_beats

    # Pass 1: resolve explicit / narration-anchored start positions
    for idx, beat in enumerate(beats):
        if beat.get("start_frame") is not None:
            resolved_starts[idx] = max(0, int(beat["start_frame"]))
        elif beat.get("start_s") is not None:
            resolved_starts[idx] = max(0, int(round(float(beat["start_s"]) * fps)))
        elif beat.get("anchor") and timeline is not None:
            lead_sec = float(beat.get("lead_sec", 0.0))
            fallback = 0 if idx == 0 else None
            resolved_starts[idx] = timeline.anchor(
                str(beat["anchor"]),
                lead_sec=lead_sec,
                fallback_frame=fallback,
            )

    # Pass 2: walk sequentially to compute durations and transition overlaps
    compiled: List[CompiledBeatInfo] = []
    cursor_frame = 0

    for idx, beat in enumerate(beats):
        beat_id = str(beat.get("id") or f"beat_{idx + 1}")
        block_name = str(beat["block"])

        start_f = resolved_starts[idx] if resolved_starts[idx] is not None else cursor_frame
        if start_f < cursor_frame and idx > 0:
            start_f = cursor_frame

        # Determine outgoing transition (last beat has no outgoing transition)
        raw_trans = beat.get("transition", default_transition) if idx < n_beats - 1 else None
        trans_obj = resolve_transition(raw_trans, duration_frames=int(beat.get("transition_duration_frames", default_trans_frames)))
        trans_frames = trans_obj.duration_frames if trans_obj is not None else 0

        # Resolve beat duration priority: explicit frames -> explicit sec -> end_anchor -> next anchor -> target -> registry
        if beat.get("duration_frames") is not None:
            dur_f = max(1, int(beat["duration_frames"]))
        elif beat.get("duration_s") is not None:
            dur_f = max(1, int(round(float(beat["duration_s"]) * fps)))
        elif beat.get("end_anchor") and timeline is not None:
            end_f = timeline.anchor_end(str(beat["end_anchor"]))
            dur_f = max(15, (end_f - start_f) + trans_frames)
        elif idx + 1 < n_beats and resolved_starts[idx + 1] is not None and resolved_starts[idx + 1] > start_f:
            dur_f = max(1, (resolved_starts[idx + 1] - start_f) + trans_frames)
        elif idx == n_beats - 1 and target_duration_s is not None:
            target_total = max(1, int(round(float(target_duration_s) * fps)))
            default_f = max(1, int(round(reg_durations.get(block_name, 3.0) * fps)))
            dur_f = max(default_f, target_total - start_f)
        elif idx == n_beats - 1 and timeline is not None and timeline.narration_duration_frames() > start_f:
            dur_f = max(15, timeline.narration_duration_frames() - start_f)
        else:
            default_sec = reg_durations.get(block_name, 3.0)
            dur_f = max(1, int(round(default_sec * fps)))

        # Keep storyboard layout contiguous with next beat accounting for transition overlap
        next_cursor = start_f + dur_f - trans_frames
        cursor_frame = max(start_f + 1, next_cursor)

        compiled.append(
            CompiledBeatInfo(
                beat_id=beat_id,
                block_name=block_name,
                start_frame=start_f,
                duration_frames=dur_f,
                anchor=beat.get("anchor"),
                transition_out=raw_trans if trans_obj is not None else None,
                transition_frames=trans_frames,
            )
        )

    return compiled


def _make_beat_scene_class(
    beat_id: str,
    block_cls: Type[GameScene],
    spec: BlockSpec,
    width: int,
    height: int,
    fps: int,
    scene_length: int,
    quality: str = "best",
    preset: Optional[str] = None,
) -> Type[GameScene]:
    """
    Wraps a registered block class and its bound ``BlockSpec`` into an instantiable
    zero-arg ``GameScene`` subclass compatible with ``VideoProject`` and
    ``ContinuousStoryboardScene``.
    """
    bg_color = spec.color("BG", (5, 8, 18))

    class _CompiledBeatScene(block_cls):  # type: ignore[valid-type, misc]
        def __init__(self, **kwargs: Any) -> None:
            self._spec = spec
            self._setup_done = False
            init_kw: Dict[str, Any] = {
                "width": kwargs.get("width", width),
                "height": kwargs.get("height", height),
                "fps": kwargs.get("fps", fps),
                "bg_color": bg_color,
                "quality": kwargs.get("quality", quality),
                "scene_length": scene_length,
                "preset": kwargs.get("preset", preset),
            }
            GameScene.__init__(self, **init_kw)
            self.scene_length = scene_length
            self.total_frames = scene_length
            self.end_frame = scene_length

    safe_id = "".join(c if c.isalnum() else "_" for c in beat_id)
    cls_name = f"{block_cls.__name__}_{safe_id}"
    _CompiledBeatScene.__name__ = cls_name
    _CompiledBeatScene.__qualname__ = cls_name
    return _CompiledBeatScene


# ── Public Compiler API ──────────────────────────────────────────────────────

def assemble_video_project(
    spec: Dict[str, Any],
    output_path: Optional[str] = None,
) -> Tuple[VideoProject, List[CompiledBeatInfo]]:
    """
    Validates, resolves timings/brand palette, and constructs a ``VideoProject``
    from a parsed ``video_spec`` dictionary without rendering yet.
    """
    beats = spec.get("beats") or []
    if not isinstance(beats, list) or not beats:
        raise ValueError("Video spec must contain a non-empty 'beats' list.")

    title = str(spec.get("title") or spec.get("client") or "Video Project")
    client_name = spec.get("client")
    fps = int(spec.get("fps", 30))
    quality = str(spec.get("quality", "best"))
    preset = spec.get("preset", "fast")
    width, height = resolve_video_format(
        fmt=spec.get("format"),
        width=spec.get("width"),
        height=spec.get("height"),
    )

    palette = load_client_palette(client_name, overrides=spec.get("palette_overrides"))
    default_char = spec.get("character")
    default_char_ov = spec.get("character_overrides") if isinstance(spec.get("character_overrides"), dict) else None
    narration_path = spec.get("narration")
    target_duration_s = spec.get("target_duration_s")
    default_trans = spec.get("default_transition")
    default_trans_frames = int(spec.get("transition_duration_frames", 12))

    beat_infos = _resolve_beat_timings(
        beats=beats,
        fps=fps,
        narration_path=narration_path,
        target_duration_s=target_duration_s,
        default_transition=default_trans,
        default_trans_frames=default_trans_frames,
    )

    # Visuals-First Rule: only attach audio if explicitly provided in spec and file exists
    audio_track = spec.get("audio")
    if audio_track and not os.path.exists(str(audio_track)):
        raise FileNotFoundError(f"Requested audio track not found: {audio_track}")

    project = VideoProject(
        title=title,
        output_file=output_path,
        fps=fps,
        audio_track=str(audio_track) if audio_track else None,
        transition_duration=default_trans_frames,
        width=width,
        height=height,
        quality=quality,
        preset=preset,
    )

    for idx, (beat_raw, info) in enumerate(zip(beats, beat_infos)):
        block_cls = get_block(info.block_name)
        beat_text = {str(k): str(v) for k, v in (beat_raw.get("text") or {}).items()}
        beat_extras = dict(beat_raw.get("extras") or {})
        if client_name and "client" not in beat_extras:
            beat_extras["client"] = str(client_name)
        beat_char = beat_raw.get("character") or beat_text.get("character") or beat_extras.get("character") or default_char
        if beat_char and "character" not in beat_extras:
            beat_extras["character"] = str(beat_char)
        beat_char_ov = beat_raw.get("character_overrides")
        if default_char_ov or isinstance(beat_char_ov, dict) or isinstance(beat_extras.get("character_overrides"), dict):
            merged_ov: Dict[str, Any] = {}
            if default_char_ov:
                merged_ov.update(default_char_ov)
            if isinstance(beat_char_ov, dict):
                merged_ov.update(beat_char_ov)
            if isinstance(beat_extras.get("character_overrides"), dict):
                merged_ov.update(beat_extras["character_overrides"])
            beat_extras["character_overrides"] = merged_ov

        block_spec = BlockSpec(
            palette=palette,
            text=beat_text,
            timing={
                "total_frames": info.duration_frames,
                "fps": fps,
                "beat_in": info.start_frame,
            },
            anchor=info.anchor,
            extras=beat_extras,
        )
        scene_cls = _make_beat_scene_class(
            beat_id=info.beat_id,
            block_cls=block_cls,
            spec=block_spec,
            width=width,
            height=height,
            fps=fps,
            scene_length=info.duration_frames,
            quality=quality,
            preset=preset,
        )

        # VideoProject.add_scene attaches entry transition BEFORE scene[idx] (for idx >= 1)
        if idx == 0:
            project.add_scene(scene_cls)
        else:
            prev_info = beat_infos[idx - 1]
            project.add_scene(
                scene_cls,
                transition=prev_info.transition_out,
                transition_duration=prev_info.transition_frames or default_trans_frames,
            )

    return project, beat_infos


def compile_video_spec(spec: Dict[str, Any], output_path: Optional[str] = None) -> str:
    """
    Compiles a declarative ``video_spec`` dictionary into an MP4 video file via
    ``ContinuousStoryboardScene`` and returns the absolute output file path.
    """
    project, beat_infos = assemble_video_project(spec, output_path=output_path)

    out_file = output_path or project.output_file
    out_dir = os.path.dirname(os.path.abspath(out_file))
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)

    width = int(project.kwargs.get("width", 1920))
    height = int(project.kwargs.get("height", 1080))
    quality = str(project.kwargs.get("quality", "best"))
    preset = project.kwargs.get("preset", "fast")

    print("=" * 70)
    print(f"COMPILING VIDEO SPEC: {project.title}")
    print(f"  Format   : {width}x{height} @ {project.fps}fps ({len(beat_infos)} beats)")
    for b in beat_infos:
        trans_str = f" -> [{b.transition_out} {b.transition_frames}f]" if b.transition_out else ""
        anc_str = f" anchor={b.anchor!r}" if b.anchor else ""
        print(f"    • {b.beat_id:<18} {b.block_name:<24} {b.duration_frames:>4}f @ f={b.start_frame}{anc_str}{trans_str}")
    print(f"  Output   : {out_file}")
    print("=" * 70)

    storyboard = ContinuousStoryboardScene(
        scenes=project.scenes,
        fps=project.fps,
        transitions=project.transitions,
        transition_duration=project.transition_duration,
        width=width,
        height=height,
        quality=quality,
        preset=preset,
    )
    expected_frames = int(storyboard.scene_length or 0)
    storyboard.render(out_file)

    if expected_frames > 0 and storyboard.total_frames < expected_frames:
        raise RuntimeError(
            f"Storyboard render aborted early at frame {storyboard.total_frames}/{expected_frames}."
        )
    if not os.path.exists(out_file) or os.path.getsize(out_file) == 0:
        raise RuntimeError(f"Rendered video output missing or empty: {out_file}")

    if project.audio_track:
        _mux_project_audio(out_file, project.audio_track)

    return os.path.abspath(out_file)
