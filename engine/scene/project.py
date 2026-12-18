"""
engine/scene/project.py
Multi-Scene Video Project & Storyboard Orchestrator.
Allows authoring, continuous timeline scrubbing, and lossless multi-scene master video export.
"""

import argparse
import os
import shutil
import subprocess
import sys
import tempfile
from typing import List, Optional, Tuple, Type, Union

from engine.core.surface import Surface
from engine.scene.scene import GameScene, render_scene
from engine.scene.transitions import Transition, resolve_transition

__all__ = ["ContinuousStoryboardScene", "VideoProject"]


def _mux_project_audio(out_path: str, audio_track: Optional[str], temp_dir: Optional[str] = None) -> None:
    """Multiplexes optional AAC audio onto the rendered master MP4."""
    if not audio_track or not os.path.exists(audio_track):
        return
    print(f"[+] Multiplexing audio track: {audio_track}...")
    temp_mux = os.path.join(temp_dir, "master_muxed.mp4") if temp_dir else f"{out_path}.mux.mp4"
    mux_cmd = [
        "ffmpeg", "-y", "-v", "error", "-i", out_path, "-i", audio_track,
        "-c:v", "copy", "-c:a", "aac", "-b:a", "192k", "-shortest", temp_mux,
    ]
    subprocess.run(mux_cmd, check=True)
    shutil.move(temp_mux, out_path)


class ContinuousStoryboardScene(GameScene):
    """
    Composite scene aggregating multiple ``GameScene`` classes into one continuous
    timeline with optional inter-scene transitions.
    """

    def __init__(
        self,
        scenes: List[Type[GameScene]],
        fps: int = 30,
        transitions: Optional[List[Union[str, Transition, None]]] = None,
        transition_duration: int = 15,
        **kwargs,
    ):
        """Instantiates child scenes, discovers frame lengths, and computes transition windows."""
        super().__init__(fps=fps, **kwargs)
        self.scene_classes = list(scenes)
        self.scene_instances: List[GameScene] = []
        self.scene_lengths: List[int] = []
        self.scene_starts: List[int] = []
        self.scene_ends: List[int] = []
        self._init_scene_instances(fps, kwargs)
        self.transitions = self._build_transitions(transitions, transition_duration)
        self.transition_windows: List[Optional[Tuple[int, int]]] = []
        self._compute_timeline_layout()
        total = self.scene_ends[-1] if self.scene_ends else 0
        self.scene_length = self.total_frames = self.end_frame = total
        self._surf_a: Optional[Surface] = None
        self._surf_b: Optional[Surface] = None

    def _init_scene_instances(self, fps: int, kwargs: dict) -> None:
        """Instantiates each scene class, runs ``setup()``, and discovers its frame length."""
        sc_kwargs = {**kwargs, "fps": kwargs.get("fps", fps)}
        for sc_cls in self.scene_classes:
            inst = sc_cls(**sc_kwargs)
            if hasattr(inst, "setup"):
                inst.setup()
            mod = sys.modules.get(sc_cls.__module__) if hasattr(sc_cls, "__module__") else None
            mod_dur = int(getattr(mod, "DURATION", 10.0) * fps) if mod and hasattr(mod, "DURATION") else None
            tl_frames = getattr(getattr(inst, "timeline", None), "total_frames", 0)
            length = (
                getattr(inst, "scene_length", None) or getattr(inst, "end_frame", None)
                or (tl_frames if tl_frames > 0 else None)
                or getattr(inst, "total_frames", None) or getattr(mod, "TOTAL_FRAMES", None)
                or getattr(mod, "N_FRAMES", None) or mod_dur or 300
            )
            self.scene_instances.append(inst)
            self.scene_lengths.append(int(length))

    def _build_transitions(
        self,
        transitions: Optional[List[Union[str, Transition, None]]],
        transition_duration: int,
    ) -> List[Optional[Transition]]:
        """Resolves transition objects between adjacent pairs of child scenes."""
        n_trans = max(0, len(self.scene_classes) - 1)
        raw = list(transitions) if transitions is not None else []
        return [
            resolve_transition(raw[i] if i < len(raw) else None, duration_frames=transition_duration)
            for i in range(n_trans)
        ]

    def _compute_timeline_layout(self) -> None:
        """Computes cumulative start/end frames accounting for overlapping transitions."""
        n_trans = len(self.transitions)
        cur_start = 0
        for i, length in enumerate(self.scene_lengths):
            self.scene_starts.append(cur_start)
            end = cur_start + length
            self.scene_ends.append(end)
            if i >= n_trans:
                continue
            trans = self.transitions[i]
            if trans is None:
                self.transition_windows.append(None)
                cur_start = end
                continue
            k = min(trans.duration_frames, length, self.scene_lengths[i + 1])
            trans.duration_frames = k
            self.transition_windows.append((end - k, end))
            cur_start = end - k

    def setup(self) -> None:
        """No-op because child scenes are initialized during construction."""

    def _render_transition_frame(self, idx: int, trans: Transition, trans_start: int, f: int) -> None:
        """Composites an active transition frame between scene ``idx`` and scene ``idx + 1``."""
        p = trans.compute_progress(f - trans_start)
        pw = int(getattr(self, "pixel_w", self.width))
        ph = int(getattr(self, "pixel_h", self.height))
        if self._surf_a is None or self._surf_a.width != pw or self._surf_a.height != ph:
            self._surf_a = Surface(pw, ph)
            self._surf_b = Surface(pw, ph)
        for surf, inst, start in (
            (self._surf_a, self.scene_instances[idx], self.scene_starts[idx]),
            (self._surf_b, self.scene_instances[idx + 1], self.scene_starts[idx + 1]),
        ):
            surf.scene = inst
            inst.screen, inst.canvas = surf, surf.canvas
            surf.clear(inst.bg_color)
            inst.render_frame(f - start)
        trans.render(
            self.canvas,
            self._surf_a.surface.makeImageSnapshot(),
            self._surf_b.surface.makeImageSnapshot(),
            p,
            float(pw),
            float(ph),
        )

    def draw(self, frame: int) -> None:
        """Renders either an active inter-scene transition composite or the owning child scene."""
        frame = int(frame)
        if not self.scene_classes:
            return
        for i, trans in enumerate(self.transitions):
            win = self.transition_windows[i]
            if trans is not None and win is not None and win[0] <= frame < win[1]:
                self._render_transition_frame(i, trans, win[0], frame)
                return

        active_idx = 0
        for i, start in enumerate(self.scene_starts):
            if frame >= start:
                active_idx = i
            else:
                break
        active_inst = self.scene_instances[active_idx]
        active_inst.screen, active_inst.canvas = self.screen, self.canvas
        prev_scene = getattr(self.screen, "scene", None) if self.screen is not None else None
        prev_time = getattr(self.screen, "_last_time_sec", None) if self.screen is not None else None
        if self.screen is not None:
            self.screen.scene = active_inst
        try:
            self.screen.clear(active_inst.bg_color)
            active_inst.render_frame(frame - self.scene_starts[active_idx])
        finally:
            if self.screen is not None:
                self.screen.scene = prev_scene
                self.screen._last_time_sec = prev_time


class VideoProject:
    """Multi-scene video project and storyboard manager supporting preview and FFmpeg stitching."""

    def __init__(
        self,
        title: str,
        scenes: Optional[List[Type[GameScene]]] = None,
        output_file: Optional[str] = None,
        fps: int = 30,
        audio_track: Optional[str] = None,
        transitions: Optional[List[Union[str, Transition, None]]] = None,
        transition_duration: int = 15,
        **kwargs,
    ):
        """Initializes project metadata, scene list, transitions, and master output filename."""
        self.title = title
        self.scenes = list(scenes) if scenes is not None else []
        clean_title = "".join(c if c.isalnum() or c in ("-", "_") else "_" for c in title.lower().replace(" ", "_"))
        self.output_file = output_file or f"{clean_title}_master.mp4"
        self.fps = fps
        self.audio_track = audio_track
        self.transitions = list(transitions) if transitions is not None else []
        self.transition_duration = int(transition_duration)
        self.kwargs = kwargs

    def add_scene(
        self,
        scene_cls: Type[GameScene],
        transition: Union[str, Transition, None] = None,
        transition_duration: Optional[int] = None,
    ) -> "VideoProject":
        """Fluently adds a scene with an optional entry transition."""
        self.scenes.append(scene_cls)
        if len(self.scenes) > 1:
            dur = transition_duration if transition_duration is not None else self.transition_duration
            self.transitions.append(resolve_transition(transition, duration_frames=dur))
        return self

    def preview(self, start_frame: int = 0, **kwargs) -> None:
        """Launches the interactive real-time preview player across the full sequence."""
        merged_kwargs = {**self.kwargs, **kwargs}
        storyboard = ContinuousStoryboardScene(
            self.scenes, fps=self.fps, transitions=self.transitions,
            transition_duration=self.transition_duration, **merged_kwargs,
        )
        storyboard.preview(start_frame=start_frame)

    def _render_hard_cuts(self, out_path: str, merged_kwargs: dict) -> str:
        """Renders each child scene individually and concatenates with FFmpeg stream copy."""
        temp_dir = tempfile.mkdtemp(prefix="engine_project_")
        try:
            rendered_clips = []
            for idx, sc_cls in enumerate(self.scenes):
                clip_out = os.path.join(temp_dir, f"scene_{idx:03d}_{sc_cls.__name__}.mp4")
                print(f"\n[Scene {idx + 1}/{len(self.scenes)}] Rendering {sc_cls.__name__}...")
                render_scene(sc_cls, output_file=clip_out, fps=self.fps, **merged_kwargs)
                if not os.path.exists(clip_out):
                    raise RuntimeError(f"Failed to render scene {sc_cls.__name__} to {clip_out}")
                rendered_clips.append(clip_out)

            print("\n[+] Stitching all scenes into master video via stream copy...")
            concat_file = os.path.join(temp_dir, "concat_list.txt")
            with open(concat_file, "w", encoding="utf-8") as f:
                for clip in rendered_clips:
                    norm = clip.replace("\\", "/")
                    f.write(f"file '{norm}'\n")
            subprocess.run(
                ["ffmpeg", "-y", "-v", "error", "-f", "concat", "-safe", "0", "-i", concat_file, "-c", "copy", "-movflags", "+faststart", out_path],
                check=True,
            )
            _mux_project_audio(out_path, self.audio_track, temp_dir=temp_dir)
            return out_path
        finally:
            shutil.rmtree(temp_dir, ignore_errors=True)

    def render(self, output_file: Optional[str] = None, **kwargs) -> str:
        """Renders the multi-scene project with transitions or lossless FFmpeg hard-cut stitching."""
        out_path = output_file or self.output_file
        has_transitions = any(t is not None for t in self.transitions)
        print("=" * 70)
        print(f"RENDERING MULTI-SCENE VIDEO PROJECT: {self.title}")
        print(f"Total Scenes: {len(self.scenes)}")
        print(f"Transitions : {'Active (Cinematic Blends)' if has_transitions else 'Direct Hard Cuts'}")
        print(f"Master Output: {out_path}")
        print("=" * 70)

        merged_kwargs = {**self.kwargs, **kwargs}
        if has_transitions:
            storyboard = ContinuousStoryboardScene(
                self.scenes, fps=self.fps, transitions=self.transitions,
                transition_duration=self.transition_duration, **merged_kwargs,
            )
            storyboard.render(out_path)
            _mux_project_audio(out_path, self.audio_track)
        else:
            self._render_hard_cuts(out_path, merged_kwargs)

        file_size_mb = os.path.getsize(out_path) / (1024.0 * 1024.0)
        print(f"\n[SUCCESS] Master Video Created: {out_path} ({file_size_mb:.2f} MB)\n")
        return out_path

    def _resolve_cli_resolution(self, args: argparse.Namespace) -> dict:
        """Resolves --sd/--hd/--fhd/--2k/--4k preset dimensions matching project orientation."""
        is_vertical = (
            self.kwargs.get("height", 0) > self.kwargs.get("width", 0)
            or any(getattr(sc, "LOGICAL_H", 0) > getattr(sc, "LOGICAL_W", 0) for sc in self.scenes)
        )
        presets = (
            ("4k", (2160, 3840) if is_vertical else (3840, 2160)),
            ("2k", (1440, 2560) if is_vertical else (2560, 1440)),
            ("fhd", (1080, 1920) if is_vertical else (1920, 1080)),
            ("hd", (720, 1280) if is_vertical else (1280, 720)),
            ("sd", (540, 960) if is_vertical else (854, 480)),
        )
        for flag_name, dims in presets:
            if getattr(args, flag_name, False):
                return {"width": dims[0], "height": dims[1]}
        return {}

    def run(self) -> None:
        """CLI dispatcher for previewing or rendering the multi-scene project."""
        parser = argparse.ArgumentParser(description=f"{self.title} — Video Project")
        parser.add_argument("--preview", "-p", action="store_true", help="Preview full sequence in player")
        parser.add_argument("--render", "-r", action="store_true", help="Render and stitch all scenes into master video")
        parser.add_argument("-o", "--output", type=str, default=None, help="Master output file path")
        parser.add_argument("--sd", "--480p", dest="sd", action="store_true", help="480p preset")
        parser.add_argument("--hd", "--720p", dest="hd", action="store_true", help="720p preset")
        parser.add_argument("--fhd", "--1080p", dest="fhd", action="store_true", help="1080p preset")
        parser.add_argument("--2k", "--1440p", "--qhd", dest="2k", action="store_true", help="1440p preset")
        parser.add_argument("--4k", "--uhd", "--2160p", dest="4k", action="store_true", help="4K preset")
        args, _ = parser.parse_known_args()
        res_kwargs = self._resolve_cli_resolution(args)
        if getattr(args, "preview", False) or any(arg in ("--preview", "-p") for arg in sys.argv):
            self.preview(**res_kwargs)
        else:
            self.render(output_file=args.output, **res_kwargs)
