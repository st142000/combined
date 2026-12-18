"""Audio multiplexing, encoder pipeline, preview launcher, and export hooks for GameScene."""

import gc
import math
import os
import queue
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import traceback
from typing import Any, Dict, List, Optional, Tuple
import cv2
import numpy as np

from engine.editor.player import run_video_player
from engine.editor.qt_player import run_qt_player
from engine.export import ExportRegistry
from engine.scene._scene_frames import EndOfRender
from engine.scene._scene_runner import render_scene
from engine.shaders import get_hardware_render_info

__all__ = ["_SceneIOMixin"]


class _SceneIOMixin:
    """Mixin supplying audio mixing, FFmpeg/OpenCV rendering, preview, and exports."""

    def add_sound(
        self,
        sound_name: str,
        start_frame: int = None,
        fade_in: int = 0,
        fade_out: int = 0,
        gain_db: float = 0.0,
        trim_silence: bool = True,
        duration: int = None,
        clip_start_ms: int = 0,
    ):
        """Queues a synchronized sound effect or audio bed at start_frame."""
        if start_frame is None:
            start_frame = self.total_frames
        self.audio_events.append({
            "name": sound_name, "start_frame": start_frame,
            "fade_in": fade_in, "fade_out": fade_out,
            "gain_db": gain_db, "trim_silence": trim_silence,
            "duration": duration, "clip_start_ms": max(0, int(clip_start_ms)),
        })
        print(f"  Scheduled SFX: '{sound_name}' at frame {start_frame}")

    def emit_sfx(
        self,
        cue: str,
        frame: Optional[int] = None,
        gain_db: float = -10.0,
        pan: float = 0.0,
    ) -> None:
        """
        Records a semantic SFX cue (e.g. 'card_pop', 'ui_click', 'data_reveal')
        for downstream SoundDirector post-mixing without attaching default audio.
        """
        f_idx = int(self.frame if frame is None else frame)
        t_s = float(f_idx) / float(max(1, getattr(self, "fps", 30) or 30))
        if not hasattr(self, "sfx_cues"):
            self.sfx_cues = []
        self.sfx_cues.append({
            "cue": str(cue),
            "frame": f_idx,
            "time_s": round(t_s, 4),
            "gain_db": float(gain_db),
            "pan": float(pan),
        })
        tl = getattr(self, "timeline", None)
        if tl is not None and hasattr(tl, "cue_sheet"):
            tl.cue_sheet.add(f_idx, "sfx", cue=str(cue), source="emit_sfx", gain_db=float(gain_db), pan=float(pan))

    def export_cue_sheet(
        self,
        path: Optional[str] = None,
        fmt: str = "auto",
        physics: Optional[List[Any]] = None,
    ):
        """Aggregates timeline, runtime SFX, and baked physics cues and exports JSON/EDL."""
        from engine.scene.cue_sheet import CueSheet

        tl = getattr(self, "timeline", None)
        fps = max(1, int(getattr(self, "fps", 30) or 30))
        sheet = CueSheet(fps=fps, title=type(self).__name__)
        if tl is not None and hasattr(tl, "cue_sheet"):
            sheet.extend(tl.cue_sheet.events())
        if hasattr(self, "sfx_cues") and self.sfx_cues:
            sheet.extend(self.sfx_cues)
        if physics:
            for obj in physics:
                if hasattr(obj, "cue_events"):
                    sheet.extend(obj.cue_events(fps=fps))
        if path is not None:
            sheet.save(path, fmt=fmt)
        return sheet

    @staticmethod
    def _strip_leading_silence_f32(
        buf: np.ndarray,
        sample_rate: int = 48000,
        silence_threshold_db: float = -50.0,
        chunk_ms: int = 10,
    ) -> Tuple[np.ndarray, int]:
        """
        Strips leading dead air below ``silence_threshold_db`` from stereo float32 audio
        with a 5ms micro-fade-in (avoiding zero-crossing clicks). Returns `(trimmed_buf, trimmed_ms)`.
        """
        if len(buf) == 0:
            return buf, 0
        mono = np.mean(buf, axis=1) if buf.ndim == 2 else buf
        hop = max(1, int(round((chunk_ms / 1000.0) * sample_rate)))
        thr_amp = 10.0 ** (float(silence_threshold_db) / 20.0)
        start_idx = 0
        for idx in range(0, len(mono), hop):
            seg = mono[idx : idx + hop]
            rms = float(np.sqrt(np.mean(seg * seg))) if len(seg) else 0.0
            if rms >= thr_amp:
                # Keep a 10ms pre-roll margin so sharp onsets are never clipped
                start_idx = max(0, idx - hop)
                break
        else:
            return buf[:0], int(round((len(buf) / float(sample_rate)) * 1000.0))

        if start_idx <= 0:
            return buf, 0
        trimmed = buf[start_idx:].copy()
        micro = min(len(trimmed) // 2, int(round(0.005 * sample_rate)))
        if micro > 1:
            ramp = np.linspace(0.0, 1.0, micro, dtype=np.float32)
            trimmed[:micro] *= ramp[:, None] if trimmed.ndim == 2 else ramp
        trimmed_ms = int(round((start_idx / float(sample_rate)) * 1000.0))
        return trimmed, trimmed_ms

    def _resolve_sfx_path(self, sound_name: str) -> str:
        """Resolves an absolute, direct, or subfolder-grouped filename inside ``self.sfx_dir``."""
        if os.path.isabs(sound_name) or os.path.exists(sound_name):
            return sound_name
        direct = os.path.join(self.sfx_dir, sound_name)
        if os.path.exists(direct):
            return direct
        if os.path.isdir(self.sfx_dir):
            target_lower = os.path.basename(sound_name).lower()
            for root_dir, _, files in os.walk(self.sfx_dir):
                for fname in files:
                    if fname.lower() == target_lower:
                        return os.path.join(root_dir, fname)
        return direct

    def _mix_audio_event(
        self,
        mix_buf: np.ndarray,
        event: Dict[str, Any],
        sample_rate: int = 48000,
    ) -> None:
        """Loads, shapes in float32, and mixes a single queued audio event into ``mix_buf``."""
        from engine.audio.sound_director import _load_audio_stereo_f32, slice_and_fade_audio

        sound_path = self._resolve_sfx_path(event["name"])
        if not os.path.exists(sound_path):
            print(f"   Audio file not found: {sound_path}")
            return
        try:
            buf = _load_audio_stereo_f32(sound_path, sample_rate=sample_rate)
            clip_start_s = max(0.0, float(event.get("clip_start_ms", 0) or 0) / 1000.0)
            dur_frames = event.get("duration")
            duration_s = (float(dur_frames) / float(max(1, self.fps))) if dur_frames is not None else None
            fade_in_s = max(0.0, float(event.get("fade_in", 0) or 0) / 1000.0)
            fade_out_s = max(0.0, float(event.get("fade_out", 0) or 0) / 1000.0)

            buf = slice_and_fade_audio(
                buf, sample_rate=sample_rate, start_s=clip_start_s,
            )
            if event.get("trim_silence", True) and len(buf) > 0:
                buf, trimmed_ms = self._strip_leading_silence_f32(buf, sample_rate=sample_rate)
                if trimmed_ms > 0:
                    print(f"    Trimmed {trimmed_ms}ms of silence from '{event['name']}'")

            if duration_s is not None and len(buf) > int(round(duration_s * sample_rate)):
                buf = slice_and_fade_audio(buf, sample_rate=sample_rate, duration_s=duration_s)
                print(f"    Truncated '{event['name']}' to {int(round(duration_s * 1000.0))}ms")

            if (fade_in_s > 0.0 or fade_out_s > 0.0) and len(buf) > 0:
                buf = slice_and_fade_audio(buf, sample_rate=sample_rate, fade_in_s=fade_in_s, fade_out_s=fade_out_s)

            if len(buf) == 0:
                return
            gain_db = float(event.get("gain_db", 0.0) or 0.0)
            if abs(gain_db) > 1e-4:
                buf = buf * float(10.0 ** (gain_db / 20.0))

            start_idx = max(0, int(round((float(event["start_frame"]) / float(max(1, self.fps))) * sample_rate)))
            if start_idx >= len(mix_buf):
                return
            avail = min(len(buf), len(mix_buf) - start_idx)
            mix_buf[start_idx : start_idx + avail] += buf[:avail]
        except (OSError, ValueError, RuntimeError, IndexError, subprocess.SubprocessError) as e:
            print(f"   Error processing sound '{event['name']}': {e}")

    def _process_audio(self, video_file: str):
        """
        Mixes queued SFX events in 32-bit float (eliminating legacy lossy MP3 temp exports),
        masters via two-pass EBU R128 loudnorm (`-14 LUFS / -1.5 dBTP` AAC), and muxes into video_file.
        """
        if not self.audio_events:
            print("  [i] No audio events to process.")
            return

        from engine.audio.sound_director import (
            MASTER_SAMPLE_RATE,
            _two_pass_loudnorm_master,
            _write_stereo_wav,
        )

        print("\nProcessing Audio (float32 -> EBU R128 AAC)...")
        sr = MASTER_SAMPLE_RATE
        n_total = max(1, int(round((float(self.total_frames) / float(max(1, self.fps))) * sr)))
        mix_buf = np.zeros((n_total, 2), dtype=np.float32)

        for event in self.audio_events:
            self._mix_audio_event(mix_buf, event, sample_rate=sr)

        if getattr(self, "start_frame", None):
            cut_idx = max(0, min(n_total, int(round((float(self.start_frame) / float(max(1, self.fps))) * sr))))
            if cut_idx > 0:
                mix_buf = mix_buf[cut_idx:]

        max_sample = float(np.max(np.abs(mix_buf))) if len(mix_buf) else 0.0
        if max_sample > 0.94:
            mix_buf = np.tanh(mix_buf * (0.94 / max_sample)) * 0.94

        out_dir = os.path.dirname(os.path.abspath(video_file))
        out_base = os.path.basename(video_file)
        temp_video = os.path.join(out_dir, f"temp_{out_base}")
        try:
            with tempfile.TemporaryDirectory(prefix="scene_audio_") as tmp_dir:
                premaster_wav = os.path.join(tmp_dir, "premaster.wav")
                master_aac = os.path.join(tmp_dir, "audio_master.aac")
                _write_stereo_wav(premaster_wav, mix_buf, sample_rate=sr, as_float=True)
                _two_pass_loudnorm_master(premaster_wav, master_aac)

                if os.path.exists(temp_video):
                    os.remove(temp_video)
                os.rename(video_file, temp_video)
                print(f"  Merging Audio + Video -> {video_file}...")
                merge_cmd = [
                    "ffmpeg", "-y", "-nostdin", "-i", temp_video, "-i", master_aac,
                    "-map", "0:v:0", "-map", "1:a:0",
                    "-c:v", "copy", "-c:a", "copy", "-shortest", "-movflags", "+faststart", video_file,
                ]
                res = subprocess.run(merge_cmd, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
                if res.returncode != 0:
                    print(f"   FFmpeg merge failed: {res.stderr.decode(errors='ignore')}")
                    shutil.move(temp_video, video_file)
                else:
                    print(f"  Video with Audio saved: {video_file}")
                    if os.path.exists(temp_video):
                        os.remove(temp_video)
        except (OSError, ValueError, RuntimeError, subprocess.SubprocessError) as e:
            print(f"   Audio processing failed: {e}")
            if not os.path.exists(video_file) and os.path.exists(temp_video):
                shutil.move(temp_video, video_file)

    def preview(
        self,
        start_frame: int = 0,
        watch: bool = False,
        scene_class: Optional[Any] = None,
        scene_kwargs: Optional[Dict[str, Any]] = None,
        watch_file: Optional[str] = None,
    ):
        """Launches the interactive real-time video player (PyQt6 or GLFW)."""
        start_f = getattr(self, "start_frame", None) or start_frame or 0
        if hasattr(self, "setup") and not getattr(self, "_setup_done", False):
            self.setup()
            self._setup_done = True
        if hasattr(self, "layout") and not getattr(self, "_layout_applied", False):
            try:
                self.layout.apply()
            except (KeyError, ValueError, TypeError, AttributeError, OSError) as e:
                print(f"[!] Warning: Layout apply failed: {e}")
            self._layout_applied = True
        if "--qt" in sys.argv:
            try:
                run_qt_player(self, start_frame=start_f)
                return
            except (ImportError, RuntimeError, OSError) as e:
                print(f"[!] PyQt6 player failed to start ({e}), falling back to GLFW player...")
        run_video_player(
            self, start_frame=start_f, watch=watch,
            scene_class=scene_class or self.__class__,
            scene_kwargs=scene_kwargs or {},
            watch_file=watch_file,
        )

    def _build_ffmpeg_command(
        self, output_file: str, crf: str, preset: str, worker_threads: str
    ) -> Tuple[List[str], str]:
        """Constructs FFmpeg command line and human-readable codec description."""
        out_lower = output_file.lower()
        is_webm = out_lower.endswith(".webm")
        has_alpha = getattr(self, "export_alpha", False) or out_lower.endswith(".mov")
        if is_webm:
            pix_fmt = "yuva420p" if has_alpha else "yuv420p"
            cmd = [
                "ffmpeg", "-y", "-f", "rawvideo", "-vcodec", "rawvideo",
                "-s", f"{self.width}x{self.height}", "-pix_fmt", "bgra", "-r", str(self.fps), "-i", "-",
                "-an", "-vcodec", "libvpx", "-pix_fmt", pix_fmt, "-threads", worker_threads, output_file,
            ]
            return cmd, f"WebM VP8/VP9 ({'Transparent Alpha' if has_alpha else 'yuv420p'})"
        if out_lower.endswith(".mov") or has_alpha:
            cmd = [
                "ffmpeg", "-y", "-f", "rawvideo", "-vcodec", "rawvideo",
                "-s", f"{self.width}x{self.height}", "-pix_fmt", "bgra", "-r", str(self.fps), "-i", "-",
                "-an", "-vcodec", "prores_ks", "-profile:v", "4444",
                "-threads", worker_threads, "-pix_fmt", "yuva444p10le", output_file,
            ]
            return cmd, "Apple ProRes 4444 (10-bit Alpha)"
        cmd = [
            "ffmpeg", "-y", "-f", "rawvideo", "-vcodec", "rawvideo",
            "-s", f"{self.width}x{self.height}", "-pix_fmt", "bgra", "-r", str(self.fps), "-i", "-",
            "-an", "-vf", "scale=out_color_matrix=bt709:out_range=tv:flags=spline+accurate_rnd",
            "-vcodec", "libx264", "-preset", preset, "-tune", "animation", "-threads", worker_threads,
            "-crf", crf, "-pix_fmt", "yuv420p", "-colorspace", "bt709", "-color_primaries", "bt709",
            "-color_trc", "bt709", "-color_range", "tv", "-movflags", "+faststart", output_file,
        ]
        return cmd, f"H.264 CRF {crf} (preset: {preset})"

    def _drain_ffmpeg_stderr(self) -> None:
        """Background thread draining FFmpeg stderr lines into a bounded list."""
        try:
            for line in iter(self._ffmpeg_process.stderr.readline, b""):
                self._ffmpeg_stderr_lines.append(line.decode("utf-8", errors="ignore"))
                if len(self._ffmpeg_stderr_lines) > 50:
                    self._ffmpeg_stderr_lines.pop(0)
        except (OSError, ValueError):
            pass

    def _write_async_item(self, buf: bytearray, is_opencv: bool) -> None:
        """Encodes and writes a single dequeued frame buffer."""
        try:
            if is_opencv:
                channels = 4 if len(buf) == (self.height * self.width * 4) else 3
                arr = np.frombuffer(buf, dtype=np.uint8).reshape((self.height, self.width, channels))
                bgr = cv2.cvtColor(arr, cv2.COLOR_BGRA2BGR if channels == 4 else cv2.COLOR_BGR2RGB)
                if self.video_writer:
                    self.video_writer.write(bgr)
            elif self._ffmpeg_process:
                if self._ffmpeg_process.poll() is not None:
                    err_msg = "".join(self._ffmpeg_stderr_lines) if self._ffmpeg_stderr_lines else "Unknown error"
                    raise RuntimeError(f"FFmpeg exited early with code {self._ffmpeg_process.returncode}:\n{err_msg}")
                if self._ffmpeg_process.stdin:
                    self._ffmpeg_process.stdin.write(buf)
        except (OSError, RuntimeError, ValueError, BrokenPipeError) as e:
            self._writer_error = e
        finally:
            if getattr(self, "_free_buffer_pool", None) is not None and isinstance(buf, bytearray):
                self._free_buffer_pool.put(buf)
            self._frame_queue.task_done()

    def _async_writer_worker(self) -> None:
        """Background consumer piping pooled BGRA buffers to FFmpeg or OpenCV."""
        while True:
            item = self._frame_queue.get()
            if item is None:
                self._frame_queue.task_done()
                break
            self._write_async_item(*item)

    def _init_encoder_and_pool(self, output_file: str, crf: str, preset: str, worker_threads: str) -> bool:
        """Initializes FFmpeg/cv2 encoder and the 4-buffer asynchronous ring pool."""
        if self._use_ffmpeg:
            ffmpeg_cmd, codec_desc = self._build_ffmpeg_command(output_file, crf, preset, worker_threads)
            self._ffmpeg_process = subprocess.Popen(ffmpeg_cmd, stdin=subprocess.PIPE, stderr=subprocess.PIPE)
            self._ffmpeg_stderr_lines = []
            self._stderr_thread = threading.Thread(target=self._drain_ffmpeg_stderr, daemon=True)
            self._stderr_thread.start()
            print(f"FFmpeg encoder initialized ({codec_desc})")
        else:
            fourcc = cv2.VideoWriter_fourcc(*"mp4v")
            self.video_writer = cv2.VideoWriter(output_file, fourcc, self.fps, (self.width, self.height))
            if not self.video_writer.isOpened():
                print("ERROR: Could not initialize video writer!")
                return False
            print("cv2 MPEG-4 encoder initialized")
        print()
        buf_size = self.width * self.height * 4
        self._free_buffer_pool = queue.Queue()
        for _ in range(4):
            self._free_buffer_pool.put(bytearray(buf_size))
        self._frame_queue = queue.Queue(maxsize=3)
        self._writer_error = None
        self._writer_thread = threading.Thread(target=self._async_writer_worker, daemon=True)
        self._writer_thread.start()
        return True

    def _resolve_end_frame(self) -> int:
        """Resolves exclusive end frame index from bounds, module constants, or defaults."""
        if self.end_frame is not None:
            return self.end_frame
        if getattr(self, "scene_length", None) is not None:
            return self.scene_length
        tl_frames = getattr(getattr(self, "timeline", None), "total_frames", 0)
        if tl_frames > 0:
            return int(tl_frames)
        mod = sys.modules.get(self.__class__.__module__)
        if mod:
            for attr in ("TOTAL_FRAMES", "TOTAL_SCENE_FRAMES", "SCENE_FRAMES", "NUM_FRAMES", "N_FRAMES"):
                val = getattr(mod, attr, None)
                if isinstance(val, (int, float)) and val > 0:
                    return int(val)
            dur = getattr(mod, "DURATION", None)
            if isinstance(dur, (int, float)) and dur > 0:
                return int(dur * self.fps)
        return getattr(self, "total_frames", 360) or 360

    def _preroll_step(self, preroll_f: int, fps_val: float, tot: Optional[int]) -> None:
        """Executes a single simulation pre-roll tick for chunked worker sync."""
        self.f = self.frame = preroll_f
        self.t = self.time = preroll_f / fps_val
        self.dt = 1.0 / fps_val
        self.progress = self.clamp(preroll_f / float(tot)) if (tot and tot > 0) else 0.0
        if getattr(self, "requires_full_render_preroll", False):
            self.render_frame(preroll_f)
        elif hasattr(self, "update_frame"):
            self.update_frame(preroll_f)
        elif hasattr(self, "update"):
            self.update(preroll_f)

    def _run_worker_preroll(self, start: int) -> None:
        """Synchronizes stateful simulations up to worker chunk start frame."""
        if not (start > 0 and getattr(self, "_is_worker_chunk", False)):
            return
        self._is_prerolling = True
        preroll_f = 0
        try:
            fps_val = float(getattr(self, "fps", 30) or 30)
            tot = getattr(self, "scene_length", None) or getattr(self, "end_frame", None) or getattr(self, "total_frames", None)
            for preroll_f in range(0, start):
                self._preroll_step(preroll_f, fps_val, tot)
        except (RuntimeError, ValueError, TypeError, AttributeError, OSError) as e:
            print(f"[!] Warning: Preroll state synchronization failed at frame {preroll_f}: {e}")
        finally:
            self._is_prerolling = False

    def _cleanup_render_pipeline(self, output_file: str) -> None:
        """Drains async writer threads, finalizes encoder/audio, and releases RAM/GPU buffers."""
        if self._frame_queue is not None:
            self._frame_queue.put(None)
            if self._writer_thread is not None:
                self._writer_thread.join(timeout=15.0)
            self._frame_queue = self._writer_thread = self._free_buffer_pool = None
        writer_err = getattr(self, "_writer_error", None)
        self._writer_error = None

        if self._ffmpeg_process:
            try:
                if self._ffmpeg_process.stdin:
                    self._ffmpeg_process.stdin.close()
            except OSError:
                pass
            self._ffmpeg_process.wait()
            if self._ffmpeg_process.returncode != 0:
                err_txt = "".join(getattr(self, "_ffmpeg_stderr_lines", []))
                if err_txt.strip():
                    print(f"[FFmpeg Error]:\n{err_txt}")
            self._ffmpeg_process = None
        if self.video_writer:
            self.video_writer.release()
            self.video_writer = None

        rendered_frames = max(0, self.total_frames - (self.start_frame or 0))
        if writer_err is None and not getattr(self, "_is_worker_chunk", False) and rendered_frames > 0:
            self._process_audio(output_file)
            duration = rendered_frames / self.fps
            file_size = os.path.getsize(output_file) / (1024 * 1024) if os.path.exists(output_file) else 0.0
            print(f"\n{'=' * 70}\nVideo saved: {output_file}")
            print(f"  Duration: {duration:.2f}s ({rendered_frames} frames)\n  File size: {file_size:.1f} MB\n{'=' * 70}")

        if getattr(self, "_benchmark", False) and getattr(self, "_frame_timings", None):
            if hasattr(self, "print_benchmark_report"):
                self.print_benchmark_report()

        print("[*] Clearing RAM & caches...")
        self.mobjects.clear()
        self.audio_events.clear()
        if getattr(self, "post_processor", None) is not None:
            self.post_processor.destroy()
            self.post_processor = None
        if getattr(self, "_motion_blur", None) is not None:
            self._motion_blur.destroy()
            self._motion_blur = None
        for attr in ("screen", "last_frame", "camera", "_emissive_surface", "_emissive_step_surface", "_depth_layer_surface"):
            if hasattr(self, attr):
                delattr(self, attr)
        gc.collect()
        print("[*] RAM cleared successfully.\n")
        if writer_err is not None:
            raise writer_err

    def _print_render_banner(self, output_file: str, crf: str, preset: str, codec_desc: str) -> None:
        """Prints render resolution, hardware backend, and codec summary."""
        hw_info = get_hardware_render_info()
        print(f"{'=' * 70}\nRENDERING: {output_file}\n{'=' * 70}")
        print(f"Resolution    : {self.width}x{self.height} @ {self.fps}fps")
        print(f"Hardware / GPU: {hw_info['summary']}\nRender Mode   : {hw_info['render_mode']}")
        print(f"Pipeline      : {'FFmpeg' if self._use_ffmpeg else 'cv2 (FFmpeg not found)'}")
        if "WebM" in codec_desc or "ProRes" in codec_desc:
            print(f"Codec Profile : {codec_desc}")
        else:
            print(f"Quality CRF   : {crf} (preset: {preset})")
        print()

    def render(self, output_file: str = "output.mp4"):
        """Renders the entire scene timeline into output_file."""
        self.output_file = output_file

        crf = {"best": "18", "high": "23", "medium": "28"}.get(self.quality, "18")
        preset = getattr(self, "preset", None) or ("veryfast" if self.quality == "medium" else ("fast" if self.quality == "best" else "faster"))
        worker_threads = "0"
        if getattr(self, "_is_worker_chunk", False):
            tot_w = max(1, int(getattr(self, "_total_workers", 1) or 1))
            worker_threads = str(max(1, (os.cpu_count() or 4) // tot_w))
        else:
            _, codec_desc = self._build_ffmpeg_command(output_file, crf, preset, worker_threads)
            self._print_render_banner(output_file, crf, preset, codec_desc)

        if not self._init_encoder_and_pool(output_file, crf, preset, worker_threads):
            return

        try:
            if hasattr(self, "setup") and not getattr(self, "_setup_done", False):
                self.setup()
                self._setup_done = True
            if self.scene_length is None and hasattr(self, "timeline") and self.timeline.total_frames > 0:
                self.scene_length = self.timeline.total_frames
            if hasattr(self, "layout") and not getattr(self, "_layout_applied", False):
                try:
                    self.layout.apply()
                except (KeyError, ValueError, TypeError, AttributeError, OSError) as e:
                    print(f"[!] Warning: Layout apply failed: {e}")
                self._layout_applied = True

            start = self.start_frame if self.start_frame is not None else 0
            end = self._resolve_end_frame()
            self._run_worker_preroll(start)
            self.total_frames = start
            total_span = max(1, end - start)
            is_worker = bool(getattr(self, "_is_worker_chunk", False))
            prog_file = os.environ.get("ENGINE_PROGRESS_FILE", "") if is_worker else ""
            is_tty = hasattr(sys.stdout, "isatty") and sys.stdout.isatty()
            spinner = ("⠋", "⠙", "⠹", "⠸", "⠼", "⠴", "⠦", "⠧", "⠇", "⠏")
            t_loop = time.perf_counter()
            last_ui_t = 0.0
            last_pct_step = -1
            step_idx = 0
            for frame in range(start, end):
                self.screen.clear(self.bg_color)
                self.render_frame(frame)
                self.write_frame()
                done = (frame - start) + 1
                now_t = time.perf_counter()
                if prog_file and (done == total_span or done % 8 == 0 or (now_t - last_ui_t) >= 0.25):
                    last_ui_t = now_t
                    try:
                        with open(prog_file, "w", encoding="utf-8") as pf:
                            pf.write(f"{done}\n")
                    except OSError:
                        pass
                elif not is_worker and (done == total_span or (now_t - last_ui_t) >= 0.20):
                    pct = 100.0 * done / float(total_span)
                    pct_bucket = int(pct // 5)
                    if is_tty or done == total_span or pct_bucket > last_pct_step:
                        last_ui_t = now_t
                        last_pct_step = pct_bucket
                        elapsed = max(0.001, now_t - t_loop)
                        fps_now = done / elapsed
                        eta_s = max(0, int(round((total_span - done) / max(0.01, fps_now))))
                        fill = int(round(24 * done / float(total_span)))
                        bar = "█" * fill + "░" * (24 - fill)
                        sp = "✓" if done == total_span else spinner[step_idx % len(spinner)]
                        step_idx += 1
                        line = f"  {sp} [{bar}] {pct:5.1f}% | {done}/{total_span}f | {fps_now:5.1f} fps | ETA {eta_s // 60:02d}:{eta_s % 60:02d}"
                        if is_tty:
                            sys.stdout.write("\r" + line)
                            if done == total_span:
                                sys.stdout.write("\n")
                            sys.stdout.flush()
                        else:
                            print(line, flush=True)
        except EndOfRender:
            print(f"\n[*] Reached end_frame ({self.end_frame}), stopping render early.")
        except (RuntimeError, ValueError, TypeError, OSError, ArithmeticError) as e:
            print(f"\nERROR DURING RENDERING: {e}")
            traceback.print_exc()
            if getattr(self, "_is_worker_chunk", False):
                raise
        finally:
            self._cleanup_render_pipeline(output_file)

    def export(self, output_path: str, format: Optional[str] = None, **kwargs):
        """Exports the scene using ExportRegistry strategy lookup."""
        return ExportRegistry.export(self, output_path, format=format, **kwargs)

    def render_still(self, output_file: str, frame_idx: int = 0) -> str:
        """Renders a single still photo/graphic to PNG at frame_idx."""
        return self.export(output_file, format="still", frame_idx=frame_idx).path

    def render_gif(
        self,
        output_file: str,
        fps: int = 20,
        max_frames: Optional[int] = None,
        loop: int = 0,
        scale: Optional[float] = None,
        optimize: bool = True,
    ) -> str:
        """Exports this animation scene to an optimized Animated GIF."""
        return self.export(
            output_file, format="gif", fps=fps, max_frames=max_frames,
            loop=loop, scale=scale, optimize=optimize,
        ).path

    @classmethod
    def run(cls, output_file: Optional[str] = None, **kwargs):
        """Universal zero-boilerplate entry point handling CLI flags and tests."""
        return render_scene(cls, output_file=output_file, **kwargs)

    @classmethod
    def render_video(cls, output_file: str = "output.mp4", **kwargs):
        """High-level convenience method to render production video to MP4."""
        return cls.run(output_file=output_file, **kwargs)
