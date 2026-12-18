# combined/engine/scene/multiprocess.py
"""
High-Performance Chunk-Based Multiprocessing Render Engine for GameScene.
Provides automated CPU core detection, timeline partitioning, headless worker
dispatch, live progress monitoring, and zero-reencode lossless stream concatenation.
"""

import os
import shutil
import subprocess
import sys
import time
from typing import Any, Dict, List, Optional, Type

from engine.scene._parallel_utils import (
    compute_worker_chunks,
    concat_video_chunks,
    detect_optimal_workers,
    detect_total_frames,
    estimate_worker_memory_mb,
    get_available_ram_mb,
)
from engine.shaders import get_hardware_render_info

__all__ = [
    "compute_worker_chunks",
    "get_available_ram_mb",
    "estimate_worker_memory_mb",
    "detect_optimal_workers",
    "detect_total_frames",
    "concat_video_chunks",
    "ParallelRenderManager",
]


class ParallelRenderManager:
    """
    Orchestrates chunked parallel rendering across multiple worker processes.
    """

    def __init__(self, scene_class: Type, output_file: str, num_workers: int,
                 total_frames: int, scene_kwargs: Dict[str, Any],
                 global_start_frame: int = 0, forwarded_cli_args: Optional[List[str]] = None):
        """Initializes chunk layout parameters and worker process tracking."""
        self.scene_class = scene_class
        self.output_file = output_file
        self.num_workers = num_workers
        self.total_frames = total_frames
        self.scene_kwargs = scene_kwargs or {}
        self.global_start_frame = global_start_frame
        self.forwarded_cli_args = forwarded_cli_args or []

        self.fps = self.scene_kwargs.get("fps", 30)
        self.width = self.scene_kwargs.get("width", 1920)
        self.height = self.scene_kwargs.get("height", 1080)
        self.temp_chunk_dir = None
        self.chunks = []
        self.worker_processes = []

    def _prepare_chunks(self) -> None:
        """Creates the temporary chunk directory and assigns output paths per worker."""
        proj_root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
        cache_base = os.path.join(proj_root, ".render_chunks")
        os.makedirs(cache_base, exist_ok=True)
        session_id = f"chunk_{int(time.time())}_{os.getpid()}"
        self.temp_chunk_dir = os.path.join(cache_base, session_id)
        os.makedirs(self.temp_chunk_dir, exist_ok=True)

        self.chunks = compute_worker_chunks(
            self.total_frames, self.num_workers, global_start=self.global_start_frame
        )
        for c in self.chunks:
            c["output_file"] = os.path.join(self.temp_chunk_dir, f"part_{c['worker_id']:03d}.mp4")

    def _print_banner(self) -> None:
        """Prints pipeline hardware configuration and chunk partition summary."""
        duration_sec = self.total_frames / float(self.fps)
        hw_info = get_hardware_render_info()
        print("=" * 72)
        print(" MULTIPROCESS PARALLEL RENDER PIPELINE")
        print("=" * 72)
        print(f" Output Target  : {self.output_file}")
        print(f" Resolution     : {self.width}x{self.height} @ {self.fps}fps ({duration_sec:.2f}s duration)")
        print(f" Total Frames   : {self.total_frames} frames [range {self.global_start_frame}..{self.global_start_frame + self.total_frames})")
        print(f" Hardware / GPU : {hw_info['summary']}")
        print(f" Render Pipeline: {hw_info['render_mode']}")
        print(f" CPU Workers    : {len(self.chunks)} active parallel processes")
        print("-" * 72)
        for c in self.chunks:
            print(f"   Worker {c['worker_id']:>2}: Frames {c['start_frame']:>5} -> {c['end_frame']:>5} ({c['frame_count']} frames)")
        print("=" * 72)
        print()

    def _spawn_workers(self, script_path: str) -> None:
        """Launches headless chunk worker subprocesses writing logs to per-worker files."""
        env = os.environ.copy()
        env["PYTHONUNBUFFERED"] = "1"
        env.setdefault("OMP_NUM_THREADS", "1")
        env.setdefault("MKL_NUM_THREADS", "1")
        env.setdefault("OPENBLAS_NUM_THREADS", "1")
        env.setdefault("VECLIB_MAXIMUM_THREADS", "1")

        for c in self.chunks:
            log_path = os.path.join(self.temp_chunk_dir, f"worker_{c['worker_id']:03d}.log")
            prog_path = os.path.join(self.temp_chunk_dir, f"worker_{c['worker_id']:03d}.progress")
            c["log_file"] = log_path
            c["progress_file"] = prog_path
            w_env = env.copy()
            w_env["ENGINE_PROGRESS_FILE"] = prog_path
            worker_cmd = [
                sys.executable,
                script_path,
                *self.forwarded_cli_args,
                "--workers", str(self.num_workers),
                "--worker-chunk", str(c["worker_id"]), str(c["start_frame"]), str(c["end_frame"]),
                c["output_file"],
            ]
            with open(log_path, "w", encoding="utf-8", errors="replace") as log_fh:
                proc = subprocess.Popen(
                    worker_cmd,
                    stdin=subprocess.DEVNULL,
                    stdout=log_fh,
                    stderr=subprocess.STDOUT,
                    env=w_env,
                    cwd=os.getcwd(),
                )
            self.worker_processes.append((c, proc))

    def _read_log_tail(self, log_path: Optional[str]) -> str:
        """Reads trailing worker output lines for error diagnostics."""
        if not (log_path and os.path.exists(log_path)):
            return ""
        try:
            with open(log_path, "r", encoding="utf-8", errors="replace") as f:
                return f.read()[-1500:]
        except OSError:
            return ""

    def _read_worker_done(self, chunk: Dict[str, Any]) -> int:
        """Reads the latest completed frame count reported by a chunk worker."""
        pf = chunk.get("progress_file")
        if not pf or not os.path.exists(pf):
            return 0
        try:
            with open(pf, "r", encoding="utf-8") as fh:
                raw = fh.read().strip()
            return min(int(chunk.get("frame_count", 0)), max(0, int(raw))) if raw else 0
        except (OSError, ValueError):
            return 0

    def _wait_for_workers(self) -> bool:
        """Polls worker subprocesses with a live combined progress bar until completion."""
        active = list(self.worker_processes)
        total_frames = max(1, int(self.total_frames))
        total_workers = len(self.chunks)
        is_tty = hasattr(sys.stdout, "isatty") and sys.stdout.isatty()
        spinner = ("⠋", "⠙", "⠹", "⠸", "⠼", "⠴", "⠦", "⠧", "⠇", "⠏")
        t_start = time.perf_counter()
        step_idx = 0
        last_pct_step = -1
        print("[*] All workers dispatched. Rendering concurrently across CPU cores...")
        while active:
            time.sleep(0.20)
            for item in list(active):
                chunk, proc = item
                ret = proc.poll()
                if ret is None:
                    continue
                active.remove(item)
                if ret != 0:
                    if is_tty:
                        sys.stdout.write("\n")
                    log_tail = self._read_log_tail(chunk.get("log_file"))
                    print(f"\n[ERROR] Worker {chunk['worker_id']} failed with code {ret}!")
                    print(log_tail.strip() if log_tail.strip() else "No worker output captured.")
                    self._terminate_workers()
                    return False

            done_sum = sum(
                int(c.get("frame_count", 0)) if p.poll() == 0 else self._read_worker_done(c)
                for c, p in self.worker_processes
            )
            pct = min(100.0, 100.0 * done_sum / float(total_frames))
            pct_bucket = int(pct // 5)
            elapsed = max(0.001, time.perf_counter() - t_start)
            fps_now = done_sum / elapsed
            eta_s = max(0, int(round((total_frames - done_sum) / max(0.01, fps_now)))) if done_sum > 0 else 0
            fill = int(round(24 * done_sum / float(total_frames)))
            bar = "█" * fill + "░" * (24 - fill)
            sp = "✓" if not active else spinner[step_idx % len(spinner)]
            step_idx += 1
            eta_str = f"{eta_s // 60:02d}:{eta_s % 60:02d}" if done_sum > 0 else "--:--"
            line = f"  {sp} [{bar}] {pct:5.1f}% | {done_sum}/{total_frames}f | {fps_now:5.1f} fps | ETA {eta_str} | {len(active)}/{total_workers} active"
            if is_tty:
                sys.stdout.write("\r" + line + "   ")
                if not active:
                    sys.stdout.write("\n")
                sys.stdout.flush()
            elif not active or pct_bucket > last_pct_step:
                last_pct_step = pct_bucket
                print(line, flush=True)
        return True

    def _mux_audio_and_finalize(self, temp_stitched: str, t_start: float) -> None:
        """Multiplexes synchronized audio onto the stitched stream and moves output into place."""
        final_target = self.output_file
        coordinator_scene = self.scene_class(**self.scene_kwargs)
        if hasattr(coordinator_scene, "setup") and not getattr(coordinator_scene, "_setup_done", False):
            try:
                coordinator_scene.setup()
                coordinator_scene._setup_done = True
            except (RuntimeError, ValueError, TypeError, AttributeError, OSError):
                pass
        coordinator_scene.start_frame = self.global_start_frame
        coordinator_scene.total_frames = self.global_start_frame + self.total_frames
        coordinator_scene.output_file = temp_stitched

        if hasattr(coordinator_scene, "audio_events") and coordinator_scene.audio_events:
            print("[*] Processing global synchronized audio track...")
            coordinator_scene._process_audio(temp_stitched)
        coordinator_scene.mobjects.clear()
        del coordinator_scene

        target_dir = os.path.dirname(os.path.abspath(final_target))
        if target_dir:
            os.makedirs(target_dir, exist_ok=True)
        if os.path.exists(final_target):
            try:
                os.remove(final_target)
            except OSError:
                pass
        shutil.move(temp_stitched, final_target)

        elapsed = time.perf_counter() - t_start
        duration_sec = self.total_frames / float(self.fps)
        effective_fps = self.total_frames / max(0.001, elapsed)
        file_size_mb = os.path.getsize(final_target) / (1024 * 1024)
        speedup = (self.total_frames / self.fps) / max(0.001, elapsed)

        print(f"\n{'=' * 72}")
        print(f"MULTIPROCESS RENDER COMPLETE: {final_target}")
        print(f"  Duration    : {duration_sec:.2f}s ({self.total_frames} frames)")
        print(f"  Render Time : {elapsed:.2f}s ({effective_fps:.1f} fps rendering speed)")
        print(f"  Throughput  : {speedup:.2f}x real-time playback speed")
        print(f"  File Size   : {file_size_mb:.2f} MB")
        print(f"{'=' * 72}\n")

    def run(self) -> bool:
        """Executes multi-worker chunk rendering, FFmpeg concatenation, and audio muxing."""
        t_start = time.perf_counter()
        self._prepare_chunks()
        self._print_banner()

        raw_script = sys.argv[0] if sys.argv else ""
        script_path = os.path.abspath(raw_script) if raw_script and raw_script != "-c" else ""
        if not script_path or not os.path.isfile(script_path):
            print("[!] Skipping multiprocessing: entry script is not a file path (falling back to single-process render).")
            return False

        try:
            self._spawn_workers(script_path)
            if not self._wait_for_workers():
                return False

            chunk_files = []
            for c in self.chunks:
                cf = c["output_file"]
                if not os.path.exists(cf) or os.path.getsize(cf) == 0:
                    print(f"\n[ERROR] Chunk output missing or empty: {cf}")
                    print(self._read_log_tail(c.get("log_file")).strip())
                    return False
                try:
                    import cv2
                    cap = cv2.VideoCapture(cf)
                    n_actual = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
                    cap.release()
                    if n_actual > 0 and n_actual < int(c["frame_count"]):
                        print(f"\n[ERROR] Worker {c['worker_id']} truncated ({n_actual}/{c['frame_count']} frames): {cf}")
                        print(self._read_log_tail(c.get("log_file")).strip())
                        return False
                except Exception:
                    pass
                chunk_files.append(cf)

            temp_stitched = os.path.join(self.temp_chunk_dir, "stitched_temp.mp4")
            print("[*] All chunks completed successfully. Stitching video streams...")
            if not concat_video_chunks(chunk_files, temp_stitched):
                print("\n[ERROR] FFmpeg stream concatenation failed!")
                return False

            self._mux_audio_and_finalize(temp_stitched, t_start)
            return True
        except KeyboardInterrupt:
            print("\n[!] Render aborted by user. Terminating worker processes...")
            self._terminate_workers()
            return False
        finally:
            self._cleanup()

    def _terminate_workers(self):
        """Terminates all still-running worker subprocesses."""
        for _, proc in self.worker_processes:
            try:
                if proc.poll() is None:
                    proc.terminate()
            except (OSError, subprocess.SubprocessError):
                pass

    def _cleanup(self):
        """Removes temporary chunk directory created for this render session."""
        if self.temp_chunk_dir and os.path.exists(self.temp_chunk_dir):
            try:
                shutil.rmtree(self.temp_chunk_dir, ignore_errors=True)
            except OSError:
                pass
