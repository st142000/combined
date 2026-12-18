# combined/engine/scene/_parallel_utils.py
"""
Discovery, memory sizing, and FFmpeg chunk-stitching helpers for parallel rendering.
"""

import ast
import ctypes
import inspect
import os
import subprocess
import sys
import textwrap
from typing import Any, Dict, List, Optional, Type, Union

__all__ = [
    "compute_worker_chunks",
    "get_available_ram_mb",
    "estimate_worker_memory_mb",
    "detect_optimal_workers",
    "detect_total_frames",
    "concat_video_chunks",
]


def compute_worker_chunks(total_frames: int, num_workers: int, global_start: int = 0) -> List[Dict[str, Any]]:
    """
    Partitions [global_start, global_start + total_frames) into num_workers
    disjoint half-open intervals [start, end) guaranteeing zero duplicate
    and zero omitted frames.
    """
    if num_workers <= 0:
        num_workers = 1

    num_workers = min(num_workers, max(1, total_frames))
    base_chunk = total_frames // num_workers
    remainder = total_frames % num_workers

    chunks = []
    current_start = global_start

    for i in range(num_workers):
        count = base_chunk + (1 if i < remainder else 0)
        chunk_end = current_start + count
        chunks.append({
            "worker_id": i,
            "start_frame": current_start,
            "end_frame": chunk_end,
            "frame_count": count,
        })
        current_start = chunk_end

    return chunks


def _read_proc_meminfo_mb() -> Optional[float]:
    """Reads available RAM in MiB from /proc/meminfo on Linux."""
    if not os.path.exists("/proc/meminfo"):
        return None
    mem_free_kb = None
    try:
        with open("/proc/meminfo", "r", encoding="utf-8") as f:
            for line in f:
                if line.startswith("MemAvailable:"):
                    return float(line.split()[1]) / 1024.0
                if line.startswith("MemFree:"):
                    mem_free_kb = float(line.split()[1])
    except (OSError, ValueError, IndexError):
        return None
    return (mem_free_kb / 1024.0) if mem_free_kb is not None else None


def _read_win32_ram_mb() -> Optional[float]:
    """Reads available physical RAM in MiB via Win32 GlobalMemoryStatusEx."""
    if os.name != "nt" or not hasattr(ctypes, "windll"):
        return None

    class _MemStatus(ctypes.Structure):
        _fields_ = [
            ("dwLength", ctypes.c_ulong),
            ("dwMemoryLoad", ctypes.c_ulong),
            ("ullTotalPhys", ctypes.c_ulonglong),
            ("ullAvailPhys", ctypes.c_ulonglong),
            ("ullTotalPageFile", ctypes.c_ulonglong),
            ("ullAvailPageFile", ctypes.c_ulonglong),
            ("ullTotalVirtual", ctypes.c_ulonglong),
            ("ullAvailVirtual", ctypes.c_ulonglong),
            ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
        ]

    try:
        st = _MemStatus()
        st.dwLength = ctypes.sizeof(_MemStatus)
        if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(st)):
            return float(st.ullAvailPhys) / (1024.0 * 1024.0)
    except (OSError, AttributeError):
        return None
    return None


def _read_sysconf_ram_mb() -> Optional[float]:
    """Reads available physical RAM in MiB via POSIX sysconf."""
    if not hasattr(os, "sysconf"):
        return None
    try:
        pages = os.sysconf("SC_AVPHYS_PAGES")
        page_sz = os.sysconf("SC_PAGE_SIZE")
        if pages > 0 and page_sz > 0:
            return float(pages * page_sz) / (1024.0 * 1024.0)
    except (OSError, ValueError, AttributeError):
        return None
    return None


def get_available_ram_mb() -> Optional[float]:
    """
    Returns currently available physical RAM in MiB without heavy external dependencies.
    Reads /proc/meminfo (`MemAvailable`) on Linux, falls back to sysconf / Win32 API.
    """
    for probe in (_read_proc_meminfo_mb, _read_win32_ram_mb, _read_sysconf_ram_mb):
        val = probe()
        if val is not None:
            return val
    return None


def estimate_worker_memory_mb(
    width: int = 1920,
    height: int = 1080,
    supersample: float = 1.0,
    post_processing: bool = False,
    motion_blur: bool = False,
) -> float:
    """
    Estimates peak RAM/VRAM working set in MiB for a single headless render worker:
    Python/Skia/FFmpeg baseline + 4-buffer async pool + render surfaces + optional GPU PP/blur.
    """
    w = max(1, int(width))
    h = max(1, int(height))
    ss = max(1.0, float(supersample or 1.0))
    out_frame_mb = (w * h * 4) / (1024.0 * 1024.0)
    render_frame_mb = out_frame_mb * (ss * ss)

    # Python/Skia/NumPy/x264 baseline + 4-slot async ring buffer + primary/output surfaces
    est_mb = 140.0 + (8.5 * out_frame_mb) + render_frame_mb + (out_frame_mb if ss > 1.01 else 0.0)
    if post_processing:
        est_mb += render_frame_mb + 2.5 * out_frame_mb
    if motion_blur:
        est_mb += 3.5 * render_frame_mb
    return est_mb


def detect_optimal_workers(
    requested_workers: Union[str, int, None] = None,
    total_frames: Optional[int] = None,
    width: int = 1920,
    height: int = 1080,
    supersample: float = 1.0,
    post_processing: bool = False,
    motion_blur: bool = False,
) -> int:
    """
    Computes optimal worker process count from CPU hardware topology, workload size,
    and available RAM (preventing OOM/swap thrashing during 2K/4K/SSAA multi-worker renders).
    """
    if requested_workers is not None and str(requested_workers).lower() not in ("auto", "none", "0"):
        try:
            return max(1, int(requested_workers))
        except ValueError:
            pass

    cores = os.cpu_count() or 4
    optimal = max(1, cores - 1)

    if total_frames is not None and total_frames > 0:
        min_frames_per_worker = 60 if os.name == "nt" else 30
        max_useful = max(1, total_frames // min_frames_per_worker)
        optimal = min(optimal, max_useful)

    avail_mb = get_available_ram_mb()
    if avail_mb is not None and avail_mb > 0.0:
        per_worker_mb = estimate_worker_memory_mb(
            width=width,
            height=height,
            supersample=supersample,
            post_processing=post_processing,
            motion_blur=motion_blur,
        )
        # Keep total worker footprint within ~72% of available RAM (30% headroom for OS/swap safety)
        max_by_ram = max(1, int((avail_mb * 0.72) // max(64.0, per_worker_mb)))
        optimal = min(optimal, max_by_ram)

    return optimal


def _detect_frames_from_instance(
    scene_class: Type, scene_kwargs: Optional[Dict[str, Any]]
) -> Optional[int]:
    """Instantiates scene_class safely and inspects scene_length / timeline length."""
    try:
        inst = scene_class(**(scene_kwargs or {}))
        if hasattr(inst, "setup"):
            inst.setup()
        if getattr(inst, "scene_length", None) and inst.scene_length > 0:
            return int(inst.scene_length)
        if getattr(inst, "timeline", None) and inst.timeline.total_frames > 0:
            return int(inst.timeline.total_frames)
    except (TypeError, ValueError, RuntimeError, AttributeError, OSError):
        return None
    return None


def _extract_range_frame_count(node: ast.AST, mod_name: Optional[str]) -> Optional[int]:
    """Extracts upper bound frame count from a range(...) or frame_range(...) call."""
    if not (isinstance(node, ast.For) and isinstance(node.iter, ast.Call)):
        return None
    func_id = getattr(node.iter.func, "id", None)
    if func_id not in ("range", "frame_range") or not node.iter.args:
        return None
    arg0 = node.iter.args[-1]
    if isinstance(arg0, ast.Constant) and isinstance(arg0.value, int):
        return arg0.value
    if isinstance(arg0, ast.Name) and mod_name and mod_name in sys.modules:
        val = getattr(sys.modules[mod_name], arg0.id, None)
        if isinstance(val, (int, float)) and val > 0:
            return int(val)
    return None


def _detect_frames_from_ast(scene_class: Type, mod_name: Optional[str]) -> Optional[int]:
    """Parses AST of scene draw/update_frame/setup methods to infer loop frame counts."""
    try:
        for method_name in ("draw", "update_frame", "setup"):
            if not hasattr(scene_class, method_name):
                continue
            src = textwrap.dedent(inspect.getsource(getattr(scene_class, method_name)))
            for node in ast.walk(ast.parse(src)):
                count = _extract_range_frame_count(node, mod_name)
                if count is not None:
                    return count
    except (OSError, TypeError, ValueError, SyntaxError):
        return None
    return None


def detect_total_frames(scene_class: Type, scene_kwargs: Optional[Dict[str, Any]] = None, cli_args: Any = None) -> Optional[int]:
    """
    Discovers total animation frame count via CLI bounds, module constants,
    scene instance attributes, or AST frame loop inspection.
    """
    fps = (scene_kwargs or {}).get("fps", 30)

    if cli_args is not None and getattr(cli_args, "end", None) is not None:
        start_sec = getattr(cli_args, "start", 0.0) or 0.0
        return max(1, int((cli_args.end - start_sec) * fps))

    mod_name = getattr(scene_class, "__module__", None)
    if mod_name and mod_name in sys.modules:
        mod = sys.modules[mod_name]
        for attr in ("TOTAL_FRAMES", "TOTAL_SCENE_FRAMES", "SCENE_FRAMES", "NUM_FRAMES", "N_FRAMES"):
            val = getattr(mod, attr, None)
            if isinstance(val, (int, float)) and val > 0:
                return int(val)
        dur = getattr(mod, "DURATION", None)
        if isinstance(dur, (int, float)) and dur > 0:
            return int(dur * fps)

    for attr in ("total_frames", "TOTAL_FRAMES", "scene_length", "TOTAL_SCENE_FRAMES", "N_FRAMES"):
        val = getattr(scene_class, attr, None)
        if isinstance(val, (int, float)) and val > 0:
            return int(val)

    inst_frames = _detect_frames_from_instance(scene_class, scene_kwargs)
    if inst_frames is not None:
        return inst_frames

    return _detect_frames_from_ast(scene_class, mod_name)


def concat_video_chunks(chunk_files: List[str], output_file: str) -> bool:
    """
    Concatenates multiple MP4 video chunks losslessly in ~0.2s using FFmpeg's
    concat demuxer with stream copy (-c copy).
    """
    if not chunk_files:
        return False

    temp_dir = os.path.dirname(os.path.abspath(chunk_files[0]))
    list_file = os.path.join(temp_dir, "concat_manifest.txt")

    with open(list_file, "w", encoding="utf-8") as f:
        for cf in chunk_files:
            # Use forward slashes for cross-platform FFmpeg file directive
            norm_path = os.path.abspath(cf).replace("\\", "/")
            f.write(f"file '{norm_path}'\n")

    cmd = [
        "ffmpeg", "-y", "-nostdin", "-f", "concat", "-safe", "0",
        "-i", list_file, "-c", "copy",
        "-movflags", "+faststart", output_file,
    ]

    res = subprocess.run(cmd, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True)
    if os.path.exists(list_file):
        try:
            os.remove(list_file)
        except OSError:
            pass

    return res.returncode == 0 and os.path.exists(output_file) and os.path.getsize(output_file) > 0
