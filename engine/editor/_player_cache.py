"""Snapshot wrappers, NVMe disk spillover cache, and RAM budget sizing for VideoPlayer."""

import ctypes
import os
import queue
import shutil
import tempfile
import threading
from typing import Dict, Optional, Tuple, Union
import skia

from engine.core._rect_anchors import RECT_ANCHOR_ATTRS
from engine.core.rect import Rect

try:
    import psutil
except ImportError:
    psutil = None  # type: ignore[assignment]

__all__ = ["FrameSnapshot", "DiskFrameCache", "compute_cache_budget"]


class FrameSnapshot:
    """Lightweight immutable raster snapshot wrapping a Skia Image."""

    __slots__ = ("image", "width", "height", "logical_w", "logical_h")

    def __init__(self, image: skia.Image, logical_w: Optional[int] = None, logical_h: Optional[int] = None):
        """Stores image handle and physical/logical dimensions."""
        self.image = image
        self.width = image.width()
        self.height = image.height()
        self.logical_w = logical_w or self.width
        self.logical_h = logical_h or self.height

    def get_width(self) -> int:
        """Returns logical width in pixels."""
        return self.logical_w

    def get_height(self) -> int:
        """Returns logical height in pixels."""
        return self.logical_h

    def get_size(self) -> Tuple[int, int]:
        """Returns (logical_width, logical_height) tuple."""
        return (self.logical_w, self.logical_h)

    def get_rect(self, **kwargs) -> Rect:
        """Returns a logical bounding Rect optionally overridden with kwargs."""
        unknown = set(kwargs) - RECT_ANCHOR_ATTRS
        if unknown:
            raise TypeError(f"FrameSnapshot.get_rect() got unexpected anchor keyword(s): {', '.join(sorted(unknown))}")
        r = Rect(0, 0, self.logical_w, self.logical_h)
        for k, v in kwargs.items():
            setattr(r, k, v)
        return r

    def read_pixels(self, dst_buffer: bytearray, color_type: str = "RGBA") -> bool:
        """Copies native pixels into dst_buffer in RGBA or BGRA byte layout."""
        ct = skia.kBGRA_8888_ColorType if color_type.upper() == "BGRA" else skia.kRGBA_8888_ColorType
        info = skia.ImageInfo.Make(self.width, self.height, ct, skia.kPremul_AlphaType)
        return self.image.readPixels(info, dst_buffer, self.width * 4, 0, 0)

    def to_bytes(self, color_type: str = "RGBA", dst_buffer: Optional[bytearray] = None) -> Union[bytes, bytearray]:
        """Returns pixel buffer bytes, writing in-place when dst_buffer is given."""
        if dst_buffer is not None and self.read_pixels(dst_buffer, color_type=color_type):
            return dst_buffer
        ct = skia.kBGRA_8888_ColorType if color_type.upper() == "BGRA" else skia.kRGBA_8888_ColorType
        info = skia.ImageInfo.Make(self.width, self.height, ct, skia.kPremul_AlphaType)
        buf = bytearray(self.width * self.height * 4)
        if self.image.readPixels(info, buf, self.width * 4, 0, 0):
            return bytes(buf)
        return bytes(self.image.tobytes())

    def copy(self) -> "FrameSnapshot":
        """Returns immutable self reference without duplicating raster memory."""
        return self


class DiskFrameCache:
    """Asynchronous NVMe SSD scratch cache for evicted preview video frames."""

    def __init__(self, scene_w: int, scene_h: int):
        """Creates temporary scratch directory and starts background writer thread."""
        self.scene_w = scene_w
        self.scene_h = scene_h
        self.frame_bytes = scene_w * scene_h * 4
        self.cache_dir = tempfile.mkdtemp(prefix="antigravity_preview_cache_")
        self.cached_indices = set()
        self._dims: Dict[int, Tuple[int, int]] = {}
        self._pending: Dict[int, FrameSnapshot] = {}
        self._lock = threading.Lock()
        self._write_queue: queue.Queue = queue.Queue(maxsize=128)
        self._running = True
        self._writer_thread = threading.Thread(target=self._disk_writer_worker, daemon=True)
        self._writer_thread.start()

    def _write_one_chunk(self, frame_idx: int, w: int, h: int, raw_bytes: bytes) -> None:
        """Persists a single raw frame payload and marks index cached."""
        try:
            path = os.path.join(self.cache_dir, f"f_{frame_idx}.raw")
            with open(path, "wb") as f:
                f.write(raw_bytes)
            with self._lock:
                self._dims[frame_idx] = (w, h)
                self.cached_indices.add(frame_idx)
                self._pending.pop(frame_idx, None)
        except OSError:
            with self._lock:
                self._pending.pop(frame_idx, None)
        finally:
            self._write_queue.task_done()

    def _disk_writer_worker(self):
        """Drains pending raw frame payloads onto disk asynchronously."""
        while self._running:
            try:
                item = self._write_queue.get(timeout=0.1)
            except queue.Empty:
                continue
            if item is None:
                self._write_queue.task_done()
                break
            self._write_one_chunk(*item)

    def put(self, frame_idx: int, snap: FrameSnapshot) -> None:
        """Enqueues a FrameSnapshot for asynchronous disk caching."""
        if not self._running:
            return
        try:
            w, h = int(snap.width), int(snap.height)
            pm = skia.Pixmap()
            raw = bytes(pm) if (snap.image.peekPixels(pm) and len(bytes(pm)) == w * h * 4) else snap.to_bytes("RGBA")
            with self._lock:
                self._pending[frame_idx] = snap
            try:
                self._write_queue.put_nowait((frame_idx, w, h, raw))
            except queue.Full:
                with self._lock:
                    self._pending.pop(frame_idx, None)
        except (RuntimeError, ValueError, OSError):
            with self._lock:
                self._pending.pop(frame_idx, None)

    def __contains__(self, frame_idx: int) -> bool:
        """Returns True if frame_idx is pending write or cached on disk."""
        with self._lock:
            return (frame_idx in self.cached_indices) or (frame_idx in self._pending)

    def get(self, frame_idx: int) -> Optional[FrameSnapshot]:
        """Reads frame_idx back from pending map or scratch file if present."""
        with self._lock:
            if frame_idx in self._pending:
                return self._pending[frame_idx]
            if frame_idx not in self.cached_indices:
                return None
            w, h = self._dims.get(frame_idx, (self.scene_w, self.scene_h))
        path = os.path.join(self.cache_dir, f"f_{frame_idx}.raw")
        if not os.path.exists(path):
            with self._lock:
                self.cached_indices.discard(frame_idx)
                self._dims.pop(frame_idx, None)
            return None
        try:
            with open(path, "rb") as f:
                raw_bytes = f.read()
            if len(raw_bytes) != w * h * 4:
                return None
            info = skia.ImageInfo.Make(w, h, skia.kRGBA_8888_ColorType, skia.kPremul_AlphaType)
            img = skia.Image.MakeRasterData(info, skia.Data.MakeWithCopy(raw_bytes), w * 4)
            return FrameSnapshot(img, self.scene_w, self.scene_h)
        except (OSError, RuntimeError, ValueError):
            return None

    def clear(self) -> None:
        """Stops writer worker and deletes temporary SSD frame files."""
        self._running = False
        try:
            self._write_queue.put_nowait(None)
        except queue.Full:
            pass
        with self._lock:
            self.cached_indices.clear()
            self._dims.clear()
            self._pending.clear()
        try:
            shutil.rmtree(self.cache_dir, ignore_errors=True)
        except OSError:
            pass

    def __del__(self):
        """Ensures temporary cache files are cleaned up on GC."""
        self.clear()


def compute_cache_budget(scene_w: int, scene_h: int, total_frames: int) -> Tuple[int, int]:
    """Determines maximum RAM cache frame count and byte budget without OOM."""
    avail_bytes = 4 * (1024 ** 3)
    if psutil is not None:
        try:
            avail_bytes = psutil.virtual_memory().available
        except OSError:
            pass
    elif os.name == "nt" and hasattr(ctypes, "windll"):
        class _MemStatEx(ctypes.Structure):
            _fields_ = [
                ("dwLength", ctypes.c_ulong), ("dwMemoryLoad", ctypes.c_ulong),
                ("ullTotalPhys", ctypes.c_ulonglong), ("ullAvailPhys", ctypes.c_ulonglong),
                ("ullTotalPageFile", ctypes.c_ulonglong), ("ullAvailPageFile", ctypes.c_ulonglong),
                ("ullTotalVirtual", ctypes.c_ulonglong), ("ullAvailVirtual", ctypes.c_ulonglong),
                ("sullAvailExtendedVirtual", ctypes.c_ulonglong),
            ]
        try:
            st = _MemStatEx()
            st.dwLength = ctypes.sizeof(_MemStatEx)
            if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(st)):
                avail_bytes = st.ullAvailPhys
        except (OSError, AttributeError):
            pass

    ram_budget = max(int(1.5 * (1024 ** 3)), min(int(8.0 * (1024 ** 3)), int(avail_bytes * 0.35)))
    frame_bytes = max(1, scene_w * scene_h * 4)
    max_frames = max(90, ram_budget // frame_bytes)
    return (total_frames + 20, ram_budget) if total_frames <= max_frames else (max_frames, ram_budget)
