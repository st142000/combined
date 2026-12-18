"""Shared ModernGL context management and CPU NumPy post-processing fallback."""

import contextlib
import ctypes
import os
import sys
import threading
from typing import Any, Dict, List, Optional, Tuple
import numpy as np
import skia

from engine.core import Surface
from ._pp_config import PostProcessingConfig
from .dof import apply_depth_of_field
from .grain import draw_film_grain

try:
    import moderngl
except (ImportError, OSError) as _MGL_IMPORT_ERR:
    moderngl = None
    _MODERGL_IMPORT_MSG: Optional[str] = str(_MGL_IMPORT_ERR)
else:
    _MODERGL_IMPORT_MSG = None

try:
    import cv2
except (ImportError, OSError):
    cv2 = None

_GL_ERRORS: Tuple[type, ...] = (
    (RuntimeError, OSError, ValueError, TypeError, AttributeError, moderngl.Error)
    if moderngl is not None and hasattr(moderngl, "Error")
    else (RuntimeError, OSError, ValueError, TypeError, AttributeError)
)
# glcontext C-extension raises bare builtins.Exception when probing unavailable window systems (e.g. XOpenDisplay).
_GL_BACKEND_PROBE_ERRORS: Tuple[type, ...] = (Exception,)

__all__ = [
    "_GL_CONTEXT_LOCK",
    "_GL_ERRORS",
    "_cpu_post_process",
    "get_hardware_render_info",
    "get_shared_moderngl_context",
    "is_moderngl_available",
    "make_shared_context_current",
    "moderngl",
    "release_shared_context",
    "set_window_gl_sharing",
    "shared_gl_context",
]

_GL_CONTEXT_LOCK = threading.RLock()

if os.environ.get("MODERNGL_SOFTWARE", "").strip() in ("1", "true", "True"):
    os.environ["LIBGL_ALWAYS_SOFTWARE"] = "1"
    os.environ["GALLIUM_DRIVER"] = "llvmpipe"
    os.environ["MESA_LOADER_DRIVER_OVERRIDE"] = "llvmpipe"
    os.environ["MESA_GL_VERSION_OVERRIDE"] = "3.3"
    os.environ["MESA_GLSL_VERSION_OVERRIDE"] = "330"

if sys.platform.startswith("linux"):
    if "DISPLAY" not in os.environ and "WAYLAND_DISPLAY" not in os.environ:
        os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
    os.environ.setdefault("SDL_AUDIODRIVER", "dummy")

_MODERNGL_AVAILABLE: Optional[bool] = None
_SHARED_GL_CONTEXT = None
_CONTEXT_INIT_ERRORS: List[str] = []
_SHARED_GL_HGLRC = None
_SHARED_GL_HDC = None
_SHARED_GL_BOUND_THREAD: Optional[int] = None
_SHARED_GL_WINDOW_ACTIVE: bool = False
_SHARED_GL_ENTRY_DEPTH: int = 0
_SHARED_GL_BACKEND: str = ""


def _init_wgl_lib() -> Any:
    """Initializes 64-bit pointer-safe Windows ``opengl32`` WGL handles when on win32."""
    if sys.platform != "win32":
        return None
    try:
        lib = ctypes.windll.opengl32
        lib.wglGetCurrentContext.restype = ctypes.c_void_p
        lib.wglGetCurrentDC.restype = ctypes.c_void_p
        lib.wglMakeCurrent.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
        lib.wglMakeCurrent.restype = ctypes.c_int
        return lib
    except (AttributeError, OSError):
        return None


_WGL_LIB = _init_wgl_lib()


def set_window_gl_sharing(enabled: bool = True) -> None:
    """Marks whether an interactive GLFW preview window is sharing GPU threads."""
    global _SHARED_GL_WINDOW_ACTIVE, _SHARED_GL_BOUND_THREAD
    with _GL_CONTEXT_LOCK:
        _SHARED_GL_WINDOW_ACTIVE = bool(enabled)
        if _SHARED_GL_WINDOW_ACTIVE and _SHARED_GL_CONTEXT is not None and _SHARED_GL_ENTRY_DEPTH == 0:
            release_shared_context()


def make_shared_context_current() -> bool:
    """Ensures the shared offscreen ModernGL context is active on the calling thread."""
    global _WGL_LIB, _SHARED_GL_BOUND_THREAD
    if _SHARED_GL_CONTEXT is None:
        return False
    tid = threading.get_ident()
    if sys.platform == "win32" and _SHARED_GL_HGLRC and _SHARED_GL_HDC:
        if _SHARED_GL_BOUND_THREAD == tid and not _SHARED_GL_WINDOW_ACTIVE:
            return True
        if _WGL_LIB is None:
            _WGL_LIB = _init_wgl_lib()
        if _WGL_LIB is None:
            return False
        try:
            ok = bool(_WGL_LIB.wglMakeCurrent(_SHARED_GL_HDC, _SHARED_GL_HGLRC))
            if ok:
                _SHARED_GL_BOUND_THREAD = tid
            return ok
        except (OSError, ctypes.ArgumentError, AttributeError):
            return False
    if _SHARED_GL_BOUND_THREAD == tid and (_SHARED_GL_ENTRY_DEPTH > 0 or not _SHARED_GL_WINDOW_ACTIVE):
        return True
    try:
        _SHARED_GL_CONTEXT.__enter__()
        _SHARED_GL_BOUND_THREAD = tid
        return True
    except _GL_ERRORS:
        return False


def release_shared_context() -> bool:
    """Releases the shared ModernGL context cleanly so other threads or GLFW can acquire GL."""
    global _WGL_LIB, _SHARED_GL_BOUND_THREAD
    if not _SHARED_GL_WINDOW_ACTIVE or _SHARED_GL_CONTEXT is None:
        return True
    if sys.platform == "win32":
        if _WGL_LIB is None:
            _WGL_LIB = _init_wgl_lib()
        if _WGL_LIB is None:
            return False
        try:
            ok = bool(_WGL_LIB.wglMakeCurrent(None, None))
            if ok:
                _SHARED_GL_BOUND_THREAD = None
            return ok
        except (OSError, ctypes.ArgumentError, AttributeError):
            return False
    # Only EGL supports safe thread-neutral unbinding via eglMakeCurrent(dpy, 0, 0, 0).
    # X11 GLX __exit__ calls glXMakeCurrent(old_display, ...) which segfaults when old_display is NULL.
    if _SHARED_GL_BACKEND == "egl" and _SHARED_GL_BOUND_THREAD == threading.get_ident():
        try:
            _SHARED_GL_CONTEXT.__exit__(None, None, None)
            _SHARED_GL_BOUND_THREAD = None
            return True
        except _GL_ERRORS:
            return False
    return False


def is_shared_gl_thread_safe() -> bool:
    """Returns True when the active shared ModernGL backend safely supports cross-thread binding."""
    if _SHARED_GL_CONTEXT is None:
        return True
    return _SHARED_GL_BACKEND in ("egl", "wgl")


@contextlib.contextmanager
def shared_gl_context():
    """Thread-safe context manager acquiring ``_GL_CONTEXT_LOCK`` and binding GL context."""
    global _SHARED_GL_ENTRY_DEPTH
    with _GL_CONTEXT_LOCK:
        make_shared_context_current()
        _SHARED_GL_ENTRY_DEPTH += 1
        try:
            yield
        finally:
            _SHARED_GL_ENTRY_DEPTH = max(0, _SHARED_GL_ENTRY_DEPTH - 1)
            if _SHARED_GL_ENTRY_DEPTH == 0:
                release_shared_context()


def _capture_win32_wgl_handles() -> None:
    """Captures active WGL HGLRC and HDC handles on Windows after context creation."""
    global _SHARED_GL_HGLRC, _SHARED_GL_HDC, _WGL_LIB
    if sys.platform != "win32":
        return
    if _WGL_LIB is None:
        _WGL_LIB = _init_wgl_lib()
    if _WGL_LIB is None:
        return
    try:
        _SHARED_GL_HGLRC = _WGL_LIB.wglGetCurrentContext()
        _SHARED_GL_HDC = _WGL_LIB.wglGetCurrentDC()
    except (OSError, AttributeError):
        pass


def get_shared_moderngl_context(require: bool = False):
    """Returns or creates the shared standalone ModernGL context with backend fallback."""
    global _MODERNGL_AVAILABLE, _SHARED_GL_CONTEXT, _CONTEXT_INIT_ERRORS, _SHARED_GL_BOUND_THREAD, _SHARED_GL_BACKEND
    if _SHARED_GL_CONTEXT is not None:
        make_shared_context_current()
        return _SHARED_GL_CONTEXT
    if os.environ.get("MODERNGL_DISABLE", "").strip() in ("1", "true", "True"):
        if require:
            raise RuntimeError("ModernGL was explicitly disabled via MODERNGL_DISABLE environment variable.")
        return None
    if moderngl is None:
        _MODERNGL_AVAILABLE = False
        _CONTEXT_INIT_ERRORS.append(f"ImportError: {_MODERGL_IMPORT_MSG}")
        if require:
            raise RuntimeError("ModernGL package is not installed! Please install it via: pip install moderngl")
        return None

    # Prefer isolated EGL on Linux even when DISPLAY is set, so standalone ModernGL never shares X11 Display* or GLX state with GLFW.
    backends = ({"backend": "egl"}, {}, {"backend": "osmesa"}) if sys.platform == "linux" else ({}, {"backend": "egl"})
    errors: List[str] = []
    for kwargs in backends:
        try:
            ctx = moderngl.create_context(standalone=True, **kwargs)
            if ctx is not None:
                _SHARED_GL_CONTEXT = ctx
                _SHARED_GL_BOUND_THREAD = threading.get_ident()
                if kwargs.get("backend") == "egl":
                    _SHARED_GL_BACKEND = "egl"
                elif sys.platform == "win32":
                    _SHARED_GL_BACKEND = "wgl"
                elif sys.platform == "darwin":
                    _SHARED_GL_BACKEND = "darwin"
                else:
                    _SHARED_GL_BACKEND = "x11"
                _MODERNGL_AVAILABLE = True
                _capture_win32_wgl_handles()
                return _SHARED_GL_CONTEXT
        except _GL_BACKEND_PROBE_ERRORS as exc:
            errors.append(f"{kwargs}: {exc}")

    _CONTEXT_INIT_ERRORS = errors
    _MODERNGL_AVAILABLE = False
    if require:
        raise RuntimeError(
            "Failed to initialize ModernGL hardware GPU or software context. Errors:\n  " + "; ".join(errors)
        )
    return None


def is_moderngl_available(require: bool = False) -> bool:
    """Checks whether ModernGL (hardware GPU or software OpenGL) is available."""
    try:
        return get_shared_moderngl_context(require=require) is not None
    except _GL_ERRORS:
        if require:
            raise
        return False


def _cpu_render_info(device_name: str, backend: str, summary: str, render_mode: str, is_gpu: bool = False) -> Dict[str, Any]:
    """Builds the diagnostic dictionary returned by ``get_hardware_render_info``."""
    return {
        "is_gpu": is_gpu,
        "device_name": device_name,
        "backend": backend,
        "summary": summary,
        "render_mode": render_mode,
    }


def get_hardware_render_info() -> Dict[str, Any]:
    """Returns diagnostic GPU vs CPU rendering status information."""
    cpu_default = _cpu_render_info(
        "CPU Software Rasterizer", "CPU Software Only",
        "No GPU (CPU-Only Mode)", "100% Pure CPU Multi-Core Engine (Zero GPU Dependencies)",
    )
    if not is_moderngl_available(require=False):
        return cpu_default
    try:
        ctx = get_shared_moderngl_context(require=False)
        if ctx is None:
            return cpu_default
        renderer = str(ctx.info.get("GL_RENDERER", "Hardware GPU")).strip()
        version = str(ctx.info.get("GL_VERSION", "")).split()[0] if ctx.info.get("GL_VERSION") else "3.3"
        if any(sw in renderer.lower() for sw in ("llvmpipe", "software", "swrast", "osmesa")):
            return _cpu_render_info(
                renderer, "CPU Software OpenGL", f"No GPU (CPU Software OpenGL: {renderer})",
                "CPU Multi-Core Engine with Mesa Software OpenGL",
            )
        return _cpu_render_info(
            renderer, "GPU Accelerated", f"GPU Active ({renderer} - OpenGL {version})",
            f"Hybrid GPU ({renderer}) + CPU Multi-Core Engine", is_gpu=True,
        )
    except _GL_ERRORS:
        return cpu_default


def _cpu_bloom_pass(
    rgb: np.ndarray,
    w: int,
    h: int,
    cfg: PostProcessingConfig,
    emissive_rgb: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Applies vectorized CPU bright-pass + multi-octave pyramid bloom onto ``rgb``."""
    if emissive_rgb is not None:
        bright = emissive_rgb
    else:
        lum = 0.2126 * rgb[:, :, 0] + 0.7152 * rgb[:, :, 1] + 0.0722 * rgb[:, :, 2]
        bright = np.where(lum[:, :, None] > cfg.bloom_threshold, (lum[:, :, None] - cfg.bloom_threshold) * rgb, 0.0)
    if cv2 is not None:
        acc = np.zeros_like(rgb)
        r_mult = max(0.5, float(getattr(cfg, "bloom_radius", 1.4)))
        for div, weight in ((2, 0.45), (4, 0.40), (8, 0.30), (16, 0.20)):
            sw, sh = max(1, w // div), max(1, h // div)
            small = cv2.resize(bright, (sw, sh), interpolation=cv2.INTER_AREA)
            sigma = max(1.0, 3.0 * r_mult * (max(w, h) / 1920.0) * (8.0 / div + 1.0))
            blur = cv2.GaussianBlur(small, (0, 0), sigmaX=sigma, sigmaY=sigma)
            acc += cv2.resize(blur, (w, h), interpolation=cv2.INTER_LINEAR) * weight
        return rgb + acc * float(cfg.bloom_intensity)
    bloom_surf = np.repeat(np.repeat(bright[::4, ::4], 4, axis=0), 4, axis=1)[:h, :w]
    return rgb + bloom_surf * (cfg.bloom_intensity * 0.5)


def _cpu_vignette_aces_wipe(
    rgb: np.ndarray,
    arr: np.ndarray,
    w: int,
    h: int,
    cfg: PostProcessingConfig,
) -> np.ndarray:
    """Applies CPU radial vignette, exposure/ACES curve, and optional split wipe."""
    scaled = np.maximum(rgb * cfg.exposure, 0.0)
    if cfg.aces_tone_mapping:
        if getattr(cfg, "aces_white_preserve", True):
            lin = np.power(np.clip(scaled, 0.0, 4.0), 2.2)
            k = 0.72
            over = np.maximum(lin - k, 0.0)
            lin_tm = np.minimum(lin, k) + (1.0 - k) * np.tanh(over / (1.0 - k))
            rgb = np.power(np.clip(lin_tm, 0.0, 1.0), 1.0 / 2.2)
        else:
            rgb = np.clip((scaled * (2.51 * scaled + 0.03)) / (scaled * (2.43 * scaled + 0.59) + 0.14), 0.0, 1.0)
    else:
        rgb = np.clip(scaled, 0.0, 1.0)

    if cfg.vignette and cfg.vignette_intensity > 0.0:
        y = np.linspace(-0.5, 0.5, h, dtype=np.float32)[:, None]
        x = np.linspace(-0.5, 0.5, w, dtype=np.float32)[None, :]
        dist = np.sqrt(x * x + y * y)
        edge1 = max(0.41, 0.90 * float(cfg.vignette_roundness))
        t_vig = np.clip((dist - 0.40) / (edge1 - 0.40), 0.0, 1.0)
        smooth_vig = t_vig * t_vig * (3.0 - 2.0 * t_vig)
        vig = 1.0 - smooth_vig * float(cfg.vignette_intensity)
        rgb = rgb * vig[:, :, None]

    if getattr(cfg, "split_wipe", False):
        split_x = int(w * float(getattr(cfg, "split_wipe_pos", 0.5)))
        raw_rgb = arr[:, :, :3].astype(np.float32) / 255.0
        rgb[:, :split_x, :] = raw_rgb[:, :split_x, :]
        if 0 < split_x < w:
            rgb[:, max(0, split_x - 1):min(w, split_x + 1), :] = 1.0
    return rgb


def _cpu_directional_blur(rgb: np.ndarray, w: int, h: int, cfg: PostProcessingConfig) -> np.ndarray:
    """Applies fast directional velocity blur in CPU fallback when ``directional_blur`` > 0."""
    dir_b = float(getattr(cfg, "directional_blur", 0.0))
    if dir_b <= 0.25 or cv2 is None:
        return rgb
    scale_f = min(w / 1920.0, h / 1080.0)
    k = max(3, int(round(dir_b * max(0.25, scale_f))) | 1)
    kernel = np.zeros((k, k), dtype=np.float32)
    kernel[k // 2, :] = 1.0
    ang = float(getattr(cfg, "directional_blur_angle", 0.0))
    if abs(ang) > 0.1:
        rot_m = cv2.getRotationMatrix2D((k * 0.5 - 0.5, k * 0.5 - 0.5), -ang, 1.0)
        kernel = cv2.warpAffine(kernel, rot_m, (k, k))
    ksum = float(kernel.sum())
    if ksum > 1e-6:
        kernel /= ksum
    return cv2.filter2D(rgb, -1, kernel, borderType=cv2.BORDER_REPLICATE)


def _cpu_post_process(
    surface: Any,
    cfg: PostProcessingConfig,
    time_sec: float = 0.0,
    emissive_surface: Optional[Any] = None,
) -> Any:
    """Pure CPU fallback post-processing pipeline using vectorized NumPy & OpenCV."""
    w, h = surface.get_size()
    arr = surface.to_numpy() if hasattr(surface, "to_numpy") else np.zeros((h, w, 4), dtype=np.uint8)
    rgb = arr[:, :, :3].astype(np.float32) / 255.0

    rgb = _cpu_directional_blur(rgb, w, h, cfg)

    if cfg.bloom and cfg.bloom_intensity > 0.0:
        em_rgb = None
        if emissive_surface is not None and hasattr(emissive_surface, "to_numpy"):
            em_rgb = emissive_surface.to_numpy()[:, :, :3].astype(np.float32) / 255.0
        rgb = _cpu_bloom_pass(rgb, w, h, cfg, emissive_rgb=em_rgb)
    rgb = _cpu_vignette_aces_wipe(rgb, arr, w, h, cfg)

    out_arr = (np.clip(rgb, 0.0, 1.0) * 255.0).astype(np.uint8)
    rgba_out = np.ascontiguousarray(np.concatenate([out_arr, arr[:, :, 3:4]], axis=-1))
    out_surf = Surface.from_numpy(rgba_out)

    if getattr(cfg, "dof", False) and getattr(cfg, "dof_max_blur", 0.0) > 0.5:
        apply_depth_of_field(
            out_surf,
            focus_y=float(getattr(cfg, "dof_focus_depth", 0.55)),
            focal_range=float(getattr(cfg, "dof_focal_range", 0.22)),
            max_blur=float(getattr(cfg, "dof_max_blur", 14.0)),
            angle_deg=float(getattr(cfg, "dof_angle_deg", 0.0)),
            bokeh_boost=float(getattr(cfg, "dof_bokeh_boost", 1.4)),
            aperture_blades=int(getattr(cfg, "dof_aperture_blades", 6)),
        )
    if cfg.film_grain > 0.0001:
        draw_film_grain(out_surf.canvas, rect=skia.Rect(0, 0, w, h), intensity=cfg.film_grain, time_sec=time_sec)
    return out_surf
