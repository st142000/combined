"""Base animated background class, studio color themes, and TPDF dithered backdrop baker."""

from typing import Any, Dict, Optional, Tuple
import numpy as np
import skia

from engine.core.rect import compute_viewport_fit

__all__ = [
    "AnimatedBackground",
    "STUDIO_THEMES",
    "_bake_dithered_backdrop",
    "_resolve_surface_size",
]

STUDIO_THEMES: Dict[str, Dict[str, Tuple[int, int, int]]] = {
    "midnight": {
        "bg": (4, 6, 14),
        "focal": (14, 24, 52),
        "primary": (55, 90, 150),
        "secondary": (25, 42, 75),
        "accent": (90, 160, 240),
    },
    "obsidian": {
        "bg": (7, 8, 10),
        "focal": (20, 22, 27),
        "primary": (80, 85, 95),
        "secondary": (38, 40, 46),
        "accent": (180, 185, 195),
    },
    "deep_indigo": {
        "bg": (6, 5, 16),
        "focal": (22, 16, 50),
        "primary": (85, 68, 145),
        "secondary": (42, 32, 78),
        "accent": (145, 110, 240),
    },
    "emerald_dark": {
        "bg": (3, 7, 6),
        "focal": (9, 26, 22),
        "primary": (35, 98, 76),
        "secondary": (18, 52, 40),
        "accent": (70, 200, 145),
    },
    "warm_charcoal": {
        "bg": (10, 9, 8),
        "focal": (28, 24, 20),
        "primary": (100, 82, 68),
        "secondary": (52, 42, 35),
        "accent": (210, 165, 120),
    },
}


class AnimatedBackground:
    """Base class for all animated procedural backgrounds."""

    def __init__(self, width: int, height: int, scale: Optional[float] = None):
        """Initializes viewport pixel dimensions and scaling factor."""
        self.width = max(1, int(width))
        self.height = max(1, int(height))
        canon_w, canon_h = (1080.0, 1920.0) if self.height > self.width else (1920.0, 1080.0)
        self.scale = (
            float(scale)
            if scale is not None
            else compute_viewport_fit(self.width, self.height, canon_w, canon_h)[0]
        )

    def update(self, dt: float = 0.0):
        """Optional simulation step for dynamic background systems."""

    def draw(self, surface: Any, frame: int = 0, time_sec: Optional[float] = None):
        """Draws the background frame onto ``surface``."""
        raise NotImplementedError


def _resolve_surface_size(surface: Any, fallback_w: int, fallback_h: int) -> Tuple[int, int]:
    """Resolves target ``(width, height)`` for an engine ``Surface``, ``skia.Surface``, or ``skia.Canvas``."""
    w_attr = getattr(surface, "width", None)
    h_attr = getattr(surface, "height", None)
    if w_attr is not None and h_attr is not None:
        sw = w_attr() if callable(w_attr) else w_attr
        sh = h_attr() if callable(h_attr) else h_attr
        if int(sw) > 0 and int(sh) > 0:
            return int(sw), int(sh)
    canvas = getattr(surface, "canvas", surface)
    if hasattr(canvas, "getBaseLayerSize"):
        try:
            sz = canvas.getBaseLayerSize()
            if sz.width() > 0 and sz.height() > 0:
                return int(sz.width()), int(sz.height())
        except (AttributeError, RuntimeError, TypeError):
            pass
    return max(1, int(fallback_w)), max(1, int(fallback_h))


def _bake_dithered_backdrop(
    width: int,
    height: int,
    base_paint: Optional[skia.Paint] = None,
    vignette_paint: Optional[skia.Paint] = None,
    bg_color: Tuple[int, int, int] = (4, 6, 14),
    dither: bool = True,
    seed: int = 1337,
) -> skia.Surface:
    """Renders full-screen background + optional vignette into a deterministic TPDF-dithered Skia Surface."""
    w_int = max(1, int(round(width)))
    h_int = max(1, int(round(height)))
    bake_surf = skia.Surface(w_int, h_int)
    bake_canvas = bake_surf.getCanvas()

    if base_paint is not None:
        bake_canvas.drawPaint(base_paint)
    else:
        bake_canvas.drawColor(skia.ColorSetARGB(255, *bg_color))

    if vignette_paint is not None:
        bake_canvas.drawPaint(vignette_paint)

    if dither:
        raw_snap = bake_surf.makeImageSnapshot()
        arr = np.array(raw_snap, copy=True)
        rng = np.random.default_rng(int(seed))
        noise = (rng.random((h_int, w_int, 1), dtype=np.float32) + rng.random((h_int, w_int, 1), dtype=np.float32) - 1.0) * 1.5
        arr[:, :, :3] = np.clip(arr[:, :, :3].astype(np.float32) + noise, 0, 255).astype(np.uint8)
        dither_surf = skia.Surface(w_int, h_int)
        dither_surf.getCanvas().drawImage(skia.Image.fromarray(arr, raw_snap.colorType()), 0.0, 0.0)
        return dither_surf

    return bake_surf
