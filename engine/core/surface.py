"""
High-performance Google Skia CPU Raster Surface and Drawing Canvas.
Primary visual buffer of the engine featuring subpixel anti-aliasing,
vector image filters, and direct C++ snapshot streaming to FFmpeg.
"""

import math
import os
from typing import Any, List, Optional, Tuple, Union
import numpy as np
import skia

from engine.core._surface_domain import _SurfaceDomainMixin
from engine.core._surface_forensics import _SurfaceForensicsMixin
from engine.core._surface_glow import (
    _SurfaceGlowMixin,
    _extract_rgb_float,
    _norm_alpha,
    _parse_color,
    make_smooth_radial_glow_shader,
)
from engine.core._surface_primitives import _SurfacePrimitivesMixin
from engine.core._rect_anchors import RECT_ANCHOR_ATTRS
from engine.core.rect import Rect

__all__ = ["Surface", "_extract_rgb_float", "_parse_color", "make_smooth_radial_glow_shader"]

_BLEND_MODE_NAMES = {
    "plus": skia.BlendMode.kPlus,
    "add": skia.BlendMode.kPlus,
    "dst_out": skia.BlendMode.kDstOut,
    "modulate": skia.BlendMode.kModulate,
    "multiply": skia.BlendMode.kMultiply,
    "darken": skia.BlendMode.kDarken,
    "lighten": skia.BlendMode.kLighten,
    "src": skia.BlendMode.kSrc,
    "src_over": skia.BlendMode.kSrcOver,
}


def _resolve_blend_mode(blend_mode: Optional[Any]) -> Optional[skia.BlendMode]:
    """Normalize a ``skia.BlendMode`` enum or string name."""
    if blend_mode is None or isinstance(blend_mode, skia.BlendMode):
        return blend_mode
    key = str(blend_mode).strip().lower()
    if key in _BLEND_MODE_NAMES:
        return _BLEND_MODE_NAMES[key]
    raise ValueError(f"Unsupported blend_mode: {blend_mode!r}")


class _LayerAlphaContext:
    """Context manager automatically restoring Skia canvas saveLayer state."""

    __slots__ = ("surface",)

    def __init__(self, surface: "Surface"):
        """Bind layer context to ``surface``."""
        self.surface = surface

    def __enter__(self):
        """Return target surface on context entry."""
        return self.surface

    def __exit__(self, exc_type, exc_val, exc_tb):
        """Restore saved canvas layer state on exit."""
        del exc_type, exc_val, exc_tb
        self.surface.restore()


def _resolve_blit_paint(
    source: Any, alpha: float, blend_mode: Optional[Any],
) -> Tuple[skia.Paint, float]:
    """Build configured ``skia.Paint`` and effective opacity for ``blit``."""
    paint = skia.Paint()
    resolved_blend = _resolve_blend_mode(blend_mode)
    if resolved_blend is not None:
        paint.setBlendMode(resolved_blend)
    elif not getattr(source, "transparent", True):
        paint.setBlendMode(skia.BlendMode.kSrc)

    src_alpha = getattr(source, "_alpha", 1.0)
    caller_alpha = _norm_alpha(alpha)
    eff_alpha = max(0.0, min(1.0, caller_alpha * src_alpha))
    if eff_alpha < 1.0:
        paint.setAlphaf(float(eff_alpha))
        if resolved_blend is None and not getattr(source, "transparent", True):
            paint.setBlendMode(skia.BlendMode.kSrcOver)
    return paint, eff_alpha


def _extract_blit_image(source: Any) -> Optional[Tuple[skia.Image, float, float]]:
    """Convert ``Surface``, ``skia.Image``, or ``np.ndarray`` into an immutable Skia image."""
    if isinstance(source, Surface):
        return source.surface.makeImageSnapshot(), float(source.width), float(source.height)
    if isinstance(source, skia.Image):
        return source, float(source.width()), float(source.height())
    if isinstance(source, np.ndarray):
        arr = source
        if arr.ndim == 2:
            arr = np.stack([arr] * 3 + [np.full_like(arr, 255)], axis=-1)
        elif arr.shape[2] == 3:
            arr = np.concatenate([arr, np.full((arr.shape[0], arr.shape[1], 1), 255, dtype=arr.dtype)], axis=-1)
        img = skia.Image.fromarray(arr, skia.ColorType.kRGBA_8888_ColorType)
        return img, float(img.width()), float(img.height())
    if hasattr(source, "surface"):
        img = source.surface.makeImageSnapshot()
        return img, float(img.width()), float(img.height())
    return None


class Surface(_SurfacePrimitivesMixin, _SurfaceGlowMixin, _SurfaceForensicsMixin, _SurfaceDomainMixin):
    """Hardware-independent CPU raster surface backed by Google Skia."""

    def __init__(
        self,
        width: int,
        height: int,
        transparent: bool = True,
    ):
        """Allocate a premultiplied N32 Skia raster surface with cached readback descriptors."""
        self.width, self.height = max(1, int(width)), max(1, int(height))

        info = skia.ImageInfo.MakeN32Premul(self.width, self.height)
        self.surface = skia.Surface.MakeRaster(info) or skia.Surface(self.width, self.height)
        self.canvas = self.surface.getCanvas()
        self._alpha = 1.0
        self.transparent = bool(transparent)
        self.scene = None
        self._drawn_attributions = set()
        self._pending_attributions = []
        self._attribution_next_y = None
        self._last_time_sec: Optional[float] = None
        self._info_bgra = skia.ImageInfo.Make(self.width, self.height, skia.ColorType.kBGRA_8888_ColorType, skia.AlphaType.kPremul_AlphaType)
        self._info_rgba = skia.ImageInfo.Make(self.width, self.height, skia.ColorType.kRGBA_8888_ColorType, skia.AlphaType.kPremul_AlphaType)
        self.canvas.clear(skia.ColorSetARGB(0, 0, 0, 0) if self.transparent else skia.ColorSetARGB(255, 22, 26, 38))

    def set_alpha(self, alpha: Optional[Union[int, float]]) -> None:
        """Set surface opacity multiplier (``0-255`` or ``0.0-1.0``)."""
        if alpha is None:
            self._alpha = 1.0
        else:
            self._alpha = _norm_alpha(alpha)

    def get_alpha(self) -> int:
        """Return integer surface opacity in ``[0, 255]``."""
        return int(self._alpha * 255)

    def get_size(self) -> Tuple[int, int]:
        """Return ``(width, height)`` pixel tuple."""
        return (self.width, self.height)

    def get_width(self) -> int:
        """Return surface width in pixels."""
        return self.width

    def get_height(self) -> int:
        """Return surface height in pixels."""
        return self.height

    @property
    def image(self) -> skia.Image:
        """Return an immutable ``skia.Image`` snapshot of the surface."""
        return self.surface.makeImageSnapshot()

    @property
    def skia_surface(self) -> skia.Surface:
        """Return underlying native ``skia.Surface`` handle."""
        return self.surface

    def get_rect(self, **kwargs) -> Rect:
        """Return ``Rect(0, 0, width, height)`` with optional anchor overrides."""
        unknown = set(kwargs) - RECT_ANCHOR_ATTRS
        if unknown:
            raise TypeError(f"Surface.get_rect() got unexpected anchor keyword(s): {', '.join(sorted(unknown))}")
        r = Rect(0, 0, self.width, self.height)
        for k, v in kwargs.items():
            setattr(r, k, v)
        return r

    def get_bounding_rect(self, min_alpha: int = 1) -> Rect:
        """Compute tight bounding ``Rect`` containing pixels with alpha >= ``min_alpha``."""
        arr = self.to_numpy()
        pts = np.argwhere(arr[:, :, 3] >= min_alpha)
        if pts.size == 0:
            return Rect(0, 0, self.width, self.height)
        min_y, min_x = pts.min(axis=0)
        max_y, max_x = pts.max(axis=0)
        return Rect(int(min_x), int(min_y), int(max_x - min_x + 1), int(max_y - min_y + 1))

    def fill(
        self,
        color: Any,
        rect: Optional[Union[Rect, Tuple[float, float, float, float]]] = None,
        blend_mode: Optional[Any] = None,
    ) -> None:
        """Fill the entire surface or ``rect`` with ``color``."""
        if rect is not None:
            self.draw_rect(rect, color)
            return
        sk_col = _parse_color(color, self._alpha)
        resolved_blend = _resolve_blend_mode(blend_mode)
        if resolved_blend is not None:
            self.canvas.drawPaint(skia.Paint(Color=sk_col, BlendMode=resolved_blend))
            return
        self.canvas.clear(sk_col)
        self._drawn_attributions.clear()
        self._pending_attributions.clear()
        self._attribution_next_y = None
        self.transparent = not ((sk_col >> 24) == 255 and self._alpha >= 1.0)

    def clear(self, color: Any = (0, 0, 0, 0)) -> None:
        """Clear surface pixels to ``color`` and reset per-frame attribution tracking."""
        self.fill(color)

    def _copy_meta_to(self, dst: "Surface") -> "Surface":
        """Propagates opacity, attribution metadata, and frame clock onto derived copies."""
        dst._alpha = self._alpha
        dst._last_time_sec = self._last_time_sec
        notices = getattr(self, "_attribution_notices", None)
        if notices:
            dst._attribution_notices = notices
        return dst

    def copy(self) -> "Surface":
        """Create an independent pixel copy of this surface."""
        new_surf = Surface(self.width, self.height, transparent=self.transparent)
        new_surf.canvas.drawImage(self.surface.makeImageSnapshot(), 0, 0)
        return self._copy_meta_to(new_surf)

    @classmethod
    def load(cls, path: str) -> "Surface":
        """Load an image file (PNG, JPG, WebP) into a ``Surface``."""
        if not os.path.exists(path):
            raise FileNotFoundError(f"Image file not found: {path}")
        img = skia.Image.open(path)
        if img is None:
            raise ValueError(f"Could not decode image from: {path}")
        surf = cls(img.width(), img.height(), transparent=True)
        surf.canvas.drawImage(img, 0, 0)
        return surf

    def save(self, path: str, format_type: str = "png", quality: int = 100) -> bool:
        """Encode and save surface contents to disk as PNG or JPEG."""
        img = self.surface.makeImageSnapshot()
        fmt_key = str(format_type).upper()
        fmt = skia.EncodedImageFormat.kPNG if fmt_key == "PNG" else skia.EncodedImageFormat.kJPEG
        data = img.encodeToData(fmt, int(quality))
        if data is None:
            return False
        with open(path, "wb") as f:
            f.write(bytes(data))
        return True

    def save_layer_alpha(self, bounds: Any = None, alpha: int = 255) -> _LayerAlphaContext:
        """Save an offscreen alpha-blended canvas layer and return context guard."""
        sk_bounds = None
        if bounds is not None:
            if isinstance(bounds, (int, float)) and alpha == 255:
                alpha, bounds = int(bounds), None
            elif isinstance(bounds, skia.Rect):
                sk_bounds = bounds
            elif isinstance(bounds, (Rect, tuple, list)) and len(bounds) >= 4:
                sk_bounds = skia.Rect.MakeXYWH(float(bounds[0]), float(bounds[1]), float(bounds[2]), float(bounds[3]))
        self.canvas.saveLayerAlpha(sk_bounds, max(0, min(255, int(alpha))))
        return _LayerAlphaContext(self)

    def restore(self) -> None:
        """Restore the most recent canvas state."""
        self.canvas.restore()

    def draw(self, dest_surface: Any, x: float = 0.0, y: float = 0.0, paint: Optional[skia.Paint] = None) -> None:
        """Draw this surface onto a ``skia.Canvas`` or another ``Surface``."""
        if hasattr(dest_surface, "canvas"):
            dest_surface.blit(self, (x, y))
        elif hasattr(dest_surface, "drawImage"):
            dest_surface.drawImage(self.surface.makeImageSnapshot(), float(x), float(y), paint=paint)

    def get_at(self, pos: Tuple[int, int]) -> Tuple[int, int, int, int]:
        """Return unpremultiplied ``(r, g, b, a)`` tuple at pixel ``pos``."""
        x, y = int(pos[0]), int(pos[1])
        if x < 0 or x >= self.width or y < 0 or y >= self.height:
            return (0, 0, 0, 0)
        pm = skia.Pixmap()
        if self.surface.peekPixels(pm):
            col = pm.getColor(x, y)
            return (skia.ColorGetR(col), skia.ColorGetG(col), skia.ColorGetB(col), skia.ColorGetA(col))
        buf = bytearray(4)
        if self.surface.readPixels(skia.ImageInfo.Make(1, 1, skia.kRGBA_8888_ColorType, skia.kUnpremul_AlphaType), buf, 4, x, y):
            return (buf[0], buf[1], buf[2], buf[3])
        return (0, 0, 0, 0)

    def set_at(self, pos: Tuple[float, float], color: Any) -> None:
        """Paint a single pixel rectangle at ``pos``."""
        self.draw_rect(Rect(float(pos[0]), float(pos[1]), 1.0, 1.0), color)

    def blit(
        self,
        source: Any,
        dest: Union[Tuple[float, float], Rect, Tuple[float, float, float, float]],
        area: Optional[Union[Rect, Tuple[float, float, float, float]]] = None,
        alpha: float = 1.0,
        blend_mode: Optional[Any] = None,
    ) -> Rect:
        """Blit a surface, ``skia.Image``, or NumPy array onto this canvas."""
        dx, dy = (float(dest[0]), float(dest[1])) if isinstance(dest, (Rect, tuple, list)) else (0.0, 0.0)
        if isinstance(source, (tuple, list)) and source:
            source = source[0]
        resolved_blend = _resolve_blend_mode(blend_mode)
        paint, eff_alpha = _resolve_blit_paint(source, alpha, resolved_blend)
        if eff_alpha <= 0.0 and (resolved_blend is None or resolved_blend == skia.BlendMode.kSrcOver):
            return Rect(dx, dy, float(getattr(source, "width", 0.0)), float(getattr(source, "height", 0.0)))
        extracted = _extract_blit_image(source)
        if extracted is None:
            return Rect(dx, dy, 0.0, 0.0)
        img, sw, sh = extracted
        sampling = skia.SamplingOptions(skia.FilterMode.kLinear, skia.MipmapMode.kLinear)
        if area is not None:
            area_rect = area if isinstance(area, Rect) else Rect(area)
            src_r = skia.Rect(float(area_rect.left), float(area_rect.top), float(area_rect.right), float(area_rect.bottom))
            dst_r = skia.Rect(dx, dy, dx + area_rect.width, dy + area_rect.height)
            self.canvas.drawImageRect(img, src_r, dst_r, sampling, paint)
            out_rect = Rect(dx, dy, float(area_rect.width), float(area_rect.height))
        else:
            self.canvas.drawImage(img, dx, dy, sampling, paint)
            out_rect = Rect(dx, dy, sw, sh)
        self._propagate_source_attributions(source, eff_alpha)
        return out_rect

    def _propagate_source_attributions(self, source: Any, eff_alpha: float) -> None:
        """Forwards any ``_attribution_notices`` carried by ``source`` onto this surface."""
        notices = getattr(source, "_attribution_notices", None)
        if not notices or eff_alpha <= 0.01:
            return
        from engine.biology.human_anatomy.tools.attribution import draw_anatomy_attribution
        for raw_text in notices:
            draw_anatomy_attribution(self, alpha=eff_alpha, attribution_override=str(raw_text))

    def read_pixels(self, dst_buffer: bytearray, color_type: str = "RGBA") -> bool:
        """Read surface pixels directly into reusable ``dst_buffer``."""
        ct_upper = str(color_type).upper()
        attr, sk_ct = ("_info_bgra", skia.ColorType.kBGRA_8888_ColorType) if ct_upper == "BGRA" else ("_info_rgba", skia.ColorType.kRGBA_8888_ColorType)
        info = getattr(self, attr, None)
        if info is None or info.width() != self.width or info.height() != self.height:
            info = skia.ImageInfo.Make(self.width, self.height, sk_ct, skia.AlphaType.kPremul_AlphaType)
            setattr(self, attr, info)
        return self.surface.readPixels(info, dst_buffer, self.width * 4, 0, 0)

    def to_bytes(self, color_type: str = "RGBA", dst_buffer: Optional[bytearray] = None) -> Union[bytes, bytearray]:
        """Serialize surface pixels into a raw byte buffer."""
        ct_upper = str(color_type).upper()
        if dst_buffer is not None and self.read_pixels(dst_buffer, color_type=ct_upper):
            return dst_buffer
        ct = skia.ColorType.kBGRA_8888_ColorType if ct_upper == "BGRA" else skia.ColorType.kRGBA_8888_ColorType
        buf = bytearray(self.width * self.height * 4)
        if self.surface.readPixels(skia.ImageInfo.Make(self.width, self.height, ct, skia.AlphaType.kPremul_AlphaType), buf, self.width * 4, 0, 0):
            return bytes(buf)
        return self.surface.makeImageSnapshot().toarray(colorType=ct).tobytes()

    def to_numpy(self) -> np.ndarray:
        """Return pixel contents as an ``(H, W, 4)`` uint8 NumPy array."""
        return self.surface.makeImageSnapshot().toarray(colorType=skia.ColorType.kRGBA_8888_ColorType)

    @classmethod
    def from_bytes(
        cls,
        data: bytes,
        width: Union[int, Tuple[int, int]],
        height: Optional[Union[int, str]] = None,
        color_type: str = "RGBA",
        alpha_type: str = "premul",
        copy: bool = False,
    ) -> "Surface":
        """Create a ``Surface`` from raw RGBA/BGRA byte storage."""
        if isinstance(width, (tuple, list)):
            if isinstance(height, str):
                color_type = height
            w, h = max(1, int(width[0])), max(1, int(width[1]))
        else:
            w, h = max(1, int(width)), max(1, int(height if height is not None else 1))
        ct = skia.ColorType.kRGBA_8888_ColorType if color_type == "RGBA" else skia.ColorType.kBGRA_8888_ColorType
        at = skia.AlphaType.kPremul_AlphaType if alpha_type == "premul" else skia.AlphaType.kUnpremul_AlphaType
        if color_type in ("RGBA", "BGRA", "N32") and isinstance(data, (bytearray, memoryview)):
            try:
                raster_surf = skia.Surface.MakeRasterDirect(skia.ImageInfo.Make(w, h, ct, at), data)
                if raster_surf is not None:
                    surf = cls.__new__(cls)
                    surf.width, surf.height, surf.surface, surf.canvas = w, h, raster_surf, raster_surf.getCanvas()
                    surf._backing_buffer, surf._alpha, surf.transparent, surf.scene = data, 1.0, True, None
                    surf._drawn_attributions, surf._pending_attributions = set(), []
                    surf._attribution_next_y = None
                    surf._last_time_sec = None
                    return surf
            except (RuntimeError, TypeError, ValueError, BufferError):
                pass
        surf = cls(w, h, transparent=True)
        img = skia.Image.frombytes(data, (w, h), ct, at, copy=copy)
        if img:
            surf.canvas.drawImage(img, 0, 0)
        return surf

    @classmethod
    def from_numpy(cls, arr: np.ndarray) -> "Surface":
        """Create a ``Surface`` from a 2D grayscale, RGB, or RGBA NumPy array."""
        h, w = arr.shape[:2]
        surf = cls(w, h, transparent=True)
        if arr.ndim == 2:
            arr = np.stack([arr] * 3 + [np.full_like(arr, 255)], axis=-1)
        elif arr.shape[2] == 3:
            arr = np.concatenate([arr, np.full((h, w, 1), 255, dtype=arr.dtype)], axis=-1)
        img = skia.Image.fromarray(np.ascontiguousarray(arr, dtype=np.uint8), skia.ColorType.kRGBA_8888_ColorType)
        if img:
            surf.canvas.drawImage(img, 0, 0)
        return surf

    @classmethod
    def from_file(cls, path: str) -> "Surface":
        """Create a ``Surface`` decoded from image file ``path``."""
        img = skia.Image.open(path)
        if img is None:
            raise FileNotFoundError(f"Could not load image from {path}")
        surf = cls(img.width(), img.height(), transparent=True)
        surf.canvas.drawImage(img, 0, 0)
        return surf

    def scale(self, new_width: Union[int, Tuple[int, int], List[int]], new_height: Optional[int] = None) -> "Surface":
        """Return a Mitchell-filtered rescaled copy of this surface."""
        if isinstance(new_width, (tuple, list)):
            new_w, new_h = max(1, int(new_width[0])), max(1, int(new_width[1]))
        elif new_height is not None:
            new_w, new_h = max(1, int(new_width)), max(1, int(new_height))
        else:
            raise TypeError("scale() requires either (w, h) or two arguments w, h")
        if new_w == self.width and new_h == self.height:
            return self.copy()
        scaled = Surface(new_w, new_h, transparent=self.transparent)
        scaled.canvas.drawImageRect(self.surface.makeImageSnapshot(), skia.Rect(0, 0, new_w, new_h), skia.SamplingOptions(skia.CubicResampler.Mitchell()))
        return self._copy_meta_to(scaled)

    def rotate(self, degrees: float) -> "Surface":
        """Return a counter-clockwise rotated copy sized to fit the rotated bounds."""
        rad = math.radians(degrees)
        sin_a, cos_a = abs(math.sin(rad)), abs(math.cos(rad))
        new_w = max(1, int(math.ceil(self.width * cos_a + self.height * sin_a)))
        new_h = max(1, int(math.ceil(self.width * sin_a + self.height * cos_a)))
        rot = Surface(new_w, new_h, transparent=True)
        rot.canvas.save()
        rot.canvas.translate(new_w / 2.0, new_h / 2.0)
        rot.canvas.rotate(-degrees)
        rot.canvas.drawImage(self.surface.makeImageSnapshot(), -self.width / 2.0, -self.height / 2.0)
        rot.canvas.restore()
        return self._copy_meta_to(rot)
