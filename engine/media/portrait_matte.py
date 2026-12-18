"""
engine/media/portrait_matte.py
Phase 6 — Optional Talking-Head Portrait Matting & Color-Temperature Matching.

Extracts clean foreground alpha mattes from talking-head footage/images so
subjects sit naturally inside dark-world Skia compositions:
  - Uses `rembg` when installed (deep matting).
  - Falls back cleanly to OpenCV GrabCut + morphological feathering or chroma-key
    when optional `rembg` is unavailable.
  - Matches foreground skin/highlight color temperature toward a target scene RGB.
"""

from __future__ import annotations

from typing import Optional, Tuple

import cv2
import numpy as np
import skia

from engine.core.surface import Surface

__all__ = ["PortraitMatte", "match_color_temperature"]


def match_color_temperature(
    rgba: np.ndarray,
    scene_bg_rgb: Tuple[int, int, int] = (5, 8, 18),
    strength: float = 0.28,
) -> np.ndarray:
    """
    Subtly shifts shadows and rim highlights of a foreground RGBA cutout toward
    ``scene_bg_rgb`` color temperature while preserving natural midtone skin tones.
    """
    s = max(0.0, min(1.0, float(strength)))
    if s <= 1e-4:
        return rgba

    out = rgba.copy()
    rgb = out[:, :, :3].astype(np.float32)
    luma = (0.299 * rgb[:, :, 0] + 0.587 * rgb[:, :, 1] + 0.114 * rgb[:, :, 2]) / 255.0

    # Stronger atmospheric tint on shadows than midtones
    shadow_weight = np.clip(1.0 - luma * 1.15, 0.15, 1.0)[:, :, None] * s
    bg_arr = np.array(scene_bg_rgb, dtype=np.float32).reshape(1, 1, 3)
    # Normalize bg hue toward subtle tint target (~90..140 range so shadows cool/warm without muddying)
    bg_max = max(1.0, float(np.max(bg_arr)))
    tint_target = np.clip((bg_arr / bg_max) * 110.0, 0.0, 255.0)

    blended = rgb * (1.0 - shadow_weight) + (rgb * 0.65 + tint_target * 0.35) * shadow_weight
    out[:, :, :3] = np.clip(blended, 0.0, 255.0).astype(np.uint8)
    return out


class PortraitMatte:
    """
    Pluggable foreground segmentation & color-temperature integration helper.
    Uses `rembg` if available, else OpenCV GrabCut / chroma-key fallback.
    """

    def __init__(
        self,
        backend: str = "auto",
        feather_px: int = 3,
        chroma_key_rgb: Optional[Tuple[int, int, int]] = None,
        chroma_tolerance: float = 42.0,
    ) -> None:
        self.backend = backend.lower()
        self.feather_px = max(0, int(feather_px))
        self.chroma_key_rgb = chroma_key_rgb
        self.chroma_tolerance = float(chroma_tolerance)
        self._rembg_remove = None

        if self.backend in ("auto", "rembg"):
            try:
                from rembg import remove  # type: ignore[import-not-found]
                self._rembg_remove = remove
                self._active_backend = "rembg"
            except ImportError:
                self._active_backend = "chroma" if chroma_key_rgb is not None else "grabcut"
        elif self.backend == "chroma":
            self._active_backend = "chroma"
        else:
            self._active_backend = "grabcut"

    @property
    def active_backend(self) -> str:
        return self._active_backend

    def extract_matte(
        self,
        rgb_or_rgba: np.ndarray,
        target_bg_rgb: Optional[Tuple[int, int, int]] = None,
        temp_strength: float = 0.25,
    ) -> np.ndarray:
        """
        Removes background from an RGB/RGBA uint8 image and returns uint8 RGBA
        with feathered alpha channel and optional scene color-temperature matching.
        """
        arr = np.asarray(rgb_or_rgba, dtype=np.uint8)
        rgb = arr[:, :, :3] if arr.shape[2] >= 3 else cv2.cvtColor(arr, cv2.COLOR_GRAY2RGB)

        if self._active_backend == "rembg" and self._rembg_remove is not None:
            from PIL import Image
            pil_out = self._rembg_remove(Image.fromarray(rgb))
            rgba = np.asarray(pil_out.convert("RGBA"), dtype=np.uint8)
        elif self._active_backend == "chroma" and self.chroma_key_rgb is not None:
            key = np.array(self.chroma_key_rgb, dtype=np.float32).reshape(1, 1, 3)
            dist = np.linalg.norm(rgb.astype(np.float32) - key, axis=2)
            alpha = np.clip((dist - self.chroma_tolerance * 0.7) / max(1.0, self.chroma_tolerance * 0.6), 0.0, 1.0)
            rgba = np.dstack([rgb, (alpha * 255.0).astype(np.uint8)])
        else:
            rgba = self._grabcut_matte(rgb)

        if self.feather_px > 0:
            k = self.feather_px * 2 + 1
            rgba[:, :, 3] = cv2.GaussianBlur(rgba[:, :, 3], (k, k), 0)

        if target_bg_rgb is not None:
            rgba = match_color_temperature(rgba, scene_bg_rgb=target_bg_rgb, strength=temp_strength)
        return rgba

    def _grabcut_matte(self, rgb: np.ndarray) -> np.ndarray:
        """Center-weighted OpenCV GrabCut fallback when rembg is absent."""
        h, w = rgb.shape[:2]
        mask = np.zeros((h, w), np.uint8)
        rect = (
            max(1, int(w * 0.14)),
            max(1, int(h * 0.06)),
            max(2, int(w * 0.72)),
            max(2, int(h * 0.90)),
        )
        bg_model = np.zeros((1, 65), np.float64)
        fg_model = np.zeros((1, 65), np.float64)
        try:
            cv2.grabCut(rgb, mask, rect, bg_model, fg_model, 3, cv2.GC_INIT_WITH_RECT)
            fg = np.where((mask == cv2.GC_FGD) | (mask == cv2.GC_PR_FGD), 255, 0).astype(np.uint8)
        except Exception:
            fg = np.full((h, w), 255, dtype=np.uint8)
        return np.dstack([rgb, fg])

    def to_surface(
        self,
        rgb_or_rgba: np.ndarray,
        target_bg_rgb: Optional[Tuple[int, int, int]] = None,
    ) -> Surface:
        """Returns a transparent Skia ``Surface`` containing the matted portrait."""
        rgba = self.extract_matte(rgb_or_rgba, target_bg_rgb=target_bg_rgb)
        return Surface.from_numpy(rgba)
