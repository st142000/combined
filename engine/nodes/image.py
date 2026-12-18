"""
engine.nodes.image
~~~~~~~~~~~~~~~~~~
Image rendering node utilizing Google Skia surfaces, supporting scale,
rotation, and hardware alpha blending.
"""

from __future__ import annotations

from typing import Optional, Tuple
import skia
from engine.core.surface import Surface
from engine.nodes.node import Node, normalize_opacity

__all__ = ["ImageNode"]


class ImageNode(Node):
    """
    Image node with Skia vector loading, scale, rotation, and alpha support.
    """

    def __init__(self, path: str = "", size: Optional[Tuple[int, int]] = None, **kwargs):
        """Initialize instance state."""
        super().__init__(**kwargs)
        self.path = path
        self.size = size
        self._surface: Optional[Surface] = None

    def load(self):
        """Load the backing raster image from a file path, Skia image, or surface."""
        if isinstance(self.path, Surface):
            self._surface = self.path
            if self.size:
                self._surface = self._surface.scale(self.size[0], self.size[1])
            return
        if isinstance(self.path, skia.Image):
            w, h = self.path.width(), self.path.height()
            self._surface = Surface(w, h, transparent=True)
            self._surface.canvas.drawImage(self.path, 0.0, 0.0)
            if self.size:
                self._surface = self._surface.scale(self.size[0], self.size[1])
            return
        try:
            self._surface = Surface.from_file(self.path)
            if self.size:
                self._surface = self._surface.scale(self.size[0], self.size[1])
        except (OSError, RuntimeError, TypeError, ValueError) as exc:
            print(f"  ✗ Error loading image {self.path}: {exc}")
            w, h = self.size if self.size else (100, 100)
            self._surface = Surface(w, h, transparent=False)
            self._surface.fill((100, 100, 100, 255))

    def get_width(self) -> float:
        """Return the scaled logical width of the loaded image."""
        if self._surface is None:
            self.load()
        return float(self._surface.get_width() * self.scale)

    def get_height(self) -> float:
        """Return the scaled logical height of the loaded image."""
        if self._surface is None:
            self.load()
        return float(self._surface.get_height() * self.scale)

    def draw(self, surface: Surface, camera=None):
        """Draw the image node onto ``surface`` through the resolved transform."""
        if not self.visible or self.opacity <= 0:
            return
        if self._surface is None:
            self.load()

        cx, cy, sc = self.resolve_screen_transform(surface, camera)

        canvas = surface.canvas
        canvas.save()
        canvas.translate(float(cx), float(cy))
        if self.rotation != 0:
            canvas.rotate(-float(self.rotation))
        if sc != 1.0:
            canvas.scale(float(sc), float(sc))

        img = self._surface.surface.makeImageSnapshot()
        paint = skia.Paint()
        alpha = normalize_opacity(self.opacity)
        if alpha < 1.0:
            paint.setAlphaf(float(alpha))
        try:
            canvas.drawImage(img, -self._surface.width * 0.5, -self._surface.height * 0.5, skia.SamplingOptions(skia.FilterMode.kLinear), paint)
        finally:
            canvas.restore()
        if hasattr(surface, "_propagate_source_attributions"):
            surface._propagate_source_attributions(self._surface, float(alpha))
