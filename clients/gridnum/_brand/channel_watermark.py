"""
Gridnum Brand Identity — Channel Watermark Subsystem (Skia-Python Native)
Renders the official circular channel watermark with deep space navy radial vignette,
canonical 2x2 logo, and transparent outer perimeter corners.
"""

import os
import sys
import math
import skia

# Ensure workspace root is in path
ROOT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

from engine.core.surface import Surface, Surface
from engine.scene.scene import GameScene

try:
    from clients.gridnum._brand.logo import LogoObject
except ImportError:
    from logo import LogoObject

try:
    from clients.gridnum._brand.palette import (
        COLOR_BG_VOID,
        COLOR_BG_DARK,
        COLOR_BG_SURFACE,
        COLOR_AXIS,
        to_skia,
    )
except ImportError:
    from palette import (
        COLOR_BG_VOID,
        COLOR_BG_DARK,
        COLOR_BG_SURFACE,
        COLOR_AXIS,
        to_skia,
    )


class WatermarkScene(GameScene):
    """
    Circular Channel Watermark Scene:
    - 800x800 transparent canvas with circular vector clipping.
    - Deep space navy continuous radial gradient vignette background.
    - Canonical Gridnum LogoObject centered in the frame.
    - Subtle anti-aliased perimeter rim outline (110, 170, 210, 60).
    """

    def __init__(self, size: int = 800):
        super().__init__(
            width=size,
            height=size,
            fps=30,
            bg_color=(0, 0, 0, 0),  # Transparent root canvas
        )
        self.logo = LogoObject()
        self.add(self.logo)

    def draw(self, frame: int = 0):
        w = float(self.width)
        h = float(self.height)
        cx = w / 2.0
        cy = h / 2.0
        radius = min(w, h) / 2.0
        max_dist = math.hypot(cx, cy)

        canvas = self.screen.canvas

        # Clear to transparent
        canvas.clear(skia.Color(0, 0, 0, 0))

        # 1. Circular vector clipping for watermark (transparent corners)
        clip_path = skia.Path()
        clip_path.addCircle(cx, cy, radius)

        canvas.save()
        canvas.clipPath(clip_path, doAntiAlias=True)

        # 2. Continuous space navy radial vignette background
        bg_shader = skia.GradientShader.MakeRadial(
            center=(cx, cy),
            radius=max_dist * 0.85,
            colors=[
                to_skia(COLOR_BG_SURFACE, 255),  # Deep vibrant space navy center
                to_skia(COLOR_BG_VOID, 255),     # BG_DARK edge
            ],
            positions=[0.0, 1.0],
        )
        canvas.drawPaint(skia.Paint(Shader=bg_shader, AntiAlias=True))

        # 3. Perimeter vignette shading for rich depth
        vig_shader = skia.GradientShader.MakeRadial(
            center=(cx, cy),
            radius=radius,
            colors=[
                skia.Color(0, 0, 0, 0),
                to_skia(COLOR_BG_VOID, 140),
            ],
            positions=[0.55, 1.0],
        )
        canvas.drawCircle(cx, cy, radius, skia.Paint(Shader=vig_shader, AntiAlias=True))

        # 4. Draw LogoObject through engine pipeline
        self.logo.draw(self.screen, self.camera)

        canvas.restore()

        # 5. Subtle anti-aliased perimeter rim outline
        rim_paint = skia.Paint(
            AntiAlias=True,
            Color=to_skia(COLOR_AXIS, 80),
            Style=skia.Paint.kStroke_Style,
            StrokeWidth=2.0,
        )
        canvas.drawCircle(cx, cy, radius - 1.0, rim_paint)

        # 6. Save output
        out_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "gridnum-watermark.png")
        self.screen.save(out_path)
        print(f"[SUCCESS] Saved modern Skia watermark -> {out_path}")


if __name__ == "__main__":
    scene = WatermarkScene()
    scene.setup()
    scene.draw()
