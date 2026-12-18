"""
Starter Template: High-Impact Video Thumbnail & Marketing Graphic Generator.
Usage:
    python create_thumbnail.py
Outputs:
    renders/thumbnail.png (1280x720 High-CTR YouTube Thumbnail)
"""

import os
import sys

# Auto-discover engine repository root
_root = os.path.abspath(__file__)
while _root != os.path.dirname(_root):
    _root = os.path.dirname(_root)
    if os.path.isdir(os.path.join(_root, "engine")):
        if _root not in sys.path:
            sys.path.insert(0, _root)
        break

from engine.graphics import GraphicCanvas
from engine.ui import CodeBlock


def build_thumbnail():
    out_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "renders")
    os.makedirs(out_dir, exist_ok=True)
    output_png = os.path.join(out_dir, "thumbnail.png")

    canvas = GraphicCanvas(preset="youtube_thumbnail", font="Inter")

    # 1. Atmospheric Gradient Backdrop & Blueprint Grid
    canvas.set_gradient_background((10, 16, 28), (4, 7, 14), direction="diagonal")
    canvas.draw_blueprint_grid(micro_step=40, major_step=160, alpha=0.3)
    canvas.draw_radial_glow((1000, 360), radius=550, color=(0, 229, 255), alpha=0.3)

    # 2. Pill Badge
    canvas.add_badge("NEXT-GEN ARCHITECTURE", pos=(80, 70), font_size=20)

    # 3. High-CTR Headline Typography with Drop Shadow
    canvas.add_headline(
        title="STOP BUILDING SLOW ENGINES",
        subtitle="10x Faster Video, PPTX & Lottie Synthesis with Skia",
        pos=(80, 140),
        size=56,
        subtitle_size=24,
        color=(255, 255, 255),
        subtitle_color=(140, 175, 220),
    )

    # 4. Embedded macOS Terminal Window Mockup with Syntax-Highlighted Code
    code_text = (
        "def render_scene(engine):\n"
        "    gpu = engine.skia_context\n"
        "    return gpu.rasterize(60) # 0.4ms"
    )
    code_block = CodeBlock(
        code=code_text,
        lang="python",
        title="pipeline.py",
        font_size=18,
        theme="onedark",
        line_numbers=True,
        window_chrome=False,
        width=540.0,
    )
    code_surface = code_block.render_surface()

    canvas.add_macos_window(
        rect=(80, 380, 560, 260),
        title="pipeline.py — zsh (60 FPS)",
        content_surface=code_surface,
        dark_mode=True,
    )

    # 5. High-Impact Stat KPI Cards
    canvas.add_stat_card(
        pos=(700, 380),
        value="0.4ms",
        label="Draw Latency",
        delta="10x Faster",
        width=250,
        height=120,
        accent_color=(0, 229, 255),
    )
    canvas.add_stat_card(
        pos=(980, 380),
        value="100%",
        label="Permissive Open-Source",
        delta="Zero GPL",
        width=250,
        height=120,
        accent_color=(34, 197, 94),
    )

    # 6. High-CTR Curved Highlight Arrow pointing to the 0.4ms stat
    canvas.add_curved_arrow(
        start=(920, 260),
        end=(825, 370),
        color=(255, 215, 64),
        width=5.0,
        head_size=20.0,
    )

    # 7. Curiosity Emphasis Callout Ring
    canvas.add_emphasis_ring(
        center=(825, 430),
        radius=55,
        color=(0, 229, 255),
        stroke_width=4.0,
    )

    # 8. Export high-res asset
    canvas.export(output_png)
    print(f"Generated YouTube thumbnail at: {output_png}")
    return output_png


if __name__ == "__main__":
    build_thumbnail()
