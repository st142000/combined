"""
Starter Template: High-Resolution Social Banner & Multi-Platform Kit Generator.
Usage:
    python create_banner.py
Outputs:
    renders/twitter_header.png (1500x500 Twitter/X Header Banner)
    renders/youtube_banner.png (2560x1440 YouTube Channel Banner)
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


def build_social_banner(canvas: GraphicCanvas, platform_name: str):
    """Draws a responsive banner layout tailored to the canvas dimensions."""
    w, h = canvas.width, canvas.height

    canvas.set_gradient_background((8, 12, 22), (4, 6, 12), direction="diagonal")
    canvas.draw_blueprint_grid(micro_step=50, major_step=200, alpha=0.25)
    canvas.draw_radial_glow((w * 0.75, h * 0.5), radius=w * 0.45, color=(0, 229, 255), alpha=0.25)

    canvas.add_badge("OFFICIAL STUDIO PLATFORM", pos=(w * 0.08, h * 0.22), font_size=int(h * 0.04))

    canvas.add_headline(
        title="ANTIGRAVITY STUDIO",
        subtitle="Ultra-Fast Visual Synthesis • 4K Video • PowerPoint • Pure Vector Lottie",
        pos=(w * 0.08, h * 0.35),
        size=int(h * 0.12),
        subtitle_size=int(h * 0.05),
        color=(255, 255, 255),
        subtitle_color=(140, 180, 225),
    )

    badges = ["GOOGLE SKIA", "MODERNGL", "TYPST NATIVE", "PYTHON 3.13", "100% PERMISSIVE"]
    bx = w * 0.08
    by = h * 0.75
    for b in badges:
        r = canvas.add_badge(b, pos=(bx, by), font_size=int(h * 0.035), text_color=(0, 229, 255), border_color=(0, 229, 255))
        bx += r.w + 16


def build_banners():
    out_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "renders")
    os.makedirs(out_dir, exist_ok=True)
    out_twitter = os.path.join(out_dir, "twitter_header.png")
    out_yt = os.path.join(out_dir, "youtube_banner.png")

    c_twitter = GraphicCanvas(preset="twitter_header")
    build_social_banner(c_twitter, "twitter_header")
    c_twitter.export(out_twitter)

    c_yt = GraphicCanvas(preset="youtube_banner")
    build_social_banner(c_yt, "youtube_banner")
    c_yt.export(out_yt)

    print(f"Generated social banners:\n - {out_twitter}\n - {out_yt}")
    return out_twitter, out_yt


if __name__ == "__main__":
    build_banners()
