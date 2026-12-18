"""
Flávia Ceccato — Motion Graphics Lecture Visual Cutaway
Topic: The Geometry of Existential Intelligence & Human Consciousness.
Duration: 8.0 Seconds @ 30 FPS (240 frames)
Aspect Ratio: 16:9 Landscape (1920x1080)
"""

import os
import sys
import math

# Auto-discover engine repository root
_root = os.path.abspath(__file__)
while _root != os.path.dirname(_root):
    _root = os.path.dirname(_root)
    if os.path.isdir(os.path.join(_root, "engine")):
        if _root not in sys.path:
            sys.path.insert(0, _root)
        break

from engine.scene.scene import GameScene
from engine.scene.timeline import SceneTimeline
from clients.flavia._brand.palette import (
    COLOR_BG_VOID,
    COLOR_BG_CARD,
    COLOR_BORDER_SUBTLE,
    COLOR_BORDER_HOT,
    COLOR_BRAND_PRIMARY,    # Champagne Gold (234, 179, 8)
    COLOR_BRAND_SECONDARY,  # Neural Cyan (56, 189, 248)
    COLOR_TEXT_HERO,
    COLOR_TEXT_PRIMARY,
    COLOR_TEXT_BODY,
    COLOR_TEXT_MUTED,
)


class FlaviaExistentialScene(GameScene):
    fps = 30
    duration = 8.0
    scene_length = 240
    bg_color = COLOR_BG_VOID

    def __init__(self, **kwargs):
        kwargs.setdefault("scene_length", 240)
        kwargs.setdefault("fps", 30)
        super().__init__(**kwargs)
        self.duration = 8.0
        self.scene_length = 240

    def setup(self):
        # 1. Timeline Act Choreography
        self.timeline = SceneTimeline(fps=self.fps)
        self.timeline.add_action("intro", duration=2.0, ease="easeOut")            # 0.0s -> 2.0s
        self.timeline.add_action("triad_reveal", duration=4.5, ease="easeInOut")   # 2.0s -> 6.5s
        self.timeline.add_action("conclusion", duration=2.5, ease="easeInOut")     # 5.5s -> 8.0s
        self.timeline.schedule("ambient_glow", start=0.5, duration=7.0, ease="easeInOut")

        # 2. Triad Topology Nodes (Centered around screen center (960, 540))
        self.nodes = [
            {"label": "CONSCIOUS AGENCY", "sub": "Purpose & Intentionality", "angle": -math.pi / 2.0, "color": COLOR_BRAND_PRIMARY},
            {"label": "RADICAL ETHICS",   "sub": "Moral Responsibility",    "angle": math.pi / 6.0,  "color": COLOR_BRAND_SECONDARY},
            {"label": "INTRINSIC MEANING","sub": "Existential Alignment",   "angle": 5.0 * math.pi / 6.0, "color": (250, 204, 21)},
        ]

    def draw(self, f: int):
        self.clear()
        t = f / float(self.fps)

        intro_p = self.timeline.progress("intro", f)
        triad_p = self.timeline.progress("triad_reveal", f)
        glow_p = self.timeline.progress("ambient_glow", f)
        concl_p = self.timeline.progress("conclusion", f)

        # 1. Header & Topic Category (Intro Act)
        if intro_p > 0.01:
            y_off = (1.0 - intro_p) * 28.0
            # Category pill tag
            self.draw_text(
                text="COGNITIVE SCIENCE & PHILOSOPHY",
                pos=(960.0, 75 - y_off),
                font="Inter",
                size=14,
                color=COLOR_BRAND_SECONDARY,
                anchor="center",
                bold=True,
                alpha=intro_p * 0.9,
            )
            # Main Title
            self.draw_text(
                text="The Geometry of Existential Intelligence",
                pos=(960.0, 115 - y_off),
                font="Inter",
                size=40,
                color=COLOR_TEXT_HERO,
                anchor="center",
                bold=True,
                alpha=intro_p,
                shadow=True,
            )
            # Subtitle
            self.draw_text(
                text="Beyond Computational Algorithms: The Architecture of Human Purpose",
                pos=(960.0, 160 - y_off),
                font="Inter",
                size=20,
                color=COLOR_TEXT_MUTED,
                anchor="center",
                alpha=intro_p,
            )

        # 2. Studio Optical Glow (High-Budget 5-Octave Dispersion Kernel)
        if glow_p > 0.01:
            cx, cy = 960.0, 520.0
            self.draw_studio_glow(
                center=(cx, cy),
                radius=(480.0, 320.0),
                color=COLOR_BRAND_PRIMARY,
                intensity=0.90 * glow_p,
                shape="ellipse",
                core_burn=True,
            )

        # 3. Dynamic Triad Topology (Triad Reveal Act)
        if triad_p > 0.01:
            cx, cy = 960.0, 520.0
            orbit_r = 230.0 * min(1.0, triad_p * 1.2)
            rot = t * 0.25  # Slow dignified celestial drift

            # Compute animated node coordinates
            node_pts = []
            for item in self.nodes:
                ang = item["angle"] + rot
                nx = cx + math.cos(ang) * orbit_r
                ny = cy + math.sin(ang) * orbit_r
                node_pts.append((nx, ny, item))

            # Draw connecting energy chords
            for i in range(len(node_pts)):
                p1 = node_pts[i]
                p2 = node_pts[(i + 1) % len(node_pts)]
                # Multi-tier luminous stroke (Bloom -> Aura -> Core -> Specular Centerline)
                self.draw_glow_line(
                    p1=(p1[0], p1[1]),
                    p2=(p2[0], p2[1]),
                    color=COLOR_BRAND_PRIMARY,
                    width=2.5,
                    glow_width=18.0,
                    alpha=0.85 * triad_p,
                    white_core=True,
                )

            # Central Monad / Core Anchor Card
            center_w, center_h = 280.0, 90.0
            self.draw_card(
                rect=(cx - center_w / 2.0, cy - center_h / 2.0, center_w, center_h),
                bg_color=COLOR_BG_CARD,
                border_color=COLOR_BORDER_HOT,
                border_radius=16,
                border_width=1.5,
                alpha=triad_p,
                shadow=True,
            )
            self.draw_text(
                text="CONSCIOUS OBSERVER",
                pos=(cx, cy - 14),
                font="Inter",
                size=16,
                color=COLOR_BRAND_PRIMARY,
                anchor="center",
                bold=True,
                alpha=triad_p,
            )
            self.draw_text(
                text="Meaning > Computation",
                pos=(cx, cy + 14),
                font="Inter",
                size=18,
                color=COLOR_TEXT_HERO,
                anchor="center",
                bold=True,
                alpha=triad_p,
            )

            # Draw the 3 outer nodes with broadcast-grade 4-tier luminous vector synthesis
            for nx, ny, item in node_pts:
                # Organic breathing pulse
                pulse = 1.0 + 0.10 * math.sin(t * 3.0 + item["angle"])
                label_y_off = 36.0 if ny >= cy else -36.0
                self.draw_glowing_node(
                    center=(nx, ny),
                    radius=16.0,
                    color=item["color"],
                    glow_radius=44.0,
                    alpha=triad_p,
                    pulse=pulse,
                    white_core=True,
                    label=item["label"],
                    sub=item["sub"],
                    label_offset=label_y_off,
                    label_color=COLOR_TEXT_HERO,
                    sub_color=COLOR_TEXT_MUTED,
                )

        # 4. Memorable Philosophical Axiom (Conclusion Act)
        if concl_p > 0.01:
            bar_w, bar_h = 960.0, 54.0
            bar_x, bar_y = (1920.0 - bar_w) / 2.0, 1080.0 - 120.0
            self.draw_card(
                rect=(bar_x, bar_y, bar_w, bar_h),
                bg_color=(16, 22, 34),
                border_color=COLOR_BORDER_SUBTLE,
                border_radius=12,
                border_width=1.0,
                alpha=concl_p * 0.95,
            )
            self.draw_text(
                text='"Meaning cannot be computed from correlation alone." — Flávia Ceccato',
                pos=(960.0, bar_y + bar_h / 2.0),
                font="Inter",
                size=18,
                color=COLOR_BRAND_PRIMARY,
                anchor="center",
                bold=True,
                alpha=concl_p,
            )


if __name__ == "__main__":
    FlaviaExistentialScene.run()
