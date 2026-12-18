"""
Google Skia Motion Subsystem — High-Level AI Explainer Video Factory.
Synthesizes professional, ready-to-render 60 FPS motion graphics scenes
with timeline act sequencing and code typing reveals.
"""

from __future__ import annotations

from typing import Optional, Type

from engine.core.design_intelligence import get_palette
from engine.scene.scene import GameScene
from engine.scene.timeline import SceneTimeline
from engine.ui import CodeBlock

__all__ = ["create_motion_explainer"]


class _BaseMotionExplainerScene(GameScene):
    """Reusable parameterized motion-explainer template instantiated by ``create_motion_explainer``."""

    _exp_fps: int = 30
    _exp_duration: float = 10.0
    _exp_scene_length: int = 300
    _exp_bg_color = (10, 14, 24)
    _exp_accent = (0, 229, 255)
    _exp_text_muted = (148, 163, 184)
    _exp_title: str = "Motion Explainer"
    _exp_subtitle: str = "Autonomous Motion Sequencing"
    _exp_code: str = ""
    _exp_lang: str = "python"

    def __init__(self, **kwargs):
        """Initializes scene framerate, background color, and total frame duration."""
        kwargs.setdefault("fps", self._exp_fps)
        kwargs.setdefault("bg_color", self._exp_bg_color)
        kwargs.setdefault("scene_length", self._exp_scene_length)
        super().__init__(**kwargs)
        self.duration = self._exp_duration

    def setup(self) -> None:
        """Builds act timeline and syntax-highlighted code block."""
        self.timeline = SceneTimeline(fps=self.fps)
        self.timeline.add_action("intro", duration=2.0, ease="easeOut")
        self.timeline.add_action("content_reveal", duration=4.0, ease="easeInOut")
        self.timeline.add_action("conclusion", duration=max(1.0, self.duration - 6.0), ease="easeIn")
        self.timeline.schedule("ambient_glow", start=0.5, duration=self.duration - 1.0, ease="easeInOut")

        fname = f"{self._exp_title.lower().replace(' ', '_')}.py"
        self.code_block = CodeBlock(
            code=self._exp_code, lang=self._exp_lang, font_size=20,
            width=1100, window_chrome=True, title=fname,
        )

    def draw(self, frame: int) -> None:
        """Renders radial glow, animated headline/subtitle, and code typing reveal."""
        self.clear()
        intro_p = self.timeline.progress("intro", frame)
        reveal_p = self.timeline.progress("content_reveal", frame)
        glow_p = self.timeline.progress("ambient_glow", frame)

        if glow_p > 0:
            self.draw_radial_glow(
                center=(self.W * 0.7, self.H * 0.4), radius=self.H * 0.6,
                color=self._exp_accent, alpha=0.18 * glow_p,
            )
        if intro_p > 0:
            y_offset = (1.0 - intro_p) * 30.0
            self.draw_text(
                text=self._exp_title, pos=(self.W * 0.5, 110.0 - y_offset), font="Inter",
                size=46, color=self._exp_accent, anchor="center", alpha=intro_p, shadow=True,
            )
            self.draw_text(
                text=self._exp_subtitle, pos=(self.W * 0.5, 160.0 - y_offset), font="Inter",
                size=22, color=self._exp_text_muted, anchor="center", alpha=intro_p,
            )
        if reveal_p > 0:
            self.code_block.set_typewriter(reveal_p)
            cb_w, _ = self.code_block.get_size()
            self.code_block.draw(self, pos=((self.W - cb_w) * 0.5, 220.0), alpha=int(reveal_p * 255))


def create_motion_explainer(
    title: str,
    subtitle: Optional[str] = None,
    duration_sec: float = 10.0,
    fps: int = 30,
    code_snippet: Optional[str] = None,
    code_lang: str = "python",
    theme: str = "midnight",
) -> Type[GameScene]:
    """Synthesizes a ready-to-render ``GameScene`` subclass for motion explainers."""
    pal = get_palette(theme)
    code_str = code_snippet or (
        f"# Autonomous Motion Subsystem\nfrom engine.scene import SceneTimeline\n\n"
        f"tl = SceneTimeline(fps={fps})\ntl.add_action('intro', duration=2.0)\n"
        f"print('[+] Motion pipeline ready')"
    )
    scene_len = int(duration_sec * fps)
    attrs = {
        "fps_val": fps,
        "fps": fps,
        "duration": duration_sec,
        "scene_length": scene_len,
        "bg_color": pal.bg,
        "_exp_fps": fps,
        "_exp_duration": duration_sec,
        "_exp_scene_length": scene_len,
        "_exp_bg_color": pal.bg,
        "_exp_accent": pal.accent,
        "_exp_text_muted": pal.text_muted,
        "_exp_title": title.strip(),
        "_exp_subtitle": subtitle or "Autonomous Motion Sequencing",
        "_exp_code": code_str,
        "_exp_lang": code_lang,
    }
    return type("GeneratedMotionScene", (_BaseMotionExplainerScene,), attrs)
