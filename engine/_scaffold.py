"""Scene scaffolding templates and cache-cleaning commands for the engine CLI."""

import json
import math
import os
import re
import sys

from engine.typesetting import clear_svg_cache

__all__ = ["LANDSCAPE_TEMPLATE", "SHORTS_TEMPLATE", "cmd_clean", "cmd_new"]

LANDSCAPE_TEMPLATE = '''"""
{filepath}
Description: {docstring_title}
"""

import sys, os
_root = os.path.abspath(__file__)
while _root != os.path.dirname(_root):
    _root = os.path.dirname(_root)
    if os.path.isdir(os.path.join(_root, "engine")):
        if _root not in sys.path:
            sys.path.insert(0, _root)
        break

from engine import GameScene
from engine.environment import NeuralNetworkBackground
from engine.shaders import PostProcessingConfig

# ── Timeline Configuration ──────────────────────────────────────────────────
FPS          = 30
DURATION     = {duration:.1f}
TOTAL_FRAMES = int(DURATION * FPS)

# ── Palette ───────────────────────────────────────────────────────────────────
C_BG         = ( 12,  16,  28)
C_PANEL_BG   = ( 18,  24,  40)
C_CYAN_GLOW  = (  0, 200, 255)
C_ACCENT     = (120,  80, 255)
C_WHITE      = (240, 246, 255)
C_MUTED      = (140, 165, 200)


class {class_name}(GameScene):
    fps = FPS
    duration = DURATION
    bg_color = C_BG

    def setup(self):
        # 1. Post-processing (Visuals-first: no default audio)
        self.set_post_processing(True, PostProcessingConfig.cinematic())

        # 2. Procedural background & environments
        self.bg_system = NeuralNetworkBackground(width=self.W, height=self.H, scale=self.scale)

    def draw(self, f: int):
        self.clear()

        # Step 1: Draw dynamic background
        self.bg_system.draw(self.screen, f)

        # Step 2: Interactive layout anchors (Visual Director)
        title_pos = self.layout.logical_pos("title_pos", default=(960, 140))
        panel_rect = self.layout.logical_rect("main_panel", default=(360, 240, 1200, 620))

        # Step 3: Cinematic easing & timing
        intro_prog = self.anim_sec(0.0, min(1.2, DURATION * 0.5), ease="out3")
        _fade_margin = min(1.0, DURATION * 0.25)
        _fade_edge = min(0.6, DURATION * 0.2)
        panel_fade = self.fade_sec(_fade_margin, max(_fade_margin + 0.05, DURATION - _fade_margin), in_s=_fade_edge, out_s=_fade_edge)

        # Step 4: Render UI card
        if panel_fade > 0:
            self.draw_card(
                rect=panel_rect,
                bg_color=C_PANEL_BG,
                border_color=C_CYAN_GLOW,
                border_radius=16.0,
                border_width=1.5,
                alpha=panel_fade,
            )

        # Step 5: Studio Typography
        if intro_prog > 0:
            self.draw_text(
                text={title_literal},
                pos=title_pos,
                font="Inter",
                size=48,
                color=C_WHITE,
                anchor="center",
                alpha=intro_prog,
                shadow=True,
            )


if __name__ == "__main__":
    {class_name}.run()
'''

SHORTS_TEMPLATE = '''"""
{filepath}
Description: {docstring_title} (YouTube Shorts & Vertical 9:16)
"""

import sys, os
_root = os.path.abspath(__file__)
while _root != os.path.dirname(_root):
    _root = os.path.dirname(_root)
    if os.path.isdir(os.path.join(_root, "engine")):
        if _root not in sys.path:
            sys.path.insert(0, _root)
        break

from engine import GameScene
from engine.environment import StarField
from engine.shaders import PostProcessingConfig

# ── Vertical Canvas Configuration ─────────────────────────────────────────────
LOGICAL_W    = 1080
LOGICAL_H    = 1920
FPS          = 30
DURATION     = {duration:.1f}
TOTAL_FRAMES = int(DURATION * FPS)

# ── Palette ───────────────────────────────────────────────────────────────────
C_BG         = (  8,  12,  22)
C_CARD_BG    = ( 16,  22,  38)
C_GOLD       = (255, 200,  50)
C_CYAN       = (  0, 220, 255)
C_WHITE      = (240, 246, 255)
C_MUTED      = (140, 165, 200)


class {class_name}(GameScene):
    fps = FPS
    duration = DURATION
    aspect_ratio = "9:16"
    bg_color = C_BG

    def setup(self):
        # Visuals-first: no default audio
        self.set_post_processing(True, PostProcessingConfig.cinematic())
        self.starfield = StarField(width=self.W, height=self.H, count=120)

    def draw(self, f: int):
        self.clear()

        # Step 1: Draw starfield
        self.starfield.draw(self.screen, f)

        # Step 2: Interactive Layout Anchors (Safe zone compliant)
        hook_pos  = self.layout.logical_pos("hook_pos", default=(540, 280))
        card_rect = self.layout.logical_rect("hero_card", default=(100, 420, 880, 1000))

        # Step 3: Cinematic timing
        _hook_end = min(0.8, DURATION * 0.4)
        hook_prog = self.anim_sec(0.0, _hook_end, ease="out3")
        card_prog = self.anim_sec(_hook_end, min(1.8, DURATION * 0.85), ease="out3")

        # Step 4: Render central card
        if card_prog > 0:
            self.draw_card(
                rect=card_rect,
                bg_color=C_CARD_BG,
                border_color=C_GOLD,
                border_radius=20.0,
                border_width=2.0,
                alpha=card_prog,
            )

        # Step 5: Render Hook Title
        if hook_prog > 0:
            self.draw_text(
                text={title_literal},
                pos=hook_pos,
                font="Inter",
                size=44,
                color=C_WHITE,
                anchor="center",
                alpha=hook_prog,
                shadow=True,
            )


if __name__ == "__main__":
    {class_name}.run()
'''


def _build_scene_class_name(stem: str) -> tuple[str, list[str]]:
    """Builds a guaranteed-valid Python class identifier and word list from a file stem."""
    words = [w for w in re.split(r"[^0-9A-Za-z]+", stem) if w]
    class_name = "".join(w[:1].upper() + w[1:] for w in words)
    if not class_name or class_name[0].isdigit():
        class_name = f"Scene{class_name}"
    if not class_name.endswith("Scene"):
        class_name += "Scene"
    return class_name, words


def _escape_docstring(text: str) -> str:
    """Escapes backslashes and triple-quotes for safe embedding inside a module docstring."""
    return str(text).replace("\\", "\\\\").replace('"""', r'\"\"\"')


def cmd_new(args) -> None:
    """Scaffold a new 16:9 landscape or 9:16 shorts scene module."""
    duration = float(args.duration)
    if not math.isfinite(duration) or duration <= 0.0:
        print(f"[!] Error: --duration must be greater than 0 (got {args.duration!r}).")
        sys.exit(1)

    target = os.path.abspath(args.path)
    os.makedirs(os.path.dirname(target), exist_ok=True)
    if os.path.exists(target) and not args.force:
        print(f"[!] Error: File '{target}' already exists. Use --force to overwrite.")
        sys.exit(1)

    stem = os.path.splitext(os.path.basename(target))[0]
    class_name, words = _build_scene_class_name(stem)
    title = args.title or (" ".join(w[:1].upper() + w[1:] for w in words) or "Untitled Scene")

    if getattr(args, "landscape", False):
        is_shorts = False
    elif getattr(args, "shorts", False):
        is_shorts = True
    else:
        is_shorts = any(
            p in target.lower().replace("\\", "/") for p in ("/shorts/", "/short/")
        )

    try:
        rel_target = os.path.relpath(target)
    except ValueError:
        rel_target = target

    template = SHORTS_TEMPLATE if is_shorts else LANDSCAPE_TEMPLATE
    code = template.format(
        filepath=_escape_docstring(rel_target.replace("\\", "/")),
        docstring_title=_escape_docstring(title),
        title_literal=json.dumps(title),
        class_name=class_name,
        duration=duration,
    )

    with open(target, "w", encoding="utf-8") as f:
        f.write(code)

    aspect_str = "9:16 Shorts (1080x1920)" if is_shorts else "16:9 Landscape (1920x1080)"
    print("=" * 70)
    print("NEW SCENE CREATED SUCCESSFULLY")
    print("=" * 70)
    print(f"Path        : {target}")
    print(f"Scene Class : {class_name}")
    print(f"Format      : {aspect_str}")
    print(f"Duration    : {duration:.1f}s (30 FPS)")
    print("=" * 70)
    print(f"\nNext steps:\n  python {rel_target} --preview\n")


def cmd_clean(args) -> None:
    """Flush cached Typst and SVG compilation artifacts."""
    del args
    clear_svg_cache()
    print("[+] Typesetting and SVG caches successfully flushed.")
