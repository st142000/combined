"""Core workspace coordinate constants, font families, and runtime display defaults."""

import os
import sys
import numpy as np

__all__ = [
    "DOWN",
    "FAMILY_BRUSH",
    "FAMILY_CODE",
    "FAMILY_COMPACT",
    "FAMILY_DISPLAY",
    "FAMILY_DYNAMIC",
    "FAMILY_HANDWRITING",
    "FAMILY_HINDI",
    "FAMILY_HUD",
    "FAMILY_MONO",
    "FAMILY_SANS",
    "FONTS_DIR",
    "FONT_BODY",
    "FONT_BRUSH",
    "FONT_CODE",
    "FONT_CODE_BOLD",
    "FONT_COMPACT",
    "FONT_DISPLAY",
    "FONT_DISPLAY_MD",
    "FONT_DYNAMIC",
    "FONT_HANDWRITING",
    "FONT_HINDI_BODY",
    "FONT_HINDI_REGULAR",
    "FONT_HINDI_SEMIBOLD",
    "FONT_HINDI_TITLE",
    "FONT_HUD",
    "FONT_ITALIC",
    "FONT_MONO",
    "FONT_MONO_BOLD",
    "FONT_SIZE_BODY",
    "FONT_SIZE_CAPTION",
    "FONT_SIZE_EQUATION",
    "FONT_SIZE_EQUATION_LG",
    "FONT_SIZE_EXAMPLES",
    "FONT_SIZE_HEADING",
    "FONT_SIZE_HERO",
    "FONT_SIZE_LABEL",
    "FONT_SIZE_SUBHEADING",
    "FONT_SIZE_TICK",
    "FONT_SIZE_TITLE",
    "FONT_TITLE",
    "IN",
    "LEFT",
    "LOGICAL_H",
    "LOGICAL_W",
    "ORIGIN",
    "OUT",
    "RIGHT",
    "UP",
]

# ── Hardware GPU & CPU Software Rasterizer Configuration ─────────────────────
# Only force software OpenGL (Mesa llvmpipe) when explicitly requested:
if os.environ.get("MODERNGL_SOFTWARE", "").strip().lower() in ("1", "true", "yes"):
    os.environ.setdefault("LIBGL_ALWAYS_SOFTWARE", "1")
    os.environ.setdefault("GALLIUM_DRIVER", "llvmpipe")
    os.environ.setdefault("MESA_LOADER_DRIVER_OVERRIDE", "llvmpipe")
    os.environ.setdefault("MESA_GL_VERSION_OVERRIDE", "3.3")
    os.environ.setdefault("MESA_GLSL_VERSION_OVERRIDE", "330")

# Headless display & audio safety on Linux Cloud VMs (no physical monitor or soundcard required)
if sys.platform.startswith("linux"):
    if "DISPLAY" not in os.environ and "WAYLAND_DISPLAY" not in os.environ:
        os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
    os.environ.setdefault("SDL_AUDIODRIVER", "dummy")

# ── Logical coordinate system ────────────────────────────────────────────────
# All scene code (positions, sizes, radii, gaps) is written in these units.
# The engine maps logical → screen automatically via camera.zoom.
LOGICAL_W: int = 1920
LOGICAL_H: int = 1080

# The logical centre of the screen (world-space origin)
ORIGIN = np.array([0.0, 0.0, 0.0])
UP     = np.array([0.0, 1.0, 0.0])
DOWN   = np.array([0.0, -1.0, 0.0])
RIGHT  = np.array([1.0, 0.0, 0.0])
LEFT   = np.array([-1.0, 0.0, 0.0])
IN     = np.array([0.0, 0.0, -1.0])
OUT    = np.array([0.0, 0.0, 1.0])

for _vec in (ORIGIN, UP, DOWN, RIGHT, LEFT, IN, OUT):
    _vec.flags.writeable = False

# ── Coordinate space contract ─────────────────────────────────────────────────
# WORLD SPACE  : logical coords (0,0) = screen centre.
#                Convert with camera.transform(lx, ly) and camera.scale(n).
#                Used by: scene objects, characters, diagrams, animations.
#
# SCREEN SPACE : pixel coords (0,0) = top-left corner.
#                Use raw scene.width / scene.height directly.
#                Used by: HUD, overlays, vignette, scanlines, dialogue boxes.
#
# Rule: never pass raw screen pixel positions into a world-space draw class,
#       and never run camera.transform() inside a screen-space draw class.

# ── Curated Open-Source Typography (engine/fonts/) ───────────────────────────
FONTS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "fonts")

# General Sans-Serif (Standard UI, Headings, Subtitles)
FONT_TITLE          = "Inter_24pt-Bold.ttf"
FONT_BODY           = "Inter_24pt-Medium.ttf"
FONT_ITALIC         = "Inter_24pt-Italic.ttf"

# Multilingual / Devanagari (Hindi, Marathi, Sanskrit, Nepali)
FONT_HINDI_TITLE    = "NotoSansDevanagari-Bold.ttf"
FONT_HINDI_BODY     = "NotoSansDevanagari-Medium.ttf"
FONT_HINDI_REGULAR  = "NotoSansDevanagari-Regular.ttf"
FONT_HINDI_SEMIBOLD = "NotoSansDevanagari-SemiBold.ttf"

# Display & Titles (Impactful & Condensed)
FONT_DISPLAY        = "Oswald-Bold.ttf"
FONT_DISPLAY_MD     = "Oswald-Medium.ttf"
FONT_COMPACT        = "Teko-Bold.ttf"
FONT_DYNAMIC        = "Khand-Bold.ttf"

# Monospace & Programming HUD
FONT_CODE           = "FiraCode-Medium.ttf"
FONT_CODE_BOLD      = "FiraCode-Bold.ttf"
FONT_MONO           = "JetBrainsMono-Regular.ttf"
FONT_MONO_BOLD      = "JetBrainsMono-Bold.ttf"
FONT_HUD            = "ShareTechMono-Regular.ttf"

# Handwriting & Chalkboard
FONT_HANDWRITING    = "Caveat-Medium.ttf"
FONT_BRUSH          = "KolkerBrush-Regular.ttf"

# Friendly Typography Family Names (supported natively by get_font, draw_text, and Typst)
FAMILY_SANS         = "Inter"
FAMILY_CODE         = "Fira Code"
FAMILY_MONO         = "JetBrains Mono"
FAMILY_DISPLAY      = "Oswald"
FAMILY_HINDI        = "Noto Sans Devanagari"
FAMILY_COMPACT      = "Teko"
FAMILY_DYNAMIC      = "Khand"
FAMILY_HANDWRITING  = "Caveat"
FAMILY_BRUSH        = "Kolker Brush"
FAMILY_HUD          = "Share Tech Mono"


# ── Modern Studio Typographic Scale (1080p Logical Canvas) ────────────────────
# Standardized font sizes following modern CSS & motion graphics responsive scale:
FONT_SIZE_HERO: int       = 115  # Hero focal centerpiece / spotlight equation (e.g. 3 + 4 * 2) [~7.2rem]
FONT_SIZE_TITLE: int      = 96   # Top display heading / chapter title (e.g. Arithmetic, Number Theory) [~6.0rem]
FONT_SIZE_EQUATION_LG: int= 76   # Column hero equations / prominent formulas (e.g. p * q -> N) [~4.75rem]
FONT_SIZE_HEADING: int    = 54   # Section / card headers / blackboard digits (e.g. Prime Numbers:) [~3.4rem]
FONT_SIZE_EQUATION: int   = 56   # Stacked equations (e.g. Addition: 3 + 4 = 7) [~3.5rem]
FONT_SIZE_SUBHEADING: int = 44   # Column subtitles / body bold lead-ins [~2.75rem]
FONT_SIZE_BODY: int       = 44   # Definition body text, sentence explanations [~2.75rem]
FONT_SIZE_EXAMPLES: int   = 40   # Examples / accented sub-clauses [~2.5rem]
FONT_SIZE_LABEL: int      = 38   # Comparison examples, secondary labels [~2.4rem]
FONT_SIZE_TICK: int       = 28   # Graph ticks, ruler ticks, scale numbers (-3, -2, -1, 0, 1, 2)
FONT_SIZE_CAPTION: int    = 22   # Footnotes, subtle badges, metadata
