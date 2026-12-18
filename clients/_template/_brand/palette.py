"""
Client Brand Kit — Universal Design Token Architecture
Single Source of Truth for Video, 3D, Presentations, Documents, Graphics, and Lottie.

Architecture Principles:
- 60-30-10 Spatial Balance Rule: 60% Canvas Void, 30% Structural Neutrals, 10% High-Energy Accents.
- Perceptual Contrast: High-contrast typography (>= 7:1) using tinted whites, avoiding harsh eye fatigue.
- Luminous Vector Synthesis: Multi-tier bloom, aura, and core highlight tokens for broadcast motion graphics.
- Seamless Interop: Directly consumed by engine.presentation, engine.documents, engine.graphs, and Skia.
"""

from typing import Tuple, List, Dict, Any
import skia

# ═════════════════════════════════════════════════════════════════════════════
# 1. SURFACES & SPATIAL ELEVATION (60% Canvas Baseline)
# ═════════════════════════════════════════════════════════════════════════════
COLOR_BG_VOID        : Tuple[int, int, int] = (10, 14, 24)       # Deepest canvas void (tinted cosmic obsidian)
COLOR_BG_SURFACE     : Tuple[int, int, int] = (16, 22, 36)       # Primary layout panels & workspace baseline
COLOR_BG_CARD        : Tuple[int, int, int] = (22, 30, 48)       # Glassmorphism cards & elevated containers
COLOR_BG_ELEVATED    : Tuple[int, int, int] = (28, 38, 60)       # Floating HUDs, tooltips, and inspector panels
COLOR_BORDER_SUBTLE  : Tuple[int, int, int] = (42, 56, 84)       # Standard container border strokes
COLOR_BORDER_HOT     : Tuple[int, int, int] = (0, 210, 255)      # Highlighted / active card border stroke

# ═════════════════════════════════════════════════════════════════════════════
# 2. BRAND IDENTITY ACCENTS (10% Focus Chromatic Energy)
# ═════════════════════════════════════════════════════════════════════════════
COLOR_BRAND_PRIMARY   : Tuple[int, int, int] = (0, 215, 255)     # Hero signature accent (Electric Cyan)
COLOR_BRAND_SECONDARY : Tuple[int, int, int] = (95, 110, 255)    # Secondary harmonic accent (Royal Indigo)
COLOR_BRAND_TERTIARY  : Tuple[int, int, int] = (175, 95, 255)    # Supporting depth chromatic accent (Violet)
COLOR_ACCENT_GOLD     : Tuple[int, int, int] = (255, 210, 64)    # Milestone highlights, stars, callout badges

# ═════════════════════════════════════════════════════════════════════════════
# 3. SEMANTIC FEEDBACK & DIAGNOSTICS
# ═════════════════════════════════════════════════════════════════════════════
COLOR_SUCCESS        : Tuple[int, int, int] = (52, 211, 153)     # Positive verification / success green
COLOR_WARNING        : Tuple[int, int, int] = (251, 191, 36)     # Caution / intermediate states / amber
COLOR_ALERT          : Tuple[int, int, int] = (248, 113, 113)    # Warnings / negative outcomes / magnetic red
COLOR_INFO           : Tuple[int, int, int] = (56, 189, 248)     # Explanatory annotations / sky blue

# ═════════════════════════════════════════════════════════════════════════════
# 4. HIERARCHICAL TYPOGRAPHY TOKENS (Perceptual Contrast Hierarchy)
# ═════════════════════════════════════════════════════════════════════════════
COLOR_TEXT_HERO      : Tuple[int, int, int] = (255, 255, 255)    # Hero titles & primary callouts (100% white)
COLOR_TEXT_PRIMARY   : Tuple[int, int, int] = (242, 246, 255)    # Section headlines & high-contrast titles
COLOR_TEXT_BODY      : Tuple[int, int, int] = (215, 226, 245)    # Paragraph copy, documentation, and math
COLOR_TEXT_MUTED     : Tuple[int, int, int] = (135, 155, 185)    # Subtitles, captions, metadata, and axes
COLOR_TEXT_FAINT     : Tuple[int, int, int] = (78, 96, 124)      # Blueprint grid labels & watermark ticks

# ═════════════════════════════════════════════════════════════════════════════
# 5. MATHEMATICAL & MULTI-ASSET VISUALIZATION RAMPS
# ═════════════════════════════════════════════════════════════════════════════
# Continuous gradient stops for heatmaps, 3D manifold surfaces, and charts
RAMP_PRIMARY : List[Tuple[int, int, int]] = [
    COLOR_BRAND_PRIMARY,
    COLOR_BRAND_SECONDARY,
    COLOR_BRAND_TERTIARY
]

RAMP_HEATMAP : List[Tuple[int, int, int]] = [
    COLOR_BG_VOID,
    COLOR_BRAND_SECONDARY,
    COLOR_BRAND_PRIMARY,
    COLOR_ACCENT_GOLD
]

RAMP_DATA : List[Tuple[int, int, int]] = [
    (0, 220, 255),
    (70, 160, 255),
    (140, 100, 255),
    (220, 80, 200),
    (255, 120, 80)
]

# ═════════════════════════════════════════════════════════════════════════════
# 6. LUMINOUS VECTOR SYNTHESIS HELPERS (Motion & Skia Shading)
# ═════════════════════════════════════════════════════════════════════════════
def to_hex(rgb: Tuple[int, int, int]) -> str:
    """Converts (R, G, B) tuple to standard CSS/Typst hex string: '#rrggbb'."""
    return f"#{rgb[0]:02x}{rgb[1]:02x}{rgb[2]:02x}"

def to_skia(rgb: Tuple[int, int, int], alpha: int = 255) -> skia.Color:
    """Converts (R, G, B) tuple + optional alpha (0..255) to Skia 32-bit ARGB Color."""
    return skia.Color(rgb[0], rgb[1], rgb[2], max(0, min(255, int(alpha))))

def to_rgba(rgb: Tuple[int, int, int], alpha: int = 255) -> Tuple[int, int, int, int]:
    """Returns a 4-tuple (R, G, B, A) formatted for engine primitives."""
    return (rgb[0], rgb[1], rgb[2], max(0, min(255, int(alpha))))

# ═════════════════════════════════════════════════════════════════════════════
# 7. BACKWARD COMPATIBILITY ALIASES (Template & Engine Interop)
# ═════════════════════════════════════════════════════════════════════════════
BRAND_PRIMARY    = COLOR_BRAND_PRIMARY
BRAND_SECONDARY  = COLOR_BRAND_SECONDARY
BRAND_HIGHLIGHT  = COLOR_ACCENT_GOLD
BRAND_ALERT      = COLOR_ALERT

BRAND_BG_DARK    = COLOR_BG_VOID
BRAND_BG_CARD    = COLOR_BG_CARD
BRAND_BORDER     = COLOR_BORDER_SUBTLE

BRAND_TEXT_TITLE = COLOR_TEXT_PRIMARY
BRAND_TEXT_BODY  = COLOR_TEXT_BODY
BRAND_TEXT_MUTED = COLOR_TEXT_MUTED

# Client Palette Dictionary for engine.presentation.SlideDeck ingestion
CLIENT_PALETTE: Dict[str, Any] = {
    "BG": COLOR_BG_VOID,
    "BG_DEEP": COLOR_BG_VOID,
    "SURFACE": COLOR_BG_SURFACE,
    "CARD": COLOR_BG_CARD,
    "BORDER": COLOR_BORDER_SUBTLE,
    "ACCENT": COLOR_BRAND_PRIMARY,
    "SECONDARY": COLOR_BRAND_SECONDARY,
    "GOLD": COLOR_ACCENT_GOLD,
    "WHITE": COLOR_TEXT_HERO,
    "TEXT_MAIN": COLOR_TEXT_PRIMARY,
    "TEXT_BODY": COLOR_TEXT_BODY,
    "MUTED": COLOR_TEXT_MUTED,
}
