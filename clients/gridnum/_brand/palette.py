"""
Gridnum Brand Identity — Canonical Cinema-Documentary Design Tokens (Scene 3 Standard)
Single Source of Truth for Gridnum 4K Videos, Shorts, Presentations, Documents, and Brand Assets.

Brand Context:
Gridnum is a flagship educational channel exploring mathematics, theoretical physics,
geometry, computation, and scientific visualization with warm cinema-documentary restraint.

Aesthetic Pillars (Upgraded Studio Standard):
1. Warm Cosmic Obsidian Canvas: Deep blue-charcoal void (#0a0c12 -> #141822) with matte film grain
   and balanced studio aurora blooms (Sapphire / Glacier Teal / Warm Umber), zero dead black, zero vignette.
2. Desaturated Cinema Accents (10% Focal Contrast): Glacier Cerulean (#68C6DE), Steel Sapphire (#5C92D6),
   Periwinkle-Iris (#9A94E2), Champagne Amber-Gold (#EEBA62), Editorial Coral-Rose (#E87276), Sage-Emerald (#6CCEA6).
3. Frosted Glassmorphic Containers: Translucent slate cards (#121620 -> #181c28) with cool-silver hairline
   specular top-rims (#d8e0f0), subtle bevels, and inner corner blooms rather than flat opaque boxes.
4. Warm Editorial Typography & Gridless Plotting: Ivory Pearl display headlines (#f6f4ee) with soft halo +
   faded accent divider; brushed pewter axes (#7e889e) with zero plot grids by default.
5. Restrained 4-Tier Luminous Vector Synthesis: Gentle atmospheric bloom -> aura -> crisp core -> warm pearl centerline.
"""

from typing import Tuple, List, Dict, Any
import skia

# ═════════════════════════════════════════════════════════════════════════════
# 1. SPATIAL ELEVATION & CANVAS SURFACES (60% Spatial Baseline)
# ═════════════════════════════════════════════════════════════════════════════
COLOR_BG_VOID        : Tuple[int, int, int] = (10, 12, 18)        # Deep warm cosmic obsidian void (#0a0c12)
COLOR_BG_DARK        : Tuple[int, int, int] = (14, 17, 26)        # Primary 4K studio canvas (#0e111a)
COLOR_BG_SURFACE     : Tuple[int, int, int] = (20, 24, 34)        # Elevated warm charcoal-slate surface (#141822)
COLOR_BG_PANEL       : Tuple[int, int, int] = (18, 22, 32)        # Frosted glassmorphic panel fill (#121620)
COLOR_BG_CARD        : Tuple[int, int, int] = (24, 28, 40)        # Elevated glassmorphic card fill (#181c28)
COLOR_BG_ELEVATED    : Tuple[int, int, int] = (28, 33, 48)        # Floating callout cards & modal dialogs (#1c2130)

COLOR_BORDER         : Tuple[int, int, int] = (44, 52, 72)        # Structural hairline container border (#2c3448)
COLOR_BORDER_HOT     : Tuple[int, int, int] = (104, 198, 222)     # Active Glacier Cerulean focus border (#68c6de)
COLOR_SLATE_SURFACE  : Tuple[int, int, int] = (17, 20, 30)        # Charcoal-slate studio panel base (#11141e)
COLOR_SLATE_CARD     : Tuple[int, int, int] = (24, 28, 40)        # Elevated dark-slate card fill (#181c28)
COLOR_RIM_LIGHT      : Tuple[int, int, int] = (216, 224, 240)     # Cool-silver glassmorphic specular border (#d8e0f0)

# Coordinate & Axis Neutrals
COLOR_GRID_MICRO     : Tuple[int, int, int] = (22, 27, 40)        # Subtle blueprint micro-lattice (#161b28)
COLOR_GRID_MAJOR     : Tuple[int, int, int] = (40, 48, 68)        # Subtle blueprint major coordinate lattice (#283044)
COLOR_AXIS           : Tuple[int, int, int] = (126, 136, 158)     # Brushed pewter coordinate axes & fulcrums (#7e889e)

# ═════════════════════════════════════════════════════════════════════════════
# 2. BRAND IDENTITY CHROMATIC ACCENTS (10% Refined Studio Focus)
# ═════════════════════════════════════════════════════════════════════════════
STUDIO_GLACIER       : Tuple[int, int, int] = (104, 198, 222)     # #68C6DE — Glacier Cerulean (primary variables, linear curves)
STUDIO_SAPPHIRE      : Tuple[int, int, int] = (92, 146, 214)      # #5C92D6 — Steel Sapphire (vector fields, atmospheric fill)
STUDIO_IRIS          : Tuple[int, int, int] = (154, 148, 226)     # #9A94E2 — Muted Periwinkle-Iris (secondary variables, depth)
STUDIO_AMBER         : Tuple[int, int, int] = (238, 186, 98)      # #EEBA62 — Champagne Amber-Gold (answers, milestones, parabolas)
STUDIO_CORAL         : Tuple[int, int, int] = (232, 114, 118)     # #E87276 — Editorial Coral-Rose (unknowns '?', contrast hooks)
STUDIO_SAGE          : Tuple[int, int, int] = (108, 206, 166)     # #6CCEA6 — Soft Sage-Emerald (equilibrium lock, verified proof)
STUDIO_AXIS          : Tuple[int, int, int] = COLOR_AXIS          # Brushed pewter coordinate axes & fulcrums

COLOR_CYAN_GLOW      : Tuple[int, int, int] = STUDIO_GLACIER      # Signature Glacier Cerulean
COLOR_BRAND_PRIMARY  : Tuple[int, int, int] = STUDIO_GLACIER      # Universal Primary Accent alias
COLOR_NEON_BLUE      : Tuple[int, int, int] = STUDIO_SAPPHIRE     # Steel Sapphire (curvature, fields, depth)
COLOR_BRAND_SECONDARY: Tuple[int, int, int] = STUDIO_SAPPHIRE     # Universal Secondary Accent alias
COLOR_VIOLET_DEPTH   : Tuple[int, int, int] = STUDIO_IRIS         # Muted Periwinkle-Iris (higher dimensions)
COLOR_BRAND_TERTIARY : Tuple[int, int, int] = STUDIO_IRIS         # Universal Tertiary Accent alias

# Symbolic Scientific Accents
COLOR_ACCENT_GOLD    : Tuple[int, int, int] = STUDIO_AMBER        # Champagne Amber-Gold (answers, Golden Ratio, breakthroughs)
COLOR_ACCENT_PINK    : Tuple[int, int, int] = STUDIO_CORAL        # Editorial Coral-Rose (missing values, divergence)
COLOR_ACCENT_EMERALD : Tuple[int, int, int] = STUDIO_SAGE         # Soft Sage-Emerald (equilibrium, invariants, proof)

# ═════════════════════════════════════════════════════════════════════════════
# 3. SEMANTIC FEEDBACK & DIAGNOSTICS (Calculus & Proof Verification)
# ═════════════════════════════════════════════════════════════════════════════
COLOR_SUCCESS        : Tuple[int, int, int] = STUDIO_SAGE         # Verified Proofs / Equilibrium Lock
COLOR_WARNING        : Tuple[int, int, int] = STUDIO_AMBER        # Asymptotic Boundaries / Caution
COLOR_ALERT          : Tuple[int, int, int] = STUDIO_CORAL        # Singularities / Missing Unknowns
COLOR_INFO           : Tuple[int, int, int] = STUDIO_GLACIER      # Derivation Steps / Pedagogical Callouts

# ═════════════════════════════════════════════════════════════════════════════
# 4. HIERARCHICAL TYPOGRAPHY TOKENS (Warm Optical Comfort)
# ═════════════════════════════════════════════════════════════════════════════
STUDIO_INK_HERO      : Tuple[int, int, int] = (246, 244, 238)     # Warm Ivory Pearl display headlines & hero matrices (#f6f4ee)
STUDIO_INK_PRIMARY   : Tuple[int, int, int] = (234, 236, 242)     # Alabaster primary equation ink (#eaeef2 / #eaeaf2)
STUDIO_INK_DIM       : Tuple[int, int, int] = (148, 156, 176)     # Pewter slate delimiters, commas & secondary labels (#949cb0)

COLOR_TEXT_HERO      : Tuple[int, int, int] = STUDIO_INK_HERO
COLOR_TEXT_TITLE     : Tuple[int, int, int] = STUDIO_INK_PRIMARY
COLOR_TEXT_PRIMARY   : Tuple[int, int, int] = STUDIO_INK_PRIMARY
COLOR_TEXT_BODY      : Tuple[int, int, int] = (208, 214, 228)     # Soft alabaster body text (#d0d6e4)
COLOR_TEXT_DIM       : Tuple[int, int, int] = STUDIO_INK_DIM
COLOR_TEXT_MUTED     : Tuple[int, int, int] = (102, 110, 130)     # Quiet coordinate scales (#666e82)
COLOR_TEXT_FAINT     : Tuple[int, int, int] = (62, 70, 88)        # Subtle blueprint telemetry (#3e4658)

# ═════════════════════════════════════════════════════════════════════════════
# 5. SCIENTIFIC VISUALIZATION RAMPS (3D Manifolds, Heatmaps, Plots)
# ═════════════════════════════════════════════════════════════════════════════
# Primary Studio Manifold: Glacier -> Steel Sapphire -> Periwinkle-Iris
RAMP_QUANTUM : List[Tuple[int, int, int]] = [
    STUDIO_GLACIER,
    STUDIO_SAPPHIRE,
    STUDIO_IRIS,
]

# Spacetime Gravitational Well: Warm Obsidian -> Slate -> Sapphire -> Glacier -> Ivory Pearl
RAMP_SPACETIME : List[Tuple[int, int, int]] = [
    COLOR_BG_VOID,
    (18, 26, 44),
    STUDIO_SAPPHIRE,
    STUDIO_GLACIER,
    STUDIO_INK_HERO,
]

# Physical Heatmap & Probability Density: Void -> Sapphire -> Glacier -> Champagne Amber -> Pearl
RAMP_HEATMAP : List[Tuple[int, int, int]] = [
    COLOR_BG_VOID,
    STUDIO_SAPPHIRE,
    STUDIO_GLACIER,
    STUDIO_AMBER,
    STUDIO_INK_HERO,
]

# Editorial Dispersion: Glacier -> Sapphire -> Iris -> Coral -> Amber
RAMP_SPECTRUM : List[Tuple[int, int, int]] = [
    STUDIO_GLACIER,
    STUDIO_SAPPHIRE,
    STUDIO_IRIS,
    STUDIO_CORAL,
    STUDIO_AMBER,
]

RAMP_PRIMARY = RAMP_QUANTUM

# Canonical Studio Effect Specs (Scene 3 Visual Standard)
GRIDNUM_STUDIO_EFFECTS: Dict[str, Any] = {
    "background": "aurora_studio",
    "grain_alpha": 0.042,
    "vignette": False,
    "spotlight": False,
    "heading_font": "Oswald-Bold.ttf",
    "heading_size": 92,
    "heading_vs_size": 62,
    "heading_glow_radius": 240.0,
    "heading_glow_alpha": 0.11,
    "heading_divider_width": 320.0,
    "panel_variant": "glass_card",
    "panel_bg_alpha": 46,
    "panel_rim_color": COLOR_RIM_LIGHT,
    "panel_border_width": 1.6,
    "panel_glow_alpha": 0.14,
    "graph_show_grid": False,
    "graph_axis_width": 4.0,
    "graph_line_width": 4.6,
    "graph_tick_font_size": 30,
    "tracer_glow_radius": 26.0,
    "tracer_core_radius": 6.5,
    "micro_motion_preset": "cinematic",
    "micro_motion_camera_drift": False,
}

# ═════════════════════════════════════════════════════════════════════════════
# 6. LUMINOUS VECTOR SHADING & UTILITY HELPERS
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

def typst_color(rgb: Tuple[int, int, int]) -> str:
    """Returns a Typst-compatible rgb color constructor: `rgb(r, g, b)`."""
    return f"rgb({rgb[0]}, {rgb[1]}, {rgb[2]})"

def latex_color(rgb: Tuple[int, int, int]) -> str:
    """Returns a LaTeX xcolor HTML string: `\\color[HTML]{RRGGBB}`."""
    return f"\\color[HTML]{{{rgb[0]:02X}{rgb[1]:02X}{rgb[2]:02X}}}"

def get_luminous_spec(
    color: Tuple[int, int, int] = COLOR_CYAN_GLOW,
    scale: float = 1.0,
    base_width: float = 4.5
) -> Dict[str, Dict[str, Any]]:
    """
    Returns restrained 4-tier cinema-studio vector synthesis parameters for Skia rendering:
    Atmospheric Bloom -> Soft Aura -> Crisp Chroma Core -> Warm Ivory Pearl Centerline.
    """
    return {
        "bloom": {
            "color": to_skia(color, 68),
            "width": base_width * 3.3 * scale,
            "blur": 7.5 * scale,
        },
        "aura": {
            "color": to_skia(color, 148),
            "width": base_width * 1.75 * scale,
            "blur": 2.4 * scale,
        },
        "core": {
            "color": to_skia(color, 250),
            "width": base_width * scale,
            "blur": 0.0,
        },
        "centerline": {
            "color": to_skia(COLOR_TEXT_HERO, 235),
            "width": max(1.0, base_width * 0.38 * scale),
            "blur": 0.0,
        },
    }

# ═════════════════════════════════════════════════════════════════════════════
# 7. CLIENT PALETTE BINDINGS (engine.presentation & engine.documents Interop)
# ═════════════════════════════════════════════════════════════════════════════
CLIENT_PALETTE: Dict[str, Any] = {
    "BG": COLOR_BG_VOID,
    "BG_DEEP": COLOR_BG_VOID,
    "SURFACE": COLOR_BG_SURFACE,
    "CARD": COLOR_BG_CARD,
    "BORDER": COLOR_BORDER,
    "BORDER_HOT": COLOR_BORDER_HOT,
    "ACCENT": COLOR_BRAND_PRIMARY,
    "SECONDARY": COLOR_BRAND_SECONDARY,
    "TERTIARY": COLOR_BRAND_TERTIARY,
    "GOLD": COLOR_ACCENT_GOLD,
    "WHITE": COLOR_TEXT_HERO,
    "TEXT_MAIN": COLOR_TEXT_PRIMARY,
    "TEXT_BODY": COLOR_TEXT_BODY,
    "MUTED": COLOR_TEXT_DIM,
}

GRIDNUM_PALETTE = CLIENT_PALETTE
