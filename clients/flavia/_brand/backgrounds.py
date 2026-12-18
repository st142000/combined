"""
Flávia Ceccato — Client Studio Background Roster.

Provides selectable brand-aligned video backdrops for presenter Shorts,
explainers, keynotes, and data visualizations. ``DEFAULT_BACKGROUND`` points
to ``"executive_study"`` while other presets can be selected per video via
``resolve_background("flavia", background_name=...)``.
"""

import os
import sys
from typing import Callable, Dict, Optional

if not __package__:
    _brand_dir = os.path.dirname(os.path.abspath(__file__))
    _client_name = os.path.basename(os.path.dirname(_brand_dir))
    _root = os.path.dirname(os.path.dirname(os.path.dirname(_brand_dir)))
    if _root not in sys.path:
        sys.path.insert(0, _root)
    __package__ = f"clients.{_client_name}._brand"

from engine.environment import (
    AnimatedBackground,
    ArchitecturalStudioBackdrop,
    MathGridBackground,
    StudioRoomBackdrop,
)
from .palette import (
    COLOR_BG_VOID,
    COLOR_BORDER_SUBTLE,
    COLOR_BRAND_PRIMARY,
    COLOR_BRAND_SECONDARY,
)


def executive_study(
    width: int = 1080,
    height: int = 1920,
    scale: Optional[float] = None,
    **overrides,
) -> ArchitecturalStudioBackdrop:
    """Default presenter study: warm greige-slate gallery plaster, recessed bookcases, and smoked walnut floor."""
    return ArchitecturalStudioBackdrop(
        width=width,
        height=height,
        style="executive_study",
        scale=scale,
        **overrides,
    )


def ivory_studio(
    width: int = 1080,
    height: int = 1920,
    scale: Optional[float] = None,
    **overrides,
) -> ArchitecturalStudioBackdrop:
    """Bright daylight minimalist interior matching Flávia's portrait: warm ivory paneling and light-oak floor."""
    return ArchitecturalStudioBackdrop(
        width=width,
        height=height,
        style="ivory_studio",
        scale=scale,
        **overrides,
    )


def cosmic_halo(
    width: int = 1080,
    height: int = 1920,
    scale: Optional[float] = None,
    **overrides,
) -> ArchitecturalStudioBackdrop:
    """Deep Existential Intelligence backdrop with centered slate-blue halo, gold/cyan rim light, and fine grid."""
    overrides.setdefault("key_color", COLOR_BRAND_PRIMARY)
    overrides.setdefault("rim_color", COLOR_BRAND_SECONDARY)
    overrides.setdefault("wall_tint", COLOR_BG_VOID)
    return ArchitecturalStudioBackdrop(
        width=width,
        height=height,
        style="cosmic_halo",
        scale=scale,
        **overrides,
    )


def lecture_grid(
    width: int = 1080,
    height: int = 1920,
    scale: Optional[float] = None,
    **overrides,
) -> MathGridBackground:
    """Clean cosmic obsidian graph backdrop for equations, diagrams, and full-visual explanation segments."""
    opts = dict(
        bg_color=COLOR_BG_VOID,
        line_color=COLOR_BORDER_SUBTLE,
        cell_size=64,
        major_every=4,
        minor_opacity=0.14,
        major_opacity=0.26,
        vignette=False,
        spotlight=False,
    )
    opts.update(overrides)
    return MathGridBackground(width=width, height=height, scale=scale, **opts)


def warm_podcast_studio(
    width: int = 1080,
    height: int = 1920,
    scale: Optional[float] = None,
    **overrides,
) -> StudioRoomBackdrop:
    """Legacy moody slat-wall studio preset for casual conversational cuts."""
    overrides.setdefault("key_color", COLOR_BRAND_PRIMARY)
    overrides.setdefault("rim_color", COLOR_BRAND_SECONDARY)
    return StudioRoomBackdrop(width=width, height=height, preset="podcast_studio", scale=scale, **overrides)


DEFAULT_BACKGROUND: str = "executive_study"

CLIENT_BACKGROUNDS: Dict[str, Callable[..., AnimatedBackground]] = {
    "executive_study": executive_study,
    "ivory_studio": ivory_studio,
    "cosmic_halo": cosmic_halo,
    "lecture_grid": lecture_grid,
    "warm_podcast_studio": warm_podcast_studio,
}

# Recommended video use-cases for automated production workflows
BACKGROUND_VIDEO_GUIDE: Dict[str, str] = {
    "executive_study": "Default anchor & talking-head videos (research, book essays, critical thinking).",
    "ivory_studio": "Daylight lifestyle portraits, warm personal commentary, and casual Q&A.",
    "cosmic_halo": "AI, neuroscience, consciousness, and Existential Intelligence deep dives.",
    "lecture_grid": "Split-screen top panels, full-visual graphs, proofs, and analytical explainers.",
    "warm_podcast_studio": "Casual moody podcast / interview snippets.",
}

__all__ = [
    "BACKGROUND_VIDEO_GUIDE",
    "CLIENT_BACKGROUNDS",
    "DEFAULT_BACKGROUND",
    "cosmic_halo",
    "executive_study",
    "ivory_studio",
    "lecture_grid",
    "warm_podcast_studio",
]


if __name__ == "__main__":
    from engine.environment import run_client_background_check_cli

    run_client_background_check_cli(os.path.basename(os.path.dirname(__brand_dir := os.path.dirname(os.path.abspath(__file__)))), out_dir=_brand_dir)
