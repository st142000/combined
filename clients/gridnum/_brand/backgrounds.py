"""
Gridnum Studio Background Roster — Single Source of Truth for Per-Video Backdrops.

Defines named video backdrops calibrated to Gridnum's Cosmic Obsidian Void &
Quantum Cyan/Blue palette tokens from ``.palette``.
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
    GradientBackground,
    MathGridBackground,
    StudioRoomBackdrop,
)
from .palette import (
    COLOR_ACCENT_PINK,
    COLOR_BG_DARK,
    COLOR_BG_VOID,
    COLOR_BORDER,
    COLOR_BRAND_PRIMARY,
    COLOR_BRAND_SECONDARY,
    COLOR_VIOLET_DEPTH,
)


def cosmic_halo(
    width: int = 1920,
    height: int = 1080,
    scale: Optional[float] = None,
    **overrides,
) -> ArchitecturalStudioBackdrop:
    """Default Gridnum studio backdrop: Cosmic Obsidian void with cyan/blue halo lighting."""
    overrides.setdefault("key_color", COLOR_BRAND_PRIMARY)
    overrides.setdefault("rim_color", COLOR_BRAND_SECONDARY)
    overrides.setdefault("wall_tint", COLOR_BG_VOID)
    return ArchitecturalStudioBackdrop(width=width, height=height, style="cosmic_halo", scale=scale, **overrides)


def modern_office(
    width: int = 1920,
    height: int = 1080,
    scale: Optional[float] = None,
    **overrides,
) -> StudioRoomBackdrop:
    """Cool navy acoustic-slat room backdrop for presenter cuts and split-screen Shorts."""
    overrides.setdefault("key_color", COLOR_BRAND_PRIMARY)
    overrides.setdefault("rim_color", COLOR_BRAND_SECONDARY)
    return StudioRoomBackdrop(width=width, height=height, preset="modern_office", scale=scale, **overrides)


def diagram_grid(
    width: int = 1920,
    height: int = 1080,
    scale: Optional[float] = None,
    **overrides,
) -> MathGridBackground:
    """Clean vignette-free mathematical coordinate grid backdrop for explainers and visual stages."""
    opts = dict(
        bg_color=COLOR_BG_VOID,
        line_color=COLOR_BORDER,
        cell_size=64,
        major_every=4,
        minor_opacity=0.14,
        major_opacity=0.26,
        vignette=False,
        spotlight=False,
    )
    opts.update(overrides)
    return MathGridBackground(width=width, height=height, scale=scale, **opts)


def executive_study(
    width: int = 1920,
    height: int = 1080,
    scale: Optional[float] = None,
    **overrides,
) -> ArchitecturalStudioBackdrop:
    """Warm architectural gallery study with soft-focus bookcases for authority explainers."""
    return ArchitecturalStudioBackdrop(width=width, height=height, style="executive_study", scale=scale, **overrides)


def aurora_studio(
    width: int = 1920,
    height: int = 1080,
    scale: Optional[float] = None,
    **overrides,
) -> GradientBackground:
    """Canonical Gridnum studio backdrop (Scene 3 standard): warm obsidian void, sapphire/glacier/umber washes & matte grain."""
    opts = dict(
        mode="aurora_mesh",
        theme="deep_indigo",
        color_b=(10, 12, 18),
        color_a=(20, 24, 34),
        aurora_blooms=(
            ((0.15, 0.16), (44, 58, 92), 0.60, 0.17),
            ((0.86, 0.82), (28, 70, 84), 0.64, 0.15),
            ((0.82, 0.15), (96, 62, 48), 0.46, 0.09),
        ),
        grain_alpha=0.042,
        vignette=False,
    )
    opts.update(overrides)
    return GradientBackground(width=width, height=height, scale=scale, **opts)


DEFAULT_BACKGROUND: str = "aurora_studio"

CLIENT_BACKGROUNDS: Dict[str, Callable[..., AnimatedBackground]] = {
    "aurora_studio": aurora_studio,
    "cosmic_halo": cosmic_halo,
    "modern_office": modern_office,
    "diagram_grid": diagram_grid,
    "executive_study": executive_study,
}

__all__ = [
    "CLIENT_BACKGROUNDS",
    "DEFAULT_BACKGROUND",
    "aurora_studio",
    "cosmic_halo",
    "diagram_grid",
    "executive_study",
    "modern_office",
]


if __name__ == "__main__":
    from engine.environment import run_client_background_check_cli

    _brand_dir = os.path.dirname(os.path.abspath(__file__))
    run_client_background_check_cli(os.path.basename(os.path.dirname(_brand_dir)), out_dir=_brand_dir)
