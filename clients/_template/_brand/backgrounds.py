"""
Client Studio Background Roster — Single Source of Truth for Per-Video Backdrops.

Defines named video backgrounds for this client workspace using engine backdrops
(`ArchitecturalStudioBackdrop`, `StudioRoomBackdrop`, `MathGridBackground`) and
brand tokens from `.palette`.

Scenes and Shorts select a client's default or video-specific background via:
    resolve_background("<client_name>", width=self.render_w, height=self.render_h, scale=self.scale)
    resolve_background("<client_name>", "<background_key>", width=..., height=..., scale=...)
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


def studio_default(
    width: int = 1920,
    height: int = 1080,
    scale: Optional[float] = None,
    **overrides,
) -> ArchitecturalStudioBackdrop:
    """Default client studio backdrop calibrated to dark-mode executive branding."""
    overrides.setdefault("key_color", COLOR_BRAND_PRIMARY)
    overrides.setdefault("rim_color", COLOR_BRAND_SECONDARY)
    overrides.setdefault("wall_tint", COLOR_BG_VOID)
    return ArchitecturalStudioBackdrop(width=width, height=height, style="cosmic_halo", scale=scale, **overrides)


def executive_study(
    width: int = 1920,
    height: int = 1080,
    scale: Optional[float] = None,
    **overrides,
) -> ArchitecturalStudioBackdrop:
    """Warm architectural gallery study with soft-focus bookcases for authority pieces."""
    return ArchitecturalStudioBackdrop(width=width, height=height, style="executive_study", scale=scale, **overrides)


def ivory_studio(
    width: int = 1920,
    height: int = 1080,
    scale: Optional[float] = None,
    **overrides,
) -> ArchitecturalStudioBackdrop:
    """Bright daylight limestone-ivory architectural interior."""
    return ArchitecturalStudioBackdrop(width=width, height=height, style="ivory_studio", scale=scale, **overrides)


def diagram_grid(
    width: int = 1920,
    height: int = 1080,
    scale: Optional[float] = None,
    **overrides,
) -> MathGridBackground:
    """Tinted mathematical grid backdrop for analytical explainers and overlays."""
    opts = dict(
        bg_color=COLOR_BG_VOID,
        line_color=COLOR_BORDER_SUBTLE,
        cell_size=64,
        major_every=4,
        minor_opacity=0.14,
        major_opacity=0.26,
        vignette=True,
        spotlight=True,
    )
    opts.update(overrides)
    return MathGridBackground(width=width, height=height, scale=scale, **opts)


def podcast_studio(
    width: int = 1920,
    height: int = 1080,
    scale: Optional[float] = None,
    **overrides,
) -> StudioRoomBackdrop:
    """Warm acoustic slat backdrop for casual podcast-style cuts."""
    overrides.setdefault("key_color", COLOR_BRAND_PRIMARY)
    overrides.setdefault("rim_color", COLOR_BRAND_SECONDARY)
    return StudioRoomBackdrop(width=width, height=height, preset="podcast_studio", scale=scale, **overrides)


DEFAULT_BACKGROUND: str = "studio_default"

CLIENT_BACKGROUNDS: Dict[str, Callable[..., AnimatedBackground]] = {
    "studio_default": studio_default,
    "executive_study": executive_study,
    "ivory_studio": ivory_studio,
    "diagram_grid": diagram_grid,
    "podcast_studio": podcast_studio,
}

__all__ = [
    "CLIENT_BACKGROUNDS",
    "DEFAULT_BACKGROUND",
    "diagram_grid",
    "executive_study",
    "ivory_studio",
    "podcast_studio",
    "studio_default",
]


if __name__ == "__main__":
    from engine.environment import run_client_background_check_cli

    _brand_dir = os.path.dirname(os.path.abspath(__file__))
    run_client_background_check_cli(os.path.basename(os.path.dirname(_brand_dir)), out_dir=_brand_dir)
