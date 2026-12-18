"""
Gridnum Brand Character Roster — Single Source of Truth for Gridnum's Canonical Host.

Enforces the studio identity + wardrobe split:
- Untouchable identity anchors (face, proportions, skin tone, hair, and signature
  brushed-pewter glasses) are locked once on ``_GRIDNUM_HOST_BASE``.
- Per-video clothing & accent ties adapt cleanly via ``apply_video_wardrobe(...)``
  (e.g., ``resolve_character_config("gridnum", "host", wardrobe={"outfit": "suit", "accent_color": ...})``)
  using low-chroma studio fabrics that harmonize with any video's lighting.
"""

import os
import sys
from dataclasses import replace
from typing import Callable, Dict, Optional

if not __package__:
    _brand_dir = os.path.dirname(os.path.abspath(__file__))
    _client_name = os.path.basename(os.path.dirname(_brand_dir))
    _root = os.path.dirname(os.path.dirname(os.path.dirname(_brand_dir)))
    if _root not in sys.path:
        sys.path.insert(0, _root)
    __package__ = f"clients.{_client_name}._brand"

from engine.characters import (
    STUDIO_GLASSES_PEWTER,
    CharacterConfig,
    CharacterPresets,
    apply_video_wardrobe,
)
from .palette import COLOR_BRAND_PRIMARY, COLOR_BRAND_SECONDARY


# Calibrated cinema-documentary compositing defaults (matched to Scene 3 & aurora_studio)
GRIDNUM_HOST_COMPOSITE = {
    "saturation": 0.84,
    "exposure": 0.92,
    "ambient_rgb": (12, 16, 26),
    "ambient_lift": 0.22,
    "key_rim_color": COLOR_BRAND_PRIMARY,
    "key_rim_alpha": 102,
    "key_rim_offset": (3.0, -0.8),
    "fill_rim_color": COLOR_BRAND_SECONDARY,
    "fill_rim_alpha": 48,
    "fill_rim_offset": (-2.4, -1.0),
    "bottom_fade_frac": 0.24,
    "bottom_fade_alpha": 175,
    "backdrop_shadow_alpha": 110,
    "tint_rgb": (0.97, 0.99, 1.03),
}


# Locked Gridnum host identity: face, hair, body, and signature brushed-pewter frames
_GRIDNUM_HOST_BASE = replace(
    CharacterPresets.software_engineer(),
    character_id="gridnum_host",
    glasses=True,
    glasses_style="rounded_square",
    glasses_color=STUDIO_GLASSES_PEWTER,
    eye_contact_camera=True,
    drop_shadow=False,
)


def host(
    outfit: str = "suit",
    accent_color: Optional[tuple] = None,
    **overrides,
) -> CharacterConfig:
    """
    Canonical Gridnum host with locked identity + video-calibrated studio wardrobe.
    Default is tailored slate-obsidian suit with a muted cyan silk tie.
    """
    cfg = apply_video_wardrobe(
        _GRIDNUM_HOST_BASE,
        outfit=outfit,
        accent_color=accent_color if accent_color is not None else COLOR_BRAND_PRIMARY,
    )
    return CharacterConfig.from_dict(overrides, base=cfg) if overrides else cfg


def engineer(**overrides) -> CharacterConfig:
    """Gridnum host in smart-casual muted slate hoodie (identity & pewter frames locked)."""
    return host(outfit="casual", **overrides)


def software_engineer(**overrides) -> CharacterConfig:
    """Alias for ``engineer`` matching the built-in ``software_engineer`` key."""
    return engineer(**overrides)


def engineer_suit(**overrides) -> CharacterConfig:
    """Gridnum host in formal dark slate-obsidian suit with muted cyan tie."""
    return host(outfit="suit", **overrides)


DEFAULT_CHARACTER: str = "host"

CLIENT_CHARACTERS: Dict[str, Callable[[], CharacterConfig]] = {
    "host": host,
    "engineer": engineer,
    "software_engineer": software_engineer,
    "engineer_suit": engineer_suit,
}

__all__ = [
    "CLIENT_CHARACTERS",
    "DEFAULT_CHARACTER",
    "GRIDNUM_HOST_COMPOSITE",
    "engineer",
    "engineer_suit",
    "host",
    "software_engineer",
]


if __name__ == "__main__":
    _brand_dir = os.path.dirname(os.path.abspath(__file__))
    _root = os.path.dirname(os.path.dirname(os.path.dirname(_brand_dir)))
    if _root not in sys.path:
        sys.path.insert(0, _root)
    from character import run_client_check_cli

    run_client_check_cli(os.path.basename(os.path.dirname(_brand_dir)), out_dir=_brand_dir)
