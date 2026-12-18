"""
Flávia Ceccato — Brand Character Roster.

Defines Flávia's primary presenter character calibrated to her portrait
(oval sculpted face, sage-green eyes, arched dark brows, berry-rose lips,
long wavy chestnut-brown hair, gold drop earrings, tailored black blazer
over a violet/plum lace V-neck top), plus keynote/casual variants.
"""

import os
import sys
from dataclasses import replace
from typing import Callable, Dict

if not __package__:
    _brand_dir = os.path.dirname(os.path.abspath(__file__))
    _client_name = os.path.basename(os.path.dirname(_brand_dir))
    _root = os.path.dirname(os.path.dirname(os.path.dirname(_brand_dir)))
    if _root not in sys.path:
        sys.path.insert(0, _root)
    __package__ = f"clients.{_client_name}._brand"

from engine.characters import (
    BodyType,
    CharacterConfig,
    FaceShape,
    HairStyle,
    ShirtStyle,
)
from . import character_parts as _flavia_parts  # noqa: F401  (registers client layers)
from .palette import (
    COLOR_ACCENT_GOLD,
    COLOR_BG_CARD,
    COLOR_BG_SURFACE,
    COLOR_BRAND_TERTIARY,
)


_FLAVIA_IDENTITY = CharacterConfig(
    character_id="woman_leader",
    body_type=BodyType.SLIM,
    width_factor=1.20,
    limb_thickness=1.12,
    arm_thickness=1.00,
    leg_thickness=1.04,
    # Face geometry & sculpting matching portrait (healthy soft oval jawline, defined cheekbones)
    face_shape=FaceShape.OVAL,
    head_scale=1.0,
    face_width=0.92,
    face_height=1.04,
    jaw_width=0.86,
    chin_length=0.95,
    cheek_fullness=1.06,
    forehead_height=0.98,
    # Eyes, brows, nose, berry-rose lips
    eye_size=0.87,
    eye_spacing=0.98,
    eye_color=(98, 126, 98),            # Hazel-green eyes
    brow_spacing=1.0,
    brow_y_offset=0.006,
    nose_style="sculpted",
    nose_scale=0.94,
    nose_width=0.88,
    nose_length=1.04,
    mouth_y_offset=0.0,
    lip_color=(172, 50, 74),            # Berry-rose lipstick
    # Fair-warm complexion & long wavy chestnut-brown hair
    skin_tone="custom",
    skin_color=(244, 212, 188),
    hair_style=HairStyle.LONG,
    hair_color="custom",
    hair_color_rgb=(74, 48, 34),        # Rich chestnut brown
    suppress_base_hair=True,
    # Face & wavy hair custom layers
    custom_face_layers=("flavia_face_makeup",),
    custom_head_layers=("flavia_wavy_hair",),
)


def flavia(**overrides) -> CharacterConfig:
    """Flávia's signature look: black tailored blazer over a plum-violet lace V-neck top."""
    cfg = replace(
        _FLAVIA_IDENTITY,
        shirt_style=ShirtStyle.SUIT,
        shirt_color=(26, 30, 38),       # Tailored charcoal-black blazer
        pants_color=(22, 26, 34),
        shoes_color=(20, 20, 24),
        tie=False,
        bowtie=False,
        open_suit_front=True,
        custom_torso_layers=("flavia_plum_lace_vneck",),
    )
    return CharacterConfig.from_dict(overrides, base=cfg) if overrides else cfg


def flavia_keynote(**overrides) -> CharacterConfig:
    """Flávia in a formal dark navy-obsidian keynote suit with champagne-gold accents."""
    cfg = replace(
        _FLAVIA_IDENTITY,
        shirt_style=ShirtStyle.SUIT,
        shirt_color=COLOR_BG_CARD,
        pants_color=COLOR_BG_SURFACE,
        shoes_color=(20, 20, 24),
        glasses=True,
        glasses_style="round",
        glasses_color=COLOR_ACCENT_GOLD,
        glasses_scale=1.10,
        tie=False,
        open_suit_front=True,
        custom_torso_layers=("flavia_plum_lace_vneck",),
    )
    return CharacterConfig.from_dict(overrides, base=cfg) if overrides else cfg


def flavia_casual(**overrides) -> CharacterConfig:
    """Flávia in a brand-violet casual hoodie."""
    cfg = replace(
        _FLAVIA_IDENTITY,
        shirt_style=ShirtStyle.HOODIE,
        shirt_color=COLOR_BRAND_TERTIARY,
        pants_color=(26, 30, 42),
        shoes_color=(240, 242, 248),
        tie=False,
    )
    return CharacterConfig.from_dict(overrides, base=cfg) if overrides else cfg


DEFAULT_CHARACTER: str = "flavia"

CLIENT_CHARACTERS: Dict[str, Callable[[], CharacterConfig]] = {
    "flavia": flavia,
    "host": flavia,
    "flavia_keynote": flavia_keynote,
    "flavia_casual": flavia_casual,
}

__all__ = [
    "CLIENT_CHARACTERS",
    "DEFAULT_CHARACTER",
    "flavia",
    "flavia_casual",
    "flavia_keynote",
]


if __name__ == "__main__":
    import os
    import sys

    _brand_dir = os.path.dirname(os.path.abspath(__file__))
    _root = os.path.dirname(os.path.dirname(os.path.dirname(_brand_dir)))
    if _root not in sys.path:
        sys.path.insert(0, _root)
    from character import run_client_check_cli

    run_client_check_cli(os.path.basename(os.path.dirname(_brand_dir)), out_dir=_brand_dir)
