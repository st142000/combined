"""
Client Character Roster — Single Source of Truth for Brand-Aligned Presenters & Cast.

Defines named characters for this client workspace using `CharacterConfig`,
`CharacterPresets`, and brand tokens from `.palette`.

Supports:
- Outfit & color binding to brand tokens (`COLOR_BRAND_PRIMARY`, `COLOR_BG_CARD`, etc.)
- Face & proportion sculpting (`face_width`, `jaw_width`, `chin_length`, `cheek_fullness`, `forehead_height`)
- Client-only custom Skia layers registered via `register_character_layer(...)`
- Chest logo overlays (`chest_logo_path`) from `_brand/logos/`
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
    STUDIO_GLASSES_PEWTER,
    BodyType,
    CharacterConfig,
    CharacterLayerContext,
    CharacterPresets,
    FaceShape,
    HairStyle,
    apply_video_wardrobe,
    register_character_layer,
)
from .palette import (
    COLOR_ACCENT_GOLD,
    COLOR_BG_CARD,
    COLOR_BG_SURFACE,
    COLOR_BRAND_PRIMARY,
    COLOR_BRAND_SECONDARY,
)


# ── Optional Client-Only Custom Skia Layers ──────────────────────────────────
# Example: register a custom lapel pin or facial trait only for this client.
# Reference its layer ID in `custom_face_layers`, `custom_head_layers`, or
# `custom_torso_layers` on `CharacterConfig`.
def _draw_brand_lapel_pin(ctx: CharacterLayerContext) -> None:
    """Example custom torso layer: renders a small glowing brand badge on the lapel."""
    if ctx.is_back or ctx.canvas is None:
        return
    import skia

    pin_x = float(ctx.cx + ctx.width * ctx.sc * 0.16)
    pin_y = float(ctx.cy - ctx.height * ctx.sc * 0.24)
    r = max(2.5, float(ctx.width * ctx.sc * 0.032))
    ctx.canvas.drawCircle(
        pin_x,
        pin_y,
        r,
        skia.Paint(Color=skia.ColorSetARGB(ctx.opacity, *COLOR_ACCENT_GOLD), AntiAlias=True),
    )


register_character_layer("template_brand_pin", _draw_brand_lapel_pin)


# ── Base Client Character Identity (Locked across all videos) ──────────────────
_HOST_BASE = CharacterConfig(
    body_type=BodyType.AVERAGE,
    face_shape=FaceShape.OVAL,
    jaw_width=1.0,
    chin_length=1.0,
    cheek_fullness=1.0,
    forehead_height=1.0,
    skin_tone="medium",
    hair_style=HairStyle.SIDE_PART,
    hair_color="dark_brown",
    eye_size=0.84,
    glasses=True,
    glasses_style="rounded_square",
    glasses_color=STUDIO_GLASSES_PEWTER,
)


def host(outfit: str = "suit", accent_color=None, **overrides) -> CharacterConfig:
    """Primary brand presenter with locked identity and low-chroma studio wardrobe."""
    cfg = apply_video_wardrobe(
        _HOST_BASE,
        outfit=outfit,
        accent_color=accent_color if accent_color is not None else COLOR_BRAND_PRIMARY,
        custom_torso_layers=("template_brand_pin",),
    )
    return CharacterConfig.from_dict(overrides, base=cfg) if overrides else cfg


def host_casual(accent_color=None, **overrides) -> CharacterConfig:
    """Same presenter identity in a low-chroma casual studio hoodie."""
    return host(outfit="casual", accent_color=accent_color, **overrides)


def guest(**overrides) -> CharacterConfig:
    """Secondary explainer character based on a built-in preset."""
    cfg = CharacterPresets.scientist()
    cfg.shirt_color = (235, 240, 248)
    cfg.pants_color = COLOR_BG_SURFACE
    return CharacterConfig.from_dict(overrides, base=cfg) if overrides else cfg


DEFAULT_CHARACTER: str = "host"

CLIENT_CHARACTERS: Dict[str, Callable[[], CharacterConfig]] = {
    "host": host,
    "host_casual": host_casual,
    "guest": guest,
}

__all__ = ["CLIENT_CHARACTERS", "DEFAULT_CHARACTER", "guest", "host", "host_casual"]


if __name__ == "__main__":
    import os
    import sys

    _brand_dir = os.path.dirname(os.path.abspath(__file__))
    _root = os.path.dirname(os.path.dirname(os.path.dirname(_brand_dir)))
    if _root not in sys.path:
        sys.path.insert(0, _root)
    from character import run_client_check_cli

    run_client_check_cli(os.path.basename(os.path.dirname(_brand_dir)), out_dir=_brand_dir)
