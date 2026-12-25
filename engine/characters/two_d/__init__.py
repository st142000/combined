"""
2D Rigged Puppet Character Subpackage (`engine.characters.two_d`).

Contains the Skia vector puppet rig (`PuppetCharacter` / `PuppetCharacter2D`),
2.5D facial and torso primitives, procedural vector hair, clothing, hands, feet,
and accessories.
"""

from ._prim_base import (
    FEATURE_COLOR,
    MOUTH_COLOR,
    WHITE,
    PivotObject,
    PuppetCircle,
    PuppetEllipse,
    PuppetSegment,
)
from ._prim_face import PuppetEye, PuppetEyebrow, PuppetHead, PuppetNose
from ._prim_mouths import (
    PuppetFrown,
    PuppetOpenMouth,
    PuppetPill,
    PuppetSmile,
    PuppetSmirk,
    PuppetTalkingMouth,
)
from ._prim_torso import (
    PuppetNeck,
    PuppetTorso,
    get_arm_clearance_mask,
    get_neck_specs,
    get_shoulder_slope_y,
    get_torso_path,
)
from .accessories import _draw_accessories
from .clothing import (
    _draw_bowtie,
    _draw_shirt_and_neckwear,
    _get_shirt_mods,
    _make_ribbon_polygon,
)
from .feet import render_character_leg_and_foot
from .hair import _draw_hair, _draw_hair_back_drape, _draw_head_mask
from .hands import render_character_arm_and_hand
from .rig import PuppetCharacter

PuppetCharacter2D = PuppetCharacter

__all__ = [
    "WHITE",
    "FEATURE_COLOR",
    "MOUTH_COLOR",
    "PivotObject",
    "PuppetSegment",
    "PuppetCircle",
    "PuppetEllipse",
    "PuppetEye",
    "PuppetEyebrow",
    "PuppetHead",
    "PuppetNose",
    "PuppetNeck",
    "PuppetTorso",
    "get_neck_specs",
    "get_torso_path",
    "get_shoulder_slope_y",
    "get_arm_clearance_mask",
    "PuppetSmile",
    "PuppetFrown",
    "PuppetPill",
    "PuppetOpenMouth",
    "PuppetSmirk",
    "PuppetTalkingMouth",
    "_draw_head_mask",
    "_draw_hair_back_drape",
    "_draw_hair",
    "_draw_accessories",
    "_draw_bowtie",
    "_make_ribbon_polygon",
    "_draw_shirt_and_neckwear",
    "_get_shirt_mods",
    "render_character_arm_and_hand",
    "render_character_leg_and_foot",
    "PuppetCharacter",
    "PuppetCharacter2D",
]
