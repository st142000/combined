"""
Enums defining character anatomy, styling, and expressions.
"""

from enum import Enum


class FaceShape(Enum):
    """Supported cranial and jawline silhouettes."""

    OVAL = "oval"
    ROUND = "round"
    SQUARE = "square"
    DIAMOND = "diamond"
    HEART = "heart"


class BodyType(Enum):
    """Preset torso and limb proportion archetypes."""

    AVERAGE = "average"
    SLIM = "slim"
    STOCKY = "stocky"
    CHILD = "child"
    TALL = "tall"


class HairStyle(Enum):
    """Supported hairstyle silhouettes."""

    BALD = "bald"
    SHORT = "short"
    MEDIUM = "medium"
    LONG = "long"
    MOHAWK = "mohawk"
    BUN = "bun"
    SPIKY = "spiky"
    SIDE_PART = "side_part"


class ShirtStyle(Enum):
    """Supported upper-body garment silhouettes."""

    T_SHIRT = "t_shirt"
    DRESS_SHIRT = "dress_shirt"
    HOODIE = "hoodie"
    TANK_TOP = "tank_top"
    SUIT = "suit"


class Expression(Enum):
    """Supported facial expressions."""

    NEUTRAL = "neutral"
    HAPPY = "happy"
    SAD = "sad"
    SURPRISED = "surprised"
    ANGRY = "angry"
    THINKING = "thinking"


class HandPose(Enum):
    """Supported sculpted hand poses."""

    RELAXED = "relaxed"
    OPEN = "open"
    POINT = "point"
    THINKING = "thinking"
    FIST = "fist"
    PINCH = "pinch"
    GRIP = "grip"
    PEACE = "peace"
    THUMBS_UP = "thumbs_up"


__all__ = [
    "BodyType",
    "Expression",
    "FaceShape",
    "HairStyle",
    "HandPose",
    "ShirtStyle",
]
