"""
Specialized character archetypes (ManCharacter, WomanCharacter).
"""

from dataclasses import replace
from typing import Optional

from .config import CharacterConfig
from .two_d.rig import PuppetCharacter
from .types import BodyType, FaceShape, HairStyle, ShirtStyle


class ManCharacter(PuppetCharacter):
    """Male character archetype defaulting to square jaw, short dark hair, and casual t-shirt."""

    def __init__(
        self,
        scale_factor: float = 100,
        config: CharacterConfig = None,
        direction: str = "front",
        x: Optional[float] = None,
        y: Optional[float] = None,
        **kwargs,
    ):
        """Initialize instance state."""
        if config is None:
            config = CharacterConfig(
                character_id="classic_man",
                body_type=BodyType.AVERAGE,
                face_shape=FaceShape.SQUARE,
                skin_tone="medium",
                shirt_style=ShirtStyle.T_SHIRT,
                shirt_color=(50, 80, 160),
                pants_color=(35, 35, 70),
                shoes_color=(30, 20, 10),
                hair_style=HairStyle.SHORT,
                hair_color="dark_brown",
            )
        elif not config.character_id:
            config = replace(config, character_id="classic_man")
        super().__init__(scale_factor=scale_factor, config=config, **kwargs)
        self.direction = direction
        if x is not None:
            self.x = x
        if y is not None:
            self.y = y
        self.update_pose()


class WomanCharacter(PuppetCharacter):
    """Female leader character archetype with slim build, oval face, suit, and long hair."""

    def __init__(
        self,
        scale_factor: float = 100,
        config: CharacterConfig = None,
        direction: str = "front",
        x: Optional[float] = None,
        y: Optional[float] = None,
        **kwargs,
    ):
        """Initialize instance state."""
        if config is None:
            config = CharacterConfig(
                character_id="woman_leader",
                body_type=BodyType.SLIM,
                face_shape=FaceShape.OVAL,
                skin_tone="light",
                shirt_style=ShirtStyle.SUIT,
                shirt_color=(20, 30, 60),
                pants_color=(20, 25, 55),
                shoes_color=(20, 10, 10),
                hair_style=HairStyle.LONG,
                hair_color="dark_brown",
                width_factor=1.08,
                limb_thickness=1.04,
                brow_y_offset=0.010,
                eye_size=0.86,
                face_width=0.95,
            )
        elif not config.character_id:
            config = replace(config, character_id="woman_leader")
        super().__init__(scale_factor=scale_factor, config=config, **kwargs)
        self.direction = direction
        if x is not None:
            self.x = x
        if y is not None:
            self.y = y
        self.update_pose()


__all__ = ["ManCharacter", "WomanCharacter"]
