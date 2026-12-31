"""
Preconfigured archetype configurations for characters (Businessman, Gentleman, Punk, Student, etc.).
"""

from .types import FaceShape, BodyType, HairStyle, ShirtStyle
from .config import CharacterConfig


class CharacterPresets:
    """Factory methods returning curated `CharacterConfig` archetypes."""

    @staticmethod
    def default() -> CharacterConfig:
        """Returns the default balanced character configuration."""
        return CharacterConfig(head_scale=0.92, eye_size=0.86)

    @staticmethod
    def businessman() -> CharacterConfig:
        """Returns a suited businessman preset with glasses and classic tie."""
        return CharacterConfig(
            character_id="businessman",
            body_type=BodyType.AVERAGE, body_sex="male",
            face_shape=FaceShape.SQUARE,
            head_scale=0.92, face_width=0.94, face_height=0.94,
            skin_tone="medium", shirt_style=ShirtStyle.SUIT,
            shirt_color=(45, 95, 180), pants_color=(35, 75, 150),
            shoes_color=(50, 25, 15), hair_style=HairStyle.SIDE_PART,
            hair_color="dark_brown", brow_y_offset=0.0, brow_spacing=1.0,
            eye_size=0.81,
            glasses=True, glasses_style="square", glasses_color=(68, 18, 20),
            glasses_scale=1.10, glasses_width_scale=1.14, glasses_height_scale=0.89,
            bowtie=False, tie=True, tie_color=(215, 35, 45), tie_style="classic",
        )

    @staticmethod
    def software_engineer() -> CharacterConfig:
        """Returns a tall hoodie-wearing software engineer preset with blue glasses."""
        return CharacterConfig(
            character_id="software_engineer",
            # ── Body: Tall with relaxed, wider hoodie proportions matching businessman coat
            body_type      = BodyType.TALL,
            head_scale     = 0.92,
            height_factor  = 1.0,
            width_factor   = 1.16,
            limb_thickness = 1.07,

            # ── Face: Oval, slightly thin/fit
            face_shape     = FaceShape.OVAL,
            face_width     = 0.98,
            face_height    = 0.98,
            eye_size       = 0.84,
            eye_spacing    = 0.98,
            brow_y_offset  = 0.0,

            # ── Skin: Medium
            skin_tone      = "medium",

            # ── Clothing: Bright colors on dark background
            shirt_style    = ShirtStyle.HOODIE,
            shirt_color    = (60, 130, 255),    # Electric blue hoodie
            pants_color    = (80, 60, 200),     # Deep violet jeans
            shoes_color    = (255, 220, 60),    # Bright yellow sneakers

            # ── Hair
            hair_style     = HairStyle.MEDIUM,
            hair_color     = "dark_brown",

            # ── Glasses
            glasses             = True,
            glasses_style       = "rounded_square",
            glasses_color       = (100, 180, 255),
            glasses_scale       = 1.16,
            glasses_width_scale = 1.06,
            glasses_height_scale = 0.94,

            hat            = False,
            bowtie         = False,
        )

    @staticmethod
    def student() -> CharacterConfig:
        """Returns a slim student preset with a purple hoodie."""
        return CharacterConfig(
            character_id="student",
            body_type=BodyType.SLIM, face_shape=FaceShape.OVAL,
            head_scale=0.93,
            skin_tone="light", shirt_style=ShirtStyle.HOODIE,
            shirt_color=(100, 60, 160), pants_color=(50, 50, 70),
            hair_style=HairStyle.SHORT, hair_color="brown",
            width_factor=1.15, limb_thickness=1.07,
            eye_size=0.88,
        )

    @staticmethod
    def athlete() -> CharacterConfig:
        """Returns a stocky athletic preset with a tank top."""
        return CharacterConfig(
            character_id="athlete",
            body_type=BodyType.STOCKY, face_shape=FaceShape.SQUARE,
            skin_tone="tan", shirt_style=ShirtStyle.TANK_TOP,
            shirt_color=(220, 60, 40), pants_color=(40, 40, 50),
            hair_style=HairStyle.SHORT, hair_color="black",
            width_factor=1.06, height_factor=1.10, limb_thickness=1.15,
            eye_size=0.82,
        )

    @staticmethod
    def child() -> CharacterConfig:
        """Returns a child preset with scaled limbs and spiky blonde hair."""
        return CharacterConfig(
            character_id="child",
            body_type=BodyType.CHILD, face_shape=FaceShape.ROUND,
            skin_tone="light", shirt_style=ShirtStyle.T_SHIRT,
            shirt_color=(255, 180, 60), pants_color=(70, 130, 200),
            shoes_color=(220, 60, 60), hair_style=HairStyle.SPIKY,
            hair_color="blonde", eye_size=1.12, face_width=1.0,
            arm_thickness=0.84, leg_thickness=0.80,
        )

    @staticmethod
    def scientist() -> CharacterConfig:
        """Returns a chief scientist preset with dress shirt, bun hair, and round glasses."""
        return CharacterConfig(
            character_id="scientist",
            body_type=BodyType.TALL, face_shape=FaceShape.OVAL,
            head_scale=0.93,
            skin_tone="medium", shirt_style=ShirtStyle.DRESS_SHIRT,
            shirt_color=(240, 240, 245), pants_color=(40, 40, 50),
            hair_style=HairStyle.BUN, hair_color="gray", eye_size=0.82,
            width_factor=1.15, limb_thickness=1.06,
            eye_spacing=1.0, glasses=True, glasses_style="round",
            glasses_scale=1.12, glasses_width_scale=1.07, glasses_height_scale=0.88, glasses_color=(110, 70, 40)
        )

    @staticmethod
    def punk() -> CharacterConfig:
        """Returns a slim punk preset with pink mohawk and sleeveless tank top."""
        return CharacterConfig(
            character_id="punk",
            body_type=BodyType.SLIM, face_shape=FaceShape.DIAMOND,
            head_scale=0.93,
            skin_tone="pale", shirt_style=ShirtStyle.TANK_TOP,
            shirt_color=(120, 32, 72), pants_color=(30, 30, 30),
            shoes_color=(60, 20, 80), hair_style=HairStyle.MOHAWK,
            hair_color="pink", width_factor=1.15, limb_thickness=1.07,
            eye_size=0.84,
        )

    @staticmethod
    def gentleman() -> CharacterConfig:
        """Returns a suited gentleman preset with heart jawline and gold bowtie."""
        return CharacterConfig(
            character_id="gentleman",
            body_type=BodyType.AVERAGE, face_shape=FaceShape.HEART,
            head_scale=0.92,
            skin_tone="olive", shirt_style=ShirtStyle.SUIT,
            shirt_color=(20, 40, 60), pants_color=(20, 35, 55),
            hair_style=HairStyle.SHORT, hair_color="black",
            hat=False,
            bowtie=True, bowtie_color=(200, 180, 60),
            eye_size=0.83,
        )

    @staticmethod
    def casual() -> CharacterConfig:
        """Returns an everyday casual character preset in a teal t-shirt."""
        return CharacterConfig(
            character_id="casual",
            body_type=BodyType.AVERAGE, face_shape=FaceShape.ROUND,
            head_scale=0.92,
            skin_tone="brown", shirt_style=ShirtStyle.T_SHIRT,
            shirt_color=(60, 160, 120), pants_color=(60, 80, 120),
            hair_style=HairStyle.MEDIUM, hair_color="dark_brown",
            eye_size=0.88,
        )

    @staticmethod
    def aviator() -> CharacterConfig:
        """Returns an orange-hoodie preset with aviator sunglasses and spiky hair."""
        return CharacterConfig(
            character_id="aviator",
            body_type=BodyType.AVERAGE, face_shape=FaceShape.ROUND,
            head_scale=0.92,
            hair_style=HairStyle.SPIKY, hair_color="blonde",
            eye_size=0.86,
            glasses=True, glasses_style="aviator", glasses_color=(146, 102, 36),
            glasses_scale=1.08, glasses_height_scale=0.76,
            shirt_style=ShirtStyle.HOODIE, shirt_color=(245, 115, 35),
            pants_color=(45, 55, 75)
        )

    @staticmethod
    def woman_leader() -> CharacterConfig:
        """Returns a female leader preset with slim suit and long dark brown hair."""
        return CharacterConfig(
            character_id="woman_leader",
            body_type=BodyType.SLIM, body_sex="female", bust_size=0.56,
            face_shape=FaceShape.OVAL,
            head_scale=0.90,
            skin_tone="light", shirt_style=ShirtStyle.SUIT,
            shirt_color=(35, 45, 85), pants_color=(25, 30, 60),
            hair_style=HairStyle.LONG, hair_color="dark_brown",
            width_factor=1.00, limb_thickness=0.96,
            glasses=False, glasses_style="round",
            glasses_scale=1.12, glasses_height_scale=0.94,
            glasses_color=(95, 45, 25),
            brow_y_offset=0.010,
            eye_size=0.86, face_width=0.96
        )

    @staticmethod
    def classic_man() -> CharacterConfig:
        """Returns a classic male preset with square jaw and blue t-shirt."""
        return CharacterConfig(
            character_id="classic_man",
            body_type=BodyType.AVERAGE, body_sex="male",
            face_shape=FaceShape.SQUARE,
            head_scale=0.92,
            skin_tone="medium", shirt_style=ShirtStyle.T_SHIRT,
            shirt_color=(50, 95, 185), pants_color=(35, 40, 65),
            shoes_color=(30, 20, 15), hair_style=HairStyle.SHORT,
            hair_color="dark_brown",
            eye_size=0.85,
        )

    @classmethod
    def list_names(cls) -> tuple:
        """Returns the tuple of all built-in preset identifiers."""
        return (
            "default",
            "businessman",
            "software_engineer",
            "student",
            "athlete",
            "child",
            "scientist",
            "punk",
            "gentleman",
            "casual",
            "aviator",
            "woman_leader",
            "classic_man",
        )

    @classmethod
    def get(cls, name: str) -> CharacterConfig:
        """Resolves a built-in preset by name (case-insensitive) and returns a fresh `CharacterConfig`."""
        key = str(name or "default").strip().lower().replace("-", "_").replace(" ", "_")
        factories = {
            "default": cls.default,
            "businessman": cls.businessman,
            "software_engineer": cls.software_engineer,
            "student": cls.student,
            "athlete": cls.athlete,
            "child": cls.child,
            "scientist": cls.scientist,
            "punk": cls.punk,
            "gentleman": cls.gentleman,
            "casual": cls.casual,
            "aviator": cls.aviator,
            "woman_leader": cls.woman_leader,
            "classic_man": cls.classic_man,
        }
        factory = factories.get(key)
        if factory is None:
            supported = ", ".join(cls.list_names())
            raise ValueError(f"Unknown character preset {name!r}. Supported presets: {supported}")
        return factory()


__all__ = ["CharacterPresets"]
