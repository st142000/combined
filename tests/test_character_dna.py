"""Unit tests for the Phase 1 Composable CharacterDNA schema, validator, and conversions.

Run directly (`python tests/test_character_dna.py`) or via `pytest`.
"""

from __future__ import annotations

import json
import math
import os
import sys
import tempfile
from pathlib import Path

_REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from engine.characters.config import CharacterConfig
from engine.characters.dna import (
    AccessoriesDNA,
    BodyDNA,
    CharacterDNA,
    DNA_ENUM_CHOICES,
    DNA_FLOAT_BOUNDS,
    DNA_SCHEMA_VERSION,
    FaceDNA,
    HairDNA,
    SkinDNA,
    WardrobeDNA,
    clamp_dna,
    dna_json_schema,
    is_dna_mapping,
    validate_dna,
)
from engine.characters.presets import CharacterPresets
from engine.characters.types import BodyType, FaceShape, HairStyle, ShirtStyle


def _assert_config_roundtrip(label: str, cfg: CharacterConfig) -> None:
    dna = CharacterDNA.from_config(cfg)
    report = validate_dna(dna)
    assert report.ok, f"{label} failed DNA validation:\n{report.summary()}"

    rebuilt = dna.to_config(base=cfg, clamp=True)
    assert rebuilt == cfg, f"{label} round-trip mismatch:\n  orig:    {cfg}\n  rebuilt: {rebuilt}"

    # JSON round-trip must preserve every field identically
    raw = dna.to_json()
    dna2 = CharacterDNA.from_json(raw)
    assert dna2 == dna, f"{label} JSON round-trip mismatch"
    assert dna2.to_config(base=cfg, clamp=True) == cfg


def test_all_presets_roundtrip() -> None:
    for name in CharacterPresets.list_names():
        _assert_config_roundtrip(f"preset:{name}", CharacterPresets.get(name))


def test_body_shirt_matrix_and_extremes_roundtrip() -> None:
    for bt in BodyType:
        for st in ShirtStyle:
            cfg = CharacterConfig(
                character_id=f"m_{bt.value}_{st.value}",
                body_type=bt,
                face_shape=FaceShape.OVAL,
                shirt_style=st,
            )
            _assert_config_roundtrip(f"{bt.name}_{st.name}", cfg)

    extremes = [
        CharacterConfig(body_type=BodyType.STOCKY, shirt_style=ShirtStyle.TANK_TOP, width_factor=1.22, height_factor=1.08, limb_thickness=1.35, arm_thickness=1.20),
        CharacterConfig(body_type=BodyType.SLIM, shirt_style=ShirtStyle.SUIT, width_factor=0.85, height_factor=1.20, limb_thickness=0.80, arm_thickness=0.85),
        CharacterConfig(body_type=BodyType.STOCKY, shirt_style=ShirtStyle.T_SHIRT, width_factor=1.30, height_factor=0.85, limb_thickness=1.25),
        CharacterConfig(
            character_id="custom_flavia_like",
            body_type=BodyType.SLIM,
            width_factor=1.20,
            limb_thickness=1.12,
            arm_thickness=1.00,
            leg_thickness=1.04,
            face_shape=FaceShape.OVAL,
            face_width=0.92,
            face_height=1.04,
            jaw_width=0.86,
            chin_length=0.95,
            cheek_fullness=1.06,
            forehead_height=0.98,
            eye_size=0.87,
            eye_spacing=0.98,
            eye_color=(98, 126, 98),
            brow_y_offset=0.006,
            nose_style="sculpted",
            nose_scale=0.94,
            nose_width=0.88,
            nose_length=1.04,
            lip_color=(172, 50, 74),
            skin_tone="custom",
            skin_color=(244, 212, 188),
            hair_style=HairStyle.LONG,
            hair_color="custom",
            hair_color_rgb=(74, 48, 34),
            suppress_base_hair=True,
            shirt_style=ShirtStyle.SUIT,
            shirt_color=(26, 30, 38),
            pants_color=(22, 26, 34),
            shoes_color=(20, 20, 24),
            open_suit_front=True,
            custom_face_layers=("flavia_face_makeup",),
            custom_head_layers=("flavia_wavy_hair",),
            custom_torso_layers=("flavia_plum_lace_vneck",),
        ),
    ]
    for i, cfg in enumerate(extremes):
        _assert_config_roundtrip(f"extreme:{i}", cfg)


def test_shot_state_preserved_on_to_config() -> None:
    shot_cfg = CharacterConfig(
        head_yaw=0.45,
        body_yaw=-0.30,
        light_angle=-25.0,
        drop_shadow=True,
        shadow_opacity=0.40,
        use_gl=False,
        eye_contact_camera=False,
    )
    dna = CharacterDNA.from_config(CharacterPresets.businessman())
    compiled = dna.to_config(base=shot_cfg)
    assert compiled.head_yaw == 0.45
    assert compiled.body_yaw == -0.30
    assert compiled.light_angle == -25.0
    assert compiled.drop_shadow is True
    assert compiled.use_gl is False
    assert compiled.eye_contact_camera is False
    assert compiled.shirt_style == ShirtStyle.SUIT
    assert compiled.glasses is True


def test_validation_and_clamping() -> None:
    bad = CharacterDNA(
        character_id="out_of_bounds",
        body=BodyDNA(height_factor=2.8, width_factor=0.1, muscle_definition=-0.5),
        face=FaceDNA(eye_size=float("nan"), nose_style="alien", facial_hair_style="wizard"),
        skin=SkinDNA(skin_tone="martian", skin_color=(300, -10, 128)),
        hair=HairDNA(texture="spaghetti", length=1.8, volume=9.0),
        wardrobe=WardrobeDNA(sleeve_length="cape", chest_logo_offset=(2.0, -3.0)),
        accessories=AccessoriesDNA(glasses_scale=5.0, tie=True, bowtie=True),
    )
    rep = validate_dna(bad)
    assert not rep.ok
    assert len(rep.errors) >= 10
    assert len(rep.warnings) >= 1

    clean, adjustments = clamp_dna(bad)
    assert len(adjustments) >= 10
    clean_rep = validate_dna(clean)
    assert clean_rep.ok, f"Clamped DNA still invalid:\n{clean_rep.summary()}"
    assert clean.body.height_factor == DNA_FLOAT_BOUNDS["body.height_factor"][1]
    assert clean.body.width_factor == DNA_FLOAT_BOUNDS["body.width_factor"][0]
    assert math.isfinite(clean.face.eye_size)
    assert clean.skin.skin_color == (255, 0, 128)
    assert clean.hair.length == 1.0


def test_delta_patch_and_disk_io() -> None:
    base = CharacterDNA.from_config(CharacterPresets.woman_leader())
    updated = base.apply_delta({
        "display_name": "Elena Vance",
        "body": {"shoulder_width": 0.92, "waist_width": 0.86, "hip_width": 1.08},
        "face": {"jaw_width": 0.88, "blush_intensity": 0.35, "lip_color": "#ac324a"},
        "skin": {"skin_color": "#f4d4bc"},
        "hair": {"texture": "wavy", "length": 0.78, "hair_color_rgb": [74, 48, 34]},
        "wardrobe": {"outer_layer": "open_blazer", "inner_top_neckline": "lace_vneck"},
        "accessories": {"earrings_style": "drop", "earrings_color": "#d4af37"},
    })
    assert updated.display_name == "Elena Vance"
    assert updated.skin.skin_tone == "custom"
    assert updated.skin.skin_color == (244, 212, 188)
    assert updated.hair.hair_color == "custom"
    assert updated.hair.texture == "wavy"
    assert updated.hair.length == 0.78
    assert updated.face.lip_color == (172, 50, 74)
    assert updated.accessories.earrings_style == "drop"
    # Original base must remain immutable
    assert base.hair.texture == "straight"
    assert base.skin.skin_tone == "light"

    with tempfile.TemporaryDirectory() as td:
        p = Path(td) / "elena.dna.json"
        updated.save_json(p)
        loaded = CharacterDNA.load_json(p)
        assert loaded == updated


def test_config_from_dict_accepts_nested_dna() -> None:
    dna = CharacterDNA.from_config(CharacterPresets.aviator())
    payload = dna.to_dict()
    assert is_dna_mapping(payload)
    cfg = CharacterConfig.from_dict(payload)
    assert cfg == CharacterPresets.aviator()
    assert cfg.to_dna() == dna


def test_json_schema_export() -> None:
    schema = dna_json_schema()
    assert schema["title"] == "CharacterDNA"
    assert schema["type"] == "object"
    props = schema["properties"]
    for section in ("body", "face", "skin", "hair", "wardrobe", "accessories", "custom_layers"):
        assert section in props, f"Missing section {section} in JSON schema"
    dumped = json.dumps(schema)
    assert DNA_SCHEMA_VERSION in dumped
    assert props["body"]["properties"]["body_type"]["enum"] == list(DNA_ENUM_CHOICES["body.body_type"])
    assert props["wardrobe"]["properties"]["outer_layer"]["enum"] == list(DNA_ENUM_CHOICES["wardrobe.outer_layer"])


def test_phase2_sliders_roundtrip_and_effects() -> None:
    """Verifies all Phase 2 body, face, and skin sliders round-trip and produce measurable geometry changes."""
    dna = CharacterDNA(
        character_id="phase2_custom",
        body=BodyDNA(
            body_type=BodyType.AVERAGE,
            shoulder_width=1.18,
            chest_width=1.10,
            waist_width=0.84,
            hip_width=1.14,
            neck_length=1.15,
            neck_width=0.90,
            arm_length=1.08,
            leg_length=1.12,
            muscle_definition=0.65,
        ),
        face=FaceDNA(
            face_shape=FaceShape.OVAL,
            jaw_angle=0.88,
            eye_tilt=0.18,
            lash_weight=0.60,
            eyeliner_intensity=0.55,
            brow_arch=0.75,
            brow_thickness=1.25,
            mouth_width=1.12,
            lip_fullness=1.28,
            blush_intensity=0.40,
            blush_color=(220, 120, 128),
            facial_hair_style="short_beard",
            facial_hair_density=0.82,
            facial_hair_length=0.45,
            facial_hair_color=(48, 34, 24),
        ),
        skin=SkinDNA(skin_tone="medium", undertone_shift=-0.08),
    )
    assert validate_dna(dna).ok
    cfg = dna.to_config(clamp=True)
    assert cfg.to_dna() == dna

    # Verify decoupled limb lengths, skin undertone, jaw_angle, and 3D torso envelope actually move geometry
    base_cfg = CharacterConfig()
    assert cfg.get_body_params()["arm_len"] > base_cfg.get_body_params()["arm_len"]
    assert cfg.get_body_params()["leg_len"] > base_cfg.get_body_params()["leg_len"]
    assert cfg.get_skin() != CharacterConfig(skin_tone="medium").get_skin()

    from engine.characters._geom_math import _eval_face_shape_mod
    m_soft, _ = _eval_face_shape_mod("oval", 0.72, 0.69, jaw_angle=0.0)
    m_sharp, _ = _eval_face_shape_mod("oval", 0.72, 0.69, jaw_angle=1.0)
    assert m_sharp > m_soft, f"Expected sharp jaw_angle > soft jaw_angle ({m_sharp} <= {m_soft})"

    from engine.characters.three_d.manifold import _compute_torso_profile_envelope
    env_base = _compute_torso_profile_envelope(base_cfg, 25.0, 18.0)
    env_p2 = _compute_torso_profile_envelope(cfg, 25.0 * cfg.shoulder_width, 18.0)
    # Waist narrows while hips widen independently
    assert env_p2[1] < env_base[1], f"Expected narrower waist ({env_p2[1]:.2f} < {env_base[1]:.2f})"
    assert env_p2[2] > env_base[2], f"Expected wider hips ({env_p2[2]:.2f} > {env_base[2]:.2f})"


def test_phase3_hair_wardrobe_jewelry_and_flavia_dna() -> None:
    """Verifies Phase 3 parametric hair, compositional wardrobe, and jewelry round-trip and express Flávia purely via DNA JSON."""
    flavia_dna = CharacterDNA.from_dict({
        "character_id": "flavia_pure_dna",
        "display_name": "Flávia Ceccato",
        "body": {
            "body_type": "slim",
            "width_factor": 1.20,
            "limb_thickness": 1.12,
            "arm_thickness": 1.00,
            "leg_thickness": 1.04,
            "shoulder_width": 0.96,
            "waist_width": 0.88,
            "hip_width": 1.04,
        },
        "face": {
            "face_shape": "oval",
            "face_width": 0.92,
            "face_height": 1.04,
            "jaw_width": 0.86,
            "chin_length": 0.95,
            "cheek_fullness": 1.06,
            "forehead_height": 0.98,
            "eye_size": 0.87,
            "eye_spacing": 0.98,
            "eye_color": [98, 126, 98],
            "brow_y_offset": 0.006,
            "brow_arch": 0.52,
            "nose_style": "sculpted",
            "nose_scale": 0.94,
            "nose_width": 0.88,
            "nose_length": 1.04,
            "lip_color": [172, 50, 74],
            "lip_fullness": 1.08,
            "blush_intensity": 0.35,
            "lash_weight": 0.35,
        },
        "skin": {
            "skin_color": [244, 212, 188],
        },
        "hair": {
            "hair_style": "long",
            "hair_color_rgb": [74, 48, 34],
            "texture": "wavy",
            "length": 0.75,
            "part_position": -0.35,
            "bangs": "none",
            "volume": 1.05,
            "highlight_color": [112, 76, 52],
        },
        "wardrobe": {
            "shirt_style": "suit",
            "shirt_color": [26, 30, 38],
            "pants_color": [22, 26, 34],
            "shoes_color": [20, 20, 24],
            "outer_layer": "open_blazer",
            "outer_layer_color": [26, 30, 38],
            "inner_top_neckline": "lace_vneck",
            "inner_top_color": [124, 42, 146],
            "inner_top_pattern": "subtle_lace",
            "sleeve_length": "long",
            "bottom_style": "trousers",
            "shoe_style": "heel",
        },
        "accessories": {
            "earrings_style": "drop",
            "earrings_color": [216, 178, 92],
            "necklace_style": "pendant",
            "necklace_color": [216, 178, 92],
        },
    })
    rep = validate_dna(flavia_dna)
    assert rep.ok, f"Flávia pure DNA invalid:\n{rep.summary()}"
    # Zero custom Skia layer hooks needed!
    assert flavia_dna.custom_layers.face == ()
    assert flavia_dna.custom_layers.head == ()
    assert flavia_dna.custom_layers.torso == ()
    assert flavia_dna.hair.suppress_base_hair is False

    cfg = flavia_dna.to_config(clamp=True)
    assert cfg.to_dna(display_name=flavia_dna.display_name) == flavia_dna
    assert cfg.effective_shirt_style() == ShirtStyle.SUIT
    assert cfg.is_open_blazer() is True
    assert cfg.effective_outer_color() == (26, 30, 38)
    assert cfg.hair_texture == "wavy"
    assert cfg.hair_length == 0.75
    assert cfg.earrings_style == "drop"
    assert cfg.necklace_style == "pendant"
    assert cfg.inner_top_neckline == "lace_vneck"

    # Verify parametric cascading wavy hair builder produces valid closed polygon
    from engine.characters.two_d._hair_front import _build_parametric_cascading_hair_poly, _uses_parametric_textured_hair
    assert _uses_parametric_textured_hair(cfg.hair_style, cfg)
    poly, in_s, in_e = _build_parametric_cascading_hair_poly(0.0, 100.0, 110.0, -55.0, cfg)
    assert len(poly) > 200 and 0 < in_s < in_e < len(poly)

    # Verify compositional sleeve_length resolves cleanly in 3D manifold
    from engine.characters.three_d.manifold import _resolve_effective_shirt_style
    assert _resolve_effective_shirt_style(CharacterConfig(outer_layer="none", sleeve_length="sleeveless")) == ShirtStyle.TANK_TOP
    assert _resolve_effective_shirt_style(CharacterConfig(outer_layer="none", sleeve_length="short")) == ShirtStyle.T_SHIRT
    assert _resolve_effective_shirt_style(CharacterConfig(outer_layer="open_blazer", sleeve_length="long")) == ShirtStyle.SUIT


def main() -> None:
    tests = [
        test_all_presets_roundtrip,
        test_body_shirt_matrix_and_extremes_roundtrip,
        test_shot_state_preserved_on_to_config,
        test_validation_and_clamping,
        test_delta_patch_and_disk_io,
        test_config_from_dict_accepts_nested_dna,
        test_json_schema_export,
        test_phase2_sliders_roundtrip_and_effects,
        test_phase3_hair_wardrobe_jewelry_and_flavia_dna,
    ]
    for fn in tests:
        fn()
        print(f"PASS: {fn.__name__}")
    print(f"All {len(tests)} Phase 1-3 CharacterDNA tests passed.")


if __name__ == "__main__":
    main()
