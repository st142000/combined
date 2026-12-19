"""Unit tests for Phase 5 Reference Image -> CharacterDNA extraction, prompts, and critique loop.

Runs completely offline (no API keys, no GPU, no MediaPipe runtime required).
Run directly (`python tests/test_character_from_reference.py`) or via `pytest`.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
import sys
import tempfile

import numpy as np

_REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from engine.characters.dna import CharacterDNA, validate_dna
from engine.characters.from_reference import (
    build_critique_delta_prompt,
    build_initial_dna_prompt,
    create_character_from_reference,
    extract_json_object,
    gray_world_white_balance,
    priors_from_landmarks,
)
from engine.characters.types import BodyType, FaceShape, HairStyle, ShirtStyle


def _make_synthetic_face_landmarks(*, wide_jaw: bool = False) -> list:
    """Builds a minimal 478-point MediaPipe-indexed landmark array in [0..1] normalized coordinates."""
    lms = [{"x": 0.50, "y": 0.50} for _ in range(478)]
    lms[10] = {"x": 0.50, "y": 0.18}     # forehead top
    lms[152] = {"x": 0.50, "y": 0.78}    # chin bottom (face_h = 0.60)
    lms[234] = {"x": 0.25, "y": 0.48}    # cheek L (cheek_w = 0.50 -> aspect = 0.833)
    lms[454] = {"x": 0.75, "y": 0.48}    # cheek R
    jaw_half = 0.225 if wide_jaw else 0.175
    lms[172] = {"x": 0.50 - jaw_half, "y": 0.66}
    lms[397] = {"x": 0.50 + jaw_half, "y": 0.66}
    lms[54] = {"x": 0.29, "y": 0.28}     # temple L
    lms[284] = {"x": 0.71, "y": 0.28}    # temple R
    # Eyes (slight positive canthal tilt)
    lms[33] = {"x": 0.34, "y": 0.435}
    lms[133] = {"x": 0.44, "y": 0.445}
    lms[159] = {"x": 0.39, "y": 0.425}
    lms[145] = {"x": 0.39, "y": 0.455}
    lms[362] = {"x": 0.56, "y": 0.445}
    lms[263] = {"x": 0.66, "y": 0.435}
    lms[386] = {"x": 0.61, "y": 0.425}
    lms[374] = {"x": 0.61, "y": 0.455}
    # Irises
    for k in (468, 469, 470, 471, 472):
        lms[k] = {"x": 0.39, "y": 0.44}
    for k in (473, 474, 475, 476, 477):
        lms[k] = {"x": 0.61, "y": 0.44}
    # Brows
    lms[105] = {"x": 0.39, "y": 0.36}
    lms[334] = {"x": 0.61, "y": 0.36}
    lms[107] = {"x": 0.44, "y": 0.38}
    lms[70] = {"x": 0.33, "y": 0.385}
    lms[336] = {"x": 0.56, "y": 0.38}
    lms[300] = {"x": 0.67, "y": 0.385}
    # Nose
    lms[168] = {"x": 0.50, "y": 0.43}
    lms[1] = {"x": 0.50, "y": 0.59}
    lms[129] = {"x": 0.44, "y": 0.58}
    lms[358] = {"x": 0.56, "y": 0.58}
    # Mouth
    lms[61] = {"x": 0.40, "y": 0.66}
    lms[291] = {"x": 0.60, "y": 0.66}
    lms[0] = {"x": 0.50, "y": 0.635}
    lms[13] = {"x": 0.50, "y": 0.66}
    lms[17] = {"x": 0.50, "y": 0.695}
    return lms


def _make_synthetic_pose_landmarks(*, stocky: bool = False) -> list:
    lms = [{"x": 0.50, "y": 0.50} for _ in range(33)]
    sh_half = 0.24 if stocky else 0.15
    hip_half = 0.14 if stocky else 0.12
    lms[11] = {"x": 0.50 - sh_half, "y": 0.35}
    lms[12] = {"x": 0.50 + sh_half, "y": 0.35}
    lms[23] = {"x": 0.50 - hip_half, "y": 0.85}
    lms[24] = {"x": 0.50 + hip_half, "y": 0.85}
    lms[25] = {"x": 0.42, "y": 0.94}
    lms[26] = {"x": 0.58, "y": 0.94}
    return lms


def _make_synthetic_portrait_rgb() -> np.ndarray:
    """Creates a clean 200x200 RGB image with known skin, hair, eye, lip, and shirt colors."""
    img = np.full((200, 200, 3), (235, 205, 180), dtype=np.uint8)  # warm light skin base
    img[0:28, :, :] = (72, 46, 32)       # chestnut hair crown
    img[82:94, 72:84, :] = (94, 128, 96) # green left iris
    img[82:94, 116:128, :] = (94, 128, 96) # green right iris
    img[128:142, 82:118, :] = (176, 52, 76) # berry-rose lips
    return img


def test_white_balance_and_priors_from_landmarks() -> None:
    img = _make_synthetic_portrait_rgb()
    bal = gray_world_white_balance(img, strength=0.3)
    assert bal.shape == img.shape and bal.dtype == np.uint8

    priors_soft = priors_from_landmarks(
        _make_synthetic_face_landmarks(wide_jaw=False),
        _make_synthetic_pose_landmarks(stocky=False),
        img_rgb=img,
        character_id="elena",
        display_name="Elena",
    )
    assert priors_soft.face_detected and priors_soft.pose_detected
    assert priors_soft.inferred_face_shape in ("oval", "heart", "diamond")
    assert priors_soft.inferred_body_type == BodyType.SLIM.value
    assert validate_dna(priors_soft.seed_dna).ok
    assert "skin_color" in priors_soft.sampled_colors
    assert "lip_color" in priors_soft.sampled_colors
    assert "eye_color" in priors_soft.sampled_colors
    assert "hair_color_rgb" in priors_soft.sampled_colors
    # Verify sampled berry-rose lip red channel > green channel
    lr, lg, lb = priors_soft.sampled_colors["lip_color"]
    assert lr > lg + 40, f"Unexpected lip color sample: {(lr, lg, lb)}"

    priors_sq = priors_from_landmarks(
        _make_synthetic_face_landmarks(wide_jaw=True),
        _make_synthetic_pose_landmarks(stocky=True),
    )
    assert priors_sq.inferred_face_shape == FaceShape.SQUARE.value
    assert priors_sq.inferred_body_type == BodyType.STOCKY.value
    assert priors_sq.seed_dna.face.jaw_width > priors_soft.seed_dna.face.jaw_width
    assert priors_sq.seed_dna.face.jaw_angle > priors_soft.seed_dna.face.jaw_angle


def test_json_extractor_and_prompts() -> None:
    assert extract_json_object('{"face": {"jaw_width": 0.9}}') == {"face": {"jaw_width": 0.9}}
    fenced = 'Sure! Here is the delta:\n```json\n{"hair": {"texture": "wavy", "length": 0.78}}\n```\nHope that helps.'
    assert extract_json_object(fenced) == {"hair": {"texture": "wavy", "length": 0.78}}
    noisy = 'Analysis complete -> {"wardrobe": {"outer_layer": "open_blazer"}} done.'
    assert extract_json_object(noisy) == {"wardrobe": {"outer_layer": "open_blazer"}}

    priors = priors_from_landmarks(_make_synthetic_face_landmarks(), character_id="demo")
    p1 = build_initial_dna_prompt(priors)
    assert "CharacterDNA" in p1 and "open_blazer" in p1 and "jaw_width" in p1
    p2 = build_critique_delta_prompt(priors.seed_dna, priors)
    assert "minimal nested JSON delta" in p2 and "face_wh_ratio" in p2


def test_end_to_end_mock_vlm_and_critique_loop() -> None:
    import cv2

    with tempfile.TemporaryDirectory() as td:
        td_p = Path(td)
        img_p = td_p / "ref_portrait.png"
        cv2.imwrite(str(img_p), cv2.cvtColor(_make_synthetic_portrait_rgb(), cv2.COLOR_RGB2BGR))

        calls = []

        def mock_vlm(prompt: str, images: list) -> str:
            calls.append((len(images), "minimal nested JSON delta" in prompt))
            if len(calls) == 1:
                # Initial VLM output (including an intentionally out-of-bounds value to test clamping)
                return json.dumps({
                    "display_name": "Elena Vance",
                    "body": {"shoulder_width": 0.94, "waist_width": 0.86, "hip_width": 1.08},
                    "face": {"blush_intensity": 0.32, "brow_arch": 0.58, "eye_size": 9.9},
                    "hair": {"hair_style": "long", "texture": "wavy", "length": 0.76, "part_position": -0.35},
                    "wardrobe": {
                        "shirt_style": "suit",
                        "outer_layer": "open_blazer",
                        "outer_layer_color": [26, 30, 38],
                        "inner_top_neckline": "lace_vneck",
                        "inner_top_color": [124, 42, 146],
                        "inner_top_pattern": "subtle_lace",
                    },
                    "accessories": {"earrings_style": "drop", "earrings_color": [216, 178, 92]},
                })
            # Critique pass 1: minimal delta refinement
            return '```json\n{"face": {"jaw_width": 0.87}, "accessories": {"necklace_style": "pendant"}}\n```'

        rendered_paths = []

        def mock_render(dna: CharacterDNA, out_p: Path, ref_p: Path) -> Path:
            out_p.write_bytes(b"\x89PNG\r\n\x1a\n")
            rendered_paths.append(out_p)
            return out_p

        res = create_character_from_reference(
            img_p,
            out_dir=td_p / "out",
            character_id="elena_test",
            vlm_fn=mock_vlm,
            use_vlm=True,
            critique_passes=1,
            render_sheet=True,
            render_fn=mock_render,
            save_priors=True,
        )

        assert res.dna_path is not None and res.dna_path.is_file()
        assert res.sheet_path is not None and res.sheet_path.is_file()
        assert res.priors_path is not None and res.priors_path.is_file()
        assert res.passes_completed == 1
        assert len(calls) == 2 and calls[0] == (1, False) and calls[1] == (2, True)
        assert len(rendered_paths) == 2  # initial render + post-critique re-render
        assert validate_dna(res.dna).ok
        assert res.dna.face.eye_size <= 1.35  # out-of-bounds 9.9 clamped safely!
        assert any("face.eye_size" in a for a in res.clamping_adjustments)
        assert res.dna.face.jaw_width == 0.87
        assert res.dna.hair.texture == "wavy"
        assert res.dna.wardrobe.outer_layer == "open_blazer"
        assert res.dna.wardrobe.inner_top_neckline == "lace_vneck"
        assert res.dna.accessories.earrings_style == "drop"
        assert res.dna.accessories.necklace_style == "pendant"

        loaded = CharacterDNA.load_json(res.dna_path)
        assert loaded == res.dna


def main() -> None:
    tests = [
        test_white_balance_and_priors_from_landmarks,
        test_json_extractor_and_prompts,
        test_end_to_end_mock_vlm_and_critique_loop,
    ]
    for fn in tests:
        fn()
        print(f"PASS: {fn.__name__}")
    print(f"All {len(tests)} Phase 5 Reference-to-DNA tests passed.")


if __name__ == "__main__":
    main()
