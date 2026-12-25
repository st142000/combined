"""
Architecture & Decoupling Invariant Suite for `engine.characters.{two_d, three_d}` (Phase 39A).

Verifies:
  1. Clean subpackage separation mirroring `engine.geometry.{two_d, three_d}`.
  2. Strict architectural boundary: all 9 core 3D modules (`manifold`, `body`, `head`,
     `head_asset`, `hair`, `garment`, `cloth_solver`, `legs`, `skinning`) have ZERO
     imports from `engine.characters.two_d`.
  3. 100% backward-compatibility shims preserve exact `is` module and class identity
     (no duplicate caches or split-brain types across old vs new import paths).
  4. Shared `_anatomy_specs` single source of truth & correct relative asset paths.
"""

import ast
import importlib
from pathlib import Path


CORE_3D_MODULES = (
    "manifold",
    "body",
    "head",
    "head_asset",
    "hair",
    "garment",
    "cloth_solver",
    "legs",
    "skinning",
    "pose",
    "character",
    "ik",
    "locomotion",
    "motion_clip",
    "facial",
    "studio_renderer",
)

THREE_D_ALIAS_MAP = {
    "_manifold_3d": "manifold",
    "_body_3d": "body",
    "_head_3d": "head",
    "_head_asset_3d": "head_asset",
    "_hair_3d": "hair",
    "_garment_3d": "garment",
    "_cloth_solver_3d": "cloth_solver",
    "_legs_3d": "legs",
    "_skinning_3d": "skinning",
    "_render_3d": "renderer",
}

TWO_D_ALIAS_NAMES = (
    "rig", "_rig_builder", "_rig_fk", "_rig_idle", "_rig_ik", "_rig_render", "_rig_stamps",
    "_limb_mesh", "_prim_base", "_prim_face", "_prim_mouths", "_prim_torso",
    "clothing", "_clothing_casual", "_clothing_neckwear", "_clothing_shirts",
    "hair", "_hair_back", "_hair_front", "_hair_spikes",
    "hands", "_hands_palm", "_hands_sleeves",
    "feet", "accessories", "_acc_glasses", "_acc_hats",
)


def test_core_3d_modules_have_zero_two_d_imports() -> None:
    """AST guard: core 3D character modules must never import from `two_d`."""
    import engine.characters.three_d as three_d_pkg

    three_d_dir = Path(three_d_pkg.__file__).resolve().parent
    for mod_name in CORE_3D_MODULES:
        src_path = three_d_dir / f"{mod_name}.py"
        assert src_path.is_file(), f"Missing 3D module: {src_path}"
        tree = ast.parse(src_path.read_text(encoding="utf-8"), filename=str(src_path))
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom):
                mod = node.module or ""
                assert "two_d" not in mod.split("."), (
                    f"engine/characters/three_d/{mod_name}.py imports from two_d: {mod}"
                )
            elif isinstance(node, ast.Import):
                for alias in node.names:
                    assert "two_d" not in alias.name.split("."), (
                        f"engine/characters/three_d/{mod_name}.py imports two_d: {alias.name}"
                    )


def test_backward_compat_shims_preserve_module_identity() -> None:
    """Every legacy `engine.characters.*` path resolves to the exact same module object."""
    import engine.characters as chars
    import engine.characters.three_d as three_d
    import engine.characters.two_d as two_d

    assert chars.two_d is two_d
    assert chars.three_d is three_d
    assert chars.PuppetCharacter is two_d.PuppetCharacter
    assert chars.PuppetCharacter2D is two_d.PuppetCharacter

    for old_name, new_name in THREE_D_ALIAS_MAP.items():
        old_mod = importlib.import_module(f"engine.characters.{old_name}")
        new_mod = importlib.import_module(f"engine.characters.three_d.{new_name}")
        assert old_mod is new_mod, f"Split module identity for {old_name} vs three_d.{new_name}"

    for mod_name in TWO_D_ALIAS_NAMES:
        old_mod = importlib.import_module(f"engine.characters.{mod_name}")
        new_mod = importlib.import_module(f"engine.characters.two_d.{mod_name}")
        assert old_mod is new_mod, f"Split module identity for {mod_name} vs two_d.{mod_name}"


def test_shared_anatomy_specs_and_asset_paths() -> None:
    """Shared proportion/palette functions and relative asset paths stay single-source-of-truth."""
    from engine.characters import _anatomy_specs
    from engine.characters.three_d import body, head, head_asset
    from engine.characters.two_d import _prim_mouths, _prim_torso

    assert _prim_torso.get_neck_specs is _anatomy_specs.get_neck_specs
    assert _prim_torso._get_shoulder_specs is _anatomy_specs._get_shoulder_specs
    assert _prim_mouths._lip_palette is _anatomy_specs._lip_palette
    assert body.get_neck_specs is _anatomy_specs.get_neck_specs
    assert head._lip_palette is _anatomy_specs._lip_palette

    expected_npz = Path(_anatomy_specs.__file__).resolve().parent / "assets" / "head_base.npz"
    assert Path(head_asset._DEFAULT_HEAD_ASSET_PATH).resolve() == expected_npz
