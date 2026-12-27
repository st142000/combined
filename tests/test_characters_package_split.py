"""
Architecture, Decoupling & Zero-Shim Invariant Suite for `engine.characters.{two_d, three_d}`.

Verifies:
  1. Clean subpackage separation mirroring `engine.geometry.{two_d, three_d}` with ZERO
     backward-compatibility shim files left in `engine/characters/`.
  2. Strict architectural boundary: all 16 core 3D modules (`manifold`, `body`, `head`,
     `head_asset`, `hair`, `garment`, `cloth_solver`, `legs`, `skinning`, `pose`, `character`,
     `ik`, `locomotion`, `motion_clip`, `facial`, `studio_renderer`) have ZERO imports from
     `engine.characters.two_d`.
  3. Complete AST import integrity across the entire repository (`engine/`, `tests/`, `tools/`,
     `clients/`): every `from engine.characters... import ...` resolves to an existing symbol.
  4. Shared `_anatomy_specs` single source of truth & correct relative asset paths.
"""

import ast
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
    "viewer",
)

REMOVED_LEGACY_SHIMS = (
    "_manifold_3d", "_body_3d", "_head_3d", "_head_asset_3d", "_hair_3d",
    "_garment_3d", "_cloth_solver_3d", "_legs_3d", "_skinning_3d", "_render_3d",
    "rig", "_rig_builder", "_rig_fk", "_rig_idle", "_rig_ik", "_rig_render", "_rig_stamps",
    "_limb_mesh", "_prim_base", "_prim_face", "_prim_mouths", "_prim_torso",
    "clothing", "_clothing_casual", "_clothing_neckwear", "_clothing_shirts",
    "hair", "_hair_back", "_hair_front", "_hair_spikes",
    "hands", "_hands_palm", "_hands_sleeves",
    "feet", "accessories", "_acc_glasses", "_acc_hats",
)


def _collect_top_level_symbols(src_path: Path) -> set:
    tree = ast.parse(src_path.read_text(encoding="utf-8"), filename=str(src_path))
    syms = set()
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            syms.add(node.name)
        elif isinstance(node, ast.Assign):
            for t in node.targets:
                if isinstance(t, ast.Name):
                    syms.add(t.id)
        elif isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name):
            syms.add(node.target.id)
        elif isinstance(node, ast.ImportFrom):
            for a in node.names:
                syms.add(a.asname or a.name)
        elif isinstance(node, ast.Import):
            for a in node.names:
                syms.add(a.asname or a.name.split(".")[0])
    return syms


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


def test_zero_backward_compat_shims_and_full_repo_import_integrity() -> None:
    """Guarantees zero legacy shim files remain and every `engine.characters*` import across the repo resolves cleanly."""
    import engine.characters as chars
    import engine.characters.three_d as three_d
    import engine.characters.two_d as two_d

    chars_dir = Path(chars.__file__).resolve().parent
    repo_root = chars_dir.parent.parent

    assert chars.two_d is two_d
    assert chars.three_d is three_d
    assert chars.PuppetCharacter is two_d.PuppetCharacter
    assert chars.Character3D is three_d.Character3D
    assert chars.EXPRESSION_PRESETS_3D is three_d.EXPRESSION_PRESETS_3D

    # 1. Zero legacy backward-compatibility shim files allowed in `engine/characters/`
    stray_shims = [s for s in REMOVED_LEGACY_SHIMS if (chars_dir / f"{s}.py").exists()]
    assert not stray_shims, f"Legacy backward-compatibility shim files must not exist: {stray_shims}"

    # 2. Build exact symbol table of every canonical module in `engine/characters/`
    mod_symbols = {}
    for py_path in chars_dir.rglob("*.py"):
        if "__pycache__" in py_path.parts:
            continue
        rel = py_path.relative_to(repo_root).as_posix()
        mod_name = rel[:-3].replace("/", ".")
        if mod_name.endswith(".__init__"):
            mod_name = mod_name[:-9]
        mod_symbols[mod_name] = _collect_top_level_symbols(py_path)

    # 3. Validate every `engine.characters*` import across engine/, tests/, tools/, and clients/
    broken = []
    for top_dir in ("engine", "tests", "tools", "clients"):
        base_d = repo_root / top_dir
        if not base_d.is_dir():
            continue
        for py_path in base_d.rglob("*.py"):
            if "__pycache__" in py_path.parts:
                continue
            rel = py_path.relative_to(repo_root).as_posix()
            pkg_parts = rel[:-3].split("/")[:-1]
            tree = ast.parse(py_path.read_text(encoding="utf-8"), filename=str(py_path))
            for node in ast.walk(tree):
                if isinstance(node, ast.ImportFrom):
                    if node.level > 0:
                        b = pkg_parts[: len(pkg_parts) - node.level + 1]
                        full_mod = ".".join(b + ([node.module] if node.module else []))
                    else:
                        full_mod = node.module or ""
                    if not full_mod.startswith("engine.characters"):
                        continue
                    if full_mod not in mod_symbols:
                        broken.append((rel, node.lineno, full_mod, "<missing module>"))
                    else:
                        for a in node.names:
                            if a.name == "*":
                                continue
                            if a.name not in mod_symbols[full_mod] and f"{full_mod}.{a.name}" not in mod_symbols:
                                broken.append((rel, node.lineno, full_mod, a.name))
                elif isinstance(node, ast.Import):
                    for a in node.names:
                        if a.name.startswith("engine.characters.") and a.name not in mod_symbols:
                            broken.append((rel, node.lineno, a.name, "<missing module>"))
    assert not broken, f"Broken `engine.characters*` imports detected: {broken}"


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
