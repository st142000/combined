"""
Client character registry, resolution, and extensible custom-layer hook system.

Allows each client workspace (`clients/<client_name>/_brand/characters.py`) to
define custom brand-aligned characters, face/proportion overrides, and
client-specific Skia overlay layers without polluting the core engine.
"""

from __future__ import annotations

import colorsys
import importlib
import importlib.util
import sys
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Callable, Dict, List, Mapping, Optional, Tuple

import skia

from .config import CharacterConfig, _coerce_rgb, _coerce_str_tuple
from .dna import CharacterDNA
from .presets import CharacterPresets
from .types import ShirtStyle


@dataclass(frozen=True)
class CharacterLayerContext:
    """Drawing context passed to registered custom Skia character layer hooks."""

    surface: Any
    canvas: Optional[skia.Canvas]
    cx: float
    cy: float
    width: float
    height: float
    sc: float
    config: CharacterConfig
    opacity: int = 255
    yaw: float = 0.0
    is_back: bool = False
    is_3d_atlas: bool = False


CharacterLayerFn = Callable[[CharacterLayerContext], None]

_CUSTOM_LAYER_REGISTRY: Dict[str, CharacterLayerFn] = {}


def register_character_layer(layer_id: str, fn: CharacterLayerFn) -> None:
    """Registers a custom Skia layer renderer callable under `layer_id`."""
    key = str(layer_id).strip()
    if not key:
        raise ValueError("layer_id must be a non-empty string.")
    if not callable(fn):
        raise TypeError(f"Layer renderer for {key!r} must be callable.")
    _CUSTOM_LAYER_REGISTRY[key] = fn


def get_character_layer(layer_id: str) -> Optional[CharacterLayerFn]:
    """Returns the registered custom layer callable for `layer_id`, or None."""
    return _CUSTOM_LAYER_REGISTRY.get(str(layer_id).strip())


def list_character_layers() -> Dict[str, CharacterLayerFn]:
    """Returns a shallow copy of all registered custom character layer callables."""
    return dict(_CUSTOM_LAYER_REGISTRY)


def draw_registered_layers(layer_ids: Tuple[str, ...], ctx: CharacterLayerContext) -> None:
    """Executes all registered custom layer renderers listed in `layer_ids`."""
    if not layer_ids:
        return
    for lid in layer_ids:
        fn = get_character_layer(lid)
        if fn is not None:
            fn(ctx)


def _repo_root() -> Path:
    return Path(__file__).resolve().parent.parent.parent


def _import_client_characters_module(client_name: str) -> Optional[Any]:
    """Imports `clients.<client_name>._brand.characters` if present on disk."""
    name = str(client_name or "").strip()
    if not name or "/" in name or "\\" in name or ".." in name:
        raise ValueError(f"Invalid client_name: {client_name!r}")
    root = _repo_root()
    clients_dir = (root / "clients").resolve()
    client_dir = (clients_dir / name).resolve()
    if client_dir.parent != clients_dir:
        raise ValueError(f"Invalid client_name path traversal: {client_name!r}")
    root_str = str(root)
    if root_str not in sys.path:
        sys.path.insert(0, root_str)

    for fpath, mod_name in (
        (client_dir / "_brand" / "characters.py", f"clients.{name}._brand.characters"),
        (client_dir / "characters.py", f"clients.{name}.characters"),
    ):
        if not fpath.is_file():
            continue
        try:
            return importlib.import_module(mod_name)
        except ImportError:
            spec = importlib.util.spec_from_file_location(mod_name, str(fpath))
            if spec and spec.loader:
                mod = importlib.util.module_from_spec(spec)
                sys.modules[mod_name] = mod
                try:
                    spec.loader.exec_module(mod)
                except Exception:
                    sys.modules.pop(mod_name, None)
                    raise
                return mod
    return None


def load_client_characters(
    client_name: Optional[str] = None,
) -> Tuple[Dict[str, Any], Optional[str]]:
    """
    Loads `CLIENT_CHARACTERS` and `DEFAULT_CHARACTER` from
    `clients/<client_name>/_brand/characters.py`.
    Returns `(characters_map, default_character_key)`.
    """
    if not client_name:
        return {}, None
    clean_name = str(client_name).strip()
    mod = _import_client_characters_module(clean_name)
    raw_map = getattr(mod, "CLIENT_CHARACTERS", None) if mod is not None else None
    char_map = dict(raw_map) if isinstance(raw_map, Mapping) else {}
    default_key = getattr(mod, "DEFAULT_CHARACTER", None) if mod is not None else None

    # Auto-discover saved `*.dna.json` files inside `clients/<client>/_brand/`
    brand_dir = (_repo_root() / "clients" / clean_name / "_brand").resolve()
    if brand_dir.is_dir():
        for dna_file in sorted(brand_dir.glob("*.dna.json")):
            key = dna_file.name[:-len(".dna.json")]
            if key and _resolve_key_insensitive(char_map, key) is None:
                char_map[key] = lambda p=dna_file: CharacterDNA.load_json(p)

    if not char_map:
        return {}, None
    if default_key is not None:
        default_key = str(default_key)
    elif char_map:
        default_key = next(iter(char_map))
    return char_map, default_key


def _materialize_entry(entry: Any) -> CharacterConfig:
    """Converts a registry entry (factory, CharacterConfig, CharacterDNA, or dict) into a fresh CharacterConfig."""
    if callable(entry):
        res = entry()
        if isinstance(res, CharacterConfig):
            return replace(res)
        if isinstance(res, CharacterDNA):
            return res.to_config()
        if isinstance(res, Mapping):
            return CharacterConfig.from_dict(res)
        raise TypeError(
            f"Character factory must return CharacterConfig, CharacterDNA, or mapping, got {type(res).__name__}"
        )
    if isinstance(entry, CharacterConfig):
        return replace(entry)
    if isinstance(entry, CharacterDNA):
        return entry.to_config()
    if isinstance(entry, Mapping):
        return CharacterConfig.from_dict(entry)
    raise TypeError(f"Unsupported character registry entry type: {type(entry).__name__}")


def _resolve_key_insensitive(mapping: Mapping[str, Any], key: str) -> Optional[Any]:
    if key in mapping:
        return mapping[key]
    low = key.lower()
    for k, v in mapping.items():
        if str(k).lower() == low:
            return v
    return None


def list_client_characters(client_name: Optional[str] = None) -> Dict[str, CharacterConfig]:
    """Materializes all named characters defined for `client_name` (or built-in presets if omitted)."""
    if client_name:
        char_map, _ = load_client_characters(client_name)
        return {str(k): _materialize_entry(v) for k, v in char_map.items()}
    return {name: CharacterPresets.get(name) for name in CharacterPresets.list_names()}


def validate_client_characters(client_name: str, render_smoke: bool = True) -> List[str]:
    """
    Validates all characters in `clients/<client_name>/_brand/characters.py`:
    - Verifies `CLIENT_CHARACTERS` and `DEFAULT_CHARACTER`
    - Checks registered `custom_*_layers` and `chest_logo_path` existence
    - Optionally runs a headless `PuppetCharacter` pose/expression/yaw/draw smoke test
    Returns the list of validated character names, raising `ValueError` on any error.
    """
    char_map, default_key = load_client_characters(client_name)
    if not char_map:
        raise ValueError(f"No CLIENT_CHARACTERS found for client {client_name!r}.")
    if not default_key or _resolve_key_insensitive(char_map, default_key) is None:
        raise ValueError(f"DEFAULT_CHARACTER {default_key!r} is missing from CLIENT_CHARACTERS for {client_name!r}.")

    errors: List[str] = []
    validated: List[str] = []
    if render_smoke:
        from engine import Camera2D
        from engine.core.surface import Surface
        from .two_d.rig import PuppetCharacter
        from .types import Expression

        surf = Surface(320, 320)
        cam = Camera2D()

    for name in char_map:
        try:
            cfg = resolve_character_config(client_name, str(name))
            for attr in ("custom_face_layers", "custom_head_layers", "custom_torso_layers"):
                for lid in getattr(cfg, attr, ()) or ():
                    if get_character_layer(lid) is None:
                        errors.append(f"{name}: unregistered {attr} layer {lid!r}")
            if cfg.chest_logo_path:
                lp = Path(cfg.chest_logo_path)
                if not lp.is_file() and not (_repo_root() / cfg.chest_logo_path).is_file():
                    errors.append(f"{name}: missing chest_logo_path {cfg.chest_logo_path!r}")
            if render_smoke:
                rig = PuppetCharacter(scale_factor=140.0, config=cfg)
                try:
                    for expr in (Expression.NEUTRAL, Expression.HAPPY, Expression.THINKING):
                        rig.set_expression(expr, weight=0.0)
                        rig.set_yaw(head_yaw=0.35, body_yaw=0.15)
                        rig.set_talk_state(0.55, 1.1)
                        rig.draw(surf, cam)
                finally:
                    rig.release()
            validated.append(str(name))
        except Exception as exc:
            errors.append(f"{name}: {exc}")

    if errors:
        raise ValueError("Client character validation failed:\n  - " + "\n  - ".join(errors))
    return validated


STUDIO_GLASSES_PEWTER: Tuple[int, int, int] = (142, 156, 180)

_STUDIO_OUTFIT_BASES: Dict[str, Dict[str, Any]] = {
    "suit": {
        "shirt_style": ShirtStyle.SUIT,
        "shirt_color": (34, 42, 60),
        "pants_color": (20, 24, 36),
        "shoes_color": (24, 28, 38),
        "tie": True,
        "bowtie": False,
    },
    "smart": {
        "shirt_style": ShirtStyle.DRESS_SHIRT,
        "shirt_color": (46, 54, 72),
        "pants_color": (22, 26, 38),
        "shoes_color": (24, 28, 38),
        "tie": False,
        "bowtie": False,
    },
    "dress_shirt": {
        "shirt_style": ShirtStyle.DRESS_SHIRT,
        "shirt_color": (46, 54, 72),
        "pants_color": (22, 26, 38),
        "shoes_color": (24, 28, 38),
        "tie": False,
        "bowtie": False,
    },
    "casual": {
        "shirt_style": ShirtStyle.HOODIE,
        "shirt_color": (38, 46, 66),
        "pants_color": (24, 28, 40),
        "shoes_color": (26, 30, 42),
        "tie": False,
        "bowtie": False,
    },
    "hoodie": {
        "shirt_style": ShirtStyle.HOODIE,
        "shirt_color": (38, 46, 66),
        "pants_color": (24, 28, 40),
        "shoes_color": (26, 30, 42),
        "tie": False,
        "bowtie": False,
    },
    "t_shirt": {
        "shirt_style": ShirtStyle.T_SHIRT,
        "shirt_color": (44, 52, 72),
        "pants_color": (24, 28, 40),
        "shoes_color": (26, 30, 42),
        "tie": False,
        "bowtie": False,
    },
}


def clamp_wardrobe_chroma(
    rgb: Tuple[int, int, int],
    *,
    max_sat: float = 0.45,
    max_val: float = 0.72,
    min_val: float = 0.08,
) -> Tuple[int, int, int]:
    """Tames garment saturation and brightness into low-chroma editorial studio neutrals."""
    r, g, b = (max(0, min(255, int(c))) / 255.0 for c in rgb[:3])
    h, s, v = colorsys.rgb_to_hsv(r, g, b)
    s = min(s, float(max_sat))
    v = max(float(min_val), min(v, float(max_val)))
    nr, ng, nb = colorsys.hsv_to_rgb(h, s, v)
    return (int(round(nr * 255.0)), int(round(ng * 255.0)), int(round(nb * 255.0)))


def derive_wardrobe_accent(
    rgb: Tuple[int, int, int],
    *,
    max_sat: float = 0.58,
    min_val: float = 0.36,
    max_val: float = 0.80,
) -> Tuple[int, int, int]:
    """Derives a refined, non-neon editorial accessory accent (e.g. silk tie) from any brand/video color."""
    r, g, b = (max(0, min(255, int(c))) / 255.0 for c in rgb[:3])
    h, s, v = colorsys.rgb_to_hsv(r, g, b)
    s = min(s, float(max_sat))
    v = max(float(min_val), min(v, float(max_val)))
    nr, ng, nb = colorsys.hsv_to_rgb(h, s, v)
    return (int(round(nr * 255.0)), int(round(ng * 255.0)), int(round(nb * 255.0)))


def apply_video_wardrobe(
    base_cfg: CharacterConfig,
    *,
    outfit: Optional[str] = None,
    accent_color: Optional[Any] = None,
    shirt_color: Optional[Any] = None,
    pants_color: Optional[Any] = None,
    shoes_color: Optional[Any] = None,
    tie: Optional[bool] = None,
    tie_color: Optional[Any] = None,
    bowtie: Optional[bool] = None,
    bowtie_color: Optional[Any] = None,
    custom_torso_layers: Optional[Tuple[str, ...]] = None,
    open_suit_front: Optional[bool] = None,
    clamp_garment_chroma: bool = True,
) -> CharacterConfig:
    """
    Applies per-video studio wardrobe styling onto a fixed character identity without
    altering face, hair, body proportions, or signature glasses.
    """
    cfg = replace(base_cfg)
    if outfit is not None:
        key = str(outfit).strip().lower()
        preset = _STUDIO_OUTFIT_BASES.get(key)
        if preset is None:
            valid = ", ".join(sorted(_STUDIO_OUTFIT_BASES))
            raise ValueError(f"Unknown studio outfit {outfit!r}. Valid options: {valid}")
        cfg.shirt_style = preset["shirt_style"]
        cfg.shirt_color = preset["shirt_color"]
        cfg.pants_color = preset["pants_color"]
        cfg.shoes_color = preset["shoes_color"]
        cfg.tie = preset["tie"]
        cfg.bowtie = preset["bowtie"]
        if custom_torso_layers is None:
            cfg.custom_torso_layers = ()
        if open_suit_front is None:
            cfg.open_suit_front = False

    eff_accent = _coerce_rgb(accent_color) if accent_color is not None else None
    if eff_accent is not None:
        muted_acc = derive_wardrobe_accent(eff_accent)
        cfg.tie_color = muted_acc
        cfg.bowtie_color = muted_acc

    if shirt_color is not None:
        sc_rgb = _coerce_rgb(shirt_color)
        if sc_rgb is not None:
            cfg.shirt_color = clamp_wardrobe_chroma(sc_rgb) if clamp_garment_chroma else sc_rgb
    if pants_color is not None:
        pc_rgb = _coerce_rgb(pants_color)
        if pc_rgb is not None:
            cfg.pants_color = clamp_wardrobe_chroma(pc_rgb, max_sat=0.35, max_val=0.45) if clamp_garment_chroma else pc_rgb
    if shoes_color is not None:
        sh_rgb = _coerce_rgb(shoes_color)
        if sh_rgb is not None:
            cfg.shoes_color = clamp_wardrobe_chroma(sh_rgb, max_sat=0.35, max_val=0.45) if clamp_garment_chroma else sh_rgb
    if tie is not None:
        cfg.tie = bool(tie)
    if tie_color is not None:
        tc_rgb = _coerce_rgb(tie_color)
        if tc_rgb is not None:
            cfg.tie_color = derive_wardrobe_accent(tc_rgb) if clamp_garment_chroma else tc_rgb
    if bowtie is not None:
        cfg.bowtie = bool(bowtie)
    if bowtie_color is not None:
        bc_rgb = _coerce_rgb(bowtie_color)
        if bc_rgb is not None:
            cfg.bowtie_color = derive_wardrobe_accent(bc_rgb) if clamp_garment_chroma else bc_rgb
    if custom_torso_layers is not None:
        cfg.custom_torso_layers = _coerce_str_tuple(custom_torso_layers)
    if open_suit_front is not None:
        cfg.open_suit_front = bool(open_suit_front)
    return cfg


def resolve_character_config(
    client_name: Optional[str] = None,
    character_name: Optional[str] = None,
    overrides: Optional[Mapping[str, Any]] = None,
    *,
    wardrobe: Optional[Mapping[str, Any]] = None,
) -> CharacterConfig:
    """
    Resolves a fresh `CharacterConfig` using precedence:
    1. `clients/<client_name>/_brand/characters.py` (`character_name` or `DEFAULT_CHARACTER`)
    2. Built-in `CharacterPresets` by name
    3. `CharacterPresets.default()`
    Then applies optional `wardrobe` (via `apply_video_wardrobe`) and `overrides`.
    """
    cfg: Optional[CharacterConfig] = None
    char_key = str(character_name).strip() if character_name else ""

    if client_name:
        char_map, default_key = load_client_characters(client_name)
        lookup_key = char_key or (default_key or "")
        if lookup_key and char_map:
            entry = _resolve_key_insensitive(char_map, lookup_key)
            if entry is not None:
                cfg = _materialize_entry(entry)

    if cfg is None and char_key:
        try:
            cfg = CharacterPresets.get(char_key)
        except ValueError:
            cfg = None

    if cfg is None:
        cfg = CharacterPresets.default()

    if wardrobe:
        cfg = apply_video_wardrobe(cfg, **dict(wardrobe))

    if overrides:
        cfg = CharacterConfig.from_dict(overrides, base=cfg)

    return cfg


__all__ = [
    "CharacterLayerContext",
    "CharacterLayerFn",
    "STUDIO_GLASSES_PEWTER",
    "apply_video_wardrobe",
    "clamp_wardrobe_chroma",
    "derive_wardrobe_accent",
    "draw_registered_layers",
    "get_character_layer",
    "list_character_layers",
    "list_client_characters",
    "load_client_characters",
    "register_character_layer",
    "resolve_character_config",
    "validate_client_characters",
]
