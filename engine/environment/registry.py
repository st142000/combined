"""
Client background registry and resolution helpers.

Allows each client workspace (`clients/<client_name>/_brand/backgrounds.py`) to
declare a default presenter/studio backdrop (`DEFAULT_BACKGROUND`) plus named
alternative backgrounds (`CLIENT_BACKGROUNDS`) selectable per video.
"""

from __future__ import annotations

import importlib
import importlib.util
import sys
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Tuple

from ._bg_base import AnimatedBackground
from ._bg_room import STUDIO_ROOM_PRESETS, StudioRoomBackdrop
from ._bg_studio import ARCHITECTURAL_STUDIO_STYLES, ArchitecturalStudioBackdrop

__all__ = [
    "load_client_backgrounds",
    "list_client_background_names",
    "list_client_backgrounds",
    "resolve_background",
    "run_client_background_check_cli",
    "validate_client_backgrounds",
]


def _repo_root() -> Path:
    return Path(__file__).resolve().parent.parent.parent


def _import_client_backgrounds_module(client_name: str) -> Optional[Any]:
    """Imports `clients.<client_name>._brand.backgrounds` if present on disk."""
    root = _repo_root()
    root_str = str(root)
    if root_str not in sys.path:
        sys.path.insert(0, root_str)

    for fpath, mod_name in (
        (root / "clients" / client_name / "_brand" / "backgrounds.py", f"clients.{client_name}._brand.backgrounds"),
        (root / "clients" / client_name / "backgrounds.py", f"clients.{client_name}.backgrounds"),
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
                spec.loader.exec_module(mod)
                return mod
    return None


def load_client_backgrounds(
    client_name: Optional[str] = None,
) -> Tuple[Dict[str, Any], Optional[str]]:
    """
    Loads `CLIENT_BACKGROUNDS` and `DEFAULT_BACKGROUND` from
    `clients/<client_name>/_brand/backgrounds.py`.
    Returns `(backgrounds_map, default_background_key)`.
    """
    if not client_name:
        return {}, None
    mod = _import_client_backgrounds_module(str(client_name).strip())
    if mod is None:
        return {}, None
    raw_map = getattr(mod, "CLIENT_BACKGROUNDS", None)
    bg_map = dict(raw_map) if isinstance(raw_map, Mapping) else {}
    default_key = getattr(mod, "DEFAULT_BACKGROUND", None)
    if default_key is not None:
        default_key = str(default_key)
    elif bg_map:
        default_key = next(iter(bg_map))
    return bg_map, default_key


def _resolve_key_insensitive(mapping: Mapping[str, Any], key: str) -> Optional[Any]:
    if key in mapping:
        return mapping[key]
    low = key.lower()
    for k, v in mapping.items():
        if str(k).lower() == low:
            return v
    return None


def _materialize_bg_entry(
    entry: Any,
    width: int,
    height: int,
    scale: Optional[float] = None,
    **overrides: Any,
) -> AnimatedBackground:
    if callable(entry):
        res = entry(width=width, height=height, scale=scale, **overrides)
        if isinstance(res, AnimatedBackground):
            return res
        raise TypeError(f"Background factory must return AnimatedBackground, got {type(res).__name__}")
    if isinstance(entry, AnimatedBackground):
        return entry
    raise TypeError(f"Unsupported background registry entry type: {type(entry).__name__}")


def list_client_background_names(client_name: Optional[str] = None) -> List[str]:
    """Returns registered background names for `client_name` (or built-in studio styles/presets)."""
    if client_name:
        bg_map, _ = load_client_backgrounds(client_name)
        return [str(k) for k in bg_map]
    return list(ARCHITECTURAL_STUDIO_STYLES) + list(STUDIO_ROOM_PRESETS.keys())


def list_client_backgrounds(
    client_name: Optional[str] = None,
    width: int = 1920,
    height: int = 1080,
    scale: Optional[float] = None,
) -> Dict[str, AnimatedBackground]:
    """Instantiates all registered backgrounds for `client_name` (or built-in studio presets)."""
    if client_name:
        bg_map, _ = load_client_backgrounds(client_name)
        return {
            str(k): _materialize_bg_entry(v, width=width, height=height, scale=scale)
            for k, v in bg_map.items()
        }
    out: Dict[str, AnimatedBackground] = {
        s: ArchitecturalStudioBackdrop(width=width, height=height, style=s, scale=scale)
        for s in ARCHITECTURAL_STUDIO_STYLES
    }
    for p in STUDIO_ROOM_PRESETS:
        if p not in out:
            out[p] = StudioRoomBackdrop(width=width, height=height, preset=p, scale=scale)
    return out


def resolve_background(
    client_name: Optional[str] = None,
    background_name: Optional[str] = None,
    width: int = 1920,
    height: int = 1080,
    scale: Optional[float] = None,
    **overrides: Any,
) -> AnimatedBackground:
    """
    Resolves an instantiated `AnimatedBackground` using precedence:
    1. `clients/<client_name>/_brand/backgrounds.py` (`background_name` or `DEFAULT_BACKGROUND`)
    2. Built-in `ArchitecturalStudioBackdrop` style by name
    3. Built-in `StudioRoomBackdrop` preset by name
    4. Default `ArchitecturalStudioBackdrop(style="executive_study")`
    """
    bg_key = str(background_name).strip() if background_name else ""

    if client_name:
        bg_map, default_key = load_client_backgrounds(client_name)
        entry = _resolve_key_insensitive(bg_map, bg_key) if bg_key else None
        if entry is None and default_key and not bg_key:
            entry = _resolve_key_insensitive(bg_map, default_key)
        if entry is not None:
            return _materialize_bg_entry(entry, width=width, height=height, scale=scale, **overrides)

    low = bg_key.lower()
    if low in ARCHITECTURAL_STUDIO_STYLES:
        return ArchitecturalStudioBackdrop(width=width, height=height, style=low, scale=scale, **overrides)
    if low in STUDIO_ROOM_PRESETS:
        return StudioRoomBackdrop(width=width, height=height, preset=low, scale=scale, **overrides)
    return ArchitecturalStudioBackdrop(width=width, height=height, style="executive_study", scale=scale, **overrides)


def validate_client_backgrounds(client_name: str, render_smoke: bool = True) -> List[str]:
    """
    Validates all backgrounds in `clients/<client_name>/_brand/backgrounds.py`:
    - Verifies `CLIENT_BACKGROUNDS` and `DEFAULT_BACKGROUND`
    - Optionally runs headless 9:16 + 16:9 draw smoke checks (including `y_top` split-screen mode)
    Returns the list of validated background names, raising `ValueError` on failure.
    """
    bg_map, default_key = load_client_backgrounds(client_name)
    if not bg_map:
        raise ValueError(f"No CLIENT_BACKGROUNDS found for client {client_name!r}.")
    if default_key not in bg_map:
        raise ValueError(f"DEFAULT_BACKGROUND {default_key!r} is missing from CLIENT_BACKGROUNDS for {client_name!r}.")

    errors: List[str] = []
    validated: List[str] = []
    if render_smoke:
        from engine.core.surface import Surface

        surf_v = Surface(360, 640)
        surf_h = Surface(640, 360)

    for name in bg_map:
        try:
            bg_v = resolve_background(client_name, str(name), width=360, height=640)
            bg_h = resolve_background(client_name, str(name), width=640, height=360)
            if render_smoke:
                bg_v.draw(surf_v, 0)
                try:
                    bg_v.draw(surf_v, 15, time_sec=0.5, y_top=374.0)
                except TypeError:
                    bg_v.draw(surf_v, 15, time_sec=0.5)
                bg_h.draw(surf_h, 0)
            validated.append(str(name))
        except Exception as exc:
            errors.append(f"{name}: {exc}")

    if errors:
        raise ValueError("Client background validation failed:\n  - " + "\n  - ".join(errors))
    return validated


def run_client_background_check_cli(client_name: str, out_dir: Optional[str] = None) -> None:
    """Shared CLI entry point for `clients/<client>/_brand/check_backgrounds.py`."""
    import argparse
    import skia
    from engine.core.surface import Surface

    parser = argparse.ArgumentParser(description=f"Validate and preview backgrounds for client '{client_name}'.")
    parser.add_argument("--test", action="store_true", help="Run headless validation only (no PNG export).")
    parser.add_argument("-o", "--output", default=None, help="Custom output PNG path.")
    args = parser.parse_args()

    validated = validate_client_backgrounds(client_name, render_smoke=True)
    _, default_key = load_client_backgrounds(client_name)
    print(f"[✓] Validated {len(validated)} background(s) for '{client_name}' (default={default_key!r}): {', '.join(validated)}")
    if args.test:
        return

    cols = len(validated)
    cw, ch, gap = 360, 640, 20
    sw = cols * cw + (cols + 1) * gap
    sh = ch + 68
    sheet = skia.Surface(sw, sh)
    sc = sheet.getCanvas()
    sc.clear(skia.ColorSetARGB(255, 16, 18, 24))
    font = skia.Font(skia.Typeface("Segoe UI", skia.FontStyle.Bold()), 16.0)
    tp = skia.Paint(Color=skia.ColorSetARGB(255, 240, 244, 250), AntiAlias=True)
    for idx, name in enumerate(validated):
        bg = resolve_background(client_name, name, width=cw, height=ch)
        s = Surface(cw, ch)
        bg.draw(s, 0)
        ox = gap + idx * (cw + gap)
        oy = 46
        tag = f"{name} (default)" if name == default_key else name
        sc.drawString(tag, float(ox + 6), 30.0, font, tp)
        sc.drawImage(s.surface.makeImageSnapshot(), float(ox), float(oy))
    target = args.output or str(Path(out_dir or ".") / f"{client_name}_backgrounds_check.png")
    Path(target).parent.mkdir(parents=True, exist_ok=True)
    sheet.makeImageSnapshot().save(target, skia.kPNG)
    print(f"[+] Background sheet exported: {target}")
