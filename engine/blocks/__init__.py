"""
engine/blocks/__init__.py
Phase 2 — Reusable Parameterized Video Block Registry.

A "block" is a self-contained, brand-aware GameScene subclass that accepts
a typed BlockSpec and renders a single beat of a video — hook, stat reveal,
code walkthrough, transition, etc.

Usage::

    from engine.blocks import BlockSpec, get_block, list_blocks

    spec = BlockSpec(
        palette=CLIENT_PALETTE,          # from clients/<name>/_brand/palette.py
        text={"headline": "What if your data could think?"},
        timing={"total_frames": 90, "fps": 30},
        anchor="Welcome",                # narration phrase for SceneTimeline.anchor()
        extras={},
    )
    BlockClass = get_block("KineticHookTakeover")
    scene = BlockClass.from_spec(spec)

Registry rules:
- Every block class must be decorated with @register_block.
- Every block must accept a BlockSpec via its classmethod from_spec(spec).
- Every block must pass AST lint (Phase 5) before merging.
- Brand colors must come from spec.palette — no hardcoded hex.
"""

from __future__ import annotations

import importlib
import warnings
from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Type, TYPE_CHECKING

if TYPE_CHECKING:
    from engine.scene.scene import GameScene

__all__ = [
    "BlockSpec",
    "register_block",
    "get_block",
    "list_blocks",
    "draw_text",
    "BLOCK_REGISTRY",
]

# ── BlockSpec ──────────────────────────────────────────────────────────────────

@dataclass
class BlockSpec:
    """
    Universal parameter container passed to every block.

    Fields:
        palette:  Dict of brand color tokens. Keys follow the CLIENT_PALETTE
                  convention: "BG", "ACCENT", "SECONDARY", "TERTIARY", "GOLD",
                  "WHITE", "TEXT_MAIN", "TEXT_BODY", "MUTED", "BORDER", etc.
                  Values are (R, G, B) tuples.

        text:     Dict of text slot values. Keys are block-defined (e.g.
                  "headline", "body", "stat", "label", "cta", "code", "caption").

        timing:   Dict with keys:
                    - "total_frames" (int):  total frame count for this block
                    - "fps"          (int):  frame rate (default 30)
                    - "beat_in"      (int):  frame where this beat starts in the
                                            parent VideoProject (for stagger math)

        anchor:   Narration phrase (str) to pass to SceneTimeline.anchor() so
                  this block's beat_in auto-resolves from word timestamps.
                  None means timing["beat_in"] is used as-is.

        extras:   Block-specific parameters (e.g. stat_target=142000,
                  code_lang="python", map_lat=28.6, bar_data=[...]).
    """
    palette:  Dict[str, Any]           = field(default_factory=dict)
    text:     Dict[str, str]           = field(default_factory=dict)
    timing:   Dict[str, int]           = field(default_factory=lambda: {"total_frames": 90, "fps": 30})
    anchor:   Optional[str]            = None
    extras:   Dict[str, Any]           = field(default_factory=dict)

    # ── Convenience accessors ──────────────────────────────────────────────────

    @property
    def fps(self) -> int:
        return int(self.timing.get("fps", 30))

    @property
    def total_frames(self) -> int:
        return int(self.timing.get("total_frames", 90))

    @property
    def beat_in(self) -> int:
        return int(self.timing.get("beat_in", 0))

    def color(self, key: str, fallback: tuple = (200, 200, 200)) -> tuple:
        """Return palette color tuple for key, with safe fallback."""
        return self.palette.get(key, fallback)

    def txt(self, key: str, fallback: str = "") -> str:
        """Return text slot value for key."""
        return str(self.text.get(key, fallback))

    def ext(self, key: str, fallback: Any = None) -> Any:
        """Return extras value for key."""
        return self.extras.get(key, fallback)

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> "BlockSpec":
        return cls(**d)


# ── Registry ───────────────────────────────────────────────────────────────────

BLOCK_REGISTRY: Dict[str, Type] = {}
_AUTO_IMPORTED: bool = False


def register_block(cls):
    """
    Class decorator that registers a block class by name in BLOCK_REGISTRY.
    Usage::

        @register_block
        class KineticHookTakeover(GameScene):
            ...
    """
    BLOCK_REGISTRY[cls.__name__] = cls
    return cls


def get_block(name: str) -> Type:
    """
    Return the block class for the given name.
    Auto-imports all block submodules if they have not been discovered yet.

    Raises:
        KeyError: If no block with that name is registered.
    """
    if not _AUTO_IMPORTED:
        _auto_import_all()
    if name not in BLOCK_REGISTRY:
        raise KeyError(
            f"Block '{name}' not found in registry.\n"
            f"Available blocks: {', '.join(sorted(BLOCK_REGISTRY.keys()))}"
        )
    return BLOCK_REGISTRY[name]


def list_blocks() -> List[Dict[str, str]]:
    """
    Return a list of all registered blocks with name, module, and docstring.
    Auto-imports all block submodules if needed.
    """
    if not _AUTO_IMPORTED:
        _auto_import_all()
    result = []
    for name, cls in sorted(BLOCK_REGISTRY.items()):
        result.append({
            "name": name,
            "module": cls.__module__,
            "doc": (cls.__doc__ or "").strip().split("\n")[0],
        })
    return result


def _auto_import_all() -> None:
    """Walk all block submodules and import them to trigger @register_block decorators."""
    global _AUTO_IMPORTED
    if _AUTO_IMPORTED:
        return
    _AUTO_IMPORTED = True
    blocks_dir = Path(__file__).parent
    for subdir in ("narrative", "technical", "moat", "transitions"):
        pkg_dir = blocks_dir / subdir
        if not pkg_dir.exists():
            continue
        for py_file in sorted(pkg_dir.glob("*.py")):
            if py_file.name.startswith("_"):
                continue
            module_name = f"engine.blocks.{subdir}.{py_file.stem}"
            try:
                importlib.import_module(module_name)
            except Exception as exc:
                # Non-fatal: log and continue so other blocks still load
                warnings.warn(f"Block import failed: {module_name}: {exc}")


# ── Block drawing helpers ────────────────────────────────────────────────────

def draw_text(
    scene,
    font,
    text: str,
    x: float,
    y: float,
    color: tuple,
    alpha: int = 255,
    anchor: str = "baseline",
) -> None:
    """
    Draw *text* onto *scene.canvas* using the engine's SkiaFont.draw_to_canvas() API.

    Args:
        scene  : GameScene instance (provides .canvas)
        font   : SkiaFont from scene.get_font(...)
        text   : string to render
        x, y   : anchor point (default baseline, or "center"/"topleft"/"midleft", etc.)
        color  : (r, g, b) tuple 0–255
        alpha  : int 0–255
        anchor : passed through to draw_to_canvas ("baseline" default)
    """
    font.draw_to_canvas(
        scene.canvas,
        text,
        (float(x), float(y)),
        color=color,
        alpha=alpha / 255.0,
        anchor=anchor,
    )
