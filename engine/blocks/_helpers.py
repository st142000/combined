"""Shared easing, text layout/wrapping, and scene initialization helpers for engine.blocks."""
from __future__ import annotations

from typing import Any, List, TYPE_CHECKING

if TYPE_CHECKING:
    from engine.blocks import BlockSpec

__all__ = [
    "ds",
    "eio",
    "eout",
    "eout_expo",
    "init_block_scene",
    "lerp",
    "line_height",
    "wrap_text",
]


def eout(t: float) -> float:
    """Cubic ease-out over [0, 1]."""
    t = max(0.0, min(1.0, float(t)))
    return 1.0 - (1.0 - t) ** 3


def eio(t: float) -> float:
    """Smoothstep ease-in-out over [0, 1]."""
    t = max(0.0, min(1.0, float(t)))
    return t * t * (3.0 - 2.0 * t)


def eout_expo(t: float) -> float:
    """Exponential ease-out over [0, 1]."""
    t = max(0.0, min(1.0, float(t)))
    if t >= 1.0:
        return 1.0
    return 1.0 - 2.0 ** (-10.0 * t)


def lerp(a: float, b: float, t: float) -> float:
    """Clamped linear interpolation between *a* and *b*."""
    tc = max(0.0, min(1.0, float(t)))
    return float(a) + (float(b) - float(a)) * tc


def ds(
    canvas: Any,
    font: Any,
    text: str,
    x: float,
    y: float,
    paint: Any,
    anchor: str = "baseline",
) -> None:
    """Draw *text* onto *canvas* using SkiaFont.draw_to_canvas with explicit *anchor*."""
    col = paint.getColor()
    r = (col >> 16) & 0xFF
    g = (col >> 8) & 0xFF
    b = col & 0xFF
    a = (col >> 24) & 0xFF
    font.draw_to_canvas(
        canvas,
        str(text),
        (float(x), float(y)),
        color=(r, g, b),
        alpha=a / 255.0,
        anchor=anchor,
    )


def line_height(font: Any, multiplier: float = 1.32) -> float:
    """Recommended vertical line stride in pixels for *font*."""
    _, h = font.measure("Hg")
    base = max(float(h), float(getattr(font, "size", 24) or 24))
    return base * float(multiplier)


def wrap_text(font: Any, text: str, max_width: float) -> List[str]:
    """Word-wrap *text* into lines whose measured widths fit within *max_width*."""
    raw = str(text or "")
    if not raw.strip():
        return []
    limit = max(1.0, float(max_width))
    lines: List[str] = []
    for paragraph in raw.split("\n"):
        words = paragraph.split()
        if not words:
            lines.append("")
            continue
        cur = words[0]
        for word in words[1:]:
            cand = f"{cur} {word}"
            if font.measure(cand)[0] <= limit:
                cur = cand
            else:
                lines.append(cur)
                cur = word
        lines.append(cur)
    return lines


def init_block_scene(cls: Any, spec: "BlockSpec", **scene_kwargs: Any) -> Any:
    """Instantiate a block GameScene subclass with palette BG, fps, and total_frames."""
    from engine.scene.scene import GameScene

    inst = cls.__new__(cls)
    inst._spec = spec
    inst._setup_done = False
    kw = dict(scene_kwargs)
    kw.setdefault("bg_color", spec.color("BG", (5, 8, 18)))
    if not kw.get("fps"):
        kw["fps"] = max(1, spec.fps)
    GameScene.__init__(inst, **kw)
    fps = max(1, int(inst.fps or 30))
    inst.fps = fps
    inst.total_frames = max(1, spec.total_frames)
    inst.end_frame = max(1, spec.total_frames)
    inst.duration = float(inst.total_frames) / float(fps)
    return inst
