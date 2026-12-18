"""
Google Skia UI — Developer & Terminal Tools.
Provides high-fidelity glassmorphism code editors with full lexical syntax highlighting,
gutter line numbers, window controls, and interactive CLI terminal windows.
"""

import math
import re
from typing import List, Tuple, Optional
import skia

from engine.core.surface import Surface
from engine.core.font import SkiaFont
from engine.ui.cards import draw_glass_panel, draw_panel_header, resolve_ui_pos


_PY_KEYWORDS = frozenset({
    "def", "class", "return", "import", "from", "as", "if", "elif", "else",
    "while", "for", "in", "try", "except", "finally", "with", "lambda",
    "yield", "pass", "raise", "async", "await", "assert", "break", "continue",
    "global", "nonlocal", "and", "or", "not", "is",
})

_PY_BUILTINS = frozenset({
    "True", "False", "None", "self", "cls", "int", "float", "str", "bool",
    "list", "dict", "tuple", "set", "len", "range", "print", "enumerate",
    "zip", "super", "min", "max", "abs", "sum", "all", "any", "type",
    "isinstance", "issubclass", "open", "round", "repr",
})

_TOKEN_REGEX = re.compile(
    r'(?P<COMMENT>#[^\n]*)'
    r'|(?P<STRING>f?"""(?:[^"\\]|\\.)*"""|f?\'\'\'(?:[^\'\\]|\\.)*\'\'\'|f?"(?:[^"\\]|\\.)*"|f?\'(?:[^\'\\]|\\.)*\')'
    r'|(?P<DECORATOR>@[a-zA-Z_][a-zA-Z0-9_.]*)'
    r'|(?P<NUMBER>\b\d+(?:\.\d+)?(?:[eE][+-]?\d+)?\b|0x[0-9a-fA-F]+\b)'
    r'|(?P<FUNC>\b[a-zA-Z_][a-zA-Z0-9_]*(?=\s*\())'
    r'|(?P<IDENT>[a-zA-Z_][a-zA-Z0-9_]*)'
    r'|(?P<OP>[+\-*/%=<>!&|^~:]+)'
    r'|(?P<PUNCT>[(),\[\]{}.;])'
    r'|(?P<WS>\s+)'
    r'|(?P<OTHER>[^\s\w]+)'
)

_TOKEN_KIND_COLORS = {
    "COMMENT": (115, 135, 160),
    "STRING": (152, 225, 142),
    "DECORATOR": (255, 210, 95),
    "NUMBER": (255, 175, 110),
    "OP": (210, 225, 240),
    "PUNCT": (210, 225, 240),
}

_TERMINAL_TAG_COLORS = (
    (("[OK]", "[PASS]", "[SUCCESS]"), (65, 235, 125)),
    (("[INFO]",), (70, 205, 255)),
    (("[WARN]", "[WARNING]"), (255, 195, 60)),
    (("[ERR]", "[FAIL]", "[ERROR]"), (255, 85, 95)),
)


def _classify_token_color(
    kind: Optional[str],
    text: str,
    color_purple: Tuple[int, int, int],
    color_main: Tuple[int, int, int],
) -> Tuple[int, int, int]:
    """Internal helper to classify token color."""
    fixed = _TOKEN_KIND_COLORS.get(kind)
    if fixed is not None:
        return fixed
    if kind in ("FUNC", "IDENT"):
        if text in _PY_KEYWORDS:
            return color_purple
        if text in _PY_BUILTINS:
            return (85, 215, 245)
        return (120, 185, 255) if kind == "FUNC" else color_main
    return color_main


def render_code_line(
    surf: Surface,
    x: float,
    y: float,
    line: str,
    font: SkiaFont,
    color_purple: Tuple[int, int, int] = (195, 120, 255),
    color_main: Tuple[int, int, int] = (250, 252, 255),
) -> None:
    """Renders a single line of Python code with lexical syntax highlighting onto `surf`."""
    canvas = surf.canvas if hasattr(surf, "canvas") else surf
    if line.lstrip().startswith("#"):
        font.draw_to_canvas(canvas, line, (x, y), color=(115, 135, 160), anchor="topleft")
        return

    cur_x = x
    for match in _TOKEN_REGEX.finditer(line):
        text = match.group()
        tok_color = _classify_token_color(match.lastgroup, text, color_purple, color_main)
        font.draw_to_canvas(canvas, text, (cur_x, y), color=tok_color, anchor="topleft")
        cur_x += font.measure(text)[0]


def _composite_panel(scene, panel: Surface, pos: Tuple[int, int], sc: float, alpha: int) -> None:
    """Internal helper to composite panel."""
    target_x, target_y = resolve_ui_pos(scene, pos, sc)
    if alpha < 255:
        img = panel.surface.makeImageSnapshot()
        scene.screen.canvas.drawImage(img, float(target_x), float(target_y), paint=skia.Paint(Alphaf=alpha / 255.0, AntiAlias=True))
    else:
        scene.screen.blit(panel, (float(target_x), float(target_y)))


def draw_code_editor(
    scene,
    lines: List[str],
    pos: Tuple[int, int],
    scale: Optional[float] = None,
    alpha: int = 255,
    title: str = "math_utils.py",
    font_size: int = 28,
    min_w: int = 860,
    max_w: Optional[int] = None,
    color: Tuple[int, int, int] = (180, 100, 255),
) -> Optional[Surface]:
    """Draws a glassmorphism code editor panel with gutter line numbers and syntax highlighting."""
    a = max(0, min(255, int(alpha)))
    if a < 2:
        return None

    sc = float(scale if scale is not None else getattr(scene, "scale", 1.0))
    header_h = max(1, int(round(58 * sc)))
    line_height = max(1, int(round(font_size * 1.6 * sc)))
    pad_top, pad_bot = int(round(18 * sc)), int(round(24 * sc))

    font = scene._load_font("FiraCode-Medium.ttf", max(8, int(round(font_size * sc))))
    num_font = scene._load_font("FiraCode-Regular.ttf", max(8, int(round(font_size * sc))))
    header_font = scene._load_font("Inter_24pt-Medium.ttf", max(8, int(round(20 * sc))))

    max_code_w = max((font.measure(l)[0] for l in lines), default=0.0)
    actual_width = max(int(round(min_w * sc)), int(math.ceil(max_code_w)) + int(round(160 * sc)))
    if max_w is not None:
        actual_width = min(actual_width, max(1, int(round(max_w * sc))))
    actual_height = header_h + pad_top + (len(lines) * line_height) + pad_bot

    panel, pad = draw_glass_panel(actual_width, actual_height, color, alpha=(255 if a < 255 else a), scale=sc)
    draw_panel_header(panel, pad, actual_width, title, header_font, color, header_h=header_h, scale=sc)

    y = pad + header_h + pad_top
    num_x, code_x = pad + 55.0 * sc, pad + 75.0 * sc
    panel.canvas.save()
    panel.canvas.clipRect(
        skia.Rect.MakeXYWH(float(pad), float(pad + header_h), float(actual_width), float(actual_height - header_h)),
        doAntiAlias=True,
    )
    for i, line in enumerate(lines):
        num_font.draw_to_canvas(panel.canvas, str(i + 1), (num_x, y), color=(85, 100, 125), anchor="topright")
        render_code_line(panel, code_x, y, line, font, color_purple=color)
        y += line_height
    panel.canvas.restore()

    _composite_panel(scene, panel, pos, sc, a)
    return panel


def _draw_terminal_line(
    canvas: skia.Canvas,
    font: SkiaFont,
    line: str,
    text_x: float,
    y: float,
    prompt_color: Tuple[int, int, int],
) -> None:
    """Internal helper to draw terminal line."""
    if line.startswith((">", "$", "❯")):
        symbol, rest = line[0], line[1:]
        font.draw_to_canvas(canvas, symbol, (text_x, y), color=prompt_color, anchor="topleft")
        font.draw_to_canvas(canvas, rest, (text_x + font.measure(symbol)[0], y), color=(255, 255, 255), anchor="topleft")
        return

    s_line = line.strip()
    c_text = (240, 248, 255)
    for prefixes, tag_col in _TERMINAL_TAG_COLORS:
        if any(s_line.startswith(p) for p in prefixes):
            tag_end = s_line.find("]") + 1
            tag, rest = s_line[:tag_end], s_line[tag_end:]
            font.draw_to_canvas(canvas, tag, (text_x, y), color=tag_col, anchor="topleft")
            font.draw_to_canvas(canvas, rest, (text_x + font.measure(tag)[0], y), color=c_text, anchor="topleft")
            return

    col = (130, 145, 170) if ("[" in line or "]" in line or "..." in line) else c_text
    font.draw_to_canvas(canvas, line, (text_x, y), color=col, anchor="topleft")


def draw_terminal(
    scene,
    lines: List[str],
    pos: Tuple[int, int],
    scale: Optional[float] = None,
    alpha: int = 255,
    title: str = "terminal",
    font_size: int = 26,
    width: int = 860,
    color: Tuple[int, int, int] = (0, 210, 255),
) -> Optional[Surface]:
    """Draws a glassmorphism terminal panel with glowing command prompts and status tags."""
    a = max(0, min(255, int(alpha)))
    if a < 2:
        return None

    sc = float(scale if scale is not None else getattr(scene, "scale", 1.0))
    header_h = max(1, int(round(58 * sc)))
    line_height = max(1, int(round(font_size * 1.6 * sc)))
    pad_top, pad_bot = int(round(18 * sc)), int(round(24 * sc))

    font = scene._load_font("FiraCode-Medium.ttf", max(8, int(round(font_size * sc))))
    header_font = scene._load_font("FiraCode-Medium.ttf", max(8, int(round(19 * sc))))

    max_term_w = max(
        ((font.measure(l[0])[0] + font.measure(l[1:])[0]) if l.startswith((">", "$", "❯")) else font.measure(l)[0])
        for l in lines
    ) if lines else 0.0
    actual_width = max(int(round(width * sc)), int(math.ceil(max_term_w)) + int(round(80 * sc)))
    actual_height = header_h + pad_top + (len(lines) * line_height) + pad_bot

    panel, pad = draw_glass_panel(actual_width, actual_height, color, alpha=(255 if a < 255 else a), scale=sc)
    draw_panel_header(panel, pad, actual_width, title, header_font, color, header_h=header_h, scale=sc)

    y = pad + header_h + pad_top
    text_x = pad + 25.0 * sc
    for line in lines:
        _draw_terminal_line(panel.canvas, font, line, text_x, y, color)
        y += line_height

    _composite_panel(scene, panel, pos, sc, a)
    return panel


__all__ = ["draw_code_editor", "draw_terminal", "render_code_line"]
