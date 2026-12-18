"""PowerPoint (.pptx) rendering primitives, Pygments code formatter, and math snapshotter."""

from typing import Any, Optional, Tuple

from engine.core.surface import Surface
from engine.typesetting.formula import Formula

try:
    from pptx import Presentation
    from pptx.dml.color import RGBColor
    from pptx.enum.shapes import MSO_SHAPE
    from pptx.enum.text import PP_ALIGN
    from pptx.util import Inches, Pt
except ImportError:
    Presentation = None
    RGBColor = None
    MSO_SHAPE = None
    PP_ALIGN = None
    Inches = None
    Pt = None

try:
    import pygments
    from pygments.lexers import get_lexer_by_name
    from pygments.token import Token
    from pygments.util import ClassNotFound
except ImportError:
    pygments = None
    get_lexer_by_name = None
    Token = None
    ClassNotFound = Exception

__all__ = [
    "Inches",
    "MSO_SHAPE",
    "PP_ALIGN",
    "Presentation",
    "Pt",
    "RGBColor",
    "_add_p",
    "_render_code_runs",
    "_render_math_png_bytes",
    "_tint_rgb",
]

_TOKEN_COLOR_PAIRS = (
    (
        (Token.Keyword.Constant, RGBColor(121, 192, 255)),
        (Token.Keyword.Declaration, RGBColor(255, 123, 114)),
        (Token.Keyword.Namespace, RGBColor(255, 123, 114)),
        (Token.Keyword, RGBColor(255, 123, 114)),
        (Token.Literal.String, RGBColor(126, 231, 135)),
        (Token.Literal.Number, RGBColor(121, 192, 255)),
        (Token.Comment, RGBColor(139, 148, 158)),
        (Token.Name.Function, RGBColor(210, 168, 255)),
        (Token.Name.Class, RGBColor(255, 166, 87)),
        (Token.Operator, RGBColor(121, 192, 255)),
        (Token.Punctuation, RGBColor(201, 209, 217)),
    )
    if (Token is not None and RGBColor is not None)
    else ()
)


def _render_math_png_bytes(
    math_expr: str,
    color: Tuple[int, int, int] = (255, 216, 64),
    font_size: int = 44,
    supersample: float = 3.0,
) -> Optional[Tuple[bytes, float, float]]:
    """Compiles LaTeX or Typst math into supersampled transparent PNG bytes for PPTX slides."""
    try:
        eff_super = max(0.5, float(supersample))
        eff_size = max(12, int(font_size * eff_super))
        mf = Formula(math_expr, font_size=eff_size, color=color, centered=True)
        raw_w, raw_h = mf.get_width(), mf.get_height()
        if raw_w <= 0 or raw_h <= 0:
            return None
        mw = max(10, int(raw_w + 40 * eff_super))
        mh = max(10, int(raw_h + 30 * eff_super))
        surf = Surface(mw, mh, transparent=True)
        mf.x, mf.y = mw / 2.0, mh / 2.0
        mf.draw(surf, camera=False)
        snap = surf.surface.makeImageSnapshot()
        encoded = snap.encodeToData()
        if encoded is None:
            return None
        return bytes(encoded), float(mw / eff_super), float(mh / eff_super)
    except (ValueError, TypeError, AttributeError, RuntimeError, ZeroDivisionError) as exc:
        print(f"[!] Warning: Math rendering failed for '{math_expr}': {exc}")
        return None


def _tint_rgb(base: Tuple[int, int, int], deltas: Tuple[int, int, int]) -> Any:
    """Returns a contrast-aware clamped ``RGBColor`` shifted lighter on dark surfaces or darker on light ones."""
    r, g, b = int(base[0]), int(base[1]), int(base[2])
    sign = -1 if (0.2126 * r + 0.7152 * g + 0.0722 * b) > 128.0 else 1
    return RGBColor(*(max(0, min(255, int(base[i] + sign * deltas[i]))) for i in range(3)))


def _add_p(
    tf: Any,
    text: str,
    font_name: str,
    font_size: Any,
    color_rgb: Any,
    *,
    bold: bool = False,
    italic: bool = False,
    align: Any = None,
    space_after: Any = None,
    is_first: bool = False,
) -> Any:
    """Appends or reuses the first paragraph of ``tf`` with consistent run styling."""
    p = tf.paragraphs[0] if is_first else tf.add_paragraph()
    p.text = "" if text is None else str(text)
    if align is not None:
        p.alignment = align
    if space_after is not None:
        p.space_after = space_after
    for r in p.runs:
        r.font.name = font_name
        r.font.size = font_size
        r.font.bold = bold
        r.font.italic = italic
        r.font.color.rgb = color_rgb
    return p


def _lookup_token_color(ttype: Any, default_color: Any) -> Any:
    """Resolves a Pygments token type to an ``RGBColor`` highlight color."""
    if not _TOKEN_COLOR_PAIRS:
        return default_color
    for pt, col in _TOKEN_COLOR_PAIRS:
        if ttype in pt:
            return col
    return default_color


def _emit_plain_code_lines(tf: Any, code_str: str, base_font: str, font_size: Any, default_color: Any) -> None:
    """Writes unhighlighted code lines cleanly into a PowerPoint text frame."""
    for i, line in enumerate(code_str.split("\n")):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        r = p.add_run()
        r.text = line
        r.font.name = base_font
        r.font.size = font_size
        r.font.color.rgb = default_color


def _render_code_runs(
    tf: Any,
    code_str: str,
    lang: str,
    base_font: str,
    font_size: Any,
    default_color: Any,
) -> None:
    """Renders syntax-highlighted code tokens inside a PowerPoint text frame."""
    tokens = None
    if pygments is not None and get_lexer_by_name is not None:
        try:
            tokens = list(pygments.lex(code_str, get_lexer_by_name(lang or "python")))
        except (ClassNotFound, ValueError, TypeError):
            tokens = None

    if not tokens:
        _emit_plain_code_lines(tf, code_str, base_font, font_size, default_color)
        return

    # Strip the single trailing newline emitted by pygments.lex() to avoid an extra blank paragraph.
    if tokens and tokens[-1][1].endswith("\n"):
        last_ttype, last_val = tokens[-1]
        trimmed = last_val[:-1]
        if trimmed:
            tokens[-1] = (last_ttype, trimmed)
        else:
            tokens.pop()

    line_p = tf.paragraphs[0]
    for ttype, val in tokens:
        col = _lookup_token_color(ttype, default_color)
        parts = val.split("\n") if "\n" in val else [val]
        for idx, part in enumerate(parts):
            if idx > 0:
                line_p = tf.add_paragraph()
            if part:
                r = line_p.add_run()
                r.text = part
                r.font.name = base_font
                r.font.size = font_size
                r.font.color.rgb = col
