"""
Google Skia Typesetting Engine.
High-performance Typst-powered mathematical and document typesetting,
vector rasterization, GPU bloom shaders, handwriting animations, and highlighting.
"""

from .compiler import compile_typst, latex_to_typst, compile_pdf, clear_svg_cache
from .parser import build_skia_path
from .renderer import GLFormulaRenderer, get_shared_formula_renderer
from .formula import Formula, _trim_skia_path
from .highlight import FormulaHighlight, FormulaTokenSync
from .document import TypstDocument
from engine.constants import (
    FONT_SIZE_HERO,
    FONT_SIZE_TITLE,
    FONT_SIZE_EQUATION_LG,
    FONT_SIZE_HEADING,
    FONT_SIZE_EQUATION,
    FONT_SIZE_SUBHEADING,
    FONT_SIZE_BODY,
    FONT_SIZE_EXAMPLES,
    FONT_SIZE_LABEL,
    FONT_SIZE_TICK,
    FONT_SIZE_CAPTION,
)

__all__ = [
    "compile_typst",
    "latex_to_typst",
    "compile_pdf",
    "clear_svg_cache",
    "build_skia_path",
    "GLFormulaRenderer",
    "get_shared_formula_renderer",
    "Formula",
    "_trim_skia_path",
    "FormulaHighlight",
    "FormulaTokenSync",
    "TypstDocument",
    "FONT_SIZE_HERO",
    "FONT_SIZE_TITLE",
    "FONT_SIZE_EQUATION_LG",
    "FONT_SIZE_HEADING",
    "FONT_SIZE_EQUATION",
    "FONT_SIZE_SUBHEADING",
    "FONT_SIZE_BODY",
    "FONT_SIZE_EXAMPLES",
    "FONT_SIZE_LABEL",
    "FONT_SIZE_TICK",
    "FONT_SIZE_CAPTION",
]
