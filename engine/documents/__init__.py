"""
Google Skia Document & Publishing Subsystem.
High-performance programmatic document generation powered by Typst and Google Skia:
- PDFDocument: Rich multi-page technical reports, whitepapers, briefs, and data sheets.
- PDFCarousel: Creator-centric LinkedIn and Instagram multi-page document carousels.
- compile_pdf: Direct in-memory Typst compiler with bundled studio fonts.
"""

from .pdf import PDFDocument, DOC_THEMES, compile_pdf
from .carousel import PDFCarousel, CAROUSEL_PRESETS, CAROUSEL_THEMES
from .factory import create_whitepaper, create_carousel

__all__ = [
    "PDFDocument",
    "DOC_THEMES",
    "PDFCarousel",
    "CAROUSEL_PRESETS",
    "CAROUSEL_THEMES",
    "compile_pdf",
    "create_whitepaper",
    "create_carousel",
]
