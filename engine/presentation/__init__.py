"""
Google Skia Presentation Engine — Dedicated Slide Deck & Keynote Studio.
Generates 16:9 presentation slide decks with dual-engine output:
1. Microsoft PowerPoint (.pptx): Fully editable native shapes, text boxes, tables, and speaker notes.
2. Typst Presentation Slides (.pdf): Publication-grade vector typography and equations.
"""

from .deck import SlideDeck, SLIDE_THEMES, _render_math_png_bytes
from .factory import create_deck

__all__ = [
    "SlideDeck",
    "SLIDE_THEMES",
    "_render_math_png_bytes",
    "create_deck",
]
