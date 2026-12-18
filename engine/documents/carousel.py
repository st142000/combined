"""
Google Skia Document Engine — Social PDF & Image Carousel Generator (`PDFCarousel`).
Specialized multi-page carousel builder tailored for LinkedIn, Instagram, and Twitter cards.
"""

import os
from typing import Any, Dict, List, Optional, Tuple, Union
import typst

from engine.constants import FONTS_DIR
from ._carousel_typst import _escape_typst, render_carousel_document
from ._typst_utils import is_dark_color, rgb_hex, stage_typst_compile
from .pdf import compile_pdf

__all__ = [
    "CAROUSEL_PRESETS",
    "CAROUSEL_THEMES",
    "PDFCarousel",
    "_escape_typst",
]

CAROUSEL_PRESETS: Dict[str, Tuple[int, int]] = {
    "linkedin_portrait": (1080, 1350),
    "portrait": (1080, 1350),
    "square": (1080, 1080),
    "landscape": (1920, 1080),
    "story": (1080, 1920),
}

CAROUSEL_THEMES: Dict[str, Dict[str, Any]] = {
    "dark": {
        "bg_color": (11, 15, 25), "text_color": (240, 244, 252), "accent_color": (0, 229, 255),
        "card_bg": (18, 26, 44), "card_border": (35, 50, 80), "font": "Inter",
    },
    "midnight": {
        "bg_color": (7, 9, 14), "text_color": (245, 248, 255), "accent_color": (245, 158, 11),
        "card_bg": (15, 20, 32), "card_border": (38, 48, 72), "font": "Inter",
    },
    "light": {
        "bg_color": (255, 255, 255), "text_color": (15, 23, 42), "accent_color": (37, 99, 235),
        "card_bg": (248, 250, 252), "card_border": (226, 232, 240), "font": "Inter",
    },
    "corporate": {
        "bg_color": (15, 23, 42), "text_color": (248, 250, 252), "accent_color": (59, 130, 246),
        "card_bg": (30, 41, 59), "card_border": (51, 65, 85), "font": "Inter",
    },
    "cyberpunk": {
        "bg_color": (5, 5, 8), "text_color": (243, 244, 246), "accent_color": (244, 63, 94),
        "card_bg": (17, 16, 28), "card_border": (60, 40, 80), "font": "Inter",
    },
    "emerald": {
        "bg_color": (4, 28, 20), "text_color": (240, 253, 244), "accent_color": (16, 185, 129),
        "card_bg": (8, 44, 32), "card_border": (12, 70, 52), "font": "Inter",
    },
}


class PDFCarousel:
    """Creator-centric multi-page PDF & Image Carousel Generator."""

    def __init__(
        self,
        preset: str = "linkedin_portrait",
        theme: str = "dark",
        author_name: str = "",
        handle: str = "",
        brand_tag: str = "",
        font: Optional[str] = None,
        accent_color: Optional[Tuple[int, int, int]] = None,
        bg_color: Optional[Tuple[int, int, int]] = None,
        text_color: Optional[Tuple[int, int, int]] = None,
        client_palette: Optional[Dict[str, Any]] = None,
    ):
        """Initializes page geometry, palette colors, branding handle, and empty slide deck."""
        self.preset_name = (preset or "linkedin_portrait").lower().strip()
        self.width, self.height = CAROUSEL_PRESETS.get(self.preset_name, CAROUSEL_PRESETS["linkedin_portrait"])
        theme_key = (theme or "dark").lower().strip()
        theme_preset = CAROUSEL_THEMES.get(theme_key, CAROUSEL_THEMES["dark"])
        self.font = font or theme_preset.get("font", "Inter")

        bg_c = theme_preset.get("bg_color", (11, 15, 25))
        txt_c = theme_preset.get("text_color", (240, 244, 252))
        acc_c = theme_preset.get("accent_color", (0, 229, 255))
        card_bg = theme_preset.get("card_bg", (18, 26, 44))
        card_border = theme_preset.get("card_border", (35, 50, 80))

        if client_palette:
            acc_c = client_palette.get("ACCENT", client_palette.get("CYAN", client_palette.get("GOLD", acc_c)))
            bg_c = client_palette.get("BG_DEEP", client_palette.get("BG", bg_c))
            txt_c = client_palette.get("TEXT_MAIN", client_palette.get("WHITE", txt_c))

        self.bg_color = bg_color if bg_color is not None else bg_c
        dark_bg = is_dark_color(self.bg_color)
        if text_color is not None:
            self.text_color = text_color
        elif is_dark_color(txt_c) == dark_bg:
            self.text_color = CAROUSEL_THEMES["dark"]["text_color"] if dark_bg else CAROUSEL_THEMES["light"]["text_color"]
        else:
            self.text_color = txt_c
        self.accent_color = accent_color if accent_color is not None else acc_c

        if client_palette:
            pal_card = client_palette.get("CARD", client_palette.get("SURFACE"))
            pal_border = client_palette.get("BORDER")
            if pal_card is not None and is_dark_color(pal_card) == dark_bg:
                card_bg = pal_card
            if pal_border is not None and is_dark_color(pal_border) == dark_bg:
                card_border = pal_border
        if is_dark_color(card_bg) != dark_bg:
            fallback_t = CAROUSEL_THEMES["dark"] if dark_bg else CAROUSEL_THEMES["light"]
            card_bg = fallback_t["card_bg"]
            card_border = fallback_t["card_border"]
        self.card_bg = card_bg
        self.card_border = card_border

        self.author_name = author_name or ""
        self.handle = handle or ""
        self.brand_tag = brand_tag or ""
        self.slides: List[Dict[str, Any]] = []

    def _rgb_hex(self, val: Any) -> str:
        """Converts ``(r, g, b)`` tuple or hex string to lowercase ``#rrggbb`` string."""
        return rgb_hex(val)

    def add_cover_slide(self, headline: str, subtitle: str = "", tag: Optional[str] = None, swipe_hint: str = "Swipe to learn →") -> "PDFCarousel":
        """Adds a high-conversion Cover/Hook slide."""
        eff_tag = (self.brand_tag or "FRAMEWORK") if tag is None else tag
        self.slides.append({"type": "cover", "headline": headline, "subtitle": subtitle, "tag": eff_tag, "swipe_hint": swipe_hint})
        return self

    def add_content_slide(self, step: str, title: str, points: List[str], takeaway: str = "", math: str = "") -> "PDFCarousel":
        """Adds a numbered educational content slide with bullet cards."""
        self.slides.append({"type": "content", "step": step, "title": title, "points": points, "takeaway": takeaway, "math": math})
        return self

    def add_split_slide(self, step: str, title: str, text: str, image_path: Optional[Union[str, os.PathLike]] = "") -> "PDFCarousel":
        """Adds a split-screen slide with explanation on top and an image below."""
        self.slides.append({"type": "split", "step": step, "title": title, "text": text, "image_path": image_path or ""})
        return self

    def add_quote_slide(self, quote: str, author: str, role: str = "") -> "PDFCarousel":
        """Adds an editorial authority quote slide."""
        self.slides.append({"type": "quote", "quote": quote, "author": author, "role": role})
        return self

    def add_checklist_slide(self, title: str, items: List[Union[str, Tuple[str, bool]]], summary: str = "") -> "PDFCarousel":
        """Adds an actionable checklist / recap slide."""
        self.slides.append({"type": "checklist", "title": title, "items": items, "summary": summary})
        return self

    def add_cta_slide(self, headline: str, subtext: str = "", handle: Optional[str] = None, button_label: str = "Follow for More", website: str = "") -> "PDFCarousel":
        """Adds the final Call-to-Action conversion slide."""
        eff_handle = self.handle if handle is None else handle
        self.slides.append({"type": "cta", "headline": headline, "subtext": subtext, "handle": eff_handle, "button_label": button_label, "website": website})
        return self

    def to_typst(self) -> str:
        """Assembles the complete multi-page Typst markup for the carousel."""
        return render_carousel_document(self)

    def render(self) -> bytes:
        """Compiles the carousel into raw PDF bytes."""
        return stage_typst_compile(self.to_typst(), compile_pdf)

    def save(self, output_path: Union[str, os.PathLike]) -> str:
        """Writes the compiled PDF carousel to disk."""
        out_path = os.fspath(output_path)
        parent = os.path.dirname(os.path.abspath(out_path))
        if parent:
            os.makedirs(parent, exist_ok=True)
        pdf_bytes = self.render()
        with open(out_path, "wb") as f:
            f.write(pdf_bytes)
        print(f"[+] Social PDF Carousel compiled: {out_path} ({len(self.slides)} slides, {len(pdf_bytes) / 1024.0:.1f} KB)")
        return out_path

    def export_images(self, output_dir: Union[str, os.PathLike], prefix: str = "slide_", ppi: int = 72) -> List[str]:
        """Compiles each slide into a PNG file in ``output_dir`` and returns filepaths."""
        out_dir = os.fspath(output_dir)
        os.makedirs(out_dir, exist_ok=True)
        font_paths = [FONTS_DIR] if os.path.exists(FONTS_DIR) else []
        res = stage_typst_compile(
            self.to_typst(),
            lambda src, **kw: typst.compile(src.encode("utf-8"), **kw),
            format="png",
            ppi=max(1, int(ppi)),
            font_paths=font_paths,
        )
        pages = res if isinstance(res, list) else ([res] if isinstance(res, bytes) else [])
        saved_files: List[str] = []
        for idx, page_bytes in enumerate(pages, 1):
            p = os.path.join(out_dir, f"{prefix}{idx:02d}.png")
            with open(p, "wb") as f:
                f.write(page_bytes)
            saved_files.append(p)
        print(f"[+] Carousel exported to {len(saved_files)} PNG image(s) in: {out_dir}")
        return saved_files
