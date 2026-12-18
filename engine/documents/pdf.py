"""
Google Skia Document Engine — Native Typst PDF Generator.
Compiles rich structured technical documents, whitepapers, cheat-sheets, and client briefs
directly into publication-grade vector PDFs with embedded typography and math.
"""

import os
from typing import Any, Dict, List, Optional, Union
import typst

from engine.constants import FONTS_DIR
from engine.core.font import resolve_font_family_name
from engine.utils.opts import expose_opts_signature, extract_opts
from ._pdf_blocks import DOC_THEMES, _PDFBlocksMixin, _escape_typst, compile_pdf
from ._typst_utils import escape_typst_string, is_dark_color, muted_text_expr, rgb_hex, stage_typst_compile

__all__ = [
    "DOC_THEMES",
    "PDFDocument",
    "_escape_typst",
    "compile_pdf",
]

_PDF_OPT_DEFAULTS: Dict[str, Any] = {
    "title": "",
    "subtitle": "",
    "author": "",
    "date": "",
    "paper": "a4",
    "margin": "2.5cm",
    "theme": "corporate",
    "font": None,
    "font_size": 11,
    "theme_color": None,
    "bg_color": None,
    "text_color": None,
    "dark_mode": False,
    "client_palette": None,
    "columns": 1,
    "show_page_numbers": True,
    "footer_text": None,
}


class PDFDocument(_PDFBlocksMixin):
    """High-level programmatic builder for publication-ready PDF documents."""

    def __init__(self, **opts: Any):
        """Initializes page setup, theme colors, palette overrides, and empty block buffer."""
        st = extract_opts(opts, _PDF_OPT_DEFAULTS, "PDFDocument")
        self.title = st["title"]
        self.subtitle = st["subtitle"]
        self.author = st["author"]
        self.date = st["date"]
        self.paper = st["paper"]
        self.margin = st["margin"]
        self.font_size = st["font_size"]
        self.columns = max(1, min(3, int(st["columns"] or 1)))
        self.show_page_numbers = st["show_page_numbers"]
        self.footer_text = st["footer_text"]

        theme_key = (st["theme"] or "corporate").lower().strip()
        base_preset = DOC_THEMES.get(theme_key, DOC_THEMES["corporate"])
        if st["dark_mode"] and not is_dark_color(base_preset.get("bg_color", (255, 255, 255))):
            theme_key = "dark_terminal"
        theme_preset = DOC_THEMES.get(theme_key, DOC_THEMES["corporate"])

        self.font = st["font"] or theme_preset.get("font", "Inter")
        bg_c = theme_preset.get("bg_color", (255, 255, 255))
        txt_c = theme_preset.get("text_color", (30, 41, 59))
        thm_c = theme_preset.get("theme_color", (30, 64, 175))
        card_bg = theme_preset.get("card_bg", (248, 250, 252))
        card_border = theme_preset.get("card_border", (203, 213, 225))

        client_palette = st["client_palette"]
        if client_palette:
            thm_c = client_palette.get("ACCENT", client_palette.get("CYAN", client_palette.get("GOLD", thm_c)))
            is_dark_theme = bool(st["dark_mode"]) or is_dark_color(bg_c)
            if is_dark_theme:
                bg_c = client_palette.get("BG_DEEP", client_palette.get("BG", bg_c))
                cand_txt = client_palette.get("TEXT_MAIN", client_palette.get("WHITE", txt_c))
                if not is_dark_color(cand_txt):
                    txt_c = cand_txt
            else:
                bg_c = client_palette.get("WHITE", client_palette.get("BG_LIGHT", bg_c))
                for key in ("TEXT_DARK", "TEXT_MAIN"):
                    cand_txt = client_palette.get(key)
                    if cand_txt is not None and is_dark_color(cand_txt):
                        txt_c = cand_txt
                        break

        self.bg_color = st["bg_color"] if st["bg_color"] is not None else bg_c
        if st["text_color"] is not None:
            self.text_color = st["text_color"]
        else:
            dark_bg = is_dark_color(self.bg_color)
            if is_dark_color(txt_c) == dark_bg:
                self.text_color = DOC_THEMES["dark_terminal"]["text_color"] if dark_bg else DOC_THEMES["corporate"]["text_color"]
            else:
                self.text_color = txt_c
        self.theme_color = st["theme_color"] if st["theme_color"] is not None else thm_c

        dark_bg = is_dark_color(self.bg_color)
        if client_palette:
            pal_card = client_palette.get("CARD", client_palette.get("SURFACE"))
            pal_border = client_palette.get("BORDER")
            if pal_card is not None and is_dark_color(pal_card) == dark_bg:
                card_bg = pal_card
            if pal_border is not None and is_dark_color(pal_border) == dark_bg:
                card_border = pal_border
        if is_dark_color(card_bg) != dark_bg:
            fallback_t = DOC_THEMES["dark_terminal"] if dark_bg else DOC_THEMES["corporate"]
            card_bg = fallback_t["card_bg"]
            card_border = fallback_t["card_border"]
        self.card_bg = card_bg
        self.card_border = card_border

        self._blocks: List[str] = []

    expose_opts_signature(__init__, _PDF_OPT_DEFAULTS)

    def close(self) -> None:
        """No-op resource cleanup hook retained for context-manager compatibility."""

    def __enter__(self) -> "PDFDocument":
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        self.close()

    def _rgb_hex(self, val: Any) -> str:
        """Converts ``(r, g, b)`` tuple or hex string to lowercase ``#rrggbb`` string."""
        return rgb_hex(val)

    def to_typst(self) -> str:
        """Assembles the full Typst source code for the document."""
        theme_hex, bg_hex, text_hex = self._rgb_hex(self.theme_color), self._rgb_hex(self.bg_color), self._rgb_hex(self.text_color)
        muted_footer = muted_text_expr(text_hex, bg_hex, amount_pct=40)
        muted_sub = muted_text_expr(text_hex, bg_hex, amount_pct=25)
        footer_block = ""
        if self.show_page_numbers or self.footer_text:
            left_ftr = f'[#text(size: 8pt, fill: {muted_footer})[{_escape_typst(self.footer_text)}]]' if self.footer_text else "[]"
            right_ftr = f'[#text(size: 8pt, fill: {muted_footer})[Page #context counter(page).display()]]' if self.show_page_numbers else "[]"
            footer_block = f", footer: [#grid(columns: (1fr, 1fr), align: (left, right), {left_ftr}, {right_ftr})]"

        cols_block = f", columns: {self.columns}" if self.columns > 1 else ""
        font_family = escape_typst_string(resolve_font_family_name(self.font))
        header = [
            f'#set page(paper: "{escape_typst_string(self.paper)}", margin: {self.margin}, fill: rgb("{bg_hex}"){cols_block}{footer_block})',
            f'#set text(font: "{font_family}", size: {self.font_size}pt, fill: rgb("{text_hex}"))',
            "#set heading(numbering: none)",
            f'#show heading: it => block(sticky: true)[\n  #v(8pt)\n  #text(fill: rgb("{theme_hex}"))[#it.body]\n  #v(4pt)\n]',
            "",
        ]
        if self.title:
            has_meta = bool(self.author or self.date)
            t_break = " \\" if (self.subtitle or has_meta) else ""
            header.extend([
                "#v(10pt)", "#align(center)[",
                f'  #text(size: 24pt, weight: "bold", fill: rgb("{theme_hex}"))[{_escape_typst(self.title)}]{t_break}',
            ])
            if self.subtitle:
                s_break = " \\" if has_meta else ""
                header.append(f'  #v(4pt)\n  #text(size: 13pt, style: "italic", fill: {muted_sub})[{_escape_typst(self.subtitle)}]{s_break}')
            if has_meta:
                meta = " | ".join(_escape_typst(p) for p in (self.author, self.date) if p)
                header.append(f'  #v(6pt)\n  #text(size: 10pt, fill: {muted_footer})[{meta}]')
            header.extend([
                "]", "#v(16pt)",
                f'#line(length: 100%, stroke: 0.5pt + rgb("{self._rgb_hex(self.card_border)}"))', "#v(14pt)",
            ])
        return "\n".join(header) + "\n\n" + "\n".join(self._blocks)

    def render(self) -> bytes:
        """Compiles the document in memory and returns raw PDF bytes."""
        return stage_typst_compile(self.to_typst(), compile_pdf)

    def save(self, output_path: Union[str, os.PathLike]) -> str:
        """Compiles and writes the PDF file to disk."""
        out_path = os.fspath(output_path)
        parent = os.path.dirname(os.path.abspath(out_path))
        if parent:
            os.makedirs(parent, exist_ok=True)
        pdf_bytes = self.render()
        with open(out_path, "wb") as f:
            f.write(pdf_bytes)
        print(f"[+] PDF Document compiled: {out_path} ({len(pdf_bytes) / 1024.0:.1f} KB)")
        return out_path

    def _compile_typst_pages(self, output_dir: Union[str, os.PathLike], prefix: str, fmt: str, ppi: Optional[int] = None) -> List[str]:
        """Compiles the document into per-page image or SVG files in ``output_dir``."""
        out_dir = os.fspath(output_dir)
        os.makedirs(out_dir, exist_ok=True)
        font_paths = [FONTS_DIR] if os.path.exists(FONTS_DIR) else []
        kwargs: Dict[str, Any] = {"format": fmt, "font_paths": font_paths}
        if ppi is not None:
            kwargs["ppi"] = max(1, int(ppi))
        res = stage_typst_compile(
            self.to_typst(),
            lambda src, **kw: typst.compile(src.encode("utf-8"), **kw),
            **kwargs,
        )
        pages = res if isinstance(res, list) else ([res] if isinstance(res, bytes) else [])
        saved_files: List[str] = []
        for idx, page_bytes in enumerate(pages, 1):
            p = os.path.join(out_dir, f"{prefix}{idx:02d}.{fmt}")
            with open(p, "wb") as f:
                f.write(page_bytes)
            saved_files.append(p)
        print(f"[+] Document exported to {len(saved_files)} {fmt.upper()} page(s) in: {out_dir}")
        return saved_files

    def export_images(self, output_dir: Union[str, os.PathLike], prefix: str = "page_", ppi: int = 144) -> List[str]:
        """Compiles the document into a sequence of PNG images and returns filepaths."""
        return self._compile_typst_pages(output_dir, prefix, "png", ppi=ppi)

    def export_svgs(self, output_dir: Union[str, os.PathLike], prefix: str = "page_") -> List[str]:
        """Compiles the document into vector SVG files and returns filepaths."""
        return self._compile_typst_pages(output_dir, prefix, "svg")
