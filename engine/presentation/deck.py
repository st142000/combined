"""
Google Skia Presentation Engine — Native Presentation Slide Deck Builder.
Generates 16:9 presentation slide decks targeting Typst PDF slides and editable PowerPoint (.pptx).
"""

import os
import textwrap
from typing import Any, Dict, List, Optional, Tuple, Union

from engine.documents._typst_utils import rgb_hex, stage_typst_compile
from engine.typesetting.compiler import compile_pdf
from engine.utils.opts import expose_opts_signature, extract_opts
from ._deck_pptx import _render_math_png_bytes
from ._deck_pptx_slides import export_deck_to_pptx
from ._deck_typst import SLIDE_THEMES, _escape_typst, render_deck_typst

__all__ = [
    "SLIDE_THEMES",
    "SlideDeck",
    "_escape_typst",
    "_render_math_png_bytes",
]

_DECK_OPT_DEFAULTS: Dict[str, Any] = {
    "title": "Presentation",
    "subtitle": "",
    "presenter": "",
    "theme": "dark",
    "client_palette": None,
    "bg_color": None,
    "accent_color": None,
    "text_color": None,
    "muted_color": None,
    "font": "Inter",
    "template": None,
}


def _normalize_rgb(val: Any, default: Tuple[int, int, int]) -> Tuple[int, int, int]:
    """Converts a hex string or RGB tuple/list into clamped ``(r, g, b)`` integers."""
    if val is None:
        return default
    if isinstance(val, str):
        hx = rgb_hex(val, default=default).lstrip("#")
        return (int(hx[0:2], 16), int(hx[2:4], 16), int(hx[4:6], 16))
    if isinstance(val, (tuple, list)) and len(val) >= 3:
        return (
            max(0, min(255, int(round(float(val[0]))))),
            max(0, min(255, int(round(float(val[1]))))),
            max(0, min(255, int(round(float(val[2]))))),
        )
    return default


class SlideDeck:
    """Unified 16:9 presentation slide builder supporting Typst PDF and PowerPoint (.pptx)."""

    def __init__(self, **opts: Any):
        """Initializes theme palette, branding typography, and empty slide deck."""
        st = extract_opts(opts, _DECK_OPT_DEFAULTS, "SlideDeck")
        self.title = st["title"]
        self.subtitle = st["subtitle"]
        self.presenter = st["presenter"]
        self.font = st["font"] or "Inter"
        self.template = os.fspath(st["template"]) if st["template"] is not None else None

        theme_key = str(st["theme"] or "dark").strip().lower()
        theme_cfg = SLIDE_THEMES.get(theme_key, SLIDE_THEMES["dark"])

        cp = st["client_palette"] or {}
        bg_raw = st["bg_color"] if st["bg_color"] is not None else cp.get("BG_DEEP", cp.get("BG"))
        acc_raw = st["accent_color"] if st["accent_color"] is not None else cp.get("ACCENT", cp.get("GOLD", cp.get("CYAN")))
        txt_raw = st["text_color"] if st["text_color"] is not None else cp.get("TEXT_MAIN", cp.get("WHITE"))
        mut_raw = st["muted_color"] if st["muted_color"] is not None else cp.get("MUTED")

        self.bg_color = _normalize_rgb(bg_raw, theme_cfg["bg_color"])
        self.accent_color = _normalize_rgb(acc_raw, theme_cfg["accent_color"])
        self.text_color = _normalize_rgb(txt_raw, theme_cfg["text_color"])
        self.muted_color = _normalize_rgb(mut_raw, theme_cfg["muted_color"])

        self.slides: List[Dict[str, Any]] = []

    expose_opts_signature(__init__, _DECK_OPT_DEFAULTS)

    def _rgb_hex(self, rgb: Any) -> str:
        """Converts ``(r, g, b)`` tuple or hex string to lowercase ``#rrggbb`` string."""
        return rgb_hex(rgb)

    def add_title_slide(
        self, title: Optional[str] = None, subtitle: Optional[str] = None, presenter: Optional[str] = None, notes: Optional[str] = None,
    ) -> "SlideDeck":
        """Adds a high-impact title card slide."""
        self.slides.append({
            "type": "title",
            "title": self.title if title is None else title,
            "subtitle": self.subtitle if subtitle is None else subtitle,
            "presenter": self.presenter if presenter is None else presenter,
            "notes": "" if notes is None else notes,
        })
        return self

    def add_slide(
        self, title: str, bullets: Optional[List[str]] = None, body: Optional[str] = None, math: Optional[str] = None, figure: Optional[Union[str, os.PathLike]] = None, notes: Optional[str] = None,
    ) -> "SlideDeck":
        """Adds a standard content slide with bullets, text, math, or a centered figure."""
        fig_str = os.fspath(figure) if figure is not None else ""
        self.slides.append({"type": "content", "title": title, "bullets": bullets or [], "body": body or "", "math": math or "", "figure": fig_str, "notes": notes or ""})
        return self

    def add_split_slide(
        self, title: str, left_bullets: List[str], right_figure: Optional[Union[str, os.PathLike]], caption: Optional[str] = None, notes: Optional[str] = None,
    ) -> "SlideDeck":
        """Adds a two-column slide with bullets on the left and a diagram/figure on the right."""
        fig_str = os.fspath(right_figure) if right_figure is not None else ""
        self.slides.append({"type": "split", "title": title, "left_bullets": left_bullets, "right_figure": fig_str, "caption": caption or "", "notes": notes or ""})
        return self

    def add_code_slide(
        self, title: str, code: str, lang: str = "python", bullets: Optional[List[str]] = None, notes: Optional[str] = None,
    ) -> "SlideDeck":
        """Adds a slide featuring a syntax-highlighted code block."""
        cleaned_code = textwrap.dedent(str(code or "")).strip("\n")
        self.slides.append({"type": "code", "title": title, "code": cleaned_code, "lang": lang, "bullets": bullets or [], "notes": notes or ""})
        return self

    def add_metrics_slide(
        self, title: str, metrics: List[Dict[str, str]], subtitle: Optional[str] = None, notes: Optional[str] = None,
    ) -> "SlideDeck":
        """Adds a KPI / Metrics card slide."""
        self.slides.append({"type": "metrics", "title": title, "subtitle": subtitle or "", "metrics": metrics, "notes": notes or ""})
        return self

    def add_comparison_slide(self, title: str, columns: List[Dict[str, Any]], notes: Optional[str] = None) -> "SlideDeck":
        """Adds a 2 to 4 column comparison card slide."""
        self.slides.append({"type": "comparison", "title": title, "columns": columns, "notes": notes or ""})
        return self

    def add_timeline_slide(self, title: str, steps: List[Dict[str, str]], notes: Optional[str] = None) -> "SlideDeck":
        """Adds a horizontal roadmap / milestone timeline slide."""
        self.slides.append({"type": "timeline", "title": title, "steps": steps, "notes": notes or ""})
        return self

    def add_table_slide(
        self, title: str, headers: List[str], rows: List[List[str]], caption: Optional[str] = None, notes: Optional[str] = None,
    ) -> "SlideDeck":
        """Adds a clean financial or technical data table slide."""
        self.slides.append({"type": "table", "title": title, "headers": headers, "rows": rows, "caption": caption or "", "notes": notes or ""})
        return self

    def add_quote_slide(
        self, quote: Optional[str], author: Optional[str], role: Optional[str] = "", title: Optional[str] = None, notes: Optional[str] = None,
    ) -> "SlideDeck":
        """Adds a centered testimonial or executive quote slide."""
        self.slides.append({
            "type": "quote",
            "title": "" if title is None else str(title),
            "quote": str(quote or "").strip(),
            "author": str(author or "").strip(),
            "role": str(role or "").strip(),
            "notes": "" if notes is None else str(notes),
        })
        return self

    def add_section_header_slide(
        self, number: Optional[str], title: str, subtitle: Optional[str] = None, notes: Optional[str] = None,
    ) -> "SlideDeck":
        """Adds a high-contrast chapter / section divider slide."""
        self.slides.append({"type": "section", "number": "" if number is None else str(number), "title": title, "subtitle": subtitle or "", "notes": notes or ""})
        return self

    def add_process_flow_slide(self, title: str, steps: List[Dict[str, str]], notes: Optional[str] = None) -> "SlideDeck":
        """Adds a connected process workflow slide."""
        self.slides.append({"type": "process", "title": title, "steps": steps, "notes": notes or ""})
        return self

    def add_team_slide(self, title: str, members: List[Dict[str, str]], notes: Optional[str] = None) -> "SlideDeck":
        """Adds a team showcase card slide."""
        self.slides.append({"type": "team", "title": title, "members": members, "notes": notes or ""})
        return self

    def add_faq_slide(self, title: str, items: List[Dict[str, str]], notes: Optional[str] = None) -> "SlideDeck":
        """Adds an FAQ or Q&A card slide."""
        self.slides.append({"type": "faq", "title": title, "items": items, "notes": notes or ""})
        return self

    def to_typst(self) -> str:
        """Assembles 16:9 Typst presentation slide markup."""
        return render_deck_typst(self)

    def export_pdf(self, output_path: Union[str, os.PathLike]) -> str:
        """Compiles the presentation deck to a 16:9 PDF file via Typst."""
        out_path = os.fspath(output_path)
        parent = os.path.dirname(os.path.abspath(out_path))
        if parent:
            os.makedirs(parent, exist_ok=True)
        pdf_bytes = stage_typst_compile(self.to_typst(), compile_pdf)
        with open(out_path, "wb") as f:
            f.write(pdf_bytes)
        print(f"[+] 16:9 Presentation PDF exported: {out_path} ({len(self.slides)} slides, {len(pdf_bytes) / 1024.0:.1f} KB)")
        return out_path

    def export_pptx(self, output_path: Union[str, os.PathLike]) -> str:
        """Compiles the presentation deck to an editable ``.pptx`` file."""
        return export_deck_to_pptx(self, os.fspath(output_path))

    def save(self, output_path: Union[str, os.PathLike], format: Optional[str] = None) -> str:
        """Automatically exports to ``.pptx`` or ``.pdf`` based on format/extension."""
        out_path = os.fspath(output_path)
        fmt = (format or "").lower().strip()
        if fmt:
            if fmt == "pdf":
                return self.export_pdf(out_path)
            if fmt == "pptx":
                return self.export_pptx(out_path)
            raise ValueError(f"Unsupported export format {format!r}. Expected 'pdf' or 'pptx'.")
        if out_path.lower().endswith(".pdf"):
            return self.export_pdf(out_path)
        return self.export_pptx(out_path)
