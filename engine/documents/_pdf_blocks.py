"""PDFDocument content block builders, themes, Typst compiler helper, and escaping."""

import csv
import io
import os
import re
import textwrap
from typing import Any, Dict, List, Optional, Tuple, Union

from engine.typesetting.compiler import compile_pdf
from ._typst_utils import (
    _escape_typst,
    accent_tint_expr,
    backtick_fence,
    escape_typst_string,
    muted_text_expr,
    normalize_math_source,
)

__all__ = [
    "DOC_THEMES",
    "_PDFBlocksMixin",
    "_escape_typst",
    "compile_pdf",
]

DOC_THEMES: Dict[str, Dict[str, Any]] = {
    "corporate": {
        "bg_color": (255, 255, 255), "text_color": (30, 41, 59), "theme_color": (30, 64, 175),
        "card_bg": (248, 250, 252), "card_border": (203, 213, 225), "font": "Inter",
    },
    "editorial": {
        "bg_color": (252, 251, 249), "text_color": (28, 25, 23), "theme_color": (153, 27, 27),
        "card_bg": (245, 242, 235), "card_border": (214, 208, 196), "font": "Inter",
    },
    "dark_terminal": {
        "bg_color": (10, 14, 23), "text_color": (226, 232, 240), "theme_color": (0, 229, 255),
        "card_bg": (17, 24, 39), "card_border": (31, 41, 61), "font": "Fira Code",
    },
    "cyberpunk": {
        "bg_color": (7, 8, 15), "text_color": (243, 244, 246), "theme_color": (236, 72, 153),
        "card_bg": (15, 18, 32), "card_border": (75, 85, 99), "font": "Inter",
    },
    "minimal": {
        "bg_color": (255, 255, 255), "text_color": (17, 24, 39), "theme_color": (75, 85, 99),
        "card_bg": (249, 250, 251), "card_border": (229, 231, 235), "font": "Inter",
    },
    "emerald": {
        "bg_color": (6, 26, 20), "text_color": (240, 253, 244), "theme_color": (16, 185, 129),
        "card_bg": (11, 41, 32), "card_border": (4, 120, 87), "font": "Inter",
    },
}


class _PDFBlocksMixin:
    """Builder methods appended onto ``PDFDocument`` to compose Typst layout blocks."""

    def add_heading(self, text: str, level: int = 1) -> "PDFDocument":
        """Adds a section heading (level 1-4)."""
        lvl = max(1, min(4, int(level)))
        clean = " ".join(str(text or "").splitlines()).strip()
        self._blocks.append(f"#heading(level: {lvl})[{_escape_typst(clean)}]")
        return self

    def add_paragraph(self, text: str) -> "PDFDocument":
        """Adds standard body text paragraph."""
        self._blocks.append(f"{_escape_typst(text)}\n")
        return self

    def add_math(self, equation: str, block: bool = True) -> "PDFDocument":
        """Adds a mathematical equation supporting native Typst or LaTeX syntax."""
        eq = normalize_math_source(equation)
        if not eq:
            return self
        self._blocks.append(f"$ {eq} $\n" if block else f"${eq}$")
        return self

    def add_callout(self, title: str, body: str, kind: str = "info") -> "PDFDocument":
        """Adds a stylized callout / takeaway card with a colored accent border."""
        kind_colors = {"info": self.theme_color, "success": (34, 197, 94), "warning": (234, 179, 8), "note": (168, 85, 247)}
        kind_key = str(kind or "info").lower().strip()
        accent = self._rgb_hex(kind_colors.get(kind_key, self.theme_color))
        title_esc = _escape_typst(title)
        body_esc = _escape_typst(body)
        if title_esc and body_esc:
            inner = f'  #text(weight: "bold", fill: rgb("{accent}"))[{title_esc}] \\\n  {body_esc}'
        elif title_esc:
            inner = f'  #text(weight: "bold", fill: rgb("{accent}"))[{title_esc}]'
        else:
            inner = f"  {body_esc}"
        callout = (
            f'#block(\n  fill: rgb("{self._rgb_hex(self.card_bg)}"),\n  stroke: (left: 4pt + rgb("{accent}")),\n'
            f'  inset: (x: 14pt, y: 10pt),\n  radius: (right: 4pt),\n  width: 100%,\n)[\n'
            f"{inner}\n]\n"
        )
        self._blocks.append(callout)
        return self

    def add_quote(self, quote: str, author: str = "", role: str = "") -> "PDFDocument":
        """Adds an editorial pull-quote with left accent border and attribution."""
        accent, bg = self._rgb_hex(self.theme_color), self._rgb_hex(self.card_bg)
        attr_parts = []
        if author:
            attr_parts.append(f'#text(size: 9.5pt, weight: "bold", fill: rgb("{accent}"))[— {_escape_typst(author)}]')
        if role:
            attr_parts.append(f'#text(size: 8.5pt, style: "italic")[({_escape_typst(role)})]')
        author_line = ("\\ #v(4pt) " + " ".join(attr_parts)) if attr_parts else ""
        self._blocks.append(
            f'#block(fill: rgb("{bg}"), stroke: (left: 3.5pt + rgb("{accent}")), inset: (x: 16pt, y: 12pt), radius: (right: 4pt), width: 100%)[\n'
            f'  #text(size: 11pt, style: "italic")[“{_escape_typst(quote)}”]{author_line}\n]\n#v(6pt)\n'
        )
        return self

    def add_columns(
        self,
        columns: List[str],
        ratios: Optional[List[str]] = None,
        gutter: str = "14pt",
        raw: bool = True,
    ) -> "PDFDocument":
        """
        Adds a multi-column side-by-side layout block.

        Each entry in ``columns`` is treated as raw Typst markup by default
        (pass ``raw=False`` to escape plain text automatically).
        """
        if not columns:
            return self
        n = len(columns)
        eff_ratios = (list(ratios[:n]) + ["1fr"] * max(0, n - len(ratios))) if ratios else ["1fr"] * n
        ratios_str = ", ".join(str(r or "1fr") for r in eff_ratios)
        col_blocks = []
        for c in columns:
            txt = str("" if c is None else c).strip()
            body = txt if raw else _escape_typst(txt)
            col_blocks.append(f"[\n{body}\n]")
        self._blocks.append(f"#grid(columns: ({ratios_str}), gutter: {gutter},\n  " + ",\n  ".join(col_blocks) + "\n)\n#v(8pt)\n")
        return self

    def add_key_value_list(self, items: Union[Dict[str, Any], List[Tuple[str, str]]]) -> "PDFDocument":
        """Adds a two-column technical specification / parameter table."""
        pair_list = list(items.items()) if isinstance(items, dict) else list(items or [])
        if not pair_list:
            return self
        card_bg, accent_hex = self._rgb_hex(self.card_bg), self._rgb_hex(self.theme_color)
        rows = [
            f'  rect(width: 100%, fill: rgb("{card_bg}"), stroke: none, inset: 7pt)[#text(weight: "bold", size: 9.5pt, fill: rgb("{accent_hex}"))[{_escape_typst(k)}]],\n'
            f'  rect(width: 100%, fill: none, stroke: none, inset: 7pt)[#text(size: 9.5pt)[{_escape_typst(v)}]], '
            for k, v in pair_list
        ]
        self._blocks.append(
            f'#block(stroke: 0.5pt + rgb("{self._rgb_hex(self.card_border)}"), radius: 4pt, inset: 2pt, width: 100%)[\n'
            f"  #grid(columns: (1fr, 2fr), gutter: 2pt,\n" + "\n".join(rows) + "\n  )\n]\n#v(8pt)\n"
        )
        return self

    def add_checklist(self, items: List[Union[str, Tuple[str, bool], List[Any]]]) -> "PDFDocument":
        """Adds an actionable checklist with checkmark status icons."""
        if not items:
            return self
        theme_hex = self._rgb_hex(self.theme_color)
        lines = []
        for item in items:
            if item is None:
                continue
            if isinstance(item, (tuple, list)):
                if not item:
                    continue
                text = item[0]
                checked = bool(item[1]) if len(item) >= 2 else True
            else:
                text, checked = item, True
            if text is None:
                continue
            icon, color = ("✓", theme_hex) if checked else ("○", "#94a3b8")
            lines.append(f'  #grid(columns: (18pt, 1fr), gutter: 6pt, [#text(fill: rgb("{color}"), weight: "bold")[{icon}]], [{_escape_typst(text)}])')
        self._blocks.append("#v(4pt)\n" + "\n".join(lines) + "\n#v(8pt)\n")
        return self

    def add_timeline(self, milestones: List[Dict[str, str]]) -> "PDFDocument":
        """Adds a structured milestone timeline / delivery roadmap block."""
        if not milestones:
            return self
        theme_hex, card_bg, border, bg_hex = (
            self._rgb_hex(self.theme_color),
            self._rgb_hex(self.card_bg),
            self._rgb_hex(self.card_border),
            self._rgb_hex(self.bg_color),
        )
        text_hex = self._rgb_hex(self.text_color)
        date_fill = muted_text_expr(text_hex, bg_hex, 25)
        cards = []
        for m in milestones:
            date = _escape_typst(m.get("date", ""))
            date_markup = f' #text(size: 8.5pt, fill: {date_fill})[({date})]' if date else ""
            cards.append(
                f'rect(width: 100%, fill: rgb("{card_bg}"), stroke: 0.5pt + rgb("{border}"), inset: 10pt, radius: 4pt)[\n'
                f'  #text(weight: "bold", size: 9pt, fill: rgb("{theme_hex}"))[{_escape_typst(m.get("step", ""))}]'
                f'  #strong[{_escape_typst(m.get("title", ""))}]{date_markup} \\\n  #v(2pt)\n  #text(size: 9pt)[{_escape_typst(m.get("desc", ""))}]\n]'
            )
        self._blocks.append("#stack(spacing: 8pt,\n  " + ",\n  ".join(cards) + "\n)\n#v(8pt)\n")
        return self

    def add_code(self, code: str, lang: str = "python") -> "PDFDocument":
        """Adds a syntax-highlighted code snippet preserving relative indentation."""
        code_str = textwrap.dedent(str(code or "")).strip("\n")
        fence = backtick_fence(code_str)
        safe_lang = re.sub(r"[^a-zA-Z0-9_+-]", "", str(lang or ""))
        self._blocks.append(f"{fence}{safe_lang}\n{code_str}\n{fence}\n")
        return self

    def add_figure(self, image_path: Optional[Union[str, os.PathLike]], caption: Optional[str] = None, width: str = "80%") -> "PDFDocument":
        """Embeds an image or vector diagram (PNG, SVG, JPG) with optional caption."""
        if not image_path:
            return self
        norm_path = escape_typst_string(os.fspath(image_path).replace("\\", "/"))
        if caption:
            fig = f'#figure(\n  image("{norm_path}", width: {width}),\n  caption: [{_escape_typst(caption)}]\n)\n'
        else:
            fig = f'#align(center)[#image("{norm_path}", width: {width})]\n'
        self._blocks.append(fig)
        return self

    def add_svg(self, svg_content_or_path: Optional[Union[str, os.PathLike]], caption: Optional[str] = None, width: str = "80%") -> "PDFDocument":
        """Embeds an SVG directly from raw XML string (via inline bytes) or file path."""
        if not svg_content_or_path:
            return self
        if isinstance(svg_content_or_path, os.PathLike):
            return self.add_figure(svg_content_or_path, caption=caption, width=width)
        s = str(svg_content_or_path).strip()
        if not s:
            return self
        if s.startswith("<") or "<svg" in s:
            svg_lit = escape_typst_string(s)
            img_expr = f'image(bytes("{svg_lit}"), format: "svg", width: {width})'
            if caption:
                fig = f'#figure(\n  {img_expr},\n  caption: [{_escape_typst(caption)}]\n)\n'
            else:
                fig = f'#align(center)[#{img_expr}]\n'
            self._blocks.append(fig)
            return self
        return self.add_figure(svg_content_or_path, caption=caption, width=width)

    def add_table(self, headers: List[str], rows: List[List[Any]], align: str = "center") -> "PDFDocument":
        """Adds a clean data table with ragged-row padding and optional header row."""
        hdrs = list(headers or [])
        row_list = [list(r) for r in (rows or [])]
        if not hdrs and not row_list:
            return self
        n_cols = max([len(hdrs), *(len(r) for r in row_list), 1])
        cols_spec = "(" + ", ".join(["1fr"] * n_cols) + ")"
        theme_hex = self._rgb_hex(self.theme_color)
        bg_hex = self._rgb_hex(self.bg_color)
        hdr_fill = accent_tint_expr(theme_hex, bg_hex, dark_mix_pct=24, light_lighten_pct=85)

        cell_rows: List[str] = []
        if hdrs:
            padded_hdrs = hdrs + [""] * (n_cols - len(hdrs))
            cell_rows.append("  " + ", ".join(f"[#strong[{_escape_typst(h)}]]" for h in padded_hdrs) + ",")
            fill_expr = f"(col, row) => if row == 0 {{ {hdr_fill} }} else {{ none }}"
        else:
            fill_expr = "none"
        for r in row_list:
            padded_r = r + [""] * (n_cols - len(r))
            cell_rows.append("  " + ", ".join(f"[{_escape_typst(item)}]" for item in padded_r) + ",")

        self._blocks.append(
            f'#table(\n  columns: {cols_spec},\n  align: {align},\n'
            f'  stroke: 0.5pt + rgb("{self._rgb_hex(self.card_border)}"),\n'
            f"  fill: {fill_expr},\n" + "\n".join(cell_rows) + "\n)\n"
        )
        return self

    def add_data_table(self, data: Union[List[Dict[str, Any]], str], columns: Optional[List[str]] = None, align: str = "center") -> "PDFDocument":
        """Renders a data table directly from a CSV string or list of dictionary records."""
        if isinstance(data, str):
            all_rows = list(csv.reader(io.StringIO(data.strip())))
            return self.add_table(all_rows[0], all_rows[1:], align=align) if all_rows else self
        if isinstance(data, list) and data:
            if columns:
                cols = list(columns)
            else:
                seen: Dict[Any, None] = {}
                for item in data:
                    if isinstance(item, dict):
                        for k in item.keys():
                            seen.setdefault(k, None)
                cols = list(seen.keys())
            return self.add_table(cols, [[item.get(c, "") if isinstance(item, dict) else "" for c in cols] for item in data], align=align)
        return self

    def add_abstract(self, text: str) -> "PDFDocument":
        """Adds a formal academic/executive abstract section."""
        self._blocks.append(
            f'#align(center)[\n  #block(width: 90%, fill: rgb("{self._rgb_hex(self.card_bg)}"), stroke: 0.5pt + rgb("{self._rgb_hex(self.card_border)}"), inset: 14pt, radius: 4pt)[\n'
            f'    #text(weight: "bold", size: 10.5pt)[Abstract] \\\n    #v(4pt)\n'
            f'    #align(left)[#text(size: 9.5pt, style: "italic")[{_escape_typst(text)}]]\n  ]\n]\n#v(10pt)\n'
        )
        return self

    def add_kpi_cards(self, metrics: List[Dict[str, str]]) -> "PDFDocument":
        """Adds executive KPI / metric cards wrapped neatly at up to 4 per row."""
        if not metrics:
            return self
        cols_n = min(4, len(metrics))
        cols_str = ", ".join(["1fr"] * cols_n)
        theme_hex, card_bg, border = self._rgb_hex(self.theme_color), self._rgb_hex(self.card_bg), self._rgb_hex(self.card_border)
        cards = []
        for m in metrics:
            val, lbl, delta = _escape_typst(m.get("value", "")), _escape_typst(m.get("label", "")), _escape_typst(m.get("delta", ""))
            delta_markup = f'\\ #v(2pt) #text(size: 8.5pt, weight: "bold", fill: rgb("{theme_hex}"))[{delta}]' if delta else ""
            cards.append(
                f'rect(width: 100%, fill: rgb("{card_bg}"), stroke: 0.8pt + rgb("{border}"), inset: 10pt, radius: 4pt)[\n'
                f'  #align(center)[\n    #text(size: 18pt, weight: "bold", fill: rgb("{theme_hex}"))[{val}] \\\n'
                f"    #v(2pt)\n    #text(size: 9pt)[{lbl}]{delta_markup}\n  ]\n]"
            )
        self._blocks.append(f"#grid(columns: ({cols_str}), gutter: 10pt,\n  " + ",\n  ".join(cards) + "\n)\n#v(10pt)\n")
        return self

    def add_pagebreak(self) -> "PDFDocument":
        """Inserts an explicit page break."""
        self._blocks.append("#pagebreak()\n")
        return self

    def add_raw(self, typst_markup: str) -> "PDFDocument":
        """Appends arbitrary raw Typst markup."""
        self._blocks.append(f"{typst_markup}\n")
        return self
