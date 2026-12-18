"""Typst 16:9 presentation slide themes, escaping, and block formatters."""

import os
import re
from typing import Any, Callable, Dict, List, Tuple

from engine.core.font import resolve_font_family_name
from engine.documents._typst_utils import _escape_typst, backtick_fence, escape_typst_string, muted_text_expr
from engine.typesetting._latex_rules import strip_enclosing_dollars
from engine.typesetting.compiler import latex_to_typst

__all__ = [
    "SLIDE_THEMES",
    "_escape_typst",
    "render_deck_typst",
]

SLIDE_THEMES: Dict[str, Dict[str, Tuple[int, int, int]]] = {
    "dark": {"bg_color": (12, 18, 32), "accent_color": (255, 216, 64), "text_color": (255, 255, 255), "muted_color": (140, 170, 210)},
    "midnight": {"bg_color": (10, 15, 28), "accent_color": (0, 229, 255), "text_color": (245, 248, 255), "muted_color": (130, 160, 205)},
    "light": {"bg_color": (252, 253, 255), "accent_color": (18, 95, 215), "text_color": (18, 24, 38), "muted_color": (105, 120, 145)},
    "minimal": {"bg_color": (255, 255, 255), "accent_color": (24, 24, 28), "text_color": (24, 24, 28), "muted_color": (115, 115, 125)},
    "cyberpunk": {"bg_color": (10, 10, 20), "accent_color": (0, 240, 255), "text_color": (255, 255, 255), "muted_color": (255, 0, 128)},
    "executive": {"bg_color": (24, 30, 42), "accent_color": (235, 190, 75), "text_color": (245, 247, 250), "muted_color": (150, 165, 185)},
    "emerald": {"bg_color": (12, 24, 20), "accent_color": (0, 229, 163), "text_color": (250, 255, 252), "muted_color": (125, 175, 155)},
}


def _fmt_title(s: Dict[str, Any], c: Dict[str, str], lines: List[str]) -> None:
    """Appends Typst markup for a ``title`` slide."""
    has_sub = bool(s.get("subtitle"))
    has_pres = bool(s.get("presenter"))
    lines.append("#align(center + horizon)[")
    t_break = " \\" if (has_sub or has_pres) else ""
    lines.append(f'  #text(size: 42pt, weight: "bold", fill: rgb("{c["accent"]}"))[{_escape_typst(s.get("title", ""))}]{t_break}')
    if has_sub:
        sub_break = " \\" if has_pres else ""
        lines.append(f'  #v(10pt)\n  #text(size: 22pt, fill: rgb("{c["muted"]}"))[{_escape_typst(s["subtitle"])}]{sub_break}')
    if has_pres:
        pres_fill = muted_text_expr(c["text"], c["bg"], 30)
        lines.append(f'  #v(16pt)\n  #text(size: 16pt, fill: {pres_fill})[{_escape_typst(s["presenter"])}]')
    lines.append("]\n")


def _fmt_section(s: Dict[str, Any], c: Dict[str, str], lines: List[str]) -> None:
    """Appends Typst markup for a ``section`` divider slide."""
    has_sub = bool(s.get("subtitle"))
    t_break = " \\" if has_sub else ""
    lines.append(
        f'#align(center + horizon)[\n  #rect(inset: (x: 16pt, y: 8pt), radius: 6pt, fill: rgb("{c["accent"]}"))[\n'
        f'    #text(size: 18pt, weight: "bold", fill: rgb("{c["bg"]}"))[{_escape_typst(s.get("number", ""))}]\n  ] \\\n'
        f'  #v(14pt)\n  #text(size: 38pt, weight: "bold", fill: rgb("{c["accent"]}"))[{_escape_typst(s.get("title", ""))}]{t_break}'
    )
    if has_sub:
        lines.append(f'  #v(8pt)\n  #text(size: 20pt, fill: rgb("{c["muted"]}"))[{_escape_typst(s["subtitle"])}]')
    lines.append("]\n")


def _fmt_quote(s: Dict[str, Any], c: Dict[str, str], lines: List[str]) -> None:
    """Appends Typst markup for a centered executive ``quote`` slide."""
    if s.get("title"):
        lines.append(f'#text(size: 28pt, weight: "bold", fill: rgb("{c["accent"]}"))[{_escape_typst(s["title"])}]\n#v(8pt)')
    lines.append(
        f'#align(center + horizon)[\n  #text(size: 48pt, fill: rgb("{c["accent"]}"))["] \\\n  #v(-12pt)\n'
        f'  #text(size: 24pt, style: "italic", fill: rgb("{c["text"]}"))["{_escape_typst(s.get("quote", ""))}"] \\\n  #v(18pt)\n'
        f'  #text(size: 18pt, weight: "bold", fill: rgb("{c["accent"]}"))[{_escape_typst(s.get("author", ""))}]'
    )
    if s.get("role"):
        lines.append(f'  #text(size: 15pt, fill: rgb("{c["muted"]}"))[ — {_escape_typst(s["role"])}]')
    lines.append("]\n")


def _fmt_content(s: Dict[str, Any], c: Dict[str, str], lines: List[str]) -> None:
    """Appends Typst markup for a ``content`` bullet/math/figure slide."""
    lines.append(f'#text(size: 28pt, weight: "bold", fill: rgb("{c["accent"]}"))[{_escape_typst(s.get("title", ""))}]\n#v(14pt)')
    if s.get("body"):
        lines.append(f"{_escape_typst(s['body'])}\n")
    bullets = [b for b in (s.get("bullets") or []) if b is not None]
    if bullets:
        lines.extend(f"- {_escape_typst(b)}" for b in bullets)
        lines.append("")
    has_math = bool(s.get("math"))
    fig_path = str(s.get("figure") or "").strip()
    has_fig = bool(fig_path and os.path.isfile(fig_path))
    if has_math:
        cleaned = strip_enclosing_dollars(str(s["math"]).strip())
        if "\\" in cleaned or re.search(r"[_^]\s*\{", cleaned):
            eq = strip_enclosing_dollars(latex_to_typst(cleaned))
        else:
            eq = cleaned
        if eq:
            lines.append(f"$ {eq} $\n")
    if has_fig:
        safe_path = escape_typst_string(fig_path.replace("\\", "/"))
        fig_h = "36%" if has_math else "50%"
        lines.append(f'#align(center)[#image("{safe_path}", height: {fig_h})]\n')


def _fmt_split(s: Dict[str, Any], c: Dict[str, str], lines: List[str]) -> None:
    """Appends Typst markup for a two-column ``split`` slide."""
    fig_path = str(s.get("right_figure") or "").strip()
    bullet_lines = "\n".join(f"  - {_escape_typst(b)}" for b in (s.get("left_bullets") or []) if b is not None)
    if fig_path and os.path.isfile(fig_path):
        safe_path = escape_typst_string(fig_path.replace("\\", "/"))
        fig_expr = f'#image("{safe_path}", width: 95%, height: 65%, fit: "contain")'
    else:
        fig_expr = f'#rect(width: 95%, height: 55%, radius: 6pt, stroke: 0.8pt + rgb("{c["muted"]}").transparentize(60%))[]'
    cap = _escape_typst(s.get("caption", ""))
    cap_markup = f' \\\n    #v(6pt)\n    #text(size: 13pt, style: "italic", fill: rgb("{c["muted"]}"))[{cap}]' if cap else ""
    lines.append(
        f'#text(size: 28pt, weight: "bold", fill: rgb("{c["accent"]}"))[{_escape_typst(s.get("title", ""))}]\n#v(14pt)\n'
        f"#grid(\n  columns: (1fr, 1fr),\n  gutter: 24pt,\n  [\n{bullet_lines}\n  ],\n"
        f"  align(center + horizon)[{fig_expr}{cap_markup}]\n)\n"
    )


def _fmt_code(s: Dict[str, Any], c: Dict[str, str], lines: List[str]) -> None:
    """Appends Typst markup for a syntax-highlighted ``code`` slide."""
    lines.append(f'#text(size: 28pt, weight: "bold", fill: rgb("{c["accent"]}"))[{_escape_typst(s.get("title", ""))}]\n#v(12pt)')
    code_bullets = [b for b in (s.get("bullets") or []) if b is not None]
    if code_bullets:
        lines.extend(f"- {_escape_typst(b)}" for b in code_bullets)
        lines.append("#v(8pt)")
    code_str = str(s.get("code") or "")
    fence = backtick_fence(code_str)
    safe_lang = re.sub(r"[^a-zA-Z0-9_+-]", "", str(s.get("lang") or ""))
    lines.append(f"{fence}{safe_lang}\n{code_str}\n{fence}\n")


def _fmt_metrics(s: Dict[str, Any], c: Dict[str, str], lines: List[str]) -> None:
    """Appends Typst markup for a KPI ``metrics`` card row."""
    lines.append(f'#text(size: 28pt, weight: "bold", fill: rgb("{c["accent"]}"))[{_escape_typst(s.get("title", ""))}]')
    if s.get("subtitle"):
        lines.append(f'#v(4pt)\n#text(size: 18pt, fill: rgb("{c["muted"]}"))[{_escape_typst(s["subtitle"])}]')
    lines.append("#v(24pt)")
    metrics = s.get("metrics") or []
    cols_str = ", ".join(["1fr"] * max(1, len(metrics)))
    lines.append(f"#grid(columns: ({cols_str}), gutter: 18pt,")
    for m in metrics:
        d = _escape_typst(m.get("delta", ""))
        d_markup = f'\\ #v(6pt) #text(size: 14pt, weight: "bold", fill: rgb("{c["accent"]}"))[{d}]' if d else ""
        lines.append(
            f'  rect(width: 100%, inset: (x: 16pt, y: 20pt), radius: 8pt, fill: rgb("{c["accent"]}").transparentize(90%), '
            f'stroke: 1.5pt + rgb("{c["accent"]}").transparentize(50%))[\n'
            f'    #align(center)[\n      #text(size: 34pt, weight: "bold", fill: rgb("{c["accent"]}"))[{_escape_typst(m.get("value", ""))}] \\\n'
            f'      #v(8pt)\n      #text(size: 16pt, fill: rgb("{c["text"]}"))[{_escape_typst(m.get("label", ""))}]{d_markup}\n    ]\n  ],'
        )
    lines.append(")\n")


def _fmt_comparison(s: Dict[str, Any], c: Dict[str, str], lines: List[str]) -> None:
    """Appends Typst markup for a multi-column ``comparison`` slide."""
    lines.append(f'#text(size: 28pt, weight: "bold", fill: rgb("{c["accent"]}"))[{_escape_typst(s.get("title", ""))}]\n#v(18pt)')
    columns = s.get("columns") or []
    cols_str = ", ".join(["1fr"] * max(1, len(columns)))
    lines.append(f"#grid(columns: ({cols_str}), gutter: 18pt,")
    for col in columns:
        badge = _escape_typst(col.get("badge", ""))
        pts_markup = "\n".join(f"      - {_escape_typst(pt)}" for pt in (col.get("points") or []) if pt is not None)
        badge_m = f' #text(size: 12pt, fill: rgb("{c["accent"]}"))[{badge}]' if badge else ""
        lines.append(
            f'  rect(width: 100%, inset: 16pt, radius: 8pt, fill: rgb("{c["text"]}").transparentize(94%), '
            f'stroke: 1.2pt + rgb("{c["accent"]}").transparentize(60%))[\n'
            f'    #text(size: 22pt, weight: "bold", fill: rgb("{c["accent"]}"))[{_escape_typst(col.get("header", ""))}]{badge_m} \\\n'
            f"    #v(10pt)\n    #align(left)[\n{pts_markup}\n    ]\n  ],"
        )
    lines.append(")\n")


def _fmt_timeline(s: Dict[str, Any], c: Dict[str, str], lines: List[str]) -> None:
    """Appends Typst markup for ``timeline`` and ``process`` step slides."""
    lines.append(f'#text(size: 28pt, weight: "bold", fill: rgb("{c["accent"]}"))[{_escape_typst(s.get("title", ""))}]\n#v(24pt)')
    steps = s.get("steps") or []
    cols_str = ", ".join(["1fr"] * max(1, len(steps)))
    lines.append(f"#grid(columns: ({cols_str}), gutter: 16pt,")
    for i, step in enumerate(steps):
        step_val = step.get("step")
        step_lbl = _escape_typst(i + 1 if step_val is None else step_val)
        lines.append(
            f'  rect(width: 100%, inset: 14pt, radius: 6pt, fill: rgb("{c["text"]}").transparentize(94%), '
            f'stroke: 1pt + rgb("{c["accent"]}").transparentize(70%))[\n'
            f'    #circle(radius: 14pt, fill: rgb("{c["accent"]}"))[#align(center + horizon)[#text(size: 12pt, weight: "bold", fill: rgb("{c["bg"]}"))[{step_lbl}]]] \\\n'
            f'    #v(8pt)\n    #text(size: 18pt, weight: "bold", fill: rgb("{c["accent"]}"))[{_escape_typst(step.get("title", ""))}] \\\n'
            f'    #v(4pt)\n    #text(size: 14pt, fill: rgb("{c["text"]}").transparentize(20%))[{_escape_typst(step.get("desc", ""))}]\n  ],'
        )
    lines.append(")\n")


def _fmt_team(s: Dict[str, Any], c: Dict[str, str], lines: List[str]) -> None:
    """Appends Typst markup for a ``team`` card grid slide."""
    lines.append(f'#text(size: 28pt, weight: "bold", fill: rgb("{c["accent"]}"))[{_escape_typst(s.get("title", ""))}]\n#v(20pt)')
    members = s.get("members") or []
    cols_str = ", ".join(["1fr"] * max(1, len(members)))
    lines.append(f"#grid(columns: ({cols_str}), gutter: 18pt,")
    for m in members:
        bio = _escape_typst(m.get("bio", m.get("desc", "")))
        lines.append(
            f'  rect(width: 100%, inset: 16pt, radius: 8pt, fill: rgb("{c["text"]}").transparentize(94%), '
            f'stroke: 1.2pt + rgb("{c["accent"]}").transparentize(60%))[\n'
            f'    #text(size: 20pt, weight: "bold", fill: rgb("{c["accent"]}"))[{_escape_typst(m.get("name", ""))}] \\\n'
            f'    #v(4pt)\n    #text(size: 14pt, weight: "bold", fill: rgb("{c["muted"]}"))[{_escape_typst(m.get("role", ""))}] \\\n'
            f'    #v(8pt)\n    #text(size: 13pt, fill: rgb("{c["text"]}").transparentize(25%))[{bio}]\n  ],'
        )
    lines.append(")\n")


def _fmt_faq(s: Dict[str, Any], c: Dict[str, str], lines: List[str]) -> None:
    """Appends Typst markup for an ``faq`` question-answer slide."""
    lines.append(f'#text(size: 28pt, weight: "bold", fill: rgb("{c["accent"]}"))[{_escape_typst(s.get("title", ""))}]\n#v(18pt)')
    for item in (s.get("items") or []):
        lines.append(
            f'#rect(width: 100%, inset: 12pt, radius: 6pt, fill: rgb("{c["text"]}").transparentize(95%), '
            f'stroke: 1pt + rgb("{c["accent"]}").transparentize(70%))[\n'
            f'  #text(size: 18pt, weight: "bold", fill: rgb("{c["accent"]}"))[Q: {_escape_typst(item.get("q", ""))}] \\\n'
            f'  #v(4pt)\n  #text(size: 15pt, fill: rgb("{c["text"]}"))[{_escape_typst(item.get("a", ""))}]\n]\n#v(10pt)'
        )


def _fmt_table(s: Dict[str, Any], c: Dict[str, str], lines: List[str]) -> None:
    """Appends Typst markup for a ``table`` data slide (with uniform column padding)."""
    lines.append(f'#text(size: 28pt, weight: "bold", fill: rgb("{c["accent"]}"))[{_escape_typst(s.get("title", ""))}]\n#v(14pt)')
    headers = list(s.get("headers") or [])
    rows = [list(r) for r in (s.get("rows") or [])]
    n_cols = max([len(headers), *(len(r) for r in rows), 1])
    padded_headers = headers + [""] * (n_cols - len(headers))
    cols_str = ", ".join(["1fr"] * n_cols)
    lines.extend([
        "#table(",
        f"  columns: ({cols_str}),",
        f'  stroke: 0.5pt + rgb("{c["muted"]}").transparentize(50%),',
        f'  fill: (col, row) => if row == 0 {{ rgb("{c["accent"]}").transparentize(80%) }} else if calc.even(row) {{ rgb("{c["text"]}").transparentize(96%) }} else {{ none }},',
    ])
    lines.extend(f'  [*#text(fill: rgb("{c["accent"]}"))[{_escape_typst(h)}]*],' for h in padded_headers)
    for r in rows:
        padded_row = r + [""] * (n_cols - len(r))
        lines.extend(f"  [{_escape_typst(cell)}]," for cell in padded_row)
    lines.append(")")
    if s.get("caption"):
        lines.append(f'#v(8pt)\n#align(center)[#text(size: 13pt, style: "italic", fill: rgb("{c["muted"]}"))[{_escape_typst(s["caption"])}]]')
    lines.append("")


_TYPST_HANDLERS: Dict[str, Callable[[Dict[str, Any], Dict[str, str], List[str]], None]] = {
    "title": _fmt_title,
    "section": _fmt_section,
    "quote": _fmt_quote,
    "content": _fmt_content,
    "split": _fmt_split,
    "code": _fmt_code,
    "metrics": _fmt_metrics,
    "comparison": _fmt_comparison,
    "timeline": _fmt_timeline,
    "process": _fmt_timeline,
    "team": _fmt_team,
    "faq": _fmt_faq,
    "table": _fmt_table,
}


def render_deck_typst(deck: Any) -> str:
    """Assembles 16:9 Typst presentation slide markup for ``deck``."""
    cols = {
        "bg": deck._rgb_hex(deck.bg_color),
        "accent": deck._rgb_hex(deck.accent_color),
        "text": deck._rgb_hex(deck.text_color),
        "muted": deck._rgb_hex(deck.muted_color),
    }
    font_family = escape_typst_string(resolve_font_family_name(deck.font))
    lines = [
        f'#set page(paper: "presentation-16-9", margin: (x: 2.2cm, top: 1.8cm, bottom: 1.5cm), fill: rgb("{cols["bg"]}"))',
        f'#set text(font: "{font_family}", fill: rgb("{cols["text"]}"), size: 20pt)',
        "",
    ]
    for i, s in enumerate(deck.slides):
        if i > 0:
            lines.append("#pagebreak()\n")
        fn = _TYPST_HANDLERS.get(s["type"])
        if fn is not None:
            fn(s, cols, lines)
    return "\n".join(lines)
