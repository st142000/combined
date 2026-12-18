"""Slide Typst markup generators and escaping utilities for ``PDFCarousel``."""

import os
from typing import Any, Callable, Dict, List

from engine.core.font import resolve_font_family_name
from ._typst_utils import (
    _escape_typst,
    accent_tint_expr,
    escape_typst_string,
    muted_text_expr,
    normalize_math_source,
)

__all__ = [
    "_escape_typst",
    "render_carousel_document",
]


def _slide_header_markup(carousel: Any, idx: int, total_slides: int, cols: Dict[str, str]) -> str:
    """Builds the top author pill and fractional progress bar for carousel page ``idx``."""
    accent_hex, bg_hex, text_hex, card_bg, border_hex = (
        cols["accent"], cols["bg"], cols["text"], cols["card_bg"], cols["border"]
    )
    progress_pct = int((idx / max(1, total_slides)) * 100)
    author_pill = ""
    if carousel.author_name and carousel.handle:
        author_pill = (
            f'#text(size: 18pt, weight: "bold")[{_escape_typst(carousel.author_name)}] '
            f'#text(size: 16pt, fill: rgb("{accent_hex}"))[{_escape_typst(carousel.handle)}]'
        )
    elif carousel.author_name:
        author_pill = f'#text(size: 18pt, weight: "bold")[{_escape_typst(carousel.author_name)}]'
    elif carousel.handle:
        author_pill = f'#text(size: 16pt, fill: rgb("{accent_hex}"))[{_escape_typst(carousel.handle)}]'

    muted_ctr = muted_text_expr(text_hex, bg_hex, 30)
    return (
        f"#grid(columns: (1fr, auto), align: (left + horizon, right + horizon),\n"
        f"  [{author_pill}],\n"
        f'  [#box(stroke: 1pt + rgb("{border_hex}"), fill: rgb("{card_bg}"), inset: (x: 14pt, y: 8pt), radius: 20pt)[\n'
        f'     #text(size: 16pt, weight: "bold", fill: rgb("{accent_hex}"))[{idx:02d}] '
        f'#text(size: 14pt, fill: {muted_ctr})[/{total_slides:02d}]\n'
        f"   ]]\n"
        f")\n#v(14pt)\n"
        f'#block(width: 100%, height: 4pt, fill: rgb("{card_bg}"), radius: 2pt, inset: 0pt, clip: true)[\n'
        f'  #place(top + left)[#rect(width: {progress_pct}%, height: 4pt, fill: rgb("{accent_hex}"), radius: 2pt, inset: 0pt)]\n'
        f"]\n#v(35pt)\n"
    )


def _format_cover_slide(slide: Dict[str, Any], cols: Dict[str, str]) -> str:
    """Formats Typst markup for a ``cover`` slide."""
    accent_hex, bg_hex, text_hex, card_bg = cols["accent"], cols["bg"], cols["text"], cols["card_bg"]
    raw_tag = slide["tag"] if "tag" in slide else "GUIDE"
    tag = _escape_typst("" if raw_tag is None else raw_tag)
    headline = _escape_typst(slide.get("headline", ""))
    subtitle = _escape_typst(slide.get("subtitle", ""))
    raw_swipe = slide["swipe_hint"] if "swipe_hint" in slide else "Swipe →"
    swipe = _escape_typst("" if raw_swipe is None else raw_swipe)
    tag_fill = accent_tint_expr(accent_hex, bg_hex, dark_mix_pct=22, light_lighten_pct=78)
    sub_fill = muted_text_expr(text_hex, bg_hex, 25)
    parts = ["#v(40pt)"]
    if tag:
        parts.append(
            f'#box(fill: {tag_fill}, stroke: 1.5pt + rgb("{accent_hex}"), inset: (x: 18pt, y: 10pt), radius: 6pt)[\n'
            f'  #text(size: 18pt, weight: "bold", fill: rgb("{accent_hex}"))[{tag}]\n]\n#v(30pt)'
        )
    parts.append(f'#text(size: 54pt, weight: "bold", fill: rgb("{text_hex}"))[{headline}]\n')
    if subtitle:
        parts.append(f'#v(24pt)\n#text(size: 26pt, fill: {sub_fill})[{subtitle}]\n')
    if swipe:
        parts.append(
            f'#v(1fr)\n#align(right)[\n  #box(fill: rgb("{card_bg}"), stroke: 1.5pt + rgb("{accent_hex}"), inset: (x: 24pt, y: 14pt), radius: 30pt)[\n'
            f'    #text(size: 20pt, weight: "bold", fill: rgb("{accent_hex}"))[{swipe}]\n  ]\n]\n'
        )
    return "\n".join(parts)


def _format_content_slide(slide: Dict[str, Any], cols: Dict[str, str]) -> str:
    """Formats Typst markup for a bulleted ``content`` slide."""
    accent_hex, bg_hex, text_hex, card_bg, border_hex = (
        cols["accent"], cols["bg"], cols["text"], cols["card_bg"], cols["border"]
    )
    step = _escape_typst(slide.get("step", ""))
    title = _escape_typst(slide.get("title", ""))
    header_parts = []
    if step:
        header_parts.append(f'#box(fill: rgb("{accent_hex}"), inset: (x: 14pt, y: 6pt), radius: 4pt)[#text(size: 16pt, weight: "bold", fill: rgb("{bg_hex}"))[{step}]]\n#v(14pt)')
    header_parts.append(f'#text(size: 42pt, weight: "bold", fill: rgb("{text_hex}"))[{title}]\n#v(28pt)\n')
    parts = ["\n".join(header_parts)]

    for pt in (slide.get("points") or []):
        if pt is None:
            continue
        parts.append(
            f'#rect(width: 100%, fill: rgb("{card_bg}"), stroke: 1pt + rgb("{border_hex}"), inset: 20pt, radius: 10pt)[\n'
            f"  #grid(columns: (32pt, 1fr), gutter: 12pt, align: (center + horizon, left + horizon),\n"
            f'    [#text(size: 22pt, fill: rgb("{accent_hex}"))[•]],\n'
            f'    [#text(size: 22pt, fill: rgb("{text_hex}"))[{_escape_typst(pt)}]]\n  )\n]\n#v(12pt)\n'
        )
    eq = normalize_math_source(slide.get("math") or "")
    if eq:
        parts.append(f'#v(8pt)\n#align(center)[#box(fill: rgb("{card_bg}"), stroke: 1pt + rgb("{accent_hex}"), inset: 18pt, radius: 8pt)[#text(size: 28pt)[$ {eq} $]]]\n')
    takeaway = slide.get("takeaway", "")
    if takeaway:
        tk_fill = accent_tint_expr(accent_hex, bg_hex, dark_mix_pct=20, light_lighten_pct=82)
        parts.append(
            f'#v(1fr)\n#rect(width: 100%, fill: {tk_fill}, stroke: (left: 6pt + rgb("{accent_hex}")), inset: 18pt, radius: (right: 8pt))[\n'
            f'  #text(size: 20pt, weight: "bold", fill: rgb("{accent_hex}"))[KEY TAKEAWAY] \\\n  #v(4pt)\n'
            f'  #text(size: 20pt, fill: rgb("{text_hex}"))[{_escape_typst(takeaway)}]\n]\n'
        )
    return "\n".join(parts)


def _format_split_slide(slide: Dict[str, Any], cols: Dict[str, str]) -> str:
    """Formats Typst markup for a ``split`` explanation/figure slide."""
    accent_hex, bg_hex, text_hex, card_bg, border_hex = (
        cols["accent"], cols["bg"], cols["text"], cols["card_bg"], cols["border"]
    )
    step = _escape_typst(slide.get("step", ""))
    title = _escape_typst(slide.get("title", ""))
    text = _escape_typst(slide.get("text", ""))
    raw_img = slide.get("image_path")
    img = os.fspath(raw_img).replace("\\", "/") if raw_img else ""
    parts = []
    if step:
        parts.append(f'#box(fill: rgb("{accent_hex}"), inset: (x: 14pt, y: 6pt), radius: 4pt)[#text(size: 16pt, weight: "bold", fill: rgb("{bg_hex}"))[{step}]]\n#v(14pt)')
    parts.append(f'#text(size: 40pt, weight: "bold", fill: rgb("{text_hex}"))[{title}]\n#v(24pt)\n')
    if text:
        parts.append(
            f'#rect(width: 100%, fill: rgb("{card_bg}"), stroke: 1pt + rgb("{border_hex}"), inset: 22pt, radius: 10pt)[\n'
            f'  #text(size: 22pt, fill: rgb("{text_hex}"))[{text}]\n]\n'
        )
    if img and os.path.isfile(img):
        prefix_gap = "#v(20pt)\n" if text else ""
        parts.append(f'{prefix_gap}#align(center)[#image("{escape_typst_string(img)}", width: 90%, height: 48%, fit: "contain")]\n')
    return "\n".join(parts)


def _format_quote_slide(slide: Dict[str, Any], cols: Dict[str, str]) -> str:
    """Formats Typst markup for a ``quote`` slide."""
    accent_hex, bg_hex, text_hex, card_bg = cols["accent"], cols["bg"], cols["text"], cols["card_bg"]
    q_esc, author, role = _escape_typst(slide.get("quote", "")), _escape_typst(slide.get("author", "")), _escape_typst(slide.get("role", ""))
    role_fill = muted_text_expr(text_hex, bg_hex, 30)
    attr_lines: List[str] = []
    if author:
        attr_lines.append(f'  #text(size: 24pt, weight: "bold", fill: rgb("{accent_hex}"))[— {author}]')
    if role:
        attr_lines.append(f'  #text(size: 20pt, fill: {role_fill})[{role}]')
    attr_block = (" \\\n  #v(20pt)\n" + " \\\n  #v(6pt)\n".join(attr_lines)) if attr_lines else ""
    return (
        f'#v(1fr)\n#rect(width: 100%, fill: rgb("{card_bg}"), stroke: (left: 8pt + rgb("{accent_hex}")), inset: 32pt, radius: (right: 12pt))[\n'
        f'  #text(size: 36pt, style: "italic", fill: rgb("{text_hex}"))[“{q_esc}”]{attr_block}\n]\n#v(1fr)\n'
    )


def _format_checklist_slide(slide: Dict[str, Any], cols: Dict[str, str]) -> str:
    """Formats Typst markup for a ``checklist`` slide."""
    accent_hex, text_hex, card_bg, border_hex = cols["accent"], cols["text"], cols["card_bg"], cols["border"]
    parts = [f'#text(size: 42pt, weight: "bold", fill: rgb("{text_hex}"))[{_escape_typst(slide.get("title", ""))}]\n#v(28pt)\n']
    for it in (slide.get("items") or []):
        if it is None:
            continue
        if isinstance(it, (tuple, list)):
            if not it:
                continue
            t = it[0]
            checked = bool(it[1]) if len(it) >= 2 else True
        else:
            t, checked = it, True
        if t is None:
            continue
        icon, icon_color = ("✓", accent_hex) if checked else ("○", "#94a3b8")
        parts.append(
            f'#rect(width: 100%, fill: rgb("{card_bg}"), stroke: 1pt + rgb("{border_hex}"), inset: 18pt, radius: 8pt)[\n'
            f"  #grid(columns: (36pt, 1fr), gutter: 12pt, align: (center + horizon, left + horizon),\n"
            f'    [#text(size: 26pt, weight: "bold", fill: rgb("{icon_color}"))[{icon}]],\n'
            f'    [#text(size: 22pt, fill: rgb("{text_hex}"))[{_escape_typst(t)}]]\n  )\n]\n#v(10pt)\n'
        )
    summary = _escape_typst(slide.get("summary", ""))
    if summary:
        parts.append(f'#v(16pt)\n#align(center)[#text(size: 20pt, style: "italic", fill: rgb("{accent_hex}"))[{summary}]]\n')
    return "\n".join(parts)


def _format_cta_slide(slide: Dict[str, Any], cols: Dict[str, str]) -> str:
    """Formats Typst markup for a final ``cta`` conversion slide."""
    accent_hex, bg_hex, text_hex = cols["accent"], cols["bg"], cols["text"]
    headline, subtext = _escape_typst(slide.get("headline", "")), _escape_typst(slide.get("subtext", ""))
    handle = _escape_typst(slide.get("handle", ""))
    raw_btn = slide["button_label"] if "button_label" in slide else "Follow for More"
    btn = _escape_typst("" if raw_btn is None else raw_btn)
    website = _escape_typst(slide.get("website", ""))
    sub_fill = muted_text_expr(text_hex, bg_hex, 25)
    web_fill = muted_text_expr(text_hex, bg_hex, 35)

    inner_blocks: List[str] = [f'  #text(size: 48pt, weight: "bold", fill: rgb("{text_hex}"))[{headline}]']
    if subtext:
        inner_blocks.append(f'  #v(16pt)\n  #text(size: 24pt, fill: {sub_fill})[{subtext}]')
    if btn:
        top_gap = "#v(40pt)" if subtext else "#v(28pt)"
        inner_blocks.append(
            f'  {top_gap}\n  #box(fill: rgb("{accent_hex}"), inset: (x: 40pt, y: 22pt), radius: 36pt)[\n'
            f'    #text(size: 26pt, weight: "bold", fill: rgb("{bg_hex}"))[{btn}]\n  ]'
        )
    if handle:
        inner_blocks.append(f'  #v(24pt)\n  #text(size: 24pt, weight: "bold", fill: rgb("{accent_hex}"))[{handle}]')
    if website:
        inner_blocks.append(f'  #v(8pt)\n  #text(size: 18pt, fill: {web_fill})[{website}]')

    joined = " \\\n".join(inner_blocks)
    return f"#v(1fr)\n#align(center)[\n{joined}\n]\n#v(1fr)\n"


_SLIDE_FORMATTERS: Dict[str, Callable[[Dict[str, Any], Dict[str, str]], str]] = {
    "cover": _format_cover_slide,
    "content": _format_content_slide,
    "split": _format_split_slide,
    "quote": _format_quote_slide,
    "checklist": _format_checklist_slide,
    "cta": _format_cta_slide,
}


def render_carousel_document(carousel: Any) -> str:
    """Renders the complete multi-page Typst document string for ``carousel``."""
    cols = {
        "accent": carousel._rgb_hex(carousel.accent_color),
        "bg": carousel._rgb_hex(carousel.bg_color),
        "text": carousel._rgb_hex(carousel.text_color),
        "card_bg": carousel._rgb_hex(carousel.card_bg),
        "border": carousel._rgb_hex(carousel.card_border),
    }
    font_family = escape_typst_string(resolve_font_family_name(carousel.font))
    doc_header = [
        f'#set page(width: {carousel.width}pt, height: {carousel.height}pt, margin: (x: 70pt, top: 75pt, bottom: 65pt), fill: rgb("{cols["bg"]}"))',
        f'#set text(font: "{font_family}", fill: rgb("{cols["text"]}"))',
        "",
    ]
    total = len(carousel.slides)
    pages: List[str] = []
    for idx, slide in enumerate(carousel.slides, 1):
        stype = (slide.get("type") or "content").lower()
        fmt = _SLIDE_FORMATTERS.get(stype, _format_content_slide)
        pages.append(_slide_header_markup(carousel, idx, total, cols) + fmt(slide, cols))
    return "\n".join(doc_header) + "\n#pagebreak()\n".join(pages)
