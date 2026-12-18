"""Slide-type PPTX layout formatters extracted from ``SlideDeck.export_pptx``."""

import io
import os
from typing import Any, Callable, Dict, Optional, Tuple

from ._deck_pptx import (
    Inches,
    MSO_SHAPE,
    PP_ALIGN,
    Presentation,
    Pt,
    RGBColor,
    _add_p,
    _render_code_runs,
    _render_math_png_bytes,
    _tint_rgb,
)

__all__ = ["export_deck_to_pptx"]

_DARK_CARD_DEFAULT_CODE_RGB = (230, 237, 243)


def _ctx_colors(deck: Any) -> Dict[str, Any]:
    """Extracts RGBColor palette entries from ``deck``."""
    return {
        "bg": RGBColor(*deck.bg_color),
        "accent": RGBColor(*deck.accent_color),
        "text": RGBColor(*deck.text_color),
        "muted": RGBColor(*deck.muted_color),
    }


def _add_slide_title(slide: Any, deck: Any, c: Dict[str, Any], title: str, height_in: float = 0.9) -> Any:
    """Creates a wrapped top slide title textbox and returns its text_frame."""
    tf = slide.shapes.add_textbox(Inches(1.0), Inches(0.8), Inches(11.333), Inches(height_in)).text_frame
    tf.word_wrap = True
    _add_p(tf, title, deck.font, Pt(32), c["accent"], bold=True, is_first=True)
    return tf


def _measure_picture_px(img_source: Any) -> Optional[Tuple[int, int]]:
    """Returns natural ``(width, height)`` of an image path or byte buffer when available."""
    try:
        from PIL import Image
        if isinstance(img_source, (bytes, bytearray)):
            with Image.open(io.BytesIO(img_source)) as im:
                return im.size
        with Image.open(img_source) as im:
            return im.size
    except Exception:
        return None


def _add_fitted_picture(
    slide: Any,
    img_source: Any,
    left_in: float,
    top_in: float,
    max_w_in: float,
    max_h_in: float,
) -> Any:
    """Places a picture scaled proportionally to stay inside ``max_w_in x max_h_in``."""
    dims = _measure_picture_px(img_source)
    stream = io.BytesIO(img_source) if isinstance(img_source, (bytes, bytearray)) else img_source
    if not dims or dims[0] <= 0 or dims[1] <= 0:
        return slide.shapes.add_picture(stream, Inches(left_in), Inches(top_in), width=Inches(max_w_in))
    aspect = float(dims[0]) / float(dims[1])
    fit_w = max_w_in
    fit_h = fit_w / aspect
    if fit_h > max_h_in:
        fit_h = max_h_in
        fit_w = fit_h * aspect
    offset_x = left_in + max(0.0, (max_w_in - fit_w) * 0.5)
    return slide.shapes.add_picture(stream, Inches(offset_x), Inches(top_in), width=Inches(fit_w), height=Inches(fit_h))


def _pptx_title(deck: Any, slide: Any, s: Dict[str, Any], c: Dict[str, Any]) -> None:
    """Formats a ``title`` slide."""
    tx_box = slide.shapes.add_textbox(Inches(1.2), Inches(1.8), Inches(10.933), Inches(4.5))
    tf = tx_box.text_frame
    tf.word_wrap = True
    tf.margin_left, tf.margin_right, tf.margin_top = Inches(0.2), Inches(0.2), Inches(0.1)
    _add_p(tf, s.get("title", ""), deck.font, Pt(44), c["accent"], bold=True, align=PP_ALIGN.CENTER, space_after=Pt(14), is_first=True)
    if s.get("subtitle"):
        _add_p(tf, s["subtitle"], deck.font, Pt(22), c["muted"], align=PP_ALIGN.CENTER, space_after=Pt(20))
    if s.get("presenter"):
        _add_p(tf, s["presenter"], deck.font, Pt(16), c["text"], align=PP_ALIGN.CENTER)


def _pptx_section(deck: Any, slide: Any, s: Dict[str, Any], c: Dict[str, Any]) -> None:
    """Formats a ``section`` divider slide."""
    badge = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(5.9), Inches(1.8), Inches(1.5), Inches(0.8))
    badge.fill.solid()
    badge.fill.fore_color.rgb = c["accent"]
    badge.line.fill.background()
    _add_p(badge.text_frame, "" if s.get("number") is None else str(s.get("number")), deck.font, Pt(22), c["bg"], bold=True, align=PP_ALIGN.CENTER, is_first=True)

    tf = slide.shapes.add_textbox(Inches(1.5), Inches(2.9), Inches(10.333), Inches(3.2)).text_frame
    tf.word_wrap = True
    _add_p(tf, s.get("title", ""), deck.font, Pt(40), c["accent"], bold=True, align=PP_ALIGN.CENTER, space_after=Pt(12), is_first=True)
    if s.get("subtitle"):
        _add_p(tf, s["subtitle"], deck.font, Pt(20), c["muted"], align=PP_ALIGN.CENTER)


def _pptx_quote(deck: Any, slide: Any, s: Dict[str, Any], c: Dict[str, Any]) -> None:
    """Formats a centered executive ``quote`` slide."""
    card_top, card_h = (Inches(1.9), Inches(4.7)) if s.get("title") else (Inches(1.8), Inches(4.8))
    if s.get("title"):
        _add_slide_title(slide, deck, c, s["title"])
    card = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(1.2), card_top, Inches(10.933), card_h)
    card.fill.solid()
    card.fill.fore_color.rgb = _tint_rgb(deck.bg_color, (12, 16, 24))
    card.line.color.rgb = c["accent"]
    card.line.width = Pt(1.5)
    tf = card.text_frame
    tf.word_wrap = True
    tf.margin_top, tf.margin_left, tf.margin_right = Inches(0.3), Inches(0.6), Inches(0.6)
    _add_p(tf, "“", deck.font, Pt(42), c["accent"], bold=True, align=PP_ALIGN.CENTER, space_after=Pt(4), is_first=True)
    _add_p(tf, s.get("quote", ""), deck.font, Pt(21), c["text"], italic=True, align=PP_ALIGN.CENTER, space_after=Pt(16))
    _add_p(tf, s.get("author", ""), deck.font, Pt(18), c["accent"], bold=True, align=PP_ALIGN.CENTER, space_after=Pt(4))
    if s.get("role"):
        _add_p(tf, s["role"], deck.font, Pt(14), c["muted"], align=PP_ALIGN.CENTER)


def _pptx_content(deck: Any, slide: Any, s: Dict[str, Any], c: Dict[str, Any]) -> None:
    """Formats a standard ``content`` slide with bullets, math PNG, and/or fitted figure."""
    _add_slide_title(slide, deck, c, s.get("title", ""))
    has_math = bool(s.get("math"))
    has_fig = bool(s.get("figure") and os.path.isfile(s["figure"]))
    box_w = Inches(5.6) if has_fig else Inches(11.333)
    box_h = Inches(2.9) if (has_math and has_fig) else (Inches(2.3) if has_math else Inches(4.8))
    tf = slide.shapes.add_textbox(Inches(1.0), Inches(1.8), box_w, box_h).text_frame
    tf.word_wrap = True
    if has_math:
        tf.margin_left, tf.margin_top = Inches(0), Inches(0)

    first = True
    if s.get("body"):
        _add_p(tf, s["body"], deck.font, Pt(19 if has_math else (20 if has_fig else 21)), c["text"], space_after=Pt(8 if has_math else 12), is_first=True)
        first = False
    for b in (b for b in (s.get("bullets") or []) if b is not None):
        _add_p(tf, f"•  {b}", deck.font, Pt(18 if has_math else (19 if has_fig else 21)), c["text"], space_after=Pt(6 if has_math else 12), is_first=first)
        first = False

    if has_math:
        res = _render_math_png_bytes(s["math"], color=deck.accent_color, font_size=46, supersample=3.0)
        if res:
            png_data, mw, mh = res
            aspect = mw / max(1.0, float(mh))
            if has_fig:
                pic_w = min(5.4, min(1.6, max(0.7, 5.0 / aspect)) * aspect)
                slide.shapes.add_picture(io.BytesIO(png_data), Inches(1.0 + (5.6 - pic_w) / 2.0), Inches(4.9), width=Inches(pic_w))
            else:
                pic_w = min(11.0, min(1.8, max(0.8, 10.0 / aspect)) * aspect)
                slide.shapes.add_picture(io.BytesIO(png_data), Inches(1.0 + (11.333 - pic_w) / 2.0), Inches(4.4), width=Inches(pic_w))
    if has_fig:
        _add_fitted_picture(slide, s["figure"], left_in=7.0, top_in=1.8, max_w_in=5.3, max_h_in=4.9)


def _pptx_split(deck: Any, slide: Any, s: Dict[str, Any], c: Dict[str, Any]) -> None:
    """Formats a two-column ``split`` slide with fitted figure and optional caption."""
    _add_slide_title(slide, deck, c, s.get("title", ""))
    tf = slide.shapes.add_textbox(Inches(1.0), Inches(1.8), Inches(5.6), Inches(4.8)).text_frame
    tf.word_wrap = True
    for i, b in enumerate(b for b in (s.get("left_bullets") or []) if b is not None):
        _add_p(tf, f"•  {b}", deck.font, Pt(19), c["text"], space_after=Pt(10), is_first=(i == 0))
    caption = s.get("caption", "")
    fig_path = s.get("right_figure", "")
    if fig_path and os.path.isfile(fig_path):
        _add_fitted_picture(slide, fig_path, left_in=7.0, top_in=1.8, max_w_in=5.3, max_h_in=4.35 if caption else 4.9)
    if caption:
        cap_tf = slide.shapes.add_textbox(Inches(7.0), Inches(6.3), Inches(5.3), Inches(0.5)).text_frame
        cap_tf.word_wrap = True
        _add_p(cap_tf, caption, deck.font, Pt(13), c["muted"], italic=True, align=PP_ALIGN.CENTER, is_first=True)


def _pptx_code(deck: Any, slide: Any, s: Dict[str, Any], c: Dict[str, Any]) -> None:
    """Formats a ``code`` slide with optional top bullets and dark syntax-highlighted card."""
    _add_slide_title(slide, deck, c, s.get("title", ""))
    code_bullets = [b for b in (s.get("bullets") or []) if b is not None]
    has_bullets = bool(code_bullets)
    if has_bullets:
        b_tf = slide.shapes.add_textbox(Inches(1.0), Inches(1.7), Inches(11.333), Inches(1.2)).text_frame
        b_tf.word_wrap, b_tf.margin_top, b_tf.margin_left = True, Inches(0), Inches(0)
        for i, b in enumerate(code_bullets):
            _add_p(b_tf, f"•  {b}", deck.font, Pt(18), c["text"], space_after=Pt(4), is_first=(i == 0))
    card_top, card_h = (Inches(3.0), Inches(3.9)) if has_bullets else (Inches(1.8), Inches(5.0))
    card = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(1.0), card_top, Inches(11.333), card_h)
    card.fill.solid()
    card.fill.fore_color.rgb = RGBColor(16, 20, 30)
    card.line.color.rgb = c["accent"]
    card.line.width = Pt(1.2)
    tf = card.text_frame
    tf.word_wrap, tf.margin_top, tf.margin_left, tf.margin_right = True, Inches(0.25), Inches(0.4), Inches(0.4)
    default_code_col = RGBColor(*_DARK_CARD_DEFAULT_CODE_RGB)
    _render_code_runs(
        tf, s.get("code", ""), s.get("lang", "python"),
        "Fira Code" if deck.font != "JetBrains Mono" else "JetBrains Mono",
        Pt(13.5), default_code_col,
    )


def _pptx_metrics(deck: Any, slide: Any, s: Dict[str, Any], c: Dict[str, Any]) -> None:
    """Formats a KPI ``metrics`` card row slide."""
    t_tf = _add_slide_title(slide, deck, c, s.get("title", ""), height_in=1.1)
    if s.get("subtitle"):
        _add_p(t_tf, s["subtitle"], deck.font, Pt(17), c["muted"])
    metrics = s.get("metrics") or []
    n, gap = max(1, len(metrics)), 0.35
    card_w = (11.333 - (n - 1) * gap) / n
    for i, m in enumerate(metrics):
        card = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(1.0 + i * (card_w + gap)), Inches(2.1), Inches(card_w), Inches(4.4))
        card.fill.solid()
        card.fill.fore_color.rgb = _tint_rgb(deck.bg_color, (15, 18, 25))
        card.line.color.rgb = c["accent"]
        card.line.width = Pt(1.5)
        tf = card.text_frame
        tf.word_wrap, tf.margin_top, tf.margin_left, tf.margin_right = True, Inches(0.3), Inches(0.15), Inches(0.15)
        _add_p(tf, m.get("value", ""), deck.font, Pt(34), c["accent"], bold=True, align=PP_ALIGN.CENTER, space_after=Pt(6), is_first=True)
        _add_p(tf, m.get("label", ""), deck.font, Pt(16), c["text"], align=PP_ALIGN.CENTER, space_after=Pt(10))
        if m.get("delta"):
            _add_p(tf, m["delta"], deck.font, Pt(13), c["accent"], bold=True, align=PP_ALIGN.CENTER)


def _pptx_comparison(deck: Any, slide: Any, s: Dict[str, Any], c: Dict[str, Any]) -> None:
    """Formats a multi-column ``comparison`` card slide."""
    _add_slide_title(slide, deck, c, s.get("title", ""))
    columns = s.get("columns") or []
    n, gap = max(1, len(columns)), 0.35
    col_w = (11.333 - (n - 1) * gap) / n
    for i, col in enumerate(columns):
        card = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(1.0 + i * (col_w + gap)), Inches(1.9), Inches(col_w), Inches(4.8))
        card.fill.solid()
        card.fill.fore_color.rgb = _tint_rgb(deck.bg_color, (10, 14, 20))
        card.line.color.rgb = c["accent"]
        card.line.width = Pt(1.2)
        tf = card.text_frame
        tf.word_wrap, tf.margin_top, tf.margin_left, tf.margin_right = True, Inches(0.25), Inches(0.25), Inches(0.25)
        _add_p(tf, col.get("header", ""), deck.font, Pt(22), c["accent"], bold=True, space_after=Pt(8), is_first=True)
        if col.get("badge"):
            _add_p(tf, f"[{col['badge']}]", deck.font, Pt(13), c["muted"], space_after=Pt(6))
        for pt in (col.get("points") or []):
            if pt is not None:
                _add_p(tf, f"•  {pt}", deck.font, Pt(16), c["text"], space_after=Pt(6))


def _pptx_timeline(deck: Any, slide: Any, s: Dict[str, Any], c: Dict[str, Any]) -> None:
    """Formats a horizontal ``timeline`` or ``process`` milestone slide."""
    _add_slide_title(slide, deck, c, s.get("title", ""))
    steps = s.get("steps") or []
    n, gap = max(1, len(steps)), 0.3
    step_w = (11.333 - (n - 1) * gap) / n
    for i, stp in enumerate(steps):
        left_x = 1.0 + i * (step_w + gap)
        badge = slide.shapes.add_shape(MSO_SHAPE.OVAL, Inches(left_x + (step_w - 0.85) / 2.0), Inches(1.9), Inches(0.85), Inches(0.85))
        badge.fill.solid()
        badge.fill.fore_color.rgb = c["accent"]
        badge.line.fill.background()
        step_val = stp.get("step")
        _add_p(badge.text_frame, str(i + 1 if step_val is None else step_val), deck.font, Pt(18), c["bg"], bold=True, align=PP_ALIGN.CENTER, is_first=True)

        box = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(left_x), Inches(3.0), Inches(step_w), Inches(3.8))
        box.fill.solid()
        box.fill.fore_color.rgb = _tint_rgb(deck.bg_color, (12, 16, 24))
        box.line.color.rgb = c["muted"]
        box.line.width = Pt(1.0)
        tf = box.text_frame
        tf.word_wrap, tf.margin_top, tf.margin_left, tf.margin_right = True, Inches(0.2), Inches(0.15), Inches(0.15)
        _add_p(tf, stp.get("title", ""), deck.font, Pt(18), c["accent"], bold=True, align=PP_ALIGN.CENTER, space_after=Pt(8), is_first=True)
        _add_p(tf, stp.get("desc", ""), deck.font, Pt(14), c["text"], align=PP_ALIGN.CENTER)


def _pptx_team(deck: Any, slide: Any, s: Dict[str, Any], c: Dict[str, Any]) -> None:
    """Formats a ``team`` card grid slide."""
    _add_slide_title(slide, deck, c, s.get("title", ""))
    members = s.get("members") or []
    n, gap = max(1, len(members)), 0.35
    card_w = (11.333 - (n - 1) * gap) / n
    for i, m in enumerate(members):
        card = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(1.0 + i * (card_w + gap)), Inches(1.9), Inches(card_w), Inches(4.8))
        card.fill.solid()
        card.fill.fore_color.rgb = _tint_rgb(deck.bg_color, (12, 16, 24))
        card.line.color.rgb = c["accent"]
        card.line.width = Pt(1.2)
        tf = card.text_frame
        tf.word_wrap, tf.margin_top, tf.margin_left, tf.margin_right = True, Inches(0.3), Inches(0.2), Inches(0.2)
        _add_p(tf, m.get("name", ""), deck.font, Pt(20), c["accent"], bold=True, align=PP_ALIGN.CENTER, space_after=Pt(4), is_first=True)
        _add_p(tf, m.get("role", ""), deck.font, Pt(15), c["muted"], bold=True, align=PP_ALIGN.CENTER, space_after=Pt(8))
        bio = m.get("bio", m.get("desc", ""))
        if bio:
            _add_p(tf, bio, deck.font, Pt(13), c["text"], align=PP_ALIGN.CENTER)


def _pptx_faq(deck: Any, slide: Any, s: Dict[str, Any], c: Dict[str, Any]) -> None:
    """Formats an ``faq`` card list slide sized to remain above the bottom slide edge."""
    _add_slide_title(slide, deck, c, s.get("title", ""))
    items = s.get("items") or []
    n = max(1, len(items))
    gap = 0.25 if n <= 3 else (0.14 if n <= 6 else max(0.05, 0.7 / n))
    card_h = min(2.1, max(0.28, (5.3 - (n - 1) * gap) / n))
    q_pt = 16 if n <= 3 else (14 if n <= 5 else (11 if n <= 7 else 9.5))
    a_pt = 14 if n <= 3 else (12 if n <= 5 else (9.5 if n <= 7 else 8.5))
    m_top = 0.18 if n <= 3 else (0.08 if n <= 6 else 0.02)
    for i, itm in enumerate(items):
        card = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(1.0), Inches(1.9 + i * (card_h + gap)), Inches(11.333), Inches(card_h))
        card.fill.solid()
        card.fill.fore_color.rgb = _tint_rgb(deck.bg_color, (10, 14, 20))
        card.line.color.rgb = c["accent"]
        card.line.width = Pt(1.0)
        tf = card.text_frame
        tf.word_wrap, tf.margin_top, tf.margin_left, tf.margin_right = True, Inches(m_top), Inches(0.3), Inches(0.3)
        _add_p(tf, f"Q:  {itm.get('q') or ''}", deck.font, Pt(q_pt), c["accent"], bold=True, space_after=Pt(2 if n > 3 else 4), is_first=True)
        _add_p(tf, itm.get("a") or "", deck.font, Pt(a_pt), c["text"])


def _pptx_table(deck: Any, slide: Any, s: Dict[str, Any], c: Dict[str, Any]) -> None:
    """Formats a data ``table`` slide with ragged-row padding and optional caption."""
    _add_slide_title(slide, deck, c, s.get("title", ""))
    headers = list(s.get("headers") or [])
    rows = [list(r) for r in (s.get("rows") or [])]
    n_cols = max([len(headers), *(len(r) for r in rows), 1])
    padded_headers = headers + [""] * (n_cols - len(headers))
    caption = s.get("caption", "")
    tbl_h = Inches(4.35 if caption else 4.8)

    tbl = slide.shapes.add_table(len(rows) + 1, n_cols, Inches(1.0), Inches(1.9), Inches(11.333), tbl_h).table
    hdr_col = RGBColor(*(max(0, min(255, int(deck.accent_color[k] * 0.35 + deck.bg_color[k] * 0.65))) for k in range(3)))
    for j, h in enumerate(padded_headers):
        cell = tbl.cell(0, j)
        cell.fill.solid()
        cell.fill.fore_color.rgb = hdr_col
        _add_p(cell.text_frame, "" if h is None else str(h), deck.font, Pt(18), c["accent"], bold=True, is_first=True)
    for i, row in enumerate(rows):
        padded_row = row + [""] * (n_cols - len(row))
        row_col = _tint_rgb(deck.bg_color, (18, 18, 18) if i % 2 == 0 else (8, 8, 8))
        for j, val in enumerate(padded_row):
            cell = tbl.cell(i + 1, j)
            cell.fill.solid()
            cell.fill.fore_color.rgb = row_col
            _add_p(cell.text_frame, "" if val is None else str(val), deck.font, Pt(16), c["text"], is_first=True)
    if caption:
        cap_tf = slide.shapes.add_textbox(Inches(1.0), Inches(6.45), Inches(11.333), Inches(0.45)).text_frame
        cap_tf.word_wrap = True
        _add_p(cap_tf, caption, deck.font, Pt(13), c["muted"], italic=True, align=PP_ALIGN.CENTER, is_first=True)


_PPTX_HANDLERS: Dict[str, Callable[[Any, Any, Dict[str, Any], Dict[str, Any]], None]] = {
    "title": _pptx_title,
    "section": _pptx_section,
    "quote": _pptx_quote,
    "content": _pptx_content,
    "split": _pptx_split,
    "code": _pptx_code,
    "metrics": _pptx_metrics,
    "comparison": _pptx_comparison,
    "timeline": _pptx_timeline,
    "process": _pptx_timeline,
    "team": _pptx_team,
    "faq": _pptx_faq,
    "table": _pptx_table,
}


def export_deck_to_pptx(deck: Any, output_path: Any) -> str:
    """Compiles ``deck`` into a native editable ``.pptx`` presentation at ``output_path``."""
    if Presentation is None:
        raise ImportError("python-pptx is required for PowerPoint export. Install it via: pip install python-pptx")
    out_path = os.fspath(output_path)
    parent = os.path.dirname(os.path.abspath(out_path))
    if parent:
        os.makedirs(parent, exist_ok=True)

    used_template = bool(deck.template and os.path.isfile(deck.template))
    if used_template:
        prs = Presentation(deck.template)
    else:
        prs = Presentation()
        prs.slide_width, prs.slide_height = Inches(13.333), Inches(7.5)

    cols = _ctx_colors(deck)
    blank_layout = prs.slide_layouts[6] if len(prs.slide_layouts) > 6 else prs.slide_layouts[0]
    for s in deck.slides:
        slide = prs.slides.add_slide(blank_layout)
        if not used_template:
            slide.background.fill.solid()
            slide.background.fill.fore_color.rgb = cols["bg"]
        fn = _PPTX_HANDLERS.get(s["type"])
        if fn is not None:
            fn(deck, slide, s, cols)
        if s.get("notes"):
            slide.notes_slide.notes_text_frame.text = s["notes"]

    prs.save(out_path)
    print(f"[+] 16:9 PowerPoint Presentation exported: {out_path} ({len(deck.slides)} slides, {os.path.getsize(out_path) / 1024.0:.1f} KB)")
    return out_path
