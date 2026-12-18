"""
Google Skia Document Subsystem — High-Level AI Document & Carousel Factory.
Enables one-line zero-shot synthesis of publication-grade A4/Letter whitepapers
and high-engagement 4:5 social document carousels.
"""

from __future__ import annotations

from typing import Any, Callable, Dict, List, Optional
from engine.core.design_intelligence import synthesize_doc_from_prompt
from engine.documents.carousel import PDFCarousel
from engine.documents.pdf import PDFDocument

__all__ = ["create_carousel", "create_whitepaper"]


def _append_doc_block(doc: PDFDocument, b: Dict[str, Any]) -> None:
    """Appends one structured whitepaper block dict onto ``doc``."""
    btype = (b.get("type") or "paragraph").lower()
    handlers: Dict[str, Callable[[], Any]] = {
        "abstract": lambda: doc.add_abstract(b.get("text") or ""),
        "kpis": lambda: doc.add_kpi_cards(b.get("metrics") or []),
        "kpi_cards": lambda: doc.add_kpi_cards(b.get("metrics") or []),
        "metrics": lambda: doc.add_kpi_cards(b.get("metrics") or []),
        "heading": lambda: doc.add_heading(b.get("text") or "", level=b.get("level") or 1),
        "header": lambda: doc.add_heading(b.get("text") or "", level=b.get("level") or 1),
        "paragraph": lambda: doc.add_paragraph(b.get("text") or ""),
        "text": lambda: doc.add_paragraph(b.get("text") or ""),
        "math": lambda: doc.add_math(b.get("equation") if b.get("equation") is not None else (b.get("math") or ""), block=True if b.get("block") is None else bool(b.get("block"))),
        "code": lambda: doc.add_code(b.get("code") or "", lang=b.get("lang") or "python"),
        "callout": lambda: doc.add_callout(b.get("title") or "", b.get("body") or "", kind=b.get("kind") or "info"),
        "timeline": lambda: doc.add_timeline(b.get("milestones") or b.get("steps") or []),
        "roadmap": lambda: doc.add_timeline(b.get("milestones") or b.get("steps") or []),
        "checklist": lambda: doc.add_checklist(b.get("items") or []),
        "quote": lambda: doc.add_quote(b.get("quote") or "", author=b.get("author") or "", role=b.get("role") or ""),
        "table": lambda: doc.add_table(b.get("headers") or [], b.get("rows") or [], align=b.get("align") or "center"),
        "data_table": lambda: doc.add_data_table(b.get("data") or [], columns=b.get("columns"), align=b.get("align") or "center"),
        "figure": lambda: doc.add_figure(b.get("path") or b.get("image_path"), caption=b.get("caption"), width=b.get("width") or "80%"),
        "image": lambda: doc.add_figure(b.get("path") or b.get("image_path"), caption=b.get("caption"), width=b.get("width") or "80%"),
        "svg": lambda: doc.add_svg(b.get("svg") or b.get("content") or b.get("path"), caption=b.get("caption"), width=b.get("width") or "80%"),
        "key_value": lambda: doc.add_key_value_list(b.get("items") or {}),
        "kv": lambda: doc.add_key_value_list(b.get("items") or {}),
        "columns": lambda: doc.add_columns(
            b.get("columns") or [],
            ratios=b.get("ratios"),
            gutter=b.get("gutter") or "14pt",
            raw=True if b.get("raw") is None else bool(b.get("raw")),
        ),
        "pagebreak": lambda: doc.add_pagebreak(),
        "raw": lambda: doc.add_raw(b.get("typst") or b.get("content") or b.get("markup") or ""),
    }
    fn = handlers.get(btype)
    if fn is not None:
        fn()
    else:
        print(f"[!] Warning: Unrecognized document block type {b.get('type')!r}; falling back to paragraph.")
        fallback = b.get("text") if b.get("text") is not None else b.get("body")
        if fallback:
            doc.add_paragraph(str(fallback))


def create_whitepaper(
    title: str,
    topic: Optional[str] = None,
    subtitle: Optional[str] = None,
    author: str = "Antigravity Research Group",
    theme: str = "corporate",
    paper: str = "a4",
    blocks: Optional[List[Dict[str, Any]]] = None,
    client_palette: Optional[Any] = None,
    font: Optional[str] = None,
    dark_mode: bool = False,
) -> PDFDocument:
    """Synthesizes an executive technical whitepaper compiled via Typst."""
    if blocks is None:
        spec = synthesize_doc_from_prompt(title, topic=topic or "", author=author, theme=theme, paper=paper)
        title_str = spec.get("title") or ("" if title is None else str(title))
        sub_str = subtitle if subtitle is not None else (spec.get("subtitle") or "")
        blocks_list = spec.get("blocks", [])
    else:
        title_str = "" if title is None else str(title)
        sub_str = "" if subtitle is None else str(subtitle)
        blocks_list = blocks

    doc = PDFDocument(
        title=title_str,
        subtitle=sub_str,
        author="" if author is None else str(author),
        paper=paper,
        theme=theme,
        client_palette=client_palette,
        font=font,
        dark_mode=dark_mode,
    )
    for b in blocks_list:
        _append_doc_block(doc, b)
    return doc


def _append_carousel_slide(carousel: PDFCarousel, s: Dict[str, Any], headline: str, subtitle: str) -> None:
    """Appends one structured slide spec dictionary onto ``carousel``."""
    stype = (s.get("type") or "content").lower()
    handlers: Dict[str, Callable[[], Any]] = {
        "cover": lambda: carousel.add_cover_slide(
            headline=s.get("headline") if s.get("headline") is not None else headline,
            subtitle=s.get("subtitle") if s.get("subtitle") is not None else subtitle,
            tag=s.get("tag"),
            swipe_hint=s.get("swipe_hint") if s.get("swipe_hint") is not None else "Swipe to learn →",
        ),
        "content": lambda: carousel.add_content_slide(
            step=s.get("step") or "",
            title=s.get("title") or "",
            points=s.get("points") or [],
            takeaway=s.get("takeaway") or "",
            math=(s.get("math") or "").strip(),
        ),
        "split": lambda: carousel.add_split_slide(
            step=s.get("step") or "",
            title=s.get("title") or "",
            text=s.get("text") or "",
            image_path=s.get("image_path") if s.get("image_path") is not None else (s.get("path") or ""),
        ),
        "checklist": lambda: carousel.add_checklist_slide(
            title=s.get("title") or "",
            items=s.get("items") or [],
            summary=s.get("summary") or "",
        ),
        "quote": lambda: carousel.add_quote_slide(
            quote=s.get("quote") or "",
            author=s.get("author") or "",
            role=s.get("role") or "",
        ),
        "cta": lambda: carousel.add_cta_slide(
            headline=s.get("headline") or "",
            subtext=s.get("subtext") or "",
            handle=s.get("handle"),
            button_label=s.get("button_label") if s.get("button_label") is not None else "Follow for More",
            website=s.get("website") or "",
        ),
    }
    fn = handlers.get(stype)
    if fn is not None:
        fn()
    else:
        print(f"[!] Warning: Unrecognized carousel slide type {s.get('type')!r}; falling back to content slide.")
        carousel.add_content_slide(
            step=s.get("step") or "",
            title=s.get("title") or "",
            points=s.get("points") or ([s["text"]] if s.get("text") else []),
            takeaway=s.get("takeaway") or "",
            math=(s.get("math") or "").strip(),
        )


def _populate_default_carousel(carousel: PDFCarousel, headline: str, subtitle: str) -> None:
    """Populates a turnkey 4-slide structure when no explicit ``slides`` list is supplied."""
    carousel.add_cover_slide(headline=headline, subtitle=subtitle)
    carousel.add_content_slide(
        step="01", title="Deterministic Ingestion",
        points=[
            "Decouple visual intent from low-level graphics commands.",
            "Enforce mathematical invariants at compiler level.",
            "Guarantee zero DPI scaling distortion on any display.",
        ],
        takeaway="Never let imperative code dictate layout bounds.",
    )
    carousel.add_content_slide(
        step="02", title="Vector Mathematical Rigor",
        points=[
            "Equations compiled directly to Bézier vector paths.",
            "Subpixel anti-aliasing on text and shapes.",
            "Sub-150ms compilation without headless browser subprocesses.",
        ],
        takeaway="Subpixel precision everywhere.",
    )
    carousel.add_cta_slide(
        headline="Ready to Build Autonomous Workflows?",
        subtext="Explore the declarative schemas in API_REFERENCE.md",
        button_label="Read Documentation",
    )


def create_carousel(
    brand_tag: str = "ENGINEERING",
    headline: str = "5 Principles of Resilient Systems",
    subtitle: str = "Swipe to explore architectural best practices →",
    author_name: str = "Antigravity AI",
    handle: str = "@antigravity",
    theme: str = "dark",
    preset: str = "linkedin_portrait",
    client_palette: Optional[Any] = None,
    slides: Optional[List[Dict[str, Any]]] = None,
    font: Optional[str] = None,
) -> PDFCarousel:
    """Synthesizes a 4:5 swipeable social document carousel."""
    carousel = PDFCarousel(
        preset=preset,
        theme=theme,
        client_palette=client_palette,
        brand_tag=brand_tag,
        author_name=author_name,
        handle=handle,
        font=font,
    )
    if slides is None:
        _populate_default_carousel(carousel, headline, subtitle)
        return carousel
    for s in slides:
        _append_carousel_slide(carousel, s, headline, subtitle)
    return carousel
