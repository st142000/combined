"""Per-element and per-slide dispatch handlers for declarative Skia asset compilation."""

from typing import Any, Callable, Dict, Optional, Tuple

from engine.documents import PDFCarousel, PDFDocument
from engine.graphics import GraphicCanvas
from engine.lottie import (
    LottieProject,
    create_loading_spinner,
    create_pulse_ring_badge,
    create_success_checkmark,
    create_warning_attention,
)
from engine.presentation import SlideDeck
from engine.ui import CodeBlock

__all__ = [
    "LOTTIE_TEMPLATE_FACTORIES",
    "add_carousel_slide",
    "add_document_block",
    "add_graphic_element",
    "add_lottie_layer",
    "add_presentation_slide",
    "apply_graphic_background",
]


def _opt_tuple(mapping: Dict[str, Any], key: str) -> Optional[Tuple[Any, ...]]:
    """Returns a tuple conversion for an optional sequence field when present."""
    return tuple(mapping[key]) if key in mapping else None


def _slide_title(deck: SlideDeck, s: Dict[str, Any], default_sub: str) -> None:
    """Adds a title slide from spec dictionary."""
    deck.add_title_slide(subtitle=s.get("subtitle", default_sub))


def _slide_body(deck: SlideDeck, s: Dict[str, Any], _sub: str) -> None:
    """Adds a standard bullet/math slide from spec dictionary."""
    deck.add_slide(title=s.get("title", ""), bullets=s.get("bullets", []), math=s.get("math"))


def _slide_split(deck: SlideDeck, s: Dict[str, Any], _sub: str) -> None:
    """Adds a split two-column slide from spec dictionary."""
    deck.add_split_slide(
        title=s.get("title", ""), left_bullets=s.get("left_bullets", []), right_figure=s.get("right_figure", "")
    )


def _slide_metrics(deck: SlideDeck, s: Dict[str, Any], _sub: str) -> None:
    """Adds a KPI/metrics card grid slide from spec dictionary."""
    deck.add_metrics_slide(
        title=s.get("title", "Key Metrics"),
        metrics=s.get("metrics", s.get("kpis", [])),
        subtitle=s.get("subtitle"),
    )


def _slide_code(deck: SlideDeck, s: Dict[str, Any], _sub: str) -> None:
    """Adds a syntax-highlighted code slide from spec dictionary."""
    deck.add_code_slide(
        title=s.get("title", "Code"), code=s.get("code", ""), lang=s.get("lang", "python"), bullets=s.get("bullets", [])
    )


def _slide_comparison(deck: SlideDeck, s: Dict[str, Any], _sub: str) -> None:
    """Adds a comparison column slide from spec dictionary."""
    deck.add_comparison_slide(title=s.get("title", "Comparison"), columns=s.get("columns", []))


def _slide_timeline(deck: SlideDeck, s: Dict[str, Any], _sub: str) -> None:
    """Adds a roadmap/timeline slide from spec dictionary."""
    deck.add_timeline_slide(title=s.get("title", "Roadmap"), steps=s.get("steps", s.get("milestones", [])))


def _slide_table(deck: SlideDeck, s: Dict[str, Any], _sub: str) -> None:
    """Adds a data table slide from spec dictionary."""
    deck.add_table_slide(title=s.get("title", "Data Table"), headers=s.get("headers", []), rows=s.get("rows", []))


def _slide_quote(deck: SlideDeck, s: Dict[str, Any], _sub: str) -> None:
    """Adds a pull-quote slide from spec dictionary."""
    deck.add_quote_slide(
        quote=s.get("quote", ""), author=s.get("author", ""), role=s.get("role", ""), title=s.get("title")
    )


def _slide_section(deck: SlideDeck, s: Dict[str, Any], _sub: str) -> None:
    """Adds a numbered section divider slide from spec dictionary."""
    deck.add_section_header_slide(
        number=s.get("number", "01"), title=s.get("title", ""), subtitle=s.get("subtitle", "")
    )


def _slide_process(deck: SlideDeck, s: Dict[str, Any], _sub: str) -> None:
    """Adds a horizontal process flow slide from spec dictionary."""
    deck.add_process_flow_slide(title=s.get("title", "Process Flow"), steps=s.get("steps", []))


def _slide_team(deck: SlideDeck, s: Dict[str, Any], _sub: str) -> None:
    """Adds a team member bio slide from spec dictionary."""
    deck.add_team_slide(title=s.get("title", "Team"), members=s.get("members", []))


def _slide_faq(deck: SlideDeck, s: Dict[str, Any], _sub: str) -> None:
    """Adds a structured Q&A/FAQ slide from spec dictionary."""
    deck.add_faq_slide(title=s.get("title", "FAQ"), items=s.get("items", []))


_PRESENTATION_SLIDE_HANDLERS: Dict[str, Callable[[SlideDeck, Dict[str, Any], str], None]] = {
    "title": _slide_title,
    "slide": _slide_body,
    "split": _slide_split,
    "metrics": _slide_metrics,
    "kpis": _slide_metrics,
    "code": _slide_code,
    "comparison": _slide_comparison,
    "timeline": _slide_timeline,
    "roadmap": _slide_timeline,
    "table": _slide_table,
    "quote": _slide_quote,
    "section": _slide_section,
    "section_header": _slide_section,
    "process": _slide_process,
    "flow": _slide_process,
    "team": _slide_team,
    "faq": _slide_faq,
    "qa": _slide_faq,
}


def add_presentation_slide(deck: SlideDeck, slide_spec: Dict[str, Any], default_subtitle: str) -> None:
    """Dispatches a morphed presentation slide dictionary onto ``deck``."""
    handler = _PRESENTATION_SLIDE_HANDLERS.get(slide_spec.get("type", "slide").lower())
    if handler is not None:
        handler(deck, slide_spec, default_subtitle)


_DOC_BLOCK_HANDLERS: Dict[str, Callable[[PDFDocument, Dict[str, Any]], Any]] = {
    "abstract": lambda doc, b: doc.add_abstract(b.get("text", "")),
    "kpis": lambda doc, b: doc.add_kpi_cards(b.get("metrics", [])),
    "kpi_cards": lambda doc, b: doc.add_kpi_cards(b.get("metrics", [])),
    "metrics": lambda doc, b: doc.add_kpi_cards(b.get("metrics", [])),
    "heading": lambda doc, b: doc.add_heading(b.get("text", ""), level=b.get("level", 1)),
    "header": lambda doc, b: doc.add_heading(b.get("text", ""), level=b.get("level", 1)),
    "paragraph": lambda doc, b: doc.add_paragraph(b.get("text", "")),
    "text": lambda doc, b: doc.add_paragraph(b.get("text", "")),
    "quote": lambda doc, b: doc.add_quote(b.get("quote", ""), author=b.get("author", ""), role=b.get("role", "")),
    "math": lambda doc, b: doc.add_math(b.get("equation", b.get("math", "")), block=b.get("block", True)),
    "code": lambda doc, b: doc.add_code(b.get("code", ""), lang=b.get("lang", "python")),
    "key_value": lambda doc, b: doc.add_key_value_list(b.get("items", {})),
    "specs": lambda doc, b: doc.add_key_value_list(b.get("items", {})),
    "columns": lambda doc, b: doc.add_columns(
        b.get("columns", []), ratios=b.get("ratios"), gutter=b.get("gutter", "14pt")
    ),
    "timeline": lambda doc, b: doc.add_timeline(b.get("milestones", [])),
    "roadmap": lambda doc, b: doc.add_timeline(b.get("milestones", [])),
    "checklist": lambda doc, b: doc.add_checklist(b.get("items", [])),
    "table": lambda doc, b: doc.add_table(b.get("headers", []), b.get("rows", []), align=b.get("align", "center")),
    "data_table": lambda doc, b: doc.add_data_table(b.get("csv", b.get("data", "")), columns=b.get("columns")),
    "callout": lambda doc, b: doc.add_callout(b.get("title", ""), b.get("body", ""), kind=b.get("kind", "info")),
    "pagebreak": lambda doc, _b: doc.add_pagebreak(),
    "page_break": lambda doc, _b: doc.add_pagebreak(),
    "figure": lambda doc, b: doc.add_figure(
        b.get("image_path", ""), caption=b.get("caption"), width=b.get("width", "80%")
    ),
    "image": lambda doc, b: doc.add_figure(
        b.get("image_path", ""), caption=b.get("caption"), width=b.get("width", "80%")
    ),
    "svg": lambda doc, b: doc.add_svg(b.get("svg", ""), caption=b.get("caption"), width=b.get("width", "80%")),
}


def add_document_block(doc: PDFDocument, block: Dict[str, Any]) -> None:
    """Dispatches a single document block spec onto ``doc``."""
    handler = _DOC_BLOCK_HANDLERS.get(block.get("type", "paragraph").lower())
    if handler is not None:
        handler(doc, block)


_CAROUSEL_SLIDE_HANDLERS: Dict[str, Callable[[PDFCarousel, Dict[str, Any]], Any]] = {
    "cover": lambda c, s: c.add_cover_slide(
        headline=s.get("headline", ""),
        subtitle=s.get("subtitle", ""),
        tag=s.get("tag"),
        swipe_hint=s.get("swipe_hint", "Swipe to learn →"),
    ),
    "content": lambda c, s: c.add_content_slide(
        step=s.get("step", ""),
        title=s.get("title", ""),
        points=s.get("points", []),
        takeaway=s.get("takeaway", ""),
        math=s.get("math", ""),
    ),
    "split": lambda c, s: c.add_split_slide(
        step=s.get("step", ""),
        title=s.get("title", ""),
        text=s.get("text", ""),
        image_path=s.get("image_path", ""),
    ),
    "quote": lambda c, s: c.add_quote_slide(
        quote=s.get("quote", ""), author=s.get("author", ""), role=s.get("role", "")
    ),
    "checklist": lambda c, s: c.add_checklist_slide(
        title=s.get("title", ""), items=s.get("items", []), summary=s.get("summary", "")
    ),
    "cta": lambda c, s: c.add_cta_slide(
        headline=s.get("headline", ""),
        subtext=s.get("subtext", ""),
        handle=s.get("handle"),
        button_label=s.get("button_label", "Follow for More"),
        website=s.get("website", ""),
    ),
}


def add_carousel_slide(carousel: PDFCarousel, slide_spec: Dict[str, Any]) -> None:
    """Dispatches a single carousel slide spec onto ``carousel``."""
    handler = _CAROUSEL_SLIDE_HANDLERS.get(slide_spec.get("type", "content").lower())
    if handler is not None:
        handler(carousel, slide_spec)


def apply_graphic_background(canvas: GraphicCanvas, bg: Dict[str, Any]) -> None:
    """Applies gradient/solid background, optional blueprint grid, and radial glow to ``canvas``."""
    bg_type = bg.get("type", "gradient").lower()
    if bg_type == "gradient":
        top = tuple(bg.get("top", [10, 16, 28]))
        bot = tuple(bg.get("bottom", [4, 7, 14]))
        canvas.set_gradient_background(top, bot, direction=bg.get("direction", "diagonal"))
    elif bg_type == "solid":
        canvas.surface.clear(tuple(bg.get("color", [12, 18, 32])))

    grid = bg.get("grid")
    if grid:
        canvas.draw_blueprint_grid(
            micro_step=grid.get("micro", 40),
            major_step=grid.get("major", 160),
            alpha=grid.get("alpha", 0.3),
        )
    glow = bg.get("glow")
    if glow:
        canvas.draw_radial_glow(
            center=tuple(glow.get("center", [canvas.width * 0.75, canvas.height * 0.5])),
            radius=glow.get("radius", 500),
            color=tuple(glow.get("color", [0, 229, 255])),
            alpha=glow.get("alpha", 0.25),
        )


def _graphic_badge(canvas: GraphicCanvas, el: Dict[str, Any]) -> None:
    """Adds a graphic badge pill element."""
    canvas.add_badge(
        text=el.get("text", ""),
        pos=tuple(el.get("pos", [80, 70])),
        font_size=el.get("size", 20),
        text_color=_opt_tuple(el, "text_color"),
        border_color=_opt_tuple(el, "border_color"),
    )


def _graphic_headline(canvas: GraphicCanvas, el: Dict[str, Any]) -> None:
    """Adds a headline/subtitle block to ``canvas``."""
    canvas.add_headline(
        title=el.get("title", ""),
        subtitle=el.get("subtitle"),
        pos=tuple(el.get("pos", [80, 140])),
        size=el.get("size", 56),
        subtitle_size=el.get("subtitle_size", 24),
        color=_opt_tuple(el, "color"),
        subtitle_color=_opt_tuple(el, "subtitle_color"),
    )


def _graphic_formula(canvas: GraphicCanvas, el: Dict[str, Any]) -> None:
    """Adds a math formula overlay to ``canvas``."""
    canvas.add_formula(
        expression=el.get("expression", ""),
        pos=tuple(el.get("pos", [canvas.width / 2.0, canvas.height / 2.0])),
        font_size=el.get("size", 56),
        color=_opt_tuple(el, "color"),
    )


def _graphic_window(canvas: GraphicCanvas, el: Dict[str, Any]) -> None:
    """Adds a macOS code/terminal window frame to ``canvas``."""
    code = el.get("code", "")
    code_surf = None
    if code:
        win_w = float(el.get("rect", [0, 0, 500, 250])[2] - 20)
        code_surf = CodeBlock(code=code, lang=el.get("lang", "python"), window_chrome=False, width=win_w).render_surface()
    canvas.add_macos_window(
        rect=tuple(el.get("rect", [80, 380, 540, 260])),
        title=el.get("title", "terminal — zsh"),
        content_surface=code_surf,
        dark_mode=el.get("dark_mode", True),
    )


def _graphic_stat_card(canvas: GraphicCanvas, el: Dict[str, Any]) -> None:
    """Adds a KPI stat card onto ``canvas``."""
    canvas.add_stat_card(
        pos=tuple(el.get("pos", [680, 380])),
        value=el.get("value", ""),
        label=el.get("label", ""),
        delta=el.get("delta"),
        width=el.get("width", 280),
        height=el.get("height", 140),
        accent_color=_opt_tuple(el, "accent_color"),
    )


def _graphic_arrow(canvas: GraphicCanvas, el: Dict[str, Any]) -> None:
    """Adds a curved pointer arrow onto ``canvas``."""
    canvas.add_curved_arrow(
        start=tuple(el.get("start", [0, 0])),
        end=tuple(el.get("end", [100, 100])),
        control=_opt_tuple(el, "control"),
        color=_opt_tuple(el, "color"),
        width=el.get("width", 6.0),
    )


def _graphic_ring(canvas: GraphicCanvas, el: Dict[str, Any]) -> None:
    """Adds a circular emphasis callout ring onto ``canvas``."""
    canvas.add_emphasis_ring(
        center=tuple(el.get("center", [canvas.width / 2.0, canvas.height / 2.0])),
        radius=el.get("radius", 60),
        color=_opt_tuple(el, "color"),
        stroke_width=el.get("stroke_width", 6.0),
    )


def _graphic_vs_badge(canvas: GraphicCanvas, el: Dict[str, Any]) -> None:
    """Adds a versus comparison circular badge onto ``canvas``."""
    canvas.add_versus_badge(
        center=tuple(el.get("center", [canvas.width / 2.0, canvas.height / 2.0])),
        text=el.get("text", "VS"),
        radius=el.get("radius", 44),
        accent_color=_opt_tuple(el, "accent_color"),
    )


_GRAPHIC_ELEMENT_HANDLERS: Dict[str, Callable[[GraphicCanvas, Dict[str, Any]], None]] = {
    "badge": _graphic_badge,
    "headline": _graphic_headline,
    "formula": _graphic_formula,
    "macos_window": _graphic_window,
    "terminal": _graphic_window,
    "stat_card": _graphic_stat_card,
    "kpi": _graphic_stat_card,
    "curved_arrow": _graphic_arrow,
    "arrow": _graphic_arrow,
    "emphasis_ring": _graphic_ring,
    "ring": _graphic_ring,
    "circle_callout": _graphic_ring,
    "versus_badge": _graphic_vs_badge,
    "vs_badge": _graphic_vs_badge,
}


def add_graphic_element(canvas: GraphicCanvas, element: Dict[str, Any]) -> None:
    """Dispatches a single graphic element spec onto ``canvas``."""
    handler = _GRAPHIC_ELEMENT_HANDLERS.get(element.get("type", "").lower())
    if handler is not None:
        handler(canvas, element)


LOTTIE_TEMPLATE_FACTORIES: Dict[str, Callable[..., LottieProject]] = {
    "success_checkmark": create_success_checkmark,
    "loading_spinner": create_loading_spinner,
    "pulse_ring_badge": create_pulse_ring_badge,
    "warning_attention": create_warning_attention,
}


def _add_lottie_shape(layer: Any, sh: Dict[str, Any]) -> None:
    """Adds a circle, rounded rect, or SVG path shape item onto ``layer``."""
    stype = sh.get("type", "rect").lower()
    fill = _opt_tuple(sh, "fill")
    stroke = _opt_tuple(sh, "stroke")
    sw = sh.get("stroke_width", 2.0)
    if stype == "circle":
        layer.add_circle(radius=sh.get("radius", 50), fill_color=fill, stroke_color=stroke, stroke_width=sw)
    elif stype == "rect":
        layer.add_rect(
            width=sh.get("width", 100), height=sh.get("height", 100),
            roundness=sh.get("roundness", 0.0), fill_color=fill, stroke_color=stroke, stroke_width=sw,
        )
    elif stype == "svg_path":
        layer.add_svg_path(sh.get("path", ""), fill_color=fill, stroke_color=stroke, stroke_width=sw)


def add_lottie_layer(project: LottieProject, layer_spec: Dict[str, Any]) -> None:
    """Creates and configures a Lottie shape layer with shapes and keyframe animators."""
    layer = project.add_shape_layer(layer_spec.get("name", "Layer"))
    if "position" in layer_spec:
        layer.set_position(float(layer_spec["position"][0]), float(layer_spec["position"][1]))
    for sh in layer_spec.get("shapes", []):
        _add_lottie_shape(layer, sh)
    if "trim_path" in layer_spec:
        tp = layer_spec["trim_path"]
        trim = layer.add_trim_path(start=tp.get("start", 0.0), end=tp.get("end", 100.0), offset=tp.get("offset", 0.0))
        if "animate_end" in tp:
            trim.animate_end(tp["animate_end"], ease=tp.get("ease", "easeInOut"))
    if "animate_scale" in layer_spec:
        layer.animate_scale(layer_spec["animate_scale"], ease=layer_spec.get("scale_ease", "easeInOut"))
    if "animate_opacity" in layer_spec:
        layer.animate_opacity(layer_spec["animate_opacity"], ease=layer_spec.get("opacity_ease", "easeInOut"))
