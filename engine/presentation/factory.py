"""
Google Skia Presentation Engine — High-Level AI Deck Factory.
Enables one-line zero-shot presentation synthesis with 60-30-10 palettes,
'No Bullet Wall' content-morphing, and master template inheritance.
"""

from __future__ import annotations

from typing import Any, Callable, Dict, List, Optional
from engine.core.design_intelligence import auto_morph_slide, synthesize_deck_from_prompt
from engine.presentation.deck import SlideDeck

__all__ = ["create_deck"]


def _append_slide_spec(deck: SlideDeck, s: Dict[str, Any], title_str: str, sub_str: str, presenter: str) -> None:
    """Dispatches one normalized slide dictionary onto ``deck``."""
    def _val(key: str, default: Any = "") -> Any:
        v = s.get(key)
        return default if v is None else v

    stype = (_val("type", "slide") or "slide").lower()
    metrics_val = s.get("metrics") if s.get("metrics") is not None else s.get("kpis")
    steps_val = s.get("steps") if s.get("steps") is not None else s.get("milestones")
    handlers: Dict[str, Callable[[], Any]] = {
        "title": lambda: deck.add_title_slide(
            title=_val("title", title_str),
            subtitle=_val("subtitle", sub_str),
            presenter=_val("presenter", presenter),
            notes=s.get("notes"),
        ),
        "slide": lambda: deck.add_slide(title=_val("title", ""), body=_val("body", ""), bullets=_val("bullets", []), math=s.get("math"), figure=s.get("figure"), notes=s.get("notes")),
        "content": lambda: deck.add_slide(title=_val("title", ""), body=_val("body", ""), bullets=_val("bullets", []), math=s.get("math"), figure=s.get("figure"), notes=s.get("notes")),
        "metrics": lambda: deck.add_metrics_slide(title=_val("title", "Key Metrics"), metrics=metrics_val or [], subtitle=s.get("subtitle"), notes=s.get("notes")),
        "kpis": lambda: deck.add_metrics_slide(title=_val("title", "Key Metrics"), metrics=metrics_val or [], subtitle=s.get("subtitle"), notes=s.get("notes")),
        "code": lambda: deck.add_code_slide(title=_val("title", "Code"), code=_val("code", ""), lang=_val("lang", "python"), bullets=_val("bullets", []), notes=s.get("notes")),
        "comparison": lambda: deck.add_comparison_slide(title=_val("title", "Comparison"), columns=_val("columns", []), notes=s.get("notes")),
        "timeline": lambda: deck.add_timeline_slide(title=_val("title", "Roadmap"), steps=steps_val or [], notes=s.get("notes")),
        "roadmap": lambda: deck.add_timeline_slide(title=_val("title", "Roadmap"), steps=steps_val or [], notes=s.get("notes")),
        "process": lambda: deck.add_process_flow_slide(title=_val("title", "Process Flow"), steps=_val("steps", []), notes=s.get("notes")),
        "process_flow": lambda: deck.add_process_flow_slide(title=_val("title", "Process Flow"), steps=_val("steps", []), notes=s.get("notes")),
        "team": lambda: deck.add_team_slide(title=_val("title", "Team"), members=_val("members", []), notes=s.get("notes")),
        "faq": lambda: deck.add_faq_slide(title=_val("title", "Frequently Asked Questions"), items=_val("items", []), notes=s.get("notes")),
        "qa": lambda: deck.add_faq_slide(title=_val("title", "Frequently Asked Questions"), items=_val("items", []), notes=s.get("notes")),
        "quote": lambda: deck.add_quote_slide(quote=_val("quote", ""), author=_val("author", ""), role=_val("role", ""), title=s.get("title"), notes=s.get("notes")),
        "table": lambda: deck.add_table_slide(title=_val("title", "Data Table"), headers=_val("headers", []), rows=_val("rows", []), caption=s.get("caption"), notes=s.get("notes")),
        "section": lambda: deck.add_section_header_slide(number=_val("number", "01"), title=_val("title", ""), subtitle=_val("subtitle", ""), notes=s.get("notes")),
        "section_header": lambda: deck.add_section_header_slide(number=_val("number", "01"), title=_val("title", ""), subtitle=_val("subtitle", ""), notes=s.get("notes")),
        "split": lambda: deck.add_split_slide(title=_val("title", ""), left_bullets=_val("left_bullets", []), right_figure=_val("right_figure", ""), caption=s.get("caption"), notes=s.get("notes")),
    }
    fn = handlers.get(stype)
    if fn is not None:
        fn()
    else:
        print(f"[!] Warning: Unrecognized slide type {s.get('type')!r}; falling back to standard content slide.")
        deck.add_slide(
            title=_val("title", ""),
            body=_val("body", ""),
            bullets=_val("bullets", []),
            math=s.get("math"),
            figure=s.get("figure"),
            notes=s.get("notes"),
        )


def create_deck(
    topic: str,
    subtitle: Optional[str] = None,
    theme: str = "midnight",
    presenter: str = "Antigravity AI Agent",
    audience: str = "Executive Leadership",
    template: Optional[str] = None,
    slides: Optional[List[Dict[str, Any]]] = None,
    auto_morph: bool = True,
    client_palette: Optional[Any] = None,
    font: str = "Inter",
) -> SlideDeck:
    """High-level factory that synthesizes an agency-grade presentation deck."""
    pres_str = "" if presenter is None else str(presenter)
    if slides is None:
        spec = synthesize_deck_from_prompt(topic, theme=theme, presenter=pres_str, audience=audience)
        title_str = spec.get("title") or ("" if topic is None else str(topic))
        sub_str = str(subtitle) if subtitle is not None else (spec.get("subtitle") or "")
        slides_list = spec.get("slides", [])
    else:
        title_str = "" if topic is None else str(topic)
        sub_str = "" if subtitle is None else str(subtitle)
        slides_list = [auto_morph_slide(s) if auto_morph else s for s in slides]

    deck = SlideDeck(
        title=title_str,
        subtitle=sub_str,
        presenter=pres_str,
        theme=theme,
        template=template,
        client_palette=client_palette,
        font=font,
    )
    for s in slides_list:
        _append_slide_spec(deck, s, title_str, sub_str, pres_str)
    return deck
