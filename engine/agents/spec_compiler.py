"""
Google Skia Universal Declarative Spec Compiler (`engine.agents.spec_compiler`).
Enables AI agents and automated pipelines to generate any digital deliverable
(PowerPoint .pptx, 16:9 PDF Slides, Typst Whitepapers, LinkedIn Carousels,
YouTube Thumbnails, Channel Banners, and Vector Lottie Animations)
from structured, declarative JSON or YAML specifications without raw Python execution.
"""

import json
import os
import sys
from typing import Any, Callable, Dict, Optional, Tuple, Union

import yaml

from engine.core.design_intelligence import (
    auto_morph_slide,
    synthesize_deck_from_prompt,
    synthesize_doc_from_prompt,
)
from engine.documents import PDFCarousel, PDFDocument
from engine.graphics import GraphicCanvas
from engine.lottie import LottieProject
from engine.presentation import SlideDeck
from ._spec_handlers import (
    LOTTIE_TEMPLATE_FACTORIES,
    add_carousel_slide,
    add_document_block,
    add_graphic_element,
    add_lottie_layer,
    add_presentation_slide,
    apply_graphic_background,
)
from .video_compiler import compile_video_spec

__all__ = [
    "DISPATCHER_MAP",
    "compile_carousel_spec",
    "compile_document_spec",
    "compile_graphic_spec",
    "compile_lottie_spec",
    "compile_presentation_spec",
    "compile_spec",
    "compile_video_spec",
    "detect_deliverable_type",
    "parse_spec_data",
]

_CLI_ERRORS: Tuple[type, ...] = (OSError, ValueError, KeyError, TypeError, RuntimeError, yaml.YAMLError)


def parse_spec_data(spec_source: Union[str, Dict[str, Any]]) -> Dict[str, Any]:
    """Parses a spec input from a dictionary, JSON/YAML file path, or raw JSON/YAML string."""
    if isinstance(spec_source, dict):
        return spec_source
    if isinstance(spec_source, str):
        if os.path.exists(spec_source) and os.path.isfile(spec_source):
            with open(spec_source, "r", encoding="utf-8") as f:
                content = f.read()
            if spec_source.endswith((".yaml", ".yml")):
                return yaml.safe_load(content)
            return json.loads(content)
        clean = spec_source.strip()
        if clean.startswith(("{", "[")):
            return json.loads(clean)
        return yaml.safe_load(clean)
    raise ValueError(f"Unsupported spec source format: {type(spec_source)}")


def compile_presentation_spec(spec: Dict[str, Any], output_path: Optional[str] = None) -> str:
    """Compiles a declarative presentation spec into an editable PowerPoint (.pptx) or 16:9 PDF deck."""
    title = spec.get("title", "Presentation")
    subtitle = spec.get("subtitle", "")
    presenter = spec.get("presenter", "")
    theme = spec.get("theme", "midnight")
    fmt = spec.get("format", "pptx").lower()

    deck = SlideDeck(
        title=title, subtitle=subtitle, presenter=presenter, theme=theme, template=spec.get("template")
    )
    slides = spec.get("slides") or synthesize_deck_from_prompt(title, theme=theme, presenter=presenter).get("slides", [])
    for raw_s in slides:
        add_presentation_slide(deck, auto_morph_slide(raw_s), subtitle)

    if output_path is None:
        clean_title = "".join(c if c.isalnum() or c in ("-", "_") else "_" for c in title.lower().replace(" ", "_"))
        output_path = f"{clean_title}{'.pdf' if fmt == 'pdf' else '.pptx'}"
    if output_path.endswith(".pdf") or fmt == "pdf":
        deck.export_pdf(output_path)
    else:
        deck.export_pptx(output_path)
    return os.path.abspath(output_path)


def compile_document_spec(spec: Dict[str, Any], output_path: Optional[str] = None) -> str:
    """Compiles a structured technical report or whitepaper spec into a vector PDF."""
    title = spec.get("title", "Technical Report")
    author = spec.get("author", "")
    paper = spec.get("paper", "a4")
    theme = spec.get("theme", "corporate")

    doc = PDFDocument(
        title=title,
        subtitle=spec.get("subtitle", ""),
        author=author,
        date=spec.get("date", ""),
        paper=paper,
        theme=theme,
        columns=spec.get("columns", 1),
        show_page_numbers=spec.get("show_page_numbers", True),
        footer_text=spec.get("footer_text"),
    )
    blocks = spec.get("blocks") or synthesize_doc_from_prompt(
        title, author=author, theme=theme, paper=paper
    ).get("blocks", [])
    for block in blocks:
        add_document_block(doc, block)

    if output_path is None:
        clean_title = "".join(c if c.isalnum() or c in ("-", "_") else "_" for c in title.lower().replace(" ", "_"))
        output_path = f"{clean_title}.pdf"
    doc.save(output_path)
    return os.path.abspath(output_path)


def compile_carousel_spec(spec: Dict[str, Any], output_path: Optional[str] = None) -> str:
    """Compiles a multi-page social carousel spec into a LinkedIn PDF or Instagram image sequence."""
    brand_tag = spec.get("brand_tag", "")
    carousel = PDFCarousel(
        preset=spec.get("preset", "linkedin_portrait"),
        theme=spec.get("theme", "dark"),
        author_name=spec.get("author_name", ""),
        handle=spec.get("handle", ""),
        brand_tag=brand_tag,
    )
    for slide in spec.get("slides", []):
        add_carousel_slide(carousel, slide)

    fmt = spec.get("format", "pdf").lower()
    if output_path is None:
        tag_str = brand_tag.lower().replace(" ", "_") if brand_tag else "social"
        output_path = f"{tag_str}_carousel.pdf"
    if fmt in ("images", "png", "pngs"):
        out_dir = output_path if not output_path.endswith(".pdf") else os.path.splitext(output_path)[0]
        paths = carousel.export_images(out_dir, ppi=spec.get("ppi", 72))
        return os.path.abspath(paths[0] if paths else out_dir)
    carousel.save(output_path)
    return os.path.abspath(output_path)


def compile_graphic_spec(spec: Dict[str, Any], output_path: Optional[str] = None) -> str:
    """Compiles a marketing graphic spec into a thumbnail, banner, or social post image."""
    preset = spec.get("preset", "youtube_thumbnail")
    canvas = GraphicCanvas(preset=preset, font=spec.get("font", "Inter"))
    apply_graphic_background(canvas, spec.get("background", {}))
    for element in spec.get("elements", []):
        add_graphic_element(canvas, element)
    if output_path is None:
        output_path = f"{preset}.png"
    canvas.export(output_path)
    return os.path.abspath(output_path)


def compile_lottie_spec(spec: Dict[str, Any], output_path: Optional[str] = None) -> str:
    """Compiles a vector animation spec into a compliant Bodymovin JSON or dotLottie archive."""
    template = spec.get("template", "").lower()
    size = spec.get("size", spec.get("width", 300))
    factory = LOTTIE_TEMPLATE_FACTORIES.get(template)
    if factory is not None:
        project = factory(size=size)
    else:
        project = LottieProject(
            width=spec.get("width", 400),
            height=spec.get("height", 400),
            fps=spec.get("fps", 60),
            duration_frames=spec.get("duration_frames", 60),
            name=spec.get("name", "Animation"),
        )
        for layer_spec in spec.get("layers", []):
            add_lottie_layer(project, layer_spec)

    as_dotlottie = spec.get("dotlottie", False)
    if output_path is None:
        p_name = spec.get("name", template or "animation").lower().replace(" ", "_")
        output_path = f"{p_name}{'.lottie' if as_dotlottie else '.json'}"
    if output_path.endswith(".lottie") or as_dotlottie:
        project.save_dotlottie(output_path)
    else:
        project.save(output_path)
    return os.path.abspath(output_path)


DISPATCHER_MAP: Dict[str, Callable[[Dict[str, Any], Optional[str]], str]] = {
    "presentation": compile_presentation_spec,
    "slides": compile_presentation_spec,
    "deck": compile_presentation_spec,
    "powerpoint": compile_presentation_spec,
    "pptx": compile_presentation_spec,
    "document": compile_document_spec,
    "whitepaper": compile_document_spec,
    "report": compile_document_spec,
    "pdf": compile_document_spec,
    "carousel": compile_carousel_spec,
    "social_carousel": compile_carousel_spec,
    "linkedin": compile_carousel_spec,
    "graphic": compile_graphic_spec,
    "thumbnail": compile_graphic_spec,
    "banner": compile_graphic_spec,
    "social": compile_graphic_spec,
    "lottie": compile_lottie_spec,
    "animation": compile_lottie_spec,
    "micro_animation": compile_lottie_spec,
    "video": compile_video_spec,
    "mp4": compile_video_spec,
    "film": compile_video_spec,
    "reel": compile_video_spec,
    "short": compile_video_spec,
}


def detect_deliverable_type(data: Dict[str, Any]) -> str:
    """Auto-detects the deliverable type from spec keys if omitted."""
    deliv = data.get("deliverable", data.get("type", "")).lower().strip()
    if deliv:
        return deliv
    if "beats" in data:
        return "video"
    if "slides" in data:
        if "preset" in data or "author_name" in data or "handle" in data or "brand_tag" in data:
            return "carousel"
        slides = data.get("slides", [])
        if any(isinstance(s, dict) and s.get("type") in ("cover", "cta") for s in slides):
            return "carousel"
        return "presentation"
    if "blocks" in data:
        return "document"
    if "elements" in data or ("background" in data and "preset" in data):
        return "graphic"
    if "template" in data or "layers" in data:
        return "lottie"
    return "unknown"


def compile_spec(spec_source: Union[str, Dict[str, Any]], output_path: Optional[str] = None) -> str:
    """Routes a declarative spec to the matching deliverable compiler and returns the output path."""
    data = parse_spec_data(spec_source)
    deliverable_type = detect_deliverable_type(data)
    if not deliverable_type or deliverable_type == "unknown":
        raise ValueError(
            "Spec must declare a 'deliverable' field (e.g. 'video', 'presentation', 'document', 'carousel', 'graphic', 'lottie')"
        )
    compiler = DISPATCHER_MAP.get(deliverable_type)
    if not compiler:
        valid_types = ", ".join(sorted(set(DISPATCHER_MAP.keys())))
        raise ValueError(f"Unknown deliverable type '{deliverable_type}'. Supported: {valid_types}")
    return compiler(data, output_path=output_path)


def _run_cli() -> None:
    """CLI entry point for compiling a declarative JSON/YAML spec from the command line."""
    if len(sys.argv) < 2:
        print("Usage: python -m engine.agents.spec_compiler <spec_file.json/.yaml> [-o <output_path>]")
        sys.exit(1)
    spec_file = sys.argv[1]
    out_file = None
    if "-o" in sys.argv:
        idx = sys.argv.index("-o")
        if idx + 1 < len(sys.argv):
            out_file = sys.argv[idx + 1]
    try:
        res = compile_spec(spec_file, output_path=out_file)
        print(f"[✓] Successfully compiled spec into: {res}")
    except _CLI_ERRORS as exc:
        print(f"[!] Compilation failed: {exc}")
        sys.exit(1)


if __name__ == "__main__":
    _run_cli()
