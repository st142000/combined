"""Curated 60-30-10 color palettes and prompt-to-spec synthesis templates."""

from dataclasses import dataclass
from typing import Any, Dict, Tuple

__all__ = [
    "CURATED_PALETTES",
    "Palette603010",
    "synthesize_deck_from_prompt",
    "synthesize_doc_from_prompt",
    "synthesize_graphic_from_prompt",
]


@dataclass(frozen=True)
class Palette603010:
    """Mathematical color palette adhering to the 60-30-10 design balance rule."""

    name: str
    bg: Tuple[int, int, int]
    surface: Tuple[int, int, int]
    surface_border: Tuple[int, int, int]
    accent: Tuple[int, int, int]
    accent_secondary: Tuple[int, int, int]
    text_primary: Tuple[int, int, int]
    text_muted: Tuple[int, int, int]

    def to_dict(self) -> Dict[str, Any]:
        """Serialize palette colors as JSON-compatible RGB lists."""
        return {
            "name": self.name,
            "bg": list(self.bg),
            "surface": list(self.surface),
            "surface_border": list(self.surface_border),
            "accent": list(self.accent),
            "accent_secondary": list(self.accent_secondary),
            "text_primary": list(self.text_primary),
            "text_muted": list(self.text_muted),
        }


CURATED_PALETTES: Dict[str, Palette603010] = {
    "midnight": Palette603010(
        name="midnight",
        bg=(11, 15, 25),
        surface=(22, 31, 48),
        surface_border=(38, 53, 77),
        accent=(0, 229, 255),
        accent_secondary=(99, 102, 241),
        text_primary=(240, 244, 250),
        text_muted=(140, 160, 186),
    ),
    "aurora": Palette603010(
        name="aurora",
        bg=(10, 20, 18),
        surface=(18, 36, 33),
        surface_border=(30, 61, 56),
        accent=(0, 245, 160),
        accent_secondary=(0, 217, 245),
        text_primary=(240, 250, 247),
        text_muted=(126, 168, 158),
    ),
    "obsidian": Palette603010(
        name="obsidian",
        bg=(13, 12, 20),
        surface=(26, 24, 41),
        surface_border=(47, 43, 74),
        accent=(179, 136, 255),
        accent_secondary=(255, 64, 129),
        text_primary=(245, 243, 255),
        text_muted=(158, 151, 184),
    ),
    "crimson": Palette603010(
        name="crimson",
        bg=(20, 10, 12),
        surface=(36, 18, 23),
        surface_border=(61, 30, 38),
        accent=(255, 82, 82),
        accent_secondary=(255, 167, 38),
        text_primary=(255, 240, 242),
        text_muted=(168, 130, 136),
    ),
    "corporate": Palette603010(
        name="corporate",
        bg=(9, 17, 30),
        surface=(17, 34, 59),
        surface_border=(29, 59, 102),
        accent=(59, 130, 246),
        accent_secondary=(96, 165, 250),
        text_primary=(248, 250, 252),
        text_muted=(148, 163, 184),
    ),
    "minimal_light": Palette603010(
        name="minimal_light",
        bg=(248, 250, 252),
        surface=(255, 255, 255),
        surface_border=(226, 232, 240),
        accent=(2, 132, 199),
        accent_secondary=(37, 99, 235),
        text_primary=(15, 23, 42),
        text_muted=(100, 116, 139),
    ),
}


def _deck_lead_slides(clean_topic: str, presenter: str, audience: str) -> list:
    """Build title, KPI metrics, and core principles slides for a generated deck."""
    return [
        {
            "type": "title",
            "title": clean_topic,
            "subtitle": f"Strategic Technical Overview • {audience}",
            "presenter": presenter,
        },
        {
            "type": "metrics",
            "title": "Key Performance Indicators",
            "subtitle": "Quantified architectural impact and throughput metrics",
            "metrics": [
                {"value": "100%", "label": "Vector Fidelity", "delta": "Zero Blur Artifacts"},
                {"value": "< 0.4ms", "label": "Latency Overhead", "delta": "Hardware Direct Blit"},
                {"value": "10x", "label": "Developer Velocity", "delta": "Autonomous Compilation"},
                {"value": "0 KB", "label": "Subprocess Bloat", "delta": "In-Memory Rust + Skia"},
            ],
        },
        {
            "type": "content",
            "title": "Core Technical Principles",
            "bullets": [
                f"Deterministic state machine modeling applied directly to {clean_topic}.",
                "Full separation of semantic intent, visual styling tokens, and low-level rendering.",
                "Subpixel antialiasing and sub-millisecond execution across all output modalities.",
            ],
            "math": r"\nabla \times \mathbf{E} = -\frac{\partial \mathbf{B}}{\partial t} \quad \implies \quad \mathcal{H} = \sum_i p_i \dot{q}_i - \mathcal{L}",
        },
    ]


def _deck_closing_slides(clean_topic: str, theme: str) -> list:
    """Build code example, roadmap timeline, and FAQ slides for a generated deck."""
    return [
        {
            "type": "code",
            "title": "Declarative Ingestion Pipeline",
            "lang": "python",
            "code": f"# Autonomous synthesis invocation for {clean_topic}\nfrom engine.presentation import create_deck\n\ndeck = create_deck('{clean_topic}', theme='{theme}')\ndeck.export_pptx('deliverable.pptx')\nprint('[+] Deck compiled successfully')",
            "bullets": [
                "Native OpenXML shapes generated without raster screenshot bloat.",
                "Pygments syntax tokenization preserving developer IDE themes.",
            ],
        },
        {
            "type": "timeline",
            "title": "Delivery Roadmap & Milestones",
            "steps": [
                {"step": "01", "title": "Spec Compilation", "desc": "Declarative JSON/YAML parsed and validated."},
                {"step": "02", "title": "Auto-Layout", "desc": "Heuristic morphing converts lists into visual cards."},
                {"step": "03", "title": "Vector Raster", "desc": "Google Skia subpixel typography & 300 DPI math render."},
                {"step": "04", "title": "Dual Export", "desc": "Simultaneous editable PPTX and 16:9 PDF generation."},
            ],
        },
        {
            "type": "faq",
            "title": "Frequently Asked Questions",
            "items": [
                {"q": "Can team members edit these slides in PowerPoint or Google Slides?", "a": "Yes! All titles, cards, bullet points, and code runs are native OpenXML text boxes with zero locked background layers."},
                {"q": "How can corporate brand templates be applied?", "a": "Pass template='client_brand.pptx' to inherit company master layouts, logos, and custom color themes automatically."},
            ],
        },
    ]


def synthesize_deck_from_prompt(
    topic: str,
    theme: str = "midnight",
    presenter: str = "Antigravity AI Agent",
    audience: str = "Executive & Engineering Leadership",
) -> Dict[str, Any]:
    """Synthesize a 6-slide presentation specification from a topic prompt."""
    clean_topic = topic.strip()
    return {
        "deliverable": "presentation",
        "title": clean_topic,
        "subtitle": f"Architecture, Benchmarks & Strategic Execution for {audience}",
        "presenter": presenter,
        "theme": theme,
        "format": "pptx",
        "slides": _deck_lead_slides(clean_topic, presenter, audience) + _deck_closing_slides(clean_topic, theme),
    }


def _doc_blocks(clean_title: str, topic_desc: str, paper: str, theme: str) -> list:
    """Build structured content blocks for a generated whitepaper specification."""
    return [
        {"type": "abstract", "text": f"This specification formalizes the architectural foundations of {topic_desc}. By embedding a Rust-native Typst compiler in-process with Google Skia subpixel rendering, the system achieves publication-grade vector PDF synthesis with sub-second compile times and deterministic typographical precision."},
        {"type": "kpis", "metrics": [
            {"value": "100%", "label": "Vector Fidelity", "delta": "Zero DPI Scaling Artifacts"},
            {"value": "< 120ms", "label": "Compile Latency", "delta": "In-Memory Rust Engine"},
            {"value": "100%", "label": "Permissive Core", "delta": "BSD/MIT/Apache Licenses"},
            {"value": "0 KB", "label": "Subprocess Overhead", "delta": "Embedded C Extensions"},
        ]},
        {"type": "heading", "level": 1, "text": "1. Mathematical Rigor & Invariant Modeling"},
        {"type": "paragraph", "text": f"High-fidelity technical documentation requires mathematical precision. Equations governing {topic_desc} are represented via native AST vector curves, guaranteeing flawless reproduction on 4K/8K displays and print media without pixelation."},
        {"type": "math", "equation": r"E^2 = (m_0 c^2)^2 + (p c)^2 \quad \implies \quad \min_G \max_D V(D, G) = \mathbb{E}_{x}[\log D(x)] + \mathbb{E}_{z}[\log(1 - D(G(z)))]", "block": True},
        {"type": "heading", "level": 1, "text": "2. Production Implementation"},
        {"type": "code", "lang": "python", "code": f"# Automated Document Compilation Pipeline\nfrom engine.documents import PDFDocument\n\ndoc = PDFDocument(title='{clean_title}', paper='{paper}', theme='{theme}')\ndoc.add_heading('Executive Summary', level=1)\ndoc.save('whitepaper.pdf')"},
        {"type": "callout", "title": "Deterministic Compilation Guarantee", "body": "The in-memory compiler eliminates headless browser subprocesses (Puppeteer, Playwright) and gigabyte-sized LaTeX distributions, yielding a self-contained runtime with zero external system dependencies.", "kind": "success"},
    ]


def synthesize_doc_from_prompt(
    title: str,
    topic: str = "",
    author: str = "Antigravity Research Group",
    theme: str = "corporate",
    paper: str = "a4",
) -> Dict[str, Any]:
    """Synthesize a publication-grade technical whitepaper specification."""
    clean_title = title.strip()
    topic_desc = topic.strip() or clean_title
    return {
        "deliverable": "document",
        "title": clean_title,
        "subtitle": "Autonomous Vector PDF Synthesis with Mathematical Rigor",
        "author": author,
        "date": "2026 Production Specification",
        "paper": paper,
        "theme": theme,
        "columns": 1,
        "show_page_numbers": True,
        "blocks": _doc_blocks(clean_title, topic_desc, paper, theme),
    }


def synthesize_graphic_from_prompt(
    headline: str,
    subtitle: str = "",
    badge: str = "ENGINE 2026",
    preset: str = "youtube_thumbnail",
) -> Dict[str, Any]:
    """Synthesize a high-CTR marketing graphic or thumbnail specification."""
    clean_head = headline.strip().upper()
    clean_sub = subtitle.strip() or "Autonomous High-Fidelity Synthesis"
    return {
        "deliverable": "graphic",
        "preset": preset,
        "font": "Inter",
        "background": {
            "type": "gradient",
            "top": [11, 15, 25],
            "bottom": [4, 7, 14],
            "direction": "diagonal",
            "grid": {"micro": 40, "major": 160, "alpha": 0.25},
            "glow": {"center": [960, 360], "radius": 520, "color": [0, 229, 255], "alpha": 0.28},
        },
        "elements": [
            {"type": "badge", "text": badge.upper(), "pos": [80, 80], "size": 22, "text_color": [0, 229, 255], "border_color": [0, 229, 255]},
            {"type": "headline", "title": clean_head, "subtitle": clean_sub, "pos": [80, 160], "size": 58, "subtitle_size": 26},
            {"type": "macos_window", "title": "synthesis — terminal", "rect": [80, 380, 560, 260], "lang": "python", "code": f"# High-CTR Graphic Generator\nfrom engine.graphics import GraphicCanvas\n\ncanvas = GraphicCanvas(preset='{preset}')\ncanvas.add_headline('{clean_head}')\ncanvas.export('thumbnail.png')"},
            {"type": "stat_card", "pos": [680, 380], "value": "10x", "label": "Render Speedup", "delta": "vs Headless Chrome Renders", "width": 360, "height": 160, "accent_color": [0, 229, 255]},
        ],
    }
