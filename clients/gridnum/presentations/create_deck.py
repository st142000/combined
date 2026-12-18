"""
Starter Template: Client 16:9 Presentation Deck Generator (PowerPoint .pptx & PDF).
Usage:
    python create_deck.py
Outputs:
    client_presentation.pptx (Native, fully-editable Microsoft PowerPoint)
    client_presentation.pdf  (Typst 16:9 vector presentation slides)
"""

import os
import sys

# Dynamic root discovery
_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

from engine.presentation import SlideDeck


def build_slides():
    out_dir = os.path.dirname(os.path.abspath(__file__))
    output_pptx = os.path.join(out_dir, "client_presentation.pptx")
    output_pdf = os.path.join(out_dir, "client_presentation.pdf")

    deck = SlideDeck(
        title="Commercial Product Launch & Architecture",
        subtitle="Universal Video & Multi-Asset Creation Engine",
        presenter="Studio Production Lead",
        theme="dark",
        font="Inter",
    )

    # 1. High-Impact Title Slide
    deck.add_title_slide(
        title="Commercial Product Launch & Architecture",
        subtitle="Universal Video & Multi-Asset Creation Engine",
        presenter="Studio Production Lead",
        notes="Welcome investors and clients. Emphasize the single-brand unified pipeline.",
    )

    # 2. Section Divider Slide
    deck.add_section_header_slide(
        number="01",
        title="Core Engineering Foundations",
        subtitle="Google Skia CPU Rasterization & ModernGL Shaders",
        notes="Outline our deterministic rendering foundation.",
    )

    # 3. Standard Content Slide with 3x High-DPI Math
    deck.add_slide(
        title="Subpixel Antialiasing & Mathematical Accuracy",
        bullets=[
            "Pure CPU vector rasterization eliminates GPU driver discrepancies on headless servers",
            "Multi-core linear chunk partitioning guarantees true O(N) hardware scaling",
            "Mathematical formulas rendered as vector Bézier curves at publication grade",
        ],
        math=r"E = m c^2 \implies \Delta m = \frac{\Delta E}{c^2}",
        notes="Point out that math formulas scale cleanly without blur on high-DPI conference displays.",
    )

    # 4. Process Workflow Slide
    deck.add_process_flow_slide(
        title="Production Delivery Pipeline",
        steps=[
            {"step": "01", "title": "Scripting", "desc": "Declarative scene & layout specification"},
            {"step": "02", "title": "Visual Director", "desc": "Interactive real-time layout & parameter tuning"},
            {"step": "03", "title": "Multi-Export", "desc": "Automated build of Video, Slides, and Lottie"},
        ],
        notes="Explain how each step flows seamlessly into the next.",
    )

    # 5. High-Impact Metrics & KPI Slide
    deck.add_metrics_slide(
        title="Performance Benchmarks",
        subtitle="Rendering speed, payload efficiency, and multi-core throughput",
        metrics=[
            {"value": "100%", "label": "Permissive License", "delta": "BSD/MIT/Apache"},
            {"value": "12.4x", "label": "Multi-Core Speedup", "delta": "Linear Scaling"},
            {"value": "< 10 KB", "label": "Lottie File Size", "delta": "-92% vs Raster"},
        ],
        notes="Highlight how our Lottie export generates sub-10KB files compared to bloated raster fallbacks.",
    )

    # 6. Syntax-Highlighted Code Slide
    deck.add_code_slide(
        title="Unified Developer Pipeline",
        code=(
            "from engine.presentation import SlideDeck\n\n"
            "deck = SlideDeck(title='Investor Pitch', theme='midnight')\n"
            "deck.add_title_slide('Product Launch')\n"
            "deck.export_pptx('presentation.pptx')\n"
            "deck.export_pdf('presentation.pdf')"
        ),
        bullets=[
            "Native editable shapes, tables, and speaker notes",
            "Automatic dual export: Microsoft PowerPoint (.pptx) and Typst (16:9 PDF)",
        ],
        notes="Walk developers through how simple the programmatic slide API is.",
    )

    # 7. Executive Testimonial / Quote Slide
    deck.add_quote_slide(
        quote="This engine eliminated 90% of our manual design overhead. We script once in Python, and our videos, pitch decks, and app micro-animations are ready simultaneously.",
        author="VP of Creative Engineering",
        role="Enterprise Cloud Media",
        title="Client Testimonial",
        notes="Read quote with emphasis on engineering efficiency.",
    )

    # 8. Team Showcase Slide
    deck.add_team_slide(
        title="Core Engineering Team",
        members=[
            {"name": "Elena Rostova", "role": "Lead Architect", "bio": "Ex-DeepMind, Google Skia rendering"},
            {"name": "Marcus Vance", "role": "Head of Motion", "bio": "Pixar veteran, procedural rigging"},
            {"name": "Aria Chen", "role": "Systems Lead", "bio": "ModernGL PBR shaders & multiprocessing"},
        ],
        notes="Briefly introduce the senior team members.",
    )

    # 9. FAQ / Accordion Slide
    deck.add_faq_slide(
        title="Frequently Asked Questions",
        items=[
            {"q": "Can clients edit the generated PPTX slides in PowerPoint?", "a": "Yes, 100%. All titles, bullet points, cards, and tables are native PowerPoint objects."},
            {"q": "Does the engine require GPU hardware for cloud servers?", "a": "No. The core vector rasterizer runs on 100% CPU multi-processing with zero X11/OpenGL server dependencies."},
            {"q": "Are corporate templates (.potx) supported?", "a": "Yes. Pass template='corporate.pptx' to inherit company master slide layouts and logo lockups."},
        ],
        notes="Address common enterprise objections.",
    )

    # Export both native PowerPoint and Typst 16:9 PDF decks
    deck.export_pptx(output_pptx)
    deck.export_pdf(output_pdf)
    print(f"Generated 16:9 presentation deck:\n - {output_pptx}\n - {output_pdf}")


if __name__ == "__main__":
    build_slides()
