"""
Starter Template: Client Whitepaper / Technical Report Generator.
Usage:
    python create_report.py
Outputs:
    client_report.pdf
"""

import os
import sys

# Dynamic root discovery
_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

from engine.documents import PDFDocument


def build_report():
    out_dir = os.path.dirname(os.path.abspath(__file__))
    output_pdf = os.path.join(out_dir, "client_report.pdf")

    # 1. Initialize branded document with theme
    doc = PDFDocument(
        title="Technical Whitepaper & System Architecture",
        subtitle="Commercial Explainer & Computational Specifications",
        author="Studio Engineering Team",
        date="November 2026",
        paper="a4",
        theme="corporate",
        show_page_numbers=True,
        footer_text="Confidential — Prepared for Client Deliverable",
    )

    # 2. Executive Abstract & High-Level KPIs
    doc.add_abstract(
        "This specification report establishes the complete algorithmic, computational, and architectural "
        "framework for high-performance visual asset synthesis. Leveraging Google Skia hardware rasterization "
        "and subpixel typography, all deliverables maintain strict 60 FPS deterministic synchronization."
    )

    doc.add_kpi_cards([
        {"value": "0.4ms", "label": "Draw Latency", "delta": "10x Faster"},
        {"value": "100%", "label": "Permissive License", "delta": "Zero GPL Risk"},
        {"value": "4K 60", "label": "Master Output", "delta": "Retina Ready"},
        {"value": "9 Subsystems", "label": "Deliverable Engine", "delta": "Unified"},
    ])

    # 3. Section 1: Executive Summary & Pull Quote
    doc.add_heading("1. Executive Overview", level=1)
    doc.add_paragraph(
        "Modern creators and enterprise businesses require specialized digital assets tailored for each distinct "
        "distribution channel. Our engine strictly decouples video motion graphics, corporate presentations, "
        "technical whitepapers, social carousels, and vector Lottie animations while sharing unified brand tokens."
    )

    doc.add_quote(
        "Simplicity is prerequisite for reliability. Complex architectures fail at the seams.",
        author="Edsger W. Dijkstra",
        role="Turing Award Laureate"
    )

    # 4. Section 2: Mathematical Formulation
    doc.add_heading("2. Mathematical Formulation", level=1)
    doc.add_paragraph(
        "The underlying animation models adhere strictly to deterministic physics and relativistic invariants:"
    )
    doc.add_math(r"E^2 = (p c)^2 + (m_0 c^2)^2 \implies \gamma = \frac{1}{\sqrt{1 - \frac{v^2}{c^2}}}")

    # 5. Section 3: Technical Specifications (Key-Value Grid)
    doc.add_heading("3. Hardware & Architecture Specifications", level=1)
    doc.add_key_value_list({
        "Rasterization Core": "Google Skia (skia-python) with Direct3D/Metal backend",
        "3D Acceleration": "ModernGL (OpenGL 3.3+ Core Profile) with GLSL shaders",
        "Document Pipeline": "Typst v0.12 native in-memory compiler",
        "Presentation Core": "python-pptx with 3x supersampled Skia math embedding",
        "Vector Lottie Engine": "Bodymovin v5.7.4 & dotLottie ZIP compressed archive",
        "Font System": "Inter, Fira Code, JetBrains Mono (SIL Open Font License)",
    })

    # 6. Section 4: Multi-Column Analysis
    doc.add_heading("4. Delivery Architecture Analysis", level=1)
    doc.add_columns(
        columns=[
            "=== Video & Presentation\nHigh-framerate 4K MP4/ProRes videos for YouTube and executive 16:9 PowerPoint decks for boardroom briefings.",
            "=== Documents & Web\nHigh-DPI PDF whitepapers for technical diligence and sub-50KB vector Lottie animations for mobile app UIs."
        ],
        ratios=["1fr", "1fr"],
        gutter="18pt",
    )

    # 7. Section 5: Roadmap & Milestones
    doc.add_heading("5. Production Timeline", level=1)
    doc.add_timeline([
        {"step": "Milestone 01", "title": "Brand Token Synchronization", "desc": "Palette, typography, and asset ingestion.", "date": "Week 1"},
        {"step": "Milestone 02", "title": "Motion Graphics & Decks", "desc": "Full 4K rendering and editable PowerPoint delivery.", "date": "Week 2"},
        {"step": "Milestone 03", "title": "Whitepapers & Social Carousels", "desc": "Vector PDF publishing and mobile assets.", "date": "Week 3"},
    ])

    # 8. Section 6: Deliverable Checklist
    doc.add_heading("6. Quality Verification Checklist", level=1)
    doc.add_checklist([
        ("Google Skia subpixel antialiasing validated", True),
        ("PowerPoint (.pptx) OpenXML shapes fully editable", True),
        ("Mathematical formulas rendered at 300+ DPI retina crispness", True),
        ("Lottie JSON compressed under 20 KB without raster fallback", True),
        ("Deterministic frame reproduction verified across all threads", True),
    ])

    doc.save(output_pdf)
    print(f"Generated client report at: {output_pdf}")
    return output_pdf


if __name__ == "__main__":
    build_report()
