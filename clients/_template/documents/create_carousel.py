"""
Starter Template: LinkedIn & Instagram Social Document Carousel Generator.
Usage:
    python create_carousel.py
Outputs:
    client_carousel.pdf  (Ready to drag & drop into LinkedIn document posts)
"""

import os
import sys

# Dynamic root discovery
_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

from engine.documents import PDFCarousel


def build_carousel():
    out_dir = os.path.dirname(os.path.abspath(__file__))
    output_pdf = os.path.join(out_dir, "client_carousel.pdf")

    # 1. Initialize LinkedIn 4:5 Portrait Carousel (1080 x 1350)
    carousel = PDFCarousel(
        preset="linkedin_portrait",
        theme="dark",
        author_name="Studio Lead",
        handle="@antigravity",
        brand_tag="SYSTEM ARCHITECTURE",
    )

    # 2. Cover / Hook Slide
    carousel.add_cover_slide(
        headline="The 5 Golden Rules of Video Architecture",
        subtitle="How to build high-performance visual pipelines that never drop a frame.",
        tag="ENGINEERING PLAYBOOK",
        swipe_hint="Swipe to learn →",
    )

    # 3. Slide 1: Content Breakdown with Key Takeaway
    carousel.add_content_slide(
        step="RULE 01",
        title="Decouple Every Deliverable",
        points=[
            "Clients never need video and PDF from the same script.",
            "Video needs frame timers; documents need responsive flow.",
            "Maintain separate workflows sharing only brand tokens.",
        ],
        takeaway="Strict separation prevents pipeline contamination and bloated dependencies.",
    )

    # 4. Slide 2: Mathematical Rigor
    carousel.add_content_slide(
        step="RULE 02",
        title="Vector Math Over Pixels",
        points=[
            "Render formulas with native Typst or supersampled Skia.",
            "Guarantee 300+ DPI crispness on 4K and 8K displays.",
            "Zero blurry PNGs or pixelated formulas.",
        ],
        math=r"E^2 = (p c)^2 + (m_0 c^2)^2",
        takeaway="Mathematical precision establishes immediate technical credibility.",
    )

    # 5. Slide 3: Authority Quote
    carousel.add_quote_slide(
        quote="Simplicity is prerequisite for reliability. Complex architectures fail at the seams.",
        author="Edsger W. Dijkstra",
        role="Turing Award Laureate",
    )

    # 6. Slide 4: Checklist Recap
    carousel.add_checklist_slide(
        title="Production Health Checklist",
        items=[
            ("Separate workflows for Video, Slides, PDFs & Lottie", True),
            ("Permissive commercial licenses across all dependencies", True),
            ("Sub-50KB pure vector Lottie animations", True),
            ("Deterministic 60 FPS video render pipeline", True),
        ],
        summary="Audit these 4 pillars before shipping any client engagement.",
    )

    # 7. Final Slide: Call-to-Action (CTA)
    carousel.add_cta_slide(
        headline="Level Up Your Engine",
        subtext="Follow for weekly deep-dives into graphics engineering, Typst, and Skia.",
        handle="@antigravity",
        button_label="Follow for More",
        website="https://antigravity.studio",
    )

    # 8. Export to LinkedIn-ready multi-page PDF
    carousel.save(output_pdf)
    print(f"Generated social carousel at: {output_pdf}")
    return output_pdf


if __name__ == "__main__":
    build_carousel()

