"""
Flávia Ceccato — LinkedIn & Social Carousel Generator
Topic: Why Artificial Intelligence Cannot Compute Human Meaning
Outputs:
    flavia_carousel.pdf (Publication-grade multi-page swipe document for LinkedIn/Instagram)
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
    output_pdf = os.path.join(out_dir, "flavia_carousel.pdf")

    carousel = PDFCarousel(
        preset="linkedin_portrait",
        theme="dark",
        author_name="Flávia Ceccato",
        handle="@flaviaceccato",
        brand_tag="COGNITIVE SCIENCE & ETHICS",
    )

    # 1. Cover / Hook Slide
    carousel.add_cover_slide(
        headline="Why AI Cannot Compute Human Meaning",
        subtitle="Key insights on consciousness, ethics, and existential intelligence.",
        tag="EXISTENTIAL INTELLIGENCE",
        swipe_hint="Swipe to explore →",
    )

    # 2. Slide 1: Syntax vs Semantics
    carousel.add_content_slide(
        step="01 / 04",
        title="Syntax Without Semantics",
        points=[
            "Large language models excel at probabilistic token prediction.",
            "Predicting the next likely word is not the same as understanding its truth.",
            "Statistical correlation can mimic reasoning, but it cannot originate meaning.",
        ],
        takeaway="Information processing is mechanical; existential comprehension requires consciousness.",
    )

    # 3. Slide 2: The Existential Stake
    carousel.add_content_slide(
        step="02 / 04",
        title="Zero Existential Stake",
        points=[
            "Human decisions carry weight because humans experience mortality and consequence.",
            "An algorithm suffers no loss, feels no empathy, and carries no moral accountability.",
            "Ethics cannot exist in an entity that has nothing to lose.",
        ],
        takeaway="Authentic ethics requires skin in the game—something no machine will ever possess.",
    )

    # 4. Slide 3: Teleological Agency
    carousel.add_content_slide(
        step="03 / 04",
        title="Purpose Cannot Be Prompted",
        points=[
            "Algorithms optimize goals that humans define for them.",
            "Existential intelligence is the rare ability to originate purpose amidst radical uncertainty.",
            "Deciding *what matters* is a uniquely human prerogative.",
        ],
        takeaway="Intelligence is not just answering questions; it is choosing which questions are worth asking.",
    )

    # 5. Outro / Call to Action Slide
    carousel.add_cta_slide(
        headline="The Future of Human Thought",
        subtext="True progress lies not in surrendering our critical thinking to automated machines, but in cultivating our highest cognitive capacity: Existential Intelligence.",
        button_label="Discovering Existential Intelligence",
        website="flaviaceccato.com",
    )

    print("[*] Compiling LinkedIn Social Carousel PDF...")
    carousel.export(output_pdf)
    print(f"[✓] Carousel PDF saved: {output_pdf}")
    return output_pdf


if __name__ == "__main__":
    build_carousel()
