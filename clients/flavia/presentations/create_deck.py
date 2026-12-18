"""
Flávia Ceccato — Keynote Lecture Presentation Deck Generator
Topic: Discovering Existential Intelligence & Human Consciousness Beyond Computation.
Produces:
    - flavia_lecture.pptx (Native, 100% editable Microsoft PowerPoint Shapes)
    - flavia_lecture.pdf  (Publication-grade 16:9 vector keynote slides)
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
    output_pptx = os.path.join(out_dir, "flavia_lecture.pptx")
    output_pdf = os.path.join(out_dir, "flavia_lecture.pdf")

    deck = SlideDeck(
        title="Discovering Existential Intelligence",
        subtitle="Human Meaning, Consciousness & Ethics Beyond Computation",
        presenter="Flávia Ceccato",
        theme="executive",  # Elegant Champagne Gold & Cosmic Charcoal
        font="Inter",
    )

    # 1. High-Impact Title Slide
    deck.add_title_slide(
        title="Discovering Existential Intelligence",
        subtitle="Human Meaning, Consciousness & Ethics Beyond Computation",
        presenter="Flávia Ceccato — Physicist, Author & Researcher",
        notes="Opening keynote slide. Establish immediate academic prestige and philosophical depth.",
    )

    # 2. Section Divider Slide
    deck.add_section_header_slide(
        number="01",
        title="Beyond Algorithmic Logic",
        subtitle="Why Traditional IQ Fails to Measure Human Consciousness",
        notes="Transition from narrow computational models to deep existential cognition.",
    )

    # 3. Core Framework / Dimensions Slide
    deck.add_metrics_slide(
        title="The Three Dimensions of Existential Cognition",
        metrics=[
            {
                "value": "Purpose",
                "label": "Teleological Agency",
                "delta": "Navigating life direction beyond mechanical utility",
            },
            {
                "value": "Ethics",
                "label": "Moral Responsibility",
                "delta": "Deciding under radical uncertainty without pre-trained data",
            },
            {
                "value": "Meaning",
                "label": "Conscious Alignment",
                "delta": "Integrating mortality, values, and the human condition",
            },
        ],
        notes="Demonstrate the structured scientific framework Flavia introduces in her book.",
    )

    # 4. Rigorous Comparison: Computational AI vs. Existential Intelligence
    deck.add_comparison_slide(
        title="Computational Processing vs. Existential Agency",
        columns=[
            {
                "header": "Algorithmic AI",
                "badge": "Statistical",
                "points": [
                    "Optimizes loss functions on historical data",
                    "Manipulates syntax without intrinsic semantics",
                    "Simulates reasoning through statistical correlation",
                    "Operates with zero existential stake in the outcome",
                ],
            },
            {
                "header": "Existential Intelligence",
                "badge": "Human Core",
                "points": [
                    "Originates intrinsic purpose and moral responsibility",
                    "Navigates genuine ontological uncertainty",
                    "Integrates conscious self-awareness with action",
                    "Carries existential accountability for decisions",
                ],
            },
        ],
        notes="Directly aligns with Flavia's lecture topic on AI ethics and critical thinking.",
    )

    # 5. Core Quote & Philosophical Axiom
    deck.add_quote_slide(
        quote="Meaning cannot be computed from correlation alone. True intelligence begins where statistical models end—in the conscious capacity to choose purpose amidst uncertainty.",
        author="Flávia Ceccato",
        role="Author of 'Discovering Existential Intelligence'",
        title="The Core Axiom of Human Cognition",
        notes="Memorable closing slide for keynote lectures and video cutaways.",
    )

    print("[*] Compiling native PowerPoint (.pptx)...")
    deck.export_pptx(output_pptx)
    print(f"[✓] Editable PowerPoint Deck saved: {output_pptx}")

    print("[*] Compiling vector 16:9 PDF slides...")
    deck.export_pdf(output_pdf)
    print(f"[✓] Publication 16:9 PDF Deck saved: {output_pdf}")

    return output_pptx, output_pdf


if __name__ == "__main__":
    build_slides()
