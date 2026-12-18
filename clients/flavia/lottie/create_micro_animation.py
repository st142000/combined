"""
Starter Template: Web & Mobile App Vector Lottie Micro-Animation Generator.
Usage:
    python create_micro_animation.py
Outputs:
    success_badge.json   (Lightweight Bodymovin v5.7.4 vector JSON < 10 KB)
    success_badge.lottie (Compressed dotLottie 2.0 archive < 1 KB)
"""

import os
import sys

# Dynamic root discovery
_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

from engine.lottie import (
    LottieProject,
    create_success_checkmark,
    create_loading_spinner,
    create_pulse_ring_badge,
)


def build_lottie_assets():
    out_dir = os.path.dirname(os.path.abspath(__file__))
    output_json = os.path.join(out_dir, "success_badge.json")
    output_lottie = os.path.join(out_dir, "success_badge.lottie")

    # 1. Generate Turnkey High-Impact Checkmark
    anim = create_success_checkmark(
        size=400,
        circle_color=(0, 220, 130),
        check_color=(255, 255, 255),
        stroke_width=14.0,
    )

    # 2. Export both JSON and compressed dotLottie archive
    anim.save(output_json)
    anim.save_dotlottie(output_lottie)

    print(f"Generated Lottie vector assets:\n - {output_json}\n - {output_lottie}")

    # Tip: Uncomment below to launch the local interactive browser previewer:
    # anim.preview()


if __name__ == "__main__":
    build_lottie_assets()

