"""
Google Skia Lottie Engine — Dedicated Vector Lottie & dotLottie Animation Framework.
High-performance pure Python generator for resolution-independent
vector animations (Bodymovin v5.7.4 JSON & dotLottie v1.0 archives; SVG import powered by svgelements).
"""

from .easing import (
    EASING_TANGENTS,
    cubic_bezier,
    resolve_tangents,
    build_scalar_keyframes,
    build_vector_keyframes,
)
from .shapes import (
    LottieShapeItem,
    LottieFill,
    LottieStroke,
    LottieTransform,
    LottieRect,
    LottieEllipse,
    LottiePath,
    LottieTrimPath,
    LottieRepeater,
    LottieRoundedCorners,
)
from .layers import LottieShapeLayer
from .svg_parser import svg_path_to_lottie_paths, parse_svg_file
from .preview import generate_preview_html, open_lottie_preview
from .project import LottieProject
from .templates import (
    create_success_checkmark,
    create_loading_spinner,
    create_pulse_ring_badge,
    create_warning_attention,
    create_ui_animation,
)

__all__ = [
    # Core Engine
    "LottieProject",
    "LottieShapeLayer",
    # Easing
    "EASING_TANGENTS",
    "cubic_bezier",
    "resolve_tangents",
    "build_scalar_keyframes",
    "build_vector_keyframes",
    # Vector Shapes & Modifiers
    "LottieShapeItem",
    "LottieFill",
    "LottieStroke",
    "LottieTransform",
    "LottieRect",
    "LottieEllipse",
    "LottiePath",
    "LottieTrimPath",
    "LottieRepeater",
    "LottieRoundedCorners",
    # SVG Vector Import
    "svg_path_to_lottie_paths",
    "parse_svg_file",
    # Browser Preview
    "generate_preview_html",
    "open_lottie_preview",
    # Turnkey Templates & Factories
    "create_success_checkmark",
    "create_loading_spinner",
    "create_pulse_ring_badge",
    "create_warning_attention",
    "create_ui_animation",
]

