"""
Google Skia Engine — Design Intelligence & Autonomous Auto-Layout Core.
Provides mathematical color science (60-30-10 Rule, WCAG AAA contrast guarantees),
the 'No Bullet Wall' content-morphing heuristic, and dynamic text-fitting algorithms.
"""

from __future__ import annotations

import math
import re
from typing import Any, Dict, Optional, Tuple

from engine.core._design_templates import (
    CURATED_PALETTES,
    Palette603010,
    synthesize_deck_from_prompt,
    synthesize_doc_from_prompt,
    synthesize_graphic_from_prompt,
)

__all__ = [
    "CURATED_PALETTES",
    "Palette603010",
    "auto_morph_slide",
    "calculate_contrast_ratio",
    "compute_optimal_font_size",
    "extract_metric_from_text",
    "extract_timeline_step",
    "get_palette",
    "relative_luminance",
    "synthesize_deck_from_prompt",
    "synthesize_doc_from_prompt",
    "synthesize_graphic_from_prompt",
    "verify_wcag_aaa",
]


def get_palette(name: str = "midnight") -> Palette603010:
    """Retrieves a curated 60-30-10 palette with fallback to midnight."""
    clean = (name or "").lower().strip()
    return CURATED_PALETTES.get(clean, CURATED_PALETTES["midnight"])


def _linearize_srgb_channel(c: int) -> float:
    """Convert an 8-bit sRGB component into linear luminance space."""
    c_norm = c / 255.0
    return c_norm / 12.92 if c_norm <= 0.03928 else ((c_norm + 0.055) / 1.055) ** 2.4


def relative_luminance(rgb: Tuple[int, int, int]) -> float:
    """Calculates relative luminance according to W3C / WCAG 2.1 specifications."""
    r, g, b = rgb
    return (
        0.2126 * _linearize_srgb_channel(r)
        + 0.7152 * _linearize_srgb_channel(g)
        + 0.0722 * _linearize_srgb_channel(b)
    )


def calculate_contrast_ratio(rgb1: Tuple[int, int, int], rgb2: Tuple[int, int, int]) -> float:
    """Calculates WCAG contrast ratio between two colors (ranging from 1.0 to 21.0)."""
    l1 = relative_luminance(rgb1)
    l2 = relative_luminance(rgb2)
    lighter = max(l1, l2)
    darker = min(l1, l2)
    return (lighter + 0.05) / (darker + 0.05)


def verify_wcag_aaa(fg: Tuple[int, int, int], bg: Tuple[int, int, int], is_large_text: bool = False) -> bool:
    """Verifies whether text meets the strict WCAG AAA standard (>= 7.0 for body, >= 4.5 for headers)."""
    target = 4.5 if is_large_text else 7.0
    return calculate_contrast_ratio(fg, bg) >= target


_METRIC_PATTERN = re.compile(
    r"^([<>]?\s*[\$€£¥]?\s*[\d]+[.,\d]*\s*[%xXkKmMbBtT]?|[<>]?\s*[\d]+[.,\d]*\s*(?:ms|sec|fps|DPI|GB|TB|MB|KB))\s*[:\-\u2013\u2014|]\s*(.+)$",
    re.IGNORECASE,
)

_TIMELINE_PATTERN = re.compile(
    r"^(?:(?:step|phase|stage|act|part|milestone)\s*(\d+|[A-Z])|(\d{1,2}|Q[1-4]\s*\d{2,4}))\s*[:\-\u2013\u2014|]\s*(.+)$",
    re.IGNORECASE,
)

_MATH_PATTERN = re.compile(
    r"(\$[^$]+\$|\\(?:nabla|times|frac|partial|sum|int|sqrt|alpha|beta|gamma|lambda|mu|nu|rho|sigma|omega|Delta|Theta)|nabla\s+times|bold\([a-zA-Z]+\))"
)


def extract_metric_from_text(text: str) -> Optional[Dict[str, str]]:
    """Detects and parses KPI numbers, percentage deltas, and labels from bullet text."""
    if not text:
        return None
    clean = str(text).strip().lstrip("•-* ").strip()
    match = _METRIC_PATTERN.match(clean)
    if not match:
        return None
    val = match.group(1).strip()
    rest = match.group(2).strip()
    delta = ""
    delta_match = re.search(r"\(([\+\-]?[\d]+[.,\d]*%?[^)]*)\)", rest)
    if delta_match:
        delta = delta_match.group(1).strip()
        rest = rest.replace(f"({delta})", "").strip()
    return {"value": val, "label": rest, "delta": delta}


def extract_timeline_step(text: str, default_index: int = 1) -> Optional[Dict[str, str]]:
    """Detects and parses sequential steps and roadmap milestones from bullet text."""
    if not text:
        return None
    clean = str(text).strip().lstrip("•-* ").strip()
    match = _TIMELINE_PATTERN.match(clean)
    if not match:
        return None
    step_num = match.group(1) or match.group(2) or str(default_index).zfill(2)
    rest = match.group(3).strip()
    sub_parts = re.split(r"[:\-\u2013\u2014]\s*", rest, maxsplit=1)
    title, desc = (sub_parts[0].strip(), sub_parts[1].strip()) if len(sub_parts) == 2 else (rest, "")
    return {"step": step_num, "title": title, "desc": desc}


def auto_morph_slide(slide_spec: Dict[str, Any]) -> Dict[str, Any]:
    """Morph generic bullet slides into metrics or timeline layouts when structured patterns match."""
    morphed = dict(slide_spec)
    if (morphed.get("type") or "slide").lower() not in ("slide", "content"):
        return morphed
    bullets = [str(b) for b in (morphed.get("bullets") or []) if b is not None]
    if not bullets:
        return morphed

    valid_metrics = [m for m in (extract_metric_from_text(b) for b in bullets) if m is not None]
    if len(valid_metrics) >= 3 and len(valid_metrics) >= len(bullets) * 0.75:
        morphed["type"] = "metrics"
        morphed["metrics"] = valid_metrics
        morphed.pop("bullets", None)
        return morphed

    valid_steps = [s for s in (extract_timeline_step(b, i + 1) for i, b in enumerate(bullets)) if s is not None]
    if len(valid_steps) >= 3 and len(valid_steps) >= len(bullets) * 0.75:
        morphed["type"] = "timeline"
        morphed["steps"] = valid_steps
        morphed.pop("bullets", None)
        return morphed

    joined_text = " ".join(bullets)
    if "math" not in morphed and _MATH_PATTERN.search(joined_text):
        match = _MATH_PATTERN.search(joined_text)
        if match:
            morphed["math"] = match.group(1).strip("$")
    return morphed


def compute_optimal_font_size(
    text: str,
    box_width_inches: float,
    box_height_inches: float,
    base_size: int = 32,
    min_size: int = 14,
    words_per_line_target: float = 6.0,
) -> int:
    """Computes an optimal font size in points to prevent clipping and overflow."""
    if not text:
        return base_size
    words = text.split()
    target_lines = max(1, math.ceil(len(words) / words_per_line_target))
    available_line_height = (box_height_inches * 72.0) / target_lines
    size_by_height = int(available_line_height / 1.3)
    longest_word_len = max(len(w) for w in words) if words else 1
    size_by_width = int((box_width_inches * 72.0) / (longest_word_len * 0.6))
    return max(min_size, min(base_size, size_by_height, size_by_width))
