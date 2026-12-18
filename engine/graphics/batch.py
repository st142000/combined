"""
Google Skia Graphics Engine — Multi-Asset Batch & A/B Thumbnail Generator.
Enables rapid batch rendering of visual variants (A/B testing, multi-platform social kits):
- Ingests customizable variants (titles, colors, badges, mockups).
- Compiles high-CTR thumbnail variations in milliseconds.
- Exports complete social media platform asset suites (YouTube, Twitter/X, LinkedIn, Instagram).
"""

import os
import re
from typing import Any, Callable, Dict, List, Optional, Union

from engine.graphics.canvas import GraphicCanvas
from engine.graphics.presets import GRAPHIC_PRESETS

__all__ = [
    "generate_multiplatform_suite",
    "generate_thumbnail_variants",
]


def _sanitize_variant_name(raw_name: Any, idx: int) -> str:
    """Sanitizes a variant label into a traversal-safe filename stem."""
    clean = re.sub(r"[^A-Za-z0-9_-]+", "_", str(raw_name or "")).strip("_")
    return clean or f"variant_{idx:02d}"


def generate_thumbnail_variants(
    base_builder: Callable[[GraphicCanvas, Dict[str, Any]], None],
    variants: List[Dict[str, Any]],
    output_dir: Union[str, os.PathLike] = "thumbnails_ab",
    preset: str = "youtube_thumbnail",
) -> List[str]:
    """
    Renders multiple A/B test thumbnail variations from a single builder function.
    variants: List of parameter dicts, e.g. [{"title": "Version A", "accent": (0, 229, 255), "name": "variant_a"}]
    Returns the list of exported image filepaths.
    """
    out_dir = os.fspath(output_dir)
    os.makedirs(out_dir, exist_ok=True)
    exported_paths: List[str] = []

    for idx, var in enumerate(variants, 1):
        canvas = GraphicCanvas(preset=preset)
        base_builder(canvas, var)

        var_name = _sanitize_variant_name(var.get("name"), idx)
        out_path = os.path.join(out_dir, f"{var_name}.png")
        canvas.export(out_path)
        exported_paths.append(out_path)

    print(f"[+] Generated {len(exported_paths)} thumbnail variation(s) in: {out_dir}")
    return exported_paths


def generate_multiplatform_suite(
    asset_builder: Callable[[GraphicCanvas, str], None],
    platforms: Optional[List[str]] = None,
    output_dir: Union[str, os.PathLike] = "social_suite",
) -> Dict[str, str]:
    """
    Renders an asset across multiple social media presets (e.g. YouTube, Twitter, Instagram, LinkedIn).
    asset_builder: Function accepting (canvas, platform_preset_name) and drawing platform-appropriate layout.
    Returns mapping of {platform: filepath}.
    """
    out_dir = os.fspath(output_dir)
    os.makedirs(out_dir, exist_ok=True)
    presets = platforms or ["youtube_thumbnail", "twitter_post", "instagram_square", "linkedin_post"]
    results: Dict[str, str] = {}

    for p in presets:
        p_key = str(p).strip().lower()
        if p_key not in GRAPHIC_PRESETS:
            raise ValueError(f"Unknown graphic preset {p!r}. Valid presets: {', '.join(sorted(GRAPHIC_PRESETS))}")
        canvas = GraphicCanvas(preset=p_key)
        asset_builder(canvas, p_key)
        out_path = os.path.join(out_dir, f"{p_key}.png")
        canvas.export(out_path)
        results[p_key] = out_path

    print(f"[+] Generated {len(results)} multiplatform asset(s) in: {out_dir}")
    return results
