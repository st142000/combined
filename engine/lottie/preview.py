"""
Google Skia Lottie Engine — Interactive Browser Player & Inspector.
Generates a self-contained HTML preview bundle (loading Bodymovin lottie.min.js via CDN with
offline fallback banner), timeline scrubber, speed controls, background toggles, and frame stepping.
"""

import html
import json
import os
from pathlib import Path
import re
import tempfile
from typing import Any, Dict, Union
import webbrowser

from ._preview_template import PREVIEW_HTML_TEMPLATE

__all__ = ["generate_preview_html", "open_lottie_preview"]

_TOKEN_KEYS = (
    "__TITLE__",
    "__W__",
    "__H__",
    "__FPS__",
    "__TOTAL_FRAMES__",
    "__MAX_FRAME__",
    "__DURATION_SEC__",
    "__SIZE_KB__",
    "__JSON_STR__",
)
_TOKEN_RE = re.compile("|".join(re.escape(k) for k in _TOKEN_KEYS))


def generate_preview_html(
    lottie_data: Union[Dict[str, Any], str],
    title: str = "Lottie Vector Animation Preview",
) -> str:
    """Generates a self-contained HTML page embedding the animation with interactive controls."""
    if isinstance(lottie_data, dict):
        json_str = json.dumps(lottie_data)
        meta = lottie_data
    else:
        json_str = str(lottie_data)
        meta = json.loads(json_str)
    if not isinstance(meta, dict):
        raise ValueError(f"Lottie animation data must decode to a JSON object, got {type(meta).__name__}")

    w = max(1, int(round(float(meta.get("w", 500) or 500))))
    h = max(1, int(round(float(meta.get("h", 500) or 500))))
    fps = max(1.0, float(meta.get("fr", 60) or 60))
    total_frames = max(1, int(round(float(meta.get("op", 60)) - float(meta.get("ip", 0)))))
    max_frame = max(0, total_frames - 1)
    duration_sec = total_frames / fps
    size_kb = len(json_str.encode("utf-8")) / 1024.0
    fps_disp = int(fps) if float(fps).is_integer() else round(fps, 2)

    safe_json = json_str.replace("</", r"<\/").replace("<!--", r"\u003c!--")
    tokens = {
        "__TITLE__": html.escape(str(title), quote=True),
        "__W__": str(w),
        "__H__": str(h),
        "__FPS__": str(fps_disp),
        "__TOTAL_FRAMES__": str(total_frames),
        "__MAX_FRAME__": str(max_frame),
        "__DURATION_SEC__": f"{duration_sec:.2f}",
        "__SIZE_KB__": f"{size_kb:.1f}",
        "__JSON_STR__": safe_json,
    }
    return _TOKEN_RE.sub(lambda m: tokens[m.group(0)], PREVIEW_HTML_TEMPLATE)


def open_lottie_preview(
    lottie_data: Union[Dict[str, Any], str],
    title: str = "Lottie Preview",
) -> str:
    """Writes preview HTML to a temporary file and opens it in the default web browser."""
    html_content = generate_preview_html(lottie_data, title=title)
    temp_dir = tempfile.mkdtemp(prefix="lottie_preview_")
    html_path = os.path.join(temp_dir, "preview.html")
    with open(html_path, "w", encoding="utf-8") as f:
        f.write(html_content)
    webbrowser.open(Path(html_path).resolve().as_uri())
    print(f"[+] Launched interactive Lottie preview: {html_path}")
    return html_path
