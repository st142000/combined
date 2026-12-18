"""
Google Skia Media Engine — Interactive Browser Player Bundle Exporter.

Compiles and bundles GameScene animations into a standalone, zero-dependency,
hardware-accelerated HTML5 / WebAssembly player bundle with interactive timeline scrubbing,
variable playback speed, real-time GPU visual filters, responsive high-DPI scaling,
zoom/pan controls, frame snapshot capture, and embeddable iframe generation.
"""

import base64
import io
import json
import math
import os
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from PIL import Image

from engine.utils.opts import expose_opts_signature, extract_opts
from ._review_portal import REVIEW_CSS, REVIEW_JS_TEMPLATE, REVIEW_SIDEBAR_HTML
from ._web_player_html import (
    WEB_PLAYER_BODY_HTML,
    WEB_PLAYER_CSS_PART1,
    WEB_PLAYER_CSS_PART2,
    WEB_PLAYER_JS_PART1,
    WEB_PLAYER_JS_PART2,
    WEB_PLAYER_THEMES,
)

__all__ = ["WebPlayerExporter", "export_scene_to_web_bundle", "export_video_to_review_html"]

_EXPORTER_OPT_DEFAULTS: Dict[str, Any] = {
    "autoloop": True,
    "autoplay": False,
    "brand_name": "GridNum Engine",
    "enable_wasm_hook": True,
    "single_file": True,
    "review_mode": False,
    "narration_words": None,
    "beat_markers": None,
}


def _numpy_to_pil_rgba(arr: np.ndarray) -> Image.Image:
    """Converts a 3-channel RGB or 4-channel RGBA numpy array into an RGBA PIL Image."""
    if arr.ndim == 3 and arr.shape[2] == 4:
        return Image.fromarray(arr, mode="RGBA")
    if arr.ndim == 3 and arr.shape[2] == 3:
        return Image.fromarray(arr, mode="RGB").convert("RGBA")
    raise ValueError(f"Unsupported numpy frame shape: {arr.shape}")


class WebPlayerExporter:
    """
    High-level programmatic builder for Interactive Browser Player bundles.
    Supports single-file self-contained distribution (.html) or modular web directories.
    """

    def __init__(
        self,
        fps: int = 30,
        title: str = "Interactive Scene Showcase",
        theme: str = "onedark",
        image_format: str = "webp",
        quality: int = 85,
        scale: Optional[float] = None,
        **opts: Any,
    ):
        """Initializes frame rate, canvas title, theme preset, image codec, and bundle options."""
        st = extract_opts(opts, _EXPORTER_OPT_DEFAULTS, "WebPlayerExporter")
        self.fps = max(1, min(120, fps))
        self.title = title
        self.theme = theme.lower()
        self.image_format = image_format.lower() if image_format.lower() in ("webp", "png") else "webp"
        self.quality = max(1, min(100, quality))
        self.scale = scale
        self.autoloop = st["autoloop"]
        self.autoplay = st["autoplay"]
        self.brand_name = st["brand_name"]
        self.enable_wasm_hook = st["enable_wasm_hook"]
        self.single_file = st["single_file"]
        self.review_mode = bool(st["review_mode"] or st["narration_words"] or st["beat_markers"])
        self.narration_words: List[Dict[str, Any]] = list(st["narration_words"] or [])
        self.beat_markers: List[Dict[str, Any]] = list(st["beat_markers"] or [])
        self.frames_data_uris: List[str] = []
        self.raw_images: List[Image.Image] = []
        self.resolution: Tuple[int, int] = (1920, 1080)

    def _convert_to_pil(self, frame_input: Any) -> Image.Image:
        """Converts diverse frame inputs (Surface, numpy array, bytes, PIL Image) to RGBA PIL Image."""
        if isinstance(frame_input, Image.Image):
            img = frame_input.convert("RGBA")
        elif isinstance(frame_input, np.ndarray):
            img = _numpy_to_pil_rgba(frame_input)
        elif hasattr(frame_input, "to_numpy"):
            img = Image.fromarray(frame_input.to_numpy(), mode="RGBA")
        else:
            img = self._decode_surface_or_bytes(frame_input)

        if self.scale is not None and self.scale != 1.0:
            nw = max(1, int(img.width * self.scale))
            nh = max(1, int(img.height * self.scale))
            img = img.resize((nw, nh), resample=Image.Resampling.LANCZOS)
        return img

    @staticmethod
    def _decode_surface_or_bytes(frame_input: Any) -> Image.Image:
        """Decodes a Surface snapshot or encoded PNG/WebP byte buffer into an RGBA PIL Image."""
        if hasattr(frame_input, "surface") and hasattr(frame_input.surface, "makeImageSnapshot"):
            png_bytes = bytes(frame_input.surface.makeImageSnapshot().encodeToData())
            return Image.open(io.BytesIO(png_bytes)).convert("RGBA")
        if isinstance(frame_input, (bytes, bytearray)):
            return Image.open(io.BytesIO(frame_input)).convert("RGBA")
        raise TypeError(f"Cannot convert object of type {type(frame_input).__name__} to WebPlayer frame.")

    def add_frame(self, frame_input: Any) -> "WebPlayerExporter":
        """Encodes and appends a single animation frame to the bundle buffer."""
        pil_img = self._convert_to_pil(frame_input)
        if not self.single_file:
            self.raw_images.append(pil_img)
        self.resolution = (pil_img.width, pil_img.height)
        buf = io.BytesIO()
        if self.image_format == "webp":
            pil_img.save(buf, format="WEBP", quality=self.quality, method=4)
            mime = "image/webp"
        else:
            pil_img.save(buf, format="PNG", optimize=True)
            mime = "image/png"
        b64 = base64.b64encode(buf.getvalue()).decode("ascii")
        self.frames_data_uris.append(f"data:{mime};base64,{b64}")
        return self

    def add_frames(self, frame_inputs: List[Any]) -> "WebPlayerExporter":
        """Adds a list of animation frames."""
        for f in frame_inputs:
            self.add_frame(f)
        return self

    def _build_manifest(self, frame_list_or_count: Any) -> Dict[str, Any]:
        """Builds the player JSON manifest dictionary for inline HTML or directory export."""
        w, h = self.resolution
        total_frames = len(frame_list_or_count) if isinstance(frame_list_or_count, list) else int(frame_list_or_count)
        duration_sec = total_frames / float(self.fps) if self.fps > 0 else 0.0
        manifest: Dict[str, Any] = {
            "title": self.title,
            "fps": self.fps,
            "total_frames": total_frames,
            "duration_sec": round(duration_sec, 3),
            "width": w,
            "height": h,
            "brand": self.brand_name,
            "autoloop": self.autoloop,
            "autoplay": self.autoplay,
            "theme": self.theme,
        }
        if isinstance(frame_list_or_count, list):
            manifest["frames"] = frame_list_or_count
        return manifest

    def build_html(self) -> str:
        """Constructs the complete, self-contained single-file HTML5/JS/CSS application string."""
        total_frames = len(self.frames_data_uris)
        duration_sec = total_frames / float(self.fps) if self.fps > 0 else 0.0
        w, h = self.resolution
        th = WEB_PLAYER_THEMES.get(self.theme, WEB_PLAYER_THEMES["onedark"])
        manifest_json = json.dumps(self._build_manifest(total_frames))
        frames_json = json.dumps(self.frames_data_uris)

        tokens = {
            "__WP_TITLE__": str(self.title),
            "__WP_TH_BG__": th["bg"],
            "__WP_TH_CARD__": th["card"],
            "__WP_TH_BORDER__": th["border"],
            "__WP_TH_ACCENT__": th["accent"],
            "__WP_TH_ACCENT_RGB__": th["accent_rgb"],
            "__WP_TH_TEXT__": th["text"],
            "__WP_TH_TEXT_BRIGHT__": th["text_bright"],
            "__WP_TH_HIGHLIGHT__": th["highlight"],
            "__WP_W__": str(w),
            "__WP_H__": str(h),
            "__WP_FPS__": str(self.fps),
            "__WP_TOTAL_FRAMES__": str(total_frames),
            "__WP_DURATION_SEC__": f"{duration_sec:.2f}",
            "__WP_BRAND_NAME__": str(self.brand_name),
            "__WP_AUTOLOOP_COLOR__": "var(--accent)" if self.autoloop else "var(--text)",
            "__WP_MANIFEST_JSON__": manifest_json,
            "__WP_FRAMES_JSON__": frames_json,
        }
        css2 = WEB_PLAYER_CSS_PART2
        body = WEB_PLAYER_BODY_HTML
        js2 = WEB_PLAYER_JS_PART2
        if self.review_mode:
            css2 = css2.replace("</style>", REVIEW_CSS + "\n  </style>")
            # Insert transcript ribbon & review sidebar inside player-window right before Inspector Panel
            anchor_html = "    <!-- Collapsible Inspector Panel -->"
            if anchor_html in body:
                body = body.replace(anchor_html, REVIEW_SIDEBAR_HTML + "\n" + anchor_html)
            review_js = (
                REVIEW_JS_TEMPLATE
                .replace("__WP_REVIEW_WORDS__", json.dumps(self.narration_words))
                .replace("__WP_REVIEW_BEATS__", json.dumps(self.beat_markers))
            )
            js2 = js2.replace("    })();", review_js + "\n    })();")

        html = "\n".join(
            [WEB_PLAYER_CSS_PART1, css2, body, WEB_PLAYER_JS_PART1, js2]
        )
        for key, val in tokens.items():
            html = html.replace(key, val)
        return html

    def export_bundle_directory(self, output_dir: str) -> str:
        """Exports scene assets as a web folder containing ``index.html``, ``manifest.json``, and ``frames/``."""
        os.makedirs(output_dir, exist_ok=True)
        frames_dir = os.path.join(output_dir, "frames")
        os.makedirs(frames_dir, exist_ok=True)
        frame_filenames: List[str] = []
        ext = "webp" if self.image_format == "webp" else "png"
        for i, img in enumerate(self.raw_images):
            fname = f"frame_{i:04d}.{ext}"
            frame_path = os.path.join(frames_dir, fname)
            if ext == "webp":
                img.save(frame_path, format="WEBP", quality=self.quality, method=4)
            else:
                img.save(frame_path, format="PNG", optimize=True)
            frame_filenames.append(f"frames/{fname}")

        manifest = self._build_manifest(frame_filenames)
        with open(os.path.join(output_dir, "manifest.json"), "w", encoding="utf-8") as f:
            json.dump(manifest, f, indent=2)
        index_path = os.path.join(output_dir, "index.html")
        with open(index_path, "w", encoding="utf-8") as f:
            f.write(self.build_html())
        return index_path

    def save(self, output_path: str, single_file: bool = True) -> str:
        """Saves the interactive player as a standalone HTML file or web bundle directory."""
        if single_file or output_path.lower().endswith((".html", ".htm")):
            parent = os.path.dirname(os.path.abspath(output_path))
            if parent:
                os.makedirs(parent, exist_ok=True)
            with open(output_path, "w", encoding="utf-8") as f:
                f.write(self.build_html())
            return output_path
        return self.export_bundle_directory(output_path)


expose_opts_signature(WebPlayerExporter.__init__, _EXPORTER_OPT_DEFAULTS)


def export_scene_to_web_bundle(
    scene_instance_or_class: Any,
    output_path: str,
    fps: int = 30,
    max_frames: Optional[int] = None,
    scale: Optional[float] = None,
    single_file: bool = True,
    title: Optional[str] = None,
    theme: str = "onedark",
    quality: int = 85,
    brand_name: str = "GridNum Engine",
) -> str:
    """Renders frames of a GameScene directly into an Interactive HTML5 / WebAssembly player bundle."""
    scene = scene_instance_or_class(fps=fps) if isinstance(scene_instance_or_class, type) else scene_instance_or_class
    if not getattr(scene, "_is_setup", False):
        scene.setup()
        scene._is_setup = True

    if hasattr(scene, "layout") and not getattr(scene, "_layout_applied", False):
        try:
            scene.layout.apply()
        except (AttributeError, RuntimeError, ValueError, TypeError):
            pass
        scene._layout_applied = True

    total_frames = getattr(scene, "total_scene_frames", None) or getattr(scene, "scene_length", None) or 90
    limit = max(1, max_frames if max_frames is not None else min(int(total_frames), 180))
    scene_title = title or getattr(scene, "title", None) or scene.__class__.__name__

    exporter = WebPlayerExporter(
        fps=fps, title=scene_title, theme=theme, image_format="webp",
        quality=quality, scale=scale, autoloop=True, brand_name=brand_name, single_file=single_file,
    )
    print(f"[*] Packaging Interactive Web Bundle: '{scene_title}' ({limit} frames @ {fps} FPS)...")
    for f in range(limit):
        scene.render_frame(f)
        exporter.add_frame(scene.screen.to_numpy())
        if (f + 1) % 30 == 0 or (f + 1) == limit:
            print(f"    -> Rendered & packaged [{f + 1:3d}/{limit}] frames ({exporter.image_format.upper()})...", flush=True)

    saved_path = exporter.save(output_path, single_file=single_file)
    size_kb = os.path.getsize(saved_path) / 1024.0 if os.path.exists(saved_path) else 0.0
    print(
        f"[+] Interactive Browser Player Bundle created: {saved_path} "
        f"({size_kb:.1f} KB, {limit} frames, {limit / float(fps):.2f}s)\n"
    )
    return saved_path


def export_video_to_review_html(
    video_path: str,
    output_html: str,
    title: str = "Client Review Portal",
    brand_name: str = "GridNum Studio",
    theme: str = "obsidian",
    narration_timeline_path: Optional[str] = None,
    beat_infos: Optional[List[Any]] = None,
    max_frames: int = 360,
    max_width: int = 854,
    quality: int = 78,
) -> str:
    """
    Packages a rendered MP4 video alongside optional `narration_timeline.json` word
    highlights and beat markers into a zero-dependency client review `.html` file.
    """
    import cv2

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise FileNotFoundError(f"Unable to open video for review HTML export: {video_path}")

    fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
    total_src = max(1, int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 1))
    stride = max(1, int(math.ceil(total_src / float(max(1, max_frames))))) if "math" in globals() else 1
    eff_fps = max(1, int(round(fps / stride)))

    words_data: List[Dict[str, Any]] = []
    if narration_timeline_path and os.path.exists(narration_timeline_path):
        with open(narration_timeline_path, "r", encoding="utf-8") as fh:
            tl_raw = json.load(fh)
        words_data = [
            {"word": str(w["word"]), "start": float(w["start"]), "end": float(w["end"])}
            for w in tl_raw.get("words", [])
        ]

    beats_data: List[Dict[str, Any]] = []
    for b in (beat_infos or []):
        beats_data.append({
            "beat_id": str(getattr(b, "beat_id", "")),
            "start_frame": int(getattr(b, "start_frame", 0) // stride),
            "duration_frames": max(1, int(getattr(b, "duration_frames", 30) // stride)),
        })

    exporter = WebPlayerExporter(
        fps=eff_fps,
        title=title,
        theme=theme,
        image_format="webp",
        quality=quality,
        brand_name=brand_name,
        single_file=True,
        review_mode=True,
        narration_words=words_data,
        beat_markers=beats_data,
    )

    idx = 0
    try:
        while True:
            ok, bgr = cap.read()
            if not ok:
                break
            if idx % stride == 0:
                h, w = bgr.shape[:2]
                if w > max_width:
                    nh = max(1, int(round(h * (max_width / float(w)))))
                    bgr = cv2.resize(bgr, (max_width, nh), interpolation=cv2.INTER_AREA)
                rgba = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGBA)
                exporter.add_frame(rgba)
            idx += 1
    finally:
        cap.release()

    return os.path.abspath(exporter.save(output_html, single_file=True))
