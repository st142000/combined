"""
Google Skia Media Engine — Native Animated GIF Exporter.

Provides high-quality animated GIF generation with:
  - Automatic two-pass FFmpeg palettegen/paletteuse encoding (per-frame/global
    Sierra2_4a dithering, diff-mode compression, and C-speed Lanczos scaling)
    whenever FFmpeg is installed.
  - Zero-dependency HPND/MIT-compliant Pillow MEDIANCUT fallback when FFmpeg is
    unavailable or explicitly disabled (`use_ffmpeg=False`).
"""

import io
import os
import shutil
import subprocess
import threading
from typing import Any, List, Optional, Tuple

import numpy as np
from PIL import Image

__all__ = [
    "GIFExporter",
    "create_gif_from_images",
    "export_scene_to_gif",
]


def _compute_scaled_size(
    src_w: int,
    src_h: int,
    resize: Optional[Tuple[int, int]] = None,
    scale: Optional[float] = None,
) -> Tuple[int, int]:
    """Computes final integer GIF dimensions from optional explicit resize or scale."""
    if resize is not None:
        return max(1, int(resize[0])), max(1, int(resize[1]))
    if scale is not None and abs(float(scale) - 1.0) > 1e-4:
        return max(1, int(round(src_w * float(scale)))), max(1, int(round(src_h * float(scale))))
    return max(1, int(src_w)), max(1, int(src_h))


def _build_ffmpeg_gif_cmd(
    src_w: int,
    src_h: int,
    fps: int,
    loop: int,
    max_colors: int,
    out_w: int,
    out_h: int,
    has_alpha: bool = False,
    dither: str = "sierra2_4a",
    stats_mode: str = "diff",
    output_target: str = "pipe:1",
) -> List[str]:
    """Builds a single-pipe FFmpeg palettegen/paletteuse command accepting raw BGRA frames."""
    filters = [f"scale={out_w}:{out_h}:flags=lanczos"] if (out_w != src_w or out_h != src_h) else []
    res_trans = "on" if has_alpha else "off"
    prefix = f"{','.join(filters)}," if filters else ""
    lavfi = (
        f"{prefix}split[s0][s1];"
        f"[s0]palettegen=max_colors={max_colors}:reserve_transparent={res_trans}:stats_mode={stats_mode}[p];"
        f"[s1][p]paletteuse=dither={dither}:diff_mode=rectangle"
    )
    return [
        "ffmpeg", "-y", "-f", "rawvideo", "-vcodec", "rawvideo",
        "-s", f"{src_w}x{src_h}", "-pix_fmt", "bgra", "-r", str(fps), "-i", "-",
        "-lavfi", lavfi, "-loop", str(loop), "-f", "gif", output_target,
    ]


def _numpy_to_pil_rgba(arr: np.ndarray) -> Image.Image:
    """Converts a 3-channel RGB or 4-channel RGBA numpy array into an RGBA PIL Image."""
    if arr.ndim == 3 and arr.shape[2] == 4:
        return Image.fromarray(arr, mode="RGBA")
    if arr.ndim == 3 and arr.shape[2] == 3:
        return Image.fromarray(arr, mode="RGB").convert("RGBA")
    raise ValueError(f"Unsupported numpy frame shape: {arr.shape}")


def _decode_pil_frame(frame_input: Any) -> Image.Image:
    """Converts Surface, numpy array, raw bytes, or PIL Image to an RGBA PIL Image."""
    if isinstance(frame_input, Image.Image):
        return frame_input.convert("RGBA")
    if isinstance(frame_input, np.ndarray):
        return _numpy_to_pil_rgba(frame_input)
    if hasattr(frame_input, "to_numpy"):
        return Image.fromarray(frame_input.to_numpy(), mode="RGBA")
    if hasattr(frame_input, "surface") and hasattr(frame_input.surface, "makeImageSnapshot"):
        png_bytes = bytes(frame_input.surface.makeImageSnapshot().encodeToData())
        return Image.open(io.BytesIO(png_bytes)).convert("RGBA")
    if isinstance(frame_input, (bytes, bytearray)):
        return Image.open(io.BytesIO(frame_input)).convert("RGBA")
    raise TypeError(f"Cannot convert object of type {type(frame_input).__name__} to GIF frame.")


def _prepare_gif_scene(scene_instance_or_class: Any, fps: int, max_frames: Optional[int]) -> Tuple[Any, int]:
    """Instantiates/initializes a scene and resolves bounded GIF frame limit."""
    scene = scene_instance_or_class(fps=fps) if isinstance(scene_instance_or_class, type) else scene_instance_or_class
    if hasattr(scene, "setup") and not getattr(scene, "_setup_done", False):
        scene.setup()
        scene._setup_done = True
    total_frames = getattr(scene, "total_scene_frames", None) or getattr(scene, "scene_length", None) or 60
    limit = max(1, max_frames if max_frames is not None else min(int(total_frames), 60))
    return scene, limit


def _capture_scene_bgra_frame(
    scene: Any,
    frame_idx: int,
    dst_buf: bytearray,
    use_pp: bool,
    pp: Any,
    scene_fps: float,
    src_w: int,
    src_h: int,
    preserve_alpha: bool,
) -> None:
    """Renders one scene frame and copies its BGRA bytes into ``dst_buf``."""
    scene.screen.clear(getattr(scene, "bg_color", (10, 10, 30)))
    scene.render_frame(frame_idx)
    out_surf = scene.get_output_surface() if hasattr(scene, "get_output_surface") else scene.screen
    if use_pp:
        src_surf = scene.screen if pp.is_active else out_surf
        pp.process_to_bgra_into(
            src_surf,
            dst_buf,
            time_sec=frame_idx / scene_fps,
            output_size=(src_w, src_h),
            preserve_alpha=preserve_alpha,
        )
        return
    out_surf.read_pixels(dst_buf, color_type="BGRA")


def _drain_pipe_stderr(pipe: Any, stderr_lines: List[str]) -> None:
    """Reads subprocess stderr lines into a bounded ring list without deadlocking pipes."""
    try:
        for line in iter(pipe.readline, b""):
            stderr_lines.append(line.decode("utf-8", errors="ignore"))
            if len(stderr_lines) > 32:
                stderr_lines.pop(0)
    except (OSError, ValueError):
        pass


def _stream_scene_to_ffmpeg(
    cmd: List[str],
    output_path: str,
    scene: Any,
    limit: int,
    src_w: int,
    src_h: int,
    use_pp: bool,
    pp: Any,
    scene_fps: float,
    preserve_alpha: bool,
) -> bool:
    """Streams ``limit`` rendered scene frames through an FFmpeg palettegen pipeline."""
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=subprocess.PIPE)
    stderr_lines: List[str] = []
    err_thread = threading.Thread(target=_drain_pipe_stderr, args=(proc.stderr, stderr_lines), daemon=True)
    err_thread.start()
    frame_buf = bytearray(src_w * src_h * 4)
    ff_ok = True
    try:
        for f in range(limit):
            _capture_scene_bgra_frame(scene, f, frame_buf, use_pp, pp, scene_fps, src_w, src_h, preserve_alpha)
            proc.stdin.write(frame_buf)
        proc.stdin.close()
        proc.wait()
        err_thread.join(timeout=2.0)
        if proc.returncode != 0 or not os.path.exists(output_path) or os.path.getsize(output_path) == 0:
            ff_ok = False
    except (OSError, ValueError, RuntimeError, subprocess.SubprocessError):
        ff_ok = False
        try:
            proc.kill()
            proc.wait()
            err_thread.join(timeout=1.0)
        except (OSError, subprocess.SubprocessError):
            pass
    return ff_ok


class GIFExporter:
    """
    High-level programmatic builder for optimized animated GIF files.
    - Uses FFmpeg `palettegen`/`paletteuse` (Sierra2_4a dithering + diff compression)
      when FFmpeg is installed, with automatic Pillow MEDIANCUT fallback.
    - Supports Skia surfaces, NumPy RGBA/BGRA arrays, PIL images, and raw PNG bytes.
    """

    def __init__(
        self,
        fps: int = 20,
        loop: int = 0,
        optimize: bool = True,
        max_colors: int = 256,
        resize: Optional[Tuple[int, int]] = None,
        scale: Optional[float] = None,
        use_ffmpeg: Optional[bool] = None,
        dither: str = "sierra2_4a",
        stats_mode: str = "diff",
    ):
        """Initializes GIF framerate, palette quantization, resize filters, and FFmpeg pipeline."""
        self.fps = max(1, min(60, fps))
        self.frame_duration_ms = int(1000.0 / self.fps)
        self.loop = loop
        self.optimize = optimize
        self.max_colors = max(2, min(256, max_colors))
        self.resize = resize
        self.scale = scale
        self.dither = dither
        self.stats_mode = stats_mode
        self._ffmpeg_bin = shutil.which("ffmpeg")
        self.use_ffmpeg = (
            (self._ffmpeg_bin is not None)
            if use_ffmpeg is None
            else (bool(use_ffmpeg) and self._ffmpeg_bin is not None)
        )
        self.frames: List[Image.Image] = []
        self._bgra_frames: List[Tuple[int, int, bytes, bool]] = []

    def _frame_to_bgra(self, frame_input: Any) -> Tuple[int, int, bytes, bool]:
        """Extracts native (width, height, raw_bgra_bytes, has_alpha) without slow PIL resize."""
        if hasattr(frame_input, "read_pixels") and hasattr(frame_input, "get_size"):
            w, h = frame_input.get_size()
            buf = bytearray(w * h * 4)
            frame_input.read_pixels(buf, color_type="BGRA")
            return w, h, bytes(buf), bool(getattr(frame_input, "transparent", False))
        if isinstance(frame_input, np.ndarray) and frame_input.ndim == 3 and frame_input.shape[2] == 4:
            h, w = frame_input.shape[:2]
            bgra = np.ascontiguousarray(frame_input[:, :, [2, 1, 0, 3]])
            has_alpha = bool(np.any(frame_input[:, :, 3] < 255))
            return w, h, bgra.tobytes(), has_alpha
        if isinstance(frame_input, np.ndarray) and frame_input.ndim == 3 and frame_input.shape[2] == 3:
            h, w = frame_input.shape[:2]
            alpha = np.full((h, w, 1), 255, dtype=np.uint8)
            bgra = np.ascontiguousarray(np.concatenate([frame_input[:, :, ::-1], alpha], axis=2))
            return w, h, bgra.tobytes(), False
        pil_img = self._convert_to_pil(frame_input, apply_resize=False)
        rgba = np.array(pil_img, dtype=np.uint8)
        bgra = np.ascontiguousarray(rgba[:, :, [2, 1, 0, 3]])
        has_alpha = bool(np.any(rgba[:, :, 3] < 255))
        return pil_img.width, pil_img.height, bgra.tobytes(), has_alpha

    def _apply_resize(self, img: Image.Image) -> Image.Image:
        """Applies explicit resize or fractional scale to a PIL RGBA frame."""
        if self.resize is not None:
            w, h = self.resize
            return img.resize((int(w), int(h)), resample=Image.Resampling.LANCZOS)
        if self.scale is not None and self.scale != 1.0:
            nw = max(1, int(img.width * self.scale))
            nh = max(1, int(img.height * self.scale))
            return img.resize((nw, nh), resample=Image.Resampling.LANCZOS)
        return img

    def _convert_to_pil(self, frame_input: Any, apply_resize: bool = True) -> Image.Image:
        """Converts diverse frame inputs (Surface, numpy array, bytes, PIL Image) to RGBA PIL Image."""
        img = _decode_pil_frame(frame_input)
        return self._apply_resize(img) if apply_resize else img

    def add_frame(self, frame_input: Any) -> "GIFExporter":
        """Adds a single animation frame."""
        if self.use_ffmpeg:
            self._bgra_frames.append(self._frame_to_bgra(frame_input))
        else:
            self.frames.append(self._convert_to_pil(frame_input))
        return self

    def add_frames(self, frame_inputs: List[Any]) -> "GIFExporter":
        """Adds a sequence of animation frames."""
        for f in frame_inputs:
            self.add_frame(f)
        return self

    def _encode_via_ffmpeg(self, output_target: str = "pipe:1") -> Optional[bytes]:
        """Streams buffered BGRA frames through FFmpeg palettegen/paletteuse."""
        if not self._bgra_frames:
            raise ValueError("Cannot compile empty GIF: no frames added.")
        src_w, src_h, _, _ = self._bgra_frames[0]
        any_alpha = any(f[3] for f in self._bgra_frames)
        if any(f[0] != src_w or f[1] != src_h for f in self._bgra_frames):
            return None
        out_w, out_h = _compute_scaled_size(src_w, src_h, resize=self.resize, scale=self.scale)
        cmd = _build_ffmpeg_gif_cmd(
            src_w, src_h, self.fps, self.loop, self.max_colors, out_w, out_h,
            has_alpha=any_alpha, dither=self.dither, stats_mode=self.stats_mode,
            output_target=output_target,
        )
        proc = subprocess.run(cmd, input=b"".join(f[2] for f in self._bgra_frames), capture_output=True)
        if proc.returncode != 0:
            return None
        return proc.stdout if output_target == "pipe:1" else b"OK"

    def _encode_via_pillow(self) -> bytes:
        """Encodes frames via Pillow adaptive MEDIANCUT quantization."""
        pil_frames = self.frames
        if not pil_frames and self._bgra_frames:
            pil_frames = [
                self._convert_to_pil(
                    np.frombuffer(raw, dtype=np.uint8).reshape((h, w, 4))[:, :, [2, 1, 0, 3]],
                    apply_resize=True,
                )
                for w, h, raw, _ in self._bgra_frames
            ]
        if not pil_frames:
            raise ValueError("Cannot compile empty GIF: no frames added.")

        quantized_frames: List[Image.Image] = []
        for img in pil_frames:
            has_alpha = (
                img.mode == "RGBA"
                and img.width * img.height <= 100000
                and any(px[3] < 255 for px in img.getdata())
            )
            src = img if has_alpha else img.convert("RGB")
            quantized_frames.append(src.quantize(colors=self.max_colors, method=Image.Quantize.MEDIANCUT))

        buf = io.BytesIO()
        quantized_frames[0].save(
            buf,
            format="GIF",
            save_all=True,
            append_images=quantized_frames[1:],
            duration=self.frame_duration_ms,
            loop=self.loop,
            optimize=self.optimize,
        )
        return buf.getvalue()

    def to_bytes(self) -> bytes:
        """Assembles and compiles the animation into raw GIF bytes in memory."""
        if self.use_ffmpeg and self._bgra_frames:
            ff_bytes = self._encode_via_ffmpeg("pipe:1")
            if ff_bytes is not None:
                return ff_bytes
        return self._encode_via_pillow()

    def save(self, output_path: str) -> str:
        """Compiles and writes the animated GIF to disk."""
        os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)
        if self.use_ffmpeg and self._bgra_frames:
            res = self._encode_via_ffmpeg(output_path)
            if res is not None and os.path.exists(output_path):
                src_w, src_h, _, _ = self._bgra_frames[0]
                out_w, out_h = _compute_scaled_size(src_w, src_h, resize=self.resize, scale=self.scale)
                n_frames = len(self._bgra_frames)
                size_kb = os.path.getsize(output_path) / 1024.0
                dur_sec = n_frames / float(self.fps)
                print(
                    f"[+] Animated GIF exported (FFmpeg palettegen): {output_path} "
                    f"({out_w}x{out_h}, {n_frames} frames, {dur_sec:.2f}s, {size_kb:.1f} KB)"
                )
                return output_path

        gif_bytes = self._encode_via_pillow()
        with open(output_path, "wb") as f:
            f.write(gif_bytes)

        n_frames = len(self.frames) or len(self._bgra_frames)
        size_kb = len(gif_bytes) / 1024.0
        dur_sec = n_frames / float(self.fps)
        w, h = (
            (self.frames[0].width, self.frames[0].height)
            if self.frames
            else (self._bgra_frames[0][:2] if self._bgra_frames else (0, 0))
        )
        print(f"[+] Animated GIF exported: {output_path} ({w}x{h}, {n_frames} frames, {dur_sec:.2f}s, {size_kb:.1f} KB)")
        return output_path


def create_gif_from_images(
    images: List[Any],
    output_path: str,
    fps: int = 20,
    loop: int = 0,
    optimize: bool = True,
    max_colors: int = 256,
    scale: Optional[float] = None,
    resize: Optional[Tuple[int, int]] = None,
    use_ffmpeg: Optional[bool] = None,
    dither: str = "sierra2_4a",
    stats_mode: str = "diff",
) -> str:
    """Convenience helper to assemble a list of image frames into an animated GIF."""
    exporter = GIFExporter(
        fps=fps,
        loop=loop,
        optimize=optimize,
        max_colors=max_colors,
        scale=scale,
        resize=resize,
        use_ffmpeg=use_ffmpeg,
        dither=dither,
        stats_mode=stats_mode,
    )
    exporter.add_frames(images)
    return exporter.save(output_path)


def export_scene_to_gif(
    scene_instance_or_class: Any,
    output_path: str,
    fps: int = 20,
    max_frames: Optional[int] = None,
    loop: int = 0,
    scale: Optional[float] = None,
    optimize: bool = True,
    max_colors: int = 256,
    use_ffmpeg: Optional[bool] = None,
    dither: str = "sierra2_4a",
    stats_mode: str = "diff",
) -> str:
    """Renders frames of a GameScene into an optimized Animated GIF via FFmpeg or Pillow fallback."""
    os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)
    scene, limit = _prepare_gif_scene(scene_instance_or_class, fps, max_frames)
    pp = getattr(scene, "post_processor", None)
    use_pp = bool(getattr(scene, "enable_post_processing", False) and pp is not None)
    preserve_alpha = bool(getattr(scene, "export_alpha", getattr(scene.screen, "transparent", False)))
    src_w = int(getattr(scene, "width", scene.screen.width))
    src_h = int(getattr(scene, "height", scene.screen.height))
    out_w, out_h = _compute_scaled_size(src_w, src_h, scale=scale)
    scene_fps = float(getattr(scene, "fps", fps) or fps)

    ffmpeg_bin = shutil.which("ffmpeg")
    use_ff = (ffmpeg_bin is not None) if use_ffmpeg is None else (bool(use_ffmpeg) and ffmpeg_bin is not None)
    if use_ff:
        cmd = _build_ffmpeg_gif_cmd(
            src_w, src_h, max(1, min(60, int(fps))), int(loop), max(2, min(256, int(max_colors))),
            out_w, out_h, has_alpha=preserve_alpha, dither=dither, stats_mode=stats_mode,
            output_target=output_path,
        )
        if _stream_scene_to_ffmpeg(cmd, output_path, scene, limit, src_w, src_h, use_pp, pp, scene_fps, preserve_alpha):
            size_kb = os.path.getsize(output_path) / 1024.0
            print(f"[+] Animated GIF exported (FFmpeg palettegen): {output_path} ({out_w}x{out_h}, {limit} frames, {limit / float(max(1, int(fps))):.2f}s, {size_kb:.1f} KB)")
            return output_path

    exporter = GIFExporter(fps=fps, loop=loop, optimize=optimize, max_colors=max_colors, scale=scale, use_ffmpeg=False)
    frame_buf = bytearray(src_w * src_h * 4)
    for f in range(limit):
        _capture_scene_bgra_frame(scene, f, frame_buf, use_pp, pp, scene_fps, src_w, src_h, preserve_alpha)
        exporter.add_frame(np.frombuffer(frame_buf, dtype=np.uint8).reshape((src_h, src_w, 4))[:, :, [2, 1, 0, 3]])
    return exporter.save(output_path)
