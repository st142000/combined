"""Shared timing, narration anchoring, cue export, and vector helpers for Gridnum All-of-Maths (Phase 4)."""

import json
import math
import os
import random
import sys
from typing import Any, Dict, Optional, Sequence, Tuple
import skia

ROOT_DIR = os.path.dirname(
    os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))))
)
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

PROJECT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
AUDIO_DIR = os.path.join(PROJECT_DIR, "audio")
PLANNING_DIR = os.path.join(PROJECT_DIR, "planning")
CUES_DIR = os.path.join(PROJECT_DIR, "cues")
RENDERS_DIR = os.path.join(PROJECT_DIR, "renders")

from clients.gridnum._brand.palette import (
    COLOR_BG_VOID,
    COLOR_TEXT_HERO,
    get_luminous_spec,
)
from engine.characters import CharacterConfig, resolve_character_config
from engine.utils.easing import Easing
from engine.utils.math import clamp, lerp_color as _engine_lerp_color


def get_video_host_config(
    *,
    head_yaw: float = 0.04,
    body_yaw: float = 0.03,
    light_angle: float = -135.0,
) -> CharacterConfig:
    """
    Single video-level host wardrobe configuration shared across all scenes of
    ``all_of_maths``: locked Gridnum host identity (face, hair, pewter frames) +
    tailored dark obsidian suit with muted glacier-cerulean tie.
    """
    return resolve_character_config(
        "gridnum",
        "host",
        wardrobe={
            "outfit": "suit",
            "accent_color": (104, 198, 222),
        },
        overrides={
            "head_yaw": head_yaw,
            "body_yaw": body_yaw,
            "light_angle": light_angle,
            "eye_contact_camera": True,
            "drop_shadow": False,
        },
    )


def clamp01(x: float) -> float:
    """Clamp scalar value into ``[0.0, 1.0]``."""
    return clamp(float(x), 0.0, 1.0)


def lerp(a: float, b: float, t: float) -> float:
    """Linearly interpolate between ``a`` and ``b``."""
    return float(a) + (float(b) - float(a)) * clamp01(t)


def lerp_color(c1: Sequence[int], c2: Sequence[int], t: float) -> Tuple[int, int, int]:
    """Linearly interpolate between two RGB tuples."""
    return _engine_lerp_color(
        (int(c1[0]), int(c1[1]), int(c1[2])),
        (int(c2[0]), int(c2[1]), int(c2[2])),
        clamp01(t),
    )


def ease_in(t: float) -> float:
    """Cubic ease-in curve."""
    return Easing.ease_in_cubic(clamp01(t))


def ease_out(t: float) -> float:
    """Cubic ease-out curve."""
    return Easing.ease_out_cubic(clamp01(t))


def ease_io(t: float) -> float:
    """Smoothstep Hermite ease-in-out curve."""
    return Easing.smooth_step(clamp01(t))


ease_in_out = ease_io


def ease_overshoot(t: float) -> float:
    """Cubic ease-out with gentle studio overshoot."""
    u = clamp01(t)
    return 1.0 - (1.0 - u) ** 3 + 0.14 * math.sin(u * math.pi)


def frame_window(frame: int, start: float, dur: float) -> float:
    """Normalized progress ``[0.0, 1.0]`` over a frame interval."""
    return clamp01((float(frame) - float(start)) / max(1.0, float(dur)))


def sec_window(time_s: float, start_s: float, dur_s: float) -> float:
    """Normalized progress ``[0.0, 1.0]`` over a time window in seconds."""
    return clamp01((float(time_s) - float(start_s)) / max(1e-4, float(dur_s)))


def fade(frame: int, fi_s: float, fi_d: float, fo_s: Optional[float] = None, fo_d: float = 0.0) -> float:
    """Smooth fade-in and optional fade-out envelope over frame range."""
    if frame < fi_s:
        return 0.0
    if frame < fi_s + fi_d:
        return ease_out((frame - fi_s) / max(1.0, float(fi_d)))
    if fo_s is None or frame < fo_s:
        return 1.0
    if frame < fo_s + fo_d:
        return 1.0 - ease_out((frame - fo_s) / max(1.0, float(fo_d)))
    return 0.0


def load_scene_offset(scene_num: int) -> Dict[str, Any]:
    """Read calibrated scene timing metadata from ``audio/scene_offsets.json``."""
    offsets_path = os.path.join(AUDIO_DIR, "scene_offsets.json")
    with open(offsets_path, "r", encoding="utf-8") as fh:
        entries = json.load(fh)
    for row in entries:
        if int(row["scene"]) == int(scene_num):
            return row
    raise KeyError(f"Scene {scene_num} not found in {offsets_path}")


def setup_scene_narration(scene: Any, scene_num: int, attach_audio: bool = True, include_bridge_pad: bool = True) -> Dict[str, Any]:
    """
    Configure ``scene.scene_length``, load ``scene_<N>_timeline.json`` into
    ``scene.timeline``, and attach cleaned Phase 1 audio (without trimming).
    """
    info = load_scene_offset(scene_num)
    fps = int(getattr(scene, "fps", 30) or 30)
    dur_s = float(info["duration_s"])
    pad_s = float(info.get("pad_after_s", 0.0)) if include_bridge_pad else 0.0
    total_s = dur_s + pad_s
    scene.scene_length = max(1, int(round(total_s * fps)))

    tl_path = os.path.join(AUDIO_DIR, info["timeline"])
    if os.path.exists(tl_path) and hasattr(scene, "timeline"):
        scene.timeline.load_narration(tl_path)

    wav_path = os.path.join(AUDIO_DIR, info["wav"])
    if attach_audio and os.path.exists(wav_path):
        scene.add_sound(wav_path, start_frame=0, trim_silence=False)

    return {
        "duration_s": dur_s,
        "pad_after_s": pad_s,
        "total_s": total_s,
        "total_frames": scene.scene_length,
        "timeline_path": tl_path,
        "wav_path": wav_path,
        "info": info,
    }


def save_scene_cues(scene: Any, scene_num: int) -> str:
    """Persist passive animation cues to ``cues/scene_<N>_cues.json`` cleanly on setup."""
    os.makedirs(CUES_DIR, exist_ok=True)
    out_path = os.path.join(CUES_DIR, f"scene_{int(scene_num)}_cues.json")
    scene.export_cue_sheet(out_path, fmt="json")
    return out_path


def draw_luminous_path(
    canvas: skia.Canvas,
    path: skia.Path,
    color: Tuple[int, int, int],
    base_width: float,
    alpha: float = 1.0,
    scale: float = 1.0,
    path_effect: Optional[skia.PathEffect] = None,
) -> None:
    """Render 4-tier luminous vector synthesis (Bloom -> Aura -> Core -> Centerline) along ``path``."""
    alpha_f = clamp01(alpha)
    if alpha_f <= 0.002:
        return
    spec = get_luminous_spec(color=color, scale=scale, base_width=base_width)
    tier_alphas = {"bloom": 0.22, "aura": 0.48, "core": 0.96, "centerline": 0.90}
    for tier_name in ("bloom", "aura", "core", "centerline"):
        cfg = spec[tier_name]
        tier_rgb = COLOR_TEXT_HERO if tier_name == "centerline" else color
        paint = skia.Paint(
            Color=skia.ColorSetARGB(int(255 * tier_alphas[tier_name] * alpha_f), *tier_rgb[:3]),
            Style=skia.Paint.kStroke_Style,
            StrokeWidth=float(cfg["width"]),
            StrokeCap=skia.Paint.kRound_Cap,
            StrokeJoin=skia.Paint.kRound_Join,
            AntiAlias=True,
        )
        if cfg["blur"] > 0.0:
            paint.setMaskFilter(skia.MaskFilter.MakeBlur(skia.kNormal_BlurStyle, float(cfg["blur"])))
        if path_effect is not None:
            paint.setPathEffect(path_effect)
        canvas.drawPath(path, paint)


def draw_studio_glow_circle(
    canvas: skia.Canvas,
    cx: float,
    cy: float,
    radius: float,
    color: Tuple[int, int, int],
    alpha: float = 1.0,
) -> None:
    """Draw additive soft radial studio glow with zero murky dark edges."""
    a = clamp01(alpha)
    if a <= 0.002 or radius <= 1.0:
        return
    shader = skia.GradientShader.MakeRadial(
        center=(float(cx), float(cy)),
        radius=float(radius),
        colors=[
            skia.ColorSetARGB(int(125 * a), color[0], color[1], color[2]),
            skia.ColorSetARGB(int(42 * a), color[0], color[1], color[2]),
            skia.ColorSetARGB(0, color[0], color[1], color[2]),
        ],
        positions=[0.0, 0.45, 1.0],
    )
    canvas.drawCircle(
        float(cx),
        float(cy),
        float(radius),
        skia.Paint(Shader=shader, AntiAlias=True, BlendMode=skia.BlendMode.kPlus),
    )


def draw_luminous_gradient_path(
    canvas: skia.Canvas,
    path: skia.Path,
    p1: Tuple[float, float],
    p2: Tuple[float, float],
    colors: Sequence[Tuple[int, int, int]],
    base_width: float,
    alpha: float = 1.0,
    scale: float = 1.0,
    path_effect: Optional[skia.PathEffect] = None,
) -> None:
    """Render 4-tier luminous vector synthesis with a smooth multi-stop linear color ramp."""
    alpha_f = clamp01(alpha)
    if alpha_f <= 0.002 or len(colors) < 2:
        return
    n = len(colors)
    stops_pos = [float(i) / float(n - 1) for i in range(n)]
    pts = [skia.Point(float(p1[0]), float(p1[1])), skia.Point(float(p2[0]), float(p2[1]))]
    spec = get_luminous_spec(color=colors[0], scale=scale, base_width=base_width)
    tier_alphas = {"bloom": 0.22, "aura": 0.48, "core": 0.96, "centerline": 0.85}
    for tier_name in ("bloom", "aura", "core", "centerline"):
        cfg = spec[tier_name]
        ta = tier_alphas[tier_name] * alpha_f
        paint = skia.Paint(
            Style=skia.Paint.kStroke_Style,
            StrokeWidth=float(cfg["width"]),
            StrokeCap=skia.Paint.kRound_Cap,
            StrokeJoin=skia.Paint.kRound_Join,
            AntiAlias=True,
        )
        if tier_name == "centerline":
            paint.setColor(skia.ColorSetARGB(int(255 * ta), *COLOR_TEXT_HERO[:3]))
        else:
            paint.setShader(skia.GradientShader.MakeLinear(
                pts,
                [skia.ColorSetARGB(int(255 * ta), *c[:3]) for c in colors],
                stops_pos,
            ))
        if cfg["blur"] > 0.0:
            paint.setMaskFilter(skia.MaskFilter.MakeBlur(skia.kNormal_BlurStyle, float(cfg["blur"])))
        if path_effect is not None:
            paint.setPathEffect(path_effect)
        canvas.drawPath(path, paint)


def draw_void_backdrop(surface: Any) -> None:
    """Clear canvas cleanly to Gridnum Cosmic Obsidian Void without radial dark vignettes."""
    surface.fill(COLOR_BG_VOID)
