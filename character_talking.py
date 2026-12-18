"""Full-body 3D Gridnum host speaking to ``scene_7.wav`` with synced visemes, expressions, and gestures.

Run with standard GameScene CLI flags:
    python character_talking.py --draft
    python character_talking.py --fhd
    python character_talking.py --profile-sample 8
"""

import json
import math
import os
import sys
import wave
from typing import Any, Dict, Optional

import skia

ROOT = os.path.dirname(os.path.abspath(__file__))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from clients.gridnum._brand.backgrounds import aurora_studio
from clients.gridnum._brand.characters import GRIDNUM_HOST_COMPOSITE
from clients.gridnum._brand.palette import STUDIO_GLACIER, STUDIO_SAPPHIRE
from clients.gridnum.videos.all_of_maths.scenes._shared import (
    draw_studio_glow_circle,
    draw_void_backdrop,
    get_video_host_config,
)
from engine import GameScene
from engine.audio.speech_sync import SpeechSyncTrack
from engine.characters import PuppetCharacter, draw_studio_composited_character

AUDIO_PATH = os.path.join(ROOT, "scene_7.wav")
LIPSYNC_PATH = os.path.join(ROOT, "scene_7.lipsync.json")
CLEAN_TIMELINE_PATH = os.path.join(
    ROOT, "clients", "gridnum", "videos", "all_of_maths", "audio", "scene_7_timeline.json"
)


def _wav_duration_sec(wav_path: str) -> float:
    """Returns exact WAV duration in seconds."""
    with wave.open(wav_path, "rb") as wf:
        return float(wf.getnframes()) / float(max(1, wf.getframerate()))


def _load_aligned_timeline(wav_path: str, timeline_path: str) -> Optional[Dict[str, Any]]:
    """Loads ``scene_7_timeline.json`` aligned by leading-silence offset for ``scene_7.wav``."""
    if not os.path.exists(timeline_path):
        return None
    with open(timeline_path, "r", encoding="utf-8") as fh:
        data = json.load(fh)
    # ``scene_7_clean.wav`` trims ~0.195s of leading silence compared to root ``scene_7.wav``.
    clean_wav = os.path.join(os.path.dirname(timeline_path), "scene_7_clean.wav")
    offset_s = max(0.0, _wav_duration_sec(wav_path) - _wav_duration_sec(clean_wav)) * 0.47 if os.path.exists(clean_wav) else 0.0
    if offset_s > 1e-4:
        for key in ("words", "phrases", "silence_gaps"):
            for item in data.get(key) or []:
                if "start" in item:
                    item["start"] = round(float(item["start"]) + offset_s, 4)
                if "end" in item:
                    item["end"] = round(float(item["end"]) + offset_s, 4)
    return data


def _ensure_lipsync_json(wav_path: str, lipsync_path: str) -> str:
    """Ensures a duration-matched phonetic Rhubarb `.lipsync.json` exists alongside ``wav_path``."""
    if os.path.exists(lipsync_path):
        return lipsync_path
    SpeechSyncTrack.run_rhubarb(wav_path, output_json=lipsync_path, recognizer="phonetic")
    return lipsync_path


class CharacterTalkingScene(GameScene):
    """Full-character 3D presenter speaking directly to ``scene_7.wav`` with synced hand gestures."""

    FPS = 30

    def setup(self) -> None:
        if not os.path.exists(AUDIO_PATH):
            raise FileNotFoundError(f"Missing narration WAV: {AUDIO_PATH}")

        dur_s = _wav_duration_sec(AUDIO_PATH)
        self.total_duration_s = dur_s + 0.35
        self.scene_length = max(1, int(math.ceil(self.total_duration_s * max(1, int(self.fps)))))

        self.add_sound(AUDIO_PATH, start_frame=0, trim_silence=False)
        self.enable_micro_motion(preset="cinematic", amplitude=0.55, pause_gain=0.80, camera_drift=False)

        self.bg_aurora = aurora_studio(
            width=self.pixel_w,
            height=self.pixel_h,
            scale=self.scale,
            color_b=(10, 12, 18),
            color_a=(20, 24, 34),
            aurora_blooms=(
                ((0.18, 0.18), (44, 58, 92), 0.58, 0.18),
                ((0.84, 0.80), (28, 70, 84), 0.62, 0.16),
                ((0.50, 0.42), (40, 74, 112), 0.44, 0.10),
            ),
            grain_alpha=0.040,
        )

        lipsync_json = _ensure_lipsync_json(AUDIO_PATH, LIPSYNC_PATH)
        timeline_data = _load_aligned_timeline(AUDIO_PATH, CLEAN_TIMELINE_PATH)
        self.speech_track = SpeechSyncTrack(
            audio_path=AUDIO_PATH,
            lipsync_json=lipsync_json,
            transcript_json=timeline_data,
            fps=max(12, int(self.fps)),
        )

        host_cfg = get_video_host_config(head_yaw=0.0, body_yaw=0.02, light_angle=-135.0)
        self.host = PuppetCharacter(scale_factor=490.0, config=host_cfg, use_gl=True)
        self.host.x = self.CX
        self.host.y = 492.0

    def _draw_floor_contact_shadow(self, cx_px: float, foot_y_px: float, sc: float) -> None:
        """Draws a soft radial studio floor anchor beneath the full-body character's shoes."""
        canvas = self.screen.canvas
        rx = 155.0 * sc
        ry = 24.0 * sc
        canvas.save()
        canvas.translate(float(cx_px), float(foot_y_px))
        canvas.scale(1.0, ry / max(1.0, rx))
        shader = skia.GradientShader.MakeRadial(
            center=(0.0, 0.0),
            radius=float(rx),
            colors=[
                skia.ColorSetARGB(120, 4, 6, 12),
                skia.ColorSetARGB(48, 4, 6, 12),
                skia.ColorSetARGB(0, 4, 6, 12),
            ],
            positions=[0.0, 0.52, 1.0],
        )
        canvas.drawCircle(0.0, 0.0, float(rx), skia.Paint(Shader=shader, AntiAlias=True))
        canvas.restore()

    def draw(self, frame: int) -> None:
        t_sec = frame / float(max(1, self.fps))
        self.micro_motion(frame)

        sc = self.scale
        draw_void_backdrop(self.screen)
        self.bg_aurora.draw(self.screen, frame)

        # Dynamic expression + eye-contact lip-sync + natural talking arm/hand gestures
        expr_data = self.speech_track.sample_expression(t_sec)
        self.host.set_continuous_expression(
            weights=expr_data["weights"],
            smile_bias=expr_data["smile_bias"],
            lock_thinking_arm=True,
        )
        self.host.x = self.CX
        self.host.y = 492.0
        self.host.animate_idle(t_sec, thinking_weight=0.0)
        self.host.set_yaw(head_yaw=0.0, body_yaw=0.02)
        self.host.speak_at(
            t_sec,
            self.speech_track,
            intensity=0.98,
            gestures=True,
            nod=True,
            blink=True,
            yaw_sway=0.07,
            lock_lower_body=True,
        )

        # Studio stage glow + subtle floor pool so full legs & shoes separate cleanly from backdrop
        canvas = self.screen.canvas
        draw_studio_glow_circle(canvas, self.CX * sc, 450.0 * sc, 410.0 * sc, STUDIO_SAPPHIRE, alpha=0.14)
        draw_studio_glow_circle(canvas, (self.CX + 32.0) * sc, 395.0 * sc, 280.0 * sc, STUDIO_GLACIER, alpha=0.09)
        draw_studio_glow_circle(canvas, self.CX * sc, 940.0 * sc, 260.0 * sc, STUDIO_SAPPHIRE, alpha=0.12)
        self._draw_floor_contact_shadow(self.CX * sc, 976.0 * sc, sc)

        with self.logical_canvas():
            draw_studio_composited_character(
                self.host,
                self.screen,
                camera=None,
                opacity=1.0,
                saturation=GRIDNUM_HOST_COMPOSITE["saturation"],
                exposure=GRIDNUM_HOST_COMPOSITE["exposure"],
                ambient_rgb=GRIDNUM_HOST_COMPOSITE["ambient_rgb"],
                ambient_lift=GRIDNUM_HOST_COMPOSITE["ambient_lift"],
                key_rim_color=STUDIO_GLACIER,
                key_rim_alpha=GRIDNUM_HOST_COMPOSITE["key_rim_alpha"],
                fill_rim_color=STUDIO_SAPPHIRE,
                fill_rim_alpha=GRIDNUM_HOST_COMPOSITE["fill_rim_alpha"],
                bottom_fade_frac=0.0,
                bottom_fade_alpha=0,
                backdrop_shadow_alpha=GRIDNUM_HOST_COMPOSITE["backdrop_shadow_alpha"],
                tint_rgb=GRIDNUM_HOST_COMPOSITE["tint_rgb"],
            )


if __name__ == "__main__":
    CharacterTalkingScene.run()
