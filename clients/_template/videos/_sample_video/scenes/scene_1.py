"""
Scene 1 — Starter Explainer Scene.
Aspect Ratio: 16:9 Landscape (1920x1080)
Demonstrates project-local audio/planning/cues paths and SceneTimeline choreography.
"""

import os
import sys

# Auto-discover engine repository root
_root = os.path.abspath(__file__)
while _root != os.path.dirname(_root):
    _root = os.path.dirname(_root)
    if os.path.isdir(os.path.join(_root, "engine")):
        if _root not in sys.path:
            sys.path.insert(0, _root)
        break

from engine import GameScene
from engine.audio.speech_sync import SpeechSyncTrack
from engine.characters import CharacterConfig, PuppetCharacter, draw_studio_composited_character
from engine.environment import MathGridBackground

PROJECT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


class Scene1(GameScene):
    def setup(self):
        # 1. Background Grid & Typography (clean gridless/vignette-free void)
        self.bg = MathGridBackground(
            width=self.W, height=self.H, scale=self.scale,
            vignette=False, spotlight=False,
        )
        self.font_title = self.get_font("Oswald", 52, bold=True)
        self.font_body = self.get_font("Inter", 28)

        # 2. Narration Ingest & Lip-Sync (Phase 1 output when present)
        narration_json = os.path.join(PROJECT_DIR, "audio", "narration_timeline.json")
        if os.path.exists(narration_json):
            self.timeline.load_narration(narration_json)
        clean_wav = os.path.join(PROJECT_DIR, "audio", "narration_clean.wav")
        audio_arg = clean_wav if os.path.exists(clean_wav) else None
        if audio_arg is not None and not getattr(self, "_is_worker_chunk", False):
            self.add_sound(audio_arg, start_frame=0, trim_silence=False)
        lipsync_json = os.path.join(PROJECT_DIR, "audio", "narration_clean.lipsync.json")
        self.speech_track = SpeechSyncTrack(
            audio_path=audio_arg,
            lipsync_json=lipsync_json if os.path.exists(lipsync_json) else None,
            transcript_json=narration_json if os.path.exists(narration_json) else None,
            duration=8.0,
            fps=max(12, int(self.fps)),
            auto_discover=bool(audio_arg),
        )

        # 3. 3D + 2.5D Studio Host Anchor
        host_cfg = CharacterConfig(
            use_gl=True,
            enable_3d_body=True,
            enable_25d=True,
            eye_contact_camera=True,
            drop_shadow=False,
            head_yaw=0.04,
            body_yaw=0.03,
        )
        self.anchor_char = PuppetCharacter(scale_factor=560.0, config=host_cfg, use_gl=True)
        self.anchor_char.x = 420.0
        self.anchor_char.y = 780.0

        self.timeline.add_action("intro", duration=2.0, ease="easeOut")
        self.timeline.add_action("card_reveal", duration=2.5, ease="spring")

        # 4. Dead-Air Micro-Motion (camera_drift=False keeps fixed UI cards drift-free)
        self.enable_micro_motion(preset="subtle", camera_drift=False)

    def draw(self, f: int):
        t_sec = f / float(max(1, int(self.fps)))
        _ = self.micro_motion(f)
        self.clear()
        self.bg.draw(self.screen)

        # Studio presenter with sentence-synced FACS expressions + camera eye contact
        self.anchor_char.animate_idle(t_sec, thinking_weight=0.0)
        self.anchor_char.set_yaw(head_yaw=0.04, body_yaw=0.03)
        expr_data = self.speech_track.sample_expression(t_sec)
        self.anchor_char.set_continuous_expression(
            weights=expr_data["weights"],
            smile_bias=expr_data["smile_bias"],
            lock_thinking_arm=True,
        )
        self.anchor_char.speak_at(
            t_sec,
            self.speech_track,
            intensity=0.96,
            gestures=True,
            nod=True,
            blink=True,
            yaw_sway=0.06,
            lock_lower_body=True,
        )
        with self.logical_canvas():
            draw_studio_composited_character(self.anchor_char, self.screen, camera=None, opacity=1.0)

        title_y = self.timeline.interpolate("intro", 70.0, 120.0, f, ease="easeOut")
        title_alpha = self.timeline.interpolate("intro", 0.0, 1.0, f)
        if title_alpha > 0.01:
            self.draw_text(
                "ANTIGRAVITY STUDIO",
                pos=(1240, title_y),
                font="Oswald",
                size=52,
                color=(0, 229, 255),
                anchor="center",
                bold=True,
                alpha=title_alpha,
            )

        p_card = self.timeline.progress("card_reveal", f)
        if p_card > 0.01:
            scale = self.timeline.interpolate("card_reveal", 0.85, 1.0, f, ease="spring")
            card_alpha = min(1.0, p_card * 1.5)
            cw, ch = 920 * scale, 520 * scale
            cx, cy = 1240 - cw / 2.0, 560 - ch / 2.0
            self.draw_card(
                rect=(cx, cy, cw, ch),
                bg_color=(18, 24, 40),
                border_color=(45, 60, 85),
                border_radius=16,
                alpha=card_alpha,
            )


if __name__ == "__main__":
    Scene1.run()
