"""
Short 1 — Dynamic 3-Mode Presenter + Animation Short Starter
Aspect Ratio: 9:16 Mobile Vertical (1080x1920)
Path contains `/shorts/`, so `--draft` (720x1280) and `--master` (2160x3840) auto-configure 9:16.

Demonstrates:
  - Dynamic phrase/time transitions between `full_character` (hook), `split`
    (58.5% top animation stage + 41.5% studio presenter crossing the split horizon),
    and `full_visual` (100% animation payoff inside mobile safe margins).
  - Independent clipped backgrounds (`MathGridBackground` above, `StudioRoomBackdrop` below).
"""

import math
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
from engine.audio import AudioAnalyzer, SpeechSyncTrack
from engine.characters import CharacterConfig, PuppetCharacter
from engine.environment import MathGridBackground, StudioRoomBackdrop
from engine.scene import ShortsStageComposer, WhipPanTransition, ZoomCutTransition

SHORT_DIR = os.path.dirname(os.path.abspath(__file__))
DURATION = 12.0


class Short1(GameScene):
    LOGICAL_W = 1080
    LOGICAL_H = 1920
    aspect_ratio = "9:16"
    duration = DURATION
    bg_color = (8, 12, 22)

    def __init__(self, **kwargs):
        kwargs.setdefault("width", 1080)
        kwargs.setdefault("height", 1920)
        kwargs.setdefault("fps", 30)
        super().__init__(**kwargs)
        self.scene_length = int(math.ceil(DURATION * self.fps))

    def setup(self):
        # 1. Dual Clipped Backgrounds: Abstract/Math Stage (Top) + Grounded Studio Room (Bottom)
        self.top_bg = MathGridBackground(
            width=self.render_w, height=self.render_h, scale=self.scale,
            vignette=False, spotlight=False,
        )
        self.room_bg = StudioRoomBackdrop(
            width=self.render_w, height=self.render_h, preset="podcast_studio", scale=self.scale,
        )

        # 2. Narration & Lip-Sync (Phase 0/1 output when present)
        narration_json = os.path.join(SHORT_DIR, "audio", "narration_timeline.json")
        if os.path.exists(narration_json):
            self.timeline.load_narration(narration_json)

        audio_clean = os.path.join(SHORT_DIR, "audio", "narration_clean.wav")
        audio_path = audio_clean if os.path.exists(audio_clean) else None
        if audio_path is not None and not getattr(self, "_is_worker_chunk", False):
            self.add_sound(audio_path, start_frame=0, trim_silence=False)
        lipsync_clean = os.path.join(SHORT_DIR, "audio", "narration_clean.lipsync.json")
        lipsync_arg = lipsync_clean if os.path.exists(lipsync_clean) else None
        self.analyzer = AudioAnalyzer(audio_path=audio_path, fps=self.fps)
        self.speech_track = SpeechSyncTrack(
            audio_path=audio_path,
            lipsync_json=lipsync_arg,
            transcript_json=narration_json if os.path.exists(narration_json) else None,
            duration=DURATION,
            fps=max(12, int(self.fps)),
            auto_discover=bool(audio_path),
        )

        # 3. Foreground 3D + 2.5D Studio Presenter (Camera Eye Contact Locked)
        cfg = CharacterConfig(
            use_gl=True,
            enable_3d_body=True,
            enable_25d=True,
            eye_contact_camera=True,
            drop_shadow=False,
        )
        self.character = PuppetCharacter(scale_factor=640, config=cfg, pos=(0.0, 615.0), use_gl=True)
        self.font_title = self.get_font("Oswald", 56, bold=True)
        self.font_body = self.get_font("Inter", 26, bold=True)

        # 4. Dynamic Composition Modes (`full_character` -> `split` -> `full_visual` -> `split`)
        self.stage = ShortsStageComposer(split_ratio=0.585, transition_s=0.45)
        self.stage.add_segment("full_character", 0.0, label="hook")
        self.stage.add_segment("split", 2.2, cut_transition=WhipPanTransition(), timeline=self.timeline, label="explain")
        self.stage.add_segment("full_visual", 6.5, cut_transition=ZoomCutTransition(), timeline=self.timeline, label="payoff")
        self.stage.add_segment("split", 9.5, cut_transition=WhipPanTransition(), timeline=self.timeline, label="wrapup")

        # 5. Eliminate Dead Air with Pause-Aware Micro-Motion (camera_drift=False locks text cards)
        self.enable_micro_motion(preset="subtle", analyzer=self.analyzer, camera_drift=False)

    def _draw_top_visuals(self, surface, state):
        sx, sy, sw, sh = state.top_rect
        cx, cy = sx + sw * 0.5, sy + sh * 0.48
        pulse = 1.0 + 0.08 * math.sin(self.t * 3.0)
        self.draw_card(
            rect=(sx + 24, sy + 20, sw - 48, max(160.0, sh - 60)),
            bg_color=(16, 22, 38), border_color=(56, 189, 248),
            border_radius=20, border_width=1.8, alpha=0.86 * state.top_alpha,
        )
        self.draw_glow_circle(
            center=(cx, cy), radius=85.0 * pulse,
            color=(56, 189, 248), glow_radius=72.0, alpha=0.90 * state.top_alpha,
        )
        self.draw_text(
            "VISUAL CONCEPT STAGE",
            pos=(cx, sy + 68),
            font="Oswald", size=44, color=(240, 246, 255),
            anchor="center", bold=True, alpha=state.top_alpha,
        )

    def draw(self, f: int):
        _ = self.micro_motion(f)
        self.clear()

        self.character.animate_idle(self.t, thinking_weight=0.0)
        expr_data = self.speech_track.sample_expression(self.t)
        self.character.set_continuous_expression(
            weights=expr_data["weights"],
            smile_bias=expr_data["smile_bias"],
            lock_thinking_arm=True,
        )
        self.character.speak_at(
            self.t,
            self.speech_track,
            intensity=1.0,
            gestures=True,
            nod=True,
            blink=True,
            yaw_sway=0.07,
            lock_lower_body=True,
        )

        self.stage.render(
            self, self.t,
            draw_top_bg=lambda surf, st: self.top_bg.draw(surf, f),
            draw_top_content=self._draw_top_visuals,
            draw_bottom_bg=lambda surf, st: self.room_bg.draw(surf, f, time_sec=self.t, y_top=st.split_y * self.scale),
            character=self.character,
            head_shadow_alpha=0.0,
        )


if __name__ == "__main__":
    Short1.run()
