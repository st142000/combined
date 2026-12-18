"""
Block: PuppetPresenterBeat
Renders a rigged character (PuppetCharacter) presenting with live
narration-synced lip sync. This is the unique engine moat — only combined
has a full 2D puppet rig + acoustic formant lip sync built in.
"""
from __future__ import annotations

from engine.blocks import BlockSpec, register_block
from engine.blocks._helpers import ds, eio, eout, init_block_scene, line_height, wrap_text
from engine.scene.scene import GameScene

__all__ = ["PuppetPresenterBeat"]


@register_block
class PuppetPresenterBeat(GameScene):
    """
    Full-character puppet presenter with auto lip sync.
    Character renders left-of-centre, text card right-of-centre.

    BlockSpec.text slots:
        "headline"      — talking point displayed in right card
        "body"          — supporting text
        "character"     — character module name (default: first available)

    BlockSpec.extras:
        "audio_path"    (str) — WAV file for lip sync (uses procedural if None)
        "emotion"       (str, optional) — "warm" | "happy" | "curious" | "thinking" | "concerned" | "sad" | "angry" | "surprised" | "neutral"
        "expression_timeline" (list, optional) — list of [time_s, emotion_or_weights_dict] cues crossfaded smoothly
        "char_x"        (float, logical px, default -400) — character X in world space
        "char_y"        (float, logical px, default -60)  — character Y in world space
        "scale_factor"  (int, default 230) — character height in world-space logical px
        "accent_key"    (str, default "ACCENT")
        "show_card"     (bool, default True) — show text card right of character
    """

    @classmethod
    def from_spec(cls, spec: BlockSpec, **scene_kwargs) -> "PuppetPresenterBeat":
        return init_block_scene(cls, spec, **scene_kwargs)

    def setup(self) -> None:
        self._do_setup()

    def _do_setup(self) -> None:
        spec = self._spec
        self._headline   = spec.txt("headline", "")
        self._body       = spec.txt("body", "")
        self._char_name  = spec.txt("character", "")
        self._audio_path = spec.ext("audio_path", None)
        self._emotion    = spec.ext("emotion", None)
        self._expr_tl    = spec.ext("expression_timeline", None)
        self._char_x     = float(spec.ext("char_x", -400))
        self._char_y     = float(spec.ext("char_y", -60))
        self._scale_f    = int(spec.ext("scale_factor", 230))
        self._akey       = str(spec.ext("accent_key", "ACCENT"))
        self._show_card  = bool(spec.ext("show_card", True))

        self._font_head = self.get_font("Inter_24pt-Bold.ttf", 46)
        self._font_body = self.get_font("Inter_24pt-Regular.ttf", 30)

        self._accent = spec.color(self._akey, (0, 229, 255))
        self._white  = spec.color("WHITE", (255, 255, 255))
        self._body_c = spec.color("TEXT_BODY", (212, 224, 244))
        self._card   = spec.color("CARD", (12, 18, 34))
        self._border = spec.color("BORDER", (28, 40, 68))

        from engine.audio.speech_sync import SpeechSyncTrack
        try:
            self._sync = SpeechSyncTrack(
                audio_path=self._audio_path,
                fps=max(1, self.fps or 30),
                auto_discover=True,
                seed=42,
            )
        except Exception:
            self._sync = None

        try:
            from engine.characters import CharacterConfig, PuppetCharacter, resolve_character_config

            raw_cfg = spec.ext("character_config", None)
            if isinstance(raw_cfg, CharacterConfig):
                char_cfg = raw_cfg
            elif isinstance(raw_cfg, dict):
                char_cfg = CharacterConfig.from_dict(raw_cfg)
            else:
                char_cfg = resolve_character_config(
                    client_name=spec.ext("client", None),
                    character_name=self._char_name or spec.ext("character", None),
                    overrides=spec.ext("character_overrides", None),
                )

            self._char = PuppetCharacter(
                x=self._char_x,
                y=self._char_y,
                scale_factor=self._scale_f,
                config=char_cfg,
            )
        except Exception:
            self._char = None

        self._setup_done = True

    def draw(self, frame: int) -> None:
        if not self._setup_done:
            self._do_setup()
        self.clear()
        self._update_puppet(frame)
        if self._char is not None:
            self._char.draw(self.screen, self.camera)
        if self._show_card:
            self._draw_text_card(frame)

    def _resolve_semantic_expression(self, t_sec: float):
        """Maps explicit beat emotion, expression_timeline, or text/punctuation meaning to FACS expression weights."""
        from engine.characters import Expression

        presets = {
            "happy": ({Expression.HAPPY: 0.82, Expression.SURPRISED: 0.08, Expression.NEUTRAL: 0.10}, 0.34, 0.0),
            "warm": ({Expression.NEUTRAL: 0.42, Expression.HAPPY: 0.58}, 0.20, 0.0),
            "confident": ({Expression.NEUTRAL: 0.52, Expression.HAPPY: 0.48}, 0.16, 0.0),
            "curious": ({Expression.NEUTRAL: 0.22, Expression.THINKING: 0.52, Expression.SURPRISED: 0.26}, -0.10, 0.005),
            "thinking": ({Expression.NEUTRAL: 0.26, Expression.THINKING: 0.62, Expression.SURPRISED: 0.12}, -0.12, 0.004),
            "concerned": ({Expression.NEUTRAL: 0.28, Expression.SAD: 0.48, Expression.THINKING: 0.24}, -0.26, 0.0),
            "sad": ({Expression.SAD: 0.78, Expression.NEUTRAL: 0.22}, -0.40, 0.0),
            "angry": ({Expression.ANGRY: 0.75, Expression.NEUTRAL: 0.25}, -0.34, 0.0),
            "surprised": ({Expression.SURPRISED: 0.78, Expression.HAPPY: 0.12, Expression.NEUTRAL: 0.10}, 0.08, 0.0),
            "neutral": ({Expression.NEUTRAL: 0.72, Expression.HAPPY: 0.28}, 0.06, 0.0),
        }

        def _parse_entry(item):
            if isinstance(item, dict):
                w = {(Expression[k.upper()] if isinstance(k, str) else k): float(v) for k, v in item.items()}
                return w, None, 0.0
            key = str(item or "warm").strip().lower()
            return presets.get(key, presets["warm"])

        if isinstance(self._expr_tl, (list, tuple)) and len(self._expr_tl) > 0:
            anchors = []
            for row in self._expr_tl:
                if isinstance(row, (list, tuple)) and len(row) >= 2:
                    w, sb, br = _parse_entry(row[1])
                    anchors.append((float(row[0]), w, sb, br))
            if anchors:
                anchors.sort(key=lambda r: r[0])
                cur_w, cur_sb, cur_br = dict(anchors[0][1]), anchors[0][2], anchors[0][3]
                all_keys = {k for _, wk, _, _ in anchors for k in wk}
                cur_w = {k: cur_w.get(k, 0.0) for k in all_keys}
                fade_s = 0.55
                for tb, wb, sb, br in anchors[1:]:
                    u = eio(min(1.0, max(0.0, (t_sec - (tb - fade_s * 0.45)) / fade_s)))
                    if u > 0.0:
                        cur_w = {k: cur_w.get(k, 0.0) * (1.0 - u) + wb.get(k, 0.0) * u for k in all_keys}
                        if cur_sb is not None and sb is not None:
                            cur_sb = cur_sb * (1.0 - u) + sb * u
                        elif sb is not None:
                            cur_sb = sb
                        cur_br = cur_br * (1.0 - u) + br * u
                return cur_w, cur_sb, cur_br

        if self._emotion:
            return _parse_entry(self._emotion)

        txt = f"{self._headline} {self._body}".lower()
        if "?" in txt or any(w in txt for w in ("why ", "how ", "what if", "mystery", "unknown")):
            return presets["curious"]
        if any(w in txt for w in ("fail", "error", "slow", "risk", "broken", "gap", "problem", "lost")):
            return presets["concerned"]
        if "!" in txt or any(w in txt for w in ("fast", "win", "breakthrough", "solve", "accuracy", "launch")):
            return presets["happy"]
        return presets["warm"]

    def _update_puppet(self, frame: int) -> None:
        if self._char is None:
            return
        t_sec = frame / float(max(1, self.fps or 30))
        if hasattr(self._char, "animate_idle"):
            self._char.animate_idle(t_sec, thinking_weight=0.0)
        if hasattr(self._char, "set_continuous_expression"):
            w, sb, br = self._resolve_semantic_expression(t_sec)
            self._char.set_continuous_expression(w, brow_lift_R=br, smile_bias=sb, lock_thinking_arm=True)
        if self._sync is not None:
            if hasattr(self._char, "speak_at"):
                self._char.speak_at(
                    t_sec, self._sync, intensity=1.0, gestures=True, nod=True, blink=True, lock_lower_body=True,
                )
            elif hasattr(self._char, "apply_speech_sample"):
                self._char.apply_speech_sample(self._sync.sample(t_sec))

    def _draw_text_card(self, frame: int) -> None:
        import skia
        appear = 10
        t = eout(min(1.0, max(0.0, frame - appear) / 20))
        if t <= 0.0:
            return
        alpha = int(255 * t)

        x = self.render_w // 2 + self.s(20)
        w = self.render_w // 2 - self.s(60)
        pad = self.s(28)
        max_w = max(self.s(80), w - pad * 2)

        head_lines = wrap_text(self._font_head, self._headline, max_w) if self._headline else []
        body_lines = wrap_text(self._font_body, self._body, max_w) if self._body else []
        head_stride = line_height(self._font_head, 1.2)
        body_stride = line_height(self._font_body, 1.32)
        needed_h = pad * 2 + len(head_lines) * head_stride + (self.s(16) + len(body_lines) * body_stride if body_lines else 0)
        h = max(self.s(280), int(needed_h))
        y = self.render_h // 2 - h // 2

        rect = skia.Rect.MakeXYWH(x, y, w, h)
        p_card = skia.Paint(AntiAlias=True)
        p_card.setColor(skia.Color(self._card[0], self._card[1], self._card[2], alpha))
        self.canvas.drawRoundRect(rect, self.s(14), self.s(14), p_card)

        p_brd = skia.Paint(AntiAlias=True)
        p_brd.setColor(skia.Color(self._border[0], self._border[1], self._border[2], alpha // 2))
        p_brd.setStyle(skia.Paint.kStroke_Style)
        p_brd.setStrokeWidth(self.s(1))
        self.canvas.drawRoundRect(rect, self.s(14), self.s(14), p_brd)

        for ta, tw, blur in [(60, self.s(8), self.s(6.0)), (200, self.s(4), 0.0), (255, self.s(2), 0.0)]:
            lp = skia.Paint(AntiAlias=True)
            lp.setColor(skia.Color(self._accent[0], self._accent[1], self._accent[2], int(ta * t)))
            lp.setStrokeWidth(tw)
            lp.setStyle(skia.Paint.kStroke_Style)
            if blur > 0:
                lp.setMaskFilter(skia.MaskFilter.MakeBlur(skia.kNormal_BlurStyle, float(blur)))
            self.canvas.drawLine(x + self.s(16), y, x + w - self.s(16), y, lp)

        ty = y + pad
        if head_lines:
            hp = skia.Paint(Color=skia.Color(self._white[0], self._white[1], self._white[2], alpha))
            for li, line in enumerate(head_lines):
                ds(self.canvas, self._font_head, line, x + pad, ty + li * head_stride, hp, anchor="topleft")
            ty += len(head_lines) * head_stride + self.s(16)
        if body_lines:
            t_b = eio(min(1.0, max(0.0, frame - 20) / 18))
            bp = skia.Paint(Color=skia.Color(
                self._body_c[0], self._body_c[1], self._body_c[2], int(220 * t_b)
            ))
            for li, line in enumerate(body_lines):
                ds(self.canvas, self._font_body, line, x + pad, ty + li * body_stride, bp, anchor="topleft")
