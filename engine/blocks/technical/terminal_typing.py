"""
Block: TerminalTypingScene
Animated terminal / CLI output scene. Types commands and responses character
by character with blinking cursor. Dark terminal aesthetic.
"""
from __future__ import annotations

from engine.blocks import BlockSpec, register_block
from engine.blocks._helpers import ds, init_block_scene
from engine.scene.scene import GameScene

__all__ = ["TerminalTypingScene"]


@register_block
class TerminalTypingScene(GameScene):
    """
    Simulates a terminal: prompt lines type out, responses appear line by line.

    BlockSpec.text slots:
        "title"        — window bar label (e.g. "bash", "zsh", "PowerShell")
        "session"      — full session text (newline-separated lines)
                         Prefix prompt lines with "$ " to style them differently.

    BlockSpec.extras:
        "chars_per_frame" (int, default 3)   — typing speed
        "prompt_color"    (str, "ACCENT")    — palette key for prompt lines
        "cursor_blink_hz" (float, default 2.0)
    """

    @classmethod
    def from_spec(cls, spec: BlockSpec, **scene_kwargs) -> "TerminalTypingScene":
        return init_block_scene(cls, spec, **scene_kwargs)

    def setup(self) -> None:
        self._do_setup()

    def _do_setup(self) -> None:
        spec = self._spec
        self._title      = spec.txt("title", "terminal")
        raw              = spec.txt("session", "$ echo hello\nhello")
        self._lines      = raw.split("\n")[:18] or [""]
        self._cpf        = max(1, int(spec.ext("chars_per_frame", 3)))
        self._pkey       = str(spec.ext("prompt_color", "ACCENT"))
        self._blink_hz   = float(spec.ext("cursor_blink_hz", 2.0))

        self._font_mono  = self.get_font("JetBrainsMono-Regular.ttf", 26)
        self._font_title = self.get_font("Inter_24pt-Regular.ttf", 20)

        self._accent = spec.color(self._pkey, (0, 229, 255))
        self._white  = spec.color("WHITE", (255, 255, 255))
        self._muted  = spec.color("MUTED", (138, 160, 194))
        self._card   = spec.color("CARD", (8, 12, 24))
        self._border = spec.color("BORDER", (28, 40, 68))

        self._line_starts: list[int] = []
        total = 0
        for line in self._lines:
            self._line_starts.append(total)
            total += len(line) + 1
        self._total_chars = total
        self._setup_done = True

    def draw(self, frame: int) -> None:
        if not self._setup_done:
            self._do_setup()
        self.clear()
        self._draw_terminal_window()
        self._draw_lines(frame)

    def _draw_terminal_window(self) -> None:
        import skia
        pad = self.s(60)
        rect = skia.Rect.MakeLTRB(pad, pad, self.render_w - pad, self.render_h - pad)
        paint = skia.Paint(AntiAlias=True)
        paint.setColor(skia.Color(self._card[0], self._card[1], self._card[2], 250))
        self.canvas.drawRoundRect(rect, self.s(10), self.s(10), paint)

        p2 = skia.Paint(AntiAlias=True)
        p2.setColor(skia.Color(self._border[0], self._border[1], self._border[2], 200))
        p2.setStyle(skia.Paint.kStroke_Style)
        p2.setStrokeWidth(self.s(1))
        self.canvas.drawRoundRect(rect, self.s(10), self.s(10), p2)

        bar_h = self.s(36)
        bar_rect = skia.Rect.MakeLTRB(pad, pad, self.render_w - pad, pad + bar_h)
        bar_paint = skia.Paint(AntiAlias=True)
        bar_paint.setColor(skia.Color(self._border[0], self._border[1], self._border[2], 120))
        self.canvas.drawRoundRect(bar_rect, self.s(10), self.s(10), bar_paint)

        t_paint = skia.Paint(Color=skia.Color(self._muted[0], self._muted[1], self._muted[2], 180))
        ds(self.canvas, self._font_title, self._title, self.render_w * 0.5, pad + bar_h * 0.5, t_paint, anchor="center")

        for idx, col in enumerate([(248, 113, 113), (251, 191, 36), (52, 211, 153)]):
            dp = skia.Paint(Color=skia.Color(*col, 200), AntiAlias=True)
            self.canvas.drawCircle(pad + self.s(18 + idx * 20), pad + bar_h * 0.5, self.s(5), dp)

    def _draw_lines(self, frame: int) -> None:
        import skia
        chars_shown = frame * self._cpf
        line_h = self.s(40)
        x0 = self.s(84)
        y0 = self.s(60) + self.s(74)

        fps = float(max(1, self.fps or 30))
        cursor_on = int((frame / fps) * self._blink_hz * 2.0) % 2 == 0

        last_visible_idx = -1
        for i, _ in enumerate(self._lines):
            if i == 0 or chars_shown > self._line_starts[i]:
                last_visible_idx = i

        for i, line in enumerate(self._lines):
            line_start = self._line_starts[i]
            if i > 0 and chars_shown <= line_start:
                break
            chars_in_line = max(0, min(len(line), chars_shown - line_start))
            partial = line[:chars_in_line]
            y = y0 + i * line_h

            is_prompt = line.startswith("$ ")
            col = self._accent if is_prompt else self._white
            alpha = 240 if is_prompt else 220
            paint = skia.Paint(Color=skia.Color(col[0], col[1], col[2], alpha))
            if partial:
                ds(self.canvas, self._font_mono, partial, x0, y, paint, anchor="baseline")

            if i == last_visible_idx and cursor_on:
                cur_x = x0 + (self._font_mono.measure(partial)[0] if partial else 0.0)
                cp = skia.Paint(Color=skia.Color(self._accent[0], self._accent[1], self._accent[2], 220))
                self.canvas.drawRect(
                    skia.Rect.MakeXYWH(cur_x + self.s(2), y - self.s(22), self.s(14), self.s(26)),
                    cp,
                )
