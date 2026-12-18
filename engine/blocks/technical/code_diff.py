"""
Block: CodeDiffWalkthrough
Animated code block with line-by-line highlight sweep and diff +/- annotations.
Use for before/after code comparisons, API migrations, bug fix reveals.
"""
from __future__ import annotations

import re
from engine.blocks import BlockSpec, register_block
from engine.blocks._helpers import ds, eout, init_block_scene
from engine.scene.scene import GameScene

__all__ = ["CodeDiffWalkthrough"]

_TOKEN_RE = re.compile(r'#.*$|"(?:\\.|[^"])*"|\'(?:\\.|[^\'])*\'|\s+|[^\s#"\']+|\S')

_KEYWORD_COLOR  = (86, 156, 214)   # blue
_STRING_COLOR   = (206, 145, 120)  # orange-brown
_COMMENT_COLOR  = (106, 153, 85)   # green
_NUMBER_COLOR   = (181, 206, 168)  # light green
_DEFAULT_COLOR  = (212, 212, 212)  # light grey

_PYTHON_KW = {
    "def", "class", "import", "from", "return", "if", "else", "elif",
    "for", "while", "in", "not", "and", "or", "True", "False", "None",
    "with", "as", "try", "except", "raise", "yield", "async", "await",
    "lambda", "pass", "break", "continue", "del", "global", "nonlocal",
}


def _token_color(token: str) -> tuple:
    """Resolve minimal Python syntax highlight color for *token*."""
    if token.startswith("#"):
        return _COMMENT_COLOR
    stripped = token.rstrip(",.;:()[]{}")
    if stripped in _PYTHON_KW:
        return _KEYWORD_COLOR
    if (token.startswith('"') and token.endswith('"')) or (
        token.startswith("'") and token.endswith("'")
    ):
        return _STRING_COLOR
    try:
        float(token.rstrip(",.;:()[]"))
        return _NUMBER_COLOR
    except ValueError:
        pass
    return _DEFAULT_COLOR


@register_block
class CodeDiffWalkthrough(GameScene):
    """
    Displays up to 20 lines of code with animated line-by-line highlight sweep.
    Supports diff mode: lines prefixed '+' (green) or '-' (red).

    BlockSpec.text slots:
        "title"       — optional header label (e.g. "Before → After")
        "code"        — raw code string (newline-separated lines)
        "lang"        — language hint for label badge (e.g. "Python", "TypeScript")

    BlockSpec.extras:
        "highlight_line"  (int, default -1) — line to hold highlight on (-1 = sweep all)
        "frames_per_line" (int, default 6)  — sweep speed
        "diff_mode"       (bool, default False) — colour +/- prefixed lines
        "accent_key"      (str, default "ACCENT")
    """

    @classmethod
    def from_spec(cls, spec: BlockSpec, **scene_kwargs) -> "CodeDiffWalkthrough":
        return init_block_scene(cls, spec, **scene_kwargs)

    def setup(self) -> None:
        self._do_setup()

    def _do_setup(self) -> None:
        spec = self._spec
        self._title      = spec.txt("title", "")
        raw_code         = spec.txt("code", "# paste your code here\nprint('hello')")
        self._lines      = raw_code.split("\n")[:20]
        self._lang       = spec.txt("lang", "Python")
        self._hl_line    = int(spec.ext("highlight_line", -1))
        self._fpl        = max(1, int(spec.ext("frames_per_line", 6)))
        self._diff_mode  = bool(spec.ext("diff_mode", False))
        self._akey       = str(spec.ext("accent_key", "ACCENT"))

        self._font_code  = self.get_font("JetBrainsMono-Regular.ttf", 24)
        self._font_title = self.get_font("Inter_24pt-Bold.ttf", 30)
        self._font_badge = self.get_font("Inter_24pt-Bold.ttf", 18)

        self._accent = spec.color(self._akey, (0, 229, 255))
        self._white  = spec.color("WHITE", (255, 255, 255))
        self._muted  = spec.color("MUTED", (138, 160, 194))
        self._card   = spec.color("CARD", (12, 18, 34))
        self._border = spec.color("BORDER", (28, 40, 68))

        try:
            self._font_code.measure("x")[0]
        except Exception:
            self._font_code = self.get_font("Inter_24pt-Regular.ttf", 24)
        self._setup_done = True

    def draw(self, frame: int) -> None:
        if not self._setup_done:
            self._do_setup()
        self.clear()
        self._draw_panel()
        if self._title:
            self._draw_title()
        self._draw_lang_badge()
        self._draw_lines(frame)

    def _draw_panel(self) -> None:
        import skia
        pad = self.s(60)
        rect = skia.Rect.MakeLTRB(pad, pad, self.render_w - pad, self.render_h - pad)
        paint = skia.Paint(AntiAlias=True)
        paint.setColor(skia.Color(self._card[0], self._card[1], self._card[2], 240))
        self.canvas.drawRoundRect(rect, self.s(14), self.s(14), paint)
        paint2 = skia.Paint(AntiAlias=True)
        paint2.setColor(skia.Color(self._border[0], self._border[1], self._border[2], 180))
        paint2.setStyle(skia.Paint.kStroke_Style)
        paint2.setStrokeWidth(self.s(1))
        self.canvas.drawRoundRect(rect, self.s(14), self.s(14), paint2)

    def _draw_title(self) -> None:
        import skia
        paint = skia.Paint(Color=skia.Color(self._white[0], self._white[1], self._white[2], 220))
        ds(self.canvas, self._font_title, self._title, self.s(84), self.s(108), paint, anchor="baseline")

    def _draw_lang_badge(self) -> None:
        import skia
        badge = f"  {self._lang}  "
        x = self.render_w - self.s(84) - self._font_badge.measure(badge)[0]
        y = self.s(104)
        paint = skia.Paint(Color=skia.Color(self._accent[0], self._accent[1], self._accent[2], 200))
        ds(self.canvas, self._font_badge, badge, x, y, paint, anchor="baseline")

    def _draw_highlighted_line(self, line: str, x0: float, y: float, alpha: int) -> None:
        import skia
        cur_x = float(x0)
        for m in _TOKEN_RE.finditer(line):
            tok = m.group(0)
            if not tok:
                continue
            if not tok.isspace():
                rgb = _token_color(tok)
                p = skia.Paint(Color=skia.Color(rgb[0], rgb[1], rgb[2], alpha))
                ds(self.canvas, self._font_code, tok, cur_x, y, p, anchor="baseline")
            cur_x += self._font_code.measure(tok)[0]

    def _draw_lines(self, frame: int) -> None:
        import skia
        n = max(1, len(self._lines))
        line_h = self.s(38)
        active_line = min(n - 1, int(frame / self._fpl))
        if self._hl_line >= 0:
            active_line = min(n - 1, self._hl_line)

        code_x = self.s(148)
        code_y0 = self.s(164) if self._title else self.s(132)

        for i, line in enumerate(self._lines):
            reveal_frame = i * self._fpl
            if frame < reveal_frame:
                continue
            t_reveal = eout(min(1.0, (frame - reveal_frame) / float(self._fpl)))
            alpha = int(220 * t_reveal)
            y = code_y0 + i * line_h

            is_add = self._diff_mode and line.startswith("+")
            is_del = self._diff_mode and line.startswith("-")

            if i == active_line:
                bar_paint = skia.Paint()
                bar_paint.setColor(skia.Color(self._accent[0], self._accent[1], self._accent[2], 28))
                self.canvas.drawRect(
                    skia.Rect.MakeXYWH(self.s(72), y - self.s(26), self.render_w - self.s(144), line_h),
                    bar_paint,
                )

            lnum_paint = skia.Paint(Color=skia.Color(self._muted[0], self._muted[1], self._muted[2], alpha // 2))
            ds(self.canvas, self._font_code, f"{i+1:>3}", self.s(76), y, lnum_paint, anchor="baseline")

            if is_add or is_del:
                rgb = (52, 211, 153) if is_add else (248, 113, 113)
                paint = skia.Paint(Color=skia.Color(rgb[0], rgb[1], rgb[2], alpha))
                ds(self.canvas, self._font_code, line, code_x, y, paint, anchor="baseline")
            else:
                self._draw_highlighted_line(line, code_x, y, alpha)
