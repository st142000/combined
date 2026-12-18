"""
Block: DataTableReveal
Animated data table with header row and up to 8 data rows that reveal line-by-line.
Values can count up. Accent column highlight supported.
"""
from __future__ import annotations

from engine.blocks import BlockSpec, register_block
from engine.blocks._helpers import ds, eio, eout, init_block_scene
from engine.scene.scene import GameScene

__all__ = ["DataTableReveal"]


@register_block
class DataTableReveal(GameScene):
    """
    Animated table: header + rows reveal top-to-bottom with stagger.

    BlockSpec.text slots:
        "title"        — optional title above table
        "col1_header" … "col4_header"  — column headers (up to 4 columns)
        "rN_cM"        — row N, column M cell value (N = 1..8, M = 1..4)

    BlockSpec.extras:
        "col_count"       (int, default 3)
        "row_count"       (int, default 4)
        "highlight_col"   (int, default 1) — 1-indexed column to highlight
        "stagger_frames"  (int, default 6)
        "accent_key"      (str, default "ACCENT")
    """

    @classmethod
    def from_spec(cls, spec: BlockSpec, **scene_kwargs) -> "DataTableReveal":
        return init_block_scene(cls, spec, **scene_kwargs)

    def setup(self) -> None:
        self._do_setup()

    def _do_setup(self) -> None:
        spec = self._spec
        self._title   = spec.txt("title", "")
        self._ncols   = max(1, int(spec.ext("col_count", 3)))
        self._nrows   = max(1, int(spec.ext("row_count", 4)))
        self._hl_col  = int(spec.ext("highlight_col", 1))
        self._stagger = max(1, int(spec.ext("stagger_frames", 6)))
        self._akey    = str(spec.ext("accent_key", "ACCENT"))

        self._headers = [spec.txt(f"col{c+1}_header", f"Col {c+1}") for c in range(self._ncols)]
        self._rows = [
            [spec.txt(f"r{r+1}_c{c+1}", "—") for c in range(self._ncols)]
            for r in range(self._nrows)
        ]

        self._font_title  = self.get_font("Inter_24pt-Bold.ttf", 34)
        self._font_header = self.get_font("Inter_24pt-Bold.ttf", 26)
        self._font_cell   = self.get_font("Inter_24pt-Regular.ttf", 24)

        self._accent  = spec.color(self._akey, (0, 229, 255))
        self._white   = spec.color("WHITE", (255, 255, 255))
        self._muted   = spec.color("MUTED", (138, 160, 194))
        self._card    = spec.color("CARD", (12, 18, 34))
        self._border  = spec.color("BORDER", (28, 40, 68))
        self._setup_done = True

    def draw(self, frame: int) -> None:
        if not self._setup_done:
            self._do_setup()
        self.clear()
        if self._title:
            self._draw_title(frame)
        self._draw_table(frame)

    def _draw_title(self, frame: int) -> None:
        import skia
        t = eio(min(1.0, frame / 14))
        paint = skia.Paint(Color=skia.Color(
            self._white[0], self._white[1], self._white[2], int(255 * t)
        ))
        cx = self.render_w // 2
        w = self._font_title.measure(self._title)[0]
        ds(self.canvas, self._font_title, self._title, cx - w * 0.5, self.s(80), paint, anchor="baseline")

    def _draw_table(self, frame: int) -> None:
        import skia
        table_w = self.s(900)
        col_w = table_w // self._ncols
        row_h = self.s(60)
        x0 = self.render_w // 2 - table_w // 2
        y0 = self.s(130) if self._title else self.render_h // 2 - (row_h * (self._nrows + 1)) // 2

        t_hdr = eio(min(1.0, frame / 14))
        alpha_hdr = int(255 * t_hdr)
        hdr_rect = skia.Rect.MakeXYWH(x0, y0, table_w, row_h)
        paint_hdr_bg = skia.Paint(AntiAlias=True)
        paint_hdr_bg.setColor(skia.Color(self._border[0], self._border[1], self._border[2], alpha_hdr))
        self.canvas.drawRect(hdr_rect, paint_hdr_bg)

        for c, hdr in enumerate(self._headers):
            is_hl = (c + 1 == self._hl_col)
            cx = x0 + c * col_w + col_w * 0.5
            hp = skia.Paint(Color=skia.Color(
                *(self._accent if is_hl else self._white),
                alpha_hdr,
            ))
            ds(self.canvas, self._font_header, hdr, cx, y0 + row_h * 0.5, hp, anchor="center")

        for r, row in enumerate(self._rows):
            appear = 10 + r * self._stagger
            t = eout(min(1.0, max(0.0, frame - appear) / 16))
            alpha = int(255 * t)
            if alpha <= 0:
                continue
            ry = y0 + (r + 1) * row_h
            if r % 2 == 0:
                bg_paint = skia.Paint()
                bg_paint.setColor(skia.Color(self._card[0], self._card[1], self._card[2], alpha // 2))
                self.canvas.drawRect(skia.Rect.MakeXYWH(x0, ry, table_w, row_h), bg_paint)

            for c, cell in enumerate(row):
                is_hl = (c + 1 == self._hl_col)
                slide = self.s(16) * (1.0 - t)
                cx = x0 + c * col_w + col_w * 0.5
                cp = skia.Paint(Color=skia.Color(
                    *(self._accent if is_hl else self._muted),
                    alpha,
                ))
                ds(self.canvas, self._font_cell, cell, cx, ry + row_h * 0.5 + slide, cp, anchor="center")

            sp = skia.Paint()
            sp.setColor(skia.Color(self._border[0], self._border[1], self._border[2], alpha // 3))
            sp.setStrokeWidth(self.s(1))
            sp.setStyle(skia.Paint.kStroke_Style)
            self.canvas.drawLine(x0, ry + row_h, x0 + table_w, ry + row_h, sp)
