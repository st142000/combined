"""
Block: ListBulletCascade
Staggered bullet-point list with animated accent dots.
Use for feature lists, comparison points, numbered takeaways.
"""
from __future__ import annotations

from engine.blocks import BlockSpec, register_block
from engine.blocks._helpers import ds, eio, eout, init_block_scene
from engine.scene.scene import GameScene

__all__ = ["ListBulletCascade"]


@register_block
class ListBulletCascade(GameScene):
    """
    Up to 6 bullet items cascade in with stagger.
    Each bullet: accent dot → item text. Optional section heading above.

    BlockSpec.text slots:
        "title"   — optional section title
        "item1" … "item6"  — bullet text (empty items are skipped)

    BlockSpec.extras:
        "stagger_frames"   (int, default 8)
        "bullet_char"      (str, default "▸") — bullet glyph
        "accent_key"       (str, default "ACCENT")
        "numbered"         (bool, default False) — use numbers instead of bullet
    """

    @classmethod
    def from_spec(cls, spec: BlockSpec, **scene_kwargs) -> "ListBulletCascade":
        return init_block_scene(cls, spec, **scene_kwargs)

    def setup(self) -> None:
        self._do_setup()

    def _do_setup(self) -> None:
        spec = self._spec
        self._title    = spec.txt("title", "")
        self._items    = [spec.txt(f"item{i}", "") for i in range(1, 7)]
        self._items    = [x for x in self._items if x]
        self._stagger  = max(1, int(spec.ext("stagger_frames", 8)))
        self._bullet   = str(spec.ext("bullet_char", "▸"))
        self._numbered = bool(spec.ext("numbered", False))
        self._akey     = str(spec.ext("accent_key", "ACCENT"))

        self._font_title  = self.get_font("Inter_24pt-Bold.ttf", 38)
        self._font_bullet = self.get_font("Inter_24pt-Bold.ttf", 36)
        self._font_item   = self.get_font("Inter_24pt-Regular.ttf", 36)

        self._accent  = spec.color(self._akey, (0, 229, 255))
        self._white   = spec.color("WHITE", (255, 255, 255))
        self._body    = spec.color("TEXT_BODY", (212, 224, 244))
        self._setup_done = True

    def draw(self, frame: int) -> None:
        if not self._setup_done:
            self._do_setup()
        self.clear()
        n = len(self._items)
        row_h = self.s(58)
        total_h = n * row_h
        start_y = self.render_h // 2 - total_h // 2 + (self.s(46) if self._title else self.s(18))
        if self._title:
            self._draw_title(frame, start_y - self.s(56))
        self._draw_items(frame, start_y, row_h)

    def _draw_title(self, frame: int, cy: float) -> None:
        import skia
        t = eio(min(1.0, frame / 14))
        alpha = int(255 * t)
        cx = self.render_w // 2
        paint = skia.Paint(Color=skia.Color(
            self._white[0], self._white[1], self._white[2], alpha
        ))
        w = self._font_title.measure(self._title)[0]
        ds(self.canvas, self._font_title, self._title, cx - w * 0.5, cy, paint, anchor="baseline")

    def _draw_items(self, frame: int, start_y: float, row_h: float) -> None:
        import skia
        cx = self.render_w // 2
        for i, item in enumerate(self._items):
            appear = i * self._stagger
            t = eout(min(1.0, max(0.0, frame - appear) / 18))
            alpha = int(255 * t)
            if alpha <= 0:
                continue
            slide_x = self.s(24) * (1.0 - t)
            y = start_y + i * row_h

            bullet_str = f"{i + 1}." if self._numbered else self._bullet
            paint_b = skia.Paint(Color=skia.Color(
                self._accent[0], self._accent[1], self._accent[2], alpha
            ))
            ds(self.canvas, self._font_bullet, bullet_str, cx - self.s(400) + slide_x, y, paint_b, anchor="baseline")

            paint_t = skia.Paint(Color=skia.Color(
                self._body[0], self._body[1], self._body[2], alpha
            ))
            ds(self.canvas, self._font_item, item, cx - self.s(340) + slide_x, y, paint_t, anchor="baseline")
