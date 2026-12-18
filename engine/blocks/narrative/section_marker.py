"""
Block: SectionMarker
Full-width section divider / chapter title card.
Use between major video sections. Dark-to-accent gradient sweep + large title.
"""
from __future__ import annotations

from engine.blocks import BlockSpec, register_block
from engine.blocks._helpers import ds, eio, eout, init_block_scene
from engine.scene.scene import GameScene

__all__ = ["SectionMarker"]


@register_block
class SectionMarker(GameScene):
    """
    Chapter / section divider with large title, pill label, and accent sweep.

    BlockSpec.text slots:
        "chapter"  — optional chapter number or label (e.g. "Chapter 2" / "Part II")
        "title"    — main section title (large)
        "cta"      — optional call-to-action line below title

    BlockSpec.extras:
        "accent_key"  (str, default "ACCENT")
        "sweep_dur"   (int, default 25) — frames for horizontal sweep line
    """

    @classmethod
    def from_spec(cls, spec: BlockSpec, **scene_kwargs) -> "SectionMarker":
        return init_block_scene(cls, spec, **scene_kwargs)

    def setup(self) -> None:
        self._do_setup()

    def _do_setup(self) -> None:
        spec = self._spec
        self._chapter   = spec.txt("chapter", "")
        self._title     = spec.txt("title", "Section Title")
        self._cta       = spec.txt("cta", "")
        self._akey      = str(spec.ext("accent_key", "ACCENT"))
        self._sweep_dur = max(1, int(spec.ext("sweep_dur", 25)))

        self._font_chapter = self.get_font("Inter_24pt-Regular.ttf", 26)
        self._font_title   = self.get_font("Inter_24pt-Bold.ttf", 86)
        self._font_cta     = self.get_font("Inter_24pt-Regular.ttf", 34)

        self._accent  = spec.color(self._akey, (0, 229, 255))
        self._white   = spec.color("WHITE", (255, 255, 255))
        self._body    = spec.color("TEXT_BODY", (212, 224, 244))
        self._muted   = spec.color("MUTED", (138, 160, 194))
        self._setup_done = True

    def draw(self, frame: int) -> None:
        if not self._setup_done:
            self._do_setup()
        self.clear()
        self._draw_sweep(frame)
        if self._chapter:
            self._draw_chapter(frame)
        self._draw_title(frame)
        if self._cta:
            self._draw_cta(frame)

    def _draw_sweep(self, frame: int) -> None:
        import skia
        t = eout(min(1.0, frame / float(self._sweep_dur)))
        cx = self.render_w // 2
        cy = self.render_h // 2
        half_w = int(self.render_w * 0.46 * t)
        y = cy - self.s(55)
        tiers = [
            (60,  self.s(10), self.s(10.0)),
            (160, self.s(5),  self.s(2.5)),
            (255, self.s(2),  0.0),
            (220, self.s(1),  0.0),
        ]
        for idx, (alpha, width, blur) in enumerate(tiers):
            paint = skia.Paint(AntiAlias=True)
            r, g, b = self._accent if idx < 3 else (255, 255, 255)
            paint.setColor(skia.Color(r, g, b, alpha))
            paint.setStrokeWidth(width)
            paint.setStyle(skia.Paint.kStroke_Style)
            if blur > 0:
                paint.setMaskFilter(skia.MaskFilter.MakeBlur(skia.kNormal_BlurStyle, float(blur)))
            self.canvas.drawLine(cx - half_w, y, cx + half_w, y, paint)

    def _draw_chapter(self, frame: int) -> None:
        import skia
        appear = max(0, self._sweep_dur // 4)
        t = eio(min(1.0, max(0.0, frame + 2 - appear) / 12))
        alpha = int(200 * t)
        cx = self.render_w // 2
        cy = self.render_h // 2 - self.s(82)
        paint = skia.Paint(Color=skia.Color(
            self._muted[0], self._muted[1], self._muted[2], alpha
        ))
        w = self._font_chapter.measure(self._chapter.upper())[0]
        ds(self.canvas, self._font_chapter, self._chapter.upper(), cx - w * 0.5, cy, paint, anchor="baseline")

    def _draw_title(self, frame: int) -> None:
        import skia
        appear = max(0, self._sweep_dur // 3 - 4)
        t = eout(min(1.0, max(0.0, frame + 2 - appear) / 16))
        alpha = int(255 * t)
        slide_y = self.s(30) * (1.0 - t)
        cx = self.render_w // 2
        cy = self.render_h // 2 + self.s(36) + slide_y
        paint = skia.Paint(Color=skia.Color(
            self._white[0], self._white[1], self._white[2], alpha
        ))
        w = self._font_title.measure(self._title)[0]
        ds(self.canvas, self._font_title, self._title, cx - w * 0.5, cy, paint, anchor="baseline")

    def _draw_cta(self, frame: int) -> None:
        import skia
        appear = self._sweep_dur + 10
        if frame < appear:
            return
        t = eio(min(1.0, (frame - appear) / 18))
        alpha = int(220 * t)
        cx = self.render_w // 2
        cy = self.render_h // 2 + self.s(98)
        paint = skia.Paint(Color=skia.Color(
            self._body[0], self._body[1], self._body[2], alpha
        ))
        w = self._font_cta.measure(self._cta)[0]
        ds(self.canvas, self._font_cta, self._cta, cx - w * 0.5, cy, paint, anchor="baseline")
