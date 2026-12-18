"""
Block: FormulaDerivationStage
Renders a LaTeX formula using the engine's native Typst/Formula primitive,
with animated step-by-step reveal. Each step fades/transforms into the next.
"""
from __future__ import annotations

from engine.blocks import BlockSpec, register_block
from engine.blocks._helpers import ds, eio, eout, init_block_scene
from engine.scene.scene import GameScene

__all__ = ["FormulaDerivationStage"]


@register_block
class FormulaDerivationStage(GameScene):
    """
    Multi-step formula derivation using the engine's Formula (Typst) primitive.
    Each step appears with a fade + slight upward motion, previous step dims.

    BlockSpec.text slots:
        "title"        — optional label above (e.g. "Proof of the Chain Rule")
        "stepN"        — LaTeX string for step N (N = 1..6, use $...$ syntax)
        "stepN_label"  — optional step caption (e.g. "Chain Rule", "Substitution")

    BlockSpec.extras:
        "step_count"      (int, default 3)
        "frames_per_step" (int, default 25)
        "font_size"       (int, default 64) — Typst font_size (NOT pre-scaled)
        "accent_key"      (str, default "ACCENT")
    """

    @classmethod
    def from_spec(cls, spec: BlockSpec, **scene_kwargs) -> "FormulaDerivationStage":
        return init_block_scene(cls, spec, **scene_kwargs)

    def setup(self) -> None:
        self._do_setup()

    def _do_setup(self) -> None:
        from engine.typesetting import Formula

        spec = self._spec
        self._title   = spec.txt("title", "")
        n             = max(1, int(spec.ext("step_count", 3)))
        self._steps   = [spec.txt(f"step{i+1}", r"$E = mc^2$") for i in range(n)]
        self._labels  = [spec.txt(f"step{i+1}_label", "") for i in range(n)]
        self._fps_step = max(1, int(spec.ext("frames_per_step", 25)))
        self._fsize    = int(spec.ext("font_size", 64))
        self._akey     = str(spec.ext("accent_key", "ACCENT"))

        self._accent  = spec.color(self._akey, (0, 229, 255))
        self._white   = spec.color("WHITE", (255, 255, 255))
        self._muted   = spec.color("MUTED", (138, 160, 194))

        self._formulas = []
        for step in self._steps:
            try:
                f = Formula(step, font_size=self._fsize, color=self._white)
                self._formulas.append(f)
            except Exception:
                self._formulas.append(None)

        self._font_title    = self.get_font("Inter_24pt-Bold.ttf", 34)
        self._font_label    = self.get_font("Inter_24pt-Regular.ttf", 26)
        self._font_fallback = self.get_font("Inter_24pt-Regular.ttf", 36)
        self._setup_done = True

    def draw(self, frame: int) -> None:
        if not self._setup_done:
            self._do_setup()
        self.clear()
        if self._title:
            self._draw_title(frame)
        self._draw_steps(frame)

    def _draw_title(self, frame: int) -> None:
        import skia
        t = eio(min(1.0, frame / 14))
        p = skia.Paint(Color=skia.Color(self._white[0], self._white[1], self._white[2], int(255 * t)))
        cx = self.render_w // 2
        w = self._font_title.measure(self._title)[0]
        ds(self.canvas, self._font_title, self._title, cx - w * 0.5, self.s(80), p, anchor="baseline")

    def _draw_steps(self, frame: int) -> None:
        import skia
        n = len(self._steps)
        cy = self.render_h // 2
        active = min(n - 1, frame // self._fps_step)

        for i in range(n):
            appear = i * self._fps_step
            if frame < appear:
                continue
            t_in = eout(min(1.0, (frame - appear) / max(1, self._fps_step // 2)))
            if i < active:
                alpha = int(75 * t_in)
                slide = 0.0
            elif i == active:
                alpha = int(255 * t_in)
                slide = self.s(20) * (1.0 - t_in)
            else:
                continue

            y_offset = (i - active) * self.s(110)
            formula = self._formulas[i]
            drawn_h = float(self.s(48))

            if formula is not None:
                try:
                    formula.scale = self.s(1)
                    formula.opacity = float(alpha)
                    fw = formula.get_width()
                    fh = formula.get_height()
                    drawn_h = float(fh)
                    fx = self.render_w * 0.5 - fw * 0.5
                    fy = cy + y_offset + slide - fh * 0.5
                    formula.draw_to_canvas(self.canvas, (fx, fy))
                except Exception:
                    p = skia.Paint(Color=skia.Color(self._white[0], self._white[1], self._white[2], alpha))
                    ds(self.canvas, self._font_fallback, self._steps[i], self.render_w * 0.5, cy + y_offset + slide, p, anchor="center")
            else:
                p = skia.Paint(Color=skia.Color(self._white[0], self._white[1], self._white[2], alpha))
                ds(self.canvas, self._font_fallback, self._steps[i], self.render_w * 0.5, cy + y_offset + slide, p, anchor="center")

            if self._labels[i] and i == active:
                label = self._labels[i]
                lp = skia.Paint(Color=skia.Color(
                    self._muted[0], self._muted[1], self._muted[2], alpha
                ))
                lw = self._font_label.measure(label)[0]
                lbl_y = cy + drawn_h * 0.5 + self.s(46) + slide
                ds(self.canvas, self._font_label, label, self.render_w * 0.5 - lw * 0.5, lbl_y, lp, anchor="baseline")
