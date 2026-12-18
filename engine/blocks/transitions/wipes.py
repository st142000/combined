"""
Blocks: Transitions
WhipCutTransition, FadeBlackTransition, SplitWipeTransition.
"""
from __future__ import annotations

from engine.blocks import BlockSpec, register_block
from engine.blocks._helpers import init_block_scene
from engine.scene.scene import GameScene

__all__ = ["WhipCutTransition", "FadeBlackTransition", "SplitWipeTransition"]


@register_block
class WhipCutTransition(GameScene):
    """
    Whip-pan transition with motion blur. Renders full-frame directional smear streaks.
    Use as a between-beat connector when switching between different-energy beats.

    BlockSpec.extras:
        "direction"    (str, "left" | "right", default "right")
        "smear_frames" (int, default 8) — frames of smear
        "accent_key"   (str, default "ACCENT")
    """

    @classmethod
    def from_spec(cls, spec: BlockSpec, **scene_kwargs) -> "WhipCutTransition":
        return init_block_scene(cls, spec, **scene_kwargs)

    def setup(self) -> None:
        self._do_setup()

    def _do_setup(self) -> None:
        spec = self._spec
        self._dir    = str(spec.ext("direction", "right"))
        self._smear  = max(1, int(spec.ext("smear_frames", 8)))
        self._akey   = str(spec.ext("accent_key", "ACCENT"))
        self._accent = spec.color(self._akey, (0, 229, 255))
        self._setup_done = True

    def draw(self, frame: int) -> None:
        if not self._setup_done:
            self._do_setup()
        self.clear()
        import skia
        total = max(self._smear, self._spec.total_frames)
        t = min(1.0, frame / float(max(1, total - 1)))
        smear_norm = max(0.0, min(1.0, self._smear / float(max(1, total))))
        n_streaks = 16
        step_y = self.render_h / float(n_streaks + 1)
        for i in range(n_streaks):
            frac = i / float(max(1, n_streaks - 1))
            delay = frac * smear_norm * 0.55
            span = max(0.25, smear_norm)
            streak_t = max(0.0, min(1.0, (t - delay) / span))
            if streak_t <= 0.0:
                continue
            alpha = int(200 * streak_t * max(0.0, 1.0 - t * 0.85))
            y = step_y * (i + 1)
            w = self.render_w * streak_t
            x0 = 0.0 if self._dir == "right" else float(self.render_w) - w
            x1 = w if self._dir == "right" else float(self.render_w)
            paint = skia.Paint(AntiAlias=True)
            paint.setColor(skia.Color(self._accent[0], self._accent[1], self._accent[2], alpha))
            paint.setStrokeWidth(self.s(4))
            paint.setStyle(skia.Paint.kStroke_Style)
            paint.setMaskFilter(skia.MaskFilter.MakeBlur(skia.kNormal_BlurStyle, float(self.s(4.0))))
            self.canvas.drawLine(x0, y, x1, y, paint)


@register_block
class FadeBlackTransition(GameScene):
    """
    Clean dip-to-black (or configured palette color) transition. Fade in then out.

    BlockSpec.extras:
        "dip_color"   (str | None, default None → pure black (0, 0, 0), or palette key)
        "hold_frames" (int, default 4) — frames to hold at full dip
    """

    @classmethod
    def from_spec(cls, spec: BlockSpec, **scene_kwargs) -> "FadeBlackTransition":
        return init_block_scene(cls, spec, **scene_kwargs)

    def setup(self) -> None:
        self._do_setup()

    def _do_setup(self) -> None:
        spec = self._spec
        dip_key = spec.ext("dip_color", None)
        if isinstance(dip_key, str) and dip_key in spec.palette:
            self._dip = spec.color(dip_key, (0, 0, 0))
        elif isinstance(dip_key, (tuple, list)) and len(dip_key) >= 3:
            self._dip = (int(dip_key[0]), int(dip_key[1]), int(dip_key[2]))
        else:
            self._dip = (0, 0, 0)
        self._hold = max(0, int(spec.ext("hold_frames", 4)))
        self._setup_done = True

    def draw(self, frame: int) -> None:
        if not self._setup_done:
            self._do_setup()
        self.clear()
        import skia
        total = max(1, self._spec.total_frames)
        half  = max(1, (total - self._hold) // 2)
        if frame < half:
            t = frame / float(half)
        elif frame < half + self._hold:
            t = 1.0
        else:
            t = 1.0 - (frame - half - self._hold) / float(max(1, total - half - self._hold))
        t = max(0.0, min(1.0, t))
        alpha = int(255 * t)
        p = skia.Paint(Color=skia.Color(self._dip[0], self._dip[1], self._dip[2], alpha))
        self.canvas.drawRect(
            skia.Rect.MakeXYWH(0.0, 0.0, float(self.render_w), float(self.render_h)), p
        )


@register_block
class SplitWipeTransition(GameScene):
    """
    Vertical split wipe: two halves slide apart from center to edges (or vice versa).

    BlockSpec.extras:
        "reveal"       (bool, default True) — True = split open, False = close
        "accent_key"   (str, default "ACCENT")
        "reveal_color" (str, default "SURFACE") — revealed backdrop palette key
    """

    @classmethod
    def from_spec(cls, spec: BlockSpec, **scene_kwargs) -> "SplitWipeTransition":
        return init_block_scene(cls, spec, **scene_kwargs)

    def setup(self) -> None:
        self._do_setup()

    def _do_setup(self) -> None:
        spec = self._spec
        self._reveal = bool(spec.ext("reveal", True))
        self._akey   = str(spec.ext("accent_key", "ACCENT"))
        self._accent = spec.color(self._akey, (0, 229, 255))
        self._bg     = spec.color("BG", (5, 8, 18))
        rkey = str(spec.ext("reveal_color", "SURFACE"))
        default_rev = (
            min(255, self._bg[0] + 12),
            min(255, self._bg[1] + 16),
            min(255, self._bg[2] + 24),
        )
        rev = spec.color(rkey, default_rev)
        self._reveal_bg = default_rev if rev == self._bg else rev
        self._setup_done = True

    def draw(self, frame: int) -> None:
        if not self._setup_done:
            self._do_setup()
        self.clear()
        import skia
        total = max(2, self._spec.total_frames)
        t_raw = min(1.0, frame / float(total - 1))
        t = t_raw * t_raw * (3.0 - 2.0 * t_raw)
        if not self._reveal:
            t = 1.0 - t

        cx = self.render_w * 0.5
        half_gap = cx * t

        # Revealed center canvas behind splitting shutters
        rev_p = skia.Paint(Color=skia.Color(self._reveal_bg[0], self._reveal_bg[1], self._reveal_bg[2], 255))
        self.canvas.drawRect(
            skia.Rect.MakeXYWH(cx - half_gap, 0.0, half_gap * 2.0, float(self.render_h)),
            rev_p,
        )

        # Left and right closing/opening shutter panels
        panel_p = skia.Paint(Color=skia.Color(self._bg[0], self._bg[1], self._bg[2], 255))
        self.canvas.drawRect(skia.Rect.MakeLTRB(0.0, 0.0, cx - half_gap, float(self.render_h)), panel_p)
        self.canvas.drawRect(skia.Rect.MakeLTRB(cx + half_gap, 0.0, float(self.render_w), float(self.render_h)), panel_p)

        if half_gap > 2.0:
            for ga, gw, blur in [(60, self.s(8), self.s(10.0)), (200, self.s(3), 0.0)]:
                lp = skia.Paint(AntiAlias=True)
                lp.setColor(skia.Color(self._accent[0], self._accent[1], self._accent[2], ga))
                lp.setStrokeWidth(gw)
                lp.setStyle(skia.Paint.kStroke_Style)
                if blur > 0:
                    lp.setMaskFilter(skia.MaskFilter.MakeBlur(skia.kNormal_BlurStyle, float(blur)))
                self.canvas.drawLine(cx - half_gap, 0.0, cx - half_gap, float(self.render_h), lp)
                self.canvas.drawLine(cx + half_gap, 0.0, cx + half_gap, float(self.render_h), lp)
