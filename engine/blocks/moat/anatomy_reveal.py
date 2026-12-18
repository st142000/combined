"""
Block: AnatomyLayerReveal
Reveals anatomical / layered-system diagrams one layer at a time, each glowing
in with the 4-tier luminous vector synthesis pattern.

Designed for medical, biology, or complex-system explainer videos. Each layer
is drawn as a stylised silhouette (concentric ellipses + paths) so the block
works without external asset files.

BlockSpec.text slots:
    "title"       — header label (e.g. "The Human Body Systems")
    "layerN_name" — display name for layer N  (N = 1..6)

BlockSpec.extras:
    "layer_count"       (int, default 4)   — how many layers to reveal
    "frames_per_layer"  (int, default 20)  — frames between each layer appear
    "accent_key"        (str, default "ACCENT")
    "body_w"            (int, default 220) — logical px width of silhouette
    "body_h"            (int, default 400) — logical px height of silhouette

60-30-10 contract:
    60% → BG (canvas void)
    30% → SURFACE / CARD (layer body fill + subtle stroke)
    10% → ACCENT / layer-specific hue (bloom glow per tier)

4-tier luminous synthesis per active layer leading edge:
    Bloom      → wide soft glow  (alpha ~90, blur-equivalent large spread)
    Aura       → medium halo     (alpha ~180, medium spread)
    Core       → solid stroke    (alpha 255, crisp)
    Centerline → bright core     (alpha ~245, thinner, white-tinted)
"""
from __future__ import annotations

from engine.blocks import BlockSpec, register_block
from engine.blocks._helpers import ds, eio, eout, init_block_scene
from engine.scene.scene import GameScene

__all__ = ["AnatomyLayerReveal"]

_LAYER_DEFS = [
    ("Skeletal System",        (200, 220, 255), 0.46, 0.46),
    ("Cardiovascular System",  (255, 80,  110), 0.38, 0.40),
    ("Nervous System",         (120, 220, 255), 0.28, 0.36),
    ("Muscular System",        (255, 160,  60), 0.42, 0.44),
    ("Digestive System",       (80,  220, 140), 0.22, 0.30),
    ("Respiratory System",     (160, 140, 255), 0.30, 0.38),
]


@register_block
class AnatomyLayerReveal(GameScene):
    """
    Reveals anatomical / layered system diagrams one layer at a time with
    4-tier luminous glow per layer. Supports 1–6 customisable system layers.
    """

    @classmethod
    def from_spec(cls, spec: BlockSpec, **scene_kwargs) -> "AnatomyLayerReveal":
        return init_block_scene(cls, spec, **scene_kwargs)

    def setup(self) -> None:
        self._do_setup()

    def _do_setup(self) -> None:
        spec = self._spec
        self._title  = spec.txt("title", "Human Body Systems")
        n            = max(1, min(6, int(spec.ext("layer_count", 4))))
        self._fpl    = max(1, int(spec.ext("frames_per_layer", 20)))
        self._akey   = str(spec.ext("accent_key", "ACCENT"))
        self._body_w = int(spec.ext("body_w", 220))
        self._body_h = int(spec.ext("body_h", 400))

        self._accent    = spec.color(self._akey, (0, 229, 255))
        self._surface   = spec.color("SURFACE",  (9, 13, 26))
        self._card      = spec.color("CARD",     (12, 18, 34))
        self._border    = spec.color("BORDER",   (28, 40, 68))
        self._white     = spec.color("WHITE",    (255, 255, 255))
        self._muted     = spec.color("MUTED",    (138, 160, 194))
        self._text_main = spec.color("TEXT_MAIN", (240, 246, 255))

        self._layers = []
        for i in range(n):
            dname, dhue, rx_f, ry_f = _LAYER_DEFS[i % len(_LAYER_DEFS)]
            custom_name = spec.txt(f"layer{i+1}_name", dname)
            self._layers.append({
                "name": custom_name,
                "hue":  dhue,
                "rx_f": rx_f,
                "ry_f": ry_f,
            })

        self._font_title  = self.get_font("Inter_24pt-Bold.ttf",    36)
        self._font_legend = self.get_font("Inter_24pt-Regular.ttf", 18)
        self._setup_done = True

    def draw(self, frame: int) -> None:
        if not self._setup_done:
            self._do_setup()
        self.clear()
        self._draw_bg_grid(frame)
        self._draw_title(frame)
        self._draw_layers(frame)
        self._draw_legend(frame)

    def _draw_bg_grid(self, frame: int) -> None:
        import skia
        alpha = int(18 * eio(min(1.0, frame / 20)))
        if alpha < 2:
            return
        p = skia.Paint(Color=skia.Color(
            self._border[0], self._border[1], self._border[2], alpha
        ))
        p.setStrokeWidth(1)
        p.setStyle(skia.Paint.kStroke_Style)
        step = max(1, int(self.s(60)))
        for x in range(0, self.render_w + step, step):
            self.canvas.drawLine(x, 0, x, self.render_h, p)
        for y in range(0, self.render_h + step, step):
            self.canvas.drawLine(0, y, self.render_w, y, p)

    def _draw_title(self, frame: int) -> None:
        import skia
        t = eout(min(1.0, frame / 18))
        alpha = int(255 * t)
        p = skia.Paint(Color=skia.Color(
            self._text_main[0], self._text_main[1], self._text_main[2], alpha
        ))
        cx = self.render_w // 2
        w  = self._font_title.measure(self._title)[0]
        ds(self.canvas, self._font_title, self._title, cx - w * 0.5, self.s(68), p, anchor="baseline")

        ap = skia.Paint(Color=skia.Color(
            self._accent[0], self._accent[1], self._accent[2], alpha
        ), AntiAlias=True)
        ap.setStrokeWidth(self.s(2))
        line_y = self.s(82)
        self.canvas.drawLine(cx - w * 0.5, line_y, cx + w * 0.5, line_y, ap)

    def _draw_layers(self, frame: int) -> None:
        import skia
        cx = self.render_w // 2
        cy = self.render_h // 2 + self.s(30)

        bw = self.s(self._body_w)
        bh = self.s(self._body_h)
        outer_ry = int(bh * max(layer["ry_f"] for layer in self._layers))

        head_drawn = False
        for i, layer in enumerate(self._layers):
            appear_f = i * self._fpl
            if frame < appear_f:
                break

            t_in = eout(min(1.0, (frame - appear_f) / max(1, self._fpl // 2)))
            rx = int(bw * layer["rx_f"])
            ry = int(bh * layer["ry_f"])
            hue = layer["hue"]

            tiers = [
                (self.s(22), 55,  0,  0,   0,   self.s(10.0)),  # Bloom
                (self.s(10), 130, 10, 10,  20,  self.s(3.0)),   # Aura
                (self.s(3),  220, 30, 30,  40,  0.0),           # Core
                (self.s(1),  200, 80, 90, 100,  0.0),           # Centerline
            ]

            rect = skia.Rect.MakeXYWH(cx - rx, cy - ry, rx * 2, ry * 2)
            for sw, amax, rd, gd, bd, blur in tiers:
                a = int(amax * t_in)
                r = min(255, hue[0] + rd)
                g = min(255, hue[1] + gd)
                b = min(255, hue[2] + bd)
                p = skia.Paint(Color=skia.Color(r, g, b, a), AntiAlias=True)
                p.setStyle(skia.Paint.kStroke_Style)
                p.setStrokeWidth(sw)
                if blur > 0:
                    p.setMaskFilter(skia.MaskFilter.MakeBlur(skia.kNormal_BlurStyle, float(blur)))
                self.canvas.drawOval(rect, p)

            fill_alpha = int(28 * t_in)
            fp = skia.Paint(Color=skia.Color(
                self._card[0], self._card[1], self._card[2], fill_alpha
            ), AntiAlias=True)
            fp.setStyle(skia.Paint.kFill_Style)
            self.canvas.drawOval(rect, fp)

            if not head_drawn:
                head_r = self.s(28)
                head_cy = cy - outer_ry - head_r - self.s(4)
                head_rect = skia.Rect.MakeXYWH(
                    cx - head_r, head_cy - head_r,
                    head_r * 2, head_r * 2,
                )
                hp = skia.Paint(Color=skia.Color(hue[0], hue[1], hue[2], int(200 * t_in)), AntiAlias=True)
                hp.setStyle(skia.Paint.kStroke_Style)
                hp.setStrokeWidth(self.s(2))
                self.canvas.drawOval(head_rect, hp)
                head_drawn = True

    def _draw_legend(self, frame: int) -> None:
        import skia
        legend_x = self.render_w * 3 // 4
        legend_y_start = self.render_h // 2 - self.s(len(self._layers) * 28 // 2)

        for i, layer in enumerate(self._layers):
            appear_f = i * self._fpl
            if frame < appear_f:
                break

            t_in = eout(min(1.0, (frame - appear_f) / max(1, self._fpl // 2)))
            alpha = int(255 * t_in)
            hue   = layer["hue"]

            lx = legend_x
            ly = legend_y_start + i * self.s(32)

            dot_r = self.s(5)
            dot_p = skia.Paint(Color=skia.Color(hue[0], hue[1], hue[2], alpha), AntiAlias=True)
            self.canvas.drawCircle(lx, ly, dot_r, dot_p)

            lp = skia.Paint(Color=skia.Color(
                self._text_main[0], self._text_main[1], self._text_main[2], alpha
            ))
            ds(self.canvas, self._font_legend, layer["name"], lx + self.s(14), ly, lp, anchor="midleft")
