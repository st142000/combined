"""
Google Skia UI — Studio Typography, Tactile Phrase Chip Rows & Unified Card Groups.
Provides high-budget motion graphics typography (masked slide-up reveals, left-to-right
vector connectors, active vocal emphasis states, and parent-grouped SDF containers)
so UI callouts stay crisp, grounded, and locked in place across all resolutions.
"""

from dataclasses import dataclass
import math
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union
import skia

from engine.core.font import SkiaFont
from engine.core.rect import Rect
from engine.core.surface import _parse_color
from engine.ui.cards import draw_sdf_card_to_canvas, resolve_skia_canvas
from engine.utils.easing import Easing

__all__ = [
    "ChipToken",
    "PhraseChipRow",
    "draw_curve_callout_pill",
    "draw_phrase_relation",
    "draw_studio_card_group",
    "draw_studio_pill",
]


def _clamp01(v: float) -> float:
    return max(0.0, min(1.0, float(v)))


def _mix_rgb(c1: Tuple[int, ...], c2: Tuple[int, ...], t: float) -> Tuple[int, int, int]:
    u = _clamp01(t)
    return (
        int(round(c1[0] + (c2[0] - c1[0]) * u)),
        int(round(c1[1] + (c2[1] - c1[1]) * u)),
        int(round(c1[2] + (c2[2] - c1[2]) * u)),
    )


def _ease_settle(p: float) -> float:
    """Crisp ease-out-cubic with a gentle ~2% elastic settle near completion."""
    u = _clamp01(p)
    base = Easing.ease_out_cubic(u)
    overshoot = 0.024 * math.sin(u * math.pi) * (u ** 0.7)
    return base + overshoot


def _draw_glow_stroke(
    canvas: skia.Canvas,
    draw_fn,
    color: Tuple[int, int, int],
    width: float,
    alpha: float,
    glow: float = 1.0,
) -> None:
    """Draws a multi-tier luminous stroke (outer bloom + core + subtle white center)."""
    a = _clamp01(alpha)
    if a <= 0.01 or width <= 0.0:
        return
    if glow > 0.05:
        p_bloom = skia.Paint(
            Color=_parse_color(color, a * 0.34 * min(1.5, glow)),
            Style=skia.Paint.kStroke_Style,
            StrokeWidth=width * 2.6,
            StrokeCap=skia.Paint.kRound_Cap,
            StrokeJoin=skia.Paint.kRound_Join,
            AntiAlias=True,
            MaskFilter=skia.MaskFilter.MakeBlur(skia.kNormal_BlurStyle, max(1.0, width * 1.15)),
        )
        draw_fn(canvas, p_bloom)
    p_core = skia.Paint(
        Color=_parse_color(color, a * 0.96),
        Style=skia.Paint.kStroke_Style,
        StrokeWidth=width,
        StrokeCap=skia.Paint.kRound_Cap,
        StrokeJoin=skia.Paint.kRound_Join,
        AntiAlias=True,
    )
    draw_fn(canvas, p_core)
    p_hot = skia.Paint(
        Color=_parse_color(_mix_rgb(color, (255, 255, 255), 0.72), a * 0.70),
        Style=skia.Paint.kStroke_Style,
        StrokeWidth=max(1.0, width * 0.38),
        StrokeCap=skia.Paint.kRound_Cap,
        StrokeJoin=skia.Paint.kRound_Join,
        AntiAlias=True,
    )
    draw_fn(canvas, p_hot)


def _draw_vector_operator(
    canvas: skia.Canvas,
    op: str,
    cx: float,
    cy: float,
    span_w: float,
    progress: float,
    alpha: float,
    eff_sc: float,
    color: Tuple[int, int, int] = (232, 240, 252),
    accent_color: Optional[Tuple[int, int, int]] = None,
) -> None:
    """Draws crisp animated geometric vector relation operators centered at (cx, cy)."""
    p = _clamp01(progress)
    a = _clamp01(alpha)
    if p <= 0.01 or a <= 0.01:
        return

    norm = op.strip()
    sw = max(1.8, 3.0 * eff_sc)
    col = accent_color or color
    hw = span_w * 0.40
    hh = max(7.0 * eff_sc, span_w * 0.25)

    if norm in ("->", "→", "==>", "⇒"):
        is_double = norm in ("==>", "⇒")
        x0 = cx - hw
        tip_x = cx + hw
        shaft_p = Easing.ease_out_cubic(min(1.0, p / 0.72))
        cur_x = x0 + (tip_x - x0) * shaft_p
        head_p = Easing.ease_out_cubic(max(0.0, (p - 0.42) / 0.58))

        if is_double:
            rail_off = max(2.2, 3.4 * eff_sc)
            rail_end = cur_x - (4.0 * eff_sc * head_p)

            def _rails(cvs, paint):
                cvs.drawLine(x0, cy - rail_off, max(x0, rail_end), cy - rail_off, paint)
                cvs.drawLine(x0, cy + rail_off, max(x0, rail_end), cy + rail_off, paint)

            _draw_glow_stroke(canvas, _rails, col, max(1.4, sw * 0.78), a)
        else:
            def _shaft(cvs, paint):
                cvs.drawLine(x0, cy, cur_x, cy, paint)

            _draw_glow_stroke(canvas, _shaft, col, sw, a)

        if head_p > 0.02:
            head_len = min(hw * 0.78, 11.0 * eff_sc) * head_p
            head_h = min(hh * 0.92, 9.5 * eff_sc) * head_p

            def _chev(cvs, paint):
                path = skia.Path()
                path.moveTo(cur_x - head_len, cy - head_h)
                path.lineTo(cur_x, cy)
                path.lineTo(cur_x - head_len, cy + head_h)
                cvs.drawPath(path, paint)

            _draw_glow_stroke(canvas, _chev, col, sw, a)
        return

    if norm in ("!=", "≠"):
        bar_p = Easing.ease_out_cubic(min(1.0, p / 0.62))
        slash_p = Easing.ease_out_cubic(max(0.0, (p - 0.35) / 0.65))
        bw = hw * 0.72
        dy = 4.6 * eff_sc

        if bar_p > 0.01:
            def _eq_bars(cvs, paint):
                cvs.drawLine(cx - bw, cy - dy, cx - bw + (bw * 2.0) * bar_p, cy - dy, paint)
                cvs.drawLine(cx - bw, cy + dy, cx - bw + (bw * 2.0) * bar_p, cy + dy, paint)

            _draw_glow_stroke(canvas, _eq_bars, color, max(1.6, sw * 0.90), a, glow=0.55)

        if slash_p > 0.01:
            sx0, sy0 = cx - bw * 0.52, cy + hh * 0.95
            sx1, sy1 = cx + bw * 0.52, cy - hh * 0.95
            cx1 = sx0 + (sx1 - sx0) * slash_p
            cy1 = sy0 + (sy1 - sy0) * slash_p

            def _slash(cvs, paint):
                cvs.drawLine(sx0, sy0, cx1, cy1, paint)

            _draw_glow_stroke(canvas, _slash, accent_color or (248, 113, 113), sw * 1.05, a, glow=1.15)
        return

    if norm in (">", "<"):
        pop_p = Easing.ease_out_cubic(p)
        s = 0.65 + 0.35 * pop_p
        sgn = 1.0 if norm == ">" else -1.0
        dx = hw * 0.56 * s * sgn
        dy = hh * 0.85 * s

        def _gt(cvs, paint):
            path = skia.Path()
            path.moveTo(cx - dx, cy - dy)
            path.lineTo(cx + dx, cy)
            path.lineTo(cx - dx, cy + dy)
            cvs.drawPath(path, paint)

        _draw_glow_stroke(canvas, _gt, col, sw * 1.05, a * pop_p, glow=0.95)
        return

    if norm == "+":
        h_p = Easing.ease_out_cubic(min(1.0, p / 0.65))
        v_p = Easing.ease_out_cubic(max(0.0, (p - 0.25) / 0.75))
        arm = min(hw * 0.72, 10.5 * eff_sc)

        def _plus_h(cvs, paint):
            cvs.drawLine(cx - arm * h_p, cy, cx + arm * h_p, cy, paint)

        _draw_glow_stroke(canvas, _plus_h, col, sw, a, glow=0.85)
        if v_p > 0.01:
            def _plus_v(cvs, paint):
                cvs.drawLine(cx, cy - arm * v_p, cx, cy + arm * v_p, paint)

            _draw_glow_stroke(canvas, _plus_v, col, sw, a, glow=0.85)
        return

    if norm == "=":
        b1 = Easing.ease_out_cubic(min(1.0, p / 0.70))
        b2 = Easing.ease_out_cubic(max(0.0, (p - 0.22) / 0.78))
        bw = hw * 0.72
        dy = 4.6 * eff_sc

        def _top_b(cvs, paint):
            cvs.drawLine(cx - bw, cy - dy, cx - bw + bw * 2.0 * b1, cy - dy, paint)

        _draw_glow_stroke(canvas, _top_b, col, max(1.6, sw * 0.90), a, glow=0.65)
        if b2 > 0.01:
            def _bot_b(cvs, paint):
                cvs.drawLine(cx - bw, cy + dy, cx - bw + bw * 2.0 * b2, cy + dy, paint)

            _draw_glow_stroke(canvas, _bot_b, col, max(1.6, sw * 0.90), a, glow=0.65)
        return

    # Fallback clean crisp sans badge for textual operators ("vs", "&", "OR")
    pop_p = Easing.ease_out_cubic(p)
    f_op = scene_font_fallback(max(12, int(round(18.0 * eff_sc))))
    f_op.draw_to_canvas(canvas, norm.upper(), (cx, cy), color=col, anchor="center", alpha=a * pop_p)


def scene_font_fallback(px_size: int) -> SkiaFont:
    """Internal cached SkiaFont lookup when no scene object is available."""
    from engine.core.font import get_font
    return get_font("Oswald", max(8, int(px_size)), bold=True)


@dataclass
class ChipToken:
    """Single tactile concept pill inside a ``PhraseChipRow``."""

    text: str
    color: Tuple[int, int, int] = (56, 189, 248)
    font: str = "Inter"
    bold: bool = True
    text_color: Optional[Tuple[int, int, int]] = None
    bg_color: Optional[Tuple[int, int, int]] = None
    accent_dot: bool = False


def _coerce_chip(item: Union[ChipToken, Tuple[Any, ...], Dict[str, Any], str]) -> ChipToken:
    if isinstance(item, ChipToken):
        return item
    if isinstance(item, dict):
        return ChipToken(
            text=str(item["text"]),
            color=tuple(item.get("color", (56, 189, 248)))[:3],
            font=str(item.get("font", "Inter")),
            bold=bool(item.get("bold", True)),
            text_color=tuple(item["text_color"])[:3] if item.get("text_color") else None,
            bg_color=tuple(item["bg_color"])[:3] if item.get("bg_color") else None,
            accent_dot=bool(item.get("accent_dot", False)),
        )
    if isinstance(item, (tuple, list)):
        text = str(item[0])
        color = tuple(item[1])[:3] if len(item) > 1 and item[1] is not None else (56, 189, 248)
        tc = tuple(item[2])[:3] if len(item) > 2 and item[2] is not None else None
        return ChipToken(text=text, color=color, text_color=tc)
    return ChipToken(text=str(item))


def _resolve_chip_font(scene: Any, font_name: str, px_size: float, bold: bool) -> SkiaFont:
    px = max(8, int(round(px_size)))
    if scene is not None and hasattr(scene, "_load_font"):
        return scene._load_font(font_name, px, bold=bold)
    from engine.core.font import get_font
    return get_font(font_name, px, bold=bold)


def _draw_pill_to_canvas(
    canvas: skia.Canvas,
    font_obj: SkiaFont,
    chip: ChipToken,
    cx: float,
    cy: float,
    w: float,
    h: float,
    radius: float,
    eff_sc: float,
    reveal_p: float,
    emphasis: float,
    alpha: float,
) -> None:
    """Renders an individual tactile SDF pill with masked slide-up reveal & active glow."""
    rp = _clamp01(reveal_p)
    a = _clamp01(alpha) * rp
    if rp <= 0.01 or a <= 0.01:
        return

    emp = _clamp01(emphasis)
    col = chip.color[:3]
    base_bg = chip.bg_color[:3] if chip.bg_color else (18, 21, 30)
    # Modern restrained slate fill with subtle accent tint; accent stays inside typography/dot
    top_rgb = _mix_rgb(base_bg, col, 0.08 + 0.08 * emp)
    bot_rgb = _mix_rgb(base_bg, (10, 12, 18), 0.35)

    border_alpha = int(round((115.0 + 75.0 * emp) * a))
    bg_alpha = int(round((220.0 + 22.0 * emp) * a))
    bw = max(1.0, (1.35 + 0.45 * emp) * eff_sc)
    glow_a = (0.04 + 0.14 * emp) * a
    glow_w = (4.0 + 6.0 * emp) * eff_sc

    # Crisp entrance motion: masked slide-up + subtle 0.94 -> 1.0 + 0.045*emp tactile lift
    settle_p = _ease_settle(rp)
    slide_y = (1.0 - Easing.ease_out_cubic(rp)) * (14.0 * eff_sc)
    scale_chip = (0.94 + 0.06 * settle_p) * (1.0 + 0.045 * emp)

    # Expand outer clip bounds as chip finishes entering so outer glow is never abruptly clipped
    glow_margin = (22.0 * eff_sc) * max(0.0, min(1.0, (rp - 0.55) / 0.45))
    clip_pad_x = max(4.0 * eff_sc, glow_margin)
    clip_pad_top = max(4.0 * eff_sc, glow_margin)
    clip_pad_bot = max(2.0 * eff_sc, glow_margin)

    canvas.save()
    clip_rect = skia.Rect.MakeXYWH(
        cx - w * 0.5 - clip_pad_x,
        cy - h * 0.5 - clip_pad_top,
        w + clip_pad_x * 2.0,
        h + clip_pad_top + clip_pad_bot,
    )
    canvas.clipRect(clip_rect, doAntiAlias=True)
    canvas.translate(cx, cy + slide_y)
    canvas.scale(scale_chip, scale_chip)

    draw_sdf_card_to_canvas(
        canvas,
        -w * 0.5,
        -h * 0.5,
        w,
        h,
        radius,
        bg_color=(*bot_rgb, bg_alpha),
        border_color=(*col, border_alpha),
        border_width=bw,
        glow_pad=0,
        glow_color=col,
        glow_alpha=glow_a,
        glow_width=glow_w,
        gradient=(top_rgb, bot_rgb),
        gradient_angle=125.0,
        sheen_factor=0.10 + 0.12 * emp,
        top_rim=True,
        specular_border=True,
        border_gradient_angle=132.0,
        inner_bevel=True,
        inner_blooms=(((0.20, 0.18), col, 0.72, 0.14 + 0.10 * emp),),
    )

    if chip.text_color is not None:
        base_tc = chip.text_color[:3]
    else:
        base_tc = _mix_rgb(col, (255, 255, 255), 0.58)
    tc = _mix_rgb(base_tc, (255, 255, 255), 0.48 * emp)

    text_cx = 0.0
    if chip.accent_dot:
        dot_r = max(2.5, 4.2 * eff_sc)
        dot_x = -w * 0.5 + 18.0 * eff_sc + dot_r
        canvas.drawCircle(
            dot_x,
            0.0,
            dot_r * 2.1,
            skia.Paint(Color=_parse_color(col, 0.28 * a), AntiAlias=True),
        )
        canvas.drawCircle(
            dot_x,
            0.0,
            dot_r,
            skia.Paint(Color=_parse_color(col, a), AntiAlias=True),
        )
        text_cx = (dot_r + 5.0 * eff_sc) * 0.7

    font_obj.draw_to_canvas(
        canvas,
        chip.text,
        (text_cx + 1.0 * eff_sc, 1.5 * eff_sc),
        color=(0, 0, 0),
        anchor="center",
        alpha=0.55 * a,
    )
    font_obj.draw_to_canvas(
        canvas,
        chip.text,
        (text_cx, 0.0),
        color=tc,
        anchor="center",
        alpha=a,
    )
    canvas.restore()


def _draw_editorial_token_to_canvas(
    canvas: skia.Canvas,
    font_obj: SkiaFont,
    chip: ChipToken,
    cx: float,
    cy: float,
    w: float,
    h: float,
    tw: float,
    th: float,
    eff_sc: float,
    reveal_p: float,
    emphasis: float,
    alpha: float,
    underline_emphasis: bool = True,
) -> None:
    """
    Renders crisp borderless studio typography with masked baseline slide-up,
    soft ambient glow on active focus, and a sleek animated accent underline sweep.
    """
    rp = _clamp01(reveal_p)
    a = _clamp01(alpha) * rp
    if rp <= 0.01 or a <= 0.01:
        return

    emp = _clamp01(emphasis)
    col = chip.color[:3]
    settle_p = _ease_settle(rp)
    slide_y = (1.0 - Easing.ease_out_cubic(rp)) * (15.0 * eff_sc)
    scale_tok = (0.95 + 0.05 * settle_p) * (1.0 + 0.04 * max(0.0, emp - 0.35))

    clip_pad_x = max(14.0 * eff_sc, tw * 0.14)
    clip_top = h * 0.5 + 14.0 * eff_sc
    clip_bot = h * 0.5 + 16.0 * eff_sc * max(0.0, min(1.0, (rp - 0.45) / 0.55))

    canvas.save()
    canvas.clipRect(
        skia.Rect.MakeXYWH(cx - w * 0.5 - clip_pad_x, cy - clip_top, w + clip_pad_x * 2.0, clip_top + clip_bot),
        doAntiAlias=True,
    )
    canvas.translate(cx, cy + slide_y)
    canvas.scale(scale_tok, scale_tok)

    # Ultra-soft ambient backlight behind focal spoken words (no harsh container edge)
    if emp > 0.38:
        glow_str = ((emp - 0.38) / 0.62) * a
        blur_r = max(4.0, 14.0 * eff_sc)
        canvas.drawOval(
            skia.Rect.MakeXYWH(-tw * 0.58, -th * 0.55, tw * 1.16, th * 1.10),
            skia.Paint(
                Color=_parse_color(col, 0.16 * glow_str),
                AntiAlias=True,
                MaskFilter=skia.MaskFilter.MakeBlur(skia.kNormal_BlurStyle, blur_r),
            ),
        )

    if chip.text_color is not None:
        base_tc = chip.text_color[:3]
    else:
        base_tc = _mix_rgb(col, (255, 255, 255), 0.36)
    tc = _mix_rgb(base_tc, _mix_rgb(col, (255, 255, 255), 0.72), max(0.0, emp - 0.25))

    sd = max(1.0, 1.6 * eff_sc)
    font_obj.draw_to_canvas(canvas, chip.text, (sd * 0.7, sd), color=(0, 0, 0), anchor="center", alpha=0.68 * a)
    font_obj.draw_to_canvas(canvas, chip.text, (0.0, 0.0), color=tc, anchor="center", alpha=a)

    # Sleek glowing underline bar sweeping left-to-right under active emphasized phrase
    if underline_emphasis and emp > 0.55 and rp > 0.45:
        u_p = Easing.ease_out_cubic(max(0.0, min(1.0, (emp - 0.55) / 0.45)))
        if u_p > 0.03:
            ul_y = th * 0.56 + 6.0 * eff_sc
            ul_w = tw * 0.96 * u_p
            x0 = -tw * 0.48
            x1 = x0 + ul_w
            _draw_glow_stroke(
                canvas,
                lambda cvs, paint: cvs.drawLine(x0, ul_y, x1, ul_y, paint),
                col,
                max(2.0, 2.8 * eff_sc),
                a * (0.35 + 0.65 * u_p),
                glow=0.85,
            )

    canvas.restore()


class PhraseChipRow:
    """
    Studio-grade animated relation typography row (e.g. ``Low Skill  ->  High Confidence``).
    Defaults to crisp borderless ``Inter`` / ``Oswald`` typography with vector connectors,
    masked slide-up reveals, and glowing underline emphasis so cards never suffer box-in-box nesting.
    """

    def __init__(
        self,
        chips: Sequence[Union[ChipToken, Tuple[Any, ...], Dict[str, Any], str]],
        operators: Optional[Sequence[str]] = None,
        operator: str = "->",
        *,
        font: str = "Inter",
        font_size: float = 28.0,
        boxed: bool = False,
        underline_emphasis: bool = True,
        pill_pad_x: float = 22.0,
        pill_pad_y: float = 11.0,
        chip_radius: Optional[float] = 14.0,
        gap: float = 14.0,
        op_width: float = 38.0,
        max_width: Optional[float] = 840.0,
        dock: bool = False,
        dock_bg: Tuple[int, int, int] = (14, 19, 32),
        dock_border: Tuple[int, int, int] = (44, 58, 82),
        dock_pad_x: float = 24.0,
        dock_pad_y: float = 12.0,
        dock_radius: float = 20.0,
        operator_color: Tuple[int, int, int] = (232, 240, 252),
        default_emphasis: float = 0.55,
    ) -> None:
        self.chips: List[ChipToken] = [_coerce_chip(c) for c in chips]
        n = len(self.chips)
        if operators is not None:
            self.operators = [str(o) for o in operators]
        else:
            self.operators = [str(operator)] * max(0, n - 1)
        self.font = font
        self.font_size = float(font_size)
        self.boxed = bool(boxed)
        self.underline_emphasis = bool(underline_emphasis)
        self.pill_pad_x = float(pill_pad_x)
        self.pill_pad_y = float(pill_pad_y)
        self.chip_radius = chip_radius
        self.gap = float(gap)
        self.op_width = float(op_width)
        self.max_width = float(max_width) if max_width is not None else None
        self.dock = bool(dock)
        self.dock_bg = tuple(dock_bg)[:3]
        self.dock_border = tuple(dock_border)[:3]
        self.dock_pad_x = float(dock_pad_x)
        self.dock_pad_y = float(dock_pad_y)
        self.dock_radius = float(dock_radius)
        self.operator_color = tuple(operator_color)[:3]
        self.default_emphasis = _clamp01(default_emphasis)

    def _measure_layout(
        self,
        scene: Any,
        eff_sc: float,
        fit_max_px: Optional[float],
        use_boxed: bool,
    ) -> Tuple[List[Tuple[SkiaFont, float, float, float, float]], float, float, float]:
        """Measures logical-then-scaled phrase slots and fits within ``fit_max_px`` if needed."""
        def _measure_pass(scale_f: float):
            entries: List[Tuple[SkiaFont, float, float, float, float]] = []
            total_w = 0.0
            max_h = 0.0
            px_pad_x = (self.pill_pad_x if use_boxed else 4.0) * scale_f
            px_pad_y = (self.pill_pad_y if use_boxed else 6.0) * scale_f
            gap_px = self.gap * scale_f
            op_w_px = self.op_width * scale_f

            for i, ch in enumerate(self.chips):
                fname = ch.font or self.font
                f_obj = _resolve_chip_font(scene, fname, self.font_size * scale_f, ch.bold)
                tw, th = f_obj.measure(ch.text)
                dot_extra = (18.0 * scale_f) if (use_boxed and ch.accent_dot) else 0.0
                pw = float(tw) + px_pad_x * 2.0 + dot_extra
                ph = max(float(th) + px_pad_y * 2.0, self.font_size * scale_f * 1.38 + px_pad_y)
                entries.append((f_obj, pw, ph, float(tw), float(th)))
                total_w += pw
                if ph > max_h:
                    max_h = ph
                if i < len(self.operators):
                    total_w += gap_px * 2.0 + op_w_px
            if self.dock:
                total_w += self.dock_pad_x * 2.0 * scale_f
            return entries, total_w, max_h, scale_f

        entries, total_w, max_h, cur_sc = _measure_pass(eff_sc)
        if fit_max_px is not None and total_w > fit_max_px and total_w > 1.0:
            shrink = fit_max_px / total_w
            entries, total_w, max_h, cur_sc = _measure_pass(eff_sc * shrink)
        return entries, total_w, max_h, cur_sc

    def draw_at_canvas(
        self,
        canvas: skia.Canvas,
        scene: Any,
        cx_px: float,
        cy_px: float,
        eff_sc: float,
        *,
        progress: float = 1.0,
        emphasis: Optional[Sequence[float]] = None,
        alpha: float = 1.0,
        max_width_override: Optional[float] = None,
        boxed_override: Optional[bool] = None,
    ) -> Rect:
        """Draws directly onto ``canvas`` centered at pixel ``(cx_px, cy_px)`` with scale ``eff_sc``."""
        if not self.chips or alpha <= 0.01 or progress <= 0.01:
            return Rect(cx_px, cy_px, 0, 0)

        a = _clamp01(alpha)
        p = _clamp01(progress)
        # Never allow box-inside-box nesting when rendered inside a dock or parent card override
        use_boxed = bool(boxed_override) if boxed_override is not None else (self.boxed and not self.dock)
        eff_max_l = max_width_override if max_width_override is not None else self.max_width
        fit_max_px = (eff_max_l * eff_sc) if eff_max_l is not None else None

        entries, total_w, max_h, fit_sc = self._measure_layout(scene, eff_sc, fit_max_px, use_boxed)
        inner_w = total_w - (self.dock_pad_x * 2.0 * fit_sc if self.dock else 0.0)
        dock_h = max_h + (self.dock_pad_y * 2.0 * fit_sc if self.dock else 0.0)

        # Draw single grounded outer frosted dock if requested
        if self.dock:
            dock_p = Easing.ease_out_cubic(min(1.0, p / 0.36))
            dock_slide = (1.0 - dock_p) * (10.0 * fit_sc)
            dock_a = a * dock_p
            if dock_a > 0.01:
                canvas.save()
                canvas.translate(cx_px, cy_px + dock_slide)
                draw_sdf_card_to_canvas(
                    canvas,
                    -total_w * 0.5,
                    -dock_h * 0.5,
                    total_w,
                    dock_h,
                    min(self.dock_radius * fit_sc, dock_h * 0.5),
                    bg_color=(*self.dock_bg, int(round(218 * dock_a))),
                    border_color=(*self.dock_border, int(round(185 * dock_a))),
                    border_width=max(1.2, 1.6 * fit_sc),
                    glow_pad=0,
                    glow_color=self.chips[0].color,
                    glow_alpha=0.14 * dock_a,
                    glow_width=10.0 * fit_sc,
                    gradient=(_mix_rgb(self.dock_bg, (255, 255, 255), 0.06), self.dock_bg),
                    gradient_angle=90.0,
                    sheen_factor=0.06,
                    top_rim=True,
                )
                canvas.restore()

        n = len(self.chips)
        total_slots = max(1, 2 * n - 1)
        win = 0.42 if total_slots > 1 else 1.0
        step = (1.0 - win) / max(1, total_slots - 1) if total_slots > 1 else 0.0

        gap_px = self.gap * fit_sc
        op_w_px = self.op_width * fit_sc
        cur_x = cx_px - inner_w * 0.5

        for i, (chip, (f_obj, pw, ph, tw, th)) in enumerate(zip(self.chips, entries)):
            slot_idx = 2 * i
            s0 = slot_idx * step
            cp = _clamp01((p - s0) / win) if win > 0 else p
            emp = float(emphasis[i]) if (emphasis is not None and i < len(emphasis)) else self.default_emphasis

            if use_boxed:
                r_pill = min(float(self.chip_radius * fit_sc), ph * 0.5) if self.chip_radius is not None else (ph * 0.5)
                _draw_pill_to_canvas(
                    canvas,
                    f_obj,
                    chip,
                    cur_x + pw * 0.5,
                    cy_px,
                    pw,
                    ph,
                    r_pill,
                    fit_sc,
                    cp,
                    emp,
                    a,
                )
            else:
                _draw_editorial_token_to_canvas(
                    canvas,
                    f_obj,
                    chip,
                    cur_x + pw * 0.5,
                    cy_px,
                    pw,
                    ph,
                    tw,
                    th,
                    fit_sc,
                    cp,
                    emp,
                    a,
                    underline_emphasis=self.underline_emphasis,
                )
            cur_x += pw

            if i < len(self.operators):
                op_str = self.operators[i]
                op_slot = slot_idx + 1
                os0 = op_slot * step
                op_p = _clamp01((p - os0) / win) if win > 0 else p
                next_col = self.chips[i + 1].color if (i + 1) < len(self.chips) else chip.color
                next_emp = float(emphasis[i + 1]) if (emphasis is not None and (i + 1) < len(emphasis)) else self.default_emphasis
                op_acc = next_col if (op_str.strip() in ("==>", "⇒", "!=", "≠")) else _mix_rgb(self.operator_color, next_col, 0.45 * next_emp)
                op_cx = cur_x + gap_px + op_w_px * 0.5
                _draw_vector_operator(
                    canvas,
                    op_str,
                    op_cx,
                    cy_px,
                    op_w_px,
                    op_p,
                    a,
                    fit_sc,
                    color=self.operator_color,
                    accent_color=op_acc,
                )
                cur_x += gap_px * 2.0 + op_w_px

        return Rect(cx_px - total_w * 0.5, cy_px - dock_h * 0.5, total_w, dock_h)

    def draw(
        self,
        scene: Any,
        center: Tuple[float, float],
        *,
        progress: float = 1.0,
        emphasis: Optional[Sequence[float]] = None,
        alpha: float = 1.0,
        camera: Optional[Any] = None,
        scale_mul: float = 1.0,
        target: Optional[Any] = None,
    ) -> Rect:
        """Draws the phrase chip row in logical screen space or world space (when ``camera`` is given)."""
        surf = target if target is not None else scene.screen
        canvas = resolve_skia_canvas(surf)
        sc = max(0.01, float(getattr(scene, "scale", 1.0)))
        if camera is not None:
            px, py = camera.transform(float(center[0]), float(center[1]))
            cam_ratio = float(getattr(camera, "zoom", sc)) / sc
        else:
            px, py = scene.to_screen_point((float(center[0]), float(center[1])))
            cam_ratio = 1.0
        eff_sc = sc * cam_ratio * float(scale_mul)
        return self.draw_at_canvas(
            canvas,
            scene,
            float(px),
            float(py),
            eff_sc,
            progress=progress,
            emphasis=emphasis,
            alpha=alpha,
        )


def draw_phrase_relation(
    scene: Any,
    chips: Sequence[Union[ChipToken, Tuple[Any, ...], Dict[str, Any], str]],
    center: Tuple[float, float],
    *,
    operators: Optional[Sequence[str]] = None,
    operator: str = "->",
    progress: float = 1.0,
    emphasis: Optional[Sequence[float]] = None,
    alpha: float = 1.0,
    camera: Optional[Any] = None,
    **row_opts: Any,
) -> Rect:
    """Immediate-mode helper constructing and rendering a ``PhraseChipRow`` in one call."""
    row = PhraseChipRow(chips=chips, operators=operators, operator=operator, **row_opts)
    return row.draw(scene, center=center, progress=progress, emphasis=emphasis, alpha=alpha, camera=camera)


def draw_studio_card_group(
    scene: Any,
    center: Tuple[float, float],
    width: float,
    height: float,
    *,
    title: Optional[str] = None,
    title_font: str = "Oswald",
    title_size: float = 42.0,
    title_color: Tuple[int, int, int] = (255, 255, 255),
    subtitle_row: Optional[PhraseChipRow] = None,
    row_progress: float = 1.0,
    row_emphasis: Optional[Sequence[float]] = None,
    border_color: Tuple[int, int, int] = (56, 189, 248),
    bg_top: Tuple[int, int, int] = (24, 34, 62),
    bg_bottom: Tuple[int, int, int] = (10, 14, 22),
    corner_radius: float = 22.0,
    glow_alpha: float = 0.42,
    alpha: float = 1.0,
    pop_scale: float = 1.0,
    title_alpha: float = 1.0,
    divider_progress: Optional[float] = None,
    title_offset_y: Optional[float] = None,
    row_offset_y: float = 36.0,
    padding_x: float = 34.0,
    camera: Optional[Any] = None,
    target: Optional[Any] = None,
) -> Rect:
    """
    Renders an SDF card shell, uppercase headline, subtle gradient rule, and ``PhraseChipRow``
    under ONE unified Skia transform so child elements never float or scale out of sync.
    """
    a = _clamp01(alpha)
    if a <= 0.01:
        return Rect(center[0], center[1], 0, 0)

    surf = target if target is not None else scene.screen
    canvas = resolve_skia_canvas(surf)
    sc = max(0.01, float(getattr(scene, "scale", 1.0)))
    if camera is not None:
        cx_px, cy_px = camera.transform(float(center[0]), float(center[1]))
        eff_sc = sc * (float(getattr(camera, "zoom", sc)) / sc)
    else:
        cx_px, cy_px = scene.to_screen_point((float(center[0]), float(center[1])))
        eff_sc = sc

    w_px = float(width) * eff_sc
    h_px = float(height) * eff_sc
    rad_px = min(float(corner_radius) * eff_sc, min(w_px, h_px) * 0.5)

    canvas.save()
    canvas.translate(float(cx_px), float(cy_px))
    if abs(pop_scale - 1.0) > 1e-4:
        canvas.scale(float(pop_scale), float(pop_scale))

    draw_sdf_card_to_canvas(
        canvas,
        -w_px * 0.5,
        -h_px * 0.5,
        w_px,
        h_px,
        rad_px,
        bg_color=(*bg_bottom[:3], int(round(236 * a))),
        border_color=(*border_color[:3], int(round(240 * a))),
        border_width=max(1.5, 2.0 * eff_sc),
        glow_pad=0,
        glow_color=border_color[:3],
        glow_alpha=glow_alpha * a,
        glow_width=14.0 * eff_sc,
        gradient=(bg_top[:3], bg_bottom[:3]),
        gradient_angle=128.0,
        sheen_factor=0.14,
        top_rim=True,
        specular_border=True,
        border_gradient_angle=135.0,
        inner_bevel=True,
        inner_blooms=(((0.18, 0.16), border_color[:3], 0.78, 0.18),),
        shadow_alpha=0.38,
        shadow_blur=24.0 * eff_sc,
        shadow_offset=(0.0, 11.0 * eff_sc),
        noise_alpha=0.03,
    )

    if title:
        ta = a * _clamp01(title_alpha)
        f_title = _resolve_chip_font(scene, title_font, float(title_size) * eff_sc, True)
        eff_title_off = (-46.0 if subtitle_row is not None else 0.0) if title_offset_y is None else float(title_offset_y)
        ty_px = eff_title_off * eff_sc
        f_title.draw_to_canvas(
            canvas,
            title,
            (1.5 * eff_sc, ty_px + 2.0 * eff_sc),
            color=(0, 0, 0),
            anchor="center",
            alpha=0.55 * ta,
        )
        f_title.draw_to_canvas(
            canvas,
            title,
            (0.0, ty_px),
            color=title_color[:3],
            anchor="center",
            alpha=ta,
        )

        dp = _clamp01((row_progress if subtitle_row is not None else 0.0) if divider_progress is None else divider_progress)
        if dp > 0.02:
            div_hw = min(w_px * 0.36, 220.0 * eff_sc) * Easing.ease_out_cubic(dp)
            div_y = (eff_title_off + float(title_size) * 0.62) * eff_sc
            p_div = skia.Paint(
                Style=skia.Paint.kStroke_Style,
                StrokeWidth=max(1.2, 2.0 * eff_sc),
                AntiAlias=True,
            )
            p_div.setShader(
                skia.GradientShader.MakeLinear(
                    [skia.Point(-div_hw, div_y), skia.Point(div_hw, div_y)],
                    [
                        skia.ColorSetARGB(0, *border_color[:3]),
                        skia.ColorSetARGB(int(round(190 * ta)), *border_color[:3]),
                        skia.ColorSetARGB(0, *border_color[:3]),
                    ],
                    [0.0, 0.5, 1.0],
                )
            )
            canvas.drawLine(-div_hw, div_y, div_hw, div_y, p_div)

    if subtitle_row is not None and row_progress > 0.01:
        max_inner_l = max(160.0, float(width) - float(padding_x) * 2.0)
        subtitle_row.draw_at_canvas(
            canvas,
            scene,
            0.0,
            float(row_offset_y) * eff_sc,
            eff_sc,
            progress=row_progress,
            emphasis=row_emphasis,
            alpha=a,
            max_width_override=max_inner_l,
            boxed_override=False,
        )

    canvas.restore()
    return Rect(cx_px - w_px * 0.5, cy_px - h_px * 0.5, w_px, h_px)


def draw_curve_callout_pill(
    scene: Any,
    world_pos: Tuple[float, float],
    text: str,
    *,
    color: Tuple[int, int, int] = (250, 204, 21),
    bg_color: Tuple[int, int, int] = (14, 20, 34),
    font: str = "Oswald",
    font_size: float = 28.0,
    stem_height: float = 26.0,
    pad_x: float = 16.0,
    pad_y: float = 7.0,
    progress: float = 1.0,
    alpha: float = 1.0,
    camera: Optional[Any] = None,
    direction: str = "up",
    target: Optional[Any] = None,
) -> None:
    """
    Renders a precision-anchored data-point callout pill connected to ``world_pos`` by a
    luminous node and hairline stem with a masked slide reveal (zero outline tracing).
    """
    p = _clamp01(progress)
    a = _clamp01(alpha)
    if p <= 0.01 or a <= 0.01:
        return

    surf = target if target is not None else scene.screen
    canvas = resolve_skia_canvas(surf)
    sc = max(0.01, float(getattr(scene, "scale", 1.0)))
    if camera is not None:
        ax_px, ay_px = camera.transform(float(world_pos[0]), float(world_pos[1]))
        eff_sc = sc * (float(getattr(camera, "zoom", sc)) / sc)
    else:
        ax_px, ay_px = scene.to_screen_point((float(world_pos[0]), float(world_pos[1])))
        eff_sc = sc

    sgn = -1.0 if direction == "up" else 1.0
    pin_p = Easing.ease_out_cubic(min(1.0, p / 0.45))
    pill_p = _clamp01((p - 0.25) / 0.75)

    # 1. Glowing anchor dot locked to data point
    dot_r = 5.2 * eff_sc * pin_p
    canvas.drawCircle(
        float(ax_px),
        float(ay_px),
        dot_r * 2.8,
        skia.Paint(
            Color=_parse_color(color, 0.30 * a * pin_p),
            AntiAlias=True,
            MaskFilter=skia.MaskFilter.MakeBlur(skia.kNormal_BlurStyle, max(1.0, 5.5 * eff_sc)),
        ),
    )
    canvas.drawCircle(
        float(ax_px),
        float(ay_px),
        dot_r,
        skia.Paint(Color=_parse_color(color, a * pin_p), AntiAlias=True),
    )

    # 2. Hairline telemetry stem
    stem_px = float(stem_height) * eff_sc * pin_p
    stem_end_y = float(ay_px) + sgn * stem_px
    _draw_glow_stroke(
        canvas,
        lambda cvs, paint: cvs.drawLine(float(ax_px), float(ay_px), float(ax_px), stem_end_y, paint),
        color,
        max(1.5, 2.2 * eff_sc),
        a * pin_p,
        glow=0.75,
    )

    if pill_p <= 0.01:
        return

    # 3. Anchored pill sliding cleanly from stem end inside a clip mask
    f_lbl = _resolve_chip_font(scene, font, float(font_size) * eff_sc, True)
    tw, th = f_lbl.measure(str(text))
    pw = float(tw) + float(pad_x) * 2.0 * eff_sc
    ph = max(float(th) + float(pad_y) * 2.0 * eff_sc, float(font_size) * eff_sc * 1.32)
    pill_cy = stem_end_y + sgn * (ph * 0.5 + 3.0 * eff_sc)

    token = ChipToken(text=str(text), color=color[:3], font=font, bold=True, bg_color=bg_color[:3])
    _draw_pill_to_canvas(
        canvas,
        f_lbl,
        token,
        float(ax_px),
        pill_cy,
        pw,
        ph,
        min(10.0 * eff_sc, ph * 0.5),
        eff_sc,
        pill_p,
        0.75,
        a,
    )


def draw_studio_pill(
    scene: Any,
    text: str,
    center: Tuple[float, float],
    *,
    width: Optional[float] = None,
    height: Optional[float] = None,
    font: str = "Inter",
    font_size: float = 24.0,
    color: Tuple[int, int, int] = (56, 189, 248),
    text_color: Optional[Tuple[int, int, int]] = None,
    bg_color: Tuple[int, int, int] = (14, 20, 34),
    corner_radius: Optional[float] = 18.0,
    accent_dot: bool = False,
    emphasis: float = 0.70,
    progress: float = 1.0,
    alpha: float = 1.0,
    pop_scale: float = 1.0,
    pad_x: float = 24.0,
    pad_y: float = 14.0,
    camera: Optional[Any] = None,
    target: Optional[Any] = None,
) -> Rect:
    """
    Renders a single unified SDF pill + optional glowing dot + typography under one transform.
    Prevents container scale from decoupling from text position.
    """
    a = _clamp01(alpha)
    p = _clamp01(progress)
    if a <= 0.01 or p <= 0.01:
        return Rect(center[0], center[1], 0, 0)

    surf = target if target is not None else scene.screen
    canvas = resolve_skia_canvas(surf)
    sc = max(0.01, float(getattr(scene, "scale", 1.0)))
    if camera is not None:
        cx_px, cy_px = camera.transform(float(center[0]), float(center[1]))
        eff_sc = sc * (float(getattr(camera, "zoom", sc)) / sc)
    else:
        cx_px, cy_px = scene.to_screen_point((float(center[0]), float(center[1])))
        eff_sc = sc

    f_obj = _resolve_chip_font(scene, font, float(font_size) * eff_sc, True)
    tw, th = f_obj.measure(str(text))
    pw = (float(width) * eff_sc) if width is not None else (float(tw) + float(pad_x) * 2.0 * eff_sc + (18.0 * eff_sc if accent_dot else 0.0))
    ph = (float(height) * eff_sc) if height is not None else max(float(th) + float(pad_y) * 2.0 * eff_sc, float(font_size) * eff_sc * 1.45)
    rad = min(float(corner_radius * eff_sc), ph * 0.5) if corner_radius is not None else (ph * 0.5)

    canvas.save()
    canvas.translate(float(cx_px), float(cy_px))
    if abs(pop_scale - 1.0) > 1e-4:
        canvas.scale(float(pop_scale), float(pop_scale))

    token = ChipToken(
        text=str(text),
        color=color[:3],
        font=font,
        bold=True,
        text_color=text_color[:3] if text_color else None,
        bg_color=bg_color[:3],
        accent_dot=accent_dot,
    )
    _draw_pill_to_canvas(
        canvas,
        f_obj,
        token,
        0.0,
        0.0,
        pw,
        ph,
        rad,
        eff_sc,
        p,
        emphasis,
        a,
    )
    canvas.restore()
    return Rect(cx_px - pw * 0.5, cy_px - ph * 0.5, pw, ph)
