"""
CC BY 4.0 Studio Attribution Renderer for Clinical 3D Anatomy (DBCLS BodyParts3D).
Part of the Medical Visualization Subsystem in engine.biology.human_anatomy.tools
"""

import re
from typing import Any, Optional, Tuple

import skia

from engine.core.font import get_font
from engine.core.rect import canvas_ui_scale, compute_viewport_fit
from engine.core.surface import Surface
from engine.biology.human_anatomy.loader import get_anatomy_attribution

__all__ = [
    "_STUDIO_DEFAULT_ALPHA",
    "draw_anatomy_attribution",
    "draw_attribution_notice",
    "format_anatomy_attribution",
]

_STUDIO_DEFAULT_ALPHA = 0.72
_CC_BY_4_SHORT = "CC BY 4.0 (creativecommons.org/licenses/by/4.0/)"
_CC_BY_4_FULL = "CC Attribution 4.0 International (https://creativecommons.org/licenses/by/4.0/)"

_BP3D_COMPACT_CREDIT = (
    "Source: BodyParts3D, © The Database Center for Life Science (DBCLS) · "
    f"dbarchive.biosciencedbc.jp/en/bodyparts3d/ · Modified · {_CC_BY_4_SHORT}"
)
_BP3D_FULL_CREDIT = (
    "BodyParts3D, © The Database Center for Life Science · "
    f"https://dbarchive.biosciencedbc.jp/en/bodyparts3d/ · Modified · {_CC_BY_4_FULL}"
)


def format_anatomy_attribution(raw_attr: str, compact: bool = True) -> str:
    """Formats raw asset attribution metadata for CC BY 4.0 compliance (returns ``""`` for CC0/public domain)."""
    cleaned = str(raw_attr or "").strip()
    if not cleaned:
        return ""
    low = cleaned.lower()
    if low == "none" or "cc0" in low or "public domain" in low:
        return ""
    if "bodyparts3d" in low:
        return _BP3D_COMPACT_CREDIT if compact else _BP3D_FULL_CREDIT
    if "hubmap" in low or "humanatlas" in low or "hra v" in low:
        ver_m = re.search(r"\bv(\d+\.\d+(?:\.\d+)?)\b", cleaned, flags=re.IGNORECASE)
        ver = f"v{ver_m.group(1)}" if ver_m else "v2.5"
        if compact:
            return (
                f"Source: HuBMAP Human Reference Atlas (HRA {ver}) · "
                f"humanatlas.io/3d-reference-library · Modified · {_CC_BY_4_SHORT}"
            )
        return (
            f"HuBMAP Human Reference Atlas (HRA {ver}) · "
            f"https://humanatlas.io/3d-reference-library · Modified · {_CC_BY_4_FULL}"
        )
    if "modified" not in low:
        return f"{cleaned} · Modified"
    return cleaned


def _split_editorial_lines(text: str, font_obj: Any, max_width: float) -> Tuple[str, Optional[str]]:
    """Splits a delimited credit into a primary source line and secondary URL/license line."""
    raw = str(text or "").strip()
    if "\n" in raw:
        parts = [p.strip() for p in raw.split("\n", 1)]
        return parts[0], (parts[1] if len(parts) > 1 and parts[1] else None)
    if " · " not in raw:
        return raw, None
    segments = [s.strip() for s in raw.split(" · ") if s.strip()]
    if len(segments) <= 1:
        return raw, None
    # Group domain/URL, Modified, and license tag on the quiet secondary line
    if len(segments) >= 3 and (
        "dbarchive." in segments[1]
        or "humanatlas.io" in segments[1]
        or "http" in segments[1]
        or "modified" in segments[-2].lower()
    ):
        return segments[0], " · ".join(segments[1:])
    if font_obj.measure(raw)[0] <= max_width * 0.75:
        return segments[0], " · ".join(segments[1:])
    best_split = 1
    best_diff = float("inf")
    for idx in range(1, len(segments)):
        w_left = font_obj.measure(" · ".join(segments[:idx]))[0]
        w_right = font_obj.measure(" · ".join(segments[idx:]))[0]
        diff = abs(w_left - w_right)
        if diff < best_diff:
            best_diff = diff
            best_split = idx
    return " · ".join(segments[:best_split]), " · ".join(segments[best_split:])


def _draw_editorial_credit(
    surface: Surface,
    text: str,
    origin_xy: Tuple[float, float],
    max_width: float,
    sc: float,
    alpha: float,
) -> float:
    """Draws a minimal, high-budget documentary corner credit and returns rendered block height."""
    x0, y0 = float(origin_xy[0]), float(origin_xy[1])
    sz_pri = max(11, int(round(14.2 * sc)))
    sz_sec = max(10, int(round(11.8 * sc)))
    f_pri = get_font("Inter", size=sz_pri, bold=True)
    f_sec = get_font("Inter", size=sz_sec, bold=False)

    line1, line2 = _split_editorial_lines(text, f_pri, max_width)
    h1 = float(f_pri.measure(line1)[1])
    gap = max(2.8, 3.2 * sc)
    h2 = float(f_sec.measure(line2)[1]) if line2 else 0.0
    total_h = (h1 + gap + h2) if line2 else h1

    bar_w = max(3.6, 4.4 * sc)
    bar_x = x0
    sk_f1 = getattr(f_pri, "skia_font", None)
    sk_f2 = getattr(f_sec, "skia_font", None)
    if sk_f1 is not None:
        m1 = sk_f1.getMetrics()
        # Exact top of Line 1 uppercase letters (`anchor="topleft"` places baseline at y0 - m1.fAscent)
        bar_top = y0 + (-float(m1.fAscent) - float(m1.fCapHeight)) - 0.35 * sc
        if line2 and sk_f2 is not None:
            m2 = sk_f2.getMetrics()
            y2_base = (y0 + h1 + gap) + (-float(m2.fAscent))
            # Align flush with full rendered bottom of Line 2 (descender / slash ink)
            bar_bot = y2_base + float(m2.fDescent) * 0.92
        else:
            bar_bot = y0 + (-float(m1.fAscent)) + float(m1.fDescent) * 0.85
        bar_y = bar_top
        bar_h = max(bar_bot - bar_top, sz_pri * 0.90)
    else:
        bar_y = y0 + max(2.6, 3.2 * sc)
        bar_h = max(total_h - max(3.5, 4.2 * sc), sz_pri * 0.90)
    text_x = bar_x + bar_w + max(10.0, 11.5 * sc)
    sh_off_y = max(1.0, 1.4 * sc)

    canvas = getattr(surface, "canvas", None)
    bar_radius = max(1.0, min(1.8 * sc, bar_w * 0.34))
    bar_rect = skia.Rect.MakeXYWH(bar_x, bar_y, bar_w, bar_h)

    if canvas is not None:
        # Soft outer studio glow behind the vertical accent rule
        glow_a = max(0, min(255, int(round(255 * 0.24 * alpha))))
        p_glow = skia.Paint(
            AntiAlias=True,
            Color=skia.ColorSetARGB(glow_a, 56, 189, 248),
            MaskFilter=skia.MaskFilter.MakeBlur(skia.kNormal_BlurStyle, max(2.0, 3.2 * sc)),
        )
        canvas.drawRoundRect(bar_rect, bar_radius, bar_radius, p_glow)

        # Grounded drop shadow
        sh_a = max(0, min(255, int(round(255 * 0.50 * alpha))))
        sh_rect = skia.Rect.MakeXYWH(bar_x, bar_y + sh_off_y * 0.85, bar_w, bar_h)
        p_sh = skia.Paint(
            AntiAlias=True,
            Color=skia.ColorSetARGB(sh_a, 0, 0, 0),
            MaskFilter=skia.MaskFilter.MakeBlur(skia.kNormal_BlurStyle, max(0.8, 1.0 * sc)),
        )
        canvas.drawRoundRect(sh_rect, bar_radius, bar_radius, p_sh)

        # Thicker luminous vertical accent bar with top-to-bottom studio gradient
        bar_a = max(0, min(255, int(round(255 * 0.94 * alpha))))
        p_bar = skia.Paint(AntiAlias=True)
        p_bar.setShader(
            skia.GradientShader.MakeLinear(
                [skia.Point(bar_x, bar_y), skia.Point(bar_x, bar_y + bar_h)],
                [
                    skia.ColorSetARGB(bar_a, 186, 230, 253),  # Luminous sky top
                    skia.ColorSetARGB(bar_a, 56, 189, 248),   # Cyan core
                    skia.ColorSetARGB(bar_a, 37, 99, 235),    # Deep sapphire base
                ],
                [0.0, 0.48, 1.0],
            )
        )
        canvas.drawRoundRect(bar_rect, bar_radius, bar_radius, p_bar)
    else:
        surface.draw_rect(
            (bar_x, bar_y + sh_off_y * 0.85, bar_w, bar_h),
            fill=(0, 0, 0),
            radius=bar_radius,
            alpha=0.50 * alpha,
        )
        surface.draw_rect(
            (bar_x, bar_y, bar_w, bar_h),
            fill=(96, 182, 250),
            radius=bar_radius,
            alpha=0.94 * alpha,
        )

    surface.draw_text(
        line1,
        (text_x, y0),
        font=f_pri,
        size=sz_pri,
        color=(241, 245, 249),
        alpha=min(1.0, 0.98 * alpha),
        shadow=True,
        shadow_offset=(0.0, sh_off_y),
        shadow_color=(0, 0, 0),
        shadow_alpha=0.68,  # SkiaFont multiplies shadow_alpha * alpha
    )
    if line2:
        surface.draw_text(
            line2,
            (text_x, y0 + h1 + gap),
            font=f_sec,
            size=sz_sec,
            color=(188, 204, 224),
            alpha=min(1.0, 0.88 * alpha),
            shadow=True,
            shadow_offset=(0.0, sh_off_y),
            shadow_color=(0, 0, 0),
            shadow_alpha=0.62,  # SkiaFont multiplies shadow_alpha * alpha
        )
    return float(total_h)


def draw_attribution_notice(
    surface: Surface,
    text: str,
    origin: Optional[Tuple[float, float]] = None,
    alpha: float = _STUDIO_DEFAULT_ALPHA,
    deduplicate: bool = True,
    immediate: bool = False,
) -> None:
    """
    Renders a studio-grade, deduplicated CC BY 4.0 source credit in the top-left safe margin.

    When ``surface.scene`` is attached and ``origin is None`` and ``immediate is False``,
    queues the notice (retaining max opacity per text) for end-of-frame HUD rendering;
    otherwise draws immediately onto ``surface`` (deduplicated per frame via ``_drawn_attributions``).
    """
    if alpha <= 0.01 or not text:
        return

    drawn = getattr(surface, "_drawn_attributions", None)
    if deduplicate and drawn is not None and text in drawn:
        return

    if not immediate and origin is None and getattr(surface, "scene", None) is not None:
        pending = getattr(surface, "_pending_attributions", None)
        if pending is None:
            pending = []
            surface._pending_attributions = pending
        for idx, item in enumerate(pending):
            if item[0] == text:
                if float(alpha) > item[1]:
                    pending[idx] = (text, float(alpha))
                return
        pending.append((text, float(alpha)))
        pending.sort(key=lambda item: item[0].lower())
        return

    canvas = surface.canvas
    if origin is None:
        base_sz = canvas.getBaseLayerSize()
        bw, bh = float(base_sz.width()), float(base_sz.height())
        if bw <= 0.0 or bh <= 0.0:
            bw = float(getattr(surface, "width", 1920))
            bh = float(getattr(surface, "height", 1080))
        res_sc = compute_viewport_fit(bw, bh)[0]
        margin_x = max(56.0 * res_sc, bw * 0.036)
        margin_y = max(72.0 * res_sc, bh * 0.0375) if bh > bw else max(8.0 * res_sc, bh * 0.008)
        y_cur = getattr(surface, "_attribution_next_y", None)
        eff_y = float(y_cur) if y_cur is not None else margin_y
        max_w = max(260.0 * res_sc, bw - margin_x * 2.0)

        canvas.save()
        canvas.resetMatrix()
        try:
            drawn_h = _draw_editorial_credit(surface, text, (margin_x, eff_y), max_w, res_sc, alpha)
        finally:
            canvas.restore()
        surface._attribution_next_y = eff_y + drawn_h + max(8.0, 10.0 * res_sc)
    else:
        ui_sc = canvas_ui_scale(canvas)
        _draw_editorial_credit(surface, text, (float(origin[0]), float(origin[1])), 640.0 * ui_sc, ui_sc, alpha)

    if deduplicate:
        if drawn is None:
            drawn = set()
            surface._drawn_attributions = drawn
        drawn.add(text)


def draw_anatomy_attribution(
    surface: Surface,
    origin: Optional[Tuple[float, float]] = None,
    organ: Optional[str] = None,
    compact: bool = True,
    alpha: float = 1.0,
    attribution_override: Optional[str] = None,
) -> None:
    """
    Renders the required CC BY 4.0 attribution notice derived from ``organ`` asset metadata.

    Args:
        surface: Target Skia ``Surface``.
        origin: Optional ``(x, y)`` top-left text anchor; defaults to top-left broadcast safe margin.
        organ: Optional organ key to pull asset-specific attribution metadata (skipped if empty/CC0).
        compact: If True, renders a compact single-line credit suited for studio frames/captions.
        alpha: Caller visibility multiplier (``0.0..1.0``), scaled internally by ``_STUDIO_DEFAULT_ALPHA``.
        attribution_override: Optional explicit attribution string (e.g. ``HumanBodyAtlas.attribution``)
            to use instead of querying ``load_clinical_asset``'s cache.
    """
    raw_attr = get_anatomy_attribution(organ) if attribution_override is None else attribution_override
    text = format_anatomy_attribution(raw_attr, compact=compact)
    if not text:
        return
    eff_alpha = _STUDIO_DEFAULT_ALPHA * max(0.0, min(1.0, float(alpha)))
    draw_attribution_notice(surface, text=text, origin=origin, alpha=eff_alpha, deduplicate=True)
