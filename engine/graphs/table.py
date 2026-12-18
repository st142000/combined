"""Tabular data visualization widget (Table) with LaTeX support, gradient headers, and boolean pills."""

from dataclasses import dataclass
import math
import re
from typing import Any, List, Optional, Tuple

import skia

from engine.core.font import get_font
from engine.core.surface import Surface
from engine.nodes import Node
from engine.typesetting import Formula
from .palettes import GradientPalette, _GraphProgressMixin, get_graph_font, compute_graph_scale, FONT_BODY, FONT_TITLE


@dataclass(slots=True)
class _TableDrawCtx:
    """Resolved per-frame metrics, fonts, palette, and progress state for `Table.draw`."""

    surface: Surface
    canvas: Any
    tl_x: float
    tl_y: float
    cx: float
    total_w_px: float
    total_h_px: float
    h_head_px: int
    h_row_px: int
    eff_opacity: int
    g_scale: float
    sc: float
    dark_pal: List[Tuple[int, int, int]]
    head_font: Any
    cell_font: Any
    prog_clamped: float
    is_disapp: bool

_LATEX_TO_UNICODE = [
    (r"\Rightarrow", "⇒"), (r"\implies", "⇒"), (r"=>", "⇒"),
    (r"\Leftrightarrow", "⇔"), (r"\iff", "⇔"), (r"<=>", "⇔"),
    (r"\rightarrow", "→"), (r"\to", "→"), (r"->", "→"),
    (r"\leftarrow", "←"), (r"<-", "←"),
    (r"\le", "≤"), (r"\leq", "≤"), (r"<=", "≤"),
    (r"\ge", "≥"), (r"\geq", "≥"), (r">=", "≥"),
    (r"\ne", "≠"), (r"\neq", "≠"), (r"!=", "≠"),
    (r"\neg", "¬"), (r"\sim", "¬"),
    (r"\pm", "±"), (r"+-", "±"),
    (r"\times", "×"), (r"\div", "÷"), (r"\approx", "≈"),
    (r"\equiv", "≡"), (r"\cdot", "·"), (r"\infty", "∞"),
    (r"\alpha", "α"), (r"\beta", "β"), (r"\theta", "θ"), (r"\pi", "π"),
    (r"\Delta", "Δ"), (r"\Omega", "Ω"), (r"\mu", "μ"), (r"\sigma", "σ"), (r"\lambda", "λ"),
]
_COMPLEX_MATH_MARKERS = (r"\frac", r"\int", r"\sum", r"\sqrt", r"\begin", r"\prod", "^", "_")
_BOOL_STRINGS = ("T", "True", "true", "F", "False", "false")
_TRUE_STRINGS = ("T", "True", "true")


class Table(_GraphProgressMixin, Node):
    """Animated styled data table supporting Unicode math, Formula LaTeX cells, and boolean pills."""

    def __init__(
        self,
        x=0,
        y=0,
        headers: List[str] = None,
        rows: List[List] = None,
        col_widths: List[int] = None,
        title: str = "",
        scale: float = 1.0,
        progress: Optional[float] = None,
        animate: Optional[bool] = None,
        start_time: Optional[float] = None,
        duration: Optional[float] = None,
        **opts,
    ):
        """Initialize instance state."""
        self.headers = headers or []
        self.rows = rows or []
        self.title = str(title)
        self._init_table_style(opts)
        mobj_opts = {k: opts.pop(k) for k in ("pos", "color", "opacity", "rotation") if k in opts}
        if opts:
            raise TypeError(f"Table() got unexpected keyword argument(s): {', '.join(sorted(opts))}")
        super().__init__(x=x, y=y, scale=scale, **mobj_opts)
        self._init_reveal_state(progress=progress, animate=animate, start_time=start_time, duration=duration)
        self._init_cells_and_formulas(col_widths)

    def _init_table_style(self, opts: dict) -> None:
        """Internal helper to init table style."""
        self.font_size = int(opts.pop("font_size", 26))
        self.cell_padding_x = int(opts.pop("cell_padding_x", 20))
        self.cell_padding_y = int(opts.pop("cell_padding_y", 12))
        self.row_height = max(int(opts.pop("row_height", 52)), int(self.font_size + 2 * self.cell_padding_y))
        self.header_row_height = opts.pop("header_row_height", None)
        self.header_palette = opts.pop("header_palette", "OCEAN")
        self.header_colors = opts.pop("header_colors", None)
        self.header_darken = float(opts.pop("header_darken", 0.35))
        self.alt_row_color = opts.pop("alt_row_color", (22, 34, 52))
        self.row_color = opts.pop("row_color", (14, 22, 34))
        self.border_color = opts.pop("border_color", (52, 75, 118))
        self.border_width = float(opts.pop("border_width", 1.8))
        h_fs, c_fs = opts.pop("header_font_size", None), opts.pop("cell_font_size", None)
        self.header_font_size = int(h_fs) if h_fs is not None else self.font_size
        self.cell_font_size = int(c_fs) if c_fs is not None else self.font_size
        self.bold_cells = bool(opts.pop("bold_cells", True))
        self.font_name = opts.pop("font_name", None)
        self.header_font_name = opts.pop("header_font_name", None) or self.font_name or FONT_TITLE
        self.cell_font_name = opts.pop("cell_font_name", None) or self.font_name or (FONT_TITLE if self.bold_cells else FONT_BODY)
        self.bool_pill = bool(opts.pop("bool_pill", False))
        self.pill_width = opts.pop("pill_width", None)
        self.pill_height = opts.pop("pill_height", None)
        self.pill_radius = opts.pop("pill_radius", None)
        self.cell_align = str(opts.pop("cell_align", "center"))
        self.col_alignments = opts.pop("col_alignments", None)
        self.corner_radius = float(opts.pop("corner_radius", 12.0))
        self.show_vertical_lines = bool(opts.pop("show_vertical_lines", False))
        self.vertical_line_alpha = int(opts.pop("vertical_line_alpha", 40))
        self.row_divider_alpha = int(opts.pop("row_divider_alpha", 45))
        self.header_divider_alpha = int(opts.pop("header_divider_alpha", 100))
        self.header_divider_width = float(opts.pop("header_divider_width", 1.5))
        self.bool_tint = bool(opts.pop("bool_tint", True))
        self.true_color = opts.pop("true_color", (95, 235, 195))
        self.false_color = opts.pop("false_color", (255, 120, 130))
        self.cell_text_color = opts.pop("cell_text_color", (225, 235, 250))
        self.header_text_color = opts.pop("header_text_color", (255, 255, 255))
        self.math_all = bool(opts.pop("math_all", False))
        self.title_pad = int(opts.pop("title_pad", 12))
        self.title_font_size = int(opts.pop("title_font_size", 30))
        self.use_math = bool(opts.pop("use_math", False))
        self.math_setup = str(opts.pop("math_setup", ""))
        self.heading_col_pad = int(opts.pop("heading_col_pad", 0))
        self.heading_row_pad = int(opts.pop("heading_row_pad", 0))

    def _clean_cell_text(self, val: Any) -> Tuple[bool, str]:
        """Internal helper to clean cell text."""
        if val is None:
            return False, ""
        clean = str(val).strip()
        if clean.startswith("$$") and clean.endswith("$$") and len(clean) >= 4:
            clean = clean[2:-2].strip()
        elif clean.startswith("$") and clean.endswith("$") and len(clean) >= 2:
            clean = clean[1:-1].strip()

        if self.math_all or any(m in clean for m in _COMPLEX_MATH_MARKERS):
            return True, clean
        for l_sym, u_sym in _LATEX_TO_UNICODE:
            if l_sym.startswith("\\"):
                clean = re.sub(re.escape(l_sym) + r'(?![a-zA-Z])', u_sym, clean)
            else:
                clean = clean.replace(l_sym, u_sym)
        if "\\" in clean or "{" in clean or "}" in clean:
            return True, clean
        return False, clean

    def _init_cells_and_formulas(self, col_widths: Optional[List[int]]):
        """Internal helper to init cells and formulas."""
        self._header_formulas = []
        norm_headers = []
        for h in self.headers:
            is_m, cleaned = self._clean_cell_text(h)
            norm_headers.append(cleaned)
            self._header_formulas.append(
                Formula(cleaned, font_size=self.font_size, color=self.header_text_color, setup=self.math_setup)
                if (self.use_math and is_m) else None
            )
        self.headers = norm_headers

        norm_rows = []
        self._row_formulas = []
        for r in self.rows:
            row_clean, row_f = [], []
            for c in r:
                is_m, cleaned = self._clean_cell_text(c)
                row_clean.append(cleaned)
                row_f.append(
                    Formula(cleaned, font_size=self.font_size, color=self.cell_text_color, setup=self.math_setup)
                    if (self.use_math and is_m) else None
                )
            norm_rows.append(row_clean)
            self._row_formulas.append(row_f)
        self.rows = norm_rows

        if col_widths:
            self.col_widths = [int(w) for w in col_widths]
        else:
            all_data = [self.headers] + self.rows if self.headers else self.rows
            n_cols = len(self.headers) or (len(self.rows[0]) if self.rows else 0)
            self.col_widths = [
                max(100, max((len(str(r[ci])) for r in all_data if ci < len(r)), default=5) * 18 + 2 * self.cell_padding_x)
                for ci in range(n_cols)
            ]

    @property
    def effective_header_row_height(self) -> int:
        """Effective header row height."""
        if self.header_row_height is not None:
            return max(10, int(self.header_row_height))
        return max(10, int(round(self.row_height * 1.22)))

    @staticmethod
    def _darken(color: Tuple, factor: float = 0.35) -> Tuple:
        """Internal helper to darken."""
        return (int(color[0] * factor), int(color[1] * factor), int(color[2] * factor))

    @property
    def total_width(self):
        """Total width."""
        return sum(self.col_widths) + (self.heading_col_pad if self.col_widths else 0)

    @property
    def total_height(self):
        """Total height."""
        h_head = (self.effective_header_row_height + self.heading_row_pad) if self.headers else 0
        return h_head + len(self.rows) * self.row_height

    def _get_col_align(self, col_idx: int) -> str:
        """Return col align."""
        if self.col_alignments and col_idx < len(self.col_alignments):
            return self.col_alignments[col_idx]
        return self.cell_align

    def _draw_table_row_bg(
        self, ctx: _TableDrawCtx, ry: float, rh_current: int,
        is_head: bool, r_idx: int, bg_alpha: int,
    ) -> None:
        """Internal helper to draw table row bg."""
        if bg_alpha <= 0:
            return
        tl_x, total_w_px, dark_pal = ctx.tl_x, ctx.total_w_px, ctx.dark_pal
        if is_head:
            c_left = dark_pal[0]
            c_right = dark_pal[-1] if len(dark_pal) > 1 else dark_pal[0]
            p_head = skia.Paint(AntiAlias=True)
            p_head.setShader(skia.GradientShader.MakeLinear(
                [skia.Point(float(tl_x), float(ry)), skia.Point(float(tl_x + total_w_px), float(ry))],
                [skia.ColorSetARGB(bg_alpha, c_left[0], c_left[1], c_left[2]), skia.ColorSetARGB(bg_alpha, c_right[0], c_right[1], c_right[2])],
            ))
            ctx.canvas.drawRect(skia.Rect.MakeXYWH(float(tl_x), float(ry), float(total_w_px), float(rh_current)), p_head)
            return

        r_c = self.alt_row_color if r_idx % 2 == 0 else self.row_color
        if r_c is None:
            return
        row_bg_rect = skia.Rect.MakeXYWH(float(tl_x), float(ry), float(total_w_px), float(rh_current))
        if isinstance(r_c, list) and len(r_c) > 1:
            c_left, c_right = r_c[0], r_c[-1]
            p_row = skia.Paint(AntiAlias=True)
            p_row.setShader(skia.GradientShader.MakeLinear(
                [skia.Point(float(tl_x), float(ry)), skia.Point(float(tl_x + total_w_px), float(ry))],
                [skia.ColorSetARGB(bg_alpha, c_left[0], c_left[1], c_left[2]), skia.ColorSetARGB(bg_alpha, c_right[0], c_right[1], c_right[2])],
            ))
            ctx.canvas.drawRect(row_bg_rect, p_row)
        else:
            base_c = r_c[0] if isinstance(r_c, list) else r_c
            ctx.canvas.drawRect(row_bg_rect, skia.Paint(Color=skia.ColorSetARGB(bg_alpha, base_c[0], base_c[1], base_c[2]), AntiAlias=True))

    def _draw_bool_pill(
        self, ctx: _TableDrawCtx, font_to_use, txt_str: str, calign: str, is_true: bool,
        pos: Tuple[float, float], size: Tuple[float, int], cell_alpha: int,
    ) -> None:
        """Internal helper to draw bool pill."""
        pos_x, center_y = pos
        cw_px, rh_current = size
        sc = ctx.sc
        badge_col = self.true_color if is_true else self.false_color
        txt_w_pill, _ = font_to_use.measure(txt_str)
        auto_pw = max(44.0 * sc, float(txt_w_pill) + max(18.0, 22.0 * sc))
        pw = float(self.pill_width * sc) if self.pill_width else min(float(cw_px - max(6.0, 8.0 * sc)), auto_pw)
        ph = float(self.pill_height * sc) if self.pill_height else max(28.0 * sc, min(float(rh_current - 10 * sc), float(self.cell_font_size * 1.35 * sc)))
        pr = float(self.pill_radius * sc) if self.pill_radius else max(6.0 * sc, float(ph * 0.28))

        pill_x = pos_x - pw * 0.5 if calign == "center" else (pos_x if calign == "left" else pos_x - pw)
        pill_rect = skia.Rect.MakeXYWH(pill_x, center_y - ph * 0.5, pw, ph)
        bg_r = int(badge_col[0] * (0.13 if is_true else 0.23))
        bg_g = int(badge_col[1] * (0.23 if is_true else 0.09))
        bg_b = int(badge_col[2] * (0.19 if is_true else 0.12))
        ctx.canvas.drawRRect(skia.RRect.MakeRectXY(pill_rect, pr, pr), skia.Paint(Color=skia.ColorSetARGB(int(cell_alpha * 0.70), bg_r, bg_g, bg_b), AntiAlias=True))

        pill_stroke_w = max(1.5, 1.8 * sc)
        half_psw = pill_stroke_w * 0.5
        stroke_pill_rrect = skia.RRect.MakeRectXY(pill_rect.makeInset(half_psw, half_psw), max(0.0, pr - half_psw), max(0.0, pr - half_psw))
        ctx.canvas.drawRRect(stroke_pill_rrect, skia.Paint(Color=skia.ColorSetARGB(int(cell_alpha * 0.50), badge_col[0], badge_col[1], badge_col[2]), Style=skia.Paint.kStroke_Style, StrokeWidth=pill_stroke_w, AntiAlias=True))

    def _draw_table_cell(
        self, ctx: _TableDrawCtx, txt: Any, cell_box: Tuple[float, float, float, int],
        idx_info: Tuple[int, int, bool], style_info: Tuple[int, int, int],
    ) -> None:
        """Internal helper to draw table cell."""
        x_off, ry, cw_px, rh_current = cell_box
        ci, r_idx, is_head = idx_info
        cell_alpha, y_slide, pad_px = style_info
        if cell_alpha <= 0:
            return
        calign = self._get_col_align(ci)
        form = None
        if self.use_math:
            if is_head:
                form = self._header_formulas[ci] if (self._header_formulas and ci < len(self._header_formulas)) else None
            elif self._row_formulas and r_idx < len(self._row_formulas) and ci < len(self._row_formulas[r_idx]):
                form = self._row_formulas[r_idx][ci]

        sc = ctx.sc
        if form is not None:
            form.scale, form.opacity = sc, cell_alpha
            form_w, form_h = form.width, form.height
            fx = x_off + (cw_px - form_w) * 0.5 if calign == "center" else (x_off + cw_px - form_w - pad_px if calign == "right" else x_off + pad_px)
            form.draw_to_canvas(ctx.canvas, (fx, ry + (rh_current - form_h) * 0.5 + y_slide))
            return

        txt_str = str(txt)
        is_bool_val = self.bool_tint and txt_str in _BOOL_STRINGS
        is_true = txt_str in _TRUE_STRINGS
        tc = (self.true_color if is_true else self.false_color) if (is_bool_val and not is_head) else (self.header_text_color if is_head else self.cell_text_color)
        font_to_use = ctx.head_font if is_head else ctx.cell_font
        center_y = ry + rh_current * 0.5 + y_slide
        pos_x, anchor = (x_off + cw_px * 0.5, "center") if calign == "center" else ((x_off + cw_px - pad_px, "midright") if calign == "right" else (x_off + pad_px, "midleft"))

        if is_bool_val and self.bool_pill and not is_head:
            self._draw_bool_pill(ctx, font_to_use, txt_str, calign, is_true, (pos_x, center_y), (cw_px, rh_current), cell_alpha)

        font_to_use.draw_to_canvas(ctx.canvas, txt_str, (pos_x, center_y + max(1.0, 1.2 * sc)), color=(8, 12, 20), anchor=anchor, alpha=0.55 * (cell_alpha / 255.0))
        font_to_use.draw_to_canvas(ctx.canvas, txt_str, (pos_x, center_y), color=tuple(tc[:3]), anchor=anchor, alpha=cell_alpha / 255.0)

    def _draw_table_row(
        self, ctx: _TableDrawCtx, r_data, ry: float, row_prog: float, row_ease: float,
        is_head: bool = False, r_idx: int = 0
    ) -> int:
        """Internal helper to draw table row."""
        x_off = float(ctx.tl_x)
        rh_current = ctx.h_head_px if is_head else ctx.h_row_px
        pad_px = max(8, int(self.cell_padding_x * ctx.sc * ctx.g_scale))
        bg_alpha = int(ctx.eff_opacity * (row_prog if not ctx.is_disapp else 1.0))
        self._draw_table_row_bg(ctx, ry, rh_current, is_head, r_idx, bg_alpha)

        cell_alpha = int(ctx.eff_opacity * (row_ease if not ctx.is_disapp else 1.0))
        y_slide = int(round((1.0 - row_ease) * 5.0 * ctx.sc)) if not ctx.is_disapp else 0
        for ci, (txt, cw) in enumerate(zip(r_data, self.col_widths)):
            cw_px = max(20.0, float((cw + (self.heading_col_pad if ci == 0 else 0)) * ctx.sc))
            self._draw_table_cell(ctx, txt, (x_off, ry, cw_px, rh_current), (ci, r_idx, is_head), (cell_alpha, y_slide, pad_px))
            x_off += cw_px

        if self.border_color is not None:
            sep_w = float(ctx.total_w_px) * (row_prog if not ctx.is_disapp else 1.0)
            if is_head:
                head_sep = skia.Paint(
                    StrokeWidth=max(1.0, float(self.header_divider_width) * ctx.sc),
                    Color=skia.ColorSetARGB(
                        int(min(ctx.eff_opacity, int(self.header_divider_alpha * (row_prog if not ctx.is_disapp else 1.0)))),
                        min(255, self.border_color[0] + 30), min(255, self.border_color[1] + 40), min(255, self.border_color[2] + 60)
                    ),
                    AntiAlias=True,
                )
                ctx.canvas.drawLine(float(ctx.tl_x), float(ry + rh_current), float(ctx.tl_x + sep_w), float(ry + rh_current), head_sep)
            elif r_idx > 0:
                row_sep = skia.Paint(
                    StrokeWidth=max(1.0, 1.0 * ctx.sc),
                    Color=skia.ColorSetARGB(
                        int(min(ctx.eff_opacity, int(self.row_divider_alpha * (row_prog if not ctx.is_disapp else 1.0)))),
                        self.border_color[0], self.border_color[1], self.border_color[2]
                    ),
                    AntiAlias=True,
                )
                ctx.canvas.drawLine(float(ctx.tl_x), float(ry), float(ctx.tl_x + sep_w), float(ry), row_sep)
        return rh_current

    def _draw_table_chrome(
        self, ctx: _TableDrawCtx, table_rect: skia.Rect, rrect, cr_px: float,
        border_w: float, max_active_y: float
    ) -> None:
        """Internal helper to draw table chrome."""
        if self.show_vertical_lines and self.border_color is not None and len(self.col_widths) > 1:
            div_alpha = int(min(ctx.eff_opacity, int(self.vertical_line_alpha * (ctx.prog_clamped if ctx.is_disapp else min(1.0, ctx.prog_clamped / 0.18)))))
            if div_alpha > 0:
                col_div_paint = skia.Paint(
                    Color=skia.ColorSetARGB(div_alpha, min(255, self.border_color[0] + 25), min(255, self.border_color[1] + 35), min(255, self.border_color[2] + 55)),
                    StrokeWidth=max(1.0, 1.0 * ctx.sc), AntiAlias=True,
                )
                div_bottom = max_active_y if (not ctx.is_disapp and ctx.prog_clamped < 1.0) else (ctx.tl_y + ctx.total_h_px)
                curr_x = float(ctx.tl_x)
                for ci, cw in enumerate(self.col_widths[:-1]):
                    curr_x += max(20.0, float((cw + (self.heading_col_pad if ci == 0 else 0)) * ctx.sc))
                    ctx.canvas.drawLine(curr_x, float(ctx.tl_y), curr_x, float(div_bottom), col_div_paint)

        if rrect is not None:
            ctx.canvas.restore()

        if self.border_color is not None:
            frame_alpha = int(min(ctx.eff_opacity, 180) * (1.0 if ctx.is_disapp else min(1.0, ctx.prog_clamped / 0.18)))
            if frame_alpha > 0:
                frame_paint = skia.Paint(
                    Style=skia.Paint.kStroke_Style, StrokeWidth=border_w,
                    Color=skia.ColorSetARGB(frame_alpha, self.border_color[0], self.border_color[1], self.border_color[2]),
                    AntiAlias=True,
                )
                half_bw = border_w * 0.5
                if rrect is not None and cr_px > 0 and (ctx.total_w_px > border_w * 2) and (ctx.total_h_px > border_w * 2):
                    inset_cr = max(0.0, cr_px - half_bw)
                    ctx.canvas.drawRRect(skia.RRect.MakeRectXY(table_rect.makeInset(half_bw, half_bw), inset_cr, inset_cr), frame_paint)
                elif rrect is not None:
                    ctx.canvas.drawRRect(rrect, frame_paint)
                else:
                    ctx.canvas.drawRect(table_rect.makeInset(half_bw, half_bw), frame_paint)

        if self.title and ctx.eff_opacity > 0:
            title_f = get_graph_font(self.title_font_size, ctx.sc, self.total_width, self.total_height, name=FONT_TITLE, min_size=20)
            title_pad = max(12, int(self.title_pad * ctx.sc * ctx.g_scale))
            title_f.draw_to_canvas(ctx.surface.canvas, self.title, (ctx.cx, ctx.tl_y - title_pad), color=(255, 255, 255), anchor="midbottom", alpha=ctx.eff_opacity / 255.0)

    def _draw_all_rows(self, ctx: _TableDrawCtx) -> float:
        """Internal helper to draw all rows."""
        cur_y = int(ctx.tl_y)
        max_active_y = cur_y
        if self.headers:
            h_prog = 1.0 if ctx.is_disapp else min(1.0, ctx.prog_clamped / 0.16)
            h_text_p = max(0.0, min(1.0, (ctx.prog_clamped - 0.04) / 0.14))
            h_ease = 1.0 if ctx.is_disapp else (0.5 - 0.5 * math.cos(math.pi * h_text_p))
            if h_prog > 0:
                cur_y += self._draw_table_row(ctx, self.headers, cur_y, h_prog, h_ease, is_head=True)
                max_active_y = cur_y
            else:
                cur_y += ctx.h_head_px

        num_rows = len(self.rows)
        row_start_t = 0.20 if self.headers else 0.0
        row_span_t = 1.0 - row_start_t
        for ri, row in enumerate(self.rows):
            if ctx.is_disapp:
                r_prog, r_ease = 1.0, 1.0
            else:
                t_s = row_start_t + row_span_t * (ri / num_rows)
                t_e = row_start_t + row_span_t * ((ri + 1) / num_rows)
                r_prog = max(0.0, min(1.0, (ctx.prog_clamped - t_s) / (t_e - t_s + 1e-6)))
                r_ease = 0.5 - 0.5 * math.cos(math.pi * r_prog)
            if r_prog > 0:
                self._draw_table_row(ctx, row, cur_y, r_prog, r_ease, is_head=False, r_idx=ri)
                max_active_y = cur_y + ctx.h_row_px
            cur_y += ctx.h_row_px
        return max_active_y

    def draw(self, surface: Surface, camera=None):
        """Renders formatted table rows, borders, and highlights onto ``surface``."""
        if not self.visible or self.opacity <= 0:
            return
        self._sync_auto_progress(surface)
        prog_clamped = max(0.0, min(1.0, float(self.progress)))
        if prog_clamped <= 0:
            return
        if prog_clamped >= 1.0:
            self._drawn_full = True

        is_disapp = self._is_disappearing
        eff_opacity = int(self.opacity * (prog_clamped if is_disapp else 1.0))
        if eff_opacity <= 0:
            return

        cx, cy, sc = self.resolve_screen_transform(surface, camera)
        total_w_px, total_h_px = float(self.total_width * sc), float(self.total_height * sc)
        tl_x, tl_y = float(cx - total_w_px / 2.0), float(cy - total_h_px / 2.0)
        border_w = max(1.0, float(self.border_width) * sc)
        g_scale = compute_graph_scale(self.total_width, self.total_height)

        head_font = get_font(self.header_font_name, max(18, int(round(self.header_font_size * sc))))
        cell_font = get_font(self.cell_font_name, max(16, int(round(self.cell_font_size * sc))))
        pal = self.header_colors if self.header_colors else GradientPalette.get(self.header_palette)
        dark_pal = [self._darken(c, factor=self.header_darken) for c in pal]

        table_rect = skia.Rect.MakeXYWH(tl_x, tl_y, total_w_px, total_h_px)
        cr_px = float(self.corner_radius * sc)
        rrect = skia.RRect.MakeRectXY(table_rect, cr_px, cr_px) if cr_px > 0 else None
        canvas = surface.canvas
        if rrect is not None:
            canvas.save()
            canvas.clipRRect(rrect, doAntiAlias=True)

        h_head_px = max(10, int((self.effective_header_row_height + self.heading_row_pad) * sc)) if self.headers else 0
        ctx = _TableDrawCtx(
            surface=surface, canvas=canvas, tl_x=tl_x, tl_y=tl_y, cx=cx,
            total_w_px=total_w_px, total_h_px=total_h_px, h_head_px=h_head_px,
            h_row_px=max(10, int(self.row_height * sc)), eff_opacity=eff_opacity,
            g_scale=g_scale, sc=sc, dark_pal=dark_pal,
            head_font=head_font, cell_font=cell_font, prog_clamped=prog_clamped, is_disapp=is_disapp,
        )
        max_active_y = self._draw_all_rows(ctx)
        self._draw_table_chrome(ctx, table_rect, rrect, cr_px, border_w, max_active_y)


__all__ = ["Table"]
