"""Rendering mixin (`_CodeBlockRenderMixin`) decomposing `CodeBlock` canvas rendering."""

import math
from typing import Tuple, Optional, Any, Dict
import skia

from engine.core.surface import Surface, _parse_color
from engine.ui.cards import draw_sdf_card_to_canvas, resolve_skia_canvas, resolve_ui_pos
from engine.ui._scanner_doc import draw_document_scanner
from ._code_themes import resolve_token_color


class _CodeBlockRenderMixin:
    """Decomposed Skia rendering passes for `CodeBlock`."""

    @staticmethod
    def _resolve_draw_scale_and_time(target: Any, scale: Optional[float], time_sec: Optional[float]) -> Tuple[Any, float, float]:
        """Internal helper to resolve draw scale and time."""
        scene_obj = target if hasattr(target, "screen") else getattr(target, "scene", None)
        if time_sec is None:
            if scene_obj is not None and hasattr(scene_obj, "frame") and hasattr(scene_obj, "fps"):
                eff_t = float(getattr(scene_obj, "frame", 0)) / max(1.0, float(getattr(scene_obj, "fps", 60)))
            elif scene_obj is not None:
                eff_t = float(getattr(scene_obj, "time_sec", getattr(scene_obj, "t", 0.0)))
            else:
                eff_t = 0.0
        else:
            eff_t = float(time_sec)

        if scale is not None:
            eff_scale = float(scale)
        elif isinstance(getattr(target, "scale", None), (int, float)):
            eff_scale = float(target.scale)
        elif scene_obj is not None and isinstance(getattr(scene_obj, "scale", None), (int, float)):
            eff_scale = float(scene_obj.scale)
        else:
            eff_scale = 1.0
        return scene_obj, eff_scale, eff_t

    def _resolve_screen_origin(
        self,
        surface: Any,
        pos: Optional[Tuple[float, float]] = None,
        scale: Optional[float] = None,
        time_sec: Optional[float] = None,
    ) -> Tuple[float, float, float, float]:
        """Resolves screen-space ``(draw_x, draw_y, eff_scale, eff_t)`` identically to ``draw()``."""
        scene_obj, eff_scale, eff_t = self._resolve_draw_scale_and_time(surface, scale, time_sec)
        src_pos = pos if pos is not None else self.pos
        if getattr(src_pos, "_is_screen_space", False) or getattr(src_pos[0], "_is_screen_space", False) or getattr(src_pos[1], "_is_screen_space", False):
            draw_x, draw_y = float(src_pos[0]), float(src_pos[1])
        elif scene_obj is not None:
            draw_x, draw_y = resolve_ui_pos(scene_obj, (src_pos[0], src_pos[1]), eff_scale)
        else:
            draw_x, draw_y = float(src_pos[0]) * eff_scale, float(src_pos[1]) * eff_scale
        return draw_x, draw_y, eff_scale, eff_t

    def draw(
        self,
        surface: Any,
        pos: Optional[Tuple[float, float]] = None,
        scale: Optional[float] = None,
        alpha: int = 255,
        time_sec: Optional[float] = None,
    ) -> None:
        """Render code block to ``surface`` (GameScene, Surface, or skia.Canvas)."""
        a = max(0, min(255, int(alpha)))
        if a < 2:
            return
        if self._dirty:
            self._measure_layout()

        canvas = resolve_skia_canvas(surface)
        draw_x, draw_y, eff_scale, eff_t = self._resolve_screen_origin(surface, pos=pos, scale=scale, time_sec=time_sec)

        canvas.save()
        if draw_x != 0.0 or draw_y != 0.0:
            canvas.translate(draw_x, draw_y)
        if eff_scale != 1.0:
            canvas.scale(float(eff_scale), float(eff_scale))
        self._render_to_canvas(canvas, a, eff_t)
        canvas.restore()

    def get_screen_rect(
        self,
        surface: Any = None,
        pos: Optional[Tuple[float, float]] = None,
        scale: Optional[float] = None,
        include_header: bool = False,
    ) -> Tuple[float, float, float, float]:
        """Returns screen-space ``(x, y, width, height)`` for the code body or full card."""
        if self._dirty:
            self._measure_layout()
        draw_x, draw_y, eff_scale, _ = self._resolve_screen_origin(surface, pos=pos, scale=scale)
        top_local = 24.0 if include_header else (24.0 + self._header_h)
        h_local = self._content_h if include_header else max(self._line_height, self._content_h - self._header_h)
        return (
            float(draw_x + 24.0 * eff_scale),
            float(draw_y + top_local * eff_scale),
            float(self._content_w * eff_scale),
            float(h_local * eff_scale),
        )

    def get_line_screen_rect(
        self,
        line_num: int,
        surface: Any = None,
        pos: Optional[Tuple[float, float]] = None,
        scale: Optional[float] = None,
    ) -> Tuple[float, float, float, float]:
        """Returns screen-space ``(x, y, width, height)`` for 1-based code line ``line_num``."""
        if self._dirty:
            self._measure_layout()
        draw_x, draw_y, eff_scale, _ = self._resolve_screen_origin(surface, pos=pos, scale=scale)
        idx = max(0, int(line_num) - 1)
        pad_l, pad_t, pad_r, _ = self.padding
        gutter = self._gutter_w if self.line_numbers else 0.0
        lx = 24.0 + gutter + pad_l
        ly = 24.0 + self._header_h + pad_t + idx * self._line_height
        lw = max(40.0, self._content_w - gutter - pad_l - pad_r)
        return (
            float(draw_x + lx * eff_scale),
            float(draw_y + ly * eff_scale),
            float(lw * eff_scale),
            float(self._line_height * eff_scale),
        )

    def draw_scanner(
        self,
        surface: Any,
        progress: float = 0.5,
        direction: str = "vertical",
        palette: str = "cyan",
        sync_highlight: bool = True,
        draw_code: bool = False,
        include_header: bool = False,
        target_lines: Optional[Dict[int, str]] = None,
        pos: Optional[Tuple[float, float]] = None,
        scale: Optional[float] = None,
        time_sec: Optional[float] = None,
        **scanner_opts: Any,
    ) -> Any:
        """Sweeps a holographic laser document scanner across this ``CodeBlock``."""
        prog = max(0.0, min(1.0, float(progress)))
        if sync_highlight:
            self.sync_scanner_highlight(prog)
        if draw_code:
            self.draw(surface, pos=pos, scale=scale, time_sec=time_sec)

        rect = self.get_screen_rect(surface, pos=pos, scale=scale, include_header=include_header)
        _, _, _, eff_t = self._resolve_screen_origin(surface, pos=pos, scale=scale, time_sec=time_sec)
        if target_lines and "target_brackets" not in scanner_opts:
            brackets = []
            for ln, label in target_lines.items():
                lr = self.get_line_screen_rect(int(ln), surface, pos=pos, scale=scale)
                brackets.append({
                    "pos": (lr[0] + lr[2] * 0.5, lr[1] + lr[3] * 0.5),
                    "size": max(24.0, lr[3] * 0.9),
                    "label": str(label),
                })
            scanner_opts["target_brackets"] = brackets
        scanner_opts.setdefault("time_sec", eff_t)
        canvas = resolve_skia_canvas(surface)
        draw_document_scanner(
            canvas,
            rect=rect,
            progress=prog,
            direction=direction,
            palette=palette,
            **scanner_opts,
        )
        return self

    @staticmethod
    def _scale_rgba(col: tuple, default_a: int, a_frac: float) -> Tuple[int, int, int, int]:
        """Normalizes an RGB or RGBA tuple to an alpha-scaled 4-tuple."""
        return (int(col[0]), int(col[1]), int(col[2]), int((col[3] if len(col) > 3 else default_a) * a_frac))

    def _draw_window_chrome(self, canvas: skia.Canvas, card_x: float, card_y: float, total_w: float, border_col: tuple, a_frac: float) -> None:
        """Internal helper to draw window chrome."""
        theme = self.theme
        h_bg = self._scale_rgba(theme["header_bg"], 250, a_frac)
        canvas.drawRect(skia.Rect.MakeXYWH(card_x, card_y, total_w, self._header_h), skia.Paint(Color=_parse_color(h_bg), AntiAlias=True))
        canvas.drawLine(
            card_x, card_y + self._header_h, card_x + total_w, card_y + self._header_h,
            skia.Paint(Color=_parse_color(border_col, 0.6 * a_frac), StrokeWidth=1.0, Style=skia.Paint.kStroke_Style, AntiAlias=True),
        )

        btn_y = card_y + self._header_h * 0.5
        for i, col in enumerate(((255, 95, 86), (255, 189, 46), (39, 201, 63))):
            canvas.drawCircle(card_x + 22.0 + i * 20.0, btn_y, 6.2, skia.Paint(Color=_parse_color(col, a_frac), AntiAlias=True))

        if self.title:
            self._header_font.draw_to_canvas(canvas, self.title, (card_x + total_w * 0.5, btn_y + 1.0), color=(225, 230, 240), alpha=int(220 * a_frac), anchor="center")

        if self.lang:
            badge_str = self.lang.upper()
            bw, bh = self._badge_font.measure(badge_str)[0] + 18.0, 24.0
            bx, by = card_x + total_w - bw - 18.0, btn_y - bh * 0.5
            b_bg = self._scale_rgba(theme.get("badge_bg", (48, 54, 65, 200)), 200, a_frac)
            canvas.drawRoundRect(skia.Rect.MakeXYWH(bx, by, bw, bh), 6.0, 6.0, skia.Paint(Color=_parse_color(b_bg), AntiAlias=True))
            self._badge_font.draw_to_canvas(canvas, badge_str, (bx + bw * 0.5, by + bh * 0.5 + 1.0), color=theme.get("badge_text", (152, 195, 121)), alpha=int(240 * a_frac), anchor="center")

    def _draw_single_highlight_block(
        self,
        canvas: skia.Canvas,
        banner_x: float,
        banner_w: float,
        block_top_y: float,
        block_bottom_y: float,
        a_frac: float,
    ) -> None:
        """Internal helper to draw single highlight block."""
        theme = self.theme
        accent_col = theme.get("highlight_accent", (97, 175, 239))
        ar, ag, ab = accent_col[0] / 255.0, accent_col[1] / 255.0, accent_col[2] / 255.0
        hl_bg = theme.get("highlight_bg", (56, 68, 92, 140))
        br, bg, bb = hl_bg[0] / 255.0, hl_bg[1] / 255.0, hl_bg[2] / 255.0
        bg_base_a = (hl_bg[3] / 255.0 if len(hl_bg) > 3 else 0.55) * a_frac
        block_h = max(2.0, block_bottom_y - block_top_y)

        grad_pts = [skia.Point(banner_x, block_top_y), skia.Point(banner_x + banner_w, block_top_y)]
        wash_shader = skia.GradientShader.MakeLinear(
            grad_pts,
            [
                skia.Color4f(ar * 0.25 + br * 0.75, ag * 0.25 + bg * 0.75, ab * 0.25 + bb * 0.75, bg_base_a * 1.15),
                skia.Color4f(br, bg, bb, bg_base_a * 0.75),
                skia.Color4f(br, bg, bb, bg_base_a * 0.20),
                skia.Color4f(br, bg, bb, 0.0),
            ],
            [0.0, 0.30, 0.75, 1.0], skia.TileMode.kClamp,
        )
        canvas.drawRect(skia.Rect.MakeXYWH(banner_x, block_top_y, banner_w, block_h), skia.Paint(Shader=wash_shader, AntiAlias=True))

        sheen_shader = skia.GradientShader.MakeLinear(
            grad_pts,
            [skia.Color4f(ar, ag, ab, 0.25 * a_frac), skia.Color4f(ar, ag, ab, 0.08 * a_frac), skia.Color4f(ar, ag, ab, 0.0)],
            [0.0, 0.50, 0.95], skia.TileMode.kClamp,
        )
        sheen_p = skia.Paint(Shader=sheen_shader, StrokeWidth=1.0, Style=skia.Paint.kStroke_Style, AntiAlias=True)
        canvas.drawLine(banner_x, block_top_y, banner_x + banner_w * 0.85, block_top_y, sheen_p)
        canvas.drawLine(banner_x, block_bottom_y, banner_x + banner_w * 0.85, block_bottom_y, sheen_p)

        bar_x, bar_y, bar_w, bar_h, bar_rad = banner_x + 1.0, block_top_y + 2.0, 4.0, max(4.0, block_h - 4.0), 2.0
        canvas.drawRoundRect(skia.Rect.MakeXYWH(bar_x - 1.0, bar_y - 1.0, bar_w + 2.0, bar_h + 2.0), bar_rad + 1.0, bar_rad + 1.0, skia.Paint(Color4f=skia.Color4f(ar, ag, ab, 0.35 * a_frac), AntiAlias=True, MaskFilter=skia.MaskFilter.MakeBlur(skia.kNormal_BlurStyle, 5.0)))
        canvas.drawRoundRect(skia.Rect.MakeXYWH(bar_x - 0.5, bar_y - 0.5, bar_w + 1.0, bar_h + 1.0), bar_rad + 0.5, bar_rad + 0.5, skia.Paint(Color4f=skia.Color4f(ar, ag, ab, 0.60 * a_frac), AntiAlias=True, MaskFilter=skia.MaskFilter.MakeBlur(skia.kNormal_BlurStyle, 1.8)))
        canvas.drawRoundRect(skia.Rect.MakeXYWH(bar_x, bar_y, bar_w, bar_h), bar_rad, bar_rad, skia.Paint(Color4f=skia.Color4f(ar, ag, ab, 0.95 * a_frac), AntiAlias=True))
        if bar_h > 8.0:
            canvas.drawLine(bar_x + 1.5, bar_y + 3.0, bar_x + 1.5, bar_y + bar_h - 3.0, skia.Paint(Color4f=skia.Color4f(1.0, 1.0, 1.0, 0.45 * a_frac), StrokeWidth=1.2, StrokeCap=skia.Paint.kRound_Cap, AntiAlias=True))

    def _draw_highlighted_blocks(self, canvas: skia.Canvas, card_x: float, body_y: float, total_w: float, visible_lines_count: int, a_frac: float) -> None:
        """Internal helper to draw highlighted blocks."""
        hl_blocks = self._get_highlight_blocks()
        if not (hl_blocks and visible_lines_count > 0):
            return
        gutter_off = self._gutter_w if self.line_numbers else 0.0
        banner_x, banner_w = card_x + gutter_off, total_w - gutter_off
        for start_l, end_l in hl_blocks:
            if start_l > visible_lines_count:
                continue
            eff_end_l = min(float(visible_lines_count), end_l)
            if eff_end_l >= start_l:
                self._draw_single_highlight_block(
                    canvas, banner_x, banner_w,
                    body_y + (start_l - 1.0) * self._line_height,
                    body_y + eff_end_l * self._line_height,
                    a_frac,
                )

    def _draw_gutter_line_number(self, canvas: skia.Canvas, line_num: int, is_highlighted: bool, has_any_highlight: bool, card_x: float, line_y: float, a_frac: float) -> None:
        """Internal helper to draw gutter line number."""
        if not (self.line_numbers and self._gutter_w > 0):
            return
        theme = self.theme
        if is_highlighted:
            num_col = theme.get("highlight_accent", theme.get("gutter_active", (220, 230, 245)))
            num_alpha = int(255 * a_frac)
        else:
            num_col = theme["gutter_num"]
            mult = self.dim_opacity if (has_any_highlight and self.dim_unfocused) else 0.70
            num_alpha = int(255 * a_frac * mult)
        self._num_font.draw_to_canvas(canvas, str(line_num), (card_x + self._gutter_w - 18.0, line_y), color=num_col, alpha=num_alpha, anchor="topright")

    def _draw_code_line_tokens(
        self,
        canvas: skia.Canvas,
        tok_line: list,
        code_start_x: float,
        line_y: float,
        line_alpha: float,
        budget_state: list,
        time_sec: float,
        a_frac: float,
    ) -> bool:
        """Internal helper to draw code line tokens."""
        cur_x, theme = code_start_x, self.theme
        char_budget, chars_drawn, cursor_drawn = budget_state
        for tok_type, text in tok_line:
            if not text:
                continue
            tok_col = resolve_token_color(tok_type, theme)
            if self.typewriter < 1.0 and (chars_drawn + len(text) > char_budget):
                allowed = max(0, char_budget - chars_drawn)
                visible_text = text[:allowed]
                if visible_text:
                    self._font.draw_to_canvas(canvas, visible_text, (cur_x, line_y), color=tok_col, alpha=int(255 * line_alpha), anchor="topleft")
                    cur_x += self._font.measure(visible_text)[0]
                if self.show_cursor and not cursor_drawn:
                    self._draw_cursor(canvas, cur_x, line_y, a_frac, time_sec)
                    cursor_drawn = True
                chars_drawn += allowed
                budget_state[1], budget_state[2] = chars_drawn, cursor_drawn
                return True
            self._font.draw_to_canvas(canvas, text, (cur_x, line_y), color=tok_col, alpha=int(255 * line_alpha), anchor="topleft")
            cur_x += self._font.measure(text)[0]
            chars_drawn += len(text)

        chars_drawn += 1
        if self.typewriter < 1.0 and chars_drawn >= char_budget and not cursor_drawn:
            if self.show_cursor:
                self._draw_cursor(canvas, cur_x, line_y, a_frac, time_sec)
                cursor_drawn = True
            budget_state[1], budget_state[2] = chars_drawn, cursor_drawn
            return True
        budget_state[1], budget_state[2] = chars_drawn, cursor_drawn
        return False

    def _draw_border_rim(self, canvas: skia.Canvas, border_col: tuple, a_frac: float) -> None:
        """Internal helper to draw border rim."""
        eff_bw = float(self.border_width)
        b_a = (border_col[3] / 255.0) if len(border_col) > 3 else a_frac
        if eff_bw <= 0.0 or b_a <= 0.005:
            return
        half_bw = eff_bw * 0.5
        card_rect = skia.Rect.MakeXYWH(24.0, 24.0, float(self._content_w), float(self._content_h))
        if self.corner_radius > 0.0 and self._content_w > eff_bw * 2.0 and self._content_h > eff_bw * 2.0:
            r_in = max(0.0, float(self.corner_radius) - half_bw)
            stroke_rrect = skia.RRect.MakeRectXY(card_rect.makeInset(half_bw, half_bw), r_in, r_in)
        else:
            stroke_rrect = skia.RRect.MakeRectXY(card_rect, float(self.corner_radius), float(self.corner_radius))
        canvas.drawRRect(stroke_rrect, skia.Paint(Color=_parse_color(border_col), Style=skia.Paint.kStroke_Style, StrokeWidth=eff_bw, AntiAlias=True))

    def _render_to_canvas(self, canvas: skia.Canvas, alpha_255: int, time_sec: float = 0.0) -> None:
        """Internal helper to render to canvas."""
        total_w, total_h, rad, theme = self._content_w, self._content_h, self.corner_radius, self.theme
        a_frac = alpha_255 / 255.0
        bg_col = self._scale_rgba(theme["background"], 255, a_frac)
        border_tup = self._scale_rgba(self.border_color, 255, a_frac)

        draw_sdf_card_to_canvas(
            canvas=canvas, x=0.0, y=0.0, width=total_w, height=total_h, corner_radius=rad,
            bg_color=bg_col, border_color=border_tup, border_width=0.0, glow_pad=24,
            glow_color=theme.get("glow", theme.get("highlight_accent", (97, 175, 239))),
            glow_alpha=self.glow_alpha * a_frac if self.glow else 0.0,
            glow_width=self.glow_width if self.glow else 0.0,
        )

        card_x = card_y = 24.0
        canvas.save()
        canvas.clipRRect(skia.RRect.MakeRectXY(skia.Rect.MakeXYWH(card_x, card_y, total_w, total_h), rad, rad), doAntiAlias=True)
        if self.window_chrome:
            self._draw_window_chrome(canvas, card_x, card_y, total_w, border_tup, a_frac)

        pad_l, pad_t, _, _ = self.padding
        body_y = card_y + self._header_h + pad_t
        if self.line_numbers and self._gutter_w > 0:
            gx = card_x + self._gutter_w
            canvas.drawLine(gx, card_y + self._header_h, gx, card_y + total_h, skia.Paint(Color=_parse_color(border_tup, 0.35 * a_frac), StrokeWidth=1.0, Style=skia.Paint.kStroke_Style, AntiAlias=True))

        total_lines = len(self._tokenized_lines)
        vis_cnt = 0 if self.line_reveal <= 0.0 else (int(math.ceil(self.line_reveal * total_lines)) if self.line_reveal <= 1.0 else min(total_lines, int(self.line_reveal)))
        self._draw_highlighted_blocks(canvas, card_x, body_y, total_w, vis_cnt, a_frac)

        metrics = self._font.skia_font.getMetrics()
        v_off = max(0.0, (self._line_height - (-metrics.fAscent + metrics.fDescent)) * 0.5)
        has_hl = bool(self.highlight_lines) or (self._highlight_range is not None)
        budget = [int(self.typewriter * self._total_chars) if self.typewriter < 1.0 else self._total_chars, 0, False]

        for idx in range(min(vis_cnt, total_lines)):
            line_num = idx + 1
            line_y = body_y + idx * self._line_height + v_off
            is_hl = (self._highlight_range[0] - 0.35 <= line_num <= self._highlight_range[1] + 0.35) if self._highlight_range is not None else (line_num in self.highlight_lines)
            line_alpha = a_frac * (1.0 if (not has_hl or not self.dim_unfocused or is_hl) else self.dim_opacity)
            self._draw_gutter_line_number(canvas, line_num, is_hl, has_hl, card_x, line_y, a_frac)
            if self._draw_code_line_tokens(canvas, self._tokenized_lines[idx], card_x + self._gutter_w + pad_l, line_y, line_alpha, budget, time_sec, a_frac):
                break
        canvas.restore()
        self._draw_border_rim(canvas, border_tup, a_frac)

    def _draw_cursor(self, canvas: skia.Canvas, x: float, y: float, a_frac: float, time_sec: float = 0.0) -> None:
        """Draws a deterministic timeline-driven cursor at the typewriter head."""
        if self.cursor_blink and (int(max(0.0, float(time_sec)) * 2.5) % 2 != 0):
            return
        cursor_col = self.theme.get("cursor", (97, 175, 239))
        canvas.drawRoundRect(
            skia.Rect.MakeXYWH(x + 1.5, y + 2.0, 2.5, float(self.font_size * 1.15)), 1.0, 1.0,
            skia.Paint(Color=_parse_color(cursor_col, a_frac * 0.95), AntiAlias=True),
        )

    def render_surface(self, scale: float = 1.0) -> Surface:
        """Render to an isolated offscreen `Surface` for composition or caching."""
        w, h = self.get_size()
        pad_px = int(math.ceil(24.0 * float(scale)))
        surf = Surface(int(math.ceil(w * scale)) + pad_px * 2, int(math.ceil(h * scale)) + pad_px * 2, transparent=True)
        self.draw(surf.canvas, pos=(0, 0), scale=scale, alpha=255)
        return surf


__all__ = ["_CodeBlockRenderMixin"]
