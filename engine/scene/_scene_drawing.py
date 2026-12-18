"""Core vector typography, card, pill, badge, image, and arrow helpers for GameScene."""

import math
from typing import Any, List, Optional, Tuple, Union
import skia

from engine.core import Rect, SkiaFont, Surface, _parse_color, get_font
from engine.scene._scene_opts import (
    _ARROW_OPTS,
    _BADGE_OPTS,
    _CARD_OPTS,
    _PILL_OPTS,
    _TEXT_LOGICAL_OPTS,
    _TEXT_OPTS,
    _TEXT_PATH_OPTS,
    _poly_path,
    _scale_path_obj,
)
from engine.utils.opts import expose_opts_signature, extract_opts

__all__ = ["_SceneDrawingMixin"]


class _SceneDrawingMixin:
    """Mixin supplying logical typography, badges, cards, pills, images, and arrows."""

    def measure_text(self, text: str, font: Any = "Inter", size: Union[int, float] = 24) -> Tuple[float, float]:
        """Returns the logical unscaled (width, height) of text in 1080p units."""
        sk_font = font if isinstance(font, SkiaFont) else self.get_font(font, size)
        w_px, h_px = sk_font.measure(str(text))
        sc = getattr(self, "scale", 1.0)
        return (w_px / sc if sc > 0 else w_px, h_px / sc if sc > 0 else h_px)

    def draw_badge(self, text: str, pos: Tuple[float, float], **opts: Any) -> Rect:
        """Renders an auto-sized pill badge with text in logical 1080p units."""
        o = extract_opts(opts, _BADGE_OPTS, "draw_badge")
        surf = o["target"] or self.screen
        tw, th = self.measure_text(text, font=o["font"], size=o["size"])
        pad_x, pad_y = o["padding"][0], o["padding"][1]
        bw, bh = tw + pad_x * 2, th + pad_y * 2
        lx, ly = pos[0], pos[1]
        anchor = o["anchor"]
        if anchor == "center":
            bx, by = lx - bw * 0.5, ly - bh * 0.5
        elif anchor == "topright":
            bx, by = lx - bw, ly
        elif anchor == "midtop":
            bx, by = lx - bw * 0.5, ly
        else:
            bx, by = lx, ly
        self.draw_card(
            rect=(bx, by, bw, bh),
            bg_color=o["bg_color"],
            border_color=o["border_color"],
            border_radius=o["border_radius"],
            border_width=o["border_width"],
            alpha=o["alpha"],
            shadow=False,
            target=surf,
            logical=True,
        )
        self.draw_text(
            text=text,
            pos=(bx + pad_x, by + pad_y),
            font=o["font"],
            size=o["size"],
            color=o["text_color"],
            anchor="topleft",
            alpha=o["alpha"],
            target=surf,
        )
        return Rect(bx, by, bw, bh)

    def draw_progress_bar(
        self,
        rect: Union[Rect, Tuple[float, float, float, float]],
        progress: float,
        bg_color: Any = (20, 28, 44),
        fill_color: Any = (0, 220, 255),
        border_color: Optional[Any] = (35, 48, 75),
        border_radius: float = 4.0,
        alpha: float = 1.0,
        target: Optional[Any] = None,
        logical: bool = True,
    ) -> Rect:
        """Renders an animated HUD progress bar in logical coordinates."""
        surf = target or self.screen
        p = self.clamp(progress)
        self.draw_card(
            rect=rect, bg_color=bg_color, border_color=border_color,
            border_radius=border_radius, border_width=1.5, alpha=alpha,
            shadow=False, target=surf, logical=logical,
        )
        if p > 0:
            fill_w = rect[2] * p
            r_fill = min(border_radius, fill_w * 0.5)
            self.draw_card(
                rect=(rect[0], rect[1], fill_w, rect[3]), bg_color=fill_color,
                border_color=None, border_radius=r_fill, border_width=0.0,
                alpha=alpha, shadow=False, target=surf, logical=logical,
            )
        return self.to_screen_rect(rect) if logical else (rect if isinstance(rect, Rect) else Rect(*rect))

    def load_image(self, path: str, size: Optional[Tuple[int, int]] = None) -> Surface:
        """Loads an image from disk into a Surface with optional resize fallback."""
        try:
            surf = Surface.from_file(path)
            return surf.scale(size[0], size[1]) if size else surf
        except (OSError, ValueError, RuntimeError) as e:
            print(f"   Error loading {path}: {e}")
            w, h = size if size else (100, 100)
            surf = Surface(w, h, transparent=True)
            surf.fill((100, 100, 100, 255))
            return surf

    def draw_image(self, image: Any, pos: Tuple[float, float], alpha: Union[float, int] = 255, target: Optional[Surface] = None, logical: bool = True):
        """Renders an image or Surface directly onto the target canvas."""
        target_surf = target if target is not None else self.screen
        canvas = target_surf.canvas if hasattr(target_surf, "canvas") else target_surf
        eff_alpha = self._norm_alpha(alpha)
        if eff_alpha <= 0.0:
            return
        sx, sy = self.sp(pos[0], pos[1]) if logical else (float(pos[0]), float(pos[1]))
        paint = skia.Paint(AntiAlias=True)
        if eff_alpha < 1.0:
            paint.setAlpha(int(eff_alpha * 255))
        if hasattr(image, "surface"):
            canvas.drawImage(image.surface.makeImageSnapshot(), float(sx), float(sy), paint=paint)
            if hasattr(target_surf, "_propagate_source_attributions"):
                target_surf._propagate_source_attributions(image, eff_alpha)
        elif isinstance(image, skia.Image):
            canvas.drawImage(image, float(sx), float(sy), paint=paint)
        elif hasattr(target_surf, "blit"):
            target_surf.blit(image, pos, alpha=alpha)

    def _load_font(self, name: str, size: int, bold: bool = False, italic: bool = False) -> SkiaFont:
        """Caches and loads a concrete pixel-size SkiaFont."""
        cache_key = (name, int(size), bool(bold), bool(italic))
        if hasattr(self, "_font_cache") and cache_key in self._font_cache:
            return self._font_cache[cache_key]
        f = get_font(name, size, bold=bold, italic=italic)
        if hasattr(self, "_font_cache"):
            self._font_cache[cache_key] = f
        return f

    def get_font(self, name: str = "Inter", logical_size: Union[int, float] = 20, bold: bool = False, italic: bool = False) -> SkiaFont:
        """Creates or retrieves a font auto-scaled to the current scene resolution."""
        screen_size = max(4, int(round(logical_size * self.scale)))
        return self._load_font(name, screen_size, bold=bold, italic=italic)

    def draw_text(self, text: str, pos: Tuple[float, float], **opts: Any) -> Rect:
        """Studio-grade typography renderer handling scaling, font caching, and anchoring."""
        o = extract_opts(opts, _TEXT_OPTS, "draw_text")
        if o["screen_space"] or not (hasattr(self, "camera") and self.camera is not None):
            sx, sy = self.to_screen_point(pos)
        else:
            sx, sy = self.camera.transform(pos[0], pos[1])

        target_surf = o["target"] if o["target"] is not None else self.screen
        canvas = target_surf.canvas if hasattr(target_surf, "canvas") else target_surf
        sk_font = (
            o["font"]
            if isinstance(o["font"], SkiaFont)
            else self.get_font(o["font"] or "Inter", o["size"], bold=o["bold"], italic=o["italic"])
        )
        so = o["shadow_offset"]
        alpha_v = o["alpha"]
        eff_alpha = (alpha_v / 255.0) if alpha_v > 1.0 else max(0.0, min(1.0, float(alpha_v)))
        return sk_font.draw_to_canvas(
            canvas,
            text=str(text),
            pos=(sx, sy),
            color=o["color"],
            anchor=o["anchor"],
            align=o["align"],
            alpha=eff_alpha,
            shadow=o["shadow"],
            shadow_offset=(so[0] * self.scale, so[1] * self.scale),
            shadow_color=o["shadow_color"],
            shadow_alpha=o["shadow_alpha"],
            stroke_width=o["stroke_width"] * self.scale if o["stroke_width"] > 0 else 0.0,
            stroke_color=o["stroke_color"],
            stroke_alpha=o["stroke_alpha"],
            line_spacing=(o["line_spacing"] * self.scale) if o["line_spacing"] is not None else None,
        )

    def draw_text_on_path(self, text: str, path: Union[skia.Path, List[Tuple[float, float]], Any], **opts: Any) -> float:
        """Renders typography curved along a vector path, spline, or waypoint list."""
        o = extract_opts(opts, _TEXT_PATH_OPTS, "draw_text_on_path")
        target_surf = o["target"] if o["target"] is not None else self.screen
        sc = self.scale if (target_surf is self.screen and o["logical"]) else 1.0
        so = o["shadow_offset"]
        measured_w = target_surf.draw_text_on_path(
            text=text,
            path=_scale_path_obj(path, sc),
            font=o["font"],
            size=o["size"] * sc,
            align=o["align"],
            offset=o["offset"] * sc,
            v_offset=o["v_offset"] * sc,
            color=o["color"],
            alpha=o["alpha"],
            letter_spacing=o["letter_spacing"] * sc,
            reverse=o["reverse"],
            progress=o["progress"],
            shadow=o["shadow"],
            shadow_offset=(so[0] * sc, so[1] * sc),
            shadow_color=o["shadow_color"],
            shadow_alpha=o["shadow_alpha"],
            shadow_blur=o["shadow_blur"] * sc,
            stroke_width=o["stroke_width"] * sc,
            stroke_color=o["stroke_color"],
            stroke_alpha=o["stroke_alpha"],
            bold=o["bold"],
            italic=o["italic"],
        )
        return (measured_w / sc) if sc > 0.0 else measured_w

    def draw_card(self, rect_or_target: Any = (0, 0, 200, 100), rect: Optional[Any] = None, **opts: Any) -> Rect:
        """Draws a rounded card panel with resolution-invariant geometry and drop shadow."""
        o = extract_opts(opts, _CARD_OPTS, "draw_card")
        eff_target = o["target"]
        eff_rect = rect
        if hasattr(rect_or_target, "canvas") or hasattr(rect_or_target, "draw_card"):
            eff_target = rect_or_target
            eff_rect = eff_rect if eff_rect is not None else (0, 0, 200, 100)
        elif eff_rect is None:
            eff_rect = rect_or_target

        surf = eff_target if eff_target is not None else self.screen
        logical = o["logical"]
        s_rect = self.to_screen_rect(eff_rect) if logical else (eff_rect if isinstance(eff_rect, Rect) else Rect(*eff_rect))
        eff_a = self._norm_alpha(o["alpha"])
        if s_rect.width <= 0 or s_rect.height <= 0 or eff_a < 0.01:
            return s_rect

        sc_f = self.scale if logical else 1.0
        br = o["border_radius"]
        bw_val = o["border_width"]
        bc = o["border_color"]
        sc_radius = min(float(br * sc_f) if br > 0 else 0.0, min(s_rect.width, s_rect.height) * 0.5)
        bw = float(bw_val * sc_f) if (bc is not None and bw_val > 0) else 0.0
        sh_off = o["shadow_offset"]
        so = (self.s(sh_off[0], 0), self.s(sh_off[1], 0)) if logical else (float(sh_off[0]), float(sh_off[1]))

        surf.draw_card(
            rect=s_rect, bg_color=o["bg_color"], border_color=bc if bw > 0 else None,
            border_radius=float(sc_radius), border_width=float(bw), alpha=eff_a,
            shadow=o["shadow"], shadow_offset=so,
            shadow_color=o["shadow_color"], shadow_alpha=o["shadow_alpha"],
        )
        return s_rect

    def draw_pill(
        self,
        target: Optional[Surface] = None,
        text: str = "",
        font: Optional[SkiaFont] = None,
        rect: Optional[Any] = None,
        pos: Optional[Tuple[float, float]] = None,
        **opts: Any,
    ) -> Rect:
        """Draws a telemetry pill / status badge / tag with optional centered text."""
        o = extract_opts(opts, _PILL_OPTS, "draw_pill")
        if target is not None and not hasattr(target, "canvas") and not hasattr(target, "draw_card"):
            if rect is None:
                rect = target
                target = None
        surf = target if target is not None else self.screen
        eff_a = self._norm_alpha(o["alpha"])
        if eff_a < 0.01:
            return Rect(0, 0, 0, 0)

        tw, th = font.text_size(text) if (text and font is not None) else (0, 0)
        if rect is not None:
            s_rect = self.to_screen_rect(rect)
        elif pos is not None:
            sx, sy = self.to_screen_point(pos)
            s_rect = Rect(sx, sy, tw + self.s(o["pad_x"], 0) * 2, th + self.s(o["pad_y"], 0) * 2)
        else:
            raise ValueError("draw_pill requires either rect or pos parameter")

        radius = float(o["border_radius"] * self.scale) if o["border_radius"] is not None else float(s_rect.height * 0.5)
        self.draw_card(
            target=surf, rect=s_rect, bg_color=o["bg_color"],
            border_color=o["border_color"], border_radius=radius,
            border_width=max(1.0, float(o["border_width"] * self.scale)),
            alpha=eff_a, logical=False,
        )
        if text and font is not None:
            canvas = surf.canvas if hasattr(surf, "canvas") else surf
            raw_tc = o["text_color"]
            tc = (*self.rc(raw_tc[:3]), int(raw_tc[3])) if len(raw_tc) >= 4 else self.rc(raw_tc[:3])
            font.draw_to_canvas(canvas, text, (s_rect.x + s_rect.width * 0.5, s_rect.y + s_rect.height * 0.5), color=tc, anchor="center", alpha=eff_a)
        return s_rect

    def draw_text_logical(
        self,
        target: Optional[Surface] = None,
        font: Optional[Any] = None,
        text: str = "",
        pos: Tuple[float, float] = (0, 0),
        **opts: Any,
    ) -> Rect:
        """Renders text at logical 1080p coordinates with auto-scaled position and alignment anchor."""
        if not text:
            return Rect(0, 0, 0, 0)
        o = extract_opts(opts, _TEXT_LOGICAL_OPTS, "draw_text_logical")
        return self.draw_text(
            text=text,
            pos=pos,
            font=font,
            color=o["color"] if o["color"] is not None else o["fgcolor"],
            anchor=o["anchor"],
            align=o["align"],
            alpha=o["alpha"],
            shadow=o["shadow"],
            shadow_offset=o["shadow_offset"],
            stroke_width=o["stroke_width"],
            stroke_color=o["stroke_color"],
            target=target,
            screen_space=True,
        )

    def draw_line_logical(
        self,
        target: Optional[Surface] = None,
        color: Tuple[int, ...] = (255, 255, 255),
        p1: Tuple[float, float] = (0, 0),
        p2: Tuple[float, float] = (0, 0),
        width: float = 1,
        alpha: float = 1.0,
    ) -> None:
        """Draws a line with logical 1080p coordinates and logical thickness."""
        eff_a = self._norm_alpha(alpha)
        if eff_a < 0.01:
            return
        surf = target if target is not None else self.screen
        surf.draw_line(self.to_screen_point(p1), self.to_screen_point(p2), color=color, width=self.s(width, 1), alpha=eff_a)

    def draw_rect_logical(
        self,
        target: Optional[Surface] = None,
        color: Tuple[int, ...] = (255, 255, 255),
        rect: Any = (0, 0, 100, 100),
        width: float = 0,
        radius: float = 0,
        alpha: float = 1.0,
    ) -> None:
        """Draws a rectangle with logical 1080p coordinates, thickness, and corner radius."""
        eff_a = self._norm_alpha(alpha)
        if eff_a < 0.01:
            return
        surf = target if target is not None else self.screen
        surf.draw_rect(
            self.to_screen_rect(rect),
            color=color,
            width=self.s(width, 1) if width > 0 else 0,
            border_radius=self.s(radius, 0) if radius > 0 else 0,
            alpha=eff_a,
        )

    def draw_circle_logical(
        self,
        target: Optional[Surface] = None,
        color: Tuple[int, ...] = (255, 255, 255),
        center: Tuple[float, float] = (0, 0),
        radius: float = 10,
        width: float = 0,
        alpha: float = 1.0,
    ) -> None:
        """Draws a circle with logical 1080p center, radius, and border thickness."""
        eff_a = self._norm_alpha(alpha)
        if eff_a < 0.01:
            return
        surf = target if target is not None else self.screen
        cx, cy = self.to_screen_point(center)
        surf.draw_circle(
            cx, cy, radius=self.s(radius, 1), color=color,
            width=self.s(width, 1) if width > 0 else 0, alpha=eff_a,
        )

    def draw_arrow(self, start_x, start_y, end_x, end_y, color=None, **opts: Any):
        """Draws an arrow from start to end position with optional reveal progress."""
        o = extract_opts(opts, _ARROW_OPTS, "draw_arrow")
        color = (0, 255, 255) if color is None else color
        thickness = o["thickness"]
        arrowhead_size = o["arrowhead_size"]
        if o["logical"]:
            start_x, start_y = self.sp(start_x, start_y)
            end_x, end_y = self.sp(end_x, end_y)
            thickness = self.s(thickness, 1)
            arrowhead_size = self.s(arrowhead_size, 2)

        dx, dy = end_x - start_x, end_y - start_y
        total_length = math.hypot(dx, dy)
        if total_length == 0:
            return

        angle = math.atan2(dy, dx)
        progress = o["progress"]
        cur_len = total_length * progress
        cur_end_x = start_x + cur_len * math.cos(angle)
        cur_end_y = start_y + cur_len * math.sin(angle)
        perp = angle + math.pi / 2
        hx, hy = (thickness / 2.0) * math.cos(perp), (thickness / 2.0) * math.sin(perp)

        show_head = progress >= 0.7
        line_end_x, line_end_y = (
            (cur_end_x - (arrowhead_size * 1.15) * math.cos(angle), cur_end_y - (arrowhead_size * 1.15) * math.sin(angle))
            if show_head
            else (cur_end_x, cur_end_y)
        )
        path = _poly_path([
            (start_x + hx, start_y + hy),
            (start_x - hx, start_y - hy),
            (line_end_x - hx, line_end_y - hy),
            (line_end_x + hx, line_end_y + hy),
        ])
        if show_head:
            path.addPath(_poly_path(self._calculate_arrowhead_points(cur_end_x, cur_end_y, angle, arrowhead_size)))

        alpha = o["alpha"]
        eff_alpha = (alpha / 255.0) if (alpha > 1.0 or isinstance(alpha, int)) else float(alpha)
        paint = skia.Paint(Color=_parse_color(color, eff_alpha), AntiAlias=True, Style=skia.Paint.kFill_Style)
        target_surf = o["target"] if o["target"] is not None else self.screen
        target_surf.canvas.drawPath(path, paint)

    def _calculate_arrowhead_points(self, tip_x, tip_y, angle, size):
        """Computes the 4-vertex notched arrowhead polygon around tip."""
        tip = (float(tip_x), float(tip_y))
        hl, hw, inset = size * 1.6, size * 0.55, size * 0.45
        cos_a, sin_a = math.cos(angle), math.sin(angle)
        back_left = (tip_x - hl * cos_a - hw * sin_a, tip_y - hl * sin_a + hw * cos_a)
        back_right = (tip_x - hl * cos_a + hw * sin_a, tip_y - hl * sin_a - hw * cos_a)
        inset_pt = (tip_x - (hl - inset) * cos_a, tip_y - (hl - inset) * sin_a)
        return [tip, back_left, inset_pt, back_right]


expose_opts_signature(_SceneDrawingMixin.draw_badge, _BADGE_OPTS)
expose_opts_signature(_SceneDrawingMixin.draw_text, _TEXT_OPTS)
expose_opts_signature(_SceneDrawingMixin.draw_text_on_path, _TEXT_PATH_OPTS)
expose_opts_signature(_SceneDrawingMixin.draw_card, _CARD_OPTS)
expose_opts_signature(_SceneDrawingMixin.draw_pill, _PILL_OPTS)
expose_opts_signature(_SceneDrawingMixin.draw_text_logical, _TEXT_LOGICAL_OPTS)
expose_opts_signature(_SceneDrawingMixin.draw_arrow, _ARROW_OPTS)
