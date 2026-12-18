"""
Google Skia Graphics Engine — Procedural Device & UI Mockup Frames.
Renders subpixel-sharp hardware and OS window mockups directly onto Skia surfaces.
"""

from typing import Optional, Tuple, Union
import skia

from engine.core.font import get_font
from engine.core.rect import Rect
from engine.core.surface import Surface, _parse_color

__all__ = [
    "draw_browser_window",
    "draw_laptop_mockup",
    "draw_macos_window",
    "draw_phone_mockup",
]


def _draw_rrect_shadow(canvas: skia.Canvas, rect: skia.Rect, radius: float, alpha: int, blur: float) -> None:
    """Draws a blurred rounded-rectangle drop shadow."""
    p_shadow = skia.Paint(
        Color=skia.ColorSetARGB(alpha, 0, 0, 0),
        MaskFilter=skia.MaskFilter.MakeBlur(skia.kNormal_BlurStyle, blur),
        AntiAlias=True,
    )
    canvas.drawRRect(skia.RRect.MakeRectXY(rect, radius, radius), p_shadow)


def _draw_inset_border(canvas: skia.Canvas, rect: skia.Rect, radius: float, bw: float, color: Tuple[int, int, int], alpha: float) -> None:
    """Draws an analytic inset border stroke along ``rect``."""
    inset_r = max(0.0, radius - bw * 0.5)
    border_rrect = skia.RRect.MakeRectXY(rect.makeInset(bw * 0.5, bw * 0.5), inset_r, inset_r)
    canvas.drawRRect(border_rrect, skia.Paint(Color=_parse_color(color, alpha), Style=skia.Paint.kStroke_Style, StrokeWidth=bw, AntiAlias=True))


def _draw_traffic_lights(canvas: skia.Canvas, rx: float, dot_y: float, dot_r: float) -> None:
    """Draws macOS traffic-light window dots."""
    for col, dot_x in (((255, 95, 86), rx + 18.0), ((255, 189, 46), rx + 38.0), ((39, 201, 63), rx + 58.0)):
        canvas.drawCircle(dot_x, dot_y, dot_r, skia.Paint(Color=_parse_color(col, 1.0), Style=skia.Paint.kFill_Style, AntiAlias=True))


def _blit_content(canvas: skia.Canvas, content_surface: Optional[Surface], dest_rect: skia.Rect) -> None:
    """Blits ``content_surface`` scaled linearly into ``dest_rect`` if provided and non-empty."""
    if content_surface is not None and dest_rect.width() > 0.0 and dest_rect.height() > 0.0:
        canvas.drawImageRect(content_surface.surface.makeImageSnapshot(), dest_rect, skia.SamplingOptions(skia.FilterMode.kLinear))


def draw_macos_window(
    surface: Surface,
    rect: Union[Rect, Tuple[float, float, float, float]],
    title: str = "terminal — zsh",
    content_surface: Optional[Surface] = None,
    dark_mode: bool = True,
    radius: float = 12.0,
    border_color: Optional[Tuple[int, int, int]] = None,
    shadow: bool = True,
) -> Rect:
    """Renders an authentic macOS application window and returns its content Rect."""
    canvas = surface.canvas
    rx, ry, rw, rh = float(rect[0]), float(rect[1]), max(0.0, float(rect[2])), max(0.0, float(rect[3]))
    header_h = min(38.0, rh)
    if shadow and rw > 0.0 and rh > 0.0:
        _draw_rrect_shadow(canvas, skia.Rect.MakeXYWH(rx + 4, ry + 12, rw, rh), radius, 110, 20.0)

    bg_col = (18, 22, 30) if dark_mode else (248, 250, 252)
    b_col = border_color or ((55, 65, 85) if dark_mode else (210, 220, 235))
    frame_rect = skia.Rect.MakeXYWH(rx, ry, rw, rh)
    window_rrect = skia.RRect.MakeRectXY(frame_rect, radius, radius)
    canvas.drawRRect(window_rrect, skia.Paint(Color=_parse_color(bg_col, 0.96), Style=skia.Paint.kFill_Style, AntiAlias=True))

    inner_h = max(0.0, rh - header_h)
    canvas.save()
    canvas.clipRRect(window_rrect, doAntiAlias=True)
    header_col = (28, 34, 46) if dark_mode else (235, 240, 248)
    canvas.drawRect(skia.Rect.MakeXYWH(rx, ry, rw, header_h), skia.Paint(Color=_parse_color(header_col, 1.0), Style=skia.Paint.kFill_Style, AntiAlias=True))
    canvas.drawLine(rx, ry + header_h, rx + rw, ry + header_h, skia.Paint(Color=_parse_color(b_col, 0.5), StrokeWidth=1.0, AntiAlias=True))
    _draw_traffic_lights(canvas, rx, ry + header_h * 0.5, 6.0)
    if title:
        t_col = (180, 195, 215) if dark_mode else (70, 85, 105)
        get_font("Inter", size=13, bold=False).draw_to_canvas(canvas, title, pos=(rx + rw * 0.5, ry + header_h * 0.5), color=t_col, anchor="center")
    _blit_content(canvas, content_surface, skia.Rect.MakeXYWH(rx, ry + header_h, rw, inner_h))
    canvas.restore()

    _draw_inset_border(canvas, frame_rect, radius, 1.5, b_col, 0.8)
    return Rect(rx, ry + header_h, rw, inner_h)


def _draw_browser_url_pill(canvas: skia.Canvas, rx: float, ry: float, rw: float, url: str, dark_mode: bool, border_col: Tuple[int, int, int]) -> None:
    """Draws the browser address bar pill and SSL status dot with clipped URL text."""
    url_x, url_y, url_w, url_h = rx + 84.0, ry + 13.0, max(0.0, rw - 130.0), 30.0
    if url_w <= 20.0:
        return
    url_bg = (12, 16, 24) if dark_mode else (255, 255, 255)
    url_rect = skia.Rect.MakeXYWH(url_x, url_y, url_w, url_h)
    url_rrect = skia.RRect.MakeRectXY(url_rect, 15.0, 15.0)
    canvas.drawRRect(url_rrect, skia.Paint(Color=_parse_color(url_bg, 1.0), AntiAlias=True))
    _draw_inset_border(canvas, url_rect, 15.0, 1.0, border_col, 0.6)
    url_cy = url_y + url_h * 0.5
    canvas.save()
    canvas.clipRRect(url_rrect, doAntiAlias=True)
    canvas.drawCircle(url_x + 16.0, url_cy, 3.5, skia.Paint(Color=_parse_color((39, 201, 63), 1.0), AntiAlias=True))
    text_clip = skia.Rect.MakeXYWH(url_x + 26.0, url_y, max(0.0, url_w - 34.0), url_h)
    canvas.clipRect(text_clip)
    get_font("Inter", size=12, bold=False).draw_to_canvas(
        canvas, url, pos=(url_x + 28.0, url_cy),
        color=(140, 165, 195) if dark_mode else (70, 85, 105), anchor="midleft",
    )
    canvas.restore()


def draw_browser_window(
    surface: Surface,
    rect: Union[Rect, Tuple[float, float, float, float]],
    url: str = "https://antigravity.studio",
    content_surface: Optional[Surface] = None,
    dark_mode: bool = True,
    radius: float = 12.0,
) -> Rect:
    """Renders a modern web browser mockup frame and returns its inner viewport Rect."""
    canvas = surface.canvas
    rx, ry, rw, rh = float(rect[0]), float(rect[1]), max(0.0, float(rect[2])), max(0.0, float(rect[3]))
    header_h = min(56.0, rh)
    if rw > 0.0 and rh > 0.0:
        _draw_rrect_shadow(canvas, skia.Rect.MakeXYWH(rx + 4, ry + 14, rw, rh), radius, 120, 24.0)

    bg_col = (15, 20, 28) if dark_mode else (255, 255, 255)
    border_col = (45, 55, 75) if dark_mode else (210, 220, 235)
    frame_rect = skia.Rect.MakeXYWH(rx, ry, rw, rh)
    rrect = skia.RRect.MakeRectXY(frame_rect, radius, radius)
    canvas.drawRRect(rrect, skia.Paint(Color=_parse_color(bg_col, 0.98), Style=skia.Paint.kFill_Style, AntiAlias=True))

    inner_h = max(0.0, rh - header_h)
    canvas.save()
    canvas.clipRRect(rrect, doAntiAlias=True)
    bar_bg = (24, 30, 42) if dark_mode else (240, 244, 250)
    canvas.drawRect(skia.Rect.MakeXYWH(rx, ry, rw, header_h), skia.Paint(Color=_parse_color(bar_bg, 1.0), Style=skia.Paint.kFill_Style, AntiAlias=True))
    _draw_traffic_lights(canvas, rx, ry + header_h * 0.5, 5.5)
    _draw_browser_url_pill(canvas, rx, ry, rw, url, dark_mode, border_col)
    canvas.drawLine(rx, ry + header_h, rx + rw, ry + header_h, skia.Paint(Color=_parse_color(border_col, 0.5), StrokeWidth=1.0, AntiAlias=True))
    _blit_content(canvas, content_surface, skia.Rect.MakeXYWH(rx, ry + header_h, rw, inner_h))
    canvas.restore()

    _draw_inset_border(canvas, frame_rect, radius, 1.5, border_col, 0.8)
    return Rect(rx, ry + header_h, rw, inner_h)


def draw_phone_mockup(
    surface: Surface,
    rect: Union[Rect, Tuple[float, float, float, float]],
    content_surface: Optional[Surface] = None,
    dark_mode: bool = True,
    radius: float = 48.0,
) -> Rect:
    """Renders an iPhone-style smartphone frame with Dynamic Island and returns screen Rect."""
    canvas = surface.canvas
    rx, ry, rw, rh = float(rect[0]), float(rect[1]), max(0.0, float(rect[2])), max(0.0, float(rect[3]))
    eff_bezel = min(14.0, rw * 0.12, rh * 0.12)
    eff_radius = min(float(radius), rw * 0.45, rh * 0.45)
    if rw > 0.0 and rh > 0.0:
        _draw_rrect_shadow(canvas, skia.Rect.MakeXYWH(rx + 6, ry + 16, rw, rh), eff_radius, 140, 30.0)

    outer_rect = skia.Rect.MakeXYWH(rx, ry, rw, rh)
    chassis_col = (45, 48, 55) if dark_mode else (200, 205, 215)
    canvas.drawRRect(skia.RRect.MakeRectXY(outer_rect, eff_radius, eff_radius), skia.Paint(Color=_parse_color(chassis_col, 1.0), AntiAlias=True))
    _draw_inset_border(canvas, outer_rect, eff_radius, 2.0, (90, 95, 105), 0.8)

    sx = rx + eff_bezel
    sy = ry + eff_bezel
    sw = max(0.0, rw - eff_bezel * 2.0)
    sh = max(0.0, rh - eff_bezel * 2.0)
    r_screen = skia.RRect.MakeRectXY(skia.Rect.MakeXYWH(sx, sy, sw, sh), max(0.0, eff_radius - eff_bezel), max(0.0, eff_radius - eff_bezel))
    canvas.drawRRect(r_screen, skia.Paint(Color=_parse_color((10, 12, 18) if dark_mode else (255, 255, 255), 1.0), AntiAlias=True))

    canvas.save()
    canvas.clipRRect(r_screen, doAntiAlias=True)
    _blit_content(canvas, content_surface, skia.Rect.MakeXYWH(sx, sy, sw, sh))
    pill_w = min(90.0, sw * 0.35)
    pill_h = min(24.0, max(8.0, sh * 0.045))
    if pill_w >= 16.0 and sh >= 36.0:
        pill_x = sx + (sw - pill_w) * 0.5
        pill_y = sy + min(10.0, sh * 0.03)
        pill_r = pill_h * 0.5
        canvas.drawRRect(skia.RRect.MakeRectXY(skia.Rect.MakeXYWH(pill_x, pill_y, pill_w, pill_h), pill_r, pill_r), skia.Paint(Color=skia.ColorSetARGB(255, 0, 0, 0), AntiAlias=True))
        cam_r = max(2.0, min(5.0, pill_h * 0.22))
        canvas.drawCircle(pill_x + pill_w - pill_r * 1.15, pill_y + pill_r, cam_r, skia.Paint(Color=_parse_color((20, 25, 40), 1.0), AntiAlias=True))
    home_w = min(120.0, sw * 0.45)
    if home_w >= 16.0 and sh >= 24.0:
        home_y = sy + sh - min(12.0, sh * 0.04)
        canvas.drawRRect(skia.RRect.MakeRectXY(skia.Rect.MakeXYWH(sx + (sw - home_w) * 0.5, home_y, home_w, 4.0), 2.0, 2.0), skia.Paint(Color=skia.ColorSetARGB(140, 255, 255, 255), AntiAlias=True))
    canvas.restore()
    return Rect(sx, sy, sw, sh)


def _draw_laptop_deck(canvas: skia.Canvas, rx: float, rw: float, deck_y: float, deck_h: float, aluminum_col: Tuple[int, int, int]) -> None:
    """Draws the aluminum unibody base deck, border rim, and thumb groove."""
    deck_rect = skia.Rect.MakeXYWH(rx, deck_y, rw, deck_h)
    deck_rrect = skia.RRect()
    deck_rrect.setRectRadii(deck_rect, [(2.0, 2.0), (2.0, 2.0), (8.0, 8.0), (8.0, 8.0)])
    canvas.drawRRect(deck_rrect, skia.Paint(Color=_parse_color(aluminum_col, 1.0), AntiAlias=True))

    deck_inset = skia.RRect()
    deck_inset.setRectRadii(deck_rect.makeInset(0.75, 0.75), [(1.25, 1.25), (1.25, 1.25), (7.25, 7.25), (7.25, 7.25)])
    canvas.drawRRect(deck_inset, skia.Paint(Color=_parse_color((85, 92, 108), 0.7), Style=skia.Paint.kStroke_Style, StrokeWidth=1.5, AntiAlias=True))
    groove_w = min(80.0, max(0.0, rw * 0.25))
    if groove_w >= 10.0:
        groove_rect = skia.RRect.MakeRectXY(skia.Rect.MakeXYWH(rx + (rw - groove_w) * 0.5, deck_y, groove_w, 4.0), 2.0, 2.0)
        canvas.drawRRect(groove_rect, skia.Paint(Color=_parse_color((25, 28, 35), 0.7), AntiAlias=True))


def draw_laptop_mockup(
    surface: Surface,
    rect: Union[Rect, Tuple[float, float, float, float]],
    content_surface: Optional[Surface] = None,
    dark_mode: bool = True,
) -> Rect:
    """Renders a MacBook Pro style laptop frame and returns its screen viewport Rect."""
    canvas = surface.canvas
    rx, ry, rw, rh = float(rect[0]), float(rect[1]), max(0.0, float(rect[2])), max(0.0, float(rect[3]))
    deck_h = min(18.0, rh * 0.25)
    side_pad = min(20.0, rw * 0.1)
    lid_w = max(0.0, rw - side_pad * 2.0)
    bezel = min(12.0, lid_w * 0.15, max(0.0, rh - deck_h) * 0.15)
    screen_h = max(0.0, rh - deck_h)
    lid_rect = skia.Rect.MakeXYWH(rx + side_pad, ry, lid_w, screen_h)
    deck_y = ry + screen_h - 2.0

    if lid_w > 0.0 and screen_h > 0.0:
        p_shadow = skia.Paint(Color=skia.ColorSetARGB(130, 0, 0, 0), MaskFilter=skia.MaskFilter.MakeBlur(skia.kNormal_BlurStyle, 24.0), AntiAlias=True)
        canvas.drawRRect(skia.RRect.MakeRectXY(lid_rect.makeOffset(4.0, 10.0), 14.0, 14.0), p_shadow)
        deck_sh = skia.RRect()
        deck_sh.setRectRadii(skia.Rect.MakeXYWH(rx, deck_y, rw, deck_h).makeOffset(4.0, 12.0), [(2.0, 2.0), (2.0, 2.0), (8.0, 8.0), (8.0, 8.0)])
        canvas.drawRRect(deck_sh, p_shadow)

    aluminum_col = (35, 38, 46) if dark_mode else (190, 195, 205)
    canvas.drawRRect(skia.RRect.MakeRectXY(lid_rect, 14.0, 14.0), skia.Paint(Color=_parse_color(aluminum_col, 1.0), AntiAlias=True))
    _draw_inset_border(canvas, lid_rect, 14.0, 1.5, (80, 86, 100), 0.75)

    sx = rx + side_pad + bezel
    sy = ry + bezel
    sw = max(0.0, lid_w - bezel * 2.0)
    sh = max(0.0, screen_h - bezel * 2.0)
    screen_inner = skia.RRect.MakeRectXY(skia.Rect.MakeXYWH(sx, sy, sw, sh), 6.0, 6.0)
    canvas.drawRRect(screen_inner, skia.Paint(Color=skia.ColorSetARGB(255, 12, 16, 24), AntiAlias=True))
    canvas.save()
    canvas.clipRRect(screen_inner, doAntiAlias=True)
    _blit_content(canvas, content_surface, skia.Rect.MakeXYWH(sx, sy, sw, sh))
    canvas.restore()
    if lid_w > 0.0 and bezel >= 4.0:
        canvas.drawCircle(rx + rw * 0.5, ry + bezel * 0.5, 3.0, skia.Paint(Color=skia.ColorSetARGB(200, 0, 0, 0), AntiAlias=True))
    _draw_laptop_deck(canvas, rx, rw, deck_y, deck_h, aluminum_col)
    return Rect(sx, sy, sw, sh)
