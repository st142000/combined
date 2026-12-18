"""Live cursor coordinate, color probe, and save-status toast HUD for Visual Director."""

import time
from typing import Optional, Tuple

from engine.core.rect import Rect
from engine.core.surface import Surface as Surface

__all__ = [
    "HUD_BG",
    "BORDER_COL",
    "TEXT_WHITE",
    "TEXT_DIM",
    "CYAN",
    "SAVE_GREEN",
    "DIRTY_AMBER",
    "CursorInspector",
]

HUD_BG = (16, 20, 32, 230)
BORDER_COL = (45, 55, 80)
TEXT_WHITE = (240, 245, 255)
TEXT_DIM = (140, 155, 185)
CYAN = (0, 229, 255)
SAVE_GREEN = (72, 220, 160)
DIRTY_AMBER = (255, 195, 70)


def _draw_text_fallback(surface: Surface, canvas, font, text: str, pos: Tuple[float, float], color) -> None:
    """Renders HUD text via SkiaFont.draw_to_canvas or surface.draw_text fallback."""
    if hasattr(font, "draw_to_canvas"):
        font.draw_to_canvas(canvas, text, pos, color=color)
    elif hasattr(surface, "draw_text"):
        surface.draw_text(text, pos, font=font, color=color)


class CursorInspector:
    """
    Live on-screen HUD displaying World Coordinates, Screen Pixels,
    live pixel color RGB probe, and Save Status toasts.
    """

    def __init__(self):
        """Initializes HUD visibility and transient toast message state."""
        self.visible: bool = True
        self.toast_msg: Optional[str] = None
        self.toast_time: float = 0.0
        self.toast_color = SAVE_GREEN

    def show_toast(self, message: str, color=SAVE_GREEN, duration: float = 3.0):
        """Displays a timed notification toast centered along the top edge."""
        self.toast_msg = message
        self.toast_time = time.time() + duration
        self.toast_color = color

    def _probe_pixel(self, surface: Surface, mx: int, my: int, sw: int, sh: int) -> Tuple[Tuple[int, int, int], str]:
        """Safely reads the RGB pixel and hex string under cursor (mx, my)."""
        if not (0 <= mx < sw and 0 <= my < sh):
            return (0, 0, 0), "#000000"
        try:
            c = surface.get_at((mx, my))
            return (c.r, c.g, c.b), f"#{c.r:02X}{c.g:02X}{c.b:02X}"
        except (IndexError, ValueError, RuntimeError, AttributeError):
            return (0, 0, 0), "#000000"

    def _draw_coord_pill(
        self, surface: Surface, canvas, mx: int, my: int, world_x: float, world_y: float,
        sw: int, sh: int, is_dirty: bool, font,
    ) -> None:
        """Renders the top-left coordinate readout pill and RGB color swatch."""
        pixel_col, hex_col = self._probe_pixel(surface, mx, my, sw, sh)
        coord_str = f"Screen: ({mx}, {my}) | World: ({world_x:+.1f}, {world_y:+.1f}) | {hex_col}"
        tw = float(font.measure(coord_str)[0]) if hasattr(font, "measure") else 370.0
        hud_x, hud_y, hud_h = 20, 20, 36
        hud_w = max(240, min(sw - 40, int(round(tw)) + 48))
        if hasattr(surface, "draw_card"):
            surface.draw_card(
                Rect(hud_x, hud_y, hud_w, hud_h), bg_color=HUD_BG,
                border_color=BORDER_COL, border_radius=8, border_width=1.0, shadow=True,
            )
        else:
            surface.draw_rect((hud_x, hud_y, hud_w, hud_h), HUD_BG, radius=8)
            surface.draw_rect((hud_x, hud_y, hud_w, hud_h), BORDER_COL, width=1, radius=8)

        swatch_x, swatch_y = hud_x + 10, hud_y + 11
        surface.draw_rect((swatch_x, swatch_y, 14, 14), pixel_col, radius=3)
        surface.draw_rect((swatch_x, swatch_y, 14, 14), (200, 210, 230), width=1, radius=3)

        _draw_text_fallback(surface, canvas, font, coord_str, (float(swatch_x + 22), float(hud_y + 10)), TEXT_WHITE)
        if is_dirty and not (self.toast_msg and time.time() < self.toast_time):
            unsaved_x = float(hud_x + hud_w + 12)
            unsaved_y = float(hud_y + 10)
            if unsaved_x + 165 > sw:
                unsaved_x, unsaved_y = float(hud_x + 4), float(hud_y + hud_h + 6)
            _draw_text_fallback(surface, canvas, font, "● Unsaved (Ctrl+S)", (unsaved_x, unsaved_y), DIRTY_AMBER)

    def _draw_toast(self, surface: Surface, canvas, sw: int, font) -> None:
        """Renders active centered toast notification if still within display duration."""
        if not (self.toast_msg and time.time() < self.toast_time):
            return
        tw = float(font.measure(self.toast_msg)[0] + 24.0) if hasattr(font, "measure") else 200.0
        tx, ty, th = float(sw) * 0.5 - tw * 0.5, 20.0, 32.0
        toast_rect = Rect(tx, ty, tw, th)
        if hasattr(surface, "draw_card"):
            surface.draw_card(toast_rect, bg_color=(14, 20, 30, 240), border_color=self.toast_color, border_radius=8.0, border_width=1.0, shadow=True)
        else:
            surface.draw_rect(toast_rect, (14, 20, 30, 240), radius=8.0)
            surface.draw_rect(toast_rect, self.toast_color, width=1.0, radius=8.0)
        _draw_text_fallback(surface, canvas, font, self.toast_msg, (float(tx + 12), float(ty + 8)), self.toast_color)

    def draw(
        self, surface: Surface, mouse_pos: Tuple[int, int], scale: float = 1.0,
        camera=None, is_dirty: bool = False, font=None,
        canvas_size: Optional[Tuple[int, int]] = None,
    ):
        """Draws coordinate inspector pill and transient save-status toast overlay."""
        if not font:
            return
        mx, my = mouse_pos
        sw, _ = surface.get_size()
        cw, ch = canvas_size if canvas_size is not None else surface.get_size()
        cx, cy = cw / 2.0, ch / 2.0
        eff_scale = max(1e-6, float(scale))
        if camera and hasattr(camera, "x") and hasattr(camera, "zoom"):
            denom = max(1e-6, eff_scale * float(camera.zoom))
            world_x = (mx - cx) / denom + camera.x
            world_y = (my - cy) / denom + camera.y
        else:
            world_x = (mx - cx) / eff_scale
            world_y = (my - cy) / eff_scale
        if self.visible:
            self._draw_coord_pill(surface, surface.canvas, mx, my, world_x, world_y, sw, ch, is_dirty, font)
        self._draw_toast(surface, surface.canvas, sw, font)
