"""Interactive slider, boolean toggle, and RGB color controls for FloatingInspector."""

from typing import Any, Dict, Optional, Tuple
import skia

from engine.core.rect import Rect
from engine.core.surface import Surface as Surface
from engine.editor._widget_metadata import (
    ACCENT_CYAN,
    ACCENT_YELLOW,
    CHARACTER_ENUM_MAPS,
    SLIDER_BG,
    SLIDER_FG,
    TEXT_DIM,
    TEXT_WHITE,
    THUMB_BORDER,
    THUMB_COL,
)

__all__ = ["PropertySlider", "BooleanToggle", "ColorPropertyControl"]


def _draw_row_text(surf: Surface, font: Any, text: str, pos: Tuple[float, float], color, anchor: str = "topleft") -> None:
    """Renders control row text via SkiaFont.draw_to_canvas or surface.draw_text."""
    if not font:
        return
    if hasattr(font, "draw_to_canvas"):
        font.draw_to_canvas(surf.canvas, text, pos, color=color, anchor=anchor)
    elif hasattr(surf, "draw_text"):
        surf.draw_text(text, pos, font=font, color=color, anchor=anchor)


def _apply_center_rect(item: Dict[str, Any], nw: float, nh: float, sc: Any, offset: Tuple[float, float] = (0.0, 0.0)) -> None:
    """Updates logical and screen bounding box dimensions after uniform scaling."""
    item["logical_w"], item["logical_h"] = nw, nh
    if sc is None:
        return
    item["screen_rect"].width = max(10, int(round(nw * sc)))
    item["screen_rect"].height = max(10, int(round(nh * sc)))
    if item.get("anchor") == "center":
        item["screen_rect"].x = int(round((item["logical_x"] + offset[0]) * sc - item["screen_rect"].width * 0.5))
        item["screen_rect"].y = int(round((item["logical_y"] + offset[1]) * sc - item["screen_rect"].height * 0.5))


def _sync_item_geometry_from_control(key: str, stepped: Any, layout: Any, item_name: str, inspector: Any) -> None:
    """Propagates scale, size, width, or height slider adjustments onto layout item bounds."""
    item = layout.registered_items.get(item_name)
    if not item:
        return
    sc = inspector._scale if (inspector and hasattr(inspector, "_scale")) else None
    if key == "scale" and item.get("base_w") and item.get("base_h"):
        ox, oy = item.get("offset", (0.0, 0.0))
        _apply_center_rect(item, item["base_w"] * stepped, item["base_h"] * stepped, sc, (ox * stepped, oy * stepped))
        return
    if key == "size":
        _apply_center_rect(item, stepped * 2.0, stepped * 2.0, sc)
        return
    if key == "w":
        layout.update_item_geometry(item_name, item["logical_x"], item["logical_y"], stepped, item.get("logical_h"))
        item["logical_w"] = stepped
        if sc is not None:
            item["screen_rect"].width = int(round(stepped * sc))
    elif key == "h":
        layout.update_item_geometry(item_name, item["logical_x"], item["logical_y"], item.get("logical_w"), stepped)
        item["logical_h"] = stepped
        if sc is not None:
            item["screen_rect"].height = int(round(stepped * sc))


class PropertySlider:
    """Draggable slider for numeric properties (int or float)."""

    def __init__(
        self, key: str, label: str, min_val: float, max_val: float, current_val: float,
        step: float = 1.0, unit: str = "", category: str = "General", is_int: bool = False,
        default_val: Optional[float] = None,
    ):
        """Initializes numeric range, step precision, and hit-test track bounds."""
        self.key = key
        self.label = label
        self.min_val = float(min_val)
        self.max_val = float(max_val)
        self.val = float(current_val)
        self.default_val = float(default_val if default_val is not None else current_val)
        self.step = float(step)
        self.unit = unit
        self.category = category
        self.is_int = is_int
        self.rect = Rect(0, 0, 10, 10)
        self.track_screen_x = 0
        self.track_screen_w = 100
        self.is_dragging = False

    def reset_to_default(self, layout, item_name: str, inspector=None):
        """Resets slider value to captured default and updates layout state."""
        self.val = self.default_val
        stepped = int(round(self.val)) if self.is_int else self.val
        layout.update_property(item_name, self.key, stepped)
        _sync_item_geometry_from_control(self.key, stepped, layout, item_name, inspector)

    def handle_mouse_down(self, mouse_pos: Tuple[int, int], layout, item_name: str, inspector=None) -> bool:
        """Starts slider drag and updates value if mouse_pos lies inside hitbox."""
        if not self.rect.collidepoint(mouse_pos):
            return False
        self.is_dragging = True
        self.update_from_mouse(mouse_pos[0], layout, item_name, inspector)
        return True

    def handle_mouse_drag(self, mouse_pos: Tuple[int, int], layout, item_name: str, inspector=None):
        """Updates slider value continuously during drag."""
        if self.is_dragging:
            self.update_from_mouse(mouse_pos[0], layout, item_name, inspector)

    def handle_mouse_up(self):
        """Ends slider drag."""
        self.is_dragging = False

    def update_from_mouse(self, mouse_x: int, layout, item_name: str, inspector=None):
        """Quantizes horizontal mouse position onto [min_val, max_val] step grid."""
        track_x = getattr(self, "track_screen_x", self.rect.x)
        track_w = getattr(self, "track_screen_w", self.rect.width)
        ratio = max(0.0, min(1.0, (mouse_x - track_x) / max(1.0, float(track_w))))
        raw_val = self.min_val + ratio * max(1e-5, self.max_val - self.min_val)
        if self.is_int:
            stepped: Any = int(round(raw_val / self.step) * self.step)
        else:
            digits = 1 if self.step >= 1.0 else (2 if self.step >= 0.1 else (3 if self.step >= 0.01 else 5))
            stepped = round(round(raw_val / self.step) * self.step, digits)
        self.val = stepped
        layout.update_property(item_name, self.key, stepped)
        _sync_item_geometry_from_control(self.key, stepped, layout, item_name, inspector)

    def draw(self, body_surf: Surface, font, curr_y: int, track_w: int, panel_x: int, panel_y: int, header_h: int) -> int:
        """Draws slider label, value readout, track groove, fill bar, and thumb."""
        idx_val = int(round(self.val))
        if self.key in CHARACTER_ENUM_MAPS and idx_val in CHARACTER_ENUM_MAPS[self.key]:
            val_str = f"{idx_val} ({CHARACTER_ENUM_MAPS[self.key][idx_val]})"
        elif self.is_int or self.step >= 1.0:
            num_s = str(idx_val) if self.is_int else str(int(self.val))
            val_str = f"{num_s} {self.unit}".strip()
        else:
            fmt = f"{self.val:.1f}" if self.step >= 0.1 else f"{self.val:.2f}"
            val_str = f"{fmt} {self.unit}".strip()

        _draw_row_text(body_surf, font, self.label, (14.0, float(curr_y)), TEXT_WHITE)
        _draw_row_text(body_surf, font, val_str, (float(14 + track_w), float(curr_y)), ACCENT_YELLOW if self.is_dragging else ACCENT_CYAN, anchor="topright")

        ctrl_y = curr_y + 18
        self.track_screen_x, self.track_screen_w = panel_x + 14, track_w
        self.rect = Rect(panel_x + 10, panel_y + header_h + curr_y - 2, track_w + 18, 44)
        body_surf.draw_rect(Rect(14, ctrl_y, track_w, 8), SLIDER_BG, radius=4)
        fill_w = max(0, min(track_w, int(round(((self.val - self.min_val) / max(1e-5, self.max_val - self.min_val)) * track_w))))
        if fill_w > 0:
            body_surf.draw_rect(Rect(14, ctrl_y, fill_w, 8), SLIDER_FG, radius=4)
        body_surf.draw_circle((14 + fill_w, ctrl_y + 4), 6, THUMB_COL)
        body_surf.draw_circle((14 + fill_w, ctrl_y + 4), 6, THUMB_BORDER, width=1)
        return 44


class BooleanToggle:
    """Clickable ON/OFF pill switch for boolean properties."""

    def __init__(self, key: str, label: str, current_val: bool, category: str = "General", default_val: Optional[bool] = None):
        """Initializes boolean value, default state, and pill hitbox."""
        self.key = key
        self.label = label
        self.val = bool(current_val)
        self.default_val = bool(default_val if default_val is not None else current_val)
        self.category = category
        self.rect = Rect(0, 0, 10, 10)

    def reset_to_default(self, layout, item_name: str, inspector=None):
        """Restores default boolean value and notifies layout."""
        del inspector
        self.val = self.default_val
        layout.update_property(item_name, self.key, self.val)

    def handle_mouse_down(self, mouse_pos: Tuple[int, int], layout, item_name: str, inspector=None) -> bool:
        """Toggles boolean flag if click lands inside switch pill."""
        del inspector
        if not self.rect.collidepoint(mouse_pos):
            return False
        self.val = not self.val
        layout.update_property(item_name, self.key, self.val)
        return True

    def handle_mouse_drag(self, mouse_pos: Tuple[int, int], layout, item_name: str, inspector=None):
        """No-op drag handler conforming to widget protocol."""
        del mouse_pos, layout, item_name, inspector

    def handle_mouse_up(self):
        """No-op release handler conforming to widget protocol."""

    def draw(self, body_surf: Surface, font, curr_y: int, track_w: int, panel_x: int, panel_y: int, header_h: int) -> int:
        """Draws toggle label and animated ON/OFF switch pill."""
        btn_w, btn_h = 64, 20
        btn_x, btn_y = 14 + track_w - btn_w, curr_y + 2
        self.rect = Rect(panel_x + btn_x, panel_y + header_h + btn_y - 2, btn_w, btn_h + 4)
        _draw_row_text(body_surf, font, self.label, (14.0, float(curr_y + 2)), TEXT_WHITE)
        body_surf.draw_rect(Rect(btn_x, btn_y, btn_w, btn_h), (0, 190, 130) if self.val else (42, 50, 68), radius=10)
        body_surf.draw_circle((btn_x + btn_w - 10 if self.val else btn_x + 10, btn_y + 10), 7, THUMB_COL)
        _draw_row_text(
            body_surf, font, "ON" if self.val else "OFF",
            (float(btn_x + 10 if self.val else btn_x + btn_w - 10), float(btn_y + 3)),
            (255, 255, 255) if self.val else (140, 155, 175),
            anchor="topleft" if self.val else "topright",
        )
        return 34


class ColorPropertyControl:
    """Interactive RGB color editor displaying swatch, hex code, and 3 gradient sliders."""

    def __init__(self, key: str, label: str, current_val: Tuple[int, int, int], category: str = "General", default_val: Optional[Tuple[int, int, int]] = None):
        """Initializes clamped RGB state, default tuple, and channel hitboxes."""
        self.key = key
        self.label = label
        c = tuple(current_val) if isinstance(current_val, (tuple, list)) else (255, 255, 255)
        self.r = int(max(0, min(255, c[0]))) if len(c) > 0 else 255
        self.g = int(max(0, min(255, c[1]))) if len(c) > 1 else 255
        self.b = int(max(0, min(255, c[2]))) if len(c) > 2 else 255
        c_def = tuple(default_val) if isinstance(default_val, (tuple, list)) else (self.r, self.g, self.b)
        self.default_val = (
            int(max(0, min(255, c_def[0]))) if len(c_def) > 0 else self.r,
            int(max(0, min(255, c_def[1]))) if len(c_def) > 1 else self.g,
            int(max(0, min(255, c_def[2]))) if len(c_def) > 2 else self.b,
        )
        self.category = category
        self.active_channel: Optional[str] = None
        self.channel_rects: Dict[str, Rect] = {}
        self.rect = Rect(0, 0, 10, 10)

    def reset_to_default(self, layout, item_name: str, inspector=None):
        """Restores default RGB triple and updates layout."""
        del inspector
        self.r, self.g, self.b = self.default_val
        layout.update_property(item_name, self.key, (self.r, self.g, self.b))

    def handle_mouse_down(self, mouse_pos: Tuple[int, int], layout, item_name: str, inspector=None) -> bool:
        """Selects active RGB channel slider if mouse click hits a track."""
        del inspector
        for ch, r in self.channel_rects.items():
            if r.collidepoint(mouse_pos):
                self.active_channel = ch
                self._update_channel_from_mouse(ch, mouse_pos[0], layout, item_name)
                return True
        return False

    def handle_mouse_drag(self, mouse_pos: Tuple[int, int], layout, item_name: str, inspector=None):
        """Updates active RGB channel while dragging."""
        del inspector
        if self.active_channel:
            self._update_channel_from_mouse(self.active_channel, mouse_pos[0], layout, item_name)

    def handle_mouse_up(self):
        """Clears active RGB channel selection."""
        self.active_channel = None

    def _update_channel_from_mouse(self, channel: str, mouse_x: int, layout, item_name: str):
        """Maps horizontal cursor position to [0, 255] integer value for channel."""
        rect = self.channel_rects.get(channel)
        if not rect:
            return
        ratio = max(0.0, min(1.0, (mouse_x - rect.x) / max(1.0, float(rect.width))))
        setattr(self, channel, int(round(ratio * 255.0)))
        layout.update_property(item_name, self.key, (self.r, self.g, self.b))

    def draw(self, body_surf: Surface, font, curr_y: int, track_w: int, panel_x: int, panel_y: int, header_h: int) -> int:
        """Draws header swatch, hex value, and R/G/B linear gradient sliders."""
        self.rect = Rect(panel_x + 10, panel_y + header_h + curr_y - 2, track_w + 18, 78)
        swatch_w, swatch_h, swatch_x = 28, 16, 14 + track_w - 28
        _draw_row_text(body_surf, font, self.label, (14.0, float(curr_y)), TEXT_WHITE)
        _draw_row_text(body_surf, font, f"#{self.r:02X}{self.g:02X}{self.b:02X}", (float(swatch_x - 8), float(curr_y)), ACCENT_YELLOW if self.active_channel else TEXT_DIM, anchor="topright")
        body_surf.draw_rect(Rect(swatch_x, curr_y, swatch_w, swatch_h), (self.r, self.g, self.b), radius=4)
        body_surf.draw_rect(Rect(swatch_x, curr_y, swatch_w, swatch_h), (255, 255, 255, 140), width=1, radius=4)

        channels = (
            ("r", "R", self.r, (255, 80, 85), skia.ColorSetARGB(255, 30, 0, 0), skia.ColorSetARGB(255, 255, 70, 75)),
            ("g", "G", self.g, (80, 225, 135), skia.ColorSetARGB(255, 0, 30, 0), skia.ColorSetARGB(255, 70, 240, 125)),
            ("b", "B", self.b, (80, 180, 255), skia.ColorSetARGB(255, 0, 15, 35), skia.ColorSetARGB(255, 70, 170, 255)),
        )
        row_y, ch_track_w, track_lx = curr_y + 20, track_w - 44, 32
        canvas = body_surf.canvas
        for ch_id, ch_lbl, ch_val, ch_col, g0, g1 in channels:
            _draw_row_text(body_surf, font, ch_lbl, (14.0, float(row_y - 2)), ch_col)
            track_ly = row_y + 4
            self.channel_rects[ch_id] = Rect(panel_x + track_lx, panel_y + header_h + track_ly - 4, ch_track_w, 14)
            shader = skia.GradientShader.MakeLinear(((float(track_lx), float(track_ly)), (float(track_lx + ch_track_w), float(track_ly))), [g0, g1], None)
            canvas.drawRRect(skia.RRect.MakeRectXY(skia.Rect.MakeXYWH(float(track_lx), float(track_ly), float(ch_track_w), 6.0), 3.0, 3.0), skia.Paint(Shader=shader, AntiAlias=True))
            thumb_cx = track_lx + int(round((ch_val / 255.0) * ch_track_w))
            body_surf.draw_circle((thumb_cx, track_ly + 3), 5, THUMB_COL)
            body_surf.draw_circle((thumb_cx, track_ly + 3), 5, ch_col, width=1)
            _draw_row_text(body_surf, font, str(ch_val), (float(14 + track_w), float(row_y - 2)), TEXT_DIM, anchor="topright")
            row_y += 18
        return 78
