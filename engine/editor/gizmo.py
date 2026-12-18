"""Interactive selection gizmo for moving, resizing, and rotating scene items."""

import math
from typing import Any, Dict, List, Optional, Tuple

from engine.core.rect import Rect
from engine.core.surface import Surface as Surface

__all__ = [
    "COLOR_GIZMO",
    "COLOR_GIZMO_FILL",
    "COLOR_HANDLE",
    "COLOR_HANDLE_BORDER",
    "COLOR_SNAP",
    "COLOR_PILL_BG",
    "HANDLE_SIZE",
    "SNAP_DISTANCE",
    "SelectionGizmo",
]

COLOR_GIZMO = (0, 229, 255)
COLOR_GIZMO_FILL = (0, 229, 255, 35)
COLOR_HANDLE = (255, 255, 255)
COLOR_HANDLE_BORDER = (0, 180, 216)
COLOR_SNAP = (255, 64, 129)
COLOR_PILL_BG = (16, 20, 30, 230)
HANDLE_SIZE = 9
SNAP_DISTANCE = 9


def _snap_1d(origin: float, span: float, targets: List[float], snap_lines: List[float]) -> float:
    """Snaps leading edge, center, or trailing edge against magnetic target guides."""
    val = origin
    anchors = ((val, 0.0), (val + span * 0.5, span * 0.5), (val + span, span))
    for cand, offset in anchors:
        for tgt in targets:
            if abs(cand - tgt) <= SNAP_DISTANCE:
                val = tgt - offset
                snap_lines.append(tgt)
                break
    return val


def _screen_to_logical(item: Dict[str, Any], sx: float, sy: float, cx: float, cy: float, scale: float) -> Tuple[float, float]:
    """Projects dragged screen coordinates back into item logical or world coordinates."""
    is_centered = item.get("anchor") == "center"
    cam = item.get("camera") if item.get("space") == "world" else None
    off_x, off_y = item.get("offset", (0.0, 0.0))
    item_scale = float(item.get("properties", {}).get("scale", 1.0))
    px, py = (cx, cy) if is_centered else (sx, sy)
    if cam and hasattr(cam, "inverse_transform"):
        lx, ly = cam.inverse_transform(px, py)
    else:
        lx, ly = px / scale, py / scale
    return (lx - off_x * item_scale, ly - off_y * item_scale) if is_centered else (lx, ly)


class SelectionGizmo:
    """Provides bounding boxes, 8 resize handles, rotation handle, and snap guides."""

    def __init__(self, scene=None):
        """Initializes selection, active handle, and snap guideline buffers."""
        self.scene = scene
        self.selected_name: Optional[str] = None
        self.active_handle: Optional[str] = None
        self.drag_start_mouse: Tuple[int, int] = (0, 0)
        self.drag_start_rect: Optional[Rect] = None
        self.drag_start_logical: Tuple[float, float, float, float] = (0, 0, 0, 0)
        self.active_snap_lines_x: List[float] = []
        self.active_snap_lines_y: List[float] = []

    def select(self, name: Optional[str]):
        """Selects an item by name or clears selection when name is None."""
        self.selected_name = name
        self.active_handle = None
        self.active_snap_lines_x.clear()
        self.active_snap_lines_y.clear()

    def get_selected_item(self, layout) -> Optional[Dict[str, Any]]:
        """Returns the registered item dict for the current selection, if any."""
        if not self.selected_name or not layout:
            return None
        return layout.registered_items.get(self.selected_name)

    def _get_handles(self, rect: Rect) -> Dict[str, Rect]:
        """Computes hit-test rects for all 8 resize handles plus rotation handle."""
        hs, half = float(HANDLE_SIZE), float(HANDLE_SIZE) * 0.5
        rot_dist, rot_sz, half_rot = 26.0, 12.0, 6.0
        rot_y = (rect.bottom + rot_dist) if (rect.top < rot_dist + rot_sz + 10) else (rect.top - rot_dist)
        return {
            "nw": Rect(rect.left - half, rect.top - half, hs, hs),
            "ne": Rect(rect.right - half, rect.top - half, hs, hs),
            "se": Rect(rect.right - half, rect.bottom - half, hs, hs),
            "sw": Rect(rect.left - half, rect.bottom - half, hs, hs),
            "n": Rect(rect.centerx - half, rect.top - half, hs, hs),
            "s": Rect(rect.centerx - half, rect.bottom - half, hs, hs),
            "w": Rect(rect.left - half, rect.centery - half, hs, hs),
            "e": Rect(rect.right - half, rect.centery - half, hs, hs),
            "rot": Rect(rect.centerx - half_rot, rot_y - half_rot, rot_sz, rot_sz),
        }

    def _begin_drag(self, handle: str, mouse_pos: Tuple[int, int], item: Dict[str, Any]) -> bool:
        """Captures initial drag geometry for handle or body movement."""
        self.active_handle = handle
        self.drag_start_mouse = mouse_pos
        self.drag_start_rect = item["screen_rect"].copy()
        self.drag_start_logical = (item["logical_x"], item["logical_y"], item["logical_w"], item["logical_h"])
        return True

    def _pick_target_item(
        self, colliding: List[Tuple[float, str, Dict[str, Any]]], shift_pressed: bool, layout
    ) -> Tuple[str, Dict[str, Any]]:
        """Selects target item using area priority and Shift+Click stack cycling."""
        if shift_pressed and len(colliding) > 1 and any(it[1] == self.selected_name for it in colliding):
            names = [it[1] for it in colliding]
            nxt = (names.index(self.selected_name) + 1) % len(colliding)
            return colliding[nxt][1], colliding[nxt][2]
        if self.selected_name and self.selected_name in layout.registered_items:
            curr = layout.registered_items[self.selected_name]
            curr_area = curr["screen_rect"].width * curr["screen_rect"].height
            smaller = [it for it in colliding if it[0] < curr_area]
            if smaller:
                return smaller[0][1], smaller[0][2]
            if any(it[1] == self.selected_name for it in colliding):
                return self.selected_name, curr
        return colliding[0][1], colliding[0][2]

    def handle_mouse_down(self, mouse_pos: Tuple[int, int], layout, shift_pressed: bool = False) -> bool:
        """Tests handles then registered items using area priority. Returns True on hit."""
        if not layout or not layout.registered_items:
            self.select(None)
            return False
        curr_item = layout.registered_items.get(self.selected_name) if self.selected_name else None
        if curr_item:
            for handle_name, h_rect in self._get_handles(curr_item["screen_rect"]).items():
                if h_rect.collidepoint(mouse_pos):
                    return self._begin_drag(handle_name, mouse_pos, curr_item)

        colliding = sorted(
            ((it["screen_rect"].width * it["screen_rect"].height, n, it)
             for n, it in layout.registered_items.items() if it["screen_rect"].collidepoint(mouse_pos)),
            key=lambda x: x[0],
        )
        if not colliding:
            self.select(None)
            return False
        name, item = self._pick_target_item(colliding, shift_pressed, layout)
        self.select(name)
        return self._begin_drag("move", mouse_pos, item)

    def _build_snap_targets(self, layout, screen_size: Tuple[int, int]) -> Tuple[List[float], List[float]]:
        """Collects screen margins and peer element edges/centers as snap guidelines."""
        sw, sh = screen_size
        xs = [sw * 0.5, 60.0, 100.0, sw - 60.0, sw - 100.0]
        ys = [sh * 0.5, 60.0, 100.0, sh - 60.0, sh - 100.0]
        for other_name, other in layout.registered_items.items():
            if other_name == self.selected_name:
                continue
            r = other["screen_rect"]
            xs.extend([r.left, r.centerx, r.right])
            ys.extend([r.top, r.centery, r.bottom])
        return xs, ys

    def _drag_rotate(self, mouse_pos: Tuple[int, int], r: Rect, item: Dict[str, Any], layout, shift_pressed: bool) -> None:
        """Updates element rotation property during rotation handle drag."""
        vx, vy = mouse_pos[0] - r.centerx, mouse_pos[1] - r.centery
        if math.hypot(vx, vy) <= 2.0:
            return
        angle_deg = (math.degrees(math.atan2(vy, vx)) + 90.0 + 180.0) % 360.0 - 180.0
        if shift_pressed:
            angle_deg = round(angle_deg / 15.0) * 15.0
        angle_deg = round(angle_deg, 1)
        layout.update_property(self.selected_name, "rotation", angle_deg)
        item.setdefault("properties", {})["rotation"] = angle_deg

    def _drag_move(self, dx: float, dy: float, r: Rect, item: Dict[str, Any], layout, snap_x: List[float], snap_y: List[float], scale: float) -> None:
        """Applies magnetic snapping translation and writes updated logical position."""
        nx = _snap_1d(r.x + dx, r.w, snap_x, self.active_snap_lines_x)
        ny = _snap_1d(r.y + dy, r.h, snap_y, self.active_snap_lines_y)
        log_x, log_y = _screen_to_logical(item, nx, ny, nx + r.w * 0.5, ny + r.h * 0.5, scale)
        layout.update_item_geometry(self.selected_name, log_x, log_y)
        item["logical_x"], item["logical_y"] = log_x, log_y
        item["screen_rect"] = Rect(int(nx), int(ny), r.w, r.h)

    def _drag_resize(self, dx: float, dy: float, r: Rect, item: Dict[str, Any], layout, scale: float) -> None:
        """Applies edge/corner handle resizing and syncs dimensions back to layout."""
        new_w, new_h, new_left, new_top = r.w, r.h, r.left, r.top
        if "e" in self.active_handle:
            new_w = max(20, r.w + dx)
        if "s" in self.active_handle:
            new_h = max(20, r.h + dy)
        if "w" in self.active_handle:
            adj = min(dx, r.w - 20)
            new_left, new_w = r.left + adj, r.w - adj
        if "n" in self.active_handle:
            adj = min(dy, r.h - 20)
            new_top, new_h = r.top + adj, r.h - adj

        safe_scale = max(1e-6, float(scale))
        if item.get("type") == "asset" and item.get("base_w"):
            new_scale = round((new_w / safe_scale) / float(item["base_w"]), 2)
            layout.update_property(self.selected_name, "scale", new_scale)
            item.setdefault("properties", {})["scale"] = new_scale
        log_x, log_y = _screen_to_logical(item, new_left, new_top, new_left + new_w * 0.5, new_top + new_h * 0.5, safe_scale)
        log_w, log_h = new_w / safe_scale, new_h / safe_scale
        layout.update_item_geometry(self.selected_name, log_x, log_y, log_w, log_h)
        item["logical_x"], item["logical_y"], item["logical_w"], item["logical_h"] = log_x, log_y, log_w, log_h
        item["screen_rect"] = Rect(int(new_left), int(new_top), int(new_w), int(new_h))

    def handle_mouse_drag(self, mouse_pos: Tuple[int, int], layout, screen_size: Tuple[int, int], scale: float, shift_pressed: bool = False):
        """Dispatches active handle drag into rotation, snapped move, or resize."""
        if not self.active_handle or not self.selected_name or not self.drag_start_rect or not layout:
            return
        item = layout.registered_items.get(self.selected_name)
        if not item:
            return
        dx = mouse_pos[0] - self.drag_start_mouse[0]
        dy = mouse_pos[1] - self.drag_start_mouse[1]
        r = self.drag_start_rect.copy()
        self.active_snap_lines_x.clear()
        self.active_snap_lines_y.clear()
        snap_x, snap_y = self._build_snap_targets(layout, screen_size)
        if self.active_handle == "rot":
            self._drag_rotate(mouse_pos, r, item, layout, shift_pressed)
        elif self.active_handle == "move":
            self._drag_move(dx, dy, r, item, layout, snap_x, snap_y, scale)
        elif self.active_handle in ("se", "e", "s", "nw", "ne", "sw", "n", "w"):
            self._drag_resize(dx, dy, r, item, layout, scale)

    def handle_mouse_up(self):
        """Ends active handle drag and clears temporary snap guidelines."""
        self.active_handle = None
        self.active_snap_lines_x.clear()
        self.active_snap_lines_y.clear()

    def _draw_handles_and_stem(self, surface: Surface, rect: Rect) -> bool:
        """Draws selection tint, box, resize squares, rotation handle, and returns rot_is_bottom."""
        surface.draw_rect(rect, COLOR_GIZMO_FILL)
        surface.draw_rect(rect, COLOR_GIZMO, width=2, radius=2)
        handles = self._get_handles(rect)
        rot_h = handles["rot"]
        rot_is_bottom = rot_h.centery > rect.centery
        surface.draw_line((rect.centerx, rect.bottom if rot_is_bottom else rect.top), (rect.centerx, rot_h.centery), COLOR_GIZMO, width=1)
        for h_name, hr in handles.items():
            if h_name == "rot":
                surface.draw_circle((hr.centerx, hr.centery + 1), 6, (0, 0, 0, 90))
                surface.draw_circle((hr.centerx, hr.centery), 6, COLOR_GIZMO if self.active_handle == "rot" else COLOR_HANDLE)
                surface.draw_circle((hr.centerx, hr.centery), 6, COLOR_HANDLE_BORDER, width=1)
            else:
                surface.draw_rect(Rect(hr.x, hr.y + 1, hr.w, hr.h), (0, 0, 0, 90), radius=3)
                surface.draw_rect(hr, COLOR_HANDLE, radius=3)
                surface.draw_rect(hr, COLOR_HANDLE_BORDER, width=1, radius=3)
        return rot_is_bottom

    def _draw_info_pill(self, surface: Surface, rect: Rect, item: Dict[str, Any], font, rot_is_bottom: bool, shift_pressed: bool) -> None:
        """Draws floating badge above/below selection displaying coords and rotation."""
        rot_val = item.get("properties", {}).get("rotation", 0.0)
        if self.active_handle == "rot":
            text = f"{item['label']} | Rotation: {rot_val:+.1f}°{' [Shift: 15° snap]' if shift_pressed else ''}"
        else:
            rot_str = f" | {rot_val:+.1f}°" if abs(rot_val) > 0.01 else ""
            text = f"{item['label']} | {int(item['logical_x'])}, {int(item['logical_y'])} | {int(item['logical_w'])}x{int(item['logical_h'])}{rot_str}"
        if hasattr(font, "text_size"):
            tw, th = font.text_size(text)
        elif hasattr(font, "measure"):
            tw, th = font.measure(text)
        else:
            tw, th = len(text) * 8, 16
        pw, ph = tw + 16.0, th + 8.0
        px = rect.centerx - pw * 0.5
        rot_top = 36 if not rot_is_bottom else 0
        py = (rect.top - ph - 6 - rot_top) if (rect.top >= ph + rot_top + 10) else (rect.bottom + 8 + (36 if rot_is_bottom else 0))
        pill = Rect(px, py, pw, ph)
        if hasattr(surface, "draw_card"):
            surface.draw_card(pill, bg_color=COLOR_PILL_BG, border_color=COLOR_GIZMO, border_radius=6, border_width=1.0, shadow=True)
        else:
            surface.draw_rect(pill, COLOR_PILL_BG, radius=6)
            surface.draw_rect(pill, COLOR_GIZMO, width=1, radius=6)
        if hasattr(font, "draw_to_canvas"):
            font.draw_to_canvas(surface.canvas, text, (px + 8, py + 4), color=(240, 245, 255), anchor="topleft")

    def draw(self, surface: Surface, layout, font=None, current_frame: Optional[int] = None, inspector=None, shift_pressed: bool = False):
        """Draws snap guidelines, hover outlines, active selection handles, and HUD pill."""
        sw, sh = surface.get_size()
        for sx in self.active_snap_lines_x:
            surface.draw_line((sx, 0), (sx, sh), COLOR_SNAP, width=1)
        for sy in self.active_snap_lines_y:
            surface.draw_line((0, sy), (sw, sy), COLOR_SNAP, width=1)
        for name, it in layout.registered_items.items():
            if name == self.selected_name:
                continue
            if current_frame is not None and inspector is not None and layout and layout.scene:
                if hasattr(inspector, "is_frame_in_element_range") and not inspector.is_frame_in_element_range(current_frame, name, layout.scene):
                    continue
            surface.draw_rect(it["screen_rect"], (100, 150, 200, 60), width=1, radius=4)

        item = layout.registered_items.get(self.selected_name) if (self.selected_name and layout) else None
        if not item:
            return
        rot_is_bottom = self._draw_handles_and_stem(surface, item["screen_rect"])
        if font:
            self._draw_info_pill(surface, item["screen_rect"], item, font, rot_is_bottom, shift_pressed)
