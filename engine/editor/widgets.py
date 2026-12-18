"""Floating property inspector panel and outliner widgets for Visual Director."""

from typing import Any, Dict, List, Optional, Tuple
import skia

from engine.core.rect import Rect
from engine.core.surface import Surface as Surface
import engine.core.window as win
from engine.editor._widget_controls import (
    BooleanToggle,
    ColorPropertyControl,
    PropertySlider,
)
from engine.editor._widget_introspect import extract_all_parameters
from engine.editor._widget_metadata import (
    ACCENT_CYAN,
    ACCENT_TEAL,
    ACCENT_PINK,
    ACCENT_YELLOW,
    CAT_HEADER_BG,
    CHARACTER_ENUM_MAPS,
    EXCLUDED_PARAMS,
    PANEL_BG,
    PANEL_BORDER,
    SCROLLBAR_BG,
    SCROLLBAR_FG,
    SLIDER_BG,
    SLIDER_FG,
    TEXT_DIM,
    TEXT_MUTED,
    TEXT_WHITE,
    THUMB_BORDER,
    THUMB_COL,
    format_label,
    get_category_for_param,
    get_numeric_bounds,
    is_bool_param,
    is_color_param,
    is_numeric_param,
)

__all__ = [
    "PANEL_BG", "PANEL_BORDER", "ACCENT_CYAN", "ACCENT_TEAL", "ACCENT_PINK", "ACCENT_YELLOW",
    "SLIDER_BG", "SLIDER_FG", "THUMB_COL", "THUMB_BORDER", "TEXT_WHITE", "TEXT_DIM", "TEXT_MUTED",
    "CAT_HEADER_BG", "SCROLLBAR_BG", "SCROLLBAR_FG", "EXCLUDED_PARAMS", "CHARACTER_ENUM_MAPS",
    "is_color_param", "is_bool_param", "is_numeric_param", "format_label",
    "get_category_for_param", "get_numeric_bounds", "extract_all_parameters",
    "PropertySlider", "BooleanToggle", "ColorPropertyControl", "FloatingInspector",
]


def _draw_panel_text(surface: Surface, font: Any, text: str, pos: Tuple[float, float], color, anchor: str = "topleft") -> None:
    """Renders inspector label text via SkiaFont.draw_to_canvas or surface fallback."""
    if not font:
        return
    if hasattr(font, "draw_to_canvas"):
        font.draw_to_canvas(surface.canvas, text, pos, color=color, anchor=anchor)
    elif hasattr(surface, "draw_text"):
        surface.draw_text(text, pos, font=font, color=color, anchor=anchor)


def _apply_live_control_value(ctrl: Any, raw: Any) -> None:
    """Applies a raw persisted value onto a Color, Boolean, or Numeric control."""
    if isinstance(ctrl, ColorPropertyControl) and isinstance(raw, (tuple, list)) and len(raw) >= 3:
        try:
            ctrl.r, ctrl.g, ctrl.b = int(raw[0]), int(raw[1]), int(raw[2])
        except (ValueError, TypeError):
            pass
    elif isinstance(ctrl, BooleanToggle) and raw is not None:
        ctrl.val = bool(raw)
    elif isinstance(ctrl, PropertySlider) and raw is not None:
        try:
            ctrl.val = float(raw)
        except (ValueError, TypeError):
            pass


class FloatingInspector:
    """Visual Inspector introspecting element parameters into live controls."""

    def __init__(self, width: int = 300, max_height: int = 580):
        """Initializes panel dimensions, scroll state, and control collections."""
        self.w = width
        self.max_h = max_height
        self.visible = True
        self.controls: List[Any] = []
        self.current_item_name: Optional[str] = None
        self.active_control: Optional[Any] = None
        self.scroll_y = 0
        self.max_scroll = 0
        self._panel_rect = Rect(0, 0, width, 100)
        self._scale = 1.0
        self.outliner_pills: List[Tuple[Rect, str]] = []
        self.back_btn_rect: Optional[Rect] = None
        self.kf_btn_rect: Optional[Rect] = None
        self._current_frame: int = 0

    def toggle(self):
        """Toggles visibility of the inspector panel."""
        self.visible = not self.visible

    def handle_mouse_wheel(self, wheel_y: int, mouse_pos: Tuple[int, int]):
        """Scrolls inspector contents when wheel event occurs inside panel bounds."""
        if not self.visible or not self._panel_rect.collidepoint(mouse_pos):
            return False
        self.scroll_y = max(0, min(self.max_scroll, self.scroll_y - wheel_y * 32))
        return True

    def _sync_single_control(self, ctrl: Any, item: Dict[str, Any], saved_data: Dict[str, Any], item_props: Dict[str, Any]) -> None:
        """Synchronizes a single control widget from current item geometry or properties."""
        if ctrl.key == "w" and item.get("logical_w") is not None:
            ctrl.val = item["logical_w"]
        elif ctrl.key == "h" and item.get("logical_h") is not None:
            ctrl.val = item["logical_h"]
        elif ctrl.key in saved_data:
            _apply_live_control_value(ctrl, saved_data[ctrl.key])
        elif ctrl.key in item_props:
            _apply_live_control_value(ctrl, item_props[ctrl.key])

    def _sync_existing_controls(self, layout) -> None:
        """Refreshes active control values from layout data without rebuilding widgets."""
        if not (layout and self.current_item_name in layout.registered_items):
            return
        item = layout.registered_items[self.current_item_name]
        saved_data = layout.data.get(self.current_item_name, {})
        item_props = item.get("properties", {})
        for ctrl in self.controls:
            if not (getattr(ctrl, "is_dragging", False) or getattr(ctrl, "active_channel", None)):
                self._sync_single_control(ctrl, item, saved_data, item_props)

    def _resolve_creation_func(self, item: Dict[str, Any], selected_name: str, scene: Any) -> Any:
        """Resolves creation function or asset drawer for parameter introspection."""
        func = item.get("func")
        if func is not None or not scene:
            return func
        asset_type = item.get("asset_type")
        if asset_type and hasattr(scene, "assets") and hasattr(scene.assets, f"draw_{asset_type}"):
            return getattr(scene.assets, f"draw_{asset_type}")
        name_l = selected_name.lower()
        if hasattr(scene, "assets"):
            for kw, method in (
                ("rocket", "draw_rocket"), ("car", "draw_car"), ("blackboard", "draw_blackboard"),
                ("monitor", "draw_monitor"), ("stage", "draw_perspective_stage"),
            ):
                if kw in name_l and hasattr(scene.assets, method):
                    return getattr(scene.assets, method)
        if hasattr(scene, f"_draw_{selected_name}"):
            return getattr(scene, f"_draw_{selected_name}")
        if item.get("type") == "rect" and hasattr(scene, "_draw_glass_box"):
            return getattr(scene, "_draw_glass_box")
        return None

    def _build_control(self, p_name: str, curr_val: Any, default_val: Any) -> Any:
        """Instantiates Color, Boolean, or Numeric slider control for one parameter."""
        label = format_label(p_name)
        if is_color_param(p_name, curr_val, default_val):
            c_val = curr_val if isinstance(curr_val, (tuple, list)) else (255, 255, 255)
            c_def = default_val if isinstance(default_val, (tuple, list)) else c_val
            return ColorPropertyControl(p_name, label, c_val, get_category_for_param(p_name, "color"), default_val=c_def)
        if is_bool_param(p_name, curr_val, default_val):
            b_val = bool(curr_val)
            b_def = bool(default_val) if default_val is not None else b_val
            return BooleanToggle(p_name, label, b_val, get_category_for_param(p_name, "bool"), default_val=b_def)
        if is_numeric_param(p_name, curr_val, default_val):
            try:
                f_curr = float(curr_val if curr_val is not None else (default_val or 0.0))
            except (TypeError, ValueError):
                f_curr = 0.0
            try:
                f_def = float(default_val if default_val is not None else f_curr)
            except (TypeError, ValueError):
                f_def = 0.0
            min_v, max_v, step_v, unit_s, is_int = get_numeric_bounds(p_name, f_curr, f_def)
            return PropertySlider(p_name, label, min_v, max_v, f_curr, step=step_v, unit=unit_s, category=get_category_for_param(p_name, "number"), is_int=is_int, default_val=f_def)
        return None

    def sync_with_selection(self, selected_name: Optional[str], layout):
        """Introspects selected element parameters and rebuilds interactive controls."""
        if selected_name == self.current_item_name and self.controls:
            self._sync_existing_controls(layout)
            return

        self.current_item_name = selected_name
        self.controls.clear()
        self.outliner_pills.clear()
        self.active_control = None
        self.scroll_y = 0
        if not (selected_name and layout) or selected_name not in layout.registered_items:
            return

        item = layout.registered_items[selected_name]
        scene = layout.scene
        saved_data = layout.data.get(selected_name, {}) if isinstance(layout.data.get(selected_name), dict) else {}
        item_props = item.get("properties", {})
        func = self._resolve_creation_func(item, selected_name, scene)

        processed_keys = set()
        try:
            for p_name, def_val, _, _ in extract_all_parameters(func, item=item, scene=scene):
                if p_name in EXCLUDED_PARAMS:
                    continue
                processed_keys.add(p_name)
                if p_name == "w" and item.get("logical_w") is not None:
                    curr = item["logical_w"]
                elif p_name == "h" and item.get("logical_h") is not None:
                    curr = item["logical_h"]
                else:
                    curr = saved_data.get(p_name, item_props.get(p_name, def_val if def_val is not None else 0.0))
                ctrl = self._build_control(p_name, curr, def_val)
                if ctrl is not None:
                    self.controls.append(ctrl)
        except (TypeError, ValueError, AttributeError, RuntimeError) as e:
            print(f"[FloatingInspector] Introspection warning for {func}: {e}")

        if not self.controls:
            for ck in sorted(set(item_props.keys()) | set(saved_data.keys())):
                if ck in processed_keys or ck in EXCLUDED_PARAMS or ck in ("x", "y", "type", "label", "anchor", "space", "func", "camera"):
                    continue
                raw_val = saved_data.get(ck, item_props.get(ck))
                ctrl = self._build_control(ck, raw_val, raw_val)
                if ctrl is not None:
                    self.controls.append(ctrl)

    def find_element_frame(self, item_name: str, scene: Any) -> Optional[int]:
        """Resolves the frame index or act milestone where item_name is actively visible."""
        if not scene:
            return None
        if hasattr(scene, "element_frames") and isinstance(scene.element_frames, dict) and item_name in scene.element_frames:
            return int(scene.element_frames[item_name])
        milestones = getattr(scene, "milestones", None) or {}
        name_l = item_name.lower()
        if isinstance(milestones, dict):
            groups = (
                (("wave",), ("wave",)),
                (("optic", "lens", "mirror", "ray"), ("optic", "lens", "mirror", "ray", "act ii", "act 2")),
                (("spring", "pend", "chain", "mechanic"), ("spring", "pend", "chain", "mechanic", "act iii", "act 3")),
                (("partic", "expl", "trail", "ball", "rigid", "collis"), ("partic", "expl", "trail", "ball", "rigid", "collis", "act iv", "act 4")),
            )
            for m_name, m_frame in milestones.items():
                ml = m_name.lower()
                if any(any(k in name_l for k in nks) and any(k in ml for k in mks) for nks, mks in groups):
                    return int(m_frame)
        obj = getattr(scene, item_name, None)
        if obj is not None:
            for attr in ("start_frame", "frame"):
                if hasattr(obj, attr):
                    return int(getattr(obj, attr))
        for kws, def_f in ((("wave",), 0), (("lens", "mirror", "ray", "optics"), 90), (("spring", "pend", "chain"), 180), (("ball", "expl", "trail", "rigid"), 270)):
            if any(k in name_l for k in kws):
                return def_f
        return None

    def is_frame_in_element_range(self, frame: int, item_name: str, scene: Any) -> bool:
        """Checks whether frame falls inside item_name's active milestone or 90-frame block."""
        target_f = self.find_element_frame(item_name, scene)
        if target_f is None:
            return True
        milestones = getattr(scene, "milestones", None) or {}
        if isinstance(milestones, dict) and milestones:
            frames_sorted = sorted(milestones.values())
            for i, f_start in enumerate(frames_sorted):
                f_end = frames_sorted[i + 1] if i + 1 < len(frames_sorted) else getattr(scene, "total_frames", 360)
                if f_start <= target_f < f_end:
                    return f_start <= frame < f_end
        act_idx = target_f // 90
        return (act_idx * 90) <= frame < ((act_idx + 1) * 90)

    def handle_mouse_down(self, mouse_pos: Tuple[int, int], layout, gizmo=None, scrubber=None, button: int = 1) -> bool:
        """Handles clicks on back/keyframe header buttons, controls, and outliner cards."""
        if not self.visible or not self._panel_rect.collidepoint(mouse_pos):
            return False
        header_h = 52
        if button == 1 and self.back_btn_rect and self.back_btn_rect.collidepoint(mouse_pos):
            self.current_item_name = None
            self.controls.clear()
            self.outliner_pills.clear()
            self.scroll_y = 0
            if gizmo:
                gizmo.select(None)
            return True
        if button == 1 and self.kf_btn_rect and self.kf_btn_rect.collidepoint(mouse_pos) and layout and self.current_item_name:
            curr_f = getattr(self, "_current_frame", 0)
            if curr_f in layout.get_keyframe_frames(self.current_item_name):
                layout.remove_keyframe(self.current_item_name, curr_f)
            else:
                layout.add_keyframe(self.current_item_name, curr_f)
            if scrubber:
                scrubber.selected_keyframes = layout.get_keyframe_frames(self.current_item_name)
            return True
        if self.current_item_name and self.controls and layout:
            vp = Rect(self._panel_rect.x, self._panel_rect.y + header_h, self._panel_rect.w, self._panel_rect.h - header_h)
            if vp.collidepoint(mouse_pos):
                return self._dispatch_control_click(mouse_pos, layout, button)
            return True
        if button == 1:
            for pill_rect, item_name in list(self.outliner_pills):
                if pill_rect.collidepoint(mouse_pos):
                    self.outliner_pills.clear()
                    self.sync_with_selection(item_name, layout)
                    if gizmo:
                        gizmo.select(item_name)
                    return True
        return True

    def _dispatch_control_click(self, mouse_pos: Tuple[int, int], layout, button: int) -> bool:
        """Dispatches left-click interaction or right-click reset across controls."""
        for ctrl in self.controls:
            if button == 3:
                if hasattr(ctrl, "rect") and ctrl.rect.collidepoint(mouse_pos) and hasattr(ctrl, "reset_to_default"):
                    ctrl.reset_to_default(layout, self.current_item_name, self)
                    return True
            elif ctrl.handle_mouse_down(mouse_pos, layout, self.current_item_name, self):
                self.active_control = ctrl
                return True
        return True

    def handle_mouse_drag(self, mouse_pos: Tuple[int, int], layout):
        """Forwards active mouse drag to the currently engaged control."""
        if self.active_control and layout and self.current_item_name:
            self.active_control.handle_mouse_drag(mouse_pos, layout, self.current_item_name, self)

    def handle_mouse_up(self):
        """Ends active control drag interaction."""
        if self.active_control:
            self.active_control.handle_mouse_up()
            self.active_control = None

    def _draw_panel_chrome(self, surface: Surface, px: int, py: int, panel_h: int, header_h: int, font, layout) -> None:
        """Draws panel drop shadow, background, header bar, and back/keyframe buttons."""
        canvas = surface.canvas
        sh_paint = skia.Paint(Color=skia.ColorSetARGB(100, 0, 0, 0), Style=skia.Paint.kFill_Style, AntiAlias=True, MaskFilter=skia.MaskFilter.MakeBlur(skia.kNormal_BlurStyle, 10.0))
        canvas.drawRRect(skia.RRect.MakeRectXY(skia.Rect.MakeXYWH(0.0, 6.0, float(self.w), float(panel_h)), 14.0, 14.0), sh_paint)
        surface.draw_rect((0, 0, self.w, panel_h), PANEL_BG, radius=12)
        surface.draw_rect((0, 0, self.w, panel_h), PANEL_BORDER, width=1, radius=12)
        surface.draw_rect((0, 0, self.w, header_h), (18, 24, 38, 255), border_top_left_radius=12, border_top_right_radius=12)
        surface.draw_line((0, header_h), (self.w, header_h), (40, 52, 75), width=1)

        header_title = f"⚙️ {self.current_item_name}" if self.current_item_name else "📦 Scene Elements"
        kf_cnt = len(layout.get_keyframe_frames(self.current_item_name)) if (self.current_item_name and layout) else 0
        sub_text = f"Frame {self._current_frame} • {kf_cnt} kf • 'K' toggle" if self.current_item_name else "Click an element to tune parameters:"
        _draw_panel_text(surface, font, header_title[:16], (14.0, 10.0), ACCENT_CYAN)
        _draw_panel_text(surface, font, sub_text, (14.0, 32.0), TEXT_DIM)

        if not self.current_item_name:
            self.back_btn_rect = self.kf_btn_rect = None
            return
        mpos = win.window_manager.get_mouse_pos()
        back_x, back_y, back_w, back_h = self.w - 82, 12, 72, 24
        self.back_btn_rect = Rect(px + back_x, py + back_y, back_w, back_h)
        hov_back = self.back_btn_rect.collidepoint(mpos)
        surface.draw_rect((back_x, back_y, back_w, back_h), (38, 52, 75) if hov_back else (24, 32, 48), radius=4)
        surface.draw_rect((back_x, back_y, back_w, back_h), ACCENT_CYAN if hov_back else (52, 72, 100), width=1, radius=4)
        _draw_panel_text(surface, font, "◀ Elements", (float(back_x + back_w * 0.5), float(back_y + back_h * 0.5)), ACCENT_CYAN, anchor="center")

        kf_frames = layout.get_keyframe_frames(self.current_item_name) if layout else []
        has_kf = self._current_frame in kf_frames
        kx, ky, kw, kh = back_x - 80, 12, 74, 24
        self.kf_btn_rect = Rect(px + kx, py + ky, kw, kh)
        hov_kf = self.kf_btn_rect.collidepoint(mpos)
        surface.draw_rect((kx, ky, kw, kh), (0, 70, 95) if has_kf else ((38, 52, 75) if hov_kf else (24, 32, 48)), radius=4)
        surface.draw_rect((kx, ky, kw, kh), (0, 240, 255) if (has_kf or hov_kf) else (52, 72, 100), width=1, radius=4)
        _draw_panel_text(surface, font, "◆ Keyframe" if has_kf else "◇ +Keyframe", (float(kx + kw * 0.5), float(ky + kh * 0.5)), (0, 240, 255) if (has_kf or hov_kf) else (180, 210, 230), anchor="center")

    def _draw_outliner(self, surface: Surface, canvas: skia.Canvas, font, px: int, py: int, header_h: int, body_h: int, layout) -> None:
        """Draws clickable scene element cards when no individual item is selected."""
        items_list = list(layout.registered_items.items()) if layout else []
        self.outliner_pills.clear()
        if not items_list:
            _draw_panel_text(surface, font, "No interactive elements found", (14.0, 68.0), (120, 140, 170))
            return
        canvas.save()
        canvas.clipRect(skia.Rect.MakeXYWH(0.0, float(header_h), float(self.w), float(body_h)), doAntiAlias=True)
        canvas.translate(0.0, float(header_h))
        curr_y, mpos = 8 - self.scroll_y, win.window_manager.get_mouse_pos()
        for name, it in items_list:
            cw, ch, cx = self.w - 24, 36, 12
            scr_rect = Rect(px + cx, py + header_h + curr_y, cw, ch)
            self.outliner_pills.append((scr_rect, name))
            is_h = scr_rect.collidepoint(mpos)
            surface.draw_rect((cx, curr_y, cw, ch), (32, 44, 68) if is_h else (20, 26, 40), radius=6)
            surface.draw_rect((cx, curr_y, cw, ch), ACCENT_CYAN if is_h else (44, 58, 80), width=1, radius=6)
            _draw_panel_text(surface, font, str(it.get("label", name))[:20], (float(cx + 10), float(curr_y + 9)), TEXT_WHITE)
            _draw_panel_text(surface, font, str(it.get("asset_type") or it.get("type") or "item")[:12], (float(cx + cw - 10), float(curr_y + 11)), TEXT_DIM, anchor="topright")
            curr_y += 42
        canvas.restore()

    def draw(self, surface: Surface, win_w: int, win_h: int, font=None, scale: float = 1.0, layout=None, gizmo=None, current_frame: int = 0):
        """Renders the floating inspector window, category controls, or element outliner."""
        del win_h, gizmo
        if not self.visible:
            return
        self._scale, self._current_frame = scale, int(current_frame)
        px, py, header_h = win_w - self.w - 20, 20, 52

        categories: Dict[str, List[Any]] = {}
        for c in self.controls:
            categories.setdefault(c.category, []).append(c)

        if self.current_item_name and self.controls:
            content_h = 60 + sum(26 + sum(78 if isinstance(ct, ColorPropertyControl) else (34 if isinstance(ct, BooleanToggle) else 44) for ct in ctrls) for ctrls in categories.values())
        else:
            content_h = 40 + (len(layout.registered_items) if layout else 0) * 44

        panel_h = min(self.max_h, max(140, content_h + 16))
        self._panel_rect = Rect(px, py, self.w, panel_h)
        self.max_scroll = max(0, content_h - (panel_h - header_h))
        self.scroll_y = max(0, min(self.max_scroll, self.scroll_y))

        canvas = surface.canvas
        canvas.save()
        canvas.translate(float(px), float(py))
        self._draw_panel_chrome(surface, px, py, panel_h, header_h, font, layout)
        body_h = panel_h - header_h - 4

        if not self.current_item_name or not self.controls:
            self._draw_outliner(surface, canvas, font, px, py, header_h, body_h, layout)
            canvas.restore()
            return

        canvas.save()
        canvas.clipRect(skia.Rect.MakeXYWH(0.0, float(header_h), float(self.w), float(body_h)), doAntiAlias=True)
        canvas.translate(0.0, float(header_h))
        curr_y, track_w = 6 - self.scroll_y, self.w - 38
        for cat_name, cat_ctrls in categories.items():
            surface.draw_rect(Rect(10, curr_y, self.w - 20, 20), CAT_HEADER_BG, radius=4)
            _draw_panel_text(surface, font, cat_name, (16.0, float(curr_y + 2)), ACCENT_TEAL)
            curr_y += 26
            for ctrl in cat_ctrls:
                curr_y += ctrl.draw(surface, font, curr_y, track_w, px, py, header_h)
        canvas.restore()

        if self.max_scroll > 0:
            sb_x, sb_track_h = self.w - 9, body_h - 10
            sb_thumb_h = max(20, int(sb_track_h * (body_h / float(content_h))))
            thumb_y = header_h + 5 + int((self.scroll_y / float(self.max_scroll)) * (sb_track_h - sb_thumb_h))
            surface.draw_rect(Rect(sb_x, header_h + 5, 5, sb_track_h), SCROLLBAR_BG, radius=3)
            surface.draw_rect(Rect(sb_x, thumb_y, 5, sb_thumb_h), SCROLLBAR_FG, radius=3)
        canvas.restore()
