"""Visual Director interactive layout editor loop and hotkey dispatcher."""

from contextlib import nullcontext
import gc
import os
import sys
from typing import Any, Dict, Tuple
import skia

from engine.core.font import get_font
from engine.core.rect import Rect
import engine.core.window as win
from engine.editor.gizmo import SelectionGizmo
from engine.editor.inspector import CursorInspector
from engine.editor.layout import SceneLayout
from engine.editor.scrubber import HUD_H, TimelineScrubber
from engine.editor.widgets import FloatingInspector

__all__ = ["run_director"]

_FRAME_ATTRS = ("scene_length", "N_FRAMES", "TOTAL_SCENE_FRAMES", "TOTAL_FRAMES", "SCENE_LENGTH", "NUM_FRAMES")


def _discover_total_frames(scene: Any, fps: int) -> int:
    """Resolves scene duration in frames from scene attributes or defining module constants."""
    tf = getattr(scene, "scene_length", None) or getattr(scene, "total_frames", None)
    if tf and tf > 0:
        return int(tf)
    if getattr(scene, "end_frame", None):
        return int(scene.end_frame)
    if getattr(scene, "duration", None):
        return int(scene.duration * fps)
    cls = getattr(scene, "__class__", None)
    mod = sys.modules.get(cls.__module__) if cls and hasattr(cls, "__module__") else None
    for src in (cls, mod):
        if src is None:
            continue
        for attr in _FRAME_ATTRS:
            val = getattr(src, attr, None)
            if isinstance(val, (int, float)) and val > 0:
                return int(val)
    return int(fps * 10)


def _discover_milestones(scene: Any) -> Dict[str, int]:
    """Resolves named timeline milestone frame indices from scene, class, or module."""
    cls = getattr(scene, "__class__", None)
    mod = sys.modules.get(cls.__module__) if cls and hasattr(cls, "__module__") else None
    for src in (scene, cls, mod):
        if src is None:
            continue
        for attr in ("MILESTONES", "milestones", "_milestones"):
            m = getattr(src, attr, None)
            if isinstance(m, dict) and m:
                return m
    return {}


def _nudge_selected(scene: Any, gizmo: SelectionGizmo, inspector: CursorInspector, key: int, mods: int) -> None:
    """Moves selected layout element by 1 or 10 logical units using Alt+Arrow keys."""
    if not (gizmo.selected_name and gizmo.selected_name in scene.layout.registered_items):
        return
    step = 10.0 if (mods & win.KMOD_SHIFT) else 1.0
    dx, dy = {
        win.K_LEFT: (-step, 0.0), win.K_RIGHT: (step, 0.0),
        win.K_UP: (0.0, -step), win.K_DOWN: (0.0, step),
    }[key]
    scene.layout.push_history()
    item = scene.layout.registered_items[gizmo.selected_name]
    new_x, new_y = item["logical_x"] + dx, item["logical_y"] + dy
    scene.layout.update_item_geometry(gizmo.selected_name, new_x, new_y)
    item["logical_x"], item["logical_y"] = new_x, new_y

    sc = scene.scale
    off_x, off_y = item.get("offset", (0.0, 0.0))
    item_scale = float(item.get("properties", {}).get("scale", 1.0))
    w_px, h_px = item["logical_w"] * sc, item["logical_h"] * sc
    if item.get("anchor") == "center":
        cx, cy = (new_x + off_x * item_scale) * sc, (new_y + off_y * item_scale) * sc
        item["screen_rect"] = Rect(int(cx - w_px / 2.0), int(cy - h_px / 2.0), int(w_px), int(h_px))
    else:
        item["screen_rect"] = Rect(int(new_x * sc), int(new_y * sc), int(w_px), int(h_px))
    inspector.show_toast(f"Nudge: ({new_x:.1f}, {new_y:.1f})", color=(0, 229, 255), duration=1.0)


def _toggle_keyframe_action(
    scene: Any, gizmo: SelectionGizmo, scrubber: TimelineScrubber,
    inspector: CursorInspector, current_frame: int, mods: int,
) -> None:
    """Adds or removes a keyframe at current_frame for the active selection."""
    if not gizmo.selected_name:
        inspector.show_toast("Select an element to add a keyframe", color=(255, 200, 80))
        return
    scene.layout.push_history()
    if mods & (win.KMOD_ALT | win.KMOD_SHIFT):
        removed = scene.layout.remove_keyframe(gizmo.selected_name, current_frame)
        msg = f"◇ Removed keyframe at frame {current_frame}" if removed else f"No keyframe at frame {current_frame}"
        inspector.show_toast(msg, color=(255, 120, 120) if removed else (200, 200, 200))
    else:
        scene.layout.add_keyframe(gizmo.selected_name, current_frame)
        inspector.show_toast(f"◆ Added keyframe at frame {current_frame} ({gizmo.selected_name})", color=(0, 229, 255))
    scrubber.selected_keyframes = scene.layout.get_keyframe_frames(gizmo.selected_name)


def _handle_undo_redo_key(
    key: int, ctrl: bool, shift: bool, cur_f: int,
    scene: Any, gizmo: SelectionGizmo, floating_inspector: FloatingInspector, inspector: CursorInspector,
) -> bool:
    """Processes Ctrl+Z / Ctrl+Shift+Z / Ctrl+Y undo-redo actions; returns True if consumed."""
    if key == win.K_z and ctrl and not shift:
        ok = scene.layout.undo(cur_f)
        if ok:
            gizmo.select(gizmo.selected_name)
            floating_inspector.sync_with_selection(gizmo.selected_name, scene.layout)
        inspector.show_toast("↩ Undo" if ok else "Nothing to undo", color=(0, 229, 255) if ok else (180, 180, 180))
        return True
    if (key == win.K_z and ctrl and shift) or (key == win.K_y and ctrl):
        ok = scene.layout.redo(cur_f)
        if ok:
            gizmo.select(gizmo.selected_name)
            floating_inspector.sync_with_selection(gizmo.selected_name, scene.layout)
        inspector.show_toast("↪ Redo" if ok else "Nothing to redo", color=(0, 229, 255) if ok else (180, 180, 180))
        return True
    return False


def _handle_escape_key(
    gizmo: SelectionGizmo, floating_inspector: FloatingInspector, inspector: CursorInspector,
) -> bool:
    """Dismisses selection, hides inspector, or returns False to close Visual Director."""
    if gizmo.selected_name:
        gizmo.select(None)
        floating_inspector.sync_with_selection(None, None)
        inspector.show_toast("Deselected", color=(200, 210, 230), duration=1.0)
        return True
    if floating_inspector.visible:
        floating_inspector.visible = False
        inspector.show_toast("Inspector hidden (Tab to restore)", color=(180, 190, 210), duration=1.5)
        return True
    return False


def _handle_keydown(
    event: win.Event, scene: Any, gizmo: SelectionGizmo, scrubber: TimelineScrubber,
    floating_inspector: FloatingInspector, inspector: CursorInspector,
) -> bool:
    """Handles keyboard shortcuts in Visual Director; returns False if director should exit."""
    mods, key, cur_f = win.window_manager.get_mods(), event.key, scrubber.current_frame
    ctrl, shift, alt = bool(mods & win.KMOD_CTRL), bool(mods & win.KMOD_SHIFT), bool(mods & win.KMOD_ALT)
    if key == win.K_q:
        return False
    if key == win.K_ESCAPE:
        return _handle_escape_key(gizmo, floating_inspector, inspector)
    if key == win.K_s and ctrl:
        saved = scene.layout.save()
        msg = f"✓ Saved layout to {os.path.basename(scene.layout.filepath)}" if saved else "Failed to save layout"
        inspector.show_toast(msg, color=(72, 220, 160) if saved else (255, 80, 80))
        return True
    if _handle_undo_redo_key(key, ctrl, shift, cur_f, scene, gizmo, floating_inspector, inspector):
        return True
    if key in (win.K_TAB, win.K_s) and not ctrl:
        floating_inspector.toggle()
    elif key == win.K_h and not ctrl:
        inspector.visible = not inspector.visible
        inspector.show_toast(f"Coordinate HUD {'shown' if inspector.visible else 'hidden'} (H)", color=(0, 229, 255), duration=1.5)
    elif alt and key in (win.K_LEFT, win.K_RIGHT, win.K_UP, win.K_DOWN):
        _nudge_selected(scene, gizmo, inspector, key, mods)
    elif key == win.K_k:
        _toggle_keyframe_action(scene, gizmo, scrubber, inspector, cur_f, mods)
    else:
        scrubber.handle_key(event)
    return True


def _handle_mouse_down_director(
    button: int, mouse_win: Tuple[int, int], mouse_canvas: Tuple[int, int],
    dims: Tuple[int, int, int, int, int], shift_held: bool,
    scene: Any, gizmo: SelectionGizmo, scrubber: TimelineScrubber,
    floating_inspector: FloatingInspector, inspector: CursorInspector,
) -> None:
    """Processes mouse button press events in Visual Director."""
    win_w, win_h, canvas_h = dims[0], dims[1], dims[2]
    if button == 3 and floating_inspector.handle_mouse_down(mouse_win, scene.layout, gizmo=gizmo, scrubber=scrubber, button=3):
        scene.layout.push_history()
        inspector.show_toast("⟲ Reset property to default", color=(0, 229, 255), duration=1.5)
        return
    if button != 1:
        return
    if mouse_win[1] >= canvas_h:
        scrubber.handle_mouse_down(mouse_win, win_w, win_h, snap=not shift_held)
    elif floating_inspector.handle_mouse_down(mouse_win, scene.layout, gizmo=gizmo, scrubber=scrubber, button=1):
        if floating_inspector.active_control:
            scene.layout.push_history()
    else:
        if gizmo.handle_mouse_down(mouse_canvas, scene.layout, shift_pressed=shift_held):
            if gizmo.active_handle in ("move", "rot", "se", "e", "s", "nw", "ne", "sw", "n", "w"):
                scene.layout.push_history()
        floating_inspector.sync_with_selection(gizmo.selected_name, scene.layout)


def _handle_mouse_motion_director(
    mouse_win: Tuple[int, int], mouse_canvas: Tuple[int, int], dims: Tuple[int, int, int, int, int],
    shift_held: bool, scene: Any, gizmo: SelectionGizmo,
    scrubber: TimelineScrubber, floating_inspector: FloatingInspector,
) -> None:
    """Routes active scrubber, slider, or gizmo handle drag updates."""
    win_w, win_h, _canvas_h, scene_w, scene_h = dims
    if scrubber.is_scrubbing:
        scrubber.handle_mouse_drag(mouse_win, win_w, win_h, snap=not shift_held)
    elif floating_inspector.active_control:
        floating_inspector.handle_mouse_drag(mouse_win, scene.layout)
    elif gizmo.active_handle:
        gizmo.handle_mouse_drag(mouse_canvas, scene.layout, (scene_w, scene_h), scene.scale, shift_pressed=shift_held)


def _handle_mouse_event(
    event: win.Event, mouse_win: Tuple[int, int], mouse_canvas: Tuple[int, int],
    dims: Tuple[int, int, int, int, int], scene: Any,
    gizmo: SelectionGizmo, scrubber: TimelineScrubber,
    floating_inspector: FloatingInspector, inspector: CursorInspector,
) -> None:
    """Processes mouse press, motion, wheel, and release events across editor widgets."""
    shift_held = bool(win.window_manager.get_mods() & win.KMOD_SHIFT)
    if event.type == win.MOUSEBUTTONDOWN:
        _handle_mouse_down_director(
            event.button, mouse_win, mouse_canvas, dims, shift_held,
            scene, gizmo, scrubber, floating_inspector, inspector,
        )
    elif event.type == win.MOUSEMOTION:
        _handle_mouse_motion_director(mouse_win, mouse_canvas, dims, shift_held, scene, gizmo, scrubber, floating_inspector)
    elif event.type == win.MOUSEWHEEL:
        floating_inspector.handle_mouse_wheel(event.y, mouse_win)
    elif event.type == win.MOUSEBUTTONUP and event.button == 1:
        scrubber.handle_mouse_up()
        floating_inspector.handle_mouse_up()
        gizmo.handle_mouse_up()


def _init_director_window(scene: Any) -> Tuple[Any, int, int, int, int, float, int, int]:
    """Initializes OS display window sized to fit monitor while preserving scene aspect."""
    os.environ.pop("SDL_VIDEODRIVER", None)
    mgr = win.window_manager
    mgr.quit()
    mgr.init()
    info = mgr.get_display_info()
    scene_w, scene_h = scene.width, scene.height
    win_scale = min(1.0, (info.current_w - 60) / float(scene_w), (info.current_h - 100 - HUD_H) / float(scene_h))
    canvas_w, canvas_h = int(scene_w * win_scale), int(scene_h * win_scale)
    win_w, win_h = canvas_w, canvas_h + HUD_H
    window = mgr.open((win_w, win_h), resizable=False)
    mgr.set_title(f"Visual Director — Layout Mode | {scene.__class__.__name__} ({scene_w}x{scene_h})")
    return window, win_w, win_h, canvas_w, canvas_h, win_scale, scene_w, scene_h


def _render_director_step(
    scene: Any, window: Any, dims: Tuple[int, int, int, int, int], win_scale: float,
    mouse_win: Tuple[int, int], font: Any, gizmo_font: Any,
    gizmo: SelectionGizmo, scrubber: TimelineScrubber,
    floating_inspector: FloatingInspector, inspector: CursorInspector,
) -> None:
    """Renders scene frame and overlays Visual Director HUD chrome for one tick."""
    win_w, _win_h, canvas_w, canvas_h = dims[0], dims[1], dims[2], dims[3]
    scrubber.update_tick()
    cur_f = scrubber.current_frame
    scrubber.selected_keyframes = scene.layout.get_keyframe_frames(gizmo.selected_name) if gizmo.selected_name else []

    scene.screen.fill(scene.bg_color)
    if hasattr(scene, "layout"):
        scene.layout.clear_registered()
        if scene.layout.has_active_keyframes:
            scene.layout.apply(cur_f)
    hooks = win._resolve_shader_hooks()
    shared_ctx = hooks.get("shared_ctx")
    ctx_mgr = shared_ctx() if callable(shared_ctx) else (hooks.get("lock") or nullcontext())
    with ctx_mgr:
        scene.render_frame(cur_f)
        if getattr(scene, "layout", None) and hasattr(scene.layout, "auto_discover_scene_elements"):
            scene.layout.auto_discover_scene_elements()
        out_surf = scene.get_output_surface() if hasattr(scene, "get_output_surface") else scene.screen
        if getattr(scene, "enable_post_processing", False) and getattr(scene, "post_processor", None) is not None:
            em_surf = scene.get_emissive_surface() if hasattr(scene, "get_emissive_surface") else None
            frame_surf = scene.post_processor.process_surface(
                out_surf, time_sec=cur_f / float(getattr(scene, "fps", 30)), emissive_surface=em_surf
            )
        else:
            frame_surf = out_surf.copy()

    gizmo.draw(frame_surf, scene.layout, font=gizmo_font, current_frame=cur_f, inspector=floating_inspector, shift_pressed=bool(win.window_manager.get_mods() & win.KMOD_SHIFT))
    snapshot = frame_surf.surface.makeImageSnapshot() if hasattr(frame_surf, "surface") else frame_surf.skia_surface.makeImageSnapshot()
    window.canvas.drawImageRect(snapshot, skia.Rect.MakeWH(float(canvas_w), float(canvas_h)), skia.SamplingOptions(skia.FilterMode.kLinear))
    scrubber.draw(window, font=font)
    floating_inspector.sync_with_selection(gizmo.selected_name, scene.layout)
    floating_inspector.draw(window, win_w, canvas_h, font=font, scale=scene.scale, layout=scene.layout, gizmo=gizmo, current_frame=cur_f)
    inspector.draw(
        window, mouse_win, scale=win_scale, camera=getattr(scene, "camera", None),
        is_dirty=scene.layout.dirty, font=font, canvas_size=(canvas_w, canvas_h),
    )
    win.window_manager.present()


def run_director(scene, start_frame: int = 0):
    """Launches the interactive Visual Director layout editor for a GameScene."""
    print(f"{'=' * 70}\nVISUAL DIRECTOR — INTERACTIVE LAYOUT MODE\n{'=' * 70}")
    print("  Space: Play/Pause | Drag: Move/Resize | K: Keyframe | Tab: Inspector | Ctrl+S: Save | Q/Esc: Exit")
    print(f"{'=' * 70}")

    scene._is_edit_mode = True
    if hasattr(scene, "setup"):
        scene.setup()
    if not getattr(scene, "layout", None):
        scene.layout = SceneLayout(scene)

    fps = max(1, getattr(scene, "fps", 30))
    window, win_w, win_h, canvas_w, canvas_h, win_scale, scene_w, scene_h = _init_director_window(scene)
    font = scene.get_font("Inter", 13) if hasattr(scene, "get_font") else get_font("Inter", 13)
    g_sz = max(14, int(round(16 / win_scale)))
    gizmo_font = scene.get_font("Inter", g_sz, bold=True) if hasattr(scene, "get_font") else get_font("Inter", g_sz, bold=True)

    gizmo = SelectionGizmo(scene)
    scrubber = TimelineScrubber(total_frames=_discover_total_frames(scene, fps), fps=scene.fps, milestones=_discover_milestones(scene))
    scrubber.current_frame = min(max(0, start_frame), scrubber.total_frames - 1)
    inspector, floating_inspector = CursorInspector(), FloatingInspector(width=280)
    mgr = win.window_manager
    clock, running = win.FrameClock(), True

    while running:
        mouse_win = mgr.get_mouse_pos()
        mouse_canvas = (int(mouse_win[0] / win_scale), int(mouse_win[1] / win_scale))
        for event in mgr.poll_events():
            if event.type == win.QUIT or (event.type == win.KEYDOWN and not _handle_keydown(event, scene, gizmo, scrubber, floating_inspector, inspector)):
                running = False
            elif event.type != win.KEYDOWN:
                _handle_mouse_event(event, mouse_win, mouse_canvas, (win_w, win_h, canvas_h, scene_w, scene_h), scene, gizmo, scrubber, floating_inspector, inspector)
        _render_director_step(
            scene, window, (win_w, win_h, canvas_w, canvas_h), win_scale,
            mouse_win, font, gizmo_font, gizmo, scrubber, floating_inspector, inspector,
        )
        clock.tick(scene.fps)

    win.quit()
    gc.collect()
    print("[Visual Director] Closed cleanly.")
