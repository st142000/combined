"""
Engine Window & Event Subsystem
100% Permissive Commercial Licensing (GLFW / OpenCV / Skia).
High-performance display, event, mouse, keyboard, and timing subsystems.
"""

import ctypes
import importlib
import sys
from contextlib import nullcontext
from typing import Any, Callable, Dict, Optional, Tuple
import numpy as np

try:
    import glfw
except (ImportError, OSError):
    glfw = None

from engine.core.surface import Surface
from engine.core._window_types import DisplayInfo, Event, FrameClock, PreviewAudio

try:
    import moderngl
except (ImportError, OSError):
    moderngl = None

__all__ = [
    "DisplayInfo", "Event", "FULLSCREEN", "FrameClock", "KEYDOWN", "KEYUP", "KMOD_ALT",
    "KMOD_CTRL", "KMOD_NONE", "KMOD_SHIFT", "K_0", "K_1", "K_2", "K_3", "K_4", "K_5",
    "K_6", "K_7", "K_8", "K_9", "K_BACKSPACE", "K_DOWN", "K_END", "K_ESCAPE", "K_F1",
    "K_F2", "K_F3", "K_F4", "K_F5", "K_F6", "K_F7", "K_F8", "K_F9", "K_F10", "K_F11",
    "K_F12", "K_HOME", "K_KP0", "K_KP1", "K_KP2", "K_KP3", "K_KP4", "K_KP5", "K_KP6",
    "K_KP7", "K_KP8", "K_KP9", "K_LEFT", "K_LEFTBRACKET", "K_PAGEDOWN", "K_PAGEUP",
    "K_RETURN", "K_RIGHT", "K_RIGHTBRACKET", "K_SPACE", "K_TAB", "K_UP", "K_a", "K_b",
    "K_c", "K_d", "K_e", "K_f", "K_g", "K_h", "K_i", "K_j", "K_k", "K_l", "K_m",
    "K_n", "K_o", "K_p", "K_q", "K_r", "K_s", "K_t", "K_u", "K_v", "K_w", "K_x",
    "K_y", "K_z", "MOUSEBUTTONDOWN", "MOUSEBUTTONUP", "MOUSEMOTION", "MOUSEWHEEL",
    "NOFRAME", "PreviewAudio", "QUIT", "RESIZABLE", "VIDEORESIZE", "WINDOWFOCUSGAINED",
    "WINDOWFOCUSLOST", "WindowManager", "audio_preview", "get_window_manager", "quit",
    "register_shader_hooks", "window_manager",
]

QUIT, KEYDOWN, KEYUP = 256, 768, 769
MOUSEMOTION, MOUSEBUTTONDOWN, MOUSEBUTTONUP, MOUSEWHEEL = 1024, 1025, 1026, 1027
VIDEORESIZE, WINDOWFOCUSGAINED, WINDOWFOCUSLOST = 16, 32, 33
RESIZABLE, FULLSCREEN, NOFRAME = 16, 2147483648, 32
KMOD_NONE, KMOD_SHIFT, KMOD_CTRL, KMOD_ALT = 0, 1, 64, 256
K_BACKSPACE, K_TAB, K_RETURN, K_ESCAPE, K_SPACE, K_LEFTBRACKET, K_RIGHTBRACKET = 8, 9, 13, 27, 32, 91, 93
K_a, K_b, K_c, K_d, K_e, K_f, K_g, K_h, K_i, K_j, K_k, K_l, K_m = range(ord("a"), ord("n"))
K_n, K_o, K_p, K_q, K_r, K_s, K_t, K_u, K_v, K_w, K_x, K_y, K_z = range(ord("n"), ord("z") + 1)
K_0, K_1, K_2, K_3, K_4, K_5, K_6, K_7, K_8, K_9 = range(ord("0"), ord("9") + 1)
K_KP0, K_KP1, K_KP2, K_KP3, K_KP4, K_KP5, K_KP6, K_KP7, K_KP8, K_KP9 = range(1073741912, 1073741922)
K_UP, K_DOWN, K_RIGHT, K_LEFT = 1073741906, 1073741905, 1073741903, 1073741904
K_HOME, K_END, K_PAGEUP, K_PAGEDOWN = 1073741898, 1073741901, 1073741899, 1073741902
K_F1, K_F2, K_F3, K_F4, K_F5, K_F6, K_F7, K_F8, K_F9, K_F10, K_F11, K_F12 = range(1073741882, 1073741894)

_GLFW_KEY_MAP: Dict[int, int] = {}
if glfw is not None:
    _GLFW_KEY_MAP.update({
        glfw.KEY_SPACE: K_SPACE, glfw.KEY_ESCAPE: K_ESCAPE, glfw.KEY_ENTER: K_RETURN,
        glfw.KEY_TAB: K_TAB, glfw.KEY_BACKSPACE: K_BACKSPACE, glfw.KEY_LEFT: K_LEFT,
        glfw.KEY_RIGHT: K_RIGHT, glfw.KEY_UP: K_UP, glfw.KEY_DOWN: K_DOWN,
        glfw.KEY_HOME: K_HOME, glfw.KEY_END: K_END, glfw.KEY_PAGE_UP: K_PAGEUP,
        glfw.KEY_PAGE_DOWN: K_PAGEDOWN, glfw.KEY_LEFT_BRACKET: K_LEFTBRACKET,
        glfw.KEY_RIGHT_BRACKET: K_RIGHTBRACKET, glfw.KEY_F1: K_F1, glfw.KEY_F2: K_F2,
        glfw.KEY_F3: K_F3, glfw.KEY_F4: K_F4, glfw.KEY_F5: K_F5, glfw.KEY_F6: K_F6,
        glfw.KEY_F7: K_F7, glfw.KEY_F8: K_F8, glfw.KEY_F9: K_F9, glfw.KEY_F10: K_F10,
        glfw.KEY_F11: K_F11, glfw.KEY_F12: K_F12,
    })
    for _i in range(26):
        _GLFW_KEY_MAP[glfw.KEY_A + _i] = ord("a") + _i
    for _i in range(10):
        _GLFW_KEY_MAP[glfw.KEY_0 + _i] = ord("0") + _i
        _GLFW_KEY_MAP[glfw.KEY_KP_0 + _i] = K_KP0 + _i

_GL_SAFE_ERRS = (RuntimeError, OSError, AttributeError, ValueError, TypeError)
_SHADER_HOOKS: Dict[str, Any] = {
    "lock": None,
    "set_sharing": None,
    "make_current": None,
    "release_shared": None,
    "shared_ctx": None,
    "thread_safe": None,
}


def register_shader_hooks(
    lock: Any,
    set_sharing: Callable[[bool], None],
    make_current: Callable[[], None],
    shared_ctx: Optional[Callable[[], Any]] = None,
    thread_safe: Optional[Callable[[], bool]] = None,
    release_shared: Optional[Callable[[], Any]] = None,
) -> None:
    """Register shared OpenGL context hooks from ``engine.shaders`` without static cycle."""
    _SHADER_HOOKS["lock"] = lock
    _SHADER_HOOKS["set_sharing"] = set_sharing
    _SHADER_HOOKS["make_current"] = make_current
    _SHADER_HOOKS["release_shared"] = release_shared
    _SHADER_HOOKS["shared_ctx"] = shared_ctx
    _SHADER_HOOKS["thread_safe"] = thread_safe


def _resolve_shader_hooks() -> Dict[str, Any]:
    """Lazily populate shader context hooks if ``engine.shaders`` is loaded at runtime."""
    if _SHADER_HOOKS["lock"] is None:
        try:
            shaders_mod = importlib.import_module("engine.shaders")
            pp_mod = importlib.import_module("engine.shaders.postprocessing")
            _SHADER_HOOKS["lock"] = getattr(shaders_mod, "_GL_CONTEXT_LOCK", None)
            _SHADER_HOOKS["make_current"] = getattr(shaders_mod, "make_shared_context_current", None)
            _SHADER_HOOKS["release_shared"] = getattr(shaders_mod, "release_shared_context", None)
            _SHADER_HOOKS["shared_ctx"] = getattr(shaders_mod, "shared_gl_context", None)
            _SHADER_HOOKS["set_sharing"] = getattr(pp_mod, "set_window_gl_sharing", None)
            pp_ctx = importlib.import_module("engine.shaders._pp_context")
            _SHADER_HOOKS["thread_safe"] = getattr(pp_ctx, "is_shared_gl_thread_safe", None)
        except (ImportError, OSError, RuntimeError, AttributeError):
            pass
    return _SHADER_HOOKS


class WindowManager:
    """Native GLFW + ModernGL window lifecycle, input polling, and GPU presentation controller."""

    def __init__(self):
        """Initialize disconnected window state and GL resource handles."""
        self.window = None
        self.title = "Scene Preview"
        self.width, self.height = 1280, 720
        self.screen_surface: Optional[Surface] = None
        self.event_queue = []
        self.mouse_pos = (0, 0)
        self.mouse_buttons = [False, False, False]
        self.pressed_keys: Dict[int, bool] = {}
        self.current_mods = 0
        self.gl_ctx = self.gl_prog = self.gl_vbo = self.gl_vao = self.gl_texture = None
        self.initialized = False

    def init(self) -> bool:
        """Initialize GLFW and Windows high-precision timers when available."""
        if self.initialized:
            return True
        if glfw is None:
            return False
        if sys.platform == "win32" and hasattr(ctypes, "windll"):
            try:
                ctypes.windll.shcore.SetProcessDpiAwareness(2)
                ctypes.windll.winmm.timeBeginPeriod(1)
            except (OSError, AttributeError):
                pass
        if not glfw.init():
            return False
        self.initialized = True
        return True

    def _release_shared_gl(self) -> None:
        """Unbind the shared offscreen GL context on this thread before binding GLFW GLX."""
        release_shared = _resolve_shader_hooks().get("release_shared")
        if callable(release_shared):
            try:
                release_shared()
            except _GL_SAFE_ERRS:
                pass

    def _release_gl_resources(self) -> None:
        """Release ModernGL window buffers, shaders, textures, and pixel readback caches."""
        self._release_shared_gl()
        if self.window is not None and glfw is not None:
            try:
                glfw.make_context_current(self.window)
            except _GL_SAFE_ERRS:
                pass
        for attr in ("gl_vao", "gl_vbo", "gl_prog", "gl_texture", "_gl_video_tex", "_gl_ui_tex", "gl_ctx"):
            obj = getattr(self, attr, None)
            if obj is not None:
                try:
                    obj.release()
                except _GL_SAFE_ERRS:
                    pass
                setattr(self, attr, None)
        self._pixel_buffer = self._video_pixel_buffer = self._ui_pixel_buffer = None
        self._restore_shared_gl()

    def quit(self):
        """Destroy the native GLFW window and terminate GLFW state."""
        if sys.platform == "win32" and hasattr(ctypes, "windll"):
            try:
                ctypes.windll.winmm.timeEndPeriod(1)
            except (OSError, AttributeError):
                pass
        lock = _resolve_shader_hooks().get("lock") or nullcontext()
        with lock:
            if glfw is not None:
                if self.window:
                    self._release_gl_resources()
                    glfw.destroy_window(self.window)
                    self.window = None
                if self.initialized:
                    glfw.terminate()
                    self.initialized = False
            hooks = _resolve_shader_hooks()
            set_sharing = hooks.get("set_sharing")
            if callable(set_sharing):
                try:
                    set_sharing(False)
                except _GL_SAFE_ERRS:
                    pass
            make_curr = hooks.get("make_current")
            if callable(make_curr):
                try:
                    make_curr()
                except _GL_SAFE_ERRS:
                    pass

    def set_title(self, title: str) -> None:
        """Update the window title bar text."""
        self.title = title
        if self.window and glfw is not None:
            glfw.set_window_title(self.window, title)

    def get_display_info(self) -> DisplayInfo:
        """Query primary monitor dimensions."""
        if not self.init() or glfw is None:
            return DisplayInfo(1920, 1080)
        mon = glfw.get_primary_monitor()
        if mon:
            vm = glfw.get_video_mode(mon)
            return DisplayInfo(vm.size.width, vm.size.height)
        return DisplayInfo(1920, 1080)

    def poll_events(self) -> list:
        """Poll GLFW and drain all queued input events."""
        if glfw is not None:
            glfw.poll_events()
        events = list(self.event_queue)
        self.event_queue.clear()
        return events

    def get_mouse_pos(self) -> Tuple[int, int]:
        """Return current cursor coordinates ``(x, y)``."""
        return self.mouse_pos

    def get_mods(self) -> int:
        """Return active keyboard modifier bitmask."""
        return self.current_mods

    def set_cursor_visible(self, visible: bool) -> None:
        """Show or hide the OS mouse cursor inside the active window."""
        if self.window and glfw is not None:
            mode = glfw.CURSOR_NORMAL if visible else glfw.CURSOR_HIDDEN
            glfw.set_input_mode(self.window, glfw.CURSOR, mode)

    def get_surface(self) -> Optional[Surface]:
        """Return the active display ``Surface``, if initialized."""
        return self.screen_surface

    def open(self, size: Tuple[int, int], resizable: bool = True, fullscreen: bool = False) -> Surface:
        """Create the native window, initialize its GL context, and bind input callbacks."""
        if glfw is None or not self.init():
            raise RuntimeError("Interactive window preview requires glfw to be installed.")
        w, h = max(1, int(size[0])), max(1, int(size[1]))
        self.width, self.height = w, h
        lock = _resolve_shader_hooks().get("lock") or nullcontext()
        with lock:
            set_sharing = _resolve_shader_hooks().get("set_sharing")
            if callable(set_sharing):
                try:
                    set_sharing(True)
                except _GL_SAFE_ERRS:
                    pass
            # Unbind any active EGL/WGL offscreen context before GLFW calls glXMakeCurrent on this thread.
            self._release_shared_gl()
            try:
                glfw.default_window_hints()
                glfw.window_hint(glfw.CONTEXT_VERSION_MAJOR, 3)
                glfw.window_hint(glfw.CONTEXT_VERSION_MINOR, 3)
                glfw.window_hint(glfw.OPENGL_PROFILE, glfw.OPENGL_CORE_PROFILE)
                if sys.platform == "darwin":
                    glfw.window_hint(glfw.OPENGL_FORWARD_COMPAT, glfw.TRUE)
                glfw.window_hint(glfw.VISIBLE, False)
                glfw.window_hint(glfw.RESIZABLE, bool(resizable))
                glfw.window_hint(glfw.SRGB_CAPABLE, False)
                monitor = glfw.get_primary_monitor() if fullscreen else None
                if self.window is not None:
                    self._release_gl_resources()
                    glfw.destroy_window(self.window)
                    self.window = None
                self.window = glfw.create_window(w, h, self.title, monitor, None)
                if not self.window:
                    raise RuntimeError("Failed to create GLFW native window.")
                glfw.make_context_current(self.window)
                try:
                    glfw.swap_interval(1)
                    self._init_gl(w, h)
                finally:
                    self._restore_shared_gl()
            except Exception:
                if callable(set_sharing):
                    try:
                        set_sharing(False)
                    except _GL_SAFE_ERRS:
                        pass
                raise
        glfw.set_window_close_callback(self.window, self._on_close)
        glfw.set_window_size_callback(self.window, self._on_resize)
        glfw.set_cursor_pos_callback(self.window, self._on_cursor_pos)
        glfw.set_mouse_button_callback(self.window, self._on_mouse_button)
        glfw.set_scroll_callback(self.window, self._on_scroll)
        glfw.set_key_callback(self.window, self._on_key)
        glfw.show_window(self.window)
        self.screen_surface = Surface(w, h, transparent=False)
        return self.screen_surface

    def _init_gl(self, w: int, h: int):
        """Compile fullscreen quad shader program and initial window texture."""
        if moderngl is None:
            raise RuntimeError("Interactive window presentation requires moderngl.")
        self.gl_ctx = moderngl.create_context()
        self.gl_prog = self.gl_ctx.program(
            vertex_shader="#version 330\nin vec2 in_vert;in vec2 in_uv;out vec2 uv;void main(){gl_Position=vec4(in_vert,0.0,1.0);uv=in_uv;}",
            fragment_shader="#version 330\nuniform sampler2D tex;in vec2 uv;out vec4 f_color;void main(){f_color=texture(tex,uv);}",
        )
        quad = np.array([-1.0, -1.0, 0.0, 1.0, 1.0, -1.0, 1.0, 1.0, -1.0, 1.0, 0.0, 0.0, 1.0, 1.0, 1.0, 0.0], dtype="f4")
        self.gl_vbo = self.gl_ctx.buffer(quad.tobytes())
        self.gl_vao = self.gl_ctx.vertex_array(self.gl_prog, [(self.gl_vbo, "2f 2f", "in_vert", "in_uv")])
        if "tex" in self.gl_prog:
            self.gl_prog["tex"].value = 0
        self.gl_texture = self.gl_ctx.texture((w, h), 4)
        self.gl_texture.filter = (moderngl.LINEAR, moderngl.LINEAR)

    def _on_close(self, win):
        """Queue QUIT event when native window closes."""
        del win
        self.event_queue.append(Event(QUIT))

    def _on_resize(self, win, w, h):
        """Resize viewport and backing surface on window resize events."""
        del win
        self.width, self.height = max(1, w), max(1, h)
        if self.gl_ctx and self.window:
            lock = _resolve_shader_hooks().get("lock") or nullcontext()
            with lock:
                self._release_shared_gl()
                glfw.make_context_current(self.window)
                try:
                    fb_w, fb_h = glfw.get_framebuffer_size(self.window)
                    self.gl_ctx.viewport = (0, 0, fb_w, fb_h)
                finally:
                    self._restore_shared_gl()
        if self.screen_surface is None or self.screen_surface.get_size() != (self.width, self.height):
            self.screen_surface = Surface(self.width, self.height, transparent=False)
        self.event_queue.append(Event(VIDEORESIZE, size=(self.width, self.height), w=self.width, h=self.height))

    def _on_cursor_pos(self, win, x, y):
        """Update cursor position and queue MOUSEMOTION event."""
        del win
        old_x, old_y = self.mouse_pos
        nx, ny = int(x), int(y)
        rel = (nx - old_x, ny - old_y)
        self.mouse_pos = (nx, ny)
        buttons = (self.mouse_buttons[0], self.mouse_buttons[1], self.mouse_buttons[2])
        self.event_queue.append(Event(MOUSEMOTION, pos=self.mouse_pos, rel=rel, buttons=buttons))

    def _on_mouse_button(self, win, button, action, mods):
        """Update button state, sync active modifiers, and queue mouse click events."""
        del win
        mod_mask = (
            (KMOD_SHIFT if (mods & glfw.MOD_SHIFT) else 0)
            | (KMOD_CTRL if (mods & glfw.MOD_CONTROL) else 0)
            | (KMOD_ALT if (mods & glfw.MOD_ALT) else 0)
        )
        self.current_mods = mod_mask
        btn_idx = {glfw.MOUSE_BUTTON_LEFT: 1, glfw.MOUSE_BUTTON_RIGHT: 3, glfw.MOUSE_BUTTON_MIDDLE: 2}.get(button, 1)
        if btn_idx in (1, 2, 3):
            self.mouse_buttons[btn_idx - 1] = action == glfw.PRESS
        self.event_queue.append(
            Event(
                MOUSEBUTTONDOWN if action == glfw.PRESS else MOUSEBUTTONUP,
                pos=self.mouse_pos,
                button=btn_idx,
                mod=mod_mask,
            )
        )

    def _on_scroll(self, win, xoff, yoff):
        """Queue MOUSEWHEEL event with active modifier mask and precision trackpad deltas."""
        del win
        sx = float(xoff)
        sy = float(yoff)
        self.event_queue.append(
            Event(
                MOUSEWHEEL,
                x=int(sx) if sx.is_integer() else sx,
                y=int(sy) if sy.is_integer() else sy,
                pos=self.mouse_pos,
                mod=self.current_mods,
            )
        )

    def _on_key(self, win, key_code, scancode, action, mods):
        """Translate GLFW key/modifier codes into engine keyboard events."""
        del win, scancode
        k = _GLFW_KEY_MAP.get(key_code, key_code)
        mod_mask = (
            (KMOD_SHIFT if (mods & glfw.MOD_SHIFT) else 0)
            | (KMOD_CTRL if (mods & glfw.MOD_CONTROL) else 0)
            | (KMOD_ALT if (mods & glfw.MOD_ALT) else 0)
        )
        is_down = action != glfw.RELEASE
        if key_code in (glfw.KEY_LEFT_SHIFT, glfw.KEY_RIGHT_SHIFT):
            mod_mask = (mod_mask | KMOD_SHIFT) if is_down else (mod_mask & ~KMOD_SHIFT)
        elif key_code in (glfw.KEY_LEFT_CONTROL, glfw.KEY_RIGHT_CONTROL):
            mod_mask = (mod_mask | KMOD_CTRL) if is_down else (mod_mask & ~KMOD_CTRL)
        elif key_code in (glfw.KEY_LEFT_ALT, glfw.KEY_RIGHT_ALT):
            mod_mask = (mod_mask | KMOD_ALT) if is_down else (mod_mask & ~KMOD_ALT)
        self.current_mods = mod_mask
        if action in (glfw.PRESS, glfw.REPEAT):
            self.pressed_keys[k] = True
            self.event_queue.append(Event(KEYDOWN, key=k, mod=mod_mask, unicode=chr(k) if 32 <= k <= 126 else ""))
        elif action == glfw.RELEASE:
            self.pressed_keys[k] = False
            self.event_queue.append(Event(KEYUP, key=k, mod=mod_mask))

    def _upload_target_texture(self, tex_attr: str, buf_attr: str, target: Any, linear: bool):
        """Allocate or resize a ModernGL texture and upload RGBA pixel data from ``target``."""
        # Use physical pixel dimensions for FrameSnapshot proxies whose get_size() reports logical resolution.
        if hasattr(target, "image") and hasattr(target, "width") and hasattr(target, "height"):
            w, h = max(1, int(target.width)), max(1, int(target.height))
        else:
            w, h = target.get_size()
        tex = getattr(self, tex_attr, None)
        if tex is None or tex.size != (w, h):
            if tex is not None:
                try:
                    tex.release()
                except _GL_SAFE_ERRS:
                    pass
            tex = self.gl_ctx.texture((w, h), 4)
            setattr(self, tex_attr, tex)
        tex.filter = (moderngl.LINEAR, moderngl.LINEAR) if linear else (moderngl.NEAREST, moderngl.NEAREST)
        expected = w * h * 4
        buf = getattr(self, buf_attr, None)
        if buf is None or len(buf) != expected:
            buf = bytearray(expected)
            setattr(self, buf_attr, buf)
        if hasattr(target, "read_pixels") and target.read_pixels(buf, "RGBA"):
            tex.write(buf)
        elif hasattr(target, "to_bytes"):
            try:
                tex.write(target.to_bytes("RGBA", dst_buffer=buf))
            except TypeError:
                tex.write(target.to_bytes("RGBA"))
        return tex

    def _restore_shared_gl(self) -> None:
        """Unbind GLFW window context so any worker thread can cleanly acquire the shared GL context."""
        if glfw is not None and self.window is not None:
            try:
                glfw.make_context_current(None)
            except _GL_SAFE_ERRS:
                pass

    def present(self, surface: Optional[Surface] = None) -> None:
        """Upload ``surface`` to the GPU texture and swap GLFW buffers."""
        target = surface or self.screen_surface
        if not self.window or not target or not self.gl_ctx:
            return
        lock = _resolve_shader_hooks().get("lock") or nullcontext()
        with lock:
            self._release_shared_gl()
            glfw.make_context_current(self.window)
            try:
                self.gl_ctx.screen.use()
                fb_w, fb_h = glfw.get_framebuffer_size(self.window)
                self.gl_ctx.viewport = (0, 0, fb_w, fb_h)
                tex = self._upload_target_texture("gl_texture", "_pixel_buffer", target, linear=True)
                tex.use(0)
                self.gl_ctx.clear(0.0, 0.0, 0.0, 1.0)
                self.gl_vao.render(moderngl.TRIANGLE_STRIP)
                glfw.swap_buffers(self.window)
            finally:
                self._restore_shared_gl()

    def present_preview(
        self,
        video_target: Any,
        ui_target: Optional[Any] = None,
        letterbox: Optional[Tuple[int, int, int, int]] = None,
        bg_color: Tuple[int, int, int] = (8, 10, 16),
    ):
        """Composite hardware-scaled video snapshot and UI overlay into the preview window."""
        if not self.window or not video_target or not self.gl_ctx:
            return
        lock = _resolve_shader_hooks().get("lock") or nullcontext()
        with lock:
            self._release_shared_gl()
            glfw.make_context_current(self.window)
            try:
                self.gl_ctx.screen.use()
                fb_w, fb_h = glfw.get_framebuffer_size(self.window)
                sx, sy = fb_w / float(max(1, self.width)), fb_h / float(max(1, self.height))
                self.gl_ctx.viewport = (0, 0, fb_w, fb_h)
                self.gl_ctx.clear(bg_color[0] / 255.0, bg_color[1] / 255.0, bg_color[2] / 255.0, 1.0)

                vid_tex = self._upload_target_texture("_gl_video_tex", "_video_pixel_buffer", video_target, linear=True)
                if letterbox:
                    lx, ly, lw, lh = letterbox
                    gl_rect = (int(round(lx * sx)), int(round((self.height - (ly + lh)) * sy)), max(1, int(round(lw * sx))), max(1, int(round(lh * sy))))
                else:
                    gl_rect = (0, 0, fb_w, fb_h)
                self.gl_ctx.viewport = gl_rect
                self.gl_ctx.disable(moderngl.BLEND)
                vid_tex.use(0)
                self.gl_vao.render(moderngl.TRIANGLE_STRIP)

                if ui_target is not None:
                    ui_linear = (fb_w != self.width) or (fb_h != self.height)
                    ui_tex = self._upload_target_texture("_gl_ui_tex", "_ui_pixel_buffer", ui_target, linear=ui_linear)
                    self.gl_ctx.viewport = (0, 0, fb_w, fb_h)
                    self.gl_ctx.enable(moderngl.BLEND)
                    # Skia surfaces provide premultiplied RGBA pixels; use ONE for source RGB to avoid dark halos.
                    self.gl_ctx.blend_func = (moderngl.ONE, moderngl.ONE_MINUS_SRC_ALPHA)
                    ui_tex.use(0)
                    self.gl_vao.render(moderngl.TRIANGLE_STRIP)
                    self.gl_ctx.disable(moderngl.BLEND)

                glfw.swap_buffers(self.window)
            finally:
                self._restore_shared_gl()


window_manager = WindowManager()
audio_preview = PreviewAudio()


def get_window_manager() -> WindowManager:
    """Return the singleton interactive ``WindowManager`` instance."""
    return window_manager


def quit():
    """Shut down the active window manager."""
    window_manager.quit()
