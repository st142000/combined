"""Scene graph management, cinematic easing, timing, and coordinate scaling for GameScene."""

from typing import Any, Dict, Optional, Tuple, Union
import skia

from engine.core import Rect
from engine.core.rect import ScreenPoint
from engine.nodes import Node
from engine.scene.timeline import stamp_reveal_start_time

__all__ = ["_SceneTimingMixin"]


class _SceneTimingMixin:
    """Mixin supplying mobject management, easing curves, interpolation, and scaling."""

    def add(self, *objs: Node):
        """Adds one or more MObjects (and nested descendants) to the scene graph."""
        cur_t = getattr(self, "t", None)
        for o in objs:
            if cur_t is not None:
                stamp_reveal_start_time(o, float(cur_t))
            if o not in self.mobjects:
                self.mobjects.append(o)
        return self

    def remove(self, *objs: Node):
        """Removes one or more MObjects from the scene graph."""
        for o in objs:
            if o in self.mobjects:
                self.mobjects.remove(o)
        return self

    def play(
        self,
        *anims: Any,
        start: Optional[Union[float, int]] = None,
        duration: Optional[Union[float, int]] = None,
    ) -> "GameScene":
        """Schedules Animation instances (e.g. Rotate3D, Move3D, OrbitCamera3D) concurrently."""
        self.timeline.play(*anims, start=start, duration=duration)
        return self

    def schedule_animation(
        self,
        anim: Any,
        start: Union[float, int] = 0.0,
        duration: Optional[Union[float, int]] = None,
    ) -> "GameScene":
        """Schedules a single Animation at an explicit start time/frame without advancing cursor."""
        self.timeline.add_animation(anim, start=start, duration=duration, advance_cursor=False)
        return self

    def draw_scene(self, bg_surf: Any = None):
        """Composites optional background and draws all scene mobjects sorted by z-index."""
        if bg_surf is not None:
            if hasattr(bg_surf, "surface"):
                img = bg_surf.surface.makeImageSnapshot()
                paint = skia.Paint()
                if not getattr(bg_surf, "transparent", True):
                    paint.setBlendMode(skia.BlendMode.kSrc)
                self.canvas.drawImage(img, 0.0, 0.0, paint=paint)
            elif isinstance(bg_surf, (tuple, list)):
                self.screen.fill(bg_surf)
            elif hasattr(self.screen, "blit"):
                self.screen.blit(bg_surf, (0, 0))
        for obj in sorted(self.mobjects, key=lambda o: getattr(o, "_z_index", 0)):
            obj.draw(self.screen, self.camera)

    def clear(self):
        """Fills the scene screen surface with the configured background color."""
        self.screen.fill(self.bg_color)

    def clamp(self, v: float, lo: float = 0.0, hi: float = 1.0) -> float:
        """Clamps v into [lo, hi]."""
        return max(lo, min(hi, v))

    def tp(self, f: int, s: int, e: int) -> float:
        """Time Progress: returns normalized [0.0, 1.0] progress for frame f within [s, e]."""
        return self.clamp((f - s) / (e - s)) if e > s else 1.0

    def lerp(self, start: float, end: float, t: float) -> float:
        """Linearly interpolates between start and end with clamped progress t."""
        return start + (end - start) * self.clamp(t)

    def smooth_step(self, t: float) -> float:
        """Hermite smoothstep easing over clamped t in [0, 1]."""
        t = self.clamp(t)
        return t * t * (3 - 2 * t)

    def ease_in_out(self, t: float) -> float:
        """Cubic ease-in-out curve over clamped t in [0, 1]."""
        t = self.clamp(t)
        if t < 0.5:
            return 4 * t * t * t
        return 1 - pow(-2 * t + 2, 3) / 2

    def ease_out3(self, t: float) -> float:
        """Cubic ease-out curve over clamped t in [0, 1]."""
        t = self.clamp(t)
        return 1 - (1 - t) ** 3

    def ease_out5(self, t: float) -> float:
        """Quintic ease-out curve over clamped t in [0, 1]."""
        t = self.clamp(t)
        return 1 - (1 - t) ** 5

    def ease_in2(self, t: float) -> float:
        """Quadratic ease-in curve over clamped t in [0, 1]."""
        t = self.clamp(t)
        return t * t

    def alpha_win(self, f: int, fi: int, fo: int, ri: int = 14, ro: int = 13) -> int:
        """Computes 0..255 envelope alpha over [fi, fo] with ramp-in/out lengths ri, ro."""
        if f < fi or f > fo:
            return 0
        return int(255 * min(self.ease_out3((f - fi) / ri), self.ease_out3((fo - f) / ro)))

    def rc(self, c: tuple) -> tuple:
        """Clamps RGB channel values into integer [0, 255]."""
        return (
            int(self.clamp(c[0], 0, 255)),
            int(self.clamp(c[1], 0, 255)),
            int(self.clamp(c[2], 0, 255)),
        )

    def lerp_col(self, a: tuple, b: tuple, t: float) -> tuple:
        """Linearly interpolates two RGB tuples at progress t."""
        return self.rc((self.lerp(a[0], b[0], t), self.lerp(a[1], b[1], t), self.lerp(a[2], b[2], t)))

    def _apply_easing(self, t: float, ease: str = "out3") -> float:
        """Applies named easing curve to normalized progress t in [0, 1]."""
        t = self.clamp(t)
        curves = {
            "linear": lambda v: v,
            "none": lambda v: v,
            "out3": self.ease_out3,
            "ease_out3": self.ease_out3,
            "cubic_out": self.ease_out3,
            "out5": self.ease_out5,
            "ease_out5": self.ease_out5,
            "quint_out": self.ease_out5,
            "in2": self.ease_in2,
            "ease_in2": self.ease_in2,
            "quad_in": self.ease_in2,
            "in_out": self.ease_in_out,
            "ease_in_out": self.ease_in_out,
            "cubic_in_out": self.ease_in_out,
            "smooth": self.smooth_step,
            "smooth_step": self.smooth_step,
            "io": self.smooth_step,
        }
        fn = curves.get(ease, self.ease_out3)
        return fn(t)

    def _mix_values(self, val_a: Any, val_b: Any, t: float) -> Any:
        """Recursively mixes scalars, tuples/lists, or Rects by normalized factor t."""
        t = self.clamp(t)
        if isinstance(val_a, (int, float)) and isinstance(val_b, (int, float)):
            return val_a + (val_b - val_a) * t
        if isinstance(val_a, (list, tuple)) and isinstance(val_b, (list, tuple)):
            mixed = [self._mix_values(a, b, t) for a, b in zip(val_a, val_b)]
            is_rgba = (
                len(val_a) in (3, 4)
                and len(val_a) == len(val_b)
                and all(isinstance(x, int) and not isinstance(x, bool) and 0 <= x <= 255 for x in val_a)
                and all(isinstance(x, int) and not isinstance(x, bool) and 0 <= x <= 255 for x in val_b)
            )
            if is_rgba:
                mixed = [int(round(self.clamp(m, 0, 255))) for m in mixed]
            return tuple(mixed) if isinstance(val_a, tuple) else mixed
        if isinstance(val_a, Rect) and isinstance(val_b, Rect):
            return Rect(
                val_a.x + (val_b.x - val_a.x) * t,
                val_a.y + (val_b.y - val_a.y) * t,
                val_a.w + (val_b.w - val_a.w) * t,
                val_a.h + (val_b.h - val_a.h) * t,
            )
        return val_b if t >= 0.5 else val_a

    def anim(self, start: int, end: int, ease: str = "out3", f: Optional[int] = None) -> float:
        """Returns 0.0 -> 1.0 easing progression between start and end frames."""
        curr = getattr(self, "f", 0) if f is None else f
        return self._apply_easing(self.tp(curr, start, end), ease)

    def anim_sec(self, start_s: float, end_s: float, ease: str = "out3", t: Optional[float] = None) -> float:
        """Returns 0.0 -> 1.0 easing progression between start_s and end_s in seconds."""
        curr = getattr(self, "t", 0.0) if t is None else t
        p = self.clamp((curr - start_s) / (end_s - start_s)) if end_s > start_s else 1.0
        return self._apply_easing(p, ease)

    def fade(self, start: int, end: int, in_len: int = 15, out_len: int = 15, f: Optional[int] = None) -> float:
        """Smooth fade-in / hold / fade-out window (0.0 to 1.0) across [start, end] frames."""
        curr = getattr(self, "f", 0) if f is None else f
        if curr < start or curr > end:
            return 0.0
        in_p = self.ease_out3(self.clamp((curr - start) / float(in_len))) if in_len > 0 else 1.0
        out_p = self.ease_out3(self.clamp((end - curr) / float(out_len))) if out_len > 0 else 1.0
        return min(in_p, out_p)

    def fade_sec(self, start_s: float, end_s: float, in_s: float = 0.5, out_s: float = 0.5, t: Optional[float] = None) -> float:
        """Smooth fade-in / hold / fade-out window (0.0 to 1.0) across [start_s, end_s] seconds."""
        curr = getattr(self, "t", 0.0) if t is None else t
        if curr < start_s or curr > end_s:
            return 0.0
        in_p = self.ease_out3(self.clamp((curr - start_s) / float(in_s))) if in_s > 0 else 1.0
        out_p = self.ease_out3(self.clamp((end_s - curr) / float(out_s))) if out_s > 0 else 1.0
        return min(in_p, out_p)

    def active(self, start: int, end: int, f: Optional[int] = None) -> bool:
        """Returns True if current frame self.f is within [start, end]."""
        curr = getattr(self, "f", 0) if f is None else f
        return start <= curr <= end

    def active_sec(self, start_s: float, end_s: float, t: Optional[float] = None) -> bool:
        """Returns True if current time self.t is within [start_s, end_s] in seconds."""
        curr = getattr(self, "t", 0.0) if t is None else t
        return start_s <= curr <= end_s

    def interpolate(self, val_a: Any, val_b: Any, start: int, end: int, ease: str = "out3", f: Optional[int] = None) -> Any:
        """Interpolates scalars, (x, y) tuples, or (r, g, b) colors across [start, end] frames."""
        return self._mix_values(val_a, val_b, self.anim(start, end, ease=ease, f=f))

    def interpolate_sec(self, val_a: Any, val_b: Any, start_s: float, end_s: float, ease: str = "out3", t: Optional[float] = None) -> Any:
        """Interpolates scalars, (x, y) tuples, or (r, g, b) colors across [start_s, end_s] seconds."""
        return self._mix_values(val_a, val_b, self.anim_sec(start_s, end_s, ease=ease, t=t))

    def s(self, logical_px: float, min_val: float = 1.0) -> float:
        """Auto-scales a logical 1080p pixel scalar to screen-space pixels."""
        if logical_px == 0:
            return 0.0
        scaled = float(logical_px * self.scale)
        return max(float(min_val), scaled) if logical_px > 0 else scaled

    def sp(self, x: float, y: float) -> Tuple[float, float]:
        """Auto-scales a logical 1080p point (x, y) to screen space with viewport centering."""
        vx, vy = self.viewport_offset
        return (vx + float(x * self.scale), vy + float(y * self.scale))

    def to_screen_point(self, pt: Any) -> Tuple[float, float]:
        """Normalizes a 2D coordinate tuple or ScreenPoint to physical screen pixels."""
        if getattr(pt, "_is_screen_space", False) or isinstance(pt, ScreenPoint):
            return (float(pt[0]), float(pt[1]))
        return self.sp(pt[0], pt[1])

    def srect(self, x: float, y: float, w: float, h: float, min_size: float = 1.0) -> Rect:
        """Creates an auto-scaled screen Rect from logical 1080p coordinates (x, y, w, h)."""
        vx, vy = self.viewport_offset
        sx = vx + float(x * self.scale)
        sy = vy + float(y * self.scale)
        sw = max(float(min_size), float(w * self.scale))
        sh = max(float(min_size), float(h * self.scale))
        return Rect(sx, sy, sw, sh)

    def to_screen_rect(self, rect: Any) -> Rect:
        """Normalizes a Rect or 4-tuple (x, y, w, h) to physical screen space."""
        if isinstance(rect, Rect):
            return rect
        if isinstance(rect, (list, tuple)) and len(rect) == 4:
            return self.srect(rect[0], rect[1], rect[2], rect[3])
        raise TypeError(f"Expected Rect or 4-element (x, y, w, h) tuple/list, got {type(rect)}")

    def enable_micro_motion(
        self,
        preset: str = "cinematic",
        amplitude: float = 0.85,
        pause_gain: float = 0.75,
        orbit_yaw_deg: float = 0.0,
        orbit_pitch_deg: float = 0.0,
        analyzer: Optional[Any] = None,
        particle_field: Optional[Any] = None,
        camera_drift: bool = True,
    ) -> "GameScene":
        """Enables pause-aware particle/timeline micro-motion and optional camera drift."""
        self._micro_motion_analyzer = analyzer
        self._micro_motion_particles = particle_field
        if camera_drift and getattr(self, "camera", None) is not None and hasattr(self.camera, "enable_handheld_drift"):
            kw: Dict[str, Any] = {
                "enabled": True,
                "preset": preset,
                "amplitude": amplitude,
                "pause_gain": pause_gain,
                "timeline": getattr(self, "timeline", None),
            }
            if hasattr(self.camera, "look_at"):
                kw["orbit_yaw_deg"] = orbit_yaw_deg
                kw["orbit_pitch_deg"] = orbit_pitch_deg
            self.camera.enable_handheld_drift(**kw)
        elif not camera_drift and getattr(self, "camera", None) is not None and hasattr(self.camera, "enable_handheld_drift"):
            self.camera.enable_handheld_drift(enabled=False)
        if camera_drift and getattr(self, "tabletop_camera", None) is not None and hasattr(self.tabletop_camera, "enable_handheld_drift"):
            self.tabletop_camera.enable_handheld_drift(
                enabled=True, preset=preset, amplitude=amplitude,
                pause_gain=pause_gain, timeline=getattr(self, "timeline", None),
            )
        return self

    def micro_motion(self, frame: Optional[int] = None) -> Dict[str, Any]:
        """Returns pause/idle/stress micro-motion gains and updates any registered ambient particle field."""
        cur_f = int(getattr(self, "f", 0) or 0) if frame is None else int(frame)
        analyzer = getattr(self, "_micro_motion_analyzer", None)
        state = self.timeline.micro_motion_state(cur_f, analyzer=analyzer)
        pf = getattr(self, "_micro_motion_particles", None)
        if pf is not None and hasattr(pf, "evaluate_at"):
            pf.evaluate_at(state["time_s"], pause_boost=state["pause_envelope"], energy=state["vocal_energy"])
        return state
