"""
engine/scene/transitions.py
Cinematic Multi-Scene Transitions Subsystem.

Provides broadcast-grade transitions between scenes for multi-scene video projects:
- CrossDissolveTransition: Equal-energy optical luminance crossfade
- WhipPanTransition: High-velocity swish pan with directional motion blur
- ZoomCutTransition: Dramatic camera plunge/pull-back portal cut with optical flare
- DipToColorTransition: Dip to archival black, editorial dark, or flash white
- SlideTransition: Physical card/document push wipe with edge drop shadow
- GlitchCutTransition: Forensic documentary scanline strobe cut
"""

import math
from typing import Optional, Tuple, Dict, Any, Union
import skia

__all__ = [
    "Transition",
    "CrossDissolveTransition",
    "WhipPanTransition",
    "ZoomCutTransition",
    "DipToColorTransition",
    "SlideTransition",
    "GlitchCutTransition",
    "resolve_transition",
]


def _smoothstep(edge0: float, edge1: float, x: float) -> float:
    """Computes Hermite smoothstep interpolation across [edge0, edge1]."""
    t = max(0.0, min(1.0, (x - edge0) / max(1e-6, edge1 - edge0)))
    return t * t * (3.0 - 2.0 * t)


def _ease_cubic(p: float) -> float:
    """Applies symmetric cubic ease-in-out curve."""
    if p < 0.5:
        return 4.0 * p * p * p
    f = 2.0 * p - 2.0
    return 0.5 * f * f * f + 1.0


_EASE_FUNCS = {
    "linear": lambda p: p,
    "smoothstep": lambda p: p * p * (3.0 - 2.0 * p),
    "quintic": lambda p: p * p * p * (p * (p * 6.0 - 15.0) + 10.0),
    "sine": lambda p: math.sin(p * math.pi * 0.5),
}


def _ease(p: float, method: str = "cubic") -> float:
    """Applies easing curve to normalized progress [0.0 - 1.0]."""
    p = max(0.0, min(1.0, float(p)))
    fn = _EASE_FUNCS.get(method)
    return fn(p) if fn is not None else _ease_cubic(p)


class Transition:
    """Base class for all multi-scene cinematic transitions."""

    default_event_type: str = "camera_transition"
    default_sfx_cue: str = "whoosh_soft"

    def __init__(self, duration_frames: int = 15, easing: str = "cubic"):
        """Initializes transition duration and easing curve name."""
        self.duration_frames = max(1, int(duration_frames))
        self.easing = easing

    def to_cue_dict(self, start_frame: int, fps: int = 30, label: str = "") -> Dict[str, Any]:
        """Returns canonical CueSheet payload dict describing this transition event."""
        return {
            "frame": max(0, int(start_frame)),
            "time_s": round(max(0, int(start_frame)) / float(max(1, fps)), 4),
            "event_type": self.default_event_type,
            "cue": self.default_sfx_cue,
            "source": type(self).__name__,
            "label": label or type(self).__name__,
            "duration_frames": self.duration_frames,
        }

    def log_to_timeline(self, timeline: Any, frame_or_time: Union[float, int], label: str = "") -> Any:
        """Logs this transition onto a ``SceneTimeline`` cue sheet."""
        if timeline is not None and hasattr(timeline, "log_transition"):
            return timeline.log_transition(self, frame_or_time, duration=self.duration_frames, label=label)
        return None

    def compute_progress(self, frame_in_trans: int) -> float:
        """Returns normalized, eased progress [0.0 - 1.0]."""
        raw_p = max(0.0, min(1.0, float(frame_in_trans) / max(1, self.duration_frames - 1)))
        return _ease(raw_p, self.easing)

    def render(
        self,
        canvas: skia.Canvas,
        img_a: skia.Image,
        img_b: skia.Image,
        progress: float,
        width: float,
        height: float,
    ) -> None:
        """
        Renders the transition composite onto target Skia canvas.

        Parameters
        ----------
        canvas : skia.Canvas
            Destination drawing canvas.
        img_a : skia.Image
            Snapshot image of the outgoing scene.
        img_b : skia.Image
            Snapshot image of the incoming scene.
        progress : float
            Normalized transition progress [0.0 - 1.0].
        width, height : float
            Target canvas dimensions.
        """
        raise NotImplementedError


# ─────────────────────────────────────────────────────────────────────────────
# 1. CROSS-DISSOLVE (EQUAL-ENERGY OPTICAL BLEND)
# ─────────────────────────────────────────────────────────────────────────────

class CrossDissolveTransition(Transition):
    """
    Equal-energy optical crossfade.
    Uses sine/cosine luminance weighting to prevent the muddy midpoint dip
    characteristic of naive linear opacity blends.
    """

    default_event_type: str = "transition_fade"
    default_sfx_cue: str = "whoosh_soft"

    def __init__(self, duration_frames: int = 15, equal_energy: bool = True, easing: str = "smoothstep"):
        """Initializes cross-dissolve blend parameters."""
        super().__init__(duration_frames=duration_frames, easing=easing)
        self.equal_energy = equal_energy

    def render(self, canvas: skia.Canvas, img_a: skia.Image, img_b: skia.Image, progress: float, width: float, height: float):
        """Renders equal-energy or linear cross-dissolve between scene snapshots."""
        p = max(0.0, min(1.0, float(progress)))

        if self.equal_energy:
            # Sqrt / Sine-Cosine equal energy law
            alpha_a = math.cos(p * math.pi * 0.5)
            alpha_b = math.sin(p * math.pi * 0.5)
        else:
            alpha_a = 1.0 - p
            alpha_b = p

        # 1. Draw outgoing Scene A
        if alpha_a > 0.005:
            paint_a = skia.Paint(Alphaf=alpha_a)
            canvas.drawImage(img_a, 0, 0, paint=paint_a)

        # 2. Blend incoming Scene B over it
        if alpha_b > 0.005:
            paint_b = skia.Paint(Alphaf=alpha_b)
            canvas.drawImage(img_b, 0, 0, paint=paint_b)


# ─────────────────────────────────────────────────────────────────────────────
# 2. WHIP PAN / SWISH BLUR TRANSITION
# ─────────────────────────────────────────────────────────────────────────────

class WhipPanTransition(Transition):
    """
    Signature Vox / Hollywood high-velocity whip-pan transition.
    The outgoing scene rapidly sweeps off-screen while the incoming scene
    sweeps in from the opposite side, accompanied by velocity-dependent
    directional motion blur along the axis of travel.
    """

    default_event_type: str = "transition_whip"
    default_sfx_cue: str = "whoosh_soft"

    def __init__(
        self,
        duration_frames: int = 14,
        direction: str = "left",
        motion_blur: bool = True,
        max_blur_sigma: float = 24.0,
        easing: str = "cubic",
    ):
        """Initializes directional whip-pan transition parameters."""
        super().__init__(duration_frames=duration_frames, easing=easing)
        self.direction = direction.lower()
        self.motion_blur = motion_blur
        self.max_blur_sigma = float(max_blur_sigma)

    def render(self, canvas: skia.Canvas, img_a: skia.Image, img_b: skia.Image, progress: float, width: float, height: float):
        """Renders high-velocity directional whip-pan with axis motion blur."""
        p = max(0.0, min(1.0, float(progress)))

        # Compute directional velocity for motion blur (peaks at p=0.5)
        blur_sigma = self.max_blur_sigma * math.sin(p * math.pi) if self.motion_blur else 0.0

        blur_filter = None
        if blur_sigma > 1.0:
            if self.direction in ("left", "right"):
                blur_filter = skia.ImageFilters.Blur(blur_sigma, 0.0)
            else:
                blur_filter = skia.ImageFilters.Blur(0.0, blur_sigma)

        paint = skia.Paint(ImageFilter=blur_filter) if blur_filter else skia.Paint()

        # Compute translation offsets
        if self.direction == "left":
            xa = -width * p
            xb = width * (1.0 - p)
            ya = yb = 0.0
        elif self.direction == "right":
            xa = width * p
            xb = -width * (1.0 - p)
            ya = yb = 0.0
        elif self.direction == "up":
            ya = -height * p
            yb = height * (1.0 - p)
            xa = xb = 0.0
        else:  # "down"
            ya = height * p
            yb = -height * (1.0 - p)
            xa = xb = 0.0

        # Draw Scene A
        if p < 0.999:
            canvas.save()
            canvas.translate(xa, ya)
            canvas.drawImage(img_a, 0, 0, paint=paint)
            canvas.restore()

        # Draw Scene B
        if p > 0.001:
            canvas.save()
            canvas.translate(xb, yb)
            canvas.drawImage(img_b, 0, 0, paint=paint)
            canvas.restore()


# ─────────────────────────────────────────────────────────────────────────────
# 3. ZOOM-THROUGH / PORTAL CUT
# ─────────────────────────────────────────────────────────────────────────────

class ZoomCutTransition(Transition):
    """
    Dramatic camera plunge/pull-back portal cut.
    Scene A plunges forward into the screen center; Scene B starts zoomed in
    and decelerates into wide framing, with an optional optical exposure flash.
    """

    default_event_type: str = "transition_zoom"
    default_sfx_cue: str = "logo_land"

    def __init__(
        self,
        duration_frames: int = 16,
        mode: str = "plunge",  # "plunge" (push in) or "pull" (zoom out)
        max_scale: float = 2.4,
        flash: bool = True,
        flash_color: Tuple[int, int, int] = (255, 255, 255),
        easing: str = "cubic",
    ):
        """Initializes camera zoom-cut portal transition parameters."""
        super().__init__(duration_frames=duration_frames, easing=easing)
        self.mode = mode.lower()
        self.max_scale = float(max_scale)
        self.flash = flash
        self.flash_color = flash_color

    def render(self, canvas: skia.Canvas, img_a: skia.Image, img_b: skia.Image, progress: float, width: float, height: float):
        """Renders zoom-through plunge or pull-back portal transition."""
        p = max(0.0, min(1.0, float(progress)))
        cx, cy = width * 0.5, height * 0.5

        if self.mode == "plunge":
            scale_a = 1.0 + (self.max_scale - 1.0) * p
            scale_b = 0.5 + 0.5 * p
        else:  # "pull"
            scale_a = 1.0 - 0.5 * p
            scale_b = self.max_scale - (self.max_scale - 1.0) * p

        # Alpha crossfade
        alpha_a = max(0.0, min(1.0, (1.0 - p) * 1.6))
        alpha_b = max(0.0, min(1.0, (p - 0.2) * 1.6))

        # Draw Scene A
        if alpha_a > 0.01:
            canvas.save()
            canvas.translate(cx, cy)
            canvas.scale(scale_a, scale_a)
            canvas.translate(-cx, -cy)
            paint_a = skia.Paint(Alphaf=alpha_a)
            canvas.drawImage(img_a, 0, 0, paint=paint_a)
            canvas.restore()

        # Draw Scene B
        if alpha_b > 0.01:
            canvas.save()
            canvas.translate(cx, cy)
            canvas.scale(scale_b, scale_b)
            canvas.translate(-cx, -cy)
            paint_b = skia.Paint(Alphaf=alpha_b)
            canvas.drawImage(img_b, 0, 0, paint=paint_b)
            canvas.restore()

        # Optical exposure flash at midpoint
        if self.flash:
            flash_p = math.sin(p * math.pi)
            if flash_p > 0.02:
                r, g, b = self.flash_color
                flash_paint = skia.Paint(
                    Color4f=skia.Color4f(r / 255.0, g / 255.0, b / 255.0, flash_p * 0.45),
                    BlendMode=skia.BlendMode.kScreen,
                )
                canvas.drawRect(skia.Rect.MakeWH(width, height), flash_paint)


class DipToColorTransition(Transition):
    """
    Smooth dip to solid color (black, flash white, or dark editorial void).
    Scene A fades out to the color in the first half, and Scene B fades up in the second half.
    """

    default_event_type: str = "transition_fade"
    default_sfx_cue: str = "whoosh_soft"

    def __init__(
        self,
        duration_frames: int = 16,
        color: Tuple[int, int, int] = (12, 16, 24),
        easing: str = "smoothstep",
    ):
        """Initializes dip-to-color transition parameters."""
        super().__init__(duration_frames=duration_frames, easing=easing)
        self.color = color

    def render(self, canvas: skia.Canvas, img_a: skia.Image, img_b: skia.Image, progress: float, width: float, height: float):
        """Renders fade-out to solid color and fade-in from solid color."""
        p = max(0.0, min(1.0, float(progress)))
        r, g, b = self.color

        if p <= 0.5:
            # First half: Scene A with rising color overlay
            dip_alpha = p * 2.0
            canvas.drawImage(img_a, 0, 0)
            overlay = skia.Paint(Color4f=skia.Color4f(r / 255.0, g / 255.0, b / 255.0, dip_alpha))
            canvas.drawRect(skia.Rect.MakeWH(width, height), overlay)
        else:
            # Second half: Scene B with falling color overlay
            dip_alpha = (1.0 - p) * 2.0
            canvas.drawImage(img_b, 0, 0)
            overlay = skia.Paint(Color4f=skia.Color4f(r / 255.0, g / 255.0, b / 255.0, dip_alpha))
            canvas.drawRect(skia.Rect.MakeWH(width, height), overlay)


class SlideTransition(Transition):
    """
    Physical card / sheet slide transition.
    Scene B slides over Scene A with a soft drop shadow along its leading edge.
    """

    default_event_type: str = "transition_slide"
    default_sfx_cue: str = "whoosh_soft"

    def __init__(
        self,
        duration_frames: int = 15,
        direction: str = "left",
        push: bool = True,
        shadow: bool = True,
        easing: str = "cubic",
    ):
        """Initializes directional slide/push transition parameters."""
        super().__init__(duration_frames=duration_frames, easing=easing)
        self.direction = direction.lower()
        self.push = push
        self.shadow = shadow

    def render(self, canvas: skia.Canvas, img_a: skia.Image, img_b: skia.Image, progress: float, width: float, height: float):
        """Renders physical card push wipe with optional leading-edge shadow."""
        p = max(0.0, min(1.0, float(progress)))

        if self.direction == "left":
            xa = -width * p if self.push else 0.0
            xb = width * (1.0 - p)
            ya = yb = 0.0
            shadow_rect = skia.Rect.MakeXYWH(xb - 20.0, 0, 20.0, height)
        elif self.direction == "right":
            xa = width * p if self.push else 0.0
            xb = -width * (1.0 - p)
            ya = yb = 0.0
            shadow_rect = skia.Rect.MakeXYWH(xb + width, 0, 20.0, height)
        elif self.direction == "up":
            ya = -height * p if self.push else 0.0
            yb = height * (1.0 - p)
            xa = xb = 0.0
            shadow_rect = skia.Rect.MakeXYWH(0, yb - 20.0, width, 20.0)
        else:  # "down"
            ya = height * p if self.push else 0.0
            yb = -height * (1.0 - p)
            xa = xb = 0.0
            shadow_rect = skia.Rect.MakeXYWH(0, yb + height, width, 20.0)

        # Draw Scene A
        canvas.save()
        if self.push:
            canvas.translate(xa, ya)
        canvas.drawImage(img_a, 0, 0)
        canvas.restore()

        # Draw shadow edge
        if self.shadow and 0.02 < p < 0.98:
            sh_paint = skia.Paint(
                Color4f=skia.Color4f(0.0, 0.0, 0.0, 0.35),
                MaskFilter=skia.MaskFilter.MakeBlur(skia.kNormal_BlurStyle, 8.0),
            )
            canvas.drawRect(shadow_rect, sh_paint)

        # Draw Scene B
        canvas.save()
        canvas.translate(xb, yb)
        canvas.drawImage(img_b, 0, 0)
        canvas.restore()


# ─────────────────────────────────────────────────────────────────────────────
# 6. GLITCH / FORENSIC SCANLINE STROBE
# ─────────────────────────────────────────────────────────────────────────────

class GlitchCutTransition(Transition):
    """
    Forensic documentary scanline glitch cut.
    Alternates rapid micro-frames with random horizontal scanline slice displacements.
    """

    default_event_type: str = "transition_glitch"
    default_sfx_cue: str = "ui_click"

    def __init__(self, duration_frames: int = 8, slices: int = 6):
        """Initializes glitch scanline strobe cut parameters."""
        super().__init__(duration_frames=duration_frames, easing="linear")
        self.slices = max(2, int(slices))

    def render(self, canvas: skia.Canvas, img_a: skia.Image, img_b: skia.Image, progress: float, width: float, height: float):
        """Renders scanline slice displacements alternating between scene snapshots."""
        p = max(0.0, min(1.0, float(progress)))

        # Base active image alternates or blends
        use_b = p >= 0.5 or (int(p * self.duration_frames) % 2 == 1 and p > 0.25)
        primary = img_b if use_b else img_a
        secondary = img_a if use_b else img_b

        # Draw primary image
        canvas.drawImage(primary, 0, 0)

        # Jitter slice overlays
        if 0.1 < p < 0.9:
            slice_h = height / float(self.slices)
            for i in range(self.slices):
                if (i + int(p * 10)) % 2 == 0:
                    sy = i * slice_h
                    dx = math.sin((i + 1) * 37.1 + p * 20.0) * 28.0
                    src_r = skia.Rect.MakeXYWH(0, sy, width, slice_h)
                    dst_r = skia.Rect.MakeXYWH(dx, sy, width, slice_h)
                    p_slice = skia.Paint(Alphaf=0.85)
                    canvas.drawImageRect(secondary, src_r, dst_r, skia.SamplingOptions(), p_slice)


# ─────────────────────────────────────────────────────────────────────────────
# TRANSITION RESOLVER FACTORY
# ─────────────────────────────────────────────────────────────────────────────

_TRANSITION_SPECS: Dict[str, Tuple[type, Dict[str, Any]]] = {
    "cross_dissolve": (CrossDissolveTransition, {}),
    "dissolve": (CrossDissolveTransition, {}),
    "fade": (CrossDissolveTransition, {}),
    "crossfade": (CrossDissolveTransition, {}),
    "whip_pan": (WhipPanTransition, {}),
    "swish": (WhipPanTransition, {}),
    "whip": (WhipPanTransition, {}),
    "whip_left": (WhipPanTransition, {"direction": "left"}),
    "whip_right": (WhipPanTransition, {"direction": "right"}),
    "whip_up": (WhipPanTransition, {"direction": "up"}),
    "whip_down": (WhipPanTransition, {"direction": "down"}),
    "zoom": (ZoomCutTransition, {}),
    "zoom_cut": (ZoomCutTransition, {}),
    "zoom_through": (ZoomCutTransition, {}),
    "portal": (ZoomCutTransition, {}),
    "dip": (DipToColorTransition, {"color": (0, 0, 0)}),
    "dip_black": (DipToColorTransition, {"color": (0, 0, 0)}),
    "dip_white": (DipToColorTransition, {"color": (255, 255, 255)}),
    "flash": (DipToColorTransition, {"color": (255, 255, 255)}),
    "slide": (SlideTransition, {"direction": "left"}),
    "push": (SlideTransition, {"direction": "left"}),
    "slide_left": (SlideTransition, {"direction": "left"}),
    "slide_right": (SlideTransition, {"direction": "right"}),
    "glitch": (GlitchCutTransition, {}),
    "strobe": (GlitchCutTransition, {}),
}


def resolve_transition(
    spec: Union[str, Transition, None],
    duration_frames: int = 15,
    **kwargs
) -> Optional[Transition]:
    """
    Resolves a transition specification string or instance into a concrete Transition.

    Supported names:
    - 'cross_dissolve', 'dissolve', 'fade'
    - 'whip_pan', 'swish', 'whip_left', 'whip_right', 'whip_up', 'whip_down'
    - 'zoom', 'zoom_cut', 'zoom_through', 'portal'
    - 'dip', 'dip_black', 'dip_white', 'flash'
    - 'slide', 'push', 'slide_left', 'slide_right'
    - 'glitch', 'strobe'
    - None or 'cut' -> None (hard cut)
    """
    if spec is None:
        return None
    if isinstance(spec, Transition):
        return spec

    name = str(spec).strip().lower().replace("-", "_")
    if name in ("cut", "none", ""):
        return None

    entry = _TRANSITION_SPECS.get(name)
    if entry is None:
        return CrossDissolveTransition(duration_frames=duration_frames, **kwargs)

    cls, fixed = entry
    merged = {**kwargs, **fixed}
    return cls(duration_frames=duration_frames, **merged)
