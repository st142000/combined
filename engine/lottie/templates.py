"""
Google Skia Lottie Engine — Turnkey UI Micro-Animation Templates.
Ready-to-use, fully vector, customizable Lottie animations for web, mobile apps, and SaaS.
"""

from typing import Tuple, Optional
from engine.lottie.project import LottieProject

__all__ = [
    "create_loading_spinner",
    "create_pulse_ring_badge",
    "create_success_checkmark",
    "create_ui_animation",
    "create_warning_attention",
]


def create_success_checkmark(
    size: int = 400,
    circle_color: Tuple[int, int, int] = (0, 220, 130),
    check_color: Tuple[int, int, int] = (255, 255, 255),
    stroke_width: float = 14.0,
    fps: float = 60.0,
    duration_frames: int = 75,
) -> LottieProject:
    """
    Creates a high-impact success checkmark animation:
    1. Outer circle draws itself via TrimPath.
    2. Spring scale pop on completion.
    3. Checkmark vector stroke draws itself via TrimPath with spring bounce.
    """
    project = LottieProject(width=size, height=size, fps=fps, duration_frames=duration_frames, name="SuccessCheckmark")
    dur = max(1.0, float(project.duration_frames))
    s = dur / 75.0
    t_35 = round(35.0 * s, 2)
    t_50 = round(50.0 * s, 2)
    t_22 = round(22.0 * s, 2)
    t_45 = round(45.0 * s, 2)
    t_52 = round(52.0 * s, 2)
    t_60 = round(60.0 * s, 2)

    center = size / 2.0
    radius = size * 0.38

    # Layer 1: Background circle outline
    circle_layer = project.add_shape_layer("CircleOutline")
    circle_layer.set_position(center, center)
    circle_layer.add_circle(cx=0, cy=0, radius=radius, fill_color=None, stroke_color=circle_color, stroke_width=stroke_width)
    trim = circle_layer.add_trim_path(start=0.0, end=0.0, offset=-90.0)
    trim.animate_end([(0.0, 0.0), (t_35, 100.0)], ease="easeOut")
    circle_layer.animate_scale([(0.0, (80, 80)), (t_35, (108, 108)), (t_50, (100, 100))], ease="spring")

    # Layer 2: Foreground checkmark vector path (hidden before reveal starts so cap="round" emits no stray dot)
    check_layer = project.add_shape_layer("Checkmark", in_frame=t_22)
    check_layer.set_position(center, center)

    p1 = (-radius * 0.45, -radius * 0.02)
    p2 = (-radius * 0.12, radius * 0.32)
    p3 = (radius * 0.48, -radius * 0.35)

    check_layer.add_path(
        vertices=[p1, p2, p3],
        closed=False,
        fill_color=None,
        stroke_color=check_color,
        stroke_width=stroke_width * 1.15,
        name="CheckmarkPath",
    )
    check_trim = check_layer.add_trim_path(start=0.0, end=0.0)
    check_trim.animate_end([(t_22, 0.0), (t_52, 100.0)], ease="easeOut")
    check_layer.animate_scale([(t_22, (70, 70)), (t_45, (115, 115)), (t_60, (100, 100))], ease="spring")

    return project


def create_loading_spinner(
    size: int = 300,
    accent_color: Tuple[int, int, int] = (0, 229, 255),
    secondary_color: Tuple[int, int, int] = (30, 45, 75),
    stroke_width: float = 12.0,
    fps: float = 60.0,
    duration_frames: int = 90,
) -> LottieProject:
    """
    Creates a modern dual-ring rotating loading spinner:
    - Track ring at low opacity behind the active arc.
    - Active arc rotating 360° with seamless TrimPath offset alignment across loops.
    """
    project = LottieProject(width=size, height=size, fps=fps, duration_frames=duration_frames, name="LoadingSpinner")
    dur = max(1.0, float(project.duration_frames))
    t_mid = round(dur * 0.5, 2)
    center = size / 2.0
    radius = size * 0.36

    # Background track layer (translucent so foreground arc contrasts clearly)
    track = project.add_shape_layer("TrackRing")
    track.set_position(center, center)
    track.add_circle(cx=0, cy=0, radius=radius, fill_color=None, stroke_color=secondary_color, stroke_width=stroke_width, opacity=30.0)

    # Foreground active spinner arc (offset 0 -> 54° matches frame 0 arc [0°, 54°] seamlessly)
    active = project.add_shape_layer("ActiveSpinner")
    active.set_position(center, center)
    active.add_circle(cx=0, cy=0, radius=radius, fill_color=None, stroke_color=accent_color, stroke_width=stroke_width)

    trim = active.add_trim_path(start=0.0, end=0.0)
    trim.animate_start([(0.0, 0.0), (t_mid, 15.0), (dur, 85.0)], ease="easeInOut")
    trim.animate_end([(0.0, 15.0), (t_mid, 85.0), (dur, 100.0)], ease="easeInOut")
    trim.animate_offset([(0.0, 0.0), (dur, 54.0)], ease="linear")

    active.animate_rotation([(0.0, 0.0), (dur, 360.0)], ease="linear")

    return project


def create_pulse_ring_badge(
    size: int = 350,
    badge_color: Tuple[int, int, int] = (255, 216, 64),
    ripple_color: Tuple[int, int, int] = (255, 216, 64),
    fps: float = 60.0,
    duration_frames: int = 60,
) -> LottieProject:
    """
    Creates an attention-grabbing live badge pulse:
    - Expanding outer ripple rings with fading opacity.
    - Central pulsing solid icon node with spring bounce on top.
    """
    project = LottieProject(width=size, height=size, fps=fps, duration_frames=duration_frames, name="PulseBadge")
    dur = max(1.0, float(project.duration_frames))
    s = dur / 60.0
    t_mid = round(30.0 * s, 2)
    t_fade = round(45.0 * s, 2)
    center = size / 2.0
    core_r = size * 0.16

    # Background expanding ripple ring
    r1 = project.add_shape_layer("RippleRing")
    r1.set_position(center, center)
    r1.add_circle(cx=0, cy=0, radius=core_r, fill_color=None, stroke_color=ripple_color, stroke_width=5.0)
    r1.animate_scale([(0.0, (100, 100)), (dur, (260, 260))], ease="easeOut")
    r1.animate_opacity([(0.0, 100), (t_fade, 60), (dur, 0)], ease="easeOut")

    # Foreground central solid badge
    core = project.add_shape_layer("CoreBadge")
    core.set_position(center, center)
    core.add_circle(cx=0, cy=0, radius=core_r, fill_color=badge_color, stroke_color=(255, 255, 255), stroke_width=3.0)
    core.animate_scale([(0.0, (95, 95)), (t_mid, (115, 115)), (dur, (95, 95))], ease="easeInOut")

    return project


def create_warning_attention(
    size: int = 350,
    warning_color: Tuple[int, int, int] = (255, 165, 0),
    icon_color: Tuple[int, int, int] = (255, 255, 255),
    stroke_width: float = 12.0,
    fps: float = 60.0,
    duration_frames: int = 60,
) -> LottieProject:
    """
    Creates an animated warning triangle badge:
    - Triangle outline draws itself via TrimPath.
    - Exclamation mark drops down with a bounce.
    """
    project = LottieProject(width=size, height=size, fps=fps, duration_frames=duration_frames, name="WarningAttention")
    dur = max(1.0, float(project.duration_frames))
    s = dur / 60.0
    t_18 = round(18.0 * s, 2)
    t_24 = round(24.0 * s, 2)
    t_26 = round(26.0 * s, 2)
    t_35 = round(35.0 * s, 2)
    t_42 = round(42.0 * s, 2)
    t_48 = round(48.0 * s, 2)

    center = size / 2.0
    h = size * 0.36
    w = size * 0.40

    # Background triangle outline
    tri_layer = project.add_shape_layer("TriangleOutline")
    tri_layer.set_position(center, center + h * 0.1)

    top = (0.0, -h)
    bottom_right = (w, h * 0.75)
    bottom_left = (-w, h * 0.75)

    tri_layer.add_path(
        vertices=[top, bottom_right, bottom_left],
        closed=True,
        fill_color=None,
        stroke_color=warning_color,
        stroke_width=stroke_width,
        name="TrianglePath",
    )
    tri_layer.add_rounded_corners(radius=16.0)
    trim = tri_layer.add_trim_path(start=0.0, end=0.0)
    trim.animate_end([(0.0, 0.0), (t_35, 100.0)], ease="easeOut")
    tri_layer.animate_scale([(0.0, (85, 85)), (t_35, (105, 105)), (t_48, (100, 100))], ease="spring")

    # Foreground exclamation mark stem
    stem = project.add_shape_layer("ExclamationStem")
    stem.set_position(center, center - h * 0.1)
    stem.add_rect(x=0, y=0, width=stroke_width * 1.1, height=h * 0.55, roundness=stroke_width * 0.55, fill_color=icon_color)
    stem.animate_position([(t_18, (center, center - h * 0.3)), (t_42, (center, center - h * 0.1))], ease="bounce")
    stem.animate_opacity([(0.0, 0), (t_18, 0), (t_24, 100)], ease="linear")

    # Foreground exclamation mark dot
    dot = project.add_shape_layer("ExclamationDot")
    dot.set_position(center, center + h * 0.45)
    dot.add_circle(cx=0, cy=0, radius=stroke_width * 0.65, fill_color=icon_color)
    dot.animate_scale([(0.0, (0, 0)), (t_26, (0, 0)), (t_48, (130, 130)), (dur, (100, 100))], ease="spring")

    return project


def create_ui_animation(
    animation_type: str = "success_checkmark",
    size: int = 300,
    color: Optional[Tuple[int, int, int]] = None,
    fps: float = 60.0,
) -> LottieProject:
    """
    Universal high-level AI factory for turnkey Lottie vector micro-animations.
    Supports 'success_checkmark', 'loading_spinner', 'pulse_ring_badge', and 'warning_attention'.
    """
    clean = (animation_type or "").lower().replace("-", "_").strip()
    if "check" in clean or "success" in clean:
        c = color or (0, 220, 130)
        return create_success_checkmark(size=size, circle_color=c, fps=fps)
    elif "spin" in clean or "load" in clean:
        c = color or (0, 200, 255)
        return create_loading_spinner(size=size, accent_color=c, fps=fps)
    elif "ring" in clean or "pulse" in clean or "badge" in clean:
        c = color or (0, 229, 255)
        return create_pulse_ring_badge(size=size, badge_color=c, ripple_color=c, fps=fps)
    elif "warn" in clean or "alert" in clean or "attention" in clean:
        c = color or (255, 170, 0)
        return create_warning_attention(size=size, warning_color=c, fps=fps)
    else:
        return create_success_checkmark(size=size, circle_color=color or (0, 220, 130), fps=fps)

