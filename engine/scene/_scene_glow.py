"""Luminous glow and alpha-blended primitive helpers for GameScene."""

import math
from typing import Any, Dict, Optional, Tuple, Union
import skia

from engine.core import make_smooth_radial_glow_shader
from engine.utils.opts import expose_opts_signature, extract_opts

__all__ = ["_SceneGlowMixin"]

_GLOW_CIRCLE_OPTS: Dict[str, Any] = {
    "glow_radius": None,
    "alpha": 1.0,
    "glow_alpha": None,
    "core_alpha": 1.0,
    "white_core": True,
    "white_core_radius": None,
    "pulse": 1.0,
    "target": None,
}

_GLOW_NODE_OPTS: Dict[str, Any] = {
    "label": None,
    "sub": None,
    "label_offset": None,
    "glow_radius": None,
    "alpha": 1.0,
    "pulse": 1.0,
    "white_core": True,
    "target": None,
    "font": "Inter",
    "label_size": 16,
    "sub_size": 13,
    "label_color": None,
    "sub_color": None,
}


class _SceneGlowMixin:
    """Mixin supplying Gaussian radial glow, optical bloom, and alpha primitive helpers."""

    def _norm_alpha(self, alpha: Union[float, int]) -> float:
        """Normalizes alpha given in [0, 1] or [0, 255] to float [0, 1]."""
        if isinstance(alpha, float) and alpha <= 1.0:
            return max(0.0, alpha)
        return self.clamp(alpha, 0, 255) / 255.0

    def soft_glow(self, surf, color, cx, cy, r, a):
        """Draws a soft atmospheric glow with anti-banding Gaussian falloff."""
        if a < 3 or r < 1:
            return
        eff_a = (a / 255.0) if a > 1.0 else float(a)
        self.draw_glow_circle(
            center=(cx, cy),
            radius=0,
            glow_radius=r * 2.0,
            color=color,
            alpha=eff_a,
            white_core=False,
            target=surf,
        )

    def draw_radial_glow(
        self,
        center: Tuple[float, float],
        radius: float,
        color: Any,
        alpha: float = 0.4,
        target: Optional[Any] = None,
        falloff: str = "gaussian",
        n_stops: int = 64,
    ):
        """Draws a soft atmospheric radial glow / spotlight with zero-banding Gaussian dither."""
        eff_a = self._norm_alpha(alpha)
        if eff_a < 0.005 or radius <= 0:
            return
        target_surf = target if target is not None else self.screen
        canvas = target_surf.canvas if hasattr(target_surf, "canvas") else target_surf
        col = self.rc(color)
        cx, cy = self.to_screen_point(center)
        rad = self.s(radius, 1)
        _, paint = make_smooth_radial_glow_shader(
            center=(cx, cy),
            radius=rad,
            color=col,
            alpha=eff_a,
            falloff=falloff,
            n_stops=n_stops,
        )
        canvas.drawCircle(skia.Point(float(cx), float(cy)), float(rad), paint)

    def draw_studio_glow(
        self,
        center: Tuple[float, float],
        radius: Union[float, Tuple[float, float]],
        color: Any = (255, 215, 0),
        intensity: float = 1.0,
        shape: str = "ellipse",
        rect_size: Optional[Tuple[float, float]] = None,
        corner_radius: float = 16.0,
        core_burn: bool = True,
        spread: float = 1.0,
        target: Optional[Any] = None,
    ) -> None:
        """Broadcast-grade physical optical bloom engine."""
        target_surf = target if target is not None else self.screen
        col = self.rc(color)
        cx, cy = self.to_screen_point(center)
        eff_r = (
            (self.s(radius[0], 1), self.s(radius[1], 1))
            if isinstance(radius, (tuple, list))
            else self.s(radius, 1)
        )
        eff_rect_size = (
            (self.s(rect_size[0], 1), self.s(rect_size[1], 1))
            if rect_size is not None
            else None
        )
        target_surf.draw_studio_glow(
            center=(cx, cy),
            radius=eff_r,
            color=col,
            intensity=intensity,
            shape=shape,
            rect_size=eff_rect_size,
            corner_radius=self.s(corner_radius, 1),
            core_burn=core_burn,
            spread=spread,
        )

    def draw_focal_glow(
        self,
        center: Tuple[float, float],
        radius: Union[float, Tuple[float, float]],
        color: Any = (255, 255, 255),
        alpha: float = 0.35,
        shape: str = "ellipse",
        rect_size: Optional[Tuple[float, float]] = None,
        corner_radius: float = 16.0,
        core_burn: bool = True,
        target: Optional[Any] = None,
    ) -> None:
        """Draws studio-grade physical optical glow with 5-octave dispersion kernel."""
        eff_a = self._norm_alpha(alpha)
        self.draw_studio_glow(
            center=center,
            radius=radius,
            color=color,
            intensity=eff_a * 2.8,
            shape=shape,
            rect_size=rect_size,
            corner_radius=corner_radius,
            core_burn=core_burn,
            target=target,
        )

    def draw_ambient_lighting(
        self,
        center: Optional[Tuple[float, float]] = None,
        radius: Optional[float] = None,
        color: Any = (255, 255, 255),
        alpha: float = 0.08,
        falloff: str = "smootherstep",
        n_stops: int = 96,
        target: Optional[Any] = None,
    ) -> None:
        """Broadcast-grade screen-space atmospheric wash with Hermite decay."""
        eff_a = self._norm_alpha(alpha)
        if eff_a < 0.003:
            return
        target_surf = target if target is not None else self.screen
        col = self.rc(color)
        cx, cy = self.to_screen_point(center) if center is not None else (self.pixel_cx, self.pixel_cy)
        default_r = math.hypot(float(self.pixel_w), float(self.pixel_h)) * 0.75
        rad = self.s(radius, 1) if radius is not None else default_r
        target_surf.draw_ambient_lighting(
            center=(cx, cy),
            radius=rad,
            color=col,
            alpha=eff_a,
            falloff=falloff,
            n_stops=n_stops,
        )

    def draw_glow_circle(
        self,
        center: Tuple[float, float],
        radius: float = 12.0,
        color: Any = (255, 255, 255),
        **opts: Any,
    ) -> None:
        """Draws a glowing circle using 4-tier luminous vector synthesis."""
        o = extract_opts(opts, _GLOW_CIRCLE_OPTS, "draw_glow_circle")
        eff_a = self._norm_alpha(o["alpha"])
        if eff_a < 0.005:
            return
        target_surf = o["target"] if o["target"] is not None else self.screen
        cx, cy = self.to_screen_point(center)
        s_glow_r = self.s(o["glow_radius"], 1) if o["glow_radius"] is not None else None
        s_white_r = self.s(o["white_core_radius"], 1) if o["white_core_radius"] is not None else None
        target_surf.draw_glow_circle(
            center=(cx, cy),
            radius=self.s(radius, 0),
            color=self.rc(color),
            glow_radius=s_glow_r,
            alpha=eff_a,
            glow_alpha=o["glow_alpha"],
            core_alpha=o["core_alpha"],
            white_core=o["white_core"],
            white_core_radius=s_white_r,
            pulse=o["pulse"],
        )

    def _draw_node_labels(
        self, center: Tuple[float, float], radius: float, eff_a: float, o: Dict[str, Any]
    ) -> None:
        """Draws primary and secondary HUD labels anchored to a glowing node."""
        y_off = o["label_offset"] if o["label_offset"] is not None else (radius + 20.0)
        l_col = o["label_color"] if o["label_color"] is not None else (244, 246, 252)
        s_col = o["sub_color"] if o["sub_color"] is not None else (148, 163, 184)
        self.draw_text(
            text=str(o["label"]),
            pos=(center[0], center[1] + y_off),
            font=o["font"],
            size=o["label_size"],
            color=l_col,
            anchor="center",
            bold=True,
            alpha=eff_a,
            target=o["target"],
        )
        if o["sub"]:
            sub_y_off = y_off + (18.0 if y_off >= 0 else -18.0)
            self.draw_text(
                text=str(o["sub"]),
                pos=(center[0], center[1] + sub_y_off),
                font=o["font"],
                size=o["sub_size"],
                color=s_col,
                anchor="center",
                alpha=eff_a * 0.9,
                target=o["target"],
            )

    def draw_glowing_node(
        self,
        center: Tuple[float, float],
        radius: float = 16.0,
        color: Any = (255, 255, 255),
        **opts: Any,
    ) -> None:
        """High-level celestial / topology glowing node with optional multi-line label HUD."""
        o = extract_opts(opts, _GLOW_NODE_OPTS, "draw_glowing_node")
        eff_a = self._norm_alpha(o["alpha"])
        if eff_a < 0.005:
            return
        self.draw_glow_circle(
            center=center,
            radius=radius,
            color=color,
            glow_radius=o["glow_radius"],
            alpha=eff_a,
            pulse=o["pulse"],
            white_core=o["white_core"],
            target=o["target"],
        )
        if o["label"] and eff_a > 0.01:
            self._draw_node_labels(center, radius, eff_a, o)

    def draw_glow_line(
        self,
        p1: Tuple[float, float],
        p2: Tuple[float, float],
        color: Any = (255, 255, 255),
        width: float = 2.0,
        glow_width: Optional[float] = None,
        alpha: float = 1.0,
        white_core: bool = True,
        target: Optional[Any] = None,
    ) -> None:
        """Draws a multi-tier luminous energy chord / laser line with optical Gaussian falloff."""
        eff_a = self._norm_alpha(alpha)
        if eff_a < 0.01:
            return
        target_surf = target if target is not None else self.screen
        target_surf.draw_glow_line(
            p1=self.to_screen_point(p1),
            p2=self.to_screen_point(p2),
            color=self.rc(color),
            width=self.s(width, 1),
            glow_width=self.s(glow_width, 2) if glow_width is not None else None,
            alpha=eff_a,
            white_core=white_core,
        )

    def draw_line_a(self, surf, color, alpha, p1, p2, width=1):
        """Draws a logical line with normalized alpha blending."""
        eff_a = self._norm_alpha(alpha)
        if eff_a < 0.01:
            return
        target_surf = surf if surf is not None else self.screen
        target_surf.draw_line(
            self.to_screen_point(p1), self.to_screen_point(p2),
            color=color, width=self.s(width, 1), alpha=eff_a,
        )

    def draw_rect_a(self, surf, color, alpha, rect, width=0, radius=0):
        """Draws a logical rounded rectangle with normalized alpha blending."""
        eff_a = self._norm_alpha(alpha)
        if eff_a < 0.01:
            return
        target_surf = surf if surf is not None else self.screen
        target_surf.draw_rect(
            self.to_screen_rect(rect),
            color=color,
            width=self.s(width, 1) if width > 0 else 0,
            border_radius=self.s(radius, 0),
            alpha=eff_a,
        )

    def draw_circle_a(self, surf, color, alpha, cx, cy, r, width=0):
        """Draws a logical circle with normalized alpha blending."""
        eff_a = self._norm_alpha(alpha)
        if eff_a < 0.01 or r < 1:
            return
        target_surf = surf if surf is not None else self.screen
        scx, scy = self.sp(cx, cy)
        target_surf.draw_circle(
            scx, scy,
            radius=self.s(r, 1),
            color=color,
            width=self.s(width, 1) if width > 0 else 0,
            alpha=eff_a,
        )


expose_opts_signature(_SceneGlowMixin.draw_glow_circle, _GLOW_CIRCLE_OPTS)
expose_opts_signature(_SceneGlowMixin.draw_glowing_node, _GLOW_NODE_OPTS)
