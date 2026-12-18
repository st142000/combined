"""
3D Billboard Text Subsystem
Provides Text3D for rendering billboard text labels pinned to 3D world-space coordinates.
Canonical location: engine.geometry.three_d.text
"""

from typing import Optional, Tuple
import skia
from engine.core.rect import compute_viewport_fit
from engine.core.surface import Surface
from engine.core.font import get_font
from engine.nodes import Node
from engine.utils.math import clamp as _clamp


# ── Text3D ────────────────────────────────────────────────────────────────────

class Text3D(Node):
    """
    A billboard text label anchored at a 3D world-space position.
    The text is always rendered facing the screen (billboard style),
    projected via Camera3D and drawn at the resulting 2D position.

    Parameters
    ----------
    text        : str to display
    pos3d       : (x, y, z) world-space anchor point
    cam         : Camera3D instance (required)
    font_size   : Skia font size in pixels (at 1× zoom)
    color       : RGB text colour
    bg_color    : (R, G, B, A) background box colour (None = transparent)
    padding     : extra pixels around text for the background box
    bold        : bold font weight
    anchor      : 'center' | 'topleft' | 'bottomleft' — where pos3d lands
    offset_px   : (dx, dy) pixel nudge applied after projection
    angle_deg   : 2-D counter-clockwise rotation of the rendered label in
                  degrees (0 = upright, positive = CCW). The anchor point
                  stays pinned to the projected 3-D position.
    """

    def __init__(
        self,
        text: str = "",
        pos3d=(0, 0, 0),
        cam=None,
        font_name: str = "Oswald-Medium.ttf",
        font_size: int = 36,
        color=(255, 255, 255),
        **opts,
    ):
        """Initialize instance state."""
        self.text = text
        self.pos3d = list(pos3d)
        self.cam = cam
        self.font_name = font_name
        self.font_size = int(font_size)
        self.bg_color = opts.pop("bg_color", None)
        self.padding = int(opts.pop("padding", 8))
        self.bold = opts.pop("bold", False)
        self.anchor = opts.pop("anchor", "center")
        self.offset_px = tuple(opts.pop("offset_px", (0, 0)))
        self.angle_deg = float(opts.pop("angle_deg", 0.0))
        self.scene = opts.pop("scene", None)
        self.depth_scale = bool(opts.pop("depth_scale", False))
        self.min_scale = float(opts.pop("min_scale", 0.5))
        self.max_scale = float(opts.pop("max_scale", 2.0))
        self.glow = bool(opts.pop("glow", False))
        self.glow_color = opts.pop("glow_color", None)
        self.glow_radius = int(opts.pop("glow_radius", 8))
        self.glow_alpha = float(opts.pop("glow_alpha", 0.35))
        super().__init__(color=color, **opts)
        self._font = None

    def set_camera(self, cam):
        """Set camera."""
        self.cam = cam
        return self

    def set_text(self, text: str):
        """Set text."""
        self.text = text
        return self

    def set_pos3d(self, x, y, z):
        """Set pos3d."""
        self.pos3d = [float(x), float(y), float(z)]
        return self

    def _get_font(self, size: Optional[int] = None):
        """Return font."""
        target_size = max(1, int(size if size is not None else self.font_size))
        if self.scene is not None:
            return self.scene.get_font(self.font_name, target_size, bold=self.bold)
        return get_font(self.font_name, target_size, bold=self.bold)

    def _resolve_billboard_screen_pose(self, surface: Surface, camera=None) -> Optional[Tuple[float, float, float, float]]:
        """Projects 3D anchor and resolves `(sx, sy, zoom, depth_scale_factor)`."""
        projected = self.cam.project(*self.pos3d)
        if projected is None:
            return None
        sx, sy, cz = projected
        if camera is not None and getattr(camera, 'zoom', None):
            zoom = float(camera.zoom)
        elif getattr(self.cam, 'screen_w', 0) > 0 and getattr(self.cam, 'screen_h', 0) > 0:
            zoom = compute_viewport_fit(self.cam.screen_w, self.cam.screen_h)[0]
        else:
            sw, sh = surface.get_size()
            zoom = compute_viewport_fit(sw, sh)[0]
        scale_fac = _clamp(800.0 / max(cz, 1e-4), self.min_scale, self.max_scale) if self.depth_scale else 1.0
        if camera is not None:
            sx, sy = camera.transform(sx, sy)
        return float(sx + self.offset_px[0] * zoom), float(sy + self.offset_px[1] * zoom), zoom, scale_fac

    def _draw_billboard_backing(
        self, canvas, glow_pad: float, box_dims: Tuple[float, float],
        text_dims: Tuple[float, float], pad: float, alpha: int, scale_fac: float,
    ) -> None:
        """Draws optional outer glow halo and rounded background card."""
        tile_w, tile_h = box_dims
        tw, th = text_dims
        if self.glow and glow_pad > 0:
            g_col = (self.glow_color if self.glow_color is not None else self.color)[:3]
            glow_layers = 4
            base_alpha = _clamp(int(self.glow_alpha * (alpha / 255.0) * 255), 0, 255)
            for step in range(glow_layers, 0, -1):
                cur_pad = float(glow_pad * (step / glow_layers))
                cur_a = int(base_alpha * (1.0 - (step - 1) / glow_layers) * 0.4)
                if cur_a <= 0:
                    continue
                gx = glow_pad - cur_pad
                radius = max(4.0, 8.0 * scale_fac + cur_pad)
                paint_glow = skia.Paint(Color=skia.ColorSetARGB(cur_a, g_col[0], g_col[1], g_col[2]), Style=skia.Paint.kFill_Style, AntiAlias=True)
                canvas.drawRRect(skia.RRect.MakeRectXY(skia.Rect.MakeXYWH(gx, gx, tile_w - 2.0 * gx, tile_h - 2.0 * gx), radius, radius), paint_glow)
        if self.bg_color is not None:
            r, g, b = self.bg_color[:3]
            bg_a = int(self.bg_color[3] * (alpha / 255.0)) if len(self.bg_color) > 3 else int(alpha)
            paint_bg = skia.Paint(Color=skia.ColorSetARGB(bg_a, r, g, b), Style=skia.Paint.kFill_Style, AntiAlias=True)
            canvas.drawRRect(skia.RRect.MakeRectXY(skia.Rect.MakeXYWH(glow_pad, glow_pad, tw + pad * 2.0, th + pad * 2.0), max(4.0, 6.0 * scale_fac), max(4.0, 6.0 * scale_fac)), paint_bg)

    def draw(self, surface: Surface, camera=None):
        """Projects and renders extruded/billboarded 3D text onto ``surface``."""
        if not self.visible or self.opacity <= 0 or self.cam is None or not self.text:
            return
        pose = self._resolve_billboard_screen_pose(surface, camera)
        if pose is None:
            return
        sx, sy, zoom, scale_fac = pose
        alpha = _clamp(self.opacity, 0, 255)
        if self.scene is not None and hasattr(self.scene, "get_font"):
            effective_font_size = max(1, int(round(self.font_size * scale_fac)))
        else:
            effective_font_size = max(1, int(round(self.font_size * zoom * scale_fac)))
        font = self._get_font(effective_font_size)
        tw, th = font.measure(self.text)
        pad = float(self.padding * zoom * scale_fac)
        glow_pad = float(self.glow_radius * zoom * scale_fac) if self.glow else 0.0
        tile_w, tile_h = tw + (pad + glow_pad) * 2.0, th + (pad + glow_pad) * 2.0

        pivot_x = float(glow_pad) if self.anchor in ('topleft', 'bottomleft') else float(tile_w) * 0.5
        pivot_y = float(glow_pad) if self.anchor == 'topleft' else (float(tile_h - glow_pad) if self.anchor == 'bottomleft' else float(tile_h) * 0.5)

        canvas = surface.canvas
        canvas.save()
        canvas.translate(sx, sy)
        if self.angle_deg % 360 != 0:
            canvas.rotate(-float(self.angle_deg))
        canvas.translate(-pivot_x, -pivot_y)
        self._draw_billboard_backing(canvas, glow_pad, (tile_w, tile_h), (tw, th), pad, alpha, scale_fac)
        font.draw_to_canvas(canvas, self.text, (glow_pad + pad, glow_pad + pad), color=(*self.color[:3], alpha), anchor='topleft')
        canvas.restore()


__all__ = ["Text3D"]

        