"""
Offscreen Skia stamp caching, grounded contact shadows, eyelines, and color synchronization.
"""

from collections import OrderedDict
from dataclasses import fields, is_dataclass
import math
from typing import Any, Callable, Tuple

import numpy as np
import skia

from engine.core.surface import Surface
from .._opts import rgb_luminance
from .clothing import _draw_shirt_and_neckwear
from ..palettes import derive_skin_triad


def _crop_stamp_image(img: skia.Image, sw: int, sh: int, ox: float, oy: float) -> Tuple[skia.Image, float, float]:
    """Trims transparent borders from a stamp snapshot and adjusts its origin."""
    arr = img.toarray(colorType=skia.ColorType.kBGRA_8888_ColorType)
    ys, xs = np.nonzero(arr[:, :, 3])
    if len(xs) > 0:
        x0 = max(0, int(xs.min()) - 1)
        y0 = max(0, int(ys.min()) - 1)
        x1 = min(sw, int(xs.max()) + 2)
        y1 = min(sh, int(ys.max()) + 2)
        cropped = img.makeSubset(skia.IRect.MakeLTRB(x0, y0, x1, y1))
        if cropped is not None:
            return cropped, float(ox) - x0, float(oy) - y0
        return img, float(ox), float(oy)

    empty = img.makeSubset(skia.IRect.MakeWH(2, 2))
    return (empty if empty is not None else img), 0.0, 0.0


class _RigStampMixin:
    """Mixin managing bounded offscreen stamps, shadows, eyelines, and palette updates."""

    def _is_back_view(self) -> bool:
        """Returns whether the character is currently facing away from the viewer."""
        return bool(
            getattr(self, "direction", "front") == "back"
            or getattr(self, "is_back_view", False)
            or getattr(self, "direction_back", False)
            or (hasattr(self, "config") and getattr(self.config, "direction_back", False))
        )

    @staticmethod
    def _freeze_val(val: Any) -> Any:
        if isinstance(val, list):
            return tuple(_RigStampMixin._freeze_val(v) for v in val)
        if isinstance(val, tuple):
            return tuple(_RigStampMixin._freeze_val(v) for v in val)
        if isinstance(val, dict):
            return tuple(sorted((str(k), _RigStampMixin._freeze_val(v)) for k, v in val.items()))
        if isinstance(val, (set, frozenset)):
            return tuple(sorted((_RigStampMixin._freeze_val(v) for v in val), key=repr))
        return val

    def _config_cache_key(self) -> tuple:
        """Returns a hashable snapshot of all CharacterConfig fields affecting geometry or color."""
        cfg = getattr(self, "config", None)
        if cfg is None:
            return ()
        if is_dataclass(cfg):
            raw_vals = tuple(
                self._freeze_val(getattr(cfg, f.name))
                for f in fields(cfg)
            )
        else:
            raw_vals = tuple(
                (k, self._freeze_val(v))
                for k, v in sorted(vars(cfg).items())
                if not k.startswith("_")
            )
        return (raw_vals, cfg.get_hair_rgb() if hasattr(cfg, "get_hair_rgb") else None)

    def _get_or_build_stamp(
        self,
        key: Any,
        stamp_w: int,
        stamp_h: int,
        build_fn: Callable[[Surface], None],
        ox: float = 0.0,
        oy: float = 0.0,
        max_entries: int = 32,
    ) -> Tuple[skia.Image, float, float]:
        """Builds or returns a bounded-LRU offscreen Skia stamp cropped to opaque pixels."""
        cache = getattr(self, "_stamp_cache", None)
        if cache is None:
            cache = OrderedDict()
            self._stamp_cache = cache

        cached = cache.get(key)
        if cached is not None:
            cache.move_to_end(key)
            return cached

        sw, sh = max(4, int(stamp_w)), max(4, int(stamp_h))
        stamp_surf = Surface(sw, sh, transparent=True)
        build_fn(stamp_surf)
        entry = _crop_stamp_image(stamp_surf.surface.makeImageSnapshot(), sw, sh, ox, oy)
        cache[key] = entry
        while len(cache) > max_entries:
            cache.popitem(last=False)
        return entry

    @staticmethod
    def _stamp_image(
        surface: Surface,
        img: skia.Image,
        target_x: float,
        target_y: float,
        ox: float,
        oy: float,
        rot_deg: float = 0.0,
    ) -> None:
        """Composites a cached stamp centered on (ox, oy) at (target_x, target_y)."""
        if img.width() <= 2 and img.height() <= 2:
            return
        dx, dy = float(target_x - ox), float(target_y - oy)
        canvas = surface.canvas if hasattr(surface, "canvas") else surface
        if abs(rot_deg) <= 1e-3:
            if abs(dx - round(dx)) < 1e-3:
                dx = float(round(dx))
            if abs(dy - round(dy)) < 1e-3:
                dy = float(round(dy))
            canvas.drawImage(img, dx, dy, skia.SamplingOptions(skia.FilterMode.kLinear))
            return
        canvas.save()
        canvas.translate(float(target_x), float(target_y))
        canvas.rotate(float(rot_deg))
        canvas.drawImage(img, float(-ox), float(-oy), skia.SamplingOptions(skia.FilterMode.kLinear))
        canvas.restore()

    def _draw_contact_shadow(self, surface: Surface, camera=None) -> None:
        """Draws a soft elliptical ambient-occlusion contact shadow under the feet."""
        foot_L, foot_R = self.body_parts.get("foot_L"), self.body_parts.get("foot_R")
        sc = self.scale
        if foot_L and foot_R:
            ground_x = (foot_L.pos[0] + foot_R.pos[0]) * 0.5
            ground_y = max(foot_L.pos[1], foot_R.pos[1])
            foot_dist = abs(foot_R.pos[0] - foot_L.pos[0])
        elif "torso" in self.body_parts:
            ground_x, ty = self.body_parts["torso"].pos
            ground_y = ty + (self._torso_h * 0.5 + 40) * sc
            foot_dist = 20.0 * sc
        else:
            ground_x, ground_y, foot_dist = self.x, self.y, 20.0 * sc

        ground_y += getattr(self.config, "shadow_offset_y", 0.0) * sc
        shadow_w = max(30.0 * sc, (foot_dist + 45.0 * sc) * getattr(self.config, "shadow_scale", 1.0))
        shadow_h = max(6.0 * sc, shadow_w * 0.22)
        ground_x, ground_y = self.resolve_point(ground_x, ground_y, surface, camera)
        zoom = self.resolve_zoom(surface, camera)
        sw, sh = float(shadow_w * zoom), float(shadow_h * zoom)
        eff_opacity = getattr(self.config, "shadow_opacity", 0.25) * (self.opacity / 255.0)
        if sw <= 0.5 or sh <= 0.5 or eff_opacity <= 0.005:
            return

        canvas = surface.canvas if hasattr(surface, "canvas") else surface
        canvas.save()
        canvas.translate(float(ground_x), float(ground_y))
        canvas.scale(1.0, float(sh / sw))
        r = float(sw * 0.5)
        shader = skia.GradientShader.MakeRadial(
            center=(0.0, 0.0), radius=r,
            colors=[skia.ColorSetARGB(int(round(eff_opacity * 255)), 12, 16, 26), skia.ColorSetARGB(0, 12, 16, 26)],
            positions=[0.0, 1.0],
        )
        canvas.drawCircle(0.0, 0.0, r, skia.Paint(AntiAlias=True, Shader=shader))
        canvas.restore()

    def _draw_eyeline(self, surface: Surface, camera=None) -> None:
        """Renders an interactive eyeline gaze vector from eye midpoint toward gaze direction."""
        eye_l, eye_r = self.facial_features.get("eye_L"), self.facial_features.get("eye_R")
        if not (eye_l and eye_r):
            return
        el_x, el_y = eye_l.resolve_point(eye_l.x, eye_l.y, surface, camera)
        er_x, er_y = eye_r.resolve_point(eye_r.x, eye_r.y, surface, camera)
        mc_x, mc_y = (el_x + er_x) * 0.5, (el_y + er_y) * 0.5
        gx = getattr(self, "_gaze_offset", (0.0, 0.0))[0] + getattr(self, "_expr_gaze", (0.0, 0.0))[0]
        gy = getattr(self, "_gaze_offset", (0.0, 0.0))[1] + getattr(self, "_expr_gaze", (0.0, 0.0))[1]
        head_p = self.body_parts.get("head")
        eff_head_rot = float(head_p.rotation) if head_p is not None else (self.rotation + float(self.joint_angles.get("head", 0.0)))
        if abs(eff_head_rot) > 1e-4:
            rad = math.radians(eff_head_rot)
            cos_r, sin_r = math.cos(rad), math.sin(rad)
            gx, gy = gx * cos_r - gy * sin_r, gx * sin_r + gy * cos_r
        vec_len = math.hypot(gx, gy)
        _, _, sc_val = self.resolve_screen_transform(surface, camera)
        dir_x, dir_y, ray_len = (gx / vec_len, gy / vec_len, 120.0 * sc_val) if vec_len > 0.1 else (0.0, 1.0, 80.0 * sc_val)
        tx, ty = float(mc_x + dir_x * ray_len), float(mc_y + dir_y * ray_len)

        canvas = surface.canvas if hasattr(surface, "canvas") else surface
        canvas.drawLine(
            float(mc_x), float(mc_y), tx, ty,
            skia.Paint(
                Color=skia.ColorSetARGB(255, 0, 229, 255),
                Style=skia.Paint.kStroke_Style,
                StrokeWidth=max(1.0, float(2.0 * sc_val)),
                StrokeCap=skia.Paint.kRound_Cap,
                AntiAlias=True,
            ),
        )
        canvas.drawCircle(
            tx, ty, max(2.0, float(4.0 * sc_val)),
            skia.Paint(Color=skia.ColorSetARGB(255, 255, 64, 129), Style=skia.Paint.kFill_Style, AntiAlias=True),
        )

    def _get_arm_shade(self, color: Tuple[int, int, int], is_skin: bool) -> Tuple[int, int, int]:
        """Computes depth-matched sleeve or warm limb skin RGB tones."""
        if is_skin:
            return derive_skin_triad(color)["limb"]
        lum = rgb_luminance(color)
        if lum < 50:
            return (min(255, color[0] + 18), min(255, color[1] + 18), min(255, color[2] + 18))
        return tuple(max(0, min(255, int(round(c * 0.98)))) for c in color)

    def _draw_shirt_details(
        self, surface: Surface, tx: float, ty: float, sc: float,
        body_yaw: float = 0.0, sh_lift_l: float = 0.0, sh_lift_r: float = 0.0,
        spine_bend: float = 0.0, pelvis_tilt: float = 0.0,
        is_3d_atlas: bool = False,
        is_back: bool = False,
    ) -> None:
        """Draws tailored collars, lapels, neckwear, and clothing details with 2.5D torso yaw."""
        _draw_shirt_and_neckwear(
            surface, tx, ty, self._torso_w, self._torso_h, sc, self.config,
            self.opacity, body_yaw=body_yaw, sh_lift_l=sh_lift_l, sh_lift_r=sh_lift_r,
            spine_bend=spine_bend, pelvis_tilt=pelvis_tilt,
            is_3d_atlas=is_3d_atlas, is_back=is_back,
        )


__all__ = ["_RigStampMixin"]
