"""
Character facial primitives: almond eyes, eyebrows, anatomical ears, and cranial head shapes.
"""

import math
from typing import Any, Dict, List, Optional, Tuple
import skia

from engine.nodes import Node
from engine.core.surface import Surface, _parse_color
from .._geom_math import EAR_CREST_RATIO, get_face_points
from .._opts import clamp_u8, expose_opts_signature, extract_opts, shade_rgb, store_bounded
from ..config import CharacterConfig
from ..types import FaceShape


_EYEBROW_PATH_CACHE: Dict[Tuple[float, float, bool, float], skia.Path] = {}


_EYE_EXPR_MULTS: Dict[str, Tuple[float, float, float, float]] = {
    "NEUTRAL": (-1.16, -1.08, 0.68, 0.60),
    "HAPPY": (-1.17, -1.09, 0.46, 0.40),
    "SURPRISED": (-1.30, -1.08, 0.90, 0.74),
    "ANGRY": (-0.68, -1.14, 0.88, 0.74),
    "SAD": (-1.24, -0.72, 0.88, 0.74),
    "THINKING": (-1.12, -1.08, 0.68, 0.62),
}


def blend_eye_expr_mults(weights: Optional[Dict[Any, float]] = None) -> Tuple[float, float, float, float]:
    """Computes continuous weighted eyelid curve multipliers `(m1, m2, m3, m4)` from Expression weights."""
    default_m = _EYE_EXPR_MULTS["NEUTRAL"]
    if not weights:
        return default_m
    total = 0.0
    m1 = m2 = m3 = m4 = 0.0
    for expr_k, w in weights.items():
        wv = max(0.0, float(w))
        if wv <= 1e-6:
            continue
        name = expr_k.name if hasattr(expr_k, "name") else str(expr_k).upper()
        vals = _EYE_EXPR_MULTS.get(name, default_m)
        m1 += vals[0] * wv
        m2 += vals[1] * wv
        m3 += vals[2] * wv
        m4 += vals[3] * wv
        total += wv
    if total <= 1e-6:
        return default_m
    inv = 1.0 / total
    return (m1 * inv, m2 * inv, m3 * inv, m4 * inv)


def _almond_eye_anchors(
    cx: float,
    cy: float,
    rx: float,
    ry: float,
    is_left: bool,
    expr: str,
    expr_mults: Optional[Tuple[float, float, float, float]] = None,
    eye_tilt: float = 0.0,
) -> Dict[str, Tuple[float, float]]:
    """Computes medial/lateral canthus and eyelid cubic control points for an eye contour."""
    nose_dir = 1.0 if is_left else -1.0
    tilt_dy = max(-0.35, min(0.35, float(eye_tilt))) * ry * 0.95
    xm, ym = cx + rx * nose_dir, cy + 0.05 * ry + tilt_dy * 0.25
    xl, yl = cx - rx * nose_dir, cy - 0.04 * ry - tilt_dy
    c1x, c2x = xm + 0.35 * (xl - xm), xm + 0.72 * (xl - xm)
    c3x, c4x = xl + 0.35 * (xm - xl), xl + 0.75 * (xm - xl)

    if expr_mults is not None and len(expr_mults) == 4:
        m1, m2, m3, m4 = expr_mults
    elif expr == "THINKING" and is_left:
        m1, m2, m3, m4 = (-1.04, -1.08, 0.68, 0.72)
    else:
        m1, m2, m3, m4 = _EYE_EXPR_MULTS.get(expr, _EYE_EXPR_MULTS["NEUTRAL"])
    return {"m": (xm, ym), "l": (xl, yl), "c1": (c1x, cy + ry * m1), "c2": (c2x, cy + ry * m2), "c3": (c3x, cy + ry * m3), "c4": (c4x, cy + ry * m4)}


def create_almond_eye_path(cx: float, cy: float, rx: float, ry: float, is_left: bool, expr: str = "NEUTRAL") -> skia.Path:
    """Creates an anatomically realistic almond eye aperture contour (palpebral fissure)."""
    a = _almond_eye_anchors(cx, cy, rx, ry, is_left, expr)
    path = skia.Path()
    path.moveTo(*a["m"])
    path.cubicTo(*a["c1"], *a["c2"], *a["l"])
    path.cubicTo(*a["c3"], *a["c4"], *a["m"])
    path.close()
    return path


def _draw_eye_iris_and_pupil(
    canvas: skia.Canvas, px: float, py: float, iris_r: float, pupil_r: float,
    iris_color: Tuple[int, int, int], opacity: int, yaw_scale: float = 1.0, head_yaw: float = 0.0,
) -> None:
    """Draws the 3D-foreshortened radial-shaded iris, limbal ring, pupil, and circular corneal catchlights.

    Because both eyes share parallel visual axes along the head's forward vector, a circular iris
    projected orthographically under head yaw foreshortens by ``cos(head_yaw * 0.48) <= 1.0``
    and can never stretch horizontally wider than a circle.
    """
    hy_c = max(-1.0, min(1.0, float(head_yaw)))
    if abs(hy_c) > 1e-4:
        iris_sx = max(0.65, min(1.0, math.cos(hy_c * 0.48)))
    else:
        iris_sx = max(0.65, min(1.0, 0.22 + 0.78 * float(yaw_scale)))
    if abs(iris_sx - 1.0) > 1e-3:
        canvas.save()
        canvas.translate(float(px), float(py))
        canvas.scale(float(iris_sx), 1.0)
        canvas.drawCircle(0.0, 0.0, iris_r, skia.Paint(
            AntiAlias=True, Color=skia.ColorSetARGB(opacity, *shade_rgb(iris_color, 0.5)),
            Style=skia.Paint.kFill_Style,
        ))
        shader = skia.GradientShader.MakeRadial(
            center=(0.0, 0.0), radius=iris_r,
            colors=[skia.ColorSetARGB(opacity, *shade_rgb(iris_color, 1.25)), skia.ColorSetARGB(opacity, *iris_color[:3])],
            positions=[0.0, 1.0],
        )
        canvas.drawCircle(0.0, 0.0, iris_r * 0.94, skia.Paint(AntiAlias=True, Shader=shader))
        canvas.drawCircle(0.0, 0.0, pupil_r, skia.Paint(AntiAlias=True, Color=skia.ColorSetARGB(opacity, 16, 16, 20), Style=skia.Paint.kFill_Style))
        canvas.restore()
    else:
        canvas.drawCircle(px, py, iris_r, skia.Paint(
            AntiAlias=True, Color=skia.ColorSetARGB(opacity, *shade_rgb(iris_color, 0.5)),
            Style=skia.Paint.kFill_Style,
        ))
        shader = skia.GradientShader.MakeRadial(
            center=(px, py), radius=iris_r,
            colors=[skia.ColorSetARGB(opacity, *shade_rgb(iris_color, 1.25)), skia.ColorSetARGB(opacity, *iris_color[:3])],
            positions=[0.0, 1.0],
        )
        canvas.drawCircle(px, py, iris_r * 0.94, skia.Paint(AntiAlias=True, Shader=shader))
        canvas.drawCircle(px, py, pupil_r, skia.Paint(AntiAlias=True, Color=skia.ColorSetARGB(opacity, 16, 16, 20), Style=skia.Paint.kFill_Style))
    # Specular corneal catchlights remain crisp circular reflections positioned on the foreshortened cornea
    canvas.drawCircle(px - iris_r * 0.30 * iris_sx, py - iris_r * 0.30, max(0.25, min(iris_r * 0.23, pupil_r * 0.48)), skia.Paint(AntiAlias=True, Color=skia.ColorSetARGB(int(250 * (opacity / 255.0)), 255, 255, 255), Style=skia.Paint.kFill_Style))
    canvas.drawCircle(px + iris_r * 0.28 * iris_sx, py + iris_r * 0.24, max(0.15, min(iris_r * 0.11, pupil_r * 0.24)), skia.Paint(AntiAlias=True, Color=skia.ColorSetARGB(int(175 * (opacity / 255.0)), 255, 255, 255), Style=skia.Paint.kFill_Style))


_EYE_CANVAS_DEFAULTS: Dict[str, Any] = {
    "is_left": True,
    "pupil_offset": (0.0, 0.0),
    "pupil_radius": None,
    "iris_color": (65, 45, 32),
    "expr": "NEUTRAL",
    "expr_mults": None,
    "opacity": 255,
    "blink": 0.0,
    "yaw_scale": 1.0,
    "head_yaw": 0.0,
    "eye_tilt": 0.0,
    "lash_weight": 0.0,
    "eyeliner_intensity": 0.0,
}


def _draw_realistic_eye_canvas(canvas: skia.Canvas, cx: float, cy: float, rx: float, ry: float, **opts: Any) -> None:
    """Draws an anatomically shaded eye with continuous upper-lid blink closure down to the lower lid."""
    cfg = extract_opts(opts, _EYE_CANVAS_DEFAULTS, "_draw_realistic_eye_canvas")
    opacity = int(cfg["opacity"])
    if opacity <= 0 or rx <= 0.5 or ry <= 0.5:
        return
    a = _almond_eye_anchors(
        cx, cy, rx, ry, cfg["is_left"], cfg["expr"],
        expr_mults=cfg.get("expr_mults"),
        eye_tilt=float(cfg.get("eye_tilt", 0.0)),
    )
    b_raw = max(0.0, min(1.0, float(cfg.get("blink", 0.0))))
    b = b_raw * b_raw * (3.0 - 2.0 * b_raw)
    u1 = (a["c1"][0] + (a["c4"][0] - a["c1"][0]) * b, a["c1"][1] + (a["c4"][1] - a["c1"][1]) * b)
    u2 = (a["c2"][0] + (a["c3"][0] - a["c2"][0]) * b, a["c2"][1] + (a["c3"][1] - a["c2"][1]) * b)

    eye_path = skia.Path()
    eye_path.moveTo(*a["m"])
    eye_path.cubicTo(*u1, *u2, *a["l"])
    eye_path.cubicTo(*a["c3"], *a["c4"], *a["m"])
    eye_path.close()

    inner_alpha = int(round(opacity * (1.0 - max(0.0, (b_raw - 0.85) / 0.15) ** 2)))
    if inner_alpha > 1 and b_raw < 0.995:
        canvas.save()
        canvas.clipPath(eye_path, doAntiAlias=True)
        canvas.drawPath(eye_path, skia.Paint(AntiAlias=True, Color=skia.ColorSetARGB(inner_alpha, 248, 250, 253), Style=skia.Paint.kFill_Style))
        top_y, mid_y = cy - ry * 1.25, cy + ry * 0.15
        sh_paint = skia.Paint(AntiAlias=True, Shader=skia.GradientShader.MakeLinear(points=[(cx, top_y), (cx, mid_y)], colors=[skia.ColorSetARGB(int(65 * (inner_alpha / 255.0)), 35, 30, 45), skia.ColorSetARGB(0, 35, 30, 45)], positions=[0.0, 1.0]))
        canvas.drawRect(skia.Rect.MakeXYWH(cx - rx * 1.5, top_y, rx * 3.0, mid_y - top_y), sh_paint)

        pr = ry * 0.32 if cfg["pupil_radius"] is None else cfg["pupil_radius"]
        iris_r = max(pr * 1.68, ry * 0.72)
        poff = cfg["pupil_offset"]
        _draw_eye_iris_and_pupil(canvas, cx + poff[0], cy + poff[1], iris_r, min(pr, iris_r * 0.50), cfg["iris_color"], inner_alpha, yaw_scale=float(cfg.get("yaw_scale", 1.0)), head_yaw=float(cfg.get("head_yaw", 0.0)))

        lash_w = max(0.0, min(1.0, float(cfg.get("lash_weight", 0.0))))
        h_lash = max(0.4, ry * (0.26 + 0.20 * lash_w) * (1.0 - b_raw * 0.75))
        lash = skia.Path()
        lash.moveTo(*a["m"])
        lash.cubicTo(*u1, *u2, *a["l"])
        lash.cubicTo(u2[0], u2[1] + h_lash, u1[0], u1[1] + h_lash, *a["m"])
        lash.close()
        canvas.drawPath(lash, skia.Paint(AntiAlias=True, Color=skia.ColorSetARGB(opacity, 24, 20, 22), Style=skia.Paint.kFill_Style))
        canvas.restore()

    # Upper eyelid rim/lash seam morphs smoothly down to the closed lower seam without any blink threshold swap
    lid_stroke = skia.Path()
    lid_stroke.moveTo(*a["m"])
    lid_stroke.cubicTo(*u1, *u2, *a["l"])
    lash_w_ext = max(0.0, min(1.0, float(cfg.get("lash_weight", 0.0))))
    liner_i = max(0.0, min(1.0, float(cfg.get("eyeliner_intensity", 0.0))))
    rim_w = max(0.4, ry * (0.10 + 0.14 * b + 0.10 * lash_w_ext + 0.09 * liner_i))
    canvas.drawPath(lid_stroke, skia.Paint(AntiAlias=True, Color=skia.ColorSetARGB(int(235 * (opacity / 255.0)), 28, 22, 24), Style=skia.Paint.kStroke_Style, StrokeWidth=rim_w, StrokeCap=skia.Paint.kRound_Cap, StrokeJoin=skia.Paint.kRound_Join))
    if liner_i > 0.02 and inner_alpha > 2:
        # Subtle tapered lateral eyeliner flick anchored to lateral canthus
        out_dir = -1.0 if cfg["is_left"] else 1.0
        xl_e, yl_e = a["l"]
        wing_len = rx * (0.14 + 0.18 * liner_i) * max(0.45, float(cfg.get("yaw_scale", 1.0)))
        wing_lift = ry * (0.12 + 0.16 * liner_i) * (1.0 - b * 0.65)
        wing_p = skia.Path()
        wing_p.moveTo(float(xl_e - out_dir * rx * 0.12), float(yl_e - ry * 0.03))
        wing_p.quadTo(
            float(xl_e + out_dir * wing_len * 0.45),
            float(yl_e - wing_lift * 0.35),
            float(xl_e + out_dir * wing_len),
            float(yl_e - wing_lift),
        )
        canvas.drawPath(
            wing_p,
            skia.Paint(
                AntiAlias=True,
                Color=skia.ColorSetARGB(clamp_u8((170 + 75 * liner_i) * (inner_alpha / 255.0)), 20, 16, 20),
                Style=skia.Paint.kStroke_Style,
                StrokeWidth=max(0.5, ry * (0.10 + 0.11 * liner_i)),
                StrokeCap=skia.Paint.kRound_Cap,
            ),
        )
    if inner_alpha > 2:
        low_rim = skia.Path()
        low_rim.moveTo(*a["l"])
        low_rim.cubicTo(*a["c3"], *a["c4"], *a["m"])
        canvas.drawPath(low_rim, skia.Paint(AntiAlias=True, Color=skia.ColorSetARGB(int(210 * (inner_alpha / 255.0)), 32, 26, 28), Style=skia.Paint.kStroke_Style, StrokeWidth=max(0.4, ry * 0.09), StrokeCap=skia.Paint.kRound_Cap))


expose_opts_signature(_draw_realistic_eye_canvas, _EYE_CANVAS_DEFAULTS)


class PuppetEye(Node):
    """Anatomically realistic expressive human eye primitive rendered via Skia."""

    def __init__(self, rx: float, ry: float, is_left: bool = True, color: Any = (248, 250, 253), iris_color: Optional[Tuple[int, int, int]] = None, config: Optional[Any] = None, **kwargs):
        """Initialize instance state."""
        self.config = config
        super().__init__(**kwargs)
        self.rx, self.ry, self.is_left = rx, ry, is_left
        self.color = color or (248, 250, 253)
        self.iris_color = iris_color
        self.pupil: Optional[Any] = None
        self.expression = "NEUTRAL"
        self.expr_mults: Optional[Tuple[float, float, float, float]] = None
        self.blink: float = 0.0
        self.yaw_scale: float = 1.0
        self.head_yaw: float = 0.0

    @property
    def radius(self) -> float:
        """Returns the semi-major eye axis radius."""
        return max(self.rx, self.ry)

    @radius.setter
    def radius(self, val: float) -> None:
        """Sets both semi-axes uniformly."""
        self.rx = val
        self.ry = val

    def draw(self, surface: Surface, camera=None) -> None:
        """Renders the expressive eye onto `surface`."""
        if not self.visible or self.opacity <= 0:
            return
        cx, cy, sc = self.resolve_screen_transform(surface, camera)
        yaw_sc = max(0.55, min(1.12, float(getattr(self, "yaw_scale", 1.0))))
        prx = max(1.0, self.rx * sc * yaw_sc)
        pry = max(1.0, self.ry * sc)
        if prx <= 0.5 or pry <= 0.5:
            return

        blink = max(0.0, min(1.0, float(getattr(self, "blink", 0.0))))
        canvas_eye = getattr(surface, "canvas", surface)
        eye_rot = float(getattr(self, "rotation", 0.0))
        cy_draw = cy
        pupil_offset, pupil_r = (0.0, 0.0), None
        if getattr(self, "pupil", None):
            px, py, psc = self.pupil.resolve_screen_transform(surface, camera)
            pupil_offset, pupil_r = (px - cx, py - cy_draw), max(0.4, self.pupil.radius * psc)
        cfg = getattr(self, "config", None)
        val = self.expression or (getattr(cfg, "expression", None) if cfg else None)
        expr = val.name if hasattr(val, "name") else (str(val).upper() if val else "NEUTRAL")
        ic = self.iris_color if self.iris_color is not None else (getattr(cfg, "eye_color", None) if cfg else None)
        ic = (60, 42, 30) if ic is None else ic
        emults = getattr(self, "expr_mults", None)

        local_poff = pupil_offset
        if abs(eye_rot) > 0.01:
            rad = math.radians(-eye_rot)
            local_poff = (pupil_offset[0] * math.cos(rad) - pupil_offset[1] * math.sin(rad), pupil_offset[0] * math.sin(rad) + pupil_offset[1] * math.cos(rad))
            canvas_eye.save()
            canvas_eye.translate(float(cx), float(cy_draw))
            canvas_eye.rotate(eye_rot)
            canvas_eye.translate(float(-cx), float(-cy_draw))
        _draw_realistic_eye_canvas(
            canvas_eye, cx, cy_draw, prx, pry,
            is_left=self.is_left, pupil_offset=local_poff, pupil_radius=pupil_r,
            iris_color=ic, expr=expr, expr_mults=emults, opacity=int(self.opacity),
            blink=blink, yaw_scale=yaw_sc, head_yaw=float(getattr(self, "head_yaw", 0.0)),
            eye_tilt=float(getattr(cfg, "eye_tilt", 0.0)) if cfg else 0.0,
            lash_weight=float(getattr(cfg, "lash_weight", 0.0)) if cfg else 0.0,
            eyeliner_intensity=float(getattr(cfg, "eyeliner_intensity", 0.0)) if cfg else 0.0,
        )
        if abs(eye_rot) > 0.01:
            canvas_eye.restore()


def _get_eyebrow_path(w: float, h: float, is_left: bool = True, arch: float = 0.35) -> skia.Path:
    """Builds and caches a tapered arched eyebrow `skia.Path` with configurable arch curvature."""
    arch_c = max(0.0, min(1.0, float(arch)))
    key = (round(float(w), 1), round(float(h), 1), is_left, round(arch_c, 2))
    if key in _EYEBROW_PATH_CACHE:
        return _EYEBROW_PATH_CACHE[key]
    # arch=0.35 reproduces the exact canonical 0.22 arch curvature; 0.0 flattens, 1.0 gives a high sculpted arch
    arch_amp = 0.22 + (arch_c - 0.35) * 0.56
    pts: List[Tuple[float, float]] = []
    for i in range(48):
        theta = 2.0 * math.pi * i / 48.0
        ct, st = math.cos(theta), math.sin(theta)
        lx = (float(w) / 2.0) * ct * (1.0 if is_left else -1.0)
        ly = (-float(h) * arch_amp * (1.0 - ct * ct) + float(h) * 0.08 * ct) + (float(h) / 2.0) * (0.725 + 0.375 * ct) * st
        pts.append((lx, ly))
    path = skia.Path()
    path.moveTo(float(pts[0][0]), float(pts[0][1]))
    for p in pts[1:]:
        path.lineTo(float(p[0]), float(p[1]))
    path.close()
    return store_bounded(_EYEBROW_PATH_CACHE, key, path, max_entries=128)


class PuppetEyebrow(Node):
    """Anatomically realistic arched human eyebrow primitive."""

    def __init__(self, width: float, height: float, is_left: bool = True, config: Optional[Any] = None, **kwargs):
        """Initialize instance state."""
        self.config = config
        super().__init__(**kwargs)
        self.width, self.height, self.is_left = width, height, is_left
        self.yaw_scale: float = 1.0

    def draw(self, surface: Surface, camera=None) -> None:
        """Renders the eyebrow onto `surface`."""
        if not self.visible or self.opacity <= 0:
            return
        cx, cy, sc = self.resolve_screen_transform(surface, camera)
        yaw_sc = max(0.55, min(1.12, float(getattr(self, "yaw_scale", 1.0))))
        cfg = getattr(self, "config", None)
        b_thick = max(0.55, min(1.60, float(getattr(cfg, "brow_thickness", 1.0)) if cfg else 1.0))
        b_arch = float(getattr(cfg, "brow_arch", 0.35)) if cfg else 0.35
        w, h = max(1.0, float(self.width * sc * yaw_sc)), max(0.6, float(self.height * sc * b_thick))
        if w <= 0.2 or h <= 0.2:
            return
        canvas = surface.canvas if hasattr(surface, "canvas") else surface
        canvas.save()
        canvas.translate(float(cx), float(cy))
        if abs(self.rotation) > 0.01:
            canvas.rotate(-self.rotation)
        canvas.drawPath(_get_eyebrow_path(w, h, self.is_left, arch=b_arch), skia.Paint(Color=_parse_color(self.color, self.opacity / 255.0), Style=skia.Paint.kFill_Style, AntiAlias=True))
        canvas.restore()


def resolve_face_key_light(light_angle: float = -42.0) -> Tuple[float, float, float, float, float]:
    """Returns `(kx, ky, lx, ly, lz)` matching the 3D GL studio key light in Skia Y-down coordinates."""
    ang = math.radians(float(light_angle))
    kx, ky = math.cos(ang), math.sin(ang)
    vx, vy, vz = kx * 0.72, ky * 0.68, 0.78
    inv_n = 1.0 / max(1e-6, math.sqrt(vx * vx + vy * vy + vz * vz))
    return kx, ky, vx * inv_n, vy * inv_n, vz * inv_n


def _draw_head_ears(
    canvas: skia.Canvas, w: float, h: float, rgb: Tuple[int, int, int], opacity: int,
    pts: List[Tuple[float, float]], cfg: Optional[CharacterConfig], is_back: bool,
    head_yaw: float = 0.0,
) -> None:
    """Draws anatomical tilted ears with C-infinity smooth 2.5D yaw foreshortening and 3D Lambertian ear shading."""
    ear_w, ear_h, eye_y = w * 0.12, h * 0.24, h * 0.04
    if cfg and cfg.glasses:
        lens_r = max(w * 0.17 * cfg.eye_size * cfg.glasses_scale, 2.0)
        gh_scale = getattr(cfg, "glasses_height_scale", 1.0)
        lens_h = lens_r * 1.67 * gh_scale
        hinge_map = {
            "square": eye_y - lens_h * 0.22,
            "rounded_square": eye_y - lens_h * 0.22,
            "aviator": eye_y - lens_r * 1.16 * gh_scale * 0.18,
        }
        hinge_ref_y = hinge_map.get(cfg.glasses_style, eye_y - lens_r * gh_scale * 0.22)
    else:
        hinge_ref_y = eye_y - h * 0.05
    ear_y = (hinge_ref_y - ear_h * EAR_CREST_RATIO) + ear_h * 0.5
    pts_l, pts_r = [p for p in pts if p[0] < 0.0], [p for p in pts if p[0] > 0.0]
    skull_l = min(pts_l, key=lambda p: abs(p[1] - ear_y))[0] if pts_l else -w * 0.5
    skull_r = min(pts_r, key=lambda p: abs(p[1] - ear_y))[0] if pts_r else w * 0.5

    y_val = max(-1.0, min(1.0, float(head_yaw)))
    yaw_rad_e = y_val * 0.48
    yc_e, ys_e = math.cos(yaw_rad_e), math.sin(yaw_rad_e)
    _, _, lx_e, _, lz_e = resolve_face_key_light(float(getattr(cfg, "light_angle", -42.0)) if cfg else -42.0)
    # C-infinity smooth ear foreshortening (zero derivative kink at yaw=0; near ear -> ~1.18, far tucked ear -> ~0.26)
    u_l, u_r = -y_val, y_val
    scale_l = max(0.24, min(1.18, 1.0 - 0.46 * u_l - 0.28 * u_l * math.tanh(2.5 * u_l)))
    scale_r = max(0.24, min(1.18, 1.0 - 0.46 * u_r - 0.28 * u_r * math.tanh(2.5 * u_r)))
    tuck_l = 0.5 * (u_l + math.sqrt(u_l * u_l + 0.02))
    tuck_r = 0.5 * (u_r + math.sqrt(u_r * u_r + 0.02))
    off_l = -ear_w * 0.12 * scale_l + tuck_l * ear_w * 0.48
    off_r = ear_w * 0.12 * scale_r - tuck_r * ear_w * 0.48

    for is_left, side, ex, ew_sc in (
        (True, -1.0, skull_l + off_l, scale_l),
        (False, 1.0, skull_r + off_r, scale_r),
    ):
        # True 3D Lambertian ear shading: key-lit ear catches soft studio light; shadow-side & far-tucked ear deepens
        nx_ear = side * yc_e * 0.88 + ys_e * 0.47
        nz_ear = -side * ys_e * 0.88 + yc_e * 0.47
        ndotl_e = max(0.0, nx_ear * lx_e + nz_ear * lz_e)
        lit_mul = 0.84 + 0.12 * max(0.0, min(1.0, ndotl_e)) * (0.55 + 0.45 * min(1.0, ew_sc))
        ear_rgb = (
            clamp_u8(rgb[0] * (lit_mul + 0.02)),
            clamp_u8(rgb[1] * lit_mul),
            clamp_u8(rgb[2] * (lit_mul - 0.025)),
        )
        concha_rgb = (
            clamp_u8(ear_rgb[0] * 0.85),
            clamp_u8(ear_rgb[1] * 0.83),
            clamp_u8(ear_rgb[2] * 0.81),
        )
        p_base = skia.Paint(Color=_parse_color(ear_rgb, opacity / 255.0), Style=skia.Paint.kFill_Style, AntiAlias=True)
        ew = ear_w * ew_sc
        canvas.save()
        canvas.translate(float(ex), float(ear_y))
        canvas.rotate(-4.0 if is_left else 4.0)
        canvas.drawOval(skia.Rect.MakeXYWH(-ew * 0.5, -ear_h * 0.5, ew, ear_h * 0.68), p_base)
        canvas.drawOval(skia.Rect.MakeXYWH(-ew * 0.41, -ear_h * 0.10, ew * 0.82, ear_h * 0.60), p_base)
        if not is_back and ew_sc > 0.45:
            concha_s = max(0.0, min(1.0, (ew_sc - 0.45) / 0.25))
            concha_t = concha_s * concha_s * (3.0 - 2.0 * concha_s)
            p_concha = skia.Paint(Color=_parse_color(concha_rgb, (opacity / 255.0) * concha_t), Style=skia.Paint.kFill_Style, AntiAlias=True)
            cx_pos = ew * 0.12 if is_left else -ew * 0.12
            canvas.drawOval(skia.Rect.MakeXYWH(cx_pos - ew * 0.22, -ear_h * 0.22, ew * 0.44, ear_h * 0.42), p_concha)
        if not is_back and cfg is not None and ew_sc > 0.36:
            er_style = str(getattr(cfg, "earrings_style", "none") or "none").strip().lower()
            if er_style not in ("", "none"):
                er_t = max(0.0, min(1.0, (ew_sc - 0.36) / 0.28))
                er_a = clamp_u8(opacity * er_t)
                raw_ec = getattr(cfg, "earrings_color", None)
                er_rgb = (
                    (clamp_u8(raw_ec[0]), clamp_u8(raw_ec[1]), clamp_u8(raw_ec[2]))
                    if raw_ec is not None else (226, 190, 98)
                )
                er_hi = (min(255, er_rgb[0] + 38), min(255, er_rgb[1] + 34), min(255, er_rgb[2] + 24))
                er_sh = shade_rgb(er_rgb, 0.62)
                lobe_x = (ew * 0.08) if is_left else (-ew * 0.08)
                lobe_y = ear_h * 0.42
                if er_style == "stud":
                    r_st = max(1.2, ear_h * 0.095)
                    canvas.drawCircle(lobe_x, lobe_y, r_st, skia.Paint(Color=_parse_color(er_rgb, er_a / 255.0), AntiAlias=True))
                    canvas.drawCircle(lobe_x - r_st * 0.28, lobe_y - r_st * 0.28, r_st * 0.36, skia.Paint(Color=_parse_color(er_hi, er_a / 255.0), AntiAlias=True))
                elif er_style == "hoop":
                    hrx = max(1.6, ear_h * 0.16 * max(0.42, ew_sc))
                    hry = max(2.2, ear_h * 0.24)
                    hoop_r = skia.Rect.MakeXYWH(lobe_x - hrx, lobe_y - hry * 0.12, hrx * 2.0, hry * 2.0)
                    canvas.drawOval(hoop_r, skia.Paint(Color=_parse_color(er_sh, er_a / 255.0), Style=skia.Paint.kStroke_Style, StrokeWidth=max(1.0, ear_h * 0.068), AntiAlias=True))
                    canvas.drawOval(hoop_r, skia.Paint(Color=_parse_color(er_rgb, er_a / 255.0), Style=skia.Paint.kStroke_Style, StrokeWidth=max(0.75, ear_h * 0.048), AntiAlias=True))
                elif er_style == "drop":
                    r_top = max(1.0, ear_h * 0.075)
                    drop_len = ear_h * 0.44
                    drop_rx = max(1.3, ear_h * 0.115 * max(0.55, ew_sc))
                    drop_ry = max(2.0, ear_h * 0.185)
                    canvas.drawCircle(lobe_x, lobe_y, r_top, skia.Paint(Color=_parse_color(er_rgb, er_a / 255.0), AntiAlias=True))
                    canvas.drawLine(
                        lobe_x, lobe_y + r_top * 0.5, lobe_x, lobe_y + drop_len - drop_ry,
                        skia.Paint(Color=_parse_color(er_sh, er_a / 255.0), Style=skia.Paint.kStroke_Style, StrokeWidth=max(0.7, ear_h * 0.036), AntiAlias=True),
                    )
                    dy_c = lobe_y + drop_len
                    drop_p = skia.Path()
                    drop_p.moveTo(float(lobe_x), float(dy_c - drop_ry * 1.15))
                    drop_p.cubicTo(float(lobe_x + drop_rx * 1.15), float(dy_c - drop_ry * 0.15), float(lobe_x + drop_rx * 0.95), float(dy_c + drop_ry), float(lobe_x), float(dy_c + drop_ry))
                    drop_p.cubicTo(float(lobe_x - drop_rx * 0.95), float(dy_c + drop_ry), float(lobe_x - drop_rx * 1.15), float(dy_c - drop_ry * 0.15), float(lobe_x), float(dy_c - drop_ry * 1.15))
                    drop_p.close()
                    grad_d = skia.GradientShader.MakeLinear(
                        points=[skia.Point(float(lobe_x - drop_rx), float(dy_c - drop_ry)), skia.Point(float(lobe_x + drop_rx), float(dy_c + drop_ry))],
                        colors=[_parse_color(er_hi, er_a / 255.0), _parse_color(er_rgb, er_a / 255.0), _parse_color(er_sh, er_a / 255.0)],
                        positions=[0.0, 0.52, 1.0],
                    )
                    canvas.drawPath(drop_p, skia.Paint(Shader=grad_d, Style=skia.Paint.kFill_Style, AntiAlias=True))
        canvas.restore()


def _draw_head_25d_volume(
    canvas: skia.Canvas,
    head_path: skia.Path,
    w: float,
    h: float,
    skin_rgb: Tuple[int, int, int],
    eff_a: float,
    head_yaw: float,
    light_angle: float,
    depth_intensity: float,
    is_back: bool,
    jaw_drop: float = 0.0,
    mouth_y_offset: float = 0.0,
    head_pitch: float = 0.0,
    config: Optional[Any] = None,
) -> None:
    """Applies 3-point dome shading, cheekbone/jaw sculpting planes, chin shadow, and 2.5D nose."""
    d = max(0.0, min(1.5, float(depth_intensity)))
    if d <= 0.01 or eff_a <= 0.01:
        return
    r, g, b = skin_rgb
    kx, ky, lx, ly, lz = resolve_face_key_light(light_angle)
    y_val_d = max(-1.0, min(1.0, float(head_yaw)))
    pitch_dy_h = -max(-0.5, min(0.5, float(head_pitch))) * (h * 0.026)

    canvas.save()
    canvas.clipPath(head_path, doAntiAlias=True)

    # 1. Fixed world-space 3-point dome shader anchored to rotated cranial envelope center (matches 3D GL key light!)
    dome_cx = (lx * 0.30 + y_val_d * 0.028) * w
    dome_cy = ly * 0.34 * h + pitch_dy_h * 0.55
    dome_r = max(w, h) * 0.78
    lit_rgb = (clamp_u8(r + (255 - r) * 0.22), clamp_u8(g + (248 - g) * 0.18), clamp_u8(b + (236 - b) * 0.14))
    sh_rgb = (clamp_u8(r * 0.66), clamp_u8(g * 0.56), clamp_u8(b * 0.50))
    dome_shader = skia.GradientShader.MakeRadial(
        center=(float(dome_cx), float(dome_cy)),
        radius=float(max(4.0, dome_r)),
        colors=[
            _parse_color((*lit_rgb, clamp_u8(52 * d * eff_a))),
            _parse_color((*skin_rgb, 0)),
            _parse_color((*sh_rgb, clamp_u8(92 * d * eff_a))),
        ],
        positions=[0.0, 0.56, 1.0],
    )
    canvas.drawPath(head_path, skia.Paint(Shader=dome_shader, AntiAlias=True))

    # 2. Soft backlit rim edge separation opposite key light
    rim_alpha = clamp_u8(30 * d * eff_a)
    if rim_alpha > 2:
        rim_paint = skia.Paint(
            Color=_parse_color((255, 246, 232, rim_alpha)),
            Style=skia.Paint.kStroke_Style,
            StrokeWidth=max(1.5, w * 0.032),
            MaskFilter=skia.MaskFilter.MakeBlur(skia.kNormal_BlurStyle, max(1.0, w * 0.016)),
            AntiAlias=True,
        )
        canvas.save()
        canvas.translate(float(-kx * w * 0.025), float(-ky * h * 0.025))
        canvas.drawPath(head_path, rim_paint)
        canvas.restore()

    if not is_back:
        yaw_rad_h = y_val_d * 0.48
        yc_h = math.cos(yaw_rad_h)
        ys_h = math.sin(yaw_rad_h)
        env_cx = y_val_d * 0.028 * w

        # 3. Directional jawline & lateral core-shadow terminator anchored to fixed world key light
        jaw_sh_a = clamp_u8(46 * d * eff_a)
        if jaw_sh_a > 2:
            jaw_shader = skia.GradientShader.MakeLinear(
                points=[(float(env_cx + lx * w * 0.14), float(h * 0.16)), (float(env_cx - lx * w * 0.14), float(h * 0.52))],
                colors=[_parse_color((*sh_rgb, 0)), _parse_color((*sh_rgb, jaw_sh_a))],
            )
            canvas.drawPath(head_path, skia.Paint(Shader=jaw_shader, AntiAlias=True))

        # Subtle elliptical helper so radial gradients always feather smoothly to alpha=0 (zero hard oval clipping!)
        def _draw_feathered_oval(ox: float, oy: float, rx_o: float, ry_o: float, col_rgb: Tuple[int, int, int], alpha_o: int) -> None:
            if alpha_o <= 1 or rx_o <= 0.5 or ry_o <= 0.5:
                return
            canvas.save()
            canvas.translate(float(ox), float(oy))
            canvas.scale(1.0, float(ry_o / rx_o))
            sh_o = skia.GradientShader.MakeRadial(
                center=(0.0, 0.0),
                radius=float(rx_o),
                colors=[_parse_color((*col_rgb, alpha_o)), _parse_color((*col_rgb, 0))],
                positions=[0.0, 1.0],
            )
            canvas.drawCircle(0.0, 0.0, float(rx_o), skia.Paint(Shader=sh_o, AntiAlias=True))
            canvas.restore()

        # Cheekbone highlights & forehead gleam with true 3D cranial-sphere normals & Lambertian light response
        hi_a = clamp_u8(28 * d * eff_a)
        if hi_a > 1:
            # Forehead frontal eminence normal rotates with head_yaw -> smooth Lambertian modulation
            fh_ndotl = max(0.35, min(1.0, ys_h * lx - 0.28 * ly + yc_h * lz))
            fh_cx = w * 0.305 * ys_h + lx * w * 0.052 * yc_h
            fh_cy = -h * 0.24 + pitch_dy_h * 0.72
            fh_rx = max(4.0, w * 0.28 * yc_h)
            _draw_feathered_oval(fh_cx, fh_cy, fh_rx, h * 0.14, lit_rgb, clamp_u8(hi_a * (0.45 + 0.55 * fh_ndotl)))

            phi_cb = 0.44
            sin_cb, cos_cb = math.sin(phi_cb), math.cos(phi_cb)
            for side in (-1.0, 1.0):
                cb_x = side * (w * 0.235) * yc_h + (w * 0.275) * ys_h
                cb_y = h * 0.082 + pitch_dy_h * 0.96
                nx_cb = side * sin_cb * yc_h + cos_cb * ys_h
                nz_cb = -side * sin_cb * ys_h + cos_cb * yc_h
                cb_sc = max(0.34, min(1.06, nz_cb / cos_cb))
                cb_ndotl = max(0.18, min(1.0, nx_cb * lx - 0.12 * ly + nz_cb * lz))
                cb_rx = max(3.0, w * 0.11 * cb_sc)
                cb_alpha = clamp_u8(hi_a * 0.86 * (0.40 + 0.60 * cb_sc) * (0.38 + 0.62 * cb_ndotl))
                _draw_feathered_oval(cb_x, cb_y, cb_rx, h * 0.042, lit_rgb, cb_alpha)

        # Subtle warm cheek tint + optional cosmetic blush anchored to 3D zygomatic volume
        lum_h = (0.299 * r + 0.587 * g + 0.114 * b) / 255.0
        extra_blush = max(0.0, min(1.0, float(getattr(config, "blush_intensity", 0.0)) if config else 0.0))
        blush_a = clamp_u8(((26 + 8 * (1.0 - 0.35 * lum_h)) * d + 62.0 * extra_blush) * eff_a)
        if blush_a > 1:
            shape_val = getattr(config, "face_shape", None) if config else None
            shape_name = shape_val.value if hasattr(shape_val, "value") else str(shape_val or "oval").lower()
            cheek_full = max(0.75, min(1.30, float(getattr(config, "cheek_fullness", 1.0)) if config else 1.0))
            shape_narrow = 0.90 if shape_name in ("heart", "diamond") else (1.03 if shape_name == "round" else 1.0)
            cheek_y = h * (0.144 + (0.008 if shape_name == "round" else 0.0)) + jaw_drop * h * 0.012 + pitch_dy_h * 0.96
            cheek_ry = h * (0.044 + 0.016 * extra_blush)
            z_cheek = w * 0.255 * shape_narrow
            cx_base = w * 0.236 * shape_narrow * (0.86 + 0.14 * cheek_full)
            custom_blush = getattr(config, "blush_color", None) if config else None
            if custom_blush is not None and extra_blush > 1e-4:
                blush_rgb = (clamp_u8(custom_blush[0]), clamp_u8(custom_blush[1]), clamp_u8(custom_blush[2]))
            else:
                blush_rgb = (
                    clamp_u8(r * (0.52 - 0.16 * extra_blush) + 236.0 * (0.48 + 0.16 * extra_blush)),
                    clamp_u8(g * (0.44 - 0.14 * extra_blush) + 106.0 * (0.56 + 0.14 * extra_blush)),
                    clamp_u8(b * (0.42 - 0.10 * extra_blush) + 94.0 * (0.58 + 0.10 * extra_blush)),
                )
            phi_bl = 0.46
            sin_bl, cos_bl = math.sin(phi_bl), math.cos(phi_bl)
            for side in (-1.0, 1.0):
                cx_c = side * cx_base * yc_h + z_cheek * ys_h
                nz_bl = -side * sin_bl * ys_h + cos_bl * yc_h
                b_sc = max(0.30, min(1.05, nz_bl / cos_bl))
                cheek_rx = max(2.2, w * (0.090 + 0.025 * extra_blush) * b_sc)
                _draw_feathered_oval(cx_c, cheek_y, cheek_rx, cheek_ry, blush_rgb, clamp_u8(blush_a * (0.45 + 0.55 * b_sc)))

        # 4. Mentolabial fold shadow below lower lip + chin eminence highlight (C-infinity smooth across all yaws!)
        chin_sh_a = clamp_u8(22 * d * eff_a * max(0.25, 1.0 - 0.55 * jaw_drop))
        if chin_sh_a > 2:
            chin_cx = float(w * 0.335 * ys_h - (lx / lz) * w * 0.007 * yc_h)
            chin_cy = float(h * (0.376 + mouth_y_offset) + jaw_drop * h * 0.085 + pitch_dy_h * 1.02)
            _draw_feathered_oval(chin_cx, chin_cy, max(2.2, w * 0.070 * yc_h), h * 0.021, sh_rgb, chin_sh_a)

        chin_hi_a = clamp_u8(26 * d * eff_a)
        if chin_hi_a > 2:
            ch_ndotl = max(0.35, min(1.0, ys_h * lx + 0.12 * ly + yc_h * lz))
            ce_cx = float(w * 0.340 * ys_h + lx * w * 0.011 * yc_h)
            ce_cy = float(h * (0.442 + mouth_y_offset * 0.55) + jaw_drop * h * 0.072 + pitch_dy_h * 1.02)
            _draw_feathered_oval(ce_cx, ce_cy, max(2.0, w * 0.062 * yc_h), h * 0.022, lit_rgb, clamp_u8(chin_hi_a * (0.50 + 0.50 * ch_ndotl)))

    canvas.restore()


class PuppetNose(Node):
    """3D-projected 2.5D nose with sculpted dorsum, tip lobule, alar wings, tucked nostrils, and philtrum."""

    def __init__(
        self,
        head_w: float,
        head_h: float,
        color: Any = (255, 224, 189),
        config: Optional[Any] = None,
        **kwargs,
    ):
        """Initialize instance state."""
        self.config = config or CharacterConfig()
        kwargs.setdefault("color", color)
        super().__init__(**kwargs)
        self.head_w = float(head_w)
        self.head_h = float(head_h)
        self.head_yaw: float = 0.0

    def draw(self, surface: Surface, camera=None) -> None:
        """Renders an anatomically natural 3D-projected 2.5D human nose onto `surface`."""
        if not self.visible or self.opacity <= 0:
            return
        cx, cy, sc = self.resolve_screen_transform(surface, camera)
        w = max(4.0, self.head_w * sc)
        h = max(4.0, self.head_h * sc)
        eff_a = self.opacity / 255.0

        cfg = self.config
        en_25d = bool(getattr(cfg, "enable_25d", True))
        d = max(0.35, min(1.5, float(getattr(cfg, "depth_intensity", 1.0)) if en_25d else 0.55))
        nose_sc = max(0.5, min(1.6, float(getattr(cfg, "nose_scale", 1.0))))
        nose_w_sc = max(0.6, min(1.5, float(getattr(cfg, "nose_width", 1.0))))
        nose_l_sc = max(0.6, min(1.4, float(getattr(cfg, "nose_length", 1.0))))
        is_btn = str(getattr(cfg, "nose_style", "sculpted")).lower() == "button"
        if is_btn:
            nose_l_sc *= 0.93

        # Luminance-calibrated warm skin palette (avoids chalky highlights on dark skin / grey shadows on fair skin)
        r, g, b = int(self.color[0]), int(self.color[1]), int(self.color[2])
        lum = (0.299 * r + 0.587 * g + 0.114 * b) / 255.0
        hi_k = 0.28 + 0.12 * (1.0 - lum)
        lit_rgb = (
            clamp_u8(r + (255 - r) * hi_k),
            clamp_u8(g + (248 - g) * (hi_k * 0.90)),
            clamp_u8(b + (234 - b) * (hi_k * 0.76)),
        )
        sss_rgb = (
            clamp_u8(min(255.0, r * 1.07 + 18.0 * (0.4 + 0.6 * lum))),
            clamp_u8(g * 0.85 + 7.0),
            clamp_u8(b * 0.74),
        )
        sh_mul = 0.72 + 0.03 * lum
        mid_rgb = (clamp_u8(r * 0.88), clamp_u8(g * 0.76), clamp_u8(b * 0.68))
        sh_rgb = (clamp_u8(r * sh_mul), clamp_u8(g * (sh_mul - 0.17)), clamp_u8(b * (sh_mul - 0.25)))
        umb_rgb = (clamp_u8(r * 0.43), clamp_u8(g * 0.28), clamp_u8(b * 0.22))
        skin_lum_fade = 0.88 + 0.12 * lum

        yaw = max(-1.0, min(1.0, float(getattr(self, "head_yaw", 0.0))))
        yaw_rad = yaw * 0.48
        yc, ys = math.cos(yaw_rad), math.sin(yaw_rad)
        kx, ky, lx, ly, lz = resolve_face_key_light(float(getattr(cfg, "light_angle", -42.0)))

        def proj(x3: float, z3: float) -> float:
            return x3 * yc + z3 * ys

        # Vertical landmarks calibrated for clean 1/3 lower-third studio nose-to-mouth balance
        y_glab = h * (-0.074)
        y_root = h * (-0.036)
        y_mid = h * (-0.032 + 0.122 * nose_l_sc * nose_sc)
        y_supra = h * (-0.028 + 0.195 * nose_l_sc * nose_sc)
        y_tip = h * (-0.026 + 0.224 * nose_l_sc * nose_sc)
        y_ala = y_tip + h * 0.017 * nose_sc
        y_sub = y_tip + h * 0.034 * nose_sc

        # Forward +Z projection depths calibrated to real human facial proportions (eyes @ 0.32w, mouth @ 0.335w)
        z_root = w * 0.335
        z_mid = w * (0.370 + 0.021 * nose_sc)
        z_supra = w * (0.398 + (0.020 if is_btn else 0.036) * nose_sc)
        z_tip = w * (0.415 + (0.026 if is_btn else 0.044) * nose_sc)
        z_sub = w * 0.346
        z_col = w * 0.382
        # Cheek-alar junction curves back along facial ellipsoid behind z_root
        z_ala = w * 0.326

        # 3D nasal tip ellipsoid (anterior apex at z_tip) for exact yaw tangent silhouettes
        r_tip_x = w * (0.048 if is_btn else 0.045) * nose_w_sc * nose_sc
        r_tip_z = w * (0.032 if is_btn else 0.038) * nose_sc
        z_tip_c = z_tip - r_tip_z

        glab_cx = proj(0.0, z_root * 0.99)
        root_cx = proj(0.0, z_root)
        mid_cx = proj(0.0, z_mid)
        supra_cx = proj(0.0, z_supra)
        tip_lob_cx = proj(0.0, z_tip_c)
        tip_lob_rx = math.hypot(r_tip_x * yc, r_tip_z * ys)
        col_cx = proj(0.0, z_col)
        sub_cx = proj(0.0, z_sub)

        # Sleek upper bridge between eyes tapering into slightly thinner, rounded elliptical alar lobes
        br_w = w * (0.023 if is_btn else 0.026) * nose_w_sc * nose_sc
        wing_base_x = w * (0.064 if is_btn else 0.072) * nose_w_sc * nose_sc
        wing_rx = w * (0.028 if is_btn else 0.031) * nose_w_sc * nose_sc
        wing_rz = w * 0.022 * nose_sc
        wing_z = z_ala + w * 0.008 * nose_sc
        wing_x_l = proj(-wing_base_x, wing_z) - math.hypot(wing_rx * yc, wing_rz * ys)
        wing_x_r = proj(wing_base_x, wing_z) + math.hypot(wing_rx * yc, wing_rz * ys)

        canvas = surface.canvas if hasattr(surface, "canvas") else surface
        canvas.save()
        canvas.translate(float(cx), float(cy))
        if abs(self.rotation) > 0.01:
            canvas.rotate(self.rotation)

        # 1. Soft philtrum hollow + subtle philtral column highlights below subnasale
        ph_a = clamp_u8(26 * d * eff_a)
        if ph_a > 2:
            ph_rx = max(2.2, w * 0.022 * nose_w_sc * max(0.60, yc))
            ph_ry = max(2.0, h * 0.022)
            ph_cy = float(y_sub + h * 0.026)
            ph_sh = skia.GradientShader.MakeRadial(
                center=(float(sub_cx), ph_cy),
                radius=float(max(ph_rx, ph_ry)),
                colors=[_parse_color((*mid_rgb, ph_a)), _parse_color((*mid_rgb, 0))],
                positions=[0.0, 1.0],
            )
            canvas.drawOval(
                skia.Rect.MakeXYWH(float(sub_cx - ph_rx), float(ph_cy - ph_ry), float(ph_rx * 2.0), float(ph_ry * 2.0)),
                skia.Paint(Shader=ph_sh, AntiAlias=True),
            )
            col_a = clamp_u8(16 * d * eff_a * skin_lum_fade)
            if col_a > 1:
                for side in (-1.0, 1.0):
                    px_col = sub_cx + side * w * 0.024 * yc
                    col_sh = skia.GradientShader.MakeLinear(
                        points=[(float(px_col), float(y_sub + h * 0.005)), (float(px_col), float(y_sub + h * 0.044))],
                        colors=[_parse_color((*lit_rgb, 0)), _parse_color((*lit_rgb, col_a)), _parse_color((*lit_rgb, 0))],
                        positions=[0.0, 0.55, 1.0],
                    )
                    canvas.drawLine(
                        float(px_col), float(y_sub + h * 0.005),
                        float(px_col + side * w * 0.004 * yc), float(y_sub + h * 0.044),
                        skia.Paint(
                            Shader=col_sh,
                            StrokeWidth=max(0.7, w * 0.0075),
                            StrokeCap=skia.Paint.kRound_Cap,
                            MaskFilter=skia.MaskFilter.MakeBlur(skia.kNormal_BlurStyle, max(0.5, w * 0.005)),
                            AntiAlias=True,
                        ),
                    )

        # 2. Sub-septum cast shadow seated strictly BELOW subnasale (y_sub) so the full septum bridge stays crisp
        w_dir = min(1.0, abs(yaw) / 0.35)
        w_ext = max(0.0, min(1.0, (abs(yaw) - 0.35) / 0.55))
        w_hi = max(0.0, min(1.0, (abs(yaw) - 0.62) / 0.33))
        w_hi_s = w_hi * w_hi * (3.0 - 2.0 * w_hi)
        y_dir = 1.0 if yaw > 0 else (-1.0 if yaw < 0 else 0.0)
        tip_sep_x = float(tip_lob_cx * 0.55 + col_cx * 0.45)
        tip_sep_y = float(y_tip + h * 0.004 * nose_sc)
        sep_dx = float(sub_cx - tip_sep_x)
        sep_dy = float(max(1e-3, y_sub - tip_sep_y))
        sep_rot_deg = -math.degrees(math.atan2(sep_dx, sep_dy))

        cast_a = clamp_u8((24 if is_btn else 34) * d * eff_a)
        if cast_a > 2:
            # C-infinity continuous 3D ray-cast sub-septum shadow along (-lx/lz) proportional to tip overhang
            cast_cx = float(0.72 * sub_cx + 0.28 * tip_lob_cx - (lx / lz) * (z_tip - z_sub) * 0.14 * yc)
            cast_cy = float(y_sub + h * 0.004 * nose_sc)
            cast_rx = max(2.8, tip_lob_rx * 0.74 + w * 0.006)
            cast_ry = max(1.5, h * 0.012 * nose_sc)

            canvas.save()
            canvas.translate(cast_cx, cast_cy)
            if abs(sep_rot_deg) > 0.2:
                canvas.rotate(sep_rot_deg * 0.45)
            canvas.scale(1.0, float(cast_ry / cast_rx))
            cast_sh = skia.GradientShader.MakeRadial(
                center=(0.0, 0.0),
                radius=float(cast_rx),
                colors=[
                    _parse_color((*sh_rgb, cast_a)),
                    _parse_color((*sh_rgb, clamp_u8(cast_a * 0.40))),
                    _parse_color((*sh_rgb, 0)),
                ],
                positions=[0.0, 0.50, 1.0],
            )
            canvas.drawCircle(
                0.0,
                0.0,
                float(cast_rx),
                skia.Paint(
                    Shader=cast_sh,
                    MaskFilter=skia.MaskFilter.MakeBlur(skia.kNormal_BlurStyle, max(0.8, w * 0.006)),
                    AntiAlias=True,
                ),
            )
            canvas.restore()

        # 3. 3D-normal-shaded nasal side planes (mirror-symmetric at yaw=0, smoothly 3D-lit across yaw turns)
        wall_base = (52 if is_btn else 72) * d * eff_a
        lit_wall_rgb = (
            clamp_u8(sh_rgb[0] * 0.78 + mid_rgb[0] * 0.22),
            clamp_u8(sh_rgb[1] * 0.78 + mid_rgb[1] * 0.22),
            clamp_u8(sh_rgb[2] * 0.78 + mid_rgb[2] * 0.22),
        )
        # Slope angle (~48 deg) of left/right nasal bridge walls relative to face Z plane
        sin_n, cos_n = 0.743, 0.669
        # C-infinity continuous dorsal crest light shift & Lambertian nasal side-wall shading across ALL yaws
        crest_off = lx * br_w * 0.18 * yc
        if wall_base > 2:
            for side in (-1.0, 1.0):
                # Rotate 3D nasal wall normal by head_yaw so Lambertian light & self-occlusion track true geometry
                nx_3 = side * sin_n
                nz_3 = cos_n
                nx_rot = nx_3 * yc + nz_3 * ys
                nz_rot = -nx_3 * ys + nz_3 * yc
                if nz_rot <= 0.14:
                    continue
                far_fade = max(0.0, min(1.0, (nz_rot - 0.14) / 0.48))
                ndotl = nx_rot * lx + nz_rot * lz
                lit_s = max(0.0, min(1.0, (ndotl - 0.24) / 0.56))
                lit_t = lit_s * lit_s * (3.0 - 2.0 * lit_s)
                col_t = 0.35 + 0.65 * lit_t
                col_plane = (
                    clamp_u8(sh_rgb[0] * (1.0 - col_t) + lit_wall_rgb[0] * col_t),
                    clamp_u8(sh_rgb[1] * (1.0 - col_t) + lit_wall_rgb[1] * col_t),
                    clamp_u8(sh_rgb[2] * (1.0 - col_t) + lit_wall_rgb[2] * col_t),
                )
                mag_lit = 0.70 * (1.0 - w_ext) + 0.52 * w_ext
                mag_sh_dir = 0.78 + 0.22 * max(0.0, min(1.0, (0.50 - ndotl) / 0.85))
                mag_lit_dir = mag_lit + 0.10 * max(0.0, min(1.0, 1.0 - ndotl))
                mag = mag_sh_dir * (1.0 - lit_t) + mag_lit_dir * lit_t
                a_wall = clamp_u8(wall_base * mag * far_fade)
                if a_wall <= 2:
                    continue

                outer_ala = wing_x_l if side < 0 else wing_x_r
                t_far_clamp = max(0.0, min(1.0, (side * yaw - 0.12) / 0.48))
                t_far_s = t_far_clamp * t_far_clamp * (3.0 - 2.0 * t_far_clamp)

                cheek_mid_raw = mid_cx + side * br_w * 1.24 * yc * (0.25 + 0.75 * far_fade)
                cheek_sup_raw = supra_cx + side * br_w * 1.48 * yc * (0.25 + 0.75 * far_fade)
                sil_mid_cap = proj(side * br_w * 0.56, z_mid)
                sil_sup_cap = proj(side * (br_w * 0.58 + r_tip_x * 0.30), z_supra)
                if side > 0:
                    cheek_mid_x = cheek_mid_raw * (1.0 - t_far_s) + min(cheek_mid_raw, sil_mid_cap) * t_far_s
                    cheek_supra_x = cheek_sup_raw * (1.0 - t_far_s) + min(cheek_sup_raw, sil_sup_cap) * t_far_s
                else:
                    cheek_mid_x = cheek_mid_raw * (1.0 - t_far_s) + max(cheek_mid_raw, sil_mid_cap) * t_far_s
                    cheek_supra_x = cheek_sup_raw * (1.0 - t_far_s) + max(cheek_sup_raw, sil_sup_cap) * t_far_s

                # Inner ridge boundary aligns continuously with the key-lit dorsal crest
                t_ridge = max(0.0, min(1.0, (side * yaw + 0.15) / 0.40))
                ridge_pull = crest_off + side * br_w * 0.18 * yc * (1.0 - t_ridge)
                in_glab_x = glab_cx + crest_off * 0.6 + side * br_w * (2.10 - 1.30 * t_ridge) * yc * (0.30 + 0.70 * far_fade)
                in_root_x = root_cx + ridge_pull * 0.75
                in_mid_x = mid_cx + ridge_pull
                in_supra_x = supra_cx + ridge_pull * 1.05

                brow_outer_raw = glab_cx + side * br_w * 2.45 * yc * (0.25 + 0.75 * far_fade)
                radix_outer_raw = root_cx + side * br_w * 0.78 * yc * (0.25 + 0.75 * far_fade)
                brow_outer_x = brow_outer_raw * (1.0 - t_far_s) + (glab_cx + side * br_w * 0.45) * t_far_s
                radix_outer_x = radix_outer_raw * (1.0 - t_far_s) + proj(side * br_w * 0.40, z_root) * t_far_s

                low_in_x = tip_lob_cx * 0.62 + col_cx * 0.38 + ridge_pull * 0.55
                y_ala_w = y_ala - h * 0.005 * t_far_s * w_hi_s
                p_wall = skia.Path()
                p_wall.moveTo(float(in_glab_x), float(y_glab))
                p_wall.quadTo(float(in_root_x), float(y_root), float(in_mid_x), float(y_mid))
                p_wall.quadTo(float(in_supra_x), float(y_supra), float(low_in_x), float(y_ala_w))
                p_wall.quadTo(float((low_in_x + outer_ala) * 0.5), float(y_ala_w + h * 0.004 * (1.0 - 0.6 * t_far_s)), float(outer_ala), float(y_ala_w))
                p_wall.cubicTo(
                    float(outer_ala + side * w * 0.002 * far_fade * (1.0 - t_far_s)), float(y_supra + h * 0.015),
                    float(cheek_supra_x), float(y_supra - h * 0.012),
                    float(cheek_mid_x), float(y_mid),
                )
                p_wall.quadTo(float(radix_outer_x), float(y_root), float(brow_outer_x), float(y_glab))
                p_wall.close()

                # Align gradient axis perpendicular to the tilted nasal bridge so diagonal yaws show zero ridge edge
                tx_r = in_supra_x - in_root_x
                ty_r = max(1e-3, y_supra - y_root)
                len_r = math.hypot(tx_r, ty_r)
                nx_g = side * (ty_r / len_r)
                ny_g = -side * (tx_r / len_r)
                grad_end_x = outer_ala + side * w * 0.012 * far_fade * (1.0 - 0.6 * t_far_s)
                slope_end_x = cheek_mid_x * 0.52 + grad_end_x * 0.48
                grad_span = max(2.2, abs(slope_end_x - in_mid_x) * (ty_r / len_r))
                p_grad0 = (float(in_mid_x - nx_g * w * 0.002), float(y_mid - ny_g * w * 0.002))
                p_grad1 = (float(in_mid_x + nx_g * grad_span), float(y_mid + ny_g * grad_span))
                crest_soft = 0.24 * (1.0 - 0.55 * w_ext)
                horiz_sh = skia.GradientShader.MakeLinear(
                    points=[p_grad0, p_grad1],
                    colors=[
                        _parse_color((*col_plane, clamp_u8(a_wall * crest_soft))),
                        _parse_color((*col_plane, a_wall)),
                        _parse_color((*col_plane, clamp_u8(a_wall * 0.42))),
                        _parse_color((*col_plane, 0)),
                    ],
                    positions=[0.0, 0.22, 0.58, 1.0],
                )
                v_top_a = clamp_u8(44 + 74 * w_dir)
                v_mid_a = clamp_u8(168 + 87 * w_dir)
                vert_mask = skia.GradientShader.MakeLinear(
                    points=[(float(mid_cx), float(y_glab)), (float(mid_cx), float(y_ala))],
                    colors=[
                        skia.ColorSetARGB(0, 255, 255, 255),
                        skia.ColorSetARGB(v_top_a, 255, 255, 255),
                        skia.ColorSetARGB(v_mid_a, 255, 255, 255),
                        skia.ColorSetARGB(232, 255, 255, 255),
                    ],
                    positions=[0.0, 0.25 - 0.05 * w_dir, 0.60 - 0.06 * w_dir, 1.0],
                )
                g_wall = skia.Shaders.Blend(skia.BlendMode.kDstIn, horiz_sh, vert_mask)
                canvas.drawPath(
                    p_wall,
                    skia.Paint(
                        Shader=g_wall,
                        MaskFilter=skia.MaskFilter.MakeBlur(skia.kNormal_BlurStyle, max(0.90, w * (0.0115 * (0.45 + 0.55 * far_fade)))),
                        AntiAlias=True,
                    ),
                )

                # Soft supra-alar anatomical dimple separating the rounded tip sphere from wide alar wing cushions
                if far_fade > 0.45:
                    dim_cx = float((tip_lob_cx + outer_ala) * 0.52)
                    dim_cy = float(y_supra + h * 0.014 * nose_sc)
                    dim_rx = max(1.6, w * 0.022 * nose_w_sc * max(0.55, yc))
                    dim_ry = max(1.2, h * 0.016 * nose_sc)
                    dim_a = clamp_u8(a_wall * 0.42 * (1.0 - 0.52 * w_hi_s))
                    dim_sh = skia.GradientShader.MakeRadial(
                        center=(dim_cx, dim_cy),
                        radius=float(dim_rx),
                        colors=[_parse_color((*col_plane, dim_a)), _parse_color((*col_plane, 0))],
                        positions=[0.0, 1.0],
                    )
                    canvas.drawOval(
                        skia.Rect.MakeXYWH(float(dim_cx - dim_rx), float(dim_cy - dim_ry), float(dim_rx * 2.0), float(dim_ry * 2.0)),
                        skia.Paint(Shader=dim_sh, AntiAlias=True),
                    )

        # 4. Gentle underside tip shading positioned on the lower tip lobule above the septum & nostrils
        base_sh_a = clamp_u8((24 if is_btn else 34) * d * eff_a)
        if base_sh_a > 2:
            u_cx = float(tip_lob_cx * 0.58 + col_cx * 0.42)
            u_cy = float(y_tip + h * 0.009 * nose_sc)
            u_rx = max(2.4, tip_lob_rx * 0.78)
            u_ry = max(1.4, h * 0.012 * nose_sc)
            canvas.save()
            canvas.translate(u_cx, u_cy)
            canvas.scale(1.0, float(u_ry / u_rx))
            under_sh = skia.GradientShader.MakeRadial(
                center=(0.0, 0.0),
                radius=float(u_rx),
                colors=[
                    _parse_color((*sh_rgb, base_sh_a)),
                    _parse_color((*mid_rgb, clamp_u8(base_sh_a * 0.46))),
                    _parse_color((*mid_rgb, 0)),
                ],
                positions=[0.0, 0.52, 1.0],
            )
            canvas.drawCircle(0.0, 0.0, float(u_rx), skia.Paint(Shader=under_sh, AntiAlias=True))
            canvas.restore()

        # Warm subsurface blood-glow along tip & alae (tracks 3D tip ellipsoid center)
        sss_a = clamp_u8(22 * d * eff_a)
        if sss_a > 1:
            sss_rx = max(2.6, tip_lob_rx + w * 0.012 * yc)
            sss_ry = max(2.0, h * 0.026 * nose_sc)
            sss_cy = float(y_tip + h * 0.005 * nose_sc)
            sss_sh = skia.GradientShader.MakeRadial(
                center=(float(tip_lob_cx), sss_cy),
                radius=float(sss_rx),
                colors=[_parse_color((*sss_rgb, sss_a)), _parse_color((*sss_rgb, 0))],
                positions=[0.0, 1.0],
            )
            canvas.drawOval(
                skia.Rect.MakeXYWH(float(tip_lob_cx - sss_rx), float(sss_cy - sss_ry), float(sss_rx * 2.0), float(sss_ry * 2.0)),
                skia.Paint(Shader=sss_sh, AntiAlias=True),
            )

        # 5. Refined rounded 3D alar wing cushions, thinner tucked nostrils, sills, and soft C-curved creases
        nos_a = clamp_u8((114 if is_btn else 138) * d * eff_a)
        ala_a = clamp_u8((64 if is_btn else 84) * d * eff_a)
        col_half_3d = w * 0.019 * nose_w_sc * nose_sc
        for side in (-1.0, 1.0):
            # True 3D foreshortening of wing & nostril normal across yaw without collapsing the far nostril
            turn_far = max(0.0, side * yaw)
            nz_nostril = max(0.32, min(1.0, -side * 0.24 * ys + 0.97 * yc))
            vis = max(0.42, min(1.0, 1.0 - turn_far * 0.52))
            vis_nos = max(0.46, min(1.0, nz_nostril))
            wing_x = wing_x_l if side < 0 else wing_x_r
            t_far_nos = max(0.0, min(1.0, (turn_far - 0.25) / 0.70))
            t_far_s = t_far_nos * t_far_nos * (3.0 - 2.0 * t_far_nos)

            # 5a. Soft rounded dome light on outer alar wing cushion
            if vis > 0.18:
                # Smooth continuous Lambertian dome brightness on outer alar wing cushions
                dome_k = 0.86 + 0.14 * max(-1.0, min(1.0, side * lx * 1.45))
                wing_dome_a = clamp_u8((46 if is_btn else 60) * d * eff_a * vis * skin_lum_fade * dome_k * (1.0 - 0.35 * t_far_s))
                if wing_dome_a > 2:
                    wd_cx = float(proj(side * wing_base_x, wing_z) - side * w * 0.002 * yc)
                    wd_cy = float(y_ala - h * 0.005 * nose_sc)
                    wd_rx = max(2.0, w * 0.030 * nose_w_sc * nose_sc * (0.58 + 0.42 * vis))
                    wd_ry = max(2.0, h * 0.023 * nose_sc)
                    wd_sh = skia.GradientShader.MakeRadial(
                        center=(wd_cx, wd_cy),
                        radius=float(max(wd_rx, wd_ry)),
                        colors=[_parse_color((*lit_rgb, wing_dome_a)), _parse_color((*lit_rgb, 0))],
                        positions=[0.0, 1.0],
                    )
                    canvas.drawOval(
                        skia.Rect.MakeXYWH(float(wd_cx - wd_rx), float(wd_cy - wd_ry), float(wd_rx * 2.0), float(wd_ry * 2.0)),
                        skia.Paint(Shader=wd_sh, AntiAlias=True),
                    )

            # 5b. True 3D-projected dual nostrils tucked cleanly inside the slimmer septum-to-ala span
            if vis_nos > 0.15 and nos_a > 2:
                nos_vis_a = max(0.55, 1.0 - 0.38 * t_far_s)
                nx_in = proj(side * col_half_3d * (1.12 - 0.06 * t_far_s), z_col * 0.65 + z_sub * 0.35)
                nx_pk = proj(side * w * (0.042 if is_btn else 0.046) * nose_w_sc * nose_sc, z_col * 0.45 + z_ala * 0.55)
                nx_out = proj(side * w * (0.066 if is_btn else 0.072) * nose_w_sc * nose_sc, z_ala * 0.80 + z_sub * 0.20)
                ny_mid = y_tip + h * (0.0175 - 0.0012 * turn_far) * nose_sc
                nos_h = max(1.3, h * (0.0145 if is_btn else 0.0165) * nose_sc * (0.72 + 0.28 * vis_nos))

                p_nos = skia.Path()
                p_nos.moveTo(float(nx_in), float(ny_mid - nos_h * 0.08))
                p_nos.quadTo(
                    float(nx_pk),
                    float(ny_mid - nos_h * 1.08),
                    float(nx_out),
                    float(ny_mid + nos_h * (0.08 - 0.05 * turn_far)),
                )
                p_nos.quadTo(
                    float((nx_in + nx_out) * 0.50),
                    float(ny_mid + nos_h * 0.78),
                    float(nx_in),
                    float(ny_mid - nos_h * 0.08),
                )
                p_nos.close()

                nos_sh = skia.GradientShader.MakeLinear(
                    points=[(float(nx_in), float(ny_mid - nos_h * 1.05)), (float(nx_out), float(ny_mid + nos_h * 0.82))],
                    colors=[
                        _parse_color((*umb_rgb, clamp_u8(nos_a * nos_vis_a))),
                        _parse_color((*umb_rgb, clamp_u8(nos_a * nos_vis_a * 0.70))),
                        _parse_color((*sh_rgb, clamp_u8(nos_a * nos_vis_a * 0.28))),
                    ],
                    positions=[0.0, 0.50, 1.0],
                )
                canvas.drawPath(
                    p_nos,
                    skia.Paint(
                        Shader=nos_sh,
                        MaskFilter=skia.MaskFilter.MakeBlur(skia.kNormal_BlurStyle, max(0.28, w * 0.0019 * (0.65 + 0.35 * vis_nos))),
                        AntiAlias=True,
                    ),
                )

                # Anatomical nostril sill seated cleanly below the cavity opening
                sill_a = clamp_u8((82 if is_btn else 98) * eff_a * vis_nos * (1.0 - 0.42 * t_far_s))
                if sill_a > 4:
                    sill_cx = float((nx_in + nx_out) * 0.50)
                    sill_cy = float(ny_mid + nos_h * 1.08)
                    sill_rx = max(1.6, abs(nx_out - nx_in) * 0.60)
                    sill_ry = max(0.9, nos_h * 0.40)
                    sill_col = (
                        clamp_u8(r * 0.78 + lit_rgb[0] * 0.22),
                        clamp_u8(g * 0.78 + lit_rgb[1] * 0.22),
                        clamp_u8(b * 0.78 + lit_rgb[2] * 0.22),
                    )
                    sill_sh = skia.GradientShader.MakeRadial(
                        center=(sill_cx, sill_cy),
                        radius=float(max(sill_rx, sill_ry)),
                        colors=[_parse_color((*sill_col, sill_a)), _parse_color((*sill_col, 0))],
                        positions=[0.0, 1.0],
                    )
                    canvas.drawOval(
                        skia.Rect.MakeXYWH(float(sill_cx - sill_rx), float(sill_cy - sill_ry), float(sill_rx * 2.0), float(sill_ry * 2.0)),
                        skia.Paint(Shader=sill_sh, AntiAlias=True),
                    )

                # Dedicated left/right nostril lower shadow lines framing both flanks of the septum
                n_line_a = clamp_u8((66 if is_btn else 84) * d * eff_a * nos_vis_a)
                if n_line_a > 3:
                    nl_in_x = nx_in - side * w * 0.001 * yc
                    nl_mid_x = (nx_in + nx_out) * 0.50
                    nl_out_x = nx_out + side * w * 0.003 * yc
                    nl_in_y = ny_mid + nos_h * 0.42
                    nl_mid_y = ny_mid + nos_h * 0.88
                    nl_out_y = ny_mid + nos_h * 0.46
                    p_nline = skia.Path()
                    p_nline.moveTo(float(nl_in_x), float(nl_in_y))
                    p_nline.quadTo(float(nl_mid_x), float(nl_mid_y), float(nl_out_x), float(nl_out_y))
                    nline_sh = skia.GradientShader.MakeLinear(
                        points=[(float(nl_in_x), float(nl_in_y)), (float(nl_out_x), float(nl_out_y))],
                        colors=[
                            _parse_color((*sh_rgb, 0)),
                            _parse_color((*sh_rgb, clamp_u8(n_line_a * 0.92))),
                            _parse_color((*sh_rgb, n_line_a)),
                            _parse_color((*sh_rgb, 0)),
                        ],
                        positions=[0.0, 0.34, 0.66, 1.0],
                    )
                    canvas.drawPath(
                        p_nline,
                        skia.Paint(
                            Shader=nline_sh,
                            Style=skia.Paint.kStroke_Style,
                            StrokeWidth=max(0.70, w * (0.0082 if is_btn else 0.0095) * (0.72 + 0.28 * vis_nos)),
                            StrokeCap=skia.Paint.kRound_Cap,
                            MaskFilter=skia.MaskFilter.MakeBlur(skia.kNormal_BlurStyle, max(0.28, w * 0.0025 * (0.65 + 0.35 * vis_nos))),
                            AntiAlias=True,
                        ),
                    )

            # 5c. Smooth rounded C-curved alar-cheek crease wrapping naturally beneath the alar wing
            if vis > 0.16 and ala_a > 2:
                ala_vis_a = max(0.32, min(1.0, 1.0 - 0.60 * t_far_s))
                cr_top_x = wing_x - side * w * 0.012 * vis
                cr_top_y = y_ala - h * 0.020 * nose_sc
                cr_c1_x = wing_x + side * w * 0.004 * vis
                cr_c1_y = y_ala - h * 0.010 * nose_sc
                cr_c2_x = wing_x + side * w * 0.004 * vis
                cr_c2_y = y_ala + h * 0.011 * nose_sc
                cr_bot_x = proj(side * w * (0.056 if is_btn else 0.062) * nose_w_sc * nose_sc, z_ala * 0.85 + z_sub * 0.15)
                cr_bot_y = y_ala + h * 0.0165 * nose_sc

                p_ala = skia.Path()
                p_ala.moveTo(float(cr_top_x), float(cr_top_y))
                p_ala.cubicTo(float(cr_c1_x), float(cr_c1_y), float(cr_c2_x), float(cr_c2_y), float(cr_bot_x), float(cr_bot_y))

                ala_grad = skia.GradientShader.MakeLinear(
                    points=[(float(cr_top_x), float(cr_top_y)), (float(cr_bot_x), float(cr_bot_y))],
                    colors=[
                        _parse_color((*sh_rgb, 0)),
                        _parse_color((*sh_rgb, clamp_u8(ala_a * 0.92 * ala_vis_a))),
                        _parse_color((*sh_rgb, clamp_u8(ala_a * ala_vis_a))),
                        _parse_color((*sh_rgb, 0)),
                    ],
                    positions=[0.0, 0.35, 0.70, 1.0],
                )
                canvas.drawPath(
                    p_ala,
                    skia.Paint(
                        Shader=ala_grad,
                        Style=skia.Paint.kStroke_Style,
                        StrokeWidth=max(0.85, w * (0.0085 if is_btn else 0.0105) * (0.75 + 0.25 * vis)),
                        StrokeCap=skia.Paint.kRound_Cap,
                        MaskFilter=skia.MaskFilter.MakeBlur(skia.kNormal_BlurStyle, max(0.32, w * 0.0032)),
                        AntiAlias=True,
                    ),
                )

        # 6. Light-aware 3/4 yaw anatomical brow-to-tip profile contour (stops cleanly on tip lobule above septum)
        abs_y = abs(yaw)
        if abs_y > 0.22:
            t_prof = max(0.0, min(1.0, (abs_y - 0.22) / 0.58))
            t_smooth = t_prof * t_prof * (3.0 - 2.0 * t_prof)
            lit_prof_k = max(0.56, min(0.84, 0.70 - 0.16 * y_dir * kx))
            prof_a = clamp_u8((24 if is_btn else 36) * d * eff_a * t_smooth * lit_prof_k)
            if prof_a > 2:
                far_tip_x = tip_lob_cx + y_dir * tip_lob_rx * 0.96
                y_prof_top = y_glab * 0.55 + y_root * 0.45
                x_prof_top = glab_cx + y_dir * br_w * 1.15 * yc
                x_prof_root = proj(y_dir * br_w * 0.42, z_root)
                x_prof_mid = proj(y_dir * br_w * 0.48, z_mid)
                x_prof_sup = proj(y_dir * (br_w * 0.52 + r_tip_x * 0.32), z_supra)
                tip_curl_x = tip_lob_cx + y_dir * tip_lob_rx * 0.18
                tip_curl_y = y_tip + h * 0.011 * nose_sc
                p_prof = skia.Path()
                p_prof.moveTo(float(x_prof_top), float(y_prof_top))
                p_prof.quadTo(float(x_prof_root), float(y_root), float(x_prof_mid), float(y_mid))
                p_prof.quadTo(float(x_prof_sup), float(y_supra), float(far_tip_x), float(y_tip))
                p_prof.quadTo(
                    float(far_tip_x - y_dir * tip_lob_rx * 0.10), float(y_tip + h * 0.010 * nose_sc),
                    float(tip_curl_x), float(tip_curl_y),
                )
                prof_grad = skia.GradientShader.MakeLinear(
                    points=[(float(x_prof_top), float(y_prof_top)), (float(tip_curl_x), float(tip_curl_y))],
                    colors=[
                        _parse_color((*sh_rgb, 0)),
                        _parse_color((*sh_rgb, clamp_u8(prof_a * 0.34))),
                        _parse_color((*sh_rgb, clamp_u8(prof_a * 0.80))),
                        _parse_color((*sh_rgb, prof_a)),
                        _parse_color((*sh_rgb, 0)),
                    ],
                    positions=[0.0, 0.24, 0.54, 0.78, 1.0],
                )
                prof_halo_grad = skia.GradientShader.MakeLinear(
                    points=[(float(x_prof_top), float(y_prof_top)), (float(tip_curl_x), float(tip_curl_y))],
                    colors=[
                        _parse_color((*sh_rgb, 0)),
                        _parse_color((*sh_rgb, clamp_u8(prof_a * 0.24))),
                        _parse_color((*sh_rgb, clamp_u8(prof_a * 0.46))),
                        _parse_color((*sh_rgb, 0)),
                    ],
                    positions=[0.0, 0.28, 0.72, 1.0],
                )
                canvas.drawPath(
                    p_prof,
                    skia.Paint(
                        Shader=prof_halo_grad,
                        Style=skia.Paint.kStroke_Style,
                        StrokeWidth=max(1.3, w * (0.014 if is_btn else 0.0165)),
                        StrokeCap=skia.Paint.kRound_Cap,
                        MaskFilter=skia.MaskFilter.MakeBlur(skia.kNormal_BlurStyle, max(0.95, w * 0.0105)),
                        AntiAlias=True,
                    ),
                )
                canvas.drawPath(
                    p_prof,
                    skia.Paint(
                        Shader=prof_grad,
                        Style=skia.Paint.kStroke_Style,
                        StrokeWidth=max(0.75, w * (0.0068 if is_btn else 0.0080)),
                        StrokeCap=skia.Paint.kRound_Cap,
                        MaskFilter=skia.MaskFilter.MakeBlur(skia.kNormal_BlurStyle, max(0.70, w * 0.0068)),
                        AntiAlias=True,
                    ),
                )

        # Prominent 3D sculpted nasal septum / columella bridge seamlessly joining tip underside -> subnasale (y_sub)
        tip_join_x = float(tip_lob_cx * 0.65 + col_cx * 0.35 + ys * r_tip_z * 0.18)
        tip_join_y = float(y_tip + h * 0.002 * nose_sc)
        col_w_top = max(1.8, tip_lob_rx * 0.56)
        col_w_mid = max(1.3, math.hypot(w * 0.017 * nose_w_sc * yc, w * 0.011 * nose_sc * ys))
        col_w_bot = max(1.1, col_w_mid * 0.88)
        y_col_bot = float(y_sub - h * 0.001 * nose_sc)
        y_col_mid = float(y_tip + h * 0.020 * nose_sc)

        # Normal perpendicular to the local (tip_join -> subnasale) axis for smooth cross-sectional taper
        sep_dx_full = float(sub_cx - tip_join_x)
        sep_dy_full = float(max(1e-3, y_col_bot - tip_join_y))
        sep_len_full = math.hypot(sep_dx_full, sep_dy_full)
        sn_x = sep_dy_full / sep_len_full
        sn_y = -sep_dx_full / sep_len_full

        p_sep = skia.Path()
        p_sep.moveTo(float(tip_join_x - sn_x * col_w_top), float(tip_join_y - sn_y * col_w_top))
        p_sep.quadTo(
            float(col_cx - sn_x * col_w_mid), float(y_col_mid - sn_y * col_w_mid),
            float(sub_cx - sn_x * col_w_bot), float(y_col_bot - sn_y * col_w_bot),
        )
        p_sep.quadTo(
            float(sub_cx), float(y_sub + h * 0.004 * nose_sc),
            float(sub_cx + sn_x * col_w_bot), float(y_col_bot + sn_y * col_w_bot),
        )
        p_sep.quadTo(
            float(col_cx + sn_x * col_w_mid), float(y_col_mid + sn_y * col_w_mid),
            float(tip_join_x + sn_x * col_w_top), float(tip_join_y + sn_y * col_w_top),
        )
        p_sep.close()

        # Soft skin-matched columella body fading naturally into upper lip (no dark outline border)
        sep_body_sh = skia.GradientShader.MakeLinear(
            points=[(float(tip_join_x), float(tip_join_y)), (float(sub_cx), float(y_sub + h * 0.005 * nose_sc))],
            colors=[
                _parse_color((*self.color[:3], clamp_u8(210 * eff_a))),
                _parse_color((*self.color[:3], clamp_u8(235 * eff_a))),
                _parse_color((*self.color[:3], clamp_u8(165 * eff_a))),
                _parse_color((*self.color[:3], 0)),
            ],
            positions=[0.0, 0.45, 0.80, 1.0],
        )
        canvas.drawPath(
            p_sep,
            skia.Paint(
                Shader=sep_body_sh,
                MaskFilter=skia.MaskFilter.MakeBlur(skia.kNormal_BlurStyle, max(0.55, w * 0.0042)),
                AntiAlias=True,
            ),
        )

        col_hi_a = clamp_u8((46 if is_btn else 60) * d * eff_a * skin_lum_fade)
        if col_hi_a > 2:
            # Subtle warm highlight along columella crest (wider & softer so it blends cleanly into tip & philtrum)
            p_sep_hi = skia.Path()
            p_sep_hi.moveTo(float(tip_join_x), float(tip_join_y + h * 0.004 * nose_sc))
            p_sep_hi.quadTo(float(col_cx), float(y_col_mid), float(sub_cx), float(y_col_bot))
            sep_hi_sh = skia.GradientShader.MakeLinear(
                points=[(float(tip_join_x), float(tip_join_y + h * 0.004 * nose_sc)), (float(sub_cx), float(y_sub))],
                colors=[
                    _parse_color((*lit_rgb, clamp_u8(col_hi_a * 0.55))),
                    _parse_color((*lit_rgb, col_hi_a)),
                    _parse_color((*lit_rgb, clamp_u8(col_hi_a * 0.45))),
                    _parse_color((*lit_rgb, 0)),
                ],
                positions=[0.0, 0.35, 0.72, 1.0],
            )
            canvas.drawPath(
                p_sep_hi,
                skia.Paint(
                    Shader=sep_hi_sh,
                    Style=skia.Paint.kStroke_Style,
                    StrokeWidth=max(1.2, col_w_mid * 1.15),
                    StrokeCap=skia.Paint.kRound_Cap,
                    MaskFilter=skia.MaskFilter.MakeBlur(skia.kNormal_BlurStyle, max(0.55, w * 0.0040)),
                    AntiAlias=True,
                ),
            )

        # 7. Full-height tapered dorsal bridge sheen dissolving gradually toward eyebrows + continuous tip bridge glow
        hi_a = clamp_u8((52 if is_btn else 70) * d * eff_a * skin_lum_fade)
        if hi_a > 2:
            hx_shift = crest_off
            w_hi_glab = max(1.0, w * (0.015 if is_btn else 0.018) * yc)
            w_hi_root = max(0.55, w * (0.0055 if is_btn else 0.0070))
            w_hi_mid = max(0.75, w * (0.0085 if is_btn else 0.0105))
            w_hi_sup = max(0.95, w * (0.0115 if is_btn else 0.0145))
            dorsum_tip_x = tip_lob_cx * 0.55 + supra_cx * 0.45 + hx_shift
            dorsum_tip_y = y_tip - h * 0.003 * nose_sc

            p_dorsum = skia.Path()
            p_dorsum.moveTo(float(glab_cx + hx_shift - w_hi_glab), float(y_glab + h * 0.004))
            p_dorsum.quadTo(float(root_cx + hx_shift - w_hi_root), float(y_root), float(mid_cx + hx_shift - w_hi_mid), float(y_mid))
            p_dorsum.quadTo(float(supra_cx + hx_shift - w_hi_sup), float(y_supra), float(dorsum_tip_x - w_hi_sup), float(dorsum_tip_y))
            p_dorsum.lineTo(float(dorsum_tip_x + w_hi_sup), float(dorsum_tip_y))
            p_dorsum.quadTo(float(supra_cx + hx_shift + w_hi_sup), float(y_supra), float(mid_cx + hx_shift + w_hi_mid), float(y_mid))
            p_dorsum.quadTo(float(root_cx + hx_shift + w_hi_root), float(y_root), float(glab_cx + hx_shift + w_hi_glab), float(y_glab + h * 0.004))
            p_dorsum.close()

            dorsum_sh = skia.GradientShader.MakeLinear(
                points=[(float(glab_cx), float(y_glab + h * 0.004)), (float(dorsum_tip_x), float(dorsum_tip_y))],
                colors=[
                    _parse_color((*lit_rgb, 0)),
                    _parse_color((*lit_rgb, clamp_u8(hi_a * 0.42))),
                    _parse_color((*lit_rgb, clamp_u8(hi_a * 0.92))),
                    _parse_color((*lit_rgb, clamp_u8(hi_a * 0.65))),
                ],
                positions=[0.0, 0.25, 0.58, 1.0],
            )
            canvas.drawPath(
                p_dorsum,
                skia.Paint(
                    Shader=dorsum_sh,
                    MaskFilter=skia.MaskFilter.MakeBlur(skia.kNormal_BlurStyle, max(0.9, w * 0.0095)),
                    AntiAlias=True,
                ),
            )

            # Soft spherical rounded apex (tip) lobule glow + tight skin catchlight (C-infinity smooth under key light)
            nt_cx = float(tip_lob_cx + lx * r_tip_x * 0.16 * yc + ys * r_tip_z * 0.42)
            nt_cy = float(y_tip - h * 0.001 * nose_sc)
            nt_rx = max(2.4, tip_lob_rx * 0.82)
            nt_ry = max(2.2, h * (0.025 if is_btn else 0.024) * nose_sc)
            nt_sh = skia.GradientShader.MakeRadial(
                center=(nt_cx, nt_cy),
                radius=float(nt_rx),
                colors=[_parse_color((*lit_rgb, clamp_u8(hi_a * 1.15))), _parse_color((*lit_rgb, 0))],
                positions=[0.0, 1.0],
            )
            canvas.drawOval(
                skia.Rect.MakeXYWH(float(nt_cx - nt_rx), float(nt_cy - nt_ry), float(nt_rx * 2.0), float(nt_ry * 2.0)),
                skia.Paint(Shader=nt_sh, AntiAlias=True),
            )

            spec_rx, spec_ry = max(1.0, nt_rx * 0.48), max(0.8, nt_ry * 0.46)
            spec_cx, spec_cy = float(nt_cx + lx * nt_rx * 0.12), float(nt_cy + ly * nt_ry * 0.14)
            spec_sh = skia.GradientShader.MakeRadial(
                center=(spec_cx, spec_cy),
                radius=float(spec_rx),
                colors=[_parse_color((*lit_rgb, clamp_u8(hi_a * 0.95))), _parse_color((*lit_rgb, 0))],
                positions=[0.0, 1.0],
            )
            canvas.drawOval(
                skia.Rect.MakeXYWH(float(spec_cx - spec_rx), float(spec_cy - spec_ry), float(spec_rx * 2.0), float(spec_ry * 2.0)),
                skia.Paint(Shader=spec_sh, AntiAlias=True),
            )

        canvas.restore()


def _draw_facial_hair(
    canvas: skia.Canvas,
    head_path: skia.Path,
    pts: List[Tuple[float, float]],
    w: float,
    h: float,
    eff_a: float,
    head_yaw: float,
    jaw_drop: float,
    head_pitch: float,
    cfg: Optional[Any],
) -> None:
    """Renders yaw-aware parametric facial hair (stubble, mustache, goatee, short/full beard)."""
    if cfg is None or eff_a <= 0.01:
        return
    style = str(getattr(cfg, "facial_hair_style", "none") or "none").strip().lower()
    if style in ("", "none"):
        return
    raw_dens = float(getattr(cfg, "facial_hair_density", 0.0))
    dens = max(0.0, min(1.0, raw_dens if raw_dens > 1e-4 else 0.72))
    if dens <= 0.01:
        return
    fh_len = max(0.0, min(1.0, float(getattr(cfg, "facial_hair_length", 0.0))))
    custom_col = getattr(cfg, "facial_hair_color", None)
    if custom_col is not None:
        hr, hg, hb = clamp_u8(custom_col[0]), clamp_u8(custom_col[1]), clamp_u8(custom_col[2])
    elif hasattr(cfg, "get_hair_rgb"):
        hr, hg, hb = cfg.get_hair_rgb()
    else:
        hr, hg, hb = (55, 38, 25)
    fh_rgb = (hr, hg, hb)
    fh_dark = shade_rgb(fh_rgb, 0.76)

    yaw_r = max(-1.0, min(1.0, float(head_yaw))) * 0.48
    yc, ys = math.cos(yaw_r), math.sin(yaw_r)
    mouth_off = float(getattr(cfg, "mouth_y_offset", 0.0))
    pitch_dy = -max(-0.5, min(0.5, float(head_pitch))) * (h * 0.026)
    mouth_y = h * (0.315 + mouth_off) + pitch_dy
    jaw_dy = jaw_drop * h * 0.075
    cx_front = w * 0.335 * ys

    def _draw_mustache_shape(alpha_mul: float) -> None:
        ma = clamp_u8(232 * dens * alpha_mul * eff_a)
        if ma <= 2:
            return
        mw = w * (0.145 + 0.040 * fh_len) * max(0.68, yc)
        mh = h * (0.030 + 0.020 * fh_len)
        my = mouth_y - h * 0.044
        mx = cx_front
        mp = skia.Path()
        mp.moveTo(float(mx), float(my - mh * 0.22))
        mp.cubicTo(float(mx + mw * 0.36), float(my - mh * 0.75), float(mx + mw * 0.88), float(my - mh * 0.15), float(mx + mw), float(my + mh * (0.65 + 0.45 * fh_len)))
        mp.cubicTo(float(mx + mw * 0.62), float(my + mh * 0.42), float(mx + mw * 0.24), float(my + mh * 0.18), float(mx), float(my + mh * 0.14))
        mp.cubicTo(float(mx - mw * 0.24), float(my + mh * 0.18), float(mx - mw * 0.62), float(my + mh * 0.42), float(mx - mw), float(my + mh * (0.65 + 0.45 * fh_len)))
        mp.cubicTo(float(mx - mw * 0.88), float(my - mh * 0.15), float(mx - mw * 0.36), float(my - mh * 0.75), float(mx), float(my - mh * 0.22))
        mp.close()
        grad = skia.GradientShader.MakeLinear(
            points=[skia.Point(float(mx), float(my - mh)), skia.Point(float(mx), float(my + mh * 1.2))],
            colors=[_parse_color(fh_rgb, ma / 255.0), _parse_color(fh_dark, ma / 255.0)],
        )
        canvas.drawPath(mp, skia.Paint(Shader=grad, Style=skia.Paint.kFill_Style, AntiAlias=True))

    if style == "mustache":
        _draw_mustache_shape(1.0)
        return

    # Lower-jaw contour slice used for stubble / short_beard / full_beard
    if style in ("stubble", "short_beard", "full_beard"):
        is_stubble = (style == "stubble")
        is_full = (style == "full_beard")
        y_top_cut = h * (0.14 if is_full else (0.19 if style == "short_beard" else 0.17)) + pitch_dy * 0.6
        beard_alpha = dens * (0.34 if is_stubble else (0.86 if style == "short_beard" else 0.96)) * eff_a
        drop_ext = h * (0.0 if is_stubble else ((0.025 + 0.045 * fh_len) if style == "short_beard" else (0.065 + 0.120 * fh_len)))

        beard_pts: List[Tuple[float, float]] = []
        for px, py in pts:
            if py >= y_top_cut:
                t_low = max(0.0, min(1.0, (py - y_top_cut) / max(1e-4, h * 0.50 + jaw_dy - y_top_cut)))
                out_w = 1.0 + (0.0 if is_stubble else ((0.02 + 0.025 * fh_len) if style == "short_beard" else (0.045 + 0.045 * fh_len))) * (t_low ** 0.85)
                beard_pts.append((px * out_w, py + drop_ext * (t_low ** 1.25)))

        if len(beard_pts) >= 6:
            # Sort lower-jaw perimeter left-to-right along bottom, then close across sculpted cheek/mouth top line
            bp_path = skia.Path()
            p_start = beard_pts[0]
            p_end = beard_pts[-1]
            bp_path.moveTo(float(p_start[0]), float(p_start[1]))
            for pt in beard_pts[1:]:
                bp_path.lineTo(float(pt[0]), float(pt[1]))
            # Smooth cheek-to-mouth upper beard border dipping cleanly beneath cheekbones
            cheek_dip_y = mouth_y - h * (0.065 if is_full else 0.045)
            bp_path.quadTo(float(cx_front), float(cheek_dip_y), float(p_start[0]), float(p_start[1]))
            bp_path.close()

            canvas.save()
            if is_stubble:
                canvas.clipPath(head_path, doAntiAlias=True)
            grad = skia.GradientShader.MakeLinear(
                points=[skia.Point(float(cx_front), float(y_top_cut)), skia.Point(float(cx_front), float(h * 0.52 + jaw_dy + drop_ext))],
                colors=[
                    _parse_color(fh_rgb, beard_alpha * (0.45 if is_stubble else 0.88)),
                    _parse_color(fh_dark, beard_alpha),
                ],
            )
            paint = skia.Paint(Shader=grad, Style=skia.Paint.kFill_Style, AntiAlias=True)
            if is_stubble:
                paint.setMaskFilter(skia.MaskFilter.MakeBlur(skia.kNormal_BlurStyle, max(0.8, w * 0.012)))
            canvas.drawPath(bp_path, paint)
            canvas.restore()

            if not is_stubble:
                _draw_mustache_shape(0.95)
        return

    if style == "goatee":
        ga = clamp_u8(230 * dens * eff_a)
        if ga > 2:
            gx = cx_front
            gw = w * (0.140 + 0.038 * fh_len) * max(0.68, yc)
            gy_top = mouth_y + h * 0.025 + jaw_dy * 0.45
            gy_bot = h * (0.505 + 0.065 * fh_len) + jaw_dy
            gp = skia.Path()
            gp.moveTo(float(gx - gw * 0.82), float(gy_top))
            gp.quadTo(float(gx), float(gy_top + h * 0.032), float(gx + gw * 0.82), float(gy_top))
            gp.cubicTo(float(gx + gw * 1.05), float(0.5 * (gy_top + gy_bot)), float(gx + gw * 0.65), float(gy_bot), float(gx), float(gy_bot + h * 0.015))
            gp.cubicTo(float(gx - gw * 0.65), float(gy_bot), float(gx - gw * 1.05), float(0.5 * (gy_top + gy_bot)), float(gx - gw * 0.82), float(gy_top))
            gp.close()
            grad = skia.GradientShader.MakeLinear(
                points=[skia.Point(float(gx), float(gy_top)), skia.Point(float(gx), float(gy_bot))],
                colors=[_parse_color(fh_rgb, ga / 255.0), _parse_color(fh_dark, ga / 255.0)],
            )
            canvas.drawPath(gp, skia.Paint(Shader=grad, Style=skia.Paint.kFill_Style, AntiAlias=True))
        _draw_mustache_shape(0.92)


class PuppetHead(Node):
    """Configurable character cranial shape with 2.5D volume lighting, yaw-aware ears, and jaw drop."""

    def __init__(self, width: float, height: float, face_shape: FaceShape = FaceShape.OVAL, config: Optional[Any] = None, **kwargs):
        """Initialize instance state."""
        self.config = config or CharacterConfig()
        super().__init__(**kwargs)
        self.width, self.height, self.face_shape = width, height, face_shape
        self.head_yaw: float = float(getattr(self.config, "head_yaw", 0.0))
        self.head_pitch: float = 0.0
        self.jaw_drop: float = 0.0

    def draw(self, surface: Surface, camera=None) -> None:
        """Renders the character ears and 2.5D shaded head silhouette onto `surface`."""
        if not self.visible or self.opacity <= 0:
            return
        cx, cy, sc = self.resolve_screen_transform(surface, camera)
        w, h = float(self.width * sc), float(self.height * sc)
        if w <= 0.0 or h <= 0.0:
            return
        r, g, b = self.color[:3]
        cfg = getattr(self, "config", None)
        head_yaw = max(-1.0, min(1.0, float(getattr(self, "head_yaw", getattr(cfg, "head_yaw", 0.0) if cfg else 0.0))))
        head_pitch = max(-0.5, min(0.5, float(getattr(self, "head_pitch", 0.0))))
        jaw_drop = max(0.0, min(1.0, float(getattr(self, "jaw_drop", 0.0))))
        is_back = getattr(self, "is_back_view", False)

        canvas = surface.canvas if hasattr(surface, "canvas") else surface
        canvas.save()
        canvas.translate(float(cx), float(cy))
        if abs(self.rotation) > 0.01:
            canvas.rotate(self.rotation)

        pts = get_face_points(self.face_shape, 0.0, 0.0, w, h, jaw_drop=jaw_drop, yaw=head_yaw, config=cfg)
        _draw_head_ears(canvas, w, h, (r, g, b), int(self.opacity), pts, cfg, is_back, head_yaw=head_yaw)
        if is_back:
            # Posterior cranium tapers cleanly behind the ears into a slim mastoid/occipital base (mandible stays hidden)
            occ_pts = []
            y_cut = h * 0.02
            y_span = max(1e-4, h * 0.50 - y_cut)
            for px, py in pts:
                if py > y_cut:
                    t_low = max(0.0, min(1.0, (py - y_cut) / y_span))
                    ny = y_cut + (py - y_cut) * (1.0 - 0.31 * (t_low ** 1.18))
                    nx = px * (1.0 - 0.35 * (t_low ** 1.22))
                    occ_pts.append((nx, ny))
                else:
                    occ_pts.append((px, py))
            pts = occ_pts

        head_path = skia.Path()
        head_path.moveTo(float(pts[0][0]), float(pts[0][1]))
        for pt in pts[1:]:
            head_path.lineTo(float(pt[0]), float(pt[1]))
        head_path.close()
        eff_a = self.opacity / 255.0
        canvas.drawPath(head_path, skia.Paint(Color=_parse_color(self.color, eff_a), Style=skia.Paint.kFill_Style, AntiAlias=True))

        if cfg is None or getattr(cfg, "enable_25d", True):
            _draw_head_25d_volume(
                canvas,
                head_path,
                w,
                h,
                (r, g, b),
                eff_a,
                head_yaw,
                float(getattr(cfg, "light_angle", -42.0) if cfg else -42.0),
                float(getattr(cfg, "depth_intensity", 1.0) if cfg else 1.0),
                is_back,
                jaw_drop=jaw_drop,
                mouth_y_offset=float(getattr(cfg, "mouth_y_offset", 0.0) if cfg else 0.0),
                head_pitch=head_pitch,
                config=cfg,
            )

        if not is_back and cfg is not None and getattr(cfg, "facial_hair_style", "none") != "none":
            _draw_facial_hair(canvas, head_path, pts, w, h, eff_a, head_yaw, jaw_drop, head_pitch, cfg)

        if cfg and getattr(cfg, "face_border", False):
            custom = getattr(cfg, "face_border_color", None)
            b_col = custom[:3] if custom else shade_rgb((r, g, b), 0.84)
            sw = max(0.6, round(w * 0.009 * getattr(cfg, "face_border_width", 1.0), 1))
            canvas.drawPath(head_path, skia.Paint(Color=_parse_color(b_col, eff_a), Style=skia.Paint.kStroke_Style, StrokeWidth=float(sw), AntiAlias=True))
        elif not is_back:
            # Subtle warm SKIN_TRIADS['line'] jawline contour separating head from neck (fades seamlessly toward temples)
            jaw_pts = [pt for pt in pts[:len(pts) // 2 + 1] if pt[1] >= h * 0.14]
            if len(jaw_pts) >= 4:
                line_col = cfg.get_skin_line_color() if (cfg and hasattr(cfg, "get_skin_line_color")) else shade_rgb((r, g, b), 0.78)
                jaw_path = skia.Path()
                jaw_path.moveTo(float(jaw_pts[0][0]), float(jaw_pts[0][1]))
                for pt in jaw_pts[1:]:
                    jaw_path.lineTo(float(pt[0]), float(pt[1]))
                jaw_sw = max(0.65, w * 0.0095)
                jaw_grad = skia.GradientShader.MakeLinear(
                    points=[(0.0, float(h * 0.16)), (0.0, float(h * 0.42))],
                    colors=[_parse_color((*line_col[:3], 0)), _parse_color((*line_col[:3], clamp_u8(112 * eff_a)))],
                )
                canvas.drawPath(jaw_path, skia.Paint(
                    Shader=jaw_grad,
                    Style=skia.Paint.kStroke_Style,
                    StrokeWidth=float(jaw_sw),
                    StrokeCap=skia.Paint.kRound_Cap,
                    StrokeJoin=skia.Paint.kRound_Join,
                    AntiAlias=True,
                ))
        canvas.restore()


__all__ = [
    "PuppetEye",
    "PuppetEyebrow",
    "PuppetHead",
    "PuppetNose",
    "_draw_realistic_eye_canvas",
    "_get_eyebrow_path",
    "blend_eye_expr_mults",
    "create_almond_eye_path",
    "resolve_face_key_light",
]
