"""Orthographic 3D Earth globe renderer with graticules, backface culling, and atmosphere bloom."""

from typing import Any, Dict, Optional, Tuple
import skia

from engine.utils.opts import expose_opts_signature, extract_opts
from ._data import _extract_rings, _load_countries_data
from ._projections import _clip_ring_orthographic_xy, is_point_visible_on_globe, lat_lon_to_xy

__all__ = ["GLOBE_STYLES", "_resolve_canvas_and_size", "draw_cartographic_globe"]

GLOBE_STYLES: Dict[str, Dict[str, Tuple[int, int, int]]] = {
    "dark_slate": {
        "ocean": (15, 23, 42), "land": (30, 41, 59), "border": (71, 85, 105),
        "glow": (56, 189, 248), "graticule": (51, 65, 85),
    },
    "editorial": {
        "ocean": (226, 232, 240), "land": (248, 250, 252), "border": (203, 213, 225),
        "glow": (186, 230, 253), "graticule": (203, 213, 225),
    },
    "satellite": {
        "ocean": (10, 25, 47), "land": (22, 101, 52), "border": (234, 179, 8),
        "glow": (59, 130, 246), "graticule": (30, 58, 138),
    },
    "cyberpunk": {
        "ocean": (8, 10, 24), "land": (24, 15, 45), "border": (255, 0, 128),
        "glow": (0, 240, 255), "graticule": (120, 20, 140),
    },
}

_GLOBE_OPT_DEFAULTS: Dict[str, Any] = {
    "center": None, "radius": None, "width": None, "height": None,
    "style": "dark_slate", "ocean_color": None, "land_color": None, "border_color": None,
    "atmosphere_glow": True, "glow_color": None, "graticule": True, "alpha": 1.0,
}


def _resolve_canvas_and_size(target: Any, width: Optional[float], height: Optional[float]) -> Tuple[skia.Canvas, float, float]:
    """Unwraps ``skia.Canvas`` and resolves ``(width, height)`` from target before falling back to 1080p."""
    sw, sh = None, None
    if hasattr(target, "get_size"):
        try:
            sw, sh = target.get_size()
        except Exception:
            sw, sh = None, None
    elif hasattr(target, "width") and hasattr(target, "height"):
        raw_w, raw_h = getattr(target, "width"), getattr(target, "height")
        sw = raw_w() if callable(raw_w) else raw_w
        sh = raw_h() if callable(raw_h) else raw_h
    canvas = target.canvas if hasattr(target, "canvas") else (target.getCanvas() if hasattr(target, "getCanvas") else target)
    if (sw is None or sh is None) and hasattr(canvas, "getBaseLayerSize"):
        try:
            sz = canvas.getBaseLayerSize()
            if sz.width() > 0 and sz.height() > 0:
                sw, sh = float(sz.width()), float(sz.height())
        except Exception:
            pass
    eff_w = float(width) if width is not None else (float(sw) if sw and sw > 0 else 1920.0)
    eff_h = float(height) if height is not None else (float(sh) if sh and sh > 0 else 1080.0)
    return canvas, max(1.0, eff_w), max(1.0, eff_h)


def _draw_globe_graticules(
    canvas: skia.Canvas,
    view: Tuple[float, float, float, float, float, float, float, float],
    gt_col: Tuple[int, int, int],
    eff_a: float,
) -> None:
    """Draws spherical parallels and meridians on the visible front hemisphere."""
    center_lat, center_lon, zoom, width, height, cx, cy, R = view
    p_grat = skia.Paint(
        Color=skia.ColorSetARGB(int(45 * eff_a), *gt_col),
        StrokeWidth=1.0, Style=skia.Paint.kStroke_Style, AntiAlias=True,
    )
    for lat in range(-60, 80, 20):
        p_line = skia.Path()
        started = False
        for lon in range(-180, 185, 4):
            if not is_point_visible_on_globe(lat, lon, center_lat, center_lon):
                started = False
                continue
            px, py = lat_lon_to_xy(lat, lon, center_lat, center_lon, zoom, width, height, "orthographic", (cx, cy), R)
            p_line.lineTo(px, py) if started else p_line.moveTo(px, py)
            started = True
        canvas.drawPath(p_line, p_grat)

    for lon in range(-180, 180, 30):
        p_line = skia.Path()
        started = False
        for lat in range(-80, 85, 4):
            if not is_point_visible_on_globe(lat, lon, center_lat, center_lon):
                started = False
                continue
            px, py = lat_lon_to_xy(lat, lon, center_lat, center_lon, zoom, width, height, "orthographic", (cx, cy), R)
            p_line.lineTo(px, py) if started else p_line.moveTo(px, py)
            started = True
        canvas.drawPath(p_line, p_grat)


def _draw_globe_countries(
    canvas: skia.Canvas,
    view: Tuple[float, float, float, float, float, float, float, float],
    ld_col: Tuple[int, int, int],
    bd_col: Tuple[int, int, int],
    eff_a: float,
) -> None:
    """Draws orthographic backface-culled sovereign country polygons onto the globe."""
    center_lat, center_lon, zoom, width, height, cx, cy, R = view
    p_land = skia.Paint(Color=skia.ColorSetARGB(int(240 * eff_a), *ld_col), Style=skia.Paint.kFill_Style, AntiAlias=True)
    p_border = skia.Paint(Color=skia.ColorSetARGB(int(200 * eff_a), *bd_col), Style=skia.Paint.kStroke_Style, StrokeWidth=1.2, AntiAlias=True)
    for c in _load_countries_data():
        geom = c.get("geometry") or c.get("geom") or {}
        for ring in _extract_rings(geom):
            pts = _clip_ring_orthographic_xy(ring, center_lat, center_lon, zoom, width, height, (cx, cy), R)
            if len(pts) < 3:
                continue
            path = skia.Path()
            path.moveTo(pts[0][0], pts[0][1])
            for px, py in pts[1:]:
                path.lineTo(px, py)
            path.close()
            canvas.drawPath(path, p_land)
            canvas.drawPath(path, p_border)


def _draw_globe_atmosphere(canvas: skia.Canvas, cx: float, cy: float, radius: float, gw_col: Tuple[int, int, int], eff_a: float) -> None:
    """Draws multi-tier planetary rim bloom around the globe limb."""
    gr, gg, gb = gw_col
    for alpha_s, sw, r_off, blur in ((35, 22.0, 3.0, 14.0), (75, 10.0, 1.5, 6.0)):
        p = skia.Paint(Color=skia.ColorSetARGB(int(alpha_s * eff_a), gr, gg, gb), StrokeWidth=sw, Style=skia.Paint.kStroke_Style, AntiAlias=True)
        p.setImageFilter(skia.ImageFilters.Blur(blur, blur))
        canvas.drawCircle(cx, cy, radius + r_off, p)
    p_core = skia.Paint(
        Color=skia.ColorSetARGB(int(180 * eff_a), min(255, int(gr * 1.3)), min(255, int(gg * 1.3)), min(255, int(gb * 1.3))),
        StrokeWidth=1.8, Style=skia.Paint.kStroke_Style, AntiAlias=True,
    )
    canvas.drawCircle(cx, cy, radius, p_core)


def draw_cartographic_globe(
    canvas: Any,
    center_lat: float = 20.0,
    center_lon: float = 0.0,
    zoom: float = 1.0,
    **opts: Any,
) -> None:
    """Renders a broadcast-grade 3D Orthographic rotating Earth globe."""
    st = extract_opts(opts, _GLOBE_OPT_DEFAULTS, "draw_cartographic_globe")
    canvas, w, h = _resolve_canvas_and_size(canvas, st["width"], st["height"])
    eff_a = max(0.0, min(1.0, float(st["alpha"])))
    if eff_a < 0.005:
        return

    eff_zoom = max(1e-4, float(zoom))
    cx = float(st["center"][0]) if st["center"] is not None else w * 0.5
    cy = float(st["center"][1]) if st["center"] is not None else h * 0.5
    R = float(st["radius"]) if st["radius"] is not None else min(w, h) * 0.40 * eff_zoom
    if R <= 0.5:
        return

    pal = GLOBE_STYLES.get(str(st["style"]).lower(), GLOBE_STYLES["dark_slate"])
    oc = st["ocean_color"] or pal["ocean"]
    shader_ocean = skia.GradientShader.MakeRadial(
        center=skia.Point(cx - R * 0.28, cy - R * 0.28), radius=R * 1.35,
        colors=[
            skia.ColorSetARGB(int(255 * eff_a), min(255, int(oc[0] * 1.4)), min(255, int(oc[1] * 1.4)), min(255, int(oc[2] * 1.4))),
            skia.ColorSetARGB(int(255 * eff_a), *oc),
            skia.ColorSetARGB(int(255 * eff_a), max(0, int(oc[0] * 0.4)), max(0, int(oc[1] * 0.4)), max(0, int(oc[2] * 0.4))),
        ],
        positions=[0.0, 0.65, 1.0],
    )
    canvas.drawCircle(cx, cy, R, skia.Paint(Shader=shader_ocean, AntiAlias=True))

    canvas.save()
    clip_p = skia.Path()
    clip_p.addCircle(cx, cy, R)
    canvas.clipPath(clip_p, skia.ClipOp.kIntersect, True)
    view = (center_lat, center_lon, eff_zoom, w, h, cx, cy, R)
    if st["graticule"]:
        _draw_globe_graticules(canvas, view, pal["graticule"], eff_a)
    _draw_globe_countries(canvas, view, st["land_color"] or pal["land"], st["border_color"] or pal["border"], eff_a)
    canvas.restore()

    if st["atmosphere_glow"]:
        _draw_globe_atmosphere(canvas, cx, cy, R, st["glow_color"] or pal["glow"], eff_a)


expose_opts_signature(draw_cartographic_globe, _GLOBE_OPT_DEFAULTS)
