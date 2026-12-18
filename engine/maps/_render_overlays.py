"""2D planar map renderer, country highlighting, choropleths, routes, and billboard callouts."""

import math
from typing import Any, Dict, List, Optional, Tuple
import skia

from engine.core.font import get_font
from engine.core.rect import canvas_ui_scale
from engine.core.surface import _extract_rgb_float
from engine.ui._scanner_palettes import HEATMAP_COLORMAPS, sample_colormap
from engine.utils.opts import expose_opts_signature, extract_opts
from ._data import CONTINENTS_GEO, HOTSPOT_REGIONS, _extract_rings, _load_countries_data, get_country_data
from ._projections import (
    _clip_ring_orthographic_xy,
    _wrap_lon,
    calculate_geodesic_distance,
    is_point_visible_on_globe,
    lat_lon_to_xy,
    slerp_lat_lon,
)
from ._render_globe import _resolve_canvas_and_size, draw_cartographic_globe

__all__ = [
    "draw_cartographic_map",
    "draw_choropleth",
    "draw_country_highlight",
    "draw_geo_route",
    "draw_map_callout",
]

_MAP_OPT_DEFAULTS: Dict[str, Any] = {
    "width": None, "height": None,
    "ocean_color": (232, 238, 245), "land_color": (248, 246, 240), "border_color": (205, 200, 190),
    "graticule": True, "graticule_color": (218, 226, 235), "projection": "mercator", "countries_layer": True,
}
_HIGHLIGHT_OPT_DEFAULTS: Dict[str, Any] = {
    "width": None, "height": None,
    "fill_color": (254, 240, 138), "border_color": (234, 179, 8), "border_width": 2.5,
    "alpha": 1.0, "shadow": True, "glow": False, "projection": "mercator",
    "globe_center": None, "globe_radius": None,
}
_CHOROPLETH_OPT_DEFAULTS: Dict[str, Any] = {
    "min_val": None, "max_val": None, "center_lat": 20.0, "center_lon": 0.0, "zoom": 1.0,
    "width": None, "height": None, "projection": "mercator", "show_legend": True,
    "legend_title": "METRIC", "border_color": (15, 23, 42), "border_width": 1.0, "alpha": 1.0,
    "globe_center": None, "globe_radius": None,
}
_ROUTE_OPT_DEFAULTS: Dict[str, Any] = {
    "progress": 1.0, "center_lat": 20.0, "center_lon": 0.0, "zoom": 1.0,
    "width": None, "height": None, "color": (14, 165, 233), "stroke_width": 2.5,
    "arc_height": 40.0, "dashed": True, "arrow": True, "vehicle_icon": None,
    "show_waypoints": True, "show_distance": True, "label": None, "label_bg": (16, 22, 34),
    "projection": "mercator", "globe_center": None, "globe_radius": None, "alpha": 1.0,
}
_CALLOUT_OPT_DEFAULTS: Dict[str, Any] = {
    "subtitle": None, "center_lat": 20.0, "center_lon": 0.0, "zoom": 1.0,
    "width": None, "height": None, "pin_color": (234, 179, 8), "alpha": 1.0,
    "projection": "mercator", "globe_center": None, "globe_radius": None,
}


def _is_globe_proj(projection: str) -> bool:
    """Returns True when ``projection`` selects spherical orthographic rendering."""
    return str(projection).lower() in ("orthographic", "globe", "3d")


def _project_planar_unwrapped(
    lat: float, d_lon: float, center_lat: float, zoom: float, w: float, h: float, proj: str,
) -> Tuple[float, float]:
    """Projects ``(lat, center_lon + d_lon)`` onto planar pixel coords without wrapping ``d_lon``."""
    eff_zoom = max(1e-4, float(zoom))
    eff_w, eff_h = max(1.0, float(w)), max(1.0, float(h))
    clamped_lat = max(-84.0, min(84.0, float(lat)))
    scale_base = (eff_w / 360.0) * eff_zoom
    x = (eff_w * 0.5) + (d_lon * scale_base)
    if str(proj).lower() == "mercator":
        lat_rad = math.radians(clamped_lat)
        c_lat_rad = math.radians(max(-84.0, min(84.0, float(center_lat))))
        y_proj = math.log(math.tan(math.pi * 0.25 + lat_rad * 0.5))
        c_proj = math.log(math.tan(math.pi * 0.25 + c_lat_rad * 0.5))
        y = (eff_h * 0.5) - ((y_proj - c_proj) * (eff_w / (2.0 * math.pi)) * eff_zoom)
    else:
        y = (eff_h * 0.5) - ((clamped_lat - float(center_lat)) * scale_base)
    return (x, y)


def _append_planar_ring_unwrapped(
    path: skia.Path,
    ring: List[Tuple[float, float]],
    view: Tuple[float, float, float, float, float, str],
) -> None:
    """Unwraps antimeridian crossings along a planar ring and emits viewport-overlapping ±360° copies."""
    if len(ring) < 3:
        return
    c_lat, c_lon, zoom, w, h, proj = view
    eff_zoom = max(1e-4, float(zoom))
    d_lons: List[float] = []
    prev_d = _wrap_lon(float(ring[0][1]) - float(c_lon))
    d_lons.append(prev_d)
    for _, lon in ring[1:]:
        step = _wrap_lon(float(lon) - float(c_lon) - prev_d)
        prev_d = prev_d + step
        d_lons.append(prev_d)

    min_d, max_d = min(d_lons), max(d_lons)
    half_span = 180.0 / eff_zoom + 5.0
    k_min = max(-2, math.floor((-half_span - max_d) / 360.0))
    k_max = min(2, math.ceil((half_span - min_d) / 360.0))
    for k in range(k_min, k_max + 1):
        shift = 360.0 * k
        if max_d + shift < -half_span or min_d + shift > half_span:
            continue
        for idx, ((lat, _), d_lon) in enumerate(zip(ring, d_lons)):
            px, py = _project_planar_unwrapped(lat, d_lon + shift, c_lat, eff_zoom, w, h, proj)
            path.moveTo(px, py) if idx == 0 else path.lineTo(px, py)
        path.close()


def _append_globe_ring(
    path: skia.Path,
    ring: List[Tuple[float, float]],
    c_lat: float,
    c_lon: float,
    zoom: float,
    w: float,
    h: float,
    globe_center: Optional[Tuple[float, float]],
    globe_radius: Optional[float],
) -> None:
    """Clips and appends one orthographic ring onto ``path`` without horizon folding or chord cuts."""
    pts = _clip_ring_orthographic_xy(ring, c_lat, c_lon, zoom, w, h, globe_center, globe_radius)
    if len(pts) < 3:
        return
    path.moveTo(pts[0][0], pts[0][1])
    for px, py in pts[1:]:
        path.lineTo(px, py)
    path.close()


def _draw_planar_graticules(canvas: skia.Canvas, view: Tuple[float, float, float, float, float, str], graticule_color: Tuple[int, int, int]) -> None:
    """Draws dashed latitude/longitude reference graticules onto a planar map."""
    c_lat, c_lon, zoom, w, h, proj = view
    eff_zoom = max(1e-4, float(zoom))
    jump_thresh = w * eff_zoom * 0.5
    p_grat = skia.Paint(
        Color=skia.ColorSetARGB(55, *graticule_color),
        PathEffect=skia.DashPathEffect.Make([4.0, 6.0], 0.0),
        StrokeWidth=1.0, Style=skia.Paint.kStroke_Style, AntiAlias=True,
    )
    for lat in range(-60, 80, 20):
        p_line = skia.Path()
        prev_px: Optional[float] = None
        for lon in range(-180, 185, 5):
            px, py = lat_lon_to_xy(lat, lon, c_lat, c_lon, eff_zoom, w, h, proj)
            if prev_px is None or abs(px - prev_px) > jump_thresh:
                p_line.moveTo(px, py)
            else:
                p_line.lineTo(px, py)
            prev_px = px
        canvas.drawPath(p_line, p_grat)
    for lon in range(-180, 180, 30):
        p_line = skia.Path()
        for idx, lat in enumerate(range(-75, 80, 5)):
            px, py = lat_lon_to_xy(lat, lon, c_lat, c_lon, eff_zoom, w, h, proj)
            p_line.moveTo(px, py) if idx == 0 else p_line.lineTo(px, py)
        canvas.drawPath(p_line, p_grat)


def _draw_ring_polygons(
    canvas: skia.Canvas,
    rings: List[List[Tuple[float, float]]],
    view: Tuple[float, float, float, float, float, str],
    p_land: skia.Paint,
    p_border: skia.Paint,
    globe_center: Optional[Tuple[float, float]] = None,
    globe_radius: Optional[float] = None,
) -> None:
    """Projects linear coordinate rings into closed Skia paths and strokes/fills them."""
    c_lat, c_lon, zoom, w, h, proj = view
    is_globe = _is_globe_proj(proj)
    path = skia.Path()
    for ring in rings:
        if is_globe:
            _append_globe_ring(path, ring, c_lat, c_lon, zoom, w, h, globe_center, globe_radius)
        else:
            _append_planar_ring_unwrapped(path, ring, view)
    if path.isEmpty():
        return
    canvas.drawPath(path, p_land)
    canvas.drawPath(path, p_border)


def draw_cartographic_map(
    canvas: Any,
    center_lat: float = 20.0,
    center_lon: float = 0.0,
    zoom: float = 1.0,
    **opts: Any,
) -> None:
    """Renders an editorial 2D vector base map or delegates orthographic projections to ``draw_cartographic_globe``."""
    st = extract_opts(opts, _MAP_OPT_DEFAULTS, "draw_cartographic_map")
    raw_canvas, w, h = _resolve_canvas_and_size(canvas, st["width"], st["height"])
    if _is_globe_proj(st["projection"]):
        draw_cartographic_globe(
            raw_canvas, center_lat=center_lat, center_lon=center_lon, zoom=zoom,
            width=w, height=h, ocean_color=st["ocean_color"], land_color=st["land_color"],
            border_color=st["border_color"], graticule=st["graticule"],
        )
        return

    eff_zoom = max(1e-4, float(zoom))
    view = (center_lat, center_lon, eff_zoom, w, h, st["projection"])
    raw_canvas.drawColor(skia.ColorSetARGB(255, *st["ocean_color"]))
    raw_canvas.save()
    raw_canvas.clipRect(skia.Rect.MakeXYWH(0.0, 0.0, w, h))
    if st["graticule"]:
        _draw_planar_graticules(raw_canvas, view, st["graticule_color"])

    p_land = skia.Paint(Color=skia.ColorSetARGB(255, *st["land_color"]), Style=skia.Paint.kFill_Style, AntiAlias=True)
    p_border = skia.Paint(Color=skia.ColorSetARGB(255, *st["border_color"]), Style=skia.Paint.kStroke_Style, StrokeWidth=1.2, AntiAlias=True)
    all_countries = _load_countries_data()
    if st["countries_layer"] and all_countries:
        for c in all_countries:
            geom = c.get("geometry") or c.get("geom") or {}
            _draw_ring_polygons(raw_canvas, _extract_rings(geom), view, p_land, p_border)
    else:
        for poly_list in CONTINENTS_GEO.values():
            _draw_ring_polygons(raw_canvas, poly_list, view, p_land, p_border)
    raw_canvas.restore()


expose_opts_signature(draw_cartographic_map, _MAP_OPT_DEFAULTS)


def draw_country_highlight(
    canvas: Any,
    country_code: str = "TWN",
    center_lat: float = 23.8,
    center_lon: float = 121.0,
    zoom: float = 8.0,
    **opts: Any,
) -> None:
    """Highlights any sovereign nation or hotspot territory with shadow, fill, and border."""
    st = extract_opts(opts, _HIGHLIGHT_OPT_DEFAULTS, "draw_country_highlight")
    canvas, w, h = _resolve_canvas_and_size(canvas, st["width"], st["height"])
    eff_a = max(0.0, min(1.0, float(st["alpha"])))
    if eff_a < 0.01:
        return

    code_up = str(country_code).upper()
    if code_up in HOTSPOT_REGIONS and "polygon" in HOTSPOT_REGIONS[code_up]:
        rings = [HOTSPOT_REGIONS[code_up]["polygon"]]
    else:
        c_data = get_country_data(country_code)
        geom = (c_data.get("geometry") or c_data.get("geom") or {}) if c_data else {}
        rings = _extract_rings(geom)
    if not rings:
        return

    eff_zoom = max(1e-4, float(zoom))
    is_globe = _is_globe_proj(st["projection"])
    path = skia.Path()
    view = (center_lat, center_lon, eff_zoom, w, h, st["projection"])
    for ring in rings:
        if is_globe:
            _append_globe_ring(path, ring, center_lat, center_lon, eff_zoom, w, h, st["globe_center"], st["globe_radius"])
        else:
            _append_planar_ring_unwrapped(path, ring, view)
    if path.isEmpty():
        return

    canvas.save()
    if is_globe:
        gc = st["globe_center"]
        cx = float(gc[0]) if gc is not None else w * 0.5
        cy = float(gc[1]) if gc is not None else h * 0.5
        gr = float(st["globe_radius"]) if st["globe_radius"] is not None else min(w, h) * 0.40 * eff_zoom
        clip_p = skia.Path()
        clip_p.addCircle(cx, cy, max(0.0, gr))
        canvas.clipPath(clip_p, skia.ClipOp.kIntersect, True)
    else:
        canvas.clipRect(skia.Rect.MakeXYWH(0.0, 0.0, w, h))

    if st["shadow"] and eff_a > 0.05 and not is_globe:
        p_sh = skia.Paint(Color4f=skia.Color4f(0.0, 0.0, 0.0, 0.25 * eff_a), MaskFilter=skia.MaskFilter.MakeBlur(skia.kNormal_BlurStyle, 12.0), AntiAlias=True)
        canvas.save()
        canvas.translate(2.0, 8.0)
        canvas.drawPath(path, p_sh)
        canvas.restore()

    r_b, g_b, b_b = _extract_rgb_float(st["border_color"])
    if st["glow"]:
        p_glow = skia.Paint(
            Color=skia.ColorSetARGB(int(90 * eff_a), int(r_b * 255), int(g_b * 255), int(b_b * 255)),
            StrokeWidth=float(st["border_width"]) * 3.5, Style=skia.Paint.kStroke_Style, AntiAlias=True,
        )
        p_glow.setImageFilter(skia.ImageFilters.Blur(6.0, 6.0))
        canvas.drawPath(path, p_glow)

    r_f, g_f, b_f = _extract_rgb_float(st["fill_color"])
    canvas.drawPath(path, skia.Paint(Color4f=skia.Color4f(r_f, g_f, b_f, eff_a), Style=skia.Paint.kFill_Style, AntiAlias=True))
    canvas.drawPath(path, skia.Paint(Color4f=skia.Color4f(r_b, g_b, b_b, eff_a), Style=skia.Paint.kStroke_Style, StrokeWidth=float(st["border_width"]), AntiAlias=True))
    canvas.restore()


expose_opts_signature(draw_country_highlight, _HIGHLIGHT_OPT_DEFAULTS)


def _draw_choropleth_legend(canvas: skia.Canvas, width: float, height: float, colormap: str, bounds: Tuple[float, float, str, float]) -> None:
    """Draws the vertical color scale legend overlay for a choropleth map."""
    v_min, v_max, legend_title, eff_a = bounds
    ui_sc = canvas_ui_scale(canvas)
    leg_w, leg_h = 12.0 * ui_sc, min(130.0 * ui_sc, max(48.0 * ui_sc, float(height) * 0.25))
    leg_x = max(16.0 * ui_sc, float(width) - 130.0 * ui_sc)
    leg_y = max(28.0 * ui_sc, float(height) - leg_h - 40.0 * ui_sc)
    stops = HEATMAP_COLORMAPS.get(str(colormap).lower(), HEATMAP_COLORMAPS["turbo"])
    shader_leg = skia.GradientShader.MakeLinear(
        points=[skia.Point(leg_x, leg_y), skia.Point(leg_x, leg_y + leg_h)],
        colors=[skia.ColorSetARGB(int(240 * eff_a), r, g, b) for r, g, b in reversed(stops)],
    )
    bar_rect = skia.Rect.MakeXYWH(leg_x, leg_y, leg_w, leg_h)
    leg_rad, b_bw = 2.0 * ui_sc, max(1.0, 1.6 * ui_sc)
    canvas.drawRoundRect(bar_rect, leg_rad, leg_rad, skia.Paint(Shader=shader_leg, AntiAlias=True))
    p_bdr = skia.Paint(Color=skia.ColorSetARGB(int(100 * eff_a), 200, 210, 225), StrokeWidth=b_bw, Style=skia.Paint.kStroke_Style, AntiAlias=True)
    canvas.drawRoundRect(bar_rect.makeInset(b_bw * 0.5, b_bw * 0.5), max(0.0, leg_rad - b_bw * 0.5), max(0.0, leg_rad - b_bw * 0.5), p_bdr)

    f_leg = get_font("Inter", max(6, int(round(8 * ui_sc))), bold=True)
    f_leg.draw_to_canvas(canvas, f"{v_max:.1f}", pos=(leg_x + leg_w + 6.0 * ui_sc, leg_y - 2.0 * ui_sc), color=(226, 232, 240), alpha=eff_a)
    f_leg.draw_to_canvas(canvas, f"{(v_min + v_max) * 0.5:.1f}", pos=(leg_x + leg_w + 6.0 * ui_sc, leg_y + leg_h * 0.5 - 4.0 * ui_sc), color=(148, 163, 184), alpha=eff_a)
    f_leg.draw_to_canvas(canvas, f"{v_min:.1f}", pos=(leg_x + leg_w + 6.0 * ui_sc, leg_y + leg_h - 6.0 * ui_sc), color=(100, 116, 139), alpha=eff_a)
    if legend_title:
        get_font("Inter", max(6, int(round(9 * ui_sc))), bold=True).draw_to_canvas(
            canvas, legend_title.upper(), pos=(max(8.0 * ui_sc, leg_x - 10.0 * ui_sc), leg_y - 18.0 * ui_sc), color=(241, 245, 249), alpha=eff_a,
        )


def draw_choropleth(
    canvas: Any,
    data: Dict[str, float],
    colormap: str = "turbo",
    **opts: Any,
) -> None:
    """Renders a global thematic choropleth map with calibrated colormap legend."""
    st = extract_opts(opts, _CHOROPLETH_OPT_DEFAULTS, "draw_choropleth")
    canvas, w, h = _resolve_canvas_and_size(canvas, st["width"], st["height"])
    eff_a = max(0.0, min(1.0, float(st["alpha"])))
    if eff_a < 0.005 or not data:
        return

    vals = [float(v) for v in data.values()]
    v_min = st["min_val"] if st["min_val"] is not None else min(vals)
    v_max = st["max_val"] if st["max_val"] is not None else max(vals)
    v_span = v_max - v_min
    eff_zoom = max(1e-4, float(st["zoom"]))
    is_globe = _is_globe_proj(st["projection"])
    p_border = skia.Paint(Color=skia.ColorSetARGB(int(160 * eff_a), *st["border_color"]), Style=skia.Paint.kStroke_Style, StrokeWidth=float(st["border_width"]), AntiAlias=True)
    p_fill = skia.Paint(Style=skia.Paint.kFill_Style, AntiAlias=True)
    view = (st["center_lat"], st["center_lon"], eff_zoom, w, h, st["projection"])

    canvas.save()
    if is_globe:
        gc = st["globe_center"]
        cx = float(gc[0]) if gc is not None else w * 0.5
        cy = float(gc[1]) if gc is not None else h * 0.5
        gr = float(st["globe_radius"]) if st["globe_radius"] is not None else min(w, h) * 0.40 * eff_zoom
        clip_p = skia.Path()
        clip_p.addCircle(cx, cy, max(0.0, gr))
        canvas.clipPath(clip_p, skia.ClipOp.kIntersect, True)
    else:
        canvas.clipRect(skia.Rect.MakeXYWH(0.0, 0.0, w, h))

    for country_key, val in data.items():
        c_data = get_country_data(country_key)
        if not c_data:
            continue
        t = 0.5 if abs(v_span) <= 1e-12 else max(0.0, min(1.0, (float(val) - v_min) / v_span))
        r, g, b = sample_colormap(colormap, t)
        p_fill.setColor(skia.ColorSetARGB(int(235 * eff_a), r, g, b))
        geom = c_data.get("geometry") or c_data.get("geom") or {}
        _draw_ring_polygons(canvas, _extract_rings(geom), view, p_fill, p_border, st["globe_center"], st["globe_radius"])
    canvas.restore()

    if st["show_legend"]:
        _draw_choropleth_legend(canvas, w, h, colormap, (v_min, v_max, st["legend_title"], eff_a))


expose_opts_signature(draw_choropleth, _CHOROPLETH_OPT_DEFAULTS)


def _draw_route_head(
    canvas: skia.Canvas,
    pts: List[Tuple[float, float]],
    stroke_width: float,
    rgb_a: Tuple[float, float, float, float],
    vehicle_icon: Optional[str],
    arrow: bool,
) -> None:
    """Draws stylized aircraft marker or directional arrowhead at the route tip."""
    if len(pts) < 2:
        return
    tip, prev = pts[-1], pts[-2]
    head_angle = math.atan2(tip[1] - prev[1], tip[0] - prev[0])
    paint = skia.Paint(Color4f=skia.Color4f(*rgb_a), AntiAlias=True)
    if vehicle_icon == "airliner":
        v_sz = stroke_width * 5.0
        canvas.save()
        canvas.translate(tip[0], tip[1])
        canvas.rotate(math.degrees(head_angle))
        jet_path = skia.Path()
        for idx, (jx, jy) in enumerate((
            (v_sz, 0), (-v_sz * 0.4, -v_sz * 0.7), (-v_sz * 0.2, -v_sz * 0.2), (-v_sz * 0.8, -v_sz * 0.4),
            (-v_sz * 0.6, 0), (-v_sz * 0.8, v_sz * 0.4), (-v_sz * 0.2, v_sz * 0.2), (-v_sz * 0.4, v_sz * 0.7),
        )):
            jet_path.moveTo(jx, jy) if idx == 0 else jet_path.lineTo(jx, jy)
        jet_path.close()
        canvas.drawPath(jet_path, paint)
        canvas.restore()
    elif arrow:
        arrow_sz = stroke_width * 3.5
        a_path = skia.Path()
        a_path.moveTo(tip[0], tip[1])
        a_path.lineTo(tip[0] - arrow_sz * math.cos(head_angle - 0.45), tip[1] - arrow_sz * math.sin(head_angle - 0.45))
        a_path.lineTo(tip[0] - arrow_sz * math.cos(head_angle + 0.45), tip[1] - arrow_sz * math.sin(head_angle + 0.45))
        a_path.close()
        canvas.drawPath(a_path, paint)


def _draw_route_badge(
    canvas: skia.Canvas,
    mid_pt: Tuple[float, float],
    lat_lons: Tuple[float, float, float, float],
    p: float,
    label: Optional[str],
    label_bg: Tuple[int, int, int],
    eff_a: float,
) -> None:
    """Draws the midpoint geodesic telemetry or label card along a route."""
    ui_sc = canvas_ui_scale(canvas)
    lbl_p = min(1.0, (p - 0.35) / 0.3)
    dist_km = calculate_geodesic_distance(*lat_lons)
    tag_text = str(label) if label else f"{dist_km:,.0f} KM // {dist_km * 0.539957:,.0f} NM"
    font_tag = get_font("Inter", max(7, int(round(11 * ui_sc))), bold=True)
    tw, _ = font_tag.text_size(tag_text)
    card_w, card_h = tw + 20.0 * ui_sc, 24.0 * ui_sc
    card_rect = skia.Rect.MakeXYWH(mid_pt[0] - card_w * 0.5, mid_pt[1] - 30.0 * ui_sc, card_w, card_h)
    c_rad, c_bw = 4.0 * ui_sc, max(1.0, ui_sc)
    canvas.drawRoundRect(card_rect, c_rad, c_rad, skia.Paint(Color=skia.ColorSetARGB(int(220 * lbl_p * eff_a), *label_bg), AntiAlias=True))
    p_border = skia.Paint(Color=skia.ColorSetARGB(int(100 * lbl_p * eff_a), 255, 255, 255), Style=skia.Paint.kStroke_Style, StrokeWidth=c_bw, AntiAlias=True)
    canvas.drawRoundRect(card_rect.makeInset(c_bw * 0.5, c_bw * 0.5), max(0.0, c_rad - c_bw * 0.5), max(0.0, c_rad - c_bw * 0.5), p_border)
    font_tag.draw_to_canvas(
        canvas, tag_text, pos=(mid_pt[0], card_rect.centerY()),
        color=(255, 255, 255), alpha=lbl_p * eff_a, anchor="center",
    )


def draw_geo_route(
    canvas: Any,
    start_lat_lon: Tuple[float, float],
    end_lat_lon: Tuple[float, float],
    **opts: Any,
) -> None:
    """Renders an animated mathematical great-circle transit corridor via SLERP interpolation."""
    st = extract_opts(opts, _ROUTE_OPT_DEFAULTS, "draw_geo_route")
    canvas, w, h = _resolve_canvas_and_size(canvas, st["width"], st["height"])
    p = max(0.0, min(1.0, float(st["progress"])))
    eff_a = max(0.0, min(1.0, float(st["alpha"])))
    if p < 0.005 or eff_a < 0.01:
        return

    eff_zoom = max(1e-4, float(st["zoom"]))
    is_globe = _is_globe_proj(st["projection"])
    lat1, lon1 = float(start_lat_lon[0]), float(start_lat_lon[1])
    lat2, lon2 = float(end_lat_lon[0]), float(end_lat_lon[1])
    c_lat, c_lon = float(st["center_lat"]), float(st["center_lon"])

    # Compute perpendicular lift normal for planar arc_height displacement
    nx, ny = 0.0, 0.0
    arc_h = float(st["arc_height"])
    if not is_globe and abs(arc_h) > 1e-6:
        p0x, p0y = lat_lon_to_xy(lat1, lon1, c_lat, c_lon, eff_zoom, w, h, st["projection"])
        d_lon_chord = _wrap_lon(lon2 - lon1)
        p1x = p0x + d_lon_chord * (w / 360.0) * eff_zoom
        _, p1y = lat_lon_to_xy(lat2, lon2, c_lat, c_lon, eff_zoom, w, h, st["projection"])
        cdx, cdy = p1x - p0x, p1y - p0y
        clen = math.hypot(cdx, cdy)
        if clen > 1e-4:
            nx, ny = -cdy / clen, cdx / clen
            if ny > 0.0:
                nx, ny = -nx, -ny

    n_segs = max(10, int(48 * p))
    jump_thresh = w * eff_zoom * 0.5
    segments: List[List[Tuple[float, float]]] = []
    cur_seg: List[Tuple[float, float]] = []
    prev_px: Optional[float] = None
    for i in range(n_segs + 1):
        frac = (float(i) / float(n_segs)) * p
        s_lat, s_lon = slerp_lat_lon(lat1, lon1, lat2, lon2, frac)
        if is_globe and not is_point_visible_on_globe(s_lat, s_lon, c_lat, c_lon, margin=0.0):
            if cur_seg:
                segments.append(cur_seg)
                cur_seg = []
            prev_px = None
            continue
        px, py = lat_lon_to_xy(
            s_lat, s_lon, c_lat, c_lon, eff_zoom,
            w, h, st["projection"], st["globe_center"], st["globe_radius"],
        )
        if not is_globe and abs(arc_h) > 1e-6:
            lift = math.sin(math.pi * frac) * arc_h
            px += nx * lift
            py += ny * lift
        if prev_px is not None and not is_globe and abs(px - prev_px) > jump_thresh:
            if cur_seg:
                segments.append(cur_seg)
                cur_seg = []
        cur_seg.append((px, py))
        prev_px = px
    if cur_seg:
        segments.append(cur_seg)

    valid_segs = [seg for seg in segments if len(seg) >= 2]
    ui_sc = canvas_ui_scale(canvas)
    r, g, b = _extract_rgb_float(st["color"])
    if valid_segs:
        path = skia.Path()
        for seg in valid_segs:
            path.moveTo(seg[0][0], seg[0][1])
            for px, py in seg[1:]:
                path.lineTo(px, py)
        p_route = skia.Paint(Color4f=skia.Color4f(r, g, b, 0.90 * eff_a), Style=skia.Paint.kStroke_Style, StrokeWidth=float(st["stroke_width"]), AntiAlias=True)
        if st["dashed"]:
            p_route.setPathEffect(skia.DashPathEffect.Make([8.0, 6.0], 0.0))
        canvas.drawPath(path, p_route)

    if st["show_waypoints"]:
        p_wpt = skia.Paint(
            Color=skia.ColorSetARGB(int(220 * eff_a), int(r * 255), int(g * 255), int(b * 255)),
            StrokeWidth=max(1.0, 1.5 * ui_sc), Style=skia.Paint.kStroke_Style, AntiAlias=True,
        )
        for la, lo in ((lat1, lon1), (lat2, lon2)):
            if is_globe and not is_point_visible_on_globe(la, lo, c_lat, c_lon, margin=0.0):
                continue
            wx, wy = lat_lon_to_xy(la, lo, c_lat, c_lon, eff_zoom, w, h, st["projection"], st["globe_center"], st["globe_radius"])
            canvas.drawCircle(wx, wy, 4.5 * ui_sc, p_wpt)

    if not valid_segs:
        return
    _draw_route_head(canvas, valid_segs[-1], st["stroke_width"], (r, g, b, eff_a), st["vehicle_icon"], st["arrow"])
    if (st["label"] or st["show_distance"]) and p > 0.35:
        longest = max(valid_segs, key=len)
        _draw_route_badge(canvas, longest[len(longest) // 2], (lat1, lon1, lat2, lon2), p, st["label"], st["label_bg"], eff_a)


expose_opts_signature(draw_geo_route, _ROUTE_OPT_DEFAULTS)


def draw_map_callout(
    canvas: Any,
    lat_lon: Tuple[float, float],
    title: str,
    **opts: Any,
) -> None:
    """Renders an editorial billboard callout with leader pin anchored to geographic coordinates."""
    st = extract_opts(opts, _CALLOUT_OPT_DEFAULTS, "draw_map_callout")
    canvas, w, h = _resolve_canvas_and_size(canvas, st["width"], st["height"])
    eff_a = max(0.0, min(1.0, float(st["alpha"])))
    if eff_a < 0.01:
        return
    eff_zoom = max(1e-4, float(st["zoom"]))
    is_globe = _is_globe_proj(st["projection"])
    if is_globe and not is_point_visible_on_globe(lat_lon[0], lat_lon[1], st["center_lat"], st["center_lon"], margin=0.0):
        return

    ui_sc = canvas_ui_scale(canvas)
    px, py = lat_lon_to_xy(
        lat_lon[0], lat_lon[1], st["center_lat"], st["center_lon"], eff_zoom,
        w, h, st["projection"], st["globe_center"], st["globe_radius"],
    )
    r_p, g_p, b_p = _extract_rgb_float(st["pin_color"])

    p_halo = skia.Paint(Color4f=skia.Color4f(r_p, g_p, b_p, 0.40 * eff_a), MaskFilter=skia.MaskFilter.MakeBlur(skia.kNormal_BlurStyle, 6.0 * ui_sc), AntiAlias=True)
    canvas.drawCircle(px, py, 9.0 * ui_sc, p_halo)
    canvas.drawCircle(px, py, 4.5 * ui_sc, skia.Paint(Color4f=skia.Color4f(r_p, g_p, b_p, eff_a), AntiAlias=True))
    canvas.drawCircle(px, py, 1.8 * ui_sc, skia.Paint(Color4f=skia.Color4f(1.0, 1.0, 1.0, eff_a), AntiAlias=True))

    title_up = str(title).upper()
    f_title = get_font("Inter", max(7, int(round(13 * ui_sc))), bold=True)
    tw, th = f_title.text_size(title_up)
    subtitle = st["subtitle"]
    f_sub = get_font("Inter", max(6, int(round(10 * ui_sc))), bold=False) if subtitle else None
    sw = f_sub.text_size(str(subtitle))[0] if f_sub is not None else 0.0
    card_w = max(110.0 * ui_sc, max(tw, sw) + 24.0 * ui_sc)
    card_h = (44.0 if subtitle else 28.0) * ui_sc

    pad = 8.0 * ui_sc
    dx_off, dy_off = 42.0 * ui_sc, 42.0 * ui_sc
    go_left = (px + dx_off + card_w) > (w - pad) and (px - dx_off - card_w) >= pad
    go_down = (py - dy_off - card_h) < pad

    elbow_x = (px - dx_off) if go_left else (px + dx_off)
    elbow_y = (py + dy_off) if go_down else (py - dy_off)
    raw_box_x = (elbow_x - card_w) if go_left else elbow_x
    raw_box_y = elbow_y if go_down else (elbow_y - card_h)
    box_x = max(pad, min(w - card_w - pad, raw_box_x))
    box_y = max(pad, min(h - card_h - pad, raw_box_y))
    line_y = box_y if go_down else (box_y + card_h)

    p_lead = skia.Paint(Color4f=skia.Color4f(r_p, g_p, b_p, 0.85 * eff_a), Style=skia.Paint.kStroke_Style, StrokeWidth=max(1.0, 1.5 * ui_sc), AntiAlias=True)
    canvas.drawLine(px, py, elbow_x, line_y, p_lead)
    canvas.drawLine(box_x, line_y, box_x + card_w, line_y, p_lead)

    box_rect = skia.Rect.MakeXYWH(box_x, box_y, card_w, card_h)
    box_rad, b_bw = 4.0 * ui_sc, max(1.0, 1.6 * ui_sc)
    canvas.drawRoundRect(box_rect, box_rad, box_rad, skia.Paint(Color=skia.ColorSetARGB(int(225 * eff_a), 16, 22, 34), AntiAlias=True))
    p_box_b = skia.Paint(Color4f=skia.Color4f(r_p, g_p, b_p, 0.65 * eff_a), Style=skia.Paint.kStroke_Style, StrokeWidth=b_bw, AntiAlias=True)
    canvas.drawRoundRect(box_rect.makeInset(b_bw * 0.5, b_bw * 0.5), max(0.0, box_rad - b_bw * 0.5), max(0.0, box_rad - b_bw * 0.5), p_box_b)

    title_y = box_y + (6.0 * ui_sc if subtitle else max(4.0 * ui_sc, (card_h - th) * 0.5))
    f_title.draw_to_canvas(canvas, title_up, pos=(box_x + 12.0 * ui_sc, title_y), color=(255, 255, 255), alpha=eff_a, anchor="topleft")
    if subtitle and f_sub is not None:
        f_sub.draw_to_canvas(canvas, str(subtitle), pos=(box_x + 12.0 * ui_sc, title_y + th + 2.0 * ui_sc), color=(178, 184, 194), alpha=eff_a * 0.9, anchor="topleft")


expose_opts_signature(draw_map_callout, _CALLOUT_OPT_DEFAULTS)
