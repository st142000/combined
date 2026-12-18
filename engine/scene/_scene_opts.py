"""Shared option default tables and scaling helpers for GameScene drawing mixins."""

from typing import Any, Dict, List, Optional, Tuple
import skia

__all__ = [
    "_ARROW_OPTS",
    "_BADGE_OPTS",
    "_CARD_OPTS",
    "_EVIDENCE_STRING_OPTS",
    "_HEATMAP_OPTS",
    "_LOUPE_OPTS",
    "_PATH_TRACER_OPTS",
    "_PILL_OPTS",
    "_RADAR_OPTS",
    "_SCANNER_OPTS",
    "_TEXT_LOGICAL_OPTS",
    "_TEXT_OPTS",
    "_TEXT_PATH_OPTS",
    "_WIRETAP_OPTS",
    "_poly_path",
    "_scale_brackets",
    "_scale_path_obj",
    "_scale_radar_targets",
]

_BADGE_OPTS: Dict[str, Any] = {
    "bg_color": (24, 32, 54), "text_color": (0, 220, 255), "font": "mono", "size": 16.0,
    "border_color": (0, 160, 255, 120), "border_radius": 8.0, "border_width": 1.5,
    "padding": (14.0, 6.0), "anchor": "topleft", "alpha": 1.0, "target": None,
}

_TEXT_OPTS: Dict[str, Any] = {
    "font": "Inter", "size": 24, "color": (255, 255, 255), "anchor": "topleft", "align": "left",
    "alpha": 1.0, "shadow": False, "shadow_offset": (2, 2), "shadow_color": (0, 0, 0),
    "shadow_alpha": 0.5, "stroke_width": 0.0, "stroke_color": (0, 0, 0), "stroke_alpha": 1.0,
    "line_spacing": None, "bold": False, "italic": False, "target": None, "screen_space": True,
}

_TEXT_PATH_OPTS: Dict[str, Any] = {
    "font": "Inter", "size": 24, "align": "left", "offset": 0.0, "v_offset": 0.0,
    "color": (255, 255, 255), "alpha": 1.0, "letter_spacing": 0.0, "reverse": False,
    "progress": 1.0, "shadow": False, "shadow_offset": (2.0, 2.0), "shadow_color": (0, 0, 0),
    "shadow_alpha": 0.5, "shadow_blur": 0.0, "stroke_width": 0.0, "stroke_color": (0, 0, 0),
    "stroke_alpha": 1.0, "bold": False, "italic": False, "target": None, "logical": True,
}

_CARD_OPTS: Dict[str, Any] = {
    "bg_color": (14, 20, 32), "border_color": (0, 200, 255), "border_radius": 12.0,
    "border_width": 1.0, "alpha": 1.0, "shadow": False, "shadow_color": (0, 0, 0),
    "shadow_offset": (0, 4), "shadow_alpha": 0.35, "target": None, "logical": True,
}

_PILL_OPTS: Dict[str, Any] = {
    "bg_color": (14, 28, 48), "border_color": (0, 220, 255), "text_color": (0, 240, 255),
    "border_radius": None, "border_width": 1, "alpha": 1.0, "pad_x": 16, "pad_y": 8,
}

_TEXT_LOGICAL_OPTS: Dict[str, Any] = {
    "fgcolor": (255, 255, 255), "color": None, "anchor": "topleft", "align": "left",
    "alpha": 1.0, "shadow": False, "shadow_offset": (2, 2), "stroke_width": 0.0, "stroke_color": (0, 0, 0),
}

_ARROW_OPTS: Dict[str, Any] = {
    "alpha": 255, "thickness": 5, "arrowhead_size": 20, "progress": 1.0, "target": None, "logical": True,
}

_EVIDENCE_STRING_OPTS: Dict[str, Any] = {
    "progress": 1.0, "slack": 15.0, "color": "red", "width": 2.5,
    "shadow": True, "knot": True, "alpha": 1.0, "target": None, "logical": True,
}

_LOUPE_OPTS: Dict[str, Any] = {
    "center": None, "radius": 95.0, "zoom": 2.5, "source": None, "bezel_style": "tactical",
    "bezel_width": 9.0, "reticle": True, "reticle_color": "cyan", "show_callout_cone": True,
    "cone_color": None, "label": None, "subtitle": None, "handle": False,
    "handle_angle_deg": 45.0, "handle_length": 85.0, "glare_alpha": 1.0,
    "shadow": True, "progress": 1.0, "scan_phase": 0.0,
    "alpha": 1.0, "target": None, "logical": True,
}

_SCANNER_OPTS: Dict[str, Any] = {
    "progress": 0.5, "direction": "vertical", "palette": "cyan", "beam_color": None,
    "trail_length": 120.0, "beam_width": 3.0, "glow": True, "sparkles": True,
    "show_hud": True, "hud_text": None, "target_brackets": None, "revealed_surface": None,
    "alpha": 1.0, "time_sec": None, "target": None, "logical": True,
}

_RADAR_OPTS: Dict[str, Any] = {
    "radius": 240.0, "angle_deg": None, "palette": "emerald", "sweep_arc_deg": 65.0,
    "range_rings": 4, "azimuth_ticks": True, "bezel": True, "targets": None,
    "grid_lines": True, "hud_telemetry": True, "alpha": 1.0, "time_sec": None,
    "rpm": 20.0, "target": None, "logical": True,
}

_HEATMAP_OPTS: Dict[str, Any] = {
    "colormap": "turbo", "scan_p": None, "sweep_type": "linear", "max_intensity": 1.0,
    "radius": 75.0, "contour_lines": True, "contour_levels": 4, "show_colorbar": True,
    "alpha": 1.0, "time_sec": None, "target": None, "logical": True,
}

_WIRETAP_OPTS: Dict[str, Any] = {
    "time_sec": None, "total_time_sec": 60.0,
    "title": "AUDIO INTERCEPT // FREQ 142.85 MHz",
    "subtitle": "SOURCE: STRATEGIC MARITIME RECONNAISSANCE RELAY",
    "status": "RECORDING", "style": "oscilloscope", "color": (56, 189, 248),
    "analyzer": None, "alpha": 1.0, "target": None, "logical": True,
}

_PATH_TRACER_OPTS: Dict[str, Any] = {
    "trail_length": 160.0, "color": (56, 189, 248), "width": 3.0, "head_glow": True,
    "head_marker": True, "head_radius": 5.0, "alpha": 1.0, "target": None, "logical": True,
}


def _scale_path_obj(path: Any, sc: float) -> Any:
    """Scales a skia.Path or point sequence uniformly by sc."""
    if sc == 1.0:
        return path
    if isinstance(path, skia.Path):
        scaled = skia.Path()
        mat = skia.Matrix()
        mat.setScale(sc, sc)
        path.transform(mat, scaled)
        return scaled
    if hasattr(path, "path") and isinstance(path.path, skia.Path):
        scaled = skia.Path()
        mat = skia.Matrix()
        mat.setScale(sc, sc)
        path.path.transform(mat, scaled)
        return scaled
    if isinstance(path, (list, tuple)) and path and isinstance(path[0], (list, tuple)):
        return [(float(pt[0]) * sc, float(pt[1]) * sc) for pt in path]
    return path


def _poly_path(points: List[Tuple[float, float]]) -> skia.Path:
    """Builds a closed Skia polygon path from 2D vertices."""
    path = skia.Path()
    path.moveTo(float(points[0][0]), float(points[0][1]))
    for pt in points[1:]:
        path.lineTo(float(pt[0]), float(pt[1]))
    path.close()
    return path


def _scale_brackets(brackets: Optional[List[Dict[str, Any]]], sc: float) -> Optional[List[Dict[str, Any]]]:
    """Scales scanner target bracket dictionaries cleanly by sc."""
    if not brackets:
        return None
    out = []
    for b in brackets:
        b_copy = dict(b)
        if "pos" in b_copy:
            b_copy["pos"] = (float(b_copy["pos"][0]) * sc, float(b_copy["pos"][1]) * sc)
        if "size" in b_copy:
            b_copy["size"] = float(b_copy["size"]) * sc
        out.append(b_copy)
    return out


def _scale_radar_targets(targets: Optional[List[Dict[str, Any]]], sc: float) -> Optional[List[Dict[str, Any]]]:
    """Scales radar target blip coordinates and ranges cleanly by sc."""
    if not targets:
        return None
    out = []
    for tgt in targets:
        t_copy = dict(tgt)
        if "pos" in t_copy:
            t_copy["pos"] = (float(t_copy["pos"][0]) * sc, float(t_copy["pos"][1]) * sc)
        if "range" in t_copy:
            t_copy["range"] = float(t_copy["range"]) * sc
        out.append(t_copy)
    return out
