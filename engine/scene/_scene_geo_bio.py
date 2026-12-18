"""Cartography, geopolitical overlays, and biomedical/3D anatomy wrappers for GameScene."""

from typing import Any, Dict, Optional, Tuple

from engine.biology.human_anatomy import draw_3d_anatomical_organ as _render_3d_organ
from engine.utils.opts import expose_opts_signature, extract_opts

__all__ = ["_SceneGeoBioMixin"]

_MAP_OPTS: Dict[str, Any] = {
    "center_lat": 20.0,
    "center_lon": 0.0,
    "zoom": 1.0,
    "ocean_color": (232, 238, 245),
    "land_color": (248, 246, 240),
    "border_color": (205, 200, 190),
    "graticule": True,
    "graticule_color": (218, 226, 235),
    "projection": "mercator",
    "countries_layer": True,
    "target": None,
}

_GLOBE_OPTS: Dict[str, Any] = {
    "center_lat": 20.0,
    "center_lon": 0.0,
    "zoom": 1.0,
    "center": None,
    "radius": None,
    "style": "dark_slate",
    "ocean_color": None,
    "land_color": None,
    "border_color": None,
    "atmosphere_glow": True,
    "glow_color": None,
    "graticule": True,
    "alpha": 1.0,
    "target": None,
    "logical": True,
}

_COUNTRY_OPTS: Dict[str, Any] = {
    "center_lat": 23.8,
    "center_lon": 121.0,
    "zoom": 8.0,
    "fill_color": (254, 240, 138),
    "border_color": (234, 179, 8),
    "border_width": 2.5,
    "alpha": 1.0,
    "shadow": True,
    "glow": False,
    "projection": "mercator",
    "globe_center": None,
    "globe_radius": None,
    "target": None,
    "logical": True,
}

_CHOROPLETH_OPTS: Dict[str, Any] = {
    "colormap": "turbo",
    "min_val": None,
    "max_val": None,
    "center_lat": 20.0,
    "center_lon": 0.0,
    "zoom": 1.0,
    "projection": "mercator",
    "show_legend": True,
    "legend_title": "METRIC",
    "border_color": (15, 23, 42),
    "border_width": 1.0,
    "alpha": 1.0,
    "target": None,
    "logical": True,
}

_GEO_ROUTE_OPTS: Dict[str, Any] = {
    "progress": 1.0,
    "center_lat": 20.0,
    "center_lon": 0.0,
    "zoom": 1.0,
    "color": (14, 165, 233),
    "stroke_width": 2.5,
    "arc_height": 40.0,
    "dashed": True,
    "arrow": True,
    "vehicle_icon": None,
    "show_waypoints": True,
    "show_distance": True,
    "label": None,
    "label_bg": (16, 22, 34),
    "projection": "mercator",
    "globe_center": None,
    "globe_radius": None,
    "alpha": 1.0,
    "target": None,
    "logical": True,
}

_MAP_CALLOUT_OPTS: Dict[str, Any] = {
    "subtitle": None,
    "center_lat": 20.0,
    "center_lon": 0.0,
    "zoom": 1.0,
    "pin_color": (234, 179, 8),
    "alpha": 1.0,
    "projection": "mercator",
    "globe_center": None,
    "globe_radius": None,
    "target": None,
    "logical": True,
}

_ECG_OPTS: Dict[str, Any] = {
    "time_sec": None,
    "bpm": 72.0,
    "lead": "LEAD II",
    "color": None,
    "grid": True,
    "telemetry": True,
    "sweep": True,
    "alpha": 1.0,
    "target": None,
    "logical": True,
}

_BIOMETRICS_OPTS: Dict[str, Any] = {
    "time_sec": None,
    "bpm": 72.0,
    "spo2": 98.0,
    "blood_pressure": (120, 80),
    "resp_rate": 16.0,
    "temperature_c": 37.0,
    "patient_id": "PT-80492-X",
    "alpha": 1.0,
    "target": None,
    "logical": True,
}

_XRAY_OPTS: Dict[str, Any] = {
    "title": "DIGITAL RADIOGRAPHY // CHEST AP",
    "kvp": 120.0,
    "mas": 3.2,
    "patient_id": "ANON-0941",
    "inverted": False,
    "calipers": None,
    "anomaly_bracket": None,
    "alpha": 1.0,
    "target": None,
    "logical": True,
}

_ORGAN_OPTS: Dict[str, Any] = {
    "center": (960.0, 540.0),
    "size": 380.0,
    "yaw": 0.0,
    "pitch": 0.0,
    "roll": 0.0,
    "camera_distance": 460.0,
    "fov": 45.0,
    "light_dir": (0.5, 0.8, 1.0),
    "material": None,
    "view_mode": "solid",
    "mpr_slice": None,
    "show_compass": True,
    "show_graticule": True,
    "show_callouts": True,
    "show_calipers": False,
    "caliper_points": None,
    "bpm": 72.0,
    "show_telemetry": False,
    "telemetry_rect": None,
    "show_attribution": True,
    "alpha": 1.0,
    "target": None,
    "logical": True,
}

_HEART_OPTS: Dict[str, Any] = {k: v for k, v in _ORGAN_OPTS.items() if k not in ("fov", "light_dir", "material")}
_CALIPER_ORGAN_OPTS: Dict[str, Any] = {
    k: v for k, v in _ORGAN_OPTS.items()
    if k not in ("fov", "light_dir", "material", "bpm", "show_telemetry", "telemetry_rect")
}


class _SceneGeoBioMixin:
    """Mixin supplying cartography, ECG/biometrics HUDs, X-ray viewers, and 3D anatomy."""

    def _globe_scale_params(
        self, surf: Any, logical: bool, globe_center: Optional[Tuple[float, float]], globe_radius: Optional[float]
    ) -> Tuple[float, Optional[Tuple[float, float]], Optional[float]]:
        """Scales globe overlay parameters relative to target surface logical flag."""
        sc = self.scale if (surf is self.screen and logical) else 1.0
        eff_gc = (globe_center[0] * sc, globe_center[1] * sc) if globe_center is not None else None
        eff_gr = globe_radius * sc if globe_radius is not None else None
        return sc, eff_gc, eff_gr

    def draw_cartographic_map(self, **opts: Any) -> None:
        """Renders a vector geopolitical map with Mercator or Equirectangular projection."""
        o = extract_opts(opts, _MAP_OPTS, "draw_cartographic_map")
        surf = o["target"] if o["target"] is not None else self.screen
        surf.draw_cartographic_map(
            center_lat=o["center_lat"], center_lon=o["center_lon"], zoom=o["zoom"],
            ocean_color=o["ocean_color"], land_color=o["land_color"], border_color=o["border_color"],
            graticule=o["graticule"], graticule_color=o["graticule_color"],
            projection=o["projection"], countries_layer=o["countries_layer"],
        )

    def draw_cartographic_globe(self, **opts: Any) -> None:
        """Renders a 3D orthographic rotating Earth globe with atmosphere and borders."""
        o = extract_opts(opts, _GLOBE_OPTS, "draw_cartographic_globe")
        surf = o["target"] if o["target"] is not None else self.screen
        _, eff_center, eff_radius = self._globe_scale_params(surf, o["logical"], o["center"], o["radius"])
        surf.draw_cartographic_globe(
            center_lat=o["center_lat"], center_lon=o["center_lon"], zoom=o["zoom"],
            center=eff_center, radius=eff_radius, style=o["style"],
            ocean_color=o["ocean_color"], land_color=o["land_color"], border_color=o["border_color"],
            atmosphere_glow=o["atmosphere_glow"], glow_color=o["glow_color"],
            graticule=o["graticule"], alpha=o["alpha"],
        )

    def draw_country_highlight(self, country_code: str = "TWN", **opts: Any) -> None:
        """Renders an elevated geopolitical highlight over an ISO-3166 country or hotspot."""
        o = extract_opts(opts, _COUNTRY_OPTS, "draw_country_highlight")
        surf = o["target"] if o["target"] is not None else self.screen
        sc, eff_gc, eff_gr = self._globe_scale_params(surf, o["logical"], o["globe_center"], o["globe_radius"])
        surf.draw_country_highlight(
            country_code=country_code, center_lat=o["center_lat"], center_lon=o["center_lon"],
            zoom=o["zoom"], fill_color=o["fill_color"], border_color=o["border_color"],
            border_width=o["border_width"] * sc, alpha=o["alpha"], shadow=o["shadow"],
            glow=o["glow"], projection=o["projection"], globe_center=eff_gc, globe_radius=eff_gr,
        )

    def draw_choropleth(self, data: Dict[str, float], **opts: Any) -> None:
        """Renders a thematic choropleth data heatmap across sovereign countries."""
        o = extract_opts(opts, _CHOROPLETH_OPTS, "draw_choropleth")
        surf = o["target"] if o["target"] is not None else self.screen
        sc = self.scale if (surf is self.screen and o["logical"]) else 1.0
        surf.draw_choropleth(
            data=data, colormap=o["colormap"], min_val=o["min_val"], max_val=o["max_val"],
            center_lat=o["center_lat"], center_lon=o["center_lon"], zoom=o["zoom"],
            projection=o["projection"], show_legend=o["show_legend"], legend_title=o["legend_title"],
            border_color=o["border_color"], border_width=o["border_width"] * sc, alpha=o["alpha"],
        )

    def draw_geo_route(
        self, start_lat_lon: Tuple[float, float], end_lat_lon: Tuple[float, float], **opts: Any
    ) -> None:
        """Renders a great-circle transit arc or route between geographic coordinates."""
        o = extract_opts(opts, _GEO_ROUTE_OPTS, "draw_geo_route")
        surf = o["target"] if o["target"] is not None else self.screen
        sc, eff_gc, eff_gr = self._globe_scale_params(surf, o["logical"], o["globe_center"], o["globe_radius"])
        surf.draw_geo_route(
            start_lat_lon=start_lat_lon, end_lat_lon=end_lat_lon, progress=o["progress"],
            center_lat=o["center_lat"], center_lon=o["center_lon"], zoom=o["zoom"],
            color=o["color"], stroke_width=o["stroke_width"] * sc, arc_height=o["arc_height"] * sc,
            dashed=o["dashed"], arrow=o["arrow"], vehicle_icon=o["vehicle_icon"],
            show_waypoints=o["show_waypoints"], show_distance=o["show_distance"],
            label=o["label"], label_bg=o["label_bg"], projection=o["projection"],
            globe_center=eff_gc, globe_radius=eff_gr, alpha=o["alpha"],
        )

    def draw_map_callout(self, lat_lon: Tuple[float, float], title: str, **opts: Any) -> None:
        """Renders an anchored editorial billboard callout pin at geographic coordinates."""
        o = extract_opts(opts, _MAP_CALLOUT_OPTS, "draw_map_callout")
        surf = o["target"] if o["target"] is not None else self.screen
        _, eff_gc, eff_gr = self._globe_scale_params(surf, o["logical"], o["globe_center"], o["globe_radius"])
        surf.draw_map_callout(
            lat_lon=lat_lon, title=title, subtitle=o["subtitle"],
            center_lat=o["center_lat"], center_lon=o["center_lon"], zoom=o["zoom"],
            pin_color=o["pin_color"], alpha=o["alpha"], projection=o["projection"],
            globe_center=eff_gc, globe_radius=eff_gr,
        )

    def draw_ecg_strip(self, rect: Tuple[float, float, float, float] = (100.0, 800.0, 600.0, 160.0), **opts: Any) -> None:
        """Renders a synchronized clinical ECG telemetry strip."""
        o = extract_opts(opts, _ECG_OPTS, "draw_ecg_strip")
        surf = o["target"] if o["target"] is not None else self.screen
        sc = self.scale if (surf is self.screen and o["logical"]) else 1.0
        t_sec = self.t if o["time_sec"] is None else float(o["time_sec"])
        surf.draw_ecg_strip(
            rect=(rect[0] * sc, rect[1] * sc, rect[2] * sc, rect[3] * sc),
            time_sec=t_sec, bpm=o["bpm"], lead=o["lead"], color=o["color"],
            grid=o["grid"], telemetry=o["telemetry"], sweep=o["sweep"], alpha=o["alpha"],
        )

    def draw_action_potential_curve(
        self,
        rect: Tuple[float, float, float, float] = (1200.0, 700.0, 550.0, 240.0),
        time_sec: Optional[float] = None,
        color: Tuple[int, int, int] = (250, 204, 21),
        alpha: float = 1.0,
        target: Optional[Any] = None,
        logical: bool = True,
    ) -> None:
        """Renders an electrophysiological Action Potential membrane voltage curve."""
        surf = target if target is not None else self.screen
        sc = self.scale if (surf is self.screen and logical) else 1.0
        t_sec = self.t if time_sec is None else float(time_sec)
        surf.draw_action_potential_curve(
            rect=(rect[0] * sc, rect[1] * sc, rect[2] * sc, rect[3] * sc),
            time_sec=t_sec, color=color, alpha=alpha,
        )

    def draw_biometrics_hud(self, rect: Tuple[float, float, float, float] = (1420.0, 80.0, 440.0, 720.0), **opts: Any) -> None:
        """Renders a clinical ICU patient monitor HUD card with vital signs telemetry."""
        o = extract_opts(opts, _BIOMETRICS_OPTS, "draw_biometrics_hud")
        surf = o["target"] if o["target"] is not None else self.screen
        sc = self.scale if (surf is self.screen and o["logical"]) else 1.0
        t_sec = self.t if o["time_sec"] is None else float(o["time_sec"])
        surf.draw_biometrics_hud(
            rect=(rect[0] * sc, rect[1] * sc, rect[2] * sc, rect[3] * sc),
            time_sec=t_sec, bpm=o["bpm"], spo2=o["spo2"], blood_pressure=o["blood_pressure"],
            resp_rate=o["resp_rate"], temperature_c=o["temperature_c"],
            patient_id=o["patient_id"], alpha=o["alpha"],
        )

    def draw_xray_viewer(self, rect: Tuple[float, float, float, float] = (80.0, 80.0, 800.0, 920.0), **opts: Any) -> None:
        """Renders a clinical X-Ray viewing box with calipers and anomaly brackets."""
        o = extract_opts(opts, _XRAY_OPTS, "draw_xray_viewer")
        surf = o["target"] if o["target"] is not None else self.screen
        sc = self.scale if (surf is self.screen and o["logical"]) else 1.0
        if surf is self.screen and o["logical"]:
            s_rect = self.to_screen_rect(rect)
            eff_rect = (s_rect.x, s_rect.y, s_rect.w, s_rect.h)
        else:
            eff_rect = (rect[0], rect[1], rect[2], rect[3])
        calipers = o["calipers"]
        eff_calipers = ((calipers[0][0] * sc, calipers[0][1] * sc), (calipers[1][0] * sc, calipers[1][1] * sc)) if calipers is not None else None
        bracket = o["anomaly_bracket"]
        eff_bracket = (bracket[0] * sc, bracket[1] * sc, bracket[2] * sc, bracket[3]) if bracket is not None else None
        surf.draw_xray_viewer(
            rect=eff_rect, title=o["title"], kvp=o["kvp"], mas=o["mas"],
            patient_id=o["patient_id"], inverted=o["inverted"],
            calipers=eff_calipers, anomaly_bracket=eff_bracket, alpha=o["alpha"],
        )

    def draw_3d_anatomical_organ(self, organ: str = "heart", **opts: Any) -> None:
        """Renders a hospital-grade 3D clinical medical scan with physical depth buffering."""
        o = extract_opts(opts, _ORGAN_OPTS, "draw_3d_anatomical_organ")
        target_surf = o.pop("target")
        surf = target_surf if target_surf is not None else self.screen
        _render_3d_organ(surface=surf, organ=organ, **o)

    def draw_3d_anatomical_heart(self, **opts: Any) -> None:
        """Renders a clinical 3D heart with living myocardium PBR, coronaries, and pulsation."""
        o = extract_opts(opts, _HEART_OPTS, "draw_3d_anatomical_heart")
        self.draw_3d_anatomical_organ(organ="heart", **o)

    def draw_3d_anatomical_brain(self, **opts: Any) -> None:
        """Renders a clinical 3D MRI brain with cerebral cortex PBR and sulcal callouts."""
        o = extract_opts(opts, _CALIPER_ORGAN_OPTS, "draw_3d_anatomical_brain")
        self.draw_3d_anatomical_organ(organ="brain", **o)

    def draw_3d_anatomical_skull(self, **opts: Any) -> None:
        """Renders a clinical 3D helical CT skull and cervical spine."""
        o = extract_opts(opts, _CALIPER_ORGAN_OPTS, "draw_3d_anatomical_skull")
        self.draw_3d_anatomical_organ(organ="skull", **o)

    def draw_3d_anatomical_skeleton(self, **opts: Any) -> None:
        """Renders a clinical 3D helical CT human skeleton with cortical bone PBR."""
        o = extract_opts(opts, _CALIPER_ORGAN_OPTS, "draw_3d_anatomical_skeleton")
        self.draw_3d_anatomical_organ(organ="skeleton", **o)

    def draw_3d_anatomical_lungs(self, **opts: Any) -> None:
        """Renders clinical 3D pulmonary lungs, trachea, and bronchial tree."""
        o = extract_opts(opts, _CALIPER_ORGAN_OPTS, "draw_3d_anatomical_lungs")
        self.draw_3d_anatomical_organ(organ="lungs", **o)

    def draw_3d_anatomical_abdomen(self, **opts: Any) -> None:
        """Renders clinical 3D abdominal viscera."""
        o = extract_opts(opts, _CALIPER_ORGAN_OPTS, "draw_3d_anatomical_abdomen")
        self.draw_3d_anatomical_organ(organ="abdomen", **o)

    def draw_3d_anatomical_kidneys(self, **opts: Any) -> None:
        """Renders clinical 3D renal excretory system."""
        o = extract_opts(opts, _CALIPER_ORGAN_OPTS, "draw_3d_anatomical_kidneys")
        self.draw_3d_anatomical_organ(organ="kidneys", **o)

    def draw_3d_anatomical_full_body(self, **opts: Any) -> None:
        """Renders integrated multi-system complete human body 3D atlas."""
        o = extract_opts(opts, _CALIPER_ORGAN_OPTS, "draw_3d_anatomical_full_body")
        self.draw_3d_anatomical_organ(organ="full_body", **o)


for _fn, _defaults in (
    (_SceneGeoBioMixin.draw_cartographic_map, _MAP_OPTS),
    (_SceneGeoBioMixin.draw_cartographic_globe, _GLOBE_OPTS),
    (_SceneGeoBioMixin.draw_country_highlight, _COUNTRY_OPTS),
    (_SceneGeoBioMixin.draw_choropleth, _CHOROPLETH_OPTS),
    (_SceneGeoBioMixin.draw_geo_route, _GEO_ROUTE_OPTS),
    (_SceneGeoBioMixin.draw_map_callout, _MAP_CALLOUT_OPTS),
    (_SceneGeoBioMixin.draw_ecg_strip, _ECG_OPTS),
    (_SceneGeoBioMixin.draw_biometrics_hud, _BIOMETRICS_OPTS),
    (_SceneGeoBioMixin.draw_xray_viewer, _XRAY_OPTS),
    (_SceneGeoBioMixin.draw_3d_anatomical_organ, _ORGAN_OPTS),
    (_SceneGeoBioMixin.draw_3d_anatomical_heart, _HEART_OPTS),
    (_SceneGeoBioMixin.draw_3d_anatomical_brain, _CALIPER_ORGAN_OPTS),
    (_SceneGeoBioMixin.draw_3d_anatomical_skull, _CALIPER_ORGAN_OPTS),
    (_SceneGeoBioMixin.draw_3d_anatomical_skeleton, _CALIPER_ORGAN_OPTS),
    (_SceneGeoBioMixin.draw_3d_anatomical_lungs, _CALIPER_ORGAN_OPTS),
    (_SceneGeoBioMixin.draw_3d_anatomical_abdomen, _CALIPER_ORGAN_OPTS),
    (_SceneGeoBioMixin.draw_3d_anatomical_kidneys, _CALIPER_ORGAN_OPTS),
    (_SceneGeoBioMixin.draw_3d_anatomical_full_body, _CALIPER_ORGAN_OPTS),
):
    expose_opts_signature(_fn, _defaults)
