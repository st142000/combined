"""Cartography, biomedical 3D anatomy, background, path follower, and optical shader delegators."""

from typing import Any, Dict, List, Optional, Tuple, Union
import skia

from engine.core.rect import Rect
from engine.utils.opts import expose_opts_signature, extract_opts, resolve_addon

__all__ = ["_SurfaceDomainMixin"]

_GLOBE_OPT_DEFAULTS: Dict[str, Any] = {
    "radius": None, "style": "dark_slate", "ocean_color": None, "land_color": None,
    "border_color": None, "atmosphere_glow": True, "glow_color": None, "graticule": True, "alpha": 1.0,
}
_COUNTRY_OPT_DEFAULTS: Dict[str, Any] = {
    "border_color": (234, 179, 8), "border_width": 2.5, "alpha": 1.0, "shadow": True,
    "glow": False, "projection": "mercator", "globe_center": None, "globe_radius": None,
}
_CHOROPLETH_OPT_DEFAULTS: Dict[str, Any] = {
    "zoom": 1.0, "projection": "mercator", "show_legend": True, "legend_title": "METRIC",
    "border_color": (15, 23, 42), "border_width": 1.0, "alpha": 1.0,
}
_ROUTE_OPT_DEFAULTS: Dict[str, Any] = {
    "color": (14, 165, 233), "stroke_width": 2.5, "arc_height": 40.0, "dashed": True, "arrow": True,
    "vehicle_icon": None, "show_waypoints": True, "show_distance": True, "label": None,
    "label_bg": (16, 22, 34), "projection": "mercator", "globe_center": None, "globe_radius": None, "alpha": 1.0,
}
_CALLOUT_OPT_DEFAULTS: Dict[str, Any] = {
    "center_lat": 20.0, "center_lon": 0.0, "zoom": 1.0, "pin_color": (234, 179, 8),
    "alpha": 1.0, "projection": "mercator", "globe_center": None, "globe_radius": None,
}
_ORGAN_PRESET_OPT_DEFAULTS: Dict[str, Any] = {
    "view_mode": "solid", "mpr_slice": None, "show_compass": True, "show_graticule": True,
    "show_callouts": True, "show_calipers": False, "caliper_points": None, "alpha": 1.0,
    "show_attribution": True, "target_pos": (0.0, 0.0, 0.0), "logical": True,
}
_HEART_OPT_DEFAULTS: Dict[str, Any] = {
    "bpm": 72.0, "show_telemetry": False, "telemetry_rect": None, **_ORGAN_PRESET_OPT_DEFAULTS,
}
_ORGAN_OPT_DEFAULTS: Dict[str, Any] = {
    "fov": 45.0, "light_dir": (0.5, 0.8, 1.0), "material": None, **_HEART_OPT_DEFAULTS,
}


class _SurfaceDomainMixin:
    """Cartography, biomedical, environment, path tracer, and optical filter surface helpers."""

    def draw_cartographic_map(
        self,
        center_lat: float = 20.0,
        center_lon: float = 0.0,
        zoom: float = 1.0,
        ocean_color: Tuple[int, int, int] = (232, 238, 245),
        land_color: Tuple[int, int, int] = (248, 246, 240),
        border_color: Tuple[int, int, int] = (205, 200, 190),
        graticule: bool = True,
        graticule_color: Tuple[int, int, int] = (218, 226, 235),
        projection: str = "mercator",
        countries_layer: bool = True,
    ) -> None:
        """Render a vector geopolitical map using Mercator or Equirectangular projection."""
        fn = resolve_addon("engine.maps", "draw_cartographic_map")
        fn(self.canvas, center_lat=center_lat, center_lon=center_lon, zoom=zoom, width=float(self.width), height=float(self.height), ocean_color=ocean_color, land_color=land_color, border_color=border_color, graticule=graticule, graticule_color=graticule_color, projection=projection, countries_layer=countries_layer)

    def draw_cartographic_globe(
        self,
        center_lat: float = 20.0,
        center_lon: float = 0.0,
        zoom: float = 1.0,
        center: Optional[Tuple[float, float]] = None,
        **opts,
    ) -> None:
        """Render a 3D spherical globe with orthographic projection and atmospheric rim glow."""
        cfg = extract_opts(opts, _GLOBE_OPT_DEFAULTS, "Surface.draw_cartographic_globe")
        fn = resolve_addon("engine.maps", "draw_cartographic_globe")
        fn(self.canvas, center_lat=center_lat, center_lon=center_lon, zoom=zoom, center=center, width=float(self.width), height=float(self.height), **cfg)

    expose_opts_signature(draw_cartographic_globe, _GLOBE_OPT_DEFAULTS)

    def draw_country_highlight(
        self,
        country_code: str = "TWN",
        center_lat: float = 23.8,
        center_lon: float = 121.0,
        zoom: float = 8.0,
        fill_color: Tuple[int, int, int] = (254, 240, 138),
        **opts,
    ) -> None:
        """Render a geopolitical highlight polygon for ISO-3166 alpha-3 ``country_code``."""
        cfg = extract_opts(opts, _COUNTRY_OPT_DEFAULTS, "Surface.draw_country_highlight")
        fn = resolve_addon("engine.maps", "draw_country_highlight")
        fn(self.canvas, country_code=country_code, center_lat=center_lat, center_lon=center_lon, zoom=zoom, width=float(self.width), height=float(self.height), fill_color=fill_color, **cfg)

    expose_opts_signature(draw_country_highlight, _COUNTRY_OPT_DEFAULTS)

    def draw_choropleth(
        self,
        data: Dict[str, float],
        colormap: str = "turbo",
        min_val: Optional[float] = None,
        max_val: Optional[float] = None,
        center_lat: float = 20.0,
        center_lon: float = 0.0,
        **opts,
    ) -> None:
        """Render a thematic choropleth heatmap across sovereign countries."""
        cfg = extract_opts(opts, _CHOROPLETH_OPT_DEFAULTS, "Surface.draw_choropleth")
        fn = resolve_addon("engine.maps", "draw_choropleth")
        fn(self.canvas, data=data, colormap=colormap, min_val=min_val, max_val=max_val, center_lat=center_lat, center_lon=center_lon, width=float(self.width), height=float(self.height), **cfg)

    expose_opts_signature(draw_choropleth, _CHOROPLETH_OPT_DEFAULTS)

    def draw_geo_route(
        self,
        start_lat_lon: Tuple[float, float],
        end_lat_lon: Tuple[float, float],
        progress: float = 1.0,
        center_lat: float = 20.0,
        center_lon: float = 0.0,
        zoom: float = 1.0,
        **opts,
    ) -> None:
        """Render a great-circle transit arc between two geographic coordinates."""
        cfg = extract_opts(opts, _ROUTE_OPT_DEFAULTS, "Surface.draw_geo_route")
        fn = resolve_addon("engine.maps", "draw_geo_route")
        fn(self.canvas, start_lat_lon=start_lat_lon, end_lat_lon=end_lat_lon, progress=progress, center_lat=center_lat, center_lon=center_lon, zoom=zoom, width=float(self.width), height=float(self.height), **cfg)

    expose_opts_signature(draw_geo_route, _ROUTE_OPT_DEFAULTS)

    def draw_map_callout(
        self,
        lat_lon: Tuple[float, float],
        title: str,
        subtitle: Optional[str] = None,
        **opts: Any,
    ) -> None:
        """Render an anchored editorial callout pin at ``lat_lon``."""
        st = extract_opts(opts, _CALLOUT_OPT_DEFAULTS, "draw_map_callout")
        fn = resolve_addon("engine.maps", "draw_map_callout")
        fn(
            self.canvas,
            lat_lon=lat_lon,
            title=title,
            subtitle=subtitle,
            center_lat=st["center_lat"],
            center_lon=st["center_lon"],
            zoom=st["zoom"],
            width=float(self.width),
            height=float(self.height),
            pin_color=st["pin_color"],
            alpha=st["alpha"],
            projection=st["projection"],
            globe_center=st["globe_center"],
            globe_radius=st["globe_radius"],
        )

    expose_opts_signature(draw_map_callout, _CALLOUT_OPT_DEFAULTS)

    def draw_ecg_strip(
        self,
        rect: Tuple[float, float, float, float] = (100.0, 800.0, 600.0, 160.0),
        time_sec: float = 0.0,
        bpm: float = 72.0,
        lead: str = "LEAD II",
        color: Optional[Tuple[int, int, int]] = None,
        grid: bool = True,
        telemetry: bool = True,
        sweep: bool = True,
        alpha: float = 1.0,
    ) -> None:
        """Render a clinical Lead ECG telemetry strip synchronized to ``bpm``."""
        fn = resolve_addon("engine.biology.human_anatomy.systems.cardiovascular", "draw_ecg_strip")
        fn(self.canvas, rect=rect, time_sec=time_sec, bpm=bpm, lead=lead, color=color, grid=grid, telemetry=telemetry, sweep=sweep, alpha=alpha)

    def draw_action_potential_curve(
        self,
        rect: Tuple[float, float, float, float] = (1200.0, 700.0, 550.0, 240.0),
        time_sec: float = 0.0,
        color: Tuple[int, int, int] = (250, 204, 21),
        alpha: float = 1.0,
    ) -> None:
        """Render an electrophysiological neuronal action potential curve."""
        fn = resolve_addon("engine.biology.human_anatomy.systems.neurology", "draw_action_potential_curve")
        fn(self.canvas, rect=rect, time_sec=time_sec, color=color, alpha=alpha)

    def draw_biometrics_hud(
        self,
        rect: Tuple[float, float, float, float] = (1420.0, 80.0, 440.0, 720.0),
        time_sec: float = 0.0,
        bpm: float = 72.0,
        spo2: float = 98.0,
        blood_pressure: Tuple[int, int] = (120, 80),
        resp_rate: float = 16.0,
        temperature_c: float = 37.0,
        patient_id: str = "PT-80492-X",
        alpha: float = 1.0,
    ) -> None:
        """Render a multi-parameter clinical ICU vital-signs HUD panel."""
        fn = resolve_addon("engine.biology.human_anatomy.modes", "draw_biometrics_hud")
        fn(self.canvas, rect=rect, time_sec=time_sec, bpm=bpm, spo2=spo2, blood_pressure=blood_pressure, resp_rate=resp_rate, temperature_c=temperature_c, patient_id=patient_id, alpha=alpha)

    def draw_xray_viewer(
        self,
        rect: Tuple[float, float, float, float] = (80.0, 80.0, 800.0, 920.0),
        title: str = "DIGITAL RADIOGRAPHY // CHEST AP",
        kvp: float = 120.0,
        mas: float = 3.2,
        patient_id: str = "ANON-0941",
        inverted: bool = False,
        calipers: Optional[Tuple[Tuple[float, float], Tuple[float, float]]] = None,
        anomaly_bracket: Optional[Tuple[float, float, float, str]] = None,
        alpha: float = 1.0,
    ) -> None:
        """Render a clinical X-Ray viewer illuminator with radiopaque calipers."""
        fn = resolve_addon("engine.biology.human_anatomy.modes", "draw_xray_viewer")
        fn(self.canvas, rect=rect, title=title, kvp=kvp, mas=mas, patient_id=patient_id, inverted=inverted, calipers=calipers, anomaly_bracket=anomaly_bracket, alpha=alpha)

    def draw_coronary_artery_cross_section(
        self,
        center: Tuple[float, float] = (480.0, 520.0),
        radius: float = 140.0,
        stage: int = 1,
        time_sec: float = 0.0,
        show_labels: bool = True,
        alpha: float = 1.0,
    ) -> None:
        """Render a coronary artery histological cross-section across pathology stages."""
        fn = resolve_addon("engine.biology.pathology.coronary_artery_disease", "draw_coronary_artery_cross_section")
        fn(surface=self, center=center, radius=radius, stage=stage, time_sec=time_sec, show_labels=show_labels, alpha=alpha)

    def draw_pathological_ecg(
        self,
        rect: Tuple[float, float, float, float] = (100.0, 780.0, 760.0, 200.0),
        time_sec: float = 0.0,
        stage: int = 1,
        alpha: float = 1.0,
    ) -> None:
        """Render a clinical Lead II ECG tracing showing STEMI elevation or recovery."""
        fn = resolve_addon("engine.biology.pathology.coronary_artery_disease", "draw_pathological_ecg")
        fn(surface=self, rect=rect, time_sec=time_sec, stage=stage, alpha=alpha)

    def draw_clinical_biomarkers_card(
        self,
        rect: Tuple[float, float, float, float] = (1492.0, 100.0, 380.0, 840.0),
        stage: int = 1,
        alpha: float = 1.0,
    ) -> None:
        """Render a clinical telemetry card showing cardiac biomarkers."""
        fn = resolve_addon("engine.biology.pathology.coronary_artery_disease", "draw_clinical_biomarkers_card")
        fn(surface=self, rect=rect, stage=stage, alpha=alpha)

    def draw_3d_anatomical_organ(
        self,
        organ: str = "heart",
        center: Tuple[float, float] = (960.0, 540.0),
        size: float = 380.0,
        yaw: float = 0.0,
        pitch: float = 0.0,
        roll: float = 0.0,
        camera_distance: float = 460.0,
        **opts,
    ) -> None:
        """Render a 3D hardware depth-buffered clinical anatomical scan."""
        cfg = extract_opts(opts, _ORGAN_OPT_DEFAULTS, "Surface.draw_3d_anatomical_organ")
        fn = resolve_addon("engine.biology.human_anatomy", "draw_3d_anatomical_organ")
        fn(surface=self, organ=organ, center=center, size=size, yaw=yaw, pitch=pitch, roll=roll, camera_distance=camera_distance, **cfg)

    expose_opts_signature(draw_3d_anatomical_organ, _ORGAN_OPT_DEFAULTS)

    def draw_3d_anatomical_heart(
        self,
        center: Tuple[float, float] = (960.0, 540.0),
        size: float = 380.0,
        yaw: float = 0.0,
        pitch: float = 0.0,
        roll: float = 0.0,
        camera_distance: float = 460.0,
        **opts,
    ) -> None:
        """Render a clinical 3D heart model with cardiac pulsation."""
        cfg = extract_opts(opts, _HEART_OPT_DEFAULTS, "Surface.draw_3d_anatomical_heart")
        self.draw_3d_anatomical_organ(organ="heart", center=center, size=size, yaw=yaw, pitch=pitch, roll=roll, camera_distance=camera_distance, **cfg)

    expose_opts_signature(draw_3d_anatomical_heart, _HEART_OPT_DEFAULTS)

    def _draw_organ_preset(
        self, organ: str, center: Tuple[float, float], size: float,
        yaw: float, pitch: float, roll: float, camera_distance: float, opts: Dict[str, Any], fn_name: str,
    ) -> None:
        """Shared forwarder for non-cardiac 3D anatomical organ shortcuts."""
        cfg = extract_opts(opts, _ORGAN_PRESET_OPT_DEFAULTS, f"Surface.{fn_name}")
        self.draw_3d_anatomical_organ(organ=organ, center=center, size=size, yaw=yaw, pitch=pitch, roll=roll, camera_distance=camera_distance, **cfg)

    def draw_3d_anatomical_brain(
        self, center: Tuple[float, float] = (960.0, 540.0), size: float = 380.0,
        yaw: float = 0.0, pitch: float = 0.0, roll: float = 0.0, camera_distance: float = 460.0, **opts,
    ) -> None:
        """Render a clinical 3D MRI brain atlas."""
        self._draw_organ_preset("brain", center, size, yaw, pitch, roll, camera_distance, opts, "draw_3d_anatomical_brain")

    def draw_3d_anatomical_skull(
        self, center: Tuple[float, float] = (960.0, 540.0), size: float = 380.0,
        yaw: float = 0.0, pitch: float = 0.0, roll: float = 0.0, camera_distance: float = 460.0, **opts,
    ) -> None:
        """Render a clinical 3D CT human skull model."""
        self._draw_organ_preset("skull", center, size, yaw, pitch, roll, camera_distance, opts, "draw_3d_anatomical_skull")

    def draw_3d_anatomical_skeleton(
        self, center: Tuple[float, float] = (960.0, 540.0), size: float = 380.0,
        yaw: float = 0.0, pitch: float = 0.0, roll: float = 0.0, camera_distance: float = 460.0, **opts,
    ) -> None:
        """Render a clinical 3D CT skeletal system."""
        self._draw_organ_preset("skeleton", center, size, yaw, pitch, roll, camera_distance, opts, "draw_3d_anatomical_skeleton")

    def draw_3d_anatomical_lungs(
        self, center: Tuple[float, float] = (960.0, 540.0), size: float = 380.0,
        yaw: float = 0.0, pitch: float = 0.0, roll: float = 0.0, camera_distance: float = 460.0, **opts,
    ) -> None:
        """Render a clinical 3D pulmonary respiratory system."""
        self._draw_organ_preset("lungs", center, size, yaw, pitch, roll, camera_distance, opts, "draw_3d_anatomical_lungs")

    def draw_3d_anatomical_abdomen(
        self, center: Tuple[float, float] = (960.0, 540.0), size: float = 380.0,
        yaw: float = 0.0, pitch: float = 0.0, roll: float = 0.0, camera_distance: float = 460.0, **opts,
    ) -> None:
        """Render a clinical 3D abdominal viscera atlas."""
        self._draw_organ_preset("abdomen", center, size, yaw, pitch, roll, camera_distance, opts, "draw_3d_anatomical_abdomen")

    def draw_3d_anatomical_kidneys(
        self, center: Tuple[float, float] = (960.0, 540.0), size: float = 380.0,
        yaw: float = 0.0, pitch: float = 0.0, roll: float = 0.0, camera_distance: float = 460.0, **opts,
    ) -> None:
        """Render a clinical 3D renal excretory system."""
        self._draw_organ_preset("kidneys", center, size, yaw, pitch, roll, camera_distance, opts, "draw_3d_anatomical_kidneys")

    def draw_3d_anatomical_full_body(
        self, center: Tuple[float, float] = (960.0, 540.0), size: float = 380.0,
        yaw: float = 0.0, pitch: float = 0.0, roll: float = 0.0, camera_distance: float = 460.0, **opts,
    ) -> None:
        """Render the integrated multi-system complete human body 3D atlas."""
        self._draw_organ_preset("full_body", center, size, yaw, pitch, roll, camera_distance, opts, "draw_3d_anatomical_full_body")

    for _organ_fn in (
        draw_3d_anatomical_brain, draw_3d_anatomical_skull, draw_3d_anatomical_skeleton,
        draw_3d_anatomical_lungs, draw_3d_anatomical_abdomen, draw_3d_anatomical_kidneys, draw_3d_anatomical_full_body,
    ):
        expose_opts_signature(_organ_fn, _ORGAN_PRESET_OPT_DEFAULTS)

    def draw_paper_background(
        self,
        preset: str = "newsprint",
        vignette: bool = True,
        vignette_intensity: float = 0.22,
        crosshairs: bool = True,
        dot_grid: bool = False,
        time: float = 0.0,
    ) -> None:
        """Fill the surface with tactile archival newsprint or parchment texture."""
        cls = resolve_addon("engine.environment", "PaperBackground")
        cls(width=self.width, height=self.height, preset=preset, vignette=vignette, vignette_intensity=vignette_intensity, crosshairs=crosshairs, dot_grid=dot_grid).draw(self.canvas, time_sec=time)

    def draw_path_tracer(
        self,
        path: Union[skia.Path, List[Tuple[float, float]], Any],
        progress: float,
        trail_length: float = 160.0,
        color: Union[str, Tuple[int, int, int]] = (56, 189, 248),
        width: float = 3.0,
        head_glow: bool = True,
        head_marker: bool = True,
        head_radius: float = 5.0,
        alpha: float = 1.0,
    ) -> None:
        """Render an animated glowing comet tracer along ``path``."""
        cls = resolve_addon("engine.geometry.path_follower", "PathFollower")
        follower = path if isinstance(path, cls) else cls(path)
        follower.draw_tracer(self.canvas, progress=progress, trail_length=trail_length, color=color, width=width, head_glow=head_glow, head_marker=head_marker, head_radius=head_radius, alpha=alpha)

    def follow_path(
        self,
        path: Union[skia.Path, List[Tuple[float, float]], Any],
        progress: float,
        offset: Tuple[float, float] = (0.0, 0.0),
        scale: float = 1.0,
        include_bank: bool = True,
    ):
        """Return a context manager aligning the canvas transform to ``path`` at ``progress``."""
        cls = resolve_addon("engine.geometry.path_follower", "PathFollower")
        follower = path if isinstance(path, cls) else cls(path)
        return follower.apply_transform(self.canvas, progress=progress, offset=offset, scale=scale, include_bank=include_bank)

    def draw_film_grain(
        self,
        rect: Optional[Union[skia.Rect, Rect, Tuple[float, float, float, float]]] = None,
        intensity: Optional[float] = None,
        time_sec: float = 0.0,
        preset: Optional[str] = None,
        monochrome: bool = True,
        shutter_fps: float = 24.0,
        blend_mode: skia.BlendMode = skia.BlendMode.kOverlay,
        tile_size: int = 128,
        seed: int = 42,
    ) -> None:
        """Overlay high-pass blue-noise film grain across ``rect`` or the full surface."""
        fn = resolve_addon("engine.shaders.grain", "draw_film_grain")
        fn(self.canvas, rect=rect if rect is not None else skia.Rect(0, 0, self.width, self.height), intensity=intensity, time_sec=time_sec, preset=preset, monochrome=monochrome, shutter_fps=shutter_fps, blend_mode=blend_mode, tile_size=tile_size, seed=seed)

    def apply_film_grain(
        self,
        intensity: Optional[float] = None,
        time_sec: float = 0.0,
        preset: Optional[str] = "35mm",
        monochrome: bool = True,
        sensitometry: bool = True,
    ) -> "Any":
        """Apply optical film grain across the surface and return ``self``."""
        fn = resolve_addon("engine.shaders.grain", "apply_film_grain")
        fn(surface=self, intensity=intensity, time_sec=time_sec, preset=preset, monochrome=monochrome, sensitometry=sensitometry)
        return self

    def apply_gradient_debanding(self, strength: float = 1.0, time_sec: float = 0.0) -> "Any":
        """Apply blue-noise TPDF dithering to eliminate gradient quantization banding."""
        fn = resolve_addon("engine.shaders.grain", "apply_gradient_debanding")
        fn(surface=self, strength=strength, time_sec=time_sec)
        return self

    def apply_depth_of_field(
        self,
        focus_y: float = 0.55,
        focal_range: float = 0.22,
        max_blur: float = 16.0,
        angle_deg: float = 0.0,
        bokeh_boost: float = 1.4,
        aperture_blades: int = 6,
    ) -> "Any":
        """Apply continuous optical depth of field across the surface."""
        fn = resolve_addon("engine.shaders.dof", "apply_depth_of_field")
        fn(surface=self, focus_y=focus_y, focal_range=focal_range, max_blur=max_blur, angle_deg=angle_deg, bokeh_boost=bokeh_boost, aperture_blades=aperture_blades)
        return self

    def apply_tilt_shift_dof(
        self,
        focus_y: float = 0.50,
        focal_range: float = 0.20,
        max_blur: float = 16.0,
        angle_deg: float = 0.0,
        bokeh_boost: float = 1.5,
    ) -> "Any":
        """Apply miniature tilt-shift depth of field and return ``self``."""
        return self.apply_depth_of_field(focus_y=focus_y, focal_range=focal_range, max_blur=max_blur, angle_deg=angle_deg, bokeh_boost=bokeh_boost)

    def apply_bokeh_blur(
        self,
        blur_radius: float = 12.0,
        bokeh_boost: float = 1.4,
        aperture_blades: int = 6,
    ) -> "Any":
        """Apply specular bokeh blur across the surface and return ``self``."""
        fn = resolve_addon("engine.shaders.dof", "apply_bokeh_blur")
        fn(surface=self, blur_radius=blur_radius, bokeh_boost=bokeh_boost, aperture_blades=aperture_blades)
        return self
