"""Visual journalism and cartographic delegation helpers for ``GraphicCanvas``."""

from typing import Any, Dict, List, Optional, Tuple, Union

from engine.core.rect import Rect
from engine.utils.opts import expose_opts_signature, extract_opts

__all__ = ["_GraphicCanvasJournalismMixin"]

_CANVAS_ROUTE_OPT_DEFAULTS: Dict[str, Any] = {
    "progress": 1.0,
    "center_lat": 20.0,
    "center_lon": 0.0,
    "zoom": 1.0,
    "color": (14, 165, 233),
    "stroke_width": 2.5,
    "arc_height": 40.0,
    "dashed": True,
    "arrow": True,
    "label": None,
    "label_bg": (15, 23, 42),
    "projection": "mercator",
}


class _GraphicCanvasJournalismMixin:
    """Provides archival paper, stamps, redactions, and vector map methods on ``GraphicCanvas``."""

    def draw_paper_background(
        self,
        preset: str = "newsprint",
        vignette: bool = True,
        vignette_intensity: float = 0.22,
        crosshairs: bool = True,
        dot_grid: bool = False,
        time: float = 0.0,
    ) -> "GraphicCanvas":
        """Fills canvas with tactile archival newsprint or parchment paper texture."""
        self.surface.draw_paper_background(
            preset=preset, vignette=vignette, vignette_intensity=vignette_intensity,
            crosshairs=crosshairs, dot_grid=dot_grid, time=time,
        )
        return self

    def draw_highlighter_stroke(
        self,
        rect: Union[Rect, Tuple[float, float, float, float]],
        progress: float = 1.0,
        color: Union[str, Tuple[int, int, int]] = "yellow",
        alpha: float = 0.78,
        chisel_angle_deg: float = 0.0,
        wet_ink: bool = True,
    ) -> "GraphicCanvas":
        """Renders an authentic chisel-tip highlighter stroke across text."""
        self.surface.draw_highlighter_stroke(rect, progress=progress, color=color, alpha=alpha, chisel_angle_deg=chisel_angle_deg, wet_ink=wet_ink)
        return self

    def draw_redaction_bar(
        self,
        rect: Union[Rect, Tuple[float, float, float, float]],
        progress: float = 1.0,
        color: Tuple[int, int, int] = (16, 18, 22),
        alpha: float = 1.0,
        jitter: bool = True,
        wet_edges: bool = True,
    ) -> "GraphicCanvas":
        """Renders an archival Sharpie redaction censorship bar across text."""
        self.surface.draw_redaction_bar(rect, progress=progress, color=color, alpha=alpha, jitter=jitter, wet_edges=wet_edges)
        return self

    def draw_archival_stamp(
        self,
        text: str = "DECLASSIFIED",
        pos: Tuple[float, float] = (960.0, 540.0),
        angle_deg: Optional[float] = None,
        color: Optional[Tuple[int, int, int]] = None,
        size: float = 24.0,
        alpha: float = 0.90,
        grunge: bool = True,
        border_width: Optional[float] = None,
    ) -> "GraphicCanvas":
        """Renders a vintage archival rubber stamp with slanted rotation."""
        self.surface.draw_archival_stamp(
            text=text, pos=pos, angle_deg=angle_deg, color=color, size=size, alpha=alpha, grunge=grunge, border_width=border_width,
        )
        return self

    def draw_document_sheet(
        self,
        rect: Union[Rect, Tuple[float, float, float, float]],
        title: Optional[str] = "DECLASSIFIED REPORT",
        subtitle: Optional[str] = "NATIONAL SECURITY ARCHIVE",
        body_lines: Optional[List[str]] = None,
        paper_color: Tuple[int, int, int] = (248, 246, 240),
        alpha: float = 1.0,
        corner_fold: bool = True,
        shadow: bool = True,
    ) -> "GraphicCanvas":
        """Renders an investigative document sheet with physical paper aesthetics."""
        self.surface.draw_document_sheet(
            rect, title=title, subtitle=subtitle, body_lines=body_lines, paper_color=paper_color, alpha=alpha, corner_fold=corner_fold, shadow=shadow,
        )
        return self

    def draw_photo_cutout(
        self,
        image: Any,
        pos: Tuple[float, float],
        size: Optional[Tuple[float, float]] = None,
        sticker_border: float = 4.0,
        border_color: Tuple[int, int, int] = (255, 255, 255),
        rotation_deg: float = 0.0,
        alpha: float = 1.0,
        shadow: bool = True,
    ) -> "GraphicCanvas":
        """Renders an archival photo cutout with elevated drop shadow and sticker border."""
        self.surface.draw_photo_cutout(
            image=image, pos=pos, size=size, sticker_border=sticker_border, border_color=border_color,
            rotation_deg=rotation_deg, alpha=alpha, shadow=shadow,
        )
        return self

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
    ) -> "GraphicCanvas":
        """Renders a vector geopolitical map with Spherical Mercator projection."""
        self.surface.draw_cartographic_map(
            center_lat=center_lat, center_lon=center_lon, zoom=zoom, ocean_color=ocean_color, land_color=land_color,
            border_color=border_color, graticule=graticule, graticule_color=graticule_color, projection=projection,
        )
        return self

    def draw_country_highlight(
        self,
        country_code: str = "TWN",
        center_lat: float = 23.8,
        center_lon: float = 121.0,
        zoom: float = 8.0,
        fill_color: Tuple[int, int, int] = (254, 240, 138),
        border_color: Tuple[int, int, int] = (234, 179, 8),
        border_width: float = 2.5,
        alpha: float = 1.0,
        shadow: bool = True,
        projection: str = "mercator",
    ) -> "GraphicCanvas":
        """Renders an elevated geopolitical highlight over a target country."""
        self.surface.draw_country_highlight(
            country_code=country_code, center_lat=center_lat, center_lon=center_lon, zoom=zoom, fill_color=fill_color,
            border_color=border_color, border_width=border_width, alpha=alpha, shadow=shadow, projection=projection,
        )
        return self

    def draw_geo_route(
        self,
        start_lat_lon: Tuple[float, float],
        end_lat_lon: Tuple[float, float],
        **opts: Any,
    ) -> "GraphicCanvas":
        """Renders a great-circle arced transit route or flight path."""
        st = extract_opts(opts, _CANVAS_ROUTE_OPT_DEFAULTS, "draw_geo_route")
        self.surface.draw_geo_route(start_lat_lon=start_lat_lon, end_lat_lon=end_lat_lon, **st)
        return self

    expose_opts_signature(draw_geo_route, _CANVAS_ROUTE_OPT_DEFAULTS)

    def draw_map_callout(
        self,
        lat_lon: Tuple[float, float],
        title: str,
        subtitle: Optional[str] = None,
        center_lat: float = 20.0,
        center_lon: float = 0.0,
        zoom: float = 1.0,
        pin_color: Tuple[int, int, int] = (234, 179, 8),
        alpha: float = 1.0,
        projection: str = "mercator",
    ) -> "GraphicCanvas":
        """Renders an anchored editorial billboard callout pin."""
        self.surface.draw_map_callout(
            lat_lon=lat_lon, title=title, subtitle=subtitle, center_lat=center_lat, center_lon=center_lon,
            zoom=zoom, pin_color=pin_color, alpha=alpha, projection=projection,
        )
        return self

    def draw_evidence_string(
        self,
        p1: Tuple[float, float],
        p2: Tuple[float, float],
        progress: float = 1.0,
        slack: float = 15.0,
        color: Union[str, Tuple[int, int, int]] = "red",
        width: float = 2.5,
        shadow: bool = True,
        knot: bool = True,
        alpha: float = 1.0,
    ) -> "GraphicCanvas":
        """Renders a catenary detective evidence yarn string between ``p1`` and ``p2``."""
        self.surface.draw_evidence_string(
            p1=p1, p2=p2, progress=progress, slack=slack, color=color, width=width, shadow=shadow, knot=knot, alpha=alpha,
        )
        return self

    def draw_pushpin(
        self,
        pos: Tuple[float, float],
        color: Union[str, Tuple[int, int, int]] = "ruby",
        radius: float = 7.0,
        shadow: bool = True,
        alpha: float = 1.0,
    ) -> "GraphicCanvas":
        """Renders a 3D archival pushpin with elevation shadow and specular glint."""
        self.surface.draw_pushpin(pos=pos, color=color, radius=radius, shadow=shadow, alpha=alpha)
        return self

    def draw_masking_tape(
        self,
        rect: Union[Rect, Tuple[float, float, float, float]],
        angle_deg: float = 0.0,
        torn_edges: bool = True,
        color: Union[str, Tuple[int, int, int]] = "beige",
        alpha: float = 0.85,
        shadow: bool = True,
        creases: bool = True,
    ) -> "GraphicCanvas":
        """Renders serrated drafting masking tape across ``rect``."""
        self.surface.draw_masking_tape(
            rect=rect, angle_deg=angle_deg, torn_edges=torn_edges, color=color, alpha=alpha, shadow=shadow, creases=creases,
        )
        return self

    def draw_magnifying_loupe(
        self,
        source_pos: Tuple[float, float],
        center: Optional[Tuple[float, float]] = None,
        radius: float = 95.0,
        zoom: float = 2.5,
        source: Optional[Any] = None,
        **opts: Any,
    ) -> "GraphicCanvas":
        """Renders a forensic optical magnifying loupe magnifying ``source_pos``."""
        self.surface.draw_magnifying_loupe(
            source_pos=source_pos, center=center, radius=radius, zoom=zoom,
            source=source if source is not None else self.surface, **opts,
        )
        return self

    def draw_document_scanner(
        self,
        rect: Union[Rect, Tuple[float, float, float, float]],
        progress: float = 0.5,
        direction: str = "vertical",
        palette: str = "cyan",
        beam_color: Optional[Union[str, Tuple[int, int, int]]] = None,
        **opts: Any,
    ) -> "GraphicCanvas":
        """Renders a luminous laser document scanner sweeping across ``rect``."""
        self.surface.draw_document_scanner(
            rect=(float(rect[0]), float(rect[1]), float(rect[2]), float(rect[3])),
            progress=progress, direction=direction, palette=palette, beam_color=beam_color, **opts,
        )
        return self

    def draw_radar_sweeper(
        self,
        center: Tuple[float, float],
        radius: float = 240.0,
        angle_deg: float = 0.0,
        palette: str = "emerald",
        **opts: Any,
    ) -> "GraphicCanvas":
        """Renders a rotating PPI radar scope with persistence beam and target blips."""
        self.surface.draw_radar_sweeper(
            center=center, radius=radius, angle_deg=angle_deg, palette=palette, **opts,
        )
        return self

    def draw_heatmap_sweeper(
        self,
        rect: Union[Rect, Tuple[float, float, float, float]],
        points: List[Union[Tuple[float, float, float], Tuple[float, float, float, float]]],
        colormap: str = "turbo",
        scan_p: Optional[float] = None,
        sweep_type: str = "linear",
        **opts: Any,
    ) -> "GraphicCanvas":
        """Renders a continuous 2D Gaussian density heatmap across ``rect``."""
        self.surface.draw_heatmap_sweeper(
            rect=(float(rect[0]), float(rect[1]), float(rect[2]), float(rect[3])),
            points=points, colormap=colormap, scan_p=scan_p, sweep_type=sweep_type, **opts,
        )
        return self
