"""Visual journalism inspector, scanner, and audio waveform delegators for ``Surface``."""

from typing import Any, Dict, List, Optional, Tuple, Union

from engine.core.rect import Rect
from engine.utils.opts import expose_opts_signature, extract_opts, resolve_addon

__all__ = ["_SurfaceForensicsMixin"]

_LOUPE_OPT_DEFAULTS: Dict[str, Any] = {
    "bezel_style": "tactical",
    "bezel_width": 9.0,
    "reticle": True,
    "reticle_color": "cyan",
    "show_callout_cone": True,
    "cone_color": None,
    "label": None,
    "subtitle": None,
    "handle": False,
    "handle_angle_deg": 45.0,
    "handle_length": 85.0,
    "glare_alpha": 1.0,
    "shadow": True,
    "progress": 1.0,
    "scan_phase": 0.0,
    "alpha": 1.0,
}

_SCANNER_OPT_DEFAULTS: Dict[str, Any] = {
    "trail_length": 120.0,
    "beam_width": 3.0,
    "glow": True,
    "sparkles": True,
    "show_hud": True,
    "hud_text": None,
    "target_brackets": None,
    "revealed_surface": None,
    "alpha": 1.0,
    "time_sec": 0.0,
}

_RADAR_OPT_DEFAULTS: Dict[str, Any] = {
    "sweep_arc_deg": 65.0,
    "range_rings": 4,
    "azimuth_ticks": True,
    "bezel": True,
    "targets": None,
    "grid_lines": True,
    "hud_telemetry": True,
    "alpha": 1.0,
    "time_sec": 0.0,
}

_HEATMAP_OPT_DEFAULTS: Dict[str, Any] = {
    "max_intensity": 1.0,
    "radius": 75.0,
    "contour_lines": True,
    "contour_levels": 4,
    "show_colorbar": True,
    "alpha": 1.0,
    "time_sec": 0.0,
}


class _SurfaceForensicsMixin:
    """Documentary inspection, forensic scanner, and waveform overlay helpers."""

    def draw_highlighter_stroke(
        self,
        rect: Union[Rect, Tuple[float, float, float, float], List[Any]],
        progress: float = 1.0,
        color: Union[str, Tuple[int, int, int]] = "yellow",
        alpha: float = 0.78,
        chisel_angle_deg: float = 0.0,
        wet_ink: bool = True,
    ) -> None:
        """Render an animated chisel-tip highlighter marker stroke across text."""
        fn = resolve_addon("engine.ui", "draw_highlighter_stroke")
        if isinstance(rect, (list, tuple)) and rect and isinstance(rect[0], (list, tuple)):
            target_rect = rect
        else:
            target_rect = (float(rect[0]), float(rect[1]), float(rect[2]), float(rect[3]))
        fn(self.canvas, target_rect, progress=progress, color=color, alpha=alpha, chisel_angle_deg=chisel_angle_deg, wet_ink=wet_ink)

    def draw_redaction_bar(
        self,
        rect: Union[Rect, Tuple[float, float, float, float]],
        progress: float = 1.0,
        color: Tuple[int, int, int] = (16, 18, 22),
        alpha: float = 1.0,
        jitter: bool = True,
        wet_edges: bool = True,
    ) -> None:
        """Render an archival declassified Sharpie redaction bar across text."""
        fn = resolve_addon("engine.ui", "draw_redaction_bar")
        fn(self.canvas, (float(rect[0]), float(rect[1]), float(rect[2]), float(rect[3])), progress=progress, color=color, alpha=alpha, jitter=jitter, wet_edges=wet_edges)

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
    ) -> None:
        """Render a vintage archival rubber stamp with slanted rotation."""
        fn = resolve_addon("engine.ui", "draw_archival_stamp")
        fn(self.canvas, text=text, pos=pos, angle_deg=angle_deg, color=color, size=size, alpha=alpha, grunge=grunge, border_width=border_width)

    def draw_document_sheet(
        self,
        rect: Union[Rect, Tuple[float, float, float, float]],
        title: Optional[str] = None,
        subtitle: Optional[str] = None,
        body_lines: Optional[List[str]] = None,
        paper_color: Tuple[int, int, int] = (248, 246, 240),
        alpha: float = 1.0,
        corner_fold: bool = True,
        shadow: bool = True,
        scale: Optional[float] = None,
    ) -> None:
        """Render a physical document sheet with header classification block and shadow."""
        fn = resolve_addon("engine.ui", "draw_document_sheet")
        canon_w = 1080.0 if self.height > self.width else 1920.0
        if getattr(self, "scene", None) is not None:
            canon_w = float(getattr(self.scene, "canonical_logical_w", canon_w))
        eff_sc = float(scale) if scale is not None else (float(self.width) / canon_w)
        fn(self.canvas, (float(rect[0]), float(rect[1]), float(rect[2]), float(rect[3])), title=title, subtitle=subtitle, body_lines=body_lines, paper_color=paper_color, alpha=alpha, corner_fold=corner_fold, shadow=shadow, scale=eff_sc)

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
    ) -> None:
        """Render an archival photo cutout with sticker border and elevation shadow."""
        fn = resolve_addon("engine.ui", "draw_photo_cutout")
        fn(self.canvas, image_snapshot=image, pos=pos, size=size, sticker_border=sticker_border, border_color=border_color, rotation_deg=rotation_deg, alpha=alpha, shadow=shadow)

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
    ) -> None:
        """Render a catenary detective evidence string between ``p1`` and ``p2``."""
        fn = resolve_addon("engine.ui", "draw_evidence_string")
        fn(self.canvas, p1=p1, p2=p2, progress=progress, slack=slack, color=color, width=width, shadow=shadow, knot=knot, alpha=alpha)

    def draw_pushpin(
        self,
        pos: Tuple[float, float],
        color: Union[str, Tuple[int, int, int]] = "ruby",
        radius: float = 7.0,
        shadow: bool = True,
        alpha: float = 1.0,
    ) -> None:
        """Render an archival acrylic pushpin with elevation shadow."""
        fn = resolve_addon("engine.ui", "draw_pushpin")
        fn(self.canvas, pos=pos, color=color, radius=radius, shadow=shadow, alpha=alpha)

    def draw_masking_tape(
        self,
        rect: Union[Rect, Tuple[float, float, float, float]],
        angle_deg: float = 0.0,
        torn_edges: bool = True,
        color: Union[str, Tuple[int, int, int]] = "beige",
        alpha: float = 0.85,
        shadow: bool = True,
        creases: bool = True,
    ) -> None:
        """Render serrated translucent beige drafting tape across ``rect``."""
        fn = resolve_addon("engine.ui", "draw_masking_tape")
        fn(self.canvas, rect=(float(rect[0]), float(rect[1]), float(rect[2]), float(rect[3])), angle_deg=angle_deg, torn_edges=torn_edges, color=color, alpha=alpha, shadow=shadow, creases=creases)

    def draw_magnifying_loupe(
        self,
        source_pos: Tuple[float, float],
        center: Optional[Tuple[float, float]] = None,
        radius: float = 95.0,
        zoom: float = 2.5,
        source: Optional[Any] = None,
        **opts,
    ) -> None:
        """Render a forensic optical magnifying loupe callout over ``source_pos``."""
        cfg = extract_opts(opts, _LOUPE_OPT_DEFAULTS, "Surface.draw_magnifying_loupe")
        fn = resolve_addon("engine.ui", "draw_magnifying_loupe")
        fn(canvas=self.canvas, source_pos=source_pos, center=center, radius=radius, zoom=zoom, source=source if source is not None else self, **cfg)

    expose_opts_signature(draw_magnifying_loupe, _LOUPE_OPT_DEFAULTS)

    def draw_document_scanner(
        self,
        rect: Tuple[float, float, float, float],
        progress: float = 0.5,
        direction: str = "vertical",
        palette: str = "cyan",
        beam_color: Optional[Union[str, Tuple[int, int, int]]] = None,
        **opts,
    ) -> None:
        """Render a holographic laser scanning sweep across a rectangular region."""
        cfg = extract_opts(opts, _SCANNER_OPT_DEFAULTS, "Surface.draw_document_scanner")
        fn = resolve_addon("engine.ui", "draw_document_scanner")
        fn(canvas=self.canvas, rect=rect, progress=progress, direction=direction, palette=palette, beam_color=beam_color, **cfg)

    expose_opts_signature(draw_document_scanner, _SCANNER_OPT_DEFAULTS)

    def draw_radar_sweeper(
        self,
        center: Tuple[float, float],
        radius: float = 240.0,
        angle_deg: float = 0.0,
        palette: str = "emerald",
        **opts,
    ) -> None:
        """Render a rotating Plan Position Indicator radar display."""
        cfg = extract_opts(opts, _RADAR_OPT_DEFAULTS, "Surface.draw_radar_sweeper")
        fn = resolve_addon("engine.ui", "draw_radar_sweeper")
        fn(canvas=self.canvas, center=center, radius=radius, angle_deg=angle_deg, palette=palette, **cfg)

    expose_opts_signature(draw_radar_sweeper, _RADAR_OPT_DEFAULTS)

    def draw_heatmap_sweeper(
        self,
        rect: Tuple[float, float, float, float],
        points: List[Union[Tuple[float, float, float], Tuple[float, float, float, float]]],
        colormap: str = "turbo",
        scan_p: Optional[float] = None,
        sweep_type: str = "linear",
        **opts,
    ) -> None:
        """Render a continuous 2D Gaussian density heatmap with thermal colormaps."""
        cfg = extract_opts(opts, _HEATMAP_OPT_DEFAULTS, "Surface.draw_heatmap_sweeper")
        fn = resolve_addon("engine.ui", "draw_heatmap_sweeper")
        fn(canvas=self.canvas, rect=rect, points=points, colormap=colormap, scan_p=scan_p, sweep_type=sweep_type, **cfg)

    expose_opts_signature(draw_heatmap_sweeper, _HEATMAP_OPT_DEFAULTS)

    def draw_audio_waveform(
        self,
        rect: Tuple[float, float, float, float],
        time_sec: float,
        style: str = "oscilloscope",
        color: Union[str, Tuple[int, int, int]] = (56, 189, 248),
        glow: bool = True,
        analyzer: Optional[Any] = None,
        playhead_p: Optional[float] = None,
        alpha: float = 1.0,
    ) -> None:
        """Render an analog CRT oscilloscope waveform trace or audio scrubber."""
        fn = resolve_addon("engine.ui.waveform", "draw_audio_waveform")
        fn(self.canvas, rect=rect, time_sec=time_sec, style=style, color=color, glow=glow, analyzer=analyzer, playhead_p=playhead_p, alpha=alpha)

    def draw_spectrum_bars(
        self,
        rect: Tuple[float, float, float, float],
        time_sec: float,
        num_bars: int = 32,
        color: Union[str, Tuple[int, int, int]] = (56, 189, 248),
        peak_hold: bool = True,
        analyzer: Optional[Any] = None,
        alpha: float = 1.0,
    ) -> None:
        """Render multi-band frequency equalizer bars with peak-hold decay."""
        fn = resolve_addon("engine.ui.waveform", "draw_spectrum_bars")
        fn(self.canvas, rect=rect, time_sec=time_sec, num_bars=num_bars, color=color, peak_hold=peak_hold, analyzer=analyzer, alpha=alpha)

    def draw_wiretap_card(
        self,
        rect: Tuple[float, float, float, float],
        time_sec: float,
        total_time_sec: float = 60.0,
        title: str = "AUDIO INTERCEPT // FREQ 142.85 MHz",
        subtitle: str = "SOURCE: STRATEGIC MARITIME RECONNAISSANCE RELAY",
        status: str = "RECORDING",
        style: str = "oscilloscope",
        color: Union[str, Tuple[int, int, int]] = (56, 189, 248),
        analyzer: Optional[Any] = None,
        alpha: float = 1.0,
    ) -> None:
        """Render an archival forensic audio wiretap card with live timecode."""
        fn = resolve_addon("engine.ui.waveform", "draw_wiretap_card")
        fn(self.canvas, rect=rect, time_sec=time_sec, total_time_sec=total_time_sec, title=title, subtitle=subtitle, status=status, style=style, color=color, analyzer=analyzer, alpha=alpha)
