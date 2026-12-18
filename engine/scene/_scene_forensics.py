"""Camera view helpers, Vox forensic journalism overlays, audio scopes, and path tracers."""

from contextlib import contextmanager
from typing import Any, List, Optional, Tuple, Union

from engine.camera.tabletop import TabletopCamera
from engine.core import Rect
from engine.scene._scene_opts import (
    _EVIDENCE_STRING_OPTS,
    _HEATMAP_OPTS,
    _LOUPE_OPTS,
    _PATH_TRACER_OPTS,
    _RADAR_OPTS,
    _SCANNER_OPTS,
    _WIRETAP_OPTS,
    _scale_brackets,
    _scale_radar_targets,
)
from engine.utils.opts import expose_opts_signature, extract_opts

__all__ = ["_SceneForensicsMixin"]


class _SceneForensicsMixin:
    """Mixin supplying camera drift/views, Vox forensics overlays, audio scopes, and paths."""

    def _target_and_scale(self, target: Optional[Any], logical: bool) -> Tuple[Any, float]:
        """Resolves destination surface and logical-to-physical scale multiplier."""
        surf = target if target is not None else self.screen
        sc = self.scale if (surf is self.screen and logical) else 1.0
        return surf, sc

    def enable_camera_drift(
        self,
        enabled: bool = True,
        preset: str = "subtle",
        amplitude: float = 1.0,
        frequency: float = 1.0,
        roll_scale: float = 1.0,
        pitch_scale: float = 1.0,
        zoom_scale: float = 1.0,
        seed: int = 42,
    ) -> "GameScene":
        """Enables organic handheld / steadicam camera drift across active cameras."""
        if self.camera is not None:
            self.camera.enable_handheld_drift(
                enabled=enabled, preset=preset, amplitude=amplitude,
                frequency=frequency, roll_scale=roll_scale, zoom_scale=zoom_scale, seed=seed,
            )
        if self.tabletop_camera is not None:
            self.tabletop_camera.enable_handheld_drift(
                enabled=enabled, preset=preset, amplitude=amplitude,
                frequency=frequency, roll_scale=roll_scale, pitch_scale=pitch_scale,
                zoom_scale=zoom_scale, seed=seed,
            )
        return self

    @contextmanager
    def camera_view(self, camera: Optional[Any] = None, target: Optional[Any] = None):
        """Context manager applying 2D camera transform with procedural handheld drift."""
        cam = camera or self.camera
        surf = target if target is not None else self.screen
        canvas = surf.canvas if hasattr(surf, "canvas") else surf
        time_sec = float(getattr(self, "t", 0.0))
        with cam.apply(canvas, time_sec=time_sec):
            yield cam

    @contextmanager
    def tabletop_view(self, camera: Optional[Any] = None, target: Optional[Any] = None):
        """Context manager applying 2.5D tabletop camera perspective transformation."""
        cam = camera or self.tabletop_camera
        if cam is None:
            cam = TabletopCamera(
                center_x=self.W * 0.5, center_y=self.H * 0.5,
                width=self.render_w, height=self.render_h,
            )
            self.tabletop_camera = cam
        surf = target if target is not None else self.screen
        canvas = surf.canvas if hasattr(surf, "canvas") else surf
        time_sec = float(getattr(self, "t", 0.0))
        with cam.apply(canvas, time_sec=time_sec):
            yield cam

    def draw_highlighter_stroke(
        self,
        rect: Union[Rect, Tuple[float, float, float, float]],
        progress: float = 1.0,
        color: Union[str, Tuple[int, int, int]] = "yellow",
        alpha: float = 0.78,
        chisel_angle_deg: float = 0.0,
        wet_ink: bool = True,
        target: Optional[Any] = None,
        logical: bool = True,
    ) -> None:
        """Renders an authentic chisel-tip highlighter stroke with Multiply blend mode."""
        surf = target if target is not None else self.screen
        s_r = self.to_screen_rect(rect) if (surf is self.screen and logical) else Rect(*rect[:4])
        surf.draw_highlighter_stroke(
            (s_r.x, s_r.y, s_r.w, s_r.h),
            progress=progress, color=color, alpha=alpha,
            chisel_angle_deg=chisel_angle_deg, wet_ink=wet_ink,
        )

    def draw_redaction_bar(
        self,
        rect: Union[Rect, Tuple[float, float, float, float]],
        progress: float = 1.0,
        color: Tuple[int, int, int] = (16, 18, 22),
        alpha: float = 1.0,
        jitter: bool = True,
        wet_edges: bool = True,
        target: Optional[Any] = None,
        logical: bool = True,
    ) -> None:
        """Renders an archival Sharpie redaction bar across classified text."""
        surf = target if target is not None else self.screen
        s_r = self.to_screen_rect(rect) if (surf is self.screen and logical) else Rect(*rect[:4])
        surf.draw_redaction_bar(
            (s_r.x, s_r.y, s_r.w, s_r.h),
            progress=progress, color=color, alpha=alpha, jitter=jitter, wet_edges=wet_edges,
        )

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
        target: Optional[Any] = None,
        logical: bool = True,
    ) -> None:
        """Renders a vintage archival rubber stamp with slanted rotation."""
        surf, sc = self._target_and_scale(target, logical)
        surf.draw_archival_stamp(
            text=text,
            pos=(pos[0] * sc, pos[1] * sc),
            angle_deg=angle_deg,
            color=color,
            size=size * sc,
            alpha=alpha,
            grunge=grunge,
            border_width=(border_width * sc) if border_width is not None else None,
        )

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
        target: Optional[Any] = None,
        logical: bool = True,
    ) -> None:
        """Renders a physical document sheet with corner fold, shadow, and typography."""
        surf, sc = self._target_and_scale(target, logical)
        s_r = self.to_screen_rect(rect) if (surf is self.screen and logical) else Rect(*rect[:4])
        surf.draw_document_sheet(
            (s_r.x, s_r.y, s_r.w, s_r.h),
            title=title, subtitle=subtitle, body_lines=body_lines,
            paper_color=paper_color, alpha=alpha, corner_fold=corner_fold,
            shadow=shadow, scale=sc,
        )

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
        target: Optional[Any] = None,
        logical: bool = True,
    ) -> None:
        """Renders an archival photo cutout with drop shadow and sticker border."""
        surf, sc = self._target_and_scale(target, logical)
        surf.draw_photo_cutout(
            image=image,
            pos=(pos[0] * sc, pos[1] * sc),
            size=(size[0] * sc, size[1] * sc) if size is not None else None,
            sticker_border=sticker_border * sc,
            border_color=border_color,
            rotation_deg=rotation_deg,
            alpha=alpha,
            shadow=shadow,
        )

    def draw_evidence_string(self, p1: Tuple[float, float], p2: Tuple[float, float], **opts: Any) -> None:
        """Renders a pinned catenary yarn evidence string between two points."""
        o = extract_opts(opts, _EVIDENCE_STRING_OPTS, "draw_evidence_string")
        surf, sc = self._target_and_scale(o["target"], o["logical"])
        surf.draw_evidence_string(
            p1=(p1[0] * sc, p1[1] * sc),
            p2=(p2[0] * sc, p2[1] * sc),
            progress=o["progress"],
            slack=o["slack"] * sc,
            color=o["color"],
            width=o["width"] * sc,
            shadow=o["shadow"],
            knot=o["knot"],
            alpha=o["alpha"],
        )

    def draw_pushpin(
        self,
        pos: Tuple[float, float],
        color: Union[str, Tuple[int, int, int]] = "ruby",
        radius: float = 7.0,
        shadow: bool = True,
        alpha: float = 1.0,
        target: Optional[Any] = None,
        logical: bool = True,
    ) -> None:
        """Renders a 3D archival pushpin with elevation shadow and specular glint."""
        surf, sc = self._target_and_scale(target, logical)
        surf.draw_pushpin(pos=(pos[0] * sc, pos[1] * sc), color=color, radius=radius * sc, shadow=shadow, alpha=alpha)

    def draw_masking_tape(
        self,
        rect: Union[Rect, Tuple[float, float, float, float]],
        angle_deg: float = 0.0,
        torn_edges: bool = True,
        color: Union[str, Tuple[int, int, int]] = "beige",
        alpha: float = 0.85,
        shadow: bool = True,
        creases: bool = True,
        target: Optional[Any] = None,
        logical: bool = True,
    ) -> None:
        """Renders masking tape with serrated dispenser edges and adhesive shadow."""
        surf, sc = self._target_and_scale(target, logical)
        surf.draw_masking_tape(
            rect=(rect[0] * sc, rect[1] * sc, rect[2] * sc, rect[3] * sc),
            angle_deg=angle_deg, torn_edges=torn_edges, color=color,
            alpha=alpha, shadow=shadow, creases=creases,
        )

    def draw_magnifying_loupe(self, source_pos: Tuple[float, float], **opts: Any) -> None:
        """Renders a forensic optical magnifying loupe callout with resolution scaling."""
        o = extract_opts(opts, _LOUPE_OPTS, "draw_magnifying_loupe")
        surf, sc = self._target_and_scale(o["target"], o["logical"])
        sx, sy = float(source_pos[0]) * sc, float(source_pos[1]) * sc
        ctr = o["center"]
        cx = float(ctr[0]) * sc if ctr is not None else sx
        cy = float(ctr[1]) * sc if ctr is not None else sy
        surf.draw_magnifying_loupe(
            source_pos=(sx, sy), center=(cx, cy),
            radius=float(o["radius"]) * sc, zoom=float(o["zoom"]),
            source=o["source"] if o["source"] is not None else surf,
            bezel_style=o["bezel_style"], bezel_width=float(o["bezel_width"]) * sc,
            reticle=o["reticle"], reticle_color=o["reticle_color"],
            show_callout_cone=o["show_callout_cone"], cone_color=o["cone_color"],
            label=o["label"], subtitle=o["subtitle"],
            handle=o["handle"], handle_angle_deg=o["handle_angle_deg"],
            handle_length=float(o["handle_length"]) * sc, glare_alpha=o["glare_alpha"],
            shadow=o["shadow"], progress=float(o["progress"]), scan_phase=float(o["scan_phase"]),
            alpha=o["alpha"],
        )

    def draw_document_scanner(self, rect: Tuple[float, float, float, float], **opts: Any) -> None:
        """Renders a holographic laser scanner bar across a document rectangle."""
        o = extract_opts(opts, _SCANNER_OPTS, "draw_document_scanner")
        surf, sc = self._target_and_scale(o["target"], o["logical"])
        t_sec = float(o["time_sec"]) if o["time_sec"] is not None else float(getattr(self, "t", 0.0))
        surf.draw_document_scanner(
            rect=(float(rect[0]) * sc, float(rect[1]) * sc, float(rect[2]) * sc, float(rect[3]) * sc),
            progress=o["progress"], direction=o["direction"], palette=o["palette"],
            beam_color=o["beam_color"], trail_length=float(o["trail_length"]) * sc,
            beam_width=float(o["beam_width"]) * sc, glow=o["glow"], sparkles=o["sparkles"],
            show_hud=o["show_hud"], hud_text=o["hud_text"],
            target_brackets=_scale_brackets(o["target_brackets"], sc),
            revealed_surface=o["revealed_surface"], alpha=o["alpha"], time_sec=t_sec,
        )

    def draw_radar_sweeper(self, center: Tuple[float, float], **opts: Any) -> None:
        """Renders a rotating PPI radar scope with phosphor persistence and blips."""
        o = extract_opts(opts, _RADAR_OPTS, "draw_radar_sweeper")
        surf, sc = self._target_and_scale(o["target"], o["logical"])
        t_sec = float(o["time_sec"]) if o["time_sec"] is not None else float(getattr(self, "t", 0.0))
        angle = (t_sec * (o["rpm"] * 360.0 / 60.0)) % 360.0 if o["angle_deg"] is None else float(o["angle_deg"])
        surf.draw_radar_sweeper(
            center=(float(center[0]) * sc, float(center[1]) * sc),
            radius=float(o["radius"]) * sc, angle_deg=angle, palette=o["palette"],
            sweep_arc_deg=o["sweep_arc_deg"], range_rings=o["range_rings"],
            azimuth_ticks=o["azimuth_ticks"], bezel=o["bezel"],
            targets=_scale_radar_targets(o["targets"], sc), grid_lines=o["grid_lines"],
            hud_telemetry=o["hud_telemetry"], alpha=o["alpha"], time_sec=t_sec,
        )

    def draw_heatmap_sweeper(
        self,
        rect: Tuple[float, float, float, float],
        points: List[Union[Tuple[float, float, float], Tuple[float, float, float, float]]],
        **opts: Any,
    ) -> None:
        """Renders a continuous 2D Gaussian density heatmap with thermal colormaps."""
        o = extract_opts(opts, _HEATMAP_OPTS, "draw_heatmap_sweeper")
        surf, sc = self._target_and_scale(o["target"], o["logical"])
        t_sec = float(o["time_sec"]) if o["time_sec"] is not None else float(getattr(self, "t", 0.0))
        scaled_pts = [
            (float(pt[0]) * sc, float(pt[1]) * sc, float(pt[2]), float(pt[3]) * sc)
            if len(pt) >= 4
            else (float(pt[0]) * sc, float(pt[1]) * sc, float(pt[2]))
            for pt in points
        ]
        surf.draw_heatmap_sweeper(
            rect=(float(rect[0]) * sc, float(rect[1]) * sc, float(rect[2]) * sc, float(rect[3]) * sc),
            points=scaled_pts, colormap=o["colormap"], scan_p=o["scan_p"],
            sweep_type=o["sweep_type"], max_intensity=o["max_intensity"],
            radius=float(o["radius"]) * sc, contour_lines=o["contour_lines"],
            contour_levels=o["contour_levels"], show_colorbar=o["show_colorbar"],
            alpha=o["alpha"], time_sec=t_sec,
        )

    def draw_paper_background(
        self,
        preset: str = "newsprint",
        vignette: bool = True,
        vignette_intensity: float = 0.22,
        crosshairs: bool = True,
        dot_grid: bool = False,
        time: float = 0.0,
        target: Optional[Any] = None,
    ) -> None:
        """Fills the background with archival newsprint or parchment paper texture."""
        surf = target if target is not None else self.screen
        surf.draw_paper_background(
            preset=preset, vignette=vignette, vignette_intensity=vignette_intensity,
            crosshairs=crosshairs, dot_grid=dot_grid, time=time,
        )

    def draw_audio_waveform(
        self,
        rect: Tuple[float, float, float, float],
        time_sec: Optional[float] = None,
        style: str = "oscilloscope",
        color: Union[str, Tuple[int, int, int]] = (56, 189, 248),
        glow: bool = True,
        analyzer: Optional[Any] = None,
        playhead_p: Optional[float] = None,
        alpha: float = 1.0,
        target: Optional[Any] = None,
        logical: bool = True,
    ) -> None:
        """Renders an analog CRT oscilloscope trace, voiceprint, or audio scrubber."""
        surf, sc = self._target_and_scale(target, logical)
        t_sec = time_sec if time_sec is not None else getattr(self, "t", 0.0)
        surf.draw_audio_waveform(
            rect=(rect[0] * sc, rect[1] * sc, rect[2] * sc, rect[3] * sc),
            time_sec=t_sec, style=style, color=color, glow=glow,
            analyzer=analyzer, playhead_p=playhead_p, alpha=alpha,
        )

    def draw_spectrum_bars(
        self,
        rect: Tuple[float, float, float, float],
        time_sec: Optional[float] = None,
        num_bars: int = 32,
        color: Union[str, Tuple[int, int, int]] = (56, 189, 248),
        peak_hold: bool = True,
        analyzer: Optional[Any] = None,
        alpha: float = 1.0,
        target: Optional[Any] = None,
        logical: bool = True,
    ) -> None:
        """Renders multi-band frequency equalizer bars with peak-hold decay."""
        surf, sc = self._target_and_scale(target, logical)
        t_sec = time_sec if time_sec is not None else getattr(self, "t", 0.0)
        surf.draw_spectrum_bars(
            rect=(rect[0] * sc, rect[1] * sc, rect[2] * sc, rect[3] * sc),
            time_sec=t_sec, num_bars=num_bars, color=color, peak_hold=peak_hold,
            analyzer=analyzer, alpha=alpha,
        )

    def draw_wiretap_card(self, rect: Tuple[float, float, float, float], **opts: Any) -> None:
        """Renders an archival Vox-style forensic audio wiretap dossier card."""
        o = extract_opts(opts, _WIRETAP_OPTS, "draw_wiretap_card")
        surf = o["target"] if o["target"] is not None else self.screen
        t_sec = o["time_sec"] if o["time_sec"] is not None else getattr(self, "t", 0.0)
        s_r = self.to_screen_rect(rect) if (surf is self.screen and o["logical"]) else Rect(*rect[:4])
        surf.draw_wiretap_card(
            rect=(s_r.x, s_r.y, s_r.w, s_r.h),
            time_sec=t_sec, total_time_sec=o["total_time_sec"],
            title=o["title"], subtitle=o["subtitle"], status=o["status"],
            style=o["style"], color=o["color"], analyzer=o["analyzer"], alpha=o["alpha"],
        )

    def draw_path_tracer(self, path: Any, progress: float, **opts: Any) -> None:
        """Renders an animated glowing comet path tracer along a vector curve."""
        o = extract_opts(opts, _PATH_TRACER_OPTS, "draw_path_tracer")
        surf, sc = self._target_and_scale(o["target"], o["logical"])
        surf.draw_path_tracer(
            path=path, progress=progress, trail_length=o["trail_length"] * sc,
            color=o["color"], width=o["width"] * sc, head_glow=o["head_glow"],
            head_marker=o["head_marker"], head_radius=o["head_radius"] * sc, alpha=o["alpha"],
        )

    @contextmanager
    def follow_path(
        self,
        path: Any,
        progress: float,
        offset: Tuple[float, float] = (0.0, 0.0),
        scale: float = 1.0,
        include_bank: bool = True,
        target: Optional[Any] = None,
        logical: bool = True,
    ):
        """Context manager translating, rotating, and banking the canvas along a curve."""
        surf, sc = self._target_and_scale(target, logical)
        with surf.follow_path(
            path=path, progress=progress,
            offset=(offset[0] * sc, offset[1] * sc),
            scale=scale * sc, include_bank=include_bank,
        ) as sample:
            yield sample


expose_opts_signature(_SceneForensicsMixin.draw_evidence_string, _EVIDENCE_STRING_OPTS)
expose_opts_signature(_SceneForensicsMixin.draw_magnifying_loupe, _LOUPE_OPTS)
expose_opts_signature(_SceneForensicsMixin.draw_document_scanner, _SCANNER_OPTS)
expose_opts_signature(_SceneForensicsMixin.draw_radar_sweeper, _RADAR_OPTS)
expose_opts_signature(_SceneForensicsMixin.draw_heatmap_sweeper, _HEATMAP_OPTS)
expose_opts_signature(_SceneForensicsMixin.draw_wiretap_card, _WIRETAP_OPTS)
expose_opts_signature(_SceneForensicsMixin.draw_path_tracer, _PATH_TRACER_OPTS)
