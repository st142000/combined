"""
Google Skia UI — Unified UIRenderer Orchestrator.
Maintains scene context, component caches, and provides the complete
immediate-mode and procedural UI rendering API.
"""

from typing import List, Optional, Tuple, Union

from engine.core.surface import Surface
from engine.ui.cards import (
    draw_badge,
    draw_glass_panel,
    draw_panel_header,
    render_sdf_card,
    resolve_skia_canvas,
)
from engine.ui.code_block import CodeBlock
from engine.ui.developer import draw_code_editor, draw_terminal, render_code_line
from engine.ui.dialogue import draw_dialogue_hud
from engine.ui._inspector_loupe import draw_magnifying_loupe
from engine.ui._inspector_marks import (
    draw_archival_stamp,
    draw_document_sheet,
    draw_highlighter_stroke,
    draw_photo_cutout,
    draw_redaction_bar,
)
from engine.ui._inspector_pins import draw_evidence_string, draw_masking_tape, draw_pushpin
from engine.ui.motion import (
    draw_dynamic_box,
    draw_dynamic_checklist,
    draw_stat_pill,
)
from engine.ui.popups import (
    draw_annotation_tag,
    draw_center_popup,
    draw_comparison_card,
    draw_definition_box,
    draw_titled_popup,
)
from engine.ui._scanner_doc import draw_document_scanner
from engine.ui._scanner_heatmap import draw_heatmap_sweeper
from engine.ui._scanner_radar import draw_radar_sweeper
from engine.ui.speech_bubble import build_speech_bubble, draw_dynamic_speech_bubble
from engine.ui.waveform import (
    draw_activity_indicator,
    draw_audio_waveform,
    draw_spectrum_bars,
    draw_wiretap_card,
)
from engine.ui.phrase_chips import (
    ChipToken,
    PhraseChipRow,
    draw_curve_callout_pill,
    draw_phrase_relation,
    draw_studio_card_group,
    draw_studio_pill,
)
from engine.utils.opts import mirror_opts_signature


class UIRenderer:
    """
    Unified UI Rendering Manager.
    Attached to scenes via `self.ui = UIRenderer(self)`.
    Provides access to cards, popups, dialogue HUDs, speech bubbles,
    code editors, motion lists, archival inspector tools, waveforms, and scanners.
    """

    def __init__(self, scene, use_gl: bool = True):
        """Initialize instance state."""
        self.scene = scene
        self.use_gl = use_gl
        self._speech_bubble_cache: dict = {}

    def _render_sdf_card(self, *args, **kwargs) -> Optional[Surface]:
        """Internal helper to render sdf card."""
        return render_sdf_card(*args, **kwargs)

    def _draw_glass_panel(
        self, w: int, h: int, accent_color: tuple, alpha: int = 255, draw_top_line: bool = False, scale: float = 1.0
    ):
        """Internal helper to draw glass panel."""
        return draw_glass_panel(w, h, accent_color, alpha=alpha, scale=scale, top_rim=draw_top_line)

    def _make_panel_header(self, *args, **kwargs) -> None:
        """Internal helper to make panel header."""
        draw_panel_header(*args, **kwargs)

    def _render_code_line(self, *args, **kwargs) -> None:
        """Internal helper to render code line."""
        render_code_line(*args, **kwargs)

    def _build_speech_bubble(self, *args, **kwargs) -> Tuple[Surface, int, int, int]:
        """Internal helper to build speech bubble."""
        return build_speech_bubble(self.scene, *args, **kwargs)

    def draw_center_popup(self, text: str, **kwargs) -> None:
        """Draw center popup."""
        draw_center_popup(scene=self.scene, text=text, **kwargs)

    def draw_titled_popup(self, text: str, **kwargs) -> None:
        """Draw titled popup."""
        draw_titled_popup(scene=self.scene, text=text, **kwargs)

    def draw_dialogue_hud(
        self, text: str, speaker: str = "NARRATOR", revealed_chars: Optional[int] = None,
        frame: int = 0, scale: Optional[float] = None, pos: Optional[Tuple[int, int]] = None, **kwargs
    ) -> None:
        """Draw dialogue hud."""
        draw_dialogue_hud(
            scene=self.scene, text=text, speaker=speaker, revealed_chars=revealed_chars,
            frame=frame, scale=scale, pos=pos, **kwargs,
        )

    def draw_definition_box(
        self, text: str, topic: str = "DEFINITION", revealed_chars: Optional[int] = None,
        frame: int = 0, scale: Optional[float] = None, pos: Optional[Tuple[int, int]] = None, **kwargs
    ) -> None:
        """Draw definition box."""
        draw_definition_box(
            scene=self.scene, text=text, topic=topic, revealed_chars=revealed_chars,
            frame=frame, scale=scale, pos=pos, **kwargs,
        )

    def draw_dynamic_box(
        self, text: Union[str, List[str]], frame: int, start_frame: int, end_frame: int = 999999,
        scale: Optional[float] = None, pos: Optional[Tuple[int, int]] = None, **kwargs
    ) -> None:
        """Draw dynamic box."""
        draw_dynamic_box(
            scene=self.scene, text=text, frame=frame, start_frame=start_frame,
            end_frame=end_frame, scale=scale, pos=pos, **kwargs,
        )

    def draw_badge(self, surf: Surface, x: int, y: int, r: int, color: tuple, alpha: int) -> None:
        """Draw badge."""
        draw_badge(surf=surf, x=x, y=y, r=r, color=color, alpha=alpha)

    def draw_dynamic_checklist(
        self, items: List[str], frame: int, start_frame: int, end_frame: int = 999999,
        scale: Optional[float] = None, pos: Optional[Tuple[int, int]] = None, **kwargs
    ) -> None:
        """Draw dynamic checklist."""
        draw_dynamic_checklist(
            scene=self.scene, items=items, frame=frame, start_frame=start_frame,
            end_frame=end_frame, scale=scale, pos=pos, **kwargs,
        )

    def draw_dynamic_speech_bubble(
        self, text: str, frame: int, start_frame: int, end_frame: int,
        scale: Optional[float] = None, pos: tuple = (0, 0), **kwargs
    ) -> None:
        """Draw dynamic speech bubble."""
        draw_dynamic_speech_bubble(
            scene=self.scene, cache=self._speech_bubble_cache, text=text, frame=frame,
            start_frame=start_frame, end_frame=end_frame, scale=scale, pos=pos, **kwargs,
        )

    def draw_code_editor(self, lines: List[str], pos: Tuple[int, int], **kwargs) -> Optional[Surface]:
        """Draw code editor."""
        return draw_code_editor(scene=self.scene, lines=lines, pos=pos, **kwargs)

    def draw_terminal(self, lines: List[str], pos: Tuple[int, int], **kwargs) -> Optional[Surface]:
        """Draw terminal."""
        return draw_terminal(scene=self.scene, lines=lines, pos=pos, **kwargs)

    def draw_comparison_card(
        self, title: str, left_title: str, left_items: List[str],
        right_title: str, right_items: List[str], pos: Optional[Tuple[int, int]] = None, **kwargs
    ) -> Optional[Surface]:
        """Draw comparison card."""
        if "scale" not in kwargs or kwargs["scale"] is None:
            kwargs["scale"] = getattr(self.scene, "scale", 1.0)
        return draw_comparison_card(
            scene=self.scene, title=title, left_title=left_title, left_items=left_items,
            right_title=right_title, right_items=right_items, pos=pos, **kwargs,
        )

    def draw_annotation_tag(
        self, text: str, target_pos: Tuple[float, float], tag_pos: Tuple[float, float], **kwargs
    ) -> None:
        """Draw annotation tag."""
        if "scale" not in kwargs or kwargs["scale"] is None:
            kwargs["scale"] = getattr(self.scene, "scale", 1.0)
        draw_annotation_tag(scene=self.scene, text=text, target_pos=target_pos, tag_pos=tag_pos, **kwargs)

    def draw_stat_pill(
        self, value: str, label: Optional[str] = None, pos: Tuple[int, int] = (100, 100), **kwargs
    ) -> Optional[Surface]:
        """Draw stat pill."""
        if "scale" not in kwargs or kwargs["scale"] is None:
            kwargs["scale"] = getattr(self.scene, "scale", 1.0)
        return draw_stat_pill(scene=self.scene, value=value, label=label, pos=pos, **kwargs)

    def create_code_block(self, code: str, **kwargs) -> CodeBlock:
        """Creates an CodeBlock instance configured for the current scene."""
        return CodeBlock(code=code, **kwargs)

    def draw_code_block(
        self, code_block: CodeBlock, pos: Optional[Tuple[float, float]] = None,
        scale: Optional[float] = None, alpha: int = 255, time_sec: Optional[float] = None
    ) -> None:
        """Draw code block."""
        code_block.draw(self.scene, pos=pos, scale=scale, alpha=alpha, time_sec=time_sec)

    def draw_highlighter_stroke(self, rect, *args, **kwargs) -> None:
        """Draw highlighter stroke."""
        draw_highlighter_stroke(resolve_skia_canvas(self.scene.screen), rect, *args, **kwargs)

    def draw_redaction_bar(self, rect, *args, **kwargs) -> None:
        """Draw redaction bar."""
        draw_redaction_bar(resolve_skia_canvas(self.scene.screen), rect, *args, **kwargs)

    def draw_archival_stamp(self, *args, **kwargs) -> None:
        """Draw archival stamp."""
        draw_archival_stamp(resolve_skia_canvas(self.scene.screen), *args, **kwargs)

    def draw_document_sheet(self, rect, *args, **kwargs) -> None:
        """Draw document sheet."""
        draw_document_sheet(resolve_skia_canvas(self.scene.screen), rect, *args, **kwargs)

    def draw_photo_cutout(self, image_snapshot, pos, *args, **kwargs) -> None:
        """Draw photo cutout."""
        draw_photo_cutout(resolve_skia_canvas(self.scene.screen), image_snapshot, pos, *args, **kwargs)

    def draw_evidence_string(self, p1, p2, *args, **kwargs) -> None:
        """Draw evidence string."""
        draw_evidence_string(resolve_skia_canvas(self.scene.screen), p1, p2, *args, **kwargs)

    def draw_pushpin(self, pos, *args, **kwargs) -> None:
        """Draw pushpin."""
        draw_pushpin(resolve_skia_canvas(self.scene.screen), pos, *args, **kwargs)

    def draw_masking_tape(self, rect, *args, **kwargs) -> None:
        """Draw masking tape."""
        draw_masking_tape(resolve_skia_canvas(self.scene.screen), rect, *args, **kwargs)

    def draw_magnifying_loupe(self, source_pos, *args, **kwargs) -> None:
        """Draw magnifying loupe."""
        draw_magnifying_loupe(resolve_skia_canvas(self.scene.screen), source_pos, *args, **kwargs)

    def draw_audio_waveform(self, rect, time_sec: float, *args, **kwargs) -> None:
        """Draw audio waveform."""
        draw_audio_waveform(resolve_skia_canvas(self.scene.screen), rect, time_sec, *args, **kwargs)

    def draw_spectrum_bars(self, rect, time_sec: float, *args, **kwargs) -> None:
        """Draw spectrum bars."""
        draw_spectrum_bars(resolve_skia_canvas(self.scene.screen), rect, time_sec, *args, **kwargs)

    def draw_wiretap_card(self, rect, time_sec: float, *args, **kwargs) -> None:
        """Draw wiretap card."""
        draw_wiretap_card(resolve_skia_canvas(self.scene.screen), rect, time_sec, *args, **kwargs)

    def draw_activity_indicator(self, center, time_sec: float, *args, **kwargs) -> None:
        """Draw activity indicator."""
        draw_activity_indicator(resolve_skia_canvas(self.scene.screen), center, time_sec, *args, **kwargs)

    def draw_document_scanner(self, rect, *args, **kwargs) -> None:
        """Draw document scanner."""
        draw_document_scanner(resolve_skia_canvas(self.scene.screen), rect, *args, **kwargs)

    def draw_radar_sweeper(self, center, *args, **kwargs) -> None:
        """Draw radar sweeper."""
        draw_radar_sweeper(resolve_skia_canvas(self.scene.screen), center, *args, **kwargs)

    def draw_heatmap_sweeper(self, rect, points, *args, **kwargs) -> None:
        """Draw heatmap sweeper."""
        draw_heatmap_sweeper(resolve_skia_canvas(self.scene.screen), rect, points, *args, **kwargs)

    def draw_phrase_relation(self, chips, center, **kwargs):
        """Draw a studio-grade animated phrase chip relation row."""
        return draw_phrase_relation(self.scene, chips, center, **kwargs)

    def draw_studio_card_group(self, center, width, height, **kwargs):
        """Draw a unified SDF card shell, title, rule, and chip row under one transform."""
        return draw_studio_card_group(self.scene, center, width, height, **kwargs)

    def draw_curve_callout_pill(self, world_pos, text, **kwargs) -> None:
        """Draw a curve-anchored data callout pill with hairline telemetry stem."""
        draw_curve_callout_pill(self.scene, world_pos, text, **kwargs)

    def draw_studio_pill(self, text, center, **kwargs):
        """Draw a unified SDF pill badge under a single scale/fade transform."""
        return draw_studio_pill(self.scene, text, center, **kwargs)


_UI_MIRROR_PAIRS = (
    (UIRenderer._render_sdf_card, render_sdf_card),
    (UIRenderer._make_panel_header, draw_panel_header),
    (UIRenderer._render_code_line, render_code_line),
    (UIRenderer._build_speech_bubble, build_speech_bubble),
    (UIRenderer.draw_center_popup, draw_center_popup),
    (UIRenderer.draw_titled_popup, draw_titled_popup),
    (UIRenderer.draw_dialogue_hud, draw_dialogue_hud),
    (UIRenderer.draw_definition_box, draw_definition_box),
    (UIRenderer.draw_dynamic_box, draw_dynamic_box),
    (UIRenderer.draw_dynamic_checklist, draw_dynamic_checklist),
    (UIRenderer.draw_dynamic_speech_bubble, draw_dynamic_speech_bubble),
    (UIRenderer.draw_code_editor, draw_code_editor),
    (UIRenderer.draw_terminal, draw_terminal),
    (UIRenderer.draw_comparison_card, draw_comparison_card),
    (UIRenderer.draw_annotation_tag, draw_annotation_tag),
    (UIRenderer.draw_stat_pill, draw_stat_pill),
    (UIRenderer.create_code_block, CodeBlock.__init__),
    (UIRenderer.draw_highlighter_stroke, draw_highlighter_stroke),
    (UIRenderer.draw_redaction_bar, draw_redaction_bar),
    (UIRenderer.draw_archival_stamp, draw_archival_stamp),
    (UIRenderer.draw_document_sheet, draw_document_sheet),
    (UIRenderer.draw_photo_cutout, draw_photo_cutout),
    (UIRenderer.draw_evidence_string, draw_evidence_string),
    (UIRenderer.draw_pushpin, draw_pushpin),
    (UIRenderer.draw_masking_tape, draw_masking_tape),
    (UIRenderer.draw_magnifying_loupe, draw_magnifying_loupe),
    (UIRenderer.draw_audio_waveform, draw_audio_waveform),
    (UIRenderer.draw_spectrum_bars, draw_spectrum_bars),
    (UIRenderer.draw_wiretap_card, draw_wiretap_card),
    (UIRenderer.draw_activity_indicator, draw_activity_indicator),
    (UIRenderer.draw_document_scanner, draw_document_scanner),
    (UIRenderer.draw_radar_sweeper, draw_radar_sweeper),
    (UIRenderer.draw_heatmap_sweeper, draw_heatmap_sweeper),
)
for _method, _target_fn in _UI_MIRROR_PAIRS:
    mirror_opts_signature(_method, _target_fn)

__all__ = ["UIRenderer"]
