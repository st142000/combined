"""
Google Skia UI Subsystem.
Provides a comprehensive suite of cinematic, GPU-accelerated UI components:
- Cards & Panels: SDF rounded cards, glassmorphic panels, indicator halos, and badges
- Popups & Callouts: Spring-animated center callouts, titled game popups, definition cards
- Dialogue HUD: JRPG-style typewriter narrative boxes with floating nameplates
- Speech Bubbles: Organic comic speech bubbles with proportional, curved pointer tails
- Developer Tools: Glassmorphic IDE code editors with syntax highlighting and CLI terminals
- Motion Graphics: Fluid sliding dynamic boxes and staggered animated checklists
"""

from .renderer import UIRenderer

from .cards import (
    PANEL_TAXONOMY,
    PanelLayout,
    render_sdf_card,
    draw_sdf_card_to_canvas,
    draw_studio_panel,
    draw_badge,
    draw_faded_divider,
    draw_glass_panel,
    draw_panel_header,
    make_multi_gradient_shader,
    clear_card_cache,
    resolve_skia_canvas,
    resolve_ui_pos,
)

from .popups import (
    draw_center_popup,
    draw_titled_popup,
    draw_definition_box,
    draw_comparison_card,
    draw_annotation_tag,
)

from .dialogue import (
    draw_dialogue_hud,
)

from .speech_bubble import (
    build_speech_bubble,
    draw_dynamic_speech_bubble,
)

from .developer import (
    render_code_line,
    draw_code_editor,
    draw_terminal,
)

from .code_block import (
    CodeBlock,
    CODE_THEMES,
    ONEDARK_THEME,
    DRACULA_THEME,
    GITHUB_DARK_THEME,
    MONOKAI_THEME,
)

from .motion import (
    draw_dynamic_box,
    draw_dynamic_checklist,
    draw_stat_pill,
)

from ._inspector_palettes import (
    HIGHLIGHTER_PALETTES,
    STAMP_PRESETS,
    PUSHPIN_PALETTES,
    STRING_PALETTES,
    TAPE_PALETTES,
    LOUPE_BEZEL_PALETTES,
    LOUPE_RETICLE_PALETTES,
)
from ._inspector_marks import (
    draw_highlighter_stroke,
    draw_redaction_bar,
    draw_archival_stamp,
    draw_document_sheet,
    get_document_line_rect,
    draw_photo_cutout,
)
from ._inspector_pins import (
    draw_evidence_string,
    draw_pushpin,
    draw_masking_tape,
)
from ._inspector_loupe import draw_magnifying_loupe

from .waveform import (
    draw_activity_indicator,
    draw_audio_waveform,
    draw_spectrum_bars,
    draw_wiretap_card,
)

from ._scanner_palettes import (
    SCANNER_PALETTES,
    HEATMAP_COLORMAPS,
    get_colormap_lut,
    sample_colormap,
)
from ._scanner_doc import draw_document_scanner
from ._scanner_radar import draw_radar_sweeper
from ._scanner_heatmap import draw_heatmap_sweeper
from .phrase_chips import (
    ChipToken,
    PhraseChipRow,
    draw_curve_callout_pill,
    draw_phrase_relation,
    draw_studio_card_group,
    draw_studio_pill,
)

__all__ = [
    "UIRenderer",
    "render_sdf_card",
    "draw_sdf_card_to_canvas",
    "PANEL_TAXONOMY",
    "PanelLayout",
    "draw_badge",
    "draw_faded_divider",
    "draw_glass_panel",
    "draw_panel_header",
    "draw_studio_panel",
    "make_multi_gradient_shader",
    "clear_card_cache",
    "resolve_skia_canvas",
    "resolve_ui_pos",
    "draw_center_popup",
    "draw_titled_popup",
    "draw_definition_box",
    "draw_comparison_card",
    "draw_annotation_tag",
    "draw_dialogue_hud",
    "build_speech_bubble",
    "draw_dynamic_speech_bubble",
    "render_code_line",
    "draw_code_editor",
    "draw_terminal",
    "CodeBlock",
    "CODE_THEMES",
    "ONEDARK_THEME",
    "DRACULA_THEME",
    "GITHUB_DARK_THEME",
    "MONOKAI_THEME",
    "draw_dynamic_box",
    "draw_dynamic_checklist",
    "draw_stat_pill",
    "draw_highlighter_stroke",
    "draw_redaction_bar",
    "draw_archival_stamp",
    "draw_document_sheet",
    "get_document_line_rect",
    "draw_photo_cutout",
    "draw_evidence_string",
    "draw_pushpin",
    "draw_masking_tape",
    "draw_magnifying_loupe",
    "HIGHLIGHTER_PALETTES",
    "STAMP_PRESETS",
    "PUSHPIN_PALETTES",
    "STRING_PALETTES",
    "TAPE_PALETTES",
    "LOUPE_BEZEL_PALETTES",
    "LOUPE_RETICLE_PALETTES",
    "draw_activity_indicator",
    "draw_audio_waveform",
    "draw_spectrum_bars",
    "draw_wiretap_card",
    "draw_document_scanner",
    "draw_radar_sweeper",
    "draw_heatmap_sweeper",
    "SCANNER_PALETTES",
    "HEATMAP_COLORMAPS",
    "get_colormap_lut",
    "sample_colormap",
    "ChipToken",
    "PhraseChipRow",
    "draw_phrase_relation",
    "draw_studio_card_group",
    "draw_curve_callout_pill",
    "draw_studio_pill",
]
