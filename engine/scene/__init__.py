"""
Engine Scene & Video Motion Animation Subsystem.
Provides lifecycle scene management (GameScene), declarative timeline sequencing (SceneTimeline),
audio-synchronized kinetic typography (KineticTypography), preview/export dispatchers (render_scene),
and multi-core chunk parallel rendering (ParallelRenderManager).
"""

from .scene import (
    GameScene,
    render_scene,
    EndOfRender,
    RestartPreview,
)
from .timeline import (
    SceneTimeline,
    ActionTrack,
    CueEvent,
    CueSheet,
)
from .kinetic import (
    KineticTypography,
    SubtitleWord,
    SubtitleSegment,
    parse_srt,
    parse_whisper_json,
)
from .parallel import (
    ParallelRenderManager,
    detect_optimal_workers,
    detect_total_frames,
    compute_worker_chunks,
)
from .motion_blur import (
    MotionBlurConfig,
    TemporalMotionBlur,
)
from .project import (
    VideoProject,
    ContinuousStoryboardScene,
)
from .transitions import (
    Transition,
    CrossDissolveTransition,
    WhipPanTransition,
    ZoomCutTransition,
    DipToColorTransition,
    SlideTransition,
    GlitchCutTransition,
    resolve_transition,
)
from .shorts_stage import (
    LANDSCAPE_SAFE_RECT,
    SHORTS_MODES,
    SHORTS_SAFE_RECT,
    SHORTS_SPLIT_RATIO,
    ShortsStageComposer,
    ShortsStageSegment,
    ShortsStageState,
)
from .factory import create_motion_explainer

__all__ = [
    "GameScene",
    "render_scene",
    "EndOfRender",
    "RestartPreview",
    "SceneTimeline",
    "ActionTrack",
    "CueEvent",
    "CueSheet",
    "KineticTypography",
    "SubtitleWord",
    "SubtitleSegment",
    "parse_srt",
    "parse_whisper_json",
    "ParallelRenderManager",
    "detect_optimal_workers",
    "detect_total_frames",
    "compute_worker_chunks",
    "MotionBlurConfig",
    "TemporalMotionBlur",
    "VideoProject",
    "ContinuousStoryboardScene",
    "create_motion_explainer",
    "Transition",
    "CrossDissolveTransition",
    "WhipPanTransition",
    "ZoomCutTransition",
    "DipToColorTransition",
    "SlideTransition",
    "GlitchCutTransition",
    "resolve_transition",
    "LANDSCAPE_SAFE_RECT",
    "SHORTS_MODES",
    "SHORTS_SAFE_RECT",
    "SHORTS_SPLIT_RATIO",
    "ShortsStageComposer",
    "ShortsStageSegment",
    "ShortsStageState",
]
