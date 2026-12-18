"""Core GameScene base class, lifecycle initialization, and public scene runner entry point."""

import os
import shutil
import sys
from abc import ABC
from typing import Any, Dict, List, Tuple

from engine.camera import Camera2D
from engine.constants import LOGICAL_H, LOGICAL_W
from engine.core import Surface
from engine.core.rect import compute_viewport_fit
from engine.nodes import Node
from engine.scene._scene_drawing import _SceneDrawingMixin
from engine.scene._scene_effects import _SceneEffectsMixin
from engine.scene._scene_forensics import _SceneForensicsMixin
from engine.scene._scene_frames import EndOfRender, RestartPreview, _SceneFramesMixin
from engine.scene._scene_geo_bio import _SceneGeoBioMixin
from engine.scene._scene_glow import _SceneGlowMixin
from engine.scene._scene_io import _SceneIOMixin
from engine.scene._scene_runner import render_scene
from engine.scene._scene_timing import _SceneTimingMixin
from engine.scene.motion_blur import MotionBlurConfig, TemporalMotionBlur
from engine.scene.timeline import SceneTimeline
from engine.utils.opts import expose_opts_signature, extract_opts

_SCENE_OPT_DEFAULTS: Dict[str, Any] = {
    "logical_mode": False,
    "benchmark": False,
    "scene_length": None,
    "total_workers": 1,
    "preset": None,
    "export_alpha": False,
    "motion_blur": False,
    "draft_mode": False,
    "force_no_post": False,
    "force_no_dof": False,
    "force_no_blur": False,
}

__all__ = [
    "GameScene",
    "render_scene",
    "EndOfRender",
    "RestartPreview",
]


class GameScene(
    _SceneEffectsMixin,
    _SceneTimingMixin,
    _SceneDrawingMixin,
    _SceneGlowMixin,
    _SceneForensicsMixin,
    _SceneGeoBioMixin,
    _SceneFramesMixin,
    _SceneIOMixin,
    ABC,
):
    """
    Base class for creating animation scenes powered by Google Skia and ModernGL.
    """

    def __init__(
        self,
        width: int = LOGICAL_W,
        height: int = LOGICAL_H,
        fps: int = 30,
        bg_color: Tuple[int, int, int] = (10, 10, 30),
        quality: str = "best",
        supersample: float = 1.0,
        **kwargs: Any,
    ):
        """Initialize scene resolution scaling, Skia surface, camera, timeline, and FX pipelines."""
        assert "pygame" not in sys.modules, "FATAL: Foreign engine detected in runtime!"
        cfg = extract_opts(kwargs, _SCENE_OPT_DEFAULTS, type(self).__name__)
        self._init_viewport_and_surface(width, height, fps, bg_color, quality, supersample, cfg)
        self._init_palette_and_graph(cfg)
        self._init_subsystems(cfg)

    expose_opts_signature(__init__, _SCENE_OPT_DEFAULTS)

    def _init_viewport_and_surface(
        self,
        width: int,
        height: int,
        fps: int,
        bg_color: Tuple[int, int, int],
        quality: str,
        supersample: float,
        kwargs: dict,
    ) -> None:
        """Initializes viewport aspect fit, backing Surface, and frame clock state."""
        self.width = int(width)
        self.height = int(height)
        self.is_portrait = self.height > self.width
        self.supersample = max(1.0, float(supersample))
        self.render_w = max(1, int(round(self.width * self.supersample)))
        self.render_h = max(1, int(round(self.height * self.supersample)))
        self._scale, self._viewport_x, self._viewport_y, cw, ch = compute_viewport_fit(
            self.render_w, self.render_h
        )
        self.canonical_logical_w = int(cw)
        self.canonical_logical_h = int(ch)
        self.fps = fps
        self.bg_color = bg_color
        self.quality = quality
        self.logical_mode = bool(kwargs.get("logical_mode", False))
        self._font_cache = {}

        self.screen = Surface(self.render_w, self.render_h, transparent=False)
        self.screen.scene = self
        self.screen.fill(self.bg_color)
        self.canvas = self.screen.canvas
        self._output_surface = None

        self.video_writer = None
        self.output_file = None
        self.last_frame = None
        self.total_frames = 0
        self.f = self.frame = 0
        self.t = self.time = 0.0
        self.dt = 1.0 / float(self.fps if self.fps > 0 else 30)
        self.progress = 0.0
        self._preview_mode = False
        self._benchmark = kwargs.get("benchmark", False)
        self._frame_timings = []

    def _init_palette_and_graph(self, kwargs: dict) -> None:
        """Initializes convenience color constants, mobject graph, cameras, and audio paths."""
        self.WHITE = (255, 255, 255)
        self.BLACK = (0, 0, 0)
        self.RED = (255, 50, 50)
        self.GREEN = (50, 255, 50)
        self.BLUE = (50, 50, 255)
        self.YELLOW = (255, 215, 0)
        self.CYAN = (0, 255, 255)
        self.MAGENTA = (255, 0, 255)
        self.ORANGE = (255, 165, 0)
        self.PURPLE = (128, 0, 128)
        self.GRAY = (128, 128, 128)

        self.mobjects: List[Node] = []
        self.camera = Camera2D(
            x=0, y=0,
            screen_w=self.render_w, screen_h=self.render_h,
            logical_w=self.canonical_logical_w, logical_h=self.canonical_logical_h,
        )
        self.tabletop_camera = None
        self._ffmpeg_process = None
        self._use_ffmpeg = shutil.which("ffmpeg") is not None

        self.audio_events = []
        self.sfx_cues: List[Dict[str, Any]] = []
        project_root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
        self.sfx_dir = os.path.join(project_root, "sound_effects")

        self.scene_length = kwargs.get("scene_length", None)
        self.start_frame = None
        self.end_frame = None
        self._is_worker_chunk = False
        self._total_workers = kwargs.get("total_workers", 1)
        self.preset = kwargs.get("preset", None)
        self.export_alpha = kwargs.get("export_alpha", False)
        self._draft_mode = bool(kwargs.get("draft_mode", False))
        self._force_no_post = bool(kwargs.get("force_no_post", False) or self._draft_mode)
        self._force_no_dof = bool(kwargs.get("force_no_dof", False) or self._draft_mode)
        self._force_no_blur = bool(kwargs.get("force_no_blur", False) or self._draft_mode)
        self._layout = None

    def _init_subsystems(self, kwargs: dict) -> None:
        """Initializes timeline sequencer, motion blur, film grain, DoF, and async IO state."""
        self.post_processor = None
        self.enable_post_processing = False
        self._selective_bloom_enabled = False
        self._emissive_surface = None
        self._emissive_step_surface = None
        self._emissive_dirty = False
        self.timeline = SceneTimeline(fps=self.fps)

        mb_kw = kwargs.get("motion_blur", False)
        if isinstance(mb_kw, MotionBlurConfig):
            self.motion_blur_config = mb_kw
        elif isinstance(mb_kw, dict):
            self.motion_blur_config = MotionBlurConfig(**mb_kw)
        else:
            self.motion_blur_config = MotionBlurConfig(enabled=bool(mb_kw))
        if self._force_no_blur:
            self.motion_blur_config.enabled = False
        self.motion_blur_enabled = self.motion_blur_config.enabled
        self._motion_blur = TemporalMotionBlur(self.motion_blur_config)
        self._in_subframe = False

        self._film_grain_enabled = False
        self._film_grain_preset = "35mm"
        self._film_grain_intensity = 0.02
        self._film_grain_monochrome = True
        self._film_grain_sensitometry = True

        self._dof_enabled = False
        self._dof_focus_y = 0.55
        self._dof_focal_range = 0.22
        self._dof_max_blur = 14.0
        self._dof_angle_deg = 0.0
        self._dof_bokeh_boost = 1.4
        self._dof_aperture_blades = 6

        self._focus_z = 0.0
        self._focus_range = 0.25
        self._focus_max_blur = 14.0
        self._focus_falloff = 1.0
        self._focus_bokeh_boost = 1.3
        self._focus_aperture_blades = 6
        self._depth_layer_surface = None

        self._dir_blur_strength = 0.0
        self._dir_blur_angle = 0.0
        self._radial_blur_strength = 0.0
        self._radial_blur_center = (0.5, 0.5)
        self._hud_overlays = []

        self._frame_queue = None
        self._free_buffer_pool = None
        self._writer_thread = None
        self._writer_error = None
