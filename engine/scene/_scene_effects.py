"""Post-processing, optical effects, viewport properties, and editor accessors for GameScene."""

from contextlib import contextmanager
from typing import Any, Optional, Tuple
import skia

from engine.constants import LOGICAL_H, LOGICAL_W
from engine.core import Surface
from engine.core.rect import compute_viewport_fit
from engine.editor.director import run_director
from engine.editor.layout import SceneLayout
from engine.shaders import CinematicPostProcessor, PostProcessingConfig
from engine.shaders.dof import apply_bokeh_blur
from engine.shaders.grain import GRAIN_PRESETS
from engine.ui.renderer import UIRenderer

__all__ = ["_SceneEffectsMixin"]


class _SceneEffectsMixin:
    """Mixin supplying optical effects, viewport properties, and layout/UI hooks."""

    def enable_motion_blur(
        self,
        samples: int = 8,
        shutter_angle: float = 180.0,
        shutter_phase: float = 0.0,
        curve: str = "gaussian",
        sigma: float = 0.45,
    ) -> "GameScene":
        """Enables temporal subframe motion blur (180° rotary shutter simulation)."""
        if getattr(self, "_force_no_blur", False) or getattr(self, "_draft_mode", False):
            return self.disable_motion_blur()
        self.motion_blur_config.enabled = True
        self.motion_blur_config.samples = samples
        self.motion_blur_config.shutter_angle = shutter_angle
        self.motion_blur_config.shutter_phase = shutter_phase
        self.motion_blur_config.curve = curve
        self.motion_blur_config.sigma = sigma
        self.motion_blur_enabled = True
        return self

    def disable_motion_blur(self) -> "GameScene":
        """Disables temporal motion blur accumulation."""
        self.motion_blur_config.enabled = False
        self.motion_blur_enabled = False
        return self

    def set_directional_blur(
        self,
        strength: float = 0.0,
        angle_deg: float = 0.0,
        radial_strength: float = 0.0,
        center: Tuple[float, float] = (0.5, 0.5),
    ) -> "GameScene":
        """
        Configures fast single-pass GPU directional and/or radial zoom velocity blur
        (ideal for whip-pans and zoom callouts without multi-subframe overhead).
        """
        self._dir_blur_strength = max(0.0, float(strength))
        self._dir_blur_angle = float(angle_deg)
        self._radial_blur_strength = max(0.0, float(radial_strength))
        self._radial_blur_center = (float(center[0]), float(center[1]))
        if self.enable_post_processing and self.post_processor is not None:
            cfg = self.post_processor.config
            cfg.directional_blur = self._dir_blur_strength
            cfg.directional_blur_angle = self._dir_blur_angle
            cfg.radial_blur = self._radial_blur_strength
            cfg.radial_blur_center = self._radial_blur_center
        return self

    def add_hud_overlay(self, fn: Any) -> "GameScene":
        """Queues a HUD draw callable to execute crisp and unblurred after TemporalMotionBlur."""
        if not hasattr(self, "_hud_overlays") or self._hud_overlays is None:
            self._hud_overlays = []
        self._hud_overlays.append(fn)
        return self

    def _sync_post_processor_effects(self) -> None:
        """Syncs film grain, selective bloom, and depth-of-field settings onto the active post-processor."""
        if getattr(self, "_selective_bloom_enabled", False):
            self.post_processor.config.selective_bloom = True
        if getattr(self, "_dir_blur_strength", 0.0) > 0.0 or getattr(self, "_radial_blur_strength", 0.0) > 0.0:
            cfg = self.post_processor.config
            cfg.directional_blur = float(getattr(self, "_dir_blur_strength", 0.0))
            cfg.directional_blur_angle = float(getattr(self, "_dir_blur_angle", 0.0))
            cfg.radial_blur = float(getattr(self, "_radial_blur_strength", 0.0))
            cfg.radial_blur_center = tuple(getattr(self, "_radial_blur_center", (0.5, 0.5)))
        if getattr(self, "_film_grain_enabled", False):
            self.post_processor.config.film_grain = getattr(self, "_film_grain_intensity", 0.02)
        if getattr(self, "_dof_enabled", False):
            cfg = self.post_processor.config
            cfg.dof = True
            cfg.dof_focus_depth = getattr(self, "_dof_focus_y", 0.55)
            cfg.dof_focal_range = getattr(self, "_dof_focal_range", 0.22)
            cfg.dof_max_blur = getattr(self, "_dof_max_blur", 14.0)
            cfg.dof_angle_deg = getattr(self, "_dof_angle_deg", 0.0)
            cfg.dof_bokeh_boost = getattr(self, "_dof_bokeh_boost", 1.4)
            cfg.dof_aperture_blades = getattr(self, "_dof_aperture_blades", 6)

    def set_post_processing(self, enabled: bool = True, config=None):
        """Enables or configures ModernGL cinematic post-processing (bloom, vignette, ACES)."""
        if enabled and (getattr(self, "_force_no_post", False) or getattr(self, "_draft_mode", False)):
            enabled = False
        self.enable_post_processing = enabled
        if enabled:
            cfg = config or PostProcessingConfig.cinematic()
            if self.post_processor is None:
                self.post_processor = CinematicPostProcessor(self.width, self.height, config=cfg)
            else:
                self.post_processor.config = cfg
            self._sync_post_processor_effects()
        return self

    def enable_film_grain(
        self,
        enabled: bool = True,
        preset: Optional[str] = "35mm",
        intensity: Optional[float] = None,
        monochrome: bool = True,
        sensitometry: bool = True,
    ) -> "GameScene":
        """Enables optical film grain and gradient debanding across CPU and GPU pipelines."""
        if preset is not None and preset in GRAIN_PRESETS:
            eff_intensity = intensity if intensity is not None else GRAIN_PRESETS[preset]
        else:
            eff_intensity = intensity if intensity is not None else 0.02

        self._film_grain_enabled = enabled
        self._film_grain_preset = preset
        self._film_grain_intensity = eff_intensity
        self._film_grain_monochrome = monochrome
        self._film_grain_sensitometry = sensitometry

        if self.enable_post_processing and self.post_processor is not None:
            self.post_processor.config.film_grain = eff_intensity if enabled else 0.0

        return self

    def disable_film_grain(self) -> "GameScene":
        """Disables optical film grain."""
        return self.enable_film_grain(enabled=False)

    def apply_film_grain(
        self,
        intensity: float = 0.02,
        preset: Optional[str] = "35mm",
        monochrome: bool = True,
        sensitometry: bool = True,
    ) -> "GameScene":
        """Immediately applies optical film grain to self.screen for the current frame."""
        t_sec = float(getattr(self, "f", 0.0)) / float(getattr(self, "fps", 30) or 30)
        self.screen.apply_film_grain(
            intensity=intensity,
            time_sec=t_sec,
            preset=preset,
            monochrome=monochrome,
            sensitometry=sensitometry,
        )
        return self

    def apply_gradient_debanding(self, strength: float = 1.0) -> "GameScene":
        """Immediately applies 16-bit Blue Noise gradient debanding dither to self.screen."""
        t_sec = float(getattr(self, "f", 0.0)) / float(getattr(self, "fps", 30) or 30)
        self.screen.apply_gradient_debanding(strength=strength, time_sec=t_sec)
        return self

    def use_studio_finish(
        self,
        post_preset: str = "editorial",
        selective_bloom: bool = True,
        grain_preset: Optional[str] = "subtle",
        grain_intensity: Optional[float] = None,
    ) -> "GameScene":
        """
        One-line studio finishing preset: enables ModernGL post-processing with
        white-preserving ACES, selective bloom hierarchy, and Blue-Noise grain/debanding.
        """
        factory = getattr(PostProcessingConfig, str(post_preset).lower(), PostProcessingConfig.editorial)
        cfg = factory()
        self.set_post_processing(True, config=cfg)
        self.enable_selective_bloom(selective_bloom)
        if grain_preset is not None or grain_intensity is not None:
            self.enable_film_grain(True, preset=grain_preset, intensity=grain_intensity)
        return self

    def enable_depth_of_field(
        self,
        enabled: bool = True,
        focus_y: float = 0.55,
        focal_range: float = 0.22,
        max_blur: float = 14.0,
        angle_deg: float = 0.0,
        bokeh_boost: float = 1.4,
        aperture_blades: int = 6,
    ) -> "GameScene":
        """Enables Optical Depth of Field (DoF) & Bokeh Blur across CPU and GPU rendering."""
        if enabled and (getattr(self, "_force_no_dof", False) or getattr(self, "_draft_mode", False)):
            enabled = False
        self._dof_enabled = enabled
        self._dof_focus_y = float(focus_y)
        self._dof_focal_range = float(focal_range)
        self._dof_max_blur = float(max_blur)
        self._dof_angle_deg = float(angle_deg)
        self._dof_bokeh_boost = float(bokeh_boost)
        self._dof_aperture_blades = int(aperture_blades)

        if self.enable_post_processing and self.post_processor is not None:
            cfg = self.post_processor.config
            cfg.dof = enabled
            cfg.dof_focus_depth = float(focus_y)
            cfg.dof_focal_range = float(focal_range)
            cfg.dof_max_blur = float(max_blur)
            cfg.dof_angle_deg = float(angle_deg)
            cfg.dof_bokeh_boost = float(bokeh_boost)
            cfg.dof_aperture_blades = int(aperture_blades)

        return self

    def set_optical_focus(
        self,
        focus_z: float = 0.0,
        focal_range: float = 0.25,
        max_blur: float = 14.0,
        falloff: float = 1.0,
        bokeh_boost: float = 1.3,
        aperture_blades: int = 6,
    ) -> "GameScene":
        """
        Configures Z-plane optical focus for ``with self.depth_layer(z=...):`` blocks.
        Layers at ``z == focus_z`` stay tack-sharp while foreground/background planes
        defocus proportionally to ``|z - focus_z|``.
        """
        self._focus_z = float(focus_z)
        self._focus_range = max(0.0, float(focal_range))
        self._focus_max_blur = max(0.0, float(max_blur))
        self._focus_falloff = max(1e-3, float(falloff))
        self._focus_bokeh_boost = max(1.0, float(bokeh_boost))
        self._focus_aperture_blades = int(aperture_blades)
        return self

    def _compute_layer_blur(self, z: float, blur: Optional[float]) -> float:
        """Computes logical blur radius for depth plane ``z``."""
        if blur is not None:
            return max(0.0, float(blur))
        focus_z = float(getattr(self, "_focus_z", 0.0))
        focal_range = float(getattr(self, "_focus_range", 0.25))
        falloff = max(1e-3, float(getattr(self, "_focus_falloff", 1.0)))
        max_b = float(getattr(self, "_focus_max_blur", 14.0))
        excess = max(0.0, abs(float(z) - focus_z) - focal_range * 0.5)
        return min(1.0, excess / falloff) * max_b

    @contextmanager
    def depth_layer(
        self,
        z: float = 0.0,
        blur: Optional[float] = None,
        parallax: float = 0.0,
        bokeh_boost: Optional[float] = None,
        aperture_blades: Optional[int] = None,
        alpha: float = 1.0,
    ):
        """
        Context manager rendering a 2D/2.5D depth plane with optical defocus and parallax.
        Layers in focus (blur <= 0.35 and no parallax/alpha) draw directly onto ``self.screen``
        with zero offscreen overhead.
        """
        eff_blur = self._compute_layer_blur(z, blur)
        cam = getattr(self, "camera", None)
        px_off = (-float(getattr(cam, "x", 0.0)) * float(parallax) * self.scale) if (cam is not None and abs(parallax) > 1e-5) else 0.0
        py_off = (-float(getattr(cam, "y", 0.0)) * float(parallax) * self.scale) if (cam is not None and abs(parallax) > 1e-5) else 0.0
        eff_alpha = max(0.0, min(1.0, float(alpha)))

        if eff_blur <= 0.35 and abs(px_off) < 0.25 and abs(py_off) < 0.25 and eff_alpha >= 0.995:
            yield self.screen
            return

        orig_screen = self.screen
        pw, ph = int(self.pixel_w), int(self.pixel_h)
        layer_surf = getattr(self, "_depth_layer_surface", None)
        use_cached = (layer_surf is not None and layer_surf is not orig_screen and layer_surf.get_size() == (pw, ph))
        if not use_cached and layer_surf is not orig_screen:
            layer_surf = Surface(pw, ph, transparent=True)
            layer_surf.scene = self
            self._depth_layer_surface = layer_surf
        elif layer_surf is orig_screen:
            layer_surf = Surface(pw, ph, transparent=True)
            layer_surf.scene = self
        layer_surf.clear((0, 0, 0, 0))
        layer_surf._last_time_sec = float(getattr(orig_screen, "_last_time_sec", getattr(self, "t", 0.0)))

        was_logical = bool(getattr(orig_screen, "_is_logical_scaled", False))
        need_save = was_logical or abs(px_off) >= 0.25 or abs(py_off) >= 0.25
        if need_save:
            layer_surf.canvas.save()
        if abs(px_off) >= 0.25 or abs(py_off) >= 0.25:
            layer_surf.canvas.translate(px_off, py_off)
        if was_logical:
            layer_surf._is_logical_scaled = True
            vx, vy = self.viewport_offset
            if abs(vx) > 1e-4 or abs(vy) > 1e-4:
                layer_surf.canvas.translate(vx, vy)
            if abs(self.scale - 1.0) > 1e-5:
                layer_surf.canvas.scale(self.scale, self.scale)

        self.screen = layer_surf
        try:
            yield layer_surf
        finally:
            if was_logical:
                layer_surf._is_logical_scaled = False
            if need_save:
                layer_surf.canvas.restore()
            self.screen = orig_screen

            pending_attr = list(getattr(layer_surf, "_pending_attributions", ()) or ())
            if pending_attr and eff_alpha > 0.001:
                from engine.biology.human_anatomy.tools.attribution import draw_attribution_notice
                for attr_text, attr_alpha in pending_attr:
                    draw_attribution_notice(
                        orig_screen,
                        text=attr_text,
                        alpha=attr_alpha * eff_alpha,
                        deduplicate=True,
                        immediate=False,
                    )
            layer_surf._pending_attributions = []
            layer_surf._drawn_attributions = set()

            eff_bokeh = float(bokeh_boost) if bokeh_boost is not None else float(getattr(self, "_focus_bokeh_boost", 1.3))
            eff_blades = int(aperture_blades) if aperture_blades is not None else int(getattr(self, "_focus_aperture_blades", 6))
            if eff_blur > 0.35:
                if eff_bokeh > 1.05:
                    apply_bokeh_blur(
                        layer_surf,
                        blur_radius=eff_blur,
                        bokeh_boost=eff_bokeh,
                        aperture_blades=eff_blades,
                        logical=True,
                    )
                else:
                    snap = layer_surf.surface.makeImageSnapshot()
                    b_px = max(0.5, eff_blur * self.scale)
                    p_blur = skia.Paint(ImageFilter=skia.ImageFilters.Blur(b_px, b_px))
                    layer_surf.clear((0, 0, 0, 0))
                    layer_surf.canvas.drawImage(snap, 0.0, 0.0, paint=p_blur)

            if was_logical:
                orig_screen.canvas.save()
                orig_screen.canvas.resetMatrix()
                orig_screen.blit(layer_surf, (0, 0), alpha=eff_alpha, blend_mode="src_over")
                orig_screen.canvas.restore()
            else:
                orig_screen.blit(layer_surf, (0, 0), alpha=eff_alpha, blend_mode="src_over")

    def enable_selective_bloom(self, enabled: bool = True) -> "GameScene":
        """Restricts post-processing bloom strictly to elements drawn inside ``glow_pass()``."""
        self._selective_bloom_enabled = bool(enabled)
        if self.enable_post_processing and self.post_processor is not None:
            self.post_processor.config.selective_bloom = bool(enabled)
        return self

    def _ensure_emissive_surfaces(self) -> Tuple[Surface, Surface]:
        """Lazily allocates transparent emissive accumulation and step surfaces."""
        pw, ph = int(self.pixel_w), int(self.pixel_h)
        em = getattr(self, "_emissive_surface", None)
        if em is None or em.get_size() != (pw, ph):
            em = Surface(pw, ph, transparent=True)
            em.scene = self
            self._emissive_surface = em
        step = getattr(self, "_emissive_step_surface", None)
        if step is None or step.get_size() != (pw, ph):
            step = Surface(pw, ph, transparent=True)
            step.scene = self
            self._emissive_step_surface = step
        return em, step

    def _clear_emissive_surface(self) -> None:
        """Clears the per-frame selective emissive mask at frame start."""
        self._emissive_dirty = False
        em = getattr(self, "_emissive_surface", None)
        if em is not None:
            em.clear((0, 0, 0, 0))

    def get_emissive_surface(self) -> Optional[Surface]:
        """Returns the frame's emissive mask surface when selective bloom or ``glow_pass`` was used."""
        if getattr(self, "_emissive_dirty", False):
            return getattr(self, "_emissive_surface", None)
        if getattr(self, "_selective_bloom_enabled", False):
            em, _ = self._ensure_emissive_surfaces()
            return em
        return None

    @contextmanager
    def glow_pass(self, composite_to_screen: bool = True, blend_mode: str = "plus"):
        """
        Context manager isolating luminous hero elements into the selective bloom buffer.
        Anything drawn inside ``with self.glow_pass():`` drives the post-processing bloom
        pyramid without causing white UI cards or body text to bloom.
        """
        orig_screen = self.screen
        em, step = self._ensure_emissive_surfaces()
        step.clear((0, 0, 0, 0))
        step._last_time_sec = float(getattr(orig_screen, "_last_time_sec", getattr(self, "t", 0.0)))

        was_logical = bool(getattr(orig_screen, "_is_logical_scaled", False))
        if was_logical:
            step.canvas.save()
            step._is_logical_scaled = True
            vx, vy = self.viewport_offset
            if abs(vx) > 1e-4 or abs(vy) > 1e-4:
                step.canvas.translate(vx, vy)
            if abs(self.scale - 1.0) > 1e-5:
                step.canvas.scale(self.scale, self.scale)

        self.screen = step
        try:
            yield step
        finally:
            if was_logical:
                step._is_logical_scaled = False
                step.canvas.restore()
            self.screen = orig_screen
            pending_attr = list(getattr(step, "_pending_attributions", ()) or ())
            if pending_attr:
                from engine.biology.human_anatomy.tools.attribution import draw_attribution_notice
                for attr_text, attr_alpha in pending_attr:
                    draw_attribution_notice(
                        orig_screen,
                        text=attr_text,
                        alpha=attr_alpha,
                        deduplicate=True,
                        immediate=False,
                    )
            step._pending_attributions = []
            step._drawn_attributions = set()
            em.blit(step, (0, 0), blend_mode="plus")
            self._emissive_dirty = True
            if composite_to_screen:
                if was_logical:
                    orig_screen.canvas.save()
                    orig_screen.canvas.resetMatrix()
                    orig_screen.blit(step, (0, 0), blend_mode=blend_mode)
                    orig_screen.canvas.restore()
                else:
                    orig_screen.blit(step, (0, 0), blend_mode=blend_mode)

    def disable_depth_of_field(self) -> "GameScene":
        """Disables optical depth of field."""
        return self.enable_depth_of_field(enabled=False)

    def apply_depth_of_field(
        self,
        focus_y: float = 0.55,
        focal_range: float = 0.22,
        max_blur: float = 14.0,
        angle_deg: float = 0.0,
        bokeh_boost: float = 1.4,
        aperture_blades: int = 6,
    ) -> "GameScene":
        """Immediately applies optical depth of field (DoF) to self.screen for the current frame."""
        self.screen.apply_depth_of_field(
            focus_y=focus_y,
            focal_range=focal_range,
            max_blur=max_blur,
            angle_deg=angle_deg,
            bokeh_boost=bokeh_boost,
            aperture_blades=aperture_blades,
        )
        return self

    def apply_tilt_shift_dof(
        self,
        focus_y: float = 0.50,
        focal_range: float = 0.20,
        max_blur: float = 16.0,
        angle_deg: float = 0.0,
        bokeh_boost: float = 1.5,
    ) -> "GameScene":
        """Immediately applies tilt-shift miniature depth of field to self.screen."""
        self.screen.apply_tilt_shift_dof(
            focus_y=focus_y,
            focal_range=focal_range,
            max_blur=max_blur,
            angle_deg=angle_deg,
            bokeh_boost=bokeh_boost,
        )
        return self

    def apply_bokeh_blur(
        self,
        blur_radius: float = 12.0,
        bokeh_boost: float = 1.4,
        aperture_blades: int = 6,
    ) -> "GameScene":
        """Immediately applies full-frame optical bokeh blur to self.screen."""
        self.screen.apply_bokeh_blur(
            blur_radius=blur_radius,
            bokeh_boost=bokeh_boost,
            aperture_blades=aperture_blades,
        )
        return self

    @property
    def scale(self) -> float:
        """Uniform aspect-preserving resolution scaling factor relative to canonical logical resolution."""
        if hasattr(self, "_scale"):
            return self._scale
        rw = getattr(self, "render_w", self.width)
        rh = getattr(self, "render_h", self.height)
        canon_w = getattr(self, "canonical_logical_w", (LOGICAL_H if rh > rw else LOGICAL_W))
        canon_h = getattr(self, "canonical_logical_h", (LOGICAL_W if rh > rw else LOGICAL_H))
        return compute_viewport_fit(rw, rh, canon_w, canon_h)[0]

    @scale.setter
    def scale(self, val: float) -> None:
        """Sets explicit resolution scaling override."""
        self._scale = float(val)

    @property
    def viewport_offset(self) -> Tuple[float, float]:
        """Centering offset (x, y) in render pixels for non-16:9 aspect ratios."""
        return (getattr(self, "_viewport_x", 0.0), getattr(self, "_viewport_y", 0.0))

    @property
    def sc(self) -> float:
        """Convenience alias for self.scale."""
        return self.scale

    @sc.setter
    def sc(self, val: float) -> None:
        """Convenience setter alias for self.scale."""
        self.scale = val

    @property
    def W(self) -> int:
        """Canonical logical width (1920 landscape, 1080 portrait)."""
        return getattr(self, "canonical_logical_w", (LOGICAL_H if self.height > self.width else LOGICAL_W))

    @property
    def H(self) -> int:
        """Canonical logical height (1080 landscape, 1920 portrait)."""
        return getattr(self, "canonical_logical_h", (LOGICAL_W if self.height > self.width else LOGICAL_H))

    @property
    def CX(self) -> float:
        """Canonical logical center X coordinate."""
        return self.W * 0.5

    @property
    def CY(self) -> float:
        """Canonical logical center Y coordinate."""
        return self.H * 0.5

    @property
    def center(self) -> Tuple[float, float]:
        """Canonical logical center coordinate tuple (self.CX, self.CY)."""
        return (self.CX, self.CY)

    @property
    def logical_w(self) -> int:
        """Canonical logical width (invariant across all render resolutions)."""
        return self.W

    @property
    def logical_h(self) -> int:
        """Canonical logical height (invariant across all render resolutions)."""
        return self.H

    @property
    def pixel_w(self) -> int:
        """Physical render canvas width in pixels."""
        return getattr(self, "render_w", self.width)

    @property
    def pixel_h(self) -> int:
        """Physical render canvas height in pixels."""
        return getattr(self, "render_h", self.height)

    @property
    def physical_w(self) -> int:
        """Physical render canvas width in pixels."""
        return self.pixel_w

    @property
    def physical_h(self) -> int:
        """Physical render canvas height in pixels."""
        return self.pixel_h

    @property
    def screen_w(self) -> int:
        """Physical screen surface width in pixels."""
        return self.pixel_w

    @property
    def screen_h(self) -> int:
        """Physical screen surface height in pixels."""
        return self.pixel_h

    @property
    def pixel_cx(self) -> float:
        """Physical render canvas horizontal center in pixels."""
        return self.pixel_w * 0.5

    @property
    def pixel_cy(self) -> float:
        """Physical render canvas vertical center in pixels."""
        return self.pixel_h * 0.5

    @property
    def pixel_center(self) -> Tuple[float, float]:
        """Physical render canvas center coordinate tuple (self.pixel_cx, self.pixel_cy)."""
        return (self.pixel_cx, self.pixel_cy)

    @property
    def screen_cx(self) -> float:
        """Physical screen canvas horizontal center in pixels."""
        return self.pixel_cx

    @property
    def screen_cy(self) -> float:
        """Physical screen canvas vertical center in pixels."""
        return self.pixel_cy

    @property
    def screen_center(self) -> Tuple[float, float]:
        """Physical screen canvas center coordinate tuple (self.screen_cx, self.screen_cy)."""
        return (self.screen_cx, self.screen_cy)

    @contextmanager
    def logical_canvas(self, target: Optional[Any] = None):
        """Context manager scaling the Skia canvas by self.scale with aspect centering."""
        surf = target if target is not None else self.screen
        canvas = surf.canvas if hasattr(surf, "canvas") else surf
        canvas.save()
        prev_logical = getattr(surf, "_is_logical_scaled", False)
        setattr(surf, "_is_logical_scaled", True)
        try:
            setattr(canvas, "_is_logical_scaled", True)
        except AttributeError:
            pass
        vx, vy = self.viewport_offset
        if abs(vx) > 1e-4 or abs(vy) > 1e-4:
            canvas.translate(vx, vy)
        if abs(self.scale - 1.0) > 1e-5:
            canvas.scale(self.scale, self.scale)
        try:
            yield canvas
        finally:
            setattr(surf, "_is_logical_scaled", prev_logical)
            try:
                setattr(canvas, "_is_logical_scaled", prev_logical)
            except AttributeError:
                pass
            canvas.restore()

    @property
    def layout(self):
        """Lazy SceneLayout inspector and keyframe manager for this scene."""
        if getattr(self, "_layout", None) is None:
            self._layout = SceneLayout(self)
        return self._layout

    @layout.setter
    def layout(self, val) -> None:
        """Assigns custom SceneLayout instance."""
        self._layout = val

    @property
    def ui(self):
        """Unified Google Skia UI Renderer orchestrator."""
        if getattr(self, "_ui", None) is None:
            self._ui = UIRenderer(self)
        return self._ui

    @ui.setter
    def ui(self, val) -> None:
        """Assigns custom UIRenderer instance."""
        self._ui = val

    def edit(self, start_frame: int = 0):
        """Launches the interactive Visual Director."""
        run_director(self, start_frame=start_frame)
