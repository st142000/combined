"""
2.5D Tabletop Camera Subsystem (Investigative Desk Perspective).
Provides smooth cinematic perspective tilts, target-to-target panning,
and spring-damped inertial camera navigation for documentary visual journalism.
"""

import math
from typing import Any, Optional, Tuple
import skia

from engine.camera.camera_2d import _CameraContext
from engine.camera.drift import CameraDrift, resolve_camera_drift_sample
from engine.core.rect import compute_viewport_fit
from engine.shaders.dof import DOFConfig, apply_depth_of_field

__all__ = ["TabletopCamera"]


class TabletopCamera:
    """
    2.5D perspective desk camera for documentary & visual journalism explainers.
    Simulates looking down at an investigative detective desk / light table with
    smooth perspective pitch, roll drift, and spring-damped target tracking.
    """

    def __init__(
        self,
        center_x: float = 960.0,
        center_y: float = 540.0,
        zoom: float = 1.0,
        pitch: float = 16.0,
        roll: float = -2.0,
        width: float = 1920.0,
        height: float = 1080.0,
        logical: bool = True,
    ):
        """Initialize tabletop camera pose, spring velocities, and optional FX."""
        self.width = float(width)
        self.height = float(height)
        self.logical = bool(logical)

        # Current state
        self.x = float(center_x)
        self.y = float(center_y)
        self.zoom = max(1e-3, float(zoom))
        self.pitch = float(pitch)
        self.roll = float(roll)

        # Target state for smooth animated pans
        self.target_x = self.x
        self.target_y = self.y
        self.target_zoom = self.zoom
        self.target_pitch = self.pitch
        self.target_roll = self.roll

        # Velocities for spring physics
        self.vx = 0.0
        self.vy = 0.0
        self.vz = 0.0
        self.vp = 0.0
        self.vr = 0.0

        # Procedural handheld camera drift
        self.time_sec: float = 0.0
        self.drift_enabled: bool = False
        self.drift: Optional[Any] = None
        self.drift_timeline: Optional[Any] = None

        # Optical Depth of Field (DoF) & Bokeh Blur
        self.dof_enabled: bool = False
        self.dof_config: Optional[Any] = None
        self._dof_focus_y: float = 0.55
        self._dof_focal_range: float = 0.22
        self._dof_max_blur: float = 14.0
        self._dof_bokeh_boost: float = 1.4
        self._dof_aperture_blades: int = 6

    def enable_handheld_drift(
        self,
        enabled: bool = True,
        preset: str = "subtle",
        amplitude: float = 1.0,
        frequency: float = 1.0,
        roll_scale: float = 1.0,
        pitch_scale: float = 1.0,
        zoom_scale: float = 1.0,
        seed: int = 42,
        pause_gain: float = 0.75,
        timeline: Optional[Any] = None,
    ) -> "TabletopCamera":
        """
        Enables organic handheld / steadicam camera drift and lens breathing.
        
        Presets: 'subtle' (Vox editorial desk), 'handheld' (cinema verité shoulder rig),
        'cinematic' (precision steadicam), 'drone' (wide aerial), 'wobble' (tactile indie).
        """
        self.drift_enabled = enabled
        if timeline is not None:
            self.drift_timeline = timeline
        if enabled:
            self.drift = CameraDrift(
                preset=preset,
                amplitude=amplitude,
                frequency=frequency,
                roll_scale=roll_scale,
                pitch_scale=pitch_scale,
                zoom_scale=zoom_scale,
                seed=seed,
                pause_gain=pause_gain,
            )
        return self

    def bind_timeline(self, timeline: Any) -> "TabletopCamera":
        """Binds a ``SceneTimeline`` so desk breathing expands during narrator pauses."""
        self.drift_timeline = timeline
        return self

    def enable_depth_of_field(
        self,
        enabled: bool = True,
        focus_y: float = 0.55,
        focal_range: float = 0.22,
        max_blur: float = 14.0,
        bokeh_boost: float = 1.4,
        aperture_blades: int = 6,
    ) -> "TabletopCamera":
        """
        Enables optical depth of field simulating perspective focal plane on a tilted desk.
        """
        self.dof_enabled = enabled
        if enabled:
            self._dof_focus_y = float(focus_y)
            self._dof_focal_range = float(focal_range)
            self._dof_max_blur = float(max_blur)
            self._dof_bokeh_boost = float(bokeh_boost)
            self._dof_aperture_blades = int(aperture_blades)
            p_factor = max(0.5, min(2.5, abs(self.pitch) / 16.0))
            self.dof_config = DOFConfig(
                enabled=True,
                focus_y=self._dof_focus_y,
                focal_range=self._dof_focal_range / p_factor,
                max_blur=self._dof_max_blur * p_factor,
                angle_deg=float(self.roll),
                bokeh_boost=self._dof_bokeh_boost,
                aperture_blades=self._dof_aperture_blades,
            )
        else:
            self.dof_config = None
        return self

    def apply_depth_of_field(self, surface: Any, time_sec: Optional[float] = None) -> Any:
        """Applies camera's live DoF blur and focal-plane tilt to a Surface."""
        if not getattr(self, "dof_enabled", False) or getattr(self, "dof_config", None) is None:
            return surface
        _, _, _, eff_pitch, eff_roll = self.get_effective_pose(time_sec)
        p_factor = max(0.5, min(2.5, abs(eff_pitch) / 16.0))
        cfg = self.dof_config
        base_focus_y = getattr(self, "_dof_focus_y", cfg.focus_y)
        base_focal_range = getattr(self, "_dof_focal_range", cfg.focal_range)
        base_max_blur = getattr(self, "_dof_max_blur", cfg.max_blur)
        base_bokeh = getattr(self, "_dof_bokeh_boost", cfg.bokeh_boost)
        base_blades = getattr(self, "_dof_aperture_blades", cfg.aperture_blades)
        return apply_depth_of_field(
            surface=surface,
            focus_y=float(base_focus_y),
            focal_range=max(0.05, float(base_focal_range) / p_factor),
            max_blur=float(base_max_blur) * p_factor,
            angle_deg=float(eff_roll),
            bokeh_boost=float(base_bokeh),
            aperture_blades=int(base_blades),
        )

    def pan_to(
        self,
        target_x: float,
        target_y: float,
        zoom: Optional[float] = None,
        pitch: Optional[float] = None,
        roll: Optional[float] = None,
    ) -> None:
        """Sets the new focus target for the camera."""
        self.target_x = float(target_x)
        self.target_y = float(target_y)
        if zoom is not None:
            self.target_zoom = max(1e-3, float(zoom))
        if pitch is not None:
            self.target_pitch = float(pitch)
        if roll is not None:
            self.target_roll = float(roll)

    def step(self, dt: float = 1.0 / 30.0, stiffness: float = 85.0, damping: float = 12.0) -> None:
        """Advances camera spring dynamics and simulation clock via stable substepping."""
        dt_val = max(0.0, float(dt))
        if dt_val <= 0.0:
            return
        self.time_sec += dt_val

        stiff = float(stiffness)
        damp = float(damping)
        min_freq = max(120.0, math.sqrt(max(1.0, abs(stiff))) * 4.0)
        n_steps = min(10000, max(1, int(math.ceil(dt_val * min_freq))))
        sub_dt = dt_val / float(n_steps)

        for _ in range(n_steps):
            dx = self.target_x - self.x
            dy = self.target_y - self.y
            dz = self.target_zoom - self.zoom
            dp = self.target_pitch - self.pitch
            dr = self.target_roll - self.roll

            self.vx += (dx * stiff - self.vx * damp) * sub_dt
            self.vy += (dy * stiff - self.vy * damp) * sub_dt
            self.vz += (dz * stiff - self.vz * damp) * sub_dt
            self.vp += (dp * stiff - self.vp * damp) * sub_dt
            self.vr += (dr * stiff - self.vr * damp) * sub_dt

            self.x += self.vx * sub_dt
            self.y += self.vy * sub_dt
            next_zoom = self.zoom + self.vz * sub_dt
            if next_zoom < 1e-3:
                self.zoom = 1e-3
                if self.vz < 0.0:
                    self.vz = 0.0
            else:
                self.zoom = next_zoom
            self.pitch += self.vp * sub_dt
            self.roll += self.vr * sub_dt

    def get_effective_pose(self, time_sec: Optional[float] = None) -> Tuple[float, float, float, float, float]:
        """
        Returns the instantaneous effective camera pose (x, y, zoom, pitch, roll),
        incorporating procedural handheld drift if enabled.
        """
        if not self.drift_enabled or self.drift is None:
            return (self.x, self.y, max(1e-3, self.zoom), self.pitch, self.roll)

        t = self.time_sec if time_sec is None else float(time_sec)
        cam_vel = math.sqrt(self.vx * self.vx + self.vy * self.vy)
        sample, _ = resolve_camera_drift_sample(self, t, camera_velocity=cam_vel)

        eff_x = self.x + sample.dx
        eff_y = self.y + sample.dy
        eff_zoom = max(1e-6, self.zoom * max(1e-3, 1.0 + sample.dzoom))
        eff_pitch = self.pitch + sample.dpitch
        eff_roll = self.roll + sample.droll
        return (eff_x, eff_y, eff_zoom, eff_pitch, eff_roll)

    def get_matrix(
        self,
        time_sec: Optional[float] = None,
        target_size: Optional[Tuple[float, float]] = None,
    ) -> skia.Matrix:
        """
        Computes 3x3 projective matrix representing tabletop perspective,
        including continuous procedural drift and uniform aspect-fit scaling.
        """
        eff_x, eff_y, eff_zoom, eff_pitch, eff_roll = self.get_effective_pose(time_sec)

        tw = float(target_size[0]) if target_size is not None else self.width
        th = float(target_size[1]) if target_size is not None else self.height
        canon_w, canon_h = (1080.0, 1920.0) if th > tw else (1920.0, 1080.0)
        res_sc = compute_viewport_fit(tw, th, canon_w, canon_h)[0] if self.logical else 1.0

        cx, cy = tw * 0.5, th * 0.5
        m = skia.Matrix()

        # 1. Translate to origin relative to focus point (logical units)
        m.postTranslate(-eff_x, -eff_y)

        # 2. Apply camera zoom combined with resolution viewport scale
        eff_scale = eff_zoom * res_sc
        m.postScale(eff_scale, eff_scale)

        # 3. Apply subtle roll rotation
        if abs(eff_roll) > 0.01:
            m.postRotate(eff_roll)

        # 4. Apply projective 2.5D pitch tilt (foreshortening + horizon convergence)
        eff_p = max(-75.0, min(75.0, float(eff_pitch)))
        if abs(eff_p) > 0.01:
            pitch_rad = math.radians(eff_p)
            cos_p = math.cos(pitch_rad)
            focal_px = max(600.0, 1.8 * max(tw, th))
            persp_y = -math.sin(pitch_rad) / focal_px
            proj_m = skia.Matrix.MakeAll(
                1.0, 0.0, 0.0,
                0.0, cos_p, 0.0,
                0.0, persp_y, 1.0,
            )
            m.postConcat(proj_m)

        # 5. Translate back to center of target canvas
        m.postTranslate(cx, cy)
        return m

    def apply(self, canvas: skia.Canvas, time_sec: Optional[float] = None):
        """Context manager to render a layer through this camera with automatic target sizing."""
        target_size = None
        is_canonical = (
            (abs(self.width - 1920.0) < 1e-3 and abs(self.height - 1080.0) < 1e-3)
            or (abs(self.width - 1080.0) < 1e-3 and abs(self.height - 1920.0) < 1e-3)
        )
        if self.logical and is_canonical and canvas.getTotalMatrix().isIdentity():
            surf = canvas.getSurface() if hasattr(canvas, "getSurface") else None
            if surf is not None:
                sw, sh = int(surf.width()), int(surf.height())
            else:
                sz = canvas.getBaseLayerSize() if hasattr(canvas, "getBaseLayerSize") else None
                sw = int(sz.width()) if sz is not None else 0
                sh = int(sz.height()) if sz is not None else 0
            if sw > 0 and sh > 0 and (sw != int(round(self.width)) or sh != int(round(self.height))):
                target_size = (float(sw), float(sh))
        return _CameraContext(canvas, self.get_matrix(time_sec, target_size=target_size))

    def transform(
        self,
        wx: float,
        wy: float,
        time_sec: Optional[float] = None,
        target_size: Optional[Tuple[float, float]] = None,
    ) -> Tuple[float, float]:
        """Project logical 2D desk coordinates ``(wx, wy)`` through the 2.5D matrix to canvas pixels."""
        m = self.get_matrix(time_sec, target_size=target_size)
        pt = m.mapXY(float(wx), float(wy))
        return (float(pt.x()), float(pt.y()))

    def inverse_transform(
        self,
        sx: float,
        sy: float,
        time_sec: Optional[float] = None,
        target_size: Optional[Tuple[float, float]] = None,
    ) -> Tuple[float, float]:
        """Unproject canvas pixel coordinates ``(sx, sy)`` back onto logical 2D desk coordinates."""
        m = self.get_matrix(time_sec, target_size=target_size)
        inv = skia.Matrix()
        if not m.invert(inv):
            return (float(self.x), float(self.y))
        pt = inv.mapXY(float(sx), float(sy))
        return (float(pt.x()), float(pt.y()))
