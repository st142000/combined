"""Configuration dataclass and preset factories for cinematic post-processing."""

from dataclasses import dataclass
from typing import Tuple

__all__ = ["PostProcessingConfig"]


@dataclass
class PostProcessingConfig:
    """Configuration parameters for the cinematic post-processing pipeline."""

    enabled: bool = True

    # ── Bloom & Glow ──
    bloom: bool = True
    bloom_intensity: float = 0.65
    bloom_threshold: float = 0.55
    bloom_knee: float = 0.5
    bloom_radius: float = 1.4
    bloom_spread: float = 0.72
    bloom_saturation: float = 1.08
    selective_bloom: bool = False
    halation: float = 0.08

    # ── Optical Distortion ──
    chromatic_aberration: float = 0.0022

    # ── Vignette ──
    vignette: bool = True
    vignette_intensity: float = 0.32
    vignette_roundness: float = 1.0

    # ── Color Grading & Tone Mapping ──
    exposure: float = 1.0
    contrast: float = 1.05
    saturation: float = 1.10
    aces_tone_mapping: bool = True
    aces_white_preserve: bool = True

    # ── Film Grain & Dithering ──
    film_grain: float = 0.012

    # ── Depth of Field & Bokeh Blur ──
    dof: bool = False
    dof_focus_depth: float = 0.55
    dof_focal_range: float = 0.22
    dof_max_blur: float = 14.0
    dof_angle_deg: float = 0.0
    dof_bokeh_boost: float = 1.4
    dof_aperture_blades: int = 6

    # ── Fast Directional / Radial Velocity Blur ──
    directional_blur: float = 0.0
    directional_blur_angle: float = 0.0
    radial_blur: float = 0.0
    radial_blur_center: Tuple[float, float] = (0.5, 0.5)
    motion_blur_samples: int = 12

    # ── Live Before-vs-After Split Wipe ──
    split_wipe: bool = False
    split_wipe_pos: float = 0.5

    @classmethod
    def cinematic(cls) -> "PostProcessingConfig":
        """Balanced preset: multi-mip bloom, warm halation, light aberration, white-preserving ACES, and soft vignette."""
        return cls(
            enabled=True,
            bloom=True, bloom_intensity=0.60, bloom_threshold=0.62, bloom_knee=0.5,
            bloom_radius=1.4, bloom_spread=0.72, bloom_saturation=1.08, halation=0.08,
            chromatic_aberration=0.0020,
            vignette=True, vignette_intensity=0.28, vignette_roundness=1.0,
            exposure=1.0, contrast=1.05, saturation=1.08,
            aces_tone_mapping=True, aces_white_preserve=True,
            film_grain=0.012,
        )

    @classmethod
    def cyberpunk(cls) -> "PostProcessingConfig":
        """High-energy preset: intense neon bloom, noticeable chromatic aberration, deep vignette, vivid colors."""
        return cls(
            enabled=True,
            bloom=True, bloom_intensity=1.15, bloom_threshold=0.45, bloom_knee=0.6,
            bloom_radius=1.8, bloom_spread=0.82, bloom_saturation=1.22, halation=0.12,
            chromatic_aberration=0.0045,
            vignette=True, vignette_intensity=0.42, vignette_roundness=0.9,
            exposure=1.05, contrast=1.12, saturation=1.28,
            aces_tone_mapping=True, aces_white_preserve=True,
            film_grain=0.016,
        )

    @classmethod
    def subtle(cls) -> "PostProcessingConfig":
        """Minimalist preset: soft glow on bright math formulas and rays, zero aberration, ultra-clean."""
        return cls(
            enabled=True,
            bloom=True, bloom_intensity=0.35, bloom_threshold=0.70, bloom_knee=0.4,
            bloom_radius=1.2, bloom_spread=0.62, bloom_saturation=1.04, halation=0.0,
            chromatic_aberration=0.0,
            vignette=True, vignette_intensity=0.15, vignette_roundness=1.0,
            exposure=1.0, contrast=1.02, saturation=1.04,
            aces_tone_mapping=True, aces_white_preserve=True,
            film_grain=0.006,
        )

    @classmethod
    def editorial(cls) -> "PostProcessingConfig":
        """Strict hierarchy preset: selective/high-threshold bloom, zero aberration, fine 35mm grain."""
        return cls(
            enabled=True,
            bloom=True, bloom_intensity=0.55, bloom_threshold=0.82, bloom_knee=0.35,
            bloom_radius=1.35, bloom_spread=0.70, bloom_saturation=1.12,
            selective_bloom=True, halation=0.06,
            chromatic_aberration=0.0,
            vignette=True, vignette_intensity=0.22, vignette_roundness=1.0,
            exposure=1.0, contrast=1.04, saturation=1.05,
            aces_tone_mapping=True, aces_white_preserve=True,
            film_grain=0.010,
        )

    @classmethod
    def disabled(cls) -> "PostProcessingConfig":
        """Pass-through preset: all post-processing effects disabled."""
        return cls(enabled=False)
