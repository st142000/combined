"""
engine/camera/drift.py
Procedural Handheld Camera Drift & Physical Camera Dynamics.

Simulates organic human operator presence, steadicam inertia, lens breathing,
and biomechanical micro-tremors using multi-octave Fractal Brownian Motion (fBm)
with quintic Hermite interpolation (C^2 continuous).
"""

import math
import random
from dataclasses import dataclass
from typing import Any, Dict, Optional, Tuple

__all__ = [
    "CameraDrift",
    "DRIFT_PRESETS",
    "DriftSample",
    "FractalBrownianNoise",
    "GradientNoise1D",
    "orbit_around_target",
    "resolve_camera_drift_sample",
]


@dataclass(frozen=True)
class DriftSample:
    """Instantaneous procedural camera drift offsets."""
    dx: float       # Horizontal translational drift (logical pixels)
    dy: float       # Vertical translational heave / breathing (logical pixels)
    dzoom: float    # Fractional lens breathing (e.g. +0.003 = +0.3% focal stretch)
    dpitch: float   # Vertical perspective pitch tilt wobble (degrees)
    droll: float    # Biomechanical wrist rotational wobble (degrees)

    def as_tuple(self) -> Tuple[float, float, float, float, float]:
        """Return drift components as a 5-tuple ``(dx, dy, dzoom, dpitch, droll)``."""
        return (self.dx, self.dy, self.dzoom, self.dpitch, self.droll)


class GradientNoise1D:
    """
    1D Gradient Noise with quintic Hermite interpolation (Ken Perlin's improved fade).
    Guarantees continuous first (C^1) and second (C^2) derivatives: zero velocity
    kicks and zero acceleration discontinuities.
    """
    __slots__ = ("perm", "grads")

    def __init__(self, seed: int = 1337):
        """Initialize instance state."""
        rng = random.Random(seed)
        p = list(range(256))
        rng.shuffle(p)
        self.perm = p + p
        # 16 unit gradient directions
        self.grads = [math.cos(i * math.pi / 8.0) for i in range(16)]

    def sample(self, t: float) -> float:
        """Samples continuous noise value in range approximately [-1.0, 1.0]."""
        xi = int(math.floor(t)) & 255
        xf = t - math.floor(t)
        # Quintic Hermite polynomial: 6t^5 - 15t^4 + 10t^3 (f'(0)=f'(1)=0, f''(0)=f''(1)=0)
        u = xf * xf * xf * (xf * (xf * 6.0 - 15.0) + 10.0)
        g0 = self.grads[self.perm[xi] & 15]
        g1 = self.grads[self.perm[xi + 1] & 15]
        v0 = g0 * xf
        v1 = g1 * (xf - 1.0)
        # Scaled by ~2.0 to normalize variance close to [-1, 1]
        return ((1.0 - u) * v0 + u * v1) * 2.12


class FractalBrownianNoise:
    """
    Multi-octave Fractal Brownian Motion (fBm) noise synthesizer.
    Combines primary low-frequency body sway with higher-frequency micro-tremors.
    Uses non-integer lacunarity (2.17) to eliminate periodic harmonic beating.
    """
    __slots__ = ("noise_layers", "octaves", "lacunarity", "persistence", "norm_factor")

    def __init__(
        self,
        seed: int = 42,
        octaves: int = 3,
        lacunarity: float = 2.17,
        persistence: float = 0.45,
    ):
        """Initialize instance state."""
        self.octaves = max(1, min(6, octaves))
        self.lacunarity = float(lacunarity)
        self.persistence = float(persistence)
        self.noise_layers = [GradientNoise1D(seed=seed + i * 389) for i in range(self.octaves)]

        # Precompute normalization sum: sum_{k=0}^{octaves-1} persistence^k
        weight_sum = sum(self.persistence ** k for k in range(self.octaves))
        self.norm_factor = 1.0 / weight_sum if weight_sum > 1e-6 else 1.0

    def sample(self, t: float) -> float:
        """Samples normalized multi-octave fBm noise at time t (seconds)."""
        total = 0.0
        cur_freq = 1.0
        cur_amp = 1.0
        for layer in self.noise_layers:
            total += layer.sample(t * cur_freq) * cur_amp
            cur_freq *= self.lacunarity
            cur_amp *= self.persistence
        return total * self.norm_factor


# ─────────────────────────────────────────────────────────────────────────────
# CURATED CINEMATIC DRIFT PRESETS
# ─────────────────────────────────────────────────────────────────────────────

DRIFT_PRESETS: Dict[str, Dict[str, Any]] = {
    # Vox / High-end visual journalism investigative desk (subtle breathing)
    "subtle": {
        "amplitude": 3.0,          # ±3.0 logical pixels lateral drift
        "frequency": 0.28,         # 0.28 Hz organic respiration cycle
        "roll_amplitude": 0.16,    # ±0.16 degrees wrist tilt
        "pitch_amplitude": 0.10,   # ±0.10 degrees vertical tilt
        "zoom_amplitude": 0.0025,  # ±0.25% focal length breathing
        "octaves": 3,
    },
    # Cinema Verité / Run-and-Gun documentary shoulder rig
    "handheld": {
        "amplitude": 7.5,          # ±7.5 logical pixels
        "frequency": 0.42,         # 0.42 Hz faster human muscle sway
        "roll_amplitude": 0.45,    # ±0.45 degrees
        "pitch_amplitude": 0.30,   # ±0.30 degrees
        "zoom_amplitude": 0.006,   # ±0.60%
        "octaves": 4,
    },
    # Apple Keynote / Precision Steadicam motorized floating head
    "cinematic": {
        "amplitude": 1.5,          # ±1.5 logical pixels
        "frequency": 0.18,         # 0.18 Hz ultra-slow graceful drift
        "roll_amplitude": 0.07,    # ±0.07 degrees
        "pitch_amplitude": 0.05,   # ±0.05 degrees
        "zoom_amplitude": 0.0012,  # ±0.12%
        "octaves": 2,
    },
    # Wide sweeping aerial drone / helicopter drift
    "drone": {
        "amplitude": 12.0,         # ±12.0 logical pixels
        "frequency": 0.14,         # 0.14 Hz slow atmospheric wind drift
        "roll_amplitude": 0.35,    # ±0.35 degrees
        "pitch_amplitude": 0.22,   # ±0.22 degrees
        "zoom_amplitude": 0.010,   # ±1.0%
        "octaves": 3,
    },
    # Micro-wobble for tactile paper / investigative evidence closeups
    "wobble": {
        "amplitude": 4.5,
        "frequency": 0.36,
        "roll_amplitude": 0.28,
        "pitch_amplitude": 0.18,
        "zoom_amplitude": 0.004,
        "octaves": 3,
    },
}


class CameraDrift:
    """
    Procedural Handheld Camera Drift Controller.

    Synthesizes naturalistic 5-DOF camera motion:
    - X/Y translational drift (breathing body sway)
    - Z/Zoom focal breathing (optical lens respiration)
    - Roll (biomechanical wrist rotational compensation)
    - Pitch (torso breathing tilt)

    Also features velocity-dependent motion damping: when camera moves at high speed,
    drift is seamlessly suppressed so it doesn't fight deliberate animated camera moves,
    and gently breathes back in when camera settles.
    """

    def __init__(
        self,
        preset: str = "subtle",
        amplitude: float = 1.0,
        frequency: float = 1.0,
        roll_scale: float = 1.0,
        pitch_scale: float = 1.0,
        zoom_scale: float = 1.0,
        seed: int = 42,
        octaves: Optional[int] = None,
        pause_gain: float = 0.75,
        orbit_yaw_deg: float = 0.0,
        orbit_pitch_deg: float = 0.0,
        orbit_frequency: float = 0.085,
    ):
        """Initialize instance state."""
        key = str(preset).lower()
        if key not in DRIFT_PRESETS:
            raise ValueError(
                f"Unknown camera drift preset {preset!r}. Expected one of: {sorted(DRIFT_PRESETS.keys())}"
            )
        base_cfg = DRIFT_PRESETS[key]

        self.amplitude = float(base_cfg["amplitude"] * amplitude)
        self.frequency = float(base_cfg["frequency"] * frequency)
        self.roll_amplitude = float(base_cfg["roll_amplitude"] * roll_scale)
        self.pitch_amplitude = float(base_cfg["pitch_amplitude"] * pitch_scale)
        self.zoom_amplitude = float(base_cfg["zoom_amplitude"] * zoom_scale)
        self.pause_gain = max(0.0, float(pause_gain))
        self.orbit_yaw_deg = float(orbit_yaw_deg)
        self.orbit_pitch_deg = float(orbit_pitch_deg)
        self.orbit_frequency = max(0.005, float(orbit_frequency))
        eff_octaves = octaves if octaves is not None else base_cfg["octaves"]

        # 5 decorrelated noise synthesizers with distinct prime phase seeds
        self._noise_x = FractalBrownianNoise(seed=seed + 101, octaves=eff_octaves)
        self._noise_y = FractalBrownianNoise(seed=seed + 313, octaves=eff_octaves)
        self._noise_z = FractalBrownianNoise(seed=seed + 577, octaves=eff_octaves)
        self._noise_p = FractalBrownianNoise(seed=seed + 769, octaves=eff_octaves)
        self._noise_r = FractalBrownianNoise(seed=seed + 941, octaves=eff_octaves)

        # Dynamic motion velocity damping
        self.velocity_damping: bool = True
        self.damping_threshold: float = 180.0  # px/sec velocity where drift begins attenuating
        self.damping_cutoff: float = 750.0     # px/sec velocity where drift is 100% suppressed

    def _damping_factor(self, camera_velocity: float) -> float:
        """Smooth cubic Hermite velocity attenuation so drift never fights active moves."""
        if self.velocity_damping and camera_velocity > self.damping_threshold:
            v_norm = (camera_velocity - self.damping_threshold) / max(1.0, self.damping_cutoff - self.damping_threshold)
            v_norm = max(0.0, min(1.0, v_norm))
            return 1.0 - (v_norm * v_norm * (3.0 - 2.0 * v_norm))
        return 1.0

    def sample(
        self,
        time_sec: float,
        camera_velocity: float = 0.0,
        pause_boost: float = 0.0,
    ) -> DriftSample:
        """
        Samples the 5-DOF camera drift offsets at the specified time in seconds.
        ``pause_boost`` in [0, 1] gently expands breathing amplitude during narrator silence gaps.
        """
        t = float(time_sec) * self.frequency
        boost = 1.0 + self.pause_gain * max(0.0, min(1.0, float(pause_boost)))
        factor = self._damping_factor(camera_velocity) * boost

        # Sample decorrelated channels
        raw_x = self._noise_x.sample(t)
        raw_y = self._noise_y.sample(t * 1.11 + 4.18)
        raw_z = self._noise_z.sample(t * 0.73 + 8.92)
        raw_p = self._noise_p.sample(t * 0.94 + 1.63)
        # Correlate roll slightly with lateral motion raw_x (natural wrist counter-tilt)
        raw_r = self._noise_r.sample(t * 1.05 + 6.47) * 0.70 + raw_x * 0.30

        return DriftSample(
            dx=raw_x * self.amplitude * factor,
            dy=raw_y * self.amplitude * factor,
            dzoom=raw_z * self.zoom_amplitude * factor,
            dpitch=raw_p * self.pitch_amplitude * factor,
            droll=raw_r * self.roll_amplitude * factor,
        )

    def sample_orbit(
        self,
        time_sec: float,
        pause_boost: float = 0.0,
        camera_velocity: float = 0.0,
    ) -> Tuple[float, float]:
        """Samples slow ambient orbital drift ``(dyaw_deg, dpitch_deg)`` around a 3D focus point."""
        if abs(self.orbit_yaw_deg) < 1e-6 and abs(self.orbit_pitch_deg) < 1e-6:
            return (0.0, 0.0)
        boost = 1.0 + self.pause_gain * max(0.0, min(1.0, float(pause_boost)))
        factor = self._damping_factor(camera_velocity) * boost
        ph = float(time_sec) * self.orbit_frequency * (2.0 * math.pi)
        dyaw = (math.sin(ph) * 0.72 + self._noise_x.sample(time_sec * self.orbit_frequency) * 0.28) * self.orbit_yaw_deg * factor
        dpitch = (math.sin(ph * 0.67 + 1.1) * 0.68 + self._noise_p.sample(time_sec * self.orbit_frequency + 2.3) * 0.32) * self.orbit_pitch_deg * factor
        return (dyaw, dpitch)


def resolve_camera_drift_sample(
    camera: Any,
    time_sec: float,
    camera_velocity: float = 0.0,
) -> Tuple[DriftSample, Tuple[float, float]]:
    """Shared camera helper resolving timeline pause envelope -> 5-DOF drift + ambient orbit."""
    drift: Optional[CameraDrift] = getattr(camera, "drift", None)
    if drift is None:
        return DriftSample(0.0, 0.0, 0.0, 0.0, 0.0), (0.0, 0.0)
    pause_boost = float(getattr(camera, "pause_boost", 0.0) or 0.0)
    tl = getattr(camera, "drift_timeline", None)
    if tl is not None and hasattr(tl, "silence_gap_envelope"):
        fps = float(getattr(tl, "fps", 30) or 30)
        pause_boost = max(pause_boost, float(tl.silence_gap_envelope(float(time_sec) * fps)))
    sample = drift.sample(time_sec, camera_velocity=camera_velocity, pause_boost=pause_boost)
    orbit = drift.sample_orbit(time_sec, pause_boost=pause_boost, camera_velocity=camera_velocity)
    return sample, orbit


def orbit_around_target(
    pos: Any,
    look_at: Any,
    d_yaw_deg: float,
    d_pitch_deg: float,
) -> list:
    """Applies spherical yaw/pitch ambient orbit deltas around ``look_at``."""
    if abs(d_yaw_deg) < 1e-6 and abs(d_pitch_deg) < 1e-6:
        return [float(pos[0]), float(pos[1]), float(pos[2])]
    lx, ly, lz = float(look_at[0]), float(look_at[1]), float(look_at[2])
    dx, dy, dz = float(pos[0]) - lx, float(pos[1]) - ly, float(pos[2]) - lz
    radius = math.sqrt(dx * dx + dy * dy + dz * dz)
    if radius < 1e-6:
        return [float(pos[0]), float(pos[1]), float(pos[2])]
    yaw = math.atan2(dx, dz) + math.radians(d_yaw_deg)
    sin_p = max(-1.0, min(1.0, dy / radius))
    pitch = max(-math.pi * 0.5 + 0.05, min(math.pi * 0.5 - 0.05, math.asin(sin_p) + math.radians(d_pitch_deg)))
    return [
        lx + radius * math.cos(pitch) * math.sin(yaw),
        ly + radius * math.sin(pitch),
        lz + radius * math.cos(pitch) * math.cos(yaw),
    ]
