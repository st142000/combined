"""
engine/assets/sfx/__init__.py
Curated multi-variant procedural SFX sample library (Phase 4 — Sound Director).

Generates and indexes 5 subtle pitch/timbre variants (v1.wav .. v5.wav) for each
broadcast SFX cue so repeated UI/card animations never sound mechanical:
  - card_pop     : soft felt thud / paper reveal
  - ui_click     : mechanical key / tactile tap
  - whoosh_soft  : silky bandpass air brush
  - logo_land    : low sub-impact + warm harmonic fifth sustain
  - counter_tick : subtle typewriter/clock tick
  - data_reveal  : crystalline triad chime
"""

from __future__ import annotations

import os
import wave
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np

__all__ = [
    "SFX_ROOT",
    "CUE_NAMES",
    "ensure_sfx_library",
    "list_cue_variants",
]

SFX_ROOT = Path(__file__).resolve().parent
SAMPLE_RATE = 44100

CUE_NAMES: Tuple[str, ...] = (
    "card_pop",
    "ui_click",
    "whoosh_soft",
    "logo_land",
    "counter_tick",
    "data_reveal",
)


def _write_wav(path: Path, samples: np.ndarray, sample_rate: int = SAMPLE_RATE) -> None:
    """Writes normalized mono/stereo float32 audio [-1, 1] cleanly as 16-bit PCM WAV."""
    path.parent.mkdir(parents=True, exist_ok=True)
    arr = np.asarray(samples, dtype=np.float32)
    # Remove any residual DC offset
    arr = arr - np.mean(arr, axis=0, keepdims=True)
    # De-click micro-fade (2 ms head & 4 ms tail)
    fade_in = min(len(arr) // 4, int(0.002 * sample_rate))
    fade_out = min(len(arr) // 3, int(0.004 * sample_rate))
    if fade_in > 1:
        ramp = np.linspace(0.0, 1.0, fade_in, dtype=np.float32)
        arr[:fade_in] *= ramp[:, None] if arr.ndim == 2 else ramp
    if fade_out > 1:
        ramp = np.linspace(1.0, 0.0, fade_out, dtype=np.float32)
        arr[-fade_out:] *= ramp[:, None] if arr.ndim == 2 else ramp

    peak = float(np.max(np.abs(arr))) if len(arr) else 0.0
    if peak > 1e-6:
        arr = arr * (0.65 / peak)  # -3.7 dBFS clean headroom

    pcm = np.clip(arr * 32767.0, -32767.0, 32767.0).astype("<i2")
    n_channels = 2 if arr.ndim == 2 and arr.shape[1] == 2 else 1
    tmp_path = path.with_name(f"{path.stem}.{os.getpid()}.tmp")
    try:
        with wave.open(str(tmp_path), "wb") as wf:
            wf.setnchannels(n_channels)
            wf.setsampwidth(2)
            wf.setframerate(sample_rate)
            wf.writeframes(pcm.tobytes())
        os.replace(tmp_path, path)
    except Exception:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
        raise


def _synth_card_pop(variant_idx: int) -> np.ndarray:
    """Soft felt thud + airy paper transient (95ms)."""
    dur = 0.095
    t = np.linspace(0.0, dur, int(dur * SAMPLE_RATE), endpoint=False, dtype=np.float32)
    pitch_scale = 1.0 + (variant_idx - 2) * 0.045
    rng = np.random.default_rng(100 + variant_idx)

    # Smooth downward pitch sweep from ~185 Hz -> 68 Hz
    f_t = (185.0 * pitch_scale) * np.exp(-t * 28.0) + 65.0
    phase = 2.0 * np.pi * np.cumsum(f_t) / SAMPLE_RATE
    body = np.sin(phase) * np.exp(-t * 36.0)

    # Soft filtered paper puff
    noise = rng.normal(0.0, 1.0, len(t)).astype(np.float32)
    # One-pole smoothing (~900 Hz lowpass)
    alpha = 0.14
    smooth = np.empty_like(noise)
    acc = 0.0
    for i, x in enumerate(noise):
        acc += alpha * (float(x) - acc)
        smooth[i] = acc
    puff = smooth * np.exp(-t * 75.0) * 0.45
    return (body * 0.85 + puff).astype(np.float32)


def _synth_ui_click(variant_idx: int) -> np.ndarray:
    """Crisp mechanical key / tactile tap (32ms)."""
    dur = 0.032
    t = np.linspace(0.0, dur, int(dur * SAMPLE_RATE), endpoint=False, dtype=np.float32)
    pitch_scale = 1.0 + (variant_idx - 2) * 0.055
    rng = np.random.default_rng(200 + variant_idx)

    tone_hi = np.sin(2.0 * np.pi * (2150.0 * pitch_scale) * t) * np.exp(-t * 220.0)
    tone_lo = np.sin(2.0 * np.pi * (820.0 * pitch_scale) * t) * np.exp(-t * 140.0)
    click_noise = rng.normal(0.0, 1.0, len(t)).astype(np.float32) * np.exp(-t * 340.0)
    return (tone_hi * 0.45 + tone_lo * 0.55 + click_noise * 0.25).astype(np.float32)


def _synth_whoosh_soft(variant_idx: int) -> np.ndarray:
    """Silky bandpass-swept air brush transition (380ms, stereo)."""
    dur = 0.38
    n = int(dur * SAMPLE_RATE)
    t = np.linspace(0.0, dur, n, endpoint=False, dtype=np.float32)
    rng = np.random.default_rng(300 + variant_idx)

    # Raised cosine bell envelope peaking slightly before midpoint
    peak_pos = 0.42 + (variant_idx - 2) * 0.03
    norm = np.where(t / dur < peak_pos, (t / dur) / peak_pos, 1.0 - ((t / dur) - peak_pos) / (1.0 - peak_pos))
    env = (np.sin(np.clip(norm, 0.0, 1.0) * np.pi * 0.5)) ** 2.2

    # Warm dual-filtered noise + subtle harmonic air sweep
    raw_l = rng.normal(0.0, 1.0, n).astype(np.float32)
    raw_r = rng.normal(0.0, 1.0, n).astype(np.float32)
    out = np.zeros((n, 2), dtype=np.float32)
    f_center = 320.0 + 1100.0 * env * (1.0 + (variant_idx - 2) * 0.05)

    for ch, raw in enumerate((raw_l, raw_r)):
        lp = 0.0
        hp_prev_in = 0.0
        hp = 0.0
        for i in range(n):
            a_lp = min(0.45, max(0.04, float(f_center[i]) / (SAMPLE_RATE * 0.35)))
            lp += a_lp * (float(raw[i]) - lp)
            hp = 0.94 * (hp + lp - hp_prev_in)
            hp_prev_in = lp
            out[i, ch] = hp * float(env[i])
    return out


def _synth_logo_land(variant_idx: int) -> np.ndarray:
    """Deep resonant impact + warm fifth chord sustain (680ms)."""
    dur = 0.68
    t = np.linspace(0.0, dur, int(dur * SAMPLE_RATE), endpoint=False, dtype=np.float32)
    root = 58.0 * (1.0 + (variant_idx - 2) * 0.03)

    # Sub thud pitch drop
    f_sub = root * 2.2 * np.exp(-t * 18.0) + root
    sub = np.sin(2.0 * np.pi * np.cumsum(f_sub) / SAMPLE_RATE) * np.exp(-t * 5.2)

    # Warm fifth & octave bloom
    fifth = np.sin(2.0 * np.pi * (root * 1.5) * t) * (1.0 - np.exp(-t * 30.0)) * np.exp(-t * 4.5)
    octave = np.sin(2.0 * np.pi * (root * 2.0) * t) * (1.0 - np.exp(-t * 25.0)) * np.exp(-t * 6.0)
    return (sub * 0.72 + fifth * 0.30 + octave * 0.18).astype(np.float32)


def _synth_counter_tick(variant_idx: int) -> np.ndarray:
    """Delicate low-fatigue micro-tick for animated counters (16ms)."""
    dur = 0.016
    t = np.linspace(0.0, dur, int(dur * SAMPLE_RATE), endpoint=False, dtype=np.float32)
    freq = 3100.0 * (1.0 + (variant_idx - 2) * 0.06)
    tick = np.sin(2.0 * np.pi * freq * t) * np.exp(-t * 320.0)
    sub = np.sin(2.0 * np.pi * (freq * 0.38) * t) * np.exp(-t * 240.0)
    return (tick * 0.6 + sub * 0.4).astype(np.float32)


def _synth_data_reveal(variant_idx: int) -> np.ndarray:
    """Subtle crystalline bell triad chime (480ms, stereo)."""
    dur = 0.48
    t = np.linspace(0.0, dur, int(dur * SAMPLE_RATE), endpoint=False, dtype=np.float32)
    roots = (523.25, 587.33, 659.25, 493.88, 554.37)  # C5, D5, E5, B4, C#5
    base = roots[variant_idx % len(roots)]
    ratios = (1.0, 1.5, 2.0, 2.25)  # root, fifth, octave, ninth
    gains = (0.50, 0.28, 0.16, 0.10)

    attack = 1.0 - np.exp(-t * 160.0)
    mono = np.zeros_like(t)
    for r, g in zip(ratios, gains):
        mono += np.sin(2.0 * np.pi * (base * r) * t) * np.exp(-t * (6.2 + r * 1.4)) * g * attack

    # Gentle stereo spread via 4ms Haas offset
    delay = int(0.004 * SAMPLE_RATE)
    left = mono
    right = np.roll(mono, delay)
    right[:delay] = 0.0
    return np.stack([left, right], axis=1).astype(np.float32)


_SYNTH_BUILDERS = {
    "card_pop": _synth_card_pop,
    "ui_click": _synth_ui_click,
    "whoosh_soft": _synth_whoosh_soft,
    "logo_land": _synth_logo_land,
    "counter_tick": _synth_counter_tick,
    "data_reveal": _synth_data_reveal,
}


def ensure_sfx_library(force: bool = False) -> Dict[str, List[Path]]:
    """
    Ensures all 6 curated cue folders contain 5 variants (v1.wav .. v5.wav).
    Generates missing WAV files on demand and returns a cue -> paths index.
    """
    index: Dict[str, List[Path]] = {}
    for cue in CUE_NAMES:
        builder = _SYNTH_BUILDERS[cue]
        cue_dir = SFX_ROOT / cue
        cue_dir.mkdir(parents=True, exist_ok=True)
        paths: List[Path] = []
        for idx in range(5):
            wav_path = cue_dir / f"v{idx + 1}.wav"
            if force or not wav_path.exists():
                _write_wav(wav_path, builder(idx))
            paths.append(wav_path)
        index[cue] = paths
    return index


def list_cue_variants(cue_name: str) -> List[Path]:
    """Returns sorted variant WAV paths for a cue name (generating library if missing)."""
    cue_dir = SFX_ROOT / cue_name
    if cue_name in _SYNTH_BUILDERS and (not cue_dir.exists() or not any(cue_dir.glob("*.wav"))):
        ensure_sfx_library()
    return sorted(cue_dir.glob("*.wav")) if cue_dir.exists() else []
