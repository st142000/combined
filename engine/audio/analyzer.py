"""
engine/audio/analyzer.py
Audio Analysis & Procedural Signal Synthesis Subsystem.

Provides frame-synchronized RMS amplitude, waveform slices, and FFT spectral
analysis from audio files (.wav), or synthesizes authentic human speech
voiceprints procedurally for visual-first documentary journalism.
"""

import os
import math
import wave
from typing import Optional
import numpy as np

__all__ = ["AudioAnalyzer", "ProceduralVoiceSignal"]


class ProceduralVoiceSignal:
    """
    Synthesizes authentic human speech cadence, syllabic envelopes,
    and vocal formant spectra procedurally without requiring external audio files.
    """
    __slots__ = ("seed",)

    def __init__(self, seed: int = 42):
        """Initialize instance state."""
        self.seed = int(seed)

    def sample_rms(self, time_sec: float) -> float:
        """Computes speech RMS amplitude [0.0 - 1.0] with natural pauses and cadence."""
        t = float(time_sec)
        # Sentence / conversational phrase pause envelope (0.2 - 0.4 Hz)
        phrase = max(0.0, math.sin(t * 1.15 + self.seed * 0.1)) * max(0.0, math.sin(t * 0.38 + 1.2))
        if phrase < 0.02:
            return 0.015

        # Syllabic bursts (3.2 - 4.5 syllables per second)
        syllables = (math.sin(t * 24.0) * 0.5 + 0.5) ** 1.8
        # Consonant micro-bursts and fricatives
        fricative = math.sin(t * 92.0 + math.sin(t * 18.0)) * 0.18

        raw_amp = phrase * (syllables * 0.75 + 0.25) + fricative * phrase
        return max(0.01, min(1.0, raw_amp))

    def sample_spectrum(self, time_sec: float, num_bands: int = 32) -> np.ndarray:
        """Computes frequency band intensities [0.0 - 1.0] across logarithmic spectrum."""
        t = float(time_sec)
        rms = self.sample_rms(t)
        bands = np.zeros(num_bands, dtype=np.float32)

        if rms <= 0.02:
            # Low noise floor
            for i in range(num_bands):
                bands[i] = 0.03 + 0.02 * math.sin(t * 8.0 + i * 1.7)
            return bands

        # Realistic vocal formants:
        # F1: ~400-800 Hz (vowel body, bins ~0.15)
        # F2: ~1500-2400 Hz (clarity/consonants, bins ~0.42)
        # High-frequency tape/chatter roll-off
        for i in range(num_bands):
            freq_norm = float(i) / float(max(1, num_bands - 1))
            f1 = math.exp(-((freq_norm - 0.16) ** 2) / 0.018)
            f2 = math.exp(-((freq_norm - 0.44) ** 2) / 0.028)
            jitter = math.sin(t * 35.0 + i * 3.1) * 0.12
            val = (f1 * 0.95 + f2 * 0.65 + jitter) * rms
            bands[i] = max(0.04, min(1.0, val))

        return bands

    def sample_waveform_slice(
        self,
        time_sec: float,
        num_samples: int = 128,
        window_sec: float = 0.05,
    ) -> np.ndarray:
        """Generates localized audio waveform samples [-1.0, 1.0] for oscilloscope trace."""
        t_center = float(time_sec)
        rms = self.sample_rms(t_center)
        samples = np.zeros(num_samples, dtype=np.float32)

        if rms <= 0.02:
            # Subtle low-level tape hiss
            for i in range(num_samples):
                samples[i] = 0.03 * math.sin(t_center * 50.0 + i * 12.3)
            return samples

        # Harmonic superposition: fundamental (160 Hz) + 2nd (320 Hz) + 3rd (480 Hz)
        dt = window_sec / float(max(1, num_samples - 1))
        t_start = t_center - window_sec * 0.5
        for i in range(num_samples):
            t_curr = t_start + i * dt
            w1 = math.sin(t_curr * 160.0 * 2.0 * math.pi) * 0.55
            w2 = math.sin(t_curr * 320.0 * 2.0 * math.pi + 0.8) * 0.28
            w3 = math.sin(t_curr * 480.0 * 2.0 * math.pi + 1.6) * 0.17
            samples[i] = (w1 + w2 + w3) * rms

        return samples


class AudioAnalyzer:
    """
    Frame-accurate audio analyzer for forensic waveforms and spectrum visualizers.
    Reads PCM .wav files or falls back seamlessly to procedural voice synthesis.
    """

    def __init__(
        self,
        audio_path: Optional[str] = None,
        fps: int = 30,
        sample_rate: int = 44100,
        idle_floor: float = 0.05,
    ):
        """Initialize instance state."""
        self.fps = max(1, int(fps))
        self.sample_rate = sample_rate
        self.audio_path = audio_path
        self.duration_sec = 60.0
        self.samples: Optional[np.ndarray] = None
        self._procedural = ProceduralVoiceSignal(seed=1337)
        self._loaded_file = False
        self.idle_floor = max(0.0, float(idle_floor))

        if audio_path and os.path.exists(audio_path):
            self._load_wav(audio_path)

    def _load_wav(self, path: str):
        """Loads PCM audio from .wav file into float32 array normalized to [-1.0, 1.0]."""
        try:
            with wave.open(path, "rb") as wf:
                n_channels = wf.getnchannels()
                sampwidth = wf.getsampwidth()
                framerate = wf.getframerate()
                n_frames = wf.getnframes()
                raw_bytes = wf.readframes(n_frames)

            if framerate <= 0 or n_channels <= 0:
                return
            self.sample_rate = framerate
            self.duration_sec = float(n_frames) / float(framerate)

            # Convert to numpy array based on sample width
            if sampwidth == 1:
                data = np.frombuffer(raw_bytes, dtype=np.uint8).astype(np.float32) - 128.0
                data /= 128.0
            elif sampwidth == 2:
                data = np.frombuffer(raw_bytes, dtype=np.int16).astype(np.float32)
                data /= 32768.0
            elif sampwidth == 4:
                data = np.frombuffer(raw_bytes, dtype=np.int32).astype(np.float32)
                data /= 2147483648.0
            else:
                return

            if n_channels > 1:
                # Average multi-channel down to mono
                data = data.reshape(-1, n_channels).mean(axis=1)

            self.samples = data
            self._loaded_file = True
        except (wave.Error, OSError, ValueError, EOFError):
            # Graceful fallback to procedural signal
            self.samples = None
            self._loaded_file = False

    def sample_idle_pulse(self, time_sec: float, floor: Optional[float] = None) -> float:
        """Returns subtle deterministic breathing amplitude during silence gaps so indicators stay alive."""
        fl = self.idle_floor if floor is None else max(0.0, float(floor))
        if fl <= 1e-6:
            return 0.0
        t = float(time_sec)
        breath = 0.5 + 0.5 * math.sin(t * 2.1)
        shimmer = 0.5 + 0.5 * math.sin(t * 7.3 + 0.9)
        return fl * (0.55 + 0.30 * breath + 0.15 * shimmer)

    def get_rms(self, time_sec: float, idle_floor: Optional[float] = None) -> float:
        """Returns RMS audio amplitude in range [0.0 - 1.0] with subtle living idle floor."""
        fl = self.idle_floor if idle_floor is None else max(0.0, float(idle_floor))
        if not self._loaded_file or self.samples is None:
            raw_rms = self._procedural.sample_rms(time_sec)
            return max(raw_rms, self.sample_idle_pulse(time_sec, floor=fl))

        idx = int(time_sec * self.sample_rate)
        half_win = int(self.sample_rate / (self.fps * 2))
        i0 = max(0, idx - half_win)
        i1 = min(len(self.samples), idx + half_win)
        if i1 <= i0:
            return self.sample_idle_pulse(time_sec, floor=fl)

        chunk = self.samples[i0:i1]
        rms = max(0.0, min(1.0, float(np.sqrt(np.mean(chunk * chunk))) * 2.2))
        if fl > 1e-6 and rms < fl * 1.4:
            return max(rms, self.sample_idle_pulse(time_sec, floor=fl))
        return rms

    def get_vocal_stress(self, time_sec: float, window_sec: float = 0.24) -> float:
        """Returns normalized [0.0, 1.0] vocal stress emphasis comparing local RMS vs rolling baseline."""
        cur = self.get_rms(time_sec, idle_floor=0.0)
        dt = max(0.04, float(window_sec) * 0.5)
        avg = (self.get_rms(max(0.0, time_sec - dt), idle_floor=0.0) + self.get_rms(time_sec + dt, idle_floor=0.0)) * 0.5
        surge = max(0.0, cur - avg * 0.72)
        return max(0.0, min(1.0, cur * 0.55 + surge * 1.65))

    def get_spectrum(self, time_sec: float, num_bands: int = 32, idle_floor: Optional[float] = None) -> np.ndarray:
        """Computes FFT frequency band amplitudes in range [0.0 - 1.0] with organic idle floor."""
        num_bands = max(1, int(num_bands))
        fl = self.idle_floor if idle_floor is None else max(0.0, float(idle_floor))
        if not self._loaded_file or self.samples is None or float(time_sec) < 0.0:
            if self._loaded_file and float(time_sec) < 0.0:
                if fl > 1e-6:
                    t = float(time_sec)
                    bands = np.array(
                        [fl * (0.65 + 0.35 * math.sin(t * 2.8 + b * 0.45)) for b in range(num_bands)],
                        dtype=np.float32,
                    )
                    return np.clip(bands, 0.02, 1.0)
                return np.full(num_bands, 0.04, dtype=np.float32)
            bands = self._procedural.sample_spectrum(time_sec, num_bands=num_bands)
            if fl > 1e-6:
                t = float(time_sec)
                for i in range(num_bands):
                    ripple = fl * (0.65 + 0.35 * math.sin(t * 2.8 + i * 0.45))
                    if bands[i] < ripple:
                        bands[i] = ripple
            return bands

        fft_size = 1024
        idx = int(time_sec * self.sample_rate)
        i0 = max(0, idx - fft_size // 2)
        i1 = i0 + fft_size

        if i1 > len(self.samples):
            chunk = np.zeros(fft_size, dtype=np.float32)
            avail = max(0, len(self.samples) - i0)
            if avail > 0:
                chunk[:avail] = self.samples[i0:i0 + avail]
        else:
            chunk = self.samples[i0:i1]

        window = np.hanning(len(chunk))
        spectrum = np.abs(np.fft.rfft(chunk * window))
        freq_bins = len(spectrum)

        bands = np.zeros(num_bands, dtype=np.float32)
        edges = np.logspace(np.log10(1), np.log10(freq_bins), num_bands + 1)

        for b in range(num_bands):
            b0 = min(freq_bins - 1, int(edges[b]))
            b1 = min(freq_bins, max(b0 + 1, int(edges[b + 1])))
            bands[b] = float(np.mean(spectrum[b0:b1]))

        max_val = float(np.max(bands)) if len(bands) > 0 else 0.0
        if max_val > 1e-5:
            bands = np.log1p(bands / max_val * 9.0) / math.log(10.0)
        elif fl > 1e-6:
            t = float(time_sec)
            bands = np.array(
                [fl * (0.65 + 0.35 * math.sin(t * 2.8 + b * 0.45)) for b in range(num_bands)],
                dtype=np.float32,
            )
            return np.clip(bands, 0.02, 1.0)
        min_clip = max(0.02, fl * 0.6) if fl > 1e-6 else 0.04
        return np.clip(bands, min_clip, 1.0)

    def get_waveform_slice(
        self,
        time_sec: float,
        num_samples: int = 128,
        window_sec: float = 0.05,
        idle_floor: Optional[float] = None,
    ) -> np.ndarray:
        """Extracts localized waveform samples [-1.0, 1.0] with gentle idle carrier during silence."""
        fl = self.idle_floor if idle_floor is None else max(0.0, float(idle_floor))
        if not self._loaded_file or self.samples is None:
            return self._procedural.sample_waveform_slice(time_sec, num_samples, window_sec)

        idx = int(time_sec * self.sample_rate)
        half_win = int(window_sec * 0.5 * self.sample_rate)
        i0 = max(0, idx - half_win)
        i1 = min(len(self.samples), idx + half_win)

        if i1 <= i0:
            raw = np.zeros(num_samples, dtype=np.float32)
        else:
            raw_slice = self.samples[i0:i1]
            indices = np.linspace(0, len(raw_slice) - 1, num_samples).astype(int)
            raw = raw_slice[indices]

        if fl > 1e-6 and float(np.max(np.abs(raw))) < fl * 0.45:
            t_c = float(time_sec)
            phase = np.linspace(0.0, 2.0 * math.pi * 2.5, num_samples, dtype=np.float32)
            breath = 0.65 + 0.35 * math.sin(t_c * 2.2)
            idle = (fl * 0.55 * breath) * np.sin(phase + t_c * 5.0)
            return raw + idle
        return raw
