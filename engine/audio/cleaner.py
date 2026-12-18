"""
engine/audio/cleaner.py
Phase 1 — Non-Destructive Client Narration Audio Cleanup, Silence Tightening & Voice Conditioning.

Transforms noisy or uneven client recordings (.mp3/.wav/.m4a) into clean,
tightly paced 48 kHz narration WAVs before Whisper word alignment,
``SpeechSyncTrack`` lip sync, and ``SoundDirector`` mixing:

  Stage 1 — Denoise (`noisereduce` spectral gating -> FFmpeg `afftdn` fallback)
  Stage 2 — High-Pass Filter (`highpass=f=80..95` sub-bass & plosive thump cut)
  Stage 3 — Studio Silence Tightening (hysteresis VAD, breath padding,
            tiered pause compression, zero-crossing snap, cosine crossfades)
  Stage 4 — Subtractive Mud Cut (`290 Hz`) + Presence Boost (`4000 Hz`)
  Stage 5 — De-Esser (`deesser` taming harsh sibilance spikes)
  Stage 6 — Dynamic Compression (`acompressor` 2:1..4:1 vocal leveling)
  Stage 7 — Loudness Normalization & Limiter (`loudnorm` + `alimiter`)

Cleanup presets: ``"off"``, ``"light"``, ``"crisp"`` (default), ``"heavy_room"``.
Silence presets: ``"off"``, ``"explainer"``, ``"shorts"``.
"""

from __future__ import annotations

import json
import math
import os
import re
import shutil
import subprocess
import tempfile
import wave
from dataclasses import asdict, dataclass, field, fields, replace
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np

try:
    import soundfile as _sf
except ImportError:  # pragma: no cover - optional speedup/precision backend
    _sf = None

__all__ = [
    "CLEAN_PRESETS",
    "SILENCE_PRESETS",
    "CleanAudioReport",
    "CleanPresetConfig",
    "ClientAudioBaseline",
    "ClientAudioProfile",
    "SilenceCut",
    "SilenceCutReport",
    "SilenceTightenConfig",
    "NarrationCleaner",
    "analyze_raw_audio",
    "clean_narration_audio",
    "ingest_client_narration",
    "profile_client_audio",
    "resolve_client_audio_profile",
    "tighten_narration_audio",
]

CLEAN_SAMPLE_RATE = 48000


@dataclass(frozen=True)
class CleanPresetConfig:
    """DSP parameter set for a single narration cleanup profile."""

    name: str
    nr_prop_decrease: float
    nr_stationary: bool
    afftdn_nr: float
    afftdn_nf: float
    highpass_hz: float
    mud_freq_hz: float
    mud_gain_db: float
    presence_freq_hz: float
    presence_gain_db: float
    deess_intensity: float
    comp_threshold_db: float
    comp_ratio: float
    comp_attack_ms: float
    comp_release_ms: float
    comp_makeup: float
    declick: bool = True
    dereverb: bool = False
    dereverb_wet: float = 0.82
    proximity_hz: float = 165.0
    proximity_db: float = 0.0
    box_freq_hz: float = 420.0
    box_gain_db: float = 0.0
    lowpass_hz: float = 0.0
    hiss_shelf_hz: float = 12000.0
    hiss_shelf_db: float = 0.0
    vocal_rider_db: float = 0.0
    dynamic_debox_db: float = 0.0
    harmonic_warmth: float = 0.0
    harmonic_air: float = 0.0
    studio_air_floor_db: float = 0.0
    target_lufs: float = -16.0
    target_tp_db: float = -2.0


CLEAN_PRESETS: Dict[str, CleanPresetConfig] = {
    "off": CleanPresetConfig(
        name="off",
        nr_prop_decrease=0.0, nr_stationary=True, afftdn_nr=0.0, afftdn_nf=-50.0,
        highpass_hz=0.0, mud_freq_hz=260.0, mud_gain_db=0.0,
        presence_freq_hz=5200.0, presence_gain_db=0.0, deess_intensity=0.0,
        comp_threshold_db=-18.0, comp_ratio=1.0, comp_attack_ms=10.0,
        comp_release_ms=80.0, comp_makeup=1.0, declick=False, dereverb=False,
        proximity_db=0.0, box_gain_db=0.0, lowpass_hz=0.0, hiss_shelf_db=0.0,
        vocal_rider_db=0.0, dynamic_debox_db=0.0, harmonic_warmth=0.0, harmonic_air=0.0,
        studio_air_floor_db=0.0,
        target_lufs=-16.0, target_tp_db=-2.0,
    ),
    "light": CleanPresetConfig(
        name="light",
        nr_prop_decrease=0.55, nr_stationary=True, afftdn_nr=10.0, afftdn_nf=-42.0,
        highpass_hz=75.0, mud_freq_hz=260.0, mud_gain_db=-0.8,
        presence_freq_hz=3400.0, presence_gain_db=1.0, deess_intensity=0.0,
        comp_threshold_db=-20.0, comp_ratio=1.7, comp_attack_ms=14.0,
        comp_release_ms=115.0, comp_makeup=1.20, declick=False, dereverb=False,
        proximity_hz=170.0, proximity_db=1.4, box_freq_hz=450.0, box_gain_db=-1.2,
        lowpass_hz=0.0, hiss_shelf_hz=8000.0, hiss_shelf_db=0.0,
        vocal_rider_db=2.0, dynamic_debox_db=1.8, harmonic_warmth=0.035, harmonic_air=0.02,
        studio_air_floor_db=-70.0,
        target_lufs=-16.0, target_tp_db=-2.0,
    ),
    "crisp": CleanPresetConfig(
        name="crisp",
        nr_prop_decrease=0.72, nr_stationary=True, afftdn_nr=12.0, afftdn_nf=-40.0,
        highpass_hz=78.0, mud_freq_hz=260.0, mud_gain_db=-1.0,
        presence_freq_hz=3400.0, presence_gain_db=1.4, deess_intensity=0.10,
        comp_threshold_db=-20.0, comp_ratio=1.9, comp_attack_ms=14.0,
        comp_release_ms=120.0, comp_makeup=1.28, declick=False, dereverb=True, dereverb_wet=0.28,
        proximity_hz=170.0, proximity_db=1.8, box_freq_hz=450.0, box_gain_db=-1.6,
        lowpass_hz=0.0, hiss_shelf_hz=8000.0, hiss_shelf_db=0.4,
        vocal_rider_db=3.2, dynamic_debox_db=3.2, harmonic_warmth=0.06, harmonic_air=0.04,
        studio_air_floor_db=-68.0,
        target_lufs=-16.0, target_tp_db=-2.0,
    ),
    "heavy_room": CleanPresetConfig(
        name="heavy_room",
        nr_prop_decrease=0.80, nr_stationary=False, afftdn_nr=16.0, afftdn_nf=-36.0,
        highpass_hz=88.0, mud_freq_hz=270.0, mud_gain_db=-1.8,
        presence_freq_hz=3500.0, presence_gain_db=1.8, deess_intensity=0.16,
        comp_threshold_db=-20.0, comp_ratio=2.3, comp_attack_ms=12.0,
        comp_release_ms=105.0, comp_makeup=1.42, declick=True, dereverb=True, dereverb_wet=0.62,
        proximity_hz=175.0, proximity_db=2.0, box_freq_hz=480.0, box_gain_db=-2.4,
        lowpass_hz=16500.0, hiss_shelf_hz=8000.0, hiss_shelf_db=0.0,
        vocal_rider_db=3.5, dynamic_debox_db=4.0, harmonic_warmth=0.06, harmonic_air=0.035,
        studio_air_floor_db=-68.0,
        target_lufs=-16.0, target_tp_db=-2.0,
    ),
    "tts_studio": CleanPresetConfig(
        name="tts_studio",
        nr_prop_decrease=0.0, nr_stationary=True, afftdn_nr=0.0, afftdn_nf=-60.0,
        highpass_hz=75.0, mud_freq_hz=260.0, mud_gain_db=-0.7,
        presence_freq_hz=3400.0, presence_gain_db=1.1, deess_intensity=0.12,
        comp_threshold_db=-19.0, comp_ratio=1.65, comp_attack_ms=14.0,
        comp_release_ms=115.0, comp_makeup=1.18, declick=False, dereverb=False,
        proximity_hz=165.0, proximity_db=1.3, box_freq_hz=450.0, box_gain_db=-0.9,
        lowpass_hz=0.0, hiss_shelf_hz=8500.0, hiss_shelf_db=0.0,
        vocal_rider_db=2.2, dynamic_debox_db=1.6, harmonic_warmth=0.04, harmonic_air=0.012,
        studio_air_floor_db=0.0,
        target_lufs=-16.0, target_tp_db=-2.0,
    ),
}


@dataclass(frozen=True)
class SilenceTightenConfig:
    """Studio-style dialogue pocket-editing parameters for silence tightening."""

    name: str
    enabled: bool = True
    head_silence_s: float = 0.14
    tail_silence_s: float = 0.22
    min_gap_to_trim_s: float = 0.48
    target_gap_s: float = 0.26
    long_gap_threshold_s: float = 0.85
    target_long_gap_s: float = 0.38
    open_db_above_floor: float = 12.0
    close_db_above_floor: float = 6.0
    min_abs_open_db: float = -46.0
    min_abs_close_db: float = -54.0
    holdover_s: float = 0.09
    merge_gap_s: float = 0.24
    pre_pad_s: float = 0.065
    post_pad_s: float = 0.115
    min_speech_s: float = 0.055
    crossfade_s: float = 0.016
    zero_crossing_search_s: float = 0.008
    use_vad_filter: bool = True
    vad_threshold: float = 0.35
    vad_margin_s: float = 0.14
    remove_fillers: bool = False


SILENCE_PRESETS: Dict[str, SilenceTightenConfig] = {
    "off": SilenceTightenConfig(
        name="off",
        enabled=False,
    ),
    "explainer": SilenceTightenConfig(
        name="explainer",
        enabled=True,
        head_silence_s=0.18,
        tail_silence_s=0.30,
        min_gap_to_trim_s=1.25,
        target_gap_s=0.75,
        long_gap_threshold_s=2.10,
        target_long_gap_s=1.25,
        pre_pad_s=0.075,
        post_pad_s=0.130,
    ),
    "explainer_tight": SilenceTightenConfig(
        name="explainer_tight",
        enabled=True,
        head_silence_s=0.18,
        tail_silence_s=0.22,
        min_gap_to_trim_s=0.48,
        target_gap_s=0.26,
        long_gap_threshold_s=0.85,
        target_long_gap_s=0.38,
        pre_pad_s=0.065,
        post_pad_s=0.115,
    ),
    "explainer_preserve": SilenceTightenConfig(
        name="explainer_preserve",
        enabled=True,
        head_silence_s=0.18,
        tail_silence_s=0.30,
        min_gap_to_trim_s=3.00,
        target_gap_s=1.50,
        long_gap_threshold_s=4.50,
        target_long_gap_s=2.00,
        pre_pad_s=0.075,
        post_pad_s=0.130,
    ),
    "shorts": SilenceTightenConfig(
        name="shorts",
        enabled=True,
        head_silence_s=0.18,
        tail_silence_s=0.18,
        min_gap_to_trim_s=0.38,
        target_gap_s=0.17,
        long_gap_threshold_s=0.75,
        target_long_gap_s=0.25,
        pre_pad_s=0.060,
        post_pad_s=0.100,
    ),
}


@dataclass
class SilenceCut:
    """Single silence trim operation logged during Phase 0 dialogue editing."""

    kind: str  # "head" | "gap" | "tail"
    source_start_s: float
    source_end_s: float
    removed_s: float
    retained_gap_s: float
    output_time_s: float


@dataclass
class SilenceCutReport:
    """Diagnostics and cut log generated by studio silence tightening."""

    input_path: str
    output_path: str
    preset: str
    noise_floor_db: float
    open_threshold_db: float
    close_threshold_db: float
    input_duration_s: float
    output_duration_s: float
    removed_total_s: float
    speech_segments_count: int
    cuts: List[SilenceCut] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        """Serializes the silence cut report to a JSON-ready dictionary."""
        return asdict(self)

    def save(self, path: Union[str, os.PathLike]) -> Path:
        """Writes the cut report JSON to ``path``."""
        dst = Path(path)
        dst.parent.mkdir(parents=True, exist_ok=True)
        dst.write_text(json.dumps(self.to_dict(), indent=2), encoding="utf-8")
        return dst


@dataclass
class CleanAudioReport:
    """Diagnostics returned after cleaning a raw narration recording."""

    input_path: str
    output_path: str
    preset: str
    denoise_backend: str
    sample_rate: int
    channels: int
    duration_s: float
    input_rms_db: float
    output_rms_db: float
    input_peak_db: float
    output_peak_db: float
    filtergraph: str
    input_duration_s: float = 0.0
    silence_preset: str = "off"
    silence_removed_s: float = 0.0
    silence_cuts_count: int = 0
    cuts_report_path: str = ""
    dsp_backend: str = "ffmpeg"
    profile_path: str = ""
    drift_warnings: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        """Serializes report metrics to a JSON-ready dictionary."""
        return asdict(self)


@dataclass
class ClientAudioBaseline:
    """Acoustic fingerprint measured from a client's reference raw recording."""

    raw_snr_db: float
    raw_noise_floor_db: float
    raw_active_rms_db: float
    raw_chest_db: float
    raw_box_db: float
    raw_air_db: float
    estimated_f0_hz: float
    estimated_reverb_ratio: float


def _dataclass_from_dict(cls_type: Any, data: Dict[str, Any]) -> Any:
    """Reconstructs a dataclass from JSON ignoring unknown keys gracefully."""
    valid = {f.name for f in fields(cls_type)}
    filtered = {k: v for k, v in data.items() if k in valid}
    return cls_type(**filtered)


@dataclass
class ClientAudioProfile:
    """
    Per-client studio channel strip profile stored in ``clients/<client>/_brand/audio_profile.json``.
    Locks that speaker's calibrated EQ, dynamic de-box, harmonic warmth/air, denoise, and
    pacing parameters alongside their raw acoustic baseline for multi-take drift detection.
    """

    client_name: str
    clean: CleanPresetConfig
    silence: SilenceTightenConfig
    denoise_backend: str = "auto"
    dsp_backend: str = "auto"
    baseline: Optional[ClientAudioBaseline] = None
    notes: str = ""

    def to_dict(self) -> Dict[str, Any]:
        """Serializes profile to a JSON-ready dictionary."""
        return {
            "client_name": self.client_name,
            "denoise_backend": self.denoise_backend,
            "dsp_backend": self.dsp_backend,
            "notes": self.notes,
            "baseline": asdict(self.baseline) if self.baseline is not None else None,
            "clean": asdict(self.clean),
            "silence": asdict(self.silence),
        }

    def save(self, path: Union[str, os.PathLike]) -> Path:
        """Persists the client audio profile JSON to ``path``."""
        dst = Path(path)
        dst.parent.mkdir(parents=True, exist_ok=True)
        dst.write_text(json.dumps(self.to_dict(), indent=2), encoding="utf-8")
        return dst

    @classmethod
    def load(cls, path: Union[str, os.PathLike]) -> "ClientAudioProfile":
        """Loads a saved client audio profile JSON from ``path``."""
        src = Path(path)
        raw = json.loads(src.read_text(encoding="utf-8"))
        clean_cfg = _dataclass_from_dict(CleanPresetConfig, raw.get("clean", {}))
        sil_cfg = _dataclass_from_dict(SilenceTightenConfig, raw.get("silence", {}))
        b_raw = raw.get("baseline")
        baseline = _dataclass_from_dict(ClientAudioBaseline, b_raw) if isinstance(b_raw, dict) else None
        return cls(
            client_name=str(raw.get("client_name", src.parent.parent.name)),
            clean=clean_cfg,
            silence=sil_cfg,
            denoise_backend=str(raw.get("denoise_backend", "auto")),
            dsp_backend=str(raw.get("dsp_backend", "auto")),
            baseline=baseline,
            notes=str(raw.get("notes", "")),
        )


def _has_noisereduce() -> bool:
    try:
        import noisereduce  # noqa: F401
        return True
    except ImportError:
        return False


def _has_pedalboard() -> bool:
    try:
        import pedalboard  # noqa: F401
        return True
    except ImportError:
        return False


def _has_pyrnnoise() -> bool:
    try:
        import pyrnnoise  # noqa: F401
        return True
    except ImportError:
        return False


def _has_wpe() -> bool:
    try:
        import nara_wpe.wpe  # noqa: F401
        return True
    except ImportError:
        return False


def _db_to_linear(db: float, lo: float = 0.001, hi: float = 1.0) -> float:
    return max(lo, min(hi, 10.0 ** (float(db) / 20.0)))


def _read_wav_f32(wav_path: Union[str, os.PathLike]) -> Tuple[np.ndarray, int, int]:
    """Reads PCM or IEEE-float WAV as float32 samples shaped `(n_frames, ch)` in [-1, 1]."""
    if _sf is not None:
        arr, sr = _sf.read(str(wav_path), dtype="float32", always_2d=True)
        return np.ascontiguousarray(arr, dtype=np.float32), max(1, int(sr)), int(arr.shape[1])

    with wave.open(str(wav_path), "rb") as wf:
        sr = max(1, wf.getframerate())
        ch = max(1, wf.getnchannels())
        sw = wf.getsampwidth()
        raw = wf.readframes(wf.getnframes())
    if sw == 1:
        arr = (np.frombuffer(raw, dtype=np.uint8).astype(np.float32) - 128.0) / 128.0
    elif sw == 2:
        arr = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
    elif sw == 3:
        b_arr = np.frombuffer(raw, dtype=np.uint8)
        n_samp = len(b_arr) // 3
        if n_samp == 0:
            return np.zeros((0, ch), dtype=np.float32), sr, ch
        tri = b_arr[: n_samp * 3].reshape(n_samp, 3).astype(np.int32)
        signed = tri[:, 0] | (tri[:, 1] << 8) | (tri[:, 2] << 16)
        signed = np.where(signed >= 0x800000, signed - 0x1000000, signed)
        arr = signed.astype(np.float32) / 8388608.0
    elif sw == 4:
        arr = np.frombuffer(raw, dtype=np.int32).astype(np.float32) / 2147483648.0
    else:
        raise ValueError(f"Unsupported WAV sample width: {sw} bytes")
    n_frames = len(arr) // ch
    if n_frames == 0:
        return np.zeros((0, ch), dtype=np.float32), sr, ch
    return arr[: n_frames * ch].reshape(n_frames, ch), sr, ch


def _write_wav_f32(wav_path: Union[str, os.PathLike], audio: np.ndarray, sr: int) -> None:
    """Writes float32 intermediate WAV (ZERO int16 quantization) with int16 fallback."""
    pcm = audio[:, None] if audio.ndim == 1 else audio
    if _sf is not None:
        _sf.write(str(wav_path), np.asarray(pcm, dtype=np.float32), int(sr), subtype="FLOAT")
    else:
        _write_wav_i16(wav_path, pcm, sr)


def _write_wav_i16(wav_path: Union[str, os.PathLike], audio: np.ndarray, sr: int) -> None:
    """Writes float32 `(n_frames, ch)` audio to 16-bit PCM WAV."""
    if audio.ndim == 1:
        pcm = audio[:, None]
    else:
        pcm = audio
    ch = pcm.shape[1]
    out_i16 = np.clip(np.round(pcm * 32767.0), -32768, 32767).astype(np.int16)
    with wave.open(str(wav_path), "wb") as wf:
        wf.setnchannels(ch)
        wf.setsampwidth(2)
        wf.setframerate(int(sr))
        wf.writeframes(out_i16.tobytes())


def _measure_pcm_metrics(wav_path: Union[str, os.PathLike]) -> Tuple[int, int, float, float, float]:
    """Reads PCM WAV and returns (sr, channels, duration_s, rms_db, peak_db)."""
    pcm, sr, ch = _read_wav_f32(wav_path)
    if len(pcm) == 0:
        return sr, ch, 0.0, -90.0, -90.0
    flat = pcm.reshape(-1)
    rms = float(np.sqrt(np.mean(flat * flat)))
    peak = float(np.max(np.abs(flat)))
    rms_db = 20.0 * np.log10(max(1e-6, rms))
    peak_db = 20.0 * np.log10(max(1e-6, peak))
    return sr, ch, len(pcm) / float(sr), round(float(rms_db), 2), round(float(peak_db), 2)


def _snap_zero_crossing(mono: np.ndarray, idx: int, search_lo: int, search_hi: int) -> int:
    """Finds the zero-crossing (or minimum-amplitude sample) inside [search_lo, search_hi]."""
    n = len(mono)
    lo = max(0, min(n - 1, int(search_lo)))
    hi = max(lo, min(n - 1, int(search_hi)))
    center = max(lo, min(hi, int(idx)))
    if hi <= lo:
        return center
    win = mono[lo : hi + 1]
    signs = np.signbit(win)
    crossings = np.flatnonzero(signs[1:] != signs[:-1])
    if len(crossings) > 0:
        # Prefer upward zero-crossing nearest to target index
        best = lo + int(crossings[int(np.argmin(np.abs((lo + crossings) - center)))])
        return best
    return lo + int(np.argmin(np.abs(win)))


def _silero_vad_spans(
    mono: np.ndarray,
    sr: int,
    threshold: float = 0.35,
) -> Optional[List[Tuple[float, float]]]:
    """
    Runs bundled ONNX Silero VAD (`faster_whisper.vad`) at 16 kHz to identify real human
    speech regions so non-speech transients (coughs, desk knocks) aren't kept as speech.
    Returns `None` if unavailable.
    """
    if len(mono) < int(0.25 * sr):
        return None
    try:
        from faster_whisper.vad import VadOptions, get_speech_timestamps
    except ImportError:
        return None

    try:
        if sr == 16000:
            audio_16k = np.ascontiguousarray(mono, dtype=np.float32)
        else:
            try:
                import soxr
                audio_16k = np.ascontiguousarray(soxr.resample(mono.astype(np.float32), sr, 16000), dtype=np.float32)
            except ImportError:
                n_out = max(1, int(round(len(mono) * (16000.0 / float(sr)))))
                audio_16k = np.interp(
                    np.linspace(0.0, len(mono) - 1, n_out),
                    np.arange(len(mono)),
                    mono,
                ).astype(np.float32)
        stamps = get_speech_timestamps(
            audio_16k,
            vad_options=VadOptions(
                threshold=float(threshold),
                min_speech_duration_ms=60,
                min_silence_duration_ms=200,
                speech_pad_ms=80,
            ),
            sampling_rate=16000,
        )
        return [(s["start"] / 16000.0, s["end"] / 16000.0) for s in stamps]
    except Exception:
        return None


def _detect_raw_speech_islands(
    mono: np.ndarray,
    sr: int,
    cfg: SilenceTightenConfig,
) -> Tuple[List[Tuple[float, float]], float, float, float]:
    """
    Adaptive hysteresis RMS speech-island detector with holdover and syllable merge.
    Returns `(islands_s, noise_floor_db, open_thr_db, close_thr_db)`.
    """
    n = len(mono)
    dur_s = n / float(sr)
    if n == 0:
        return [], -72.0, cfg.min_abs_open_db, cfg.min_abs_close_db

    hop = max(1, int(round(0.010 * sr)))      # 10 ms frame step
    win = max(hop, int(round(0.025 * sr)))    # 25 ms RMS window
    padded = np.pad(mono.astype(np.float32), (0, win), mode="edge")
    sq = padded * padded
    csum = np.concatenate(([0.0], np.cumsum(sq, dtype=np.float64)))
    starts = np.arange(0, n, hop, dtype=np.int64)
    rms = np.sqrt(np.maximum(0.0, (csum[starts + win] - csum[starts]) / float(win)))
    rms_db = 20.0 * np.log10(np.maximum(1e-6, rms))

    nonzero = rms_db[rms > 1e-5]
    raw_floor = float(np.percentile(nonzero, 10)) if len(nonzero) > 0 else -72.0
    noise_floor_db = max(-72.0, min(-28.0, raw_floor))
    open_thr_db = max(cfg.min_abs_open_db, noise_floor_db + cfg.open_db_above_floor)
    close_thr_db = max(
        cfg.min_abs_close_db,
        min(open_thr_db - 4.0, noise_floor_db + cfg.close_db_above_floor),
    )

    hold_frames = max(1, int(math.ceil(cfg.holdover_s / 0.010)))
    raw_spans: List[Tuple[float, float]] = []
    in_speech = False
    below_count = 0
    seg_start_s = 0.0
    last_active_frame = 0

    for fi, db in enumerate(rms_db):
        t = (fi * hop) / float(sr)
        if not in_speech:
            if db >= open_thr_db:
                in_speech = True
                below_count = 0
                seg_start_s = max(0.0, t - 0.010)
                last_active_frame = fi
        else:
            if db >= close_thr_db:
                below_count = 0
                last_active_frame = fi
            else:
                below_count += 1
                if below_count >= hold_frames:
                    seg_end_s = min(dur_s, ((last_active_frame * hop) + win) / float(sr))
                    raw_spans.append((seg_start_s, max(seg_start_s, seg_end_s)))
                    in_speech = False
                    below_count = 0

    if in_speech:
        raw_spans.append((seg_start_s, min(dur_s, ((last_active_frame * hop) + win) / float(sr))))

    # Merge closely spaced syllables/consonant dips & drop tiny transient ticks
    merged: List[Tuple[float, float]] = []
    for s, e in raw_spans:
        if merged and s - merged[-1][1] <= cfg.merge_gap_s:
            merged[-1] = (merged[-1][0], max(merged[-1][1], e))
        else:
            merged.append((s, e))

    islands = [(s, e) for s, e in merged if (e - s) >= cfg.min_speech_s]

    # Reject tiny isolated mouth-clicks (<85ms surrounded by >110ms quiet margins)
    cleaned_islands: List[Tuple[float, float]] = []
    for i, (s, e) in enumerate(islands):
        dur = e - s
        prev_gap = s - islands[i - 1][1] if i > 0 else s
        next_gap = islands[i + 1][0] - e if i + 1 < len(islands) else 10.0
        if dur < 0.085 and prev_gap > 0.11 and next_gap > 0.11:
            continue
        cleaned_islands.append((s, e))
    islands = cleaned_islands or islands

    # Hybrid Silero VAD check: discard isolated non-speech spikes (< 0.55s) like
    # desk knocks or loud clicks that don't intersect any neural speech region,
    # while keeping exact 10ms RMS edge fidelity on genuine spoken segments.
    if cfg.use_vad_filter and islands:
        vad_spans = _silero_vad_spans(mono, sr, threshold=cfg.vad_threshold)
        if vad_spans:
            margin = max(0.0, float(cfg.vad_margin_s))
            filtered: List[Tuple[float, float]] = []
            for s, e in islands:
                use_margin = min(margin, 0.08) if (e - s) < 0.42 else margin
                has_vad = any(
                    max(s, vs - use_margin) < min(e, ve + use_margin)
                    for vs, ve in vad_spans
                )
                if has_vad or (e - s) >= 0.55:
                    filtered.append((s, e))
            if filtered:
                islands = filtered

    return islands, round(noise_floor_db, 2), round(open_thr_db, 2), round(close_thr_db, 2)


def _duck_hesitations_pcm(
    pcm: np.ndarray,
    sr: int,
    duck_db: float = -24.0,
    *,
    return_spans: bool = False,
    detect_pcm: Optional[np.ndarray] = None,
) -> Any:
    """
    Smoothly attenuates inter-clause breath inhales, lip-smack transients, and low-energy
    hesitation fills ('uh') between strong words while keeping genuine spoken syllables
    (including short articles like 'a') completely untouched.
    """
    n_total = len(pcm)
    if n_total < int(0.4 * sr):
        return (pcm, []) if return_spans else pcm

    det_src = detect_pcm if (detect_pcm is not None and len(detect_pcm) == n_total) else pcm
    mono = np.mean(det_src, axis=1).astype(np.float32)
    hop = max(1, int(round(0.010 * sr)))
    win = max(hop, int(round(0.025 * sr)))
    padded = np.pad(mono, (0, win), mode="edge")
    csum = np.concatenate(([0.0], np.cumsum(padded * padded, dtype=np.float64)))
    starts = np.arange(0, n_total, hop, dtype=np.int64)
    rms = np.sqrt(np.maximum(0.0, (csum[starts + win] - csum[starts]) / float(win)))
    rms_db = 20.0 * np.log10(np.maximum(1e-6, rms))

    speech_frames = rms_db[rms_db > -30.0]
    if len(speech_frames) < 10:
        return (pcm, []) if return_spans else pcm
    speech_med_db = float(np.median(speech_frames))

    # Frame-level zero-crossing rate for unvoiced breath/click identification
    signs = np.signbit(padded)
    zcross = (signs[1:] != signs[:-1]).astype(np.float32)
    zcsum = np.concatenate(([0.0], np.cumsum(zcross, dtype=np.float64)))
    zcr = (zcsum[starts + win - 1] - zcsum[starts]) / float(max(1, win - 1))

    # Candidate low-to-mid bumps sitting below genuine articulated speech syllables
    max_filler_db = min(-29.0, speech_med_db - 10.5)
    min_filler_db = -60.0
    n_f = len(rms_db)
    gain = np.ones(n_total, dtype=np.float32)
    att = float(10.0 ** (float(duck_db) / 20.0))
    ramp_n = max(1, int(round(0.022 * sr)))

    # Pass 1: find quiet breath/hesitation spans bounded by silence dips
    in_cand = False
    c_start = 0
    cand_spans: List[Tuple[int, int, float, float]] = []
    for fi in range(n_f):
        db = float(rms_db[fi])
        if not in_cand:
            if -58.0 <= db <= max_filler_db + 2.0:
                in_cand = True
                c_start = fi
        else:
            if db < -58.0 or db > -22.0:
                c_end = fi
                if db <= -22.0:
                    pk = float(np.max(rms_db[c_start:c_end]))
                    mz = float(np.mean(zcr[c_start:c_end]))
                    cand_spans.append((c_start, c_end, pk, mz))
                in_cand = False

    # Pass 2: validate each bump has quiet shoulders on BOTH sides (true inter-word pocket)
    mask_frames = np.zeros(n_f, dtype=bool)
    win_shoulder = 4  # 40ms
    for f0, f1, pk, mz in cand_spans:
        dur_s = (f1 - f0) * 0.010
        if dur_s < 0.04 or dur_s > 0.65:
            continue
        left_min = float(np.min(rms_db[max(0, f0 - win_shoulder) : f0 + 1]))
        right_min = float(np.min(rms_db[f1 - 1 : min(n_f, f1 + win_shoulder)]))
        max_word_left = float(np.max(rms_db[max(0, f0 - 30) : f0 + 1]))
        is_isolated_pocket = (left_min < min(-40.0, pk - 3.0)) and (right_min < min(-40.0, pk - 3.0))
        is_unvoiced_breath = (mz > 0.14) and (pk <= -20.0) and dur_s <= 0.48
        is_quiet_uh = (min_filler_db <= pk <= max_filler_db) and (left_min < -37.0 or max_word_left > pk + 8.0) and (right_min < -37.0)
        if is_isolated_pocket and (is_quiet_uh or is_unvoiced_breath):
            lo = max(0, f0 - 1)
            hi = min(n_f, f1 + 2)
            mask_frames[lo:hi] = True

    if not np.any(mask_frames):
        return (pcm, []) if return_spans else pcm

    # Expand frame mask cleanly into sample-level smooth attenuation envelope
    sample_mask = np.repeat(mask_frames, hop)[:n_total]
    if len(sample_mask) < n_total:
        sample_mask = np.pad(sample_mask, (0, n_total - len(sample_mask)))
    idx = np.flatnonzero(sample_mask)
    splits = np.flatnonzero(np.diff(idx) > int(0.05 * sr))
    groups = np.split(idx, splits + 1)
    u = np.linspace(0.0, math.pi, ramp_n, dtype=np.float32)
    fade_dn = 1.0 - (1.0 - att) * (0.5 * (1.0 - np.cos(u)))
    fade_up = att + (1.0 - att) * (0.5 * (1.0 - np.cos(u)))
    ducked_spans_s: List[Tuple[float, float]] = []

    for grp in groups:
        s0 = int(grp[0])
        s1 = min(n_total, int(grp[-1]) + 1)
        if s1 - s0 < 4:
            continue
        ducked_spans_s.append((s0 / float(sr), s1 / float(sr)))
        gain[s0:s1] = np.minimum(gain[s0:s1], att)
        r_pre0 = max(0, s0 - ramp_n)
        r_pre1 = s0
        if r_pre1 > r_pre0:
            ln = r_pre1 - r_pre0
            gain[r_pre0:r_pre1] = np.minimum(gain[r_pre0:r_pre1], fade_dn[-ln:])
        r_post0 = s1
        r_post1 = min(n_total, s1 + ramp_n)
        if r_post1 > r_post0:
            ln = r_post1 - r_post0
            gain[r_post0:r_post1] = np.minimum(gain[r_post0:r_post1], fade_up[:ln])

    out = (pcm * gain[:, None]).astype(np.float32)
    return (out, ducked_spans_s) if return_spans else out


def _tighten_silence_pcm(
    pcm: np.ndarray,
    sr: int,
    cfg: SilenceTightenConfig,
    input_path: str = "",
    output_path: str = "",
    filler_spans_s: Optional[List[Tuple[float, float]]] = None,
) -> Tuple[np.ndarray, SilenceCutReport]:
    """
    Tightens leading, internal, and trailing dead-air spans in `(n_frames, ch)` float32 PCM
    using hysteresis speech islands, protective padding, zero-crossing snapping, and
    raised-cosine splices.
    """
    n_total = len(pcm)
    dur_s = n_total / float(sr) if n_total > 0 else 0.0
    if not cfg.enabled or n_total == 0:
        return pcm, SilenceCutReport(
            input_path=input_path,
            output_path=output_path,
            preset=cfg.name,
            noise_floor_db=-72.0,
            open_threshold_db=cfg.min_abs_open_db,
            close_threshold_db=cfg.min_abs_close_db,
            input_duration_s=round(dur_s, 4),
            output_duration_s=round(dur_s, 4),
            removed_total_s=0.0,
            speech_segments_count=0,
            cuts=[],
        )

    mono = np.mean(pcm, axis=1)
    islands, floor_db, open_db, close_db = _detect_raw_speech_islands(mono, sr, cfg)
    if not islands:
        return pcm, SilenceCutReport(
            input_path=input_path,
            output_path=output_path,
            preset=cfg.name,
            noise_floor_db=floor_db,
            open_threshold_db=open_db,
            close_threshold_db=close_db,
            input_duration_s=round(dur_s, 4),
            output_duration_s=round(dur_s, 4),
            removed_total_s=0.0,
            speech_segments_count=0,
            cuts=[],
        )

    # Plan contiguous keep spans `[k_start_s, k_end_s]` in source timeline
    keep_spans: List[Tuple[float, float]] = []
    cuts: List[SilenceCut] = []

    first_s = islands[0][0]
    head_keep_target = max(cfg.head_silence_s, cfg.pre_pad_s)
    if first_s > head_keep_target + 0.03:
        cur_start = max(0.0, first_s - cfg.head_silence_s)
        cuts.append(SilenceCut(
            kind="head",
            source_start_s=0.0,
            source_end_s=round(cur_start, 4),
            removed_s=round(cur_start, 4),
            retained_gap_s=round(first_s - cur_start, 4),
            output_time_s=0.0,
        ))
    else:
        cur_start = 0.0

    xf_s = max(0.0, cfg.crossfade_s)
    out_cursor_s = 0.0

    for idx in range(len(islands) - 1):
        prev_e = islands[idx][1]
        next_s = islands[idx + 1][0]
        gap_dur = next_s - prev_e
        has_filler = bool(filler_spans_s) and any(
            max(prev_e - 0.05, fs) < min(next_s + 0.05, fe)
            for fs, fe in (filler_spans_s or [])
        )
        eff_min_gap = min(cfg.min_gap_to_trim_s, 0.24) if has_filler else cfg.min_gap_to_trim_s
        if gap_dur <= eff_min_gap:
            continue

        if has_filler:
            # Close hesitation/breath pocket to natural crisp join while protecting consonant tail
            min_safe_gap = 0.055 + 0.035 + xf_s
            retained_gap = min(gap_dur, max(0.095, min_safe_gap))
            post_share = max(0.045 + 0.5 * xf_s, retained_gap * 0.55)
            pre_share = max(0.030 + 0.5 * xf_s, retained_gap - post_share)
        else:
            target_gap = cfg.target_long_gap_s if gap_dur >= cfg.long_gap_threshold_s else cfg.target_gap_s
            min_safe_gap = cfg.post_pad_s + cfg.pre_pad_s + xf_s
            retained_gap = min(gap_dur, max(target_gap, min_safe_gap))
            # Allocate slightly more decay tail after speech than pre-roll before next phrase
            post_share = max(cfg.post_pad_s + 0.5 * xf_s, retained_gap * 0.58)
            pre_share = max(cfg.pre_pad_s + 0.5 * xf_s, retained_gap - post_share)
        if gap_dur - retained_gap < 0.04:
            continue
        if post_share + pre_share > gap_dur - 0.03:
            continue

        cut_start_s = prev_e + post_share
        cut_end_s = next_s - pre_share
        keep_spans.append((cur_start, cut_start_s))
        out_cursor_s += cut_start_s - cur_start
        cuts.append(SilenceCut(
            kind="gap",
            source_start_s=round(cut_start_s, 4),
            source_end_s=round(cut_end_s, 4),
            removed_s=round(cut_end_s - cut_start_s, 4),
            retained_gap_s=round((cut_start_s - prev_e) + (next_s - cut_end_s) - xf_s, 4),
            output_time_s=round(out_cursor_s, 4),
        ))
        cur_start = cut_end_s
        out_cursor_s = max(0.0, out_cursor_s - xf_s)

    last_e = islands[-1][1]
    tail_keep_target = max(cfg.tail_silence_s, cfg.post_pad_s)
    if (dur_s - last_e) > tail_keep_target + 0.03:
        final_end = min(dur_s, last_e + cfg.tail_silence_s)
        keep_spans.append((cur_start, final_end))
        out_cursor_s += final_end - cur_start
        cuts.append(SilenceCut(
            kind="tail",
            source_start_s=round(final_end, 4),
            source_end_s=round(dur_s, 4),
            removed_s=round(dur_s - final_end, 4),
            retained_gap_s=round(final_end - last_e, 4),
            output_time_s=round(out_cursor_s, 4),
        ))
    else:
        keep_spans.append((cur_start, dur_s))
        out_cursor_s += dur_s - cur_start

    if not cuts:
        return pcm, SilenceCutReport(
            input_path=input_path,
            output_path=output_path,
            preset=cfg.name,
            noise_floor_db=floor_db,
            open_threshold_db=open_db,
            close_threshold_db=close_db,
            input_duration_s=round(dur_s, 4),
            output_duration_s=round(dur_s, 4),
            removed_total_s=0.0,
            speech_segments_count=len(islands),
            cuts=[],
        )

    # Convert keep spans into sample indices snapped safely inside dead-air margins
    zc_radius = max(1, int(round(cfg.zero_crossing_search_s * sr)))
    xf_samples = max(0, int(round(xf_s * sr)))
    sample_spans: List[Tuple[int, int]] = []
    for k_idx, (ks, ke) in enumerate(keep_spans):
        i0 = max(0, min(n_total, int(round(ks * sr))))
        i1 = max(i0, min(n_total, int(round(ke * sr))))
        if k_idx > 0 or cuts[0].kind == "head":
            i0 = _snap_zero_crossing(mono, i0, max(0, i0 - zc_radius), i0)
        if k_idx < len(keep_spans) - 1 or cuts[-1].kind == "tail":
            i1 = _snap_zero_crossing(mono, i1, i1, min(n_total - 1, i1 + zc_radius))
        if i1 > i0:
            sample_spans.append((i0, i1))

    if not sample_spans:
        return pcm, SilenceCutReport(
            input_path=input_path,
            output_path=output_path,
            preset=cfg.name,
            noise_floor_db=floor_db,
            open_threshold_db=open_db,
            close_threshold_db=close_db,
            input_duration_s=round(dur_s, 4),
            output_duration_s=round(dur_s, 4),
            removed_total_s=0.0,
            speech_segments_count=len(islands),
            cuts=[],
        )

    # Concatenate with Hann/raised-cosine complementary crossfades
    out_chunks: List[np.ndarray] = [pcm[sample_spans[0][0] : sample_spans[0][1]].copy()]
    fade_len = xf_samples
    if fade_len > 1:
        u = np.linspace(0.0, math.pi, fade_len, endpoint=False, dtype=np.float32)
        fade_out = (0.5 * (1.0 + np.cos(u)))[:, None]
        fade_in = 1.0 - fade_out

    for i0, i1 in sample_spans[1:]:
        seg = pcm[i0:i1]
        prev = out_chunks[-1]
        actual_xf = min(fade_len, len(prev) // 2, len(seg) // 2)
        if actual_xf > 1:
            if actual_xf == fade_len:
                fo, fi = fade_out, fade_in
            else:
                uu = np.linspace(0.0, math.pi, actual_xf, endpoint=False, dtype=np.float32)
                fo = (0.5 * (1.0 + np.cos(uu)))[:, None]
                fi = 1.0 - fo
            overlap = prev[-actual_xf:] * fo + seg[:actual_xf] * fi
            out_chunks[-1] = prev[:-actual_xf]
            out_chunks.append(overlap)
            out_chunks.append(seg[actual_xf:].copy())
        else:
            out_chunks.append(seg.copy())

    out_pcm = np.concatenate(out_chunks, axis=0) if out_chunks else pcm[:0]

    # Subtle 5ms edge anti-click micro-fade when head or tail was trimmed
    edge_n = min(int(round(0.005 * sr)), len(out_pcm) // 4)
    if edge_n > 1:
        if cuts[0].kind == "head":
            ramp = np.linspace(0.0, 1.0, edge_n, dtype=np.float32)[:, None]
            out_pcm[:edge_n] *= ramp
        if cuts[-1].kind == "tail":
            ramp = np.linspace(1.0, 0.0, edge_n, dtype=np.float32)[:, None]
            out_pcm[-edge_n:] *= ramp

    out_dur_s = len(out_pcm) / float(sr) if len(out_pcm) > 0 else 0.0
    removed_total_s = max(0.0, dur_s - out_dur_s)
    return out_pcm, SilenceCutReport(
        input_path=input_path,
        output_path=output_path,
        preset=cfg.name,
        noise_floor_db=floor_db,
        open_threshold_db=open_db,
        close_threshold_db=close_db,
        input_duration_s=round(dur_s, 4),
        output_duration_s=round(out_dur_s, 4),
        removed_total_s=round(removed_total_s, 4),
        speech_segments_count=len(islands),
        cuts=cuts,
    )


class NarrationCleaner:
    """
    Applies a studio 7-stage vocal cleanup & dialogue tightening chain:
    Denoise (`noisereduce` / `afftdn`) -> HPF -> Silence Tightening ->
    EQ -> De-Esser -> Compressor -> Loudness/Limiter, while leaving the
    original client recording untouched.
    """

    def __init__(
        self,
        sample_rate: int = CLEAN_SAMPLE_RATE,
        channels: int = 1,
    ) -> None:
        self.sample_rate = max(16000, int(sample_rate))
        self.channels = 1 if int(channels) <= 1 else 2

    @staticmethod
    def resolve_preset(preset: Union[str, CleanPresetConfig]) -> CleanPresetConfig:
        """Resolves a named cleanup preset or validates a ``CleanPresetConfig``."""
        if isinstance(preset, CleanPresetConfig):
            return preset
        key = str(preset).strip().lower()
        if key not in CLEAN_PRESETS:
            valid = ", ".join(sorted(CLEAN_PRESETS))
            raise ValueError(f"Unknown audio clean preset {preset!r}. Expected one of: {valid}")
        return CLEAN_PRESETS[key]

    @staticmethod
    def resolve_silence_preset(
        preset: Union[str, SilenceTightenConfig],
    ) -> SilenceTightenConfig:
        """Resolves a named silence-tightening preset or validates a ``SilenceTightenConfig``."""
        if isinstance(preset, SilenceTightenConfig):
            return preset
        key = str(preset).strip().lower()
        if key not in SILENCE_PRESETS:
            valid = ", ".join(sorted(SILENCE_PRESETS))
            raise ValueError(f"Unknown silence preset {preset!r}. Expected one of: {valid}")
        return SILENCE_PRESETS[key]

    @staticmethod
    def build_filtergraph(
        cfg: CleanPresetConfig,
        include_afftdn: bool = True,
        include_highpass: bool = True,
        include_declick: Optional[bool] = None,
        include_loudnorm: bool = True,
        target_lufs: Optional[float] = None,
        target_tp_db: Optional[float] = None,
        sample_rate: int = 48000,
    ) -> str:
        """Constructs the FFmpeg ``libavfilter`` chain for vocal conditioning."""
        if cfg.name == "off":
            return "anull"
        nyq = max(100.0, float(sample_rate) * 0.48)
        stages: List[str] = []
        if include_afftdn and cfg.afftdn_nr > 0.0:
            stages.append(f"afftdn=nr={cfg.afftdn_nr:.2f}:nf={cfg.afftdn_nf:.1f}")
        if include_highpass and cfg.highpass_hz > 0.0:
            stages.append(f"highpass=f={min(nyq, float(cfg.highpass_hz)):.1f}")
        use_declick = cfg.declick if include_declick is None else bool(include_declick)
        if use_declick and cfg.declick:
            stages.append("adeclick=w=55:o=75:a=2:t=2")
        if abs(cfg.proximity_db) > 0.05:
            stages.append(f"lowshelf=f={min(nyq, float(cfg.proximity_hz)):.0f}:g={cfg.proximity_db:.2f}")
        if abs(cfg.mud_gain_db) > 0.05:
            stages.append(f"equalizer=f={min(nyq, float(cfg.mud_freq_hz)):.0f}:t=q:w=1.1:g={cfg.mud_gain_db:.2f}")
        if abs(cfg.box_gain_db) > 0.05:
            stages.append(f"equalizer=f={min(nyq, float(cfg.box_freq_hz)):.0f}:t=q:w=0.95:g={cfg.box_gain_db:.2f}")
        if abs(cfg.presence_gain_db) > 0.05:
            stages.append(f"equalizer=f={min(nyq, float(cfg.presence_freq_hz)):.0f}:t=q:w=0.85:g={cfg.presence_gain_db:.2f}")
        if abs(cfg.hiss_shelf_db) > 0.05:
            stages.append(f"highshelf=f={min(nyq, float(cfg.hiss_shelf_hz)):.0f}:g={cfg.hiss_shelf_db:.2f}")
        if cfg.lowpass_hz > 0.0:
            stages.append(f"lowpass=f={min(nyq, float(cfg.lowpass_hz)):.0f}")
        if cfg.deess_intensity > 0.01:
            stages.append(f"deesser=i={min(1.0, cfg.deess_intensity):.2f}:m=0.4:f=0.6:s=o")
        if cfg.comp_ratio > 1.05:
            thr = _db_to_linear(cfg.comp_threshold_db, lo=0.001, hi=1.0)
            stages.append(
                f"acompressor=threshold={thr:.5f}:ratio={cfg.comp_ratio:.2f}:"
                f"attack={cfg.comp_attack_ms:.1f}:release={cfg.comp_release_ms:.1f}:"
                f"makeup={cfg.comp_makeup:.2f}"
            )
        if include_loudnorm:
            lufs = cfg.target_lufs if target_lufs is None else float(target_lufs)
            tp = cfg.target_tp_db if target_tp_db is None else float(target_tp_db)
            lim = _db_to_linear(tp, lo=0.0625, hi=1.0)
            stages.append(f"loudnorm=I={lufs:.1f}:TP={tp:.1f}:LRA=11.0:linear=false")
            stages.append(f"alimiter=limit={lim:.5f}:attack=5.0:release=50.0:level=false")
        return ",".join(stages) if stages else "anull"

    @staticmethod
    def _condition_with_pedalboard(
        pcm: np.ndarray,
        sr: int,
        cfg: CleanPresetConfig,
        *,
        include_highpass: bool = False,
        enable_expander: bool = False,
        target_tp_db: Optional[float] = None,
    ) -> Tuple[np.ndarray, str]:
        """
        Runs C++ JUCE broadcast condenser conditioning (`Pedalboard`): optional HPF,
        warm proximity LowShelf, mud & room-box PeakFilters, gentle presence sheen,
        optional soft downward expander, smooth 2.2:1 vocal Compressor, Gain, and Limiter.
        """
        import pedalboard as pb

        nyq = max(100.0, float(sr) * 0.48)
        chain: List[Any] = []
        desc: List[str] = []
        if include_highpass and cfg.highpass_hz > 0.0:
            hp_hz = min(nyq, float(cfg.highpass_hz))
            chain.append(pb.HighpassFilter(cutoff_frequency_hz=hp_hz))
            desc.append(f"pb.HighpassFilter({hp_hz:.0f}Hz)")
        if abs(cfg.proximity_db) > 0.05:
            px_hz = min(nyq, float(cfg.proximity_hz))
            chain.append(pb.LowShelfFilter(cutoff_frequency_hz=px_hz, gain_db=float(cfg.proximity_db), q=0.7))
            desc.append(f"pb.LowShelf({px_hz:.0f}Hz,{cfg.proximity_db:+.1f}dB)")
        if abs(cfg.mud_gain_db) > 0.05:
            md_hz = min(nyq, float(cfg.mud_freq_hz))
            chain.append(pb.PeakFilter(cutoff_frequency_hz=md_hz, gain_db=float(cfg.mud_gain_db), q=1.1))
            desc.append(f"pb.PeakFilter({md_hz:.0f}Hz,{cfg.mud_gain_db:+.1f}dB)")
        if abs(cfg.box_gain_db) > 0.05:
            bx_hz = min(nyq, float(cfg.box_freq_hz))
            chain.append(pb.PeakFilter(cutoff_frequency_hz=bx_hz, gain_db=float(cfg.box_gain_db), q=0.95))
            desc.append(f"pb.PeakFilter({bx_hz:.0f}Hz,{cfg.box_gain_db:+.1f}dB)")
        if abs(cfg.presence_gain_db) > 0.05:
            pr_hz = min(nyq, float(cfg.presence_freq_hz))
            chain.append(pb.PeakFilter(cutoff_frequency_hz=pr_hz, gain_db=float(cfg.presence_gain_db), q=0.85))
            desc.append(f"pb.PeakFilter({pr_hz:.0f}Hz,{cfg.presence_gain_db:+.1f}dB)")
        if abs(cfg.hiss_shelf_db) > 0.05:
            hs_hz = min(nyq, float(cfg.hiss_shelf_hz))
            chain.append(pb.HighShelfFilter(cutoff_frequency_hz=hs_hz, gain_db=float(cfg.hiss_shelf_db), q=0.7))
            desc.append(f"pb.HighShelf({hs_hz:.0f}Hz,{cfg.hiss_shelf_db:+.1f}dB)")
        if cfg.lowpass_hz > 0.0:
            lp_hz = min(nyq, float(cfg.lowpass_hz))
            chain.append(pb.LowpassFilter(cutoff_frequency_hz=lp_hz))
            desc.append(f"pb.Lowpass({lp_hz:.0f}Hz)")
        if enable_expander and len(pcm) > 0:
            if cfg.name == "tts_studio" or cfg.name.endswith("_tts_studio"):
                # Transparent downward pause gate below speech/breaths: keeps TTS voice 100% untouched
                # while silencing any -68..-72 dBFS synthetic pause floor before loudnorm boost.
                chain.append(pb.NoiseGate(threshold_db=-50.0, ratio=3.0, attack_ms=8.0, release_ms=180.0))
                desc.append("pb.NoiseGate(-50.0dB,3.0:1)")
            elif cfg.name in ("crisp", "heavy_room"):
                chain.append(pb.NoiseGate(threshold_db=-48.0, ratio=1.6, attack_ms=4.0, release_ms=160.0))
                desc.append("pb.NoiseGate(-48.0dB,1.6:1)")
        if cfg.comp_ratio > 1.05:
            chain.append(
                pb.Compressor(
                    threshold_db=float(cfg.comp_threshold_db),
                    ratio=float(cfg.comp_ratio),
                    attack_ms=float(cfg.comp_attack_ms),
                    release_ms=float(cfg.comp_release_ms),
                )
            )
            desc.append(f"pb.Compressor({cfg.comp_threshold_db:.0f}dB,{cfg.comp_ratio:.1f}:1)")
            if cfg.comp_makeup > 1.02:
                mk_db = 20.0 * math.log10(float(cfg.comp_makeup))
                chain.append(pb.Gain(gain_db=float(mk_db)))
                desc.append(f"pb.Gain({mk_db:+.1f}dB)")
        tp = cfg.target_tp_db if target_tp_db is None else float(target_tp_db)
        lim_thr = min(-0.5, float(tp) + 0.5)
        chain.append(pb.Limiter(threshold_db=lim_thr, release_ms=50.0))
        desc.append(f"pb.Limiter({lim_thr:.1f}dB)")

        if not chain or len(pcm) == 0:
            return pcm, "anull"
        board = pb.Pedalboard(chain)
        arr_ch = np.ascontiguousarray(pcm.T, dtype=np.float32)
        processed = board(arr_ch, float(sr))
        return np.ascontiguousarray(processed.T, dtype=np.float32), " -> ".join(desc)

    @staticmethod
    def _moving_rms(x: np.ndarray, win_samples: int) -> np.ndarray:
        """Zero-phase moving RMS envelope in O(N) via cumulative sum."""
        w = max(3, int(win_samples) | 1)
        pad_l = w // 2
        pad_r = w - 1 - pad_l
        sq = np.pad(x.astype(np.float64) ** 2, (pad_l, pad_r), mode="edge")
        cs = np.concatenate(([0.0], np.cumsum(sq, dtype=np.float64)))
        mean_sq = np.maximum(0.0, (cs[w : w + len(x)] - cs[: len(x)]) / float(w))
        return np.sqrt(mean_sq).astype(np.float32)

    @classmethod
    def _apply_vocal_rider(cls, pcm: np.ndarray, sr: int, max_db: float) -> np.ndarray:
        """
        Lookahead phrase-level Vocal Rider (±max_db) over a 360 ms window, gently
        lifting intimate sentence endings before compression while leaving pauses
        below -42 dB completely untouched so noise never pumps.
        """
        if max_db <= 0.05 or len(pcm) < int(0.4 * sr):
            return pcm
        mono = np.mean(pcm, axis=1).astype(np.float32)
        env = cls._moving_rms(mono, int(round(0.360 * sr)))
        env_db = 20.0 * np.log10(np.maximum(1e-7, env))
        active = env_db[env_db > -32.0]
        if len(active) < 64:
            return pcm
        target_db = float(np.median(active))
        speech_mask = np.clip((env_db - (-42.0)) / 8.0, 0.0, 1.0).astype(np.float32)
        raw_delta = np.clip(0.58 * (target_db - env_db), -float(max_db), float(max_db)).astype(np.float32)
        masked = raw_delta * speech_mask
        # Smooth gain curve across 180 ms so transitions sound completely transparent
        w_sm = max(3, int(round(0.180 * sr)) | 1)
        pad_l = w_sm // 2
        pad_r = w_sm - 1 - pad_l
        cs = np.concatenate(([0.0], np.cumsum(np.pad(masked, (pad_l, pad_r), mode="edge"), dtype=np.float64)))
        smooth_db = ((cs[w_sm : w_sm + len(masked)] - cs[: len(masked)]) / float(w_sm)).astype(np.float32)
        gain = (10.0 ** (smooth_db / 20.0)).astype(np.float32)
        return (pcm * gain[:, None]).astype(np.float32)

    @classmethod
    def _apply_dynamic_debox(
        cls,
        pcm: np.ndarray,
        sr: int,
        max_cut_db: float,
        lo_hz: float = 260.0,
        hi_hz: float = 820.0,
    ) -> np.ndarray:
        """
        Zero-phase dynamic EQ sculpting boxy small-room mid build-up (260–820 Hz)
        only when mid resonance spikes, preserving thin syllables & unity phase.
        """
        if max_cut_db <= 0.05 or len(pcm) < int(0.2 * sr):
            return pcm
        from scipy.signal import butter, sosfiltfilt

        nyq = 0.5 * float(sr)
        if hi_hz >= nyq * 0.92:
            return pcm
        sos = butter(2, [lo_hz, hi_hz], btype="bandpass", fs=float(sr), output="sos")
        out_cols: List[np.ndarray] = []
        win_env = int(round(0.055 * sr))
        win_sm = max(3, int(round(0.075 * sr)) | 1)
        pad_l = win_sm // 2
        pad_r = win_sm - 1 - pad_l

        for c in range(pcm.shape[1]):
            col = pcm[:, c]
            box = sosfiltfilt(sos, col).astype(np.float32)
            box_env = cls._moving_rms(box, win_env)
            box_db = 20.0 * np.log10(np.maximum(1e-7, box_env))
            active_box = box_db[box_db > -36.0]
            if len(active_box) < 32:
                out_cols.append(col)
                continue
            thr_db = float(np.percentile(active_box, 35))
            excess = np.maximum(0.0, box_db - thr_db)
            cut_db = np.minimum(float(max_cut_db), excess * 0.55).astype(np.float32)
            cs = np.concatenate(([0.0], np.cumsum(np.pad(cut_db, (pad_l, pad_r), mode="edge"), dtype=np.float64)))
            sm_cut = ((cs[win_sm : win_sm + len(col)] - cs[: len(col)]) / float(win_sm)).astype(np.float32)
            reduction = (1.0 - (10.0 ** (-sm_cut / 20.0))).astype(np.float32)
            out_cols.append((col - reduction * box).astype(np.float32))
        return np.stack(out_cols, axis=1)

    @classmethod
    def _apply_harmonic_exciter(
        cls,
        pcm: np.ndarray,
        sr: int,
        warmth: float,
        air: float,
    ) -> np.ndarray:
        """
        Gated parallel harmonic exciter: subtle even-order tube chest warmth (110–380 Hz ->
        220–650 Hz harmonics) and high-frequency vocal air synthesis (3.4–7.2 kHz -> >6.8 kHz),
        strictly gated to voiced speech so quiet pauses add zero hiss.
        """
        if (warmth <= 0.002 and air <= 0.002) or len(pcm) < int(0.2 * sr):
            return pcm
        from scipy.signal import butter, sosfilt

        nyq = 0.5 * float(sr)
        mono = np.mean(pcm, axis=1).astype(np.float32)
        env_db = 20.0 * np.log10(np.maximum(1e-7, cls._moving_rms(mono, int(round(0.045 * sr)))))
        gate_warm = np.clip((env_db - (-35.0)) / 8.0, 0.0, 1.0).astype(np.float32)
        gate_air = np.clip((env_db - (-30.0)) / 8.0, 0.0, 1.0).astype(np.float32)

        sos_lo_bp = butter(2, [110.0, min(380.0, nyq * 0.8)], btype="bandpass", fs=float(sr), output="sos")
        sos_lo_clean = butter(2, [95.0, min(650.0, nyq * 0.8)], btype="bandpass", fs=float(sr), output="sos")
        sos_hi_bp = butter(2, [3400.0, min(7200.0, nyq * 0.85)], btype="bandpass", fs=float(sr), output="sos")
        sos_hi_hp = butter(3, min(6800.0, nyq * 0.88), btype="highpass", fs=float(sr), output="sos")

        out_cols: List[np.ndarray] = []
        for c in range(pcm.shape[1]):
            col = pcm[:, c]
            acc = col.copy()
            if warmth > 0.002:
                lo_band = sosfilt(sos_lo_bp, col).astype(np.float32)
                lo_act = lo_band[env_db > -30.0]
                lo_scale = float(np.sqrt(np.mean(lo_act * lo_act))) + 1e-6 if len(lo_act) else 0.05
                z_lo = np.clip(lo_band / max(1e-4, lo_scale * 2.5), -1.5, 1.5)
                harm_lo = (0.35 * (z_lo * z_lo) - 0.12 * (z_lo * z_lo * z_lo)) * lo_scale * 2.5
                harm_lo = sosfilt(sos_lo_clean, harm_lo).astype(np.float32)
                acc = acc + float(warmth) * gate_warm * harm_lo
            if air > 0.002 and nyq > 8000.0:
                hi_band = sosfilt(sos_hi_bp, col).astype(np.float32)
                hi_act = hi_band[env_db > -30.0]
                hi_scale = float(np.sqrt(np.mean(hi_act * hi_act))) + 1e-6 if len(hi_act) else 0.02
                z_hi = np.clip(hi_band / max(1e-4, hi_scale * 2.2), -2.5, 2.5)
                harm_hi = (np.tanh(1.9 * z_hi) - 0.90 * z_hi) * hi_scale * 2.2
                harm_hi = sosfilt(sos_hi_hp, harm_hi).astype(np.float32)
                acc = acc + float(air) * gate_air * harm_hi
            out_cols.append(acc.astype(np.float32))
        return np.stack(out_cols, axis=1)

    @classmethod
    def _apply_studio_dsp_pcm(
        cls,
        pcm: np.ndarray,
        sr: int,
        cfg: CleanPresetConfig,
    ) -> Tuple[np.ndarray, List[str]]:
        """Runs Vocal Rider -> Dynamic De-Box -> Harmonic Warmth & Air Exciter on float32 PCM."""
        notes: List[str] = []
        cur = pcm
        if cfg.vocal_rider_db > 0.05:
            cur = cls._apply_vocal_rider(cur, sr, cfg.vocal_rider_db)
            notes.append(f"vocal_rider(+/-{cfg.vocal_rider_db:.1f}dB)")
        if cfg.dynamic_debox_db > 0.05:
            cur = cls._apply_dynamic_debox(cur, sr, cfg.dynamic_debox_db)
            notes.append(f"dyn_debox(-{cfg.dynamic_debox_db:.1f}dB)")
        if cfg.harmonic_warmth > 0.002 or cfg.harmonic_air > 0.002:
            cur = cls._apply_harmonic_exciter(cur, sr, cfg.harmonic_warmth, cfg.harmonic_air)
            notes.append(f"exciter(warm={cfg.harmonic_warmth:.2f},air={cfg.harmonic_air:.2f})")
        return cur, notes

    @classmethod
    def _apply_studio_air_floor(cls, wav_path: Path, floor_db: float) -> None:
        """
        Blends an imperceptible warm lowpassed (<=1.8 kHz) studio booth room-air bed strictly
        into deep silent pockets (< -62 dB) AFTER loudnorm so pauses never pump or drop
        into artificial -140 dB digital vacuums.
        """
        if floor_db >= 0.0 or floor_db <= -85.0:
            return
        from scipy.signal import butter, sosfilt

        pcm, sr, ch = _read_wav_f32(wav_path)
        if len(pcm) < int(0.1 * sr):
            return
        mono = np.mean(pcm, axis=1).astype(np.float32)
        env_db = 20.0 * np.log10(np.maximum(1e-7, cls._moving_rms(mono, int(round(0.050 * sr)))))
        quiet_mask = np.clip(((-58.0) - env_db) / 8.0, 0.0, 1.0).astype(np.float32)
        if not np.any(quiet_mask > 0.01):
            return
        rng = np.random.default_rng(1042)
        sos_lp = butter(2, min(1800.0, 0.4 * sr), btype="lowpass", fs=float(sr), output="sos")
        target_rms = float(10.0 ** (float(floor_db) / 20.0))
        out = pcm.copy()
        for c in range(ch):
            noise = sosfilt(sos_lp, rng.standard_normal(len(mono))).astype(np.float32)
            cur_rms = float(np.sqrt(np.mean(noise * noise))) + 1e-9
            noise *= target_rms / cur_rms
            out[:, c] = out[:, c] + quiet_mask * noise
        _write_wav_i16(wav_path, out, sr)

    @staticmethod
    def _apply_two_pass_loudnorm_wav(
        src_wav: Path,
        dst_wav: Path,
        *,
        ffmpeg: str,
        sample_rate: int,
        channels: int,
        target_lufs: float,
        target_tp_db: float,
        pre_af: str = "",
    ) -> None:
        """
        Studio two-pass linear EBU R128 loudness normalization + safety limiter
        (with optional dynamic `pre_af` such as `deesser`) avoiding noise-floor pumping.
        """
        lim = _db_to_linear(target_tp_db, lo=0.0625, hi=1.0)
        ln_base = f"loudnorm=I={target_lufs:.1f}:TP={target_tp_db:.1f}:LRA=11.0"
        af_p1 = f"{pre_af},{ln_base}:print_format=json" if pre_af else f"{ln_base}:print_format=json"
        p1 = subprocess.run(
            [
                ffmpeg, "-y", "-hide_banner", "-nostdin", "-i", str(src_wav),
                "-af", af_p1, "-f", "null", "-",
            ],
            stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.PIPE, check=True,
        )
        stderr_txt = p1.stderr.decode(errors="replace")
        matches = re.findall(r"\{[^{}]*\"input_i\"[^{}]*\}", stderr_txt, flags=re.DOTALL)
        af_ln = f"{ln_base}:linear=false"
        if matches:
            try:
                stats = json.loads(matches[-1])
                in_i = float(stats.get("input_i", -99.0))
                in_tp = float(stats.get("input_tp", -99.0))
                in_lra = float(stats.get("input_lra", 0.0))
                in_thr = float(stats.get("input_thresh", -70.0))
                offset = float(stats.get("target_offset", 0.0))
                if (
                    math.isfinite(in_i)
                    and in_i > -60.0
                    and math.isfinite(in_tp)
                    and math.isfinite(in_lra)
                    and math.isfinite(in_thr)
                    and math.isfinite(offset)
                ):
                    af_ln = (
                        f"{ln_base}:"
                        f"measured_I={in_i}:measured_TP={in_tp}:measured_LRA={in_lra}:"
                        f"measured_thresh={in_thr}:offset={offset}:linear=true"
                    )
            except (ValueError, TypeError):
                pass
        tail_af = f"{af_ln},alimiter=limit={lim:.5f}:attack=5.0:release=50.0:level=false"
        full_af = f"{pre_af},{tail_af}" if pre_af else tail_af
        subprocess.run(
            [
                ffmpeg, "-y", "-hide_banner", "-nostdin", "-i", str(src_wav),
                "-af", full_af,
                "-ar", str(sample_rate), "-ac", str(channels),
                "-c:a", "pcm_s16le", str(dst_wav),
            ],
            stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.PIPE, check=True,
        )

    @staticmethod
    def _dereverb_with_wpe(src_wav: Path, dst_wav: Path, cfg: CleanPresetConfig) -> None:
        """
        Suppresses untreated-room echo & late reflections via Weighted Prediction Error (`nara_wpe`),
        blended cleanly with `cfg.dereverb_wet` so the close-mic chest tone remains natural.
        """
        import nara_wpe.utils as wu
        import nara_wpe.wpe as wpe

        pcm, sr, ch = _read_wav_f32(src_wav)
        if len(pcm) < sr // 2 or cfg.dereverb_wet <= 0.01:
            _write_wav_f32(dst_wav, pcm, sr)
            return

        size = 2048 if sr >= 32000 else 1024
        shift = size // 4
        wet = max(0.0, min(1.0, float(cfg.dereverb_wet)))
        out_cols: List[np.ndarray] = []
        for c in range(ch):
            col = pcm[:, c]
            Y = wu.stft(col[None, :], size=size, shift=shift).transpose(2, 0, 1)  # (F, 1, T)
            Z = wpe.wpe(Y, taps=12, delay=3, iterations=3)
            z_time = wu.istft(Z.transpose(1, 2, 0), size=size, shift=shift)[0][: len(col)].astype(np.float32)
            blended = (wet * z_time + (1.0 - wet) * col).astype(np.float32)
            out_cols.append(blended)
        _write_wav_f32(dst_wav, np.stack(out_cols, axis=1), sr)

    @classmethod
    def _denoise_with_rnnoise(cls, src_wav: Path, dst_wav: Path) -> None:
        """
        Suppresses mic & room hiss natively using Mozilla RNNoise (`pyrnnoise`) at 48 kHz
        with a speech-onset safety guard (falling back smoothly to profiled `noisereduce`
        on cold-start/post-silence active voice frames if RNNoise ever over-attenuates an onset)
        plus an imperceptible -68 dB studio comfort floor preventing digital zero dropouts.
        """
        import pyrnnoise

        pcm, sr, ch = _read_wav_f32(src_wav)
        if len(pcm) == 0:
            _write_wav_f32(dst_wav, pcm, sr)
            return

        work_sr = 48000
        need_resamp = (sr != work_sr)
        out_cols: List[np.ndarray] = []

        def _resample_1d(arr_in: np.ndarray, src_sr: int, dst_sr: int) -> np.ndarray:
            if len(arr_in) == 0 or src_sr == dst_sr:
                return arr_in
            try:
                import soxr
                return np.ascontiguousarray(soxr.resample(arr_in, src_sr, dst_sr), dtype=np.float32)
            except ImportError:
                n_out = max(1, int(round(len(arr_in) * (float(dst_sr) / float(src_sr)))))
                return np.interp(
                    np.linspace(0.0, len(arr_in) - 1, n_out),
                    np.arange(len(arr_in)),
                    arr_in,
                ).astype(np.float32)

        for c in range(ch):
            col = pcm[:, c]
            orig_len = len(col)

            if need_resamp:
                col_48 = _resample_1d(col, sr, work_sr)
            else:
                col_48 = col

            if len(col_48) < 480:
                out_cols.append(col)
                continue

            denoiser = pyrnnoise.RNNoise(sample_rate=work_sr)
            i16 = np.clip(np.round(col_48 * 32767.0), -32768, 32767).astype(np.int16)
            chunks = [frm for _, frm in denoiser.denoise_chunk(i16, partial=True)]
            if chunks:
                clean_48 = np.concatenate(chunks, axis=-1).reshape(-1).astype(np.float32) / 32768.0
                if len(clean_48) < len(col_48):
                    clean_48 = np.pad(clean_48, (0, len(col_48) - len(clean_48)))
                else:
                    clean_48 = clean_48[: len(col_48)]
            else:
                clean_48 = col_48

            # Speech-onset protection: check 10ms frames where strong input speech (>= -34 dB)
            # suffered > 4.5 dB attenuation (RNNoise cold-start lag after digital zeros).
            hop = 480
            n_f = len(col_48) // hop
            if n_f > 2:
                in_blk = col_48[: n_f * hop].reshape(n_f, hop)
                out_blk = clean_48[: n_f * hop].reshape(n_f, hop)
                in_db = 20.0 * np.log10(np.maximum(1e-7, np.sqrt(np.mean(in_blk * in_blk, axis=1))))
                out_db = 20.0 * np.log10(np.maximum(1e-7, np.sqrt(np.mean(out_blk * out_blk, axis=1))))
                bad = (in_db >= -34.0) & (out_db < in_db - 4.5)
                if np.any(bad):
                    if _has_noisereduce():
                        import noisereduce as nr
                        prof = cls._extract_noise_profile(col_48, work_sr)
                        nr_kw: Dict[str, Any] = {
                            "y": col_48, "sr": work_sr, "stationary": True,
                            "prop_decrease": 0.80, "n_fft": 2048,
                        }
                        if prof is not None:
                            nr_kw["y_noise"] = prof
                        safe_48 = nr.reduce_noise(**nr_kw).astype(np.float32)[: len(col_48)]
                    else:
                        safe_48 = col_48
                    # Expand protection by +-30ms and smooth blend window over 40ms
                    bad_samp = np.repeat(bad, hop)
                    if len(bad_samp) < len(col_48):
                        bad_samp = np.pad(bad_samp, (0, len(col_48) - len(bad_samp)))
                    dil_n = int(round(0.060 * work_sr))
                    kern = np.ones(max(3, dil_n), dtype=np.float32)
                    blend = np.convolve(bad_samp.astype(np.float32), kern, mode="same")
                    blend = np.clip(blend > 0.5, 0.0, 1.0).astype(np.float32)
                    sm_n = int(round(0.040 * work_sr))
                    sm_k = np.hanning(max(3, sm_n)).astype(np.float32)
                    sm_k /= float(np.sum(sm_k))
                    blend = np.convolve(blend, sm_k, mode="same")
                    blend = np.clip(blend, 0.0, 1.0)
                    clean_48 = (blend * safe_48 + (1.0 - blend) * clean_48).astype(np.float32)

            if need_resamp:
                col_out = _resample_1d(clean_48, work_sr, sr)[:orig_len]
                if len(col_out) < orig_len:
                    col_out = np.pad(col_out, (0, orig_len - len(col_out)))
            else:
                col_out = clean_48[:orig_len]
            out_cols.append(col_out)

        _write_wav_f32(dst_wav, np.stack(out_cols, axis=1), sr)

    @classmethod
    def _denoise_hybrid_studio(cls, src_wav: Path, dst_wav: Path, cfg: CleanPresetConfig) -> None:
        """
        Studio-natural hybrid denoiser combining human warmth with neural pause silence:
        active speech frames (>= -36 dB) use wide-mask stationary spectral smoothing
        (`noisereduce` with 900 Hz / 120 ms smoothing -> zero vocoder/robot warble),
        while inter-word pauses (< -46 dB) smoothly feather into Mozilla RNNoise
        so background room hiss disappears without altering vocal timbre.
        """
        import noisereduce as nr

        pcm, sr, ch = _read_wav_f32(src_wav)
        if len(pcm) == 0:
            _write_wav_f32(dst_wav, pcm, sr)
            return

        rn_tmp = dst_wav.with_name(f"{dst_wav.stem}_rn_pauses.wav")
        try:
            cls._denoise_with_rnnoise(src_wav, rn_tmp)
            rn_pcm, _, _ = _read_wav_f32(rn_tmp)
        finally:
            rn_tmp.unlink(missing_ok=True)

        win = max(64, int(round(0.070 * sr)))
        kern = np.ones(win, dtype=np.float32) / float(win)
        out_cols: List[np.ndarray] = []

        for c in range(ch):
            col = pcm[:, c]
            rn_col = rn_pcm[:, c] if len(rn_pcm) == len(col) else col
            prof = cls._extract_noise_profile(col, sr)
            nr_kw: Dict[str, Any] = {
                "y": col,
                "sr": sr,
                "stationary": True,
                "prop_decrease": min(0.76, max(0.55, float(cfg.nr_prop_decrease))),
                "n_fft": 2048,
                "win_length": 1024,
                "hop_length": 256,
                "freq_mask_smooth_hz": 900,
                "time_mask_smooth_ms": 120,
            }
            if prof is not None:
                nr_kw["y_noise"] = prof
            nr_col = np.ascontiguousarray(nr.reduce_noise(**nr_kw), dtype=np.float32)[: len(col)]

            # Envelope computed on denoised nr_col separates speech (-12..-30 dB)
            # cleanly from quiet room tails (-52..-62 dB) with zero hysteresis pumping.
            env = np.sqrt(np.maximum(0.0, np.convolve(nr_col * nr_col, kern, mode="same")))
            env_db = 20.0 * np.log10(np.maximum(1e-7, env))
            speech_w = np.clip((env_db - (-46.0)) / 10.0, 0.0, 1.0).astype(np.float32)
            blended = (speech_w * nr_col + (1.0 - speech_w) * rn_col).astype(np.float32)
            out_cols.append(blended)

        _write_wav_f32(dst_wav, np.stack(out_cols, axis=1), sr)

    @staticmethod
    def _extract_noise_profile(col: np.ndarray, sr: int) -> Optional[np.ndarray]:
        """
        Extracts genuine room-tone/mic-hiss blocks (ignoring digital zero padding `< -75 dB`
        and spoken words, sampling p8..p32 of quiet non-zero blocks) for solid de-hissing.
        """
        hop = max(64, int(round(0.020 * sr)))
        n_blocks = len(col) // hop
        if n_blocks < 20:
            return None
        blocks = col[: n_blocks * hop].reshape(n_blocks, hop)
        rms = np.sqrt(np.mean(blocks * blocks, axis=1))
        rms_db = 20.0 * np.log10(np.maximum(1e-7, rms))
        nz = np.flatnonzero((rms_db > -75.0) & (rms_db < -26.0))
        if len(nz) < 12:
            return None
        order = nz[np.argsort(rms_db[nz])]
        lo_i = max(0, int(0.08 * len(order)))
        hi_i = max(lo_i + 10, min(len(order), int(0.32 * len(order))))
        quiet_idx = order[lo_i:hi_i]
        return np.ascontiguousarray(blocks[quiet_idx].reshape(-1), dtype=np.float32)

    @staticmethod
    def _denoise_with_noisereduce(src_wav: Path, dst_wav: Path, cfg: CleanPresetConfig) -> None:
        """
        Runs noise-profiled two-stage spectral gating via ``noisereduce``:
        Stage A strips steady broadband mic/room hiss using non-zero quiet room blocks;
        Stage B (when `not cfg.nr_stationary`) tames residual varying shimmer smoothly.
        """
        import noisereduce as nr

        pcm, sr, ch = _read_wav_f32(src_wav)
        if len(pcm) == 0:
            _write_wav_f32(dst_wav, pcm, sr)
            return
        cleaned_cols: List[np.ndarray] = []
        for c in range(ch):
            col = pcm[:, c]
            if len(col) >= max(1024, sr // 10):
                y_noise = NarrationCleaner._extract_noise_profile(col, sr)
                col = nr.reduce_noise(
                    y=col,
                    y_noise=y_noise,
                    sr=sr,
                    prop_decrease=cfg.nr_prop_decrease,
                    stationary=True,
                    n_std_thresh_stationary=1.05,
                    n_fft=2048,
                    freq_mask_smooth_hz=650,
                    time_mask_smooth_ms=75,
                )
                if not cfg.nr_stationary and cfg.nr_prop_decrease > 0.5:
                    col = nr.reduce_noise(
                        y=col,
                        sr=sr,
                        prop_decrease=min(0.78, cfg.nr_prop_decrease * 0.85),
                        stationary=False,
                        n_fft=2048,
                        freq_mask_smooth_hz=600,
                        time_mask_smooth_ms=80,
                    )
            cleaned_cols.append(col[: len(pcm)])
        out = np.stack(cleaned_cols, axis=1)
        _write_wav_f32(dst_wav, out, sr)

    def tighten_silences(
        self,
        input_path: Union[str, os.PathLike],
        output_path: Optional[Union[str, os.PathLike]] = None,
        *,
        preset: Union[str, SilenceTightenConfig] = "explainer",
        cuts_report_path: Optional[Union[str, os.PathLike]] = None,
    ) -> SilenceCutReport:
        """
        Standalone studio silence tightening on ``input_path`` -> ``output_path``
        (defaults to ``<stem>_tight.wav``), preserving breaths, consonant tails,
        room-tone crossfades, and non-destructive source files.
        """
        src = Path(input_path)
        if not src.exists():
            raise FileNotFoundError(f"Input audio file not found: {src}")

        s_cfg = self.resolve_silence_preset(preset)
        dst = Path(output_path) if output_path is not None else src.with_name(f"{src.stem}_tight.wav")
        dst.parent.mkdir(parents=True, exist_ok=True)
        if dst.resolve() == src.resolve():
            raise ValueError("Refusing to overwrite source audio; specify a distinct output_path.")

        try:
            pcm, sr, ch = _read_wav_f32(src) if src.suffix.lower() == ".wav" else (None, self.sample_rate, self.channels)
        except (wave.Error, ValueError, EOFError):
            pcm, sr, ch = None, self.sample_rate, self.channels
        if pcm is None or sr != self.sample_rate or ch != self.channels:
            ffmpeg = shutil.which("ffmpeg")
            if not ffmpeg:
                raise FileNotFoundError("ffmpeg is required to decode non-WAV audio for silence tightening.")
            with tempfile.TemporaryDirectory() as tmp_dir:
                dec = Path(tmp_dir) / "decoded.wav"
                subprocess.run(
                    [
                        ffmpeg, "-y", "-hide_banner", "-nostdin", "-i", str(src),
                        "-ar", str(self.sample_rate), "-ac", str(self.channels),
                        "-c:a", "pcm_s16le", str(dec),
                    ],
                    stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.PIPE, check=True,
                )
                pcm, sr, _ = _read_wav_f32(dec)

        out_pcm, cut_report = _tighten_silence_pcm(
            pcm, sr, s_cfg, input_path=str(src), output_path=str(dst),
        )
        _write_wav_i16(dst, out_pcm, sr)
        if cuts_report_path is not None:
            cut_report.save(cuts_report_path)
        return cut_report

    def clean(
        self,
        input_path: Union[str, os.PathLike],
        output_path: Optional[Union[str, os.PathLike]] = None,
        *,
        preset: Union[str, CleanPresetConfig] = "crisp",
        silence_preset: Union[str, SilenceTightenConfig] = "off",
        denoise_backend: str = "auto",
        dsp_backend: str = "auto",
        dereverb: Optional[bool] = None,
        remove_fillers: Optional[bool] = None,
        target_lufs: Optional[float] = None,
        target_tp_db: Optional[float] = None,
        cuts_report_path: Optional[Union[str, os.PathLike]] = None,
    ) -> CleanAudioReport:
        """
        Cleans ``input_path`` into ``output_path`` (defaults to ``<stem>_clean.wav``)
        using high-pass + declick -> WPE de-reverb -> RNNoise/noisereduce -> studio silence
        tightening -> Pedalboard broadcast booth EQ/compressor -> two-pass linear loudnorm.
        """
        ffmpeg = shutil.which("ffmpeg")
        if not ffmpeg:
            raise FileNotFoundError("ffmpeg is required for narration cleaning.")

        src = Path(input_path)
        if not src.exists():
            raise FileNotFoundError(f"Input audio file not found: {src}")

        cfg = self.resolve_preset(preset)
        s_cfg = self.resolve_silence_preset(silence_preset)
        dst = Path(output_path) if output_path is not None else src.with_name(f"{src.stem}_clean.wav")
        dst.parent.mkdir(parents=True, exist_ok=True)
        if dst.resolve() == src.resolve():
            raise ValueError("Refusing to overwrite source audio; specify a distinct output_path.")

        backend_req = str(denoise_backend).strip().lower()
        chosen_denoise = "off"
        if cfg.name != "off" and cfg.nr_prop_decrease > 0.0:
            if backend_req in ("studio_hybrid", "hybrid"):
                if not (_has_pyrnnoise() and _has_noisereduce()):
                    raise ImportError("studio_hybrid requires pyrnnoise and noisereduce.")
                chosen_denoise = "studio_hybrid"
            elif backend_req in ("rnnoise", "pyrnnoise"):
                if not _has_pyrnnoise():
                    raise ImportError("pyrnnoise is not installed. Run: pip install pyrnnoise")
                chosen_denoise = "rnnoise"
            elif backend_req == "noisereduce":
                if not _has_noisereduce():
                    raise ImportError("noisereduce is not installed. Run: pip install noisereduce")
                chosen_denoise = "noisereduce"
            elif backend_req in ("ffmpeg", "afftdn", "ffmpeg_afftdn"):
                chosen_denoise = "ffmpeg_afftdn"
            else:
                if _has_pyrnnoise() and _has_noisereduce():
                    chosen_denoise = "studio_hybrid"
                elif _has_pyrnnoise():
                    chosen_denoise = "rnnoise"
                elif _has_noisereduce():
                    chosen_denoise = "noisereduce"
                else:
                    chosen_denoise = "ffmpeg_afftdn"

        use_wpe = (cfg.name != "off") and ((cfg.dereverb and _has_wpe()) if dereverb is None else bool(dereverb))
        if dereverb is True and not _has_wpe():
            raise ImportError("nara-wpe is not installed. Run: pip install nara-wpe")

        dsp_req = str(dsp_backend).strip().lower()
        if dsp_req == "pedalboard":
            if not _has_pedalboard():
                raise ImportError("pedalboard is not installed. Run: pip install pedalboard")
            use_pb = cfg.name != "off"
        elif dsp_req == "ffmpeg":
            use_pb = False
        else:
            use_pb = cfg.name != "off" and _has_pedalboard()
        active_dsp = "off" if cfg.name == "off" else ("pedalboard" if use_pb else "ffmpeg")

        cut_report: Optional[SilenceCutReport] = None
        cuts_saved_path = ""

        with tempfile.TemporaryDirectory() as tmp_dir:
            tmp = Path(tmp_dir)
            raw_wav = tmp / "decoded.wav"
            subprocess.run(
                [
                    ffmpeg, "-y", "-hide_banner", "-nostdin", "-i", str(src),
                    "-ar", str(self.sample_rate), "-ac", str(self.channels),
                    "-c:a", "pcm_f32le", str(raw_wav),
                ],
                stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.PIPE, check=True,
            )
            _, _, dur_in, in_rms_db, in_peak_db = _measure_pcm_metrics(raw_wav)

            stage_input = raw_wav
            afftdn_pending = False
            hp_pending = cfg.name != "off" and cfg.highpass_hz > 0.0
            declick_pending = cfg.name != "off" and cfg.declick

            # Strip sub-80Hz mic rumble & mouth clicks BEFORE noise profiling/denoising so
            # low-end rumble never skews spectral noise floor estimation.
            if cfg.name != "off" and (hp_pending or declick_pending):
                early_filters: List[str] = []
                if hp_pending:
                    early_filters.append(f"highpass=f={cfg.highpass_hz:.1f}")
                    hp_pending = False
                if declick_pending:
                    early_filters.append("adeclick=w=55:o=75:a=2:t=2")
                    declick_pending = False
                early_wav = tmp / "early_hpf.wav"
                subprocess.run(
                    [
                        ffmpeg, "-y", "-hide_banner", "-nostdin", "-i", str(stage_input),
                        "-af", ",".join(early_filters),
                        "-ar", str(self.sample_rate), "-ac", str(self.channels),
                        "-c:a", "pcm_f32le", str(early_wav),
                    ],
                    stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.PIPE, check=True,
                )
                stage_input = early_wav

            if use_wpe:
                wpe_wav = tmp / "dereverb.wav"
                self._dereverb_with_wpe(stage_input, wpe_wav, cfg)
                stage_input = wpe_wav

            pre_denoise_wav = stage_input
            if chosen_denoise == "off":
                active_backend = "off"
            elif chosen_denoise == "studio_hybrid":
                hy_wav = tmp / "studio_hybrid.wav"
                self._denoise_hybrid_studio(stage_input, hy_wav, cfg)
                stage_input = hy_wav
                active_backend = "studio_hybrid+wpe" if use_wpe else "studio_hybrid"
            elif chosen_denoise == "rnnoise":
                rn_wav = tmp / "rnnoise.wav"
                self._denoise_with_rnnoise(stage_input, rn_wav)
                stage_input = rn_wav
                active_backend = "rnnoise+wpe" if use_wpe else "rnnoise"
            elif chosen_denoise == "noisereduce":
                nr_wav = tmp / "denoised.wav"
                self._denoise_with_noisereduce(stage_input, nr_wav, cfg)
                stage_input = nr_wav
                active_backend = "noisereduce+wpe" if use_wpe else "noisereduce"
            else:
                active_backend = "ffmpeg_afftdn+wpe" if use_wpe else "ffmpeg_afftdn"
                afftdn_pending = cfg.afftdn_nr > 0.0

            # Pre-apply FFmpeg afftdn fallback in float32 before silence detection so
            # room hiss doesn't skew VAD/RMS bounds, duck hesitation breaths/uhs when
            # requested, tighten pauses cleanly, then run EQ/Compressor/De-Esser/Loudnorm.
            do_fillers = s_cfg.remove_fillers if remove_fillers is None else bool(remove_fillers)
            if s_cfg.enabled or do_fillers:
                pre_filters: List[str] = []
                if afftdn_pending:
                    pre_filters.append(f"afftdn=nr={cfg.afftdn_nr:.2f}:nf={cfg.afftdn_nf:.1f}:tn=1")
                    afftdn_pending = False
                if pre_filters:
                    pre_wav = tmp / "pre_tighten.wav"
                    subprocess.run(
                        [
                            ffmpeg, "-y", "-hide_banner", "-nostdin", "-i", str(stage_input),
                            "-af", ",".join(pre_filters),
                            "-ar", str(self.sample_rate), "-ac", str(self.channels),
                            "-c:a", "pcm_f32le", str(pre_wav),
                        ],
                        stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.PIPE, check=True,
                    )
                    stage_input = pre_wav

                pcm_pre, sr_pre, _ = _read_wav_f32(stage_input)
                filler_spans: List[Tuple[float, float]] = []
                if do_fillers:
                    det_pcm = None
                    if pre_denoise_wav != stage_input and pre_denoise_wav.exists():
                        p_det, sr_det, _ = _read_wav_f32(pre_denoise_wav)
                        if sr_det == sr_pre and len(p_det) == len(pcm_pre):
                            det_pcm = p_det
                    pcm_pre, filler_spans = _duck_hesitations_pcm(
                        pcm_pre, sr_pre, return_spans=True, detect_pcm=det_pcm,
                    )
                if s_cfg.enabled:
                    pcm_tight, cut_report = _tighten_silence_pcm(
                        pcm_pre, sr_pre, s_cfg, input_path=str(src), output_path=str(dst),
                        filler_spans_s=filler_spans,
                    )
                    if cuts_report_path is not None:
                        saved = cut_report.save(cuts_report_path)
                        cuts_saved_path = str(saved)
                else:
                    pcm_tight = pcm_pre
                tight_wav = tmp / "tightened.wav"
                _write_wav_f32(tight_wav, pcm_tight, sr_pre)
                stage_input = tight_wav

            if cfg.name == "off":
                filtergraph = "anull"
                subprocess.run(
                    [
                        ffmpeg, "-y", "-hide_banner", "-nostdin", "-i", str(stage_input),
                        "-af", filtergraph,
                        "-ar", str(self.sample_rate), "-ac", str(self.channels),
                        "-c:a", "pcm_s16le", str(dst),
                    ],
                    stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.PIPE, check=True,
                )
            elif use_pb:
                # Run any remaining FFmpeg-only pre-clean (afftdn/HPF/adeclick), then process
                # EQ, NoiseGate, Compressor & Limiter natively in C++ JUCE Pedalboard.
                pre_pb_filters: List[str] = []
                if afftdn_pending:
                    pre_pb_filters.append(f"afftdn=nr={cfg.afftdn_nr:.2f}:nf={cfg.afftdn_nf:.1f}")
                    afftdn_pending = False
                if hp_pending:
                    pre_pb_filters.append(f"highpass=f={cfg.highpass_hz:.1f}")
                    hp_pending = False
                if declick_pending:
                    pre_pb_filters.append("adeclick=w=55:o=75:a=2:t=2")
                    declick_pending = False
                if pre_pb_filters:
                    pre_pb_wav = tmp / "pre_pb.wav"
                    subprocess.run(
                        [
                            ffmpeg, "-y", "-hide_banner", "-nostdin", "-i", str(stage_input),
                            "-af", ",".join(pre_pb_filters),
                            "-ar", str(self.sample_rate), "-ac", str(self.channels),
                            "-c:a", "pcm_f32le", str(pre_pb_wav),
                        ],
                        stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.PIPE, check=True,
                    )
                    stage_input = pre_pb_wav

                pcm_in, sr_in, _ = _read_wav_f32(stage_input)
                pcm_dsp, dsp_notes = self._apply_studio_dsp_pcm(pcm_in, sr_in, cfg)
                tp = cfg.target_tp_db if target_tp_db is None else float(target_tp_db)
                lufs = cfg.target_lufs if target_lufs is None else float(target_lufs)
                pcm_pb, pb_desc = self._condition_with_pedalboard(
                    pcm_dsp, sr_in, cfg,
                    include_highpass=False,
                    enable_expander=(chosen_denoise not in ("rnnoise", "studio_hybrid")),
                    target_tp_db=tp,
                )
                pb_wav = tmp / "pedalboard_cond.wav"
                _write_wav_f32(pb_wav, pcm_pb, sr_in)
                deess_af = (
                    f"deesser=i={min(1.0, cfg.deess_intensity):.2f}:m=0.4:f=0.6:s=o"
                    if cfg.deess_intensity > 0.01 else ""
                )
                self._apply_two_pass_loudnorm_wav(
                    pb_wav, dst, ffmpeg=ffmpeg,
                    sample_rate=self.sample_rate, channels=self.channels,
                    target_lufs=lufs, target_tp_db=tp, pre_af=deess_af,
                )
                if cfg.studio_air_floor_db < 0.0:
                    self._apply_studio_air_floor(dst, cfg.studio_air_floor_db)
                    dsp_notes.append(f"studio_air({cfg.studio_air_floor_db:.0f}dB)")
                pre_str = f"{','.join(pre_pb_filters)} -> " if pre_pb_filters else ""
                dsp_str = f"{' -> '.join(dsp_notes)} -> " if dsp_notes else ""
                deess_str = f" -> {deess_af}" if deess_af else ""
                filtergraph = f"{pre_str}{dsp_str}{pb_desc}{deess_str} -> loudnorm(I={lufs:.1f},TP={tp:.1f},linear=true)"
            else:
                pcm_in, sr_in, _ = _read_wav_f32(stage_input)
                pcm_dsp, dsp_notes = self._apply_studio_dsp_pcm(pcm_in, sr_in, cfg)
                if dsp_notes:
                    dsp_wav = tmp / "studio_dsp.wav"
                    _write_wav_f32(dsp_wav, pcm_dsp, sr_in)
                    stage_input = dsp_wav
                cond_graph = self.build_filtergraph(
                    cfg,
                    include_afftdn=afftdn_pending,
                    include_highpass=hp_pending,
                    include_declick=declick_pending,
                    include_loudnorm=False,
                    sample_rate=sr_in,
                )
                cond_wav = tmp / "conditioned.wav"
                subprocess.run(
                    [
                        ffmpeg, "-y", "-hide_banner", "-nostdin", "-i", str(stage_input),
                        "-af", cond_graph,
                        "-ar", str(self.sample_rate), "-ac", str(self.channels),
                        "-c:a", "pcm_f32le", str(cond_wav),
                    ],
                    stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.PIPE, check=True,
                )
                lufs = cfg.target_lufs if target_lufs is None else float(target_lufs)
                tp = cfg.target_tp_db if target_tp_db is None else float(target_tp_db)
                self._apply_two_pass_loudnorm_wav(
                    cond_wav, dst, ffmpeg=ffmpeg,
                    sample_rate=self.sample_rate, channels=self.channels,
                    target_lufs=lufs, target_tp_db=tp,
                )
                if cfg.studio_air_floor_db < 0.0:
                    self._apply_studio_air_floor(dst, cfg.studio_air_floor_db)
                    dsp_notes.append(f"studio_air({cfg.studio_air_floor_db:.0f}dB)")
                dsp_str = f"{' -> '.join(dsp_notes)} -> " if dsp_notes else ""
                filtergraph = f"{dsp_str}{cond_graph},loudnorm(I={lufs:.1f},TP={tp:.1f},linear=true)"

        sr_out, ch_out, dur_out, out_rms_db, out_peak_db = _measure_pcm_metrics(dst)
        return CleanAudioReport(
            input_path=str(src),
            output_path=str(dst),
            preset=cfg.name,
            denoise_backend=active_backend,
            sample_rate=sr_out,
            channels=ch_out,
            duration_s=round(dur_out or dur_in, 4),
            input_rms_db=in_rms_db,
            output_rms_db=out_rms_db,
            input_peak_db=in_peak_db,
            output_peak_db=out_peak_db,
            filtergraph=filtergraph,
            input_duration_s=round(dur_in, 4),
            silence_preset=s_cfg.name if s_cfg.enabled else "off",
            silence_removed_s=round(cut_report.removed_total_s, 4) if cut_report else 0.0,
            silence_cuts_count=len(cut_report.cuts) if cut_report else 0,
            cuts_report_path=cuts_saved_path,
            dsp_backend=active_dsp,
        )


def clean_narration_audio(
    input_path: Union[str, os.PathLike],
    output_path: Optional[Union[str, os.PathLike]] = None,
    preset: Union[str, CleanPresetConfig] = "crisp",
    silence_preset: Union[str, SilenceTightenConfig] = "off",
    denoise_backend: str = "auto",
    dsp_backend: str = "auto",
    remove_fillers: Optional[bool] = None,
    target_lufs: Optional[float] = None,
    target_tp_db: Optional[float] = None,
    cuts_report_path: Optional[Union[str, os.PathLike]] = None,
    sample_rate: int = CLEAN_SAMPLE_RATE,
    channels: int = 1,
) -> CleanAudioReport:
    """Convenience entry point to clean (and optionally silence-tighten) voiceover audio."""
    return NarrationCleaner(sample_rate=sample_rate, channels=channels).clean(
        input_path=input_path,
        output_path=output_path,
        preset=preset,
        silence_preset=silence_preset,
        denoise_backend=denoise_backend,
        dsp_backend=dsp_backend,
        remove_fillers=remove_fillers,
        target_lufs=target_lufs,
        target_tp_db=target_tp_db,
        cuts_report_path=cuts_report_path,
    )


def tighten_narration_audio(
    input_path: Union[str, os.PathLike],
    output_path: Optional[Union[str, os.PathLike]] = None,
    preset: Union[str, SilenceTightenConfig] = "explainer",
    cuts_report_path: Optional[Union[str, os.PathLike]] = None,
    sample_rate: int = CLEAN_SAMPLE_RATE,
    channels: int = 1,
) -> SilenceCutReport:
    """Standalone helper to tighten silences on an audio file with room-tone crossfades."""
    return NarrationCleaner(sample_rate=sample_rate, channels=channels).tighten_silences(
        input_path=input_path,
        output_path=output_path,
        preset=preset,
        cuts_report_path=cuts_report_path,
    )


def _analyze_mono_pcm(col: np.ndarray, sr: int) -> ClientAudioBaseline:
    """
    Measures raw noise floor, SNR, fundamental pitch, active spectral balance,
    and room decay ratio from a mono float32 recording.
    """
    if len(col) < max(64, int(0.2 * sr)):
        return ClientAudioBaseline(
            raw_snr_db=35.0, raw_noise_floor_db=-50.0, raw_active_rms_db=-18.0,
            raw_chest_db=12.0, raw_box_db=24.0, raw_air_db=8.0,
            estimated_f0_hz=175.0, estimated_reverb_ratio=0.15,
        )

    hop = max(64, int(round(0.020 * sr)))
    n_blk = len(col) // hop
    blocks = col[: n_blk * hop].reshape(n_blk, hop)
    rms = np.sqrt(np.mean(blocks * blocks, axis=1))
    rms_db = 20.0 * np.log10(np.maximum(1e-7, rms))

    nz_quiet = rms_db[(rms_db > -82.0) & (rms_db < -28.0)]
    noise_floor_db = float(np.percentile(nz_quiet, 12)) if len(nz_quiet) >= 6 else -68.0
    active_mask = rms_db > max(-32.0, noise_floor_db + 14.0)
    if np.any(active_mask):
        act_blocks = blocks[active_mask]
    else:
        med_mask = rms_db > np.median(rms_db)
        act_blocks = blocks[med_mask] if np.any(med_mask) else blocks
    act = act_blocks.reshape(-1) if len(act_blocks) > 0 else col
    active_rms_db = 20.0 * np.log10(max(1e-7, float(np.sqrt(np.mean(act * act)))))
    snr_db = active_rms_db - noise_floor_db

    # Spectral bands on active speech frames
    N = 4096 if len(act) >= 4096 else max(512, 1 << int(math.floor(math.log2(max(512, len(act))))))
    n_spec = len(act) // N
    if n_spec >= 1:
        spec_blk = act[: n_spec * N].reshape(n_spec, N) * np.hanning(N)[None, :]
        pwr = np.mean(np.abs(np.fft.rfft(spec_blk, axis=1)) ** 2, axis=0)
        fr = np.fft.rfftfreq(N, 1.0 / float(sr))
        chest_db = 10.0 * np.log10(max(1e-12, float(np.mean(pwr[(fr >= 80) & (fr < 200)]))))
        box_db = 10.0 * np.log10(max(1e-12, float(np.mean(pwr[(fr >= 400) & (fr < 1000)]))))
        air_db = 10.0 * np.log10(max(1e-12, float(np.mean(pwr[(fr >= 3500) & (fr < 7500)]))))
    else:
        chest_db, box_db, air_db = 10.0, 22.0, 6.0

    # Fundamental F0 estimation via autocorrelation over 75..310 Hz on voiced frames
    f0_vals: List[float] = []
    lag_min = max(4, int(sr / 310.0))
    lag_max = min(hop * 2 - 4, int(sr / 75.0))
    win_p = max(lag_max + 8, int(round(0.032 * sr)))
    step_p = max(1, int(round(0.040 * sr)))
    for i in range(0, len(act) - win_p, step_p):
        seg = act[i : i + win_p]
        ac = np.correlate(seg, seg, mode="full")[len(seg) - 1 :]
        if ac[0] <= 1e-8 or lag_max <= lag_min:
            continue
        sub = ac[lag_min:lag_max]
        pk_i = int(np.argmax(sub))
        if sub[pk_i] / ac[0] > 0.48:
            f0_vals.append(float(sr) / float(lag_min + pk_i))
        if len(f0_vals) >= 120:
            break
    est_f0 = float(np.median(f0_vals)) if len(f0_vals) >= 5 else 170.0

    # Reverb/tail decay ratio: median residual energy 60..140ms after sharp speech offsets
    tail_ratios: List[float] = []
    for k in range(2, len(rms_db) - 7):
        if rms_db[k] > active_rms_db - 6.0 and rms_db[k + 1] < rms_db[k] - 8.0 and rms_db[k + 3] < rms_db[k] - 10.0:
            ratio = float(np.mean(rms[k + 3 : k + 7])) / max(1e-6, float(rms[k]))
            tail_ratios.append(ratio)
    reverb_ratio = float(np.median(tail_ratios)) if tail_ratios else 0.14

    return ClientAudioBaseline(
        raw_snr_db=round(float(snr_db), 2),
        raw_noise_floor_db=round(float(noise_floor_db), 2),
        raw_active_rms_db=round(float(active_rms_db), 2),
        raw_chest_db=round(float(chest_db), 2),
        raw_box_db=round(float(box_db), 2),
        raw_air_db=round(float(air_db), 2),
        estimated_f0_hz=round(float(est_f0), 1),
        estimated_reverb_ratio=round(float(reverb_ratio), 4),
    )


def analyze_raw_audio(audio_path: Union[str, os.PathLike]) -> ClientAudioBaseline:
    """Decodes ``audio_path`` at 48 kHz mono and returns its raw acoustic baseline."""
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        raise FileNotFoundError("ffmpeg is required for audio profiling.")
    src = Path(audio_path)
    if not src.exists():
        raise FileNotFoundError(f"Audio file not found: {src}")
    with tempfile.TemporaryDirectory() as tmp_dir:
        wav_p = Path(tmp_dir) / "probe.wav"
        subprocess.run(
            [ffmpeg, "-v", "error", "-y", "-i", str(src), "-ar", "48000", "-ac", "1", "-c:a", "pcm_f32le", str(wav_p)],
            stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.PIPE, check=True,
        )
        pcm, sr, _ = _read_wav_f32(wav_p)
    return _analyze_mono_pcm(pcm[:, 0] if pcm.ndim == 2 else pcm, sr)


def profile_client_audio(
    audio_path: Union[str, os.PathLike],
    *,
    client_name: str = "",
    silence_mode: str = "explainer",
    remove_fillers: bool = True,
    source_type: str = "auto",
    save_path: Optional[Union[str, os.PathLike]] = None,
    notes: str = "",
) -> ClientAudioProfile:
    """
    Analyzes a client's raw voice recording and builds a calibrated ``ClientAudioProfile``
    (pitch-adapted HPF & proximity, LTAS-scaled de-box & warmth/air exciter, SNR-adapted
    denoising & room de-reverb, and silence tightening parameters), optionally saving to disk.
    Pass ``source_type="tts"`` (or leave ``"auto"`` for studio-dry synthetic audio) to bypass
    spectral denoising and dereverb while keeping broadcast EQ, compression, and loudness.
    """
    src = Path(audio_path)
    if not client_name:
        parts = list(src.resolve().parts)
        if "clients" in parts:
            idx = parts.index("clients")
            if idx + 1 < len(parts):
                client_name = parts[idx + 1]
        if not client_name:
            client_name = "client"

    base = analyze_raw_audio(src)
    s_tpl = NarrationCleaner.resolve_silence_preset(silence_mode)
    s_cfg = replace(s_tpl, remove_fillers=bool(remove_fillers))

    # 1. Pitch-adapted HPF & chest proximity center
    if base.estimated_f0_hz < 145.0:
        hp_hz, prox_hz, mud_hz = 70.0, 128.0, 235.0
    elif base.estimated_f0_hz < 185.0:
        hp_hz, prox_hz, mud_hz = 76.0, 155.0, 255.0
    else:
        hp_hz, prox_hz, mud_hz = 80.0, 172.0, 265.0

    # 2. Spectral balance calibration (chest vs boxy midrange vs upper air)
    box_excess = max(0.0, base.raw_box_db - base.raw_chest_db)  # typical: 8..22 dB
    air_deficit = max(0.0, base.raw_box_db - base.raw_air_db)   # typical: 10..24 dB

    prox_db = round(min(2.2, max(0.6, 0.4 + 0.08 * box_excess)), 2)
    box_cut_db = round(-min(2.2, max(0.6, 0.4 + 0.07 * box_excess)), 2)
    dyn_debox = round(min(3.8, max(1.0, 0.8 + 0.13 * box_excess)), 2)
    pres_db = round(min(2.0, max(0.6, 0.5 + 0.05 * air_deficit)), 2)
    shelf_db = round(min(1.0, max(0.0, 0.03 * max(0.0, air_deficit - 12.0))), 2)
    warmth = round(min(0.07, max(0.02, 0.015 + 0.0022 * box_excess)), 3)
    air_exc = round(min(0.055, max(0.015, 0.01 + 0.0018 * air_deficit)), 3)

    # 3. Room noise & acoustic reverberation adaptation
    src_kind = str(source_type or "auto").strip().lower()
    is_synthetic_dry = (src_kind == "tts") or (
        src_kind == "auto" and base.raw_snr_db >= 55.0 and base.estimated_reverb_ratio < 0.05
    )
    if is_synthetic_dry:
        # Synthetic Gemini TTS / anechoic render: skip spectral denoising & dereverb to avoid artifacts
        denoise_bk = "off"
        nr_prop = 0.0
        afftdn_nr = 0.0
        use_wpe = False
        wpe_wet = 0.0
    elif base.raw_snr_db >= 40.0:
        # Already an acoustic studio booth: gentle touch only, avoid heavy neural gating
        denoise_bk = "noisereduce"
        nr_prop = 0.36
        afftdn_nr = 10.0
        use_wpe = False
        wpe_wet = 0.0
    elif base.raw_snr_db >= 26.0:
        denoise_bk = "auto"  # selects studio_hybrid when pyrnnoise+noisereduce installed
        nr_prop = round(min(0.76, max(0.55, 0.78 - 0.012 * (base.raw_snr_db - 26.0))), 2)
        afftdn_nr = 12.0 if base.raw_snr_db >= 35.0 else 14.0
        use_wpe = bool(base.estimated_reverb_ratio >= 0.08)
        wpe_wet = round(min(0.45, max(0.22, 0.16 + 1.2 * base.estimated_reverb_ratio)), 2) if use_wpe else 0.0
    else:
        denoise_bk = "auto"
        nr_prop = 0.82
        afftdn_nr = 14.0
        use_wpe = True
        wpe_wet = round(min(0.65, max(0.32, 0.25 + 1.4 * base.estimated_reverb_ratio)), 2)

    c_cfg = CleanPresetConfig(
        name=f"{client_name}_{'tts_studio' if is_synthetic_dry else 'calibrated'}",
        nr_prop_decrease=float(nr_prop),
        nr_stationary=bool(base.raw_snr_db >= 24.0),
        afftdn_nr=float(afftdn_nr),
        afftdn_nf=max(-46.0, min(-34.0, base.raw_noise_floor_db + 6.0)),
        highpass_hz=hp_hz,
        mud_freq_hz=mud_hz,
        mud_gain_db=round(min(-0.6, box_cut_db * 0.65), 2),
        presence_freq_hz=3400.0,
        presence_gain_db=pres_db,
        deess_intensity=0.10 if base.raw_snr_db >= 30.0 else 0.14,
        comp_threshold_db=-20.0,
        comp_ratio=1.85 if base.raw_snr_db >= 36.0 else 1.95,
        comp_attack_ms=14.0,
        comp_release_ms=120.0,
        comp_makeup=1.25,
        declick=False,
        dereverb=use_wpe,
        dereverb_wet=wpe_wet,
        proximity_hz=prox_hz,
        proximity_db=prox_db,
        box_freq_hz=450.0,
        box_gain_db=box_cut_db,
        lowpass_hz=0.0,
        hiss_shelf_hz=8000.0,
        hiss_shelf_db=0.0 if is_synthetic_dry else shelf_db,
        vocal_rider_db=2.8 if base.raw_snr_db >= 36.0 else 3.2,
        dynamic_debox_db=dyn_debox,
        harmonic_warmth=warmth,
        harmonic_air=min(0.015, air_exc) if is_synthetic_dry else air_exc,
        studio_air_floor_db=0.0 if is_synthetic_dry else -68.0,
        target_lufs=-16.0,
        target_tp_db=-2.0,
    )
    prof = ClientAudioProfile(
        client_name=client_name,
        clean=c_cfg,
        silence=s_cfg,
        denoise_backend=denoise_bk,
        dsp_backend="auto",
        baseline=base,
        notes=notes or f"Calibrated from {src.name} (F0~{base.estimated_f0_hz:.0f}Hz, SNR={base.raw_snr_db:.1f}dB)",
    )
    if save_path is not None:
        prof.save(save_path)
    return prof


def resolve_client_audio_profile(
    hint_path: Union[str, os.PathLike],
) -> Optional[Tuple[Path, ClientAudioProfile]]:
    """
    Searches upward from ``hint_path`` (or inside ``clients/<slug>/_brand/``)
    for ``_brand/audio_profile.json`` and returns ``(profile_path, profile)`` if found.
    """
    cur = Path(hint_path).resolve()
    if cur.is_file():
        cur = cur.parent
    for parent in [cur, *cur.parents]:
        cand = parent / "_brand" / "audio_profile.json"
        if cand.exists():
            return cand, ClientAudioProfile.load(cand)
        if parent.name == "clients":
            break
    return None


def _detect_profile_drift(
    profile: ClientAudioProfile,
    current: ClientAudioBaseline,
) -> Tuple[CleanPresetConfig, str, List[str]]:
    """
    Compares an incoming take against the client's stored ``baseline`` and returns
    ``(adjusted_clean_cfg, adjusted_denoise_backend, drift_warnings)`` without
    mutating the saved profile on disk.
    """
    cfg = profile.clean
    denoise_bk = profile.denoise_backend
    warnings: List[str] = []
    base = profile.baseline
    if base is None:
        return cfg, denoise_bk, warnings

    is_tts_profile = (profile.denoise_backend == "off" and cfg.name.endswith("_tts_studio"))
    snr_delta = current.raw_snr_db - base.raw_snr_db
    if snr_delta <= -6.0 and not (is_tts_profile and current.raw_snr_db >= 42.0):
        new_nr = min(0.84, max(cfg.nr_prop_decrease, 0.74))
        cfg = replace(
            cfg,
            nr_prop_decrease=new_nr,
            dereverb=True,
            dereverb_wet=max(cfg.dereverb_wet, 0.32),
        )
        denoise_bk = "auto"
        warnings.append(
            f"[AudioProfile:{profile.client_name}] Raw take SNR ({current.raw_snr_db:.1f} dB) is "
            f"{abs(snr_delta):.1f} dB noisier than saved baseline ({base.raw_snr_db:.1f} dB); "
            f"auto-boosting denoise ({new_nr:.2f}) & dereverb for this take."
        )
    elif snr_delta >= 8.0 and current.raw_snr_db >= 40.0 and cfg.nr_prop_decrease > 0.45:
        cfg = replace(cfg, nr_prop_decrease=0.38, dereverb=False, dereverb_wet=0.0)
        denoise_bk = "noisereduce"
        warnings.append(
            f"[AudioProfile:{profile.client_name}] Raw take is cleaner ({current.raw_snr_db:.1f} dB SNR) "
            f"than saved baseline ({base.raw_snr_db:.1f} dB); easing denoise/dereverb to preserve booth air."
        )

    base_spread = base.raw_box_db - base.raw_chest_db
    cur_spread = current.raw_box_db - current.raw_chest_db
    if abs(cur_spread - base_spread) >= 5.0:
        warnings.append(
            f"[AudioProfile:{profile.client_name}] Spectral balance shifted "
            f"(box-chest spread {base_spread:.1f} -> {cur_spread:.1f} dB); check mic distance or placement."
        )
    return cfg, denoise_bk, warnings


def ingest_client_narration(
    audio_path: Union[str, os.PathLike],
    output_dir: Union[str, os.PathLike],
    transcript: str = "",
    *,
    clean_preset: Union[str, CleanPresetConfig] = "auto",
    silence_preset: Union[str, SilenceTightenConfig] = "auto",
    denoise_backend: str = "auto",
    dsp_backend: str = "auto",
    remove_fillers: Optional[bool] = None,
    audio_profile: Optional[Union[str, os.PathLike, ClientAudioProfile]] = None,
    auto_load_brand_profile: bool = True,
    min_silence_gap_s: float = 0.4,
    max_phrase_gap_s: float = 0.35,
    run_rhubarb: Optional[bool] = None,
    target_lufs: Optional[float] = None,
) -> Tuple[Path, Any, CleanAudioReport]:
    """
    Phase 1 client audio ingest: auto-loads ``clients/<client>/_brand/audio_profile.json``
    when available (checking raw-take drift against the client's baseline), cleans &
    silence-tightens ``audio_path`` -> ``<output_dir>/narration_clean.wav`` (saving
    ``silence_cuts.json`` when enabled), runs Whisper alignment (or uniform fallback), runs
    Rhubarb viseme extraction when available (``run_rhubarb=None`` auto-detects), detects
    phrases & silence gaps, and writes ``<output_dir>/narration_timeline.json``.
    """
    from engine.audio.narration_pipeline import (
        NarrationMeta,
        NarrationTimeline,
        _build_phrases,
        _detect_silence_gaps,
        _faster_whisper_align,
        _gemini_acoustic_align,
        _infer_visemes,
        _merge_rhubarb_visemes,
        _run_rhubarb,
        _uniform_word_fallback,
        _whisperx_align,
    )
    from engine.audio.speech_sync import _find_rhubarb_binary

    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    clean_wav = out_dir / "narration_clean.wav"
    timeline_json = out_dir / "narration_timeline.json"
    cuts_json = out_dir / "silence_cuts.json"

    loaded_profile: Optional[ClientAudioProfile] = None
    loaded_profile_path = ""
    if isinstance(audio_profile, ClientAudioProfile):
        loaded_profile = audio_profile
    elif audio_profile is not None:
        p = Path(audio_profile)
        loaded_profile = ClientAudioProfile.load(p)
        loaded_profile_path = str(p)
    elif auto_load_brand_profile:
        found = resolve_client_audio_profile(out_dir) or resolve_client_audio_profile(audio_path)
        if found is not None:
            loaded_profile_path = str(found[0])
            loaded_profile = found[1]

    drift_warnings: List[str] = []
    if isinstance(clean_preset, CleanPresetConfig):
        c_cfg: Union[str, CleanPresetConfig] = clean_preset
        eff_denoise = denoise_backend
        eff_dsp = dsp_backend
    elif str(clean_preset).strip().lower() == "auto":
        if loaded_profile is not None:
            c_cfg = loaded_profile.clean
            eff_denoise = loaded_profile.denoise_backend if denoise_backend == "auto" else denoise_backend
            eff_dsp = loaded_profile.dsp_backend if dsp_backend == "auto" else dsp_backend
            if loaded_profile.baseline is not None:
                cur_base = analyze_raw_audio(audio_path)
                c_cfg, adj_dn, drift_warnings = _detect_profile_drift(loaded_profile, cur_base)
                if denoise_backend == "auto":
                    eff_denoise = adj_dn
                for w in drift_warnings:
                    print(w)
        else:
            c_cfg = "crisp"
            eff_denoise = denoise_backend
            eff_dsp = dsp_backend
    else:
        c_cfg = clean_preset
        eff_denoise = denoise_backend
        eff_dsp = dsp_backend

    if isinstance(silence_preset, SilenceTightenConfig):
        s_cfg = silence_preset
    elif str(silence_preset).strip().lower() == "auto":
        s_cfg = loaded_profile.silence if loaded_profile is not None else NarrationCleaner.resolve_silence_preset("explainer")
    else:
        s_cfg = NarrationCleaner.resolve_silence_preset(silence_preset)

    report = clean_narration_audio(
        audio_path,
        clean_wav,
        preset=c_cfg,
        silence_preset=s_cfg,
        denoise_backend=eff_denoise,
        dsp_backend=eff_dsp,
        remove_fillers=remove_fillers,
        target_lufs=target_lufs,
        cuts_report_path=cuts_json if s_cfg.enabled else None,
    )
    report.profile_path = loaded_profile_path
    report.drift_warnings = drift_warnings

    import re as _re
    words: List[Any] = []
    has_devanagari = bool(_re.search(r"[\u0900-\u0963\u0966-\u097F]", transcript or ""))
    align_method = "gemini_acoustic" if has_devanagari else "whisperx"
    if has_devanagari and transcript.strip():
        try:
            words = _gemini_acoustic_align(str(clean_wav), transcript)
        except Exception:
            words = []
    if not words:
        align_method = "whisperx"
        try:
            words = _whisperx_align(str(clean_wav), transcript)
        except Exception:
            try:
                words = _faster_whisper_align(str(clean_wav), transcript)
                align_method = "faster_whisper"
            except Exception:
                align_method = "uniform_fallback" if transcript.strip() else "none"
                if transcript.strip():
                    words = _uniform_word_fallback(transcript, report.duration_s)

    use_rhubarb = (_find_rhubarb_binary() is not None) if run_rhubarb is None else bool(run_rhubarb)
    if words:
        if use_rhubarb:
            r_json = _run_rhubarb(str(clean_wav), dialog_text=transcript)
            if r_json:
                _merge_rhubarb_visemes(words, r_json)
            else:
                _infer_visemes(words)
        else:
            _infer_visemes(words)

    gaps = _detect_silence_gaps(words, min_silence_gap_s) if words else []
    phrases = _build_phrases(words, max_phrase_gap_s) if words else []

    tl = NarrationTimeline(
        words=words,
        phrases=phrases,
        silence_gaps=gaps,
        meta=NarrationMeta(
            duration_s=report.duration_s,
            provider="client_audio",
            voice_id="client_voiceover",
            audio_path=str(clean_wav.resolve()),
            sample_rate=report.sample_rate,
            alignment_method=align_method,
        ),
    )
    tl.save(timeline_json)
    return clean_wav, tl, report
