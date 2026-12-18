"""
engine/audio/sound_director.py
Phase 4 — Automated Sound Director, Auto-Ducking & Broadcast Mastering.

Pipeline:
  1. Variant-rotated SFX triggers (`card_pop`, `ui_click`, `whoosh_soft`,
     `logo_land`, `counter_tick`, `data_reveal`) — guarantees consecutive beats
     never repeat the exact same variant WAV.
  2. Frame-accurate music bed auto-ducking from `narration_timeline.json`
     or narration WAV RMS envelopes:
       - Ducked level under narration : -12 dB (within 1 frame <= 25ms of onset)
       - Post-speech release ramp     : 0.4 s ease back up
       - Silence gaps > 0.6 s         : music blooms to -6 dB ("room feel")
  3. Two-pass FFmpeg EBU R128 mastering (`loudnorm` -> -14 LUFS / -1.5 dBTP)
     producing `audio_master.aac` + `loudness_report.json` (measured directly
     on the final muxed MP4 when `video_path` is given).
"""

from __future__ import annotations

import json
import math
import os
import random
import re
import subprocess
import tempfile
import wave
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
from pydub import AudioSegment

try:
    import soundfile as _sf
except ImportError:  # pragma: no cover
    _sf = None

from engine.assets.sfx import CUE_NAMES, ensure_sfx_library, list_cue_variants
from engine.audio.narration_pipeline import NarrationTimeline

_PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
DEFAULT_MUSIC_LIBRARY_DIR = _PROJECT_ROOT / "background_music"
DEFAULT_SFX_LIBRARY_DIR = _PROJECT_ROOT / "sound_effects"

__all__ = [
    "BROADCAST_TARGET_LUFS",
    "BROADCAST_TARGET_TP",
    "DEFAULT_MUSIC_LIBRARY_DIR",
    "DEFAULT_SFX_LIBRARY_DIR",
    "MusicCueEvent",
    "SFXCueEvent",
    "SFXCueSelector",
    "LoudnessReport",
    "SoundSpec",
    "SoundDirector",
    "load_music_catalog",
    "load_sfx_catalog",
    "resolve_music_from_catalog",
    "select_sfx_for_project",
    "select_music_for_project",
    "select_audio_for_project",
    "analyze_music_beats",
    "apply_rubberband_tempo",
    "normalize_stereo_width",
    "compute_speech_activity_envelope",
    "build_ducking_envelope",
    "apply_vocal_pocket_eq_ducking",
    "polish_narration_studio_chain",
    "detect_speech_intervals_from_wav",
    "infer_sfx_cues_from_spec",
    "measure_audio_loudness",
    "slice_and_fade_audio",
    "tile_with_crossfade",
]

MASTER_SAMPLE_RATE = 48000
BROADCAST_TARGET_LUFS = -14.0
BROADCAST_TARGET_TP = -1.5
BROADCAST_TARGET_LRA = 11.0


# ── Data Structures ──────────────────────────────────────────────────────────

@dataclass
class SFXCueEvent:
    """Single scheduled sound effect placement on the master audio timeline."""

    cue: str
    time_s: float
    gain_db: float = -10.0
    pan: float = 0.0                # -1.0 left .. 0.0 center .. +1.0 right
    variant_path: Optional[str] = None
    reason: str = ""
    clip_start_s: float = 0.0       # Trim start offset inside source SFX clip
    duration_s: Optional[float] = None  # Max duration after clip_start_s (cut tail)
    fade_in_s: float = 0.0          # Smooth SFX fade-in duration (seconds)
    fade_out_s: float = 0.0         # Smooth SFX fade-out duration (seconds)


@dataclass
class MusicCueEvent:
    """Single scheduled background music cue placed on the master timeline."""

    music_path: Optional[str] = None
    music_mood: Optional[str] = None
    start_s: float = 0.0                  # Timeline start time (seconds)
    end_s: Optional[float] = None         # Timeline end time (None -> end of timeline)
    source_start_s: float = 0.0           # Source track cut-in offset (seconds)
    source_end_s: Optional[float] = None  # Source track cut-out offset (seconds)
    fade_in_s: float = 0.60               # Smooth raised-cosine entry fade (seconds)
    fade_out_s: float = 0.90              # Smooth raised-cosine exit fade (seconds)
    loop: bool = True                     # Crossfade-loop if cue window exceeds source clip
    loop_crossfade_s: float = 0.50
    gain_db: float = 0.0                  # Trim applied on top of SoundSpec.base_music_db
    eq_duck_db: Optional[float] = None    # Optional per-cue vocal-pocket cut override
    sync_beat_s: Optional[float] = None   # Timeline anchor where musical downbeat should land
    sync_end_beat_s: Optional[float] = None  # Secondary timeline beat anchor for micro-stretch
    tempo_ratio: float = 1.0              # Pitch-locked rubberband stretch ratio (1.0 = original)
    label: str = ""


@dataclass
class SoundSpec:
    """Declarative sound specification consumed by SoundDirector.mix()."""

    narration_wav: Optional[str] = None
    narration_timeline: Optional[str] = None
    music_path: Optional[str] = None
    music_mood: Optional[str] = None     # "ambient" | "tech" | "minimal" | None (no default bed)
    music_cues: List[MusicCueEvent] = field(default_factory=list)
    sfx_events: List[SFXCueEvent] = field(default_factory=list)
    total_duration_s: Optional[float] = None
    speech_duck_db: float = -16.0        # -15 to -18 dB under speech (~24 LU below dialogue)
    gap_bloom_db: float = -11.5          # rises gently in true gaps > min_gap_bloom_s
    base_music_db: float = -13.5         # nominal music bed level relative to mix
    duck_attack_s: float = 0.025         # < 1 frame (25ms) smooth dip into speech
    duck_release_s: float = 0.55         # gradual studio ease back up after speech ends
    min_gap_bloom_s: float = 0.65        # silence gaps > 0.65 s lift to gap_bloom_db
    eq_duck_db: float = -4.5             # 1.5-4 kHz vocal-pocket cut on music during speech (0 = off)
    eq_duck_freq_hz: float = 2600.0      # Center frequency for EQ vocal pocket
    eq_duck_q: float = 0.75              # Q width of vocal-pocket bell filter
    mid_side_duck_db: float = -2.0       # Extra Mid-channel carve behind centered narrator during speech
    continuous_duck_lift_db: float = 1.8 # Subtle syllable-pocket breathing inside micro-pauses
    smart_stereo_width: bool = True      # Mono-bass (<180Hz) + balanced high-mid stereo width on music
    narration_deess: bool = True         # Transparent split-band FFmpeg mcompand de-esser (>5.2 kHz)
    master_glue: bool = True             # Gentle studio bus glue compressor before loudnorm
    music_start_s: float = 0.0           # Source music track cut-in point (seconds)
    music_end_s: Optional[float] = None  # Source music track cut-out point (seconds)
    music_offset_s: float = 0.0          # Timeline delay before music enters (seconds)
    music_fade_in_s: float = 0.60        # Fade-in applied to music bed (seconds)
    music_fade_out_s: float = 1.20       # Fade-out applied to end of music bed (seconds)
    music_loop_crossfade_s: float = 0.50 # Crossfade seam when looping a shorter music track
    music_loop: bool = True              # Loop sliced music track cleanly to fill timeline
    target_lufs: float = BROADCAST_TARGET_LUFS
    target_tp: float = BROADCAST_TARGET_TP
    seed: int = 42

    def save(self, path: Union[str, os.PathLike]) -> None:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        payload = asdict(self)
        with open(p, "w", encoding="utf-8") as fh:
            json.dump(payload, fh, indent=2)

    @classmethod
    def load(cls, path: Union[str, os.PathLike]) -> "SoundSpec":
        with open(path, "r", encoding="utf-8") as fh:
            data = json.load(fh)
        events = [SFXCueEvent(**e) for e in data.pop("sfx_events", [])]
        cues = [MusicCueEvent(**m) for m in data.pop("music_cues", [])]
        return cls(**data, sfx_events=events, music_cues=cues)


@dataclass
class LoudnessReport:
    """EBU R128 loudness metrics verified from FFmpeg loudnorm measurement."""

    target_lufs: float
    target_tp_db: float
    measured_file: str
    integrated_lufs: float
    true_peak_dbtp: float
    lra_lu: float
    threshold_lufs: float
    passes_lufs: bool
    passes_true_peak: bool
    passes_broadcast_spec: bool
    sfx_events_mixed: int = 0
    music_cues_mixed: int = 0

    def save(self, path: Union[str, os.PathLike]) -> None:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        with open(p, "w", encoding="utf-8") as fh:
            json.dump(asdict(self), fh, indent=2)


# ── Variant Rotation Manager ─────────────────────────────────────────────────

_MOOD_TAG_ALIASES: Dict[str, List[str]] = {
    "ambient": ["curious", "ambient", "calm", "psychology", "clean"],
    "tech": ["tech", "minimal", "electronic", "systems", "coding"],
    "minimal": ["minimal", "clean", "clinical", "focused"],
    "curious": ["curious", "science", "psychology", "explainer", "clinical"],
    "science": ["clinical", "neuroscience", "curious", "science", "cerebral"],
    "psychology": ["psychology", "curious", "deception", "paradox", "clinical"],
    "mystery": ["mystery", "investigation", "cerebral", "dark"],
    "tension": ["tension", "deception", "suspense", "paradox"],
    "breakthrough": ["breakthrough", "revelation", "triumph", "resolving", "wisdom"],
    "calm": ["calm", "peaceful", "organic", "meditative"],
    "cosmic": ["cosmic", "space", "infinite", "transcendent"],
    "energetic": ["energetic", "upbeat", "excited", "momentum", "hook"],
}

_SFX_CUE_FALLBACKS: Dict[str, List[str]] = {
    "popup": ["card_pop", "popup"],
    "action": ["ui_click", "action"],
    "spark_reveal": ["data_reveal"],
    "token_reveal": ["counter_tick"],
    "physics_burst": ["sparkle", "physics_burst", "data_reveal"],
    "transition_whip": ["whoosh_soft", "whip_fast"],
    "transition_zoom": ["logo_land", "bass_drop"],
    "transition_fade": ["whoosh_soft", "morph"],
    "transition_slide": ["transition_slide", "whoosh_soft"],
    "transition_glitch": ["transition_glitch", "error_buzz"],
}


def load_music_catalog(music_dir: Optional[Union[str, os.PathLike]] = None) -> List[Dict[str, Any]]:
    """Loads curated tracks from ``background_music/catalog.json`` if present."""
    root = Path(music_dir) if music_dir else DEFAULT_MUSIC_LIBRARY_DIR
    cat_p = root / "catalog.json"
    if not cat_p.exists():
        return []
    try:
        data = json.loads(cat_p.read_text(encoding="utf-8"))
        tracks = data.get("tracks") or []
        for tr in tracks:
            tr["_abs_path"] = str(root / str(tr.get("file", "")))
        return [tr for tr in tracks if os.path.exists(tr["_abs_path"])]
    except Exception:
        return []


def load_sfx_catalog(sfx_dir: Optional[Union[str, os.PathLike]] = None) -> List[Dict[str, Any]]:
    """Loads curated foley items from ``sound_effects/catalog.json`` if present."""
    root = Path(sfx_dir) if sfx_dir else DEFAULT_SFX_LIBRARY_DIR
    cat_p = root / "catalog.json"
    if not cat_p.exists():
        return []
    try:
        data = json.loads(cat_p.read_text(encoding="utf-8"))
        items = data.get("items") or []
        for it in items:
            it["_abs_path"] = str(root / str(it.get("file", "")))
        return [it for it in items if os.path.exists(it["_abs_path"])]
    except Exception:
        return []


def rank_music_from_catalog(
    query: Union[str, Sequence[str]],
    *,
    music_dir: Optional[Union[str, os.PathLike]] = None,
    prefer_voice_safe: bool = True,
    top_k: int = 5,
) -> List[Dict[str, Any]]:
    """
    Ranks real studio tracks in ``background_music/catalog.json`` matching ``query``
    (mood name, topic keywords, or beat intent text), prioritizing low 1–4 kHz
    voice-band energy for narration clarity.
    """
    tracks = load_music_catalog(music_dir)
    if not tracks:
        return []

    if isinstance(query, str):
        raw_tokens = [tok.strip().lower() for tok in re.split(r"[,;/\s]+", query) if len(tok.strip()) >= 2]
    else:
        raw_tokens = [str(tok).strip().lower() for tok in query if str(tok).strip()]

    tokens: List[str] = []
    for tok in raw_tokens:
        tokens.append(tok)
        tokens.extend(_MOOD_TAG_ALIASES.get(tok, []))

    scored: List[Tuple[float, Dict[str, Any]]] = []
    for tr in tracks:
        hay_tags = {str(t).lower() for t in tr.get("tags", [])}
        suite_low = str(tr.get("suite", "")).lower()
        id_low = str(tr.get("id", "")).lower()
        desc_low = str(tr.get("description", "")).lower()

        score = 0.0
        for idx, tok in enumerate(tokens):
            w = 1.6 if idx < len(raw_tokens) else 0.7
            if tok in hay_tags:
                score += 3.0 * w
            if tok in suite_low or tok in id_low:
                score += 2.2 * w
            if tok in desc_low:
                score += 0.9 * w

        vox = float(tr.get("voice_band_ratio_1_4khz", 0.05))
        if prefer_voice_safe:
            score += (2.5 if tr.get("voice_safe", True) else -3.0)
            score -= vox * 14.0
        cent = float(tr.get("spectral_centroid_hz", 2000.0))
        if 1000.0 <= cent <= 2400.0:
            score += 0.6
        scored.append((score, tr))

    scored.sort(key=lambda pair: pair[0], reverse=True)
    return [tr for _, tr in scored[: max(1, int(top_k))]]


def resolve_music_from_catalog(
    query: Union[str, Sequence[str]],
    *,
    music_dir: Optional[Union[str, os.PathLike]] = None,
    prefer_voice_safe: bool = True,
) -> Optional[Dict[str, Any]]:
    """Returns the single top-scoring track matching ``query`` from ``background_music/catalog.json``."""
    ranked = rank_music_from_catalog(
        query, music_dir=music_dir, prefer_voice_safe=prefer_voice_safe, top_k=1,
    )
    return ranked[0] if ranked else None


class SFXCueSelector:
    """
    Selects studio SFX files from ``sound_effects/catalog.json`` (falling back to
    built-in ``engine/assets/sfx`` variants ``v1.wav..v5.wav``) while enforcing
    non-repeating rotation and transition rate-limiting.
    """

    def __init__(
        self,
        seed: int = 42,
        min_whoosh_gap_s: float = 1.2,
        sfx_dir: Optional[Union[str, os.PathLike]] = None,
    ) -> None:
        ensure_sfx_library()
        self._rng = random.Random(int(seed))
        self._last_picked: Dict[str, str] = {}
        self._last_whoosh_s: float = -999.0
        self._min_whoosh_gap_s = float(min_whoosh_gap_s)
        self._catalog_items = load_sfx_catalog(sfx_dir)
        self._catalog_by_path: Dict[str, Dict[str, Any]] = {
            str(it["_abs_path"]): it for it in self._catalog_items
        }

    def select_catalog_entry(
        self,
        cue_name: str,
        time_s: float = 0.0,
        allow_whoosh_spam: bool = False,
        max_duration_s: Optional[float] = 2.6,
        style_tier: Optional[str] = "realistic_studio",
    ) -> Optional[Dict[str, Any]]:
        """
        Picks a matching curated ``sound_effects/catalog.json`` item filtered by
        ``style_tier`` (default ``"realistic_studio"``) with transient/RMS metadata,
        or falls back to procedural ``engine/assets/sfx``.
        """
        cue_key = str(cue_name or "").strip()
        if cue_key in {"whoosh_soft", "whip_fast", "transition_whip"} and not allow_whoosh_spam:
            if (time_s - self._last_whoosh_s) < self._min_whoosh_gap_s:
                return None
            self._last_whoosh_s = float(time_s)

        # 1. Search real foley/UI catalog (`sound_effects/catalog.json`)
        search_keys = [cue_key] + _SFX_CUE_FALLBACKS.get(cue_key, [])
        matches = [
            it for it in self._catalog_items
            if any(k in (it.get("cues") or []) for k in search_keys)
        ]
        if matches and style_tier:
            tiered = [it for it in matches if it.get("style_tier", "realistic_studio") == style_tier]
            if tiered:
                matches = tiered
        if matches:
            # Prefer newly curated 48 kHz studio library clips over legacy takes when available
            curated_first = [it for it in matches if it.get("curated") or "studio" in (it.get("tags") or [])]
            if curated_first:
                matches = curated_first
            # Prefer tight crisp cues over multi-second beds for punctuation hits
            if max_duration_s is not None and cue_key not in {"ambience_bed", "ambience_nature", "hologram_scan", "brain_scan"}:
                tight = [it for it in matches if float(it.get("active_duration_s", 1.0)) <= max_duration_s]
                if tight:
                    matches = tight
            last = self._last_picked.get(cue_key)
            pool = [m for m in matches if m["_abs_path"] != last] if (len(matches) > 1 and last is not None) else matches
            chosen = self._rng.choice(pool)
            self._last_picked[cue_key] = chosen["_abs_path"]
            return chosen

        # 2. Fallback to built-in multi-variant library (`engine/assets/sfx`)
        if cue_key not in CUE_NAMES:
            for fb in _SFX_CUE_FALLBACKS.get(cue_key, []):
                if fb in CUE_NAMES:
                    cue_key = fb
                    break
            else:
                return None

        variants = list_cue_variants(cue_key)
        if not variants:
            return None
        last = self._last_picked.get(cue_key)
        pool = [v for v in variants if str(v) != last] if (len(variants) > 1 and last is not None) else variants
        chosen_p = self._rng.choice(pool)
        self._last_picked[cue_key] = str(chosen_p)
        return {
            "_abs_path": str(chosen_p),
            "recommended_clip_start_s": 0.0,
            "recommended_gain_offset_db": 0.0,
            "active_duration_s": None,
        }

    def select_variant(self, cue_name: str, time_s: float = 0.0, allow_whoosh_spam: bool = False) -> Optional[Path]:
        """Picks a WAV path for ``cue_name`` (catalog-backed first, built-in variants fallback)."""
        entry = self.select_catalog_entry(cue_name, time_s=time_s, allow_whoosh_spam=allow_whoosh_spam)
        if entry is None:
            return None
        return Path(entry["_abs_path"])


# ── Audio Loading & Procedural Music Bed ─────────────────────────────────────

def _load_audio_stereo_f32(path: Union[str, os.PathLike], sample_rate: int = MASTER_SAMPLE_RATE) -> np.ndarray:
    """Loads WAV/FLAC/OGG directly at float32 via `soundfile` + `soxr` (or `pydub` for MP3/AAC)."""
    p = Path(path)
    if _sf is not None and p.suffix.lower() in {".wav", ".flac", ".ogg", ".aif", ".aiff"}:
        try:
            arr, sr_in = _sf.read(str(p), dtype="float32", always_2d=True)
            if sr_in != sample_rate and len(arr) > 0:
                try:
                    import soxr
                    arr = np.ascontiguousarray(soxr.resample(arr, int(sr_in), int(sample_rate)), dtype=np.float32)
                except ImportError:
                    n_out = max(1, int(round(len(arr) * (float(sample_rate) / float(sr_in)))))
                    xs = np.linspace(0.0, len(arr) - 1, n_out)
                    xp = np.arange(len(arr))
                    arr = np.column_stack([np.interp(xs, xp, arr[:, c]) for c in range(arr.shape[1])]).astype(np.float32)
            if arr.shape[1] == 1:
                return np.repeat(arr, 2, axis=1).astype(np.float32)
            if arr.shape[1] > 2:
                return np.ascontiguousarray(arr[:, :2], dtype=np.float32)
            return np.ascontiguousarray(arr, dtype=np.float32)
        except Exception:
            pass

    seg = AudioSegment.from_file(str(p))
    seg = seg.set_frame_rate(sample_rate).set_channels(2).set_sample_width(2)
    raw = np.frombuffer(seg.raw_data, dtype=np.int16).astype(np.float32) / 32768.0
    if len(raw) % 2 != 0:
        raw = raw[:-1]
    return raw.reshape(-1, 2)


def _write_stereo_wav(
    path: Union[str, os.PathLike],
    audio: np.ndarray,
    sample_rate: int = MASTER_SAMPLE_RATE,
    *,
    as_float: bool = False,
) -> None:
    """Writes stereo float32 ndarray `(N, 2)` as 32-bit float (`as_float=True`) or 16-bit PCM WAV."""
    arr = np.asarray(audio, dtype=np.float32)
    if arr.ndim == 1:
        arr = np.stack([arr, arr], axis=1)
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    if as_float and _sf is not None:
        _sf.write(str(path), arr, int(sample_rate), subtype="FLOAT")
        return
    pcm = np.clip(arr * 32767.0, -32767.0, 32767.0).astype("<i2")
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(2)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(pcm.tobytes())


def slice_and_fade_audio(
    buf: np.ndarray,
    sample_rate: int = MASTER_SAMPLE_RATE,
    *,
    start_s: float = 0.0,
    end_s: Optional[float] = None,
    duration_s: Optional[float] = None,
    fade_in_s: float = 0.0,
    fade_out_s: float = 0.0,
    equal_power_in: bool = False,
    equal_power_out: bool = False,
) -> np.ndarray:
    """Cuts ``buf`` to ``[start_s : end_s/duration_s]`` with smooth raised-cosine or equal-power fades."""
    if len(buf) == 0:
        return buf
    sr = max(1, int(sample_rate))
    i0 = max(0, min(len(buf), int(round(max(0.0, float(start_s)) * sr))))
    i1 = len(buf)
    if end_s is not None:
        i1 = min(i1, max(i0, int(round(float(end_s) * sr))))
    if duration_s is not None:
        i1 = min(i1, i0 + max(0, int(round(float(duration_s) * sr))))
    out = buf[i0:i1].copy()
    n = len(out)
    if n <= 1:
        return out

    fi = min(n, max(0, int(round(max(0.0, float(fade_in_s)) * sr))))
    fo = min(n - fi, max(0, int(round(max(0.0, float(fade_out_s)) * sr))))
    if fi > 1:
        if equal_power_in:
            u = np.linspace(0.0, math.pi * 0.5, fi, endpoint=False, dtype=np.float32)
            ramp = np.sin(u)
        else:
            u = np.linspace(0.0, math.pi, fi, endpoint=False, dtype=np.float32)
            ramp = 0.5 * (1.0 - np.cos(u))
        out[:fi] *= ramp[:, None] if out.ndim == 2 else ramp
    if fo > 1:
        if equal_power_out:
            u = np.linspace(0.0, math.pi * 0.5, fo, endpoint=True, dtype=np.float32)
            ramp = np.cos(u)
        else:
            u = np.linspace(0.0, math.pi, fo, endpoint=True, dtype=np.float32)
            ramp = 0.5 * (1.0 + np.cos(u))
        out[-fo:] *= ramp[:, None] if out.ndim == 2 else ramp
    return out


def tile_with_crossfade(
    buf: np.ndarray,
    target_samples: int,
    sample_rate: int = MASTER_SAMPLE_RATE,
    crossfade_s: float = 0.50,
) -> np.ndarray:
    """Loops ``buf`` up to ``target_samples`` blending seam overlaps with equal-power `sin`/`cos` fades."""
    target = max(0, int(target_samples))
    if target == 0 or len(buf) == 0:
        shape = (target, buf.shape[1]) if buf.ndim == 2 else (target,)
        return np.zeros(shape, dtype=np.float32)
    if len(buf) >= target:
        return buf[:target].copy()

    sr = max(1, int(sample_rate))
    xf = max(0, int(round(max(0.0, float(crossfade_s)) * sr)))
    xf = min(xf, len(buf) // 3)
    if xf <= 1:
        reps = int(math.ceil(target / float(len(buf))))
        tiled = np.tile(buf, (reps, 1)) if buf.ndim == 2 else np.tile(buf, reps)
        return tiled[:target].copy()

    shape = (target, buf.shape[1]) if buf.ndim == 2 else (target,)
    out = np.zeros(shape, dtype=np.float32)
    step = len(buf) - xf
    pos = 0
    theta = np.linspace(0.0, math.pi * 0.5, xf, dtype=np.float32)
    w_in = np.sin(theta)
    w_out = np.cos(theta)
    if buf.ndim == 2:
        w_in = w_in[:, None]
        w_out = w_out[:, None]

    first = True
    while pos < target:
        avail = min(len(buf), target - pos)
        seg = buf[:avail].copy()
        if not first and avail > xf:
            seg[:xf] *= w_in
            out[pos : pos + xf] = out[pos : pos + xf] * w_out + seg[:xf]
            if avail > xf:
                out[pos + xf : pos + avail] = seg[xf:]
        elif not first:
            out[pos : pos + avail] = out[pos : pos + avail] * w_out[:avail] + seg * w_in[:avail]
        else:
            out[pos : pos + avail] = seg
            first = False
        pos += step
    return out


def _synth_ambient_music_bed(
    duration_s: float,
    mood: str = "ambient",
    sample_rate: int = MASTER_SAMPLE_RATE,
    seed: int = 42,
) -> np.ndarray:
    """
    Synthesizes a warm, low-fatigue harmonic underscore bed in stereo when requested
    via ``SoundSpec.music_mood`` without needing external copyrighted stems.
    """
    n = max(1, int(round(duration_s * sample_rate)))
    t = np.linspace(0.0, duration_s, n, endpoint=False, dtype=np.float32)

    chords = {
        "ambient": [(146.83, 220.00, 261.63, 329.63), (130.81, 196.00, 246.94, 293.66)],  # Dm7 -> Cmaj9
        "tech": [(110.00, 164.81, 220.00, 246.94), (98.00, 146.83, 196.00, 220.00)],     # Am9 -> Gsus2
        "minimal": [(130.81, 196.00, 293.66), (110.00, 164.81, 246.94)],                  # C5add9 -> A5add9
    }.get(mood.lower(), [(146.83, 220.00, 261.63), (130.81, 196.00, 246.94)])

    left = np.zeros(n, dtype=np.float32)
    right = np.zeros(n, dtype=np.float32)
    bar_s = 4.0

    for i, freq_set in enumerate(chords):
        # Smooth crossfaded alternating chord cycle every 4 seconds
        cycle_phase = np.sin(np.pi * np.clip(((t % (bar_s * len(chords))) - i * bar_s) / bar_s, 0.0, 1.0)) ** 2
        if i == 0:
            # Ensure initial bar fades smoothly even near t=0
            cycle_phase = np.maximum(cycle_phase, np.exp(-((t % (bar_s * len(chords))) / 2.2) ** 2) * 0.85)
        for k, f in enumerate(freq_set):
            detune = 1.0 + ((k % 2) * 2 - 1) * 0.0018
            s_l = np.sin(2.0 * np.pi * f * t + seed * 0.1 * k) * (0.14 / len(freq_set))
            s_r = np.sin(2.0 * np.pi * (f * detune) * t + 0.7 + seed * 0.1 * k) * (0.14 / len(freq_set))
            left += s_l * cycle_phase
            right += s_r * cycle_phase

    # Gentle sub pulse in tech mood
    if mood.lower() == "tech":
        pulse = (0.5 + 0.5 * np.sin(2.0 * np.pi * 2.0 * t)) ** 4 * 0.08
        sub = np.sin(2.0 * np.pi * 65.41 * t) * pulse
        left += sub
        right += sub

    # Smooth 0.3s fade-in and 0.6s fade-out
    fi = min(n // 4, int(0.3 * sample_rate))
    fo = min(n // 3, int(0.6 * sample_rate))
    if fi > 1:
        ramp = np.linspace(0.0, 1.0, fi, dtype=np.float32)
        left[:fi] *= ramp
        right[:fi] *= ramp
    if fo > 1:
        ramp = np.linspace(1.0, 0.0, fo, dtype=np.float32)
        left[-fo:] *= ramp
        right[-fo:] *= ramp

    return np.stack([left, right], axis=1)


# ── Speech Detection & Auto-Ducking Envelope ─────────────────────────────────

def _merge_intervals(intervals: List[Tuple[float, float]], merge_gap_s: float = 0.25) -> List[Tuple[float, float]]:
    """Merges overlapping or closely spaced speech intervals (< merge_gap_s apart)."""
    if not intervals:
        return []
    ordered = sorted((max(0.0, a), max(a, b)) for a, b in intervals)
    merged = [ordered[0]]
    for start, end in ordered[1:]:
        prev_s, prev_e = merged[-1]
        if start - prev_e <= merge_gap_s:
            merged[-1] = (prev_s, max(prev_e, end))
        else:
            merged.append((start, end))
    return merged


def detect_speech_intervals_from_wav(
    wav_path: Union[str, os.PathLike],
    threshold_db: float = -34.0,
    window_s: float = 0.03,
) -> List[Tuple[float, float]]:
    """Detects spoken segments directly from narration WAV RMS energy."""
    audio = _load_audio_stereo_f32(wav_path, sample_rate=MASTER_SAMPLE_RATE)
    mono = np.mean(audio, axis=1)
    hop = max(1, int(window_s * MASTER_SAMPLE_RATE))
    thr_amp = 10.0 ** (threshold_db / 20.0)

    intervals: List[Tuple[float, float]] = []
    in_speech = False
    seg_start = 0.0
    for idx in range(0, len(mono), hop):
        chunk = mono[idx : idx + hop]
        rms = float(np.sqrt(np.mean(chunk * chunk))) if len(chunk) else 0.0
        t = idx / float(MASTER_SAMPLE_RATE)
        if rms >= thr_amp and not in_speech:
            in_speech = True
            seg_start = t
        elif rms < thr_amp and in_speech:
            in_speech = False
            intervals.append((seg_start, t))
    if in_speech:
        intervals.append((seg_start, len(mono) / float(MASTER_SAMPLE_RATE)))
    return _merge_intervals(intervals, merge_gap_s=0.35)


def extract_speech_intervals_from_timeline(timeline: NarrationTimeline) -> List[Tuple[float, float]]:
    """Builds speech intervals from NarrationTimeline words/phrases."""
    if timeline.phrases:
        raw = [(p.start, p.end) for p in timeline.phrases]
        return _merge_intervals(raw, merge_gap_s=0.30)
    if timeline.words:
        raw = [(w.start, w.end) for w in timeline.words]
        return _merge_intervals(raw, merge_gap_s=0.30)
    return []


def analyze_music_beats(
    audio_or_path: Union[np.ndarray, str, os.PathLike],
    sample_rate: int = MASTER_SAMPLE_RATE,
) -> Dict[str, Any]:
    """
    Analyzes tempo (BPM), beat grid timestamps, and nominal beat period using ``librosa``
    so music cues can lock chord/downbeat hits cleanly onto visual and vocal pivots.
    """
    if isinstance(audio_or_path, (str, os.PathLike)):
        buf = _load_audio_stereo_f32(audio_or_path, sample_rate=sample_rate)
    else:
        buf = np.asarray(audio_or_path, dtype=np.float32)
    if len(buf) < sample_rate:
        return {"bpm": 0.0, "beat_times_s": [], "beat_period_s": 0.0}

    mono = buf.mean(axis=1) if buf.ndim == 2 else buf
    try:
        import librosa
        sr_ana = 22050
        y = librosa.resample(mono.astype(np.float32), orig_sr=int(sample_rate), target_sr=sr_ana) if sample_rate != sr_ana else mono
        tempo, beats = librosa.beat.beat_track(y=y, sr=sr_ana, units="time")
        bpm = float(np.atleast_1d(tempo)[0]) if np.size(tempo) > 0 else 0.0
        beat_times = [round(float(b), 4) for b in beats]
        period = (float(np.median(np.diff(beats))) if len(beats) >= 2 else (60.0 / bpm if bpm > 1.0 else 0.0))
        return {"bpm": round(bpm, 2), "beat_times_s": beat_times, "beat_period_s": round(float(period), 4)}
    except Exception:
        return {"bpm": 0.0, "beat_times_s": [], "beat_period_s": 0.0}


def apply_rubberband_tempo(
    audio: np.ndarray,
    sample_rate: int = MASTER_SAMPLE_RATE,
    tempo_ratio: float = 1.0,
) -> np.ndarray:
    """
    Applies pitch-preserving time-stretching via FFmpeg's ``rubberband`` filter
    (clamped safely to ``[0.95, 1.05]`` so instrumentation stays completely natural).
    """
    ratio = float(tempo_ratio)
    if len(audio) < 64 or abs(ratio - 1.0) <= 0.002:
        return audio
    ratio = max(0.95, min(1.05, ratio))
    try:
        with tempfile.TemporaryDirectory(prefix="rb_stretch_") as td:
            in_p = Path(td) / "in.wav"
            out_p = Path(td) / "out.wav"
            _write_stereo_wav(in_p, audio, sample_rate=sample_rate, as_float=True)
            cmd = [
                "ffmpeg", "-y", "-hide_banner", "-nostdin",
                "-i", str(in_p),
                "-af", f"rubberband=tempo={ratio:.6f}:pitch=1.0:transients=crisp:detector=compound",
                "-c:a", "pcm_f32le",
                str(out_p),
            ]
            subprocess.run(cmd, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.PIPE, check=True)
            return _load_audio_stereo_f32(out_p, sample_rate=sample_rate)
    except Exception:
        return audio


def normalize_stereo_width(
    audio: np.ndarray,
    sample_rate: int = MASTER_SAMPLE_RATE,
    *,
    mono_bass_hz: float = 180.0,
    target_side_mid_db_min: float = -3.8,
    target_side_mid_db_max: float = -1.8,
    min_correlation: float = 0.50,
    max_width_gain_db: float = 3.5,
) -> np.ndarray:
    """
    Studio Smart Stereo Width conditioning for background music:
      1. Mono-Bass Lock: high-passes the ``Side`` channel at ``mono_bass_hz`` (180 Hz)
         so low-end weight stays dead-center and mono-compatible.
      2. Adaptive High-Mid Width: gently widens narrow cues (up to ``target_side_mid_db_min``)
         or reigns in overly phasey cues (down to ``target_side_mid_db_max``) while enforcing
         the ``min_correlation`` phase safety limit for YouTube phone speakers.
    """
    if audio.ndim != 2 or audio.shape[1] != 2 or len(audio) < 256:
        return audio
    mid = 0.5 * (audio[:, 0] + audio[:, 1])
    side = 0.5 * (audio[:, 0] - audio[:, 1])

    try:
        from scipy.signal import butter, sosfilt
        hp_hz = max(40.0, min(float(mono_bass_hz), 0.45 * float(sample_rate)))
        sos_hp = butter(2, hp_hz, btype="highpass", fs=float(sample_rate), output="sos")
        side = sosfilt(sos_hp, side.astype(np.float64)).astype(np.float32)
        mid_hi = sosfilt(sos_hp, mid.astype(np.float64)).astype(np.float32)
    except Exception:
        mid_hi = mid

    e_mid_all = float(np.mean(mid.astype(np.float64) ** 2))
    e_mid_hi = float(np.mean(mid_hi.astype(np.float64) ** 2))
    e_side = float(np.mean(side.astype(np.float64) ** 2))
    if e_side <= 1e-9 or e_mid_hi <= 1e-9:
        return np.stack([mid + side, mid - side], axis=1).astype(np.float32)

    curr_db = 10.0 * math.log10(e_side / e_mid_hi)
    k = 1.0
    if curr_db < float(target_side_mid_db_min):
        boost_db = min(float(max_width_gain_db), float(target_side_mid_db_min) - curr_db)
        k = 10.0 ** (boost_db / 20.0)
    elif curr_db > float(target_side_mid_db_max):
        trim_db = max(-6.0, float(target_side_mid_db_max) - curr_db)
        k = 10.0 ** (trim_db / 20.0)

    # Closed-form mono-correlation safety cap: corr(L,R) = (E_M - k^2*E_S)/(E_M + k^2*E_S) >= c_min
    c_min = max(-0.5, min(0.95, float(min_correlation)))
    if e_mid_all > 1e-9:
        k_corr_max = math.sqrt((e_mid_all * (1.0 - c_min)) / max(1e-12, e_side * (1.0 + c_min)))
        if k > k_corr_max:
            k = max(0.50, k_corr_max)

    side_out = side * float(k)
    return np.stack([mid + side_out, mid - side_out], axis=1).astype(np.float32)


def polish_narration_studio_chain(
    narr_audio: np.ndarray,
    sample_rate: int = MASTER_SAMPLE_RATE,
) -> np.ndarray:
    """
    Applies a transparent FFmpeg ``mcompand`` split-band studio de-esser (`5.2 kHz`
    crossover): leaves `0-5.2 kHz` speech body at exact `1:1` unity while softly taming
    sharp `>5.2 kHz` `/s/` sibilance spikes above `-26 dB`.
    """
    if len(narr_audio) < 256:
        return narr_audio
    try:
        with tempfile.TemporaryDirectory(prefix="narr_deess_") as td:
            in_p = Path(td) / "in.wav"
            out_p = Path(td) / "out.wav"
            _write_stereo_wav(in_p, narr_audio, sample_rate=sample_rate, as_float=True)
            cmd = [
                "ffmpeg", "-y", "-hide_banner", "-nostdin",
                "-i", str(in_p),
                "-af", "mcompand=args=0.005\\,0.08 6 -40/-40\\,0/0 5200 | 0.003\\,0.05 6 -26/-26\\,-16/-19.5\\,0/-8 22000",
                "-c:a", "pcm_f32le",
                str(out_p),
            ]
            subprocess.run(cmd, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.PIPE, check=True)
            out = _load_audio_stereo_f32(out_p, sample_rate=sample_rate)
            return out[: len(narr_audio)] if len(out) >= len(narr_audio) else narr_audio
    except Exception:
        return narr_audio


def compute_speech_activity_envelope(
    narr_audio: Optional[np.ndarray],
    num_samples: int,
    sample_rate: int = MASTER_SAMPLE_RATE,
    *,
    attack_s: float = 0.020,
    release_s: float = 0.20,
) -> Optional[np.ndarray]:
    """
    Computes a smooth normalized `[0.0 .. 1.0]` sample-accurate vocal RMS activity follower
    from ``narr_audio`` so ducking & Mid-Side EQ track real syllables and micro-breaths.
    """
    if narr_audio is None or len(narr_audio) == 0:
        return None
    n = max(1, int(num_samples))
    mono = narr_audio.mean(axis=1) if narr_audio.ndim == 2 else narr_audio
    peak = float(np.max(np.abs(mono)))
    if peak < 1e-6:
        return None
    norm = mono * (0.70 / peak)

    win = max(1, int(0.020 * sample_rate))
    sq = np.square(norm.astype(np.float64))
    csum = np.concatenate(([0.0], np.cumsum(sq)))
    idx0 = np.maximum(0, np.arange(len(norm)) - win // 2)
    idx1 = np.minimum(len(norm), np.arange(len(norm)) + (win - win // 2))
    rms = np.sqrt(np.maximum(0.0, (csum[idx1] - csum[idx0]) / np.maximum(1, idx1 - idx0)))

    # Smooth 20ms hop envelope with asymmetric attack/release, then interpolate back to sample rate
    hop = max(1, int(0.010 * sample_rate))
    hop_rms = rms[::hop]
    hop_db = 20.0 * np.log10(np.maximum(1e-6, hop_rms))
    raw_act = np.clip((hop_db - (-42.0)) / 24.0, 0.0, 1.0)

    hop_sr = float(sample_rate) / float(hop)
    a_atk = math.exp(-1.0 / max(1.0, attack_s * hop_sr))
    a_rel = math.exp(-1.0 / max(1.0, release_s * hop_sr))
    sm = np.empty_like(raw_act)
    curr = float(raw_act[0]) if len(raw_act) else 0.0
    for k in range(len(raw_act)):
        v = float(raw_act[k])
        coef = a_atk if v > curr else a_rel
        curr = coef * curr + (1.0 - coef) * v
        sm[k] = curr

    xp = np.arange(len(sm), dtype=np.float64) * hop
    xs = np.arange(n, dtype=np.float64)
    return np.interp(xs, xp, sm).astype(np.float32)


def build_ducking_envelope(
    num_samples: int,
    sample_rate: int,
    speech_intervals: Sequence[Tuple[float, float]],
    base_db: float = -9.0,
    duck_db: float = -12.0,
    gap_bloom_db: float = -6.0,
    attack_s: float = 0.020,
    release_s: float = 0.40,
    min_gap_bloom_s: float = 0.60,
    *,
    speech_activity: Optional[np.ndarray] = None,
    continuous_lift_db: float = 0.0,
) -> np.ndarray:
    """
    Computes a per-sample linear gain envelope (float32, shape `(num_samples,)`)
    combining macro phrase plateaus (`duck_db` under speech, `gap_bloom_db` in gaps
    > `min_gap_bloom_s`) with optional continuous syllable-follower micro-breathing.
    """
    n = max(1, int(num_samples))
    # Fuse brief comma/breath pauses <= min_gap_bloom_s so the music bed never pumps nervously
    merged = _merge_intervals(list(speech_intervals), merge_gap_s=max(0.30, float(min_gap_bloom_s)))
    target_db = np.full(n, float(duck_db if merged else base_db), dtype=np.float32)

    if merged:
        # Mark only true pauses > min_gap_bloom_s that rise gently to gap_bloom_db ("room feel")
        prev_end = 0.0
        for idx, (s_start, s_end) in enumerate(merged):
            gap = s_start - prev_end
            if gap > min_gap_bloom_s:
                g0 = 0 if idx == 0 else int(round((prev_end + release_s * 0.45) * sample_rate))
                g1 = int(round((s_start - attack_s) * sample_rate))
                if g1 > g0:
                    target_db[max(0, g0) : min(n, g1)] = float(gap_bloom_db)
            prev_end = s_end

        # Trailing tail after final spoken phrase
        total_s = n / float(sample_rate)
        if (total_s - prev_end) > min_gap_bloom_s:
            g0 = int(round((prev_end + release_s * 0.45) * sample_rate))
            if g0 < n:
                target_db[max(0, g0) : n] = float(gap_bloom_db)

        # Apply duck_db across every active/merged speech block with tiny lookahead so
        # frame 0 of speech onset is already at full duck depth
        lookahead_samp = int(round(attack_s * sample_rate))
        for s_start, s_end in merged:
            i0 = max(0, int(round(s_start * sample_rate)) - lookahead_samp)
            i1 = min(n, int(round(s_end * sample_rate)))
            if i1 > i0:
                target_db[i0:i1] = float(duck_db)

    # Vectorized exact analytical solution to asymmetric 1-pole attack/release
    # smoothing across piecewise-constant dB plateaus (~1000x faster than Python loop)
    tau_atk = max(1.0, (attack_s * 0.35) * sample_rate)
    tau_rel = max(1.0, (release_s * 0.35) * sample_rate)
    inv_atk = 1.0 / tau_atk
    inv_rel = 1.0 / tau_rel

    smoothed_db = np.empty(n, dtype=np.float32)
    edges = np.flatnonzero(target_db[1:] != target_db[:-1]) + 1
    boundaries = np.concatenate(([0], edges, [n]))

    curr = float(target_db[0])
    max_len = int(np.max(np.diff(boundaries))) if len(boundaries) > 1 else n
    steps = np.arange(1, max_len + 1, dtype=np.float64)

    for b_idx in range(len(boundaries) - 1):
        s0 = int(boundaries[b_idx])
        s1 = int(boundaries[b_idx + 1])
        m = s1 - s0
        if m <= 0:
            continue
        tgt = float(target_db[s0])
        if abs(tgt - curr) < 1e-6:
            smoothed_db[s0:s1] = tgt
            curr = tgt
        else:
            inv_tau = inv_atk if tgt < curr else inv_rel
            decay = np.exp(-steps[:m] * inv_tau)
            smoothed_db[s0:s1] = (tgt + (curr - tgt) * decay).astype(np.float32)
            curr = float(smoothed_db[s1 - 1])

    if speech_activity is not None and float(continuous_lift_db) > 0.05 and len(speech_activity) >= n:
        act = np.clip(speech_activity[:n], 0.0, 1.0)
        micro_lift = float(continuous_lift_db) * np.square(1.0 - act)
        cap_db = float(max(duck_db, gap_bloom_db))
        smoothed_db = np.minimum(cap_db, smoothed_db + micro_lift.astype(np.float32))

    return np.power(10.0, smoothed_db / 20.0).astype(np.float32)


def apply_vocal_pocket_eq_ducking(
    music_audio: np.ndarray,
    sample_rate: int,
    duck_env_linear: np.ndarray,
    *,
    base_db: float = -9.0,
    duck_db: float = -12.0,
    eq_duck_db: float = -3.5,
    freq_hz: float = 2600.0,
    q: float = 0.75,
    mid_side_duck_db: float = 0.0,
) -> np.ndarray:
    """
    Carves a Mid-Side-aware dual-band studio vocal pocket (`freq_hz` ~ 2.6 kHz presence
    + 380 Hz low-mid warmth) proportionally to `duck_env_linear`. When stereo, concentrates
    EQ and `mid_side_duck_db` on the center (`Mid`) channel while preserving wide `Side` ambience.
    """
    if len(music_audio) == 0 or (abs(float(eq_duck_db)) < 0.05 and abs(float(mid_side_duck_db)) < 0.05):
        return music_audio
    span = float(base_db) - float(duck_db)
    if span <= 0.1:
        return music_audio

    env_db = 20.0 * np.log10(np.maximum(1e-6, duck_env_linear[: len(music_audio)]))
    activity = np.clip((float(base_db) - env_db) / span, 0.0, 1.0).astype(np.float32)
    if float(np.max(activity)) < 0.01:
        return music_audio

    eff_freq = max(20.0, min(float(freq_hz), 0.48 * float(sample_rate)))
    warmth_freq = max(20.0, min(380.0, 0.48 * float(sample_rate)))
    warmth_duck_db = float(eq_duck_db) * 0.65

    def _run_eq_filters(buf: np.ndarray) -> np.ndarray:
        if abs(float(eq_duck_db)) < 0.05:
            return buf
        try:
            import pedalboard as pb
            board = pb.Pedalboard([
                pb.PeakFilter(cutoff_frequency_hz=warmth_freq, gain_db=warmth_duck_db, q=0.70),
                pb.PeakFilter(cutoff_frequency_hz=eff_freq, gain_db=float(eq_duck_db), q=float(q)),
            ])
            return board(np.ascontiguousarray(buf.T, dtype=np.float32), float(sample_rate)).T
        except ImportError:
            from scipy.signal import sosfilt
            sos_rows = []
            for f_c, g_db, q_v in ((warmth_freq, warmth_duck_db, 0.70), (eff_freq, float(eq_duck_db), float(q))):
                w0 = 2.0 * math.pi * f_c / float(sample_rate)
                A = 10.0 ** (g_db / 40.0)
                alpha = math.sin(w0) / (2.0 * max(0.1, q_v))
                cos_w0 = math.cos(w0)
                b0 = 1.0 + alpha * A
                b1 = -2.0 * cos_w0
                b2 = 1.0 - alpha * A
                a0 = 1.0 + alpha / A
                a1 = -2.0 * cos_w0
                a2 = 1.0 - alpha / A
                sos_rows.append([b0 / a0, b1 / a0, b2 / a0, 1.0, a1 / a0, a2 / a0])
            sos = np.array(sos_rows, dtype=np.float64)
            return sosfilt(sos, buf.astype(np.float64), axis=0).astype(np.float32)

    if music_audio.ndim == 2 and music_audio.shape[1] == 2:
        mid = 0.5 * (music_audio[:, 0] + music_audio[:, 1])
        side = 0.5 * (music_audio[:, 0] - music_audio[:, 1])
        pocketed_ms = _run_eq_filters(np.stack([mid, side], axis=1))
        mid_eq = pocketed_ms[:, 0]
        side_eq = pocketed_ms[:, 1]
        # Concentrate vocal pocket & center yield on Mid; keep Side spacious (35% gentle EQ)
        mid_trim = np.power(10.0, (float(mid_side_duck_db) * activity) / 20.0).astype(np.float32)
        mid_out = (mid * (1.0 - activity) + mid_eq * activity) * mid_trim
        side_w = activity * 0.35
        side_out = side * (1.0 - side_w) + side_eq * side_w
        return np.stack([mid_out + side_out, mid_out - side_out], axis=1).astype(np.float32)

    pocketed = _run_eq_filters(music_audio)
    w = activity[:, None] if music_audio.ndim == 2 else activity
    return (music_audio * (1.0 - w) + pocketed * w).astype(np.float32)


# ── Beat / Spec -> Semantic SFX Inference ────────────────────────────────────

_BLOCK_DEFAULT_CUES: Dict[str, str] = {
    "KineticHookTakeover": "logo_land",
    "SectionMarker": "logo_land",
    "QuoteCallout": "logo_land",
    "StatCounterReveal": "data_reveal",
    "AnimatedBarRace": "data_reveal",
    "AnimatedPieReveal": "data_reveal",
    "SystemArchDiagram": "data_reveal",
    "FormulaDerivationStage": "data_reveal",
    "DataTableReveal": "data_reveal",
    "AnatomyLayerReveal": "data_reveal",
    "SplitPresenterCard": "card_pop",
    "ThreeStepCascade": "card_pop",
    "ListBulletCascade": "card_pop",
    "TimelineProgressBar": "card_pop",
    "VoxMapCallout": "card_pop",
    "TerminalTypingScene": "ui_click",
    "CodeDiffWalkthrough": "ui_click",
    "UIZoomSpotlight": "ui_click",
    "PhysicsDemo": "card_pop",
}

_TRANSITION_SFX_SET = {"whip_pan", "whip", "swish", "whip_left", "whip_right", "zoom", "zoom_cut", "slide", "push"}


def infer_sfx_cues_from_spec(
    beats: Sequence[Dict[str, Any]],
    fps: int = 30,
    narration_timeline: Optional[NarrationTimeline] = None,
) -> List[SFXCueEvent]:
    """
    Infers a clean, non-spammy list of ``SFXCueEvent`` triggers from a video spec's
    beats (or beat_sheet) and optional ``NarrationTimeline``.
    """
    events: List[SFXCueEvent] = []
    cursor_s = 0.0

    for idx, beat in enumerate(beats):
        block = str(beat.get("block", ""))
        dur_s = float(beat.get("duration_s") or (float(beat.get("duration_frames", 90)) / max(1, fps)))

        if beat.get("start_s") is not None:
            start_s = float(beat["start_s"])
        elif beat.get("start_frame") is not None:
            start_s = float(beat["start_frame"]) / max(1, fps)
        elif beat.get("anchor") and narration_timeline is not None:
            onset = narration_timeline.find_phrase_onset(str(beat["anchor"]))
            start_s = max(0.0, onset - float(beat.get("lead_sec", 0.0))) if onset is not None else cursor_s
        else:
            start_s = cursor_s

        cue = beat.get("sfx") or _BLOCK_DEFAULT_CUES.get(block)
        if cue in CUE_NAMES:
            # Multi-item cascade blocks emit staggered card pops / ticks
            if block in ("ThreeStepCascade", "ListBulletCascade"):
                extras = beat.get("extras") or {}
                stagger_s = float(extras.get("stagger_frames", 12)) / max(1, fps)
                count = 3 if block == "ThreeStepCascade" else min(4, len([k for k in (beat.get("text") or {}) if k.startswith("item")]) or 3)
                for s_i in range(count):
                    events.append(
                        SFXCueEvent(
                            cue="card_pop",
                            time_s=round(start_s + s_i * stagger_s, 3),
                            gain_db=-12.0,
                            reason=f"{beat.get('id', block)} item {s_i + 1}",
                        )
                    )
            elif block == "StatCounterReveal":
                events.append(SFXCueEvent(cue="counter_tick", time_s=round(start_s + 0.08, 3), gain_db=-16.0, reason="stat start"))
                events.append(SFXCueEvent(cue="data_reveal", time_s=round(start_s + min(1.5, dur_s * 0.6), 3), gain_db=-10.0, reason="stat lock"))
            else:
                gain = -9.0 if cue == "logo_land" else -11.0
                events.append(SFXCueEvent(cue=str(cue), time_s=round(start_s, 3), gain_db=gain, reason=f"{beat.get('id', block)}"))

        # Add soft air brush only on deliberate kinetic transitions
        trans = str(beat.get("transition") or "").strip().lower().replace("-", "_")
        if idx < len(beats) - 1 and trans in _TRANSITION_SFX_SET:
            trans_s = float(beat.get("transition_duration_frames", 12)) / max(1, fps)
            events.append(
                SFXCueEvent(
                    cue="whoosh_soft",
                    time_s=round(max(0.0, start_s + dur_s - trans_s), 3),
                    gain_db=-14.0,
                    reason=f"transition {trans}",
                )
            )

        cursor_s = max(cursor_s, start_s + dur_s)

    return events


# ── FFmpeg EBU R128 Loudness Measurement & Two-Pass Mastering ────────────────

def _parse_loudnorm_json(stderr_text: str) -> Dict[str, Any]:
    """Extracts the JSON telemetry block emitted by FFmpeg's `loudnorm` filter."""
    matches = re.findall(r"\{[^{}]*\"input_i\"[^{}]*\}", stderr_text, flags=re.DOTALL)
    if not matches:
        raise RuntimeError(f"FFmpeg loudnorm did not emit JSON telemetry:\n{stderr_text[-800:]}")
    return json.loads(matches[-1])


def measure_audio_loudness(
    media_path: Union[str, os.PathLike],
    target_lufs: float = BROADCAST_TARGET_LUFS,
    target_tp: float = BROADCAST_TARGET_TP,
    target_lra: float = BROADCAST_TARGET_LRA,
) -> Dict[str, Any]:
    """
    Runs FFmpeg EBU R128 `loudnorm=print_format=json` pass directly on an encoded
    audio or MP4 video file and returns measured integrated loudness, true peak, and LRA.
    """
    cmd = [
        "ffmpeg", "-hide_banner", "-nostdin", "-i", str(media_path),
        "-vn", "-af", f"loudnorm=I={target_lufs}:TP={target_tp}:LRA={target_lra}:print_format=json",
        "-f", "null", "-",
    ]
    res = subprocess.run(cmd, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.PIPE, check=True)
    raw = _parse_loudnorm_json(res.stderr.decode(errors="replace"))
    return raw


def _two_pass_loudnorm_master(
    premaster_wav: Union[str, os.PathLike],
    output_aac: Union[str, os.PathLike],
    target_lufs: float = BROADCAST_TARGET_LUFS,
    target_tp: float = BROADCAST_TARGET_TP,
    target_lra: float = BROADCAST_TARGET_LRA,
    sample_rate: int = MASTER_SAMPLE_RATE,
) -> Dict[str, Any]:
    """
    Executes two-pass FFmpeg `loudnorm` mastering on `premaster_wav` -> `output_aac`
    (48 kHz stereo AAC @ 192 kbps) hitting -14 LUFS / -1.5 dBTP broadcast spec.
    """
    Path(output_aac).parent.mkdir(parents=True, exist_ok=True)
    pass1 = measure_audio_loudness(premaster_wav, target_lufs=target_lufs, target_tp=target_tp, target_lra=target_lra)

    in_i = float(pass1.get("input_i", -99.0))
    in_tp = float(pass1.get("input_tp", -99.0))
    in_lra = float(pass1.get("input_lra", 0.0))
    in_thr = float(pass1.get("input_thresh", -70.0))
    offset = float(pass1.get("target_offset", 0.0))

    # Linear mode works accurately when input measurements are finite and non-silent
    use_linear = (
        math.isfinite(in_i)
        and in_i > -60.0
        and math.isfinite(in_tp)
        and math.isfinite(in_lra)
        and math.isfinite(in_thr)
        and math.isfinite(offset)
    )
    if use_linear:
        af = (
            f"loudnorm=I={target_lufs}:TP={target_tp}:LRA={target_lra}:"
            f"measured_I={in_i}:measured_TP={in_tp}:measured_LRA={in_lra}:"
            f"measured_thresh={in_thr}:offset={offset}:linear=true:print_format=json"
        )
    else:
        af = f"loudnorm=I={target_lufs}:TP={target_tp}:LRA={target_lra}:linear=false:print_format=json"

    cmd = [
        "ffmpeg", "-y", "-hide_banner", "-nostdin", "-i", str(premaster_wav),
        "-ar", str(int(sample_rate)), "-ac", "2",
        "-af", af,
        "-c:a", "aac", "-b:a", "192k",
        str(output_aac),
    ]
    res = subprocess.run(cmd, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.PIPE, check=True)
    return _parse_loudnorm_json(res.stderr.decode(errors="replace"))


def _refine_cue_for_visual(cue: str, source: str, label: str) -> str:
    """Maps generic CueSheet events onto specific studio SFX archetypes when descriptive."""
    if str(cue).startswith("transition_") or "Transition" in str(source):
        return cue
    text = f"{source} {label}".lower()
    if any(k in text for k in ("brain", "loupe", "scan", "hologram", "cortex")):
        if "arrow" not in text and "badge" not in text and "transition" not in cue:
            return "hologram_scan"
    if any(k in text for k in ("spark", "burst", "confetti")):
        return "sparkle"
    if any(k in text for k in ("peak", "dip", "counter", "tick")):
        return "counter_tick"
    if any(k in text for k in ("linegraph", "barchart", "formula", "eq", "gap", "ring")):
        if "highlight" not in text:
            return "data_reveal"
    if "highlight" in text:
        return "ui_click"
    return cue


def _resolve_beat_sheet_path(beat_sheet_path: Optional[Union[str, os.PathLike]]) -> Optional[Path]:
    """Resolves either `<project>/planning/beat_sheet.json` or legacy `<project>/beat_sheet.json`."""
    if not beat_sheet_path:
        return None
    p = Path(beat_sheet_path)
    if p.exists():
        return p
    if p.parent.name == "planning":
        alt = p.parent.parent / p.name
    else:
        alt = p.parent / "planning" / p.name
    return alt if alt.exists() else None


def _build_beat_query(beat_sheet_path: Optional[Union[str, os.PathLike]], mood_hint: Optional[str]) -> str:
    """Builds a descriptive keyword query string from ``beat_sheet.json`` and optional ``mood_hint``."""
    parts: List[str] = []
    if mood_hint:
        parts.append(str(mood_hint))
    resolved = _resolve_beat_sheet_path(beat_sheet_path)
    if resolved is not None:
        bs = json.loads(resolved.read_text(encoding="utf-8"))
        if bs.get("title"):
            parts.append(str(bs["title"]))
        for beat in bs.get("beats", []):
            parts.append(str(beat.get("intent", "")))
            parts.append(str(beat.get("visual", "")))
    return " ".join(parts) or "ambient science clean"


def _compute_animation_window_slice(
    cat_item: Dict[str, Any],
    cue_key: str,
    anim_dur_s: float,
) -> Tuple[float, float, float, float]:
    """
    Slices an SFX asset strictly to the visual animation's duration ``anim_dur_s``,
    centering the cut on ``peak_onset_s`` with natural click-free fades so the effect
    never lags behind or bleeds past the visual animation.
    Returns ``(clip_start_s, duration_s, fade_in_s, fade_out_s)``.
    """
    tot_dur = max(0.05, float(cat_item.get("duration_s", 1.0) or 1.0))
    a0 = float(cat_item.get("active_start_s", 0.0) or 0.0)
    a1 = float(cat_item.get("active_end_s", tot_dur) or tot_dur)
    pk_t = float(cat_item.get("peak_onset_s", a0) or a0)

    if cue_key in {"hologram_scan", "brain_scan"}:
        desired = max(1.10, min(2.40, anim_dur_s if anim_dur_s > 0.2 else 1.80))
    elif cue_key in {"whoosh_soft", "whip_fast", "logo_land", "transition_whip", "transition_zoom", "transition_fade"}:
        desired = max(0.32, min(0.75, anim_dur_s if anim_dur_s > 0.15 else 0.42))
    elif cue_key in {"card_pop", "ui_click", "counter_tick"}:
        desired = max(0.20, min(0.55, anim_dur_s if anim_dur_s > 0.15 else 0.36))
    else:
        desired = max(0.35, min(1.30, anim_dur_s if anim_dur_s > 0.15 else 0.85))

    act_span = max(0.14, a1 - a0 + 0.06)
    target_dur = min(tot_dur, desired, max(0.22, act_span))

    # Position slice so the loudest transient / swoosh peak lands inside the animation window
    if (pk_t - a0) <= target_dur * 0.45:
        start_s = max(0.0, a0 - 0.012)
    else:
        max_start = max(0.0, tot_dur - target_dur)
        start_s = max(max(0.0, a0 - 0.02), min(max_start, pk_t - target_dur * 0.42))

    fade_in_s = 0.012
    fade_out_s = round(max(0.08, min(0.28, target_dur * 0.44)), 3)
    return round(start_s, 3), round(target_dur, 3), fade_in_s, fade_out_s


def _polish_sfx_studio_chain(
    buf: np.ndarray,
    sample_rate: int,
    cue_key: str,
) -> np.ndarray:
    """
    Applies cinema/post-house JUCE Pedalboard DSP to an SFX buffer:
      - Sub rumble HPF (95 Hz UI / 35 Hz impacts)
      - Warm 11.5 kHz air roll-off + 2.5 kHz vocal-pocket tuck (prevents harshness)
      - Micro room cohesion reverb (wet=0.07) so SFX sit naturally alongside studio speech.
    """
    if len(buf) < 64:
        return buf
    try:
        import pedalboard as pb
        is_heavy = cue_key in {"logo_land", "bass_drop", "transition_zoom"}
        hpf_hz = 35.0 if is_heavy else 95.0
        filters = [
            pb.HighpassFilter(cutoff_frequency_hz=hpf_hz),
            pb.LowpassFilter(cutoff_frequency_hz=11800.0),
            pb.PeakFilter(cutoff_frequency_hz=2500.0, gain_db=-2.5, q=0.8),
            pb.Reverb(room_size=0.16, damping=0.68, wet_level=0.07, dry_level=0.93, width=0.65),
        ]
        board = pb.Pedalboard(filters)
        out = board(np.ascontiguousarray(buf.T, dtype=np.float32), float(sample_rate)).T
        return np.ascontiguousarray(out, dtype=np.float32)
    except Exception:
        return buf


def select_sfx_for_project(
    cues_path: Union[str, os.PathLike],
    *,
    beat_sheet_path: Optional[Union[str, os.PathLike]] = None,
    seed: int = 42,
    style_tier: Optional[str] = "realistic_studio",
) -> List[SFXCueEvent]:
    """
    Phase 5 SFX Selector: reads ``cues.json`` and resolves each cue onto realistic,
    animation-duration-matched, peak-centered, collision-free WAV events from
    ``sound_effects/catalog.json`` with no background music.
    """
    del beat_sheet_path  # Reserved for future per-beat SFX energy pacing
    sfx_events: List[SFXCueEvent] = []
    p = Path(cues_path)
    if not p.exists():
        return sfx_events

    selector = SFXCueSelector(seed=seed)
    cues_raw = json.loads(p.read_text(encoding="utf-8"))
    fps = max(1, int(cues_raw.get("fps", 30) or 30))
    last_hit_t = -999.0
    last_hit_was_transition = False

    for item in sorted(cues_raw.get("events", []), key=lambda x: float(x.get("time_s", 0.0))):
        raw_cue = str(item.get("cue", "card_pop"))
        src = str(item.get("source", ""))
        lbl = str(item.get("label", item.get("reason", "")))
        t_s = float(item.get("time_s", 0.0))
        eff_cue = _refine_cue_for_visual(raw_cue, src, lbl)
        is_trans = str(raw_cue).startswith("transition_") or "Transition" in src

        # Prevent redundant double-thuds within 180ms (allow clean air whoosh + chime transition pairs cleanly)
        if (t_s - last_hit_t) < 0.18 and not (last_hit_was_transition and not is_trans and raw_cue == "spark_reveal"):
            continue

        cat_item = selector.select_catalog_entry(eff_cue, time_s=t_s, style_tier=style_tier)
        if cat_item is None:
            continue

        dur_frames = int(item.get("duration_frames", 1) or 1)
        raw_anim_s = (float(dur_frames) / float(fps)) if dur_frames > 1 else 0.45
        clip_s, dur_cap, fi_s, fo_s = _compute_animation_window_slice(cat_item, eff_cue, raw_anim_s)

        if item.get("clip_start_s", 0.0):
            clip_s = float(item["clip_start_s"])
        if item.get("duration_s") is not None:
            dur_cap = float(item["duration_s"])

        # Subtle spatial stereo placement matching on-screen layout zones
        pan = float(item.get("pan", 0.0) or 0.0)
        low_txt = f"{src} {lbl}".lower()
        if pan == 0.0:
            if any(k in low_txt for k in ("self-monitoring", "error detection", "decision making")):
                pan = 0.15
            elif "lifelong learning" in low_txt:
                pan = 0.14
            elif "critical thinking" in low_txt:
                pan = -0.14
            elif "pfc_arrows" in low_txt:
                pan = -0.10

        base_gain = float(item.get("gain_db", -12.0))
        if eff_cue == "hologram_scan":
            base_gain = -16.5
        elif eff_cue == "sparkle":
            base_gain = -13.5
        elif eff_cue == "counter_tick":
            base_gain = -13.5
        elif eff_cue == "whoosh_soft":
            base_gain = -13.5

        sfx_events.append(
            SFXCueEvent(
                cue=eff_cue,
                time_s=round(t_s, 4),
                gain_db=round(base_gain, 2),
                pan=pan,
                variant_path=str(cat_item["_abs_path"]),
                reason=lbl or src,
                clip_start_s=clip_s,
                duration_s=dur_cap,
                fade_in_s=fi_s,
                fade_out_s=fo_s,
            )
        )
        last_hit_t = t_s
        last_hit_was_transition = is_trans
    return sfx_events


def select_music_for_project(
    beat_sheet_path: Union[str, os.PathLike],
    *,
    mood_hint: Optional[str] = None,
    top_k: int = 3,
) -> Dict[str, Any]:
    """
    Phase 6 Music Selector: inspects ``beat_sheet.json`` narrative intent and ranks the
    top ``top_k`` voice-safe instrumental beds from ``background_music/catalog.json``.
    """
    query = _build_beat_query(beat_sheet_path, mood_hint)
    candidates = rank_music_from_catalog(query, prefer_voice_safe=True, top_k=top_k)
    best = candidates[0] if candidates else None
    return {
        "query": query[:240],
        "music_track": best,
        "music_path": str(best["_abs_path"]) if best else None,
        "candidates": candidates,
    }


def select_audio_for_project(
    beat_sheet_path: Union[str, os.PathLike],
    *,
    cues_path: Optional[Union[str, os.PathLike]] = None,
    mood_hint: Optional[str] = None,
    seed: int = 42,
) -> Dict[str, Any]:
    """Combined convenience wrapper combining ``select_music_for_project`` + ``select_sfx_for_project``."""
    music_res = select_music_for_project(beat_sheet_path, mood_hint=mood_hint)
    sfx_events = select_sfx_for_project(cues_path, beat_sheet_path=beat_sheet_path, seed=seed) if cues_path else []
    return {
        **music_res,
        "sfx_events": sfx_events,
    }


# ── SoundDirector Orchestrator ───────────────────────────────────────────────

def _measure_k_weighted_lufs(audio: np.ndarray, sample_rate: int = MASTER_SAMPLE_RATE) -> float:
    """
    Computes active ITU-R BS.1770-4 K-weighted integrated loudness (LUFS) on an audio
    buffer so sub-heavy vs mid-forward music beds match perceptual volume accurately.
    """
    if len(audio) < 64:
        return -70.0
    arr = np.asarray(audio, dtype=np.float64)
    if arr.ndim == 1:
        arr = arr[:, None]
    try:
        from scipy.signal import sosfilt
        # ITU-R BS.1770-4 bilinear pre-filter (high shelf +4 dB @ 1681.97 Hz) & RLB HPF (@ 38.14 Hz)
        fs = float(max(8000, sample_rate))
        f0 = 1681.974450955533
        G = 3.999843853973347
        Q1 = 0.7071752369554196
        K1 = math.tan(math.pi * f0 / fs)
        Vh = 10.0 ** (G / 20.0)
        Vb = Vh ** 0.4996667741545416
        a0 = 1.0 + K1 / Q1 + K1 * K1
        s1 = [
            (Vh + Vb * K1 / Q1 + K1 * K1) / a0,
            2.0 * (K1 * K1 - Vh) / a0,
            (Vh - Vb * K1 / Q1 + K1 * K1) / a0,
            1.0,
            2.0 * (K1 * K1 - 1.0) / a0,
            (1.0 - K1 / Q1 + K1 * K1) / a0,
        ]
        f0_h = 38.13547087602444
        Q2 = 0.5003270373238773
        K2 = math.tan(math.pi * f0_h / fs)
        s2 = [
            1.0,
            -2.0,
            1.0,
            1.0,
            2.0 * (K2 * K2 - 1.0) / (1.0 + K2 / Q2 + K2 * K2),
            (1.0 - K2 / Q2 + K2 * K2) / (1.0 + K2 / Q2 + K2 * K2),
        ]
        kw = sosfilt(np.array([s1, s2], dtype=np.float64), arr, axis=0)
    except Exception:
        kw = arr

    # Gate silent edges / fade tails using 200ms blocks within 20 dB of median active power
    blk = max(1, int(0.20 * sample_rate))
    n_blk = len(kw) // blk
    if n_blk >= 2:
        trimmed = kw[: n_blk * blk].reshape(n_blk, blk, kw.shape[1])
        blk_pow = np.sum(np.mean(trimmed * trimmed, axis=1), axis=1)
        abs_ok = blk_pow[blk_pow >= 10.0 ** (-55.0 / 10.0)]
        if len(abs_ok) > 0:
            rel_thr = float(np.mean(abs_ok)) * (10.0 ** (-10.0 / 10.0))
            gated = abs_ok[abs_ok >= rel_thr]
            z = float(np.mean(gated)) if len(gated) > 0 else float(np.mean(abs_ok))
            return float(-0.691 + 10.0 * math.log10(max(1e-12, z)))
    z = float(np.sum(np.mean(kw * kw, axis=0)))
    return float(-0.691 + 10.0 * math.log10(max(1e-12, z)))


class SoundDirector:
    """
    Automates multi-track audio composition (Narration + Auto-Ducked Music Bed
    + Variant-Rotated SFX) and two-pass -14 LUFS broadcast mastering.
    """

    def __init__(self, sample_rate: int = MASTER_SAMPLE_RATE, seed: int = 42) -> None:
        self.sample_rate = int(sample_rate)
        self.seed = int(seed)
        ensure_sfx_library()

    def _prepare_music_source(
        self,
        raw_music: np.ndarray,
        cue: MusicCueEvent,
        target_n: int,
    ) -> Optional[np.ndarray]:
        """Aligns cue entry/tempo to requested musical downbeats, slices, and loops cleanly."""
        src_start = float(cue.source_start_s)
        src_end = cue.source_end_s
        eff_ratio = float(getattr(cue, "tempo_ratio", 1.0) or 1.0)
        sync_beat = getattr(cue, "sync_beat_s", None)
        sync_end_beat = getattr(cue, "sync_end_beat_s", None)

        if sync_beat is not None and len(raw_music) > self.sample_rate:
            beat_info = analyze_music_beats(raw_music, sample_rate=self.sample_rate)
            beats = [b for b in beat_info.get("beat_times_s", []) if b >= max(0.0, src_start)]
            if beats:
                target_off = max(0.0, float(sync_beat) - float(cue.start_s))
                # Pick earliest beat at or above target_off so aligned source_start >= 0
                cand_beats = [b for b in beats if (b - src_start) >= max(0.0, target_off - 0.15)]
                b_in = cand_beats[0] if cand_beats else beats[0]
                if sync_end_beat is not None and float(sync_end_beat) > float(sync_beat) + 1.5:
                    target_span = float(sync_end_beat) - float(sync_beat)
                    later = [b for b in beats if b > b_in + 1.0]
                    if later:
                        b_end = min(later, key=lambda b: abs((b - b_in) - target_span))
                        raw_span = b_end - b_in
                        if raw_span > 1.0:
                            calc_ratio = raw_span / target_span
                            if 0.96 <= calc_ratio <= 1.04:
                                eff_ratio = calc_ratio
                src_start = max(0.0, b_in - target_off * eff_ratio)

        sliced_music = slice_and_fade_audio(
            raw_music,
            sample_rate=self.sample_rate,
            start_s=src_start,
            end_s=src_end,
        )
        if len(sliced_music) == 0:
            return None
        if abs(eff_ratio - 1.0) > 0.002:
            sliced_music = apply_rubberband_tempo(sliced_music, sample_rate=self.sample_rate, tempo_ratio=eff_ratio)
        if cue.loop:
            return tile_with_crossfade(
                sliced_music,
                target_n,
                sample_rate=self.sample_rate,
                crossfade_s=cue.loop_crossfade_s,
            )
        take = min(target_n, len(sliced_music))
        return sliced_music[:take].copy()

    def _render_music_cue_audio(
        self,
        cue: MusicCueEvent,
        target_n: int,
        seed: int = 42,
        *,
        equal_power_in: bool = False,
        equal_power_out: bool = False,
        fade_in_override_s: Optional[float] = None,
        fade_out_override_s: Optional[float] = None,
        smart_stereo_width: bool = True,
    ) -> Optional[np.ndarray]:
        """Loads, beat-aligns, trims/loops, cleans sub-rumble, balances stereo width, LUFS normalizes, and fades one music cue."""
        if target_n <= 0:
            return None

        cue_buf: Optional[np.ndarray] = None
        if cue.music_path and os.path.exists(cue.music_path):
            raw_music = _load_audio_stereo_f32(cue.music_path, sample_rate=self.sample_rate)
            cue_buf = self._prepare_music_source(raw_music, cue, target_n)
        elif cue.music_mood:
            catalog_track = resolve_music_from_catalog(cue.music_mood)
            if catalog_track is not None:
                raw_music = _load_audio_stereo_f32(catalog_track["_abs_path"], sample_rate=self.sample_rate)
                cue_buf = self._prepare_music_source(raw_music, cue, target_n)
            else:
                synth_dur = float(target_n) / float(self.sample_rate)
                cue_buf = _synth_ambient_music_bed(
                    duration_s=synth_dur,
                    mood=cue.music_mood,
                    sample_rate=self.sample_rate,
                    seed=seed,
                )[:target_n]

        if cue_buf is None or len(cue_buf) == 0:
            return None

        # Studio cleanup: strip infrasonic < 38 Hz sub rumble + smooth dynamic transient spikes
        try:
            from scipy.signal import butter, sosfilt
            sos_sub = butter(2, 38.0, btype="highpass", fs=float(self.sample_rate), output="sos")
            cue_buf = sosfilt(sos_sub, cue_buf.astype(np.float64), axis=0).astype(np.float32)
        except Exception:
            pass
        if smart_stereo_width:
            cue_buf = normalize_stereo_width(cue_buf, sample_rate=self.sample_rate)
        try:
            import pedalboard as pb
            if len(cue_buf) > 4096:
                lvl = pb.Pedalboard([pb.Compressor(threshold_db=-26.0, ratio=1.8, attack_ms=25.0, release_ms=180.0)])
                cue_buf = np.ascontiguousarray(
                    lvl(np.ascontiguousarray(cue_buf.T, dtype=np.float32), float(self.sample_rate)).T,
                    dtype=np.float32,
                )
        except Exception:
            pass

        # Match perceived cue loudness by ITU-R BS.1770 K-weighted LUFS (-26.5 LUFS nominal) with -2.5 dBFS peak guard
        cue_lufs = _measure_k_weighted_lufs(cue_buf, sample_rate=self.sample_rate)
        if cue_lufs > -65.0:
            lufs_gain = float(10.0 ** ((-26.5 - cue_lufs) / 20.0))
            pk_after = float(np.max(np.abs(cue_buf))) * lufs_gain
            if pk_after > 0.75:
                lufs_gain *= (0.75 / pk_after)
            cue_buf = cue_buf * lufs_gain
        if abs(float(cue.gain_db)) > 1e-4:
            cue_buf = cue_buf * float(10.0 ** (float(cue.gain_db) / 20.0))

        eff_fi = cue.fade_in_s if fade_in_override_s is None else float(fade_in_override_s)
        eff_fo = cue.fade_out_s if fade_out_override_s is None else float(fade_out_override_s)
        return slice_and_fade_audio(
            cue_buf,
            sample_rate=self.sample_rate,
            fade_in_s=eff_fi,
            fade_out_s=eff_fo,
            equal_power_in=equal_power_in,
            equal_power_out=equal_power_out,
        )

    def mix(
        self,
        spec: Union[SoundSpec, str, os.PathLike],
        output_dir: Union[str, os.PathLike],
        video_path: Optional[Union[str, os.PathLike]] = None,
        muxed_video_path: Optional[Union[str, os.PathLike]] = None,
    ) -> Tuple[Path, Optional[Path], LoudnessReport]:
        """
        Mixes narration, auto-ducked music bed, and rotated SFX cues, runs two-pass
        loudnorm mastering -> ``audio_master.aac``, optionally muxes into MP4, and
        verifies final encoded loudness -> ``loudness_report.json``.

        Returns:
            ``(audio_master_aac_path, final_mp4_path_or_None, LoudnessReport)``
        """
        if not isinstance(spec, SoundSpec):
            spec = SoundSpec.load(spec)

        out_dir = Path(output_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        selector = SFXCueSelector(seed=spec.seed or self.seed)

        # 1. Load narration & determine duration + speech intervals
        narr_audio: Optional[np.ndarray] = None
        speech_intervals: List[Tuple[float, float]] = []
        duration_s = float(spec.total_duration_s or 0.0)

        if spec.narration_timeline and os.path.exists(spec.narration_timeline):
            tl = NarrationTimeline.load(spec.narration_timeline)
            speech_intervals = extract_speech_intervals_from_timeline(tl)
            duration_s = max(duration_s, tl.total_duration())

        if spec.narration_wav and os.path.exists(spec.narration_wav):
            narr_audio = _load_audio_stereo_f32(spec.narration_wav, sample_rate=self.sample_rate)
            wav_dur = len(narr_audio) / float(self.sample_rate)
            duration_s = max(duration_s, wav_dur)
            wav_intervals = detect_speech_intervals_from_wav(spec.narration_wav, threshold_db=-32.0, window_s=0.025)
            if not speech_intervals:
                speech_intervals = wav_intervals
            elif wav_intervals:
                # Union transcript phrases with WAV acoustic energy so trailing /s/ tails stay ducked
                speech_intervals = _merge_intervals(list(speech_intervals) + list(wav_intervals), merge_gap_s=0.18)

        if duration_s <= 0.0:
            max_sfx_t = max((e.time_s + 1.0 for e in spec.sfx_events), default=3.0)
            duration_s = max(3.0, max_sfx_t)

        n_samples = max(1, int(round(duration_s * self.sample_rate)))
        mix_buf = np.zeros((n_samples, 2), dtype=np.float32)

        # 2. Overlay narration (split-band mcompand de-esser + K-weighted -14.2 LUFS leveling)
        if narr_audio is not None and len(narr_audio) > 0:
            if getattr(spec, "narration_deess", True):
                narr_audio = polish_narration_studio_chain(narr_audio, sample_rate=self.sample_rate)
            narr_lufs = _measure_k_weighted_lufs(narr_audio, sample_rate=self.sample_rate)
            peak = float(np.max(np.abs(narr_audio)))
            if narr_lufs > -60.0:
                gain = float(10.0 ** ((-14.2 - narr_lufs) / 20.0))
                if peak * gain > 0.78:
                    gain = 0.78 / peak
            else:
                gain = (0.70 / peak) if peak > 1e-6 else 1.0
            copy_len = min(n_samples, len(narr_audio))
            mix_buf[:copy_len] += narr_audio[:copy_len] * gain

        # 3. Music bed(s) + beat-sync + cut/loop/fade + syllable/M-S auto-ducking
        active_cues: List[MusicCueEvent] = list(getattr(spec, "music_cues", []) or [])
        if not active_cues and (spec.music_path or spec.music_mood):
            active_cues = [
                MusicCueEvent(
                    music_path=spec.music_path,
                    music_mood=spec.music_mood,
                    start_s=float(spec.music_offset_s),
                    end_s=duration_s,
                    source_start_s=float(spec.music_start_s),
                    source_end_s=spec.music_end_s,
                    fade_in_s=float(spec.music_fade_in_s),
                    fade_out_s=float(spec.music_fade_out_s),
                    loop=bool(spec.music_loop),
                    loop_crossfade_s=float(spec.music_loop_crossfade_s),
                )
            ]

        music_cues_mixed = 0
        if active_cues:
            speech_act = compute_speech_activity_envelope(
                narr_audio,
                num_samples=n_samples,
                sample_rate=self.sample_rate,
                attack_s=spec.duck_attack_s,
                release_s=max(0.16, float(spec.duck_release_s) * 0.52),
            )
            duck_env = build_ducking_envelope(
                num_samples=n_samples,
                sample_rate=self.sample_rate,
                speech_intervals=speech_intervals,
                base_db=spec.base_music_db,
                duck_db=spec.speech_duck_db,
                gap_bloom_db=spec.gap_bloom_db,
                attack_s=spec.duck_attack_s,
                release_s=spec.duck_release_s,
                min_gap_bloom_s=spec.min_gap_bloom_s,
                speech_activity=speech_act,
                continuous_lift_db=float(getattr(spec, "continuous_duck_lift_db", 1.8)),
            )
            ordered_cues = sorted(active_cues, key=lambda c: float(c.start_s))
            cue_bounds = [
                (
                    max(0.0, float(c.start_s)),
                    min(duration_s, max(max(0.0, float(c.start_s)), float(c.end_s) if c.end_s is not None else duration_s)),
                )
                for c in ordered_cues
            ]
            for idx, cue in enumerate(ordered_cues):
                t0, t1 = cue_bounds[idx]
                cue_start_idx = max(0, min(n_samples, int(round(t0 * self.sample_rate))))
                cue_end_idx = max(cue_start_idx, min(n_samples, int(round(t1 * self.sample_rate))))
                cue_target_n = cue_end_idx - cue_start_idx
                if cue_target_n <= 0:
                    continue

                # Equal-power crossfade over exact overlap span when consecutive cues overlap cleanly
                prev_overlap = (cue_bounds[idx - 1][1] - t0) if idx > 0 else 0.0
                next_overlap = (t1 - cue_bounds[idx + 1][0]) if (idx + 1 < len(ordered_cues)) else 0.0
                eq_in = prev_overlap > 0.05 and float(cue.fade_in_s) > 0.0
                eq_out = next_overlap > 0.05 and float(cue.fade_out_s) > 0.0
                fi_ovr = prev_overlap if eq_in else None
                fo_ovr = next_overlap if eq_out else None

                cue_audio = self._render_music_cue_audio(
                    cue,
                    cue_target_n,
                    seed=spec.seed or self.seed,
                    equal_power_in=eq_in,
                    equal_power_out=eq_out,
                    fade_in_override_s=fi_ovr,
                    fade_out_override_s=fo_ovr,
                    smart_stereo_width=bool(getattr(spec, "smart_stereo_width", True)),
                )
                if cue_audio is None or len(cue_audio) == 0:
                    continue

                env_slice = duck_env[cue_start_idx : cue_start_idx + len(cue_audio)]
                eff_eq_duck = float(spec.eq_duck_db if cue.eq_duck_db is None else cue.eq_duck_db)
                eff_ms_duck = float(getattr(spec, "mid_side_duck_db", -2.0))
                if speech_intervals and (abs(eff_eq_duck) >= 0.05 or abs(eff_ms_duck) >= 0.05):
                    cue_audio = apply_vocal_pocket_eq_ducking(
                        cue_audio,
                        self.sample_rate,
                        env_slice,
                        base_db=spec.base_music_db,
                        duck_db=spec.speech_duck_db,
                        eq_duck_db=eff_eq_duck,
                        freq_hz=float(getattr(spec, "eq_duck_freq_hz", 2600.0)),
                        q=float(getattr(spec, "eq_duck_q", 0.75)),
                        mid_side_duck_db=eff_ms_duck,
                    )
                mix_buf[cue_start_idx : cue_start_idx + len(cue_audio)] += (
                    cue_audio * env_slice[:, None]
                )
                music_cues_mixed += 1

        # 4. Variant-rotated studio SFX cues (with active onset trim + normalized gain)
        sfx_mixed = 0
        for ev in sorted(spec.sfx_events, key=lambda e: e.time_s):
            cat_meta: Optional[Dict[str, Any]] = None
            if ev.variant_path and os.path.exists(ev.variant_path):
                wav_p = Path(ev.variant_path)
                cat_meta = selector._catalog_by_path.get(str(wav_p)) or selector._catalog_by_path.get(os.path.abspath(str(wav_p)))
            else:
                cat_meta = selector.select_catalog_entry(ev.cue, time_s=ev.time_s)
                if cat_meta is None:
                    continue
                wav_p = Path(cat_meta["_abs_path"])
            ev.variant_path = str(wav_p)

            eff_clip_start = ev.clip_start_s
            eff_gain_db = float(ev.gain_db)
            eff_dur_s = ev.duration_s
            eff_fade_out_s = float(ev.fade_out_s)
            if cat_meta is not None:
                if eff_clip_start <= 0.0:
                    eff_clip_start = float(cat_meta.get("recommended_clip_start_s", 0.0) or 0.0)
                eff_gain_db += float(cat_meta.get("recommended_gain_offset_db", 0.0) or 0.0)
                if eff_dur_s is None and float(cat_meta.get("duration_s", 0.0) or 0.0) > 2.2:
                    # Keep punctuation hits crisp rather than ringing into subsequent phrases
                    if ev.cue not in {"ambience_bed", "ambience_nature"}:
                        eff_dur_s = 1.65
                        eff_fade_out_s = max(eff_fade_out_s, 0.25)

            sfx_raw = _load_audio_stereo_f32(wav_p, sample_rate=self.sample_rate)
            sfx_buf = slice_and_fade_audio(
                sfx_raw, sample_rate=self.sample_rate,
                start_s=eff_clip_start, duration_s=eff_dur_s,
                fade_in_s=max(0.010, float(ev.fade_in_s)),
                fade_out_s=max(0.06, eff_fade_out_s),
            )
            sfx_buf = _polish_sfx_studio_chain(sfx_buf, self.sample_rate, ev.cue)
            if len(sfx_buf) == 0:
                continue
            gain_lin = 10.0 ** (eff_gain_db / 20.0)
            pan = max(-1.0, min(1.0, float(ev.pan)))
            pan_l = math.cos((pan + 1.0) * math.pi * 0.25)
            pan_r = math.sin((pan + 1.0) * math.pi * 0.25)

            start_idx = max(0, int(round(ev.time_s * self.sample_rate)))
            if start_idx >= n_samples:
                continue
            avail = min(len(sfx_buf), n_samples - start_idx)
            mix_buf[start_idx : start_idx + avail, 0] += sfx_buf[:avail, 0] * gain_lin * pan_l
            mix_buf[start_idx : start_idx + avail, 1] += sfx_buf[:avail, 1] * gain_lin * pan_r
            sfx_mixed += 1

        # Optional studio master bus glue + lookahead limiter before two-pass loudnorm
        if getattr(spec, "master_glue", True) and len(mix_buf) > 0:
            try:
                import pedalboard as pb
                glue_board = pb.Pedalboard([
                    pb.Compressor(threshold_db=-10.0, ratio=1.6, attack_ms=15.0, release_ms=120.0),
                    pb.Limiter(threshold_db=-1.0, release_ms=60.0),
                ])
                mix_buf = np.ascontiguousarray(
                    glue_board(np.ascontiguousarray(mix_buf.T, dtype=np.float32), float(self.sample_rate)).T,
                    dtype=np.float32,
                )
            except ImportError:
                pass

        # Soft safety limiter before loudnorm to prevent pre-master clipping
        max_sample = float(np.max(np.abs(mix_buf))) if len(mix_buf) else 0.0
        if max_sample > 0.94:
            mix_buf = np.tanh(mix_buf * (0.94 / max_sample)) * 0.94

        # 5. Two-pass FFmpeg loudnorm mastering -> audio_master.aac
        audio_master_aac = out_dir / "audio_master.aac"
        with tempfile.TemporaryDirectory(prefix="sound_director_") as tmp_dir:
            premaster_wav = Path(tmp_dir) / "premaster.wav"
            _write_stereo_wav(premaster_wav, mix_buf, sample_rate=self.sample_rate, as_float=True)
            _two_pass_loudnorm_master(
                premaster_wav,
                audio_master_aac,
                target_lufs=spec.target_lufs,
                target_tp=spec.target_tp,
                sample_rate=self.sample_rate,
            )

        # 6. Mux with MP4 if requested, then verify loudness ON ENCODED OUTPUT
        final_mp4: Optional[Path] = None
        target_measure_file: Path = audio_master_aac

        if video_path and os.path.exists(video_path):
            final_mp4 = Path(muxed_video_path) if muxed_video_path else (out_dir / f"{Path(video_path).stem}_master.mp4")
            mux_cmd = [
                "ffmpeg", "-y", "-hide_banner", "-nostdin",
                "-i", str(video_path),
                "-i", str(audio_master_aac),
                "-map", "0:v:0", "-map", "1:a:0",
                "-c:v", "copy", "-c:a", "copy",
                "-shortest", "-movflags", "+faststart",
                str(final_mp4),
            ]
            subprocess.run(mux_cmd, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.PIPE, check=True)
            target_measure_file = final_mp4

        # Measure actual final encoded file (MP4 when present, else AAC)
        measured = measure_audio_loudness(
            target_measure_file,
            target_lufs=spec.target_lufs,
            target_tp=spec.target_tp,
        )
        def _finite_or(raw_v: Any, default_v: float) -> float:
            try:
                f_v = float(raw_v)
                return f_v if math.isfinite(f_v) else default_v
            except (TypeError, ValueError):
                return default_v

        i_lufs = _finite_or(measured.get("input_i", -99.0), -99.0)
        tp_db = _finite_or(measured.get("input_tp", -99.0), -99.0)
        lra_lu = _finite_or(measured.get("input_lra", 0.0), 0.0)
        thr_lufs = _finite_or(measured.get("input_thresh", -70.0), -70.0)

        passes_lufs = abs(i_lufs - spec.target_lufs) <= 1.5
        passes_tp = tp_db <= (spec.target_tp + 0.5)
        report = LoudnessReport(
            target_lufs=spec.target_lufs,
            target_tp_db=spec.target_tp,
            measured_file=str(target_measure_file.resolve()),
            integrated_lufs=round(i_lufs, 2),
            true_peak_dbtp=round(tp_db, 2),
            lra_lu=round(lra_lu, 2),
            threshold_lufs=round(thr_lufs, 2),
            passes_lufs=passes_lufs,
            passes_true_peak=passes_tp,
            passes_broadcast_spec=(passes_lufs and passes_tp),
            sfx_events_mixed=sfx_mixed,
            music_cues_mixed=music_cues_mixed,
        )
        report.save(out_dir / "loudness_report.json")
        return audio_master_aac, final_mp4, report
