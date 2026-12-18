"""
engine/audio/narration_pipeline.py
Narration Pipeline — Phase 1 of the AI Video Production System.

Responsibilities:
  1. Synthesize narration audio from script text via pluggable TTS providers
     (ElevenLabs cloud, Kokoro local, Piper local — zero-cost fallback).
  2. Run forced word-level alignment (WhisperX or ElevenLabs Scribe) to produce
     narration_timeline.json with per-word timestamps and Rhubarb-compatible
     viseme codes — ready for SceneTimeline.anchor() and SpeechSyncTrack.
  3. Detect silence gaps and phrase boundaries (never cut mid-phrase rule).
  4. Optionally run Rhubarb Lip Sync CLI for frame-accurate viseme TSV output.

Output contract (narration_timeline.json):
  {
    "words": [
      { "word": "Welcome", "start": 0.42, "end": 0.71, "viseme": "B" },
      ...
    ],
    "phrases": [
      { "text": "Welcome to the future", "start": 0.42, "end": 2.10 },
      ...
    ],
    "silence_gaps": [
      { "start": 2.10, "end": 2.90 },
      ...
    ],
    "meta": {
      "duration_s": 42.3,
      "provider": "elevenlabs",
      "voice_id": "Rachel",
      "audio_path": "outputs/client/narration.wav",
      "created_at": "2026-11-30T22:00:00"
    }
  }

Dependencies (all commercially permissive):
  - requests          — ElevenLabs REST API (MIT)
  - whisperx          — optional, local forced alignment (MIT)
  - numpy             — already in pyproject.toml
  - subprocess/shutil — Rhubarb CLI, Piper CLI (stdlib)
"""

from __future__ import annotations

import difflib
import json
import os
import re
import shutil
import subprocess
import tempfile
import time
from abc import ABC, abstractmethod
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

__all__ = [
    "NarrationPipeline",
    "NarrationTimeline",
    "WordEntry",
    "PhraseEntry",
    "SilenceGap",
    "ElevenLabsTTS",
    "KokoroTTS",
    "PiperTTS",
]

# ── Data structures ────────────────────────────────────────────────────────────

@dataclass
class WordEntry:
    """Single aligned word with timing and viseme hint."""
    word: str
    start: float          # seconds from audio start
    end: float            # seconds
    viseme: str = "X"     # Rhubarb Preston-Blair shape at word midpoint
    confidence: float = 1.0

    def midpoint(self) -> float:
        return (self.start + self.end) / 2.0

    def duration(self) -> float:
        return max(0.0, self.end - self.start)


@dataclass
class PhraseEntry:
    """Contiguous phrase boundary (no cuts allowed inside)."""
    text: str
    start: float
    end: float
    word_indices: List[int] = field(default_factory=list)  # indices into WordEntry list


@dataclass
class SilenceGap:
    """Detected silence span (safe cut point)."""
    start: float
    end: float

    def duration(self) -> float:
        return max(0.0, self.end - self.start)


@dataclass
class NarrationMeta:
    duration_s: float
    provider: str
    voice_id: str
    audio_path: str
    created_at: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    model: str = ""
    sample_rate: int = 44100
    alignment_method: str = "whisperx"


@dataclass
class NarrationTimeline:
    """
    Complete narration timing data for a single audio track.
    Serialized to narration_timeline.json alongside the audio file.
    """
    words: List[WordEntry] = field(default_factory=list)
    phrases: List[PhraseEntry] = field(default_factory=list)
    silence_gaps: List[SilenceGap] = field(default_factory=list)
    meta: Optional[NarrationMeta] = None

    # ── Serialization ──────────────────────────────────────────────────────────

    def save(self, path: str | os.PathLike) -> None:
        """Write narration_timeline.json to disk."""
        payload = {
            "words": [asdict(w) for w in self.words],
            "phrases": [asdict(p) for p in self.phrases],
            "silence_gaps": [asdict(g) for g in self.silence_gaps],
            "meta": asdict(self.meta) if self.meta else {},
        }
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        with open(p, "w", encoding="utf-8") as fh:
            json.dump(payload, fh, indent=2, ensure_ascii=False)

    @classmethod
    def load(cls, path: str | os.PathLike) -> "NarrationTimeline":
        """Load narration_timeline.json from disk."""
        with open(path, "r", encoding="utf-8") as fh:
            data = json.load(fh)
        words = [WordEntry(**w) for w in data.get("words", [])]
        phrases = [PhraseEntry(**p) for p in data.get("phrases", [])]
        gaps = [SilenceGap(**g) for g in data.get("silence_gaps", [])]
        raw_meta = data.get("meta", {})
        meta = NarrationMeta(**raw_meta) if raw_meta else None
        return cls(words=words, phrases=phrases, silence_gaps=gaps, meta=meta)

    # ── Query helpers ──────────────────────────────────────────────────────────

    def find_word(self, text: str, after_sec: float = 0.0) -> Optional[WordEntry]:
        """
        Return the first WordEntry whose .word matches the start of ``text``
        at or after ``after_sec`` (case-insensitive, strips punctuation). Returns None if not found.
        """
        tokens = [t for t in (_normalize_word(tok) for tok in str(text).split()) if t]
        if not tokens:
            return None
        needle = tokens[0]
        for w in self.words:
            if w.start + 1e-6 >= after_sec and _normalize_word(w.word) == needle:
                return w
        return None

    def find_phrase_span(self, phrase: str, after_sec: float = 0.0) -> Optional[Tuple[float, float]]:
        """
        Return ``(start_s, end_s)`` for the first contiguous sequence of words matching ``phrase``
        at or after ``after_sec``, falling back to a single-token match when needed.
        """
        tokens = [t for t in (_normalize_word(tok) for tok in str(phrase).split()) if t]
        if not tokens or not self.words:
            return None
        n = len(tokens)
        norm_words = [_normalize_word(w.word) for w in self.words]
        for i in range(0, len(norm_words) - n + 1):
            if self.words[i].start + 1e-6 < after_sec:
                continue
            if norm_words[i:i + n] == tokens:
                return (float(self.words[i].start), float(self.words[i + n - 1].end))
        for p_entry in self.phrases:
            if p_entry.start + 1e-6 >= after_sec and _normalize_word(" ".join(tokens)) in _normalize_word(p_entry.text):
                return (float(p_entry.start), float(p_entry.end))
        fallback = self.find_word(phrase, after_sec=after_sec)
        return (float(fallback.start), float(fallback.end)) if fallback is not None else None

    def find_phrase_onset(self, phrase: str, after_sec: float = 0.0) -> Optional[float]:
        """
        Return the start time (seconds) of the first word matching ``phrase`` at or after ``after_sec``.
        """
        span = self.find_phrase_span(phrase, after_sec=after_sec)
        return span[0] if span is not None else None

    def phrase_windows(self) -> List[Tuple[str, float, float]]:
        """Returns ordered ``(text, start_s, end_s)`` windows for all spoken phrases."""
        if self.phrases:
            return [(p.text, float(p.start), float(p.end)) for p in self.phrases]
        if not self.words:
            return []
        windows: List[Tuple[str, float, float]] = []
        gap_starts = sorted(g.start for g in self.silence_gaps)
        g_idx = 0
        cur_words: List[WordEntry] = []
        for w in self.words:
            while g_idx < len(gap_starts) and w.start >= gap_starts[g_idx]:
                if cur_words:
                    windows.append((" ".join(x.word for x in cur_words), float(cur_words[0].start), float(cur_words[-1].end)))
                    cur_words = []
                g_idx += 1
            cur_words.append(w)
        if cur_words:
            windows.append((" ".join(x.word for x in cur_words), float(cur_words[0].start), float(cur_words[-1].end)))
        return windows

    def total_duration(self) -> float:
        return self.meta.duration_s if self.meta else (self.words[-1].end if self.words else 0.0)


# ── TTS Provider ABC ───────────────────────────────────────────────────────────

class TTSProvider(ABC):
    """
    Abstract base for TTS synthesis adapters.
    Implementors must produce a WAV file at the given path.
    """

    @abstractmethod
    def synthesize(
        self,
        text: str,
        output_wav: str,
        voice_id: str = "",
        speed: float = 1.0,
    ) -> Tuple[str, float]:
        """
        Synthesize `text` → WAV at `output_wav`.

        Returns:
            (wav_path, duration_seconds)
        """

    @property
    @abstractmethod
    def provider_name(self) -> str: ...


# ── ElevenLabs TTS ─────────────────────────────────────────────────────────────

class ElevenLabsTTS(TTSProvider):
    """
    ElevenLabs cloud TTS — highest quality, requires ELEVENLABS_API_KEY env var.
    Uses the v1/text-to-speech REST endpoint, writes PCM WAV output.
    License: ElevenLabs ToS (commercial use permitted on paid plans).
    """

    BASE_URL = "https://api.elevenlabs.io/v1"
    DEFAULT_VOICE = "Rachel"
    DEFAULT_MODEL = "eleven_multilingual_v2"

    def __init__(
        self,
        api_key: Optional[str] = None,
        model: str = DEFAULT_MODEL,
        stability: float = 0.50,
        similarity_boost: float = 0.75,
        style: float = 0.0,
        use_speaker_boost: bool = True,
    ):
        self._api_key = api_key or os.environ.get("ELEVENLABS_API_KEY", "")
        if not self._api_key:
            raise EnvironmentError(
                "ElevenLabsTTS requires an API key. "
                "Set the ELEVENLABS_API_KEY environment variable or pass api_key=."
            )
        self.model = model
        self.voice_settings = {
            "stability": stability,
            "similarity_boost": similarity_boost,
            "style": style,
            "use_speaker_boost": use_speaker_boost,
        }

    @property
    def provider_name(self) -> str:
        return "elevenlabs"

    def _resolve_voice_id(self, name_or_id: str) -> str:
        """Accept either a voice display name (e.g. 'Rachel') or raw ID."""
        if len(name_or_id) > 20 and name_or_id.replace("-", "").isalnum():
            return name_or_id  # already a UUID-style ID
        # Try to resolve by name via the voices list
        try:
            import requests
            resp = requests.get(
                f"{self.BASE_URL}/voices",
                headers={"xi-api-key": self._api_key},
                timeout=10,
            )
            resp.raise_for_status()
            for v in resp.json().get("voices", []):
                if v.get("name", "").lower() == name_or_id.lower():
                    return v["voice_id"]
        except Exception:
            pass
        return name_or_id  # fall through, treat as ID

    def synthesize(
        self,
        text: str,
        output_wav: str,
        voice_id: str = DEFAULT_VOICE,
        speed: float = 1.0,
    ) -> Tuple[str, float]:
        import requests

        vid = self._resolve_voice_id(voice_id)
        settings = dict(self.voice_settings)
        if abs(float(speed) - 1.0) > 1e-3:
            settings["speed"] = max(0.7, min(1.2, float(speed)))
        payload = {
            "text": text,
            "model_id": self.model,
            "voice_settings": settings,
        }
        url = f"{self.BASE_URL}/text-to-speech/{vid}"
        resp = requests.post(
            url,
            json=payload,
            headers={
                "xi-api-key": self._api_key,
                "Accept": "audio/mpeg",
                "Content-Type": "application/json",
            },
            timeout=120,
        )
        resp.raise_for_status()

        # Write MP3 to temp then transcode to WAV via ffmpeg
        with tempfile.NamedTemporaryFile(suffix=".mp3", delete=False) as tmp:
            tmp.write(resp.content)
            mp3_path = tmp.name

        try:
            wav_path = _transcode_to_wav(mp3_path, output_wav)
        finally:
            os.unlink(mp3_path)

        duration = _probe_duration(wav_path)
        return wav_path, duration

    def align_words(self, audio_wav: str, text: str) -> List[WordEntry]:
        """
        Uses ElevenLabs Scribe forced alignment endpoint (if available on plan),
        or falls back to WhisperX alignment.
        """
        try:
            return _elevenlabs_scribe_align(audio_wav, text, self._api_key)
        except Exception:
            return _whisperx_align(audio_wav, text)


# ── Kokoro TTS (local, Apache-2.0) ────────────────────────────────────────────

class KokoroTTS(TTSProvider):
    """
    Kokoro local TTS — Apache-2.0, runs fully offline, good quality.
    Requires 'kokoro' Python package: pip install kokoro soundfile
    """

    DEFAULT_VOICE = "af_sarah"

    def __init__(self, lang: str = "a", device: str = "cpu"):
        self.lang = lang
        self.device = device
        self._pipeline = None

    def _load(self):
        if self._pipeline is None:
            try:
                from kokoro import KPipeline
                self._pipeline = KPipeline(lang_code=self.lang)
            except ImportError as e:
                raise ImportError(
                    "KokoroTTS requires the 'kokoro' package. "
                    "Install with: pip install kokoro soundfile"
                ) from e

    @property
    def provider_name(self) -> str:
        return "kokoro"

    def synthesize(
        self,
        text: str,
        output_wav: str,
        voice_id: str = DEFAULT_VOICE,
        speed: float = 1.0,
    ) -> Tuple[str, float]:
        self._load()
        import soundfile as sf

        samples_list = []
        sample_rate = 24000
        for _, _, audio in self._pipeline(text, voice=voice_id, speed=speed):
            if audio is not None:
                samples_list.append(audio)

        if not samples_list:
            raise RuntimeError("KokoroTTS produced no audio output.")

        samples = np.concatenate(samples_list, axis=0)
        Path(output_wav).parent.mkdir(parents=True, exist_ok=True)
        sf.write(output_wav, samples, sample_rate)
        duration = float(len(samples)) / sample_rate
        return output_wav, duration


# ── Piper TTS (local, MIT) ─────────────────────────────────────────────────────

class PiperTTS(TTSProvider):
    """
    Piper local TTS — MIT license, zero-cost, runs on CPU, good quality.
    Requires the 'piper' CLI binary on PATH and a downloaded voice model.
    Install: https://github.com/rhasspy/piper/releases
    """

    def __init__(self, model_path: Optional[str] = None):
        self.model_path = model_path or os.environ.get("PIPER_MODEL", "")
        self._piper_bin = shutil.which("piper") or shutil.which("piper-tts")

    @property
    def provider_name(self) -> str:
        return "piper"

    def synthesize(
        self,
        text: str,
        output_wav: str,
        voice_id: str = "",
        speed: float = 1.0,
    ) -> Tuple[str, float]:
        if not self._piper_bin:
            raise FileNotFoundError(
                "Piper TTS binary not found on PATH. "
                "Download from https://github.com/rhasspy/piper/releases "
                "and ensure 'piper' or 'piper-tts' is on PATH."
            )
        model = voice_id or self.model_path
        if not model:
            raise ValueError(
                "PiperTTS requires a voice model path. "
                "Pass voice_id='path/to/model.onnx' or set PIPER_MODEL env var."
            )
        Path(output_wav).parent.mkdir(parents=True, exist_ok=True)
        cmd = [self._piper_bin, "--model", model, "--output_file", output_wav]
        if abs(float(speed) - 1.0) > 1e-3:
            length_scale = 1.0 / max(0.25, min(4.0, float(speed)))
            cmd.extend(["--length_scale", f"{length_scale:.3f}"])
        proc = subprocess.run(
            cmd,
            input=text.encode("utf-8"),
            capture_output=True,
            timeout=120,
        )
        if proc.returncode != 0:
            raise RuntimeError(f"Piper TTS failed: {proc.stderr.decode()}")
        duration = _probe_duration(output_wav)
        return output_wav, duration


# ── Alignment helpers ──────────────────────────────────────────────────────────

def _whisperx_align(audio_path: str, text: str) -> List[WordEntry]:
    """
    Runs WhisperX forced alignment on `audio_path` with reference `text`.
    Returns word-level WordEntry list with timestamps.
    WhisperX is MIT-licensed: https://github.com/m-bain/whisperX
    Install: pip install whisperx
    """
    try:
        import whisperx
    except ImportError as e:
        raise ImportError(
            "whisperx is required for word-level alignment. "
            "Install with: pip install whisperx"
        ) from e

    device = "cpu"
    model = whisperx.load_model("base", device=device, compute_type="int8")
    audio = whisperx.load_audio(audio_path)
    result = model.transcribe(audio, batch_size=4)

    # Forced alignment
    model_a, metadata = whisperx.load_align_model(
        language_code=result.get("language", "en"),
        device=device,
    )
    aligned = whisperx.align(
        result["segments"],
        model_a,
        metadata,
        audio,
        device=device,
        return_char_alignments=False,
    )

    raw_tokens: List[Tuple[str, Optional[float], Optional[float], float]] = []
    for seg in aligned.get("segments", []):
        for w in seg.get("words", []):
            tok = str(w.get("word", "")).strip()
            if not tok:
                continue
            s_raw, e_raw = w.get("start"), w.get("end")
            try:
                s_val = float(s_raw) if s_raw is not None else None
                e_val = float(e_raw) if e_raw is not None else None
            except (TypeError, ValueError):
                s_val, e_val = None, None
            if s_val is not None and e_val is not None and np.isfinite(s_val) and np.isfinite(e_val):
                s_f = max(0.0, s_val)
                e_f = max(s_f + 0.01, e_val)
            else:
                s_f, e_f = None, None
            c_raw = w.get("score", 1.0)
            try:
                c_val = float(c_raw) if c_raw is not None else 1.0
                if not np.isfinite(c_val):
                    c_val = 1.0
            except (TypeError, ValueError):
                c_val = 1.0
            raw_tokens.append((tok, s_f, e_f, c_val))

    valid_idx = [i for i, item in enumerate(raw_tokens) if item[1] is not None]
    if not valid_idx:
        raise RuntimeError("WhisperX alignment returned no valid word timestamps.")

    # Interpolate unaligned tokens (numbers/symbols with None timestamps) cleanly from neighbors
    n_tok = len(raw_tokens)
    interp: List[Optional[Tuple[float, float]]] = [
        (item[1], item[2]) if item[1] is not None and item[2] is not None else None
        for item in raw_tokens
    ]
    first_v = valid_idx[0]
    if first_v > 0:
        anchor_s = interp[first_v][0]
        lead_start = max(0.0, anchor_s - 0.25 * first_v)
        dt = max(0.0, (anchor_s - lead_start) / float(first_v))
        for k in range(first_v):
            s = lead_start + k * dt
            interp[k] = (s, min(anchor_s, s + max(0.01, dt)))
    for a_i in range(len(valid_idx) - 1):
        l_i, r_i = valid_idx[a_i], valid_idx[a_i + 1]
        gap_n = r_i - l_i - 1
        if gap_n > 0:
            s0 = interp[l_i][1]
            e0 = max(s0 + 0.02 * gap_n, interp[r_i][0])
            dt = (e0 - s0) / float(gap_n)
            for k in range(gap_n):
                s = s0 + k * dt
                interp[l_i + 1 + k] = (s, max(s + 0.01, s + dt))
    last_v = valid_idx[-1]
    if last_v < n_tok - 1:
        s0 = interp[last_v][1]
        for k in range(n_tok - 1 - last_v):
            s = s0 + k * 0.18
            interp[last_v + 1 + k] = (s, s + 0.16)

    words: List[WordEntry] = []
    last_t = 0.0
    for (tok, _, _, conf), (s_raw, e_raw) in zip(raw_tokens, interp):
        s_t = max(last_t, float(s_raw))
        e_t = max(s_t + 0.01, float(e_raw))
        words.append(WordEntry(word=tok, start=s_t, end=e_t, confidence=conf))
        last_t = e_t

    if text.strip() and words:
        return _reconcile_words_with_transcript(words, text)
    return words


def _norm_token(tok: str) -> str:
    return re.sub(r"[^\w'\u0900-\u0963\u0966-\u097F]+", "", tok.lower())


def _reconcile_words_with_transcript(
    raw_words: List[WordEntry],
    transcript: str,
) -> List[WordEntry]:
    """
    Maps Whisper word-level acoustic timestamps back onto exact reference ``transcript``
    tokens via SequenceMatcher so punctuation, hyphenations, and spelling always match
    ``transcript.txt`` cleanly for ``SceneTimeline.anchor()``.
    """
    ref_tokens = [tok for tok in transcript.split() if tok.strip()]
    if not ref_tokens or not raw_words:
        return raw_words

    # Expand hyphenated Whisper/reference tokens when scoring sequence matches so e.g.
    # 'Dunning-Kruger' aligns cleanly with ['Dunning', 'Kruger'], while keeping original ref tokens.
    ref_flat: List[str] = []
    ref_owner: List[int] = []
    for r_i, tok in enumerate(ref_tokens):
        parts = [p for p in re.split(r"[-—]+", tok) if _norm_token(p)]
        if not parts:
            parts = [tok]
        for p in parts:
            ref_flat.append(_norm_token(p))
            ref_owner.append(r_i)

    hyp_flat: List[str] = []
    hyp_words: List[WordEntry] = []
    for rw in raw_words:
        parts = [p for p in re.split(r"[-—]+", rw.word) if _norm_token(p)]
        if not parts:
            hyp_flat.append(_norm_token(rw.word))
            hyp_words.append(rw)
        else:
            dt = max(0.02, (rw.end - rw.start) / float(len(parts)))
            for k, p in enumerate(parts):
                hyp_flat.append(_norm_token(p))
                hyp_words.append(WordEntry(
                    word=p,
                    start=rw.start + k * dt,
                    end=min(rw.end, rw.start + (k + 1) * dt),
                    confidence=rw.confidence,
                ))

    sm = difflib.SequenceMatcher(None, ref_flat, hyp_flat, autojunk=False)
    flat_times: List[Optional[Tuple[float, float, float]]] = [None] * len(ref_flat)

    for tag, i1, i2, j1, j2 in sm.get_opcodes():
        n_r = i2 - i1
        n_h = j2 - j1
        if n_r <= 0:
            continue
        if tag in ("equal", "replace") and n_h == n_r:
            for k in range(n_r):
                hw = hyp_words[j1 + k]
                flat_times[i1 + k] = (hw.start, hw.end, hw.confidence)
        elif tag == "replace" and n_h > 0:
            s0 = hyp_words[j1].start
            e0 = hyp_words[j2 - 1].end
            # Guard against wild multi-second swallow on bad mismatch
            if (e0 - s0) <= max(2.5, n_r * 0.9):
                dt = max(0.04, (e0 - s0) / float(n_r))
                conf = sum(w.confidence for w in hyp_words[j1:j2]) / float(n_h)
                for k in range(n_r):
                    flat_times[i1 + k] = (s0 + k * dt, s0 + (k + 1) * dt - 0.01, conf)

    # Interpolate any unmatched flat tokens strictly from local matched neighbors
    anchors = [idx for idx, val in enumerate(flat_times) if val is not None]
    if not anchors:
        return raw_words

    first_a = anchors[0]
    if first_a > 0:
        anchor_s = max(0.0, flat_times[first_a][0])
        # Place leading missed words inside pre-anchor runway without overshooting anchor_s
        base_floor = 0.05 if anchor_s > 0.08 else 0.0
        target_start = anchor_s - max(0.25 * first_a, min(max(0.0, anchor_s - base_floor), 0.35 * first_a))
        lead_start = max(base_floor, min(anchor_s, target_start))
        dt = max(0.0, (anchor_s - lead_start) / float(first_a))
        for k in range(first_a):
            s = lead_start + k * dt
            e = min(anchor_s, max(s + 0.005, s + max(0.01, dt - 0.005)))
            flat_times[k] = (s, max(s, e), 0.35)

    for a_i in range(len(anchors) - 1):
        l_idx, r_idx = anchors[a_i], anchors[a_i + 1]
        gap_n = r_idx - l_idx - 1
        if gap_n > 0:
            s0 = flat_times[l_idx][1]
            e0 = max(s0 + 0.04 * gap_n, flat_times[r_idx][0])
            dt = (e0 - s0) / float(gap_n)
            for k in range(gap_n):
                s = s0 + k * dt
                flat_times[l_idx + 1 + k] = (s, max(s + 0.02, s + dt - 0.01), 0.35)

    last_a = anchors[-1]
    tail_n = len(flat_times) - 1 - last_a
    if tail_n > 0:
        s0 = flat_times[last_a][1]
        end_audio = max(s0 + 0.25 * tail_n, hyp_words[-1].end)
        dt = (end_audio - s0) / float(tail_n)
        for k in range(tail_n):
            s = s0 + k * dt
            flat_times[last_a + 1 + k] = (s, max(s + 0.02, s + dt - 0.01), 0.35)

    # Collapse back to canonical reference tokens (e.g. 'Dunning-Kruger' <- 'Dunning'+'Kruger')
    out: List[WordEntry] = []
    buckets: List[List[Tuple[float, float, float]]] = [[] for _ in ref_tokens]
    for f_i, owner in enumerate(ref_owner):
        if flat_times[f_i] is not None:
            buckets[owner].append(flat_times[f_i])

    last_t = 0.0
    for r_i, tok in enumerate(ref_tokens):
        b = buckets[r_i]
        s = max(last_t, min(x[0] for x in b))
        e = max(s + 0.02, max(x[1] for x in b))
        conf = sum(x[2] for x in b) / float(len(b))
        out.append(WordEntry(
            word=tok,
            start=round(s, 3),
            end=round(e, 3),
            confidence=round(conf, 3),
        ))
        last_t = e
    return out


def _detect_acoustic_speech_islands(
    pcm_mono: np.ndarray,
    sr: int,
    *,
    threshold_db: float = -46.0,
    min_silence_s: float = 0.22,
    min_island_s: float = 0.14,
    max_islands: int = 75,
) -> List[Tuple[float, float]]:
    """Detects exact waveform active-speech intervals ``[(start_s, end_s), ...]`` separated by quiet pauses."""
    if len(pcm_mono) == 0 or sr <= 0:
        return []
    hop_s = 0.02
    hop = max(1, int(round(hop_s * sr)))
    n_frames = len(pcm_mono) // hop
    if n_frames <= 1:
        return [(0.0, round(len(pcm_mono) / float(sr), 3))]

    frames = pcm_mono[: n_frames * hop].reshape(n_frames, hop)
    rms = np.sqrt(np.mean(frames ** 2, axis=1) + 1e-18)
    active = (20.0 * np.log10(rms)) > float(threshold_db)

    silence_gap = float(min_silence_s)
    for _ in range(4):
        bridge_frames = max(1, int(round(silence_gap / hop_s)))
        cleaned = active.copy()
        gap_start: Optional[int] = None
        for idx, is_act in enumerate(active):
            if not is_act and gap_start is None:
                gap_start = idx
            elif is_act and gap_start is not None:
                if (idx - gap_start) < bridge_frames:
                    cleaned[gap_start:idx] = True
                gap_start = None

        min_act_frames = max(1, int(round(min_island_s / hop_s)))
        islands: List[Tuple[float, float]] = []
        st: Optional[int] = None
        for idx, is_act in enumerate(cleaned):
            if is_act and st is None:
                st = idx
            elif not is_act and st is not None:
                if (idx - st) >= min_act_frames:
                    islands.append((round(st * hop_s, 3), round(idx * hop_s, 3)))
                st = None
        if st is not None and (len(cleaned) - st) >= min_act_frames:
            islands.append((round(st * hop_s, 3), round(len(cleaned) * hop_s, 3)))

        if len(islands) <= max_islands:
            return islands
        silence_gap += 0.08
    return islands


def _gemini_acoustic_align(audio_path: str, text: str) -> List[WordEntry]:
    """
    Hybrid acoustic-island + multimodal Gemini forced aligner for code-switched Hindi/Hinglish
    and multi-script narration where local Whisper base drifts into Urdu/Latin tokens.
    """
    import io
    import os
    from google import genai
    from google.genai import types
    import soundfile as sf
    from engine.audio.speech_sync import _load_mono_pcm

    ref_tokens = [tok for tok in text.split() if tok.strip()]
    if not ref_tokens:
        return []

    pcm, sr_in = _load_mono_pcm(audio_path, target_sr=16000)
    if len(pcm) == 0:
        return []
    if sr_in != 16000:
        try:
            import soxr
            pcm_16k = np.ascontiguousarray(soxr.resample(pcm, int(sr_in), 16000), dtype=np.float32)
        except ImportError:
            n_out = max(1, int(round(len(pcm) * (16000.0 / float(sr_in)))))
            pcm_16k = np.interp(np.linspace(0.0, len(pcm) - 1, n_out), np.arange(len(pcm)), pcm).astype(np.float32)
    else:
        pcm_16k = pcm

    islands = _detect_acoustic_speech_islands(pcm_16k, 16000)
    if not islands:
        islands = [(0.0, round(len(pcm_16k) / 16000.0, 3))]

    buf = io.BytesIO()
    sf.write(buf, pcm_16k, 16000, format="WAV", subtype="PCM_16")
    wav_bytes = buf.getvalue()

    indexed_words = " ".join(f"[{i}]{w}" for i, w in enumerate(ref_tokens))
    seg_list = "\n".join(f"seg {idx}: {a:.2f}s - {b:.2f}s" for idx, (a, b) in enumerate(islands))
    prompt = (
        "Listen carefully to this audio and map the indexed script words onto the exact "
        "waveform-detected speech segments below.\n\n"
        f"Speech segments:\n{seg_list}\n\n"
        f"Indexed script words (0 to {len(ref_tokens) - 1}):\n{indexed_words}\n\n"
        f"Return ONLY a JSON array covering segments 0..{len(islands) - 1} in strict monotonic order "
        f"covering all words 0..{len(ref_tokens) - 1} without skips or overlaps:\n"
        '[{"seg": int, "w_start": int, "w_end_inclusive": int}]'
    )

    project_id = os.environ.get("GOOGLE_CLOUD_PROJECT", "be-channel")
    location = os.environ.get("GOOGLE_CLOUD_LOCATION", "global")
    client = genai.Client(enterprise=True, project=project_id, location=location)

    mapping: Optional[List[Dict[str, Any]]] = None
    last_exc: Optional[Exception] = None
    for model_name in ("gemini-3.8-flash", "gemini-3-flash-preview"):
        try:
            resp = client.models.generate_content(
                model=model_name,
                contents=[types.Part.from_bytes(data=wav_bytes, mime_type="audio/wav"), prompt],
                config=types.GenerateContentConfig(temperature=0.0, response_mime_type="application/json"),
            )
            parsed = json.loads((resp.text or "").strip())
            if isinstance(parsed, list) and parsed:
                mapping = parsed
                break
        except Exception as exc:
            last_exc = exc
    if not mapping:
        raise RuntimeError(f"Gemini acoustic alignment failed: {last_exc}")

    # Enforce monotonic coverage over 0..len(ref_tokens)-1 across mapped segments
    seg_spans: List[Tuple[float, float, int, int]] = []
    by_seg = {int(row.get("seg", -1)): row for row in mapping if isinstance(row, dict)}
    cursor = 0
    n_tok = len(ref_tokens)
    for seg_i, (t_a, t_b) in enumerate(islands):
        if cursor >= n_tok:
            break
        row = by_seg.get(seg_i)
        if row is not None:
            ws = max(cursor, min(n_tok - 1, int(row.get("w_start", cursor))))
            we = max(ws, min(n_tok - 1, int(row.get("w_end_inclusive", ws))))
        else:
            ws, we = cursor, cursor
        if ws > cursor and seg_spans:
            prev_a, prev_b, prev_ws, _ = seg_spans[-1]
            seg_spans[-1] = (prev_a, prev_b, prev_ws, ws - 1)
        elif ws > cursor:
            ws = cursor
        seg_spans.append((t_a, t_b, ws, we))
        cursor = we + 1
    if cursor < n_tok and seg_spans:
        la, lb, lws, _ = seg_spans[-1]
        seg_spans[-1] = (la, lb, lws, n_tok - 1)

    words_out: List[WordEntry] = []
    last_t = 0.0
    for t_a, t_b, ws, we in seg_spans:
        span_tokens = ref_tokens[ws : we + 1]
        if not span_tokens:
            continue
        t0 = max(last_t, float(t_a))
        t1 = max(t0 + 0.03 * len(span_tokens), float(t_b))
        weights = [max(2.0, float(len(re.sub(r"[^\w\u0900-\u097F]", "", tok)))) for tok in span_tokens]
        tot_w = sum(weights)
        cur = t0
        avail = t1 - t0
        for idx_tok, (tok, w_val) in enumerate(zip(span_tokens, weights)):
            dur = avail * (w_val / tot_w)
            w_end = t1 if idx_tok == len(span_tokens) - 1 else min(t1, cur + max(0.02, dur - 0.01))
            words_out.append(WordEntry(
                word=tok,
                start=round(cur, 3),
                end=round(max(cur + 0.02, w_end), 3),
                confidence=0.92,
            ))
            cur = min(t1, cur + dur)
        last_t = max(last_t, t1)
    return words_out


def _faster_whisper_align(audio_path: str, text: str = "") -> List[WordEntry]:
    """Runs CPU-friendly faster-whisper word alignment reconciled to exact transcript tokens."""
    from faster_whisper import WhisperModel
    from engine.audio.speech_sync import _load_mono_pcm

    model = WhisperModel("base", device="cpu", compute_type="int8")
    # Load 16 kHz mono float32 directly via soundfile/ffmpeg so alignment never breaks
    # across PyAV versions (`av.open(..., metadata_errors=...)`), and never pass the
    # full script as initial_prompt (which causes Whisper to skip opening words).
    pcm_16k, sr_in = _load_mono_pcm(audio_path, target_sr=16000)
    if len(pcm_16k) > 0 and sr_in != 16000:
        try:
            import soxr
            pcm_16k = np.ascontiguousarray(soxr.resample(pcm_16k, sr_in, 16000), dtype=np.float32)
        except ImportError:
            n_out = max(1, int(round(len(pcm_16k) * (16000.0 / float(sr_in)))))
            pcm_16k = np.interp(
                np.linspace(0.0, len(pcm_16k) - 1, n_out),
                np.arange(len(pcm_16k)),
                pcm_16k,
            ).astype(np.float32)

    audio_input: Any = pcm_16k if len(pcm_16k) > 0 else audio_path
    has_devanagari = bool(re.search(r"[\u0900-\u0963\u0966-\u097F]", text or ""))
    segments, _ = model.transcribe(
        audio_input,
        language=None if has_devanagari else "en",
        word_timestamps=True,
        vad_filter=False,
    )
    words: List[WordEntry] = []
    for seg in segments:
        for w in (getattr(seg, "words", None) or ()):
            word_txt = str(getattr(w, "word", "")).strip()
            if not word_txt:
                continue
            words.append(WordEntry(
                word=word_txt,
                start=float(getattr(w, "start", 0.0)),
                end=float(getattr(w, "end", 0.0)),
                confidence=float(getattr(w, "probability", 1.0)),
            ))
    if text.strip() and words:
        return _reconcile_words_with_transcript(words, text)
    return words


def _elevenlabs_scribe_align(audio_path: str, text: str, api_key: str) -> List[WordEntry]:
    """
    Uses ElevenLabs Speech-to-Text (Scribe) for forced alignment.
    Returns word-level timestamps if the endpoint is available.
    """
    import requests

    with open(audio_path, "rb") as fh:
        resp = requests.post(
            "https://api.elevenlabs.io/v1/speech-to-text",
            headers={"xi-api-key": api_key},
            files={"file": fh},
            data={
                "model_id": "scribe_v1",
                "timestamps_granularity": "word",
            },
            timeout=120,
        )
    resp.raise_for_status()
    data = resp.json()

    words: List[WordEntry] = []
    for w in data.get("words", []):
        wtype = w.get("type", "word")
        if wtype != "word":
            continue
        words.append(WordEntry(
            word=str(w.get("text", "")).strip(),
            start=float(w.get("start", 0.0)),
            end=float(w.get("end", 0.0)),
        ))
    return words


# ── Silence & phrase detection ─────────────────────────────────────────────────

def _detect_silence_gaps(
    words: List[WordEntry],
    min_gap_s: float = 0.4,
) -> List[SilenceGap]:
    """
    Find inter-word silence gaps >= min_gap_s seconds.
    These are safe cut points between beats.
    """
    gaps: List[SilenceGap] = []
    for i in range(len(words) - 1):
        gap_start = words[i].end
        gap_end = words[i + 1].start
        gap_dur = gap_end - gap_start
        if gap_dur >= min_gap_s:
            gaps.append(SilenceGap(start=gap_start, end=gap_end))
    return gaps


def _build_phrases(
    words: List[WordEntry],
    max_phrase_gap_s: float = 0.35,
) -> List[PhraseEntry]:
    """
    Group consecutive words into phrases, splitting on gaps >= max_phrase_gap_s
    or on sentence-terminal punctuation (., !, ?).
    Never cuts mid-phrase — these boundaries are sacrosanct for beat planning.
    """
    if not words:
        return []

    phrases: List[PhraseEntry] = []
    current_words: List[int] = [0]

    TERMINAL = {".", "!", "?", "...", "—", "।"}

    for i in range(1, len(words)):
        gap = words[i].start - words[i - 1].end
        prev_word = words[i - 1].word.rstrip()
        is_terminal = any(prev_word.endswith(t) for t in TERMINAL)
        split_here = gap >= max_phrase_gap_s or is_terminal

        if split_here:
            phrase_text = " ".join(words[j].word for j in current_words)
            phrases.append(PhraseEntry(
                text=phrase_text,
                start=words[current_words[0]].start,
                end=words[current_words[-1]].end,
                word_indices=list(current_words),
            ))
            current_words = [i]
        else:
            current_words.append(i)

    # flush last phrase
    if current_words:
        phrase_text = " ".join(words[j].word for j in current_words)
        phrases.append(PhraseEntry(
            text=phrase_text,
            start=words[current_words[0]].start,
            end=words[current_words[-1]].end,
            word_indices=list(current_words),
        ))

    return phrases


def _infer_visemes(words: List[WordEntry]) -> None:
    """
    Heuristically maps the first phoneme of each word to a Rhubarb viseme.
    Only used when Rhubarb CLI is not available. Modifies words in-place.
    """
    # Simple initial-consonant → Rhubarb shape mapping
    CONSONANT_MAP: Dict[str, str] = {
        "m": "A", "b": "A", "p": "A",   # bilabial — lips together
        "f": "G", "v": "G",             # labiodental
        "l": "H", "t": "H", "d": "H", "n": "H", "th": "H",
        "w": "F", "oo": "F", "u": "F",  # rounded/puckered
        "s": "B", "z": "B", "k": "B", "g": "B", "y": "B",
        "sh": "B", "ch": "B",
    }
    VOWEL_MAP: Dict[str, str] = {
        "a": "D", "ah": "D", "aa": "D",  # wide open
        "e": "C", "ae": "C",              # mid open
        "o": "E", "ao": "E",              # rounded mid
        "i": "B", "ee": "B",              # narrow
    }
    for w in words:
        if w.viseme and w.viseme != "X":
            continue
        token = w.word.lower().lstrip("\"'(")
        # check consonant clusters first
        for key in sorted(CONSONANT_MAP, key=len, reverse=True):
            if token.startswith(key):
                w.viseme = CONSONANT_MAP[key]
                break
        else:
            for key in sorted(VOWEL_MAP, key=len, reverse=True):
                if token.startswith(key):
                    w.viseme = VOWEL_MAP[key]
                    break
            else:
                w.viseme = "B"  # default: slightly open


def _run_rhubarb(
    audio_path: str,
    output_json: Optional[str] = None,
    dialog_text: Optional[str] = None,
) -> Optional[str]:
    """
    Optionally invoke the Rhubarb Lip Sync CLI for high-accuracy viseme timing.
    Returns path to the .lipsync.json file, or None if Rhubarb is not installed.
    Rhubarb is MIT-licensed: https://github.com/DanielSWolf/rhubarb-lip-sync
    """
    from .speech_sync import _find_rhubarb_binary

    rhubarb = _find_rhubarb_binary()
    if not rhubarb:
        return None

    out_json = output_json or f"{os.path.splitext(audio_path)[0]}.lipsync.json"
    # PocketSphinx only recognizes English lexicon entries; non-ASCII Hinglish/Devanagari requires phonetic recognizer
    has_non_ascii = bool(dialog_text and any(ord(ch) > 127 for ch in dialog_text))
    rec = "phonetic" if (not dialog_text or has_non_ascii) else "pocketSphinx"
    cmd = [rhubarb, "-f", "json", "-r", rec, "-o", out_json, audio_path]

    if dialog_text and rec == "pocketSphinx":
        dialog_file = f"{os.path.splitext(out_json)[0]}.dialog.txt"
        with open(dialog_file, "w", encoding="utf-8") as fh:
            fh.write(dialog_text)
        cmd.extend(["-d", dialog_file])

    try:
        subprocess.run(cmd, check=True, capture_output=True, timeout=300)
        return out_json
    except (subprocess.CalledProcessError, subprocess.TimeoutExpired, FileNotFoundError):
        return None


def _merge_rhubarb_visemes(words: List[WordEntry], rhubarb_json: str) -> None:
    """
    Reads Rhubarb mouthCues JSON and assigns the dominant viseme at each word's
    midpoint to WordEntry.viseme. Modifies words in-place.
    """
    if not os.path.exists(rhubarb_json):
        return
    with open(rhubarb_json, "r", encoding="utf-8") as fh:
        data = json.load(fh)

    cues = data.get("mouthCues", [])
    if not cues:
        return

    # Build lookup: for each word midpoint find the active cue
    for w in words:
        mid = w.midpoint()
        for cue in cues:
            cs = float(cue.get("start", 0.0))
            ce = float(cue.get("end", cs))
            if cs <= mid <= ce:
                v = str(cue.get("value", "X")).upper()[:1]
                w.viseme = v
                break


# ── Audio utility helpers ──────────────────────────────────────────────────────

def _transcode_to_wav(src: str, dst: str) -> str:
    """Convert any audio file to 44100 Hz stereo WAV via ffmpeg."""
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        raise FileNotFoundError("ffmpeg is required. Install from https://ffmpeg.org/")
    Path(dst).parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        [ffmpeg, "-y", "-v", "error", "-i", src,
         "-ar", "44100", "-ac", "2", "-f", "wav", dst],
        check=True,
        capture_output=True,
    )
    return dst


def _probe_duration(wav_path: str) -> float:
    """Return audio duration in seconds via ffprobe."""
    ffprobe = shutil.which("ffprobe")
    if not ffprobe:
        # Fallback: wave stdlib
        try:
            import wave
            with wave.open(wav_path, "rb") as wf:
                return wf.getnframes() / float(wf.getframerate())
        except Exception:
            return 0.0
    result = subprocess.run(
        [ffprobe, "-v", "error", "-show_entries", "format=duration",
         "-of", "default=noprint_wrappers=1:nokey=1", wav_path],
        capture_output=True, text=True, timeout=15,
    )
    try:
        return float(result.stdout.strip())
    except ValueError:
        return 0.0


def _normalize_word(text: str) -> str:
    """Strip punctuation and lowercase for fuzzy word matching."""
    return re.sub(r"[^\w]", "", text).lower()


# ── Main NarrationPipeline ─────────────────────────────────────────────────────

class NarrationPipeline:
    """
    High-level controller for end-to-end narration synthesis and alignment.

    Usage::

        pipeline = NarrationPipeline(
            tts=ElevenLabsTTS(),
            output_dir="outputs/gridnum/q1_launch",
        )
        timeline = pipeline.run(
            script="Welcome to the future of data. Today we show you ...",
            voice_id="Rachel",
        )
        # → outputs/gridnum/q1_launch/narration.wav
        # → outputs/gridnum/q1_launch/narration_timeline.json

        # In SceneTimeline.anchor():
        onset = timeline.find_phrase_onset("Welcome")  # 0.42
    """

    def __init__(
        self,
        tts: TTSProvider,
        output_dir: str = "outputs",
        min_silence_gap_s: float = 0.4,
        max_phrase_gap_s: float = 0.35,
        run_rhubarb: bool = True,
    ):
        self.tts = tts
        self.output_dir = Path(output_dir)
        self.min_silence_gap_s = min_silence_gap_s
        self.max_phrase_gap_s = max_phrase_gap_s
        self.run_rhubarb = run_rhubarb

    def run(
        self,
        script: str,
        voice_id: str = "",
        speed: float = 1.0,
        audio_filename: str = "narration.wav",
        timeline_filename: str = "narration_timeline.json",
        force: bool = False,
    ) -> NarrationTimeline:
        """
        Full pipeline: synthesize → align → detect phrases & silences → save.

        Args:
            script:            Raw narration script text.
            voice_id:          TTS voice name or ID.
            speed:             Playback speed multiplier (1.0 = normal).
            audio_filename:    Output WAV filename (relative to output_dir).
            timeline_filename: Output JSON filename (relative to output_dir).
            force:             Re-run even if output files already exist.

        Returns:
            NarrationTimeline with all words, phrases, silence gaps, and meta.
        """
        self.output_dir.mkdir(parents=True, exist_ok=True)
        wav_path = str(self.output_dir / audio_filename)
        json_path = str(self.output_dir / timeline_filename)

        # Short-circuit if already computed
        if not force and os.path.exists(wav_path) and os.path.exists(json_path):
            print(f"[NarrationPipeline] Loading cached timeline: {json_path}")
            return NarrationTimeline.load(json_path)

        # ── Step 1: TTS synthesis ──────────────────────────────────────────────
        print(f"[NarrationPipeline] Synthesizing via {self.tts.provider_name} → {wav_path}")
        t0 = time.perf_counter()
        actual_wav, duration = self.tts.synthesize(
            text=script,
            output_wav=wav_path,
            voice_id=voice_id,
            speed=speed,
        )
        print(f"[NarrationPipeline] Synthesis done in {time.perf_counter()-t0:.1f}s — {duration:.1f}s audio")

        # ── Step 2: Forced word alignment ─────────────────────────────────────
        print("[NarrationPipeline] Running forced alignment …")
        t0 = time.perf_counter()
        alignment_method = "elevenlabs_scribe" if isinstance(self.tts, ElevenLabsTTS) else "whisperx"
        words: List[WordEntry] = []
        try:
            if isinstance(self.tts, ElevenLabsTTS):
                words = self.tts.align_words(actual_wav, script)
            else:
                words = _whisperx_align(actual_wav, script)
        except Exception as exc:
            print(f"[NarrationPipeline] WARNING: {alignment_method} alignment failed ({exc}). Trying faster-whisper fallback.")
            words = []

        if not words:
            try:
                words = _faster_whisper_align(actual_wav, script)
                if words:
                    alignment_method = "faster_whisper"
            except Exception as fw_exc:
                print(f"[NarrationPipeline] WARNING: faster-whisper alignment failed ({fw_exc}). "
                      "Falling back to uniform word distribution.")
                words = []

        if not words:
            alignment_method = "uniform_fallback"
            words = _uniform_word_fallback(script, duration)
        print(f"[NarrationPipeline] Aligned {len(words)} words via {alignment_method} in {time.perf_counter()-t0:.1f}s")

        # ── Step 3: Rhubarb visemes (optional) ────────────────────────────────
        if self.run_rhubarb:
            rhubarb_json = _run_rhubarb(actual_wav, dialog_text=script)
            if rhubarb_json:
                print(f"[NarrationPipeline] Merging Rhubarb visemes from {rhubarb_json}")
                _merge_rhubarb_visemes(words, rhubarb_json)
            else:
                print("[NarrationPipeline] Rhubarb not found — using heuristic visemes.")
                _infer_visemes(words)
        else:
            _infer_visemes(words)

        # ── Step 4: Silence gaps & phrase boundaries ───────────────────────────
        gaps = _detect_silence_gaps(words, self.min_silence_gap_s)
        phrases = _build_phrases(words, self.max_phrase_gap_s)
        print(f"[NarrationPipeline] Found {len(phrases)} phrases, {len(gaps)} silence gaps")

        # ── Step 5: Assemble & save timeline ──────────────────────────────────
        meta = NarrationMeta(
            duration_s=duration,
            provider=self.tts.provider_name,
            voice_id=voice_id,
            audio_path=str(Path(actual_wav).resolve()),
            model=getattr(self.tts, "model", ""),
            alignment_method=alignment_method,
        )
        timeline = NarrationTimeline(
            words=words,
            phrases=phrases,
            silence_gaps=gaps,
            meta=meta,
        )
        timeline.save(json_path)
        print(f"[NarrationPipeline] ✓ Saved timeline → {json_path}")
        return timeline


# ── Fallback: uniform word distribution ───────────────────────────────────────

def _uniform_word_fallback(script: str, duration: float) -> List[WordEntry]:
    """
    When alignment fails, distribute words uniformly across the audio duration.
    This is a last-resort fallback; word boundaries will be approximate.
    """
    tokens = script.split()
    if not tokens:
        return []
    dt = duration / len(tokens)
    words: List[WordEntry] = []
    for i, tok in enumerate(tokens):
        start_t = round(i * dt, 3)
        end_t = round(max(start_t, (i + 1) * dt - 0.01), 3)
        words.append(WordEntry(
            word=tok,
            start=start_t,
            end=end_t,
            confidence=0.0,  # signal: this is estimated, not aligned
        ))
    return words
