"""
engine/audio/speech_sync.py
Acoustic Formant + Rhubarb Viseme + Beat-Gesture Synchronization Subsystem.

Computes frame-accurate lip-sync, jaw articulation, eyebrow emphasis,
pause-aware blinks, and speech-driven gesture beat curves from real audio
(.wav / .mp3 / .m4a via ffmpeg), Rhubarb Lip Sync JSON cues, Whisper/word
transcript JSON, or procedural voice cadence.
"""

from bisect import bisect_right
from dataclasses import dataclass
import json
import math
import os
import shutil
import subprocess
import wave
from typing import Any, Dict, List, Optional, Tuple, Union
import numpy as np

from .analyzer import AudioAnalyzer, ProceduralVoiceSignal

__all__ = [
    "PhraseCue",
    "RHUBARB_VISEME_MAP",
    "SpeechSample",
    "SpeechSyncTrack",
    "VisemeCue",
    "WordCue",
]

# Preston Blair / Rhubarb shape -> (openness, width_factor, lip_tuck, smile_bias)
RHUBARB_VISEME_MAP: Dict[str, Tuple[float, float, float, float]] = {
    "X": (0.00, 1.00, 0.00, 0.00),  # Rest / silence
    "A": (0.00, 1.00, 0.22, -0.01), # Closed bilabial (M, B, P)
    "B": (0.20, 1.03, 0.00, 0.02),  # Relaxed consonant / EE / S / T / K
    "C": (0.42, 1.04, 0.00, 0.05),  # Open mid vowel (E, AE)
    "D": (0.68, 0.98, 0.00, 0.04),  # Natural open jaw vowel (AA, AH, AI)
    "E": (0.44, 0.84, 0.00, 0.01),  # Rounded mid vowel (O, AO, ER)
    "F": (0.24, 0.76, 0.14, -0.01), # Puckered vowel / glide (OO, UW, W)
    "G": (0.13, 1.00, 0.54, 0.01),  # Labiodental upper-teeth contact (F, V)
    "H": (0.36, 1.03, 0.00, 0.03),  # Open teeth / tongue lift (L, TH)
}

# Dynamic syllable-energy jaw bounds (min_open, max_open) per Rhubarb posture
_VISEME_OPEN_BOUNDS: Dict[str, Tuple[float, float]] = {
    "X": (0.00, 0.00),
    "A": (0.00, 0.00),
    "B": (0.04, 0.34),
    "C": (0.14, 0.52),
    "D": (0.26, 0.72),
    "E": (0.16, 0.48),
    "F": (0.08, 0.28),
    "G": (0.05, 0.17),
    "H": (0.14, 0.42),
}


@dataclass(frozen=True)
class VisemeCue:
    """Timed Preston Blair / Rhubarb mouth shape interval."""

    start: float
    end: float
    value: str


@dataclass(frozen=True)
class WordCue:
    """Timed spoken word span for semantic emphasis and pause awareness."""

    start: float
    end: float
    text: str


@dataclass(frozen=True)
class PhraseCue:
    """Timed sentence/clause span for narration-driven facial expression transitions."""

    start: float
    end: float
    text: str


@dataclass(frozen=True)
class SpeechSample:
    """Stateless per-frame lip, facial, and gesture driver values."""

    openness: float = 0.0
    width: float = 1.0
    smile: float = 0.0
    lip_tuck: float = 0.0
    jaw_drop: float = 0.0
    stress: float = 0.0
    gesture_energy: float = 0.0
    speaking: bool = False
    pitch_nod: float = 0.0
    yaw_sway: float = 0.0
    brow_lift: float = 0.0
    blink: float = 0.0
    gaze_x: float = 0.0
    gaze_y: float = 0.0
    viseme: str = "X"
    viseme_from: str = "X"
    viseme_to: str = "X"
    viseme_blend: float = 0.0
    sh_L_off: float = 0.0
    el_L_off: float = 0.0
    wr_L_ext: float = 0.0
    sh_R_off: float = 0.0
    el_R_off: float = 0.0
    wr_R_ext: float = 0.0
    hand_L_open: bool = False
    hand_R_open: bool = False
    hand_L_open_amt: float = 0.0
    hand_R_open_amt: float = 0.0
    head_pitch: float = 0.0
    torso_yaw: float = 0.0
    breath: float = 0.0
    brow_asym: float = 0.0
    hair_lag: float = 0.0


def _load_mono_pcm(audio_path: str, target_sr: int = 16000) -> Tuple[np.ndarray, int]:
    """Loads .wav cleanly with wave or decodes compressed formats in-memory via ffmpeg."""
    if not audio_path or not os.path.exists(audio_path):
        return np.zeros(0, dtype=np.float32), target_sr

    ext = os.path.splitext(audio_path)[1].lower()
    if ext == ".wav":
        try:
            with wave.open(audio_path, "rb") as wf:
                n_ch = max(1, wf.getnchannels())
                sw = wf.getsampwidth()
                sr = wf.getframerate()
                raw = wf.readframes(wf.getnframes())
            dtype_map = {1: np.uint8, 2: np.int16, 4: np.int32}
            if sw in dtype_map:
                arr = np.frombuffer(raw, dtype=dtype_map[sw]).astype(np.float32)
                if sw == 1:
                    arr = (arr - 128.0) / 128.0
                elif sw == 2:
                    arr /= 32768.0
                else:
                    arr /= 2147483648.0
                if n_ch > 1:
                    arr = arr.reshape(-1, n_ch).mean(axis=1)
                return arr, sr
        except (wave.Error, OSError, ValueError, EOFError):
            pass

    ffmpeg_bin = shutil.which("ffmpeg")
    if ffmpeg_bin:
        try:
            proc = subprocess.run(
                [ffmpeg_bin, "-v", "error", "-i", audio_path, "-ac", "1", "-ar", str(target_sr), "-f", "s16le", "pipe:1"],
                check=True,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
            )
            if proc.stdout:
                arr = np.frombuffer(proc.stdout, dtype=np.int16).astype(np.float32) / 32768.0
                return arr, target_sr
        except (subprocess.SubprocessError, OSError):
            pass
    return np.zeros(0, dtype=np.float32), target_sr


def _parse_viseme_cues(source: Union[str, Dict[str, Any], List[Any]]) -> List[VisemeCue]:
    """Parses Rhubarb JSON (mouthCues) or cue lists into sorted VisemeCue records."""
    data = source
    if isinstance(source, str):
        if not os.path.exists(source):
            return []
        with open(source, "r", encoding="utf-8") as fh:
            data = json.load(fh)

    raw_list = data.get("mouthCues", []) if isinstance(data, dict) else (data if isinstance(data, list) else [])
    cues: List[VisemeCue] = []
    for item in raw_list:
        if not isinstance(item, dict):
            continue
        start = float(item.get("start", 0.0))
        end = float(item.get("end", start))
        val = str(item.get("value", "X")).upper()[:1]
        if val not in RHUBARB_VISEME_MAP:
            val = "X"
        if end >= start:
            cues.append(VisemeCue(start=start, end=end, value=val))
    cues.sort(key=lambda c: c.start)
    return cues


def _parse_word_cues(source: Union[str, Dict[str, Any], List[Any]]) -> List[WordCue]:
    """Parses Whisper / WhisperX word or segment timestamps into sorted WordCue records."""
    data = source
    if isinstance(source, str):
        if not os.path.exists(source):
            return []
        with open(source, "r", encoding="utf-8") as fh:
            data = json.load(fh)

    words: List[WordCue] = []
    if isinstance(data, dict):
        if isinstance(data.get("words"), list):
            items = data["words"]
        else:
            items = []
            for seg in data.get("segments", []):
                if isinstance(seg, dict) and isinstance(seg.get("words"), list) and seg["words"]:
                    items.extend(seg["words"])
                elif isinstance(seg, dict) and "start" in seg and "end" in seg:
                    items.append(seg)
    elif isinstance(data, list):
        items = data
    else:
        items = []

    for item in items:
        if not isinstance(item, dict):
            continue
        start = float(item.get("start", 0.0))
        end = float(item.get("end", start))
        text = str(item.get("word", item.get("text", ""))).strip()
        if text and end >= start:
            words.append(WordCue(start=start, end=end, text=text))
    words.sort(key=lambda w: w.start)
    return words


_SENTENCE_END_CHARS = (".", "।", "॥", "?", "!")


def _extract_pause_spans(
    n: int,
    rms: np.ndarray,
    fps: int,
    word_cues: Optional[List[WordCue]] = None,
) -> Tuple[List[Tuple[int, int, bool, float]], np.ndarray]:
    """
    Identifies genuine silent pause spans ``(i_start, i_end, is_sentence_end, dur_s)``
    and builds a fast-settling ``active_speech_gate`` (`1.0` during speech, `0.0` in pauses).
    """
    if n <= 0:
        return [], np.zeros(0, dtype=np.float32)

    pauses: List[Tuple[int, int, bool, float]] = []
    if word_cues:
        active = np.zeros(n, dtype=np.float32)
        for wc in word_cues:
            a = max(0, int(math.floor(wc.start * fps)))
            b = min(n, max(a + 1, int(math.ceil(wc.end * fps))))
            active[a:b] = 1.0
        lead_s = float(word_cues[0].start)
        if lead_s >= 0.25:
            pauses.append((0, min(n, int(round(lead_s * fps))), True, lead_s))
        for wi in range(1, len(word_cues)):
            pw, cw = word_cues[wi - 1], word_cues[wi]
            gap_s = float(cw.start - pw.end)
            is_sent = pw.text.endswith(_SENTENCE_END_CHARS)
            if gap_s >= 0.28 or (is_sent and gap_s >= 0.18):
                p0 = max(0, int(round(pw.end * fps)))
                p1 = min(n, int(round(cw.start * fps)))
                if p1 > p0:
                    pauses.append((p0, p1, is_sent, gap_s))
            elif gap_s > 0.0:
                p0 = max(0, int(round(pw.end * fps)))
                p1 = min(n, int(round(cw.start * fps)))
                active[p0:p1] = 1.0
        tail_s = float(n) / float(fps) - float(word_cues[-1].end)
        if tail_s >= 0.22:
            p0 = max(0, int(round(word_cues[-1].end * fps)))
            if n > p0:
                pauses.append((p0, n, True, tail_s))
        active_gate = _zero_phase_smooth(active, max(2, int(round(0.08 * fps))))
        return pauses, np.clip(active_gate, 0.0, 1.0)

    # Acoustic silence fallback when word timestamps are unavailable
    silent = rms < 0.045
    active = (~silent).astype(np.float32)
    min_run = max(3, int(round(0.32 * fps)))
    run_start: Optional[int] = None
    for idx in range(n + 1):
        is_sil = bool(silent[idx]) if idx < n else False
        if is_sil and run_start is None:
            run_start = idx
        elif (not is_sil) and run_start is not None:
            run_len = idx - run_start
            if run_len >= min_run:
                pauses.append((run_start, idx, True, float(run_len) / float(fps)))
            else:
                active[run_start:idx] = 1.0
            run_start = None
    active_gate = _zero_phase_smooth(active, max(2, int(round(0.08 * fps))))
    return pauses, np.clip(active_gate, 0.0, 1.0)


def _phrase_gesture_intent(
    idx: int,
    fps: int,
    phrase_cues: Optional[List[PhraseCue]] = None,
) -> Tuple[bool, bool, bool]:
    """Returns ``(is_question, is_contrast, is_reveal)`` for the phrase containing frame ``idx``."""
    if not phrase_cues:
        return False, False, False
    t = float(idx) / float(max(1, fps))
    txt = ""
    for pc in phrase_cues:
        if pc.start - 0.12 <= t <= pc.end + 0.12:
            txt = pc.text.strip().lower()
            break
    if not txt:
        return False, False, False
    contrast_kw = ("लेकिन", "मगर", "बल्कि", "बजाय", "या फिर", "वहीं", "जबकि", "instead", "but ", "however", "rather")
    is_rev = any(k in txt for k in _REVEAL_KEYWORDS)
    has_q_word = any(k in txt for k in _QUESTION_KEYWORDS)
    if is_rev and not txt.endswith("?") and not any(k in txt for k in ("क्या", "कैसे", "क्यों", "कितना", "कितने", "कितनी", "?")):
        has_q_word = False
    is_q = txt.endswith("?") or has_q_word
    is_contrast = any(k in txt for k in contrast_kw)
    return is_q, is_contrast, is_rev


def _parse_phrase_cues(
    source: Optional[Union[str, Dict[str, Any], List[Any]]],
    words: List[WordCue],
) -> List[PhraseCue]:
    """
    Extracts sentence/clause-level ``PhraseCue`` spans from ``words`` (splitting on
    sentence punctuation ``.``, ``।``, ``?``, ``!`` and pauses >= 0.35s) so expressions
    shift cleanly at exact sentence boundaries rather than spanning multiple sentences.
    """
    if words:
        clauses: List[PhraseCue] = []
        buf: List[WordCue] = []
        for idx, wc in enumerate(words):
            if buf and (wc.start - buf[-1].end) >= 0.35:
                clauses.append(PhraseCue(start=buf[0].start, end=buf[-1].end, text=" ".join(x.text for x in buf)))
                buf = []
            buf.append(wc)
            if wc.text.endswith(_SENTENCE_END_CHARS):
                clauses.append(PhraseCue(start=buf[0].start, end=buf[-1].end, text=" ".join(x.text for x in buf)))
                buf = []
        if buf:
            clauses.append(PhraseCue(start=buf[0].start, end=buf[-1].end, text=" ".join(x.text for x in buf)))
        return clauses

    if source is None:
        return []
    data = source
    if isinstance(source, str):
        if not os.path.exists(source):
            return []
        with open(source, "r", encoding="utf-8") as fh:
            data = json.load(fh)
    if not isinstance(data, dict):
        return []
    raw_phrases = data.get("phrases") or data.get("segments") or []
    out: List[PhraseCue] = []
    for item in raw_phrases:
        if not isinstance(item, dict):
            continue
        text = str(item.get("text", "")).strip()
        start = float(item.get("start", 0.0))
        end = float(item.get("end", start))
        if text and end >= start:
            out.append(PhraseCue(start=start, end=end, text=text))
    out.sort(key=lambda c: c.start)
    return out


_QUESTION_KEYWORDS = (
    "?", "what if", "why ", "how ", "imagine", "suppose", "wonder",
    "सोचो", "मान लो", "सवाल", "क्या", "कैसे", "क्यों", "कितना", "कितने", "कितनी", "गायब",
    "तब क्या", "अगर तुम", "अगर standard",
)
_PROBLEM_KEYWORDS = (
    "problem", "fail", "cannot", "can't", "never", "hard", "difficult", "tangle", "not enough",
    "contradiction", "paradox", "confusion", "unpredictability", "risk", "messy",
    "लेकिन", "मगर", "उलझे", "काफी नहीं", "नहीं है", "नहीं हैं", "नहीं होतीं", "मुश्किल", "गलत", "कठिन",
    "बजाय", "टकरा", "कमी", "कम पड़", "उधार", "तोड़ दिया", "बिखरा", "बिखरी", "gap",
)
_REVEAL_KEYWORDS = (
    "!", "exactly", "simply", "easily", "solve", "answer", "magic", "breakthrough", "here comes",
    "decode", "hidden pattern", "hidden order", "power देता", "powerful", "precisely predict",
    "universal language", "operating system", "predictable pattern",
    "बस,", "बस ", "यहीं", "यही है", "यही simple", "काम आता", "आसानी", "आसान है", "safe रहती",
    "बिल्कुल", "समझ लो", "समझने के लिए", "शुरू होता", "बनाया", "जवाब", "निकलता", "निकालते",
    "बदल देता", "बन जाता", "असली ताकत", "सामने आती", "साफ और fixed", "बिना data loss", "exact",
)


def _classify_clause_expression(text: str) -> Tuple[Tuple[float, float, float, float, float], float]:
    """
    Maps a spoken clause into ``(neutral, happy, thinking, surprised, sad), smile_bias``.
    Returns balanced, narration-reactive facial weights (English + Hindi/Hinglish) without stuck asymmetric brows.
    """
    low = text.strip().lower()
    is_rev = any(k in low for k in _REVEAL_KEYWORDS)
    has_q_word = any(k in low for k in _QUESTION_KEYWORDS)
    # Phrases like "पहले सवाल का जवाब ... देता है।" mention "सवाल" only to deliver the answer ("जवाब")
    if is_rev and not low.endswith("?") and not any(k in low for k in ("क्या", "कैसे", "क्यों", "कितना", "कितने", "कितनी", "?")):
        has_q_word = False
    is_q = low.endswith("?") or has_q_word
    is_prob = any(k in low for k in _PROBLEM_KEYWORDS)

    if is_q and not is_prob:
        # Curious / inquisitive question (distinct brow lift + open curious eyes)
        return (0.16, 0.0, 0.46, 0.38, 0.0), -0.04
    if is_q and is_prob:
        # Concerned puzzling question ("अगर कोई number ही गायब हो, तो क्या करेंगे?")
        return (0.18, 0.0, 0.46, 0.24, 0.12), -0.12
    if is_prob:
        # Earnest friction / complexity (focused knitted brows + serious mouth)
        return (0.42, 0.0, 0.30, 0.0, 0.28), -0.16
    if is_rev:
        # Clear insight / breakthrough reveal (warm bright smile + lifted open brows)
        return (0.08, 0.78, 0.0, 0.14, 0.0), 0.35
    # Warm engaging explanation
    return (0.44, 0.56, 0.0, 0.0, 0.0), 0.16


def _attack_release_smooth(arr: np.ndarray, attack: float = 0.65, release: float = 0.28) -> np.ndarray:
    """Applies causal asymmetric attack/release envelope smoothing on 1D signal."""
    if len(arr) == 0:
        return arr
    out = np.empty_like(arr, dtype=np.float32)
    cur = float(arr[0])
    out[0] = cur
    for i in range(1, len(arr)):
        v = float(arr[i])
        alpha = attack if v > cur else release
        cur = cur + alpha * (v - cur)
        out[i] = cur
    return out


def _zero_phase_smooth(arr: np.ndarray, half_win: int = 3) -> np.ndarray:
    """Applies C2-continuous bidirectional Hanning smoothing without phase delay or step jerks."""
    if len(arr) < 3 or half_win <= 0:
        return arr
    k = np.hanning(half_win * 2 + 1).astype(np.float32)
    k_sum = float(np.sum(k))
    if k_sum <= 1e-6:
        return arr
    k /= k_sum
    padded = np.pad(arr.astype(np.float32), (half_win, half_win), mode="edge")
    return np.convolve(padded, k, mode="valid")[:len(arr)].astype(np.float32)


def _find_rhubarb_binary() -> Optional[str]:
    """Resolves the Rhubarb Lip Sync CLI executable on PATH or standard user tool paths."""
    found = shutil.which("rhubarb")
    if found:
        return found
    home = os.path.expanduser("~")
    for cand in (
        os.path.join(home, ".local", "tools", "rhubarb", "rhubarb.exe"),
        os.path.join(home, ".local", "tools", "rhubarb", "rhubarb"),
        os.path.join(home, ".local", "bin", "rhubarb.cmd"),
        os.path.join(home, ".local", "bin", "rhubarb"),
    ):
        if os.path.isfile(cand):
            return cand
    return None


def _pick_nonrepeating(
    pool: Tuple[int, ...], recent: List[int], fallback: int, rng_idx: int,
) -> int:
    """Selects a posture index from `pool` avoiding recently used choices."""
    fresh = [c for c in pool if c not in recent]
    cands = fresh or [c for c in pool if not recent or c != recent[-1]] or list(pool)
    return cands[rng_idx % len(cands)] if cands else fallback


def _build_gesture_choreography(
    rms: np.ndarray,
    stress: np.ndarray,
    fps: int,
    seed: int = 42,
    word_cues: Optional[List[WordCue]] = None,
    phrase_cues: Optional[List[PhraseCue]] = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Builds narration-synced presenter strokes with calm pause settles and crisp speech-aligned holds."""
    n = len(rms)
    if n == 0:
        z = np.zeros(0, dtype=np.float32)
        b = np.zeros(0, dtype=bool)
        return z, z, z, z, z, z, b, b

    # 1. Exact pause intervals & crisp active-speech gate (drops cleanly to 0 in silent pauses)
    pauses, active_gate = _extract_pause_spans(n, rms, fps, word_cues=word_cues)
    speech_mask = active_gate > 0.25

    q_flags = np.zeros(n, dtype=bool)
    e_flags = np.zeros(n, dtype=bool)
    for wc in (word_cues or ()):
        if wc.text.endswith("?"):
            q_flags[max(0, int(math.floor((wc.start - 0.25) * fps))):min(n, int(math.ceil((wc.end + 0.15) * fps)))] = True
        elif wc.text.endswith("!"):
            e_flags[max(0, int(math.floor((wc.start - 0.20) * fps))):min(n, int(math.ceil((wc.end + 0.15) * fps)))] = True

    pause_starts: List[int] = [p0 for (p0, _p1, _is_s, _gs) in pauses]
    pause_mask = active_gate < 0.20

    # 2. Adaptive beat detection calibrated strictly to spoken regions (never placing beats in dead air)
    min_gap = max(18, int(round(1.35 * fps)))
    score = 0.55 * stress + 0.45 * rms
    active_scores = score[speech_mask]
    p20 = float(np.percentile(active_scores, 20)) if len(active_scores) >= 8 else 0.18
    p85 = max(p20 + 0.12, float(np.percentile(active_scores, 85))) if len(active_scores) >= 8 else 0.65
    beat_thresh = p20 + 0.24 * (p85 - p20)

    beats: List[int] = []
    min_start = max(1, int(round(0.52 * fps)))
    max_end = min(n - 1, n - int(round(0.28 * fps)))
    last_b = min_start - min_gap
    if min_start < max_end:
        for i in range(min_start, max_end):
            if (i - last_b) >= min_gap and speech_mask[i] and score[i] >= score[i - 1] and score[i] > score[i + 1] and score[i] > beat_thresh:
                beats.append(i)
                last_b = i
        if not beats:
            beats = [i for i in range(min_start, max_end, max(min_gap, int(round(1.65 * fps)))) if speech_mask[i]]

    # 3. Natural presenter palette: elbow rotates smoothly upward to waist/lower-rib height with minimal shoulder shift
    #    (sh_L, el_L, wr_L_ext, sh_R, el_R, wr_R_ext, open_L, open_R)
    BASE_POISE = (0.5, -6.0, 1.5, -0.5, 6.0, 1.5, False, False)
    POSTURES = (
        (0.5, -6.0, 1.5, -0.5, 6.0, 1.5, False, False),       # 0 (Fam 0): Calm arms-down poise at sides
        (1.5, -12.0, 2.5, -3.8, 26.0, 5.0, False, True),      # 1 (Fam 1): Right elbow lifted + subtle shoulder shift
        (3.8, -26.0, 5.0, -1.5, 12.0, 2.5, True, False),      # 2 (Fam 1): Left elbow lifted + subtle shoulder shift
        (3.8, -22.0, 4.5, -3.8, 22.0, 4.5, True, True),       # 3 (Fam 1): Bilateral soft conversational poise
        (1.5, -10.0, 2.0, -3.2, 24.0, 4.5, False, True),      # 4 (Fam 2): Right waist-level lift + left calm support
        (3.2, -24.0, 4.5, -1.5, 10.0, 2.0, True, False),      # 5 (Fam 2): Left waist-level lift + right calm support
        (4.6, -30.0, 5.5, -2.0, 14.0, 3.0, True, False),      # 6 (Fam 3): Left conversational emphasis + right support
        (2.0, -14.0, 3.0, -4.6, 30.0, 5.5, False, True),      # 7 (Fam 3): Right conversational emphasis + left support
    )
    FAM_POOLS = {
        0: (0,),
        1: (1, 2, 3),
        2: (4, 5),
        3: (6, 7),
    }
    POSTURE_FAM = (0, 1, 1, 1, 2, 2, 3, 3)

    # First select the target posture for each speech beat
    raw_beats: List[Tuple[int, Tuple[Any, ...], float, bool]] = []
    recent: List[int] = [0]
    fam_streak = 1
    prev_fam = 0
    look_pause = max(2, int(round(0.35 * fps)))

    for bi, idx in enumerate(beats):
        rel_e = max(0.0, min(1.0, (float(score[idx]) - p20) / max(1e-4, p85 - p20)))
        had_pause = bool(np.mean(pause_mask[max(0, idx - look_pause):idx + 1]) > 0.30)
        is_q_p, is_contrast_p, is_rev_p = _phrase_gesture_intent(idx, fps, phrase_cues)

        if q_flags[idx] or is_q_p:
            # Questions favor open inviting bilateral or single-hand open offer
            choice = 3 if (recent[-1] != 3 and (bi + seed) % 2 == 0) else _pick_nonrepeating((1, 2, 3), recent, 3, bi + seed)
        elif e_flags[idx] or is_rev_p or rel_e > 0.78:
            target_fam = 3 if (prev_fam != 3 or fam_streak < 2) else 1
            choice = _pick_nonrepeating(FAM_POOLS[target_fam], recent, 6, bi + seed)
        elif is_contrast_p:
            # Contrasts/comparisons cleanly alternate Left vs Right emphasis
            prev_c = recent[-1]
            choice = 2 if prev_c in (1, 4, 7) else (1 if prev_c in (2, 5, 6) else _pick_nonrepeating((1, 2, 4, 5), recent, 1, bi + seed))
        elif had_pause or rel_e < 0.22:
            target_fam = 1
            choice = _pick_nonrepeating(FAM_POOLS[target_fam], recent, 1, bi + seed)
        else:
            cycle = (1, 2, 1, 3, 2, 1, 3, 2)
            target_fam = cycle[(bi + seed) % len(cycle)]
            if target_fam == prev_fam and fam_streak >= 2:
                target_fam = 2 if prev_fam == 1 else 1
            choice = _pick_nonrepeating(FAM_POOLS[target_fam], recent, 1, bi + seed)

        fam = POSTURE_FAM[choice]
        fam_streak = (fam_streak + 1) if fam == prev_fam else 1
        prev_fam = fam
        recent = (recent + [choice])[-3:]

        amp = 0.85 + 0.17 * rel_e
        p = POSTURES[choice]
        scaled = (
            p[0] * amp, p[1] * amp, p[2] * min(1.06, amp),
            p[3] * amp, p[4] * amp, p[5] * min(1.06, amp),
            p[6], p[7],
        )
        raw_beats.append((idx, scaled, rel_e, fam == 0))

    # Merge explicit pause-hold & long-pause settle keyframes so arms NEVER whip across silent pauses.
    # Rule:
    #   (a) Post-pause beat arrivals require >= 0.45s into the spoken phrase so strokes launch cleanly near speech
    #       onset (p1 - 0.14s) and unfold gracefully over ~0.60s onto the first content word without snappy twitches.
    #   (b) Conversational pauses (< 1.25s): HOLD the completed phrase gesture cleanly STILL (0 deg/s) through the silence!
    #   (c) Extended silent breaks (>= 1.25s) or trailing scene ends: gently settle over ~0.80s into calm BASE_POISE,
    #       then rest calmly STILL until ~140ms before speech resumes.
    antic_f = max(2, int(round(0.14 * fps)))
    long_pause_s = 1.25
    settle_dur_f = max(16, int(round(0.80 * fps)))
    lead_settle_f = max(6, int(round(0.36 * fps)))
    min_post_pause_f = max(10, int(round(0.45 * fps)))

    # Map each frame to its containing phrase end so post-pause beat alignment never leaves a short phrase
    phrase_bounds = [(int(round(pc.start * fps)), int(round(pc.end * fps))) for pc in (phrase_cues or ())]

    def _align_beat_after_pause(b_idx: int, pause_end: int) -> int:
        if b_idx >= pause_end + min_post_pause_f:
            return b_idx
        target = pause_end + min_post_pause_f
        for ps, pe in phrase_bounds:
            if ps <= pause_end + int(round(0.15 * fps)) and pe >= pause_end + 4:
                return min(max(b_idx, target), max(b_idx, pe - 3))
        return min(n - 2, target)

    # Frame keyframe tuples: (frame_idx, posture, rel_e, is_rest_tgt, earliest_move_frame)
    kfs: List[Tuple[int, Tuple[Any, ...], float, bool, int]] = [(0, BASE_POISE, 0.25, True, 0)]

    beat_ptr = 0
    last_pause_end = 0
    for (p0, p1, is_sent, gap_s) in pauses:
        while beat_ptr < len(raw_beats) and raw_beats[beat_ptr][0] <= p0:
            b_idx, b_p, b_re, b_rest = raw_beats[beat_ptr]
            if last_pause_end > 0 and b_idx < last_pause_end + min_post_pause_f:
                b_idx = _align_beat_after_pause(b_idx, last_pause_end)
            if b_idx > p0:
                break
            prev_f = kfs[-1][0]
            earliest = max(prev_f, last_pause_end - antic_f) if last_pause_end > 0 else prev_f
            if b_idx > prev_f + 4 and b_idx > earliest + 4:
                kfs.append((b_idx, b_p, b_re, b_rest, earliest))
            beat_ptr += 1
        while beat_ptr < len(raw_beats) and raw_beats[beat_ptr][0] < p1:
            # Drop beats that landed inside silent gap boundaries
            beat_ptr += 1

        prev_f, prev_p, _, _, _ = kfs[-1]
        is_tail_pause = (p1 >= n - 1)
        if is_tail_pause:
            settle_start = max(prev_f + 2, p0 - int(round(0.45 * fps)))
            if settle_start > prev_f + 2 and prev_p != BASE_POISE:
                kfs.append((settle_start, prev_p, 0.15, False, prev_f))
            end_settle = min(n - 1, max(kfs[-1][0] + 12, n - 2))
            if end_settle > kfs[-1][0] + 2:
                kfs.append((end_settle, BASE_POISE, 0.15, True, kfs[-1][0]))
            last_pause_end = p1
            continue

        if p0 == 0:
            pre_speak = max(1, p1 - antic_f)
            if pre_speak > kfs[-1][0] + 1:
                kfs.append((pre_speak, BASE_POISE, 0.20, True, kfs[-1][0]))
            last_pause_end = p1
            continue

        if gap_s >= long_pause_s and prev_p != BASE_POISE:
            # Long pause: gentle cushioned settle starting slightly before word end, then calm stillness
            settle_start = max(prev_f + 2, p0 - lead_settle_f)
            if settle_start > prev_f + 2:
                kfs.append((settle_start, prev_p, 0.18, False, prev_f))
            settle_at = min(p1 - antic_f - 1, max(kfs[-1][0] + 8, kfs[-1][0] + settle_dur_f))
            if settle_at > kfs[-1][0] + 4:
                kfs.append((settle_at, BASE_POISE, 0.15, True, kfs[-1][0]))
            pre_speak = max(kfs[-1][0], p1 - antic_f)
            if pre_speak > kfs[-1][0] + 1:
                kfs.append((pre_speak, BASE_POISE, 0.15, True, kfs[-1][0]))
        else:
            # Short/medium pause (< 0.75s): HOLD the completed posture completely STILL through the silence!
            pre_speak = max(prev_f, p1 - antic_f)
            if pre_speak > prev_f + 2:
                kfs.append((pre_speak, prev_p, 0.18, False, prev_f))
        last_pause_end = p1

    while beat_ptr < len(raw_beats):
        b_idx, b_p, b_re, b_rest = raw_beats[beat_ptr]
        if last_pause_end > 0 and b_idx < last_pause_end + min_post_pause_f:
            b_idx = _align_beat_after_pause(b_idx, last_pause_end)
        prev_f = kfs[-1][0]
        earliest = max(prev_f, last_pause_end - antic_f) if last_pause_end > 0 else prev_f
        if b_idx > prev_f + 4 and b_idx > earliest + 4:
            kfs.append((b_idx, b_p, b_re, b_rest, earliest))
        beat_ptr += 1

    if kfs[-1][0] < n - 1:
        kfs.append((n - 1, BASE_POISE, 0.15, True, kfs[-1][0]))

    # 4. Studio-paced asymmetric strokes anchored into speech (crisp attack on stress + steady holds)
    sh_L = np.zeros(n, dtype=np.float32)
    el_L = np.zeros(n, dtype=np.float32)
    wr_L_tgt = np.zeros(n, dtype=np.float32)
    sh_R = np.zeros(n, dtype=np.float32)
    el_R = np.zeros(n, dtype=np.float32)
    wr_R_tgt = np.zeros(n, dtype=np.float32)
    open_L = np.zeros(n, dtype=np.float32)
    open_R = np.zeros(n, dtype=np.float32)
    still_mask = np.zeros(n, dtype=np.float32)  # 1.0 during active stroke, damped during holds/pauses

    def _studio_ease(s_val: float, asym: float = 0.28) -> float:
        """Asymmetric studio stroke curve: brisk C2 attack into cushioned slow-in hold without singularities."""
        s = max(0.0, min(1.0, s_val))
        sw = max(0.0, min(1.0, s + asym * s * (1.0 - s) * (1.0 - 0.6 * s)))
        return sw * sw * sw * (10.0 + sw * (-15.0 + 6.0 * sw))

    lag_el = int(round(0.055 * fps))
    lag_wr = int(round(0.110 * fps))
    for k in range(len(kfs) - 1):
        i0, p0, _, _, _ = kfs[k]
        i1, p1, rel_e_k, is_rest_tgt, earliest_f = kfs[k + 1]
        span = max(1, i1 - i0)
        is_hold_seg = (p0 == p1)
        last_idx = i1 + (1 if k == len(kfs) - 2 else 0)
        if is_hold_seg:
            for idx in range(i0, last_idx):
                sh_L[idx], el_L[idx], wr_L_tgt[idx] = p0[0], p0[1], p0[2]
                sh_R[idx], el_R[idx], wr_R_tgt[idx] = p0[3], p0[4], p0[5]
                open_L[idx] = 1.0 if p0[6] else 0.0
                open_R[idx] = 1.0 if p0[7] else 0.0
            continue

        # Studio stroke timing: unhurried natural release (~0.78s), smooth conversational gesture (~0.64-0.74s)
        stroke_s = 0.78 if is_rest_tgt else (0.74 - 0.10 * rel_e_k)
        avail_span = max(1, i1 - max(i0, earliest_f))
        move_len = min(avail_span, max(min(avail_span, 12), int(round(stroke_s * fps))))
        hold_end = max(i0, earliest_f, i1 - move_len)
        over_k = 0.0 if is_rest_tgt else (0.032 * (0.4 + 0.6 * rel_e_k))
        oL0, oL1 = (1.0 if p0[6] else 0.0), (1.0 if p1[6] else 0.0)
        oR0, oR1 = (1.0 if p0[7] else 0.0), (1.0 if p1[7] else 0.0)

        move_span = max(1, i1 - hold_end)
        min_seg = max(1, min(move_span, 6))
        el_start = max(i0, min(i1 - min_seg, hold_end))
        el_end = max(el_start + min_seg, min(i1, i1 - min(lag_wr // 2, move_span // 5)))
        sh_offset = min(lag_el, max(0, i1 - el_end))
        sh_start = max(i0, min(i1 - min_seg, el_start + sh_offset))
        sh_end = max(sh_start + min_seg, min(i1, el_end + sh_offset))
        wr_start = max(i0, min(i1 - min_seg, hold_end + min(lag_el, move_span // 4)))
        wr_end = i1
        for idx in range(i0, last_idx):
            s_sh = 0.0 if idx <= sh_start else (1.0 if idx >= sh_end else float(idx - sh_start) / float(sh_end - sh_start))
            s_el = 0.0 if idx <= el_start else (1.0 if idx >= el_end else float(idx - el_start) / float(el_end - el_start))
            s_wr = 0.0 if idx <= wr_start else (1.0 if idx >= wr_end else float(idx - wr_start) / float(max(1, wr_end - wr_start)))

            u_sh = _studio_ease(s_sh, 0.30)
            u_el = _studio_ease(s_el, 0.26)
            if over_k > 0.0 and 0.0 < s_el < 1.0:
                u_el += over_k * (16.0 * (s_el * s_el) * ((1.0 - s_el) * (1.0 - s_el)))
            u_wr = _studio_ease(s_wr, 0.22)

            sh_L[idx] = p0[0] + (p1[0] - p0[0]) * u_sh
            el_L[idx] = p0[1] + (p1[1] - p0[1]) * u_el
            wr_L_tgt[idx] = p0[2] + (p1[2] - p0[2]) * u_wr
            sh_R[idx] = p0[3] + (p1[3] - p0[3]) * u_sh
            el_R[idx] = p0[4] + (p1[4] - p0[4]) * u_el
            wr_R_tgt[idx] = p0[5] + (p1[5] - p0[5]) * u_wr
            open_L[idx] = oL0 + (oL1 - oL0) * u_wr
            open_R[idx] = oR0 + (oR1 - oR0) * u_wr
            still_mask[idx] = 1.0 if idx >= el_start else 0.15

    # 5. Anti-jitter polish preserving clean silence stillness & crisp emphasis holds
    hw_light = max(2, int(round(0.065 * fps)))
    ts = np.arange(n, dtype=np.float32) / float(fps)
    drift_env = _zero_phase_smooth(active_gate * (0.25 + 0.75 * still_mask), max(2, int(round(0.08 * fps))))
    drift_L = (0.75 * np.sin(ts * 1.18 + seed * 0.2) + 0.30 * np.cos(ts * 2.05 + 0.7)) * drift_env
    drift_R = (0.80 * np.cos(ts * 1.28 + seed * 0.1) + 0.32 * np.sin(ts * 2.20 + 0.3)) * drift_env
    sh_L = _zero_phase_smooth(sh_L + drift_L * 0.25, hw_light)
    el_L = _zero_phase_smooth(el_L + drift_L * 0.65, hw_light)
    sh_R = _zero_phase_smooth(sh_R + drift_R * 0.25, hw_light)
    el_R = _zero_phase_smooth(el_R + drift_R * 0.65, hw_light)
    open_L = np.clip(_zero_phase_smooth(open_L, max(3, int(round(0.10 * fps)))), 0.0, 1.0)
    open_R = np.clip(_zero_phase_smooth(open_R, max(3, int(round(0.10 * fps)))), 0.0, 1.0)

    # Hierarchical wrist drag reacting smoothly to elbow/forearm angular velocity
    y_L = np.sin(np.deg2rad(98.0 + el_L))
    y_R = np.sin(np.deg2rad(82.0 + el_R))
    vy_L = np.gradient(y_L, 1.0 / float(fps))
    vy_R = np.gradient(y_R, 1.0 / float(fps))
    vel_el_L = np.gradient(el_L, 1.0 / float(fps))
    vel_el_R = np.gradient(el_R, 1.0 / float(fps))
    wr_L = np.clip(
        _zero_phase_smooth(wr_L_tgt, hw_light)
        + np.clip(vy_L * 8.0 - vel_el_L * 0.045, -9.0, 7.5),
        -15.0, 20.0,
    )
    wr_R = np.clip(
        _zero_phase_smooth(wr_R_tgt, hw_light)
        + np.clip(vy_R * 8.0 + vel_el_R * 0.045, -9.0, 7.5),
        -15.0, 20.0,
    )
    wr_L = _zero_phase_smooth(wr_L, max(2, int(round(0.065 * fps))))
    wr_R = _zero_phase_smooth(wr_R, max(2, int(round(0.065 * fps))))
    return sh_L, el_L, wr_L, sh_R, el_R, wr_R, open_L, open_R


def _studio_stroke_ease(s_val: float, asym: float = 0.28) -> float:
    """Asymmetric studio ease curve: brisk C2 attack into cushioned slow-in hold."""
    s = max(0.0, min(1.0, s_val))
    sw = max(0.0, min(1.0, s + asym * s * (1.0 - s) * (1.0 - 0.6 * s)))
    return sw * sw * sw * (10.0 + sw * (-15.0 + 6.0 * sw))


def _build_head_and_torso_choreography(
    rms: np.ndarray,
    stress: np.ndarray,
    open_curve: np.ndarray,
    fps: int,
    seed: int = 42,
    word_cues: Optional[List[WordCue]] = None,
    phrase_cues: Optional[List[PhraseCue]] = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Builds phrase-anchored head roll/pitch/yaw, upper-spine yaw, breathing, brow asymmetry, and hair lag."""
    n = len(rms)
    if n == 0:
        z = np.zeros(0, dtype=np.float32)
        return z, z, z, z, z, z, z

    pauses, active_gate = _extract_pause_spans(n, rms, fps, word_cues=word_cues)
    speech_mask = active_gate > 0.25
    ts = np.arange(n, dtype=np.float32) / float(fps)

    q_flags = np.zeros(n, dtype=bool)
    e_flags = np.zeros(n, dtype=bool)
    for wc in (word_cues or ()):
        i0 = max(0, int(math.floor((wc.start - 0.18) * fps)))
        i1 = min(n, int(math.ceil((wc.end + 0.18) * fps)))
        if wc.text.endswith("?"):
            q_flags[i0:i1] = True
        elif wc.text.endswith("!"):
            e_flags[i0:i1] = True

    min_gap = max(14, int(round(1.15 * fps)))
    score = 0.58 * stress + 0.42 * rms
    active_scores = score[speech_mask]
    p20 = float(np.percentile(active_scores, 20)) if len(active_scores) >= 8 else 0.18
    p85 = max(p20 + 0.12, float(np.percentile(active_scores, 85))) if len(active_scores) >= 8 else 0.65
    beat_thresh = p20 + 0.24 * (p85 - p20)

    beats: List[int] = []
    min_start = max(1, int(round(0.48 * fps)))
    max_end = min(n - 1, n - int(round(0.28 * fps)))
    last_b = min_start - min_gap
    if min_start < max_end:
        for i in range(min_start, max_end):
            if (i - last_b) >= min_gap and speech_mask[i] and score[i] >= score[i - 1] and score[i] > score[i + 1] and score[i] > beat_thresh:
                beats.append(i)
                last_b = i
        if not beats:
            beats = [i for i in range(min_start, max_end, max(min_gap, int(round(1.5 * fps)))) if speech_mask[i]]

    # Target keyframes: (frame, roll_deg, yaw, baseline_pitch, rel_e, earliest_f)
    yaw_palette = (-0.09, 0.11, -0.05, 0.13, -0.12, 0.07, 0.0, -0.08)
    roll_palette = (1.6, -1.9, 2.3, -1.5, -2.5, 1.8, -0.6, 2.1)
    raw_h_beats: List[Tuple[int, float, float, float, float]] = []
    for bi, idx in enumerate(beats):
        rel_e = max(0.0, min(1.0, (float(score[idx]) - p20) / max(1e-4, p85 - p20)))
        step_i = (bi + seed) % len(yaw_palette)
        side_s = 1.0 if ((bi + seed) % 2 == 0) else -1.0
        is_q_p, _, is_rev_p = _phrase_gesture_intent(idx, fps, phrase_cues)
        yaw_t = yaw_palette[step_i] * (0.78 + 0.36 * rel_e)
        roll_t = roll_palette[step_i] * (0.75 + 0.38 * rel_e)
        pitch_t = 0.03 * rel_e
        if q_flags[idx] or is_q_p:
            roll_t = side_s * 2.8
            pitch_t = 0.14
        elif e_flags[idx] or is_rev_p:
            pitch_t = -0.10
        raw_h_beats.append((idx, roll_t, yaw_t, pitch_t, rel_e))

    antic_f = max(2, int(round(0.14 * fps)))
    min_post_h = max(8, int(round(0.42 * fps)))
    phrase_bounds_h = [(int(round(pc.start * fps)), int(round(pc.end * fps))) for pc in (phrase_cues or ())]

    def _align_head_after_pause(b_idx: int, pause_end: int) -> int:
        if b_idx >= pause_end + min_post_h:
            return b_idx
        target = pause_end + min_post_h
        for ps, pe in phrase_bounds_h:
            if ps <= pause_end + int(round(0.15 * fps)) and pe >= pause_end + 4:
                return min(max(b_idx, target), max(b_idx, pe - 3))
        return min(n - 2, target)

    kfs: List[Tuple[int, float, float, float, float, int]] = [(0, 0.0, 0.0, 0.02, 0.25, 0)]
    h_ptr = 0
    last_h_pause_end = 0
    for (p0, p1, is_sent, gap_s) in pauses:
        while h_ptr < len(raw_h_beats) and raw_h_beats[h_ptr][0] <= p0:
            bi, r_t, y_t, p_t, re = raw_h_beats[h_ptr]
            if last_h_pause_end > 0 and bi < last_h_pause_end + min_post_h:
                bi = _align_head_after_pause(bi, last_h_pause_end)
            if bi > p0:
                break
            pf = kfs[-1][0]
            earliest = max(pf, last_h_pause_end - antic_f) if last_h_pause_end > 0 else pf
            if bi > pf + 4 and bi > earliest + 4:
                kfs.append((bi, r_t, y_t, p_t, re, earliest))
            h_ptr += 1
        while h_ptr < len(raw_h_beats) and raw_h_beats[h_ptr][0] < p1:
            h_ptr += 1
        pf, pr, py, pp, _, _ = kfs[-1]
        if p1 >= n - 1:
            settle_s = max(pf + 2, p0 - int(round(0.42 * fps)))
            if settle_s > pf + 2:
                kfs.append((settle_s, pr, py, pp, 0.15, pf))
            end_s = min(n - 1, max(kfs[-1][0] + 10, n - 2))
            if end_s > kfs[-1][0] + 1:
                kfs.append((end_s, 0.0, 0.0, 0.02, 0.15, kfs[-1][0]))
            last_h_pause_end = p1
            continue
        if p0 == 0:
            pre_s = max(1, p1 - antic_f)
            if pre_s > kfs[-1][0] + 1:
                kfs.append((pre_s, 0.0, 0.0, 0.02, 0.2, kfs[-1][0]))
            last_h_pause_end = p1
            continue
        # Hold head posture cleanly across normal pauses; only center slowly on genuinely long pauses (>= 1.25s)
        if gap_s >= 1.25 and (abs(pr) > 0.2 or abs(py) > 0.01):
            settle_s = max(pf + 2, p0 - max(4, int(round(0.32 * fps))))
            if settle_s > pf + 2:
                kfs.append((settle_s, pr, py, pp, 0.15, pf))
            settle_at = min(p1 - antic_f - 1, max(kfs[-1][0] + 12, kfs[-1][0] + int(round(0.75 * fps))))
            if settle_at > kfs[-1][0] + 4:
                kfs.append((settle_at, 0.0, 0.0, 0.02, 0.15, kfs[-1][0]))
            pre_s = max(kfs[-1][0], p1 - antic_f)
            if pre_s > kfs[-1][0] + 1:
                kfs.append((pre_s, 0.0, 0.0, 0.02, 0.15, kfs[-1][0]))
        else:
            pre_s = max(pf, p1 - antic_f)
            if pre_s > pf + 2:
                kfs.append((pre_s, pr, py, pp, 0.15, pf))
        last_h_pause_end = p1

    while h_ptr < len(raw_h_beats):
        bi, r_t, y_t, p_t, re = raw_h_beats[h_ptr]
        if last_h_pause_end > 0 and bi < last_h_pause_end + min_post_h:
            bi = _align_head_after_pause(bi, last_h_pause_end)
        pf = kfs[-1][0]
        earliest = max(pf, last_h_pause_end - antic_f) if last_h_pause_end > 0 else pf
        if bi > pf + 4 and bi > earliest + 4:
            kfs.append((bi, r_t, y_t, p_t, re, earliest))
        h_ptr += 1

    if kfs[-1][0] < n - 1:
        kfs.append((n - 1, 0.0, 0.0, 0.02, 0.2, kfs[-1][0]))

    roll = np.zeros(n, dtype=np.float32)
    yaw = np.zeros(n, dtype=np.float32)
    pitch = np.zeros(n, dtype=np.float32)
    asym = np.zeros(n, dtype=np.float32)
    for k in range(len(kfs) - 1):
        i0, r0, y0, p0_v, _, _ = kfs[k]
        i1, r1, y1, p1_v, rel_e_k, earliest_f = kfs[k + 1]
        last_idx = i1 + (1 if k == len(kfs) - 2 else 0)
        if r0 == r1 and y0 == y1 and p0_v == p1_v:
            roll[i0:last_idx] = r0
            yaw[i0:last_idx] = y0
            pitch[i0:last_idx] = p0_v
            continue
        stroke_s = 0.56 - 0.12 * rel_e_k
        avail = max(1, i1 - max(i0, earliest_f))
        move_len = min(avail, max(min(avail, 8), int(round(stroke_s * fps))))
        hold_end = max(i0, earliest_f, i1 - move_len)
        for idx in range(i0, last_idx):
            s = 0.0 if idx <= hold_end else float(idx - hold_end) / float(max(1, i1 - hold_end))
            u = _studio_stroke_ease(s, 0.26)
            roll[idx] = r0 + (r1 - r0) * u
            yaw[idx] = y0 + (y1 - y0) * u
            pitch[idx] = p0_v + (p1_v - p0_v) * u

    # Brief, self-decaying subtle brow-arch pulse strictly on '?' words (peaks mid-word, returns to 0.0 before next clause)
    half_asym = max(3, int(round(0.22 * fps)))
    q_idx = 0
    for wc in (word_cues or ()):
        if wc.text.endswith("?"):
            center = int(round((wc.start + 0.25 * (wc.end - wc.start)) * fps))
            i_a = max(0, center - half_asym)
            i_b = min(n, center + half_asym + 1)
            span_a = max(2, i_b - i_a)
            sgn = 1.0 if (q_idx % 2 == 0) else -1.0
            q_idx += 1
            for j in range(i_a, i_b):
                u = float(j - i_a) / float(span_a - 1)
                env = 16.0 * (u * u) * ((1.0 - u) * (1.0 - u))
                asym[j] += sgn * 0.18 * env

    # Crisp 2.5D downward nod accents centered slightly after onset peaks (chin dip -> cushioned rebound)
    nod_pulse = np.zeros(n, dtype=np.float32)
    half_nod = max(4, int(round(0.20 * fps)))
    for idx in beats:
        rel_e = max(0.0, min(1.0, (float(score[idx]) - p20) / max(1e-4, p85 - p20)))
        if rel_e < 0.35 and not e_flags[idx]:
            continue
        amp_nod = -0.22 - 0.16 * rel_e - (0.10 if e_flags[idx] else 0.0)
        i_a = max(0, idx - half_nod // 2)
        i_b = min(n, i_a + 2 * half_nod)
        span_n = max(2, i_b - i_a)
        for j in range(i_a, i_b):
            u = float(j - i_a) / float(span_n - 1)
            env = 16.0 * (u * u) * ((1.0 - u) * (1.0 - u))
            nod_pulse[j] = min(nod_pulse[j], amp_nod * env)

    idle_roll = 0.14 * np.sin(ts * 0.95 + seed * 0.1)
    idle_yaw = 0.008 * np.sin(ts * 0.55 + seed * 0.15)
    roll = roll + idle_roll * (1.0 - 0.60 * active_gate)
    yaw = yaw + idle_yaw * (1.0 - 0.65 * active_gate)
    pitch = pitch + nod_pulse
    asym = asym * active_gate

    hw_h = max(3, int(round(0.085 * fps)))
    roll = _zero_phase_smooth(roll, hw_h)
    yaw = _zero_phase_smooth(yaw, hw_h)
    pitch = np.clip(_zero_phase_smooth(pitch, max(3, int(round(0.085 * fps)))), -0.55, 0.40)
    asym = np.clip(_zero_phase_smooth(asym, max(3, int(round(0.11 * fps)))), -1.0, 1.0)

    # Integrated upper-spine torso twist (~25% of smoothed head turn)
    torso_yaw = _zero_phase_smooth(yaw * 0.26, max(4, int(round(0.22 * fps))))

    # Calm thoracic breathing (~0.24 Hz), softly deeper on phrase gaps / openings
    pause_boost = _zero_phase_smooth(np.clip(1.0 - open_curve * 1.4, 0.0, 1.0), max(5, int(round(0.25 * fps))))
    breath = (0.78 + 0.28 * pause_boost) * np.sin(ts * (2.0 * math.pi * 0.24) + 0.35)
    breath = _zero_phase_smooth(breath.astype(np.float32), max(3, int(round(0.12 * fps))))

    # Hair pendulum lag proportional to head tilt & turn angular velocity
    d_roll = np.gradient(roll, 1.0 / float(fps))
    d_yaw = np.gradient(yaw, 1.0 / float(fps))
    hair_lag = np.clip(-d_roll * 0.075 - d_yaw * 1.15, -1.8, 1.8).astype(np.float32)
    hair_lag = _zero_phase_smooth(hair_lag, max(3, int(round(0.10 * fps))))

    return roll, pitch, yaw, torso_yaw, asym, breath, hair_lag


def _build_gaze_saccades(
    blink_curve: np.ndarray,
    rms_expr: np.ndarray,
    stress_curve: np.ndarray,
    fps: int,
    seed: int = 42,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Generates crisp camera-locked eye-contact fixations separated by fast (~85 ms) ballistic saccades.

    Real speakers hold steady lens focus across key phrases and execute quick saccadic glances
    primarily hidden inside blinks or at brief clause transitions.
    """
    n = len(blink_curve)
    if n == 0:
        z = np.zeros(0, dtype=np.float32)
        return z, z

    # Identify blink peak centers where eyes briefly close (ideal for hidden gaze shifts)
    shift_events: List[Tuple[int, str]] = []
    in_blink = False
    b_start = 0
    for i in range(n):
        if blink_curve[i] > 0.45 and not in_blink:
            in_blink = True
            b_start = i
        elif blink_curve[i] <= 0.45 and in_blink:
            in_blink = False
            shift_events.append(((b_start + i) // 2, "blink"))

    # Add crisp return-to-lens events right on strong emphasis onsets
    min_gap = max(12, int(round(0.90 * fps)))
    last_ev = -min_gap
    for i in range(2, n - 2):
        if stress_curve[i] > 0.52 and stress_curve[i] >= stress_curve[i - 1] and stress_curve[i] > stress_curve[i + 1]:
            if all(abs(i - ev_i) >= min_gap for ev_i, _ in shift_events) and (i - last_ev) >= min_gap:
                shift_events.append((i, "emphasis"))
                last_ev = i
    shift_events.sort(key=lambda item: item[0])

    # News-anchor / narrator discipline: unbroken camera-lens eye contact (zero looking away).
    # Only imperceptible central micro-settles (<= 0.03) inside blinks keep gaze alive without breaking lens lock.
    lens_micro_box = (
        (-0.028, -0.016),
        (0.028, -0.014),
        (0.000, -0.020),
        (0.000, 0.000),
    )
    kfs: List[Tuple[int, float, float]] = [(0, 0.0, 0.0)]
    cur_x, cur_y = 0.0, 0.0
    g_step = seed % len(lens_micro_box)
    for ev_idx, kind in shift_events:
        if ev_idx - kfs[-1][0] < max(10, int(round(0.55 * fps))):
            continue
        if kind == "emphasis" or abs(cur_x) > 0.01 or abs(cur_y) > 0.01 or rms_expr[ev_idx] > 0.30:
            nx, ny = 0.0, 0.0
        else:
            nx, ny = lens_micro_box[g_step % len(lens_micro_box)]
            g_step += 1
        if abs(nx - cur_x) > 1e-4 or abs(ny - cur_y) > 1e-4:
            kfs.append((ev_idx, nx, ny))
            cur_x, cur_y = nx, ny

    # Fast human saccade transition (~85 ms = ~2.5 frames @ 30 fps); constant rock-steady fixation between darts
    gx = np.zeros(n, dtype=np.float32)
    gy = np.zeros(n, dtype=np.float32)
    sac_frames = max(2, int(round(0.085 * fps)))
    for k in range(len(kfs)):
        i_ev, tx, ty = kfs[k]
        i_next = kfs[k + 1][0] if (k + 1) < len(kfs) else n
        px = kfs[k - 1][1] if k > 0 else tx
        py = kfs[k - 1][2] if k > 0 else ty
        tr_start = max(0, i_ev - sac_frames // 2)
        tr_end = min(i_next, tr_start + sac_frames)
        for idx in range(i_ev if k == 0 else tr_start, i_next):
            if k == 0 or idx >= tr_end:
                u = 1.0
            else:
                s = max(0.0, min(1.0, float(idx - tr_start) / float(max(1, tr_end - tr_start))))
                u = s * s * (3.0 - 2.0 * s)
            gx[idx] = px + (tx - px) * u
            gy[idx] = py + (ty - py) * u
    return gx, gy


class SpeechSyncTrack:
    """
    Unified frame-cached speech-to-animation track supporting:
      1. Vectorized acoustic formant + onset analysis (.wav / .mp3 / AudioAnalyzer)
      2. Rhubarb Lip Sync viseme cues (mouthCues JSON)
      3. Optional Whisper/transcript word timestamps & punctuation inflections
    """

    def __init__(
        self,
        audio_path: Optional[str] = None,
        lipsync_json: Optional[Union[str, Dict[str, Any], List[Any]]] = None,
        transcript_json: Optional[Union[str, Dict[str, Any], List[Any]]] = None,
        analyzer: Optional[AudioAnalyzer] = None,
        duration: Optional[float] = None,
        fps: int = 60,
        auto_discover: bool = True,
        seed: int = 42,
    ):
        """Initialize instance state and precompute smooth lip/gesture tracks."""
        self.fps = max(12, int(fps))
        self.audio_path = audio_path
        self.analyzer = analyzer
        self.seed = int(seed)

        if auto_discover and audio_path:
            stem = os.path.splitext(audio_path)[0]
            if lipsync_json is None:
                for cand in (f"{stem}.lipsync.json", f"{stem}_lipsync.json", f"{stem}.rhubarb.json", f"{stem}.json"):
                    if os.path.exists(cand):
                        lipsync_json = cand
                        break
            if transcript_json is None:
                audio_dir = os.path.dirname(audio_path)
                for cand in (
                    f"{stem}.words.json",
                    f"{stem}.whisper.json",
                    f"{stem}.transcript.json",
                    os.path.join(audio_dir, "narration_timeline.json"),
                ):
                    if os.path.exists(cand):
                        transcript_json = cand
                        break

        self.viseme_cues: List[VisemeCue] = _parse_viseme_cues(lipsync_json) if lipsync_json is not None else []
        self.word_cues: List[WordCue] = _parse_word_cues(transcript_json) if transcript_json is not None else []
        self.phrase_cues: List[PhraseCue] = _parse_phrase_cues(transcript_json, self.word_cues) if transcript_json is not None else []
        self.has_visemes = len(self.viseme_cues) > 0
        self.has_phrases = len(self.phrase_cues) > 0

        samples, sr = self._resolve_samples(audio_path, analyzer)
        inferred_dur = float(len(samples)) / float(sr) if len(samples) > 0 else 0.0
        vis_dur = self.viseme_cues[-1].end if self.viseme_cues else 0.0
        # Guard against stale .lipsync.json from an earlier WAV take silently desyncing mouth shapes
        if self.has_visemes and inferred_dur > 0.5 and abs(vis_dur - inferred_dur) > 0.35:
            print(
                f"[SpeechSyncTrack] WARNING: Ignoring stale lipsync JSON ({vis_dur:.2f}s vs audio {inferred_dur:.2f}s); "
                "regenerate .lipsync.json with Rhubarb phonetic mode."
            )
            self.viseme_cues = []
            self.has_visemes = False
            vis_dur = 0.0
        word_dur = self.word_cues[-1].end if self.word_cues else 0.0
        self.duration = float(duration) if duration is not None else max(1.0, inferred_dur, vis_dur, word_dur, getattr(analyzer, "duration_sec", 0.0) or 0.0)

        self._n_frames = max(2, int(math.ceil(self.duration * self.fps)) + 1)
        self._dt = 1.0 / float(self.fps)
        self._build_curves(samples, sr)

    @staticmethod
    def run_rhubarb(
        audio_path: str,
        output_json: Optional[str] = None,
        dialog_text: Optional[str] = None,
        recognizer: str = "pocketSphinx",
    ) -> "SpeechSyncTrack":
        """Runs the external Rhubarb CLI if installed and loads the resulting viseme JSON."""
        rhubarb_bin = _find_rhubarb_binary()
        if not rhubarb_bin:
            raise FileNotFoundError(
                "Rhubarb Lip Sync CLI ('rhubarb') was not found on PATH. "
                "Install it or construct SpeechSyncTrack(audio_path=...) to use built-in formant sync."
            )
        out_path = output_json or f"{os.path.splitext(audio_path)[0]}.lipsync.json"
        # PocketSphinx only knows English words; non-ASCII (Devanagari/Hinglish) must use phonetic recognition
        has_non_ascii = bool(dialog_text and any(ord(ch) > 127 for ch in dialog_text))
        rec_name = "phonetic" if ((not dialog_text or has_non_ascii) and recognizer == "pocketSphinx") else recognizer
        cmd = [rhubarb_bin, "-f", "json", "-r", rec_name, "-o", out_path, audio_path]
        if dialog_text and rec_name == "pocketSphinx":
            dialog_file = f"{os.path.splitext(out_path)[0]}.dialog.txt"
            with open(dialog_file, "w", encoding="utf-8") as fh:
                fh.write(dialog_text)
            cmd.extend(["-d", dialog_file])
        subprocess.run(cmd, check=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        return SpeechSyncTrack(audio_path=audio_path, lipsync_json=out_path)

    def _resolve_samples(
        self,
        audio_path: Optional[str],
        analyzer: Optional[AudioAnalyzer],
    ) -> Tuple[np.ndarray, int]:
        """Resolves mono float32 audio samples from AudioAnalyzer or audio_path."""
        if analyzer is not None and getattr(analyzer, "_loaded_file", False) and analyzer.samples is not None:
            return np.asarray(analyzer.samples, dtype=np.float32), int(analyzer.sample_rate)
        if audio_path:
            return _load_mono_pcm(audio_path)
        return np.zeros(0, dtype=np.float32), 16000

    def _extract_acoustic_features(self, samples: np.ndarray, sr: int) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Vectorized extraction of normalized RMS, vowel F1/F2 ratio, sibilance, and flux onset."""
        n = self._n_frames
        rms_arr = np.zeros(n, dtype=np.float32)
        f1_arr = np.zeros(n, dtype=np.float32)
        f2_arr = np.zeros(n, dtype=np.float32)
        sib_arr = np.zeros(n, dtype=np.float32)

        if len(samples) == 0:
            proc = getattr(self.analyzer, "_procedural", None) or ProceduralVoiceSignal(seed=self.seed)
            for i in range(n):
                t = i * self._dt
                r_val = float(proc.sample_rms(t))
                spec = proc.sample_spectrum(t, num_bands=16)
                rms_arr[i] = r_val
                f1_arr[i] = float(np.mean(spec[1:5]))
                f2_arr[i] = float(np.mean(spec[6:10]))
                sib_arr[i] = float(np.mean(spec[11:])) * 0.6
            return rms_arr, f1_arr, f2_arr, sib_arr

        fft_size = 1024 if sr >= 12000 else 512
        half = fft_size // 2
        hann = np.hanning(fft_size).astype(np.float32)
        freqs = np.fft.rfftfreq(fft_size, d=1.0 / float(sr))
        m_f1 = (freqs >= 240.0) & (freqs <= 1000.0)
        m_f2 = (freqs >= 1050.0) & (freqs <= 2600.0)
        m_sib = freqs >= 3000.0

        padded = np.pad(samples, (half, half), mode="constant")
        for i in range(n):
            center = int(round(i * self._dt * sr)) + half
            c0 = max(0, min(len(padded) - fft_size, center - half))
            seg = padded[c0:c0 + fft_size]
            rms_val = float(np.sqrt(np.mean(seg * seg)))
            rms_arr[i] = rms_val
            spec = np.abs(np.fft.rfft(seg * hann))
            f1_arr[i] = float(np.mean(spec[m_f1])) if np.any(m_f1) else rms_val
            f2_arr[i] = float(np.mean(spec[m_f2])) if np.any(m_f2) else rms_val * 0.5
            sib_arr[i] = float(np.mean(spec[m_sib])) if np.any(m_sib) else 0.0

        # Normalize relative to robust speech peak (98th percentile) with adaptive floor
        peak = max(1e-4, float(np.percentile(rms_arr, 98)) * 1.05)
        floor = float(np.percentile(rms_arr, 15))
        rms_norm = np.clip((rms_arr - floor * 0.85) / max(1e-4, peak - floor * 0.85), 0.0, 1.0)
        f1_norm = np.clip(f1_arr / max(1e-4, float(np.percentile(f1_arr, 97))), 0.0, 1.0)
        f2_norm = np.clip(f2_arr / max(1e-4, float(np.percentile(f2_arr, 97))), 0.0, 1.0)
        sib_norm = np.clip(sib_arr / max(1e-4, float(np.percentile(sib_arr, 97))), 0.0, 1.0)
        return rms_norm, f1_norm, f2_norm, sib_norm

    def _build_curves(self, samples: np.ndarray, sr: int) -> None:
        """Builds smoothed mouth, brow, blink, nod, and gesture tracks."""
        n = self._n_frames
        rms, f1, f2, sib = self._extract_acoustic_features(samples, sr)

        # Studio perceptual anticipation ("sound-to-light" + anatomical coarticulation):
        # Standard ~2-frame lip lead (~55-67 ms @ 30fps) per Richard Williams / Osipa / Pixar specs,
        # while eyebrows/head/gestures anticipate stressed words by ~3.5 frames (~115-120 ms).
        look_lip = min(n, max(1, int(round(0.065 * self.fps))))
        look_expr = min(n, max(1, int(round(0.115 * self.fps))))
        self._viseme_lead_sec = 0.055
        rms_la = np.concatenate([rms[look_lip:], np.zeros(look_lip, dtype=np.float32)])
        f1_la = np.concatenate([f1[look_lip:], np.zeros(look_lip, dtype=np.float32)])
        sib_la = np.concatenate([sib[look_lip:], np.zeros(look_lip, dtype=np.float32)])
        rms_expr = np.concatenate([rms[look_expr:], np.zeros(look_expr, dtype=np.float32)])

        raw_open = np.clip(0.58 * rms_la + 0.42 * f1_la - 0.14 * sib_la, 0.0, 1.0)
        raw_open = np.where(rms_la < 0.045, 0.0, np.clip((raw_open - 0.03) * 1.25, 0.0, 1.0))
        open_curve = _zero_phase_smooth(_attack_release_smooth(raw_open, attack=0.46, release=0.25), 1)

        ratio = f2 / np.maximum(0.08, f1)
        raw_width = np.clip(0.94 + 0.24 * f2 - 0.22 * (1.0 - np.clip(ratio, 0.0, 1.0)) + 0.10 * sib, 0.72, 1.28)
        width_curve = _zero_phase_smooth(_attack_release_smooth(raw_width, attack=0.45, release=0.25), 1)
        tuck_curve = _attack_release_smooth(np.clip((sib_la - f1_la * 0.65) * 1.1, 0.0, 0.65), attack=0.60, release=0.35)
        smile_curve = _zero_phase_smooth(np.clip(0.14 + 0.10 * _zero_phase_smooth(rms_expr, max(2, int(round(0.08 * self.fps)))), 0.12, 0.26), 2)
        self._viseme_per_frame: List[str] = ["X"] * n

        if self.has_visemes:
            # Fuse Rhubarb phonetic posture with 65ms-lookahead syllable acoustic energy
            # and 55ms viseme cue lead so articulators lead phonation cleanly.
            ac_raw = np.clip(0.64 * rms_la + 0.36 * f1_la - 0.10 * sib_la, 0.0, 1.0)
            ac_env = np.power(ac_raw, 0.72)
            sil_gate = np.clip((np.maximum(rms, rms_la) - 0.025) / 0.085, 0.0, 1.0)

            v_open = np.zeros(n, dtype=np.float32)
            v_width = np.ones(n, dtype=np.float32)
            v_tuck = np.zeros(n, dtype=np.float32)
            v_smile = np.zeros(n, dtype=np.float32)
            for cue in self.viseme_cues:
                # Richard Williams' consonant rule: steal ~14 ms prior to M/B/P ('A') seals so rapid plosives close crisply
                pad_pre = 0.014 if cue.value == "A" else 0.0
                i0 = max(0, int(math.floor((cue.start - self._viseme_lead_sec - pad_pre) * self.fps)))
                i1 = min(n, int(math.ceil((cue.end - self._viseme_lead_sec) * self.fps)))
                op_v, wf_v, tk_v, sm_v = RHUBARB_VISEME_MAP.get(cue.value, RHUBARB_VISEME_MAP["X"])
                lo_op, hi_op = _VISEME_OPEN_BOUNDS.get(cue.value, (0.0, op_v))
                for idx in range(i0, i1):
                    if hi_op <= 1e-4:
                        v_open[idx] = 0.0
                    else:
                        dyn_op = lo_op + (hi_op - lo_op) * float(ac_env[idx])
                        v_open[idx] = dyn_op * (0.05 + 0.95 * float(sil_gate[idx]))
                    v_width[idx] = wf_v
                    v_tuck[idx] = tk_v
                    v_smile[idx] = sm_v
                    self._viseme_per_frame[idx] = cue.value
            hw_vis = max(1, int(round(0.020 * self.fps)))
            # Jason Osipa dialogue curve: crisp vowel pop-open with 2-frame velocity cap (~0.38/frame @ 30fps)
            open_curve = _zero_phase_smooth(_attack_release_smooth(v_open, attack=0.88, release=0.44), hw_vis)
            max_up = 11.5 / float(self.fps)
            max_dn = 14.0 / float(self.fps)
            for idx in range(1, n):
                d = float(open_curve[idx] - open_curve[idx - 1])
                if d > max_up:
                    open_curve[idx] = open_curve[idx - 1] + max_up
                elif d < -max_dn:
                    open_curve[idx] = open_curve[idx - 1] - max_dn
            width_curve = _zero_phase_smooth(_attack_release_smooth(v_width, attack=0.65, release=0.45), max(1, int(round(0.028 * self.fps))))
            tuck_curve = _zero_phase_smooth(_attack_release_smooth(v_tuck, attack=0.72, release=0.48), hw_vis)
            smile_curve = _zero_phase_smooth(
                np.clip(0.18 + 0.45 * _attack_release_smooth(v_smile, attack=0.25, release=0.14), 0.10, 0.30),
                max(3, int(round(0.09 * self.fps))),
            )

        # Anticipated onset/stress peaks (~115 ms ahead + zero-phase smoothing) so brows, head, and arms anticipate words
        diff_rms = np.maximum(0.0, np.diff(rms_expr, prepend=rms_expr[0]))
        stress_raw = np.clip(diff_rms * 4.2 + np.maximum(0.0, rms_expr - 0.35) * 0.85, 0.0, 1.0)
        stress_curve = _zero_phase_smooth(_attack_release_smooth(stress_raw, attack=0.88, release=0.20), max(2, int(round(0.04 * self.fps))))
        gesture_curve = _zero_phase_smooth(np.clip(rms_expr * 1.15, 0.0, 1.0), max(3, int(round(0.11 * self.fps))))

        # Punctuation emphasis from transcript cues (? -> brow lift, ! -> energetic nod),
        # anticipates interrogative climax slightly and drops cleanly right after sentence end
        punct_lift = np.zeros(n, dtype=np.float32)
        for wc in self.word_cues:
            if wc.text.endswith("?"):
                i0 = max(0, int(math.floor(max(0.0, wc.start - 0.50) * self.fps)))
                i1 = min(n, int(math.ceil((wc.end + 0.05) * self.fps)))
                if i1 > i0:
                    span_q = max(2, i1 - i0)
                    for j in range(i0, i1):
                        u = float(j - i0) / float(span_q - 1)
                        # Rises smoothly into the question word and drops right at wc.end
                        env = math.sin(u * math.pi) ** 0.75
                        punct_lift[j] = max(punct_lift[j], 0.58 * env)
            elif wc.text.endswith("!"):
                i0 = max(0, int(math.floor(max(0.0, wc.start - 0.14) * self.fps)))
                i1 = min(n, int(math.ceil((wc.end + 0.08) * self.fps)))
                if i1 > i0:
                    span_e = max(2, i1 - i0)
                    for j in range(i0, i1):
                        u = float(j - i0) / float(span_e - 1)
                        punct_lift[j] = max(punct_lift[j], 0.42 * (math.sin(u * math.pi) ** 0.8))
        punct_lift = _zero_phase_smooth(punct_lift, max(2, int(round(0.05 * self.fps))))

        # Gate brow emphasis down during sentence pauses and right after sentence-ending punctuation
        brow_env = _attack_release_smooth(rms_expr, attack=0.22, release=0.06)
        brow_gate = _zero_phase_smooth(np.clip((brow_env - 0.04) / 0.14, 0.0, 1.0), max(3, int(round(0.14 * self.fps))))
        for wc in self.word_cues:
            if wc.text.endswith(_SENTENCE_END_CHARS):
                i_end = min(n, int(math.ceil((wc.end + 0.04) * self.fps)))
                i_drop = min(n, i_end + max(3, int(round(0.16 * self.fps))))
                for j in range(i_end, i_drop):
                    u = float(j - i_end) / float(max(1, i_drop - i_end))
                    brow_gate[j] *= (1.0 - 0.75 * math.sin(u * math.pi * 0.5))

        # Calm studio blinks (~10-13/min): asymmetric fast close -> 1-frame cushion -> slow eased open
        blink_curve = np.zeros(n, dtype=np.float32)
        last_blink = -3.0
        silence_run = 0
        pause_thresh = max(1, int(round(0.34 * self.fps)))
        dur_b = max(8, int(round(0.26 * self.fps)))
        for i in range(n):
            t = i * self._dt
            is_silent = open_curve[i] < 0.04 and rms[i] < 0.06
            silence_run = silence_run + 1 if is_silent else 0
            if ((silence_run == pause_thresh and (t - last_blink) > 4.1) or ((t - last_blink) > 5.8 and open_curve[i] < 0.28)):
                last_blink = t
                for j in range(dur_b):
                    if i + j < n:
                        u = (j + 0.5) / float(dur_b)
                        if u < 0.40:
                            s_b = u / 0.40
                            b_val = s_b * s_b * (3.0 - 2.0 * s_b)
                        elif u < 0.48:
                            b_val = 1.0
                        else:
                            s_b = (u - 0.48) / 0.52
                            b_val = 1.0 - (s_b * s_b * (3.0 - 2.0 * s_b))
                        blink_curve[i + j] = max(blink_curve[i + j], float(b_val))

        self._open = open_curve
        self._width = width_curve
        self._tuck = tuck_curve
        self._smile = smile_curve
        self._stress = stress_curve
        self._gesture = gesture_curve
        self._brow = _zero_phase_smooth(
            np.clip(stress_curve * 0.36 * brow_gate + punct_lift - 0.045 * blink_curve, 0.0, 1.0),
            max(2, int(round(0.06 * self.fps))),
        )
        self._blink = blink_curve

        (
            self._pitch_nod, self._head_pitch, self._yaw_sway,
            self._torso_yaw, self._brow_asym, self._breath, self._hair_lag,
        ) = _build_head_and_torso_choreography(
            rms_expr, stress_curve, open_curve, self.fps, seed=self.seed,
            word_cues=self.word_cues, phrase_cues=self.phrase_cues,
        )

        (
            self._sh_L, self._el_L, self._wr_L,
            self._sh_R, self._el_R, self._wr_R,
            self._open_L, self._open_R,
        ) = _build_gesture_choreography(
            rms_expr, stress_curve, self.fps, seed=self.seed,
            word_cues=self.word_cues, phrase_cues=self.phrase_cues,
        )
        self._gaze_x, self._gaze_y = _build_gaze_saccades(blink_curve, rms_expr, stress_curve, self.fps, seed=self.seed)
        self._build_expression_curves()
        self._cue_starts: List[float] = [c.start for c in self.viseme_cues]

    def _build_expression_curves(self) -> None:
        """
        Builds smooth, phrase-synced facial expression curves from ``self.phrase_cues``
        so expressions anticipate each clause cleanly and return to warm neutral right
        at sentence boundaries and silence gaps.
        """
        n = self._n_frames
        base_w = (0.44, 0.56, 0.0, 0.0, 0.0)
        base_smile = 0.16
        arr_n = np.full(n, base_w[0], dtype=np.float32)
        arr_h = np.full(n, base_w[1], dtype=np.float32)
        arr_t = np.full(n, base_w[2], dtype=np.float32)
        arr_s = np.full(n, base_w[3], dtype=np.float32)
        arr_d = np.full(n, base_w[4], dtype=np.float32)
        arr_sm = np.full(n, base_smile, dtype=np.float32)

        if self.phrase_cues:
            lead_f = int(round(0.14 * self.fps))
            tail_f = int(round(0.06 * self.fps))
            for pc in self.phrase_cues:
                (wn, wh, wt, ws, wd), sm = _classify_clause_expression(pc.text)
                i0 = max(0, int(math.floor(pc.start * self.fps)) - lead_f)
                i1 = min(n, int(math.ceil(pc.end * self.fps)) + tail_f)
                if i1 <= i0:
                    continue
                arr_n[i0:i1] = wn
                arr_h[i0:i1] = wh
                arr_t[i0:i1] = wt
                arr_s[i0:i1] = ws
                arr_d[i0:i1] = wd
                arr_sm[i0:i1] = sm

            hw_expr = max(3, int(round(0.16 * self.fps)))
            arr_n = _zero_phase_smooth(arr_n, hw_expr)
            arr_h = _zero_phase_smooth(arr_h, hw_expr)
            arr_t = _zero_phase_smooth(arr_t, hw_expr)
            arr_s = _zero_phase_smooth(arr_s, hw_expr)
            arr_d = _zero_phase_smooth(arr_d, hw_expr)
            arr_sm = _zero_phase_smooth(arr_sm, hw_expr)

            tot = np.maximum(1e-4, arr_n + arr_h + arr_t + arr_s + arr_d)
            arr_n /= tot
            arr_h /= tot
            arr_t /= tot
            arr_s /= tot
            arr_d /= tot

        self._expr_neutral = arr_n
        self._expr_happy = arr_h
        self._expr_thinking = arr_t
        self._expr_surprised = arr_s
        self._expr_sad = arr_d
        self._expr_smile_bias = arr_sm

    def sample_expression(self, time_sec: float) -> Dict[str, Any]:
        """
        Returns smoothed phrase-driven ``{"weights": Dict[Expression, float], "smile_bias": float}``
        at ``time_sec`` for ``PuppetCharacter.set_continuous_expression(...)``.
        """
        from engine.characters.types import Expression

        t = max(0.0, min(self.duration, float(time_sec)))
        f_idx = min(float(self._n_frames - 1), t * self.fps)
        i0 = int(math.floor(f_idx))
        i1 = min(self._n_frames - 1, i0 + 1)
        frac = f_idx - i0

        def _lerp_e(arr: np.ndarray) -> float:
            return float(arr[i0] * (1.0 - frac) + arr[i1] * frac)

        return {
            "weights": {
                Expression.NEUTRAL: _lerp_e(self._expr_neutral),
                Expression.HAPPY: _lerp_e(self._expr_happy),
                Expression.THINKING: _lerp_e(self._expr_thinking),
                Expression.SURPRISED: _lerp_e(self._expr_surprised),
                Expression.SAD: _lerp_e(self._expr_sad),
            },
            "smile_bias": _lerp_e(self._expr_smile_bias),
        }

    def _sample_viseme_blend(self, t: float) -> Tuple[str, str, float]:
        """Returns smoothed ``(viseme_from, viseme_to, blend_weight)`` at ``t`` with studio anticipation lead."""
        if not self.viseme_cues:
            return "X", "X", 0.0
        t = min(self.duration, max(0.0, float(t) + float(getattr(self, "_viseme_lead_sec", 0.055))))
        idx = bisect_right(self._cue_starts, t) - 1
        if idx < 0:
            return "X", "X", 0.0
        cue = self.viseme_cues[idx]
        if t > cue.end:
            return "X", "X", 0.0
        cur_v = cue.value
        span = max(1e-4, cue.end - cue.start)
        half_tr = min(0.032, span * 0.42)
        if half_tr <= 1e-4:
            return cur_v, cur_v, 0.0
        if idx > 0 and (t - cue.start) < half_tr:
            prev_c = self.viseme_cues[idx - 1]
            if (cue.start - prev_c.end) <= 0.05:
                prev_half = min(0.032, max(1e-4, prev_c.end - prev_c.start) * 0.42)
                tr = half_tr + prev_half
                x = max(0.0, min(1.0, (t - (cue.start - prev_half)) / max(1e-4, tr)))
                return prev_c.value, cur_v, x * x * (3.0 - 2.0 * x)
        if (idx + 1) < len(self.viseme_cues) and (cue.end - t) < half_tr:
            next_c = self.viseme_cues[idx + 1]
            if (next_c.start - cue.end) <= 0.05:
                next_half = min(0.032, max(1e-4, next_c.end - next_c.start) * 0.42)
                tr = half_tr + next_half
                x = max(0.0, min(1.0, (t - (cue.end - half_tr)) / max(1e-4, tr)))
                return cur_v, next_c.value, x * x * (3.0 - 2.0 * x)
        return cur_v, cur_v, 0.0

    def sample(self, time_sec: float) -> SpeechSample:
        """Statelessly samples interpolated lip, jaw, blink, and gesture channels at ``time_sec``."""
        t = max(0.0, min(self.duration, float(time_sec)))
        f_idx = min(float(self._n_frames - 1), t * self.fps)
        i0 = int(math.floor(f_idx))
        i1 = min(self._n_frames - 1, i0 + 1)
        frac = f_idx - i0

        def _lerp(arr: np.ndarray) -> float:
            return float(arr[i0] * (1.0 - frac) + arr[i1] * frac)

        op = _lerp(self._open)
        stress = _lerp(self._stress)
        gest = _lerp(self._gesture)
        speaking = (op > 0.04) or (gest > 0.08)

        nod = _lerp(self._pitch_nod)
        yaw_sway = _lerp(self._yaw_sway) if hasattr(self, "_yaw_sway") else math.sin(t * 0.92 + self.seed * 0.1) * (0.12 * (0.35 + 0.65 * gest))
        v_from, v_to, v_blend = self._sample_viseme_blend(t)

        return SpeechSample(
            openness=op,
            width=_lerp(self._width),
            smile=_lerp(self._smile),
            lip_tuck=_lerp(self._tuck),
            jaw_drop=op * 0.85,
            stress=stress,
            gesture_energy=gest,
            speaking=speaking,
            pitch_nod=nod,
            yaw_sway=yaw_sway,
            brow_lift=_lerp(self._brow),
            blink=_lerp(self._blink),
            gaze_x=_lerp(self._gaze_x),
            gaze_y=_lerp(self._gaze_y),
            viseme=self._viseme_per_frame[i0],
            viseme_from=v_from,
            viseme_to=v_to,
            viseme_blend=v_blend,
            sh_L_off=_lerp(self._sh_L),
            el_L_off=_lerp(self._el_L),
            wr_L_ext=_lerp(self._wr_L),
            sh_R_off=_lerp(self._sh_R),
            el_R_off=_lerp(self._el_R),
            wr_R_ext=_lerp(self._wr_R),
            hand_L_open=bool(_lerp(self._open_L) >= 0.5),
            hand_R_open=bool(_lerp(self._open_R) >= 0.5),
            hand_L_open_amt=float(_lerp(self._open_L)),
            hand_R_open_amt=float(_lerp(self._open_R)),
            head_pitch=_lerp(self._head_pitch),
            torso_yaw=_lerp(self._torso_yaw),
            breath=_lerp(self._breath),
            brow_asym=_lerp(self._brow_asym),
            hair_lag=_lerp(self._hair_lag),
        )
