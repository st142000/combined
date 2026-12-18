"""
scripts/generate_voice.py
Phase 0 — Studio Voice & Gemini-Native Narration Generator (Google GenAI / Vertex ADC).

Reads a project's `narration.txt` / `script.txt` (or legacy `narration.ssml` with automatic
XML-to-Gemini conversion), resolves client voice defaults from `clients/<client>/_brand/voice.json`,
separates spoken phonetic cues from the clean display transcript (`audio/transcript.txt`),
synthesizes cohesive takes via `google.genai` (`gemini-3.8-flash-tts`), resamples cleanly
via `soxr` to 48 kHz WAV ready for Phase 1 `ingest_client_narration(..., clean_preset="tts_studio")`,
runs multimodal Gemini audio-listening QA + local Whisper ASR pronunciation & pacing QA,
and ranks multi-take candidates accordingly.

Usage:
  python scripts/generate_voice.py clients/flavia/shorts/short_1/narration.txt --takes 2
  python scripts/generate_voice.py clients/gridnum/videos/demo/script.txt -o narration.wav
  python scripts/generate_voice.py narration.txt --dry-run --write-transcript audio/transcript.txt
"""

from __future__ import annotations

import argparse
import difflib
import io
import json
import os
import re
import sys
import unicodedata
import xml.etree.ElementTree as ET
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import soundfile as sf
import soxr
from google import genai
from google.genai import types

DEFAULT_PROJECT_ID = os.environ.get("GOOGLE_CLOUD_PROJECT", "be-channel")
DEFAULT_LOCATION = os.environ.get("GOOGLE_CLOUD_LOCATION", "global")
DEFAULT_MODEL = "gemini-3.8-flash-tts"
DEFAULT_AUDIO_QA_MODEL = "gemini-3.8-flash"
_AUDIO_QA_FALLBACK_MODELS = ("gemini-3.8-flash", "gemini-3-flash-preview")
DEFAULT_VOICE = "Fenrir"
DEFAULT_LANGUAGE = "en-US"
DEFAULT_SAMPLE_RATE = 48000
MAX_COHESIVE_CHARS = 3800
STUDIO_AIR_FLOOR_DB = 0.0  # Disabled: keep pure digital silence between beats so pauses never add hiss

DEFAULT_STYLE_PROMPTS: Dict[str, str] = {
    "short": (
        "Studio-mic vertical Short host: crisp, confident, energetic yet grounded, "
        "punchy hook, tight natural transitions, and clear articulation."
    ),
    "explainer": (
        "Studio-mic documentary narrator: warm, authoritative, unhurried educational "
        "cadence, deliberate pauses after key concepts, subtle rising curiosity on questions, and crisp phrasing."
    ),
}

DEFAULT_MOOD_PROMPTS: Dict[str, str] = {
    "hook": "High-intrigue opening hook: lean in slightly, crisp articulation, confident curiosity that pulls the viewer immediately.",
    "story": "Warm conversational storytelling: relaxed narrative flow, grounded presence, natural phrasing.",
    "concept": "Clear unhurried teacher: steady, measured pace around 135 WPM, crisp enunciation on technical terms, brief breathing space after each new idea.",
    "emphasis": "Deliberate rule or contrast reveal: slow down slightly by 10-15%, weight the key terms clearly, and let the conclusion land.",
    "payoff": "Insightful Aha payoff: warm rising energy connecting the idea to the bigger picture, memorable closing cadence.",
    "outro": "Resonant closing thesis: slow down noticeably to ~120-132 WPM, warm deep authority, deliberate gravitas and clean finality on the final clause.",
}

DEFAULT_TARGET_WPM: Dict[str, Tuple[int, int]] = {
    "short": (155, 190),
    "explainer": (128, 152),
}

DEFAULT_BEAT_PAUSE_S: Dict[str, float] = {
    "short": 0.14,
    "explainer": 0.75,
}

GEMINI_INLINE_TAGS = (
    "short pause",
    "long pause",
    "sigh",
    "chuckle",
    "gasp",
    "breath",
    "laugh",
    "whisper",
)

_GEMINI_TAG_CANON = {tag: f"<{tag}>" for tag in GEMINI_INLINE_TAGS}
_INLINE_TAG_RE = re.compile(
    r"[\[<]\s*(" + "|".join(re.escape(t) for t in GEMINI_INLINE_TAGS) + r")\s*[\]>]",
    re.IGNORECASE,
)
_INLINE_PRONOUNCE_RE = re.compile(r"\{\{\s*([^}=]+?)\s*=>\s*([^}]+?)\s*\}\}")
_SECTION_DIRECTIVE_RE = re.compile(
    r"^\s*(?:#{1,3}\s*STYLE\s*:|\[STYLE\s*:)\s*(.+?)\s*\]?\s*$",
    re.IGNORECASE,
)
_MOOD_DIRECTIVE_RE = re.compile(
    r"^\s*(?:#{1,3}\s*MOOD\s*:|\[MOOD\s*:)\s*(.+?)\s*\]?\s*$",
    re.IGNORECASE,
)
_PAUSE_DIRECTIVE_RE = re.compile(
    r"^\s*(?:#{1,3}\s*PAUSE\s*:|\[PAUSE\s*:)\s*(.+?)\s*\]?\s*$",
    re.IGNORECASE,
)
_BEAT_HEADER_RE = re.compile(r"^\s*#{1,3}\s*(?:BEAT|SUB-?SCENE)\b(.*)$", re.IGNORECASE)
_SECTION_HEADER_RE = re.compile(r"^\s*#{1,3}\s*(?:SCENE|SECTION)\b.*$", re.IGNORECASE)
_BREAK_RE = re.compile(r"^\s*([0-9]+(?:\.[0-9]+)?)\s*(ms|s)?\s*$", re.IGNORECASE)
_RATE_RE = re.compile(r"rate\s*=\s*(\d+)", re.IGNORECASE)
_FORBIDDEN_SPOKEN_LITERALS = ("short pause", "long pause", "speak tag", "break time")


@dataclass
class SpeechSegment:
    """Single cohesive synthesis chunk with turn-level style and optional speaker."""

    text: str
    style: str
    speaker: Optional[str] = None
    pause_after_s: float = 0.0
    label: str = ""


@dataclass
class ClientVoiceProfile:
    """Resolved per-client voice configuration loaded from `_brand/voice.json`."""

    voice_name: str = DEFAULT_VOICE
    language_code: str = DEFAULT_LANGUAGE
    style_prompts: Dict[str, str] = field(default_factory=lambda: dict(DEFAULT_STYLE_PROMPTS))
    mood_prompts: Dict[str, str] = field(default_factory=lambda: dict(DEFAULT_MOOD_PROMPTS))
    pronunciation_glossary: Dict[str, str] = field(default_factory=dict)
    target_wpm: Dict[str, Tuple[int, int]] = field(default_factory=lambda: dict(DEFAULT_TARGET_WPM))
    profile_path: str = ""


@dataclass
class TakeAuditReport:
    """Acoustic, ASR, and multimodal Gemini listening QA metrics for one narration take."""

    take_index: int
    duration_s: float
    rms_db: float
    peak_db: float
    clipped_samples: int
    wpm: float
    wpm_in_range: bool
    max_internal_gap_s: float
    asr_backend: str
    word_accuracy: Optional[float]
    target_wpm_mid: float = 140.0
    gap_limit_s: float = 2.8
    transcribed_preview: str = ""
    mismatched_words: List[str] = field(default_factory=list)
    tag_glitches: List[str] = field(default_factory=list)
    beat_metrics: List[str] = field(default_factory=list)
    audio_qa_model: str = "skipped"
    audio_qa_verdict: str = "SKIPPED"
    audio_pronunciation_score: Optional[int] = None
    audio_quality_score: Optional[int] = None
    audio_critical_errors: List[str] = field(default_factory=list)
    audio_warnings: List[str] = field(default_factory=list)
    audio_quality_issues: List[str] = field(default_factory=list)
    audio_pacing_notes: str = ""
    audio_qa_summary: str = ""

    @property
    def score_key(self) -> Tuple[int, int, int, float, int, float, float]:
        """
        Lower is better:
        1) zero tag glitches / hangs / clipping / listening FAIL
        2) zero critical pronunciation or omission errors heard by Gemini QA
        3) listening verdict rank (PASS < WARN < FAIL)
        4) combined listening pronunciation+quality penalty & minor warnings
        5) WPM in range & closeness to midpoint
        6) Whisper ASR diff as tiebreaker
        """
        acc_err = 1.0 - float(self.word_accuracy if self.word_accuracy is not None else 0.95)
        gap_penalty = 1 if self.max_internal_gap_s > self.gap_limit_s else 0
        fail_flag = 1 if self.audio_qa_verdict == "FAIL" else 0
        verdict_rank = {"PASS": 0, "SKIPPED": 0, "UNAVAILABLE": 0, "WARN": 1, "FAIL": 2}.get(
            self.audio_qa_verdict, 1
        )
        if self.audio_pronunciation_score is not None and self.audio_quality_score is not None:
            listen_err = (20 - (self.audio_pronunciation_score + self.audio_quality_score)) * 0.05
        else:
            listen_err = 0.0
        listen_err += 0.04 * (len(self.audio_warnings) + len(self.audio_quality_issues))
        wpm_out = 0 if self.wpm_in_range else 1
        wpm_dist = round(abs(self.wpm - self.target_wpm_mid) / max(1.0, self.target_wpm_mid), 4)
        return (
            len(self.tag_glitches) + gap_penalty + int(self.clipped_samples > 0) + fail_flag,
            len(self.audio_critical_errors),
            verdict_rank,
            round(listen_err, 3),
            wpm_out,
            wpm_dist,
            round(acc_err, 4),
        )


def infer_format_kind(path_hint: Optional[str], explicit_format: Optional[str] = None) -> str:
    """Infers `'short'` vs `'explainer'` from explicit override or workspace path."""
    if explicit_format in ("short", "explainer"):
        return explicit_format
    if path_hint:
        norm = str(path_hint).replace("\\", "/").lower()
        if "/shorts/" in norm or norm.startswith("shorts/") or "short_" in Path(norm).name:
            return "short"
    return "explainer"


def resolve_client_voice_profile(hint_path: Optional[str]) -> ClientVoiceProfile:
    """Searches upward from `hint_path` for `_brand/voice.json` (stopping at `clients/`)."""
    profile = ClientVoiceProfile()
    if not hint_path:
        return profile
    cur = Path(hint_path).resolve()
    if cur.is_file():
        cur = cur.parent
    for parent in [cur, *cur.parents]:
        cand = parent / "_brand" / "voice.json"
        if cand.exists():
            raw = json.loads(cand.read_text(encoding="utf-8"))
            styles = dict(DEFAULT_STYLE_PROMPTS)
            styles.update({str(k).lower(): str(v) for k, v in (raw.get("style_prompts") or {}).items()})
            moods = dict(DEFAULT_MOOD_PROMPTS)
            moods.update({str(k).lower(): str(v) for k, v in (raw.get("mood_prompts") or {}).items()})
            wpm_map = dict(DEFAULT_TARGET_WPM)
            for k, v in (raw.get("target_wpm") or {}).items():
                if isinstance(v, (list, tuple)) and len(v) == 2:
                    wpm_map[str(k).lower()] = (int(v[0]), int(v[1]))
            glossary = {
                str(k): str(v)
                for k, v in (raw.get("pronunciation_glossary") or {}).items()
                if str(k).strip() and str(v).strip()
            }
            return ClientVoiceProfile(
                voice_name=str(raw.get("voice") or raw.get("voice_name") or DEFAULT_VOICE),
                language_code=str(raw.get("language_code") or DEFAULT_LANGUAGE),
                style_prompts=styles,
                mood_prompts=moods,
                pronunciation_glossary=glossary,
                target_wpm=wpm_map,
                profile_path=str(cand),
            )
        if parent.name == "clients":
            break
    return profile


def _parse_break_seconds(raw_time: Optional[str], raw_strength: Optional[str]) -> float:
    """Converts legacy SSML `<break time="..." strength="..."/>` attributes into seconds."""
    if raw_time:
        m = _BREAK_RE.match(raw_time)
        if m:
            val = float(m.group(1))
            unit = (m.group(2) or "s").lower()
            return max(0.0, min(5.0, val / 1000.0 if unit == "ms" else val))
    strength_map = {
        "none": 0.0,
        "x-weak": 0.12,
        "weak": 0.22,
        "medium": 0.40,
        "strong": 0.70,
        "x-strong": 1.05,
    }
    return strength_map.get(str(raw_strength or "medium").lower(), 0.35)


def _convert_legacy_ssml_to_gemini(
    xml_text: str,
    *,
    base_style: str,
) -> Tuple[str, str, List[str]]:
    """
    Converts legacy Chirp/W3C SSML markup into Gemini-native plain text + inline pause tags,
    stripping `<speak>`/`<phoneme>`/`<say-as>`/`<prosody>` XML so raw tags are never spoken.
    """
    stripped = xml_text.strip()
    if not stripped.startswith("<speak"):
        stripped = f"<speak>{stripped}</speak>"
    try:
        root = ET.fromstring(stripped)
    except ET.ParseError as exc:
        raise ValueError(f"Invalid SSML XML syntax: {exc}") from exc

    tokens: List[str] = []
    style_notes: List[str] = []
    warnings: List[str] = [
        "Legacy XML SSML detected; auto-converted to Gemini-native inline tags "
        "(use plain narration.txt + <short pause>/<long pause> + style prompt instead)."
    ]

    def _walk(node: ET.Element) -> None:
        tag = node.tag.split("}")[-1].lower()
        if tag == "break":
            br_s = _parse_break_seconds(node.attrib.get("time"), node.attrib.get("strength"))
            if br_s >= 0.55:
                tokens.append(" <long pause> ")
            elif br_s >= 0.12:
                tokens.append(" <short pause> ")
        elif tag == "sub" and node.attrib.get("alias"):
            display_txt = "".join(node.itertext()).strip()
            alias = node.attrib["alias"].strip()
            tokens.append(f"{{{{{display_txt}=>{alias}}}}}" if display_txt else alias)
        elif tag == "phoneme":
            word = "".join(node.itertext()).strip()
            if word:
                tokens.append(word)
                warnings.append(
                    f"Stripped IPA <phoneme> on {word!r}; add spoken respelling via "
                    f"{{{{{word}=>respelling}}}} or _brand/voice.json pronunciation_glossary."
                )
        else:
            if tag == "emphasis":
                lvl = node.attrib.get("level", "moderate")
                style_notes.append(f"{lvl} emphasis")
            elif tag == "prosody":
                parts = [f"{k}={v}" for k, v in node.attrib.items() if k in ("rate", "pitch")]
                if parts:
                    style_notes.append(", ".join(parts))
            if node.text:
                tokens.append(node.text)
            for child in node:
                _walk(child)
        if node.tail:
            tokens.append(node.tail)

    _walk(root)
    converted = re.sub(r"[ \t]+", " ", "".join(tokens)).strip()
    eff_style = base_style
    if style_notes:
        eff_style = f"{base_style} ({'; '.join(dict.fromkeys(style_notes))})"
    return converted, eff_style, warnings


def _normalize_gemini_tags(text: str) -> str:
    """Normalizes `[short pause]` or `<short pause>` variants to canonical `<tag>` form."""
    return _INLINE_TAG_RE.sub(
        lambda m: _GEMINI_TAG_CANON[m.group(1).lower()],
        text,
    )


def _apply_glossary(text: str, glossary: Dict[str, str]) -> str:
    """Replaces canonical terms with spoken phonetic respellings using word boundaries."""
    out = text
    for term in sorted(glossary, key=len, reverse=True):
        spoken = glossary[term]
        pattern = re.compile(r"(?<!\w)" + re.escape(term) + r"(?!\w)")
        out = pattern.sub(spoken, out)
    return out


def _to_display_text(text: str) -> str:
    """Produces clean, tag-free display transcript preserving canonical `{{display=>spoken}}`."""
    cleaned = _INLINE_PRONOUNCE_RE.sub(lambda m: m.group(1).strip(), text)
    cleaned = _INLINE_TAG_RE.sub(" ", cleaned)
    cleaned = re.sub(r"[ \t]+", " ", cleaned)
    cleaned = re.sub(r"\n{3,}", "\n\n", cleaned)
    return cleaned.strip()


def _to_spoken_text(text: str, glossary: Dict[str, str]) -> str:
    """Produces Gemini-native spoken text with respellings and canonical inline tags."""
    out = _INLINE_PRONOUNCE_RE.sub(lambda m: m.group(2).strip(), text)
    out = _normalize_gemini_tags(out)
    if glossary:
        out = _apply_glossary(out, glossary)
    out = re.sub(r"[ \t]+", " ", out)
    return out.strip()


def _parse_pause_directive_seconds(raw_val: str) -> Optional[float]:
    """Parses `# PAUSE: 1.2s` or `# PAUSE: 900ms` directives into bounded seconds."""
    m = _BREAK_RE.match(str(raw_val or "").strip())
    if not m:
        return None
    val = float(m.group(1))
    unit = (m.group(2) or "s").lower()
    sec = val / 1000.0 if unit == "ms" else val
    return round(max(0.05, min(4.0, sec)), 3)


def _resolve_mood_directive(
    raw_mood: str,
    *,
    base_style: str,
    mood_prompts: Dict[str, str],
) -> Tuple[str, Optional[str]]:
    """Resolves `# MOOD: <key>` (with optional `— note`) against `_brand/voice.json` presets."""
    parts = re.split(r"\s*[—|]\s*", raw_mood.strip(), maxsplit=1)
    key = parts[0].strip().lower()
    extra = parts[1].strip() if len(parts) > 1 else ""
    if key in mood_prompts:
        desc = mood_prompts[key]
        if extra:
            desc = f"{desc} ({extra})"
        return f"{base_style} — {desc}" if base_style else desc, None
    return (
        f"{base_style} — {raw_mood.strip()}" if base_style else raw_mood.strip(),
        f"Unknown # MOOD key {key!r}; used raw mood text as style directive.",
    )


def _split_long_block(
    text: str,
    style: str,
    max_chars: int,
    *,
    pause_after_s: float = 0.0,
    label: str = "",
) -> List[SpeechSegment]:
    """Splits overly long plain blocks at paragraph/sentence boundaries without breaking flow."""
    if len(text) <= max_chars:
        return [SpeechSegment(text=text, style=style, pause_after_s=pause_after_s, label=label)]
    paragraphs = [p.strip() for p in re.split(r"\n\s*\n", text) if p.strip()]
    units: List[str] = []
    for p in paragraphs:
        if len(p) <= max_chars:
            units.append(p)
        else:
            units.extend(s.strip() for s in re.split(r"(?<=[.!?।])\s+", p) if s.strip())

    chunks: List[SpeechSegment] = []
    cur: List[str] = []
    cur_len = 0
    for u in units:
        if cur and (cur_len + len(u) + 2 > max_chars):
            part_label = f"{label}#{len(chunks) + 1}" if label else ""
            chunks.append(
                SpeechSegment(text="\n\n".join(cur), style=style, pause_after_s=0.18, label=part_label)
            )
            cur, cur_len = [], 0
        cur.append(u)
        cur_len += len(u) + 2
    if cur:
        part_label = f"{label}#{len(chunks) + 1}" if (label and chunks) else label
        chunks.append(
            SpeechSegment(
                text="\n\n".join(cur),
                style=style,
                pause_after_s=pause_after_s,
                label=part_label,
            )
        )
    return chunks


def _extract_scene_section(raw_text: str, scene_num: int) -> str:
    """Extracts only the `# SCENE <scene_num>` section (and its inner `# STYLE:` directives) from a script."""
    pattern = re.compile(r"(?im)^\s*#{1,3}\s*SCENE\s+(\d+)\b.*$")
    matches = list(pattern.finditer(raw_text))
    if not matches:
        raise ValueError(f"No '# SCENE <N>' headers found; cannot select --scene {scene_num}.")
    for idx, m in enumerate(matches):
        if int(m.group(1)) == int(scene_num):
            start = m.end()
            end = matches[idx + 1].start() if idx + 1 < len(matches) else len(raw_text)
            body = raw_text[start:end].strip()
            if not body:
                raise ValueError(f"'# SCENE {scene_num}' is empty.")
            return body
    available = [int(m.group(1)) for m in matches]
    raise ValueError(f"Scene {scene_num} not found. Available scenes: {available}")


def prepare_narration_script(
    input_text: str,
    *,
    base_style: str,
    glossary: Optional[Dict[str, str]] = None,
    mood_prompts: Optional[Dict[str, str]] = None,
    format_kind: str = "explainer",
    max_chunk_chars: int = MAX_COHESIVE_CHARS,
) -> Tuple[List[SpeechSegment], str, List[str]]:
    """
    Prepares Gemini-native segments and a clean display transcript from either a plain
    script (with optional `# SCENE` / `# BEAT` / `# MOOD:` / `# STYLE:` / `# PAUSE:` headers,
    `{{display=>spoken}}`, and `<short pause>` tags) or a legacy `.ssml` file.
    """
    stripped = input_text.strip()
    if not stripped:
        return [], "", []

    warnings: List[str] = []
    eff_base_style = base_style
    if stripped.startswith("<"):
        stripped, eff_base_style, warnings = _convert_legacy_ssml_to_gemini(stripped, base_style=base_style)

    eff_format = format_kind if format_kind in ("short", "explainer") else "explainer"
    default_beat_pause = DEFAULT_BEAT_PAUSE_S[eff_format]
    moods = mood_prompts if mood_prompts is not None else DEFAULT_MOOD_PROMPTS

    # Each parsed block: (style, body_text, pause_after_s, label)
    blocks: List[List[Any]] = []
    cur_style = eff_base_style
    cur_lines: List[str] = []
    cur_label = ""

    def _flush_lines(pause_after_s: float = 0.0) -> None:
        nonlocal cur_lines
        body = "\n".join(cur_lines).strip()
        cur_lines = []
        if body:
            lbl = cur_label or f"Part {len(blocks) + 1}"
            blocks.append([cur_style, body, pause_after_s, lbl])

    for line in stripped.splitlines():
        m_pause = _PAUSE_DIRECTIVE_RE.match(line)
        if m_pause:
            pause_s = _parse_pause_directive_seconds(m_pause.group(1))
            if pause_s is None:
                warnings.append(f"Ignored unrecognized # PAUSE directive: {line.strip()!r}")
            else:
                if any(ln.strip() for ln in cur_lines):
                    _flush_lines(pause_after_s=pause_s)
                elif blocks:
                    blocks[-1][2] = pause_s
            continue

        m_mood = _MOOD_DIRECTIVE_RE.match(line)
        if m_mood:
            if any(ln.strip() for ln in cur_lines):
                _flush_lines(pause_after_s=default_beat_pause if eff_format == "explainer" else 0.0)
            cur_style, warn = _resolve_mood_directive(
                m_mood.group(1),
                base_style=eff_base_style,
                mood_prompts=moods,
            )
            if warn:
                warnings.append(warn)
            continue

        m_style = _SECTION_DIRECTIVE_RE.match(line)
        if m_style:
            if any(ln.strip() for ln in cur_lines):
                _flush_lines(pause_after_s=default_beat_pause if eff_format == "explainer" else 0.0)
            directive = m_style.group(1).strip()
            cur_style = f"{eff_base_style} — {directive}" if (eff_base_style and directive) else (directive or eff_base_style)
            continue

        m_beat = _BEAT_HEADER_RE.match(line)
        if m_beat:
            if eff_format == "explainer":
                if any(ln.strip() for ln in cur_lines):
                    _flush_lines(pause_after_s=default_beat_pause)
                beat_tag = line.lstrip("#").strip()
                cur_label = beat_tag or f"BEAT {len(blocks) + 1}"
            continue

        if _SECTION_HEADER_RE.match(line):
            if any(ln.strip() for ln in cur_lines):
                _flush_lines(pause_after_s=0.85 if eff_format == "explainer" else 0.15)
            cur_label = line.lstrip("#").strip()
            continue

        cur_lines.append(line)

    if any(ln.strip() for ln in cur_lines):
        _flush_lines(pause_after_s=0.0)

    glossary_map = glossary or {}
    segments: List[SpeechSegment] = []
    display_parts: List[str] = []
    for sec_style, sec_body, pause_after_s, lbl in blocks:
        if not sec_body:
            continue
        disp = _to_display_text(sec_body)
        if disp:
            display_parts.append(disp)
        spoken = _to_spoken_text(sec_body, glossary_map)
        if spoken:
            segments.extend(
                _split_long_block(
                    spoken,
                    sec_style,
                    max_chunk_chars,
                    pause_after_s=float(pause_after_s),
                    label=lbl,
                )
            )

    if segments:
        segments[-1].pause_after_s = 0.0

    display_transcript = "\n\n".join(display_parts).strip()
    return segments, display_transcript, warnings


def extract_spoken_plain_text(raw_text: str) -> str:
    """Returns clean, tag-free display transcript text for `audio/transcript.txt`."""
    _, display_transcript, _ = prepare_narration_script(
        raw_text,
        base_style="",
        glossary=None,
    )
    return display_transcript


def _decode_audio_part(audio_bytes: bytes, mime_type: str) -> Tuple[np.ndarray, int]:
    """Decodes inline Gemini TTS bytes (`audio/l16`, `audio/pcm`, or `audio/wav`) to float32."""
    mt = (mime_type or "").lower()
    if "l16" in mt or "pcm" in mt:
        m = _RATE_RE.search(mt)
        sr = int(m.group(1)) if m else 24000
        dtype = ">i2" if "endian=big" in mt else "<i2"
        pcm = np.frombuffer(audio_bytes, dtype=dtype).astype(np.float32) / 32768.0
        return pcm, sr

    buf = io.BytesIO(audio_bytes)
    data, sr = sf.read(buf, dtype="float32", always_2d=False)
    if data.ndim == 2:
        data = np.mean(data, axis=1).astype(np.float32)
    return np.ascontiguousarray(data, dtype=np.float32), int(sr)


def _extract_audio_bytes(response: object) -> Tuple[bytes, str]:
    """Finds the first non-empty inline audio payload across candidate parts."""
    candidates = getattr(response, "candidates", None) or []
    for cand in candidates:
        content = getattr(cand, "content", None)
        for part in (getattr(content, "parts", None) or []):
            inline = getattr(part, "inline_data", None)
            if inline is not None and getattr(inline, "data", None):
                return inline.data, str(getattr(inline, "mime_type", "") or "")
    raise RuntimeError("Gemini TTS response contained no inline audio payload.")


def _studio_air_bed(n_samples: int, seed: int = 17) -> np.ndarray:
    """Generates clean digital silence for inter-beat pauses without introducing noise."""
    if n_samples <= 0:
        return np.zeros(0, dtype=np.float32)
    return np.zeros(n_samples, dtype=np.float32)


def _condition_raw_wav(samples: np.ndarray, *, target_sr: int, channels: int = 1) -> np.ndarray:
    """Removes DC offset, applies subtle 12ms edge fades, and prevents hard digital clipping."""
    if len(samples) == 0:
        return samples
    arr = samples.astype(np.float32) - float(np.mean(samples))
    fade_n = min(len(arr) // 8, max(1, int(0.012 * target_sr)))
    if fade_n > 1:
        ramp = 0.5 * (1.0 - np.cos(np.linspace(0.0, np.pi, fade_n, dtype=np.float32)))
        arr[:fade_n] *= ramp
        arr[-fade_n:] *= ramp[::-1]
    peak = float(np.max(np.abs(arr)))
    if peak > 0.89:
        arr *= 0.89 / peak
    if channels == 2:
        return np.stack([arr, arr], axis=1).astype(np.float32)
    return arr


def _trim_chunk_edge_silence(
    mono: np.ndarray,
    sr: int,
    *,
    trim_head: bool,
    trim_tail: bool,
    keep_pad_s: float = 0.06,
    thresh_db: float = -50.0,
) -> np.ndarray:
    """Trims excess leading/trailing silence beyond `keep_pad_s` on internal chunk joins."""
    if len(mono) < int(0.15 * sr):
        return mono
    hop = max(1, int(0.01 * sr))
    n_frames = len(mono) // hop
    if n_frames <= 4:
        return mono
    frames = mono[: n_frames * hop].reshape(n_frames, hop)
    rms = np.sqrt(np.mean(frames ** 2, axis=1) + 1e-12)
    active = np.flatnonzero(rms > float(10.0 ** (thresh_db / 20.0)))
    if len(active) == 0:
        return mono
    pad_n = int(round(keep_pad_s * sr))
    start_idx = max(0, int(active[0]) * hop - pad_n) if trim_head else 0
    end_idx = min(len(mono), (int(active[-1]) + 1) * hop + pad_n) if trim_tail else len(mono)
    return mono[start_idx:end_idx] if end_idx > start_idx else mono


def _join_chunks_with_spans(
    chunks: Sequence[np.ndarray],
    pauses_s: Sequence[float],
    sr: int,
) -> Tuple[np.ndarray, List[Tuple[float, float]]]:
    """Joins synthesized chunks with normalized edge pads and returns `(audio, [(start_s, end_s), ...])`."""
    if len(chunks) == 1:
        dur_s = round(len(chunks[0]) / float(sr), 3) if sr > 0 else 0.0
        return chunks[0], [(0.0, dur_s)]
    parts: List[np.ndarray] = []
    spans: List[Tuple[float, float]] = []
    cursor_samples = 0
    for idx, ch in enumerate(chunks):
        trimmed = _trim_chunk_edge_silence(
            ch,
            sr,
            trim_head=(idx > 0),
            trim_tail=(idx < len(chunks) - 1),
            keep_pad_s=0.06,
        )
        cond = _condition_raw_wav(trimmed, target_sr=sr, channels=1)
        start_s = round(cursor_samples / float(sr), 3)
        cursor_samples += len(cond)
        end_s = round(cursor_samples / float(sr), 3)
        spans.append((start_s, end_s))
        parts.append(cond)
        if idx < len(chunks) - 1:
            # Subtract the 2 * 0.06s protective decay/pre-roll pads so actual acoustic gap hits `pauses_s[idx]`
            gap_s = max(0.04, float(pauses_s[idx]) - 0.12)
            n_gap = int(round(gap_s * sr))
            if n_gap > 0:
                cursor_samples += n_gap
                parts.append(_studio_air_bed(n_gap, seed=101 + idx))
    return np.concatenate(parts), spans


def _join_chunks_with_air(chunks: Sequence[np.ndarray], pauses_s: Sequence[float], sr: int) -> np.ndarray:
    """Joins synthesized chunks with normalized edge pads, 12ms cosine fades, and clean silence gaps."""
    audio, _ = _join_chunks_with_spans(chunks, pauses_s, sr)
    return audio


def _measure_max_internal_gap_s(mono: np.ndarray, sr: int) -> float:
    """Estimates the longest internal silence span (> -46 dBFS) between spoken onset and offset."""
    if len(mono) < sr * 0.25:
        return 0.0
    hop = max(1, int(0.02 * sr))
    n_frames = len(mono) // hop
    if n_frames <= 2:
        return 0.0
    frames = mono[: n_frames * hop].reshape(n_frames, hop)
    rms = np.sqrt(np.mean(frames ** 2, axis=1) + 1e-12)
    active = rms > float(10.0 ** (-46.0 / 20.0))
    idx = np.flatnonzero(active)
    if len(idx) < 2:
        return 0.0
    trimmed = active[idx[0] : idx[-1] + 1]
    max_run = 0
    cur_run = 0
    for is_act in trimmed:
        if is_act:
            cur_run = 0
        else:
            cur_run += 1
            if cur_run > max_run:
                max_run = cur_run
    return round(float(max_run * hop) / float(sr), 3)


def _tokenize_for_asr(text: str) -> List[str]:
    cleaned = unicodedata.normalize("NFC", _INLINE_TAG_RE.sub(" ", text))
    return re.findall(r"[a-z0-9'\u0900-\u0963\u0966-\u097F]+", cleaned.lower())


def _transcribe_with_faster_whisper(
    mono: np.ndarray,
    sr: int,
    language_code: Optional[str],
    model_cache: Dict[str, Any],
) -> Optional[str]:
    """Runs local CPU `faster_whisper` transcription without PyAV dependency issues."""
    try:
        from faster_whisper import WhisperModel
    except Exception:
        return None

    if "base" not in model_cache:
        model_cache["base"] = WhisperModel("base", device="cpu", compute_type="int8")
    model = model_cache["base"]
    pcm_16k = np.ascontiguousarray(soxr.resample(mono, int(sr), 16000), dtype=np.float32) if sr != 16000 else mono
    lang_short = (language_code or "en").split("-")[0].lower()
    segments, _ = model.transcribe(pcm_16k, language=lang_short, word_timestamps=False, vad_filter=False)
    return " ".join(str(getattr(s, "text", "")).strip() for s in segments).strip()


def _encode_wav_bytes_for_qa(mono: np.ndarray, sr: int, *, max_bytes: int = 12 * 1024 * 1024) -> bytes:
    """Encodes mono audio as a compact PCM_16 WAV payload (16 kHz default) for Gemini audio listening."""
    arr = np.asarray(mono, dtype=np.float32)
    qa_sr = 16000
    while qa_sr >= 8000:
        resampled = (
            np.ascontiguousarray(soxr.resample(arr, int(sr), qa_sr), dtype=np.float32)
            if sr != qa_sr
            else arr
        )
        buf = io.BytesIO()
        sf.write(buf, resampled, qa_sr, format="WAV", subtype="PCM_16")
        data = buf.getvalue()
        if len(data) <= max_bytes or qa_sr == 8000:
            return data
        qa_sr = 12000 if qa_sr == 16000 else 8000
    return b""


def _audit_audio_with_gemini(
    mono: np.ndarray,
    sr: int,
    *,
    client: genai.Client,
    qa_model: str,
    expected_spoken_text: str,
    language_code: Optional[str],
    format_kind: str,
    beat_timeline: Optional[List[Dict[str, Any]]] = None,
) -> Dict[str, Any]:
    """Listens directly to the generated audio with multimodal Gemini to catch pronunciation/quality issues."""
    wav_bytes = _encode_wav_bytes_for_qa(mono, sr)
    if not wav_bytes:
        return {"verdict": "UNAVAILABLE", "model": qa_model, "summary": "Empty audio payload."}

    beat_lines: List[str] = []
    if beat_timeline:
        for b in beat_timeline:
            span = f"[{b['start_s']:.1f}s-{b['end_s']:.1f}s] " if "start_s" in b and "end_s" in b else ""
            style_note = f" (Style/Mood: {b['style']})" if b.get("style") else ""
            beat_lines.append(f"- {b.get('label', 'BEAT')} {span}{style_note}: {b.get('text', '')}")
    script_section = "\n".join(beat_lines) if beat_lines else expected_spoken_text

    prompt = (
        "You are a senior studio voice director listening carefully to a synthesized TTS narration take.\n"
        f"Target language: {language_code or 'en-US'} | Format: {format_kind}\n"
        "NOTE: Inline cue tags like <short pause> or <long pause> mean the speaker should PAUSE silently, "
        "NOT speak those words aloud. Multi-beat pauses between beats are clean digital silence.\n\n"
        "Intended spoken script:\n"
        f"{script_section}\n\n"
        "Listen critically to the ENTIRE audio recording from start to finish and return ONLY valid JSON with these keys:\n"
        "{\n"
        '  "verdict": "PASS" | "WARN" | "FAIL",\n'
        '  "pronunciation_score": <integer 1-10>,\n'
        '  "quality_score": <integer 1-10>,\n'
        '  "critical_errors": [<short specific strings for skipped/added/garbled words, spoken tag literals like "short pause", or clear mispronunciations with timestamp if heard>],\n'
        '  "pronunciation_warnings": [<short specific strings for subtle accent slips, rushed/slurred words, awkward English-in-Hindi phrasing, or flat emphasis>],\n'
        '  "audio_quality_issues": [<short specific strings for hiss/static, clicks, metallic TTS artifacts, clipping, abrupt cutoffs, or timbre jumps between beats>],\n'
        '  "pacing_and_tone_notes": "<1 concise sentence on pacing consistency, pause feel, and emotional match to style/mood>",\n'
        '  "summary": "<1 concise sentence summarizing whether this take is studio-ready>"\n'
        "}\n"
        "Rules: Be strict but fair. Code-switched Hinglish technical terms (e.g. Algebra, Geometry, vectors, Topology) "
        "pronounced naturally in clear Indian/neutral English accent are VALID; only flag actual mispronunciations, "
        "missing/wrong words, spoken tags, or audible audio flaws."
    )

    models_to_try = list(dict.fromkeys([qa_model, *_AUDIO_QA_FALLBACK_MODELS]))
    last_err = ""
    for cand_model in models_to_try:
        try:
            resp = client.models.generate_content(
                model=cand_model,
                contents=[
                    types.Part.from_bytes(data=wav_bytes, mime_type="audio/wav"),
                    prompt,
                ],
                config=types.GenerateContentConfig(
                    temperature=0.0,
                    response_mime_type="application/json",
                ),
            )
            raw_json = (resp.text or "").strip()
            parsed = json.loads(raw_json)
            verdict = str(parsed.get("verdict", "WARN")).upper()
            if verdict not in ("PASS", "WARN", "FAIL"):
                verdict = "WARN"
            return {
                "model": cand_model,
                "verdict": verdict,
                "pronunciation_score": max(1, min(10, int(parsed.get("pronunciation_score", 7)))),
                "quality_score": max(1, min(10, int(parsed.get("quality_score", 7)))),
                "critical_errors": [str(x).strip() for x in (parsed.get("critical_errors") or []) if str(x).strip()],
                "pronunciation_warnings": [str(x).strip() for x in (parsed.get("pronunciation_warnings") or []) if str(x).strip()],
                "audio_quality_issues": [str(x).strip() for x in (parsed.get("audio_quality_issues") or []) if str(x).strip()],
                "pacing_and_tone_notes": str(parsed.get("pacing_and_tone_notes") or "").strip(),
                "summary": str(parsed.get("summary") or "").strip(),
            }
        except Exception as exc:
            last_err = f"{cand_model}: {type(exc).__name__}: {str(exc)[:160]}"
            continue
    return {
        "model": qa_model,
        "verdict": "UNAVAILABLE",
        "summary": f"Audio listening QA failed ({last_err})",
    }


def audit_generated_take(
    mono: np.ndarray,
    sr: int,
    *,
    take_index: int,
    expected_spoken_text: str,
    target_wpm: Tuple[int, int],
    language_code: Optional[str],
    format_kind: str = "explainer",
    verify_asr: bool = True,
    verify_audio: bool = True,
    audio_qa_model: str = DEFAULT_AUDIO_QA_MODEL,
    genai_client: Optional[genai.Client] = None,
    beat_timeline: Optional[List[Dict[str, Any]]] = None,
    model_cache: Optional[Dict[str, Any]] = None,
    beat_metrics: Optional[List[str]] = None,
) -> TakeAuditReport:
    """Computes acoustic metrics, Whisper ASR fidelity, and multimodal Gemini audio-listening QA."""
    dur_s = len(mono) / float(sr) if len(mono) else 0.0
    rms_db = float(20.0 * np.log10(np.sqrt(np.mean(mono ** 2)) + 1e-12)) if len(mono) else -120.0
    peak_db = float(20.0 * np.log10(np.max(np.abs(mono)) + 1e-12)) if len(mono) else -120.0
    clipped = int(np.sum(np.abs(mono) >= 0.995))

    expected_tokens = _tokenize_for_asr(expected_spoken_text)
    wpm = (len(expected_tokens) / max(0.1, dur_s)) * 60.0
    wpm_ok = target_wpm[0] <= wpm <= target_wpm[1]
    wpm_mid = 0.5 * (float(target_wpm[0]) + float(target_wpm[1]))
    gap_limit = 2.8 if format_kind == "explainer" else 1.25
    max_gap = _measure_max_internal_gap_s(mono, sr)

    asr_backend = "skipped"
    word_acc: Optional[float] = None
    trans_preview = ""
    mismatches: List[str] = []
    glitches: List[str] = []

    if verify_asr and len(mono) > 0:
        cache = model_cache if model_cache is not None else {}
        transcript_asr = _transcribe_with_faster_whisper(mono, sr, language_code, cache)
        if transcript_asr is not None:
            asr_backend = "faster_whisper"
            trans_preview = transcript_asr[:140]
            hyp_tokens = _tokenize_for_asr(transcript_asr)
            sm = difflib.SequenceMatcher(a=expected_tokens, b=hyp_tokens)
            word_acc = round(float(sm.ratio()), 4)
            for tag, i1, i2, j1, j2 in sm.get_opcodes():
                if tag != "equal":
                    exp_s = " ".join(expected_tokens[i1:i2])
                    hyp_s = " ".join(hyp_tokens[j1:j2])
                    if exp_s or hyp_s:
                        mismatches.append(f"{exp_s or '<none>'} -> {hyp_s or '<dropped>'}")
            low_asr = transcript_asr.lower()
            low_exp = expected_spoken_text.lower()
            for lit in _FORBIDDEN_SPOKEN_LITERALS:
                if lit in low_asr and lit not in low_exp:
                    glitches.append(lit)
        else:
            asr_backend = "unavailable"

    qa_model_used = "skipped"
    qa_verdict = "SKIPPED"
    qa_pron: Optional[int] = None
    qa_qual: Optional[int] = None
    qa_crit: List[str] = []
    qa_warn: List[str] = []
    qa_qual_issues: List[str] = []
    qa_pacing = ""
    qa_summary = ""
    if verify_audio and genai_client is not None and len(mono) > 0:
        qa_res = _audit_audio_with_gemini(
            mono,
            sr,
            client=genai_client,
            qa_model=audio_qa_model,
            expected_spoken_text=expected_spoken_text,
            language_code=language_code,
            format_kind=format_kind,
            beat_timeline=beat_timeline,
        )
        qa_model_used = str(qa_res.get("model") or audio_qa_model)
        qa_verdict = str(qa_res.get("verdict") or "UNAVAILABLE")
        qa_pron = qa_res.get("pronunciation_score")
        qa_qual = qa_res.get("quality_score")
        qa_crit = list(qa_res.get("critical_errors") or [])
        qa_warn = list(qa_res.get("pronunciation_warnings") or [])
        qa_qual_issues = list(qa_res.get("audio_quality_issues") or [])
        qa_pacing = str(qa_res.get("pacing_and_tone_notes") or "")
        qa_summary = str(qa_res.get("summary") or "")

    return TakeAuditReport(
        take_index=take_index,
        duration_s=round(dur_s, 3),
        rms_db=round(rms_db, 2),
        peak_db=round(peak_db, 2),
        clipped_samples=clipped,
        wpm=round(wpm, 1),
        wpm_in_range=wpm_ok,
        max_internal_gap_s=max_gap,
        asr_backend=asr_backend,
        word_accuracy=word_acc,
        target_wpm_mid=wpm_mid,
        gap_limit_s=gap_limit,
        transcribed_preview=trans_preview,
        mismatched_words=mismatches[:8],
        tag_glitches=glitches,
        beat_metrics=list(beat_metrics or []),
        audio_qa_model=qa_model_used,
        audio_qa_verdict=qa_verdict,
        audio_pronunciation_score=qa_pron,
        audio_quality_score=qa_qual,
        audio_critical_errors=qa_crit,
        audio_warnings=qa_warn,
        audio_quality_issues=qa_qual_issues,
        audio_pacing_notes=qa_pacing,
        audio_qa_summary=qa_summary,
    )


def _parse_speakers(raw: Optional[str]) -> Optional[Dict[str, str]]:
    if not raw:
        return None
    mapping: Dict[str, str] = {}
    for pair in raw.split(","):
        if "=" in pair:
            k, v = pair.split("=", 1)
            if k.strip() and v.strip():
                mapping[k.strip()] = v.strip()
    return mapping or None


def _make_voice_config(voice_id: str) -> types.VoiceConfig:
    """Builds a Gemini 3.8 TTS `VoiceConfig` using the canonical `voice` identifier."""
    return types.VoiceConfig(voice=voice_id)


def _build_speech_config(
    *,
    voice_name: str,
    language_code: Optional[str],
    speakers: Optional[Dict[str, str]],
) -> types.SpeechConfig:
    if speakers and len(speakers) >= 2:
        return types.SpeechConfig(
            multi_speaker_voice_config=types.MultiSpeakerVoiceConfig(
                speaker_voice_configs=[
                    types.SpeakerVoiceConfig(
                        speaker=spk,
                        voice_config=_make_voice_config(vname),
                    )
                    for spk, vname in speakers.items()
                ]
            ),
            language_code=language_code or None,
        )
    return types.SpeechConfig(
        voice_config=_make_voice_config(voice_name),
        language_code=language_code or None,
    )


def _print_take_audit_details(audit: TakeAuditReport, *, prefix: str = "    ") -> None:
    """Prints multimodal Gemini audio-listening QA results and ASR diagnostics cleanly."""
    if audit.audio_qa_verdict not in ("SKIPPED",):
        if audit.audio_pronunciation_score is not None and audit.audio_quality_score is not None:
            scores = f"pron={audit.audio_pronunciation_score}/10 | quality={audit.audio_quality_score}/10"
        else:
            scores = "no scores"
        summary_tail = f" — {audit.audio_qa_summary}" if audit.audio_qa_summary else ""
        print(f"{prefix}Listen QA ({audit.audio_qa_model}): {audit.audio_qa_verdict} ({scores}){summary_tail}")
        if audit.audio_critical_errors:
            print(f"{prefix}  [CRITICAL] {'; '.join(audit.audio_critical_errors)}")
        if audit.audio_warnings:
            print(f"{prefix}  [Pronunciation] {'; '.join(audit.audio_warnings)}")
        if audit.audio_quality_issues:
            print(f"{prefix}  [Audio Quality] {'; '.join(audit.audio_quality_issues)}")
        if audit.audio_pacing_notes:
            print(f"{prefix}  [Pacing & Tone] {audit.audio_pacing_notes}")
    if audit.mismatched_words:
        print(f"{prefix}ASR diffs: {', '.join(audit.mismatched_words)}")
    if audit.tag_glitches:
        print(f"{prefix}[WARN] Literal tag spoken: {audit.tag_glitches}")


def generate_gemini_tts(
    input_text: str,
    output_filename: str,
    *,
    project_id: str = DEFAULT_PROJECT_ID,
    location: str = DEFAULT_LOCATION,
    model: str = DEFAULT_MODEL,
    qa_model: str = DEFAULT_AUDIO_QA_MODEL,
    voice_name: Optional[str] = None,
    style_prompt: Optional[str] = None,
    language_code: Optional[str] = None,
    format_kind: Optional[str] = None,
    target_sample_rate: int = DEFAULT_SAMPLE_RATE,
    channels: int = 1,
    speakers: Optional[Dict[str, str]] = None,
    seed: Optional[int] = None,
    temperature: Optional[float] = None,
    takes: int = 1,
    keep_takes: bool = False,
    verify_asr: bool = True,
    verify_audio: bool = True,
    dry_run: bool = False,
) -> Dict[str, object]:
    """Synthesizes Gemini-native narration to 48 kHz WAV with multimodal audio-listening + ASR QA."""
    profile = resolve_client_voice_profile(output_filename)
    eff_format = infer_format_kind(output_filename, explicit_format=format_kind)
    eff_voice = voice_name or profile.voice_name
    eff_lang = language_code or profile.language_code
    eff_style = style_prompt or profile.style_prompts.get(eff_format, DEFAULT_STYLE_PROMPTS["explainer"])
    eff_wpm = profile.target_wpm.get(eff_format, DEFAULT_TARGET_WPM[eff_format])

    segments, display_transcript, warnings = prepare_narration_script(
        input_text,
        base_style=eff_style,
        glossary=profile.pronunciation_glossary,
        mood_prompts=profile.mood_prompts,
        format_kind=eff_format,
    )
    if not segments:
        raise ValueError("No spoken text found in input.")
    for w in warnings:
        print(f"[WARN] {w}", file=sys.stderr)

    if dry_run:
        return {
            "dry_run": True,
            "model": model,
            "format_kind": eff_format,
            "voice": eff_voice,
            "language": eff_lang,
            "voice_profile": profile.profile_path or "default",
            "target_wpm": list(eff_wpm),
            "warnings": warnings,
            "display_transcript_preview": display_transcript[:240],
            "segments": [
                {
                    "label": s.label,
                    "chars": len(s.text),
                    "pause_after_s": s.pause_after_s,
                    "style": s.style,
                    "preview": s.text[:140],
                }
                for s in segments
            ],
            "output": output_filename,
        }

    client = genai.Client(enterprise=True, project=project_id, location=location)
    speech_cfg = _build_speech_config(voice_name=eff_voice, language_code=eff_lang, speakers=speakers)
    n_takes = max(1, int(takes))
    expected_spoken = " ".join(s.text for s in segments)
    asr_cache: Dict[str, Any] = {}
    eff_mid_wpm = int(round(0.5 * (eff_wpm[0] + eff_wpm[1])))

    print(
        f"Generating audio using {model} (voice={eff_voice}, lang={eff_lang}, "
        f"format={eff_format}, chunks={len(segments)}, takes={n_takes}, sr={target_sample_rate}Hz)..."
    )

    candidates: List[Tuple[np.ndarray, TakeAuditReport]] = []
    pacing_hint = ""
    for take_idx in range(1, n_takes + 1):
        rendered_chunks: List[np.ndarray] = []
        chunk_pauses: List[float] = []
        beat_stats: List[str] = []
        for idx, seg in enumerate(segments):
            eff_seg_style = f"{seg.style} — {pacing_hint}" if pacing_hint else seg.style
            part = types.Part(
                text=seg.text,
                speech_metadata=types.SpeechMetadata(style=eff_seg_style, speaker=seg.speaker),
            )
            cfg_kwargs: Dict[str, Any] = {
                "response_modalities": ["AUDIO"],
                "speech_config": speech_cfg,
            }
            if seed is not None:
                cfg_kwargs["seed"] = seed + (take_idx - 1)
            if temperature is not None:
                cfg_kwargs["temperature"] = temperature
            resp = client.models.generate_content(
                model=model,
                contents=types.Content(role="user", parts=[part]),
                config=types.GenerateContentConfig(**cfg_kwargs),
            )
            audio_bytes, mime_type = _extract_audio_bytes(resp)
            mono_in, sr_in = _decode_audio_part(audio_bytes, mime_type)
            if sr_in != target_sample_rate and len(mono_in) > 0:
                mono_in = np.ascontiguousarray(
                    soxr.resample(mono_in, int(sr_in), int(target_sample_rate)),
                    dtype=np.float32,
                )
            seg_dur = len(mono_in) / float(target_sample_rate) if len(mono_in) else 0.0
            seg_words = len(_tokenize_for_asr(seg.text))
            seg_wpm = (seg_words / max(0.1, seg_dur)) * 60.0
            seg_tag = seg.label or f"Seg{idx + 1}"
            beat_stats.append(f"{seg_tag}: {seg_dur:.1f}s/{seg_wpm:.0f}wpm (+{seg.pause_after_s:.2f}s)")
            rendered_chunks.append(mono_in)
            chunk_pauses.append(seg.pause_after_s)

        full_mono, chunk_spans = _join_chunks_with_spans(rendered_chunks, chunk_pauses, target_sample_rate)
        full_mono = _condition_raw_wav(full_mono, target_sr=target_sample_rate, channels=1)
        beat_timeline = [
            {
                "label": seg.label or f"BEAT {idx + 1}",
                "style": seg.style,
                "text": seg.text,
                "start_s": chunk_spans[idx][0],
                "end_s": chunk_spans[idx][1],
            }
            for idx, seg in enumerate(segments)
        ]
        audit = audit_generated_take(
            full_mono,
            target_sample_rate,
            take_index=take_idx,
            expected_spoken_text=expected_spoken,
            target_wpm=eff_wpm,
            language_code=eff_lang,
            format_kind=eff_format,
            verify_asr=verify_asr,
            verify_audio=verify_audio,
            audio_qa_model=qa_model,
            genai_client=client,
            beat_timeline=beat_timeline,
            model_cache=asr_cache,
            beat_metrics=beat_stats,
        )
        candidates.append((full_mono, audit))

        acc_str = f"{audit.word_accuracy * 100:.1f}%" if audit.word_accuracy is not None else audit.asr_backend
        print(
            f"  Take {take_idx}/{n_takes}: {audit.duration_s:.2f}s | {audit.wpm:.0f} WPM "
            f"({'OK' if audit.wpm_in_range else f'target {eff_wpm[0]}-{eff_wpm[1]}'}) | "
            f"ASR={acc_str} | max_gap={audit.max_internal_gap_s:.2f}s | "
            f"RMS={audit.rms_db:.1f} dBFS | clips={audit.clipped_samples}"
        )
        if len(segments) > 1:
            print(f"    Beats: {' | '.join(audit.beat_metrics)}")
        _print_take_audit_details(audit)

        if take_idx < n_takes:
            hints: List[str] = []
            if audit.wpm > eff_wpm[1] + 4:
                hints.append(
                    f"Speak noticeably slower and more deliberately around {eff_mid_wpm} WPM, "
                    "leaving unhurried pauses after key terms and sentences."
                )
            elif audit.wpm < eff_wpm[0] - 6:
                hints.append(f"Speak slightly brisker and more engagingly around {eff_mid_wpm} WPM.")
            if audit.audio_critical_errors or audit.audio_warnings:
                hints.append("Enunciate every Hindi word and English technical term cleanly without rushing or dropping syllables.")
            pacing_hint = " ".join(hints)

    best_mono, best_audit = min(candidates, key=lambda item: item[1].score_key)
    out_path = Path(output_filename)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    if keep_takes and n_takes > 1:
        for mono_t, aud_t in candidates:
            take_path = out_path.with_name(f"{out_path.stem}_take{aud_t.take_index}{out_path.suffix}")
            arr_t = (
                np.stack([mono_t, mono_t], axis=1).astype(np.float32)
                if channels == 2
                else mono_t
            )
            sf.write(str(take_path), arr_t, int(target_sample_rate), subtype="PCM_16")

    out_arr = (
        np.stack([best_mono, best_mono], axis=1).astype(np.float32)
        if channels == 2
        else best_mono
    )
    sf.write(str(out_path), out_arr, int(target_sample_rate), subtype="PCM_16")
    print(
        f"Selected Take {best_audit.take_index} -> {out_path} "
        f"({best_audit.duration_s:.2f}s @ {target_sample_rate}Hz | RMS={best_audit.rms_db:.1f} dBFS | "
        f"Peak={best_audit.peak_db:.1f} dBFS | Listen={best_audit.audio_qa_verdict})"
    )

    return {
        "output": str(out_path),
        "selected_take": best_audit.take_index,
        "duration_s": best_audit.duration_s,
        "sample_rate": target_sample_rate,
        "channels": channels,
        "rms_db": best_audit.rms_db,
        "peak_db": best_audit.peak_db,
        "clipped_samples": best_audit.clipped_samples,
        "wpm": best_audit.wpm,
        "word_accuracy": best_audit.word_accuracy,
        "asr_backend": best_audit.asr_backend,
        "audio_qa_model": best_audit.audio_qa_model,
        "audio_qa_verdict": best_audit.audio_qa_verdict,
        "audio_pronunciation_score": best_audit.audio_pronunciation_score,
        "audio_quality_score": best_audit.audio_quality_score,
        "audio_critical_errors": best_audit.audio_critical_errors,
        "audio_warnings": best_audit.audio_warnings,
        "audio_quality_issues": best_audit.audio_quality_issues,
        "segments_rendered": len(segments),
        "voice_profile": profile.profile_path or "default",
    }


def audit_existing_wav(
    input_text: str,
    wav_filename: str,
    *,
    project_id: str = DEFAULT_PROJECT_ID,
    location: str = DEFAULT_LOCATION,
    qa_model: str = DEFAULT_AUDIO_QA_MODEL,
    language_code: Optional[str] = None,
    format_kind: Optional[str] = None,
    verify_asr: bool = True,
    verify_audio: bool = True,
) -> TakeAuditReport:
    """Runs multimodal Gemini listening QA + Whisper ASR on an already-generated WAV file."""
    wav_path = Path(wav_filename)
    if not wav_path.exists():
        raise FileNotFoundError(f"Audio file not found for audit: {wav_path}")

    profile = resolve_client_voice_profile(wav_filename)
    eff_format = infer_format_kind(wav_filename, explicit_format=format_kind)
    eff_lang = language_code or profile.language_code
    eff_style = profile.style_prompts.get(eff_format, DEFAULT_STYLE_PROMPTS["explainer"])
    eff_wpm = profile.target_wpm.get(eff_format, DEFAULT_TARGET_WPM[eff_format])

    segments, _, _ = prepare_narration_script(
        input_text,
        base_style=eff_style,
        glossary=profile.pronunciation_glossary,
        mood_prompts=profile.mood_prompts,
        format_kind=eff_format,
    )
    expected_spoken = " ".join(s.text for s in segments) if segments else extract_spoken_plain_text(input_text)
    samples, sr = sf.read(str(wav_path), dtype="float32")
    mono = samples.mean(axis=1) if samples.ndim > 1 else samples

    beat_timeline = [{"label": s.label or f"BEAT {i + 1}", "style": s.style, "text": s.text} for i, s in enumerate(segments)]
    client = genai.Client(enterprise=True, project=project_id, location=location) if verify_audio else None
    audit = audit_generated_take(
        mono,
        int(sr),
        take_index=1,
        expected_spoken_text=expected_spoken,
        target_wpm=eff_wpm,
        language_code=eff_lang,
        format_kind=eff_format,
        verify_asr=verify_asr,
        verify_audio=verify_audio,
        audio_qa_model=qa_model,
        genai_client=client,
        beat_timeline=beat_timeline or None,
    )
    acc_str = f"{audit.word_accuracy * 100:.1f}%" if audit.word_accuracy is not None else audit.asr_backend
    print(
        f"Audit {wav_path.name}: {audit.duration_s:.2f}s @ {sr}Hz | {audit.wpm:.0f} WPM "
        f"({'OK' if audit.wpm_in_range else f'target {eff_wpm[0]}-{eff_wpm[1]}'}) | "
        f"ASR={acc_str} | max_gap={audit.max_internal_gap_s:.2f}s | RMS={audit.rms_db:.1f} dBFS | clips={audit.clipped_samples}"
    )
    _print_take_audit_details(audit, prefix="  ")
    return audit


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="Phase 0 Gemini-Native Studio Voice Generator (Google GenAI / Vertex ADC)"
    )
    parser.add_argument("input", nargs="?", default="narration.txt", help="Path to narration.txt / script.txt")
    parser.add_argument("-o", "--output", default=None, help="Output WAV path (defaults to <input_dir>/narration.wav)")
    parser.add_argument("--project", default=DEFAULT_PROJECT_ID, help=f"GCP project ID (default: {DEFAULT_PROJECT_ID})")
    parser.add_argument("--location", default=DEFAULT_LOCATION, help=f"Vertex location (default: {DEFAULT_LOCATION})")
    parser.add_argument("--model", default=DEFAULT_MODEL, help=f"Gemini TTS model (default: {DEFAULT_MODEL})")
    parser.add_argument("--qa-model", default=DEFAULT_AUDIO_QA_MODEL, help=f"Gemini audio listening QA model (default: {DEFAULT_AUDIO_QA_MODEL})")
    parser.add_argument("--voice", default=None, help="Voice name override (defaults to _brand/voice.json or Fenrir)")
    parser.add_argument("--style", default=None, help="Acting/pacing style instruction override")
    parser.add_argument("--language", default=None, help="ISO language hint override (defaults to _brand/voice.json or en-US)")
    parser.add_argument("--format", choices=("short", "explainer"), default=None, help="Format preset for style/WPM")
    parser.add_argument("--sample-rate", type=int, default=DEFAULT_SAMPLE_RATE, help="Output WAV sample rate (default: 48000)")
    parser.add_argument("--channels", type=int, choices=(1, 2), default=1, help="Output channels (1=mono, 2=stereo)")
    parser.add_argument("--speakers", default=None, help="Multi-speaker map e.g. 'Host=Fenrir,Guest=Aoede'")
    parser.add_argument("--takes", type=int, default=1, help="Number of takes to audition and rank via ASR QA")
    parser.add_argument("--scene", type=int, default=None, help="Optional scene number (e.g. 1) to synthesize only '# SCENE <N>'")
    parser.add_argument("--keep-takes", action="store_true", help="Also save all candidate take WAVs when --takes > 1")
    parser.add_argument("--no-verify", action="store_true", help="Skip local Whisper ASR verification")
    parser.add_argument("--no-listen", action="store_true", help="Skip multimodal Gemini audio-listening QA")
    parser.add_argument("--audit", action="store_true", help="Audit an existing WAV (-o or default path) without regenerating audio")
    parser.add_argument("--seed", type=int, default=None, help="Optional synthesis seed (omit unless debugging)")
    parser.add_argument("--temperature", type=float, default=None, help="Optional sampling temperature")
    parser.add_argument("--write-transcript", default=None, help="Optional clean transcript output path (e.g. audio/transcript.txt)")
    parser.add_argument("--dry-run", action="store_true", help="Validate script, glossary & style plan without calling Vertex AI")
    args = parser.parse_args(argv)

    in_path = Path(args.input)
    if not in_path.exists():
        print(f"[ERROR] Input file not found: {in_path}", file=sys.stderr)
        return 1

    raw_text = in_path.read_text(encoding="utf-8").strip()
    if not raw_text:
        print(f"[ERROR] Input file is empty: {in_path}", file=sys.stderr)
        return 1

    if args.scene is not None:
        raw_text = _extract_scene_section(raw_text, args.scene)

    default_out = (
        in_path.parent / "audio" / f"scene_{args.scene}.wav"
        if args.scene is not None
        else in_path.parent / "narration.wav"
    )
    out_path = Path(args.output) if args.output else default_out
    if args.write_transcript:
        spoken = extract_spoken_plain_text(raw_text)
        tx_path = Path(args.write_transcript)
        tx_path.parent.mkdir(parents=True, exist_ok=True)
        tx_path.write_text(spoken + "\n", encoding="utf-8")
        print(f"Wrote clean transcript: {tx_path}")

    if args.audit:
        try:
            audit_existing_wav(
                raw_text,
                str(out_path),
                project_id=args.project,
                location=args.location,
                qa_model=args.qa_model,
                language_code=args.language,
                format_kind=args.format,
                verify_asr=not args.no_verify,
                verify_audio=not args.no_listen,
            )
            return 0
        except FileNotFoundError as exc:
            print(f"[ERROR] {exc}", file=sys.stderr)
            return 1

    res = generate_gemini_tts(
        raw_text,
        str(out_path),
        project_id=args.project,
        location=args.location,
        model=args.model,
        qa_model=args.qa_model,
        voice_name=args.voice,
        style_prompt=args.style,
        language_code=args.language,
        format_kind=args.format,
        target_sample_rate=args.sample_rate,
        channels=args.channels,
        speakers=_parse_speakers(args.speakers),
        seed=args.seed,
        temperature=args.temperature,
        takes=args.takes,
        keep_takes=args.keep_takes,
        verify_asr=not args.no_verify,
        verify_audio=not args.no_listen,
        dry_run=args.dry_run,
    )
    if args.dry_run:
        print(json.dumps(res, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
