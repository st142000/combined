"""
Google Skia Video Engine — Automated Audio-to-Kinetic Typography Subsystem.
Synchronizes animated typography, word-by-word highlights, and dynamic creator captions
directly to Whisper JSON timestamps or standard SRT subtitle files.
"""

from dataclasses import dataclass, field
import json
import math
import os
import re
from typing import Any, Dict, List, Optional, Tuple, Union
import skia

from engine.core.font import get_font
from engine.core.rect import Rect
from engine.core.surface import Surface

__all__ = [
    "KineticTypography",
    "SubtitleSegment",
    "SubtitleWord",
    "parse_srt",
    "parse_timestamp_seconds",
    "parse_whisper_json",
]


@dataclass
class SubtitleWord:
    """Timed word token with start/end timestamps in seconds and video frames."""

    word: str
    start_time: float
    end_time: float
    start_frame: int
    end_frame: int


@dataclass
class SubtitleSegment:
    """Timed caption segment aggregating full phrase text and per-word tokens."""

    text: str
    start_time: float
    end_time: float
    start_frame: int
    end_frame: int
    words: List[SubtitleWord] = field(default_factory=list)


def parse_timestamp_seconds(ts_str: str) -> float:
    """Parses ``00:01:23,456`` or ``00:01:23.456`` into floating seconds."""
    parts = ts_str.strip().replace(",", ".").split(":")
    if len(parts) == 3:
        h, m, s = parts
        return float(h) * 3600.0 + float(m) * 60.0 + float(s)
    if len(parts) == 2:
        m, s = parts
        return float(m) * 60.0 + float(s)
    return float(parts[0])


def _distribute_words(tokens: List[str], t_start: float, t_end: float, fps: int) -> List[SubtitleWord]:
    """Linearly distributes word timestamps evenly across ``[t_start, t_end]``."""
    if not tokens:
        return []
    step = (t_end - t_start) / float(len(tokens))
    out: List[SubtitleWord] = []
    for i, tok in enumerate(tokens):
        ws = t_start + i * step
        we = ws + step
        out.append(SubtitleWord(
            word=tok, start_time=ws, end_time=we,
            start_frame=int(round(ws * fps)), end_frame=int(round(we * fps)),
        ))
    return out


def parse_srt(srt_content_or_path: str, fps: int = 30) -> List[SubtitleSegment]:
    """Parses SRT format string or file into ``SubtitleSegment`` objects with word timing."""
    if isinstance(srt_content_or_path, str) and os.path.exists(srt_content_or_path):
        with open(srt_content_or_path, "r", encoding="utf-8", errors="ignore") as f:
            content = f.read()
    else:
        content = str(srt_content_or_path)

    pattern = re.compile(
        r"(\d+)\s*\n(\d{2}:\d{2}:\d{2}[,\.]\d{3})\s*-->\s*(\d{2}:\d{2}:\d{2}[,\.]\d{3})\s*\n([\s\S]*?)(?=\n\s*\n|\Z)",
        re.MULTILINE,
    )
    segments: List[SubtitleSegment] = []
    for match in pattern.finditer(content):
        _, start_s, end_s, text = match.groups()
        t_start, t_end = parse_timestamp_seconds(start_s), parse_timestamp_seconds(end_s)
        clean_text = " ".join(text.strip().split())
        segments.append(SubtitleSegment(
            text=clean_text, start_time=t_start, end_time=t_end,
            start_frame=int(round(t_start * fps)), end_frame=int(round(t_end * fps)),
            words=_distribute_words(clean_text.split(), t_start, t_end, fps),
        ))
    return segments


def _extract_whisper_words(raw_words: List[Dict[str, Any]], text: str, s_start: float, s_end: float, fps: int) -> List[SubtitleWord]:
    """Extracts word objects from Whisper token records or falls back to linear spacing."""
    if not raw_words:
        return _distribute_words(text.split(), s_start, s_end, fps)
    out: List[SubtitleWord] = []
    for w in raw_words:
        ws = float(w.get("start", s_start))
        we = float(w.get("end", ws + 0.3))
        out.append(SubtitleWord(
            word=w.get("word", "").strip(), start_time=ws, end_time=we,
            start_frame=int(round(ws * fps)), end_frame=int(round(we * fps)),
        ))
    return out


def parse_whisper_json(json_content_or_path: Union[str, Dict[str, Any]], fps: int = 30) -> List[SubtitleSegment]:
    """Parses OpenAI Whisper transcript JSON containing word-level timestamps."""
    if isinstance(json_content_or_path, str):
        if os.path.exists(json_content_or_path):
            with open(json_content_or_path, "r", encoding="utf-8") as f:
                data = json.load(f)
        else:
            data = json.loads(json_content_or_path)
    else:
        data = json_content_or_path if isinstance(json_content_or_path, dict) else dict(json_content_or_path)

    segments: List[SubtitleSegment] = []
    for seg in data.get("segments", [data] if "words" in data else []):
        raw_words = seg.get("words", [])
        s_start = float(seg.get("start", raw_words[0].get("start", 0.0) if raw_words else 0.0))
        s_end = float(seg.get("end", raw_words[-1].get("end", s_start + 1.0) if raw_words else s_start + 1.0))
        text = seg.get("text", "").strip()
        segments.append(SubtitleSegment(
            text=text, start_time=s_start, end_time=s_end,
            start_frame=int(round(s_start * fps)), end_frame=int(round(s_end * fps)),
            words=_extract_whisper_words(raw_words, text, s_start, s_end, fps),
        ))
    return segments


class KineticTypography:
    """Kinetic typography and synchronized word-highlight subtitle renderer."""

    def __init__(
        self,
        fps: int = 30,
        font: str = "Inter",
        font_size: int = 44,
        text_color: Tuple[int, int, int] = (255, 255, 255),
        highlight_color: Tuple[int, int, int] = (0, 229, 255),
        muted_color: Tuple[int, int, int] = (120, 140, 170),
        mode: str = "karaoke",
    ):
        """Initializes subtitle frame rate, typography styling, palette colors, and display mode."""
        self.fps = max(1, int(fps))
        self.font, self.font_size = font, font_size
        self.text_color, self.highlight_color, self.muted_color = text_color, highlight_color, muted_color
        self.mode = mode.lower()
        self.segments: List[SubtitleSegment] = []

    def load_srt(self, srt_content_or_path: str) -> "KineticTypography":
        """Loads and parses an SRT subtitle file or string."""
        self.segments = parse_srt(srt_content_or_path, fps=self.fps)
        return self

    def load_whisper_json(self, json_content_or_path: str) -> "KineticTypography":
        """Loads and parses an OpenAI Whisper JSON file or dictionary."""
        self.segments = parse_whisper_json(json_content_or_path, fps=self.fps)
        return self

    @property
    def words(self) -> List[SubtitleWord]:
        """Flattens and returns all ``SubtitleWord`` instances across all segments."""
        all_words: List[SubtitleWord] = []
        for seg in self.segments:
            all_words.extend(seg.words)
        return all_words

    def add_sentence(
        self,
        text: str,
        start_time: float,
        end_time: float,
        words: Optional[List[Dict[str, Any]]] = None,
    ) -> "KineticTypography":
        """Programmatically adds a timed sentence with optional explicit word timestamps."""
        clean = text.strip()
        if words:
            word_objs = [
                SubtitleWord(
                    word=w["word"], start_time=float(w["start"]), end_time=float(w["end"]),
                    start_frame=int(round(float(w["start"]) * self.fps)),
                    end_frame=int(round(float(w["end"]) * self.fps)),
                )
                for w in words
            ]
        else:
            word_objs = _distribute_words(clean.split(), start_time, end_time, self.fps)
        self.segments.append(SubtitleSegment(
            text=clean, start_time=start_time, end_time=end_time,
            start_frame=int(round(start_time * self.fps)), end_frame=int(round(end_time * self.fps)),
            words=word_objs,
        ))
        return self

    def get_active_segment(self, frame: int) -> Optional[SubtitleSegment]:
        """Returns the subtitle segment active at the given frame."""
        for seg in self.segments:
            if seg.start_frame <= frame <= seg.end_frame:
                return seg
        return None

    def get_active_word(self, frame: int) -> Optional[SubtitleWord]:
        """Returns the specific word active at the given frame."""
        seg = self.get_active_segment(frame)
        if not seg:
            return None
        for w in seg.words:
            if w.start_frame <= frame <= w.end_frame:
                return w
        return None

    def _draw_pop_word(self, canvas: skia.Canvas, seg: SubtitleSegment, frame: int, font_main: Any, cx: float, cy: float, bg_pill: bool) -> Optional[Rect]:
        """Renders single/pop word mode centered on screen."""
        active_w = self.get_active_word(frame) or (seg.words[0] if seg.words else None)
        if not active_w:
            return None
        word_text = active_w.word.upper()
        tw, th = font_main.text_size(word_text)
        dur = max(1, active_w.end_frame - active_w.start_frame)
        progress = min(1.0, max(0.0, (frame - active_w.start_frame) / float(dur)))
        scale = 1.0 + 0.25 * math.sin(progress * math.pi)
        canvas.save()
        canvas.translate(cx, cy)
        canvas.scale(scale, scale)
        if bg_pill:
            pw, ph = tw + 40.0, th + 24.0
            canvas.drawRRect(skia.RRect.MakeRectXY(skia.Rect.MakeXYWH(-pw * 0.5, -ph * 0.5, pw, ph), 16.0, 16.0), skia.Paint(Color=skia.ColorSetARGB(200, 0, 0, 0), AntiAlias=True))
        font_main.draw_to_canvas(canvas, word_text, pos=(2.0, 3.0), color=(0, 0, 0), anchor="center")
        font_main.draw_to_canvas(canvas, word_text, pos=(0.0, 0.0), color=self.highlight_color, anchor="center")
        canvas.restore()
        return Rect(cx - tw * 0.5, cy - th * 0.5, tw, th)

    def _draw_karaoke_line(self, canvas: skia.Canvas, seg: SubtitleSegment, frame: int, font_main: Any, cx: float, cy: float, bg_pill: bool) -> Optional[Rect]:
        """Renders multi-word sentence caption with per-word progress highlighting."""
        if not seg.words:
            return None
        word_widths = [font_main.text_size(w.word)[0] for w in seg.words]
        space_w = font_main.text_size(" ")[0]
        total_w = sum(word_widths) + space_w * (len(seg.words) - 1)
        line_h = self.font_size * 1.3
        if bg_pill:
            pw, ph = total_w + 48.0, line_h + 20.0
            canvas.drawRRect(skia.RRect.MakeRectXY(skia.Rect.MakeXYWH(cx - pw * 0.5, cy - ph * 0.5, pw, ph), 14.0, 14.0), skia.Paint(Color=skia.ColorSetARGB(210, 12, 16, 24), AntiAlias=True))
        cur_x = cx - total_w * 0.5
        for w, ww in zip(seg.words, word_widths):
            if frame < w.start_frame:
                col, scale = self.muted_color, 1.0
            elif w.start_frame <= frame <= w.end_frame:
                col = self.highlight_color
                scale = 1.0 + 0.12 * math.sin(((frame - w.start_frame) / float(max(1, w.end_frame - w.start_frame))) * math.pi)
            else:
                col, scale = self.text_color, 1.0
            canvas.save()
            canvas.translate(cur_x + ww * 0.5, cy)
            if scale != 1.0:
                canvas.scale(scale, scale)
            font_main.draw_to_canvas(canvas, w.word, pos=(2.0, 2.0), color=(0, 0, 0), anchor="center")
            font_main.draw_to_canvas(canvas, w.word, pos=(0.0, 0.0), color=col, anchor="center")
            canvas.restore()
            cur_x += ww + space_w
        return Rect(cx - total_w * 0.5, cy - line_h * 0.5, total_w, line_h)

    def draw(
        self,
        surface: Surface,
        frame: int,
        center: Tuple[float, float] = (960, 920),
        bg_pill: bool = True,
    ) -> Optional[Rect]:
        """Renders the active kinetic subtitle on the given ``Surface`` at ``frame``."""
        seg = self.get_active_segment(frame)
        if not seg:
            return None
        font_main = get_font(self.font, size=self.font_size, bold=True)
        cx, cy = float(center[0]), float(center[1])
        if self.mode in ("pop_word", "single"):
            return self._draw_pop_word(surface.canvas, seg, frame, font_main, cx, cy, bg_pill)
        return self._draw_karaoke_line(surface.canvas, seg, frame, font_main, cx, cy, bg_pill)
