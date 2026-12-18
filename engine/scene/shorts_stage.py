"""
engine/scene/shorts_stage.py
Dynamic Asymmetric Split-Screen & Multi-Mode Shorts Stage Composer (9:16 Vertical).

Supports continuous or cut-driven switching between three high-retention modes
aligned to spoken phrases:
  - ``split``          : Top ~58-60% animation stage + bottom ~40-42% room/presenter stage
                         with the presenter's head/shoulders overlapping the split horizon.
  - ``full_visual``    : 100% animation / proof focus inside mobile safe margins.
  - ``full_character`` : 100% presenter focus for hooks, questions, and punchlines.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Optional, Tuple
import skia

__all__ = [
    "LANDSCAPE_SAFE_RECT",
    "SHORTS_MODES",
    "SHORTS_SAFE_RECT",
    "SHORTS_SPLIT_RATIO",
    "ShortsStageComposer",
    "ShortsStageSegment",
    "ShortsStageState",
]

SHORTS_MODES = ("split", "full_visual", "full_character")
SHORTS_SPLIT_RATIO = 0.585
# Clears YouTube/Reels/TikTok top header (~175px), right icons (~140px), bottom title/scrubber (~360px)
SHORTS_SAFE_RECT: Tuple[float, float, float, float] = (56.0, 175.0, 884.0, 1385.0)
LANDSCAPE_SAFE_RECT: Tuple[float, float, float, float] = (80.0, 60.0, 1760.0, 940.0)


def _clamp(v: float, lo: float = 0.0, hi: float = 1.0) -> float:
    return max(lo, min(hi, float(v)))


def _smoothstep(u: float) -> float:
    u = _clamp(u)
    return u * u * (3.0 - 2.0 * u)


@dataclass
class ShortsStageSegment:
    """Single timeline segment controlling Shorts composition mode."""

    mode: str
    start_s: float
    transition_s: Optional[float] = None
    label: str = ""


@dataclass(frozen=True)
class ShortsStageState:
    """Stateless evaluated Shorts stage geometry and blend factors at ``time_sec``."""

    time_sec: float
    mode: str
    split_y: float              # Logical Y horizon [0..1920]
    top_visible: bool
    bottom_visible: bool
    top_alpha: float
    bottom_alpha: float
    top_rect: Tuple[float, float, float, float]       # Safe stage bounds for animations
    caption_center: Tuple[float, float]               # Clear of mouth & platform UI
    character_pos: Tuple[float, float]                # World-space (cx, cy) offset for PuppetCharacter
    character_scale: float
    character_alpha: float


class ShortsStageComposer:
    """
    Deterministic multi-mode 9:16 stage orchestrator for modern talking-presenter Shorts.

    Evaluates cleanly at any ``time_sec`` so parallel ``-w auto`` workers and timeline
    scrubbing produce identical frames without mutable frame accumulation.
    """

    def __init__(
        self,
        logical_w: float = 1080.0,
        logical_h: float = 1920.0,
        split_ratio: float = SHORTS_SPLIT_RATIO,
        transition_s: float = 0.42,
        default_mode: str = "split",
        split_char_scale: float = 1.0,
        full_char_scale: float = 1.24,
        split_char_y: float = 615.0,
        full_char_y: float = 220.0,
    ) -> None:
        self.logical_w = float(logical_w)
        self.logical_h = float(logical_h)
        self.split_y_nominal = float(logical_h) * _clamp(split_ratio, 0.35, 0.75)
        self.transition_s = max(0.0, float(transition_s))
        self.default_mode = self._validate_mode(default_mode)
        self.split_char_scale = float(split_char_scale)
        self.full_char_scale = float(full_char_scale)
        self.split_char_y = float(split_char_y)
        self.full_char_y = float(full_char_y)
        self.segments: List[ShortsStageSegment] = []

    @staticmethod
    def _validate_mode(mode: str) -> str:
        key = str(mode).strip().lower()
        if key not in SHORTS_MODES:
            raise ValueError(f"Unknown Shorts mode {mode!r}. Expected one of {SHORTS_MODES}.")
        return key

    def add_segment(
        self,
        mode: str,
        start_s: Optional[float] = None,
        *,
        anchor_phrase: Optional[str] = None,
        timeline: Any = None,
        lead_ms: float = 70.0,
        transition_s: Optional[float] = None,
        cut_transition: Any = None,
        label: str = "",
    ) -> "ShortsStageComposer":
        """Schedules a composition mode switch at ``start_s`` or anchored onto ``anchor_phrase``."""
        m = self._validate_mode(mode)
        t_s = 0.0 if start_s is None else float(start_s)
        if anchor_phrase and timeline is not None and hasattr(timeline, "anchor"):
            f_idx = timeline.anchor(anchor_phrase, lead_sec=max(0.0, float(lead_ms)) / 1000.0)
            fps = float(getattr(timeline, "fps", 30) or 30)
            t_s = f_idx / fps
        seg = ShortsStageSegment(
            mode=m,
            start_s=max(0.0, t_s),
            transition_s=self.transition_s if transition_s is None else max(0.0, float(transition_s)),
            label=label or f"mode:{m}",
        )
        self.segments.append(seg)
        self.segments.sort(key=lambda s: s.start_s)

        if timeline is not None and cut_transition is not None and hasattr(cut_transition, "log_to_timeline"):
            cut_transition.log_to_timeline(timeline, t_s, label=seg.label)
        elif timeline is not None and len(self.segments) > 1 and hasattr(timeline, "register_cut"):
            timeline.register_cut(t_s, seg.label)
        return self

    def add_segments_from_beats(
        self,
        beats: List[Dict[str, Any]],
        timeline: Any = None,
    ) -> "ShortsStageComposer":
        """Populates mode switches from ``beat_sheet.json`` / spec beat dicts (``layout_mode``)."""
        for idx, b in enumerate(beats):
            mode = b.get("layout_mode") or b.get("mode")
            if not mode:
                continue
            self.add_segment(
                mode=str(mode),
                start_s=b.get("start_s", 0.0 if idx == 0 else None),
                anchor_phrase=b.get("anchor"),
                timeline=timeline,
                lead_ms=float(b.get("lead_ms", b.get("lead_sec", 0.07) * 1000.0)),
                transition_s=b.get("mode_transition_s"),
                label=str(b.get("id", f"beat_{idx}")),
            )
        return self

    def _mode_metrics(self, mode: str) -> Tuple[float, float, float, float, float]:
        """Returns (split_y, char_y_world, char_scale, char_alpha, caption_y) for ``mode``."""
        h = self.logical_h
        if mode == "full_visual":
            return (h, self.split_char_y + 520.0, self.split_char_scale * 0.9, 0.0, 1435.0)
        if mode == "full_character":
            return (0.0, self.full_char_y, self.full_char_scale, 1.0, 1435.0)
        # "split": asymmetric top ~58.5%, presenter lower half with head crossing split horizon
        split_y = self.split_y_nominal
        return (split_y, self.split_char_y, self.split_char_scale, 1.0, max(890.0, split_y - 145.0))

    def evaluate(self, time_sec: float) -> ShortsStageState:
        """Evaluates smooth interpolated stage geometry at ``time_sec``."""
        t = max(0.0, float(time_sec))
        if not self.segments:
            sy, cy, csc, ca, cap_y = self._mode_metrics(self.default_mode)
            mode_active = self.default_mode
        else:
            active_idx = 0
            for idx, seg in enumerate(self.segments):
                if t >= seg.start_s:
                    active_idx = idx
                else:
                    break
            cur = self.segments[active_idx]
            mode_active = cur.mode
            sy1, cy1, csc1, ca1, cap_y1 = self._mode_metrics(cur.mode)
            trans_s = self.transition_s if cur.transition_s is None else cur.transition_s
            if active_idx > 0 and trans_s > 1e-4 and (t - cur.start_s) < trans_s:
                prev = self.segments[active_idx - 1]
                sy0, cy0, csc0, ca0, cap_y0 = self._mode_metrics(prev.mode)
                u = _smoothstep((t - cur.start_s) / trans_s)
                sy = sy0 + (sy1 - sy0) * u
                cy = cy0 + (cy1 - cy0) * u
                csc = csc0 + (csc1 - csc0) * u
                ca = ca0 + (ca1 - ca0) * u
                cap_y = cap_y0 + (cap_y1 - cap_y0) * u
            else:
                sy, cy, csc, ca, cap_y = sy1, cy1, csc1, ca1, cap_y1

        sx, sy_safe, sw, sh_safe = SHORTS_SAFE_RECT
        top_bot = min(sy_safe + sh_safe, max(sy_safe + 40.0, sy - 40.0))
        top_rect = (sx, sy_safe, sw, max(40.0, top_bot - sy_safe))
        top_alpha = _clamp(sy / 160.0)
        bot_alpha = _clamp((self.logical_h - sy) / 160.0)
        return ShortsStageState(
            time_sec=t,
            mode=mode_active,
            split_y=round(sy, 2),
            top_visible=sy > 4.0,
            bottom_visible=sy < (self.logical_h - 4.0),
            top_alpha=round(top_alpha, 4),
            bottom_alpha=round(bot_alpha, 4),
            top_rect=tuple(round(v, 2) for v in top_rect),
            caption_center=(round(sx + sw * 0.5, 2), round(cap_y, 2)),
            character_pos=(0.0, round(cy, 2)),
            character_scale=round(csc, 2),
            character_alpha=round(ca, 4),
        )

    def render(
        self,
        scene: Any,
        time_sec: float,
        *,
        draw_top_bg: Optional[Callable[[Any, ShortsStageState], None]] = None,
        draw_top_content: Optional[Callable[[Any, ShortsStageState], None]] = None,
        draw_bottom_bg: Optional[Callable[[Any, ShortsStageState], None]] = None,
        character: Any = None,
        draw_caption: Optional[Callable[[Any, ShortsStageState], None]] = None,
        divider_color: Tuple[int, int, int] = (56, 189, 248),
        divider_glow: bool = True,
        head_shadow_alpha: float = 0.0,
    ) -> ShortsStageState:
        """
        Composites clipped top/bottom stage worlds, horizon divider + depth shadow,
        foreground overlapping presenter, and safe-zone caption pass.
        """
        state = self.evaluate(time_sec)
        surf = scene.screen
        canvas = surf.canvas
        sc = float(getattr(scene, "scale", 1.0) or 1.0)
        px_w = float(getattr(scene, "render_w", getattr(surf, "width", 1080)))
        px_h = float(getattr(scene, "render_h", getattr(surf, "height", 1920)))
        is_logical = bool(getattr(surf, "_is_logical_scaled", False))
        vx, vy = getattr(scene, "viewport_offset", (0.0, 0.0))
        if is_logical:
            clip_w = float(self.logical_w)
            clip_h = float(self.logical_h)
            split_clip_y = max(0.0, min(clip_h, state.split_y))
            sh_h = 90.0
        else:
            clip_w = px_w
            clip_h = px_h
            split_clip_y = max(0.0, min(clip_h, float(vy) + state.split_y * sc))
            sh_h = 90.0 * sc

        # 1. Top visual animation stage (clipped strictly to [0 .. split_y])
        if state.top_visible:
            canvas.save()
            canvas.clipRect(skia.Rect.MakeXYWH(0.0, 0.0, clip_w, split_clip_y))
            if draw_top_bg is not None:
                draw_top_bg(surf, state)
            if draw_top_content is not None:
                draw_top_content(surf, state)
            # Subtle horizon shadow just above split seam where character head crosses over
            if state.bottom_visible and state.character_alpha > 0.05 and head_shadow_alpha > 0.0:
                sh_grad = skia.GradientShader.MakeLinear(
                    points=[(0.0, max(0.0, split_clip_y - sh_h)), (0.0, split_clip_y)],
                    colors=[
                        skia.Color4f(0.0, 0.0, 0.0, 0.0),
                        skia.Color4f(0.0, 0.0, 0.0, _clamp(head_shadow_alpha) * state.character_alpha),
                    ],
                )
                canvas.drawRect(
                    skia.Rect.MakeXYWH(0.0, max(0.0, split_clip_y - sh_h), clip_w, sh_h),
                    skia.Paint(Shader=sh_grad),
                )
            canvas.restore()

        # 2. Bottom presenter room/studio stage (clipped strictly to [split_y .. H])
        if state.bottom_visible:
            canvas.save()
            canvas.clipRect(skia.Rect.MakeXYWH(0.0, split_clip_y, clip_w, max(0.0, clip_h - split_clip_y)))
            if draw_bottom_bg is not None:
                draw_bottom_bg(surf, state)
            canvas.restore()

        # 3. Crisp luminous split horizon line when both halves share the screen
        if state.top_visible and state.bottom_visible and state.split_y > 8.0 and state.split_y < (self.logical_h - 8.0):
            line_alpha = 0.78 * min(state.top_alpha, state.bottom_alpha)
            if is_logical:
                if divider_glow:
                    surf.draw_glow_line(
                        p1=(0.0, state.split_y),
                        p2=(self.logical_w, state.split_y),
                        color=divider_color,
                        width=2.4,
                        alpha=line_alpha,
                        white_core=True,
                    )
                else:
                    surf.draw_line(
                        color=divider_color,
                        p1=(0.0, state.split_y),
                        p2=(self.logical_w, state.split_y),
                        width=2.0,
                        alpha=line_alpha,
                    )
            elif divider_glow and hasattr(scene, "draw_glow_line"):
                scene.draw_glow_line(
                    p1=(0.0, state.split_y),
                    p2=(self.logical_w, state.split_y),
                    color=divider_color,
                    width=2.4,
                    alpha=line_alpha,
                    white_core=True,
                )
            elif hasattr(scene, "draw_line_logical"):
                scene.draw_line_logical(
                    color=divider_color,
                    p1=(0.0, state.split_y),
                    p2=(self.logical_w, state.split_y),
                    width=2.0,
                    alpha=line_alpha,
                )

        # 4. Foreground presenter drawn UNCLIPPED so head/shoulders cross the horizon cleanly
        if character is not None and state.character_alpha > 0.01:
            if hasattr(character, "scale"):
                character.scale = state.character_scale
            if hasattr(character, "x") and hasattr(character, "y"):
                character.x, character.y = state.character_pos
            elif hasattr(character, "pos"):
                character.pos = state.character_pos
            if hasattr(character, "opacity"):
                character.opacity = int(round(255.0 * state.character_alpha))
            character.draw(surf, getattr(scene, "camera", None))

        # 5. Safe-zone caption / overlay pass on top
        if draw_caption is not None:
            draw_caption(surf, state)
        return state
