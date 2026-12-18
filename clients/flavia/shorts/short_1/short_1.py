"""
Flávia Ceccato — Short 1: The Dunning-Kruger Effect & Metacognition
Aspect Ratio: 9:16 Mobile Vertical (1080x1920)
Path contains `/shorts/`, so `--draft` (720x1280) and `--master` (2160x3840) auto-configure 9:16.

Top-Studio Visual Polish:
  - Right bundled fonts & bold mobile sizing: `Oswald` bold top headings (`44-54pt`),
    `Inter` bold graph axis labels (`32-34pt`) & ticks (`24-26pt`), values (`38pt`), zero < 22px labels.
  - Generous box/pill padding (`>= 32-36px` all around) baked via `render_sdf_card`.
  - Exact data-space curve markers via `LineGraph.coords_to_world()` (`Peak` / `Dip` locked to curve).
  - Pure visual metaphors free of stray arrows, tiny unreadable loupe badges, or prose definitions.
  - True optical & geometric centering inside unobstructed screen zones (`x = 540.0`, exact vertical
    midpoints in `split` and `full_visual`) + motivated pivot camera choreography (`_pivot_cam`).
  - Phase 0 clean narration (`narration_clean.wav`) attached at `frame 0` (`trim_silence=False`).
"""

import json
import math
import os
import random
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import skia

# Depth-safe engine root discovery
_root = os.path.abspath(__file__)
while _root != os.path.dirname(_root):
    _root = os.path.dirname(_root)
    if os.path.isdir(os.path.join(_root, "engine")):
        if _root not in sys.path:
            sys.path.insert(0, _root)
        break

from clients.flavia._brand.palette import (
    COLOR_ACCENT_GOLD,
    COLOR_ALERT,
    COLOR_BG_CARD,
    COLOR_BG_VOID,
    COLOR_BORDER_SUBTLE,
    COLOR_BRAND_PRIMARY,
    COLOR_BRAND_SECONDARY,
    COLOR_SUCCESS,
    COLOR_TEXT_BODY,
    COLOR_TEXT_HERO,
    COLOR_TEXT_MUTED,
    to_hex,
)

HEX_PRIMARY = to_hex(COLOR_BRAND_PRIMARY)
HEX_SECONDARY = to_hex(COLOR_BRAND_SECONDARY)
HEX_SUCCESS = to_hex(COLOR_SUCCESS)
HEX_ALERT = to_hex(COLOR_ALERT)
from engine import GameScene
from engine.audio import AudioAnalyzer, SpeechSyncTrack
from engine.biology.human_anatomy import AnatomicalOrgan3D
from engine.camera import Camera2D
from engine.characters import Expression, MocapClip, PuppetCharacter, resolve_character_config
from engine.environment import MathGridBackground, NeuralNetworkBackground, resolve_background
from engine.geometry import Arrow
from engine.geometry.two_d import Circle2D
from engine.graphs import BarChart, LineGraph
from engine.physics.particles import PhysicsParticleField
from engine.scene import (
    CrossDissolveTransition,
    ShortsStageComposer,
    WhipPanTransition,
    ZoomCutTransition,
)
from engine.typesetting import Formula
from engine.ui import UIRenderer
from engine.ui.cards import render_sdf_card

SHORT_DIR = os.path.dirname(os.path.abspath(__file__))
AUDIO_CLEAN_PATH = os.path.join(SHORT_DIR, "audio", "narration_clean.wav")
LIPSYNC_PATH = os.path.join(SHORT_DIR, "audio", "narration_clean.lipsync.json")
TIMELINE_PATH = os.path.join(SHORT_DIR, "audio", "narration_timeline.json")
MOCAP_PATH = os.path.join(SHORT_DIR, "audio", "mocap.json")
BEAT_SHEET_PATH = os.path.join(SHORT_DIR, "beat_sheet.json")
FPS = 30
DURATION = 73.6321
TOTAL_FRAMES = int(math.ceil(DURATION * FPS))

# Exact horizontal center of 9:16 screen
CENTER_X = 540.0
WORLD_CX = 0.0


def _smoothstep01(x: float) -> float:
    """Cubic Hermite ease-in-out clamped to [0, 1]."""
    c = max(0.0, min(1.0, float(x)))
    return c * c * (3.0 - 2.0 * c)


def _sample_expression_weights_at(t: float, total_dur: float) -> dict:
    """Statelessly interpolates calm, beat-paced presenter mood weights with 1.4s crossfades."""
    anchors = (
        (0.0,  {Expression.NEUTRAL: 0.52, Expression.HAPPY: 0.48, Expression.SURPRISED: 0.00, Expression.THINKING: 0.00}),
        (8.80, {Expression.NEUTRAL: 0.74, Expression.HAPPY: 0.26, Expression.SURPRISED: 0.00, Expression.THINKING: 0.00}),
        (30.50, {Expression.NEUTRAL: 0.68, Expression.HAPPY: 0.14, Expression.SURPRISED: 0.08, Expression.THINKING: 0.10}),
        (46.36, {Expression.NEUTRAL: 0.58, Expression.HAPPY: 0.42, Expression.SURPRISED: 0.00, Expression.THINKING: 0.00}),
        (56.88, {Expression.NEUTRAL: 0.36, Expression.HAPPY: 0.64, Expression.SURPRISED: 0.00, Expression.THINKING: 0.00}),
        (max(58.0, total_dur), {Expression.NEUTRAL: 0.34, Expression.HAPPY: 0.66, Expression.SURPRISED: 0.00, Expression.THINKING: 0.00}),
    )
    fade_s = 1.4
    out = dict(anchors[0][1])
    for i in range(1, len(anchors)):
        t_b, w_b = anchors[i]
        u = _smoothstep01((t - (t_b - fade_s * 0.5)) / fade_s)
        if u > 0.0:
            out = {k: out[k] * (1.0 - u) + w_b[k] * u for k in out}
    return out


def _dk_curve_y(u: float) -> float:
    """Smooth Dunning-Kruger confidence curve [0..1] over competence u in [0..1]."""
    peak = 0.68 * math.exp(-((u - 0.16) ** 2) / 0.0085)
    valley = -0.26 * math.exp(-((u - 0.39) ** 2) / 0.018)
    rise = 0.66 * (1.0 / (1.0 + math.exp(-7.8 * (u - 0.58))))
    return max(0.02, min(1.0, 0.21 + peak + valley + rise - 0.15 * math.exp(-u * 6.5)))


def _draw_closed_form_sparks(
    surface, cx_px: float, cy_px: float, sc: float, dt_s: float,
    color: Tuple[int, int, int], seed: int, count: int = 28, spread: float = 210.0, alpha: float = 1.0,
) -> None:
    """Renders deterministic exponential-drag radial particle sparks strictly from ``dt_s``."""
    if dt_s < 0.0 or dt_s > 1.35 or alpha <= 0.01:
        return
    rng = random.Random(seed)
    life = max(0.0, 1.0 - dt_s / 1.35)
    drag = 0.92
    f_step = dt_s * 30.0
    disp = (1.0 - (drag ** f_step)) / (1.0 - drag) if f_step > 0 else 0.0
    for _ in range(count):
        ang = rng.uniform(0.0, math.tau)
        spd = rng.uniform(4.0, spread / 11.0) * sc
        px = cx_px + math.cos(ang) * spd * disp
        py = cy_px + math.sin(ang) * spd * disp
        rad = max(1.2, rng.uniform(2.0, 4.5) * sc * life)
        a = max(0.0, min(1.0, life * alpha))
        surface.draw_circle((*color[:3], int(255 * a)), (int(round(px)), int(round(py))), int(round(rad)))


class FlaviaShort1(GameScene):
    LOGICAL_W = 1080
    LOGICAL_H = 1920
    aspect_ratio = "9:16"
    fps = FPS
    duration = DURATION
    bg_color = COLOR_BG_VOID

    def __init__(self, **kwargs):
        kwargs.setdefault("width", self.LOGICAL_W)
        kwargs.setdefault("height", self.LOGICAL_H)
        kwargs.setdefault("fps", FPS)
        kwargs.setdefault("scene_length", TOTAL_FRAMES)
        super().__init__(**kwargs)
        self.scene_length = TOTAL_FRAMES

    def _span(self, phrase: str, fallback_s: float, fallback_e: float, after_sec: float = 0.0) -> Tuple[float, float, int, int]:
        """Resolves ``(start_s, end_s, start_frame, duration_frames)`` from Phase 0 timeline."""
        if self.timeline._narration is not None:
            sp = self.timeline._narration.find_phrase_span(phrase, after_sec=after_sec)
            if sp is not None:
                s_s, e_s = float(sp[0]), max(float(sp[0]) + 0.08, float(sp[1]))
                sf = max(0, int(round(s_s * self.fps)))
                df = max(2, int(round((e_s - s_s) * self.fps)))
                return (s_s, e_s, sf, df)
        sf = max(0, int(round(fallback_s * self.fps)))
        df = max(2, int(round((fallback_e - fallback_s) * self.fps)))
        return (fallback_s, fallback_e, sf, df)

    def _span_p(self, span: Tuple[float, float, int, int], t: float) -> float:
        """Eased ``[0..1]`` progress across ``[start_s .. end_s]``."""
        s_s, e_s, _, _ = span
        if t <= s_s:
            return 0.0
        if t >= e_s:
            return 1.0
        return self.ease_out3((t - s_s) / max(0.05, e_s - s_s))

    def _snappy_p(self, start_s: float, dur_s: float, t: float) -> float:
        """Normal snappy reveal envelope (`0.35s-0.80s`) starting at ``start_s``."""
        if t <= start_s:
            return 0.0
        return self.ease_out3(self.clamp((t - start_s) / max(0.15, dur_s)))

    def _bake_sdf_shell(
        self, width: int, height: int, border_color: Tuple[int, int, int],
        glow_alpha: float = 0.35, radius: float = 18.0, top_rgb: Optional[Tuple[int, int, int]] = None,
    ) -> Tuple[object, int]:
        """Pre-bakes a high-contrast directional-gradient SDF card shell with generous padding."""
        sc = float(self.scale)
        glow_pad = max(10, int(round(20 * sc)))
        w_px = max(24, int(round(width * sc)))
        h_px = max(24, int(round(height * sc)))
        t_col = top_rgb or (26, 36, 62)
        surf = render_sdf_card(
            width=w_px, height=h_px, corner_radius=float(radius * sc),
            bg_color=(*COLOR_BG_CARD, 240), border_color=(*border_color[:3], 245),
            border_width=max(1.8, 2.4 * sc), glow_pad=glow_pad,
            glow_color=border_color[:3], glow_alpha=glow_alpha, glow_width=float(glow_pad * 0.72),
            gradient=(t_col, COLOR_BG_VOID), gradient_angle=90.0, sheen_factor=0.16, top_rim=True,
        )
        return surf, glow_pad

    def _blit_sdf_shell(self, shell_tuple: Tuple[object, int], cx_l: float, cy_l: float, alpha: float, pop_scale: float = 1.0) -> None:
        """Blits pre-baked SDF shell centered at logical ``(cx_l, cy_l)`` with optional scale settle."""
        surf, _ = shell_tuple
        if surf is None or alpha <= 0.01:
            return
        sc = float(self.scale)
        w, h = surf.get_width(), surf.get_height()
        a_clamp = max(0.0, min(1.0, alpha))
        if abs(pop_scale - 1.0) <= 1e-3:
            surf.set_alpha(int(round(255.0 * a_clamp)))
            self.screen.blit(surf, (int(round(cx_l * sc - w * 0.5)), int(round(cy_l * sc - h * 0.5))))
            return
        canvas = self.screen.canvas
        snap = surf.surface.makeImageSnapshot()
        canvas.save()
        canvas.translate(cx_l * sc, cy_l * sc)
        canvas.scale(float(pop_scale), float(pop_scale))
        paint = skia.Paint(AntiAlias=True)
        if a_clamp < 1.0:
            paint.setAlpha(int(round(255.0 * a_clamp)))
        canvas.drawImage(snap, -w * 0.5, -h * 0.5, skia.SamplingOptions(skia.FilterMode.kLinear), paint)
        canvas.restore()

    def _draw_beat_headline(
        self, text: str, t: float, beat_id: str, sy: float, *,
        size: int = 50, color: Tuple[int, int, int] = COLOR_BRAND_PRIMARY,
    ) -> float:
        """Draws a beat heading with a crisp upward settle and sweeping studio accent rule."""
        a = self._beat_progress(beat_id, t, ramp_s=0.35)
        if a <= 0.01:
            return 0.0
        s_t = self.beat_windows[beat_id][0]
        p_in = self._snappy_p(s_t, 0.44, t)
        dy_in = (1.0 - p_in) * 14.0
        self.draw_text(
            text, pos=(CENTER_X, sy + 42.0 + dy_in),
            font="Oswald", size=size, color=color, anchor="center", bold=True, alpha=a * p_in, shadow=True,
        )
        p_rule = self._snappy_p(s_t + 0.08, 0.48, t)
        half_w = 88.0 * p_rule
        if half_w > 4.0:
            rule_y = sy + 88.0
            self.draw_glow_line(
                (CENTER_X - half_w, rule_y), (CENTER_X + half_w, rule_y),
                color=color, width=2.4, glow_width=8.0, alpha=0.82 * a * p_rule, white_core=True,
            )
        return a

    def setup(self) -> None:
        """Initializes studio backdrops, padded SDF cards, centered visuals, 3D brain, and audio."""
        self.auto_cue_sheet = True
        self.ui = UIRenderer(self, use_gl=True)
        self.stage_cam = Camera2D(screen_w=self.render_w, screen_h=self.render_h)
        self.stage_cam.zoom = self.scale

        # Clean studio backdrops (vignette=False, spotlight=False per all_of_maths standard)
        self.top_bg = MathGridBackground(
            width=self.render_w, height=self.render_h,
            bg_color=COLOR_BG_VOID, line_color=COLOR_BORDER_SUBTLE,
            cell_size=64, major_every=4, minor_opacity=0.11, major_opacity=0.22,
            scale=self.scale, vignette=False, spotlight=False,
        )
        self.synapse_bg = NeuralNetworkBackground(
            width=self.render_w, height=self.render_h,
            node_color=COLOR_BRAND_SECONDARY, edge_color=COLOR_BORDER_SUBTLE,
            pulse_color=COLOR_BRAND_PRIMARY, node_radius=2.2, node_opacity=0.45,
            count=52, center_clearance=0.26, flow_speed=0.45,
            transparent=True, scale=self.scale,
        )
        self.room_bg = resolve_background(
            "flavia", width=self.render_w, height=self.render_h, scale=self.scale,
        )
        self.ambient_dust = PhysicsParticleField(
            x=0.0, y=0.0, width=float(self.W), height=float(self.H),
            count=42, color=COLOR_BRAND_SECONDARY, alpha_range=(22, 66),
            size_range=(1.4, 3.4), speed_range=(8, 20), twinkle_speed=0.7, seed=42,
        )

        # Phase 0 narration alignment + clean audio attached at frame 0 (trim_silence=False)
        if os.path.exists(TIMELINE_PATH):
            self.timeline.load_narration(TIMELINE_PATH)
        audio_arg = AUDIO_CLEAN_PATH if os.path.exists(AUDIO_CLEAN_PATH) else None
        if audio_arg is not None and not getattr(self, "_is_worker_chunk", False):
            self.add_sound(audio_arg, start_frame=0, trim_silence=False)
        lipsync_arg = LIPSYNC_PATH if os.path.exists(LIPSYNC_PATH) else None
        timeline_arg = TIMELINE_PATH if os.path.exists(TIMELINE_PATH) else None
        self.analyzer = AudioAnalyzer(audio_path=audio_arg, fps=self.fps, idle_floor=0.06)
        self.speech_track = SpeechSyncTrack(
            audio_path=audio_arg, lipsync_json=lipsync_arg, transcript_json=timeline_arg,
            duration=DURATION, fps=60, auto_discover=bool(audio_arg),
        )
        self.mocap_clip = MocapClip.load(MOCAP_PATH) if os.path.exists(MOCAP_PATH) else None

        # Presenter rig
        cfg = resolve_character_config("flavia", "flavia")
        cfg.enable_25d = True
        cfg.drop_shadow = True
        self.character = PuppetCharacter(scale_factor=620, config=cfg, pos=(0.0, 610.0))

        # Dynamic 3-mode Shorts stage
        beat_data = json.loads(Path(BEAT_SHEET_PATH).read_text(encoding="utf-8"))
        self.beats = beat_data["beats"]
        self.stage = ShortsStageComposer(
            split_ratio=0.585, transition_s=0.45, default_mode="full_character",
            split_char_scale=1.0, full_char_scale=1.22, split_char_y=635.0, full_char_y=133.0,
        )
        t_map = {
            "whip_pan": WhipPanTransition(duration_frames=12),
            "zoom_cut": ZoomCutTransition(duration_frames=10),
            "crossfade": CrossDissolveTransition(duration_frames=12),
        }
        self.beat_windows: Dict[str, Tuple[float, float]] = {}
        start_times: List[Tuple[str, float]] = []
        for idx, b in enumerate(self.beats):
            trk = self.timeline.schedule_on_phrase(
                b["id"], b["anchor"], duration=2.5,
                lead_sec=float(b.get("lead_ms", 80)) / 1000.0,
                sfx="card_pop" if idx == 0 else None,
            )
            st_s = 0.0 if idx == 0 else float(trk.start_frame) / float(self.fps)
            start_times.append((b["id"], st_s))
            self.stage.add_segment(
                mode=b["layout_mode"], start_s=st_s,
                anchor_phrase=None if idx == 0 else b["anchor"],
                timeline=self.timeline, lead_ms=float(b.get("lead_ms", 80)),
                cut_transition=t_map.get(b.get("transition")), label=b["id"],
            )
        for i, (bid, st_s) in enumerate(start_times):
            en_s = start_times[i + 1][1] if (i + 1) < len(start_times) else DURATION
            self.beat_windows[bid] = (st_s, en_s)

        # Spoken Phrase Anchors
        self.sp_hook_open = self._span("Have you ever noticed", 0.0, 1.02)
        self.sp_hook_little = self._span("know very little", 2.18, 3.12)
        self.sp_hook_conf = self._span("extraordinary confidence", 6.84, 8.30)
        self.sp_dk = self._span("This phenomenon is known", 8.80, 11.48)
        self.sp_meta = self._span("metacognition", 15.68, 16.43)
        self.sp_limits = self._span("recognize its limitations", 20.00, 21.44)
        self.sp_pfc = self._span("The prefrontal cortex", 22.00, 22.98)
        self.sp_mon = self._span("self-monitoring", 26.62, 27.66)
        self.sp_err = self._span("error detection", 27.90, 28.54)
        self.sp_dec = self._span("decision making", 29.10, 30.00)
        self.sp_lack = self._span("When we lack knowledge", 30.50, 31.88)
        self.sp_perc = self._span("perceived competence", 41.74, 43.08)
        self.sp_actual = self._span("actual competence", 44.66, 45.76)
        self.sp_dist_open = self._span("But here is an important distinction", 46.36, 49.08)
        self.sp_not_mean = self._span("does not mean", 50.90, 51.96)
        self.sp_overconf = self._span("overconfident", 55.26, 56.30)
        self.sp_know = self._span("what we know", 60.92, 62.98)
        self.sp_dont = self._span("what we don't know", 65.38, 67.18)
        self.sp_crit = self._span("critical thinking", 70.12, 71.34)
        self.sp_life = self._span("lifelong learning", 72.10, 73.32)

        # Pre-baked SDF Gradient Shells with generous >= 28-36px padding on all sides
        self.shell_hook = self._bake_sdf_shell(790, 216, COLOR_BRAND_SECONDARY, glow_alpha=0.44, radius=22.0, top_rgb=(24, 34, 62))
        self.shell_dist = self._bake_sdf_shell(760, 196, COLOR_ALERT, glow_alpha=0.44, radius=22.0, top_rgb=(46, 20, 34))
        self.shell_pfc_idle = self._bake_sdf_shell(390, 96, COLOR_BORDER_SUBTLE, glow_alpha=0.14, radius=18.0, top_rgb=(20, 28, 48))
        self.shell_pfc_lit = (
            self._bake_sdf_shell(390, 96, COLOR_BRAND_SECONDARY, glow_alpha=0.52, radius=18.0, top_rgb=(20, 44, 72)),
            self._bake_sdf_shell(390, 96, COLOR_ALERT, glow_alpha=0.52, radius=18.0, top_rgb=(58, 22, 36)),
            self._bake_sdf_shell(390, 96, COLOR_SUCCESS, glow_alpha=0.52, radius=18.0, top_rgb=(18, 48, 38)),
        )
        self.shell_pill_gold = self._bake_sdf_shell(364, 94, COLOR_ACCENT_GOLD, glow_alpha=0.44, radius=47.0, top_rgb=(46, 36, 18))
        self.shell_pill_cyan = self._bake_sdf_shell(364, 94, COLOR_BRAND_SECONDARY, glow_alpha=0.44, radius=47.0, top_rgb=(20, 38, 66))

        # Beat 1: Hook Formula inside spacious padded card
        self.f_hook = Formula(
            f'#text(fill: rgb("{HEX_SECONDARY}"))[$\\text{{Low Skill}}$] $->$' + "\u00a0\u00a0" + f'#text(fill: rgb("{HEX_PRIMARY}"))[$\\text{{High Confidence}}$]',
            font_size=34, color=COLOR_TEXT_HERO, centered=True, x=WORLD_CX, y=-632.0,
        )

        # Beat 2: Centered LineGraph (`split` clear center y ~ 595 -> wy ~ -365, slight +36 x offset balances left Y-label)
        self.dk_graph = LineGraph(
            x=WORLD_CX + 38.0, y=-345.0, width=670, height=440,
            series=[{
                "func": _dk_curve_y, "color": COLOR_BRAND_PRIMARY, "name": "Confidence",
                "fill": True, "fill_colors": [COLOR_BRAND_PRIMARY, COLOR_BRAND_SECONDARY],
                "fill_alpha": 72, "line_width": 5.0, "glow": True,
            }],
            x_min=0.0, x_max=1.0, y_min=0.0, y_max=1.15,
            xticks=[0.0, 0.25, 0.50, 0.75, 1.0], yticks=[0.25, 0.50, 0.75, 1.0],
            x_label="Competence", y_label="Confidence", show_labels=True, exclude_negative=True,
            label_font_size=36, tick_font_size=26, label_offset=(44, 52),
            axis_color=COLOR_TEXT_MUTED, tick_color=COLOR_BORDER_SUBTLE,
            tick_label_color=COLOR_TEXT_BODY, axis_width=2.8, axis_extend_negative=14, show_formula=False,
        )
        # Exact mathematical Peak & Dip discovered directly from LineGraph
        dk_extrema = self.dk_graph.find_local_extrema(series_index=0)
        self.dk_peak_world = next(e.world for e in dk_extrema if e.kind == "max")
        self.dk_dip_world = next(e.world for e in dk_extrema if e.kind == "min")
        self.dk_orb = Circle2D(radius=12.0, color=COLOR_ACCENT_GOLD, fill=True, fill_opacity=1.0)
        self.f_dk_peak = Formula(f'#text(fill: rgb("{HEX_PRIMARY}"))[$\\text{{Peak}}$]', font_size=30, color=COLOR_ACCENT_GOLD, centered=True)
        self.f_dk_valley = Formula(f'#text(fill: rgb("{HEX_SECONDARY}"))[$\\text{{Dip}}$]', font_size=30, color=COLOR_BRAND_SECONDARY, centered=True)

        # Beat 3 (`full_visual`): Giant 3D Brain + Self-Reflection Orbit (zero stray arrows, centered across full height)
        self.brain_full = AnatomicalOrgan3D(
            organ="brain", center=(WORLD_CX, -235.0), size=620.0,
            yaw=24.0, pitch=-10.0, view_mode="hologram",
            show_compass=False, show_graticule=False, show_callouts=False,
        )
        self.meta_ring = Circle2D(x=WORLD_CX, y=-235.0, radius=310.0, color=COLOR_BRAND_SECONDARY, stroke_width=3.8, fill=False)
        self.meta_dot = Circle2D(x=WORLD_CX, y=-235.0, radius=14.0, color=COLOR_ACCENT_GOLD, fill=True, fill_opacity=1.0)
        self.f_meta_eq = Formula(
            f'#text(fill: rgb("{HEX_SECONDARY}"))[$\\text{{Self-Check}}$] $->$ #text(fill: rgb("{HEX_SUCCESS}"))[$\\text{{Spotting Limits}}$]',
            font_size=32, color=COLOR_TEXT_HERO, centered=True, x=WORLD_CX, y=545.0,
        )

        # Beat 4 (`split`): Prominent 3D Brain + 3 glowing Arrows -> well-padded SDF Executive Gauges centered around y=595
        self.brain_mini = AnatomicalOrgan3D(
            organ="brain", center=(-200.0, -355.0), size=305.0,
            yaw=-28.0, pitch=-8.0, view_mode="hologram",
            show_compass=False, show_graticule=False, show_callouts=False,
        )
        self.pfc_arrows = [
            Arrow(tail=(-95.0, -385.0), tip=(-30.0, -515.0), color=COLOR_BRAND_SECONDARY, stroke=3.2, head_len=13, head_width=9),
            Arrow(tail=(-90.0, -355.0), tip=(-30.0, -355.0), color=COLOR_ALERT, stroke=3.2, head_len=13, head_width=9),
            Arrow(tail=(-95.0, -325.0), tip=(-30.0, -195.0), color=COLOR_SUCCESS, stroke=3.2, head_len=13, head_width=9),
        ]

        # Beat 5 (`full_visual`): Huge Centered BarChart spanning y = 480..1240 (centered around y = 890)
        self.comp_chart = BarChart(
            x=WORLD_CX + 38.0, y=-75.0, width=700, height=700,
            values=[24.0, 92.0], labels=["Actual Skill", "Perceived"],
            colors=[COLOR_BRAND_SECONDARY, COLOR_BRAND_PRIMARY],
            y_min=0.0, y_max=105.0, bar_gap=0.38, show_values=True,
            value_font_size=38, value_color=COLOR_TEXT_HERO,
            label_font_size=36, tick_font_size=30,
            axis_color=COLOR_TEXT_MUTED, tick_label_color=COLOR_TEXT_BODY,
        )
        self.f_blind_eq = Formula(
            f'#text(fill: rgb("{HEX_PRIMARY}"))[$\\text{{Perceived}}$] $>$ #text(fill: rgb("{HEX_SECONDARY}"))[$\\text{{Actual}}$] $==>$' + "\u00a0\u00a0" + f'#text(fill: rgb("{HEX_ALERT}"))[$\\text{{Blind Spot}}$]',
            font_size=32, color=COLOR_TEXT_HERO, centered=True, x=WORLD_CX, y=465.0,
        )

        # Beat 6 (`full_character`): Spacious Distinction Card
        self.f_distinction = Formula(
            f'#text(fill: rgb("{HEX_SECONDARY}"))[$\\text{{Low Skill}}$] $!=$' + "\u00a0\u00a0" + f'#text(fill: rgb("{HEX_ALERT}"))[$\\text{{Overconfident}}$]',
            font_size=33, color=COLOR_TEXT_HERO, centered=True, x=WORLD_CX, y=-632.0,
        )

        # Beat 7 (`split`): Centered Epistemic Horizon centered around y = 550 + generous bottom badges clear of hair
        ring_cx, ring_cy = WORLD_CX, -405.0
        self.ring_inner = Circle2D(x=ring_cx, y=ring_cy, radius=80.0, color=COLOR_BRAND_PRIMARY, stroke_width=5.0, fill=True, fill_opacity=0.22)
        self.ring_outer = Circle2D(x=ring_cx, y=ring_cy, radius=192.0, color=COLOR_BRAND_SECONDARY, stroke_width=4.4, fill=True, fill_opacity=0.12)
        self.ring_arrows = [
            Arrow(tail=(ring_cx + 86.0 * math.cos(a), ring_cy + 86.0 * math.sin(a)),
                  tip=(ring_cx + 184.0 * math.cos(a), ring_cy + 184.0 * math.sin(a)),
                  color=COLOR_BRAND_SECONDARY, stroke=3.2, head_len=14, head_width=10)
            for a in (math.radians(-40), math.radians(40), math.radians(140), math.radians(-140))
        ]
        self.f_wisdom_eq = Formula(
            f'#text(fill: rgb("{HEX_PRIMARY}"))[$\\text{{Know}}$] $+$ #text(fill: rgb("{HEX_SECONDARY}"))[$\\text{{Recognize What You Don\'t Know}}$]',
            font_size=26, color=COLOR_TEXT_HERO, centered=True, x=WORLD_CX, y=-150.0,
        )

        # Passive cue logging
        self.timeline.log_popup("hook_paradox", self.sp_hook_conf[0], event_type="popup", label="Confidence Paradox")
        self.timeline.log_spark_reveal("dk_curve", self.sp_dk[0], label="DK LineGraph")
        self.timeline.log_popup("brain_loupe", self.sp_meta[0], event_type="popup", label="Metacognition Neural Scan")
        self.timeline.log_popup("blind_spot_eq", self.sp_perc[0], event_type="popup", label="Perceived > Actual")
        self.timeline.log_popup("wisdom_rings", self.sp_dont[0], event_type="popup", label="Epistemic Humility")

        if not getattr(self, "_is_worker_chunk", False):
            cues_dir = os.path.join(SHORT_DIR, "cues")
            self.timeline.export_cue_sheet(os.path.join(cues_dir, "cues.json"), title="FLAVIA_SHORT_1")
            self.timeline.export_cue_sheet(os.path.join(cues_dir, "cues.edl"), fmt="edl", title="FLAVIA_SHORT_1")

        self.enable_micro_motion(
            preset="subtle", amplitude=0.45,
            particle_field=self.ambient_dust, analyzer=self.analyzer, camera_drift=False,
        )

    def _beat_progress(self, beat_id: str, t: float, ramp_s: float = 0.40) -> float:
        """Returns smooth fade-in / fade-out envelope for ``beat_id``."""
        s, e = self.beat_windows[beat_id]
        if t < s or t >= e:
            return 0.0
        in_p = self.ease_out3(self.clamp((t - s) / max(0.05, ramp_s)))
        out_p = self.ease_out3(self.clamp((e - t) / 0.32))
        return min(in_p, out_p)

    def _pivot_cam(self, pivot_wx: float, pivot_wy: float, z_mul: float, pan_x: float = 0.0, pan_y: float = 0.0) -> Tuple[float, float, float]:
        """Keeps zoom centered strictly on ``(pivot_wx, pivot_wy)`` so visuals never creep into top headings."""
        k = 1.0 - 1.0 / max(1e-4, float(z_mul))
        return (pivot_wx * k + pan_x, pivot_wy * k + pan_y, z_mul)

    def _compute_stage_camera(self, t: float) -> Tuple[float, float, float]:
        """Motivated studio camera moves anchored at each centerpiece's own World pivot."""
        if t < self.beat_windows["reveal_dk_curve"][0]:
            return (0.0, 0.0, 1.0)
        if t < self.beat_windows["neuro_metacognition"][0]:
            p = self._span_p(self.sp_dk, t)
            z = 1.0 + 0.055 * math.sin(p * math.pi)
            return self._pivot_cam(WORLD_CX, -345.0, z)
        if t < self.beat_windows["pfc_triad"][0]:
            p_b = self.ease_out3(self.clamp((t - 11.98) / 3.0))
            p_rel = self._span_p(self.sp_limits, t)
            z = 1.0 + 0.065 * p_b * (1.0 - 0.5 * p_rel)
            return self._pivot_cam(WORLD_CX, -90.0, z)
        if t < self.beat_windows["blind_spot_gap"][0]:
            p_m = self._span_p(self.sp_mon, t)
            p_d = self._span_p(self.sp_dec, t)
            z = 1.0 + 0.045 * (p_m - 0.5 * p_d)
            return self._pivot_cam(WORLD_CX, -355.0, z)
        if t < self.beat_windows["distinction_pivot"][0]:
            p_pk = self._span_p(self.sp_perc, t)
            p_act = self._span_p(self.sp_actual, t)
            z = 1.0 + 0.06 * p_pk * (1.0 - 0.65 * p_act)
            return self._pivot_cam(WORLD_CX, -75.0, z, pan_x=14.0 * p_pk * (1.0 - p_act))
        if t < self.beat_windows["takeaway_closing"][0]:
            return (0.0, 0.0, 1.0)
        p_w = self._span_p(self.sp_dont, t)
        z = 1.05 - 0.05 * p_w
        return self._pivot_cam(WORLD_CX, -360.0, z)

    def _draw_formula_color_highlight(
        self, formula: Formula, hex_color: str, rgb: Tuple[int, int, int],
        p: float, alpha: float, cam: Camera2D,
    ) -> None:
        """Animates a glowing highlight around a Typst term with balanced vertical padding."""
        if p <= 0.01 or alpha <= 0.01:
            return
        bounds = formula.get_bounds_of_color(hex_color)
        if not bounds:
            return
        bx, by, bw, bh = bounds
        fw, fh = formula.get_width(), formula.get_height()
        pad_x, pad_y = 16.0, 11.0
        scale_h = 0.96 + 0.04 * p
        cx_box = formula.x - fw * 0.5 + bx + bw * 0.5
        cy_box = formula.y - fh * 0.5 + by + bh * 0.5
        half_bw = (bw * 0.5 + pad_x) * scale_h
        half_bh = (bh * 0.5 + pad_y) * scale_h
        p0 = cam.transform(cx_box - half_bw, cy_box - half_bh)
        p1 = cam.transform(cx_box + half_bw, cy_box + half_bh)
        sc = max(0.01, float(self.scale))
        self.draw_card(
            rect=(p0[0] / sc, p0[1] / sc, (p1[0] - p0[0]) / sc, (p1[1] - p0[1]) / sc),
            bg_color=COLOR_BG_CARD, border_color=rgb,
            border_radius=14, border_width=2.4, alpha=0.56 * p * alpha,
        )

    def _draw_hook_overlay(self, t: float, frame: int) -> None:
        """Beat 1 (`full_character`): Generously padded centered SDF box + anchored writing Formula."""
        a = self._beat_progress("hook_question", t, ramp_s=0.35)
        if a <= 0.01:
            return
        sc = self.scale
        # Settle shell + title cleanly before f_hook starts spark-writing at frame 10 (0.33s)
        p_open = self._snappy_p(0.0, 0.30, t)
        lift_y = (1.0 - p_open) * 14.0
        pop_sc = 0.96 + 0.04 * p_open
        card_cy = 258.0 + lift_y

        _draw_closed_form_sparks(self.screen, CENTER_X * sc, card_cy * sc, sc, t, COLOR_BRAND_PRIMARY, seed=101, count=34, alpha=a)
        if t >= self.sp_hook_conf[0]:
            _draw_closed_form_sparks(self.screen, CENTER_X * sc, card_cy * sc, sc, t - self.sp_hook_conf[0], COLOR_ACCENT_GOLD, seed=102, count=28, alpha=a)

        self._blit_sdf_shell(self.shell_hook, CENTER_X, card_cy, alpha=0.96 * a, pop_scale=pop_sc)
        self.draw_text(
            "THE CONFIDENCE PARADOX", pos=(CENTER_X, card_cy - 44.0),
            font="Oswald", size=44, color=COLOR_TEXT_HERO, anchor="center", bold=True, alpha=a * p_open, shadow=True,
        )

        p_conf = self._snappy_p(self.sp_hook_conf[0], 0.50, t)
        self.f_hook.y = (card_cy + 46.0) - 960.0
        self._draw_formula_color_highlight(self.f_hook, HEX_PRIMARY, COLOR_ACCENT_GOLD, p_conf, a, self.camera)
        self.f_hook.opacity = int(255 * a)
        self.f_hook.write(self.screen, frame, self.sp_hook_open[2] + 10, 22, camera=self.camera)

    def _draw_dk_curve_beat(self, t: float, frame: int, state) -> None:
        """Beat 2 (`split`): Centered LineGraph + strictly sequential post-draw Peak/Dip highlights & labels."""
        a = self._draw_beat_headline("THE DUNNING-KRUGER EFFECT", t, "reveal_dk_curve", state.top_rect[1], size=50, color=COLOR_BRAND_PRIMARY)
        if a <= 0.01:
            return
        b_start, b_end = self.beat_windows["reveal_dk_curve"]
        avail = max(1.8, b_end - b_start)
        # Phase 1: Draw entire DK graph completely before highlighting extrema
        draw_s = b_start + 0.05
        draw_dur = min(1.20, avail * 0.40)
        t_drawn = draw_s + draw_dur
        if t <= draw_s:
            reveal = 0.0
        elif t >= t_drawn:
            reveal = 1.0
        else:
            reveal = self.ease_out3((t - draw_s) / max(0.1, draw_dur))

        self.dk_graph.progress = max(0.02, reveal)
        self.dk_graph.opacity = int(255 * a)
        self.dk_graph.draw(self.screen, camera=self.stage_cam)

        u_tip = max(0.01, min(1.0, reveal))
        self.dk_orb.x, self.dk_orb.y = self.dk_graph.coords_to_world(u_tip, _dk_curve_y(u_tip))
        self.dk_orb.opacity = int(255 * a)
        self.dk_orb.draw(self.screen, camera=self.stage_cam)
        sc = max(0.01, float(self.scale))
        tip_px = self.stage_cam.transform(self.dk_orb.x, self.dk_orb.y)
        self.draw_glow_circle((tip_px[0] / sc, tip_px[1] / sc), radius=5.0, glow_radius=18.0, color=COLOR_ACCENT_GOLD, alpha=0.85 * a)

        # Sequential post-draw cadence: Peak pin -> Peak label -> Dip pin -> Dip label
        if t < t_drawn:
            return
        t_pk_pin = t_drawn + 0.04
        t_pk_lbl = t_pk_pin + 0.22
        t_dp_pin = t_pk_lbl + 0.34
        t_dp_lbl = t_dp_pin + 0.22
        lbl_frames = max(6, int(round(0.26 * self.fps)))

        pk_wx, pk_wy = self.dk_peak_world
        dp_wx, dp_wy = self.dk_dip_world
        for t_pin, t_lbl, wx, wy, col, lbl_f, stem_h, lbl_off in (
            (t_pk_pin, t_pk_lbl, pk_wx, pk_wy, COLOR_ACCENT_GOLD, self.f_dk_peak, 24.0, 54.0),
            (t_dp_pin, t_dp_lbl, dp_wx, dp_wy, COLOR_BRAND_SECONDARY, self.f_dk_valley, 46.0, 76.0),
        ):
            if t < t_pin:
                continue
            pin_p = self.ease_out3(self.clamp((t - t_pin) / 0.22))
            pt_px = self.stage_cam.transform(wx, wy)
            pt_top = self.stage_cam.transform(wx, wy - stem_h * pin_p)
            self.draw_glow_line((pt_px[0] / sc, pt_px[1] / sc), (pt_top[0] / sc, pt_top[1] / sc), color=col, width=2.0, glow_width=6.0, alpha=0.75 * a * pin_p, white_core=True)
            self.draw_glow_circle((pt_px[0] / sc, pt_px[1] / sc), radius=5.5 * pin_p, glow_radius=15.0, color=col, alpha=0.95 * a * pin_p)
            f_lbl_start = int(round(t_lbl * self.fps))
            if frame >= f_lbl_start:
                lbl_f.x = wx
                lbl_f.y = wy - lbl_off
                lbl_f.opacity = int(255 * a)
                lbl_f.write(self.screen, frame, f_lbl_start, lbl_frames, camera=self.stage_cam)

    def _draw_neuro_beat(self, t: float, frame: int, state) -> None:
        """Beat 3 (`full_visual`): Giant centered 3D Brain + orbit + studio circular optical loupe."""
        a = self._draw_beat_headline("METACOGNITION", t, "neuro_metacognition", state.top_rect[1], size=54, color=COLOR_BRAND_SECONDARY)
        if a <= 0.01:
            return
        s_t = self.beat_windows["neuro_metacognition"][0]

        self.draw_studio_glow(center=(CENTER_X, 725.0), radius=(420.0, 360.0), color=COLOR_BRAND_SECONDARY, intensity=0.45 * a)

        ring_p = self._snappy_p(s_t + 0.3, 0.85, t)
        self.meta_ring.opacity = int(175 * a * ring_p)
        self.meta_ring.draw(self.screen, camera=self.stage_cam)

        # Dual counter-rotating telemetry rings + subtle cortical neural wave pulse
        sc = max(0.01, float(self.scale))
        c_brain_px = self.stage_cam.transform(WORLD_CX, -235.0)
        cam_ratio = self.stage_cam.zoom / sc
        canvas_n = self.screen.canvas
        r_outer_px = 328.0 * sc * cam_ratio
        r_inner_px = 290.0 * sc * cam_ratio
        canvas_n.drawCircle(c_brain_px[0], c_brain_px[1], r_outer_px, skia.Paint(
            Color4f=skia.Color4f(COLOR_BRAND_SECONDARY[0] / 255.0, COLOR_BRAND_SECONDARY[1] / 255.0, COLOR_BRAND_SECONDARY[2] / 255.0, 0.45 * a * ring_p),
            AntiAlias=True, Style=skia.Paint.kStroke_Style, StrokeWidth=2.2 * sc,
            PathEffect=skia.DashPathEffect.Make([18.0 * sc, 12.0 * sc], -(t - s_t) * 34.0 * sc),
        ))
        canvas_n.drawCircle(c_brain_px[0], c_brain_px[1], r_inner_px, skia.Paint(
            Color4f=skia.Color4f(COLOR_BRAND_PRIMARY[0] / 255.0, COLOR_BRAND_PRIMARY[1] / 255.0, COLOR_BRAND_PRIMARY[2] / 255.0, 0.34 * a * ring_p),
            AntiAlias=True, Style=skia.Paint.kStroke_Style, StrokeWidth=1.8 * sc,
            PathEffect=skia.DashPathEffect.Make([10.0 * sc, 16.0 * sc], (t - s_t) * 26.0 * sc),
        ))
        wave_u = ((t - s_t) / 2.2) % 1.0
        r_wave_px = (120.0 + 185.0 * wave_u) * sc * cam_ratio
        canvas_n.drawCircle(c_brain_px[0], c_brain_px[1], r_wave_px, skia.Paint(
            Color4f=skia.Color4f(COLOR_BRAND_SECONDARY[0] / 255.0, COLOR_BRAND_SECONDARY[1] / 255.0, COLOR_BRAND_SECONDARY[2] / 255.0, 0.28 * (1.0 - wave_u) * a * ring_p),
            AntiAlias=True, Style=skia.Paint.kStroke_Style, StrokeWidth=2.4 * sc,
        ))

        ang = (t - s_t) * 1.45
        self.meta_dot.x = WORLD_CX + 310.0 * math.cos(ang)
        self.meta_dot.y = -235.0 + 310.0 * math.sin(ang)
        self.meta_dot.opacity = int(255 * a * ring_p)
        self.meta_dot.draw(self.screen, camera=self.stage_cam)

        # Continuous steady orbital rotation so brain cortex keeps evolving across the full beat
        self.brain_full.yaw = 50.0 + (t - s_t) * 5.2
        self.brain_full.pitch = -8.0 + 3.5 * math.sin(t * 1.35)
        self.brain_full.alpha = a
        self.brain_full.draw(self.screen, camera=self.stage_cam)

        # Snapshot clean sculpted 3D cortex before adding source-target glow/nodes so zoomed lens stays crystal clear
        clean_brain_snap = self.screen.surface.makeImageSnapshot() if getattr(self.screen, "surface", None) is not None else None

        # Studio Prefrontal Synapse Activation Constellation at target focus (restored on small target circle)
        p_loupe = self._snappy_p(self.sp_meta[0], 0.95, t)
        p_scan = self._snappy_p(self.sp_meta[0], 0.55, t)
        focus_wx = WORLD_CX + 78.0 - 16.0 * p_scan
        focus_wy = -342.0 + 8.0 * p_scan
        sc = max(0.01, float(self.scale))
        if p_scan > 0.02:
            pulse = 0.78 + 0.22 * math.sin((t - self.sp_meta[0]) * 4.2)
            nodes_w = [
                (focus_wx, focus_wy),
                (focus_wx - 28.0, focus_wy - 22.0),
                (focus_wx + 32.0, focus_wy - 16.0),
                (focus_wx + 22.0, focus_wy + 26.0),
                (focus_wx - 34.0, focus_wy + 20.0),
            ]
            # Glowing cortical hotspot aura
            fx_px, fy_px = self.stage_cam.transform(focus_wx, focus_wy)
            self.draw_studio_glow(center=(fx_px / sc, fy_px / sc), radius=(95.0, 95.0), color=COLOR_BRAND_SECONDARY, intensity=0.52 * a * p_scan * pulse)
            # Synaptic pathway filaments + multi-tier luminous nodes
            pts_px = [self.stage_cam.transform(nx, ny) for nx, ny in nodes_w]
            hub = (pts_px[0][0] / sc, pts_px[0][1] / sc)
            for idx_n in range(1, len(pts_px)):
                np_pt = (pts_px[idx_n][0] / sc, pts_px[idx_n][1] / sc)
                self.draw_glow_line(hub, np_pt, color=COLOR_BRAND_SECONDARY, width=1.8, glow_width=7.5, alpha=0.72 * a * p_scan, white_core=True)
                self.draw_glow_circle(np_pt, radius=3.6, glow_radius=12.0, color=COLOR_BRAND_SECONDARY, alpha=0.88 * a * p_scan, pulse=pulse)
            self.draw_glow_circle(hub, radius=5.2, glow_radius=18.0, color=COLOR_ACCENT_GOLD, alpha=0.95 * a * p_scan, pulse=pulse)

        # Studio Optical Loupe with circular outer-tangent beam + unobstructed high-clarity zoom + perimeter optical scales
        if p_loupe > 0.02:
            src_x, src_y = self.stage_cam.transform(focus_wx, focus_wy)
            p_zoom = self._snappy_p(self.sp_meta[0] + 0.15, 1.10, t)
            live_zoom = 1.45 + 0.45 * p_zoom
            self.draw_magnifying_loupe(
                source_pos=(src_x / sc, src_y / sc),
                center=(CENTER_X, 1255.0),
                radius=156.0, zoom=live_zoom, source=clean_brain_snap,
                bezel_style="tactical", reticle_color="cyan",
                glare_alpha=0.55, label=None, subtitle=None, progress=p_loupe, scan_phase=(t - self.sp_meta[0]) * 1.4, alpha=a,
            )

        self.f_meta_eq.opacity = int(255 * a)
        self.f_meta_eq.write(self.screen, frame, self.sp_limits[2], 18, camera=self.stage_cam)

    def _draw_pfc_triad_beat(self, t: float, frame: int, state) -> None:
        """Beat 4 (`split`): Centered 3D Brain + 3 animated Arrows + traveling signal pulses + SDF badges."""
        a = self._draw_beat_headline("PREFRONTAL CORTEX", t, "pfc_triad", state.top_rect[1], size=50, color=COLOR_BRAND_PRIMARY)
        if a <= 0.01:
            return
        _, sy, _, _ = state.top_rect
        s_t = self.beat_windows["pfc_triad"][0]

        self.draw_studio_glow(center=(CENTER_X - 200.0, sy + 430.0), radius=(200.0, 200.0), color=COLOR_BRAND_SECONDARY, intensity=0.38 * a)
        self.brain_mini.yaw = -28.0 + (t - s_t) * 16.0
        self.brain_mini.alpha = a
        self.brain_mini.draw(self.screen, camera=self.stage_cam)

        p_arrows = self._snappy_p(self.sp_pfc[0], 0.90, t)
        nodes = [
            (self.sp_mon, sy + 270.0, "SELF-MONITORING", COLOR_BRAND_SECONDARY),
            (self.sp_err, sy + 430.0, "ERROR DETECTION", COLOR_ALERT),
            (self.sp_dec, sy + 590.0, "DECISION MAKING", COLOR_SUCCESS),
        ]
        node_cx = CENTER_X + 180.0
        sc = max(0.01, float(self.scale))
        for idx, (sp, ly, lbl, col) in enumerate(nodes):
            lit = self._snappy_p(sp[0], 0.45, t)
            arr = self.pfc_arrows[idx]
            arr.progress = max(0.04, p_arrows if lit <= 0.01 else max(p_arrows, lit))
            arr.opacity = int(255 * a * (0.45 + 0.55 * lit))
            arr.draw(self.screen, camera=self.stage_cam)

            # Luminous neural impulse packet traveling from brain along shaft when node fires
            if 0.0 < (t - sp[0]) < 0.55:
                u_sig = self.clamp((t - sp[0]) / 0.45)
                tx = arr.tail[0] + (arr.tip[0] - arr.tail[0]) * u_sig
                ty = arr.tail[1] + (arr.tip[1] - arr.tail[1]) * u_sig
                sig_px = self.stage_cam.transform(tx, ty)
                self.draw_glow_circle((sig_px[0] / sc, sig_px[1] / sc), radius=5.0, glow_radius=16.0, color=col, alpha=a * (1.0 - 0.35 * u_sig))

            if lit > 0.01 and t <= sp[1] + 1.0:
                _draw_closed_form_sparks(self.screen, node_cx * self.scale, ly * self.scale, self.scale, t - sp[0], col, seed=int(ly), count=16, spread=105.0, alpha=a)

            pop_badge = 1.0 + 0.04 * math.sin(lit * math.pi)
            self._blit_sdf_shell(self.shell_pfc_lit[idx] if lit > 0.35 else self.shell_pfc_idle, node_cx, ly, alpha=(0.65 + 0.34 * lit) * a, pop_scale=pop_badge)
            self.draw_text(lbl, pos=(node_cx, ly), font="Inter", size=24, color=col if lit > 0.35 else COLOR_TEXT_BODY, anchor="center", bold=True, alpha=a)

    def _draw_blind_spot_beat(self, t: float, frame: int, state) -> None:
        """Beat 5 (`full_visual`): Animated BarChart + live baseline + glowing +68 Blind Spot Gap comparator."""
        a = self._draw_beat_headline("THE SKILL BLIND SPOT", t, "blind_spot_gap", state.top_rect[1], size=52, color=COLOR_TEXT_HERO)
        if a <= 0.01:
            return
        s_t = self.beat_windows["blind_spot_gap"][0]
        sc = max(0.01, float(self.scale))

        base_in = self._snappy_p(self.sp_lack[0], 0.90, t)
        # Animated illusory self-estimate drift during lack-of-skill clause before the full surge at sp_perc
        overshoot = self._span_p(self.sp_perc, t)
        if t < self.sp_perc[0] and base_in > 0.85:
            drift_p = self.clamp((t - (self.sp_lack[0] + 1.0)) / max(1.0, self.sp_perc[0] - (self.sp_lack[0] + 1.0)))
            val_perc = 24.0 + 18.0 * drift_p + 6.5 * math.sin((t - s_t) * 2.4) * drift_p
        else:
            start_v = 24.0 + 18.0 + 6.5 * math.sin((self.sp_perc[0] - s_t) * 2.4)
            val_perc = start_v + (92.0 - start_v) * overshoot
        self.comp_chart.values = [24.0, round(val_perc)]
        self.comp_chart.progress = max(0.04, base_in)
        self.comp_chart.opacity = int(255 * a)
        self.comp_chart.draw(self.screen, camera=self.stage_cam)

        # Ambient upward luminous scan glow behind BarChart keeping 31-45s visually alive (>0.8% delta)
        w_perc_mid = self.comp_chart.coords_to_world(1.5, min(92.0, 12.0 + 78.0 * (((t - s_t) * 0.62) % 1.0)))
        w_act_mid = self.comp_chart.coords_to_world(0.5, 12.0 + 65.0 * (((t - s_t) * 0.48 + 0.35) % 1.0))
        p_pm = self.stage_cam.transform(*w_perc_mid)
        p_am = self.stage_cam.transform(*w_act_mid)
        self.draw_studio_glow(center=(p_pm[0] / sc, p_pm[1] / sc), radius=(145.0, 115.0), color=COLOR_BRAND_PRIMARY, intensity=0.44 * a * base_in)
        self.draw_studio_glow(center=(p_am[0] / sc, p_am[1] / sc), radius=(120.0, 95.0), color=COLOR_BRAND_SECONDARY, intensity=0.28 * a * base_in)

        # Clean baseline guide & dynamic +68 Gap Comparator in the center channel between bars
        p_guide = self._snappy_p(self.sp_lack[0] + 0.85, 0.75, t)
        if p_guide > 0.02:
            w_act_top = self.comp_chart.coords_to_world(0.5, 24.0)
            w_gap_bot = self.comp_chart.coords_to_world(1.0, 24.0)
            w_gap_top = self.comp_chart.coords_to_world(1.0, max(24.0, val_perc))
            w_perc_top = self.comp_chart.coords_to_world(1.5, max(24.0, val_perc))
            w_ceil_top = self.comp_chart.coords_to_world(1.5, 92.0)
            p_al = self.stage_cam.transform(*w_act_top)
            p_bl = self.stage_cam.transform(*w_gap_bot)
            p_gt = self.stage_cam.transform(*w_gap_top)
            p_pt = self.stage_cam.transform(*w_perc_top)
            p_ct = self.stage_cam.transform(*w_ceil_top)
            canvas = self.screen.canvas
            # Animated dashed 24 baseline crossing smoothly into Perceived column
            dash_p = skia.Paint(
                Color4f=skia.Color4f(COLOR_BRAND_SECONDARY[0] / 255.0, COLOR_BRAND_SECONDARY[1] / 255.0, COLOR_BRAND_SECONDARY[2] / 255.0, 0.72 * a * p_guide),
                AntiAlias=True, Style=skia.Paint.kStroke_Style, StrokeWidth=2.6 * sc,
                PathEffect=skia.DashPathEffect.Make([11.0 * sc, 7.0 * sc], -(t - s_t) * 42.0 * sc),
            )
            canvas.drawLine(p_al[0] + 85.0 * sc, p_al[1], p_pt[0] - 85.0 * sc, p_al[1], dash_p)

            # Live exploratory scan bracket & rising blind-spot ceiling pulse prior to final +68 surge
            if overshoot <= 0.08:
                sweep_u = ((t - s_t) * 0.58) % 1.0
                sweep_y = p_bl[1] + (p_ct[1] - p_bl[1]) * sweep_u
                canvas.drawLine(p_bl[0], p_bl[1], p_bl[0], p_ct[1], skia.Paint(
                    Color4f=skia.Color4f(COLOR_BRAND_PRIMARY[0] / 255.0, COLOR_BRAND_PRIMARY[1] / 255.0, COLOR_BRAND_PRIMARY[2] / 255.0, 0.52 * a * p_guide),
                    AntiAlias=True, Style=skia.Paint.kStroke_Style, StrokeWidth=2.4 * sc,
                    PathEffect=skia.DashPathEffect.Make([10.0 * sc, 7.0 * sc], -(t - s_t) * 38.0 * sc),
                ))
                canvas.drawLine(p_bl[0], sweep_y, p_pt[0] + 65.0 * sc, sweep_y, skia.Paint(
                    Color4f=skia.Color4f(COLOR_ACCENT_GOLD[0] / 255.0, COLOR_ACCENT_GOLD[1] / 255.0, COLOR_ACCENT_GOLD[2] / 255.0, 0.72 * (1.0 - 0.5 * sweep_u) * a * p_guide),
                    AntiAlias=True, Style=skia.Paint.kStroke_Style, StrokeWidth=2.4 * sc,
                    PathEffect=skia.DashPathEffect.Make([10.0 * sc, 6.0 * sc], -(t - s_t) * 44.0 * sc),
                ))
                self.draw_studio_glow(center=(p_pt[0] / sc, sweep_y / sc), radius=(150.0, 58.0), color=COLOR_ACCENT_GOLD, intensity=0.45 * a * p_guide)

            # Vertical Blind Spot Gap bar + flowing tracer bead + sweeping glow + glowing +delta badge
            if overshoot > 0.08:
                self.draw_glow_line((p_bl[0] / sc, p_bl[1] / sc), (p_gt[0] / sc, p_gt[1] / sc), color=COLOR_ALERT, width=3.2, glow_width=12.0, alpha=0.92 * a * overshoot, white_core=True)
                self.draw_glow_circle((p_bl[0] / sc, p_bl[1] / sc), radius=4.5, glow_radius=14.0, color=COLOR_BRAND_SECONDARY, alpha=0.92 * a * overshoot)
                self.draw_glow_circle((p_gt[0] / sc, p_gt[1] / sc), radius=5.5, glow_radius=18.0, color=COLOR_ALERT, alpha=0.95 * a * overshoot)
                gap_bead_u = ((t - self.sp_perc[0]) * 0.72) % 1.0
                bead_y = (p_bl[1] + (p_gt[1] - p_bl[1]) * gap_bead_u) / sc
                self.draw_studio_glow(center=(p_bl[0] / sc, bead_y), radius=(125.0, 95.0), color=COLOR_ALERT, intensity=0.42 * a * overshoot)
                self.draw_glow_circle((p_bl[0] / sc, bead_y), radius=5.5, glow_radius=18.0, color=COLOR_ACCENT_GOLD, alpha=0.92 * a * overshoot)
                # Animated Perceived ceiling tick bridging Gap bar to Perceived bar edge
                canvas.drawLine(p_gt[0], p_gt[1], p_pt[0] + 60.0 * sc, p_gt[1], skia.Paint(
                    Color4f=skia.Color4f(COLOR_ALERT[0] / 255.0, COLOR_ALERT[1] / 255.0, COLOR_ALERT[2] / 255.0, 0.80 * a * overshoot),
                    AntiAlias=True, Style=skia.Paint.kStroke_Style, StrokeWidth=2.6 * sc,
                    PathEffect=skia.DashPathEffect.Make([10.0 * sc, 6.0 * sc], -(t - s_t) * 40.0 * sc),
                ))
                delta_val = int(round(val_perc - 24.0))
                if delta_val >= 8:
                    mid_y = (p_bl[1] + p_gt[1]) * 0.5 / sc
                    gap_y = mid_y - 22.0 if delta_val < 20 else mid_y
                    gap_x = p_bl[0] / sc
                    gap_txt = f"+{delta_val} GAP"
                    gtw, gth = self.measure_text(gap_txt, font="Oswald", size=28)
                    bw_g, bh_g = gtw + 26.0, gth + 14.0
                    self.draw_card(
                        rect=(gap_x - bw_g * 0.5, gap_y - bh_g * 0.5, bw_g, bh_g),
                        bg_color=COLOR_BG_VOID, border_color=COLOR_ALERT,
                        border_radius=10, border_width=2.0, alpha=0.94 * a * overshoot,
                    )
                    self.draw_text(
                        gap_txt, pos=(gap_x, gap_y),
                        font="Oswald", size=28, color=COLOR_ALERT, anchor="center", bold=True, alpha=a * overshoot, shadow=True,
                    )

        p_spot = self._snappy_p(self.sp_actual[0], 0.55, t)
        self._draw_formula_color_highlight(self.f_blind_eq, HEX_ALERT, COLOR_ALERT, p_spot, a, self.stage_cam)
        self.f_blind_eq.opacity = int(255 * a)
        self.f_blind_eq.write(self.screen, frame, self.sp_perc[2], 18, camera=self.stage_cam)

    def _draw_distinction_overlay(self, t: float, frame: int) -> None:
        """Beat 6 (`full_character`): Generously padded Distinction SDF card + anchored writing Formula."""
        a = self._beat_progress("distinction_pivot", t, ramp_s=0.35)
        if a <= 0.01:
            return
        # Settle card before f_distinction begins spark-writing (+0.40s after sp_dist_open)
        p_open = self._snappy_p(self.sp_dist_open[0], 0.36, t)
        lift_y = (1.0 - p_open) * 14.0
        pop_sc = 0.96 + 0.04 * p_open
        card_cy = 256.0 + lift_y
        sc = self.scale
        if t >= self.sp_dist_open[0]:
            _draw_closed_form_sparks(self.screen, CENTER_X * sc, card_cy * sc, sc, t - self.sp_dist_open[0], COLOR_BRAND_SECONDARY, seed=601, count=34, alpha=a)
        if t >= self.sp_overconf[0]:
            _draw_closed_form_sparks(self.screen, CENTER_X * sc, card_cy * sc, sc, t - self.sp_overconf[0], COLOR_ALERT, seed=602, count=28, alpha=a)

        self._blit_sdf_shell(self.shell_dist, CENTER_X, card_cy, alpha=0.96 * a, pop_scale=pop_sc)
        self.draw_text("KEY DISTINCTION", pos=(CENTER_X, card_cy - 44.0), font="Oswald", size=34, color=COLOR_ALERT, anchor="center", bold=True, alpha=a * p_open, shadow=True)

        p_hl = self._snappy_p(self.sp_overconf[0], 0.50, t)
        self.f_distinction.y = (card_cy + 38.0) - 960.0
        self._draw_formula_color_highlight(self.f_distinction, HEX_ALERT, COLOR_ALERT, p_hl, a, self.camera)
        self.f_distinction.opacity = int(255 * a)
        self.f_distinction.write(self.screen, frame, self.sp_dist_open[2] + 12, 20, camera=self.camera)

    def _draw_takeaway_beat(self, t: float, frame: int, state) -> None:
        """Beat 7 (`split`): Centered Epistemic Horizon with live-coupled arrows & orbital ticks."""
        a = self._draw_beat_headline("TRUE INTELLIGENCE", t, "takeaway_closing", state.top_rect[1], size=50, color=COLOR_BRAND_PRIMARY)
        if a <= 0.01:
            return
        _, sy, _, sh = state.top_rect
        s_t = self.beat_windows["takeaway_closing"][0]

        self.draw_studio_glow(center=(CENTER_X, sy + 365.0), radius=(330.0, 260.0), color=COLOR_BRAND_SECONDARY, intensity=0.44 * a)

        p_inner = self._span_p(self.sp_know, t)
        p_outer = self._span_p(self.sp_dont, t)
        breath = 3.5 * math.sin((t - s_t) * 2.1)
        r_in = 60.0 + 20.0 * max(0.25, p_inner) + 1.5 * breath
        r_out = 104.0 + 88.0 * max(0.10, p_outer) + breath
        self.ring_inner.radius = r_in
        self.ring_outer.radius = r_out
        self.ring_outer.opacity = int(255 * a)
        self.ring_inner.opacity = int(255 * a)
        self.ring_outer.draw(self.screen, camera=self.stage_cam)
        self.ring_inner.draw(self.screen, camera=self.stage_cam)

        # Rotating dashed orbital ring outside ring_outer for subtle living telemetry motion
        sc = max(0.01, float(self.scale))
        c_px = self.stage_cam.transform(WORLD_CX, -405.0)
        r_orb_px = (r_out + 16.0) * sc * self.stage_cam.zoom / max(0.01, self.scale)
        p_orb = skia.Paint(
            Color4f=skia.Color4f(COLOR_BRAND_SECONDARY[0] / 255.0, COLOR_BRAND_SECONDARY[1] / 255.0, COLOR_BRAND_SECONDARY[2] / 255.0, 0.42 * a),
            AntiAlias=True, Style=skia.Paint.kStroke_Style, StrokeWidth=2.0 * sc,
            PathEffect=skia.DashPathEffect.Make([14.0 * sc, 10.0 * sc], -(t - s_t) * 24.0 * sc),
        )
        self.screen.canvas.drawCircle(c_px[0], c_px[1], r_orb_px, p_orb)

        # Dynamically couple arrow endpoints to live expanding radii (zero overhang past ring_outer)
        angles = (math.radians(-40), math.radians(40), math.radians(140), math.radians(-140))
        r_tail = r_in + 8.0
        r_tip = max(r_tail + 12.0, r_out - 8.0)
        for arr, ang in zip(self.ring_arrows, angles):
            arr.set_tail(WORLD_CX + r_tail * math.cos(ang), -405.0 + r_tail * math.sin(ang))
            arr.set_tip(WORLD_CX + r_tip * math.cos(ang), -405.0 + r_tip * math.sin(ang))
            arr.progress = max(0.08, p_outer)
            arr.opacity = int(255 * a * max(0.25, p_outer))
            arr.draw(self.screen, camera=self.stage_cam)

        self.f_wisdom_eq.opacity = int(255 * a)
        self.f_wisdom_eq.write(self.screen, frame, self.sp_know[2] + 10, 20, camera=self.stage_cam)

        p_crit = self._snappy_p(self.sp_crit[0], 0.45, t)
        p_life = self._snappy_p(self.sp_life[0], 0.45, t)
        pill_y = sy + sh - 118.0
        if p_crit > 0.01:
            sc_c = 0.90 + 0.10 * p_crit
            self._blit_sdf_shell(self.shell_pill_gold, CENTER_X - 204.0, pill_y, alpha=0.94 * a * p_crit, pop_scale=sc_c)
            self.draw_text("CRITICAL THINKING", pos=(CENTER_X - 204.0, pill_y), font="Oswald", size=26, color=COLOR_ACCENT_GOLD, anchor="center", bold=True, alpha=a * p_crit)
        if p_life > 0.01:
            sc_l = 0.90 + 0.10 * p_life
            self._blit_sdf_shell(self.shell_pill_cyan, CENTER_X + 204.0, pill_y, alpha=0.94 * a * p_life, pop_scale=sc_l)
            self.draw_text("LIFELONG LEARNING", pos=(CENTER_X + 204.0, pill_y), font="Oswald", size=26, color=COLOR_BRAND_SECONDARY, anchor="center", bold=True, alpha=a * p_life)

    def draw(self, frame: int) -> None:
        """Statelessly composes Flávia's studio Shorts frame at ``frame``."""
        t = float(frame) / float(self.fps)
        mm = self.micro_motion(frame)
        self.clear()

        self.camera.x = 0.0
        self.camera.y = 0.0
        self.camera.zoom = self.scale
        cx_d, cy_d, z_mul = self._compute_stage_camera(t)
        self.stage_cam.x = cx_d
        self.stage_cam.y = cy_d
        self.stage_cam.zoom = self.scale * z_mul

        expr_weights = _sample_expression_weights_at(t, DURATION)
        self.character.animate_idle(t, thinking_weight=0.0)
        if self.mocap_clip is not None:
            self.character.apply_mocap_at(
                self.mocap_clip, t, lip_sync_track=self.speech_track, lock_lower_body=True, intensity=1.0,
            )
        else:
            self.character.set_yaw(head_yaw=0.04, body_yaw=0.03)
            self.character.set_continuous_expression(expr_weights, lock_thinking_arm=True)
            self.character.speak_at(
                t, self.speech_track, intensity=1.02, gestures=True,
                nod=True, blink=True, yaw_sway=0.07, lock_lower_body=True,
            )

        def _top_bg(surf, st):
            self.top_bg.draw(surf, frame)
            self.synapse_bg.draw(surf, frame)
            self.ambient_dust.draw(surf, self.stage_cam, pause_boost=mm["pause_envelope"], energy=mm["vocal_energy"])

        def _top_content(surf, st):
            self._draw_dk_curve_beat(t, frame, st)
            self._draw_neuro_beat(t, frame, st)
            self._draw_pfc_triad_beat(t, frame, st)
            self._draw_blind_spot_beat(t, frame, st)
            self._draw_takeaway_beat(t, frame, st)

        def _overlay_and_caption(surf, st):
            self._draw_hook_overlay(t, frame)
            self._draw_distinction_overlay(t, frame)

        self.stage.render(
            self, t,
            draw_top_bg=_top_bg,
            draw_top_content=_top_content,
            draw_bottom_bg=lambda surf, st: self.room_bg.draw(surf, frame, time_sec=t, y_top=st.split_y * self.scale),
            character=self.character,
            draw_caption=_overlay_and_caption,
            divider_color=COLOR_BRAND_PRIMARY,
            divider_glow=True,
            head_shadow_alpha=0.0,
        )


if __name__ == "__main__":
    FlaviaShort1.run()
