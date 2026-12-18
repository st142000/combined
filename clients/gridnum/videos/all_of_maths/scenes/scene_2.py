"""Gridnum All of Maths (Phase 4) — Scene 2: Counting Origins, Number Line, Operations, Primes & Cryptography."""

import math
import os
import random
import sys
import skia

sys.path.insert(
    0,
    os.path.dirname(
        os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))))
    ),
)

from clients.gridnum._brand.backgrounds import aurora_studio
from clients.gridnum._brand.characters import GRIDNUM_HOST_COMPOSITE
from clients.gridnum._brand.palette import (
    COLOR_BG_CARD,
    COLOR_BG_PANEL,
    COLOR_BG_VOID,
    COLOR_RIM_LIGHT,
    STUDIO_AMBER,
    STUDIO_AXIS,
    STUDIO_CORAL,
    STUDIO_GLACIER,
    STUDIO_INK_DIM,
    STUDIO_INK_HERO,
    STUDIO_INK_PRIMARY,
    STUDIO_IRIS,
    STUDIO_SAGE,
    STUDIO_SAPPHIRE,
    to_skia,
)
from clients.gridnum.videos.all_of_maths.scenes._shared import (
    clamp01,
    draw_luminous_path,
    draw_studio_glow_circle,
    draw_void_backdrop,
    ease_in,
    ease_io,
    ease_out,
    ease_overshoot,
    get_video_host_config,
    lerp,
    save_scene_cues,
    sec_window,
    setup_scene_narration,
)
from engine import GameScene
from engine.audio.speech_sync import SpeechSyncTrack
from engine.characters import PuppetCharacter, draw_studio_composited_character
from engine.typesetting import Formula
from engine.ui import PANEL_TAXONOMY, UIRenderer, draw_faded_divider


def get_formula_sub_bounds(formula: Formula, indices):
    """Return local bounding box ``(min_x, min_y, w, h)`` for symbol indices inside ``Formula``."""
    if not hasattr(formula, "_symbols") or not formula._symbols:
        return None
    flat_x = [p[0] for i in indices if i < len(formula._symbols) for sub in formula._symbols[i] for p in sub]
    flat_y = [p[1] for i in indices if i < len(formula._symbols) for sub in formula._symbols[i] for p in sub]
    if not flat_x or not flat_y:
        return None
    return (min(flat_x), min(flat_y), max(flat_x) - min(flat_x), max(flat_y) - min(flat_y))


class Scene2(GameScene):
    """Scene 2 — Counting Origins, Zero/Negatives, Operations (+-x/), DMAS Precedence, Primes & Cryptography."""

    def setup(self) -> None:
        self.meta = setup_scene_narration(self, scene_num=2, attach_audio=True, include_bridge_pad=True)
        self.enable_micro_motion(preset="cinematic", amplitude=0.65, pause_gain=0.80, camera_drift=False)

        self.ui = UIRenderer(self, use_gl=True)
        self.font_head = self.get_font("Oswald-Bold.ttf", 92)
        self.font_sub = self.get_font("Oswald-Bold.ttf", 40)
        self.font_num = self.get_font("Oswald-Bold.ttf", 76)
        self.font_tick = self.get_font("Oswald-Bold.ttf", 46)
        self.font_badge = self.get_font("Inter_24pt-Bold.ttf", 30)
        self.font_lattice = self.get_font("Oswald-Bold.ttf", 34)
        self.font_node_sm = self.get_font("Inter_24pt-Bold.ttf", 26)
        self.font_card_title = self.get_font("Oswald-Bold.ttf", 38)

        self.bg_aurora = aurora_studio(
            width=self.pixel_w,
            height=self.pixel_h,
            scale=self.scale,
        )

        # Canonical talking Gridnum host (anchors intro/bridge/explanatory beats cleanly)
        self.speech_track = SpeechSyncTrack(
            audio_path=self.meta["wav_path"],
            transcript_json=self.meta["timeline_path"],
            fps=max(12, int(self.fps)),
            seed=102,
        )
        anchor_cfg = get_video_host_config(head_yaw=0.04, body_yaw=0.03, light_angle=-135.0)
        self.anchor_char = PuppetCharacter(scale_factor=640, config=anchor_cfg, use_gl=True)

        # Deterministic studio bokeh particles unifying diagrams with the aurora studio room
        self.depth_specks = [
            {
                "x0": ((i * 197 + 83) % 2100) - 90.0,
                "y0": ((i * 131 + 47) % 1080),
                "depth": 0.18 if (i % 3 == 0) else (0.30 if i % 3 == 1 else 0.44),
                "r": 1.5 + (i % 4) * 0.72,
                "alpha": 0.13 + (i % 5) * 0.04,
                "phase": i * 0.71,
                "col": (STUDIO_GLACIER, STUDIO_SAPPHIRE, STUDIO_INK_HERO, STUDIO_AMBER)[i % 4],
            }
            for i in range(52)
        ]

        # Exact WAV + Whisper-verified beat boundaries matching true spoken narration in scene_2_clean.wav
        self.t_b1 = 0.0
        self.t_b2 = 22.12
        self.t_b3 = 43.22
        self.t_b4 = 62.72
        self.t_b5 = 79.48
        self.t_b6 = 93.26
        self.t_b7 = 110.30
        self.t_end = self.meta["total_s"]

        # Exact word-level triggers verified directly against faster_whisper + WAV acoustic bursts
        self.t_domains_open = 4.70
        self.t_day_word = 5.84
        self.t_animal_word = 7.22
        self.t_grain_word = 8.56
        self.t_numbers = 15.02
        self.t_num_value = 17.84

        self.t_zero_intro = 30.68
        self.t_zero_word = 33.86
        self.t_neg_word = 41.24

        # Beat 3: Arithmetic Operations (43.22 -> 62.72s)
        self.t_p09_end = 47.80
        self.t_ops_add = 48.28
        self.t_ops_sub = 49.40
        self.t_ops_merge = 50.74
        self.t_ops_split = 51.68
        self.t_ops_mul = 53.96
        self.t_ops_rep = 55.80
        self.t_ops_div = 59.24
        self.t_ops_equal = 60.56

        # Beat 4: Order of Operations (62.72 -> 79.48s)
        self.t_dmas_eq = 63.38
        self.t_dmas_fixed = 65.08
        self.t_dmas_ok = 68.86
        self.t_dmas_before = 70.74
        self.t_dmas_bad = 74.56
        self.t_dmas_wrong = 77.14

        # Beat 5: Number Theory (79.48 -> 93.26s)
        self.t_nt_branch = 82.30
        self.t_nt_title = 84.15
        self.t_nt_stage = 85.64
        self.t_nt_meas = 87.22
        self.t_nt_no = 88.20
        self.t_nt_prop = 89.42

        # Beat 6 & 7: Primes & Cryptography (93.26 -> 132.37s)
        self.t_pr_split = 97.44
        self.t_pr_div = 101.18
        self.t_pr_blocks = 105.98

        self.t_cry_mul = 112.80
        self.t_cry_easy = 114.22
        self.t_cry_hard = 115.32
        self.t_cry_break = 119.98
        self.t_cry_vault = 124.68
        self.t_cry_bank = 128.62
        self.t_cry_chat = 130.02
        self.t_cry_safe = 130.72

        # Spoken end anchors right before each beat silence gap (measured directly on WAV)
        self.t_b1_spoken_end = 21.12
        self.t_b2_spoken_end = 42.14
        self.t_b3_spoken_end = 61.96
        self.t_b4_spoken_end = 78.46
        self.t_b5_spoken_end = 92.54
        self.t_b6_spoken_end = 109.28
        self.t_p00_end = 4.16
        self.t_p02_end = 14.32
        self.t_p05_end = 30.00
        self.t_p18_end = 85.16

        # ── Crisp Formulas (1080p logical coordinates under self.logical_canvas()) ──
        self.f_add = Formula(r"3 + 4 = 7", font_size=48, color=STUDIO_GLACIER)
        self.f_sub = Formula(r"8 - 5 = 3", font_size=48, color=STUDIO_SAGE)
        self.f_mul = Formula(r"6 \times 3 = 18", font_size=48, color=STUDIO_AMBER)
        self.f_mul_exp = Formula(r"6 + 6 + 6", font_size=34, color=STUDIO_INK_DIM)
        self.f_div = Formula("12 ÷ 3 = 4", font_size=48, color=STUDIO_SAPPHIRE)

        # Beat 4 Order of Operations
        self.f_dmas_eq = Formula(r"3 + 4 \times 2", font_size=88, color=STUDIO_INK_HERO)
        self.f_dmas_mid = Formula(r"3 + 8", font_size=88, color=STUDIO_INK_HERO)
        self.f_dmas_fin = Formula(r"3 + 8 = 11", font_size=88, color=STUDIO_AMBER)
        self.f_dmas_cmp_ok = Formula(r"3 + (4 \times 2) = 11", font_size=52, color=STUDIO_SAGE)
        self.f_dmas_bad_lhs = Formula(r"(3 + 4) \times 2", font_size=52, color=STUDIO_CORAL)
        self.f_dmas_bad_rhs = Formula(r"= 14", font_size=52, color=STUDIO_CORAL)
        self.b_red = get_formula_sub_bounds(self.f_dmas_eq, [0, 1, 2])     # "3 + 4"
        self.b_green = get_formula_sub_bounds(self.f_dmas_eq, [2, 3, 4])   # "4 x 2"

        # Beat 7 Cryptography
        self.f_cry_easy = Formula(r"13 \times 17 = 221", font_size=48, color=STUDIO_GLACIER)
        self.f_cry_hard = Formula(r'221 = "?" \times "?"', font_size=48, color=STUDIO_CORAL)

        # Pre-baked Specular Obsidian Glass Cards (100% consistent PANEL_TAXONOMY["glass_card"] craft)
        self.b1_cards = [
            self._bake_glass_card(410, 340, col, corner=24.0, bloom_alpha=0.14)
            for col in (STUDIO_GLACIER, STUDIO_SAGE, STUDIO_AMBER)
        ]
        self.op_preview_card = self._bake_glass_card(660, 460, STUDIO_GLACIER, corner=24.0, bloom_alpha=0.12)
        self.op_quad_cards = [
            self._bake_glass_card(640, 336, col, corner=24.0, bloom_alpha=0.14)
            for col in (STUDIO_GLACIER, STUDIO_SAGE, STUDIO_AMBER, STUDIO_SAPPHIRE)
        ]
        self.dmas_tier_pill = self._bake_glass_card(920, 74, STUDIO_AMBER, corner=18.0, bloom_alpha=0.10)
        self.dmas_center_card = self._bake_glass_card(940, 410, STUDIO_AMBER, corner=26.0, bloom_alpha=0.13)
        self.dmas_ok_card = self._bake_glass_card(640, 370, STUDIO_SAGE, corner=24.0, bloom_alpha=0.14)
        self.dmas_bad_card = self._bake_glass_card(640, 370, STUDIO_CORAL, corner=24.0, bloom_alpha=0.14)

        self.nt_branch_cards = [
            self._bake_glass_card(360, 210, STUDIO_GLACIER, corner=22.0, bloom_alpha=0.13),
            self._bake_glass_card(390, 210, STUDIO_AMBER, corner=22.0, bloom_alpha=0.14),
        ]
        self.nt_meas_card = self._bake_glass_card(420, 480, STUDIO_AXIS, corner=24.0, bloom_alpha=0.10)

        self.prime_tree_cards = [
            self._bake_glass_card(640, 470, col, corner=24.0, bloom_alpha=0.13)
            for col in (STUDIO_GLACIER, STUDIO_AMBER)
        ]
        self.prime_shelf_card = self._bake_glass_card(1160, 134, STUDIO_AMBER, corner=22.0, bloom_alpha=0.11)

        self.cry_left_card = self._bake_glass_card(640, 330, STUDIO_SAGE, corner=24.0, bloom_alpha=0.13)
        self.cry_right_card = self._bake_glass_card(640, 330, STUDIO_CORAL, corner=24.0, bloom_alpha=0.13)
        self.cry_pill_card = self._bake_glass_card(310, 92, STUDIO_GLACIER, corner=18.0, bloom_alpha=0.12)

        # Deterministic dissolve seeds for Number Theory physical tools -> chords
        rng = random.Random(2026)
        self.dissolve_seeds = [
            (rng.uniform(-140.0, 140.0), rng.uniform(-160.0, 160.0), rng.uniform(50.0, 240.0), rng.uniform(-0.8, 0.8), rng.uniform(2.6, 5.2))
            for _ in range(52)
        ]

        # Passive SFX cues matching exact word timeline
        self.timeline.log_cue(self.t_day_word, "sfx", "sfx_counting_domains", label="Obsidian domain cards open for Days/Animals/Grain")
        self.timeline.log_cue(self.t_numbers, "sfx", "sfx_numerals_emerge", label="Numerals 1..9 materialize across center stage")
        self.timeline.log_cue(self.t_b2, "sfx", "sfx_number_line_lock", label="Positive number line locks beside host")
        self.timeline.log_cue(self.t_zero_word, "sfx", "sfx_zero_gold_ignition", label="Amber zero ignites on word zero")
        self.timeline.log_cue(self.t_neg_word, "sfx", "sfx_negative_mirror", label="Iris negative ray expands on negative numbers")
        self.timeline.log_cue(self.t_ops_add, "sfx", "sfx_arith_stage", label="2x2 arithmetic operations grid ignites")
        self.timeline.log_cue(self.t_dmas_ok, "sfx", "sfx_dmas_lock", label="Priority multiplication lock on 4 x 2")
        self.timeline.log_cue(self.t_dmas_wrong, "sfx", "sfx_dmas_warn", label="Coral broken-order alert")
        self.timeline.log_cue(self.t_nt_prop, "sfx", "sfx_particle_pivot", label="Physical tools dissolve to harmonic chord wheel")
        self.timeline.log_cue(self.t_b6, "sfx", "sfx_prime_atoms", label="Composite trees factor into indivisible prime atoms")
        self.timeline.log_cue(self.t_b7, "sfx", "sfx_crypto_asymmetry", label="Easy product vs reverse factorization split")
        self.timeline.log_cue(self.t_cry_safe, "sfx", "sfx_vault_lock", label="Digital shield & padlock snap locked on word safe")
        save_scene_cues(self, scene_num=2)

    def _word_time(self, target_substr: str, after_s: float = 0.0, offset_s: float = 0.0, fallback: float = 0.0) -> float:
        """Return exact word start timestamp (+ optional micro-offset) matching ``target_substr`` after ``after_s``."""
        words = getattr(self.timeline, "words", None) or []
        for w in words:
            st = float(w.get("start", 0.0))
            if st >= after_s - 0.05 and target_substr in str(w.get("word", "")):
                return max(0.0, st + offset_s)
        return float(fallback)

    def _phrase_end_before(self, next_start: float, fallback: float) -> float:
        """Return exact end timestamp of last spoken phrase ending before ``next_start``."""
        phrases = getattr(self.timeline, "phrases", None) or []
        prev_ends = [float(p.get("end", 0.0)) for p in phrases if float(p.get("end", 0.0)) <= next_start + 0.12]
        return max(prev_ends) if prev_ends else float(fallback)

    def _silence_fade_out(self, t_sec: float, spoken_end: float, next_start: float) -> float:
        """Hold solidly after final spoken syllable, then fade cleanly in the tail of the silence gap."""
        gap_s = max(0.24, next_start - spoken_end)
        f_dur = max(0.20, min(0.38, gap_s * 0.65))
        f_start = max(spoken_end + 0.05, next_start - f_dur - 0.02)
        return 1.0 - ease_io(sec_window(t_sec, f_start, f_dur))

    def _bake_glass_card(self, w_log: float, h_log: float, accent_rgb, corner: float = 24.0, bloom_alpha: float = 0.14):
        sc = self.scale
        spec = PANEL_TAXONOMY["glass_card"]
        w, h = int(w_log * sc), int(h_log * sc)
        pad = int(40 * sc)
        surf = self.ui._render_sdf_card(
            width=w,
            height=h,
            corner_radius=int(corner * sc),
            bg_color=(*spec["gradient"][-1][:3], int(spec["bg_alpha"])),
            border_color=(*spec["border_rgb"][:3], int(spec["border_alpha"])),
            border_width=max(1.0, float(spec["border_width"]) * sc),
            glow_pad=pad,
            glow_color=accent_rgb[:3],
            glow_alpha=0.0,
            glow_width=0.0,
            gradient=spec["gradient"],
            gradient_angle=132.0,
            sheen_factor=float(spec["sheen_factor"]),
            top_rim=True,
            specular_border=True,
            border_gradient_angle=135.0,
            inner_bevel=True,
            inner_blooms=(((0.18, 0.16), accent_rgb[:3], 0.78, bloom_alpha),),
            shadow_alpha=float(spec["shadow_alpha"]),
            shadow_blur=float(spec["shadow_blur"]) * sc,
            shadow_offset=(0.0, float(spec["shadow_offset_y"]) * sc),
            noise_alpha=float(spec["noise_alpha"]),
        )
        return (surf, w, h, pad)

    def _blit_card(self, card_tuple, cx_px: float, cy_px: float, alpha: float) -> None:
        if alpha <= 0.01:
            return
        surf, w, h, pad = card_tuple
        self.screen.blit(surf, (int(cx_px - w * 0.5 - pad), int(cy_px - h * 0.5 - pad)), alpha=clamp01(alpha))

    def _draw_heading(self, title: str, alpha: float, accent=STUDIO_GLACIER, cy_log: float = 112.0) -> None:
        if alpha <= 0.01:
            return
        a = clamp01(alpha)
        sc = self.scale
        cx, cy = int(self.pixel_cx), int(cy_log * sc)
        draw_studio_glow_circle(self.screen.canvas, cx, cy, 240.0 * sc, accent[:3], alpha=0.11 * a)
        self.screen.draw_text(
            title,
            (cx, cy),
            font=self.font_head,
            color=STUDIO_INK_HERO,
            alpha=a,
            anchor="center",
            shadow=True,
            shadow_offset=(0, max(1, int(3 * sc))),
            shadow_color=(0, 0, 0),
            shadow_alpha=0.58,
        )
        draw_faded_divider(
            self.screen.canvas,
            cx - 170.0 * sc,
            cy + 52.0 * sc,
            cx + 170.0 * sc,
            color=accent,
            alpha=0.48 * a,
            width=max(1.2, 1.8 * sc),
            glow_color=accent,
        )

    def _draw_studio_depth(self, t_sec: float) -> None:
        sc = self.scale
        canvas = self.screen.canvas
        w_wrap = 2100.0 * sc
        for spk in self.depth_specks:
            sx = (spk["x0"] * sc + t_sec * 6.0 * spk["depth"] * sc) % w_wrap - 90.0 * sc
            sy = spk["y0"] * sc + math.sin(t_sec * 0.45 + spk["phase"]) * 7.5 * sc
            twinkle = 0.72 + 0.28 * math.sin(t_sec * 1.15 + spk["phase"])
            r_px = spk["r"] * sc
            draw_studio_glow_circle(canvas, sx, sy, r_px * 4.2, spk["col"], alpha=spk["alpha"] * 0.40 * twinkle)
            canvas.drawCircle(sx, sy, r_px, skia.Paint(AntiAlias=True, Color=to_skia(spk["col"], int(255 * spk["alpha"] * twinkle))))

    def _draw_horizon_floor(self, y_log: float, alpha: float) -> None:
        a = clamp01(alpha)
        if a <= 0.01:
            return
        sc = self.scale
        canvas = self.screen.canvas
        ly = y_log * sc
        floor_shader = skia.GradientShader.MakeLinear(
            points=[(0.0, ly - 150.0 * sc), (0.0, float(self.pixel_h))],
            colors=[
                to_skia((16, 22, 34), 0),
                to_skia((22, 29, 44), int(58 * a)),
                to_skia((12, 15, 22), int(118 * a)),
            ],
            positions=[0.0, 0.56, 1.0],
        )
        canvas.drawRect(skia.Rect.MakeLTRB(0.0, ly - 150.0 * sc, float(self.pixel_w), float(self.pixel_h)), skia.Paint(Shader=floor_shader, AntiAlias=True))

    def _draw_lit_sphere(self, px: float, py: float, r_px: float, mid_col, alpha: float, is_gold: bool = False) -> None:
        if alpha <= 0.01 or r_px <= 1.0:
            return
        canvas = self.screen.canvas
        hi = (255, 244, 206) if is_gold else (235, 249, 255)
        lo = (145, 92, 28) if is_gold else (max(20, int(mid_col[0] * 0.35)), max(30, int(mid_col[1] * 0.42)), max(48, int(mid_col[2] * 0.58)))
        draw_studio_glow_circle(canvas, px, py, r_px * 2.0, mid_col, alpha=0.30 * alpha)
        sh = skia.GradientShader.MakeRadial(
            center=(px - r_px * 0.30, py - r_px * 0.30),
            radius=max(2.0, r_px * 1.25),
            colors=[to_skia(hi, int(255 * alpha)), to_skia(mid_col, int(255 * alpha)), to_skia(lo, int(255 * alpha))],
            positions=[0.0, 0.45, 1.0],
        )
        canvas.drawCircle(px, py, r_px, skia.Paint(Shader=sh, AntiAlias=True))

    def _draw_host(self, t_sec: float, hx_log: float, opacity: float, rim_color=STUDIO_GLACIER, push_zoom: float = 1.0) -> None:
        if opacity <= 0.01:
            return
        sc = self.scale
        canvas = self.screen.canvas
        expr_data = self.speech_track.sample_expression(t_sec)
        w = dict(expr_data["weights"])
        smile = float(expr_data["smile_bias"])
        self.anchor_char.set_continuous_expression(weights=w, smile_bias=smile, lock_thinking_arm=True)
        self.anchor_char.x = hx_log
        self.anchor_char.y = 760.0
        self.anchor_char.animate_idle(t_sec, thinking_weight=0.0)
        head_y = 0.0 if abs(hx_log - 960.0) < 20.0 else 0.05
        body_y = 0.0 if abs(hx_log - 960.0) < 20.0 else 0.04
        self.anchor_char.set_yaw(head_yaw=head_y, body_yaw=body_y)
        self.anchor_char.speak_at(
            t_sec, self.speech_track, intensity=0.96, gestures=True, nod=True, blink=True, yaw_sway=0.07, lock_lower_body=True
        )
        draw_studio_glow_circle(canvas, hx_log * sc, 465.0 * sc, 380.0 * sc, STUDIO_SAPPHIRE, alpha=0.085 * opacity)
        draw_studio_glow_circle(canvas, (hx_log + 42.0) * sc, 385.0 * sc, 250.0 * sc, rim_color, alpha=0.07 * opacity)

        canvas.save()
        if abs(push_zoom - 1.0) > 1e-4:
            canvas.translate(hx_log * sc, 395.0 * sc)
            canvas.scale(push_zoom, push_zoom)
            canvas.translate(-hx_log * sc, -395.0 * sc)
        with self.logical_canvas():
            opts = dict(GRIDNUM_HOST_COMPOSITE)
            opts["key_rim_color"] = rim_color
            opts["key_rim_offset"] = (3.2, -0.8) if hx_log < 900.0 else (2.6, -1.0)
            opts["bottom_fade_frac"] = 0.16
            draw_studio_composited_character(
                self.anchor_char,
                self.screen,
                camera=None,
                opacity=clamp01(opacity),
                **opts,
            )
        canvas.restore()

    def _draw_beat1_counting(self, t_sec: float) -> None:
        """0.00s -> 22.07s: Solo Host Intro -> 3 Obsidian Domain Cards -> Unified Numbers Scale (1..9)."""
        sc = self.scale
        canvas = self.screen.canvas

        # Phase 1A (0.0s -> right onto "दिन" 5.74s): Centered Host flows seamlessly into first Domain card
        host_out = 1.0 - ease_io(sec_window(t_sec, self.t_day_word - 0.52, 0.48))
        if host_out > 0.01:
            push = 1.0 + 0.042 * ease_io(sec_window(t_sec, 0.0, max(1.0, self.t_day_word)))
            self._draw_host(t_sec, 960.0, host_out, rim_color=STUDIO_GLACIER, push_zoom=push)

        # Phase 1B (exact words "दिन", "जानवर", "अनाज" -> P02 end ~14.26s): 3 Clean Obsidian Domain Cards
        d_in = ease_out(sec_window(t_sec, self.t_day_word - 0.08, 0.35))
        d_out = self._silence_fade_out(t_sec, self.t_p02_end, self.t_numbers)
        d_vis = d_in * d_out
        if d_vis > 0.01:
            self._draw_horizon_floor(755.0, d_vis)
            cy_cards = 490.0 * sc
            xs = (self.pixel_cx - 460.0 * sc, self.pixel_cx, self.pixel_cx + 460.0 * sc)
            starts = (self.t_day_word, self.t_animal_word, self.t_grain_word)
            labels = ("DAYS", "ANIMALS", "GRAIN")
            colors = (STUDIO_GLACIER, STUDIO_SAGE, STUDIO_AMBER)

            for idx in range(3):
                c_u = ease_overshoot(sec_window(t_sec, starts[idx], 0.58))
                if c_u <= 0.01:
                    continue
                ca = clamp01(c_u) * d_vis
                cx_card = xs[idx]
                card_cy_cur = cy_cards + (1.0 - clamp01(c_u)) * 28.0 * sc
                self._blit_card(self.b1_cards[idx], cx_card, card_cy_cur, ca)
                draw_studio_glow_circle(canvas, cx_card, card_cy_cur + 185.0 * sc, 210.0 * sc, colors[idx], alpha=0.07 * ca)

                icon_cy = card_cy_cur - 38.0 * sc
                if idx == 0:
                    rad = 68.0 * sc
                    arc_p = skia.Path()
                    arc_p.addArc(skia.Rect.MakeLTRB(cx_card - rad, icon_cy + 16.0 * sc - rad, cx_card + rad, icon_cy + 16.0 * sc + rad), 180.0, 180.0)
                    draw_luminous_path(canvas, arc_p, STUDIO_GLACIER, base_width=2.8, alpha=ca, scale=sc)
                    sun_u = clamp01((t_sec - starts[0]) * 0.16)
                    sun_a = math.pi * (1.0 - sun_u)
                    sx = cx_card + rad * math.cos(sun_a)
                    sy = icon_cy + 16.0 * sc - abs(rad * math.sin(sun_a))
                    self._draw_lit_sphere(sx, sy, 8.5 * sc, STUDIO_AMBER, ca, is_gold=True)
                    for tk in range(5):
                        ta = math.pi * (tk / 4.0)
                        canvas.drawCircle(cx_card + rad * math.cos(ta), icon_cy + 16.0 * sc - rad * math.sin(ta), 3.4 * sc, skia.Paint(AntiAlias=True, Color=to_skia(STUDIO_INK_HERO, int(230 * ca))))
                elif idx == 1:
                    ring_r = 62.0 * sc
                    canvas.drawCircle(cx_card, icon_cy, ring_r, skia.Paint(AntiAlias=True, Color=to_skia(STUDIO_SAGE, int(95 * ca)), StrokeWidth=1.8 * sc, Style=skia.Paint.kStroke_Style))
                    for ni in range(5):
                        na = ni * math.tau / 5.0 - math.pi * 0.5 + t_sec * 0.28
                        px = cx_card + ring_r * 0.56 * math.cos(na)
                        py = icon_cy + ring_r * 0.56 * math.sin(na)
                        self._draw_lit_sphere(px, py, 7.2 * sc, STUDIO_SAGE, ca)
                else:
                    offsets = ((0.0, -34.0), (-30.0, 16.0), (30.0, 16.0))
                    for hi_idx, (ox, oy) in enumerate(offsets):
                        hg_u = ease_overshoot(sec_window(t_sec, starts[2] + hi_idx * 0.14, 0.36))
                        if hg_u <= 0.01:
                            continue
                        hx, hy = cx_card + ox * sc, icon_cy + oy * sc
                        hp = skia.Path()
                        hr = 22.0 * sc * clamp01(hg_u)
                        for hi in range(6):
                            ha = hi * math.tau / 6.0 + math.pi / 6.0
                            px, py = hx + hr * math.cos(ha), hy + hr * math.sin(ha)
                            if hi == 0:
                                hp.moveTo(px, py)
                            else:
                                hp.lineTo(px, py)
                        hp.close()
                        draw_luminous_path(canvas, hp, STUDIO_AMBER, base_width=2.4, alpha=ca, scale=sc)

                draw_faded_divider(canvas, cx_card - 135.0 * sc, card_cy_cur + 56.0 * sc, cx_card + 135.0 * sc, color=colors[idx], alpha=0.45 * ca, width=max(1.2, 1.6 * sc), glow_color=colors[idx])
                self.screen.draw_text(
                    labels[idx],
                    (int(cx_card), int(card_cy_cur + 104.0 * sc)),
                    font=self.font_card_title,
                    color=STUDIO_INK_HERO,
                    alpha=ca,
                    anchor="center",
                    shadow=True,
                    shadow_offset=(0, max(1, int(2 * sc))),
                    shadow_color=(0, 0, 0),
                    shadow_alpha=0.55,
                )

        # Phase 1C (exact word "numbers।" 15.04s -> P04 end ~21.08s): Pure floating numerals 1..9 (no underscore line!)
        num_in = ease_out(sec_window(t_sec, self.t_numbers, 0.42))
        if num_in > 0.01:
            head_fade = self._silence_fade_out(t_sec, self.t_b1_spoken_end, self.t_b2)
            self._draw_heading("NUMBERS", num_in * head_fade, accent=STUDIO_GLACIER)

            # Smooth morph from full-width 1..9 showcase -> right-stage Positive Number Line cleanly inside silence gap
            morph_dur = max(0.55, self.t_b2 - self.t_b1_spoken_end)
            morph_nl = ease_io(sec_window(t_sec, self.t_b1_spoken_end, morph_dur))
            spacing = lerp(146.0 * sc, 120.0 * sc, morph_nl)
            start_nx = lerp(self.pixel_cx - 4.0 * 146.0 * sc, 940.0 * sc, morph_nl)
            base_ny = lerp(495.0 * sc, 560.0 * sc + 54.0 * sc, morph_nl)
            pip_fade = 1.0 - ease_io(sec_window(t_sec, self.t_b1_spoken_end - 0.15, 0.55))

            for k in range(1, 10):
                k_u = ease_overshoot(sec_window(t_sec, self.t_numbers + (k - 1) * 0.09, 0.36))
                if k_u <= 0.01:
                    continue
                nx = start_nx + (k - 1) * spacing
                ext_fade = (1.0 - morph_nl) if k >= 7 else 1.0
                ka = clamp01(k_u) * num_in * ext_fade
                if ka <= 0.01:
                    continue
                draw_studio_glow_circle(canvas, nx, base_ny, 56.0 * sc * (1.0 - 0.55 * morph_nl), STUDIO_GLACIER, alpha=0.22 * ka)
                self.screen.draw_text(
                    str(k),
                    (int(nx), int(base_ny)),
                    font=self.font_num if morph_nl < 0.5 else self.font_tick,
                    color=STUDIO_INK_HERO,
                    alpha=ka,
                    anchor="center",
                    shadow=True,
                    shadow_offset=(0, max(1, int(3 * sc))),
                    shadow_color=(0, 0, 0),
                    shadow_alpha=0.58,
                )
                # Value correspondence: glowing unit spheres triggered strictly on spoken word "value" (~17.87s)
                if k <= 5 and t_sec >= self.t_num_value and pip_fade > 0.01:
                    pip_u = ease_overshoot(sec_window(t_sec, self.t_num_value + (k - 1) * 0.22, 0.38)) * num_in * pip_fade
                    if pip_u > 0.01:
                        for pi in range(k):
                            px = nx
                            py = 625.0 * sc + pi * 26.0 * sc
                            self._draw_lit_sphere(px, py, 7.2 * sc * clamp01(pip_u), STUDIO_AMBER if k == 5 else STUDIO_GLACIER, pip_u, is_gold=(k == 5))

    def _draw_beat2_number_line(self, t_sec: float) -> None:
        """22.07s -> 43.20s: Asymmetric Host + Positive Line -> Centered Line + Amber Zero -> Symmetrical Negatives."""
        sc = self.scale
        vis = self._silence_fade_out(t_sec, self.t_b2_spoken_end, self.t_b3)
        if vis <= 0.01:
            return

        canvas = self.screen.canvas
        line_y = 560.0 * sc
        self._draw_horizon_floor(740.0, vis)

        # Heading updates cleanly strictly ON the exact spoken words "zero।" & "negative numbers।"
        if t_sec < self.t_zero_word:
            self._draw_heading("NUMBERS", vis, accent=STUDIO_GLACIER)
        elif t_sec < self.t_neg_word:
            h_u = ease_out(sec_window(t_sec, self.t_zero_word, 0.35))
            self._draw_heading("ZERO", vis * h_u, accent=STUDIO_AMBER)
        else:
            h_u = ease_out(sec_window(t_sec, self.t_neg_word, 0.35))
            self._draw_heading("NEGATIVE NUMBERS", vis * h_u, accent=STUDIO_IRIS)

        # Phase 2A (22.07s -> P05 end ~30.02s): Left Host explains missing numbers beside Positive Number Line
        host_out = self._silence_fade_out(t_sec, self.t_p05_end, self.t_zero_intro)
        if host_out > 0.01:
            self._draw_host(t_sec, 390.0, host_out * vis, rim_color=STUDIO_GLACIER)

        # Horizontal layout smoothly shifts left->center during silence gap [30.02 -> 30.70]
        center_u = ease_io(sec_window(t_sec, self.t_p05_end + 0.05, 1.15))
        tick_step = lerp(120.0 * sc, 114.0 * sc, center_u)
        zero_x = lerp(820.0 * sc, self.pixel_cx, center_u)

        # Left-of-1 "?" missing boundary stays until exact word "zero।" (~33.90s)!
        q_a = ease_out(sec_window(t_sec, self.t_b2 + 1.8, 0.6)) * (1.0 - ease_io(sec_window(t_sec, self.t_zero_word, 0.22))) * vis
        if q_a > 0.01:
            pulse_r = (36.0 + 4.0 * math.sin(t_sec * 3.2)) * sc
            draw_studio_glow_circle(canvas, zero_x, line_y, pulse_r * 1.9, STUDIO_AMBER, alpha=0.35 * q_a)
            canvas.drawCircle(zero_x, line_y, 26.0 * sc, skia.Paint(AntiAlias=True, Color=to_skia(COLOR_BG_PANEL, int(230 * q_a))))
            canvas.drawCircle(zero_x, line_y, 26.0 * sc, skia.Paint(AntiAlias=True, Color=to_skia(STUDIO_AMBER, int(210 * q_a)), StrokeWidth=2.0 * sc, Style=skia.Paint.kStroke_Style))
            self.screen.draw_text("?", (int(zero_x), int(line_y)), font=self.font_lattice, color=STUDIO_AMBER, alpha=q_a, anchor="center")

        # Positive ray connects back to 0 strictly ON exact word "zero।" (~33.86s)
        pos_len_u = ease_out(sec_window(t_sec, self.t_b2, 1.2))
        p_right = lerp(zero_x + 1.0 * tick_step, zero_x + 6.55 * tick_step, pos_len_u)
        z_conn_u = ease_io(sec_window(t_sec, self.t_zero_word, 0.28))
        ray_start = lerp(zero_x + 0.35 * tick_step, zero_x, z_conn_u)
        if p_right > ray_start + 4.0 * sc:
            rp = skia.Path()
            rp.moveTo(ray_start, line_y)
            rp.lineTo(p_right, line_y)
            draw_luminous_path(canvas, rp, STUDIO_GLACIER, base_width=4.4, alpha=vis, scale=sc)

        # Negative ray (0 -> -6.5) ignites strictly ON exact WAV onset of "negative numbers" (~41.28s) and completes by 42.02s!
        neg_len_u = ease_out(sec_window(t_sec, self.t_neg_word, 0.68))
        if neg_len_u > 0.01:
            p_left = zero_x - 6.55 * tick_step * neg_len_u
            lp = skia.Path()
            lp.moveTo(zero_x, line_y)
            lp.lineTo(p_left, line_y)
            draw_luminous_path(canvas, lp, STUDIO_IRIS, base_width=4.4, alpha=vis, scale=sc)

        # Positive integer ticks +1..+6
        for k in range(1, 7):
            tx = zero_x + k * tick_step
            if -60.0 * sc <= tx <= self.pixel_w + 60.0 * sc:
                canvas.drawLine(tx, line_y - 14.0 * sc, tx, line_y + 14.0 * sc, skia.Paint(AntiAlias=True, Color=to_skia(STUDIO_GLACIER, int(235 * vis)), StrokeWidth=2.8 * sc))
                self.screen.draw_text(str(k), (int(tx), int(line_y + 54.0 * sc)), font=self.font_tick, color=STUDIO_INK_PRIMARY, alpha=vis, anchor="center")

        # Zero Origin Ignition strictly ON exact word "zero।" (33.88s)
        z_u = ease_overshoot(sec_window(t_sec, self.t_zero_word, 0.38))
        if z_u > 0.01:
            za = clamp01(z_u) * vis
            draw_studio_glow_circle(canvas, zero_x, line_y, 76.0 * sc, STUDIO_AMBER, alpha=0.52 * za)
            self._draw_lit_sphere(zero_x, line_y, 10.5 * sc * clamp01(z_u), STUDIO_AMBER, za, is_gold=True)
            self.screen.draw_text("0", (int(zero_x), int(line_y - 62.0 * sc)), font=self.font_num, color=STUDIO_AMBER, alpha=za, anchor="center", shadow=True, shadow_offset=(0, max(1, int(3 * sc))), shadow_color=(0, 0, 0), shadow_alpha=0.55)

        # Negative integer ticks -1..-6 popping crisply across 41.32 -> 42.08s, then holding full through 42.85s
        for k in range(1, 7):
            nu = ease_overshoot(sec_window(t_sec, self.t_neg_word + 0.04 + (k - 1) * 0.11, 0.26))
            if nu <= 0.01:
                continue
            tx = zero_x - k * tick_step
            na = clamp01(nu) * vis
            canvas.drawLine(tx, line_y - 14.0 * sc, tx, line_y + 14.0 * sc, skia.Paint(AntiAlias=True, Color=to_skia(STUDIO_IRIS, int(235 * na)), StrokeWidth=2.8 * sc))
            self.screen.draw_text(f"-{k}", (int(tx), int(line_y + 54.0 * sc)), font=self.font_tick, color=STUDIO_IRIS, alpha=na, anchor="center")
            arc_r = k * tick_step
            arc_p = skia.Path()
            arc_p.addArc(skia.Rect.MakeLTRB(zero_x - arc_r, line_y - arc_r * 0.38, zero_x + arc_r, line_y + arc_r * 0.38), 180.0, 180.0)
            draw_luminous_path(canvas, arc_p, STUDIO_IRIS, base_width=1.4, alpha=0.22 * na, scale=sc)

    def _draw_beat3_arithmetic_ops(self, t_sec: float, frame: int) -> None:
        """43.20s -> 58.97s: Left Host Intro -> Full-Stage 2x2 Obsidian Cards (+, -, x, /) Synced to Audio."""
        sc = self.scale
        fps = max(1, int(self.fps))
        a_in = ease_out(sec_window(t_sec, self.t_b3, 0.45))
        a_out = self._silence_fade_out(t_sec, self.t_b3_spoken_end, self.t_b4)
        vis = a_in * a_out
        if vis <= 0.01:
            return

        canvas = self.screen.canvas
        self._draw_heading("ARITHMETIC", vis, accent=STUDIO_GLACIER)

        # Phase 3A (43.20s -> P09 end ~47.76s): Left Host + Right Operator Overview fading inside silence gap [47.76 -> 48.18]
        intro_out = self._silence_fade_out(t_sec, self.t_p09_end, self.t_ops_add)
        intro_vis = vis * intro_out
        if intro_vis > 0.01:
            self._draw_host(t_sec, 395.0, intro_vis, rim_color=STUDIO_GLACIER)
            ov_cx, ov_cy = 1280.0 * sc, 560.0 * sc
            self._blit_card(self.op_preview_card, ov_cx, ov_cy, intro_vis)
            op_specs = (("+", STUDIO_GLACIER, "ADDITION"), ("−", STUDIO_SAGE, "SUBTRACTION"), ("×", STUDIO_AMBER, "MULTIPLICATION"), ("÷", STUDIO_SAPPHIRE, "DIVISION"))
            for oi, (sym, col, name) in enumerate(op_specs):
                ou = ease_overshoot(sec_window(t_sec, self.t_b3 + 0.55 + oi * 0.55, 0.45)) * intro_vis
                if ou <= 0.01:
                    continue
                qx = ov_cx + (-155.0 if oi % 2 == 0 else 155.0) * sc
                qy = ov_cy + (-95.0 if oi < 2 else 95.0) * sc
                draw_studio_glow_circle(canvas, qx, qy - 12.0 * sc, 56.0 * sc, col, alpha=0.16 * ou)
                self.screen.draw_text(sym, (int(qx), int(qy - 18.0 * sc)), font=self.font_num, color=col, alpha=ou, anchor="center")
                self.screen.draw_text(name, (int(qx), int(qy + 46.0 * sc)), font=self.font_node_sm, color=STUDIO_INK_PRIMARY, alpha=ou, anchor="center")

        # Phase 3B (47.8s -> 58.97s): Full-Stage 2x2 Obsidian Glass Cards (+, -, x, /) firing on exact speech cues
        grid_in = ease_out(sec_window(t_sec, self.t_p09_end + 0.05, 0.42)) * vis
        if grid_in <= 0.01:
            return
        self._draw_horizon_floor(915.0, grid_in)

        centers_log = ((580.0, 385.0), (1340.0, 385.0), (580.0, 770.0), (1340.0, 770.0))
        titles = ("ADDITION", "SUBTRACTION", "MULTIPLICATION", "DIVISION")
        colors = (STUDIO_GLACIER, STUDIO_SAGE, STUDIO_AMBER, STUDIO_SAPPHIRE)
        triggers = (self.t_ops_add, self.t_ops_sub, self.t_ops_mul, self.t_ops_div)

        for idx in range(4):
            cx_l, cy_l = centers_log[idx]
            cx_p, cy_p = cx_l * sc, cy_l * sc
            c_pop = ease_out(sec_window(t_sec, self.t_ops_add - 0.50 + idx * 0.08, 0.48))
            ca = grid_in * c_pop
            if ca <= 0.01:
                continue
            is_active = (t_sec >= triggers[idx])
            glow_boost = 0.09 if is_active else 0.03
            draw_studio_glow_circle(canvas, cx_p, cy_p + 165.0 * sc, 240.0 * sc, colors[idx], alpha=glow_boost * ca)
            self._blit_card(self.op_quad_cards[idx], cx_p, cy_p, ca)

            # Card header & divider
            hdr_y = cy_p - 122.0 * sc
            self.screen.draw_text(titles[idx], (int(cx_p), int(hdr_y)), font=self.font_card_title, color=colors[idx], alpha=ca, anchor="center")
            draw_faded_divider(canvas, cx_p - 230.0 * sc, hdr_y + 34.0 * sc, cx_p + 230.0 * sc, color=colors[idx], alpha=0.40 * ca, width=max(1.1, 1.5 * sc), glow_color=colors[idx])

            if not is_active:
                # Quiet placeholder operator symbol before its spoken explanation
                sym_idle = ("+", "−", "×", "÷")[idx]
                self.screen.draw_text(sym_idle, (int(cx_p), int(cy_p + 24.0 * sc)), font=self.font_head, color=STUDIO_INK_DIM, alpha=0.35 * ca, anchor="center")
                continue

            # Clean stacked card layout: Typst Formula on upper row, animated 3D beads centered below (zero overlap!)
            t_on = triggers[idx]
            eq_y_log = cy_l - 34.0
            vis_y_px = (cy_l + 78.0) * sc

            with self.logical_canvas():
                if idx == 0:
                    self.f_add.opacity = int(255 * ca)
                    self.f_add.x = cx_l - self.f_add.get_width() * 0.5
                    self.f_add.y = eq_y_log - self.f_add.get_height() * 0.5
                    self.f_add.write(self.screen, frame, int(t_on * fps), int(0.50 * fps), camera=None, animation_style="spark_trace")
                elif idx == 1:
                    self.f_sub.opacity = int(255 * ca)
                    self.f_sub.x = cx_l - self.f_sub.get_width() * 0.5
                    self.f_sub.y = eq_y_log - self.f_sub.get_height() * 0.5
                    self.f_sub.write(self.screen, frame, int(t_on * fps), int(0.50 * fps), camera=None, animation_style="spark_trace")
                elif idx == 2:
                    show_exp = (t_sec >= self.t_ops_rep)
                    u_exp = ease_io(sec_window(t_sec, self.t_ops_rep, 0.35)) if show_exp else 0.0
                    w_mul = self.f_mul.get_width()
                    w_exp = self.f_mul_exp.get_width()
                    gap_me = 26.0
                    pair_start_x = cx_l - (w_mul + gap_me + w_exp) * 0.5
                    self.f_mul.opacity = int(255 * ca)
                    self.f_mul.x = lerp(cx_l - w_mul * 0.5, pair_start_x, u_exp)
                    self.f_mul.y = eq_y_log - self.f_mul.get_height() * 0.5
                    self.f_mul.write(self.screen, frame, int(t_on * fps), int(0.50 * fps), camera=None, animation_style="spark_trace")
                    if show_exp:
                        self.f_mul_exp.opacity = int(235 * ca)
                        self.f_mul_exp.x = pair_start_x + w_mul + gap_me
                        self.f_mul_exp.y = eq_y_log - self.f_mul_exp.get_height() * 0.5
                        self.f_mul_exp.write(self.screen, frame, int(self.t_ops_rep * fps), int(0.45 * fps), camera=None, animation_style="spark_trace")
                else:
                    self.f_div.opacity = int(255 * ca)
                    self.f_div.x = cx_l - self.f_div.get_width() * 0.5
                    self.f_div.y = eq_y_log - self.f_div.get_height() * 0.5
                    self.f_div.write(self.screen, frame, int(t_on * fps), int(0.48 * fps), camera=None, animation_style="spark_trace")

            if idx == 0:
                merge_u = ease_io(sec_window(t_sec, self.t_ops_merge, 0.90))
                gap = lerp(42.0 * sc, 13.0 * sc, merge_u)
                for i in range(3):
                    self._draw_lit_sphere(cx_p - gap - (2 - i) * 32.0 * sc, vis_y_px, 9.2 * sc, STUDIO_GLACIER, ca)
                for j in range(4):
                    self._draw_lit_sphere(cx_p + gap + j * 32.0 * sc, vis_y_px, 9.2 * sc, STUDIO_SAGE, ca)
            elif idx == 1:
                split_u = ease_io(sec_window(t_sec, self.t_ops_split, 0.90))
                for i in range(8):
                    is_rem = (i >= 3)
                    px = (cx_l - 22.0 * split_u + (i - 3.5) * 34.0 + (74.0 * split_u if is_rem else 0.0)) * sc
                    py = vis_y_px + (-16.0 * sc * split_u if is_rem else 0.0)
                    pa = ca * (1.0 - 0.62 * split_u if is_rem else 1.0)
                    self._draw_lit_sphere(px, py, 8.8 * sc, STUDIO_CORAL if is_rem else STUDIO_SAGE, pa)
            elif idx == 2:
                # 1st cluster appears softly after formula (~54.6s), clusters 2-3 ignite strictly on "बार-बार जोड़ने का" (~55.80 -> 57.50s)
                for grp in range(3):
                    t_grp = (self.t_ops_mul + 0.65) if grp == 0 else (self.t_ops_rep + (grp - 1) * 0.55)
                    gu = ease_overshoot(sec_window(t_sec, t_grp, 0.36))
                    if gu <= 0.01:
                        continue
                    gx = (cx_l + (grp - 1) * 140.0) * sc
                    ga = clamp01(gu) * ca
                    canvas.drawRoundRect(
                        skia.Rect.MakeLTRB(gx - 50.0 * sc, vis_y_px - 36.0 * sc, gx + 50.0 * sc, vis_y_px + 36.0 * sc),
                        12.0 * sc, 12.0 * sc,
                        skia.Paint(AntiAlias=True, Color=to_skia(STUDIO_AMBER, int(110 * ga)), StrokeWidth=1.8 * sc, Style=skia.Paint.kStroke_Style),
                    )
                    for r in range(2):
                        for c in range(3):
                            self._draw_lit_sphere(gx + (c - 1) * 26.0 * sc, vis_y_px + (r - 0.5) * 26.0 * sc, 6.8 * sc, STUDIO_AMBER, ga, is_gold=True)
            else:
                # Division equal partitioning runs strictly on "बराबर हिस्सों में बाँटने का" (60.56 -> 61.55s), holding solid until 62.35s!
                div_u = ease_io(sec_window(t_sec, self.t_ops_equal, 0.92))
                for bi in range(12):
                    grp = bi // 4
                    local = bi % 4
                    bx0 = (cx_l + (bi - 5.5) * 32.0) * sc
                    by0 = vis_y_px
                    gx = (cx_l + (grp - 1) * 140.0 + ((local % 2) - 0.5) * 28.0) * sc
                    gy = vis_y_px + ((local // 2) - 0.5) * 26.0 * sc
                    self._draw_lit_sphere(lerp(bx0, gx, div_u), lerp(by0, gy, div_u), 7.4 * sc, STUDIO_SAPPHIRE, ca)
                if div_u > 0.4:
                    ba = clamp01((div_u - 0.4) / 0.6) * ca
                    for grp in range(3):
                        gx = (cx_l + (grp - 1) * 140.0) * sc
                        canvas.drawRoundRect(
                            skia.Rect.MakeLTRB(gx - 42.0 * sc, vis_y_px - 36.0 * sc, gx + 42.0 * sc, vis_y_px + 36.0 * sc),
                            12.0 * sc, 12.0 * sc,
                            skia.Paint(AntiAlias=True, Color=to_skia(STUDIO_SAPPHIRE, int(115 * ba)), StrokeWidth=1.8 * sc, Style=skia.Paint.kStroke_Style),
                        )

    def _draw_beat4_order_of_ops(self, t_sec: float, frame: int) -> None:
        """58.97s -> 76.41s: Obsidian Tier Bar -> Live 3+4x2 Simplification -> Correct vs Broken Split."""
        sc = self.scale
        fps = max(1, int(self.fps))
        a_in = ease_out(sec_window(t_sec, self.t_b4, 0.42))
        a_out = self._silence_fade_out(t_sec, self.t_b4_spoken_end, self.t_b5)
        vis = a_in * a_out
        if vis <= 0.01:
            return

        canvas = self.screen.canvas
        self._draw_horizon_floor(780.0, vis)
        self._draw_heading("ORDER OF OPERATIONS", vis, accent=STUDIO_AMBER)

        # Tier Priority Obsidian Pill ignites right ON spoken word "fixed" (~60.81s)
        p_u = ease_out(sec_window(t_sec, self.t_dmas_fixed, 0.45)) * vis
        if p_u > 0.01:
            ty = 250.0 * sc
            self._blit_card(self.dmas_tier_pill, self.pixel_cx, ty, p_u)
            self.screen.draw_text("PRIORITY 1:   ×   ÷", (int(self.pixel_cx - 210 * sc), int(ty)), font=self.font_sub, color=STUDIO_AMBER, alpha=p_u, anchor="center")
            draw_faded_divider(canvas, self.pixel_cx, ty - 22.0 * sc, self.pixel_cx, color=STUDIO_AXIS, alpha=0.45 * p_u, width=1.4 * sc)
            self.screen.draw_text("PRIORITY 2:   +   −", (int(self.pixel_cx + 210 * sc), int(ty)), font=self.font_sub, color=STUDIO_GLACIER, alpha=p_u, anchor="center")

        # Main Centered Expression Phase (62.72 -> 74.56s) -> Split Comparison Phase (74.56 -> 79.48s)
        split_u = ease_io(sec_window(t_sec, self.t_dmas_bad, 0.52))
        if split_u < 0.99:
            center_a = vis * (1.0 - split_u)
            st_cx = self.pixel_cx
            st_cy = 580.0 * sc
            self._blit_card(self.dmas_center_card, st_cx, st_cy, center_a)

            t_simp = self.t_dmas_before + 0.95  # ~71.69s ("subtraction से")
            t_fin = self.t_dmas_before + 2.00   # ~72.74s ("पहले किया जाता है")
            with self.logical_canvas():
                if t_sec < t_simp + 0.35:
                    eq_fade = 1.0 - ease_in(sec_window(t_sec, t_simp, 0.35))
                    alpha_eq = center_a * eq_fade
                    if alpha_eq > 0.01:
                        eq = self.f_dmas_eq
                        ex = int(self.CX - eq.get_width() * 0.5)
                        ey = int(565.0 - eq.get_height() * 0.5)
                        eq.x, eq.y, eq.opacity = ex, ey, int(255 * alpha_eq)
                        eq.write(self.screen, frame, int(self.t_dmas_eq * fps), int(0.60 * fps), camera=None, animation_style="spark_trace")

                        # Sage highlight box locking onto "4 x 2" right ON "division और multiplication" (~68.86s)
                        grn_in = ease_out(sec_window(t_sec, self.t_dmas_ok, 0.45))
                        a_grn = grn_in * alpha_eq
                        if self.b_green and a_grn > 0.01:
                            pad = 22.0 * grn_in
                            gw = self.b_green[2] * eq.scale * grn_in + pad * 2
                            gh = eq.get_height() * grn_in + pad * 2
                            gcx = ex + self.b_green[0] * eq.scale + self.b_green[2] * eq.scale * 0.5
                            gcy = ey + eq.get_height() * 0.5
                            with self.screen.save_layer_alpha(int(255 * a_grn)):
                                self.screen.draw_rect((gcx - gw * 0.5, gcy - gh * 0.5, gw, gh), fill=(*STUDIO_SAGE, 52), stroke=STUDIO_SAGE, width=3.6, border_radius=14.0)

                if t_simp + 0.15 <= t_sec < t_fin + 0.35:
                    mid_in = ease_out(sec_window(t_sec, t_simp + 0.15, 0.32))
                    mid_out = 1.0 - ease_in(sec_window(t_sec, t_fin, 0.32))
                    alpha_mid = center_a * mid_in * mid_out
                    if alpha_mid > 0.01:
                        mid = self.f_dmas_mid
                        mid.x = int(self.CX - mid.get_width() * 0.5)
                        mid.y = int(565.0 - mid.get_height() * 0.5)
                        mid.opacity = int(255 * alpha_mid)
                        mid.write(self.screen, frame, int((t_simp + 0.15) * fps), int(0.40 * fps), camera=None, animation_style="spark_trace")

                if t_sec >= t_fin + 0.10:
                    fin_a = center_a * ease_out(sec_window(t_sec, t_fin + 0.10, 0.38))
                    if fin_a > 0.01:
                        fin = self.f_dmas_fin
                        fin.x = int(self.CX - fin.get_width() * 0.5)
                        fin.y = int(565.0 - fin.get_height() * 0.5)
                        fin.opacity = int(255 * fin_a)
                        fin.write(self.screen, frame, int((t_fin + 0.10) * fps), int(0.42 * fps), camera=None, animation_style="spark_trace")

        # Split Comparison ("अगर तुमने ये order तोड़ दिया, तो पूरा answer ही गलत हो जाएगा", 71.02s -> 76.4s)
        if split_u > 0.01:
            sa = vis * split_u
            l_cx, r_cx = 560.0 * sc, 1360.0 * sc
            c_cy = 580.0 * sc
            self._blit_card(self.dmas_ok_card, l_cx, c_cy, sa)
            self._blit_card(self.dmas_bad_card, r_cx, c_cy, sa)

            self.screen.draw_text("CORRECT ORDER", (int(l_cx), int(c_cy - 115.0 * sc)), font=self.font_card_title, color=STUDIO_SAGE, alpha=sa, anchor="center")
            draw_faded_divider(canvas, l_cx - 210.0 * sc, c_cy - 78.0 * sc, l_cx + 210.0 * sc, color=STUDIO_SAGE, alpha=0.45 * sa, width=1.6 * sc)
            self.screen.draw_text("BROKEN ORDER", (int(r_cx), int(c_cy - 115.0 * sc)), font=self.font_card_title, color=STUDIO_CORAL, alpha=sa, anchor="center")
            draw_faded_divider(canvas, r_cx - 210.0 * sc, c_cy - 78.0 * sc, r_cx + 210.0 * sc, color=STUDIO_CORAL, alpha=0.45 * sa, width=1.6 * sc)

            with self.logical_canvas():
                self.f_dmas_cmp_ok.opacity = int(255 * sa)
                self.f_dmas_cmp_ok.x = 560.0 - self.f_dmas_cmp_ok.get_width() * 0.5
                self.f_dmas_cmp_ok.y = 580.0 - self.f_dmas_cmp_ok.get_height() * 0.5 + 14.0
                self.f_dmas_cmp_ok.draw(self.screen, camera=None)

                w_lhs = self.f_dmas_bad_lhs.get_width()
                w_rhs = self.f_dmas_bad_rhs.get_width()
                gap_eq = 24.0
                show_rhs = (t_sec >= self.t_dmas_wrong)
                u_rhs = ease_io(sec_window(t_sec, self.t_dmas_wrong, 0.25)) if show_rhs else 0.0
                full_sx = 1360.0 - (w_lhs + gap_eq + w_rhs) * 0.5
                self.f_dmas_bad_lhs.opacity = int(255 * sa)
                self.f_dmas_bad_lhs.x = lerp(1360.0 - w_lhs * 0.5, full_sx, u_rhs)
                self.f_dmas_bad_lhs.y = 580.0 - self.f_dmas_bad_lhs.get_height() * 0.5 + 14.0
                self.f_dmas_bad_lhs.write(self.screen, frame, int((self.t_dmas_bad + 0.85) * fps), int(0.65 * fps), camera=None, animation_style="spark_trace")

                if show_rhs:
                    self.f_dmas_bad_rhs.opacity = int(255 * sa * ease_out(sec_window(t_sec, self.t_dmas_wrong, 0.25)))
                    self.f_dmas_bad_rhs.x = full_sx + w_lhs + gap_eq
                    self.f_dmas_bad_rhs.y = 580.0 - self.f_dmas_bad_rhs.get_height() * 0.5 + 14.0
                    self.f_dmas_bad_rhs.write(self.screen, frame, int(self.t_dmas_wrong * fps), int(0.32 * fps), camera=None, animation_style="spark_trace")

            bad_badge_a = ease_out(sec_window(t_sec, self.t_dmas_wrong + 0.08, 0.28)) * sa
            self.screen.draw_text("VALID RESULT", (int(l_cx), int(c_cy + 125.0 * sc)), font=self.font_node_sm, color=STUDIO_SAGE, alpha=0.90 * sa, anchor="center")
            self.screen.draw_text("WRONG ANSWER", (int(r_cx), int(c_cy + 125.0 * sc)), font=self.font_node_sm, color=STUDIO_CORAL, alpha=0.95 * bad_badge_a, anchor="center")

    def _draw_beat5_number_theory(self, t_sec: float) -> None:
        """79.48s -> 93.26s: Host + Arithmetic->Number Theory branch (heading waits for 84.15s!) -> Chord Wheel."""
        sc = self.scale
        a_in = ease_out(sec_window(t_sec, self.t_b5, 0.42))
        a_out = self._silence_fade_out(t_sec, self.t_b5_spoken_end, self.t_b6)
        vis = a_in * a_out
        if vis <= 0.01:
            return

        canvas = self.screen.canvas
        # Heading stays ARITHMETIC while saying "अब इसी basic arithmetic से" -> shifts to NUMBER THEORY on "Number Theory" (84.15s)!
        if t_sec < self.t_nt_title:
            self._draw_heading("ARITHMETIC", vis * (1.0 - ease_io(sec_window(t_sec, self.t_nt_title - 0.35, 0.35))), accent=STUDIO_GLACIER)
        else:
            nt_h_u = ease_out(sec_window(t_sec, self.t_nt_title, 0.40))
            self._draw_heading("NUMBER THEORY", vis * nt_h_u, accent=STUDIO_AMBER if t_sec < self.t_nt_stage else STUDIO_GLACIER)

        # Phase 5A (79.48s -> P18 end ~85.16s): Host anchors branch emergence, fading inside silence [85.16 -> 85.64]
        intro_out = self._silence_fade_out(t_sec, self.t_p18_end, self.t_nt_stage)
        intro_vis = vis * intro_out
        if intro_vis > 0.01:
            self._draw_host(t_sec, 395.0, intro_vis, rim_color=STUDIO_AMBER if t_sec >= self.t_nt_title else STUDIO_GLACIER)
            c1_x, c2_x = 960.0 * sc, 1480.0 * sc
            c_y = 535.0 * sc
            self._blit_card(self.nt_branch_cards[0], c1_x, c_y, intro_vis)
            self.screen.draw_text("ARITHMETIC", (int(c1_x), int(c_y - 12.0 * sc)), font=self.font_card_title, color=STUDIO_GLACIER, alpha=intro_vis, anchor="center")
            self.screen.draw_text("OPERATIONS", (int(c1_x), int(c_y + 34.0 * sc)), font=self.font_node_sm, color=STUDIO_INK_DIM, alpha=intro_vis, anchor="center")

            br_u = ease_io(sec_window(t_sec, self.t_nt_branch, 0.60))
            if br_u > 0.01:
                bp = skia.Path()
                bp.moveTo(c1_x + 180.0 * sc, c_y)
                bp.lineTo(lerp(c1_x + 180.0 * sc, c2_x - 195.0 * sc, br_u), c_y)
                draw_luminous_path(canvas, bp, STUDIO_AMBER, base_width=3.2, alpha=intro_vis, scale=sc)
                nt_card_u = ease_out(sec_window(t_sec, self.t_nt_title, 0.40))
                if nt_card_u > 0.01:
                    self._blit_card(self.nt_branch_cards[1], c2_x, c_y, intro_vis * nt_card_u)
                    self.screen.draw_text("NUMBER", (int(c2_x), int(c_y - 18.0 * sc)), font=self.font_card_title, color=STUDIO_AMBER, alpha=intro_vis * nt_card_u, anchor="center")
                    self.screen.draw_text("THEORY", (int(c2_x), int(c_y + 28.0 * sc)), font=self.font_card_title, color=STUDIO_INK_HERO, alpha=intro_vis * nt_card_u, anchor="center")

        # Phase 5B (83.68s -> 92.95s): Measurement Dissolve (85.6..88.4s) -> Centered Chord Wheel (88.8..92.6s!)
        stage_in = ease_out(sec_window(t_sec, self.t_nt_stage, 0.42)) * vis
        if stage_in <= 0.01:
            return
        self._draw_horizon_floor(845.0, stage_in)

        diss_u = ease_io(sec_window(t_sec, self.t_nt_prop - 0.15, 1.15))
        tool_a = stage_in * (1.0 - diss_u)
        if tool_a > 0.01:
            mcx = self.pixel_cx - 420.0 * sc
            mcy = 550.0 * sc
            self._blit_card(self.nt_meas_card, mcx, mcy, tool_a)
            # Ruler ("cm")
            rx, ry = mcx, 415.0 * sc
            rw, rh = 240.0 * sc, 52.0 * sc
            rp = skia.Path()
            rp.addRect(skia.Rect.MakeLTRB(rx - rw * 0.5, ry - rh * 0.5, rx + rw * 0.5, ry + rh * 0.5))
            draw_luminous_path(canvas, rp, STUDIO_AXIS, base_width=2.0, alpha=tool_a, scale=sc)
            for ti in range(1, 10):
                tx = rx - rw * 0.5 + ti * (rw / 10.0)
                th = (22.0 if ti % 5 == 0 else 13.0) * sc
                canvas.drawLine(tx, ry - rh * 0.5, tx, ry - rh * 0.5 + th, skia.Paint(AntiAlias=True, Color=to_skia(STUDIO_AXIS, int(215 * tool_a)), StrokeWidth=1.8 * sc))
            self.screen.draw_text("LENGTH  (cm)", (int(rx), int(ry + 52.0 * sc)), font=self.font_node_sm, color=STUDIO_INK_PRIMARY, alpha=tool_a, anchor="center")

            # Balance Scale ("kg")
            sx, sy = mcx, 620.0 * sc
            sp = skia.Path()
            sp.moveTo(sx - 92.0 * sc, sy); sp.lineTo(sx + 92.0 * sc, sy)
            sp.moveTo(sx, sy); sp.lineTo(sx, sy + 56.0 * sc)
            sp.moveTo(sx - 48.0 * sc, sy + 56.0 * sc); sp.lineTo(sx + 48.0 * sc, sy + 56.0 * sc)
            draw_luminous_path(canvas, sp, STUDIO_AXIS, base_width=2.0, alpha=tool_a, scale=sc)
            self.screen.draw_text("WEIGHT  (kg)", (int(sx), int(sy + 92.0 * sc)), font=self.font_node_sm, color=STUDIO_INK_PRIMARY, alpha=tool_a, anchor="center")

            # Coral dismiss cross strictly ON spoken words "नहीं नापते" (~86.58s)
            cr_u = ease_out(sec_window(t_sec, self.t_nt_no, 0.38)) * tool_a
            if cr_u > 0.01:
                xp = skia.Path()
                xp.moveTo(mcx - 135.0 * sc, mcy - 175.0 * sc); xp.lineTo(mcx + 135.0 * sc, mcy + 175.0 * sc)
                xp.moveTo(mcx + 135.0 * sc, mcy - 175.0 * sc); xp.lineTo(mcx - 135.0 * sc, mcy + 175.0 * sc)
                draw_luminous_path(canvas, xp, STUDIO_CORAL, base_width=2.8, alpha=0.58 * cr_u, scale=sc)

        if 0.02 < diss_u < 0.98:
            part_a = math.sin(diss_u * math.pi) * stage_in
            for ox, oy, travel, dy, rad in self.dissolve_seeds:
                px = self.pixel_cx - 420.0 * sc + ox * sc + diss_u * 460.0 * sc + travel * 0.35 * sc * diss_u
                py = 550.0 * sc + oy * sc + math.sin(diss_u * 4.0 + dy) * 32.0 * sc
                self._draw_lit_sphere(px, py, rad * sc * (1.0 - 0.45 * diss_u), STUDIO_GLACIER, part_a)

        # Living 1..12 Divisibility Network ("behavior और उनकी properties" -> primes have no incoming divisors!)
        shift_center = ease_io(sec_window(t_sec, self.t_nt_prop + 0.05, 1.05))
        lcx = lerp(self.pixel_cx + 220.0 * sc, self.pixel_cx, shift_center)
        lcy = lerp(540.0 * sc, 500.0 * sc, shift_center)
        lrad = lerp(255.0 * sc, 242.0 * sc, shift_center)
        la = stage_in
        draw_studio_glow_circle(canvas, lcx, lcy, lrad * 1.25, STUDIO_SAPPHIRE, alpha=0.14 * la)
        canvas.drawCircle(lcx, lcy, lrad, skia.Paint(AntiAlias=True, Color=to_skia(STUDIO_AXIS, int(125 * la)), StrokeWidth=1.8 * sc, Style=skia.Paint.kStroke_Style))

        pts = [
            (lcx + lrad * math.cos((k - 1) * (math.tau / 12.0) - math.pi * 0.5),
             lcy + lrad * math.sin((k - 1) * (math.tau / 12.0) - math.pi * 0.5))
            for k in range(1, 13)
        ]
        primes_set = {2, 3, 5, 7, 11}
        lat_node_r = 34.0 * sc

        # Authentic proper-divisor directed links (d -> m where 2 <= d < m <= 12 and m % d == 0)
        div_edges = [
            (d, m) for d in range(2, 7) for m in range(d * 2, 13, d)
        ]
        chord_u = ease_io(sec_window(t_sec, self.t_nt_stage + 0.55, 1.65))
        for ei, (d_val, m_val) in enumerate(div_edges):
            edge_u = clamp01((chord_u - ei * 0.035) / 0.58)
            if edge_u <= 0.01:
                continue
            x1, y1 = pts[d_val - 1]
            x2, y2 = pts[m_val - 1]
            dx, dy = x2 - x1, y2 - y1
            dist = math.hypot(dx, dy)
            if dist <= 1e-3:
                continue
            ux, uy = dx / dist, dy / dist
            sx0, sy0 = x1 + ux * (lat_node_r + 2.0 * sc), y1 + uy * (lat_node_r + 2.0 * sc)
            tx1, ty1 = x2 - ux * (lat_node_r + 5.0 * sc), y2 - uy * (lat_node_r + 5.0 * sc)
            ex, ey = lerp(sx0, tx1, edge_u), lerp(sy0, ty1, edge_u)
            edge_col = STUDIO_AMBER if d_val in primes_set else STUDIO_GLACIER
            cp = skia.Path()
            cp.moveTo(sx0, sy0)
            cp.lineTo(ex, ey)
            draw_luminous_path(canvas, cp, edge_col, base_width=1.9, alpha=0.52 * la, scale=sc)
            if edge_u > 0.25:
                ah_len = 10.5 * sc
                px_n, py_n = -uy, ux
                ah = skia.Path()
                ah.moveTo(ex, ey)
                ah.lineTo(ex - ux * ah_len + px_n * (ah_len * 0.52), ey - uy * ah_len + py_n * (ah_len * 0.52))
                ah.lineTo(ex - ux * ah_len - px_n * (ah_len * 0.52), ey - uy * ah_len - py_n * (ah_len * 0.52))
                ah.close()
                canvas.drawPath(ah, skia.Paint(AntiAlias=True, Color=to_skia(edge_col, int(205 * la * min(1.0, edge_u * 1.4))), Style=skia.Paint.kFill_Style))

        for k in range(1, 13):
            px, py = pts[k - 1]
            is_p = (k in primes_set)
            ncol = STUDIO_AXIS if k == 1 else (STUDIO_AMBER if is_p else STUDIO_GLACIER)
            if is_p:
                draw_studio_glow_circle(canvas, px, py, 48.0 * sc, STUDIO_AMBER, alpha=0.28 * la)
            canvas.drawCircle(px, py, lat_node_r, skia.Paint(AntiAlias=True, Color=to_skia(COLOR_BG_VOID, int(246 * la))))
            canvas.drawCircle(px, py, lat_node_r, skia.Paint(AntiAlias=True, Color=to_skia(ncol, int(230 * la)), StrokeWidth=(2.8 if is_p else 2.2) * sc, Style=skia.Paint.kStroke_Style))
            self.screen.draw_text(str(k), (int(px), int(py)), font=self.font_lattice, color=STUDIO_AMBER if is_p else STUDIO_INK_HERO, alpha=la, anchor="center")

        # Self-explanatory Legend Row once the wheel settles cleanly at center stage
        leg_a = la * ease_io(clamp01((shift_center - 0.30) / 0.55))
        if leg_a > 0.01:
            ly = 875.0 * sc
            # Item 1: Primes (Amber)
            p1x = lcx - 340.0 * sc
            canvas.drawCircle(p1x - 148.0 * sc, ly, 9.0 * sc, skia.Paint(AntiAlias=True, Color=to_skia(STUDIO_AMBER, int(235 * leg_a)), StrokeWidth=2.6 * sc, Style=skia.Paint.kStroke_Style))
            self.screen.draw_text("Primes (No Divisors)", (int(p1x - 126.0 * sc), int(ly)), font=self.font_node_sm, color=STUDIO_AMBER, alpha=leg_a, anchor="midleft")
            # Item 2: Composites (Glacier)
            p2x = lcx + 15.0 * sc
            canvas.drawCircle(p2x - 88.0 * sc, ly, 9.0 * sc, skia.Paint(AntiAlias=True, Color=to_skia(STUDIO_GLACIER, int(235 * leg_a)), StrokeWidth=2.4 * sc, Style=skia.Paint.kStroke_Style))
            self.screen.draw_text("Composites", (int(p2x - 66.0 * sc), int(ly)), font=self.font_node_sm, color=STUDIO_GLACIER, alpha=leg_a, anchor="midleft")
            # Item 3: Divisor Arrow
            p3x = lcx + 245.0 * sc
            ap = skia.Path()
            ap.moveTo(p3x - 52.0 * sc, ly); ap.lineTo(p3x - 14.0 * sc, ly)
            draw_luminous_path(canvas, ap, STUDIO_AMBER, base_width=2.2, alpha=0.85 * leg_a, scale=sc)
            ah2 = skia.Path()
            ah2.moveTo(p3x - 8.0 * sc, ly)
            ah2.lineTo(p3x - 20.0 * sc, ly - 5.5 * sc)
            ah2.lineTo(p3x - 20.0 * sc, ly + 5.5 * sc)
            ah2.close()
            canvas.drawPath(ah2, skia.Paint(AntiAlias=True, Color=to_skia(STUDIO_AMBER, int(230 * leg_a))))
            self.screen.draw_text("Factor -> Multiple", (int(p3x + 6.0 * sc), int(ly)), font=self.font_node_sm, color=STUDIO_INK_PRIMARY, alpha=leg_a, anchor="midleft")

    def _draw_beat6_prime_blocks(self, t_sec: float) -> None:
        """92.99s -> 110.30s: Obsidian Factor Trees + Indivisible Prime Atom Building Blocks Shelf."""
        sc = self.scale
        a_in = ease_out(sec_window(t_sec, self.t_b6, 0.48))
        a_out = self._silence_fade_out(t_sec, self.t_b6_spoken_end, self.t_b7)
        vis = a_in * a_out
        if vis <= 0.01:
            return

        canvas = self.screen.canvas
        self._draw_horizon_floor(845.0, vis)
        self._draw_heading("PRIME NUMBERS", vis, accent=STUDIO_AMBER)

        lx, rx = self.pixel_cx - 380.0 * sc, self.pixel_cx + 380.0 * sc
        tree_cy = 465.0 * sc
        self._blit_card(self.prime_tree_cards[0], lx, tree_cy, vis)
        self._blit_card(self.prime_tree_cards[1], rx, tree_cy, vis)

        def _draw_factor_node(cx: float, cy: float, label: str, is_prime: bool, na: float) -> None:
            if na <= 0.01:
                return
            rad = 42.0 * sc
            col = STUDIO_AMBER if is_prime else STUDIO_GLACIER
            if is_prime:
                draw_studio_glow_circle(canvas, cx, cy, 64.0 * sc, STUDIO_AMBER, alpha=0.42 * na)
            canvas.drawCircle(cx, cy, rad, skia.Paint(AntiAlias=True, Color=to_skia(COLOR_BG_CARD, int(248 * na))))
            canvas.drawCircle(cx, cy, rad, skia.Paint(AntiAlias=True, Color=to_skia(col, int(235 * na)), StrokeWidth=(3.2 if is_prime else 2.2) * sc, Style=skia.Paint.kStroke_Style))
            self.screen.draw_text(label, (int(cx), int(cy)), font=self.font_tick, color=STUDIO_AMBER if is_prime else STUDIO_INK_HERO, alpha=na, anchor="center")

        def _draw_branch(p1, p2, col, ba: float) -> None:
            if ba <= 0.01:
                return
            ep = skia.Path()
            ep.moveTo(p1[0], p1[1])
            ep.lineTo(lerp(p1[0], p2[0], ba), lerp(p1[1], p2[1], ba))
            draw_luminous_path(canvas, ep, col, base_width=2.6, alpha=0.85 * vis, scale=sc)

        y0, y1, y2 = 305.0 * sc, 465.0 * sc, 625.0 * sc
        # Left Factor Tree: 12 -> 4 x 3 -> 2 x 2 x 3 (aligned to "whole numbers ... divide")
        u_l0 = ease_out(sec_window(t_sec, self.t_b6 + 1.6, 0.45)) * vis
        u_l1 = ease_out(sec_window(t_sec, self.t_pr_split, 0.55))
        u_l2 = ease_out(sec_window(t_sec, self.t_pr_div - 0.65, 0.55))
        if u_l1 > 0.01:
            _draw_branch((lx, y0), (lx - 110.0 * sc, y1), STUDIO_GLACIER, u_l1)
            _draw_branch((lx, y0), (lx + 110.0 * sc, y1), STUDIO_AMBER, u_l1)
        if u_l2 > 0.01:
            _draw_branch((lx - 110.0 * sc, y1), (lx - 190.0 * sc, y2), STUDIO_AMBER, u_l2)
            _draw_branch((lx - 110.0 * sc, y1), (lx - 30.0 * sc, y2), STUDIO_AMBER, u_l2)
        _draw_factor_node(lx, y0, "12", False, u_l0)
        _draw_factor_node(lx - 110.0 * sc, y1, "4", False, u_l1 * vis)
        _draw_factor_node(lx + 110.0 * sc, y1, "3", True, u_l1 * vis)
        _draw_factor_node(lx - 190.0 * sc, y2, "2", True, u_l2 * vis)
        _draw_factor_node(lx - 30.0 * sc, y2, "2", True, u_l2 * vis)

        # Right Factor Tree: 30 -> 6 x 5 -> 2 x 3 x 5
        u_r0 = ease_out(sec_window(t_sec, self.t_b6 + 2.2, 0.45)) * vis
        u_r1 = ease_out(sec_window(t_sec, self.t_pr_split + 0.55, 0.55))
        u_r2 = ease_out(sec_window(t_sec, self.t_pr_div, 0.55))
        if u_r1 > 0.01:
            _draw_branch((rx, y0), (rx - 110.0 * sc, y1), STUDIO_GLACIER, u_r1)
            _draw_branch((rx, y0), (rx + 110.0 * sc, y1), STUDIO_AMBER, u_r1)
        if u_r2 > 0.01:
            _draw_branch((rx - 110.0 * sc, y1), (rx - 190.0 * sc, y2), STUDIO_AMBER, u_r2)
            _draw_branch((rx - 110.0 * sc, y1), (rx - 30.0 * sc, y2), STUDIO_AMBER, u_r2)
        _draw_factor_node(rx, y0, "30", False, u_r0)
        _draw_factor_node(rx - 110.0 * sc, y1, "6", False, u_r1 * vis)
        _draw_factor_node(rx + 110.0 * sc, y1, "5", True, u_r1 * vis)
        _draw_factor_node(rx - 190.0 * sc, y2, "2", True, u_r2 * vis)
        _draw_factor_node(rx - 30.0 * sc, y2, "3", True, u_r2 * vis)

        # Bottom Indivisible Prime Atom Shelf strictly ON "building blocks" (~105.65s)
        sh_in = ease_out(sec_window(t_sec, self.t_pr_blocks - 0.15, 0.42)) * vis
        if sh_in > 0.01:
            row_y = 840.0 * sc
            self._blit_card(self.prime_shelf_card, self.pixel_cx, row_y, sh_in)
            primes = (2, 3, 5, 7, 11, 13, 17)
            for idx, p_val in enumerate(primes):
                pu = ease_overshoot(sec_window(t_sec, self.t_pr_blocks + idx * 0.14, 0.36))
                if pu > 0.01:
                    px = self.pixel_cx + (idx - 3) * 148.0 * sc
                    _draw_factor_node(px, row_y, str(p_val), True, clamp01(pu) * sh_in)

    def _draw_beat7_cryptography(self, t_sec: float, frame: int) -> None:
        """110.30s -> 132.42s: Asymmetric Multiply vs Factorize Cards -> Hex Vault Protecting Banking & Chats."""
        sc = self.scale
        fps = max(1, int(self.fps))
        a_in = ease_out(sec_window(t_sec, self.t_b7, 0.55))
        a_out = 1.0 - ease_io(sec_window(t_sec, self.meta["duration_s"] - 0.15, 0.65))
        vis = a_in * a_out
        if vis <= 0.01:
            return

        canvas = self.screen.canvas
        self._draw_horizon_floor(825.0, vis)
        self._draw_heading("CRYPTOGRAPHY", vis, accent=STUDIO_GLACIER)

        left_cx = self.pixel_cx - 380.0 * sc
        right_cx = self.pixel_cx + 380.0 * sc
        card_cy = 375.0 * sc

        # Left Card: Multiply (Easy) -> 13 x 17 = 221 strictly ON "multiply" (~112.72s)
        l_u = ease_out(sec_window(t_sec, self.t_b7 + 0.15, 0.45))
        if l_u > 0.01:
            la = l_u * vis
            self._blit_card(self.cry_left_card, left_cx, card_cy, la)
            self.screen.draw_text("MULTIPLY  (EASY)", (int(left_cx), int(card_cy - 115.0 * sc)), font=self.font_card_title, color=STUDIO_SAGE, alpha=la, anchor="center")
            draw_faded_divider(canvas, left_cx - 220.0 * sc, card_cy - 78.0 * sc, left_cx + 220.0 * sc, color=STUDIO_SAGE, alpha=0.40 * la, width=1.5 * sc)
            with self.logical_canvas():
                self.f_cry_easy.opacity = int(255 * la)
                self.f_cry_easy.x = (self.CX - 380.0) - self.f_cry_easy.get_width() * 0.5
                self.f_cry_easy.y = 375.0 - self.f_cry_easy.get_height() * 0.5 - 6.0
                self.f_cry_easy.write(self.screen, frame, int(self.t_cry_mul * fps), int(0.65 * fps), camera=None, animation_style="spark_trace")

            flow_u = ease_io(sec_window(t_sec, self.t_cry_easy, 0.65))
            if flow_u > 0.01:
                x_s, x_e = left_cx - 175.0 * sc, lerp(left_cx - 175.0 * sc, left_cx + 175.0 * sc, flow_u)
                y_l = card_cy + 88.0 * sc
                fp = skia.Path()
                fp.moveTo(x_s, y_l)
                fp.lineTo(x_e, y_l)
                draw_luminous_path(canvas, fp, STUDIO_SAGE, base_width=3.8, alpha=la, scale=sc)
                if flow_u > 0.25:
                    ah = skia.Path()
                    ah.moveTo(x_e + 8.0 * sc, y_l)
                    ah.lineTo(x_e - 8.0 * sc, y_l - 8.0 * sc)
                    ah.lineTo(x_e - 8.0 * sc, y_l + 8.0 * sc)
                    ah.close()
                    canvas.drawPath(ah, skia.Paint(AntiAlias=True, Color=to_skia(STUDIO_SAGE, int(245 * la))))

        # Right Card: Factorize (Hard) -> 221 = ? x ? + branches ON "तोड़ना बेहद मुश्किल" (~119.95s)
        r_u = ease_out(sec_window(t_sec, self.t_cry_hard, 0.45))
        if r_u > 0.01:
            ra = r_u * vis
            self._blit_card(self.cry_right_card, right_cx, card_cy, ra)
            self.screen.draw_text("FACTORIZE  (HARD)", (int(right_cx), int(card_cy - 115.0 * sc)), font=self.font_card_title, color=STUDIO_CORAL, alpha=ra, anchor="center")
            draw_faded_divider(canvas, right_cx - 220.0 * sc, card_cy - 78.0 * sc, right_cx + 220.0 * sc, color=STUDIO_CORAL, alpha=0.40 * ra, width=1.5 * sc)
            with self.logical_canvas():
                self.f_cry_hard.opacity = int(255 * ra)
                self.f_cry_hard.x = (self.CX + 380.0) - self.f_cry_hard.get_width() * 0.5
                self.f_cry_hard.y = 375.0 - self.f_cry_hard.get_height() * 0.5 - 24.0
                self.f_cry_hard.write(self.screen, frame, int((self.t_cry_hard + 1.8) * fps), int(0.75 * fps), camera=None, animation_style="spark_trace")

            root_pt = (right_cx, card_cy + 16.0 * sc)
            trials = ("÷2", "÷3", "÷5", "÷7", "÷11")
            for ti, t_lbl in enumerate(trials):
                tu = ease_out(sec_window(t_sec, self.t_cry_break + ti * 0.22, 0.36))
                if tu <= 0.01:
                    continue
                tx = right_cx + (ti - 2) * 112.0 * sc
                ty = card_cy + 105.0 * sc
                tp = skia.Path()
                tp.moveTo(root_pt[0], root_pt[1])
                tp.lineTo(lerp(root_pt[0], tx, tu), lerp(root_pt[1], ty, tu))
                draw_luminous_path(canvas, tp, STUDIO_CORAL, base_width=2.0, alpha=0.82 * ra, scale=sc)
                if tu > 0.85:
                    t_rad = 29.0 * sc
                    canvas.drawCircle(tx, ty, t_rad, skia.Paint(AntiAlias=True, Color=to_skia(COLOR_BG_VOID, int(245 * ra))))
                    canvas.drawCircle(tx, ty, t_rad, skia.Paint(AntiAlias=True, Color=to_skia(STUDIO_CORAL, int(230 * ra)), StrokeWidth=2.2 * sc, Style=skia.Paint.kStroke_Style))
                    self.screen.draw_text(t_lbl, (int(tx), int(ty)), font=self.font_node_sm, color=STUDIO_CORAL, alpha=ra, anchor="center")

        # Bottom Cryptographic Vault + Protected Services ("modern cryptography... online banking और private chats safe रहती हैं")
        lock_u = ease_out(sec_window(t_sec, self.t_cry_vault, 0.80))
        if lock_u > 0.01:
            la = lock_u * vis
            lx, ly = self.pixel_cx, 770.0 * sc
            shackle_drop = ease_io(sec_window(t_sec, self.t_cry_safe - 0.25, 0.55))
            shield_col = STUDIO_SAGE if shackle_drop > 0.85 else STUDIO_AMBER

            # Converging security lines from upper cards -> central Vault + Flanking Pills
            for sx_src in (left_cx, right_cx):
                sp = skia.Path()
                sp.moveTo(sx_src, card_cy + 165.0 * sc)
                sp.quadTo(sx_src, ly - 95.0 * sc, lx, ly - 120.0 * sc)
                draw_luminous_path(canvas, sp, shield_col, base_width=2.0, alpha=0.38 * la, scale=sc)

            # Flanking protected domain pills: ONLINE BANKING & PRIVATE CHATS synced individually to words!
            for p_cx, p_lbl, p_t in (
                (self.pixel_cx - 430.0 * sc, "ONLINE BANKING", self.t_cry_bank),
                (self.pixel_cx + 430.0 * sc, "PRIVATE CHATS", self.t_cry_chat),
            ):
                pill_u = ease_out(sec_window(t_sec, p_t, 0.42)) * la
                if pill_u > 0.01:
                    c_dir = 1.0 if p_cx < lx else -1.0
                    lp = skia.Path()
                    lp.moveTo(p_cx + c_dir * 155.0 * sc, ly)
                    lp.lineTo(lx - c_dir * 128.0 * sc, ly)
                    draw_luminous_path(canvas, lp, shield_col, base_width=2.4, alpha=0.68 * pill_u, scale=sc)
                    self._blit_card(self.cry_pill_card, p_cx, ly, pill_u)
                    self.screen.draw_text(p_lbl, (int(p_cx), int(ly)), font=self.font_node_sm, color=STUDIO_INK_HERO, alpha=pill_u, anchor="center")

            draw_studio_glow_circle(canvas, lx, ly, 175.0 * sc, shield_col, alpha=0.32 * la)
            hex_p = skia.Path()
            hr = 122.0 * sc
            for hi in range(6):
                ha = hi * math.tau / 6.0 - math.pi * 0.5
                px, py = lx + hr * math.cos(ha), ly + hr * math.sin(ha)
                if hi == 0:
                    hex_p.moveTo(px, py)
                else:
                    hex_p.lineTo(px, py)
            hex_p.close()
            draw_luminous_path(canvas, hex_p, shield_col, base_width=2.8, alpha=0.82 * la, scale=sc)

            # Precision Padlock body + snapping shackle
            shackle_y_off = lerp(-18.0 * sc, 0.0, shackle_drop)
            sh_p = skia.Path()
            sh_r = 25.0 * sc
            sh_p.moveTo(lx - sh_r, ly - 10.0 * sc + shackle_y_off)
            sh_p.lineTo(lx - sh_r, ly - 38.0 * sc + shackle_y_off)
            sh_p.arcTo(skia.Rect.MakeLTRB(lx - sh_r, ly - 63.0 * sc + shackle_y_off, lx + sh_r, ly - 12.0 * sc + shackle_y_off), 180.0, 180.0, False)
            sh_p.lineTo(lx + sh_r, ly - 10.0 * sc + shackle_y_off)
            draw_luminous_path(canvas, sh_p, shield_col, base_width=4.0, alpha=la, scale=sc)

            body_rect = skia.Rect.MakeLTRB(lx - 40.0 * sc, ly - 12.0 * sc, lx + 40.0 * sc, ly + 50.0 * sc)
            canvas.drawRoundRect(body_rect, 12.0 * sc, 12.0 * sc, skia.Paint(AntiAlias=True, Color=to_skia(COLOR_BG_CARD, int(248 * la))))
            bp = skia.Path()
            bp.addRoundRect(body_rect, 12.0 * sc, 12.0 * sc)
            draw_luminous_path(canvas, bp, shield_col, base_width=3.2, alpha=la, scale=sc)
            canvas.drawCircle(lx, ly + 16.0 * sc, 6.8 * sc, skia.Paint(AntiAlias=True, Color=to_skia(shield_col, int(255 * la))))

    def draw(self, frame: int) -> None:
        t_sec = frame / float(max(1, self.fps))
        self.micro_motion(frame)

        draw_void_backdrop(self.screen)
        self.bg_aurora.draw(self.screen, frame)
        self._draw_studio_depth(t_sec)

        if t_sec < self.t_b2:
            self._draw_beat1_counting(t_sec)
        elif t_sec < self.t_b3:
            self._draw_beat2_number_line(t_sec)
        elif t_sec < self.t_b4:
            self._draw_beat3_arithmetic_ops(t_sec, frame)
        elif t_sec < self.t_b5:
            self._draw_beat4_order_of_ops(t_sec, frame)
        elif t_sec < self.t_b6:
            self._draw_beat5_number_theory(t_sec)
        elif t_sec < self.t_b7:
            self._draw_beat6_prime_blocks(t_sec)
        else:
            self._draw_beat7_cryptography(t_sec, frame)


if __name__ == "__main__":
    Scene2.run()
