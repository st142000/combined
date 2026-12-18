"""Gridnum All of Maths (Phase 4) — Scene 6: Mathematical Logic, Axiomatic Rigor, Set Theory & CSG Set Operations."""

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
from clients.gridnum._brand.palette import (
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
    draw_luminous_gradient_path,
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
from engine.geometry.two_d import Circle2D, Rect2D, RegularPolygon2D
from engine.graphs import LineGraph, NetworkTree, Table
from engine.typesetting import Formula
from engine.ui import (
    UIRenderer,
    draw_curve_callout_pill,
    draw_faded_divider,
    draw_studio_panel,
)


class _GraphCam:
    """Centered camera adapter mapping world origin to screen center at resolution scale."""

    def __init__(self, cx: float, cy: float, zoom: float, pan_x: float = 0.0, pan_y: float = 0.0):
        self.cx = float(cx)
        self.cy = float(cy)
        self.zoom = float(zoom)
        self.base_zoom = float(zoom)
        self.pan_x = float(pan_x)
        self.pan_y = float(pan_y)
        self.screen_w = int(round(cx * 2))
        self.screen_h = int(round(cy * 2))

    def transform(self, x: float, y: float):
        return self.cx + (float(x) - self.pan_x) * self.zoom, self.cy + (float(y) - self.pan_y) * self.zoom


class _BurstParticle:
    """Stateless closed-form particle burst evaluated purely as a function of elapsed seconds."""

    __slots__ = ("x0", "y0", "vx0", "vy0", "decay", "radius", "col")

    def __init__(self, x0: float, y0: float, col, rng: random.Random):
        ang = rng.uniform(0.0, math.tau)
        spd = rng.uniform(130.0, 620.0)
        self.x0 = float(x0)
        self.y0 = float(y0)
        self.vx0 = math.cos(ang) * spd
        self.vy0 = math.sin(ang) * spd
        self.decay = rng.uniform(0.70, 1.35)
        self.radius = rng.uniform(2.2, 5.4)
        self.col = col

    def draw(self, canvas: skia.Canvas, dt_s: float, sc: float, alpha_mul: float = 1.0) -> None:
        if dt_s < 0.0:
            return
        life = 1.0 - self.decay * dt_s
        if life <= 0.01:
            return
        drag = 2.6
        disp = (1.0 - math.exp(-drag * dt_s)) / drag
        px = (self.x0 + self.vx0 * disp) * sc
        py = (self.y0 + self.vy0 * disp) * sc
        a = clamp01(life) * clamp01(alpha_mul)
        r = max(1.0, self.radius * sc * (0.45 + 0.55 * life))
        draw_studio_glow_circle(canvas, px, py, r * 3.4, self.col, alpha=0.45 * a)
        canvas.drawCircle(px, py, r, skia.Paint(AntiAlias=True, Color=to_skia(self.col, int(255 * a))))


class _SetNodeItem:
    """Deterministic set element inside a Venn circle with label and studio accent."""

    __slots__ = ("x", "y", "col", "kind", "label", "is_overlap", "phase")

    def __init__(self, x: float, y: float, col, kind: str, label: str, is_overlap: bool, phase: float):
        self.x = float(x)
        self.y = float(y)
        self.col = col
        self.kind = kind
        self.label = label
        self.is_overlap = bool(is_overlap)
        self.phase = float(phase)


def _intuition_curve(x: float) -> float:
    return 1.35 + 0.55 * math.sin(1.25 * x) + 0.22 * x


def _inv_pos(x: float) -> float:
    return 1.0 / max(0.20, float(x))


def _inv_neg(x: float) -> float:
    return 1.0 / min(-0.20, float(x))


class Scene6(GameScene):
    """Scene 6 — Axiomatic Rigor, Mathematical Logic, Set Theory & Visual Set Operations."""

    def setup(self) -> None:
        self.meta = setup_scene_narration(self, scene_num=6, attach_audio=True, include_bridge_pad=True)
        self.enable_micro_motion(preset="cinematic", amplitude=0.65, pause_gain=0.80, camera_drift=False)

        self.ui = UIRenderer(self, use_gl=True)
        self.font_head = self.get_font("Oswald-Bold.ttf", 92)
        self.font_sub = self.get_font("Oswald-Bold.ttf", 44)
        self.font_card_title = self.get_font("Oswald-Bold.ttf", 38)
        self.font_badge = self.get_font("Inter_24pt-Bold.ttf", 26)
        self.font_label = self.get_font("Inter_24pt-Bold.ttf", 24)
        self.font_mono = self.get_font("FiraCode-Bold.ttf", 28)

        self.bg_aurora = aurora_studio(
            width=self.pixel_w,
            height=self.pixel_h,
            scale=self.scale,
            color_b=(10, 12, 18),
            color_a=(20, 24, 34),
            aurora_blooms=(
                ((0.15, 0.16), (44, 58, 92), 0.60, 0.17),
                ((0.86, 0.82), (28, 70, 84), 0.64, 0.15),
                ((0.82, 0.15), (96, 62, 48), 0.46, 0.09),
            ),
            grain_alpha=0.042,
        )

        self.depth_specks = [
            {
                "x0": ((i * 197 + 83) % 2100) - 90.0,
                "y0": ((i * 131 + 47) % 1080),
                "depth": 0.18 if (i % 3 == 0) else (0.30 if i % 3 == 1 else 0.44),
                "r": 1.6 + (i % 4) * 0.72,
                "alpha": 0.16 + (i % 5) * 0.04,
                "phase": i * 0.71,
                "col": (STUDIO_GLACIER, STUDIO_SAPPHIRE, STUDIO_INK_HERO, STUDIO_AMBER)[i % 4],
            }
            for i in range(56)
        ]

        # ── Canonical Gridnum Host (Locked Identity + Video Suit Wardrobe) ──
        self.speech_track = SpeechSyncTrack(
            audio_path=self.meta["wav_path"],
            transcript_json=self.meta["timeline_path"],
            fps=max(12, int(self.fps)),
            seed=106,
        )
        anchor_cfg = get_video_host_config(head_yaw=0.04, body_yaw=0.03, light_angle=-135.0)
        self.anchor_char = PuppetCharacter(scale_factor=640, config=anchor_cfg, use_gl=True)

        # ── Beat Anchors Locked to Verified WAV Silence Valleys & Spoken Audio ──
        self.timeline.schedule_on_phrase("b2_logic_os", "इसकी शुरुआत Mathematical", lead_sec=0.07, fallback_start=21.55)
        b3_ev = self.timeline.schedule_on_phrase("b3_set_theory", "लेकिन logic को", lead_sec=0.07, fallback_start=46.35)
        b4_ev = self.timeline.schedule_on_phrase("b4_set_operations", "एक बार ये", lead_sec=0.07, fallback_start=73.27)

        self.t_b1 = 0.0
        self.t_b2 = 21.55                     # Real WAV Beat 1->2 valley (20.70 -> 21.65s)
        self.t_b3 = float(b3_ev.start_time)   # ~46.35s (45.35 -> 46.45s valley)
        self.t_b4 = float(b4_ev.start_time)   # ~73.27s (72.35 -> 73.35s valley)
        self.t_end = self.meta["total_s"]     # 98.315s (97.765s + 0.55s pad)

        # Internal phrase & word cues verified directly against scene_6_clean.wav audio slices
        self.t_b1_intuit = 5.40               # "लेकिन उसका बहुत बड़ा हिस्सा अभी भी intuition पर ही टिका था"
        self.t_b1_paradox = 11.20             # "पूरे system को contradictions और paradoxes से बचाने के लिए"
        self.t_b1_rulebook = 14.80            # "strict और common rulebook चाहिए—जहाँ reasoning साफ और fixed rules पर चले" (ends 20.70s)

        self.t_b2_head = 22.25                # "Mathematical Logic" (22.0 -> 23.4s)
        self.t_b2_aside = 25.25               # "ये numbers और shapes को side में रखकर" (25.2 -> 28.6s)
        self.t_b2_table = 28.80               # "सिर्फ इस बात पर focus करता है कि statements के true या false होने के rules क्या हैं"
        self.t_b2_true_w = 30.35              # "true" (~30.5s)
        self.t_b2_false_w = 31.10             # "false" (~31.1s)
        self.t_b2_chain = 33.45               # "एक true statement से दूसरी true statement को logically कैसे निकाला जाए"
        self.t_b2_os = 41.00                  # "एक तरह से, ये सारे mathematical proofs के लिए operating system की तरह काम करता है"

        self.t_b3_objects = 47.45             # "जिन objects पर काम करना होता है"
        self.t_b3_head = 52.04                # "Set Theory सामने आती है"
        self.t_b3_well = 54.46                # "Set बस अलग-अलग objects का एक well-defined collection है"
        self.t_b3_nums = 58.00                # "वो numbers हों"
        self.t_b3_shapes = 59.48              # "shapes हों"
        self.t_b3_nested = 60.60              # "या फिर खुद दूसरे sets"
        self.t_b3_inf = 65.10                 # "जिसकी मदद से हम infinite collections को भी ऐसे structures में organize कर सकते हैं"

        self.t_b4_merge = 75.60               # "exact operations कर सकते हैं"
        self.t_b4_union = 79.14               # "Union से हम दो sets के सारे objects को एक साथ मिला सकते हैं"
        self.t_b4_inter = 84.80               # "Intersection से सिर्फ उन्हीं objects को निकाल सकते हैं जो दोनों में common हों"
        self.t_b4_visual = 89.52              # "मुश्किल logical relationships को ऐसे visual areas में बदल देता है"

        self.gcam = _GraphCam(self.pixel_cx, self.pixel_cy, self.scale)

        # ── Beat 1: Intuition Curve, Paradox Singularities & Axiomatic Rulebook ──
        self.b1_intuit_graph = LineGraph(
            x=325, y=82, width=520, height=285,
            x_min=0, x_max=5, y_min=0, y_max=3.5,
            x_step=1, y_step=1,
            xticks=[1, 2, 3, 4], yticks=[1, 2, 3],
            x_label="x", y_label="f(x)",
            label_font_size=26, tick_font_size=22,
            axis_width=3.2, axis_color=STUDIO_AXIS,
            series=[{
                "func": _intuition_curve,
                "color": STUDIO_GLACIER, "line_width": 4.4, "fill": True, "fill_alpha": 0.16,
            }],
            resolution=220,
            show_formula=False,
        )
        self.b1_asym_graph = LineGraph(
            x=-400, y=148, width=440, height=195,
            x_min=-3, x_max=3, y_min=-5, y_max=5,
            x_step=1, y_step=2,
            xticks=[-2, 2], yticks=[-4, 4],
            show_labels=False,
            tick_font_size=22,
            axis_width=3.0, axis_color=STUDIO_AXIS,
            series=[
                {"func": _inv_pos, "color": STUDIO_CORAL, "line_width": 4.0, "fill": False},
                {"func": _inv_neg, "color": STUDIO_CORAL, "line_width": 4.0, "fill": False},
            ],
            resolution=240,
            show_formula=False,
        )
        self.f_b1_div0 = (
            Formula(r"$\frac{1}{0} = \; ?$", font_size=42, color=STUDIO_INK_HERO)
            .set_symbol_color(4, STUDIO_CORAL)
        )
        self.f_b1_russell = (
            Formula(r"$R = \{x \mid x \notin x\}$", font_size=36, color=STUDIO_INK_HERO)
            .set_symbol_color(0, STUDIO_AMBER)
            .set_symbol_color(6, STUDIO_CORAL)
        )
        self.f_b1_contra = (
            Formula(r"$R \in R \iff R \notin R$", font_size=34, color=STUDIO_CORAL)
        )
        self.f_ax1 = Formula(r"$\neg (P \land \neg P)$", font_size=34, color=STUDIO_SAGE)
        self.f_ax2 = Formula(r"$P \lor \neg P$", font_size=34, color=STUDIO_GLACIER)
        self.f_ax3 = Formula(r"$P \land (P \Rightarrow Q) \;\text{⊢}\; Q$", font_size=32, color=STUDIO_AMBER)

        # ── Beat 2: Mathematical Logic — Symbols, Truth Table & Proof NetworkTree ──
        self.f_b2_imp = (
            Formula(r"$P \Rightarrow Q$", font_size=74, color=STUDIO_INK_HERO)
            .set_symbol_color(0, STUDIO_GLACIER)
            .set_symbol_color(2, STUDIO_AMBER)
        )
        self.f_b2_aside_num = Formula(r"$42,\; \pi,\; 7$", font_size=36, color=STUDIO_INK_DIM)
        self.f_b2_aside_shp = Formula(r"$\triangle,\; \text{□},\; \text{○}$", font_size=36, color=STUDIO_INK_DIM)
        self.f_b2_tf_set = (
            Formula(r"$P \in \{\text{True},\; \text{False}\}$", font_size=34, color=STUDIO_INK_HERO)
            .set_symbol_range(3, 7, STUDIO_SAGE)
            .set_symbol_range(9, 14, STUDIO_CORAL)
        )

        self.truth_table = Table(
            x=-310,
            y=64,
            headers=["P", "Q", "P ⇒ Q"],
            rows=[
                ["T", "T", "T"],
                ["T", "F", "F"],
                ["F", "T", "T"],
                ["F", "F", "T"],
            ],
            col_widths=[185, 185, 290],
            row_height=104,
            header_row_height=112,
            cell_padding_x=22,
            cell_padding_y=18,
            header_colors=[(22, 30, 48), (30, 42, 66)],
            header_darken=1.0,
            alt_row_color=(18, 23, 34),
            row_color=(14, 18, 28),
            border_color=STUDIO_GLACIER,
            border_width=2.4,
            corner_radius=18.0,
            show_vertical_lines=True,
            vertical_line_alpha=50,
            font_size=40,
            header_font_size=40,
            cell_font_size=40,
            header_font_name="Inter_24pt-Bold.ttf",
            cell_font_name="Inter_24pt-Bold.ttf",
            bold_cells=True,
            bool_pill=True,
            bool_tint=True,
            true_color=STUDIO_SAGE,
            false_color=STUDIO_CORAL,
            header_text_color=STUDIO_INK_HERO,
        )

        self.proof_tree = NetworkTree(
            nodes={
                "Premise P": (-2.05, 0.72),
                "Rule P=>Q": (-2.05, -0.72),
                "Deduction": (-0.62, 0.0),
                "True Q": (0.76, 0.0),
                "Proof R": (2.08, 0.0),
            },
            edges=[
                ("Premise P", "Deduction"),
                ("Rule P=>Q", "Deduction"),
                ("Deduction", "True Q"),
                ("True Q", "Proof R"),
            ],
            edge_labels={
                ("Deduction", "True Q"): "valid",
                ("True Q", "Proof R"): "QED",
            },
            node_colors={
                "Premise P": STUDIO_GLACIER,
                "Rule P=>Q": STUDIO_SAPPHIRE,
                "Deduction": STUDIO_IRIS,
                "True Q": STUDIO_AMBER,
                "Proof R": STUDIO_SAGE,
            },
            edge_colors={
                ("Premise P", "Deduction"): STUDIO_GLACIER,
                ("Rule P=>Q", "Deduction"): STUDIO_SAPPHIRE,
                ("Deduction", "True Q"): STUDIO_AMBER,
                ("True Q", "Proof R"): STUDIO_SAGE,
            },
            x=0, y=58, width=1380, height=540,
            x_min=-2.95, x_max=2.95, y_min=-1.28, y_max=1.28,
            auto_fit=False,
            directed_edges=True,
            show_labels=True,
            node_shape="pill",
            node_style="glass",
            node_radius=26,
            node_stroke_width=3.0,
            node_pad_x=56.0,
            node_pad_y=32.0,
            edge_width=4.2,
            arrow_size=16.0,
            edge_label_pad_x=26.0,
            edge_label_pad_y=16.0,
            edge_label_corner_radius=8.0,
            label_font_size=26,
            label_color=STUDIO_INK_HERO,
            glowing_nodes=True,
            show_signals=True,
            signal_speed=0.72,
        )
        self.f_b2_mp = (
            Formula(r"$P,\; P \Rightarrow Q \;\text{⊢}\; Q$", font_size=36, color=STUDIO_INK_HERO)
            .set_symbol_color(0, STUDIO_GLACIER)
            .set_symbol_color(2, STUDIO_GLACIER)
            .set_symbol_color(4, STUDIO_AMBER)
            .set_symbol_color(6, STUDIO_SAGE)
        )

        # ── Beat 3: Burst Particles + Set Theory Gallery + Nested Infinite Hierarchy ──
        rng_burst = random.Random(202606)
        self.burst_particles = [
            _BurstParticle(
                rng_burst.uniform(440.0, 1480.0),
                rng_burst.uniform(340.0, 760.0),
                (STUDIO_GLACIER, STUDIO_SAPPHIRE, STUDIO_AMBER, STUDIO_SAGE)[i % 4],
                rng_burst,
            )
            for i in range(260)
        ]

        self.b3_circle_host = Circle2D(x=1320, y=545, radius=215, color=STUDIO_GLACIER, stroke_width=5.5, fill=True, fill_color=STUDIO_GLACIER, fill_opacity=0.07)
        self.f_b3_float_tri = Formula(r"$\triangle$", font_size=26, color=STUDIO_AMBER)
        self.b3_c1 = Circle2D(x=405, y=528, radius=144, color=STUDIO_GLACIER, stroke_width=5.0, fill=True, fill_color=STUDIO_GLACIER, fill_opacity=0.08)
        self.b3_c2 = Circle2D(x=960, y=528, radius=144, color=STUDIO_AMBER, stroke_width=5.0, fill=True, fill_color=STUDIO_AMBER, fill_opacity=0.08)
        self.b3_c3 = Circle2D(x=1515, y=528, radius=144, color=STUDIO_IRIS, stroke_width=5.0, fill=True, fill_color=STUDIO_IRIS, fill_opacity=0.08)
        self.b3_c3_sub1 = Circle2D(x=1456, y=528, radius=44, color=STUDIO_GLACIER, stroke_width=3.4, fill=True, fill_color=STUDIO_GLACIER, fill_opacity=0.14)
        self.b3_c3_sub2 = Circle2D(x=1574, y=528, radius=44, color=STUDIO_SAGE, stroke_width=3.4, fill=True, fill_color=STUDIO_SAGE, fill_opacity=0.14)

        self.f_b3_nums = Formula(r"$\mathbb{P} = \{2, 3, 5, 7, \dots\}$", font_size=30, color=STUDIO_GLACIER)
        self.f_b3_shapes = Formula(r"$S = \{\triangle,\; \text{□},\; \text{○}\}$", font_size=32, color=STUDIO_AMBER)
        self.f_b3_sets = Formula(r"$\mathcal{F} = \{\{1, 2\}, \{3, 4\}\}$", font_size=29, color=STUDIO_IRIS)

        self.f_b3_ring_n = Formula(r"$\mathbb{N}$", font_size=26, color=STUDIO_SAGE)
        self.f_b3_ring_z = Formula(r"$\mathbb{Z}$", font_size=26, color=STUDIO_GLACIER)
        self.f_b3_ring_q = Formula(r"$\mathbb{Q}$", font_size=26, color=STUDIO_SAPPHIRE)
        self.f_b3_ring_r = Formula(r"$\mathbb{R}$", font_size=26, color=STUDIO_IRIS)

        self.f_b3_inf_chain = (
            Formula(r"$\mathbb{N} \subset \mathbb{Z} \subset \mathbb{Q} \subset \mathbb{R}$", font_size=38, color=STUDIO_INK_HERO)
            .set_symbol_color(0, STUDIO_SAGE)
            .set_symbol_color(2, STUDIO_GLACIER)
            .set_symbol_color(4, STUDIO_SAPPHIRE)
            .set_symbol_color(6, STUDIO_IRIS)
        )
        self.f_b3_aleph = Formula(r"$\mathbb{N} = \{1, 2, 3, \dots\} \;\to\; \infty$", font_size=34, color=STUDIO_AMBER)

        # ── Beat 4: Overlapping Venn Circles, Skia CSG Union/Intersection & Node Membership ──
        self.set_r = 215.0
        self.set_a = Circle2D(radius=self.set_r, color=STUDIO_GLACIER, stroke_width=6.0)
        self.set_b = Circle2D(radius=self.set_r, color=STUDIO_IRIS, stroke_width=6.0)

        self.f_set_a = Formula(r"$A$", font_size=44, color=STUDIO_GLACIER)
        self.f_set_b = Formula(r"$B$", font_size=44, color=STUDIO_IRIS)
        self.f_set_ab = Formula(r"$A \cap B$", font_size=32, color=STUDIO_AMBER)
        self.f_b4_union = (
            Formula(r"$A \cup B = \{x \mid x \in A \;\text{or}\; x \in B\}$", font_size=36, color=STUDIO_INK_HERO)
            .set_symbol_color(0, STUDIO_GLACIER)
            .set_symbol_color(2, STUDIO_IRIS)
        )
        self.f_b4_inter = (
            Formula(r"$A \cap B = \{x \mid x \in A \;\text{and}\; x \in B\}$", font_size=36, color=STUDIO_INK_HERO)
            .set_symbol_color(0, STUDIO_AMBER)
            .set_symbol_color(2, STUDIO_AMBER)
        )
        self.f_b4_map_and = (
            Formula(r"$(P \land Q) \iff A \cap B$", font_size=31, color=STUDIO_INK_HERO)
            .set_symbol_range(6, 9, STUDIO_AMBER)
        )
        self.f_b4_map_or = (
            Formula(r"$(P \lor Q) \iff A \cup B$", font_size=31, color=STUDIO_INK_HERO)
            .set_symbol_range(6, 9, STUDIO_GLACIER)
        )

        # Deterministic, non-overlapping Set Elements with >= 44px mutual & boundary clearance
        self._init_venn_nodes()

        # ── Passive Cue Sheet Logging ──
        self.timeline.log_cue(self.t_b1_intuit, "sfx", "sfx_intuition_ripple", label="Calculus curve develops intuition uncertainty")
        self.timeline.log_cue(self.t_b1_paradox, "sfx", "sfx_paradox_alert", label="1/0 and Russell's paradox cards ignite")
        self.timeline.log_cue(self.t_b1_rulebook, "sfx", "sfx_axioms_lock", label="Axiomatic Rulebook locks fixed rules")
        self.timeline.log_cue(self.t_b2_head, "sfx", "sfx_logic_title", label="Mathematical Logic headline and P=>Q reveal")
        self.timeline.log_cue(self.t_b2_aside, "sfx", "sfx_abstract_part", label="Numbers and shapes part outward leaving P=>Q")
        self.timeline.log_cue(self.t_b2_table, "sfx", "sfx_truth_table", label="Native truth table builds row by row")
        self.timeline.log_cue(self.t_b2_chain, "sfx", "sfx_proof_network", label="Deductive proof NetworkTree routes logic signals")
        self.timeline.log_cue(self.t_b3, "sfx", "sfx_table_dissolve", label="Particle burst dissolves logic into Set Theory")
        self.timeline.log_cue(self.t_b3_head, "sfx", "sfx_set_enclose", label="Set Theory circle closes around floating objects")
        self.timeline.log_cue(self.t_b3_inf, "sfx", "sfx_infinite_nest", label="Nested infinite sets N < Z < Q < R expand")
        self.timeline.log_cue(self.t_b4_union, "sfx", "sfx_csg_union", label="Skia CSG Union illuminates both sets")
        self.timeline.log_cue(self.t_b4_inter, "sfx", "sfx_csg_intersect", label="Skia CSG Intersection isolates overlap lens")
        self.timeline.log_cue(self.t_b4_visual, "sfx", "sfx_logic_geometry_map", label="Logic-to-Visual-Area correspondence locks")
        save_scene_cues(self, scene_num=6)

    def _init_venn_nodes(self) -> None:
        """Build deterministic non-overlapping nodes for Sets A and B in overlap geometry."""
        r = self.set_r
        d_overlap = 128.0
        clearance = 48.0
        rng = random.Random(6024)
        labels_a = ["2", "4", "6", "8", "π", "△"]
        labels_b = ["1", "11", "○", "√2", "e", "15"]
        kinds = ["dot", "tri", "sq", "dot"]

        a_priv = []
        for _ in range(5000):
            if len(a_priv) >= 6:
                break
            lx = rng.uniform(-155.0, 10.0)
            ly = rng.uniform(-150.0, 150.0)
            d_a = math.hypot(lx, ly)
            d_b = math.hypot(lx - 2.0 * d_overlap, ly)
            if (r - d_a >= clearance) and (d_b - r >= clearance):
                if all(math.hypot(n.x - lx, n.y - ly) >= 56.0 for n in a_priv):
                    idx = len(a_priv)
                    a_priv.append(_SetNodeItem(lx, ly, STUDIO_GLACIER, kinds[idx % 4], labels_a[idx], False, idx * 0.7))

        # Symmetric, generously padded overlap nodes inside the A ∩ B lens
        a_ov = [
            _SetNodeItem(d_overlap - 18.0, -76.0, STUDIO_AMBER, "dot", "3", True, 0.4),
            _SetNodeItem(d_overlap + 20.0, -24.0, STUDIO_AMBER, "dot", "□", True, 1.3),
            _SetNodeItem(d_overlap - 18.0, 28.0, STUDIO_AMBER, "dot", "5", True, 2.2),
        ]
        self.nodes_a = a_priv + a_ov

        b_priv = []
        for _ in range(5000):
            if len(b_priv) >= 6:
                break
            lx = rng.uniform(-10.0, 155.0)
            ly = rng.uniform(-150.0, 150.0)
            d_b = math.hypot(lx, ly)
            d_a = math.hypot(lx + 2.0 * d_overlap, ly)
            if (r - d_b >= clearance) and (d_a - r >= clearance):
                if all(math.hypot(n.x - lx, n.y - ly) >= 56.0 for n in b_priv):
                    idx = len(b_priv)
                    b_priv.append(_SetNodeItem(lx, ly, STUDIO_IRIS, kinds[(idx + 1) % 4], labels_b[idx], False, idx * 0.8 + 0.4))

        b_ov = [
            _SetNodeItem(-d_overlap + 18.0, 80.0, STUDIO_SAGE, "dot", "7", True, 3.1),
        ]
        self.nodes_b = b_priv + b_ov

    def _draw_studio_depth(self, t_sec: float) -> None:
        sc = self.scale
        canvas = self.screen.canvas
        w_wrap = 2100.0 * sc
        for spk in self.depth_specks:
            sx = (spk["x0"] * sc + t_sec * 16.0 * spk["depth"] * sc) % w_wrap - 90.0 * sc
            sy = spk["y0"] * sc + math.sin(t_sec * 0.55 + spk["phase"]) * 9.0 * sc
            twinkle = 0.70 + 0.30 * math.sin(t_sec * 1.45 + spk["phase"])
            r_px = spk["r"] * sc
            draw_studio_glow_circle(canvas, sx, sy, r_px * 4.5, spk["col"], alpha=spk["alpha"] * 0.48 * twinkle)
            canvas.drawCircle(sx, sy, r_px, skia.Paint(AntiAlias=True, Color=to_skia(spk["col"], int(255 * spk["alpha"] * twinkle))))

    def _draw_heading(self, title: str, alpha: float, color=STUDIO_INK_HERO, accent=STUDIO_GLACIER) -> None:
        if alpha <= 0.01:
            return
        a = clamp01(alpha)
        sc = self.scale
        cx, cy = int(self.pixel_cx), int(112 * sc)
        draw_studio_glow_circle(self.screen.canvas, cx, cy, 240.0 * sc, accent[:3], alpha=0.11 * a)
        self.screen.draw_text(
            title,
            (cx, cy),
            font=self.font_head,
            color=color,
            alpha=a,
            anchor="center",
            shadow=True,
            shadow_offset=(0, max(1, int(3 * sc))),
            shadow_color=(0, 0, 0),
            shadow_alpha=0.58,
        )
        draw_faded_divider(
            self.screen.canvas,
            cx - 210.0 * sc,
            cy + 52.0 * sc,
            cx + 210.0 * sc,
            color=accent,
            alpha=0.48 * a,
            width=max(1.2, 1.8 * sc),
            glow_color=accent,
        )

    def _draw_host(self, t_sec: float, hx_log: float, opacity: float, rim_color=STUDIO_GLACIER, push_zoom: float = 1.0) -> None:
        if opacity <= 0.01:
            return
        sc = self.scale
        canvas = self.screen.canvas
        expr_data = self.speech_track.sample_expression(t_sec)
        self.anchor_char.set_continuous_expression(
            weights=expr_data["weights"],
            smile_bias=expr_data["smile_bias"],
            lock_thinking_arm=True,
        )
        self.anchor_char.x = hx_log
        self.anchor_char.y = 760.0
        self.anchor_char.animate_idle(t_sec, thinking_weight=0.0)
        is_center = abs(hx_log - self.CX) < 24.0
        self.anchor_char.set_yaw(head_yaw=0.0 if is_center else 0.04, body_yaw=0.0 if is_center else 0.03)
        self.anchor_char.speak_at(
            t_sec,
            self.speech_track,
            intensity=0.96,
            gestures=True,
            nod=True,
            blink=True,
            yaw_sway=0.06,
            lock_lower_body=True,
        )
        draw_studio_glow_circle(canvas, hx_log * sc, 465.0 * sc, 375.0 * sc, STUDIO_SAPPHIRE, alpha=0.09 * opacity)
        draw_studio_glow_circle(canvas, (hx_log + 42.0) * sc, 385.0 * sc, 255.0 * sc, rim_color, alpha=0.075 * opacity)

        canvas.save()
        if abs(push_zoom - 1.0) > 1e-4:
            pivot_y = 375.0 * sc
            canvas.translate(hx_log * sc, pivot_y)
            canvas.scale(push_zoom, push_zoom)
            canvas.translate(-hx_log * sc, -pivot_y)
        with self.logical_canvas():
            draw_studio_composited_character(
                self.anchor_char,
                self.screen,
                camera=None,
                opacity=clamp01(opacity),
                saturation=0.84,
                exposure=0.92,
                ambient_rgb=(12, 16, 26),
                ambient_lift=0.22,
                key_rim_color=rim_color,
                key_rim_alpha=102,
                key_rim_offset=(3.0, -0.8) if hx_log < 900.0 else (2.6, -1.0),
                fill_rim_color=STUDIO_SAPPHIRE,
                fill_rim_alpha=48,
                fill_rim_offset=(-2.4, -1.0),
                bottom_fade_frac=0.16,
                bottom_fade_alpha=175,
                backdrop_shadow_alpha=110,
                tint_rgb=(0.97, 0.99, 1.03),
            )
        canvas.restore()

    def _draw_beat1_rigor(self, t_sec: float, frame: int) -> None:
        """0.00s -> 16.05s: Intuition Fragility -> Paradox Singularities -> Axiomatic Rulebook."""
        sc = self.scale
        fps = max(1, int(self.fps))
        canvas = self.screen.canvas

        a_in = ease_out(sec_window(t_sec, 0.0, 0.45))
        a_out = 1.0 - ease_io(sec_window(t_sec, 20.80, 0.65))
        vis = a_in * a_out
        if vis <= 0.01:
            return

        # Phase 1A (0.00s -> 8.80s): Host Left Anchor + Right Calculus Intuition Card
        if t_sec < self.t_b1_paradox + 0.55:
            host_exit = ease_io(sec_window(t_sec, self.t_b1_paradox - 0.25, 0.70))
            host_vis = vis * (1.0 - host_exit)
            if host_vis > 0.01:
                hx = lerp(405.0, 305.0, host_exit)
                rim = STUDIO_GLACIER if t_sec < self.t_b1_intuit else STUDIO_AMBER
                self._draw_host(t_sec, hx, host_vis, rim_color=rim)

            card_out = 1.0 - ease_io(sec_window(t_sec, self.t_b1_paradox - 0.15, 0.60))
            ca = vis * card_out
            if ca > 0.01:
                instab_u = ease_io(sec_window(t_sec, self.t_b1_intuit, 1.25))
                accent_c = STUDIO_AMBER if instab_u > 0.35 else STUDIO_GLACIER
                draw_studio_panel(
                    self.screen, (1305.0 * sc, 550.0 * sc), (820.0 * sc, 555.0 * sc),
                    variant="glass_card", accent=accent_c, secondary_accent=STUDIO_CORAL if instab_u > 0.4 else STUDIO_SAPPHIRE,
                    eyebrow="PRE-RIGOR ERA",
                    title="Intuition-Based Calculus" if instab_u > 0.45 else "Power of Calculus",
                    header_align="center", show_divider=True, alpha=ca, scale=sc,
                )

                self.b1_intuit_graph.axes_progress = ease_out(sec_window(t_sec, 0.15, 0.55))
                self.b1_intuit_graph.curve_progress = ease_io(sec_window(t_sec, 0.65, 1.45))
                with self.screen.save_layer_alpha(int(255 * ca * (1.0 - 0.35 * instab_u))):
                    self.b1_intuit_graph.draw(self.screen, camera=self.gcam)

                # Intuition uncertainty wave touches (0, f(0)) on y-axis and spans cleanly to x = 5.0
                if instab_u > 0.02:
                    wa = ca * instab_u
                    dash = skia.DashPathEffect.Make([10.0 * sc, 8.0 * sc], float(t_sec * 42.0 * sc))
                    w_path = skia.Path()
                    n_pts = 96
                    for k in range(n_pts + 1):
                        xv = lerp(0.0, 5.0, k / float(n_pts))
                        edge_taper = min(1.0, xv / 0.35)
                        wobble = 0.34 * math.sin(xv * 5.2 - t_sec * 5.4) * instab_u * edge_taper
                        yv = _intuition_curve(xv) + wobble
                        px, py = self.gcam.transform(*self.b1_intuit_graph.coords_to_world(xv, yv))
                        if k == 0:
                            w_path.moveTo(px, py)
                        else:
                            w_path.lineTo(px, py)
                    draw_luminous_path(canvas, w_path, STUDIO_CORAL, base_width=3.2, alpha=0.88 * wa, scale=sc, path_effect=dash)

                    # Unanchored question callout at peak uncertainty
                    px_q, py_q = self.b1_intuit_graph.coords_to_world(2.8, _intuition_curve(2.8))
                    draw_curve_callout_pill(
                        self, (px_q, py_q), "Assumed Smooth?",
                        color=STUDIO_AMBER, font="Oswald", font_size=24.0, stem_height=28.0,
                        progress=wa, alpha=wa, camera=self.gcam, direction="up",
                    )

        # Phase 1B (8.58s -> 12.66s): Contradictions & Paradoxes Dual Cards
        if self.t_b1_paradox <= t_sec < self.t_b1_rulebook + 0.55:
            p_in = ease_overshoot(sec_window(t_sec, self.t_b1_paradox, 0.55))
            p_out = 1.0 - ease_io(sec_window(t_sec, self.t_b1_rulebook - 0.10, 0.50))
            pa = vis * clamp01(p_in) * p_out
            if pa > 0.01:
                # Left Paradox: 1/0 Asymptotic Singularity
                draw_studio_panel(
                    self.screen, (560.0 * sc, 560.0 * sc), (640.0 * sc, 640.0 * sc),
                    variant="glass_card", accent=STUDIO_CORAL, eyebrow="CONTRADICTION 01",
                    title="Division by Zero", header_align="center", show_divider=True, alpha=pa, scale=sc,
                )
                self.b1_asym_graph.axes_progress = ease_out(sec_window(t_sec, self.t_b1_paradox + 0.15, 0.40))
                self.b1_asym_graph.curve_progress = ease_io(sec_window(t_sec, self.t_b1_paradox + 0.45, 0.90))
                with self.screen.save_layer_alpha(int(255 * pa)):
                    self.b1_asym_graph.draw(self.screen, camera=self.gcam)
                # Vertical dashed asymptote at x = 0
                ax_t = self.gcam.transform(*self.b1_asym_graph.coords_to_world(0.0, 4.6))
                ax_b = self.gcam.transform(*self.b1_asym_graph.coords_to_world(0.0, -4.6))
                ap = skia.Path()
                ap.moveTo(*ax_t)
                ap.lineTo(*ax_b)
                draw_luminous_path(
                    canvas, ap, STUDIO_AMBER, base_width=2.2, alpha=0.72 * pa, scale=sc,
                    path_effect=skia.DashPathEffect.Make([7.0 * sc, 7.0 * sc], 0.0),
                )

                r_div = draw_studio_panel(
                    self.screen, (560.0 * sc, 422.0 * sc), (460.0 * sc, 168.0 * sc),
                    variant="inset_row", accent=STUDIO_CORAL, alpha=pa, scale=sc, pad_y=20.0, return_layout=True,
                )
                with self.logical_canvas():
                    r_div.place_formula(self.f_b1_div0, align="center", valign="center", optical=False)
                    self.f_b1_div0.opacity = int(255 * pa)
                    self.f_b1_div0.write(self.screen, frame, int(self.t_b1_paradox * fps), int(0.55 * fps), camera=None, animation_style="spark_trace")

                # Right Paradox: Russell's Self-Reference Loop
                p2_lay = draw_studio_panel(
                    self.screen, (1360.0 * sc, 560.0 * sc), (640.0 * sc, 640.0 * sc),
                    variant="glass_card", accent=STUDIO_CORAL, secondary_accent=STUDIO_AMBER,
                    eyebrow="PARADOX 02", title="Self-Referential Set",
                    header_align="center", show_divider=True, alpha=pa, scale=sc, return_layout=True,
                )
                ry1, ry2 = p2_lay.stack_centers_logical([148.0, 148.0], gap=32.0, min_margin_y=24.0)
                r_rus1 = draw_studio_panel(
                    self.screen, (1360.0 * sc, ry1 * sc), (520.0 * sc, 148.0 * sc),
                    variant="inset_row", accent=STUDIO_AMBER, alpha=pa, scale=sc, pad_y=18.0, return_layout=True,
                )
                with self.logical_canvas():
                    r_rus1.place_formula(self.f_b1_russell, align="center", valign="center", optical=False)
                    self.f_b1_russell.opacity = int(255 * pa)
                    self.f_b1_russell.write(self.screen, frame, int((self.t_b1_paradox + 0.50) * fps), int(0.60 * fps), camera=None, animation_style="spark_trace")

                pulse = 0.65 + 0.35 * math.sin(t_sec * 8.0)
                r_rus2 = draw_studio_panel(
                    self.screen, (1360.0 * sc, ry2 * sc), (520.0 * sc, 148.0 * sc),
                    variant="inset_row", accent=STUDIO_CORAL, alpha=pa * pulse, scale=sc, pad_y=18.0, return_layout=True,
                )
                with self.logical_canvas():
                    r_rus2.place_formula(self.f_b1_contra, align="center", valign="center", optical=False)
                    self.f_b1_contra.opacity = int(255 * pa)
                    self.f_b1_contra.write(self.screen, frame, int((self.t_b1_paradox + 1.15) * fps), int(0.55 * fps), camera=None, animation_style="spark_trace")

        # Phase 1C (12.66s -> 16.05s): Axiomatic Rulebook Blueprint Lock
        if t_sec >= self.t_b1_rulebook - 0.15:
            rb_u = ease_out(sec_window(t_sec, self.t_b1_rulebook - 0.15, 0.55))
            ra = vis * rb_u
            self._draw_heading("AXIOMATIC RIGOR", ra, accent=STUDIO_GLACIER)

            lay_rb = draw_studio_panel(
                self.screen, (960.0 * sc, 572.0 * sc), (1120.0 * sc, 595.0 * sc),
                variant="glass_card", accent=STUDIO_GLACIER, secondary_accent=STUDIO_SAGE,
                eyebrow="COMMON RULEBOOK", title="Fixed Rules of Reasoning",
                header_align="center", show_divider=True, alpha=ra, scale=sc, return_layout=True,
            )
            centers_y = lay_rb.stack_centers_logical([108.0, 108.0, 108.0], gap=24.0, min_margin_y=20.0)
            ax_items = [
                ("01  NON-CONTRADICTION", self.f_ax1, STUDIO_SAGE, self.t_b1_rulebook),
                ("02  EXCLUDED MIDDLE", self.f_ax2, STUDIO_GLACIER, self.t_b1_rulebook + 0.70),
                ("03  DEDUCTIVE INFERENCE", self.f_ax3, STUDIO_AMBER, self.t_b1_rulebook + 1.40),
            ]
            for idx, (label_s, frm, col, st_s) in enumerate(ax_items):
                iu = ease_overshoot(sec_window(t_sec, st_s, 0.45))
                if iu <= 0.01:
                    continue
                row_a = ra * clamp01(iu)
                cy_i = centers_y[idx]
                draw_studio_panel(
                    self.screen, (960.0 * sc, cy_i * sc), (990.0 * sc, 108.0 * sc),
                    variant="inset_row", accent=col, alpha=row_a, scale=sc, pad_y=12.0,
                )
                self.screen.draw_text(
                    label_s,
                    (int(520.0 * sc), int(cy_i * sc)),
                    font=self.font_badge,
                    color=col,
                    alpha=row_a,
                    anchor="midleft",
                )
                with self.logical_canvas():
                    fw = frm.get_width()
                    frm.x = 1395.0 - fw
                    frm.y = cy_i - frm.get_optical_center_y()
                    frm.opacity = int(255 * row_a)
                    frm.write(self.screen, frame, int(st_s * fps), int(0.55 * fps), camera=None, animation_style="spark_trace")

    def _draw_beat2_logic(self, t_sec: float, frame: int) -> None:
        """16.05s -> 46.35s: Mathematical Logic — P=>Q Abstraction, Native Truth Table & Proof NetworkTree."""
        sc = self.scale
        fps = max(1, int(self.fps))
        canvas = self.screen.canvas

        a_in = ease_out(sec_window(t_sec, self.t_b2 - 0.15, 0.55))
        a_out = 1.0 - ease_io(sec_window(t_sec, self.t_b3 - 0.45, 0.45))
        vis = a_in * a_out
        if vis <= 0.01:
            return

        head_a = vis * ease_out(sec_window(t_sec, self.t_b2_head - 0.08, 0.55))
        self._draw_heading("MATHEMATICAL LOGIC", head_a, accent=STUDIO_GLACIER)

        # Phase 2A (16.05s -> 25.14s): Host Left Anchor + Right Symbolic Abstraction (P => Q reveals on "Mathematical Logic")
        if t_sec < self.t_b2_table + 0.55:
            host_exit = ease_io(sec_window(t_sec, self.t_b2_table - 0.35, 0.70))
            host_vis = vis * (1.0 - host_exit)
            if host_vis > 0.01:
                hx = lerp(405.0, 305.0, host_exit)
                self._draw_host(t_sec, hx, host_vis, rim_color=STUDIO_GLACIER)

            stage_in = ease_out(sec_window(t_sec, self.t_b2_head - 0.08, 0.50))
            stage_out = 1.0 - ease_io(sec_window(t_sec, self.t_b2_table - 0.15, 0.55))
            sa = vis * stage_in * stage_out
            if sa > 0.01:
                aside_u = ease_io(sec_window(t_sec, self.t_b2_aside, 1.35))
                # Flanking concrete tokens (numbers & shapes) slide aside and dim cleanly within safe margins
                num_x = lerp(1085.0, 885.0, aside_u)
                shp_x = lerp(1525.0, 1665.0, aside_u)
                aside_a = sa * lerp(0.92, 0.24, aside_u) * ease_out(sec_window(t_sec, self.t_b2_head + 0.40, 0.50))
                if aside_a > 0.01:
                    r_n = draw_studio_panel(
                        self.screen, (num_x * sc, 755.0 * sc), (296.0 * sc, 118.0 * sc),
                        variant="inset_row", accent=STUDIO_AXIS, alpha=aside_a, scale=sc, pad_y=12.0, return_layout=True,
                    )
                    with self.logical_canvas():
                        r_n.place_formula(self.f_b2_aside_num, align="center", valign="center", optical=False)
                        self.f_b2_aside_num.opacity = int(255 * aside_a)
                        self.f_b2_aside_num.draw(self.screen, camera=None)

                    r_s = draw_studio_panel(
                        self.screen, (shp_x * sc, 755.0 * sc), (296.0 * sc, 118.0 * sc),
                        variant="inset_row", accent=STUDIO_AXIS, alpha=aside_a, scale=sc, pad_y=12.0, return_layout=True,
                    )
                    with self.logical_canvas():
                        r_s.place_formula(self.f_b2_aside_shp, align="center", valign="center", optical=False)
                        self.f_b2_aside_shp.opacity = int(255 * aside_a)
                        self.f_b2_aside_shp.draw(self.screen, camera=None)

                # Hero Logic Implication Card
                draw_studio_panel(
                    self.screen, (1305.0 * sc, 485.0 * sc), (680.0 * sc, 330.0 * sc),
                    variant="glass_card", accent=STUDIO_GLACIER, secondary_accent=STUDIO_AMBER,
                    eyebrow="PURE REASONING", title="Logical Implication",
                    header_align="center", show_divider=True, alpha=sa, scale=sc,
                )
                r_imp = draw_studio_panel(
                    self.screen, (1305.0 * sc, 535.0 * sc), (540.0 * sc, 162.0 * sc),
                    variant="inset_row", accent=STUDIO_GLACIER, alpha=sa, scale=sc, pad_y=16.0, return_layout=True,
                )
                with self.logical_canvas():
                    r_imp.place_formula(self.f_b2_imp, align="center", valign="center", optical=False)
                    self.f_b2_imp.opacity = int(255 * sa)
                    self.f_b2_imp.write(self.screen, frame, int(self.t_b2_head * fps), int(0.65 * fps), camera=None, animation_style="spark_trace")

        # Phase 2B (25.14s -> 33.40s): Native Truth Table + True/False Evaluation Card
        if self.t_b2_table <= t_sec < self.t_b2_chain + 0.65:
            t_in = ease_out(sec_window(t_sec, self.t_b2_table, 0.55))
            t_out = 1.0 - ease_io(sec_window(t_sec, self.t_b2_chain - 0.10, 0.55))
            ta = vis * t_in * t_out
            if ta > 0.01:
                self.truth_table.x = -310.0
                self.truth_table.y = 64.0
                self.truth_table.progress = ease_out(sec_window(t_sec, self.t_b2_table + 0.15, 1.45))
                self.truth_table.opacity = int(255 * ta)
                self.truth_table.draw(self.screen, camera=self.gcam)

                # Smooth studio row highlight matching exact table width and clipped inside table rounded corners
                if t_sec >= self.t_b2_true_w - 0.30:
                    scan_u = clamp01(sec_window(t_sec, self.t_b2_true_w - 0.15, 2.55))
                    seg_pos = scan_u * 3.0
                    seg_i = min(2, int(seg_pos))
                    seg_frac = ease_io(clamp01((seg_pos - seg_i) * 1.85))
                    row_f = float(seg_i) + seg_frac
                    row_idx_round = min(3, int(round(row_f)))
                    is_false_row = (row_idx_round == 1)
                    hl_col = STUDIO_CORAL if is_false_row else STUDIO_SAGE
                    hl_fade = ease_out(sec_window(t_sec, self.t_b2_true_w - 0.30, 0.30))
                    tbl_cx, tbl_cy = self.gcam.transform(-310.0, 64.0)
                    tbl_w_px = self.truth_table.total_width * sc
                    tbl_h_px = self.truth_table.total_height * sc
                    tbl_cr = self.truth_table.corner_radius * sc
                    tbl_rrect = skia.RRect.MakeRectXY(
                        skia.Rect.MakeXYWH(tbl_cx - tbl_w_px * 0.5, tbl_cy - tbl_h_px * 0.5, tbl_w_px, tbl_h_px),
                        tbl_cr, tbl_cr,
                    )
                    row_y_w = 64.0 - self.truth_table.total_height * 0.5 + self.truth_table.effective_header_row_height + (row_f + 0.5) * self.truth_table.row_height
                    px_c, py_c = self.gcam.transform(-310.0, row_y_w)
                    rw_px = tbl_w_px
                    rh_px = self.truth_table.row_height * sc
                    hl_box = skia.Rect.MakeXYWH(px_c - rw_px * 0.5, py_c - rh_px * 0.5, rw_px, rh_px).makeInset(1.6 * sc, 1.5 * sc)
                    hl_rrect = skia.RRect.MakeRectXY(hl_box, 8.0 * sc, 8.0 * sc)

                    canvas.save()
                    canvas.clipRRect(tbl_rrect, doAntiAlias=True)
                    hl_a = ta * hl_fade
                    canvas.drawRRect(hl_rrect, skia.Paint(AntiAlias=True, Color=to_skia(hl_col, int(34 * hl_a))))
                    hl_path = skia.Path()
                    hl_path.addRRect(hl_rrect)
                    draw_luminous_path(canvas, hl_path, hl_col, base_width=2.2, alpha=0.82 * hl_a, scale=sc)
                    canvas.restore()

                # Right-stage Truth Evaluation Card
                card_cx, card_cy = 1435.0, 568.0
                c_lay = draw_studio_panel(
                    self.screen, (card_cx * sc, card_cy * sc), (600.0 * sc, 570.0 * sc),
                    variant="glass_card", accent=STUDIO_GLACIER, secondary_accent=STUDIO_SAGE,
                    eyebrow="TRUTH EVALUATION", title="Binary Statement Rules",
                    header_align="center", show_divider=True, alpha=ta, scale=sc, return_layout=True,
                )
                cy1, cy2 = c_lay.stack_centers_logical([132.0, 132.0], gap=32.0, min_margin_y=24.0)
                r1 = draw_studio_panel(
                    self.screen, (card_cx * sc, cy1 * sc), (520.0 * sc, 132.0 * sc),
                    variant="inset_row", accent=STUDIO_GLACIER, alpha=ta, scale=sc, pad_y=16.0, return_layout=True,
                )
                with self.logical_canvas():
                    r1.place_formula(self.f_b2_tf_set, align="center", valign="center", optical=False)
                    self.f_b2_tf_set.opacity = int(255 * ta)
                    self.f_b2_tf_set.write(self.screen, frame, int((self.t_b2_table + 1.05) * fps), int(0.65 * fps), camera=None, animation_style="spark_trace")

                # Active truth-state readout synced to voice ("true", "false")
                true_hi = 1.0 if (t_sec < self.t_b2_false_w or t_sec > self.t_b2_false_w + 1.15) else 0.40
                false_hi = 1.0 if (self.t_b2_false_w - 0.10 <= t_sec <= self.t_b2_false_w + 1.25) else 0.45
                draw_studio_panel(
                    self.screen, (card_cx * sc, cy2 * sc), (520.0 * sc, 132.0 * sc),
                    variant="inset_row", accent=STUDIO_CORAL if false_hi > 0.8 else STUDIO_SAGE, alpha=ta, scale=sc, pad_y=16.0,
                )
                self.screen.draw_text("TRUE (T)", (int((card_cx - 125.0) * sc), int(cy2 * sc)), font=self.font_card_title, color=STUDIO_SAGE, alpha=ta * true_hi, anchor="center")
                self.screen.draw_text("FALSE (F)", (int((card_cx + 125.0) * sc), int(cy2 * sc)), font=self.font_card_title, color=STUDIO_CORAL, alpha=ta * false_hi, anchor="center")

        # Phase 2C (33.16s -> 46.35s): Deductive Proof Chain NetworkTree ("Operating System for Proofs")
        if t_sec >= self.t_b2_chain - 0.10:
            nt_in = ease_out(sec_window(t_sec, self.t_b2_chain - 0.10, 0.55))
            na = vis * nt_in
            is_os = t_sec >= self.t_b2_os - 0.15
            os_u = ease_io(sec_window(t_sec, self.t_b2_os - 0.15, 0.70))

            # Backing studio panel elevates seamlessly on "operating system"
            if os_u > 0.02:
                draw_studio_panel(
                    self.screen, (self.CX * sc, 582.0 * sc), (1560.0 * sc, 700.0 * sc),
                    variant="glass_card", accent=STUDIO_GLACIER, secondary_accent=STUDIO_SAGE,
                    eyebrow="PROOF ARCHITECTURE", title="Logic Operating System",
                    header_align="center", show_divider=True, alpha=na * os_u, scale=sc,
                )

            self.proof_tree.y = lerp(10.0, 20.0, os_u)
            self.proof_tree.progress = ease_io(sec_window(t_sec, self.t_b2_chain, 3.20))
            self.proof_tree.time = max(0.0, t_sec - self.t_b2_chain)
            self.proof_tree.opacity = int(255 * na)
            self.proof_tree.draw(self.screen, camera=self.gcam)

            # Modus Ponens equation inset cleanly inside lower studio card
            mp_a = na * ease_out(sec_window(t_sec, self.t_b2_chain + 1.40, 0.55))
            if mp_a > 0.01:
                r_mp = draw_studio_panel(
                    self.screen, (self.CX * sc, 834.0 * sc), (680.0 * sc, 124.0 * sc),
                    variant="inset_row", accent=STUDIO_SAGE if is_os else STUDIO_GLACIER,
                    alpha=mp_a, scale=sc, pad_y=14.0, return_layout=True,
                )
                with self.logical_canvas():
                    r_mp.place_formula(self.f_b2_mp, align="center", valign="center", optical=False)
                    self.f_b2_mp.opacity = int(255 * mp_a)
                    self.f_b2_mp.write(self.screen, frame, int((self.t_b2_chain + 1.45) * fps), int(0.65 * fps), camera=None, animation_style="spark_trace")

    def _draw_beat3_sets(self, t_sec: float, frame: int) -> None:
        """46.35s -> 73.27s: Burst Dissolution -> Set Theory Objects -> 3 Set Types -> Infinite Hierarchy."""
        sc = self.scale
        fps = max(1, int(self.fps))
        canvas = self.screen.canvas

        a_in = ease_out(sec_window(t_sec, self.t_b3, 0.45))
        a_out = 1.0 - ease_io(sec_window(t_sec, self.t_b4 - 0.45, 0.45))
        vis = a_in * a_out
        if vis <= 0.01:
            return

        # Particle burst dissolving Beat 2 Proof Architecture (46.35s -> 48.2s)
        dt_burst = t_sec - self.t_b3
        if 0.0 <= dt_burst < 2.2:
            for p in self.burst_particles:
                p.draw(canvas, dt_burst, sc, alpha_mul=vis)

        head_a = vis * ease_out(sec_window(t_sec, self.t_b3_head - 0.15, 0.55))
        self._draw_heading("SET THEORY", head_a, accent=STUDIO_GLACIER)

        # Phase 3A (46.60s -> 54.46s): Left Host + Right Floating Objects Enclosed into Well-Defined Set
        if t_sec < self.t_b3_well + 0.55:
            host_exit = ease_io(sec_window(t_sec, self.t_b3_well - 0.35, 0.70))
            host_vis = vis * (1.0 - host_exit)
            if host_vis > 0.01:
                hx = lerp(405.0, 305.0, host_exit)
                self._draw_host(t_sec, hx, host_vis, rim_color=STUDIO_GLACIER)

            stage_out = 1.0 - ease_io(sec_window(t_sec, self.t_b3_well - 0.15, 0.55))
            sa = vis * stage_out
            if sa > 0.01:
                enclose_u = ease_io(sec_window(t_sec, self.t_b3_head - 0.25, 0.90))
                obj_u = ease_out(sec_window(t_sec, self.t_b3_objects - 0.45, 0.75))
                if obj_u > 0.01:
                    oa = sa * obj_u
                    rcx, rcy = 1320.0, 545.0
                    draw_studio_glow_circle(canvas, rcx * sc, rcy * sc, 285.0 * sc, STUDIO_GLACIER, alpha=0.10 * oa)
                    float_tokens = [
                        (-95.0, -70.0, "2", STUDIO_GLACIER),
                        (80.0, -82.0, "△", STUDIO_AMBER),
                        (-115.0, 52.0, "7", STUDIO_SAGE),
                        (92.0, 58.0, "□", STUDIO_IRIS),
                        (0.0, -5.0, "π", STUDIO_INK_HERO),
                        (-15.0, 98.0, "○", STUDIO_SAPPHIRE),
                    ]
                    for idx, (dx, dy, lbl, col) in enumerate(float_tokens):
                        spread = lerp(1.65, 0.90, enclose_u)
                        ox = (rcx + dx * spread + 10.0 * math.sin(t_sec * 1.6 + idx)) * sc
                        oy = (rcy + dy * spread + 10.0 * math.cos(t_sec * 1.4 + idx * 0.9)) * sc
                        draw_studio_glow_circle(canvas, ox, oy, 36.0 * sc, col, alpha=0.30 * oa)
                        canvas.drawCircle(ox, oy, 24.0 * sc, skia.Paint(AntiAlias=True, Color=to_skia((18, 22, 34), int(220 * oa))))
                        canvas.drawCircle(ox, oy, 24.0 * sc, skia.Paint(AntiAlias=True, Style=skia.Paint.kStroke_Style, StrokeWidth=2.0 * sc, Color=to_skia(col, int(235 * oa))))
                        if lbl == "△":
                            with self.logical_canvas():
                                self.f_b3_float_tri.place_centered(ox / sc, oy / sc, optical=True)
                                self.f_b3_float_tri.opacity = int(255 * oa)
                                self.f_b3_float_tri.draw(self.screen, camera=None)
                        else:
                            self.screen.draw_text(lbl, (int(ox), int(oy)), font=self.font_mono, color=col, alpha=oa, anchor="center")

                # Set Boundary Circle closes smoothly around the objects when "Set Theory" hits
                if enclose_u > 0.01:
                    self.b3_circle_host.progress = enclose_u
                    self.b3_circle_host.opacity = int(255 * sa)
                    with self.logical_canvas():
                        self.b3_circle_host.draw(self.screen, camera=None)

        # Phase 3B (54.46s -> 65.10s): 3-Column Set Gallery (Numbers, Shapes, Set of Sets)
        if self.t_b3_well <= t_sec < self.t_b3_inf + 0.55:
            g_in = ease_out(sec_window(t_sec, self.t_b3_well, 0.55))
            g_out = 1.0 - ease_io(sec_window(t_sec, self.t_b3_inf - 0.10, 0.55))
            ga = vis * g_in * g_out
            if ga > 0.01:
                cols_cfg = [
                    (405.0, "NUMBERS", self.b3_c1, self.f_b3_nums, STUDIO_GLACIER, self.t_b3_well + 0.15, self.t_b3_nums),
                    (960.0, "SHAPES", self.b3_c2, self.f_b3_shapes, STUDIO_AMBER, self.t_b3_shapes - 0.20, self.t_b3_shapes),
                    (1515.0, "SET OF SETS", self.b3_c3, self.f_b3_sets, STUDIO_IRIS, self.t_b3_nested - 0.15, self.t_b3_nested),
                ]
                for idx, (cx_l, sub_title, circ, frm, col, start_s, cue_s) in enumerate(cols_cfg):
                    cu = ease_overshoot(sec_window(t_sec, start_s, 0.55))
                    if cu <= 0.01:
                        continue
                    hi = 1.0 if t_sec >= cue_s - 0.25 else 0.72
                    ca = ga * clamp01(cu) * hi
                    draw_studio_panel(
                        self.screen, (cx_l * sc, 562.0 * sc), (510.0 * sc, 620.0 * sc),
                        variant="glass_card", accent=col, eyebrow=f"COLLECTION 0{idx + 1}",
                        title=sub_title, header_align="center", show_divider=True, alpha=ca, scale=sc,
                    )
                    circ.progress = ease_out(sec_window(t_sec, start_s, 0.75))
                    circ.opacity = int(255 * ca)
                    with self.logical_canvas():
                        circ.draw(self.screen, camera=None)

                    # Animated inner set elements with >= 38px padding inside circle
                    elem_u = ease_out(sec_window(t_sec, start_s + 0.25, 0.55))
                    if elem_u > 0.01:
                        ea = ca * elem_u
                        if idx == 0:
                            primes = [("2", -44, -34), ("3", 42, -38), ("5", -52, 26), ("7", 12, 8), ("11", 48, 42)]
                            for pi, (ptxt, dx, dy) in enumerate(primes):
                                bob = 3.0 * math.sin(t_sec * 1.8 + pi)
                                px, py = (cx_l + dx) * sc, (528.0 + dy + bob) * sc
                                draw_studio_glow_circle(canvas, px, py, 22.0 * sc, STUDIO_GLACIER, alpha=0.25 * ea)
                                self.screen.draw_text(ptxt, (int(px), int(py)), font=self.font_mono, color=STUDIO_INK_HERO, alpha=ea, anchor="center")
                        elif idx == 1:
                            with self.logical_canvas():
                                bob0 = 3.0 * math.sin(t_sec * 1.8 + 0.0)
                                bob1 = 3.0 * math.sin(t_sec * 1.8 + 1.4)
                                bob2 = 3.0 * math.sin(t_sec * 1.8 + 2.8)
                                tri = RegularPolygon2D(x=cx_l - 42, y=504 + bob0, sides=3, circumradius=24, start_angle=90.0, color=STUDIO_AMBER, stroke_width=3.6, progress=elem_u, opacity=int(240 * ea))
                                sq = Rect2D(x=cx_l + 44, y=504 + bob1, width=40, height=40, color=STUDIO_SAGE, stroke_width=3.6, progress=elem_u, opacity=int(240 * ea))
                                c_in = Circle2D(x=cx_l, y=574 + bob2, radius=21, color=STUDIO_GLACIER, stroke_width=3.6, progress=elem_u, opacity=int(240 * ea))
                                tri.draw(self.screen, camera=None)
                                sq.draw(self.screen, camera=None)
                                c_in.draw(self.screen, camera=None)
                        else:
                            self.b3_c3_sub1.progress = elem_u
                            self.b3_c3_sub1.opacity = int(240 * ea)
                            self.b3_c3_sub2.progress = elem_u
                            self.b3_c3_sub2.opacity = int(240 * ea)
                            with self.logical_canvas():
                                self.b3_c3_sub1.draw(self.screen, camera=None)
                                self.b3_c3_sub2.draw(self.screen, camera=None)
                            self.screen.draw_text("1, 2", (int(1456.0 * sc), int(528.0 * sc)), font=self.font_label, color=STUDIO_GLACIER, alpha=ea, anchor="center")
                            self.screen.draw_text("3, 4", (int(1574.0 * sc), int(528.0 * sc)), font=self.font_label, color=STUDIO_SAGE, alpha=ea, anchor="center")

                    r_f = draw_studio_panel(
                        self.screen, (cx_l * sc, 764.0 * sc), (446.0 * sc, 118.0 * sc),
                        variant="inset_row", accent=col, alpha=ca, scale=sc, pad_y=14.0, return_layout=True,
                    )
                    with self.logical_canvas():
                        r_f.place_formula(frm, align="center", valign="center", optical=False)
                        frm.opacity = int(255 * ca)
                        frm.write(self.screen, frame, int(start_s * fps), int(0.60 * fps), camera=None, animation_style="spark_trace")

        # Phase 3C (65.10s -> 73.27s): Nested Infinite Collections (N < Z < Q < R)
        if t_sec >= self.t_b3_inf - 0.10:
            i_in = ease_out(sec_window(t_sec, self.t_b3_inf - 0.10, 0.55))
            ia = vis * i_in

            nest_cx, nest_cy = 610.0, 565.0
            rings = [
                (0.0, 86.0, STUDIO_SAGE, self.f_b3_ring_n, "1, 2, 3...", 0.00),
                (86.0, 158.0, STUDIO_GLACIER, self.f_b3_ring_z, "-2, -1, 0", 0.35),
                (158.0, 230.0, STUDIO_SAPPHIRE, self.f_b3_ring_q, "1/2, 3/4", 0.70),
                (230.0, 302.0, STUDIO_IRIS, self.f_b3_ring_r, "π, √2, e", 1.05),
            ]
            for r_in, r_val, col, ring_frm, ex_txt, delay in rings:
                ru = ease_out(sec_window(t_sec, self.t_b3_inf + delay, 0.85))
                if ru <= 0.01:
                    continue
                ra = ia * ru
                ring_m = Circle2D(
                    x=nest_cx, y=nest_cy, radius=r_val, color=col, stroke_width=4.2,
                    fill=True, fill_color=col, fill_opacity=0.07, progress=ru, opacity=int(245 * ra),
                )
                mid_r = (r_in + r_val) * 0.5
                with self.logical_canvas():
                    ring_m.draw(self.screen, camera=None)
                    lbl_y = (nest_cy - mid_r) if r_in > 0.0 else (nest_cy - 18.0)
                    ring_frm.place_centered(nest_cx, lbl_y, optical=True)
                    ring_frm.opacity = int(255 * ra)
                    ring_frm.draw(self.screen, camera=None)
                ex_y = (nest_cy + mid_r) if r_in > 0.0 else (nest_cy + 20.0)
                self.screen.draw_text(ex_txt, (int(nest_cx * sc), int(ex_y * sc)), font=self.font_label, color=STUDIO_INK_PRIMARY, alpha=0.88 * ra, anchor="center")

            # Right Card: Structured Infinity
            card_cx, card_cy = 1410.0, 565.0
            i_lay = draw_studio_panel(
                self.screen, (card_cx * sc, card_cy * sc), (630.0 * sc, 550.0 * sc),
                variant="glass_card", accent=STUDIO_IRIS, secondary_accent=STUDIO_SAGE,
                eyebrow="INFINITE STRUCTURES", title="Organized Without Confusion",
                header_align="center", show_divider=True, alpha=ia, scale=sc, return_layout=True,
            )
            cy1, cy2 = i_lay.stack_centers_logical([130.0, 130.0], gap=32.0, min_margin_y=24.0)

            r_ch = draw_studio_panel(
                self.screen, (card_cx * sc, cy1 * sc), (550.0 * sc, 130.0 * sc),
                variant="inset_row", accent=STUDIO_GLACIER, alpha=ia, scale=sc, pad_y=16.0, return_layout=True,
            )
            with self.logical_canvas():
                r_ch.place_formula(self.f_b3_inf_chain, align="center", valign="center", optical=False)
                self.f_b3_inf_chain.opacity = int(255 * ia)
                self.f_b3_inf_chain.write(self.screen, frame, int((self.t_b3_inf + 0.55) * fps), int(0.75 * fps), camera=None, animation_style="spark_trace")

            r_al = draw_studio_panel(
                self.screen, (card_cx * sc, cy2 * sc), (550.0 * sc, 130.0 * sc),
                variant="inset_row", accent=STUDIO_AMBER, alpha=ia, scale=sc, pad_y=16.0, return_layout=True,
            )
            with self.logical_canvas():
                r_al.place_formula(self.f_b3_aleph, align="center", valign="center", optical=False)
                self.f_b3_aleph.opacity = int(255 * ia)
                self.f_b3_aleph.write(self.screen, frame, int((self.t_b3_inf + 2.40) * fps), int(0.65 * fps), camera=None, animation_style="spark_trace")

    def _draw_venn_nodes(self, ax_w: float, ay_w: float, bx_w: float, by_w: float, a_fac_fn, b_fac_fn, alpha: float, t_sec: float) -> None:
        """Render non-overlapping glowing set items inside Sets A and B with membership brightness."""
        sc = self.scale
        canvas = self.screen.canvas
        for idx, n in enumerate(self.nodes_a):
            fac = a_fac_fn(n)
            na = clamp01(alpha * fac)
            if na <= 0.02:
                continue
            bob_x = 3.0 * math.sin(t_sec * 1.4 + n.phase)
            bob_y = 3.0 * math.cos(t_sec * 1.2 + n.phase)
            px, py = self.gcam.transform(ax_w + n.x + bob_x, ay_w + n.y + bob_y)
            col = STUDIO_AMBER if (n.is_overlap and fac > 0.90) else n.col
            draw_studio_glow_circle(canvas, px, py, 24.0 * sc, col, alpha=0.35 * na)
            canvas.drawCircle(px, py, 19.0 * sc, skia.Paint(AntiAlias=True, Color=to_skia((16, 20, 32), int(225 * na))))
            canvas.drawCircle(px, py, 19.0 * sc, skia.Paint(AntiAlias=True, Style=skia.Paint.kStroke_Style, StrokeWidth=2.0 * sc, Color=to_skia(col, int(240 * na))))
            self.screen.draw_text(n.label, (int(px), int(py)), font=self.font_label, color=STUDIO_INK_HERO if fac > 0.7 else col, alpha=na, anchor="center")

        for idx, n in enumerate(self.nodes_b):
            fac = b_fac_fn(n)
            na = clamp01(alpha * fac)
            if na <= 0.02:
                continue
            bob_x = 3.0 * math.sin(t_sec * 1.3 + n.phase)
            bob_y = 3.0 * math.cos(t_sec * 1.5 + n.phase)
            px, py = self.gcam.transform(bx_w + n.x + bob_x, by_w + n.y + bob_y)
            col = STUDIO_AMBER if (n.is_overlap and fac > 0.90) else n.col
            draw_studio_glow_circle(canvas, px, py, 24.0 * sc, col, alpha=0.35 * na)
            canvas.drawCircle(px, py, 19.0 * sc, skia.Paint(AntiAlias=True, Color=to_skia((16, 20, 32), int(225 * na))))
            canvas.drawCircle(px, py, 19.0 * sc, skia.Paint(AntiAlias=True, Style=skia.Paint.kStroke_Style, StrokeWidth=2.0 * sc, Color=to_skia(col, int(240 * na))))
            self.screen.draw_text(n.label, (int(px), int(py)), font=self.font_label, color=STUDIO_INK_HERO if fac > 0.7 else col, alpha=na, anchor="center")

    def _draw_beat4_operations(self, t_sec: float, frame: int) -> None:
        """73.27s -> 98.315s: CSG Union & Intersection -> Visual Logical Area Correspondence."""
        sc = self.scale
        fps = max(1, int(self.fps))
        canvas = self.screen.canvas

        a_in = ease_out(sec_window(t_sec, self.t_b4, 0.45))
        a_out = 1.0 - ease_io(sec_window(t_sec, self.meta["duration_s"] - 0.15, 0.65))
        vis = a_in * a_out
        if vis <= 0.01:
            return

        self._draw_heading("SET OPERATIONS", vis, accent=STUDIO_AMBER if self.t_b4_inter <= t_sec < self.t_b4_visual else STUDIO_GLACIER)

        # Slide circles from separated (dist=275) into overlapping Venn configuration (dist=128)
        merge_u = ease_io(sec_window(t_sec, self.t_b4_merge, 2.20))
        dist_w = lerp(275.0, 128.0, merge_u)

        # Smoothly shift Venn diagram left when Logic -> Geometry correspondence card enters at 89.52s
        vis_u = ease_io(sec_window(t_sec, self.t_b4_visual, 0.85))
        center_wx = lerp(0.0, -330.0, vis_u)
        center_wy = lerp(-24.0, 42.0, vis_u)

        ax_w, ay_w = center_wx - dist_w, center_wy
        bx_w, by_w = center_wx + dist_w, center_wy

        sx_a, sy_a = self.gcam.transform(ax_w, ay_w)
        sx_b, sy_b = self.gcam.transform(bx_w, by_w)
        r_px = self.set_r * sc

        path_a = skia.Path()
        path_a.addCircle(float(sx_a), float(sy_a), float(r_px))
        path_b = skia.Path()
        path_b.addCircle(float(sx_b), float(sy_b), float(r_px))

        u_in = ease_io(sec_window(t_sec, self.t_b4_union - 0.10, 0.70))
        i_in = ease_io(sec_window(t_sec, self.t_b4_inter - 0.10, 0.70))
        v_in = ease_io(sec_window(t_sec, self.t_b4_visual - 0.10, 0.75))

        union_w = u_in * (1.0 - i_in)
        inter_w = i_in * (1.0 - v_in)

        # 1) Skia CSG Union Wash + 4-Tier Luminous Perimeter
        if union_w > 0.01:
            u_path = skia.Op(path_a, path_b, skia.PathOp.kUnion_PathOp)
            if u_path is not None:
                ua = vis * union_w
                sh_u = skia.GradientShader.MakeLinear(
                    [skia.Point(sx_a - r_px, sy_a), skia.Point(sx_b + r_px, sy_b)],
                    [to_skia(STUDIO_GLACIER, int(92 * ua)), to_skia(STUDIO_IRIS, int(92 * ua))],
                    [0.0, 1.0],
                )
                canvas.drawPath(u_path, skia.Paint(AntiAlias=True, Shader=sh_u))
                draw_luminous_gradient_path(
                    canvas, u_path, (sx_a - r_px, sy_a), (sx_b + r_px, sy_b),
                    (STUDIO_GLACIER, STUDIO_IRIS), base_width=4.4, alpha=0.92 * ua, scale=sc,
                )

        # 2) Skia CSG Intersection Lens + Amber-Sage Glow
        if inter_w > 0.01 or v_in > 0.01:
            int_path = skia.Op(path_a, path_b, skia.PathOp.kIntersect_PathOp)
            if int_path is not None:
                ia = vis * max(inter_w, 0.85 * v_in)
                canvas.drawPath(int_path, skia.Paint(AntiAlias=True, Color=to_skia(STUDIO_AMBER, int(105 * ia))))
                draw_luminous_path(canvas, int_path, STUDIO_AMBER, base_width=4.6, alpha=0.95 * ia, scale=sc)

        # Subtle background fill in Visual Areas payoff
        if v_in > 0.01:
            canvas.drawPath(path_a, skia.Paint(AntiAlias=True, Color=to_skia(STUDIO_GLACIER, int(42 * vis * v_in))))
            canvas.drawPath(path_b, skia.Paint(AntiAlias=True, Color=to_skia(STUDIO_IRIS, int(42 * vis * v_in))))

        # Circle outlines
        draw_prog = ease_out(sec_window(t_sec, self.t_b4, 0.85))
        self.set_a.x, self.set_a.y = ax_w, ay_w
        self.set_a.progress = draw_prog
        self.set_a.opacity = int(255 * vis * (1.0 - 0.45 * inter_w))
        self.set_b.x, self.set_b.y = bx_w, by_w
        self.set_b.progress = draw_prog
        self.set_b.opacity = int(255 * vis * (1.0 - 0.45 * inter_w))
        self.set_a.draw(self.screen, camera=self.gcam)
        self.set_b.draw(self.screen, camera=self.gcam)

        # Membership-aware glowing elements inside A & B
        def _a_factor(n: _SetNodeItem) -> float:
            if n.is_overlap:
                return 1.0
            return 1.0 - 0.78 * inter_w

        def _b_factor(n: _SetNodeItem) -> float:
            if n.is_overlap:
                return 1.0
            return 1.0 - 0.78 * inter_w

        node_vis = vis * ease_out(sec_window(t_sec, self.t_b4 + 0.35, 0.55))
        self._draw_venn_nodes(ax_w, ay_w, bx_w, by_w, _a_factor, _b_factor, node_vis, t_sec)

        # Clean Set A / Set B labels above circles
        with self.logical_canvas():
            self.f_set_a.place_centered(self.CX + ax_w - 60.0, self.CY + ay_w - self.set_r - 36.0, optical=True)
            self.f_set_a.opacity = int(255 * vis)
            self.f_set_a.draw(self.screen, camera=None)

            self.f_set_b.place_centered(self.CX + bx_w + 60.0, self.CY + by_w - self.set_r - 36.0, optical=True)
            self.f_set_b.opacity = int(255 * vis)
            self.f_set_b.draw(self.screen, camera=None)

            if inter_w > 0.15 or v_in > 0.15:
                la = vis * max(inter_w, v_in)
                self.f_set_ab.place_centered(self.CX + center_wx, self.CY + center_wy - self.set_r - 30.0, optical=True)
                self.f_set_ab.opacity = int(255 * la)
                self.f_set_ab.draw(self.screen, camera=None)

        # Bottom Operation Formula Card during Union (79.14s) and Intersection (84.08s)
        if self.t_b4_union - 0.15 <= t_sec < self.t_b4_visual + 0.35:
            fa_in = ease_out(sec_window(t_sec, self.t_b4_union - 0.15, 0.45))
            fa_out = 1.0 - ease_io(sec_window(t_sec, self.t_b4_visual - 0.10, 0.45))
            fa = vis * fa_in * fa_out
            if fa > 0.01:
                is_int = t_sec >= self.t_b4_inter - 0.10
                r_op = draw_studio_panel(
                    self.screen, (self.CX * sc, 895.0 * sc), (780.0 * sc, 152.0 * sc),
                    variant="inset_row", accent=STUDIO_AMBER if is_int else STUDIO_GLACIER,
                    alpha=fa, scale=sc, pad_y=18.0, return_layout=True,
                )
                with self.logical_canvas():
                    if not is_int:
                        r_op.place_formula(self.f_b4_union, align="center", valign="center", optical=False)
                        self.f_b4_union.opacity = int(255 * fa)
                        self.f_b4_union.write(self.screen, frame, int(self.t_b4_union * fps), int(0.65 * fps), camera=None, animation_style="spark_trace")
                    else:
                        r_op.place_formula(self.f_b4_inter, align="center", valign="center", optical=False)
                        self.f_b4_inter.opacity = int(255 * fa)
                        self.f_b4_inter.write(self.screen, frame, int(self.t_b4_inter * fps), int(0.65 * fps), camera=None, animation_style="spark_trace")

        # Right Payoff Card: Logic <-> Visual Areas (89.52s -> 98.315s)
        if t_sec >= self.t_b4_visual - 0.10:
            va = vis * ease_out(sec_window(t_sec, self.t_b4_visual - 0.10, 0.55))
            if va > 0.01:
                card_cx, card_cy = 1445.0, 568.0
                v_lay = draw_studio_panel(
                    self.screen, (card_cx * sc, card_cy * sc), (630.0 * sc, 550.0 * sc),
                    variant="glass_card", accent=STUDIO_AMBER, secondary_accent=STUDIO_GLACIER,
                    eyebrow="VISUAL LOGIC", title="Relationships as Areas",
                    header_align="center", show_divider=True, alpha=va, scale=sc, return_layout=True,
                )
                cy1, cy2 = v_lay.stack_centers_logical([130.0, 130.0], gap=32.0, min_margin_y=24.0)
                r1 = draw_studio_panel(
                    self.screen, (card_cx * sc, cy1 * sc), (556.0 * sc, 130.0 * sc),
                    variant="inset_row", accent=STUDIO_AMBER, alpha=va, scale=sc, pad_y=16.0, return_layout=True,
                )
                with self.logical_canvas():
                    r1.place_formula(self.f_b4_map_and, align="center", valign="center", optical=False)
                    self.f_b4_map_and.opacity = int(255 * va)
                    self.f_b4_map_and.write(self.screen, frame, int((self.t_b4_visual + 0.35) * fps), int(0.65 * fps), camera=None, animation_style="spark_trace")

                va2 = va * ease_out(sec_window(t_sec, self.t_b4_visual + 0.85, 0.35))
                if va2 > 0.01:
                    r2 = draw_studio_panel(
                        self.screen, (card_cx * sc, cy2 * sc), (556.0 * sc, 130.0 * sc),
                        variant="inset_row", accent=STUDIO_GLACIER, alpha=va2, scale=sc, pad_y=16.0, return_layout=True,
                    )
                    with self.logical_canvas():
                        r2.place_formula(self.f_b4_map_or, align="center", valign="center", optical=False)
                        self.f_b4_map_or.opacity = int(255 * va2)
                        self.f_b4_map_or.write(self.screen, frame, int((self.t_b4_visual + 1.05) * fps), int(0.65 * fps), camera=None, animation_style="spark_trace")

    def draw(self, frame: int) -> None:
        t_sec = frame / float(max(1, self.fps))
        self.micro_motion(frame)

        draw_void_backdrop(self.screen)
        self.bg_aurora.draw(self.screen, frame)
        self._draw_studio_depth(t_sec)

        if t_sec < 21.48:
            self._draw_beat1_rigor(t_sec, frame)
        if 21.40 <= t_sec < self.t_b3:
            self._draw_beat2_logic(t_sec, frame)
        elif self.t_b3 <= t_sec < self.t_b4:
            self._draw_beat3_sets(t_sec, frame)
        elif t_sec >= self.t_b4:
            self._draw_beat4_operations(t_sec, frame)


if __name__ == "__main__":
    Scene6.run()
