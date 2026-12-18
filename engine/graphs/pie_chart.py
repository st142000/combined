"""Pie and Donut chart visualization module."""

import math
from typing import Dict, List, Optional, Tuple

import skia

from engine.core.surface import Surface, _parse_color
from engine.nodes import Node
from engine.utils.opts import expose_opts_signature, split_opts
from .palettes import (
    GradientPalette,
    _GraphProgressMixin,
    gradient_multicolor,
    get_graph_font,
    FONT_BODY,
    FONT_TITLE,
)

_PIE_OPT_DEFAULTS = {
    "progress": None,
    "animate": None,
    "start_time": None,
    "duration": None,
    "use_gl": None,
    "show_legend": False,
    "inner_radius": 0.0,
    "start_angle": 0.0,
    "counterclock": False,
    "label_distance": None,
    "label_offset": 18.0,
    "stroke_width": 1.2,
    "stroke_color": None,
    "title_font_size": 32,
    "shadow": False,
    "show_percentage": False,
    "donut": False,
}


class PieChart(_GraphProgressMixin, Node):
    """Animated Pie / Donut chart with radial gradients, divider lines, and rim-aligned labels."""

    def __init__(
        self,
        x=0,
        y=0,
        slices: Optional[List[Dict]] = None,
        radius: int = 250,
        explode: Optional[List[float]] = None,
        title: str = "",
        **kwargs,
    ):
        """Initialize instance state."""
        st, node_kw = split_opts(kwargs, _PIE_OPT_DEFAULTS, passthrough_keys=("pos", "color", "opacity", "scale", "rotation"))
        self.show_legend = bool(st["show_legend"])
        self.inner_radius = st["inner_radius"]
        self.start_angle = st["start_angle"]
        self.counterclock = bool(st["counterclock"])
        self.label_distance = st["label_distance"]
        self.label_offset = st["label_offset"]
        self.stroke_width = float(st["stroke_width"])
        self.stroke_color = st["stroke_color"]
        self.title_font_size = st["title_font_size"]
        self.shadow = bool(st["shadow"])
        self.show_percentage = bool(st["show_percentage"])
        self._donut = bool(st["donut"])

        super().__init__(x=x, y=y, **node_kw)
        self.slices = slices or []
        self.radius = radius
        self.explode = explode or [0.0] * len(self.slices)
        if len(self.explode) < len(self.slices):
            self.explode.extend([0.0] * (len(self.slices) - len(self.explode)))
        self.title = title
        self._init_reveal_state(
            progress=st["progress"],
            animate=st["animate"],
            start_time=st["start_time"],
            duration=st["duration"],
        )
        self.use_gl = True if st["use_gl"] is None else bool(st["use_gl"])
        self.angle_unit = None

    expose_opts_signature(__init__, _PIE_OPT_DEFAULTS)

    @property
    def donut(self) -> bool:
        """True if the center is cut out (donut mode), False for a solid pie."""
        return self._donut

    @donut.setter
    def donut(self, value: bool):
        """Toggles donut hole cutout mode."""
        self._donut = bool(value)

    def _compute_inner_radius(self, r: int, sc: float) -> int:
        """Internal helper to compute inner radius."""
        if not self._donut:
            return 0
        hole_r = self.inner_radius if self.inner_radius > 0 else 0.45
        ir = int(hole_r * sc) if (hole_r >= 1.0 and self.radius > 0) else int(r * hole_r)
        return max(0, min(ir, r - 5))

    def _resolve_start_angle_deg(self) -> float:
        """Internal helper to resolve start angle deg."""
        angle_unit = self.angle_unit
        if angle_unit == "rad":
            return math.degrees(self.start_angle)
        if angle_unit == "deg":
            return float(self.start_angle)
        if 0.0 < abs(self.start_angle) <= 2.0 * math.pi + 1e-4:
            return math.degrees(self.start_angle)
        return float(self.start_angle)

    @staticmethod
    def _build_wedge_path(center: Tuple[int, int], radii: Tuple[int, int], angle: float, draw_sweep: float) -> skia.Path:
        """Builds a pie or donut wedge ``skia.Path`` around ``center``."""
        ecx, ecy = center
        r_out, r_in = float(radii[0]), float(radii[1])
        oval_out = skia.Rect.MakeXYWH(float(ecx - r_out), float(ecy - r_out), float(2 * r_out), float(2 * r_out))
        skia_start, skia_sweep = -float(angle), -float(draw_sweep)
        path = skia.Path()
        if r_in <= 0:
            path.moveTo(float(ecx), float(ecy))
            path.arcTo(oval_out, skia_start, skia_sweep, False)
        else:
            oval_in = skia.Rect.MakeXYWH(float(ecx - r_in), float(ecy - r_in), float(2 * r_in), float(2 * r_in))
            path.arcTo(oval_out, skia_start, skia_sweep, False)
            path.arcTo(oval_in, skia_start + skia_sweep, -skia_sweep, False)
        path.close()
        return path

    @classmethod
    def _draw_single_wedge(
        cls, canvas, center: Tuple[int, int], radii: Tuple[int, int],
        angle: float, draw_sweep: float, colors: Tuple[Tuple, Tuple], alpha_norm: float,
    ) -> None:
        """Internal helper to draw single wedge."""
        if abs(draw_sweep) <= 1e-4 or alpha_norm <= 0:
            return
        ecx, ecy = center
        r_out = float(radii[0])
        c1, c2 = colors
        path = cls._build_wedge_path(center, radii, angle, draw_sweep)
        paint = skia.Paint(AntiAlias=True)
        c1_skia = skia.ColorSetARGB(int(alpha_norm * 255), int(c1[0]), int(c1[1]), int(c1[2]))
        c2_skia = skia.ColorSetARGB(int(alpha_norm * 255), int(c2[0]), int(c2[1]), int(c2[2]))
        if c1 != c2:
            paint.setShader(skia.GradientShader.MakeRadial(skia.Point(float(ecx), float(ecy)), float(r_out), [c1_skia, c2_skia], None))
        else:
            paint.setColor(c1_skia)
        canvas.drawPath(path, paint)

    def _draw_wedges(
        self, canvas, pc: Tuple[int, int], radii: Tuple[int, int], slice_vals: List[float],
        total: float, start_deg: float, sweep_budget: float, anim_state: Tuple[float, bool],
        sc: float = 1.0,
    ) -> Tuple[List[Dict], float]:
        """Internal helper to draw wedges (and optional drop shadow)."""
        r, ir = radii
        prog_clamped, is_disapp = anim_state
        angle = start_deg
        slice_meta = []
        alpha_norm = max(0.0, min(1.0, (self.opacity / 255.0) * (prog_clamped if is_disapp else 1.0)))

        for i, (s, val) in enumerate(zip(self.slices, slice_vals)):
            if sweep_budget <= 1e-6:
                break
            if val <= 0.0:
                continue
            sweep = min(sweep_budget, (val / total) * 360.0)
            sweep_budget -= sweep
            draw_sweep = sweep if self.counterclock else -sweep
            mid_rad = math.radians(angle + draw_sweep / 2)

            if "color" in s:
                c1, c2 = s["color"], s.get("color2", s["color"])
            else:
                pal = GradientPalette.get(s.get("palette", "NEON"))
                c1, c2 = gradient_multicolor(0.3, pal), gradient_multicolor(0.9, pal)

            explode_dist = int(round((self.explode[i] if i < len(self.explode) else 0.0) * r))
            ecx = pc[0] + int(round(explode_dist * math.cos(mid_rad)))
            ecy = pc[1] + int(round(-explode_dist * math.sin(mid_rad)))
            slice_meta.append({
                "slice": s, "mid_rad": mid_rad, "ecx": ecx, "ecy": ecy,
                "angle": angle, "draw_sweep": draw_sweep, "colors": (c1, c2),
            })
            angle += draw_sweep

        if self.shadow and alpha_norm > 0 and slice_meta:
            sh_paint = skia.Paint(
                AntiAlias=True,
                Color=skia.ColorSetARGB(int(alpha_norm * 95), 0, 0, 0),
                MaskFilter=skia.MaskFilter.MakeBlur(skia.kNormal_BlurStyle, max(4.0, 12.0 * sc)),
            )
            dx_sh, dy_sh = 4.0 * sc, 10.0 * sc
            for sm in slice_meta:
                if abs(sm["draw_sweep"]) > 1e-4:
                    sh_path = self._build_wedge_path(
                        (int(round(sm["ecx"] + dx_sh)), int(round(sm["ecy"] + dy_sh))),
                        radii, sm["angle"], sm["draw_sweep"],
                    )
                    canvas.drawPath(sh_path, sh_paint)

        for sm in slice_meta:
            self._draw_single_wedge(canvas, (sm["ecx"], sm["ecy"]), radii, sm["angle"], sm["draw_sweep"], sm["colors"], alpha_norm)
        return slice_meta, sweep_budget

    def _draw_dividers(
        self, canvas, slice_meta: List[Dict], radii: Tuple[int, int], sc: float,
        total: float, sweep_remaining: float, anim_state: Tuple[float, bool],
    ) -> None:
        """Internal helper to draw dividers."""
        r, ir = radii
        prog_clamped, is_disapp = anim_state
        eff_stroke_w = float(self.stroke_width * sc)
        alpha_norm = max(0.0, min(1.0, (self.opacity / 255.0) * (prog_clamped if is_disapp else 1.0)))
        if eff_stroke_w <= 0 or len(slice_meta) <= 1 or alpha_norm <= 0:
            return

        eff_stroke_col = self.stroke_color if self.stroke_color is not None else (18, 24, 38)
        div_paint = skia.Paint(
            AntiAlias=True, Style=skia.Paint.kStroke_Style,
            StrokeWidth=eff_stroke_w, StrokeCap=skia.Paint.kButt_Cap,
            Color=_parse_color(eff_stroke_col, alpha_norm),
        )
        r_out, r_in = float(r), float(ir)
        n_meta = len(slice_meta)

        for k, curr in enumerate(slice_meta):
            draw_divider, boundary_angle = False, 0.0
            if k < n_meta - 1:
                next_s = slice_meta[k + 1]
                if abs(curr["ecx"] - next_s["ecx"]) <= 1 and abs(curr["ecy"] - next_s["ecy"]) <= 1:
                    draw_divider, boundary_angle = True, next_s["angle"]
            else:
                first_s = slice_meta[0]
                last_expected_sweep = (max(0.0, float(curr["slice"].get("value", 0) or 0.0)) / total) * 360.0
                if (
                    abs(abs(curr["draw_sweep"]) - last_expected_sweep) < 1e-2
                    and abs(curr["ecx"] - first_s["ecx"]) <= 1
                    and abs(curr["ecy"] - first_s["ecy"]) <= 1
                    and sweep_remaining <= 1e-2
                ):
                    draw_divider, boundary_angle = True, curr["angle"] + curr["draw_sweep"]

            if draw_divider:
                b_rad = math.radians(boundary_angle)
                cos_b, sin_b = math.cos(b_rad), math.sin(b_rad)
                canvas.drawLine(
                    float(curr["ecx"] + r_in * cos_b), float(curr["ecy"] - r_in * sin_b),
                    float(curr["ecx"] + r_out * cos_b), float(curr["ecy"] - r_out * sin_b),
                    div_paint,
                )

    def _draw_slice_pct(
        self, surface: Surface, sm: Dict, radii: Tuple[int, int], sc: float, total: float, anim_state: Tuple[float, bool],
    ) -> Optional[str]:
        """Internal helper to draw slice pct."""
        if not (self.show_percentage and total > 0):
            return None
        r, ir = radii
        prog_clamped, is_disapp = anim_state
        pct_op = int(self.opacity * prog_clamped) if is_disapp else int(self.opacity * (0.5 - 0.5 * math.cos(math.pi * max(0.0, min(1.0, (prog_clamped - 0.60) / 0.25)))))
        if pct_op <= 0:
            return None
        pct = (sm["slice"].get("value", 0) / total) * 100
        pct_text = f"{pct:.1f}%" if pct % 1 != 0 else f"{int(pct)}%"
        p_font = get_graph_font(22, sc, self.radius * 2, self.radius * 2, name=FONT_TITLE, min_size=16)
        p_dist = (r + ir) * 0.5 if ir > 0 else r * 0.65
        _, pct_h = p_font.measure(pct_text)
        avail_chord = 2.0 * p_dist * math.sin(math.radians(min(90.0, abs(sm["draw_sweep"]) * 0.5)))
        if avail_chord < pct_h * 1.05:
            return pct_text
        p_x = sm["ecx"] + int(p_dist * math.cos(sm["mid_rad"]))
        p_y = sm["ecy"] - int(p_dist * math.sin(sm["mid_rad"]))
        p_font.draw_to_canvas(surface.canvas, pct_text, (p_x, p_y + max(1.0, 1.2 * sc)), color=(10, 14, 24), anchor="center", alpha=0.65 * (pct_op / 255.0))
        p_font.draw_to_canvas(surface.canvas, pct_text, (p_x, p_y), color=(255, 255, 255), anchor="center", alpha=pct_op / 255.0)
        return None

    def _draw_slice_labels(
        self, surface: Surface, slice_meta: List[Dict], radii: Tuple[int, int], sc: float,
        total: float, anim_state: Tuple[float, bool],
    ) -> None:
        """Internal helper to draw slice labels."""
        r, _ = radii
        prog_clamped, is_disapp = anim_state
        font = get_graph_font(21, sc, self.radius * 2, self.radius * 2, name=FONT_TITLE, min_size=16)
        base_gap = max(6.0, float((self.label_distance - 1.0) * r)) if (self.label_distance is not None and self.label_distance > 1.0) else max(6.0, float(self.label_offset * sc))
        for sm in slice_meta:
            cramped_pct_text = self._draw_slice_pct(surface, sm, radii, sc, total, anim_state)
            label_text = sm["slice"].get("label", "")
            if cramped_pct_text:
                label_text = f"{label_text} ({cramped_pct_text})" if label_text else cramped_pct_text
            if not label_text:
                continue
            if is_disapp:
                lbl_op, drift_gap_mult = int(self.opacity * prog_clamped), 1.0
            else:
                lbl_ease = 0.5 - 0.5 * math.cos(math.pi * max(0.0, min(1.0, (prog_clamped - 0.70) / 0.30)))
                lbl_op, drift_gap_mult = int(self.opacity * lbl_ease), 0.75 + 0.25 * lbl_ease
            if lbl_op <= 0:
                continue
            gap_px = base_gap * drift_gap_mult
            cos_a, sin_a = math.cos(sm["mid_rad"]), math.sin(sm["mid_rad"])
            dir_x, dir_y = cos_a, -sin_a
            w = float(font.skia_font.measureText(label_text))
            m = font.skia_font.getMetrics()
            cap_h = abs(float(m.fCapHeight)) if (hasattr(m, 'fCapHeight') and abs(m.fCapHeight) > 0) else abs(float(m.fAscent)) * 0.72
            h_vis = cap_h + (abs(float(m.fDescent)) * 0.85 if any(ch in "gjpqy" for ch in label_text) else 0.0)
            a_x, a_y = 0.5 - 0.5 * max(-1.0, min(1.0, dir_x / 0.25)), 0.5 - 0.5 * max(-1.0, min(1.0, dir_y / 0.25))
            start_x = (sm["ecx"] + r * cos_a + gap_px * dir_x) - a_x * w
            baseline_y = (sm["ecy"] - r * sin_a + gap_px * dir_y) - a_y * h_vis + cap_h
            surface.canvas.drawString(label_text, float(start_x), float(baseline_y + max(1.0, 1.2 * sc)), font.skia_font, skia.Paint(Color=skia.ColorSetARGB(int(round(0.65 * lbl_op)), 10, 14, 24), AntiAlias=True))
            surface.canvas.drawString(label_text, float(start_x), float(baseline_y), font.skia_font, skia.Paint(Color=skia.ColorSetARGB(lbl_op, 255, 255, 255), AntiAlias=True))

    def _draw_title_and_legend(self, surface: Surface, cx: float, cy: float, r: int, sc: float, title_prog: float):
        """Internal helper to draw title and legend."""
        if title_prog <= 0:
            return
        alpha_norm = (self.opacity * title_prog) / 255.0
        if self.title:
            font = get_graph_font(self.title_font_size, sc, self.radius * 2, self.radius * 2, name=FONT_TITLE, min_size=22)
            font.draw_to_canvas(surface.canvas, self.title, (cx, cy - r - int(30 * sc)), color=(255, 255, 255), anchor="midbottom", alpha=alpha_norm)

        if self.show_legend:
            font = get_graph_font(18, sc, self.radius * 2, self.radius * 2, name=FONT_BODY, min_size=14)
            box_size = int(14 * sc)
            max_exp = max(self.explode) * r if self.explode else 0.0
            max_lbl_w = max((float(font.measure(s.get("label", f"Slice {i}"))[0]) for i, s in enumerate(self.slices)), default=0.0)
            legend_w = box_size + int(10 * sc) + max_lbl_w
            if getattr(surface, "_is_logical_scaled", False) and getattr(surface, "scene", None) is not None:
                surf_w = float(getattr(surface.scene, "W", 1920) or 1920)
            else:
                surf_w = float(getattr(surface, "width", 1920) or 1920)
            lx = int(cx + r * 1.25 + max_exp + 24 * sc)
            lx = min(lx, max(int(12 * sc), int(surf_w - legend_w - 16 * sc)))
            ly = int(cy) - int(len(self.slices) * 30 * sc / 2)
            for i, s in enumerate(self.slices):
                c = s["color"] if "color" in s else GradientPalette.sample(s.get("palette", "NEON"), 0.5)
                rect_y = ly + i * int(30 * sc)
                surface.draw_rect((lx, rect_y, box_size, box_size), color=c, alpha=alpha_norm)
                font.draw_to_canvas(
                    surface.canvas, s.get("label", f"Slice {i}"),
                    (float(lx + box_size + int(10 * sc)), float(rect_y + box_size / 2.0)),
                    color=(220, 220, 240), anchor="midleft", alpha=alpha_norm,
                )

    def draw(self, surface: Surface, camera=None):
        """Renders pie/donut slices and labels onto ``surface``."""
        if not self.visible or self.opacity <= 0 or not self.slices:
            return
        self._sync_auto_progress(surface)
        cx, cy, sc = self.resolve_screen_transform(surface, camera)
        r = max(10, int(self.radius * sc))
        ir = self._compute_inner_radius(r, sc)
        slice_vals = [max(0.0, float(s.get("value", 0) or 0.0)) for s in self.slices]
        total = sum(slice_vals)
        prog_clamped = max(0.0, min(1.0, float(self.progress)))
        if total <= 0 or prog_clamped <= 0:
            return
        if prog_clamped >= 1.0:
            self._drawn_full = True

        is_disapp = self._is_disappearing
        title_prog = prog_clamped if is_disapp else min(1.0, prog_clamped / 0.20)
        raw_gp = prog_clamped if is_disapp else min(1.0, prog_clamped / 0.70)
        eased_gp = raw_gp if is_disapp else (1.0 - (1.0 - raw_gp) ** 3)
        sweep_total = 360.0 * (1.0 if is_disapp else eased_gp)

        pc = (int(cx), int(cy))
        radii = (r, ir)
        anim_state = (prog_clamped, is_disapp)
        slice_meta, sweep_rem = self._draw_wedges(
            surface.canvas, pc, radii, slice_vals, total, self._resolve_start_angle_deg(), sweep_total, anim_state, sc=sc
        )
        self._draw_dividers(surface.canvas, slice_meta, radii, sc, total, sweep_rem, anim_state)
        self._draw_slice_labels(surface, slice_meta, radii, sc, total, anim_state)
        self._draw_title_and_legend(surface, cx, cy, r, sc, title_prog)


__all__ = ["PieChart"]
