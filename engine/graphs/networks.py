"""
Discrete network diagrams and hierarchical tree graphs.
Features auto tree generation, directed arrow edges, glowing nodes, and Google Skia vector rendering.
"""

import math
from typing import Any, Dict, List, Optional, Tuple

import skia
from engine.core.surface import Surface
from engine.ui._inspector_pins import draw_evidence_string, draw_masking_tape, draw_pushpin
from .palettes import gradient_multicolor, get_graph_font, compute_graph_scale, FONT_TITLE
from ._network_layout import _NetworkLayoutMixin
from .axes import Axes


class NetworkTree(_NetworkLayoutMixin, Axes):
    """Topological network graph and hierarchical tree visualization with auto-layout and directed edges."""
    def __init__(self, nodes=None, edges=None, width=800, height=800, x=0, y=0, layout: str = "custom", **opts):
        """Initialize instance state."""
        if nodes is not None and not isinstance(nodes, dict):
            if isinstance(nodes, (list, tuple, set)):
                node_seq = list(nodes)
                if edges:
                    nodes, edges = self._build_tree_layout(None, edges)
                else:
                    n_cnt = max(1, len(node_seq))
                    nodes = {nid: (-1.0 + 2.0 * (i + 0.5) / n_cnt, 0.0) for i, nid in enumerate(node_seq)}
            else:
                raise TypeError(f"NetworkTree() nodes must be a dict or sequence of node IDs, got {type(nodes).__name__}")

        is_coord_dict = (
            isinstance(nodes, dict) and bool(nodes)
            and all(
                isinstance(v, (list, tuple)) and len(v) == 2
                and isinstance(v[0], (int, float)) and isinstance(v[1], (int, float))
                for v in nodes.values()
            )
        )
        if not is_coord_dict and ((nodes and isinstance(nodes, dict)) or (not nodes and edges) or layout == "tree"):
            nodes, edges = self._build_tree_layout(nodes, edges)

        self.nodes, self.edges = nodes or {}, edges or []
        self._init_network_style(opts)
        self.is_progression = False
        self._node_levels, self._max_level = {}, 0
        self._compute_hierarchy()

        if self.auto_fit and self.nodes and ("x_min" not in opts or "x_max" not in opts):
            xs = [c[0] for c in self.nodes.values() if isinstance(c, (list, tuple)) and len(c) >= 2]
            ys = [c[1] for c in self.nodes.values() if isinstance(c, (list, tuple)) and len(c) >= 2]
            if xs and ys:
                dx, dy = max(0.2, max(xs) - min(xs)), max(0.2, max(ys) - min(ys))
                opts["x_min"], opts["x_max"] = min(xs) - dx * 0.18, max(xs) + dx * 0.18
                opts["y_min"], opts["y_max"] = min(ys) - dy * 0.20, max(ys) + dy * 0.20

        opts.setdefault("axes_duration", 0.0)
        opts.setdefault("graph_duration", 1.0)
        arrow_size = self.arrow_size
        super().__init__(
            x=x, y=y, width=width, height=height,
            show_x_axis=False, show_y_axis=False, origin_dot=False, origin_label=None, **opts,
        )
        self.arrow_size = arrow_size

    def _init_network_style(self, opts: dict) -> None:
        """Internal helper to init network style."""
        self.node_radius = float(opts.pop("node_radius", 15))
        self.node_color = opts.pop("node_color", (0, 220, 255))
        self.edge_color = opts.pop("edge_color", (120, 160, 230))
        self.edge_width = float(opts.pop("edge_width", 3.5))
        self.arrow_size = float(opts.pop("arrow_size", 14.0))
        self.glowing_nodes = bool(opts.pop("glowing_nodes", True))
        self.directed_edges = bool(opts.pop("directed_edges", False))
        self.show_node_labels = bool(opts.pop("show_labels", False))
        self.node_label_color = opts.pop("label_color", (255, 255, 255))
        self.node_label_font_size = float(opts.pop("label_font_size", 20))
        self.node_colors = opts.pop("node_colors", None) or {}
        self.edge_colors = opts.pop("edge_colors", None) or {}
        self.node_shape = opts.pop("node_shape", "auto")
        self.node_style = opts.pop("node_style", "glass")
        self.node_fill_color = opts.pop("node_fill_color", None)
        self.node_stroke_color = opts.pop("node_stroke_color", None)
        self.node_stroke_width = float(opts.pop("node_stroke_width", 2.0))
        self.auto_fit = bool(opts.pop("auto_fit", True))
        self.auto_size_nodes = bool(opts.pop("auto_size_nodes", True))
        self.edge_curvature = float(opts.pop("edge_curvature", 0.0))
        self.edge_curvatures = opts.pop("edge_curvatures", None) or {}
        self.edge_labels = opts.pop("edge_labels", None) or {}
        self.node_pad_x = opts.pop("node_pad_x", None)
        self.node_pad_y = opts.pop("node_pad_y", None)
        self.edge_label_pad_x = opts.pop("edge_label_pad_x", None)
        self.edge_label_pad_y = opts.pop("edge_label_pad_y", None)
        self.edge_label_corner_radius = opts.pop("edge_label_corner_radius", None)
        self.show_signals = bool(opts.pop("show_signals", False))
        self.signal_speed = float(opts.pop("signal_speed", 1.0))
        self.time = float(opts.pop("time", 0.0))
        self.node_pins: Dict[Any, Dict[str, Any]] = {}
        self.evidence_links: List[Tuple[Any, Any, Dict[str, Any]]] = []
        self._last_node_geoms: Dict[Any, dict] = {}
        self._last_draw_sc: float = 1.0

    @staticmethod
    def _eval_quad_bezier(t_val: float, q0, qc, q1) -> Tuple[float, float]:
        """Internal helper to eval quad bezier."""
        mt = 1.0 - t_val
        return (
            mt * mt * q0[0] + 2.0 * mt * t_val * qc[0] + t_val * t_val * q1[0],
            mt * mt * q0[1] + 2.0 * mt * t_val * qc[1] + t_val * t_val * q1[1],
        )

    @staticmethod
    def _edge_boundary_point(geom: dict, tx: float, ty: float, base_stk_half: float, sc: float) -> Tuple[float, float]:
        """Internal helper to edge boundary point."""
        ncx, ncy = geom["cx"], geom["cy"]
        dx, dy = tx - ncx, ty - ncy
        dist = math.hypot(dx, dy)
        if dist < 1e-4:
            return ncx, ncy
        ux, uy = dx / dist, dy / dist
        pad = 2.0 * sc

        if geom["shape"] == "circle":
            r_eff = geom["r"] + base_stk_half + pad
            return ncx + ux * r_eff, ncy + uy * r_eff
        if geom["shape"] == "pill":
            r_cap = geom["r"]
            hw_straight = max(0.0, (geom["w"] / 2.0) - r_cap)
            r_eff = r_cap + pad
            if abs(uy) > 1e-5:
                t_flat = r_eff / abs(uy)
                if abs(t_flat * ux) <= hw_straight:
                    return ncx + ux * t_flat, ncy + uy * t_flat
            c_x0 = ncx + (hw_straight if ux >= 0 else -hw_straight)
            delta_x = ncx - c_x0
            B = 2.0 * delta_x * ux
            C = delta_x ** 2 - r_eff ** 2
            t_cap = (-B + math.sqrt(max(0.0, B ** 2 - 4.0 * C))) / 2.0
            return ncx + ux * t_cap, ncy + uy * t_cap

        hw = geom["w"] / 2.0 + pad
        hh = geom["h"] / 2.0 + pad
        cr = min(geom["r"] + pad, hw, hh)
        sx = abs(hw / ux) if abs(ux) > 1e-5 else 1e9
        sy = abs(hh / uy) if abs(uy) > 1e-5 else 1e9
        s = min(sx, sy)
        hx, hy = s * ux, s * uy
        ix, iy = max(0.0, hw - cr), max(0.0, hh - cr)
        if abs(hx) > ix and abs(hy) > iy and cr > 0.0:
            cx0 = ix if ux >= 0 else -ix
            cy0 = iy if uy >= 0 else -iy
            proj = ux * cx0 + uy * cy0
            disc = max(0.0, proj * proj - (cx0 * cx0 + cy0 * cy0 - cr * cr))
            s = proj + math.sqrt(disc)
        return ncx + ux * s, ncy + uy * s

    def _compute_node_geometries(
        self, surface: Surface, camera, node_ids: list,
        eff_shape: str, font, g_scale: float, sc: float
    ) -> dict:
        """Internal helper to compute node geometries."""
        node_geoms = {}
        base_r = max(4.0, float(self.node_radius * sc))
        show_lbls = self.show_node_labels
        for nid in node_ids:
            px, py = self.coords_to_px_float(*self.nodes[nid], camera, surface=surface)
            text = str(nid)
            b = skia.Rect()
            font.skia_font.measureText(text, bounds=b)
            tw, th = float(b.width()), float(b.height())
            if eff_shape in ("pill", "rounded_rect", "box"):
                px_pad = float(self.node_pad_x) * sc if self.node_pad_x is not None else max(20.0, 26.0 * sc * g_scale)
                py_pad = float(self.node_pad_y) * sc if self.node_pad_y is not None else max(12.0, 16.0 * sc * g_scale)
                nw = max(base_r * 2.8, tw + px_pad)
                nh = max(base_r * 1.8, th + py_pad)
                nr = (nh / 2.0) if eff_shape == "pill" else max(4.0, 8.0 * sc)
                rect = skia.Rect(float(px - nw / 2.0), float(py - nh / 2.0), float(px + nw / 2.0), float(py + nh / 2.0))
                shape_kind = eff_shape
            else:
                nr = max(base_r, (tw / 2.0) + max(8.0, 11.0 * sc * g_scale)) if (self.auto_size_nodes and show_lbls) else base_r
                nw = nh = nr * 2.0
                rect = skia.Rect(float(px - nr), float(py - nr), float(px + nr), float(py + nr))
                shape_kind = "circle"
            node_geoms[nid] = {
                "cx": float(px), "cy": float(py), "w": float(nw), "h": float(nh), "r": float(nr),
                "rect": rect, "shape": shape_kind, "text": text, "tb": b
            }
        return node_geoms

    def _compute_edge_geometry(self, i: int, u, v, g1: dict, g2: dict, base_stk_half: float, sc: float):
        """Internal helper to compute edge geometry."""
        cdx, cdy = g2["cx"] - g1["cx"], g2["cy"] - g1["cy"]
        c_dist = math.hypot(cdx, cdy)
        if u != v and c_dist < 2.0:
            return None

        curv = float(self.edge_curvatures.get((u, v), self.edge_curvatures.get(i, self.edge_curvature)))
        if u == v:
            loop_spread = max(32.0 * sc, g1["h"] * 1.15 + 22.0 * sc)
            p1 = self._edge_boundary_point(g1, g1["cx"] - loop_spread * 0.55, g1["cy"] - loop_spread, base_stk_half, sc)
            p2 = self._edge_boundary_point(g1, g1["cx"] + loop_spread * 0.55, g1["cy"] - loop_spread, base_stk_half, sc)
            ctrl_x = g1["cx"]
            ctrl_y = g1["cy"] - max(g1["h"] * 0.5 + 42.0 * sc, loop_spread * 1.55)
            curv = 1.0
        elif abs(curv) > 1e-4:
            nx, ny = -cdy / c_dist, cdx / c_dist
            ctrl_x = (g1["cx"] + g2["cx"]) * 0.5 + nx * curv * c_dist
            ctrl_y = (g1["cy"] + g2["cy"]) * 0.5 + ny * curv * c_dist
            p1 = self._edge_boundary_point(g1, ctrl_x, ctrl_y, base_stk_half, sc)
            p2 = self._edge_boundary_point(g2, ctrl_x, ctrl_y, base_stk_half, sc)
        else:
            p1 = self._edge_boundary_point(g1, g2["cx"], g2["cy"], base_stk_half, sc)
            p2 = self._edge_boundary_point(g2, g1["cx"], g1["cy"], base_stk_half, sc)
            ctrl_x, ctrl_y = (p1[0] + p2[0]) * 0.5, (p1[1] + p2[1]) * 0.5

        dx, dy = p2[0] - p1[0], p2[1] - p1[1]
        if math.hypot(dx, dy) < 2.0:
            return None
        is_curved = abs(curv) > 1e-4
        tan_dx, tan_dy = (p2[0] - ctrl_x, p2[1] - ctrl_y) if (is_curved and math.hypot(p2[0] - ctrl_x, p2[1] - ctrl_y) >= 1e-4) else (dx, dy)
        return p1, p2, (ctrl_x, ctrl_y), is_curved, math.atan2(tan_dy, tan_dx)

    @staticmethod
    def _draw_edge_segment(canvas, p1, ctrl_pt, end_pt, edge_frac: float, is_curved: bool, shaft_paint: skia.Paint):
        """Internal helper to draw edge segment."""
        if is_curved:
            q0 = (p1[0] + (ctrl_pt[0] - p1[0]) * edge_frac, p1[1] + (ctrl_pt[1] - p1[1]) * edge_frac)
            q1 = (ctrl_pt[0] + (end_pt[0] - ctrl_pt[0]) * edge_frac, ctrl_pt[1] + (end_pt[1] - ctrl_pt[1]) * edge_frac)
            bt = (q0[0] + (q1[0] - q0[0]) * edge_frac, q0[1] + (q1[1] - q0[1]) * edge_frac)
            epath = skia.Path()
            epath.moveTo(float(p1[0]), float(p1[1]))
            epath.quadTo(float(q0[0]), float(q0[1]), float(bt[0]), float(bt[1]))
            canvas.drawPath(epath, shaft_paint)
        else:
            canvas.drawLine(
                float(p1[0]), float(p1[1]),
                float(p1[0] + (end_pt[0] - p1[0]) * edge_frac),
                float(p1[1] + (end_pt[1] - p1[1]) * edge_frac),
                shaft_paint,
            )

    def _draw_edge_label_badge(
        self, canvas, edge: Tuple, edge_geom: Tuple,
        edge_frac: float, eff_opacity: float, ec, sc: float,
    ) -> None:
        """Internal helper to draw edge label badge."""
        u, v = edge
        p1, p2, ctrl_pt, is_curved = edge_geom
        if (u, v) not in self.edge_labels or edge_frac < 0.70:
            return
        lbl_op = min(1.0, (edge_frac - 0.70) / 0.30) * eff_opacity
        lbl_text = str(self.edge_labels[(u, v)])
        mx, my = self._eval_quad_bezier(0.5, p1, ctrl_pt, p2) if is_curved else ((p1[0] + p2[0]) * 0.5, (p1[1] + p2[1]) * 0.5)
        lbl_f = get_graph_font(max(12, int(round(self.node_label_font_size * 0.7))), sc, self.width, self.height, min_size=11)
        lb = skia.Rect()
        lbl_f.skia_font.measureText(lbl_text, bounds=lb)
        epx = float(self.edge_label_pad_x) * sc if self.edge_label_pad_x is not None else 12.0 * sc
        epy = float(self.edge_label_pad_y) * sc if self.edge_label_pad_y is not None else 8.0 * sc
        bw, bh = lb.width() + epx, lb.height() + epy
        b_rect = skia.Rect(mx - bw / 2.0, my - bh / 2.0, mx + bw / 2.0, my + bh / 2.0)
        b_bw = max(1.5, 1.8 * sc)
        cr_b = float(self.edge_label_corner_radius) * sc if self.edge_label_corner_radius is not None else float(4.0 * sc)
        canvas.drawRoundRect(b_rect, cr_b, cr_b, skia.Paint(Color=skia.ColorSetARGB(int(lbl_op * 240), 12, 18, 28), Style=skia.Paint.kFill_Style, AntiAlias=True))
        canvas.drawRoundRect(
            b_rect.makeInset(b_bw * 0.5, b_bw * 0.5), max(0.0, cr_b - b_bw * 0.5), max(0.0, cr_b - b_bw * 0.5),
            skia.Paint(Color=skia.ColorSetARGB(int(lbl_op * 160), int(ec[0]), int(ec[1]), int(ec[2])), Style=skia.Paint.kStroke_Style, StrokeWidth=b_bw, AntiAlias=True)
        )
        lbl_f.draw_to_canvas(canvas, lbl_text, (mx, my), color=(210, 230, 255), anchor="center", alpha=lbl_op)

    def _draw_directed_edge(
        self, canvas, edge_geom: Tuple, edge_frac: float, edge_style: Tuple,
    ) -> Tuple:
        """Internal helper to draw a directed edge shaft and optional arrowhead."""
        p1, p2, ctrl_pt, is_curved, angle = edge_geom
        ec, shaft_paint, sc, eff_opacity = edge_style
        arr_size = max(10.0, float(self.arrow_size * sc))
        hl, hw, inset = arr_size * 1.35, arr_size * 0.52, arr_size * 1.35 * 0.25
        cos_a, sin_a = math.cos(angle), math.sin(angle)
        shaft_end = (p2[0] - (hl - inset) * cos_a, p2[1] - (hl - inset) * sin_a)
        self._draw_edge_segment(canvas, p1, ctrl_pt, shaft_end, edge_frac, is_curved, shaft_paint)
        if edge_frac >= 0.80:
            arr_op = min(1.0, (edge_frac - 0.80) / 0.20)
            arr_path = skia.Path()
            arr_path.moveTo(float(p2[0]), float(p2[1]))
            arr_path.lineTo(float(p2[0] - hl * cos_a - hw * sin_a), float(p2[1] - hl * sin_a + hw * cos_a))
            arr_path.lineTo(float(shaft_end[0]), float(shaft_end[1]))
            arr_path.lineTo(float(p2[0] - hl * cos_a + hw * sin_a), float(p2[1] - hl * sin_a - hw * cos_a))
            arr_path.close()
            canvas.drawPath(arr_path, skia.Paint(Color=skia.ColorSetARGB(int(round(eff_opacity * arr_op * 245.0)), int(ec[0]), int(ec[1]), int(ec[2])), Style=skia.Paint.kFill_Style, AntiAlias=True))
        return shaft_end

    def _draw_network_edges(
        self, canvas, node_geoms: dict, sc: float, eff_opacity: float,
        graph_prog: float, is_disapp: bool, get_edge_window
    ) -> list:
        """Internal helper to draw network edges."""
        edge_shafts = []
        base_stk_half = max(1.2, float(self.node_stroke_width * sc)) * 0.5
        alpha_edge = int(round(eff_opacity * 230.0))
        if alpha_edge <= 0:
            return edge_shafts
        edge_th = max(2.0, float(self.edge_width * sc))

        for i, (u, v) in enumerate(self.edges):
            if u not in node_geoms or v not in node_geoms:
                continue
            geom_res = self._compute_edge_geometry(i, u, v, node_geoms[u], node_geoms[v], base_stk_half, sc)
            if geom_res is None:
                continue
            p1, p2, ctrl_pt, is_curved, angle = geom_res
            if is_disapp or graph_prog >= 1.0:
                edge_frac = 1.0
            else:
                u_lvl = self._node_levels.get(u, 0)
                e_start, e_end = get_edge_window(u_lvl, self._node_levels.get(v, u_lvl + 1))
                if graph_prog <= e_start:
                    continue
                edge_frac = 1.0 if graph_prog >= e_end else (graph_prog - e_start) / max(1e-5, (e_end - e_start))
            if edge_frac <= 0.0:
                continue

            ec = self.edge_colors.get((u, v), self.edge_colors.get(i, self.edge_color))
            shaft_paint = skia.Paint(
                Color=skia.ColorSetARGB(alpha_edge, int(ec[0]), int(ec[1]), int(ec[2])),
                Style=skia.Paint.kStroke_Style, StrokeWidth=edge_th, StrokeCap=skia.Paint.kRound_Cap, AntiAlias=True
            )
            end_pt = self._draw_directed_edge(canvas, (p1, p2, ctrl_pt, is_curved, angle), edge_frac, (ec, shaft_paint, sc, eff_opacity)) if self.directed_edges else p2
            if not self.directed_edges:
                self._draw_edge_segment(canvas, p1, ctrl_pt, p2, edge_frac, is_curved, shaft_paint)
            if edge_frac >= 1.0:
                edge_shafts.append((p1, end_pt, ctrl_pt if is_curved else None, u, v, ec))
            self._draw_edge_label_badge(canvas, (u, v), (p1, p2, ctrl_pt, is_curved), edge_frac, eff_opacity, ec, sc)
        return edge_shafts

    def _draw_signal_pulses(self, canvas, edge_shafts: list, sc: float, eff_opacity: float):
        """Internal helper to draw signal pulses."""
        if not ((self.show_signals or self.time > 0.0) and edge_shafts and eff_opacity > 0):
            return
        pulse_base = (self.time * self.signal_speed) % 1.0
        glow_r = max(5.0, 7.0 * sc)
        core_r = float(max(2.0, 2.8 * sc))
        bead_core = skia.Paint(Color=skia.ColorSetARGB(int(round(eff_opacity * 255.0)), 255, 255, 255), AntiAlias=True)
        for idx, (sp, ep, cp, u, _, ec) in enumerate(edge_shafts):
            local_prog = (pulse_base + (idx * 0.31) % 1.0) % 1.0
            bx, by = self._eval_quad_bezier(local_prog, sp, cp, ep) if cp is not None else (sp[0] + (ep[0] - sp[0]) * local_prog, sp[1] + (ep[1] - sp[1]) * local_prog)
            scol = self.node_colors.get(u, ec)
            bead_glow = skia.Paint(
                Color=skia.ColorSetARGB(int(round(eff_opacity * 160.0)), int(scol[0]), int(scol[1]), int(scol[2])),
                AntiAlias=True, MaskFilter=skia.MaskFilter.MakeBlur(skia.kNormal_BlurStyle, 5.0 * sc)
            )
            canvas.drawCircle(float(bx), float(by), float(glow_r), bead_glow)
            canvas.drawCircle(float(bx), float(by), core_r, bead_core)

    def _resolve_node_progress(
        self, nid, idx: int, visible_nodes: int, graph_prog: float, is_disapp: bool, get_node_window
    ) -> float:
        """Internal helper to resolve node progress."""
        if is_disapp or graph_prog >= 1.0:
            return 1.0
        if self.is_progression:
            return 1.0 if idx < visible_nodes else 0.0
        n_start, n_end = get_node_window(self._node_levels.get(nid, 0))
        if graph_prog <= n_start:
            return 0.0
        if graph_prog >= n_end:
            return 1.0
        return 1.0 - (1.0 - (graph_prog - n_start) / max(1e-5, (n_end - n_start))) ** 2

    def _draw_node_chrome(
        self, canvas, cx: float, cy: float, geom: dict, s: float,
        nc: Tuple, sc: float, eff_opacity: float,
    ) -> Tuple[float, Tuple]:
        """Internal helper to draw node chrome."""
        r_c, g_c, b_c = int(nc[0]), int(nc[1]), int(nc[2])
        cur_r = max(1.0, geom["r"] * s)
        cur_rect = None if geom["shape"] == "circle" else skia.Rect(
            float(cx - max(2.0, geom["w"] * s) / 2.0), float(cy - max(2.0, geom["h"] * s) / 2.0),
            float(cx + max(2.0, geom["w"] * s) / 2.0), float(cy + max(2.0, geom["h"] * s) / 2.0)
        )
        glow_alpha = int(round(eff_opacity * 75.0 * min(1.0, s * 1.2)))
        if self.glowing_nodes and eff_opacity > 0 and glow_alpha > 0:
            glow_paint = skia.Paint(
                Color=skia.ColorSetARGB(glow_alpha, r_c, g_c, b_c),
                AntiAlias=True, MaskFilter=skia.MaskFilter.MakeBlur(skia.kNormal_BlurStyle, max(4.0, 12.0 * sc * s))
            )
            if geom["shape"] == "circle":
                canvas.drawCircle(float(cx), float(cy), float(cur_r + 4.0 * sc * s), glow_paint)
            else:
                g_rect = skia.Rect(cur_rect.left() - 4 * sc * s, cur_rect.top() - 4 * sc * s, cur_rect.right() + 4 * sc * s, cur_rect.bottom() + 4 * sc * s)
                canvas.drawRoundRect(g_rect, float(cur_r + 4 * sc * s), float(cur_r + 4 * sc * s), glow_paint)

        stk_w = max(1.2, float(self.node_stroke_width * sc * min(1.0, s * 1.1)))
        stk_col = self.node_stroke_color or nc
        alpha_s = eff_opacity * min(1.0, s * 1.2)
        stroke_paint = skia.Paint(
            Color=skia.ColorSetARGB(int(round(alpha_s * 255.0)), int(stk_col[0]), int(stk_col[1]), int(stk_col[2])),
            Style=skia.Paint.kStroke_Style, StrokeWidth=stk_w, AntiAlias=True
        )
        if self.node_style == "glass" or self.node_fill_color is not None:
            fill_c = self.node_fill_color or (16, 24, 40)
            fill_paint = skia.Paint(Color=skia.ColorSetARGB(int(round(alpha_s * 240.0)), int(fill_c[0]), int(fill_c[1]), int(fill_c[2])), Style=skia.Paint.kFill_Style, AntiAlias=True)
            text_col = self.node_label_color
        elif self.node_style == "solid":
            fill_paint = skia.Paint(Color=skia.ColorSetARGB(int(round(alpha_s * 255.0)), r_c, g_c, b_c), Style=skia.Paint.kFill_Style, AntiAlias=True)
            text_col = (10, 16, 26) if (0.299 * r_c + 0.587 * g_c + 0.114 * b_c) > 130 else (245, 250, 255)
        else:
            fill_paint, text_col = None, self.node_label_color

        if geom["shape"] == "circle":
            if fill_paint:
                canvas.drawCircle(float(cx), float(cy), float(cur_r), fill_paint)
            canvas.drawCircle(float(cx), float(cy), float(cur_r), stroke_paint)
        else:
            if fill_paint:
                canvas.drawRoundRect(cur_rect, float(cur_r), float(cur_r), fill_paint)
            stroke_r = max(0.0, float(cur_r) - stk_w * 0.5)
            canvas.drawRoundRect(cur_rect.makeInset(stk_w * 0.5, stk_w * 0.5), stroke_r, stroke_r, stroke_paint)
        return text_col

    def _draw_single_network_node(
        self, canvas, node_item: Tuple, geom: dict,
        font, render_state: Tuple[float, float, float, bool],
    ) -> None:
        """Internal helper to draw single network node."""
        nid, idx, n_nodes = node_item
        s, sc, eff_opacity, show_lbls = render_state
        cx, cy = geom["cx"], geom["cy"]
        if nid in self.node_colors:
            nc = self.node_colors[nid]
        elif isinstance(self.node_color, list):
            nc = gradient_multicolor(idx / max(1, n_nodes - 1), self.node_color)
        else:
            nc = self.node_color
        text_col = self._draw_node_chrome(canvas, cx, cy, geom, s, nc, sc, eff_opacity)
        if show_lbls and eff_opacity > 0 and s >= 0.55:
            text_fade = min(1.0, (s - 0.55) / 0.45)
            tb = geom["tb"]
            tx, ty = cx - (tb.left() + tb.right()) / 2.0, cy - (tb.top() + tb.bottom()) / 2.0
            canvas.drawString(geom["text"], float(tx), float(ty + max(1.0, 1.2 * sc)), font.skia_font, skia.Paint(Color=skia.ColorSetARGB(int(round(eff_opacity * text_fade * 160.0)), 8, 12, 20), AntiAlias=True))
            canvas.drawString(geom["text"], float(tx), float(ty), font.skia_font, skia.Paint(Color=skia.ColorSetARGB(int(round(eff_opacity * text_fade * 255.0)), int(text_col[0]), int(text_col[1]), int(text_col[2])), AntiAlias=True))

    def _draw_network_nodes(
        self, canvas, node_ids: list, node_geoms: dict, visible_nodes: int, font,
        anim: Tuple[float, float, float, bool], get_node_window,
    ) -> None:
        """Internal helper to draw network nodes."""
        sc, eff_opacity, graph_prog, is_disapp = anim
        n_nodes = len(node_ids)
        show_lbls = self.show_node_labels
        for i, nid in enumerate(node_ids):
            s = self._resolve_node_progress(nid, i, visible_nodes, graph_prog, is_disapp, get_node_window)
            if s > 0.0:
                self._draw_single_network_node(canvas, (nid, i, n_nodes), node_geoms[nid], font, (s, sc, eff_opacity, show_lbls))

    @staticmethod
    def _compute_node_window(lvl: int, max_lvl: int) -> Tuple[float, float]:
        """Internal helper to compute node window."""
        if max_lvl == 0:
            return 0.0, 1.0
        w_node, w_edge = 1.0, 1.8
        total_weight = (max_lvl + 1) * w_node + max_lvl * w_edge
        w_before = lvl * (w_node + w_edge)
        return w_before / total_weight, (w_before + w_node) / total_weight

    @staticmethod
    def _compute_edge_window(u_lvl: int, v_lvl: int, max_lvl: int) -> Tuple[float, float]:
        """Internal helper to compute edge window."""
        if max_lvl == 0:
            return 0.0, 1.0
        w_node, w_edge = 1.0, 1.8
        total_weight = (max_lvl + 1) * w_node + max_lvl * w_edge
        w_before = u_lvl * (w_node + w_edge)
        t_start = (w_before + w_node) / total_weight
        t_end = ((v_lvl * (w_node + w_edge)) if v_lvl > u_lvl else ((u_lvl + 1) * (w_node + w_edge))) / total_weight
        return t_start, t_end

    def draw(self, surface: Surface, camera=None):
        """Renders network nodes, edges, and labels onto ``surface``."""
        if not self.visible or self.opacity <= 0:
            return
        self._sync_auto_progress(surface)
        super().draw(surface, camera)
        graph_prog = self._get_graph_prog()
        if graph_prog <= 0.0:
            return

        _, _, sc = self.resolve_screen_transform(surface, camera)
        is_disapp = self._is_disappearing
        node_ids = list(self.nodes.keys())
        n_nodes = len(node_ids)
        visible_nodes = n_nodes if is_disapp else math.ceil(n_nodes * graph_prog)
        g_scale = compute_graph_scale(self.width, self.height)
        eff_opacity = (self.opacity / 255.0) * (graph_prog if is_disapp else 1.0)

        if not hasattr(self, '_node_levels') or not self._node_levels or set(self._node_levels.keys()) != set(self.nodes.keys()):
            self._compute_hierarchy()

        max_lvl = self._max_level
        get_node_window = lambda lvl: self._compute_node_window(lvl, max_lvl)
        get_edge_window = lambda u_lvl, v_lvl: self._compute_edge_window(u_lvl, v_lvl, max_lvl)

        eff_shape = self.node_shape
        if eff_shape == "auto":
            has_long_labels = any(len(str(nid)) > 2 for nid in node_ids)
            eff_shape = "pill" if (self.show_node_labels and has_long_labels) else "circle"

        font = get_graph_font(self.node_label_font_size, sc, self.width, self.height, name=FONT_TITLE, min_size=14)
        node_geoms = self._compute_node_geometries(surface, camera, node_ids, eff_shape, font, g_scale, sc)
        self._last_node_geoms = node_geoms
        self._last_draw_sc = sc
        edge_shafts = self._draw_network_edges(surface.canvas, node_geoms, sc, eff_opacity, graph_prog, is_disapp, get_edge_window)
        self._draw_signal_pulses(surface.canvas, edge_shafts, sc, eff_opacity)
        self._draw_network_nodes(surface.canvas, node_ids, node_geoms, visible_nodes, font, (sc, eff_opacity, graph_prog, is_disapp), get_node_window)
        if self.evidence_links or self.node_pins:
            self._draw_investigative_annotations(surface, node_geoms, sc, eff_opacity, graph_prog)

    def _resolve_node_geoms(self, surface: Optional[Surface] = None, camera=None) -> Dict[Any, dict]:
        """Returns cached or freshly computed node geometries in screen pixel space."""
        if surface is None:
            return self._last_node_geoms
        node_ids = list(self.nodes.keys())
        _, _, sc = self.resolve_screen_transform(surface, camera)
        g_scale = compute_graph_scale(self.width, self.height)
        eff_shape = self.node_shape
        if eff_shape == "auto":
            has_long_labels = any(len(str(nid)) > 2 for nid in node_ids)
            eff_shape = "pill" if (self.show_node_labels and has_long_labels) else "circle"
        font = get_graph_font(self.node_label_font_size, sc, self.width, self.height, name=FONT_TITLE, min_size=14)
        return self._compute_node_geometries(surface, camera, node_ids, eff_shape, font, g_scale, sc)

    def get_node_screen_pos(self, node_id: Any, surface: Optional[Surface] = None, camera=None) -> Optional[Tuple[float, float]]:
        """Returns screen pixel center ``(cx, cy)`` for ``node_id``, or ``None`` if absent."""
        geoms = self._resolve_node_geoms(surface, camera)
        geom = geoms.get(node_id)
        if geom is not None:
            return (float(geom["cx"]), float(geom["cy"]))
        if surface is not None and node_id in self.nodes:
            px, py = self.coords_to_px_float(*self.nodes[node_id], camera, surface=surface)
            return (float(px), float(py))
        return None

    def get_node_screen_rect(self, node_id: Any, surface: Optional[Surface] = None, camera=None) -> Optional[Tuple[float, float, float, float]]:
        """Returns screen pixel bounding box ``(x, y, w, h)`` for ``node_id``."""
        geom = self._resolve_node_geoms(surface, camera).get(node_id)
        if geom is None:
            return None
        r = geom["rect"]
        return (float(r.left()), float(r.top()), float(r.width()), float(r.height()))

    def pin_node(
        self,
        node_id: Any,
        label: Optional[str] = None,
        *,
        pin_color: Any = "ruby",
        offset: Tuple[float, float] = (0.0, -14.0),
        callout_offset: Tuple[float, float] = (120.0, -72.0),
        tape: bool = False,
        string_color: Any = "red",
        pin_radius: float = 7.0,
        progress: float = 1.0,
        subtitle: Optional[str] = None,
    ) -> "NetworkTree":
        """Pins a pushpin and optional forensic note callout directly onto ``node_id``."""
        self.node_pins[node_id] = {
            "label": label,
            "subtitle": subtitle,
            "pin_color": pin_color,
            "offset": (float(offset[0]), float(offset[1])),
            "callout_offset": (float(callout_offset[0]), float(callout_offset[1])),
            "tape": bool(tape),
            "string_color": string_color,
            "pin_radius": float(pin_radius),
            "progress": max(0.0, min(1.0, float(progress))),
        }
        return self

    def unpin_node(self, node_id: Any) -> "NetworkTree":
        """Removes any pinned annotation attached to ``node_id``."""
        self.node_pins.pop(node_id, None)
        return self

    def clear_pins(self) -> "NetworkTree":
        """Removes all pinned node annotations and detective evidence yarn links."""
        self.node_pins.clear()
        self.evidence_links.clear()
        return self

    def connect_evidence(
        self,
        node_a: Any,
        node_b: Any,
        color: Any = "red",
        slack: float = 18.0,
        width: float = 2.5,
        progress: float = 1.0,
        knot: bool = True,
    ) -> "NetworkTree":
        """Links two network nodes with a catenary detective evidence yarn string."""
        self.evidence_links.append((node_a, node_b, {
            "color": color,
            "slack": float(slack),
            "width": float(width),
            "progress": max(0.0, min(1.0, float(progress))),
            "knot": bool(knot),
        }))
        return self

    def draw_node_loupe(
        self,
        surface: Surface,
        node_id: Any,
        camera=None,
        center: Optional[Tuple[float, float]] = None,
        radius: float = 90.0,
        zoom: float = 2.4,
        **loupe_opts: Any,
    ) -> Optional[Tuple[float, float]]:
        """Zooms a forensic magnifying loupe directly onto network node ``node_id``."""
        pos = self.get_node_screen_pos(node_id, surface=surface, camera=camera)
        if pos is None:
            return None
        loupe_opts.setdefault("label", str(node_id))
        src = loupe_opts.pop("source", surface)
        surface.draw_magnifying_loupe(
            source_pos=pos, center=center, radius=radius, zoom=zoom, source=src, **loupe_opts,
        )
        return pos

    def _draw_investigative_annotations(
        self,
        surface: Surface,
        node_geoms: dict,
        sc: float,
        eff_opacity: float,
        graph_prog: float,
    ) -> None:
        """Draws detective yarn links, 3D pushpins, masking tape, and note tags onto nodes."""
        if eff_opacity <= 0.01 or graph_prog < 0.15:
            return
        canvas = surface.canvas
        fade = min(1.0, (graph_prog - 0.15) / 0.25) * eff_opacity

        for u, v, cfg in self.evidence_links:
            if u not in node_geoms or v not in node_geoms:
                continue
            gu, gv = node_geoms[u], node_geoms[v]
            draw_evidence_string(
                canvas,
                (gu["cx"], gu["cy"]),
                (gv["cx"], gv["cy"]),
                progress=cfg["progress"],
                slack=cfg["slack"] * sc,
                color=cfg["color"],
                width=cfg["width"] * sc,
                knot=cfg["knot"],
                alpha=fade,
            )

        lbl_font = get_graph_font(max(13, int(round(self.node_label_font_size * 0.72))), sc, self.width, self.height, name=FONT_TITLE, min_size=12)
        sub_font = get_graph_font(max(11, int(round(self.node_label_font_size * 0.58))), sc, self.width, self.height, min_size=10)
        for nid, cfg in self.node_pins.items():
            geom = node_geoms.get(nid)
            if geom is None:
                continue
            p_prog = cfg["progress"]
            if p_prog <= 0.01:
                continue
            px = geom["cx"] + cfg["offset"][0] * sc
            py = geom["cy"] + cfg["offset"][1] * sc
            if cfg["tape"]:
                tw, th = max(34.0, geom["w"] * 0.65), max(12.0, 14.0 * sc)
                draw_masking_tape(canvas, (px - tw * 0.5, py - th * 0.5, tw, th), angle_deg=-8.0, alpha=0.82 * fade)

            lbl = cfg["label"]
            if lbl:
                cx_card = px + cfg["callout_offset"][0] * sc
                cy_card = py + cfg["callout_offset"][1] * sc
                draw_evidence_string(
                    canvas, (px, py), (cx_card, cy_card),
                    progress=p_prog, slack=6.0 * sc, color=cfg["string_color"],
                    width=1.8 * sc, knot=False, alpha=fade,
                )
                sub = cfg["subtitle"]
                mw = lbl_font.measure(str(lbl))[0]
                if sub:
                    mw = max(mw, sub_font.measure(str(sub))[0])
                pad_x, pad_y = 12.0 * sc, 7.0 * sc
                cw, ch = mw + pad_x * 2.0, float(lbl_font.get_height()) + (float(sub_font.get_height()) + 4.0 * sc if sub else 0.0) + pad_y * 2.0
                card_r = skia.Rect(cx_card - cw * 0.5, cy_card - ch * 0.5, cx_card + cw * 0.5, cy_card + ch * 0.5)
                if p_prog > 0.35:
                    card_a = fade * min(1.0, (p_prog - 0.35) / 0.45)
                    rad = 5.0 * sc
                    canvas.drawRoundRect(card_r, rad, rad, skia.Paint(Color=skia.ColorSetARGB(int(228 * card_a), 248, 245, 236), AntiAlias=True))
                    canvas.drawRoundRect(
                        card_r, rad, rad,
                        skia.Paint(Color=skia.ColorSetARGB(int(180 * card_a), 190, 175, 145), Style=skia.Paint.kStroke_Style, StrokeWidth=max(1.0, 1.4 * sc), AntiAlias=True),
                    )
                    lbl_font.draw_to_canvas(canvas, str(lbl), pos=(card_r.left() + pad_x, card_r.top() + pad_y), color=(22, 28, 40), alpha=card_a)
                    if sub:
                        sub_font.draw_to_canvas(canvas, str(sub), pos=(card_r.left() + pad_x, card_r.top() + pad_y + float(lbl_font.get_height()) + 4.0 * sc), color=(90, 60, 45), alpha=0.9 * card_a)
                    draw_pushpin(canvas, (cx_card, card_r.top() + 3.0 * sc), color=cfg["pin_color"], radius=max(4.5, cfg["pin_radius"] * 0.78) * sc, alpha=card_a)

            draw_pushpin(canvas, (px, py), color=cfg["pin_color"], radius=cfg["pin_radius"] * sc, alpha=fade)


__all__ = ["NetworkTree"]
