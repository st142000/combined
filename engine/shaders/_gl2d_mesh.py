"""Polygon triangulation and stroke/area mesh builders for GL2D MSAA rendering."""

import math
from typing import List, Optional, Tuple, Union
import numpy as np

__all__ = [
    "build_area_fill_triangles",
    "build_stroke_triangles",
    "compute_ribbon_point_colors",
    "triangulate_polygon_vertices",
]


def _tri_is_convex(p0: Tuple[float, float], p1: Tuple[float, float], p2: Tuple[float, float]) -> bool:
    """Return True if vertex ``p1`` forms a convex CCW turn."""
    return (p1[0] - p0[0]) * (p2[1] - p1[1]) - (p1[1] - p0[1]) * (p2[0] - p1[0]) > 1e-7


def _pt_in_tri(
    p: Tuple[float, float],
    a: Tuple[float, float],
    b: Tuple[float, float],
    c: Tuple[float, float],
) -> bool:
    """Return True if point ``p`` lies inside or on triangle ``(a, b, c)``."""
    cp1 = (b[0] - a[0]) * (p[1] - a[1]) - (b[1] - a[1]) * (p[0] - a[0])
    cp2 = (c[0] - b[0]) * (p[1] - b[1]) - (c[1] - b[1]) * (p[0] - b[0])
    cp3 = (a[0] - c[0]) * (p[1] - c[1]) - (a[1] - c[1]) * (p[0] - c[0])
    return (cp1 >= -1e-7) and (cp2 >= -1e-7) and (cp3 >= -1e-7)


def _clip_next_ear(
    pts: List[Tuple[float, float]],
    indices: List[int],
    color: Tuple[float, float, float, float],
    tris: list,
) -> bool:
    """Clip one valid ear triangle from ``indices`` and append vertices to ``tris``."""
    m = len(indices)
    for i in range(m):
        i_prev, i_curr, i_next = indices[(i - 1) % m], indices[i], indices[(i + 1) % m]
        p_prev, p_curr, p_next = pts[i_prev], pts[i_curr], pts[i_next]
        if not _tri_is_convex(p_prev, p_curr, p_next):
            continue
        adj = ((i - 1) % m, i, (i + 1) % m)
        if any(j not in adj and _pt_in_tri(pts[indices[j]], p_prev, p_curr, p_next) for j in range(m)):
            continue
        tris.extend([[p_prev[0], p_prev[1], *color], [p_curr[0], p_curr[1], *color], [p_next[0], p_next[1], *color]])
        indices.pop(i)
        return True
    return False


def triangulate_polygon_vertices(
    pts: List[Tuple[float, float]],
    color: Tuple[float, float, float, float],
) -> np.ndarray:
    """Triangulates a simple 2D polygon using ear-clipping into ``[x, y, r, g, b, a]`` rows."""
    n = len(pts)
    if n < 3:
        return np.zeros((0, 6), dtype=np.float32)
    if n == 3:
        return np.array([[pts[i][0], pts[i][1], *color] for i in range(3)], dtype=np.float32)

    area = sum(pts[i][0] * pts[(i + 1) % n][1] - pts[(i + 1) % n][0] * pts[i][1] for i in range(n))
    if abs(area) < 1e-6:
        return np.zeros((0, 6), dtype=np.float32)

    indices = list(range(n))
    if area < 0:
        indices.reverse()

    tris: list = []
    iter_c = 0
    max_iters = len(indices) * 3
    while len(indices) > 3 and iter_c < max_iters:
        iter_c += 1
        if not _clip_next_ear(pts, indices, color, tris):
            p0, p1, p2 = pts[indices[0]], pts[indices[1]], pts[indices[2]]
            tris.extend([[p0[0], p0[1], *color], [p1[0], p1[1], *color], [p2[0], p2[1], *color]])
            indices.pop(1)

    if len(indices) == 3:
        tris.extend([[pts[idx][0], pts[idx][1], *color] for idx in indices])

    return np.array(tris, dtype=np.float32)


def _dedupe_stroke_points(
    pts: List[Tuple[float, float]],
    colors: Optional[List[Tuple[float, float, float, float]]],
    closed: bool,
) -> Tuple[List[Tuple[float, float]], Optional[List[Tuple[float, float, float, float]]]]:
    """Filters consecutive near-duplicate vertices to prevent degenerate normals."""
    n_raw = len(pts)
    clean_pts: List[Tuple[float, float]] = []
    clean_colors: Optional[List[Tuple[float, float, float, float]]] = [] if colors is not None else None
    for i in range(n_raw):
        p_next = pts[(i + 1) % n_raw] if closed else (pts[i + 1] if i + 1 < n_raw else None)
        keep = p_next is None or math.hypot(p_next[0] - pts[i][0], p_next[1] - pts[i][1]) > 1e-4
        if keep:
            clean_pts.append(pts[i])
            if clean_colors is not None and colors is not None:
                clean_colors.append(colors[i])
    return clean_pts, clean_colors


def _compute_stroke_normals(pts: List[Tuple[float, float]], closed: bool) -> List[Tuple[float, float]]:
    """Computes unit left-hand normals per polyline segment."""
    n = len(pts)
    num_segs = n if closed else (n - 1)
    normals: List[Tuple[float, float]] = []
    for i in range(num_segs):
        dx = pts[(i + 1) % n][0] - pts[i][0]
        dy = pts[(i + 1) % n][1] - pts[i][1]
        seg_len = math.hypot(dx, dy)
        normals.append((0.0, 0.0) if seg_len == 0 else (-dy / seg_len, dx / seg_len))
    if not closed:
        normals.append(normals[-1])
    return normals


def _append_round_join(
    tris: list,
    p_jx: float,
    p_jy: float,
    half_w: float,
    col: Tuple[float, float, float, float],
) -> None:
    """Appends a full 16-segment circular cap at joint ``(p_jx, p_jy)``."""
    steps = 16
    for s_step in range(steps):
        a1 = 2.0 * math.pi * s_step / steps
        a2 = 2.0 * math.pi * (s_step + 1) / steps
        c1x, c1y = p_jx + math.cos(a1) * half_w, p_jy + math.sin(a1) * half_w
        c2x, c2y = p_jx + math.cos(a2) * half_w, p_jy + math.sin(a2) * half_w
        tris.extend([[p_jx, p_jy, *col], [c1x, c1y, *col], [c2x, c2y, *col]])


def _append_miter_or_bevel_join(
    tris: list,
    joint: Tuple[float, float],
    seg_edge: Tuple[float, float, float, float],
    norms: Tuple[float, float, float, float],
    geom: Tuple[float, float, str, float],
    col: Tuple[float, float, float, float],
) -> None:
    """Appends mitered or beveled corner triangles for one stroke joint."""
    p_jx, p_jy = joint
    o2x, o2y, i2x, i2y = seg_edge
    nx, ny, nnx, nny = norms
    half_w, dot, join_style, miter_limit = geom
    cross = nx * nny - ny * nnx
    denom = 1.0 + dot
    mx, my = ((nx + nnx) / denom, (ny + nny) / denom) if denom > 1e-4 else (0.0, 0.0)
    m_len = math.hypot(mx, my) if denom > 1e-4 else (miter_limit + 1.0)
    sign = 1.0 if cross < 0.0 else -1.0
    edge_x, edge_y = (o2x, o2y) if cross < 0.0 else (i2x, i2y)
    next_x = p_jx + sign * nnx * half_w
    next_y = p_jy + sign * nny * half_w

    if join_style == "miter" and m_len <= miter_limit:
        pm_x = p_jx + sign * mx * half_w
        pm_y = p_jy + sign * my * half_w
        tris.extend([
            [p_jx, p_jy, *col], [edge_x, edge_y, *col], [pm_x, pm_y, *col],
            [p_jx, p_jy, *col], [pm_x, pm_y, *col], [next_x, next_y, *col],
        ])
    else:
        tris.extend([[p_jx, p_jy, *col], [edge_x, edge_y, *col], [next_x, next_y, *col]])


def _append_stroke_join(
    tris: list,
    joint: Tuple[float, float],
    seg_edge: Tuple[float, float, float, float],
    norms: Tuple[float, float, float, float],
    geom: Tuple[float, float, str, float],
    col: Tuple[float, float, float, float],
) -> None:
    """Emits the configured corner join between consecutive stroke segments."""
    nx, ny, nnx, nny = norms
    if (nx == 0.0 and ny == 0.0) or (nnx == 0.0 and nny == 0.0):
        return
    dot = nx * nnx + ny * nny
    if dot > 0.999999 or abs(nx * nny - ny * nnx) < 1e-6:
        return
    half_w, _, join_style, miter_limit = geom
    if join_style == "round":
        _append_round_join(tris, joint[0], joint[1], half_w, col)
    else:
        _append_miter_or_bevel_join(tris, joint, seg_edge, norms, (half_w, dot, join_style, miter_limit), col)


def build_stroke_triangles(
    pts: List[Tuple[float, float]],
    width: float,
    color: Optional[Tuple[float, float, float, float]] = None,
    closed: bool = True,
    colors: Optional[List[Tuple[float, float, float, float]]] = None,
    join_style: str = "miter",
    miter_limit: float = 14.0,
) -> np.ndarray:
    """Generates continuous stroke ribbon triangles with configurable corner join style."""
    if len(pts) < 2:
        return np.zeros((0, 6), dtype=np.float32)

    clean_pts, clean_colors = _dedupe_stroke_points(pts, colors, closed)
    n = len(clean_pts)
    if n < 2:
        return np.zeros((0, 6), dtype=np.float32)

    half_w = width * 0.5
    normals = _compute_stroke_normals(clean_pts, closed)
    num_segs = n if closed else (n - 1)
    default_col = (1.0, 1.0, 1.0, 1.0) if color is None else color
    tris: list = []

    for i in range(num_segs):
        p1, p2 = clean_pts[i], clean_pts[(i + 1) % n]
        nx, ny = normals[i]
        c1 = clean_colors[i] if clean_colors is not None else default_col
        c2 = clean_colors[(i + 1) % n] if clean_colors is not None else default_col
        hnx, hny = nx * half_w, ny * half_w
        o1x, o1y, i1x, i1y = p1[0] + hnx, p1[1] + hny, p1[0] - hnx, p1[1] - hny
        o2x, o2y, i2x, i2y = p2[0] + hnx, p2[1] + hny, p2[0] - hnx, p2[1] - hny

        tris.extend([
            [o1x, o1y, *c1], [i1x, i1y, *c1], [o2x, o2y, *c2],
            [i1x, i1y, *c1], [i2x, i2y, *c2], [o2x, o2y, *c2],
        ])
        if closed or i < num_segs - 1:
            nnx, nny = normals[(i + 1) % len(normals)]
            _append_stroke_join(
                tris, (p2[0], p2[1]), (o2x, o2y, i2x, i2y), (nx, ny, nnx, nny),
                (half_w, 0.0, join_style, miter_limit), c2,
            )

    return np.array(tris, dtype=np.float32)


def compute_ribbon_point_colors(
    n_pts: int,
    color: Optional[Tuple[int, int, int]],
    palette: Optional[List[Tuple[int, int, int]]],
    alpha: float,
    point_colors: Optional[List[Tuple[float, float, float, float]]],
) -> List[Tuple[float, float, float, float]]:
    """Builds normalized per-vertex RGBA colors for a multi-point curve ribbon."""
    alpha_clamped = max(0.0, min(1.0, float(alpha)))
    if point_colors is not None and len(point_colors) == n_pts:
        return point_colors
    if palette and len(palette) >= 2:
        segs = len(palette) - 1
        result = []
        for i in range(n_pts):
            scaled = (i / max(1, n_pts - 1)) * segs
            idx = min(int(scaled), segs - 1)
            f = scaled - idx
            c1, c2 = palette[idx], palette[idx + 1]
            result.append((
                (c1[0] + (c2[0] - c1[0]) * f) / 255.0,
                (c1[1] + (c2[1] - c1[1]) * f) / 255.0,
                (c1[2] + (c2[2] - c1[2]) * f) / 255.0,
                alpha_clamped,
            ))
        return result
    base_col = (color or (255, 255, 255))[:3]
    return [tuple(v / 255.0 for v in base_col) + (alpha_clamped,)] * n_pts


def _interp_vertical_color(
    y_val: float,
    min_y: float,
    span_y: float,
    colors_list: List[Tuple[int, int, int]],
    alpha_clamped: float,
) -> Tuple[float, float, float, float]:
    """Evaluates normalized vertical gradient color at coordinate ``y_val``."""
    t = max(0.0, min(1.0, (y_val - min_y) / span_y))
    n_c = len(colors_list)
    if n_c <= 1:
        fc = colors_list[0]
        return (fc[0] / 255.0, fc[1] / 255.0, fc[2] / 255.0, alpha_clamped)
    scaled = t * (n_c - 1)
    idx = min(int(scaled), n_c - 2)
    f = scaled - idx
    c1, c2 = colors_list[idx], colors_list[idx + 1]
    return (
        (c1[0] + (c2[0] - c1[0]) * f) / 255.0,
        (c1[1] + (c2[1] - c1[1]) * f) / 255.0,
        (c1[2] + (c2[2] - c1[2]) * f) / 255.0,
        alpha_clamped,
    )


def build_area_fill_triangles(
    curve_points: List[Tuple[float, float]],
    baseline_y: float,
    fill_colors: Union[Tuple[int, int, int], List[Tuple[int, int, int]]],
    fill_alpha: float,
    hw: float,
    hh: float,
) -> np.ndarray:
    """Triangulates the shaded area between a polyline and ``baseline_y``."""
    alpha_clamped = max(0.0, min(1.0, float(fill_alpha)))
    all_y = [p[1] for p in curve_points] + [baseline_y]
    min_y, span_y = min(all_y), max(1.0, max(all_y) - min(all_y))
    colors_list = fill_colors if isinstance(fill_colors, list) else [fill_colors]
    base_col = _interp_vertical_color(baseline_y, min_y, span_y, colors_list, alpha_clamped)
    by_c = baseline_y - hh

    tris: list = []
    for i in range(len(curve_points) - 1):
        p1, p2 = curve_points[i], curve_points[i + 1]
        x1_c, y1_c = p1[0] - hw, p1[1] - hh
        x2_c, y2_c = p2[0] - hw, p2[1] - hh
        d1, d2 = p1[1] - baseline_y, p2[1] - baseline_y
        c1 = _interp_vertical_color(p1[1], min_y, span_y, colors_list, alpha_clamped)
        c2 = _interp_vertical_color(p2[1], min_y, span_y, colors_list, alpha_clamped)
        if d1 * d2 < -1e-4:
            frac = abs(d1) / max(1e-6, abs(d1) + abs(d2))
            xc_c = (p1[0] + frac * (p2[0] - p1[0])) - hw
            tris.extend([
                [x1_c, y1_c, *c1], [x1_c, by_c, *base_col], [xc_c, by_c, *base_col],
                [xc_c, by_c, *base_col], [x2_c, by_c, *base_col], [x2_c, y2_c, *c2],
            ])
        else:
            tris.extend([
                [x1_c, y1_c, *c1], [x1_c, by_c, *base_col], [x2_c, y2_c, *c2],
                [x2_c, y2_c, *c2], [x1_c, by_c, *base_col], [x2_c, by_c, *base_col],
            ])

    return np.array(tris, dtype=np.float32) if tris else np.zeros((0, 6), dtype=np.float32)
