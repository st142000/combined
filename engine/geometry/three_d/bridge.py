"""2D-to-3D Pedagogical Bridge: solids of revolution, extruded 2D profiles, and camera lifts."""

import math
from typing import Any, Callable, List, Optional, Sequence, Tuple

import numpy as np

from .gl_camera import GL3DCamera
from engine.nodes import Animation
from engine.utils.easing import Easing
from ._helpers import _ensure_outward_faces
from .base import _Shape3DBase

__all__ = [
    "ExtrudedShape3D",
    "SolidOfRevolution3D",
    "SurfaceOfRevolution3D",
    "TransitionCamera2Dto3D",
    "match_2d_camera",
]


def match_2d_camera(
    width: int = 1920,
    height: int = 1080,
    fov: float = 50.0,
    logical_height: float = 1080.0,
    center: Tuple[float, float] = (0.0, 0.0),
    near: float = 10.0,
    far: float = 8000.0,
) -> GL3DCamera:
    """Builds a ``GL3DCamera`` facing +XY at ``z=0`` matching 2D logical pixel scale 1:1."""
    eff_fov = max(5.0, min(165.0, float(fov)))
    dist = (float(logical_height) * 0.5) / max(1e-5, math.tan(math.radians(eff_fov) * 0.5))
    cx, cy = float(center[0]), -float(center[1])
    return GL3DCamera(
        pos=(cx, cy, dist),
        look_at=(cx, cy, 0.0),
        up=(0.0, 1.0, 0.0),
        fov=eff_fov,
        near=near,
        far=max(far, dist * 4.0),
    )


class TransitionCamera2Dto3D(Animation):
    """Smoothly lifts a 2D pixel-aligned front view into an orbiting 3D perspective pose."""

    def __init__(
        self,
        camera: Any,
        yaw_deg: float = -34.0,
        pitch_deg: float = 24.0,
        end_radius: Optional[float] = None,
        end_fov: Optional[float] = None,
        look_at: Optional[Tuple[float, float, float]] = None,
        duration: float = 1.8,
        ease: Any = "ease_in_out_quint",
        dolly_zoom: bool = False,
        logical_height: float = 1080.0,
    ) -> None:
        super().__init__(target=camera, duration=duration, ease=ease)
        self.yaw_deg = float(yaw_deg)
        self.pitch_deg = float(pitch_deg)
        self.end_radius = float(end_radius) if end_radius is not None else None
        self.end_fov = float(end_fov) if end_fov is not None else None
        self.target_look_at = tuple(float(v) for v in look_at) if look_at is not None else None
        self.dolly_zoom = bool(dolly_zoom)
        self.logical_height = float(logical_height)
        self._start_pos = list(getattr(camera, "pos", (0.0, 0.0, 1100.0)))
        self._start_look_at = list(getattr(camera, "look_at", (0.0, 0.0, 0.0)))
        self._start_fov = float(getattr(camera, "fov", 50.0))
        dx = self._start_pos[0] - self._start_look_at[0]
        dy = self._start_pos[1] - self._start_look_at[1]
        dz = self._start_pos[2] - self._start_look_at[2]
        self._start_radius = max(1e-3, math.sqrt(dx * dx + dy * dy + dz * dz))

    def start(self) -> None:
        """Captures initial flat-2D camera pose and FOV."""
        self._start_pos = list(self.target.pos)
        self._start_look_at = list(self.target.look_at)
        self._start_fov = float(getattr(self.target, "fov", 50.0))
        dx = self._start_pos[0] - self._start_look_at[0]
        dy = self._start_pos[1] - self._start_look_at[1]
        dz = self._start_pos[2] - self._start_look_at[2]
        self._start_radius = max(1e-3, math.sqrt(dx * dx + dy * dy + dz * dz))

    def evaluate_at(self, progress: float) -> Any:
        """Statelessly evaluates the 2D->3D camera lift at normalized ``progress in [0, 1]``."""
        fn = self.ease if callable(self.ease) else Easing.get(str(self.ease))
        e = float(fn(max(0.0, min(1.0, float(progress)))))

        lx0, ly0, lz0 = self._start_look_at
        lx1, ly1, lz1 = self.target_look_at if self.target_look_at is not None else (lx0, ly0, lz0)
        lx = lx0 + (lx1 - lx0) * e
        ly = ly0 + (ly1 - ly0) * e
        lz = lz0 + (lz1 - lz0) * e

        fov1 = self.end_fov if self.end_fov is not None else self._start_fov
        cur_fov = self._start_fov + (fov1 - self._start_fov) * e
        if hasattr(self.target, "fov"):
            self.target.fov = cur_fov

        if self.dolly_zoom and self.end_radius is None:
            r = (self.logical_height * 0.5) / max(1e-5, math.tan(math.radians(cur_fov) * 0.5))
        else:
            r1 = self.end_radius if self.end_radius is not None else self._start_radius
            r = self._start_radius + (r1 - self._start_radius) * e

        self.target.look_at = [lx, ly, lz]
        self.target.pos = [lx + self._start_pos[0] - lx0, ly + self._start_pos[1] - ly0, lz + self._start_pos[2] - lz0]
        if hasattr(self.target, "orbit"):
            self.target.orbit(self.yaw_deg * e, self.pitch_deg * e, radius=r)
        return self.target

    def interpolate(self, t: float) -> None:
        """Applies camera pose for timeline animation fraction ``t in [0, 1]``."""
        self.evaluate_at(t)

    def finish(self) -> None:
        """Locks final 3D perspective camera pose at ``t = 1.0``."""
        self.evaluate_at(1.0)


def _sample_function_profile(
    func: Callable[[float], float],
    inner_func: Optional[Callable[[float], float]],
    x_min: float,
    x_max: float,
    u_div: int,
    discrete_disks: Optional[int],
    evaluation: str,
) -> Tuple[List[float], List[float], List[float]]:
    """Samples outer and inner radius arrays along ``[x_min, x_max]``."""
    xs: List[float] = []
    r_out: List[float] = []
    r_in: List[float] = []

    if discrete_disks is not None and int(discrete_disks) >= 1:
        n = int(discrete_disks)
        dx = (x_max - x_min) / float(n)
        for i in range(n):
            xi = x_min + i * dx
            xi_next = xi + dx
            if evaluation == "left":
                xe = xi
            elif evaluation == "right":
                xe = xi_next
            else:
                xe = xi + dx * 0.5
            yo = max(0.0, float(func(xe)))
            yi = max(0.0, float(inner_func(xe))) if inner_func is not None else 0.0
            if yi > yo:
                yo, yi = yi, yo
            xs.extend((xi, xi_next))
            r_out.extend((yo, yo))
            r_in.extend((yi, yi))
        return xs, r_out, r_in

    count = max(4, int(u_div))
    for i in range(count + 1):
        xv = x_min + (x_max - x_min) * (i / float(count))
        yo = max(0.0, float(func(xv)))
        yi = max(0.0, float(inner_func(xv))) if inner_func is not None else 0.0
        if yi > yo:
            yo, yi = yi, yo
        xs.append(xv)
        r_out.append(yo)
        r_in.append(yi)
    return xs, r_out, r_in


class SolidOfRevolution3D(_Shape3DBase):
    """Progressive 3D solid of revolution generated from a 2D curve, washer region, or Riemann bars.

    At ``sweep_progress = 0.0`` it sits flat in the XY plane (as the 2D cross-section strip)
    and sweeps radially up to ``max_angle_deg`` (default 360 deg) around ``axis`` (``"x"`` or ``"y"``).
    """

    def __init__(
        self,
        func: Optional[Callable[[float], float]] = None,
        x_range: Tuple[float, float] = (0.0, 220.0),
        *,
        inner_func: Optional[Callable[[float], float]] = None,
        profile: Optional[Sequence[Tuple[float, float]]] = None,
        axis: str = "x",
        sweep_progress: float = 1.0,
        max_angle_deg: float = 360.0,
        u_div: int = 36,
        v_div: int = 36,
        discrete_disks: Optional[int] = None,
        evaluation: str = "midpoint",
        x_scale: float = 1.0,
        y_scale: float = 1.0,
        profile_offset: Tuple[float, float] = (0.0, 0.0),
        **opts: Any,
    ) -> None:
        self._func = func or (lambda x: 40.0 + 70.0 * math.sin(max(0.0, x) * 0.014) ** 2)
        self._inner_func = inner_func
        self._profile = [tuple(float(v) for v in pt[:2]) for pt in profile] if profile is not None else None
        self.x_min = float(x_range[0])
        self.x_max = float(x_range[1])
        self.axis = "y" if str(axis).lower() == "y" else "x"
        self.sweep_progress = max(0.0, min(1.0, float(sweep_progress)))
        self.max_angle_deg = float(max_angle_deg)
        self.u_div = max(4, int(u_div))
        self.v_div = max(6, int(v_div))
        self.discrete_disks = int(discrete_disks) if discrete_disks is not None else None
        self.evaluation = str(evaluation)
        self.x_scale = float(x_scale)
        self.y_scale = float(y_scale)
        self.profile_offset = (float(profile_offset[0]), float(profile_offset[1]))
        self.is_open_surface = False
        opts.setdefault("sharp_corners", False)
        opts.setdefault("shading", "smooth")
        opts.setdefault("wire_mode", "lines")
        super().__init__(**opts)

    def set_sweep(self, progress: float) -> "SolidOfRevolution3D":
        """Updates sweep progress in ``[0, 1]`` and marks geometry dirty only when changed."""
        val = max(0.0, min(1.0, float(progress)))
        if abs(val - self.sweep_progress) > 1e-4:
            self.sweep_progress = val
            self._rebuild()
        return self

    def set_discrete_disks(self, count: Optional[int]) -> "SolidOfRevolution3D":
        """Switches between discrete Riemann washer/disk mode (``int``) and smooth continuous (``None``)."""
        norm = int(count) if count is not None else None
        if norm != self.discrete_disks:
            self.discrete_disks = norm
            self._rebuild()
        return self

    def _resolve_scaled_profile(self) -> Tuple[List[float], List[float], List[float]]:
        """Resolves ``(ax_coords, outer_radii, inner_radii)`` in 3D world units."""
        ox, oy = self.profile_offset
        if self._profile is not None and len(self._profile) >= 2:
            xs = [ox + pt[0] * self.x_scale for pt in self._profile]
            ro = [max(0.0, pt[1] * self.y_scale) for pt in self._profile]
            ri = [0.0] * len(xs)
            return xs, ro, ri

        xs_m, ro_m, ri_m = _sample_function_profile(
            self._func, self._inner_func, self.x_min, self.x_max,
            self.u_div, self.discrete_disks, self.evaluation,
        )
        xs = [ox + xv * self.x_scale for xv in xs_m]
        ro = [max(0.0, r * abs(self.y_scale)) for r in ro_m]
        ri = [max(0.0, r * abs(self.y_scale)) for r in ri_m]
        return xs, ro, ri

    def _to_axis_point(self, ax: float, rad: float, phi: float) -> Tuple[float, float, float]:
        """Maps axial coordinate ``ax``, radius ``rad``, and sweep angle ``phi`` to 3D XYZ."""
        c_p, s_p = math.cos(phi), math.sin(phi)
        oy = self.profile_offset[1]
        if self.axis == "y":
            return (rad * c_p, ax, rad * s_p)
        return (ax, oy + rad * c_p, rad * s_p)

    def _build_geometry(self):
        xs, r_out, r_in = self._resolve_scaled_profile()
        m_pts = len(xs)
        theta_total = math.radians(max(2.0, abs(self.max_angle_deg) * self.sweep_progress))
        if self.max_angle_deg < 0:
            theta_total = -theta_total
        full_turn = abs(abs(self.max_angle_deg) * self.sweep_progress - 360.0) < 1e-2
        n_ang = max(2, int(math.ceil(self.v_div * max(0.05, self.sweep_progress)))) if not full_turn else self.v_div
        cols = n_ang if full_turn else (n_ang + 1)

        verts: List[Tuple[float, float, float]] = []
        faces: List[List[int]] = []
        edges: List[Tuple[int, int]] = []

        # Outer shell rings (row 0..m_pts-1, col 0..cols-1)
        for i in range(m_pts):
            for j in range(cols):
                phi = theta_total * (j / float(n_ang if not full_turn else cols))
                verts.append(self._to_axis_point(xs[i], max(0.5 if m_pts > 0 else 0.0, r_out[i]) if r_out[i] > 0 else 0.0, phi))

        inner_base = len(verts)
        for i in range(m_pts):
            for j in range(cols):
                phi = theta_total * (j / float(n_ang if not full_turn else cols))
                verts.append(self._to_axis_point(xs[i], r_in[i], phi))

        def o_idx(i: int, j: int) -> int:
            return i * cols + (j % cols)

        def i_idx(i: int, j: int) -> int:
            return inner_base + i * cols + (j % cols)

        dx_sign = -1 if (m_pts >= 2 and xs[-1] < xs[0]) else 1
        flip_outer = (self.axis == "x") ^ (theta_total < 0) ^ (dx_sign < 0)
        seg_limit = cols if full_turn else n_ang
        for i in range(m_pts - 1):
            for j in range(seg_limit):
                jn = (j + 1) % cols
                outer_q = (
                    [o_idx(i, j), o_idx(i, jn), o_idx(i + 1, jn), o_idx(i + 1, j)]
                    if flip_outer
                    else [o_idx(i, j), o_idx(i + 1, j), o_idx(i + 1, jn), o_idx(i, jn)]
                )
                faces.append(outer_q)
                if r_in[i] > 1e-3 or r_in[i + 1] > 1e-3:
                    inner_q = (
                        [i_idx(i, j), i_idx(i + 1, j), i_idx(i + 1, jn), i_idx(i, jn)]
                        if flip_outer
                        else [i_idx(i, j), i_idx(i, jn), i_idx(i + 1, jn), i_idx(i + 1, j)]
                    )
                    faces.append(inner_q)

        # Axial end caps at start (i=0) and end (i=m_pts-1), explicitly oriented along axis normal
        ax_vec = np.array([0.0, float(dx_sign), 0.0] if self.axis == "y" else [float(dx_sign), 0.0, 0.0], dtype=np.float64)
        for end_i, ax_sign in ((0, -1.0), (m_pts - 1, 1.0)):
            if r_out[end_i] - r_in[end_i] > 1e-3:
                desired_n = ax_vec * ax_sign
                for j in range(seg_limit):
                    jn = (j + 1) % cols
                    quad = [o_idx(end_i, j), i_idx(end_i, j), i_idx(end_i, jn), o_idx(end_i, jn)]
                    p0, p1, p2 = np.asarray(verts[quad[0]]), np.asarray(verts[quad[1]]), np.asarray(verts[quad[2]])
                    fn = np.cross(p1 - p0, p2 - p0)
                    faces.append(list(reversed(quad)) if float(np.dot(fn, desired_n)) < 0.0 else quad)

        # Cross-section cut faces at phi=0 and phi=theta_total when partially swept
        if not full_turn:
            phi_sign = -1.0 if theta_total < 0 else 1.0
            for j_end, cut_sign in ((0, -phi_sign), (cols - 1, phi_sign)):
                phi_ang = 0.0 if j_end == 0 else theta_total
                t_phi = (
                    np.array([-math.sin(phi_ang), 0.0, math.cos(phi_ang)], dtype=np.float64)
                    if self.axis == "y"
                    else np.array([0.0, -math.sin(phi_ang), math.cos(phi_ang)], dtype=np.float64)
                )
                desired_cut = t_phi * cut_sign
                for i in range(m_pts - 1):
                    if (r_out[i] - r_in[i] > 1e-3) or (r_out[i + 1] - r_in[i + 1] > 1e-3):
                        quad = [o_idx(i, j_end), o_idx(i + 1, j_end), i_idx(i + 1, j_end), i_idx(i, j_end)]
                        p0, p1, p2 = np.asarray(verts[quad[0]]), np.asarray(verts[quad[1]]), np.asarray(verts[quad[2]])
                        fn = np.cross(p1 - p0, p2 - p0)
                        faces.append(list(reversed(quad)) if float(np.dot(fn, desired_cut)) < 0.0 else quad)

        if self.show_grid and self.show_wireframe:
            u_s = max(1, int(self.u_step or self.grid_step or 1))
            v_s = max(1, int(self.v_step or self.grid_step or 1))
            for i in range(0, m_pts, u_s):
                for j in range(seg_limit):
                    edges.append((o_idx(i, j), o_idx(i, (j + 1) % cols)))
            for j in range(0, cols, v_s):
                for i in range(m_pts - 1):
                    edges.append((o_idx(i, j), o_idx(i + 1, j)))
            if not full_turn:
                for i in range(m_pts - 1):
                    edges.append((o_idx(i, 0), o_idx(i + 1, 0)))
                    edges.append((o_idx(i, cols - 1), o_idx(i + 1, cols - 1)))

        normals = self._compute_smooth_normals(verts, faces)
        return verts, faces, edges, normals

    @staticmethod
    def _compute_smooth_normals(
        verts: List[Tuple[float, float, float]],
        faces: List[List[int]],
    ) -> List[List[float]]:
        """Computes area-weighted vertex normals across ``faces``."""
        acc = np.zeros((len(verts), 3), dtype=np.float64)
        v_arr = np.asarray(verts, dtype=np.float64)
        for f in faces:
            if len(f) < 3:
                continue
            p0, p1, p2 = v_arr[f[0]], v_arr[f[1]], v_arr[f[2]]
            n = np.cross(p1 - p0, p2 - p0)
            for idx in f:
                acc[idx] += n
        norms = np.linalg.norm(acc, axis=1, keepdims=True)
        norms[norms < 1e-8] = 1.0
        return (acc / norms).tolist()

    @property
    def volume(self) -> float:
        """Exact integral volume of the swept portion (in cubed world units)."""
        xs, ro, ri = self._resolve_scaled_profile()
        frac = min(1.0, abs(self.max_angle_deg * self.sweep_progress) / 360.0)
        tot = 0.0
        for i in range(len(xs) - 1):
            dx = abs(xs[i + 1] - xs[i])
            r_o_mid = 0.5 * (ro[i] + ro[i + 1])
            r_i_mid = 0.5 * (ri[i] + ri[i + 1])
            tot += math.pi * max(0.0, r_o_mid ** 2 - r_i_mid ** 2) * dx
        return tot * frac


SurfaceOfRevolution3D = SolidOfRevolution3D


class ExtrudedShape3D(_Shape3DBase):
    """Extrudes a 2D closed polygon/contour profile cleanly into a 3D prism with animateable depth.

    Coordinates follow 2D screen-space convention by default (``flip_y=True`` flips 2D Y-down
    into 3D Y-up so silhouettes match flat 2D shapes pixel-for-pixel from ``match_2d_camera``).
    """

    _preserve_face_winding: bool = True

    def __init__(
        self,
        profile_pts: Sequence[Tuple[float, float]],
        depth: float = 90.0,
        extrude_progress: float = 1.0,
        center_z: bool = True,
        flip_y: bool = True,
        **opts: Any,
    ) -> None:
        self._profile_pts = [(float(p[0]), float(p[1])) for p in profile_pts]
        self.depth = float(depth)
        self.extrude_progress = max(0.0, min(1.0, float(extrude_progress)))
        self.center_z = bool(center_z)
        self.flip_y = bool(flip_y)
        opts.setdefault("sharp_corners", True)
        opts.setdefault("shading", "flat")
        super().__init__(**opts)

    def set_extrude(self, progress: float) -> "ExtrudedShape3D":
        """Updates extrusion progress in ``[0, 1]`` and rebuilds mesh only when changed."""
        val = max(0.0, min(1.0, float(progress)))
        if abs(val - self.extrude_progress) > 1e-4:
            self.extrude_progress = val
            self._rebuild()
        return self

    def _build_geometry(self):
        pts = list(self._profile_pts)
        if len(pts) < 3:
            pts = [(-60.0, -60.0), (60.0, -60.0), (60.0, 60.0), (-60.0, 60.0)]
        # Ensure CCW orientation in 3D XY plane
        y_sign = -1.0 if self.flip_y else 1.0
        xy = [(x, y * y_sign) for x, y in pts]
        area2 = sum(xy[i][0] * xy[(i + 1) % len(xy)][1] - xy[(i + 1) % len(xy)][0] * xy[i][1] for i in range(len(xy)))
        if area2 < 0:
            xy.reverse()

        eff_d = max(1.0, float(self.depth) * max(0.02, self.extrude_progress))
        z_front = 0.5 * eff_d if self.center_z else eff_d
        z_back = -0.5 * eff_d if self.center_z else 0.0
        n = len(xy)

        verts = [(x, y, z_back) for x, y in xy] + [(x, y, z_front) for x, y in xy]
        # Centroid centers for clean convex/star fan caps
        cx = sum(x for x, _ in xy) / float(n)
        cy = sum(y for _, y in xy) / float(n)
        c_back_idx = len(verts)
        verts.append((cx, cy, z_back))
        c_front_idx = len(verts)
        verts.append((cx, cy, z_front))

        faces: List[List[int]] = []
        edges: List[Tuple[int, int]] = []
        for i in range(n):
            ni = (i + 1) % n
            faces.append([i, ni, n + ni, n + i])
            faces.append([c_back_idx, ni, i])
            faces.append([c_front_idx, n + i, n + ni])
            edges.append((i, ni))
            edges.append((n + i, n + ni))
            edges.append((i, n + i))

        normals = SolidOfRevolution3D._compute_smooth_normals(verts, faces)
        return verts, faces, edges, normals

    @property
    def profile_area(self) -> float:
        """Cross-sectional polygon area via shoelace formula."""
        pts = self._profile_pts
        n = len(pts)
        if n < 3:
            return 0.0
        return 0.5 * abs(sum(pts[i][0] * pts[(i + 1) % n][1] - pts[(i + 1) % n][0] * pts[i][1] for i in range(n)))

    @property
    def volume(self) -> float:
        """Extruded prism volume ``profile_area * effective_depth``."""
        return self.profile_area * max(0.0, float(self.depth) * self.extrude_progress)
