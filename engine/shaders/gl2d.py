"""
ModernGL 2D Hardware Acceleration Engine
Provides subpixel-accurate ModernGL rendering for 2D mathematical shapes:
  • Analytic Signed Distance Field (SDF) Shaders for Circles, Rounded Rectangles,
    Ellipses, Rings, and Arcs with infinite resolution and 99+ smooth subpixel alpha levels.
  • 16x Hardware Multisample Anti-Aliasing (MSAA) Mesh Shaders for Polygons,
    Triangles, Regular Polygons, and Stars.
  • Hardware-evaluated Linear Gradients, Sheen, and Background Stroke Glow.
  • Zero-overhead surface readback with transparent CPU fallback.
"""

import math
from typing import Any, Callable, Dict, List, Optional, Tuple, Union
import numpy as np

from engine.core import Surface
from engine.utils.opts import expose_opts_signature, extract_opts
from ._gl2d_cpu import _GL2DCpuFallbackMixin, _POLYGON_OPT_DEFAULTS, _SDF_OPT_DEFAULTS
from ._gl2d_shapes import _GL2DShapesMixin
from ._gl2d_mesh import (
    build_area_fill_triangles,
    build_stroke_triangles,
    compute_ribbon_point_colors,
    triangulate_polygon_vertices,
)
from ._gl2d_shaders import (
    _GL2D_MESH_FRAG_SRC,
    _GL2D_MESH_VERT_SRC,
    _GL2D_SDF_FRAG_SRC,
    _GL2D_SDF_VERT_SRC,
)
from .postprocessing import get_shared_moderngl_context, is_moderngl_available, shared_gl_context

try:
    import moderngl
except (ImportError, OSError):
    moderngl = None

_GL_ERRORS: Tuple[type, ...] = (
    (RuntimeError, OSError, ValueError, TypeError, AttributeError, moderngl.Error)
    if moderngl is not None and hasattr(moderngl, "Error")
    else (RuntimeError, OSError, ValueError, TypeError, AttributeError)
)

__all__ = [
    "GL2DRenderer",
    "get_shared_gl2d_renderer",
]


def _configure_sdf_uniforms(
    prog: Any,
    width: int,
    height: int,
    shape_type: int,
    geom_params: Tuple[float, float, float, float],
    st: Dict[str, Any],
    safe_uniform: Callable[[Any, str, Any], None],
) -> None:
    """Uploads SDF shader uniforms from validated ``render_sdf`` options."""
    safe_uniform(prog, "u_half_res", (width * 0.5, height * 0.5))
    safe_uniform(prog, "u_type", int(shape_type))
    safe_uniform(prog, "u_geom", tuple(float(x) for x in geom_params))
    safe_uniform(prog, "u_rot", float(st["rotation"]))

    sweep_angles = st["sweep_angles"]
    u_sweep = (math.radians(sweep_angles[0]), math.radians(sweep_angles[1])) if sweep_angles is not None else (0.0, 6.2831853)
    safe_uniform(prog, "u_sweep", u_sweep)

    fc, fa = st["fill_color"], st["fill_alpha"]
    fill_u = tuple(c / 255.0 for c in fc[:3]) + (max(0.0, min(1.0, fa)),) if fc is not None and fa > 0.0 else (0.0, 0.0, 0.0, 0.0)
    safe_uniform(prog, "u_fill_col", fill_u)

    sc_c, sw, sa = st["stroke_color"], st["stroke_width"], st["stroke_alpha"]
    if sc_c is not None and sw > 0.0 and sa > 0.0:
        safe_uniform(prog, "u_stroke_col", tuple(c / 255.0 for c in sc_c[:3]) + (max(0.0, min(1.0, sa)),))
        safe_uniform(prog, "u_stroke_w", float(sw))
    else:
        safe_uniform(prog, "u_stroke_col", (0.0, 0.0, 0.0, 0.0))
        safe_uniform(prog, "u_stroke_w", 0.0)

    bc, bw, ba = st["background_stroke_color"], st["background_stroke_width"], st["background_stroke_alpha"]
    if bc is not None and bw > 0.0 and ba > 0.0:
        safe_uniform(prog, "u_bg_stroke_col", tuple(c / 255.0 for c in bc[:3]) + (max(0.0, min(1.0, ba)),))
        safe_uniform(prog, "u_bg_stroke_w", float(bw))
    else:
        safe_uniform(prog, "u_bg_stroke_col", (0.0, 0.0, 0.0, 0.0))
        safe_uniform(prog, "u_bg_stroke_w", 0.0)

    grad = st["gradient"]
    if grad is not None and len(grad) >= 2:
        safe_uniform(prog, "u_has_gradient", 1)
        safe_uniform(prog, "u_grad_col1", tuple(c / 255.0 for c in grad[0][:3]) + (fa,))
        safe_uniform(prog, "u_grad_col2", tuple(c / 255.0 for c in grad[1][:3]) + (fa,))
        safe_uniform(prog, "u_grad_angle", float(math.radians(st["gradient_angle"])))
        safe_uniform(prog, "u_grad_len", float(max(width, height) * 0.75))
    else:
        safe_uniform(prog, "u_has_gradient", 0)

    safe_uniform(prog, "u_sheen_factor", float(st["sheen_factor"]))
    safe_uniform(prog, "u_sheen_dir", tuple(st["sheen_direction"]))


class GL2DRenderer(_GL2DShapesMixin, _GL2DCpuFallbackMixin):
    """
    Hardware-accelerated 2D renderer using ModernGL offscreen Framebuffers
    with analytic SDF shaders and 16x/8x Multisample Anti-Aliasing (MSAA).
    """

    def __init__(self, initial_w: int = 512, initial_h: int = 512):
        """Initializes offscreen ModernGL programs and MSAA/resolve render targets."""
        self.width = max(32, int(initial_w))
        self.height = max(32, int(initial_h))
        self.is_active = False
        self._ctx = None
        self._msaa_fbo = None
        self._resolve_fbo = None
        self._rb_color = None
        self._color_tex = None
        self.actual_samples = 0
        self._prog_sdf = None
        self._prog_mesh = None
        self._quad_vbo = None
        self._quad_vao = None
        self._init_moderngl()

    def _init_moderngl(self):
        """Compiles SDF/mesh shaders and allocates initial renderbuffers."""
        if moderngl is None:
            self.is_active = False
            return
        try:
            with shared_gl_context():
                self._ctx = get_shared_moderngl_context(require=False)
                if self._ctx is None:
                    self.is_active = False
                    return
                self._prog_sdf = self._ctx.program(vertex_shader=_GL2D_SDF_VERT_SRC, fragment_shader=_GL2D_SDF_FRAG_SRC)
                self._prog_mesh = self._ctx.program(vertex_shader=_GL2D_MESH_VERT_SRC, fragment_shader=_GL2D_MESH_FRAG_SRC)
                quad_data = np.array([-1.0, -1.0, 1.0, -1.0, 1.0, 1.0, -1.0, -1.0, 1.0, 1.0, -1.0, 1.0], dtype=np.float32)
                self._quad_vbo = self._ctx.buffer(quad_data.tobytes())
                self._quad_vao = self._ctx.vertex_array(self._prog_sdf, [(self._quad_vbo, "2f", "in_vert")])
                self._allocate_buffers()
                self.is_active = True
        except _GL_ERRORS:
            self.is_active = False

    def _pick_msaa_samples(self) -> int:
        """Selects the highest hardware-supported MSAA sample count up to 16."""
        max_s = getattr(self._ctx, "max_samples", 16)
        for cand in (16, 8, 4, 2):
            if cand > max_s:
                continue
            try:
                test_rb = self._ctx.renderbuffer((32, 32), samples=cand)
                test_rb.release()
                return cand
            except _GL_ERRORS:
                continue
        return 0

    def _allocate_buffers(self):
        """Allocates MSAA renderbuffer and resolve texture for the current dimensions."""
        if self._ctx is None or moderngl is None:
            return
        W, H = self.width, self.height
        self._release_buffers()
        self.actual_samples = self._pick_msaa_samples()
        self._color_tex = self._ctx.texture((W, H), 4)
        self._color_tex.filter = (moderngl.LINEAR, moderngl.LINEAR)
        self._resolve_fbo = self._ctx.framebuffer(color_attachments=[self._color_tex])
        if self.actual_samples > 1:
            self._rb_color = self._ctx.renderbuffer((W, H), samples=self.actual_samples)
            self._msaa_fbo = self._ctx.framebuffer(color_attachments=[self._rb_color])
        else:
            self._msaa_fbo = self._resolve_fbo

    def _release_buffers(self):
        """Releases MSAA and resolve FBO resources safely."""
        for res_name in ("_msaa_fbo", "_resolve_fbo", "_rb_color", "_color_tex"):
            res = getattr(self, res_name, None)
            if res is not None:
                try:
                    res.release()
                except _GL_ERRORS:
                    pass
                setattr(self, res_name, None)

    def ensure_capacity(self, width: int, height: int):
        """Resizes the offscreen render target if the requested dimensions exceed capacity."""
        needed_w = max(self.width, int(math.ceil(width / 64.0) * 64))
        needed_h = max(self.height, int(math.ceil(height / 64.0) * 64))
        if needed_w > self.width or needed_h > self.height:
            self.width, self.height = needed_w, needed_h
            if self.is_active:
                self._allocate_buffers()

    def _safe_uniform(self, prog, name: str, val: Any):
        """Sets a shader uniform if present on ``prog``."""
        if name in prog:
            prog[name].value = val

    def _read_fbo_surface(self, target_fbo, width: int, height: int) -> Surface:
        """Resolves MSAA (if active) and reads premultiplied BGRA directly into a Surface."""
        if self.actual_samples > 1 and self._resolve_fbo is not None and target_fbo is not self._resolve_fbo:
            self._ctx.copy_framebuffer(self._resolve_fbo, target_fbo)
            src_fbo = self._resolve_fbo
        else:
            src_fbo = target_fbo
        out_buf = bytearray(width * height * 4)
        src_fbo.read_into(out_buf, viewport=(0, 0, width, height), components=4)
        return Surface.from_bytes(out_buf, width, height, color_type="BGRA", alpha_type="premul", copy=False)

    def _render_mesh_to_fbo(self, triangles: np.ndarray, width: int, height: int) -> Surface:
        """Uploads a ``(K, 6)`` triangle array, draws with MSAA blending, and returns a Surface."""
        with shared_gl_context():
            ctx = self._ctx
            self.ensure_capacity(width, height)
            target_fbo = self._msaa_fbo if self.actual_samples > 1 else self._resolve_fbo
            target_fbo.use()
            ctx.viewport = (0, 0, width, height)
            ctx.clear(0.0, 0.0, 0.0, 0.0)
            ctx.disable(moderngl.DEPTH_TEST)
            ctx.enable(moderngl.BLEND)
            ctx.blend_func = (moderngl.ONE, moderngl.ONE_MINUS_SRC_ALPHA)
            self._safe_uniform(self._prog_mesh, "u_half_res", (width * 0.5, height * 0.5))

            tris_data = np.ascontiguousarray(triangles, dtype=np.float32)
            vbo = None
            vao = None
            try:
                vbo = ctx.buffer(tris_data.tobytes())
                vao = ctx.vertex_array(self._prog_mesh, [(vbo, "2f 4f", "in_pos", "in_col")])
                vao.render(moderngl.TRIANGLES)
            finally:
                for res in (vao, vbo):
                    if res is not None:
                        try:
                            res.release()
                        except _GL_ERRORS:
                            pass
            return self._read_fbo_surface(target_fbo, width, height)

    def render_sdf(
        self,
        width: int,
        height: int,
        shape_type: int,
        geom_params: Tuple[float, float, float, float],
        **opts: Any,
    ) -> Optional[Surface]:
        """
        Renders an analytic SDF 2D shape with infinite resolution and subpixel anti-aliasing.
        Returns a transparent Surface of size (width, height).
        """
        if width <= 0 or height <= 0:
            return None
        st = extract_opts(opts, _SDF_OPT_DEFAULTS, "render_sdf")
        if not self.is_active or moderngl is None:
            return self._render_sdf_cpu(width, height, shape_type, geom_params, **st)
        try:
            with shared_gl_context():
                ctx = self._ctx
                self.ensure_capacity(width, height)
                fbo = self._resolve_fbo
                fbo.use()
                ctx.viewport = (0, 0, width, height)
                ctx.clear(0.0, 0.0, 0.0, 0.0)
                ctx.disable(moderngl.DEPTH_TEST)
                ctx.disable(moderngl.BLEND)
                _configure_sdf_uniforms(self._prog_sdf, width, height, shape_type, geom_params, st, self._safe_uniform)
                self._quad_vao.render(moderngl.TRIANGLES)
                return self._read_fbo_surface(fbo, width, height)
        except _GL_ERRORS:
            return self._render_sdf_cpu(width, height, shape_type, geom_params, **st)

    expose_opts_signature(render_sdf, _SDF_OPT_DEFAULTS)

    def render_polygon(
        self,
        width: int,
        height: int,
        vertices: List[Tuple[float, float]],
        **opts: Any,
    ) -> Optional[Surface]:
        """Renders an arbitrary 2D polygon with fill and mitered thick strokes using 16x MSAA."""
        if width <= 0 or height <= 0 or len(vertices) < 3:
            return None
        st = extract_opts(opts, _POLYGON_OPT_DEFAULTS, "render_polygon")
        if not self.is_active or moderngl is None:
            return self._render_polygon_cpu(width, height, vertices, **st)

        verts = [(float(p[0] - width * 0.5), float(p[1] - height * 0.5)) for p in vertices] if st["pixel_coords"] else vertices
        try:
            tris_list = []
            sw, join_style, closed = st["stroke_width"], st["join_style"], st["closed"]
            bg_c, bg_w, bg_a = st["background_stroke_color"], st["background_stroke_width"], st["background_stroke_alpha"]
            if bg_c is not None and bg_w > 0.0 and bg_a > 0.0:
                bg_tris = self._build_stroke_triangles(verts, sw + bg_w * 2.0, tuple(c / 255.0 for c in bg_c[:3]) + (bg_a,), closed, join_style=join_style)
                if len(bg_tris) > 0:
                    tris_list.append(bg_tris)
            fc, fa = st["fill_color"], st["fill_alpha"]
            if fc is not None and fa > 0.0:
                fill_tris = self._triangulate_polygon(verts, tuple(c / 255.0 for c in fc[:3]) + (fa,))
                if len(fill_tris) > 0:
                    tris_list.append(fill_tris)
            sc_c, sa = st["stroke_color"], st["stroke_alpha"]
            if sc_c is not None and sw > 0.0 and sa > 0.0:
                s_tris = self._build_stroke_triangles(verts, sw, tuple(c / 255.0 for c in sc_c[:3]) + (sa,), closed, join_style=join_style)
                if len(s_tris) > 0:
                    tris_list.append(s_tris)
            if not tris_list:
                return Surface(width, height, transparent=True)
            return self._render_mesh_to_fbo(np.vstack(tris_list), width, height)
        except _GL_ERRORS:
            return self._render_polygon_cpu(width, height, vertices, **st)

    expose_opts_signature(render_polygon, _POLYGON_OPT_DEFAULTS)

    def render_mesh_triangles(
        self,
        width: int,
        height: int,
        triangles: np.ndarray,
        solid_color: Optional[Tuple[int, int, int]] = None,
    ) -> Optional[Surface]:
        """Renders an arbitrary 2D triangle mesh ``(K, 6)`` centered at origin using 16x MSAA."""
        if width <= 0 or height <= 0 or len(triangles) == 0:
            return Surface(max(1, width), max(1, height), transparent=True)
        if not self.is_active or moderngl is None:
            return self._render_mesh_triangles_cpu(width, height, triangles, solid_color)
        try:
            return self._render_mesh_to_fbo(triangles, width, height)
        except _GL_ERRORS:
            return self._render_mesh_triangles_cpu(width, height, triangles, solid_color)

    def _triangulate_polygon(self, pts: List[Tuple[float, float]], color: Tuple[float, float, float, float]) -> np.ndarray:
        """Triangulates a simple 2D polygon using Ear-Clipping into vertex array ``[x, y, r, g, b, a]``."""
        return triangulate_polygon_vertices(pts, color)

    def _build_stroke_triangles(
        self,
        pts: List[Tuple[float, float]],
        width: float,
        color: Optional[Tuple[float, float, float, float]] = None,
        closed: bool = True,
        colors: Optional[List[Tuple[float, float, float, float]]] = None,
        join_style: str = "miter",
        miter_limit: float = 14.0,
    ) -> np.ndarray:
        """Generates continuous mitered/round/bevel stroke ribbon triangles."""
        return build_stroke_triangles(pts, width, color, closed, colors, join_style, miter_limit)

    def render_curve_ribbon(
        self,
        width: int,
        height: int,
        points: List[Tuple[float, float]],
        thickness: float,
        color: Optional[Tuple[int, int, int]] = (255, 255, 255),
        palette: Optional[List[Tuple[int, int, int]]] = None,
        alpha: float = 1.0,
        glow: bool = False,
        point_colors: Optional[List[Tuple[float, float, float, float]]] = None,
        join_style: str = "round",
    ) -> Optional[Surface]:
        """Renders an anti-aliased polyline curve with joins and optional multi-stop palette or glow."""
        if width <= 0 or height <= 0 or len(points) < 2:
            return None
        if not self.is_active or moderngl is None:
            return self._render_curve_ribbon_cpu(width, height, points, thickness, color, alpha, glow, point_colors)

        try:
            hw, hh = width * 0.5, height * 0.5
            centered_pts = [(float(p[0] - hw), float(p[1] - hh)) for p in points]
            pt_colors = compute_ribbon_point_colors(len(points), color, palette, alpha, point_colors)
            layers = [(thickness * 3.0, 0.15), (thickness * 2.0, 0.40), (thickness, 1.0)] if glow else [(thickness, 1.0)]
            tris_list = []
            for th, mult in layers:
                cols = [(r, g, b, a * mult) for (r, g, b, a) in pt_colors] if mult != 1.0 else pt_colors
                mesh = self._build_stroke_triangles(centered_pts, th, closed=False, colors=cols, join_style=join_style)
                if len(mesh) > 0:
                    tris_list.append(mesh)
            if not tris_list:
                return Surface(width, height, transparent=True)
            return self._render_mesh_to_fbo(np.vstack(tris_list), width, height)
        except _GL_ERRORS:
            return self._render_curve_ribbon_cpu(width, height, points, thickness, color, alpha, glow, point_colors)

    def render_area_fill(
        self,
        width: int,
        height: int,
        curve_points: List[Tuple[float, float]],
        baseline_y: float,
        fill_colors: Union[Tuple[int, int, int], List[Tuple[int, int, int]]],
        fill_alpha: float = 1.0,
    ) -> Optional[Surface]:
        """Renders the shaded area between a curve and an x-axis baseline using 16x MSAA."""
        if width <= 0 or height <= 0 or len(curve_points) < 2:
            return None
        if not self.is_active or moderngl is None:
            return self._render_area_fill_cpu(width, height, curve_points, baseline_y, fill_colors, fill_alpha)
        try:
            combined = build_area_fill_triangles(curve_points, baseline_y, fill_colors, fill_alpha, width * 0.5, height * 0.5)
            if len(combined) == 0:
                return Surface(width, height, transparent=True)
            return self._render_mesh_to_fbo(combined, width, height)
        except _GL_ERRORS:
            return self._render_area_fill_cpu(width, height, curve_points, baseline_y, fill_colors, fill_alpha)

    def destroy(self):
        """Releases all offscreen GL2DRenderer VAOs, VBOs, shader programs, and FBOs."""
        with shared_gl_context():
            self._release_buffers()
            for item in (self._quad_vao, self._quad_vbo, self._prog_sdf, self._prog_mesh):
                if item is not None:
                    try:
                        item.release()
                    except _GL_ERRORS:
                        pass
            self._quad_vao = self._quad_vbo = self._prog_sdf = self._prog_mesh = None
            self.is_active = False


_SHARED_GL2D_RENDERER: Optional[GL2DRenderer] = None


def get_shared_gl2d_renderer(require: bool = False) -> Optional[GL2DRenderer]:
    """
    Returns the shared offscreen GL2DRenderer instance.
    If ModernGL GPU is available, hardware acceleration is active.
    Otherwise, transparently executes CPU Skia rendering fallbacks.
    """
    global _SHARED_GL2D_RENDERER
    if _SHARED_GL2D_RENDERER is None:
        _SHARED_GL2D_RENDERER = GL2DRenderer()
    elif not _SHARED_GL2D_RENDERER.is_active and is_moderngl_available(require=require):
        _SHARED_GL2D_RENDERER._init_moderngl()
    return _SHARED_GL2D_RENDERER
