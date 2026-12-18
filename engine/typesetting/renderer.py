"""
Google Skia Formula Engine — ModernGL Hardware & Offscreen Glyph Renderer.
Provides 16x MSAA hardware rasterization for mathematical glyphs, 2-pass separable
Gaussian bloom halos, neon luminescence, and pure CPU Skia fallbacks.
"""

import math
from typing import Any, Optional, Tuple
import numpy as np
import skia

from engine.core.surface import Surface
from engine.shaders import get_shared_moderngl_context, is_moderngl_available, shared_gl_context

try:
    import moderngl
except (ImportError, OSError):
    moderngl = None

_GL_ERRORS: Tuple[type, ...] = (
    (RuntimeError, OSError, ValueError, TypeError, AttributeError, moderngl.Error)
    if moderngl is not None and hasattr(moderngl, "Error")
    else (RuntimeError, OSError, ValueError, TypeError, AttributeError)
)

__all__ = ["GLFormulaRenderer", "get_shared_formula_renderer"]

_GLYPH_VERT_SRC = """#version 330 core
in vec2 in_pos;
uniform vec2 u_half_res;
void main() {
    vec2 ndc = in_pos / u_half_res;
    gl_Position = vec4(ndc, 0.0, 1.0);
}
"""

_GLYPH_FRAG_SRC = """#version 330 core
uniform vec4 u_color;
out vec4 fragColor;
void main() {
    fragColor = vec4(u_color.b * u_color.a, u_color.g * u_color.a, u_color.r * u_color.a, u_color.a);
}
"""

_GAUSSIAN_BLUR_FRAG = """#version 330 core
uniform sampler2D u_texture;
uniform vec2 u_direction;
uniform vec2 u_uv_max;
uniform vec4 u_glow_color;
uniform float u_intensity;
in vec2 v_uv;
out vec4 fragColor;

const float weights[5] = float[](0.227027, 0.1945946, 0.1216216, 0.054054, 0.016216);

void main() {
    float a = texture(u_texture, clamp(v_uv, vec2(0.0), u_uv_max)).a * weights[0];
    for (int i = 1; i < 5; ++i) {
        vec2 offset = u_direction * float(i);
        a += texture(u_texture, clamp(v_uv + offset, vec2(0.0), u_uv_max)).a * weights[i];
        a += texture(u_texture, clamp(v_uv - offset, vec2(0.0), u_uv_max)).a * weights[i];
    }
    float out_a = clamp(a * u_glow_color.a * u_intensity, 0.0, 1.0);
    fragColor = vec4(u_glow_color.b * out_a, u_glow_color.g * out_a, u_glow_color.r * out_a, out_a);
}
"""

_QUAD_VERT_SRC = """#version 330 core
in vec2 in_vert;
in vec2 in_uv;
uniform vec2 u_uv_scale;
out vec2 v_uv;
void main() {
    v_uv = in_uv * u_uv_scale;
    gl_Position = vec4(in_vert, 0.0, 1.0);
}
"""


class GLFormulaRenderer:
    """Dedicated ModernGL Offscreen Renderer for Mathematical Formulas."""

    def __init__(self):
        """Initializes offscreen MSAA and Gaussian blur programs when ModernGL is active."""
        self.width = 512
        self.height = 512
        self.is_active = False
        self._ctx: Any = None
        self.actual_samples = 0
        self._prog_glyph: Any = None
        self._prog_blur: Any = None
        self._quad_vbo: Any = None
        self._quad_vao: Any = None
        self._rb_color: Any = None
        self._msaa_fbo: Any = None
        self._tex_resolve: Any = None
        self._resolve_fbo: Any = None
        self._tex_blur1: Any = None
        self._fbo_blur1: Any = None
        self._tex_blur2: Any = None
        self._fbo_blur2: Any = None

        if moderngl is None:
            return
        try:
            self._ctx = get_shared_moderngl_context(require=False)
            if self._ctx is None:
                return
            with shared_gl_context():
                self._prog_glyph = self._ctx.program(vertex_shader=_GLYPH_VERT_SRC, fragment_shader=_GLYPH_FRAG_SRC)
                self._prog_blur = self._ctx.program(vertex_shader=_QUAD_VERT_SRC, fragment_shader=_GAUSSIAN_BLUR_FRAG)
                quad_data = np.array([
                    -1.0, -1.0, 0.0, 0.0, 1.0, -1.0, 1.0, 0.0, -1.0, 1.0, 0.0, 1.0,
                    -1.0, 1.0, 0.0, 1.0, 1.0, -1.0, 1.0, 0.0, 1.0, 1.0, 1.0, 1.0,
                ], dtype="f4")
                self._quad_vbo = self._ctx.buffer(quad_data.tobytes())
                self._quad_vao = self._ctx.vertex_array(self._prog_blur, [(self._quad_vbo, "2f 2f", "in_vert", "in_uv")])
                self._allocate_buffers()
                self.is_active = True
        except _GL_ERRORS:
            self.release()

    def _release_framebuffers(self) -> None:
        """Releases offscreen FBOs, renderbuffers, and textures."""
        for attr in (
            "_msaa_fbo", "_resolve_fbo", "_rb_color", "_tex_resolve",
            "_tex_blur1", "_fbo_blur1", "_tex_blur2", "_fbo_blur2",
        ):
            item = getattr(self, attr, None)
            if item is not None:
                try:
                    item.release()
                except _GL_ERRORS:
                    pass
                setattr(self, attr, None)

    def release(self) -> None:
        """Releases all OpenGL resources owned by this renderer instance."""
        self.is_active = False
        if self._ctx is None:
            return
        try:
            with shared_gl_context():
                self._release_framebuffers()
                for attr in ("_quad_vao", "_quad_vbo", "_prog_glyph", "_prog_blur"):
                    item = getattr(self, attr, None)
                    if item is not None:
                        try:
                            item.release()
                        except _GL_ERRORS:
                            pass
                        setattr(self, attr, None)
        except _GL_ERRORS:
            pass

    def destroy(self) -> None:
        """Alias for :meth:`release` matching engine resource cleanup conventions."""
        self.release()

    def _allocate_buffers(self):
        """Reallocates MSAA renderbuffer (probing down to 0) and blur FBO textures for current dimensions."""
        if moderngl is None or self._ctx is None:
            return
        ctx: Any = self._ctx
        W, H = self.width, self.height
        self._release_framebuffers()

        max_cand = int(getattr(ctx, "max_samples", 16) or 0)
        candidates = [s for s in (16, 8, 4, 2) if s <= max_cand] + [0]
        self.actual_samples = 0
        for s in candidates:
            if s <= 0:
                break
            rb = fbo = None
            try:
                rb = ctx.renderbuffer((W, H), samples=s)
                fbo = ctx.framebuffer(color_attachments=[rb])
                self._rb_color = rb
                self._msaa_fbo = fbo
                self.actual_samples = s
                break
            except _GL_ERRORS:
                for obj in (fbo, rb):
                    if obj is not None:
                        try:
                            obj.release()
                        except _GL_ERRORS:
                            pass

        for tex_attr, fbo_attr in (
            ("_tex_resolve", "_resolve_fbo"), ("_tex_blur1", "_fbo_blur1"), ("_tex_blur2", "_fbo_blur2")
        ):
            tex = ctx.texture((W, H), 4)
            tex.filter = (moderngl.LINEAR, moderngl.LINEAR)
            setattr(self, tex_attr, tex)
            setattr(self, fbo_attr, ctx.framebuffer(color_attachments=[tex]))

    def ensure_capacity(self, w: int, h: int):
        """Grows internal FBO dimensions in 64px aligned increments when needed."""
        nw = max(self.width, int(math.ceil(w / 64.0) * 64))
        nh = max(self.height, int(math.ceil(h / 64.0) * 64))
        if nw > self.width or nh > self.height:
            self.width, self.height = nw, nh
            with shared_gl_context():
                self._allocate_buffers()

    def _render_glyph_cpu(
        self, width: int, height: int, triangles_2d: np.ndarray, color=(255, 255, 255), alpha: float = 1.0,
    ) -> Surface:
        """High-performance CPU Skia raster fallback for glyph mesh when ModernGL is unavailable."""
        surf = Surface(max(1, width), max(1, height), transparent=True)
        if len(triangles_2d) < 3:
            return surf
        hw, hh = width * 0.5, height * 0.5
        a_int = int(max(0.0, min(1.0, alpha)) * 255)
        paint = skia.Paint(AntiAlias=True, Color=skia.ColorSetARGB(a_int, int(color[0]), int(color[1]), int(color[2])))
        paint.setStyle(skia.Paint.kFill_Style)
        path = skia.Path()
        for t in range(len(triangles_2d) // 3):
            path.moveTo(float(triangles_2d[t * 3][0] + hw), float(triangles_2d[t * 3][1] + hh))
            path.lineTo(float(triangles_2d[t * 3 + 1][0] + hw), float(triangles_2d[t * 3 + 1][1] + hh))
            path.lineTo(float(triangles_2d[t * 3 + 2][0] + hw), float(triangles_2d[t * 3 + 2][1] + hh))
            path.close()
        surf.canvas.drawPath(path, paint)
        return surf

    def _render_glyph_with_glow_cpu(
        self, width: int, height: int, triangles_2d: np.ndarray, color=(255, 255, 255),
        glow_color=(0, 229, 255), glow_radius: float = 8.0, glow_alpha: float = 0.5,
    ) -> Surface:
        """CPU Skia glow fallback using native image blur filter tinted with ``glow_color``."""
        glyph_surf = self._render_glyph_cpu(width, height, triangles_2d, color, alpha=1.0)
        if glow_radius <= 0 or glow_alpha <= 0:
            return glyph_surf
        halo_surf = self._render_glyph_cpu(width, height, triangles_2d, glow_color, alpha=1.0)
        out_surf = Surface(max(1, width), max(1, height), transparent=True)
        blur_r = max(1.0, float(glow_radius * 0.75))
        blur_paint = skia.Paint(
            AntiAlias=True, ImageFilter=skia.ImageFilters.Blur(blur_r, blur_r), BlendMode=skia.BlendMode.kPlus,
        )
        blur_paint.setAlpha(int(min(255, 255 * glow_alpha)))
        out_surf.canvas.drawImage(halo_surf.surface.makeImageSnapshot(), 0.0, 0.0, paint=blur_paint)
        out_surf.canvas.drawImage(glyph_surf.surface.makeImageSnapshot(), 0.0, 0.0)
        return out_surf

    def render_glyph(
        self, width: int, height: int, triangles_2d: np.ndarray, color=(255, 255, 255), alpha: float = 1.0,
    ) -> Surface:
        """Renders 2D glyph mesh at MSAA (or direct FBO fallback) centered in ``(width, height)``."""
        if width <= 0 or height <= 0 or len(triangles_2d) < 3:
            return Surface(max(1, width), max(1, height), transparent=True)
        if not self.is_active or self._ctx is None or moderngl is None:
            return self._render_glyph_cpu(width, height, triangles_2d, color, alpha)
        try:
            self.ensure_capacity(width, height)
            ctx: Any = self._ctx
            with shared_gl_context():
                target_fbo = self._msaa_fbo if self._msaa_fbo is not None else self._resolve_fbo
                target_fbo.use()
                ctx.viewport = (0, 0, width, height)
                ctx.clear(0.0, 0.0, 0.0, 0.0)
                ctx.disable(moderngl.DEPTH_TEST)
                ctx.enable(moderngl.BLEND)
                ctx.blend_func = (moderngl.ONE, moderngl.ONE_MINUS_SRC_ALPHA)
                self._prog_glyph["u_half_res"].value = (width * 0.5, height * 0.5)
                self._prog_glyph["u_color"].value = tuple(c / 255.0 for c in color[:3]) + (float(alpha),)

                vbo = vao = None
                try:
                    vbo = ctx.buffer(triangles_2d.astype(np.float32).tobytes())
                    vao = ctx.vertex_array(self._prog_glyph, [(vbo, "2f", "in_pos")])
                    vao.render(moderngl.TRIANGLES)
                finally:
                    if vao is not None:
                        try:
                            vao.release()
                        except _GL_ERRORS:
                            pass
                    if vbo is not None:
                        try:
                            vbo.release()
                        except _GL_ERRORS:
                            pass

                if self._msaa_fbo is not None:
                    ctx.copy_framebuffer(self._resolve_fbo, self._msaa_fbo)
                out_buf = bytearray(width * height * 4)
                self._resolve_fbo.read_into(out_buf, viewport=(0, 0, width, height), components=4)
                return Surface.from_bytes(out_buf, (width, height), color_type="BGRA", alpha_type="premul", copy=False)
        except _GL_ERRORS:
            return self._render_glyph_cpu(width, height, triangles_2d, color, alpha)

    def _run_blur_tier(
        self, width: int, height: int, glow_rgb: Tuple[float, float, float], radius: float, out_alpha: float,
    ) -> Surface:
        """Runs a 2-pass separable Gaussian blur over ``_tex_resolve`` and returns a Surface."""
        ctx, prog, vao = self._ctx, self._prog_blur, self._quad_vao
        tex_w, tex_h = float(max(1, self.width)), float(max(1, self.height))
        uv_scale = (float(width) / tex_w, float(height) / tex_h)
        prog["u_uv_scale"].value = uv_scale
        prog["u_uv_max"].value = uv_scale
        for fbo, tex, direction, alpha_v in (
            (self._fbo_blur1, self._tex_resolve, (radius / tex_w, 0.0), 1.0),
            (self._fbo_blur2, self._tex_blur1, (0.0, radius / tex_h), float(out_alpha)),
        ):
            fbo.use()
            ctx.viewport = (0, 0, width, height)
            ctx.clear(0.0, 0.0, 0.0, 0.0)
            tex.use(location=0)
            prog["u_texture"].value = 0
            prog["u_direction"].value = direction
            prog["u_glow_color"].value = (*glow_rgb, alpha_v)
            prog["u_intensity"].value = 1.0
            vao.render(moderngl.TRIANGLES)

        buf = bytearray(width * height * 4)
        self._fbo_blur2.read_into(buf, viewport=(0, 0, width, height), components=4)
        return Surface.from_bytes(buf, (width, height), color_type="BGRA", alpha_type="premul", copy=False)

    def render_glyph_with_glow(
        self, width: int, height: int, triangles_2d: np.ndarray, color=(255, 255, 255),
        glow_color=(0, 229, 255), glow_radius: float = 8.0, glow_alpha: float = 0.5,
    ) -> Surface:
        """Renders 2D glyph mesh with ModernGL 16x MSAA and a multi-tier Gaussian bloom halo."""
        glyph_surf = self.render_glyph(width, height, triangles_2d, color, alpha=1.0)
        if glow_radius <= 0 or glow_alpha <= 0:
            return glyph_surf
        if not self.is_active or self._ctx is None or moderngl is None:
            return self._render_glyph_with_glow_cpu(width, height, triangles_2d, color, glow_color, glow_radius, glow_alpha)
        try:
            self.ensure_capacity(width, height)
            glow_rgb = tuple(c / 255.0 for c in glow_color[:3])
            with shared_gl_context():
                halo_surf = self._run_blur_tier(width, height, glow_rgb, float(glow_radius * 1.5), glow_alpha * 0.45)
                core_surf = self._run_blur_tier(width, height, glow_rgb, float(max(2.0, glow_radius * 0.6)), glow_alpha * 0.75)
            halo_surf.blit(core_surf, (0, 0), blend_mode=skia.BlendMode.kPlus)
            halo_surf.blit(glyph_surf, (0, 0))
            return halo_surf
        except _GL_ERRORS:
            return self._render_glyph_with_glow_cpu(width, height, triangles_2d, color, glow_color, glow_radius, glow_alpha)


_SHARED_FORMULA_RENDERER: Optional[GLFormulaRenderer] = None


def get_shared_formula_renderer(require: bool = False) -> Optional[GLFormulaRenderer]:
    """Returns the shared ModernGL Formula Renderer singleton (or None if unavailable)."""
    global _SHARED_FORMULA_RENDERER
    if not is_moderngl_available(require=require):
        return None
    if _SHARED_FORMULA_RENDERER is None:
        _SHARED_FORMULA_RENDERER = GLFormulaRenderer()
    return _SHARED_FORMULA_RENDERER
