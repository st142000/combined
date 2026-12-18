"""
ModernGL Cinematic Post-Processing Pipeline
Provides ModernGL post-processing passes for educational & scientific animations:
  • Multi-pass Gaussian Bloom & Neon Glow (bright-pass threshold + 2-pass separable blur)
  • Subtle Chromatic Aberration (wavelength separation for optical realism)
  • Cinematic Vignette (radial corner darkening)
  • ACES Film Tone Mapping & Color Grading (exposure, contrast, saturation)
  • Film Grain & Dithering (eliminates 8-bit banding on dark math backgrounds)
"""

import math
from typing import Any, Optional, Tuple, Union
import numpy as np
import skia

from engine.core import Surface
from engine.core.rect import compute_viewport_fit
from ._pp_config import PostProcessingConfig
from ._pp_context import (
    _GL_CONTEXT_LOCK,
    _GL_ERRORS,
    _cpu_post_process,
    get_hardware_render_info,
    get_shared_moderngl_context,
    is_moderngl_available,
    make_shared_context_current,
    moderngl,
    release_shared_context,
    set_window_gl_sharing,
    shared_gl_context,
)
from ._pp_shaders import (
    _BLOOM_DOWNSAMPLE_FRAG_SRC,
    _BLOOM_UPSAMPLE_FRAG_SRC,
    _COMPOSITE_FRAG_SRC,
    _QUAD_VERT_SRC,
)
from .dof import apply_depth_of_field
from .grain import draw_film_grain

__all__ = [
    "CinematicPostProcessor",
    "PostProcessingConfig",
    "_GL_CONTEXT_LOCK",
    "_cpu_post_process",
    "get_hardware_render_info",
    "get_shared_moderngl_context",
    "is_moderngl_available",
    "make_shared_context_current",
    "release_shared_context",
    "set_window_gl_sharing",
    "shared_gl_context",
]


class CinematicPostProcessor:
    """
    Hardware-accelerated cinematic post-processing pipeline for Skia surfaces.
    Uses ModernGL offscreen Framebuffers (FBO) and GLSL fragment shaders.
    """

    def __init__(
        self,
        width: int = 1920,
        height: int = 1080,
        config: Optional[PostProcessingConfig] = None,
    ):
        """Initializes offscreen ModernGL FBOs and post-processing shader programs."""
        self.width = int(width)
        self.height = int(height)
        self.config = config or PostProcessingConfig.cinematic()
        self.is_active = False

        self._ctx = None
        self._quad_vbo = None
        self._quad_vao_down = None
        self._quad_vao_up = None
        self._quad_vao_comp = None
        self._prog_down = None
        self._prog_up = None
        self._prog_comp = None
        self._tex_base = None
        self._tex_emissive = None
        self._emissive_tex_size = (0, 0)
        self._emissive_swizzle = "RGBA"
        self._emissive_buf = None
        self._tex_depth = None
        self._depth_tex_size = (0, 0)
        self._depth_tex_dtype = None
        self._down_texs = []
        self._down_fbos = []
        self._up_texs = []
        self._up_fbos = []
        self._mip_sizes = []
        self._tex_out = None
        self._fbo_out = None
        self._upload_buf = None
        self._base_tex_size = (0, 0)
        self._base_swizzle = "RGBA"
        self._init_moderngl()

    def _init_moderngl(self):
        """Initializes ModernGL context, shader programs, VAOs, and FBO buffers."""
        if not self.config.enabled or moderngl is None:
            self.is_active = False
            return
        try:
            with shared_gl_context():
                self._ctx = get_shared_moderngl_context(require=False)
                if self._ctx is None:
                    self.is_active = False
                    return
                quad_data = np.array([
                    -1.0, -1.0, 0.0, 0.0, 1.0, -1.0, 1.0, 0.0, -1.0, 1.0, 0.0, 1.0,
                    -1.0, 1.0, 0.0, 1.0, 1.0, -1.0, 1.0, 0.0, 1.0, 1.0, 1.0, 1.0,
                ], dtype="f4")
                self._quad_vbo = self._ctx.buffer(quad_data.tobytes())
                self._prog_down = self._ctx.program(vertex_shader=_QUAD_VERT_SRC, fragment_shader=_BLOOM_DOWNSAMPLE_FRAG_SRC)
                self._quad_vao_down = self._ctx.vertex_array(self._prog_down, [(self._quad_vbo, "2f 2f", "in_vert", "in_uv")])
                self._prog_up = self._ctx.program(vertex_shader=_QUAD_VERT_SRC, fragment_shader=_BLOOM_UPSAMPLE_FRAG_SRC)
                self._quad_vao_up = self._ctx.vertex_array(self._prog_up, [(self._quad_vbo, "2f 2f", "in_vert", "in_uv")])
                self._prog_comp = self._ctx.program(vertex_shader=_QUAD_VERT_SRC, fragment_shader=_COMPOSITE_FRAG_SRC)
                self._quad_vao_comp = self._ctx.vertex_array(self._prog_comp, [(self._quad_vbo, "2f 2f", "in_vert", "in_uv")])
                self._allocate_buffers()
                self.is_active = True
        except _GL_ERRORS:
            self.is_active = False

    def _make_bloom_target(self, size: Tuple[int, int]):
        """Allocates an RGBA16F (with RGBA8 fallback) clamped texture + FBO for bloom mips."""
        try:
            tex = self._ctx.texture(size, 4, dtype="f2")
            tex.filter = (moderngl.LINEAR, moderngl.LINEAR)
            tex.repeat_x = False
            tex.repeat_y = False
            fbo = self._ctx.framebuffer(color_attachments=[tex])
            return tex, fbo
        except _GL_ERRORS:
            tex = self._ctx.texture(size, 4)
            tex.filter = (moderngl.LINEAR, moderngl.LINEAR)
            tex.repeat_x = False
            tex.repeat_y = False
            fbo = self._ctx.framebuffer(color_attachments=[tex])
            return tex, fbo

    def _allocate_buffers(self):
        """Allocates or resizes offscreen ModernGL textures, 4-level bloom pyramid, and FBOs."""
        if self._ctx is None or moderngl is None:
            return
        W, H = self.width, self.height
        self._release_buffers()
        self._ensure_base_texture(W, H)

        self._mip_sizes = []
        mw, mh = W, H
        for _ in range(4):
            mw, mh = max(1, mw // 2), max(1, mh // 2)
            self._mip_sizes.append((mw, mh))
            tex, fbo = self._make_bloom_target((mw, mh))
            self._down_texs.append(tex)
            self._down_fbos.append(fbo)

        for idx in range(3):
            tex, fbo = self._make_bloom_target(self._mip_sizes[idx])
            self._up_texs.append(tex)
            self._up_fbos.append(fbo)

        tex_out = self._ctx.texture((W, H), 4)
        tex_out.filter = (moderngl.LINEAR, moderngl.LINEAR)
        self._tex_out = tex_out
        self._fbo_out = self._ctx.framebuffer(color_attachments=[tex_out])

    def _ensure_emissive_texture(self, in_w: int, in_h: int):
        """Ensures selective emissive mask upload texture & staging buffer match source size."""
        if self._ctx is None or moderngl is None:
            return
        in_w, in_h = max(1, int(in_w)), max(1, int(in_h))
        if self._tex_emissive is not None and self._emissive_tex_size == (in_w, in_h):
            return
        if self._tex_emissive is not None:
            try:
                self._tex_emissive.release()
            except _GL_ERRORS:
                pass
        self._tex_emissive = self._ctx.texture((in_w, in_h), 4)
        self._tex_emissive.filter = (moderngl.LINEAR, moderngl.LINEAR)
        self._tex_emissive.repeat_x = False
        self._tex_emissive.repeat_y = False
        self._emissive_tex_size = (in_w, in_h)
        self._emissive_buf = bytearray(in_w * in_h * 4)
        self._emissive_swizzle = "RGBA"

    def _ensure_base_texture(self, in_w: int, in_h: int):
        """Ensures input upload texture & staging buffer match source surface size (e.g. SSAA)."""
        if self._ctx is None or moderngl is None:
            return
        in_w, in_h = max(1, int(in_w)), max(1, int(in_h))
        if self._tex_base is not None and self._base_tex_size == (in_w, in_h):
            return
        if self._tex_base is not None:
            try:
                self._tex_base.release()
            except _GL_ERRORS:
                pass
        self._tex_base = self._ctx.texture((in_w, in_h), 4)
        self._tex_base.filter = (moderngl.LINEAR, moderngl.LINEAR)
        self._base_tex_size = (in_w, in_h)
        self._upload_buf = bytearray(in_w * in_h * 4)
        self._base_swizzle = "RGBA"

    def _release_buffers(self):
        """Releases ModernGL textures and framebuffers."""
        for lst_attr in ("_down_fbos", "_down_texs", "_up_fbos", "_up_texs"):
            items = getattr(self, lst_attr, [])
            for item in items:
                if item is not None:
                    try:
                        item.release()
                    except _GL_ERRORS:
                        pass
            setattr(self, lst_attr, [])
        self._mip_sizes = []
        attrs = ("_fbo_out", "_tex_base", "_tex_emissive", "_tex_depth", "_tex_out")
        for attr in attrs:
            item = getattr(self, attr, None)
            if item is not None:
                try:
                    item.release()
                except _GL_ERRORS:
                    pass
                setattr(self, attr, None)
        self._upload_buf = None
        self._emissive_buf = None
        self._base_tex_size = (0, 0)
        self._emissive_tex_size = (0, 0)
        self._depth_tex_size = (0, 0)
        self._depth_tex_dtype = None

    def resize(self, width: int, height: int):
        """Updates buffer sizes if scene resolution changes."""
        if int(width) == self.width and int(height) == self.height:
            return
        self.width, self.height = int(width), int(height)
        if self.is_active:
            with shared_gl_context():
                self._allocate_buffers()

    def _safe_set_uniform(self, prog, name: str, value: Any):
        """Sets a GLSL uniform safely if it exists in the compiled program."""
        if name in prog:
            prog[name].value = value

    def _run_bloom_passes(self, res_sc: float, has_emissive: bool = False) -> None:
        """Executes 4-level anti-firefly downsample & tent-upsample bloom pyramid."""
        cfg = self.config
        if not self._down_fbos or not self._up_fbos:
            return
        src_tex = self._tex_emissive if (has_emissive and self._tex_emissive is not None) else self._tex_base
        src_w, src_h = self._emissive_tex_size if (has_emissive and self._tex_emissive is not None) else self._base_tex_size
        src_w, src_h = max(1, src_w), max(1, src_h)

        # 1. Downsample chain (1/2 -> 1/4 -> 1/8 -> 1/16)
        cur_tex = src_tex
        cur_w, cur_h = src_w, src_h
        for idx, (fbo, (mw, mh)) in enumerate(zip(self._down_fbos, self._mip_sizes)):
            fbo.use()
            self._ctx.viewport = (0, 0, mw, mh)
            cur_tex.use(location=0)
            self._safe_set_uniform(self._prog_down, "u_texture", 0)
            self._safe_set_uniform(self._prog_down, "u_texel_size", (1.0 / cur_w, 1.0 / cur_h))
            self._safe_set_uniform(self._prog_down, "u_is_first_pass", 1 if idx == 0 else 0)
            self._safe_set_uniform(self._prog_down, "u_selective", 1 if has_emissive else 0)
            self._safe_set_uniform(self._prog_down, "u_threshold", float(cfg.bloom_threshold))
            self._safe_set_uniform(self._prog_down, "u_soft_knee", float(cfg.bloom_knee))
            self._quad_vao_down.render()
            cur_tex = self._down_texs[idx]
            cur_w, cur_h = mw, mh

        # 2. Upsample & accumulate chain (1/16 -> 1/8 -> 1/4 -> 1/2)
        scatter = float(getattr(cfg, "bloom_spread", 0.72))
        filter_radius = max(0.25, float(cfg.bloom_radius) * max(0.5, res_sc))
        halation = float(getattr(cfg, "halation", 0.0))
        low_tex = self._down_texs[3]
        low_w, low_h = self._mip_sizes[3]
        for idx in (2, 1, 0):
            mw, mh = self._mip_sizes[idx]
            self._up_fbos[idx].use()
            self._ctx.viewport = (0, 0, mw, mh)
            low_tex.use(location=0)
            self._down_texs[idx].use(location=1)
            self._safe_set_uniform(self._prog_up, "u_texture", 0)
            self._safe_set_uniform(self._prog_up, "u_higher_mip", 1)
            self._safe_set_uniform(self._prog_up, "u_texel_size", (1.0 / max(1, low_w), 1.0 / max(1, low_h)))
            self._safe_set_uniform(self._prog_up, "u_filter_radius", filter_radius)
            self._safe_set_uniform(self._prog_up, "u_scatter", scatter)
            self._safe_set_uniform(self._prog_up, "u_halation", halation if idx == 2 else 0.0)
            self._quad_vao_up.render()
            low_tex = self._up_texs[idx]
            low_w, low_h = mw, mh

    def _set_composite_uniforms(
        self, time_sec: float, output_bgra: bool, preserve_alpha: bool, res_sc: float, has_depth: bool = False
    ) -> None:
        """Uploads grading, DoF, grain, wipe, and SSAA uniforms to composite shader."""
        cfg, W, H = self.config, self.width, self.height
        in_w, in_h = self._base_tex_size if self._base_tex_size[0] > 0 else (W, H)
        uniforms = {
            "u_texture": 0, "u_bloom_texture": 1, "u_depth_texture": 2,
            "u_use_depth_map": 1 if has_depth else 0,
            "u_enable_bloom": 1 if cfg.bloom else 0,
            "u_bloom_intensity": float(cfg.bloom_intensity),
            "u_bloom_saturation": float(getattr(cfg, "bloom_saturation", 1.08)),
            "u_chromatic_aberration": float(cfg.chromatic_aberration),
            "u_enable_vignette": 1 if cfg.vignette else 0,
            "u_vignette_intensity": float(cfg.vignette_intensity),
            "u_vignette_roundness": float(cfg.vignette_roundness),
            "u_exposure": float(cfg.exposure), "u_contrast": float(cfg.contrast), "u_saturation": float(cfg.saturation),
            "u_enable_aces": 1 if cfg.aces_tone_mapping else 0,
            "u_aces_white_preserve": 1 if getattr(cfg, "aces_white_preserve", True) else 0,
            "u_film_grain": float(cfg.film_grain),
            "u_enable_dof": 1 if getattr(cfg, "dof", False) else 0,
            "u_dof_focus": float(getattr(cfg, "dof_focus_depth", 0.55)),
            "u_dof_range": float(getattr(cfg, "dof_focal_range", 0.22)),
            "u_dof_max_blur": float(getattr(cfg, "dof_max_blur", 14.0)) * res_sc,
            "u_dof_angle": float(getattr(cfg, "dof_angle_deg", 0.0)),
            "u_dof_bokeh_boost": float(getattr(cfg, "dof_bokeh_boost", 1.4)),
            "u_dof_blades": int(getattr(cfg, "dof_aperture_blades", 6)),
            "u_dir_blur": float(getattr(cfg, "directional_blur", 0.0)) * res_sc,
            "u_dir_blur_angle": float(getattr(cfg, "directional_blur_angle", 0.0)),
            "u_radial_blur": float(getattr(cfg, "radial_blur", 0.0)),
            "u_radial_blur_center": tuple(float(v) for v in getattr(cfg, "radial_blur_center", (0.5, 0.5))[:2]),
            "u_motion_blur_samples": int(getattr(cfg, "motion_blur_samples", 12)),
            "u_split_wipe": 1 if getattr(cfg, "split_wipe", False) else 0,
            "u_split_wipe_pos": float(getattr(cfg, "split_wipe_pos", 0.5)),
            "u_time": float(time_sec), "u_resolution": (float(W), float(H)),
            "u_output_bgra": 1 if output_bgra else 0, "u_preserve_alpha": 1 if preserve_alpha else 0,
            "u_ssaa_ratio": (float(in_w) / max(1, W), float(in_h) / max(1, H)),
            "u_base_texel_size": (1.0 / max(1, in_w), 1.0 / max(1, in_h)),
        }
        for name, val in uniforms.items():
            self._safe_set_uniform(self._prog_comp, name, val)

    def _upload_emissive_surface(self, emissive_surface: Any) -> bool:
        """Uploads optional selective emissive Surface pixels into ``_tex_emissive``."""
        if emissive_surface is None:
            return False
        ew, eh = emissive_surface.get_size() if hasattr(emissive_surface, "get_size") else (self.width, self.height)
        self._ensure_emissive_texture(ew, eh)
        if self._tex_emissive is None:
            return False
        if hasattr(emissive_surface, "read_pixels") and self._emissive_buf is not None and len(self._emissive_buf) == ew * eh * 4:
            emissive_surface.read_pixels(self._emissive_buf, color_type="BGRA")
            if self._emissive_swizzle != "BGRA":
                self._tex_emissive.swizzle = "BGRA"
                self._emissive_swizzle = "BGRA"
            self._tex_emissive.write(self._emissive_buf)
            return True
        if hasattr(emissive_surface, "to_bytes"):
            if self._emissive_swizzle != "RGBA":
                self._tex_emissive.swizzle = "RGBA"
                self._emissive_swizzle = "RGBA"
            self._tex_emissive.write(emissive_surface.to_bytes("RGBA"))
            return True
        return False

    def _upload_depth_map(self, depth_map: Any) -> bool:
        """Uploads a normalized ``(H, W)`` float32 depth array or ``Surface`` for GPU DoF."""
        if depth_map is None or self._ctx is None:
            return False
        if isinstance(depth_map, np.ndarray):
            arr = np.asarray(depth_map, dtype=np.float32)
            if arr.ndim == 3:
                arr = arr[:, :, 0]
            dh, dw = int(arr.shape[0]), int(arr.shape[1])
            if dw < 1 or dh < 1:
                return False
            if self._tex_depth is None or self._depth_tex_size != (dw, dh) or self._depth_tex_dtype != "f4":
                if self._tex_depth is not None:
                    try:
                        self._tex_depth.release()
                    except _GL_ERRORS:
                        pass
                self._tex_depth = self._ctx.texture((dw, dh), 1, dtype="f4")
                self._tex_depth.filter = (moderngl.LINEAR, moderngl.LINEAR)
                self._tex_depth.repeat_x = False
                self._tex_depth.repeat_y = False
                self._depth_tex_size = (dw, dh)
                self._depth_tex_dtype = "f4"
            self._tex_depth.write(np.ascontiguousarray(arr, dtype=np.float32).tobytes())
            return True
        if hasattr(depth_map, "get_size") and hasattr(depth_map, "to_bytes"):
            dw, dh = depth_map.get_size()
            if self._tex_depth is None or self._depth_tex_size != (dw, dh) or self._depth_tex_dtype != "u1":
                if self._tex_depth is not None:
                    try:
                        self._tex_depth.release()
                    except _GL_ERRORS:
                        pass
                self._tex_depth = self._ctx.texture((dw, dh), 4)
                self._tex_depth.filter = (moderngl.LINEAR, moderngl.LINEAR)
                self._tex_depth.repeat_x = False
                self._tex_depth.repeat_y = False
                self._depth_tex_size = (dw, dh)
                self._depth_tex_dtype = "u1"
            self._tex_depth.write(depth_map.to_bytes("RGBA"))
            return True
        return False

    def _render_passes(
        self,
        raw_pixels: Union[bytes, bytearray, memoryview],
        time_sec: float = 0.0,
        input_bgra: bool = False,
        output_bgra: bool = False,
        preserve_alpha: bool = False,
        has_emissive: bool = False,
        has_depth: bool = False,
    ):
        """Executes the multi-pass ModernGL post-processing pipeline."""
        W, H = self.width, self.height
        target_swizzle = "BGRA" if input_bgra else "RGBA"
        if self._base_swizzle != target_swizzle:
            self._tex_base.swizzle = target_swizzle
            self._base_swizzle = target_swizzle
        self._tex_base.write(raw_pixels)

        canon_w, canon_h = (1080.0, 1920.0) if H > W else (1920.0, 1080.0)
        res_sc = compute_viewport_fit(W, H, canon_w, canon_h)[0]
        if self.config.bloom:
            self._run_bloom_passes(res_sc, has_emissive=has_emissive)

        self._fbo_out.use()
        self._ctx.viewport = (0, 0, W, H)
        self._tex_base.use(location=0)
        if self.config.bloom and self._up_texs:
            self._up_texs[0].use(location=1)
        if has_depth and self._tex_depth is not None:
            self._tex_depth.use(location=2)
        self._set_composite_uniforms(time_sec, output_bgra, preserve_alpha, res_sc, has_depth=has_depth)
        self._quad_vao_comp.render()

    def _process_surface_cpu(
        self,
        surface: Any,
        time_sec: float = 0.0,
        emissive_surface: Optional[Any] = None,
    ) -> Any:
        """High-performance CPU post-processing fallback using native Skia image filters and shaders."""
        if not isinstance(surface, Surface):
            return surface
        cfg = self.config
        W, H = surface.get_size()
        out_surf = surface.copy()

        if cfg.bloom and cfg.bloom_intensity > 0.01:
            bloom_src = emissive_surface if emissive_surface is not None else surface
            snap = bloom_src.surface.makeImageSnapshot()
            base_r = max(1.0, float(cfg.bloom_radius))
            for mult_r, weight in ((base_r * 1.2, 0.55), (base_r * 4.0, 0.35), (base_r * 10.0, 0.20)):
                blur_paint = skia.Paint(
                    ImageFilter=skia.ImageFilters.Blur(mult_r, mult_r),
                    BlendMode=skia.BlendMode.kPlus,
                )
                blur_paint.setAlpha(int(min(255, 255 * cfg.bloom_intensity * weight)))
                out_surf.canvas.drawImage(snap, 0.0, 0.0, paint=blur_paint)

        if cfg.vignette and cfg.vignette_intensity > 0.01:
            cx, cy = W * 0.5, H * 0.5
            vig_paint = skia.Paint(BlendMode=skia.BlendMode.kMultiply)
            v_alpha = int(min(255, 255 * cfg.vignette_intensity))
            vig_paint.setShader(skia.GradientShader.MakeRadial(
                center=skia.Point(cx, cy), radius=math.hypot(cx, cy),
                colors=[skia.ColorSetARGB(255, 255, 255, 255), skia.ColorSetARGB(255, 255 - v_alpha, 255 - v_alpha, 255 - v_alpha)],
                positions=[0.4, 1.0],
            ))
            out_surf.canvas.drawRect(skia.Rect(0, 0, W, H), vig_paint)

        if getattr(cfg, "dof", False) and getattr(cfg, "dof_max_blur", 0.0) > 0.5:
            apply_depth_of_field(
                out_surf, focus_y=float(getattr(cfg, "dof_focus_depth", 0.55)),
                focal_range=float(getattr(cfg, "dof_focal_range", 0.22)), max_blur=float(getattr(cfg, "dof_max_blur", 14.0)),
                angle_deg=float(getattr(cfg, "dof_angle_deg", 0.0)), bokeh_boost=float(getattr(cfg, "dof_bokeh_boost", 1.4)),
                aperture_blades=int(getattr(cfg, "dof_aperture_blades", 6)),
            )
        if cfg.film_grain > 0.0001:
            draw_film_grain(out_surf.canvas, rect=skia.Rect(0, 0, W, H), intensity=cfg.film_grain, time_sec=time_sec)
        return out_surf

    def _upload_and_render(
        self,
        surface: Any,
        time_sec: float = 0.0,
        output_bgra: bool = False,
        output_size: Optional[Tuple[int, int]] = None,
        preserve_alpha: Optional[bool] = None,
        emissive_surface: Optional[Any] = None,
        depth_map: Optional[Any] = None,
    ):
        """Uploads a Surface or raw RGBA buffer and runs GPU passes."""
        in_w, in_h = surface.get_size() if hasattr(surface, "get_size") else (self.width, self.height)
        out_w, out_h = output_size if output_size is not None else (in_w, in_h)
        if out_w != self.width or out_h != self.height:
            self.resize(out_w, out_h)
        if self._base_tex_size != (in_w, in_h):
            self._ensure_base_texture(in_w, in_h)
        eff_preserve = bool(getattr(surface, "transparent", False)) if preserve_alpha is None else bool(preserve_alpha)
        has_emissive = self._upload_emissive_surface(emissive_surface) if self.config.bloom else False
        has_depth = self._upload_depth_map(depth_map) if getattr(self.config, "dof", False) else False

        if hasattr(surface, "read_pixels") and self._upload_buf is not None and len(self._upload_buf) == in_w * in_h * 4:
            surface.read_pixels(self._upload_buf, color_type="BGRA")
            self._render_passes(
                self._upload_buf, time_sec=time_sec, input_bgra=True,
                output_bgra=output_bgra, preserve_alpha=eff_preserve,
                has_emissive=has_emissive, has_depth=has_depth,
            )
        elif hasattr(surface, "to_bytes"):
            self._render_passes(
                surface.to_bytes("RGBA"), time_sec=time_sec, input_bgra=False,
                output_bgra=output_bgra, preserve_alpha=eff_preserve,
                has_emissive=has_emissive, has_depth=has_depth,
            )
        else:
            self._render_passes(
                bytes(surface), time_sec=time_sec, input_bgra=False,
                output_bgra=output_bgra, preserve_alpha=eff_preserve,
                has_emissive=has_emissive, has_depth=has_depth,
            )

    @staticmethod
    def _surface_to_bgra_into(surface: Any, dst_buf: bytearray) -> bool:
        """Copies a surface into ``dst_buf`` in BGRA byte order."""
        if hasattr(surface, "read_pixels"):
            return bool(surface.read_pixels(dst_buf, color_type="BGRA"))
        raw = surface.to_bytes("BGRA") if hasattr(surface, "to_bytes") else bytes(surface)
        dst_buf[:len(raw)] = raw
        return True

    def process_surface(
        self,
        surface: Any,
        time_sec: float = 0.0,
        output_size: Optional[Tuple[int, int]] = None,
        preserve_alpha: Optional[bool] = None,
        emissive_surface: Optional[Any] = None,
        depth_map: Optional[Any] = None,
    ) -> Any:
        """Processes a Surface through GPU ModernGL if active, else CPU Skia fallback."""
        if not self.config.enabled:
            return surface
        if not self.is_active:
            return self._process_surface_cpu(surface, time_sec, emissive_surface=emissive_surface)
        try:
            with shared_gl_context():
                self._upload_and_render(
                    surface, time_sec=time_sec, output_bgra=True,
                    output_size=output_size, preserve_alpha=preserve_alpha,
                    emissive_surface=emissive_surface, depth_map=depth_map,
                )
                out_buf = bytearray(self.width * self.height * 4)
                self._fbo_out.read_into(out_buf, components=4)
            return Surface.from_bytes(out_buf, self.width, self.height, color_type="BGRA", alpha_type="premul", copy=False)
        except _GL_ERRORS:
            return self._process_surface_cpu(surface, time_sec, emissive_surface=emissive_surface)

    def process_to_bgra_into(
        self,
        surface: Any,
        dst_buf: bytearray,
        time_sec: float = 0.0,
        output_size: Optional[Tuple[int, int]] = None,
        preserve_alpha: Optional[bool] = None,
        emissive_surface: Optional[Any] = None,
        depth_map: Optional[Any] = None,
    ) -> bool:
        """Processes a Surface and writes 32-bit BGRA pixels directly into ``dst_buf``."""
        if not self.config.enabled:
            return self._surface_to_bgra_into(surface, dst_buf)
        if not self.is_active:
            return self._surface_to_bgra_into(
                self._process_surface_cpu(surface, time_sec, emissive_surface=emissive_surface), dst_buf
            )
        try:
            with shared_gl_context():
                self._upload_and_render(
                    surface, time_sec=time_sec, output_bgra=True,
                    output_size=output_size, preserve_alpha=preserve_alpha,
                    emissive_surface=emissive_surface, depth_map=depth_map,
                )
                self._fbo_out.read_into(dst_buf, components=4)
            return True
        except _GL_ERRORS:
            return self._surface_to_bgra_into(
                self._process_surface_cpu(surface, time_sec, emissive_surface=emissive_surface), dst_buf
            )

    def process_to_rgba_bytes(
        self,
        surface: Any,
        time_sec: float = 0.0,
        output_size: Optional[Tuple[int, int]] = None,
        preserve_alpha: Optional[bool] = None,
        emissive_surface: Optional[Any] = None,
        depth_map: Optional[Any] = None,
    ) -> bytes:
        """Processes a Surface and returns raw 32-bit RGBA bytes."""
        if not self.config.enabled:
            return surface.to_bytes("RGBA") if hasattr(surface, "to_bytes") else bytes(surface)
        if not self.is_active:
            res = self._process_surface_cpu(surface, time_sec, emissive_surface=emissive_surface)
            return res.to_bytes("RGBA") if hasattr(res, "to_bytes") else bytes(res)
        try:
            with shared_gl_context():
                self._upload_and_render(
                    surface, time_sec=time_sec, output_bgra=False,
                    output_size=output_size, preserve_alpha=preserve_alpha,
                    emissive_surface=emissive_surface, depth_map=depth_map,
                )
                return self._fbo_out.read(components=4)
        except _GL_ERRORS:
            res = self._process_surface_cpu(surface, time_sec, emissive_surface=emissive_surface)
            return res.to_bytes("RGBA") if hasattr(res, "to_bytes") else bytes(res)

    def destroy(self):
        """Releases all OpenGL resources."""
        with shared_gl_context():
            self._release_buffers()
            for attr in ("_quad_vao_down", "_quad_vao_up", "_quad_vao_comp", "_quad_vbo", "_prog_down", "_prog_up", "_prog_comp"):
                item = getattr(self, attr, None)
                if item is not None:
                    try:
                        item.release()
                    except _GL_ERRORS:
                        pass
                    setattr(self, attr, None)
            self.is_active = False
