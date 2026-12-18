"""
Google Skia Video Engine — Broadcast-Grade Temporal Motion Blur Subsystem.
Simulates physical 180° rotary shutters and digital camera exposure integration
via stratified subframe temporal accumulation in linear-light GPU float16 space
(with automatic CPU Skia fallback when ModernGL is unavailable).
"""

from dataclasses import dataclass
import math
from typing import List, Tuple, Optional, Union, Sequence, Any
import skia
import numpy as np

try:
    import moderngl
except ImportError:
    moderngl = None

from engine.shaders.postprocessing import (
    get_shared_moderngl_context,
    shared_gl_context,
)

__all__ = ["MotionBlurConfig", "TemporalMotionBlur"]


_MB_QUAD_VERT_SRC = """#version 330 core
in vec2 in_vert;
in vec2 in_uv;
out vec2 v_uv;
void main() {
    v_uv = in_uv;
    gl_Position = vec4(in_vert, 0.0, 1.0);
}
"""

_MB_ACCUM_FRAG_SRC = """#version 330 core
uniform sampler2D u_texture;
uniform float u_weight;
in vec2 v_uv;
out vec4 fragColor;

void main() {
    vec4 s = texture(u_texture, v_uv);
    float a = clamp(s.a, 0.0, 1.0);
    vec3 straight_srgb = (a > 1e-4) ? clamp(s.rgb / a, 0.0, 1.0) : vec3(0.0);
    // Exact IEC 61966-2-1 sRGB -> Linear EOTF
    vec3 low = straight_srgb / 12.92;
    vec3 high = pow((straight_srgb + 0.055) / 1.055, vec3(2.4));
    vec3 lin_rgb = mix(high, low, lessThanEqual(straight_srgb, vec3(0.04045)));
    fragColor = vec4(lin_rgb * a * u_weight, a * u_weight);
}
"""

_MB_RESOLVE_FRAG_SRC = """#version 330 core
uniform sampler2D u_accum_tex;
in vec2 v_uv;
out vec4 fragColor;

void main() {
    vec4 acc = texture(u_accum_tex, v_uv);
    float a = clamp(acc.a, 0.0, 1.0);
    vec3 lin = (a > 1e-4) ? clamp(acc.rgb / a, 0.0, 1.0) : vec3(0.0);
    // Exact Linear -> sRGB OETF
    vec3 low = lin * 12.92;
    vec3 high = 1.055 * pow(lin, vec3(1.0 / 2.4)) - 0.055;
    vec3 out_srgb = clamp(mix(high, low, lessThanEqual(lin, vec3(0.0031308))), 0.0, 1.0);
    vec3 premul = out_srgb * a;
    // Output native Skia premultiplied BGRA
    fragColor = vec4(premul.b, premul.g, premul.r, a);
}
"""


@dataclass
class MotionBlurConfig:
    """
    Configuration parameters for Temporal Subframe Motion Blur.

    Attributes:
        enabled: Whether motion blur accumulation is active.
        samples: Number of temporal subframe samples (typically 4, 8, 12, 16, or 24).
                 8 samples provides pristine filmic quality; 16 provides ultra-smooth slow motion.
        shutter_angle: Shutter exposure angle in degrees.
                       180.0 = Standard cinema rotary shutter (0.5 frame exposure time).
                       90.0  = Crisp action shutter (Saving Private Ryan / high-speed action).
                       270.0 = Cinematic dream / long exposure.
                       360.0 = Full continuous exposure (light trails / smear).
        shutter_phase: Shutter timing offset relative to nominal frame center:
                       0.0   = Centered shutter [-half_exp, +half_exp] (Industry Standard).
                       -1.0  = Trailing shutter [-full_exp, 0] (Motion trails behind object).
                       +1.0  = Leading shutter [0, +full_exp] (Motion streaks forward).
        curve: Weighting curve across exposure window:
               'gaussian' = Natural optical falloff (smooth, zero stepping artifacts).
               'box'      = Uniform mechanical shutter (equal exposure weight).
               'triangle' = Bartlett window (linear falloff from center).
        sigma: Spread factor for Gaussian curve (default 0.45).
    """
    enabled: bool = False
    samples: int = 8
    shutter_angle: float = 180.0
    shutter_phase: float = 0.0
    curve: str = "gaussian"
    sigma: float = 0.45

    @classmethod
    def cinema(cls, samples: int = 8) -> "MotionBlurConfig":
        """Standard Hollywood 180° rotary shutter with Gaussian optical dispersion."""
        return cls(enabled=True, samples=samples, shutter_angle=180.0, shutter_phase=0.0, curve="gaussian")

    @classmethod
    def action(cls, samples: int = 6) -> "MotionBlurConfig":
        """Crisp 90° sports/combat shutter with reduced motion smear."""
        return cls(enabled=True, samples=samples, shutter_angle=90.0, shutter_phase=0.0, curve="box")

    @classmethod
    def dream(cls, samples: int = 16) -> "MotionBlurConfig":
        """Extended 360° shutter with trailing light trails."""
        return cls(enabled=True, samples=samples, shutter_angle=360.0, shutter_phase=-1.0, curve="gaussian")

    @classmethod
    def fast(cls) -> "MotionBlurConfig":
        """Lightweight 4-sample preview configuration."""
        return cls(enabled=True, samples=4, shutter_angle=180.0, shutter_phase=0.0, curve="gaussian")


class TemporalMotionBlur:
    """
    High-performance linear-light subframe compositor.
    Integrates stratified shutter subframes in GPU RGBA16F linear light (ModernGL)
    with seamless CPU Skia fallback when ModernGL is unavailable.
    """

    def __init__(self, config: Optional[MotionBlurConfig] = None, use_gl: bool = True):
        """Initializes subframe sample weights and optional GPU RGBA16F accumulation state."""
        self.config = config or MotionBlurConfig()
        self._samples_cache: Optional[List[Tuple[float, float]]] = None
        self._cached_key = None
        self._acc_surface: Optional[skia.Surface] = None
        self._blend_paint: Optional[skia.Paint] = None
        self._copy_paint: Optional[skia.Paint] = skia.Paint(BlendMode=skia.BlendMode.kSrc)

        # GPU linear-light RGBA16F accumulation state
        self._use_gl_pref = bool(use_gl)
        self.is_gl_active = False
        self._ctx = None
        self._gl_w = 0
        self._gl_h = 0
        self._quad_vbo = None
        self._prog_accum = None
        self._prog_resolve = None
        self._vao_accum = None
        self._vao_resolve = None
        self._tex_sub = None
        self._tex_accum = None
        self._fbo_accum = None
        self._tex_out = None
        self._fbo_out = None
        self._io_buf: Optional[bytearray] = None
        self._bgra_info: Optional[skia.ImageInfo] = None

        if self._use_gl_pref:
            self._init_gl()

    def _init_gl(self):
        """Initializes ModernGL shaders & VAOs for linear-light RGBA16F blending."""
        if moderngl is None:
            self.is_gl_active = False
            return
        try:
            ctx = get_shared_moderngl_context(require=False)
            if ctx is None:
                return
            with shared_gl_context():
                probe_tex = ctx.texture((4, 4), 4, dtype="f2")
                probe_fbo = ctx.framebuffer(color_attachments=[probe_tex])
                probe_fbo.release()
                probe_tex.release()

                quad_data = np.array([
                    -1.0, -1.0, 0.0, 0.0,
                     1.0, -1.0, 1.0, 0.0,
                    -1.0,  1.0, 0.0, 1.0,
                    -1.0,  1.0, 0.0, 1.0,
                     1.0, -1.0, 1.0, 0.0,
                     1.0,  1.0, 1.0, 1.0,
                ], dtype="f4")
                self._quad_vbo = ctx.buffer(quad_data.tobytes())
                self._prog_accum = ctx.program(vertex_shader=_MB_QUAD_VERT_SRC, fragment_shader=_MB_ACCUM_FRAG_SRC)
                self._vao_accum = ctx.vertex_array(self._prog_accum, [(self._quad_vbo, "2f 2f", "in_vert", "in_uv")])
                self._prog_resolve = ctx.program(vertex_shader=_MB_QUAD_VERT_SRC, fragment_shader=_MB_RESOLVE_FRAG_SRC)
                self._vao_resolve = ctx.vertex_array(self._prog_resolve, [(self._quad_vbo, "2f 2f", "in_vert", "in_uv")])
            self._ctx = ctx
            self.is_gl_active = True
        except (moderngl.Error, RuntimeError, ValueError, OSError):
            self.is_gl_active = False

    def _release_gl_targets(self, _locked: bool = False):
        """Releases allocated ModernGL framebuffers, textures, and pixel readback buffers."""
        targets = (self._fbo_accum, self._fbo_out, self._tex_sub, self._tex_accum, self._tex_out)
        if any(item is not None for item in targets):
            gl_err = (RuntimeError, AttributeError, moderngl.Error) if moderngl is not None else (RuntimeError, AttributeError)
            ctx_mgr = shared_gl_context() if (not _locked and self._ctx is not None) else None
            if ctx_mgr is not None:
                with ctx_mgr:
                    for item in targets:
                        if item is not None:
                            try:
                                item.release()
                            except gl_err:
                                pass
            else:
                for item in targets:
                    if item is not None:
                        try:
                            item.release()
                        except gl_err:
                            pass
        self._fbo_accum = self._fbo_out = None
        self._tex_sub = self._tex_accum = self._tex_out = None
        self._io_buf = None
        self._bgra_info = None
        self._gl_w = 0
        self._gl_h = 0

    def destroy(self):
        """Releases ModernGL motion-blur accumulation resources."""
        gl_err = (RuntimeError, AttributeError, moderngl.Error) if moderngl is not None else (RuntimeError, AttributeError)
        shaders_and_vaos = (self._vao_accum, self._vao_resolve, self._quad_vbo, self._prog_accum, self._prog_resolve)
        if self._ctx is not None:
            with shared_gl_context():
                self._release_gl_targets(_locked=True)
                for item in shaders_and_vaos:
                    if item is not None:
                        try:
                            item.release()
                        except gl_err:
                            pass
        else:
            self._release_gl_targets(_locked=True)
            for item in shaders_and_vaos:
                if item is not None:
                    try:
                        item.release()
                    except gl_err:
                        pass
        self._vao_accum = self._vao_resolve = self._quad_vbo = None
        self._prog_accum = self._prog_resolve = None
        self._ctx = None
        self.is_gl_active = False

    def get_subframe_offsets(self) -> List[Tuple[float, float]]:
        """
        Returns list of (delta_frame, normalized_weight) tuples
        representing the temporal distribution of light across the shutter window.
        """
        cfg = self.config
        samples = max(1, int(cfg.samples))
        if samples == 1 or not cfg.enabled or cfg.shutter_angle <= 0.0:
            return [(0.0, 1.0)]

        key = (samples, round(cfg.shutter_angle, 3), round(cfg.shutter_phase, 3), cfg.curve, round(cfg.sigma, 3))
        if self._cached_key == key and self._samples_cache is not None:
            return self._samples_cache

        exposure_fraction = cfg.shutter_angle / 360.0
        half_exposure = exposure_fraction / 2.0

        # Center of exposure window in frame units
        center_offset = cfg.shutter_phase * half_exposure

        subframes = []
        raw_weights = []
        for i in range(samples):
            # Stratified midpoint u in [-0.5, 0.5]
            u = (i + 0.5) / float(samples) - 0.5
            dt_frame = center_offset + u * exposure_fraction

            # Weight calculation
            if cfg.curve == "gaussian":
                sig = max(0.01, cfg.sigma)
                w = math.exp(-0.5 * ((u / sig) ** 2))
            elif cfg.curve == "triangle":
                w = max(0.0, 1.0 - 2.0 * abs(u))
            else:  # "box" or uniform
                w = 1.0

            raw_weights.append(max(0.0001, w))
            subframes.append(dt_frame)

        # Normalize weights so sum(weights) == 1.0
        total_w = sum(raw_weights)
        norm_weights = [w / total_w for w in raw_weights]

        result = list(zip(subframes, norm_weights))
        self._cached_key = key
        self._samples_cache = result
        return result

    def ensure_surface(self, width: int, height: int):
        """Pre-allocates or resizes accumulation buffers (GPU RGBA16F or CPU Skia fallback)."""
        w, h = max(1, int(width)), max(1, int(height))
        if self._copy_paint is None:
            self._copy_paint = skia.Paint(BlendMode=skia.BlendMode.kSrc)

        if self.is_gl_active and self._ctx is not None:
            if self._gl_w == w and self._gl_h == h and self._fbo_accum is not None:
                return
            with shared_gl_context():
                self._release_gl_targets(_locked=True)
                self._tex_sub = self._ctx.texture((w, h), 4)
                self._tex_sub.filter = (moderngl.LINEAR, moderngl.LINEAR)
                self._tex_sub.swizzle = "BGRA"
                self._tex_accum = self._ctx.texture((w, h), 4, dtype="f2")
                self._tex_accum.filter = (moderngl.NEAREST, moderngl.NEAREST)
                self._fbo_accum = self._ctx.framebuffer(color_attachments=[self._tex_accum])
                self._tex_out = self._ctx.texture((w, h), 4)
                self._tex_out.filter = (moderngl.NEAREST, moderngl.NEAREST)
                self._fbo_out = self._ctx.framebuffer(color_attachments=[self._tex_out])
                self._io_buf = bytearray(w * h * 4)
                self._bgra_info = skia.ImageInfo.Make(
                    w, h, skia.ColorType.kBGRA_8888_ColorType, skia.AlphaType.kPremul_AlphaType
                )
                self._gl_w = w
                self._gl_h = h
            return

        if (
            self._acc_surface is None
            or self._acc_surface.width() != w
            or self._acc_surface.height() != h
        ):
            self._acc_surface = skia.Surface(w, h)
            self._blend_paint = skia.Paint(BlendMode=skia.BlendMode.kPlus)

    def begin_frame(self, width: int, height: int):
        """Clears the accumulation buffer ready for subframe light integration."""
        self.ensure_surface(width, height)
        if self.is_gl_active and self._fbo_accum is not None:
            with shared_gl_context():
                self._fbo_accum.use()
                self._ctx.viewport = (0, 0, self._gl_w, self._gl_h)
                self._ctx.clear(0.0, 0.0, 0.0, 0.0)
            return
        self._acc_surface.getCanvas().clear(skia.ColorTRANSPARENT)

    def _read_source_bgra_into_io_buf(self, source_surface: Any) -> bool:
        """Reads Skia pixel data from ``source_surface`` into ``self._io_buf`` as premultiplied BGRA."""
        if self._io_buf is None or self._bgra_info is None:
            return False
        if hasattr(source_surface, "read_pixels"):
            return bool(source_surface.read_pixels(self._io_buf, color_type="BGRA"))
        if isinstance(source_surface, (skia.Surface, skia.Image)):
            return bool(source_surface.readPixels(self._bgra_info, self._io_buf, self._gl_w * 4, 0, 0))
        if hasattr(source_surface, "surface"):
            return bool(source_surface.surface.readPixels(self._bgra_info, self._io_buf, self._gl_w * 4, 0, 0))
        raise TypeError(f"Expected Surface, skia.Surface, or skia.Image, got {type(source_surface)}")

    def accumulate_subframe(self, source_surface: Union[Any, skia.Surface, skia.Image], weight: float):
        """
        Integrates one subframe with normalized weight in linear-light GPU RGBA16F space
        (or CPU Skia kPlus fallback).
        """
        if weight <= 0.0:
            return

        if self.is_gl_active and self._fbo_accum is not None:
            self._read_source_bgra_into_io_buf(source_surface)
            with shared_gl_context():
                self._tex_sub.write(self._io_buf)
                self._fbo_accum.use()
                self._ctx.viewport = (0, 0, self._gl_w, self._gl_h)
                self._ctx.disable(moderngl.DEPTH_TEST)
                self._ctx.enable(moderngl.BLEND)
                self._ctx.blend_func = (moderngl.ONE, moderngl.ONE)
                self._tex_sub.use(location=0)
                self._prog_accum['u_texture'].value = 0
                self._prog_accum['u_weight'].value = float(min(1.0, max(0.0, weight)))
                self._vao_accum.render()
            return

        if self._acc_surface is None:
            raise RuntimeError("TemporalMotionBlur.begin_frame() must be called before accumulate_subframe()")

        canvas = self._acc_surface.getCanvas()
        self._blend_paint.setAlphaf(float(min(1.0, max(0.0, weight))))

        if isinstance(source_surface, skia.Surface):
            img = source_surface.makeImageSnapshot()
        elif isinstance(source_surface, skia.Image):
            img = source_surface
        elif hasattr(source_surface, "surface"):
            img = source_surface.surface.makeImageSnapshot()
        else:
            raise TypeError(f"Expected skia.Surface or skia.Image, got {type(source_surface)}")

        canvas.drawImage(img, 0, 0, paint=self._blend_paint)

    def _resolve_gl_to_io_buf(self) -> None:
        """Resolves GPU RGBA16F linear accumulation buffer into self._io_buf as sRGB BGRA."""
        with shared_gl_context():
            self._fbo_out.use()
            self._ctx.viewport = (0, 0, self._gl_w, self._gl_h)
            self._ctx.disable(moderngl.BLEND)
            self._tex_accum.use(location=0)
            self._prog_resolve['u_accum_tex'].value = 0
            self._vao_resolve.render()
            self._fbo_out.read_into(self._io_buf, components=4)

    def finalize_to_surface(self, target_surface: Union[Any, skia.Surface]):
        """
        Blits the accumulated linear-light result into the target surface, replacing its pixels.
        """
        target_canvas = target_surface.canvas if hasattr(target_surface, "canvas") else target_surface.getCanvas()
        if self.is_gl_active and self._fbo_out is not None:
            self._resolve_gl_to_io_buf()
            img = skia.Image.frombytes(
                self._io_buf, (self._gl_w, self._gl_h),
                skia.ColorType.kBGRA_8888_ColorType, skia.AlphaType.kPremul_AlphaType, copy=False
            )
            target_canvas.drawImage(img, 0, 0, paint=self._copy_paint)
            return

        if self._acc_surface is None:
            return
        target_canvas.drawImage(self._acc_surface.makeImageSnapshot(), 0, 0, paint=self._copy_paint)

    def composite_snapshots(
        self,
        snapshots: Sequence[skia.Image],
        weights: Optional[Sequence[float]] = None,
        width: Optional[int] = None,
        height: Optional[int] = None,
    ) -> skia.Image:
        """
        Utility to composite an explicit list of pre-rendered snapshots into a single motion-blurred image.
        """
        if not snapshots:
            raise ValueError("Snapshots sequence cannot be empty")

        w = width or snapshots[0].width()
        h = height or snapshots[0].height()
        n = len(snapshots)

        if weights is None:
            weights = [1.0 / n] * n
        else:
            tot = sum(weights)
            weights = [w_i / tot for w_i in weights]

        self.begin_frame(w, h)
        for img, wt in zip(snapshots, weights):
            self.accumulate_subframe(img, wt)

        if self.is_gl_active and self._fbo_out is not None:
            self._resolve_gl_to_io_buf()
            return skia.Image.frombytes(
                self._io_buf, (self._gl_w, self._gl_h),
                skia.ColorType.kBGRA_8888_ColorType, skia.AlphaType.kPremul_AlphaType, copy=True
            )
        return self._acc_surface.makeImageSnapshot()
