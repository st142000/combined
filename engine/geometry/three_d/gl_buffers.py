"""
ModernGL Hardware 3D Buffer, Program, Texture, and FBO Lifecycle Mixin.
"""

import os
from typing import Any, Dict, Tuple

import numpy as np
import skia

try:
    import moderngl
    _GL_OP_ERRS: Tuple[type, ...] = (moderngl.Error, RuntimeError, AttributeError, ValueError)
except ImportError:
    moderngl = None
    _GL_OP_ERRS = (RuntimeError, AttributeError, ValueError)

from engine.core.surface import Surface
from engine.shaders import get_shared_moderngl_context, make_shared_context_current, shared_gl_context
from .gl_material import GL3DMaterial
from .gl_mesh import GL3DMesh, _skia_image_to_unpremul_rgba
from .gl_shaders import (
    _GL3D_CONTACT_FRAG_SRC,
    _GL3D_CONTACT_VERT_SRC,
    _GL3D_DOF_FRAG_SRC,
    _GL3D_DOF_VERT_SRC,
    _GL3D_POINT_FRAG_SRC,
    _GL3D_POINT_VERT_SRC,
    _GL3D_SHADOW_FRAG_SRC,
    _GL3D_SHADOW_VERT_SRC,
    _GL3D_SOLID_FRAG_SRC,
    _GL3D_SOLID_VERT_SRC,
    _GL3D_WIRE_FRAG_SRC,
    _GL3D_WIRE_VERT_SRC,
)


def _dilate_transparent_rgb(arr: np.ndarray, n_iters: int = 10) -> np.ndarray:
    """
    Phase 75 Quantization-Proof Engine-Wide Alpha-Edge RGB Bleed Dilation:
    Seeds strictly from high-confidence texels (`alpha >= 32`, falling back to `alpha > 0` only
    for ultra-faint overlays) and replaces RGB on ALL low-alpha (`1..31`) and empty (`0`) texels
    with clean nearest-opaque RGB while keeping the alpha channel 100% bit-identical.
    Eliminates BOTH black `(0,0,0,0)` fringes AND Skia 8-bit premul->unpremul white `[255,255,255]`
    quantization halos on every transparent texture across the engine!
    """
    if arr.ndim != 3 or arr.shape[2] != 4:
        return arr
    alpha = arr[:, :, 3]
    valid = alpha >= 32
    if not bool(np.any(valid)):
        valid = alpha > 0
    if bool(np.all(valid)) or (not bool(np.any(valid))):
        return arr
    out = arr.copy()
    rgb = out[:, :, :3].astype(np.float32)
    mask = valid.copy()
    for _ in range(max(1, int(n_iters))):
        if bool(np.all(mask)):
            break
        acc = np.zeros_like(rgb)
        cnt = np.zeros(mask.shape, dtype=np.float32)
        for dy, dx in ((-1, 0), (1, 0), (0, -1), (0, 1), (-1, -1), (-1, 1), (1, -1), (1, 1)):
            sy0, sy1 = max(0, -dy), rgb.shape[0] - max(0, dy)
            sx0, sx1 = max(0, -dx), rgb.shape[1] - max(0, dx)
            ty0, ty1 = max(0, dy), rgb.shape[0] - max(0, -dy)
            tx0, tx1 = max(0, dx), rgb.shape[1] - max(0, -dx)
            m_src = mask[sy0:sy1, sx0:sx1]
            acc[ty0:ty1, tx0:tx1] += rgb[sy0:sy1, sx0:sx1] * m_src[:, :, None]
            cnt[ty0:ty1, tx0:tx1] += m_src
        fill = (~mask) & (cnt > 0.5)
        if not bool(np.any(fill)):
            break
        rgb[fill] = acc[fill] / cnt[fill, None]
        mask[fill] = True
    if not bool(np.all(mask)):
        mean_rgb = rgb[valid].mean(axis=0)
        rgb[~mask] = mean_rgb
    out[:, :, :3] = np.clip(np.rint(rgb), 0.0, 255.0).astype(np.uint8)
    return out


def _safe_release_gl(res: Any) -> None:
    """Internal helper to safe release gl."""
    if res is not None:
        try:
            res.release()
        except _GL_OP_ERRS:
            pass


_SHARED_PROGRAM_CACHE: Dict[int, Tuple[Any, Dict[str, Any]]] = {}


def _get_or_create_shared_programs(ctx: Any) -> Dict[str, Any]:
    """Compiles and caches ModernGL 3D programs and quad VAOs once per GL context."""
    entry = _SHARED_PROGRAM_CACHE.get(id(ctx))
    if entry is not None and entry[0] is ctx:
        cache = entry[1]
        if getattr(cache.get("prog_solid"), "glo", -1) not in (-1, None):
            return cache
    prog_dof = ctx.program(vertex_shader=_GL3D_DOF_VERT_SRC, fragment_shader=_GL3D_DOF_FRAG_SRC)
    quad_data = np.array([
        -1.0, -1.0, 0.0, 0.0, 1.0, -1.0, 1.0, 0.0, -1.0, 1.0, 0.0, 1.0,
        -1.0, 1.0, 0.0, 1.0, 1.0, -1.0, 1.0, 0.0, 1.0, 1.0, 1.0, 1.0,
    ], dtype="f4")
    quad_vbo_dof = ctx.buffer(quad_data.tobytes())
    quad_vao_dof = ctx.vertex_array(prog_dof, [(quad_vbo_dof, "2f 2f", "in_vert", "in_uv")])
    prog_contact = ctx.program(vertex_shader=_GL3D_CONTACT_VERT_SRC, fragment_shader=_GL3D_CONTACT_FRAG_SRC)
    contact_xz = np.array([
        -1.0, -1.0,  1.0, -1.0, -1.0,  1.0,
        -1.0,  1.0,  1.0, -1.0,  1.0,  1.0,
    ], dtype="f4")
    quad_vbo_contact = ctx.buffer(contact_xz.tobytes())
    quad_vao_contact = ctx.vertex_array(prog_contact, [(quad_vbo_contact, "2f", "in_xz")])
    cache = {
        "prog_solid": ctx.program(vertex_shader=_GL3D_SOLID_VERT_SRC, fragment_shader=_GL3D_SOLID_FRAG_SRC),
        "prog_wire": ctx.program(vertex_shader=_GL3D_WIRE_VERT_SRC, fragment_shader=_GL3D_WIRE_FRAG_SRC),
        "prog_point": ctx.program(vertex_shader=_GL3D_POINT_VERT_SRC, fragment_shader=_GL3D_POINT_FRAG_SRC),
        "prog_shadow": ctx.program(vertex_shader=_GL3D_SHADOW_VERT_SRC, fragment_shader=_GL3D_SHADOW_FRAG_SRC),
        "prog_dof": prog_dof,
        "quad_vbo_dof": quad_vbo_dof,
        "quad_vao_dof": quad_vao_dof,
        "prog_contact": prog_contact,
        "quad_vbo_contact": quad_vbo_contact,
        "quad_vao_contact": quad_vao_contact,
    }
    _SHARED_PROGRAM_CACHE[id(ctx)] = (ctx, cache)
    return cache


class _GL3DBufferMixin:
    """FBO allocation, shader setup, texture uploading, and mesh VBO/VAO compilation for `GL3DRenderer`."""

    def _init_moderngl(self) -> None:
        """Internal helper to init moderngl."""
        if moderngl is None:
            self.is_active = False
            return
        try:
            with shared_gl_context():
                self._ctx = get_shared_moderngl_context(require=False)
                if self._ctx is None:
                    self.is_active = False
                    return
                make_shared_context_current()
                cache = _get_or_create_shared_programs(self._ctx)
                self._prog_solid = cache["prog_solid"]
                self._prog_wire = cache["prog_wire"]
                self._prog_point = cache["prog_point"]
                self._prog_shadow = cache["prog_shadow"]
                self._prog_dof = cache["prog_dof"]
                self._quad_vbo_dof = cache["quad_vbo_dof"]
                self._quad_vao_dof = cache["quad_vao_dof"]
                self._prog_contact = cache["prog_contact"]
                self._quad_vbo_contact = cache["quad_vbo_contact"]
                self._quad_vao_contact = cache["quad_vao_contact"]
                try:
                    self._ctx.enable(moderngl.PROGRAM_POINT_SIZE)
                except _GL_OP_ERRS:
                    pass
                self._allocate_buffers()
                self.is_active = True
        except _GL_OP_ERRS:
            self.is_active = False

    def _allocate_buffers(self) -> None:
        """Internal helper to allocate buffers."""
        if self._ctx is None or moderngl is None:
            return
        with shared_gl_context():
            make_shared_context_current()
            W, H = self.width, self.height
            self._release_buffers()

            max_s = getattr(self._ctx, "max_samples", 16)
            default_cap = 4 if (W * H > 2048 * 2048) else 8
            preferred = self.samples if self.samples is not None else min(default_cap, max_s)
            chosen_samples = 0
            for cand in ([preferred, 8, 4, 2] if preferred > 0 else [0]):
                if cand <= 0:
                    break
                try:
                    test_rb = self._ctx.renderbuffer((32, 32), samples=cand)
                    test_rb.release()
                    chosen_samples = cand
                    break
                except _GL_OP_ERRS:
                    continue
            self.actual_samples = chosen_samples

            if self.actual_samples > 1:
                self._rb_color = self._ctx.renderbuffer((W, H), samples=self.actual_samples)
                self._rb_depth = self._ctx.depth_renderbuffer((W, H), samples=self.actual_samples)
                self._msaa_fbo = self._ctx.framebuffer(color_attachments=[self._rb_color], depth_attachment=self._rb_depth)
                self._color_tex = self._ctx.texture((W, H), 4)
                self._color_tex.filter = (moderngl.LINEAR, moderngl.LINEAR)
                self._color_tex.repeat_x = False
                self._color_tex.repeat_y = False
                self._depth_tex = self._ctx.depth_texture((W, H))
                self._depth_tex.filter = (moderngl.NEAREST, moderngl.NEAREST)
                self._depth_tex.repeat_x = False
                self._depth_tex.repeat_y = False
                self._resolve_fbo = self._ctx.framebuffer(color_attachments=[self._color_tex], depth_attachment=self._depth_tex)
                self._fbo = self._msaa_fbo
            else:
                self._color_tex = self._ctx.texture((W, H), 4)
                self._color_tex.filter = (moderngl.LINEAR, moderngl.LINEAR)
                self._color_tex.repeat_x = False
                self._color_tex.repeat_y = False
                self._depth_tex = self._ctx.depth_texture((W, H))
                self._depth_tex.filter = (moderngl.NEAREST, moderngl.NEAREST)
                self._depth_tex.repeat_x = False
                self._depth_tex.repeat_y = False
                self._fbo = self._ctx.framebuffer(color_attachments=[self._color_tex], depth_attachment=self._depth_tex)
                self._resolve_fbo = self._fbo
                self._msaa_fbo = self._rb_color = self._rb_depth = None

    def _ensure_dof_fbo(self) -> None:
        """Lazily allocates color target + FBO for 3D depth-buffer DoF pass."""
        if getattr(self, "_dof_fbo", None) is not None and getattr(self, "_dof_tex_size", None) == (self.width, self.height):
            return
        for attr in ("_dof_fbo", "_dof_tex"):
            _safe_release_gl(getattr(self, attr, None))
            setattr(self, attr, None)
        self._dof_tex = self._ctx.texture((self.width, self.height), 4)
        self._dof_tex.filter = (moderngl.LINEAR, moderngl.LINEAR)
        self._dof_tex.repeat_x = False
        self._dof_tex.repeat_y = False
        self._dof_fbo = self._ctx.framebuffer(color_attachments=[self._dof_tex])
        self._dof_tex_size = (self.width, self.height)

    def _release_buffers(self) -> None:
        """Internal helper to release buffers."""
        for res_name in (
            "_msaa_fbo", "_resolve_fbo", "_fbo", "_rb_color", "_rb_depth",
            "_color_tex", "_depth_tex", "_shadow_fbo", "_shadow_depth_tex",
            "_dof_fbo", "_dof_tex",
        ):
            _safe_release_gl(getattr(self, res_name, None))
            setattr(self, res_name, None)
        self._shadow_map_size = 0
        self._dof_tex_size = (0, 0)

    def _ensure_shadow_fbo(self, size: int = 1024) -> None:
        """Internal helper to ensure shadow fbo."""
        size = max(256, int(size))
        if self._shadow_fbo is not None and self._shadow_map_size == size:
            return
        for attr in ("_shadow_fbo", "_shadow_depth_tex"):
            _safe_release_gl(getattr(self, attr, None))
            setattr(self, attr, None)
        self._shadow_depth_tex = self._ctx.depth_texture((size, size))
        self._shadow_depth_tex.filter = (moderngl.LINEAR, moderngl.LINEAR)
        self._shadow_depth_tex.repeat_x = False
        self._shadow_depth_tex.repeat_y = False
        self._shadow_fbo = self._ctx.framebuffer(depth_attachment=self._shadow_depth_tex)
        self._shadow_map_size = size

    def resize(self, width: int, height: int) -> None:
        """Resizes framebuffer and offscreen attachments if viewport dimensions changed."""
        if int(width) == self.width and int(height) == self.height:
            return
        self.width = int(width)
        self.height = int(height)
        if self.is_active:
            self._allocate_buffers()

    def _ensure_material_texture_slot(self, mat: GL3DMaterial, src_attr: str, tex_attr: str, cache_attr: str):
        """Lazily compiles and caches a 2D texture slot on GL3DMaterial."""
        src = getattr(mat, src_attr, None)
        if src is None:
            return None
        cached_tex = getattr(mat, tex_attr, None)
        if cached_tex is not None and getattr(mat, cache_attr, None) is src:
            return cached_tex
        if cached_tex is not None:
            _safe_release_gl(cached_tex)
            setattr(mat, tex_attr, None)
        if self._ctx is None or moderngl is None:
            return None

        arr = None
        if isinstance(src, str) and os.path.isfile(src):
            img = skia.Image.open(src)
            arr = _skia_image_to_unpremul_rgba(img)
            if arr is None and img is not None:
                tmp_surf = Surface(img.width(), img.height())
                tmp_surf.canvas.drawImage(img, 0, 0)
                arr = tmp_surf.to_numpy()
        elif isinstance(src, Surface):
            arr = _skia_image_to_unpremul_rgba(src.image)
            if arr is None:
                arr = src.to_numpy()
        elif isinstance(src, np.ndarray):
            arr = src
        if arr is None:
            return None

        arr = np.asarray(arr)
        if arr.dtype != np.uint8:
            arr = np.clip(arr * 255.0 if arr.max() <= 1.0 else arr, 0, 255).astype(np.uint8)
        if arr.ndim == 2:
            arr = np.stack([arr, arr, arr, np.full_like(arr, 255)], axis=-1)
        elif arr.shape[2] == 3:
            arr = np.concatenate([arr, np.full((arr.shape[0], arr.shape[1], 1), 255, dtype=np.uint8)], axis=-1)
        if tex_attr == "_gl_albedo_tex":
            arr = _dilate_transparent_rgb(arr)
        arr = np.ascontiguousarray(arr)
        tex = self._ctx.texture((arr.shape[1], arr.shape[0]), 4, arr.tobytes())
        tex.build_mipmaps()
        tex.filter = (moderngl.LINEAR_MIPMAP_LINEAR, moderngl.LINEAR)
        if getattr(mat, "shading_mode", "pbr") in ("studio_skin", "studio_hair", "studio_cloth", "2d_srgb") or bool(getattr(mat, "clamp_to_edge", False)):
            tex.repeat_x = False
            tex.repeat_y = False
        try:
            tex.anisotropy = min(8.0, float(getattr(self._ctx, "max_anisotropy", 8.0)))
        except _GL_OP_ERRS:
            pass
        setattr(mat, tex_attr, tex)
        setattr(mat, cache_attr, src)
        return tex

    def _ensure_wire_buffers(self, mesh: GL3DMesh, ctx: Any) -> None:
        """Internal helper to ensure wire buffers."""
        if mesh.wire_indices is None or len(mesh.wire_indices) == 0:
            mesh._vao_wire = mesh._ebo_point = mesh._vao_point = None
            return
        if mesh.wire_verts is not None:
            w_verts = mesh.wire_verts
        elif mesh.wire_colors is not None and len(mesh.wire_indices) == len(mesh.wire_colors):
            w_verts = mesh.verts[mesh.wire_indices]
        else:
            w_verts = mesh.verts

        interleaved_w = np.empty((len(w_verts), 13), dtype=np.float32)
        interleaved_w[:, 0:3] = w_verts
        if mesh.wire_colors is not None and mesh.wire_colors.ndim == 2 and mesh.wire_colors.shape[1] in (3, 4):
            if mesh.wire_colors.shape[1] == 4:
                interleaved_w[:, 3:7] = mesh.wire_colors
            else:
                interleaved_w[:, 3:6] = mesh.wire_colors
                interleaved_w[:, 6] = 1.0
        else:
            interleaved_w[:, 3:7] = 1.0

        if getattr(mesh, "wire_normals_a", None) is not None and getattr(mesh, "wire_normals_b", None) is not None and len(mesh.wire_normals_a) == len(w_verts):
            interleaved_w[:, 7:10] = mesh.wire_normals_a
            interleaved_w[:, 10:13] = mesh.wire_normals_b
        else:
            interleaved_w[:, 7:13] = 0.0

        attribs = ("in_position", "in_wire_color", "in_normal_a", "in_normal_b")
        mesh._vbo_wire = ctx.buffer(interleaved_w.tobytes())
        per_seg = mesh.wire_verts is not None or (mesh.wire_colors is not None and len(mesh.wire_indices) == len(mesh.wire_colors))
        if per_seg:
            mesh._ebo_wire = None
            mesh._vao_wire = ctx.vertex_array(self._prog_wire, [(mesh._vbo_wire, "3f 4f 3f 3f", *attribs)])
            _, uniq_idx = np.unique(np.round(interleaved_w[:, 0:3], 4), axis=0, return_index=True)
            mesh._ebo_point = ctx.buffer(np.sort(uniq_idx).astype(np.uint32).tobytes())
        else:
            mesh._ebo_wire = ctx.buffer(mesh.wire_indices.tobytes())
            mesh._vao_wire = ctx.vertex_array(self._prog_wire, [(mesh._vbo_wire, "3f 4f 3f 3f", *attribs)], index_buffer=mesh._ebo_wire)
            _, uniq_pos = np.unique(np.round(interleaved_w[mesh.wire_indices, 0:3], 4), axis=0, return_index=True)
            mesh._ebo_point = ctx.buffer(mesh.wire_indices[np.sort(uniq_pos)].astype(np.uint32).tobytes())
        mesh._vao_point = ctx.vertex_array(self._prog_point, [(mesh._vbo_wire, "3f 4f 3f 3f", *attribs)], index_buffer=mesh._ebo_point)

    def _ensure_gl_buffers(self, mesh: GL3DMesh) -> None:
        """Compiles mesh vertex, index, shadow, and wire VAOs into ModernGL."""
        if mesh._gl_initialized or self._ctx is None:
            return
        make_shared_context_current()
        ctx = self._ctx
        if len(mesh.verts) == 0:
            mesh._gl_initialized = True
            return
        try:
            mesh.refresh_alpha_flags()
            raw_v = mesh._build_interleaved_solid().tobytes()
            mesh._vbo_solid = ctx.buffer(raw_v)
            mesh._vbo_solid_bytes = len(raw_v)
            if mesh.indices is not None and len(mesh.indices) > 0:
                raw_i = mesh.indices.tobytes()
                mesh._ebo_solid = ctx.buffer(raw_i)
                mesh._ebo_solid_bytes = len(raw_i)
                mesh._vao_solid = ctx.vertex_array(
                    self._prog_solid, [(mesh._vbo_solid, "3f 3f 4f 2f", "in_position", "in_normal", "in_color", "in_uv")],
                    index_buffer=mesh._ebo_solid,
                )
                mesh._vao_shadow = (
                    ctx.vertex_array(
                        self._prog_shadow,
                        [(mesh._vbo_solid, "3f 12x 4f 8x", "in_position", "in_color")],
                        index_buffer=mesh._ebo_solid,
                    )
                    if getattr(self, "_prog_shadow", None) is not None else None
                )
            else:
                mesh._vao_solid = mesh._vao_shadow = None
            self._ensure_wire_buffers(mesh, ctx)
            mesh._gl_initialized = True
        except (*_GL_OP_ERRS, TypeError):
            mesh.release()
            raise


__all__ = ["_GL3DBufferMixin", "_GL_OP_ERRS", "_safe_release_gl"]
