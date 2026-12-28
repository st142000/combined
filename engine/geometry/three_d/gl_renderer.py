"""
ModernGL Hardware 3D Offscreen FBO Renderer with Shadow Mapping and MSAA Readback.
"""

from collections import OrderedDict
import contextlib
from dataclasses import dataclass
import math
import threading
from typing import Any, List, Optional, Tuple
import numpy as np
import skia

from engine.core.surface import Surface
from engine.shaders import (
    is_moderngl_available,
    shared_gl_context,
)
from .gl_buffers import _GL3DBufferMixin, _GL_OP_ERRS, _safe_release_gl, moderngl
from .gl_camera import GL3DCamera, GL3DLight, _look_at_matrix, _ortho_matrix
from .gl_mesh import GL3DMesh

_NATIVE_SKIA_COLOR_TYPE = "BGRA" if skia.ColorType.kN32_ColorType == skia.ColorType.kBGRA_8888_ColorType else "RGBA"
_TARGET_BGRA = 1 if _NATIVE_SKIA_COLOR_TYPE == "BGRA" else 0
_TONE_MAP_STATE = threading.local()


def get_gl3d_tone_map() -> bool:
    """Returns whether the 3D shader applies ACES tone mapping directly."""
    return bool(getattr(_TONE_MAP_STATE, "enabled", True))


def set_gl3d_tone_map(enabled: bool) -> None:
    """Sets whether the 3D shader applies ACES tone mapping directly."""
    _TONE_MAP_STATE.enabled = bool(enabled)


@contextlib.contextmanager
def gl3d_tone_map_override(enabled: bool):
    """Temporarily overrides 3D shader ACES tone mapping on the current thread."""
    prev = get_gl3d_tone_map()
    set_gl3d_tone_map(enabled)
    try:
        yield
    finally:
        set_gl3d_tone_map(prev)


@dataclass(slots=True)
class _GLPassLighting:
    """Bundled directional/multi-light and shadow uniforms for a 3D render pass."""
    norm_light: Tuple[float, float, float]
    light_color: Tuple[float, float, float]
    lights: Optional[List[GL3DLight]] = None
    light_vp: Optional[np.ndarray] = None
    shadows: bool = False
    shadow_bias: float = 0.0025


class GL3DRenderer(_GL3DBufferMixin):
    """
    Hardware-accelerated 3D renderer using ModernGL offscreen Framebuffers (FBO)
    with 24-bit Depth Buffering, PCF directional shadows, and GGX PBR shaders.
    """

    def __init__(self, width: int = 1920, height: int = 1080, samples: Optional[int] = None):
        """Initialize instance state."""
        self.width = int(width)
        self.height = int(height)
        self.samples = samples
        self.actual_samples = 0
        self.is_active = False

        self._ctx = self._color_tex = self._depth_tex = None
        self._fbo = self._msaa_fbo = self._resolve_fbo = None
        self._rb_color = self._rb_depth = None
        self._prog_solid = self._prog_wire = self._prog_point = self._prog_shadow = self._prog_dof = self._prog_contact = None
        self._quad_vbo_dof = self._quad_vao_dof = None
        self._quad_vbo_contact = self._quad_vao_contact = None
        self._dof_fbo = self._dof_tex = None
        self._dof_tex_size = (0, 0)
        self._shadow_fbo = self._shadow_depth_tex = None
        self._shadow_map_size = 0
        self._last_camera: Optional[GL3DCamera] = None
        self._init_moderngl()

    @staticmethod
    def _safe_uniform(prog, name: str, val: Any) -> None:
        """Internal helper to safe uniform."""
        if name in prog:
            prog[name].value = val

    def _compute_light_vp(
        self, meshes: List[GL3DMesh], key_dir: Tuple[float, float, float], ortho_size: Optional[float] = None
    ) -> np.ndarray:
        """Computes tight orthographic light-space View*Projection matrix around active meshes."""
        centers, extents = [], []
        for m in meshes:
            if len(m.verts) == 0:
                continue
            bmin, bmax = np.min(m.verts, axis=0), np.max(m.verts, axis=0)
            wc = (m.get_world_matrix() @ np.array([*(0.5 * (bmin + bmax)), 1.0], dtype=np.float32))[:3]
            centers.append(wc)
            extents.append(max(50.0, float(np.linalg.norm(bmax - bmin)) * max(abs(float(s)) for s in m.scale) * 0.65))
        if centers:
            c_arr = np.mean(np.array(centers, dtype=np.float32), axis=0)
            span = max(float(np.max(np.linalg.norm(np.array(centers) - c_arr, axis=1))) + max(extents), 160.0)
        else:
            c_arr, span = np.zeros(3, dtype=np.float32), 400.0

        r = float(ortho_size) * 0.5 if ortho_size is not None else span * 1.15
        d = np.array(key_dir, dtype=np.float32)
        dn = float(np.linalg.norm(d))
        d = d / dn if dn > 1e-6 else np.array([0.0, 1.0, 0.0], dtype=np.float32)
        up_vec = np.array([0.0, 1.0, 0.0], dtype=np.float32) if abs(d[1]) < 0.92 else np.array([0.0, 0.0, 1.0], dtype=np.float32)
        return _ortho_matrix(-r, r, -r, r, 10.0, r * 6.0) @ _look_at_matrix(c_arr + d * (r * 2.5), c_arr, up_vec)

    def _upload_solid_lights(self, prog: Any, lights: Optional[List[GL3DLight]]) -> None:
        """Internal helper to upload solid lights."""
        if not lights:
            self._safe_uniform(prog, "u_light_count", 0)
            return
        n_l = min(4, len(lights))
        self._safe_uniform(prog, "u_light_count", n_l)
        dirs, poss, cols, ints, rngs, typs = [], [], [], [], [], []
        for i in range(4):
            if i < n_l:
                lt = lights[i]
                d_arr = np.array(lt.direction, dtype=np.float32)
                dn = float(np.linalg.norm(d_arr))
                d_arr = d_arr / dn if dn > 1e-6 else np.array([0.0, 1.0, 0.0], dtype=np.float32)
                dirs.append(tuple(float(x) for x in d_arr))
                poss.append(tuple(float(x) for x in lt.position[:3]))
                cols.append(tuple(float(x) for x in lt.color[:3]))
                ints.append(float(lt.intensity))
                rngs.append(float(lt.range))
                typs.append(1 if str(lt.kind).lower() == "point" else 0)
            else:
                dirs.append((0.0, 1.0, 0.0))
                poss.append((0.0, 0.0, 0.0))
                cols.append((0.0, 0.0, 0.0))
                ints.append(0.0)
                rngs.append(1.0)
                typs.append(0)
        for name, val in (
            ("u_light_dirs", dirs), ("u_light_positions", poss), ("u_light_colors", cols),
            ("u_light_intensities", ints), ("u_light_ranges", rngs), ("u_light_types", typs),
        ):
            self._safe_uniform(prog, name, val)

    def _upload_clip_uniforms(self, prog, mesh: GL3DMesh, include_rim: bool = True) -> None:
        """Uploads optional local-space MPR clipping plane and surgical rim uniforms."""
        cp = getattr(mesh, "clip_plane", None)
        if cp is not None:
            self._safe_uniform(prog, "u_clip_enabled", 1)
            self._safe_uniform(prog, "u_clip_plane", (float(cp[0]), float(cp[1]), float(cp[2]), float(cp[3])))
            if include_rim:
                self._safe_uniform(prog, "u_clip_rim_width", float(getattr(mesh, "clip_rim_width", 1.8)))
                col = getattr(mesh, "clip_rim_color", (0.28, 0.78, 1.0))
                self._safe_uniform(prog, "u_clip_rim_color", (float(col[0]), float(col[1]), float(col[2])))
        else:
            self._safe_uniform(prog, "u_clip_enabled", 0)
            self._safe_uniform(prog, "u_clip_plane", (0.0, 0.0, 1.0, 0.0))
            if include_rim:
                self._safe_uniform(prog, "u_clip_rim_width", 0.0)
                self._safe_uniform(prog, "u_clip_rim_color", (0.28, 0.78, 1.0))

    def _bind_solid_material_and_textures(
        self, prog, mesh: GL3DMesh, mat, is_backface: bool,
        use_shadows: bool, shadow_bias: float, alpha_pass: int = 0,
    ) -> None:
        """Uploads PBR material parameters, texture slots, clip plane, and shadow uniforms."""
        for name, val in (
            ("u_ambient", float(mat.ambient)),
            ("u_specular_strength", float(mat.specular_strength)),
            ("u_rim_strength", float(mat.rim_strength)),
            ("u_rim_color", tuple(mat.rim_color[:3])),
            ("u_opacity", float(mat.opacity)),
            ("u_base_opacity", float(getattr(mat, "base_opacity", 1.0))),
            ("u_roughness", float(getattr(mat, "roughness", 0.32))),
            ("u_metallic", float(getattr(mat, "metallic", 0.06))),
            ("u_env_strength", float(getattr(mat, "env_strength", 0.50))),
            ("u_wrap_diffuse", float(getattr(mat, "wrap_diffuse", 0.25))),
            ("u_sss_strength", float(getattr(mat, "sss_strength", 0.0))),
            ("u_clearcoat", float(getattr(mat, "clearcoat", 0.0))),
            ("u_clearcoat_roughness", float(getattr(mat, "clearcoat_roughness", 0.14))),
            ("u_emissive", tuple(getattr(mat, "emissive", (0.0, 0.0, 0.0))[:3])),
            ("u_emissive_strength", float(getattr(mat, "emissive_strength", 0.0))),
            ("u_normal_scale", float(getattr(mat, "normal_scale", 1.0))),
            ("u_is_backface", 1.0 if is_backface else 0.0),
            ("u_alpha_pass", int(alpha_pass)),
            ("u_depth_bias", float(getattr(mat, "wire_depth_bias", 0.0))),
            ("u_is_wireframe", 1 if (getattr(mesh, "is_wireframe_mesh", False) or getattr(mat, "is_wireframe", False)) else 0),
            ("u_sheen_strength", float(getattr(mat, "sheen_strength", 0.0))),
            ("u_sheen_roughness", float(getattr(mat, "sheen_roughness", 0.56))),
            ("u_sheen_tint", tuple(getattr(mat, "sheen_tint", (1.0, 0.99, 0.98))[:3])),
            ("u_weave_scale", float(getattr(mat, "weave_scale", 110.0))),
            ("u_weave_strength", float(getattr(mat, "weave_strength", 0.0))),
            ("u_weave_type", int(getattr(mat, "weave_type", 0))),
            (
                "u_shading_mode",
                {
                    "pbr": 0,
                    "2d_srgb": 1,
                    "studio_skin": 2,
                    "studio_hair": 3,
                    "studio_cloth": 4,
                }.get(str(getattr(mat, "shading_mode", "pbr")).lower(), 0),
            ),
        ):
            self._safe_uniform(prog, name, val)
        self._upload_clip_uniforms(prog, mesh, include_rim=True)

        for slot_idx, src_a, tex_a, cache_a, unif_t, unif_flag in (
            (0, "albedo_texture", "_gl_albedo_tex", "_gl_albedo_tex_source", "u_albedo_tex", "u_use_albedo_tex"),
            (1, "normal_texture", "_gl_normal_tex", "_gl_normal_tex_source", "u_normal_tex", "u_use_normal_tex"),
            (2, "roughness_texture", "_gl_roughness_tex", "_gl_roughness_tex_source", "u_roughness_tex", "u_use_roughness_tex"),
            (3, "metallic_texture", "_gl_metallic_tex", "_gl_metallic_tex_source", "u_metallic_tex", "u_use_metallic_tex"),
            (4, "metallic_roughness_texture", "_gl_mr_tex", "_gl_mr_tex_source", "u_mr_tex", "u_use_mr_tex"),
        ):
            t_obj = self._ensure_material_texture_slot(mat, src_a, tex_a, cache_a)
            if t_obj is not None:
                t_obj.use(location=slot_idx)
                self._safe_uniform(prog, unif_t, slot_idx)
                self._safe_uniform(prog, unif_flag, 1)
            else:
                self._safe_uniform(prog, unif_flag, 0)

        if use_shadows and self._shadow_depth_tex is not None:
            self._shadow_depth_tex.use(location=5)
            self._safe_uniform(prog, "u_shadow_tex", 5)
            self._safe_uniform(prog, "u_use_shadows", 1)
            self._safe_uniform(prog, "u_receive_shadows", 1 if getattr(mat, "receive_shadows", True) else 0)
            self._safe_uniform(prog, "u_shadow_bias", float(shadow_bias))
        else:
            self._safe_uniform(prog, "u_use_shadows", 0)
            self._safe_uniform(prog, "u_receive_shadows", 0)

    def _render_solid_mesh(
        self,
        mesh: GL3DMesh,
        view_mat: np.ndarray,
        proj_mat: np.ndarray,
        camera: GL3DCamera,
        lighting: _GLPassLighting,
        is_backface: bool = False,
        alpha_pass: int = 0,
    ) -> None:
        """Internal helper to render solid mesh."""
        model_mat = mesh.get_world_matrix()
        prog = self._prog_solid
        prog["u_model"].write(np.ascontiguousarray(model_mat.T, dtype=np.float32).tobytes())
        prog["u_view"].write(np.ascontiguousarray(view_mat.T, dtype=np.float32).tobytes())
        prog["u_proj"].write(np.ascontiguousarray(proj_mat.T, dtype=np.float32).tobytes())
        if "u_light_vp" in prog:
            lvp = lighting.light_vp if lighting.light_vp is not None else np.eye(4, dtype=np.float32)
            prog["u_light_vp"].write(np.ascontiguousarray(lvp.T, dtype=np.float32).tobytes())
        try:
            norm_m = np.linalg.inv(model_mat[:3, :3]).T.astype(np.float32)
        except np.linalg.LinAlgError:
            norm_m = np.eye(3, dtype=np.float32)
        prog["u_normal_mat"].write(np.ascontiguousarray(norm_m.T, dtype=np.float32).tobytes())

        self._safe_uniform(prog, "u_camera_pos", tuple(camera.pos))
        self._safe_uniform(prog, "u_light_dir", lighting.norm_light)
        self._safe_uniform(prog, "u_light_color", tuple(lighting.light_color[:3]))
        self._upload_solid_lights(prog, lighting.lights)
        self._bind_solid_material_and_textures(prog, mesh, mesh.material, is_backface, lighting.shadows, lighting.shadow_bias, alpha_pass=alpha_pass)
        mesh._vao_solid.render(moderngl.TRIANGLES)

    def _render_shadow_pass(
        self, meshes: List[GL3DMesh], norm_light: Tuple[float, float, float],
        shadow_map_size: int, shadow_ortho_size: Optional[float],
    ) -> Optional[np.ndarray]:
        """Internal helper to render shadow pass."""
        if getattr(self, "_prog_shadow", None) is None or moderngl is None:
            return None
        ctx = self._ctx
        self._ensure_shadow_fbo(shadow_map_size)
        light_vp = self._compute_light_vp(meshes, norm_light, ortho_size=shadow_ortho_size)
        self._shadow_fbo.use()
        self._shadow_fbo.depth_mask = True
        ctx.viewport = (0, 0, self._shadow_map_size, self._shadow_map_size)
        ctx.clear(depth=1.0)
        ctx.front_face = "ccw"
        ctx.enable(moderngl.DEPTH_TEST)
        ctx.depth_func = "<="
        ctx.disable(moderngl.BLEND)
        ctx.disable(moderngl.CULL_FACE)
        self._prog_shadow["u_light_vp"].write(np.ascontiguousarray(light_vp.T, dtype=np.float32).tobytes())
        for mesh in meshes:
            mat = mesh.material
            if (
                mesh._vao_shadow is not None
                and getattr(mat, "show_faces", True)
                and getattr(mat, "cast_shadows", True)
                and not getattr(mesh, "is_wireframe_mesh", False)
            ):
                m_mat = mesh.get_world_matrix()
                self._prog_shadow["u_model"].write(np.ascontiguousarray(m_mat.T, dtype=np.float32).tobytes())
                self._safe_uniform(self._prog_shadow, "u_opacity", float(getattr(mat, "opacity", 1.0)))
                self._upload_clip_uniforms(self._prog_shadow, mesh, include_rim=False)
                mesh._vao_shadow.render(moderngl.TRIANGLES)
        return light_vp

    @staticmethod
    def _partition_meshes(
        meshes: List[GL3DMesh], view_mat: np.ndarray
    ) -> Tuple[List[Tuple[GL3DMesh, int]], List[Tuple[GL3DMesh, int]], List[GL3DMesh]]:
        """Partitions meshes into ``(opaque, translucent, wire)`` with per-fragment ``u_alpha_pass`` routing."""
        opaque, translucent, wire = [], [], []
        for mesh in meshes:
            mat = mesh.material
            if getattr(mesh, "is_wireframe_mesh", False) or getattr(mat, "is_wireframe", False):
                wire.append(mesh)
            elif mat.show_faces and mesh._vao_solid is not None and mat.opacity > 0.001:
                base_op = getattr(mat, "base_opacity", mat.color[3] if len(mat.color) > 3 else 1.0)
                mat_opaque = (mat.opacity >= 0.98 and base_op >= 0.98)
                has_opaque = mat_opaque and getattr(mesh, "_has_opaque_verts", True)
                has_translucent = (not mat_opaque) or getattr(mesh, "_has_translucent_verts", False)
                has_hidden = getattr(mesh, "_has_hidden_verts", False)
                if has_opaque:
                    opaque.append((mesh, 1 if (has_translucent or has_hidden) else 0))
                if has_translucent:
                    translucent.append((mesh, 2 if has_opaque else 0))
        if len(translucent) > 1:
            translucent.sort(key=lambda item: float(
                view_mat[2, 0] * item[0].get_world_center()[0]
                + view_mat[2, 1] * item[0].get_world_center()[1]
                + view_mat[2, 2] * item[0].get_world_center()[2]
                + view_mat[2, 3]
            ))
        return opaque, translucent, wire

    def _draw_wire_pass(
        self, meshes: List[GL3DMesh], view_mat: np.ndarray, proj_mat: np.ndarray, camera: GL3DCamera, back_pass: bool
    ) -> None:
        """Internal helper to draw wire pass."""
        ctx = self._ctx
        for mesh in meshes:
            mat = mesh.material
            if not (mat.show_wireframe and mesh._vao_wire is not None):
                continue
            if back_pass:
                if not getattr(mat, "show_back_wireframe", True):
                    continue
                wc = list(mat.wire_color)
                wc[3] = wc[3] * float(getattr(mat, "back_wire_alpha", 0.35))
                wire_col = tuple(wc)
                cull_flag, depth_bias, line_w = 0, 0.0, max(1.0, float(mat.wire_width) * 0.75)
            else:
                if len(mat.wire_color) > 3 and mat.wire_color[3] <= 0.001:
                    continue
                wire_col = tuple(mat.wire_color)
                cull_flag = 1 if getattr(mesh, "wire_normals_a", None) is not None else 0
                depth_bias, line_w = float(mat.wire_depth_bias), max(1.0, float(mat.wire_width))

            model_mat = mesh.get_world_matrix()
            mvp = proj_mat @ view_mat @ model_mat
            try:
                norm_m = np.linalg.inv(model_mat[:3, :3]).T.astype(np.float32)
            except np.linalg.LinAlgError:
                norm_m = np.eye(3, dtype=np.float32)
            use_attr = 1 if getattr(mesh, "wire_colors", None) is not None else 0

            for prog, color_unif in ((self._prog_wire, "u_wire_color"),):
                prog["u_mvp"].write(np.ascontiguousarray(mvp.T, dtype=np.float32).tobytes())
                prog["u_model"].write(np.ascontiguousarray(model_mat.T, dtype=np.float32).tobytes())
                prog["u_normal_mat"].write(np.ascontiguousarray(norm_m.T, dtype=np.float32).tobytes())
                self._safe_uniform(prog, "u_camera_pos", tuple(camera.pos))
                self._safe_uniform(prog, "u_cull_back_edges", cull_flag)
                self._safe_uniform(prog, color_unif, wire_col)
                self._safe_uniform(prog, "u_use_attr_color", use_attr)
                self._safe_uniform(prog, "u_depth_bias", depth_bias)
            try:
                ctx.line_width = line_w
            except _GL_OP_ERRS:
                pass
            mesh._vao_wire.render(moderngl.LINES)

            if getattr(mat, "corner_caps", True) and getattr(mesh, "_vao_point", None) is not None and mat.wire_width > 1.0:
                prog_p = self._prog_point
                prog_p["u_mvp"].write(np.ascontiguousarray(mvp.T, dtype=np.float32).tobytes())
                prog_p["u_model"].write(np.ascontiguousarray(model_mat.T, dtype=np.float32).tobytes())
                prog_p["u_normal_mat"].write(np.ascontiguousarray(norm_m.T, dtype=np.float32).tobytes())
                self._safe_uniform(prog_p, "u_camera_pos", tuple(camera.pos))
                self._safe_uniform(prog_p, "u_cull_back_edges", cull_flag)
                self._safe_uniform(prog_p, "u_color", wire_col)
                self._safe_uniform(prog_p, "u_use_attr_color", use_attr)
                self._safe_uniform(prog_p, "u_depth_bias", depth_bias)
                cap_sz = float(mat.corner_cap_size) if getattr(mat, "corner_cap_size", None) is not None else float(mat.wire_width)
                self._safe_uniform(prog_p, "u_point_size", max(1.0, cap_sz))
                self._safe_uniform(prog_p, "u_cap_shape", 1 if getattr(mat, "corner_caps", True) == "square" else 0)
                mesh._vao_point.render(moderngl.POINTS)

    def _apply_3d_depth_dof(
        self,
        camera: GL3DCamera,
        focus_dist: Optional[float],
        focal_range: float,
        falloff_range: float,
        max_blur: float,
        bokeh_boost: float,
        aperture_blades: int,
    ) -> bool:
        """Runs GPU depth-buffer DoF pass using resolved color + depth textures."""
        if getattr(self, "_prog_dof", None) is None or self._color_tex is None or self._depth_tex is None:
            return False
        self._ensure_dof_fbo()
        ctx = self._ctx
        eff_focus = (
            float(focus_dist)
            if focus_dist is not None
            else math.dist(tuple(float(v) for v in camera.pos[:3]), tuple(float(v) for v in camera.look_at[:3]))
        )
        self._dof_fbo.use()
        ctx.viewport = (0, 0, self.width, self.height)
        ctx.disable(moderngl.DEPTH_TEST)
        ctx.disable(moderngl.BLEND)
        ctx.disable(moderngl.CULL_FACE)
        self._color_tex.use(location=0)
        self._depth_tex.use(location=1)
        prog = self._prog_dof
        self._safe_uniform(prog, "u_color_tex", 0)
        self._safe_uniform(prog, "u_depth_tex", 1)
        self._safe_uniform(prog, "u_resolution", (float(self.width), float(self.height)))
        self._safe_uniform(prog, "u_near", float(getattr(camera, "near", 10.0)))
        self._safe_uniform(prog, "u_far", float(getattr(camera, "far", 5000.0)))
        self._safe_uniform(prog, "u_is_ortho", 1 if getattr(camera, "ortho_height", None) is not None else 0)
        self._safe_uniform(prog, "u_focus_dist", eff_focus)
        self._safe_uniform(prog, "u_focal_range", float(max(0.0, focal_range)))
        self._safe_uniform(prog, "u_falloff_range", float(max(1.0, falloff_range)))
        self._safe_uniform(prog, "u_max_blur", float(max(0.0, max_blur)))
        self._safe_uniform(prog, "u_bokeh_boost", float(max(1.0, bokeh_boost)))
        self._safe_uniform(prog, "u_aperture_blades", int(aperture_blades))
        self._quad_vao_dof.render()
        return True

    def read_depth_map(
        self,
        linearize: bool = True,
        camera: Optional[GL3DCamera] = None,
    ) -> Optional[np.ndarray]:
        """Reads the last rendered 3D depth buffer as a ``(H, W)`` float32 array in ``[0, 1]``."""
        if not self.is_active or self._depth_tex is None:
            return None
        with shared_gl_context():
            raw = self._depth_tex.read()
        arr = np.frombuffer(raw, dtype=np.float32).reshape((self.height, self.width)).copy()
        if not linearize:
            return arr
        cam = camera or self._last_camera
        near = float(getattr(cam, "near", 10.0)) if cam is not None else 10.0
        far = float(getattr(cam, "far", 5000.0)) if cam is not None else 5000.0
        if cam is not None and getattr(cam, "ortho_height", None) is not None:
            return np.clip(arr, 0.0, 1.0).astype(np.float32)
        z_ndc = arr * 2.0 - 1.0
        z_eye = (2.0 * near * far) / np.maximum(1e-4, far + near - z_ndc * (far - near))
        return np.clip((z_eye - near) / max(1e-4, far - near), 0.0, 1.0).astype(np.float32)

    def _render_contact_shadow_pass(
        self,
        meshes: List[GL3DMesh],
        view_mat: np.ndarray,
        proj_mat: np.ndarray,
        lighting: _GLPassLighting,
        ground_y: Optional[float],
        contact_alpha: float,
    ) -> None:
        """Draws a transparent procedural contact-shadow / PCF catcher quad beneath 3D meshes."""
        if getattr(self, "_prog_contact", None) is None or getattr(self, "_quad_vao_contact", None) is None or not meshes:
            return
        casters = []
        min_y_all = float("inf")
        min_x, max_x = float("inf"), float("-inf")
        min_z, max_z = float("inf"), float("-inf")
        for m in meshes:
            if len(m.verts) == 0:
                continue
            bmin, bmax = np.min(m.verts, axis=0), np.max(m.verts, axis=0)
            w_mat = m.get_world_matrix()
            # Transform 8 AABB corners to get accurate world bounds and bottom Y
            corners = np.array([
                [x, y, z, 1.0]
                for x in (bmin[0], bmax[0])
                for y in (bmin[1], bmax[1])
                for z in (bmin[2], bmax[2])
            ], dtype=np.float32)
            wc = (w_mat @ corners.T).T[:, :3]
            c_min, c_max = np.min(wc, axis=0), np.max(wc, axis=0)
            center = 0.5 * (c_min + c_max)
            rad_xz = max(18.0, 0.5 * float(math.hypot(c_max[0] - c_min[0], c_max[2] - c_min[2])))
            casters.append((float(center[0]), float(c_min[1]), float(center[2]), float(rad_xz)))
            min_y_all = min(min_y_all, float(c_min[1]))
            min_x, max_x = min(min_x, float(c_min[0])), max(max_x, float(c_max[0]))
            min_z, max_z = min(min_z, float(c_min[2])), max(max_z, float(c_max[2]))

        if not casters:
            return
        eff_gy = float(ground_y) if ground_y is not None else (min_y_all - 2.0)
        cx = 0.5 * (min_x + max_x)
        cz = 0.5 * (min_z + max_z)
        half_sz = max(180.0, max(max_x - min_x, max_z - min_z) * 1.45)

        while len(casters) < 8:
            casters.append((0.0, eff_gy, 0.0, 1.0))
        casters = casters[:8]

        ctx = self._ctx
        self._fbo.depth_mask = False
        ctx.disable(moderngl.CULL_FACE)
        prog = self._prog_contact
        prog["u_view"].write(np.ascontiguousarray(view_mat.T, dtype=np.float32).tobytes())
        prog["u_proj"].write(np.ascontiguousarray(proj_mat.T, dtype=np.float32).tobytes())
        lvp = lighting.light_vp if lighting.light_vp is not None else np.eye(4, dtype=np.float32)
        prog["u_light_vp"].write(np.ascontiguousarray(lvp.T, dtype=np.float32).tobytes())
        self._safe_uniform(prog, "u_plane_center", (cx, eff_gy, cz))
        self._safe_uniform(prog, "u_plane_half_size", float(half_sz))
        self._safe_uniform(prog, "u_ground_y", eff_gy)
        self._safe_uniform(prog, "u_contact_alpha", float(max(0.0, min(1.0, contact_alpha))))
        self._safe_uniform(prog, "u_caster_count", min(8, len([c for c in casters if c[3] > 1.5])))
        self._safe_uniform(prog, "u_casters", casters)
        if lighting.shadows and self._shadow_depth_tex is not None:
            self._shadow_depth_tex.use(location=5)
            self._safe_uniform(prog, "u_shadow_tex", 5)
            self._safe_uniform(prog, "u_use_shadows", 1)
            self._safe_uniform(prog, "u_shadow_bias", float(lighting.shadow_bias))
        else:
            self._safe_uniform(prog, "u_use_shadows", 0)
        self._quad_vao_contact.render()
        self._fbo.depth_mask = True

    def _readback_fbo_surface(self, dof_params: Optional[Tuple[GL3DCamera, Optional[float], float, float, float, float, int]] = None) -> Surface:
        """Internal helper to readback fbo surface (with optional 3D Z-buffer DoF)."""
        buf_size = self.width * self.height * 4
        if getattr(self, "_readback_buffer", None) is None or len(self._readback_buffer) != buf_size:
            self._readback_buffer = bytearray(buf_size)
        if getattr(self, "actual_samples", 0) > 1 and self._resolve_fbo is not None:
            self._ctx.copy_framebuffer(self._resolve_fbo, self._msaa_fbo)
            src_fbo = self._resolve_fbo
        else:
            src_fbo = self._fbo

        if dof_params is not None:
            cam, f_dist, f_rng, falloff_rng, max_b, b_boost, blades = dof_params
            if max_b > 0.5 and self._apply_3d_depth_dof(cam, f_dist, f_rng, falloff_rng, max_b, b_boost, blades):
                src_fbo = self._dof_fbo

        src_fbo.read_into(self._readback_buffer, components=4)
        return Surface.from_bytes(self._readback_buffer, (self.width, self.height), _NATIVE_SKIA_COLOR_TYPE, alpha_type="premul", copy=False)

    def render(
        self,
        meshes: List[GL3DMesh],
        camera: GL3DCamera,
        light_dir: Tuple[float, float, float] = (0.5, 1.0, -0.8),
        light_color: Tuple[float, float, float] = (1.0, 1.0, 1.0),
        clear: bool = True,
        lights: Optional[List[GL3DLight]] = None,
        *,
        shadows: bool = False,
        shadow_map_size: int = 1024,
        shadow_bias: float = 0.0025,
        shadow_ortho_size: Optional[float] = None,
        tone_map: Optional[bool] = None,
        dof: bool = False,
        dof_focus_dist: Optional[float] = None,
        dof_focal_range: float = 180.0,
        dof_falloff_range: float = 450.0,
        dof_max_blur: float = 12.0,
        dof_bokeh_boost: float = 1.4,
        dof_aperture_blades: int = 6,
        fog: bool = False,
        fog_color: Tuple[float, float, float] = (12, 16, 26),
        fog_density: float = 0.0012,
        fog_start: float = 650.0,
        contact_shadow: bool = False,
        ground_y: Optional[float] = None,
        contact_shadow_alpha: float = 0.48,
        auto_attribution: bool = True,
    ) -> Optional[Surface]:
        """Renders 3D meshes with depth testing, optional shadow mapping, DoF, fog, and contact shadow."""
        if not self.is_active or self._ctx is None or self._fbo is None:
            return None
        eff_tone_map = get_gl3d_tone_map() if tone_map is None else bool(tone_map)
        dof_spec = (
            (camera, dof_focus_dist, float(dof_focal_range), float(dof_falloff_range),
             float(dof_max_blur), float(dof_bokeh_boost), int(dof_aperture_blades))
            if dof else None
        )
        fc = tuple((float(c) / 255.0 if float(c) > 1.0 else float(c)) for c in fog_color[:3])
        fog_spec = (bool(fog), fc, float(fog_density), float(fog_start))
        contact_spec = (bool(contact_shadow), ground_y, float(contact_shadow_alpha))
        with shared_gl_context():
            surf = self._render_internal(
                meshes, camera, (light_dir, light_color), clear, lights,
                (bool(shadows), int(shadow_map_size), float(shadow_bias), shadow_ortho_size),
                tone_map=eff_tone_map,
                dof_params=dof_spec,
                fog_spec=fog_spec,
                contact_spec=contact_spec,
            )
        if surf is not None and auto_attribution:
            notices: List[str] = []
            for m in meshes:
                mat = getattr(m, "material", None)
                if mat is not None and (not getattr(mat, "show_faces", True) or float(getattr(mat, "opacity", 1.0)) <= 0.001):
                    continue
                if not getattr(m, "_has_opaque_verts", True) and not getattr(m, "_has_translucent_verts", False):
                    continue
                attr = getattr(m, "_anatomy_attribution", None)
                if attr and str(attr) not in notices:
                    notices.append(str(attr))
            if notices:
                surf._attribution_notices = tuple(notices)
        return surf

    def _draw_wire_meshes_solid_pass(
        self, wire_meshes: List[GL3DMesh], view_mat: np.ndarray, proj_mat: np.ndarray,
        camera: GL3DCamera, lighting: _GLPassLighting,
    ) -> None:
        """Internal helper to draw wire meshes solid pass."""
        ctx = self._ctx
        self._fbo.depth_mask = True
        if not wire_meshes:
            return
        try:
            ctx.polygon_offset = (-1.5, -1.5)
        except _GL_OP_ERRS:
            pass
        for mesh in wire_meshes:
            if getattr(mesh, "is_closed", True):
                ctx.enable(moderngl.CULL_FACE)
                ctx.cull_face = "back"
            else:
                ctx.disable(moderngl.CULL_FACE)
            self._render_solid_mesh(mesh, view_mat, proj_mat, camera, lighting, is_backface=False)
        try:
            ctx.polygon_offset = (0.0, 0.0)
            ctx.disable(moderngl.CULL_FACE)
        except _GL_OP_ERRS:
            pass

    def _render_translucent_and_wire_passes(
        self, ctx, meshes: List[GL3DMesh], translucent_meshes: List[Tuple[GL3DMesh, int]], wire_meshes: List[GL3DMesh],
        view_mat: np.ndarray, proj_mat: np.ndarray, camera: GL3DCamera, lighting: _GLPassLighting,
    ) -> None:
        """Internal helper to render translucent and wire passes."""
        if translucent_meshes:
            ctx.enable(moderngl.CULL_FACE)
            ctx.cull_face = "front"
            self._fbo.depth_mask = False
            for mesh, alpha_pass in translucent_meshes:
                if getattr(mesh, "is_closed", True) and not getattr(mesh, "is_wireframe_mesh", False) and not getattr(mesh.material, "is_wireframe", False):
                    self._render_solid_mesh(mesh, view_mat, proj_mat, camera, lighting, is_backface=True, alpha_pass=alpha_pass)

        try:
            ctx.enable(moderngl.PROGRAM_POINT_SIZE)
        except _GL_OP_ERRS:
            pass
        ctx.disable(moderngl.CULL_FACE)
        self._fbo.depth_mask = False
        self._draw_wire_pass(meshes, view_mat, proj_mat, camera, back_pass=True)

        for mesh, alpha_pass in translucent_meshes:
            if getattr(mesh, "is_closed", True):
                ctx.enable(moderngl.CULL_FACE)
                ctx.cull_face = "back"
            else:
                ctx.disable(moderngl.CULL_FACE)
            self._render_solid_mesh(mesh, view_mat, proj_mat, camera, lighting, is_backface=False, alpha_pass=alpha_pass)

        try:
            ctx.polygon_offset = (0.0, 0.0)
            ctx.disable(moderngl.CULL_FACE)
        except _GL_OP_ERRS:
            pass
        self._draw_wire_meshes_solid_pass(wire_meshes, view_mat, proj_mat, camera, lighting)
        self._draw_wire_pass(meshes, view_mat, proj_mat, camera, back_pass=False)

    def _render_internal(
        self, meshes: List[GL3DMesh], camera: GL3DCamera,
        light_spec: Tuple[Tuple[float, float, float], Tuple[float, float, float]],
        clear: bool, lights: Optional[List[GL3DLight]],
        shadow_spec: Tuple[bool, int, float, Optional[float]],
        tone_map: bool = True,
        dof_params: Optional[Tuple[GL3DCamera, Optional[float], float, float, float, float, int]] = None,
        fog_spec: Tuple[bool, Tuple[float, float, float], float, float] = (False, (0.05, 0.06, 0.10), 0.0012, 650.0),
        contact_spec: Tuple[bool, Optional[float], float] = (False, None, 0.48),
    ) -> Optional[Surface]:
        """Internal helper to render internal."""
        self._last_camera = camera
        light_dir, light_color = light_spec
        shadows, shadow_map_size, shadow_bias, shadow_ortho_size = shadow_spec
        fog_enabled, fog_color, fog_density, fog_start = fog_spec
        contact_shadow, ground_y, contact_alpha = contact_spec
        ctx = self._ctx
        for mesh in meshes:
            self._ensure_gl_buffers(mesh)

        ld_arr = np.array(lights[0].direction if (lights and str(lights[0].kind).lower() == "directional") else light_dir, dtype=np.float32)
        ld_norm = float(np.linalg.norm(ld_arr))
        norm_light = tuple(float(x) for x in (ld_arr / ld_norm if ld_norm > 1e-6 else np.array([0.0, 1.0, 0.0], dtype=np.float32)))
        light_vp = self._render_shadow_pass(meshes, norm_light, shadow_map_size, shadow_ortho_size) if shadows else None
        lighting = _GLPassLighting(norm_light, light_color, lights, light_vp, shadows, shadow_bias)

        self._fbo.use()
        ctx.viewport = (0, 0, self.width, self.height)
        ctx.front_face = "cw"
        for prog in (self._prog_solid, self._prog_wire, getattr(self, "_prog_point", None)):
            if prog is not None:
                self._safe_uniform(prog, "u_target_bgra", _TARGET_BGRA)
        for prog in (self._prog_solid, self._prog_wire):
            if prog is not None:
                self._safe_uniform(prog, "u_fog_enabled", 1 if fog_enabled else 0)
                self._safe_uniform(prog, "u_fog_color", fog_color)
                self._safe_uniform(prog, "u_fog_density", float(fog_density))
                self._safe_uniform(prog, "u_fog_start", float(fog_start))
        self._safe_uniform(self._prog_solid, "u_tone_map", 1 if tone_map else 0)
        self._fbo.depth_mask = True
        if clear:
            ctx.clear(0.0, 0.0, 0.0, 0.0, depth=1.0)
        ctx.enable(moderngl.DEPTH_TEST)
        ctx.depth_func = "<="
        ctx.enable(moderngl.BLEND)
        ctx.blend_func = (moderngl.SRC_ALPHA, moderngl.ONE_MINUS_SRC_ALPHA, moderngl.ONE, moderngl.ONE_MINUS_SRC_ALPHA)

        view_mat, proj_mat = camera.get_view_matrix(), camera.get_projection_matrix(self.width, self.height)
        if contact_shadow:
            self._render_contact_shadow_pass(meshes, view_mat, proj_mat, lighting, ground_y, contact_alpha)
        opaque_meshes, translucent_meshes, wire_meshes = self._partition_meshes(meshes, view_mat)

        self._fbo.depth_mask = True
        has_wire_overlay = bool(wire_meshes) or any(
            (
                bool(getattr(getattr(m, "material", None), "show_wireframe", False))
                and getattr(m, "_vao_wire", None) is not None
            )
            or bool(getattr(m, "is_wireframe_mesh", False))
            or bool(getattr(getattr(m, "material", None), "is_wireframe", False))
            for m in meshes
        )
        try:
            ctx.polygon_offset = (1.5, 1.5) if has_wire_overlay else (0.0, 0.0)
        except _GL_OP_ERRS:
            pass
        for mesh, alpha_pass in opaque_meshes:
            mat = getattr(mesh, "material", None)
            if mat is not None and getattr(mat, "cull_backfaces", False) and getattr(mesh, "clip_plane", None) is None:
                ctx.enable(moderngl.CULL_FACE)
                ctx.cull_face = "back"
            else:
                ctx.disable(moderngl.CULL_FACE)
            self._render_solid_mesh(mesh, view_mat, proj_mat, camera, lighting, is_backface=False, alpha_pass=alpha_pass)
        ctx.disable(moderngl.CULL_FACE)
        self._render_translucent_and_wire_passes(ctx, meshes, translucent_meshes, wire_meshes, view_mat, proj_mat, camera, lighting)
        ctx.front_face = "ccw"
        return self._readback_fbo_surface(dof_params=dof_params)

    def destroy(self) -> None:
        """Releases per-renderer OpenGL FBO and texture resources while preserving shared context programs."""
        with shared_gl_context():
            self._release_buffers()
            self.is_active = False


_SHARED_RENDERER_POOL_MAX = 6
_SHARED_GL3D_RENDERERS: "OrderedDict[Tuple[int, int], GL3DRenderer]" = OrderedDict()


def get_shared_gl3d_renderer(width: int = 1920, height: int = 1080, require: bool = False) -> Optional[GL3DRenderer]:
    """Returns a cached offscreen ``GL3DRenderer`` from an LRU pool keyed by ``(width, height)``."""
    if not is_moderngl_available(require=require):
        return None
    key = (max(1, int(width)), max(1, int(height)))
    renderer = _SHARED_GL3D_RENDERERS.get(key)
    if renderer is not None:
        _SHARED_GL3D_RENDERERS.move_to_end(key)
        if not renderer.is_active:
            renderer._init_moderngl()
        return renderer

    renderer = GL3DRenderer(key[0], key[1])
    _SHARED_GL3D_RENDERERS[key] = renderer
    while len(_SHARED_GL3D_RENDERERS) > _SHARED_RENDERER_POOL_MAX:
        _, evicted = _SHARED_GL3D_RENDERERS.popitem(last=False)
        evicted.destroy()
    return renderer

__all__ = [
    "GL3DRenderer",
    "get_gl3d_tone_map",
    "get_shared_gl3d_renderer",
    "gl3d_tone_map_override",
    "set_gl3d_tone_map",
]
