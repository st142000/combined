"""
Material Presets, Edge Color Resolution, 2D Billboard Overlays, and ModernGL Draw Mixin
for `_Shape3DBase`.
"""

import colorsys
import math
from typing import Any, List, Optional, Tuple

from engine.camera import Camera3D
from engine.core.rect import Rect, compute_viewport_fit
from engine.core.surface import Surface
from engine.shaders import is_moderngl_available
from engine.utils.math import clamp as _clamp
from ._helpers import _get_shape_font, _normalize_corner_caps, _project_verts
from .gl_camera import GL3DCamera
from .gl_material import GL3DMaterial
from .gl_renderer import get_shared_gl3d_renderer


_NAMED_RGB = {
    "white": (255, 255, 255), "black": (0, 0, 0), "red": (255, 60, 60),
    "green": (60, 220, 100), "blue": (60, 140, 255), "yellow": (255, 220, 60),
    "cyan": (0, 240, 255), "aqua": (0, 240, 255), "magenta": (255, 60, 220),
    "purple": (175, 85, 255), "violet": (160, 100, 255), "orange": (255, 150, 40),
    "pink": (255, 110, 180), "gold": (255, 200, 50), "silver": (192, 192, 200),
    "gray": (140, 145, 160), "grey": (140, 145, 160), "teal": (0, 200, 180),
    "lime": (120, 255, 60), "navy": (30, 60, 140), "indigo": (85, 60, 200),
}


def _parse_rgb_string(val: str) -> Optional[Tuple[int, int, int]]:
    """Parse hex (#RGB, #RRGGBB, #RRGGBBAA) or named CSS/scene color string into (r, g, b)."""
    s = val.strip().lower()
    if s in _NAMED_RGB:
        return _NAMED_RGB[s]
    hex_str = s[1:] if s.startswith("#") else (s[2:] if s.startswith("0x") else "")
    if hex_str:
        try:
            if len(hex_str) == 3:
                return tuple(int(c * 2, 16) for c in hex_str)  # type: ignore[return-value]
            if len(hex_str) in (6, 8):
                return (int(hex_str[0:2], 16), int(hex_str[2:4], 16), int(hex_str[4:6], 16))
        except ValueError:
            return None
    return None


class _Shape3DRenderMixin:
    """Material preset builders, dynamic edge colors, 2D overlays, and GPU draw pipeline."""

    def _resolve_named_or_axis_edge_color(self, colors: str, edge_idx: int, v1_idx: int, v2_idx: int, alpha: int) -> Tuple[int, int, int, int]:
        """Internal helper to resolve named or axis edge color."""
        s_low = colors.lower().strip()
        if s_low in ('rainbow', 'hsv', 'spectrum'):
            total_e = max(1, len(self._edges) if self._edges else 12)
            r, g, b = colorsys.hsv_to_rgb((edge_idx / float(total_e)) % 1.0, 0.90, 1.0)
            return (int(r * 255), int(g * 255), int(b * 255), alpha)
        if s_low in ('axes', 'axis', 'xyz'):
            if self._verts and v1_idx < len(self._verts) and v2_idx < len(self._verts):
                p1, p2 = self._verts[v1_idx], self._verts[v2_idx]
                dx, dy, dz = abs(p2[0] - p1[0]), abs(p2[1] - p1[1]), abs(p2[2] - p1[2])
                if dx >= dy and dx >= dz:
                    return (255, 60, 60, alpha)
                if dy >= dx and dy >= dz:
                    return (60, 255, 80, alpha)
                return (60, 140, 255, alpha)
            c = ((255, 60, 60), (60, 255, 80), (60, 140, 255))[edge_idx % 3]
            return (*c, alpha)
        parsed = _parse_rgb_string(s_low)
        if parsed is not None:
            return (parsed[0], parsed[1], parsed[2], alpha)
        fallback = self.edge_color or self.grid_color or self.fill_color or (0, 240, 255)
        return (int(fallback[0]), int(fallback[1]), int(fallback[2]), alpha)

    def _get_edge_color(self, edge_idx: int, v1_idx: int = 0, v2_idx: int = 1) -> Tuple[int, int, int, int]:
        """Resolves RGBA (r, g, b, a) in [0..255] for edge at `edge_idx`."""
        colors = self.edge_colors
        alpha = int(self.edge_alpha)
        fallback = self.edge_color or self.grid_color or self.fill_color or (0, 240, 255)

        if colors is None:
            return (int(fallback[0]), int(fallback[1]), int(fallback[2]), alpha)
        if isinstance(colors, str):
            return self._resolve_named_or_axis_edge_color(colors, edge_idx, v1_idx, v2_idx, alpha)

        item = None
        if callable(colors):
            p1 = self._verts[v1_idx] if (self._verts and v1_idx < len(self._verts)) else (0.0, 0.0, 0.0)
            p2 = self._verts[v2_idx] if (self._verts and v2_idx < len(self._verts)) else (0.0, 0.0, 0.0)
            try:
                item = colors(edge_idx, p1, p2)
            except (TypeError, ValueError, IndexError):
                item = None
        if item is None and isinstance(colors, dict):
            item = colors.get(edge_idx, colors.get((v1_idx, v2_idx), colors.get((v2_idx, v1_idx))))
        if item is None and isinstance(colors, (list, tuple)) and len(colors) > 0:
            if isinstance(colors[0], (list, tuple, str)):
                item = colors[edge_idx % len(colors)]
            elif len(colors) in (3, 4) and all(isinstance(c, (int, float)) for c in colors):
                item = colors

        if isinstance(item, (tuple, list)) and len(item) >= 3:
            return (int(item[0]), int(item[1]), int(item[2]), int(item[3]) if len(item) > 3 else alpha)
        return (int(fallback[0]), int(fallback[1]), int(fallback[2]), alpha)

    def get_edge_colors(self) -> List[Tuple[int, int, int]]:
        """Returns the list of resolved (r, g, b) colors for all edges."""
        if not self._edges:
            return []
        return [self._get_edge_color(i, e[0], e[1])[:3] for i, e in enumerate(self._edges)]

    def _eased(self) -> float:
        """Internal helper to eased."""
        return self._easing_fn(_clamp(self.progress, 0.0, 1.0))

    @property
    def show_wireframe(self) -> bool:
        """Show wireframe."""
        return self._show_wireframe

    @show_wireframe.setter
    def show_wireframe(self, val: bool):
        """Show wireframe."""
        val_b = bool(val)
        changed = (getattr(self, '_show_wireframe', None) != val_b)
        self._show_wireframe = val_b
        if self.material is not None:
            self.material.show_wireframe = val_b
        if self._cached_gl_mesh is not None and self._cached_gl_mesh.material is not None:
            self._cached_gl_mesh.material.show_wireframe = val_b
        if changed and self._is_curved_solid():
            self._rebuild()

    @property
    def show_edges(self) -> bool:
        """Show edges."""
        return self._show_wireframe

    @show_edges.setter
    def show_edges(self, val: bool):
        """Show edges."""
        self.show_wireframe = bool(val)

    @property
    def show_grid(self) -> bool:
        """Show grid."""
        return self._show_wireframe

    @show_grid.setter
    def show_grid(self, val: bool):
        """Show grid."""
        self.show_wireframe = bool(val)

    def _sync_material_wireframe(self) -> None:
        """Synchronizes wireframe/grid parameters to `self.material`."""
        if self.material is None:
            return
        self.material.show_wireframe = bool(self.show_wireframe)
        if not self.show_wireframe:
            return
        is_curved = self._is_curved_solid()
        c = self.grid_color if (is_curved and self.grid_color is not None) else self.edge_color
        a = self.grid_alpha if (is_curved and self.grid_alpha is not None) else self.edge_alpha
        w = self.grid_width if (is_curved and self.grid_width is not None) else self.stroke_width
        if c is not None and not isinstance(c, (str, list, dict)) and not callable(c):
            r, g, b = [x / 255.0 for x in c[:3]]
            self.material.wire_color = (r, g, b, (a if a is not None else 255) / 255.0)
        if w is not None:
            self.material.wire_width = float(w)
        if is_curved:
            self.material.show_back_wireframe = True
            self.material.back_wire_alpha = float(self.back_wire_alpha if self.back_wire_alpha is not None else 0.25)
            self.material.wire_depth_bias = max(0.0012, float(self.wire_depth_bias if self.wire_depth_bias else self.material.wire_depth_bias))
            self.material.corner_caps = False
            return
        self.material.show_back_wireframe = bool(self.show_back_wireframe)
        self.material.back_wire_alpha = float(self.back_wire_alpha if self.back_wire_alpha is not None else 0.40)
        self.material.wire_depth_bias = max(0.0015, float(self.wire_depth_bias if self.wire_depth_bias else self.material.wire_depth_bias))
        self.material.corner_caps = _normalize_corner_caps(self.corner_caps, default=False)
        self.material.corner_cap_size = float(self.corner_cap_size if self.corner_cap_size is not None else self.stroke_width)

    def set_material(self, material: Any):
        """Assigns a custom GL3DMaterial to this shape."""
        self.material = material
        if material is not None:
            self._material_base_opacity = float(getattr(material, 'base_opacity', getattr(material, 'opacity', 1.0)))
            if not hasattr(material, 'base_opacity'):
                material.base_opacity = self._material_base_opacity
            self._sync_material_wireframe()
        else:
            self._material_base_opacity = None
        if self._cached_gl_mesh is not None:
            self._cached_gl_mesh.material = material
        return self

    def _apply_preset_material(
        self,
        material: GL3DMaterial,
        fill_color: Optional[Tuple[int, int, int]] = None,
        *,
        metallic: Optional[float] = None,
        roughness: Optional[float] = None,
        base_opacity: float = 1.0,
        face_alpha: Optional[int] = None,
    ):
        """Internal helper to apply preset material."""
        if fill_color is not None:
            self.fill_color = fill_color
        self.show_faces = True
        if metallic is not None:
            self.metallic = float(metallic)
        if roughness is not None:
            self.roughness = float(roughness)
        if face_alpha is not None:
            self.face_alpha = int(face_alpha)
        self.material = material
        self._sync_material_wireframe()
        self._material_base_opacity = float(base_opacity)
        self._geometry_dirty = True
        return self

    def as_realistic(self, color: Optional[Tuple[int, int, int]] = None,
                     metallic: float = 0.08, roughness: float = 0.30,
                     specular: float = 0.85, env: float = 0.55):
        """Applies realistic PBR material with microfacet GGX highlights."""
        col = color or self.fill_color
        return self._apply_preset_material(
            GL3DMaterial.realistic(col, metallic=metallic, roughness=roughness, specular=specular, env=env),
            col, metallic=metallic, roughness=roughness,
        )

    def as_metallic(self, color: Optional[Tuple[int, int, int]] = None,
                    roughness: float = 0.18, env: float = 0.85):
        """Applies reflective metallic material sheen."""
        col = color or (220, 230, 250)
        return self._apply_preset_material(GL3DMaterial.metallic(col, roughness=roughness, env=env), col, metallic=0.95, roughness=roughness)

    def as_gold(self, roughness: float = 0.16):
        """Applies 24-Karat polished gold material."""
        return self._apply_preset_material(GL3DMaterial.gold(roughness=roughness), (255, 215, 60), metallic=0.95, roughness=roughness)

    def as_chrome(self, roughness: float = 0.10):
        """Applies mirror-finish chrome material."""
        return self._apply_preset_material(GL3DMaterial.chrome(roughness=roughness), (235, 240, 250), metallic=0.95, roughness=roughness)

    def as_copper(self, roughness: float = 0.20):
        """Applies warm polished copper material."""
        return self._apply_preset_material(GL3DMaterial.copper(roughness=roughness), (255, 140, 100), metallic=0.95, roughness=roughness)

    def as_ceramic(self, color: Optional[Tuple[int, int, int]] = None, roughness: float = 0.22):
        """Applies smooth glazed ceramic material."""
        col = color or (245, 245, 250)
        return self._apply_preset_material(GL3DMaterial.ceramic(col, roughness=roughness), col, metallic=0.02, roughness=roughness)

    def as_matte(self, color: Optional[Tuple[int, int, int]] = None, roughness: float = 0.70):
        """Applies matte clay material."""
        col = color or (180, 190, 205)
        return self._apply_preset_material(GL3DMaterial.matte(col, roughness=roughness), col, metallic=0.0, roughness=roughness)

    def as_glass(self, color: Optional[Tuple[int, int, int]] = None, opacity: float = 0.55, roughness: float = 0.08):
        """Applies translucent optical glass material."""
        col = color or (180, 225, 255)
        return self._apply_preset_material(
            GL3DMaterial.glass(col, opacity=opacity, roughness=roughness),
            col, metallic=0.04, roughness=roughness, base_opacity=opacity, face_alpha=int(round(opacity * 255)),
        )

    def as_neon(self, color: Optional[Tuple[int, int, int]] = None, specular: float = 0.85, rim: float = 0.80):
        """Applies vibrant neon material tuned for bloom and rim glow."""
        col = color or self.fill_color
        return self._apply_preset_material(GL3DMaterial.neon(col, specular=specular, rim=rim), col)

    def as_wireframe(self, color: Optional[Tuple[int, int, int]] = None):
        """Converts shape to pure wireframe rendering."""
        col = color or self.edge_color
        self.edge_color = col
        self.show_faces = False
        self.show_wireframe = True
        self.material = GL3DMaterial.wireframe_only(col)
        self._material_base_opacity = 1.0
        self._geometry_dirty = True
        return self

    def _is_curved_solid(self) -> bool:
        """Returns True if the shape has continuous curvature requiring smooth vertex normals and UV grids."""
        curved_names = {
            "Sphere3D", "Torus3D", "Cylinder3D", "Cone3D",
            "Capsule3D", "Hemisphere3D", "Frustum3D", "ParametricSurface3D",
            "SolidOfRevolution3D", "SurfaceOfRevolution3D",
            "Sphere", "Torus", "Cylinder", "Cone", "Capsule", "Hemisphere", "Frustum", "ParametricSurface",
        }
        return self.__class__.__name__ in curved_names or any(b.__name__ in curved_names for b in self.__class__.__mro__)

    def _build_default_gl_material(self) -> GL3DMaterial:
        """Internal helper to build default gl material."""
        r, g, b = [c / 255.0 for c in self.fill_color[:3]]
        is_curved = self._is_curved_solid()
        c_wire = self.grid_color if (is_curved and self.grid_color is not None) else self.edge_color
        a_wire = self.grid_alpha if (is_curved and self.grid_alpha is not None) else self.edge_alpha
        w_wire = self.grid_width if (is_curved and self.grid_width is not None) else self.stroke_width

        if c_wire is not None and not isinstance(c_wire, (str, list, dict)) and not callable(c_wire):
            er, eg, eb = [c / 255.0 for c in c_wire[:3]]
        else:
            er, eg, eb = (0.0, 0.94, 1.0)

        sys_alpha = _clamp(self.opacity, 0, 255) / 255.0
        fa = (self.face_alpha / 255.0) * sys_alpha
        ea = ((a_wire if a_wire is not None else 220) / 255.0) * sys_alpha
        rc = tuple(c / 255.0 for c in self.rim_color[:3]) if self.rim_color else (r, g, b)

        return GL3DMaterial(
            color=(r, g, b, fa),
            ambient=float(self.ambient),
            specular_strength=float(self.specular_strength),
            shininess=float(self.shininess),
            rim_strength=float(self.rim_strength),
            rim_color=rc,
            opacity=fa,
            base_opacity=self.face_alpha / 255.0,
            show_faces=bool(self.show_faces and len(self._faces) > 0),
            show_wireframe=bool(self.show_wireframe and len(self._edges) > 0),
            wire_color=(er, eg, eb, ea),
            wire_width=float(w_wire if w_wire is not None else 1.5),
            wire_depth_bias=max(0.0012 if is_curved else 0.0015, float(self.wire_depth_bias)),
            show_back_wireframe=True if is_curved else bool(self.show_back_wireframe),
            back_wire_alpha=float(self.back_wire_alpha if self.back_wire_alpha is not None else (0.25 if is_curved else 0.40)),
            corner_caps=False if is_curved else _normalize_corner_caps(self.corner_caps, default=False),
            corner_cap_size=float(self.corner_cap_size if self.corner_cap_size is not None else self.stroke_width),
            roughness=float(self.roughness),
            metallic=float(self.metallic),
            env_strength=float(self.env_strength),
            wrap_diffuse=float(self.wrap_diffuse),
        )

    def _draw_overlay_annotations(self, surface: Surface, camera_2d=None) -> None:
        """Draws 2D billboard vertex names or annotations on top of the 3D geometry."""
        has_labels = self.show_vertex_labels or self.show_labels
        show_verts = self.show_verts
        if (not has_labels and not show_verts) or not self._verts:
            return
        ep = self._eased()
        if ep <= 0:
            return

        surf_w, surf_h = surface.get_size()
        if camera_2d is not None and getattr(camera_2d, 'zoom', None):
            zoom = float(camera_2d.zoom)
        elif self.cam is not None and getattr(self.cam, 'screen_w', 0) > 0 and getattr(self.cam, 'screen_h', 0) > 0:
            zoom = compute_viewport_fit(self.cam.screen_w, self.cam.screen_h)[0]
        else:
            zoom = compute_viewport_fit(surf_w, surf_h)[0]
        zoom = max(0.25, zoom)

        s = self.scale_3d if self.scale_3d is not None else self.scale
        ep_s = ep if ep < 0.999 else 1.0
        if isinstance(s, (int, float)):
            scaled_verts = [(v[0] * s * ep_s, v[1] * s * ep_s, v[2] * s * ep_s) for v in self._verts]
        else:
            scaled_verts = [(v[0] * s[0] * ep_s, v[1] * s[1] * ep_s, v[2] * s[2] * ep_s) for v in self._verts]

        proj = _project_verts(scaled_verts, self.cam, tuple(self.pos3d), self._rot_mat, camera_2d)
        if not proj:
            return

        ox, oy = int(round(self.x * zoom)), int(round(self.y * zoom))
        if show_verts:
            self._draw_vertex_dots(surface, proj, ox, oy, zoom, ep)
        if has_labels:
            self._draw_vertex_labels(surface, proj, ox, oy, zoom, ep)

    def _draw_vertex_dots(self, surface: Surface, proj: dict, ox: int, oy: int, zoom: float, ep: float) -> None:
        """Internal helper to draw vertex dots."""
        va = int(self.edge_alpha * (self.opacity / 255.0) * ep)
        vc = (*self.vert_color[:3], va)
        vr = max(2, int(self.vert_radius * zoom * (0.3 + 0.7 * ep)))
        for i in proj:
            surface.draw_circle((int(round(proj[i][0])) + ox, int(round(proj[i][1])) + oy), vr, color=vc)

    def _draw_vertex_labels(self, surface: Surface, proj: dict, ox: int, oy: int, zoom: float, ep: float) -> None:
        """Internal helper to draw vertex labels."""
        sys_alpha = int(_clamp(self.opacity, 0, 255) * ep)
        if sys_alpha <= 0:
            return
        if self.label_size is not None:
            eff_lbl_size = self.label_size
        else:
            r_3d = self.radius or self.size or self.side
            if r_3d is None:
                r_3d = max(math.hypot(v[0], v[1], v[2]) for v in self._verts) if self._verts else 140.0
            eff_lbl_size = max(22.0, min(64.0, float(r_3d) * 0.18))

        font = _get_shape_font(self.label_font, max(11, int(round(eff_lbl_size * zoom))))
        lbl_col = self.label_color or self.edge_color or (0, 240, 255)
        text_col = (*lbl_col[:3], sys_alpha)
        vnames = self._vertex_names
        badge_pad, border_radius = max(2, int(3 * zoom)), max(2, int(4 * zoom))
        cx_p, cy_p = sum(p[0] for p in proj.values()) / len(proj), sum(p[1] for p in proj.values()) / len(proj)
        placed_boxes: List[Tuple[float, float, float, float]] = []
        pad_sep = max(3.0, 4.0 * zoom)

        for i in range(len(self._verts)):
            if i not in proj:
                continue
            sx, sy, _ = proj[i]
            name = vnames[i] if (vnames and i < len(vnames)) else str(i)
            tw, th = font.text_size(name)
            use_bg = self.show_label_bg
            bw, bh = tw + (badge_pad * 2 if use_bg else 0), th + (badge_pad * 2 if use_bg else 0)
            dx, dy = sx - cx_p, sy - cy_p
            dist = math.hypot(dx, dy)
            ux, uy = (dx / dist, dy / dist) if dist > 1e-3 else (0.70710678, -0.70710678)
            push = max(12.0 * zoom, 0.5 * (abs(ux) * bw + abs(uy) * bh) + 8.0 * zoom)
            lx_c, ly_c = sx + ox + ux * push, sy + oy + uy * push

            for _ in range(4):
                box = (lx_c - bw * 0.5, ly_c - bh * 0.5, lx_c + bw * 0.5, ly_c + bh * 0.5)
                if not any(max(0.0, max(box[0] - b2[2], b2[0] - box[2])) < pad_sep and max(0.0, max(box[1] - b2[3], b2[1] - box[3])) < pad_sep for b2 in placed_boxes):
                    break
                lx_c += ux * (bh + pad_sep)
                ly_c += uy * (bh + pad_sep)

            placed_boxes.append((lx_c - bw * 0.5, ly_c - bh * 0.5, lx_c + bw * 0.5, ly_c + bh * 0.5))
            tx, ty = int(round(lx_c - bw * 0.5)), int(round(ly_c - bh * 0.5))
            if use_bg:
                surface.draw_rect(Rect(tx, ty, bw, bh), (8, 18, 36, min(210, int(sys_alpha * 0.85))), border_radius=border_radius)
                surface.draw_rect(Rect(tx, ty, bw, bh), (*lbl_col[:3], int(sys_alpha * 0.7)), width=1, border_radius=border_radius)
                font.draw_to_canvas(surface.canvas, name, (tx + badge_pad, ty + badge_pad), text_col)
            else:
                font.draw_to_canvas(surface.canvas, name, (tx + 1, ty + 1), (0, 0, 0, int(sys_alpha * 0.75)))
                font.draw_to_canvas(surface.canvas, name, (tx, ty), text_col)

    def _resolve_render_meshes(self, gl_mesh):
        """Internal helper to resolve render meshes."""
        meshes = []
        mode = self.wire_mode
        is_tubes = (mode == 'tubes')
        is_miter = (mode in ('miter', 'cad', 'mitered', 'miter_ribbons', 'ribbons'))

        if self.show_faces and len(self._faces) > 0:
            if (is_tubes or is_miter) and gl_mesh.material is not None:
                gl_mesh.material.show_wireframe = False
            meshes.append(gl_mesh)

        if not (self.show_wireframe and (len(self._edges) > 0 or len(self._faces) > 0)):
            return meshes
        if is_tubes:
            tube_mesh = self.to_tube_mesh()
            meshes.append(tube_mesh if tube_mesh is not None else gl_mesh)
        elif is_miter:
            miter_mesh = self.to_miter_mesh()
            if miter_mesh is not None:
                meshes.append(miter_mesh)
            else:
                if gl_mesh.material is not None:
                    gl_mesh.material.show_wireframe = True
                if gl_mesh not in meshes:
                    meshes.append(gl_mesh)
        elif gl_mesh not in meshes:
            meshes.append(gl_mesh)
        return meshes

    def draw(self, surface: Surface, camera=None) -> None:
        """Projects and renders the 3D shape mesh onto ``surface``."""
        if not self.visible or self.opacity <= 0 or self._eased() <= 0:
            return
        w, h = surface.get_size()
        is_3d_cam = camera is not None and hasattr(camera, 'screen_w') and hasattr(camera, 'pos')
        if self.cam is None:
            self.cam = camera if is_3d_cam else Camera3D(
                pos=(0.0, 0.0, -800.0), look_at=(0.0, 0.0, 0.0), up=(0.0, 1.0, 0.0),
                fov=60.0, screen_w=w, screen_h=h,
            )
        active_cam = camera if is_3d_cam else self.cam
        cam_2d = camera if (camera is not None and not is_3d_cam) else None

        is_moderngl_available(require=True)
        renderer = get_shared_gl3d_renderer(w, h, require=True)
        gl_mesh = self.to_gl_mesh()
        if renderer is None or not renderer.is_active or gl_mesh is None:
            raise RuntimeError("ModernGL GL3DRenderer is unavailable for _Shape3DBase.")

        gl_surf = renderer.render(
            self._resolve_render_meshes(gl_mesh),
            GL3DCamera.from_perspective_camera(active_cam),
            light_dir=self.light_dir, light_color=self.light_color, clear=True,
        )
        if gl_surf is None:
            return
        zoom = self.resolve_zoom(surface, cam_2d)
        if cam_2d is not None and hasattr(cam_2d, 'transform'):
            bx, by = cam_2d.transform(float(self.x), float(self.y))
            cx0, cy0 = cam_2d.transform(0.0, 0.0)
            dest = (float(bx - cx0), float(by - cy0))
        else:
            dest = (float(self.x) * zoom, float(self.y) * zoom)
        surface.blit(gl_surf, dest)
        self._draw_overlay_annotations(surface, camera_2d=cam_2d)
        if hasattr(self, "_draw_highlight_overlay"):
            self._draw_highlight_overlay(surface, active_cam, cam_2d)


__all__ = ["_Shape3DRenderMixin"]
