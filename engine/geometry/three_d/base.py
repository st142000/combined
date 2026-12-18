"""Base module."""
import math
import numpy as np
from typing import Tuple, List, Optional, Callable, Union, Any

from engine.nodes import Node
from engine.utils.easing import Easing
from engine.camera import Camera3D, Quaternion
from .math_kernels import (
    _norm3,
    _rot_x,
    _rot_y,
    _rot_z,
    _rot_axis_angle,
    _mat_mul,
    _batch_world_verts_kernel,
)
from .mesh import _clamp
from .gl_mesh import GL3DMesh
from .gl_mesh_builder import _Shape3DMeshMixin
from .render_mixin import _Shape3DRenderMixin
from ._style_mixin import _Shape3DStyleMixin
from ._helpers import (
    _ensure_outward_faces,
    _project_verts,
    _normalize_corner_caps,
)


_EULER_MUL_ORDERS = {
    "xyz": lambda mx, my, mz: _mat_mul(mz, _mat_mul(my, mx)),
    "yxz": lambda mx, my, mz: _mat_mul(mz, _mat_mul(mx, my)),
    "zyx": lambda mx, my, mz: _mat_mul(mx, _mat_mul(my, mz)),
    "xzy": lambda mx, my, mz: _mat_mul(my, _mat_mul(mz, mx)),
    "zxy": lambda mx, my, mz: _mat_mul(my, _mat_mul(mx, mz)),
    "yzx": lambda mx, my, mz: _mat_mul(mx, _mat_mul(mz, my)),
}


# ─────────────────────────────────────────────────────────────────────────────
# Base 3D shape class
# ─────────────────────────────────────────────────────────────────────────────

class _Shape3DBase(_Shape3DMeshMixin, _Shape3DRenderMixin, _Shape3DStyleMixin, Node):
    """
    Internal base class for all 3D shapes.

    Mirrors _Shape2DBase conventions:
      - progress / easing  -> animated reveal
      - fill_color / face_alpha -> polygon face fill
      - edge_color / edge_alpha -> wireframe
      - shading = 'flat' | 'none'
      - pos3d -> world-space translation
      - rot_x_deg/rot_y_deg/rot_z_deg -> Euler rotation angles (degrees)
      - cam -> Camera3D
    """

    show_caps = False
    show_cap_grid = False
    cap_rings = 0
    cap_step = 1
    cap_spoke_step = 1
    show_equator = False
    equator_color = None
    show_label_bg = False
    wire_mode = "default"
    wire_depth_bias = 0.0
    show_back_wireframe = True
    back_wire_alpha = None
    corner_caps = False
    corner_cap_size = None
    scale_3d = None
    _uvs = None
    is_open_surface = False
    grid_step = 1
    lat_step = 1
    lon_step = 1
    u_step = 1
    v_step = 1
    minor_step = 1
    major_step = 1
    _material_base_opacity = None
    radius = None
    size = None
    side = None
    _preserve_face_winding: bool = False

    def __init__(
        self,
        color: Optional[Tuple[int, int, int]] = (80, 180, 255),
        fill_color: Optional[Tuple[int, int, int]] = None,
        pos3d: Tuple = (0.0, 0.0, 0.0),
        scale: Union[float, Tuple[float, float, float], List[float]] = 1.0,
        cam: Optional[Camera3D] = None,
        shading: str = "flat",
        material: Optional[Any] = None,
        progress: float = 1.0,
        **kwargs,
    ):
        """Initialize instance state."""
        opts = {"shading": shading, "material": material}
        for key in (
            "edge_color", "edge_colors", "grid_color", "grid_step",
            "show_edges", "show_grid", "show_wireframe", "stroke_width",
            "sharp_corners", "use_gl",
            "grid_alpha", "grid_width", "lat_step", "lon_step",
            "show_verts", "vert_radius", "vert_color", "corner_caps", "corner_cap_size",
            "wire_mode", "edge_radius", "edge_material", "wire_depth_bias",
            "show_vertex_labels", "show_labels", "show_label_bg", "vertex_names",
            "label_size", "label_color", "label_font",
            "light_dir", "light_color", "ambient", "specular_strength", "shininess",
            "rim_strength", "rim_color", "roughness", "metallic", "env_strength",
            "wrap_diffuse", "backface_cull",
        ):
            if key in kwargs:
                opts[key] = kwargs.pop(key)

        rot_x_deg = kwargs.pop("rot_x_deg", 0.0)
        rot_y_deg = kwargs.pop("rot_y_deg", 0.0)
        rot_z_deg = kwargs.pop("rot_z_deg", 0.0)
        face_alpha = kwargs.pop("face_alpha", 255)
        edge_alpha = kwargs.pop("edge_alpha", 220)
        show_faces = kwargs.pop("show_faces", True)
        easing = kwargs.pop("easing", None)
        self.parent: Optional[Any] = kwargs.pop("parent", None)
        super().__init__(color=color or (80, 180, 255), **kwargs)

        self.scale = scale
        self.fill_color = fill_color if fill_color is not None else (color or (80, 180, 255))
        self.face_alpha = int(_clamp(face_alpha, 0, 255))
        self.edge_alpha = int(_clamp(edge_alpha, 0, 255))
        self.show_faces = show_faces
        self._init_wireframe_and_colors(opts)
        self._init_annotations_and_shading(opts)

        self.pos3d = list(pos3d)
        self._rot_mat = _mat_mul(_rot_z(math.radians(rot_z_deg)), _mat_mul(_rot_y(math.radians(rot_y_deg)), _rot_x(math.radians(rot_x_deg))))
        self.quaternion: Optional[Quaternion] = None
        self.cam = cam
        self.progress = _clamp(progress, 0.0, 1.0)
        self._easing_fn: Callable = Easing.smooth_step if easing is None else (easing if callable(easing) else Easing.get(str(easing)))

        self._verts, self._faces, self._edges, self._vertex_normals = [], [], [], []
        self._cached_gl_mesh: Optional[GL3DMesh] = None
        self._geometry_dirty = self._gl_dirty = self._tube_dirty = self._miter_dirty = True
        self._rebuild()

    def _init_wireframe_and_colors(self, opts: dict) -> None:
        """Internal helper to init wireframe and colors."""
        is_curved = self._is_curved_solid()
        keys = (
            ("show_grid", "show_edges", "show_wireframe")
            if is_curved else
            ("show_edges", "show_grid", "show_wireframe")
        )
        active_wire = next((bool(opts[k]) for k in keys if opts.get(k) is not None), True)
        self._show_wireframe = active_wire

        edge_color = opts.get('edge_color')
        edge_colors = opts.get('edge_colors')
        grid_color = opts.get('grid_color')
        stroke_width = opts.get('stroke_width', 1.5)
        is_tuple_col = edge_color is not None and not isinstance(edge_color, (list, dict, str)) and not callable(edge_color)

        self.grid_color = grid_color if grid_color is not None else (edge_color if is_tuple_col else (0, 240, 255))
        self.grid_alpha = int(opts['grid_alpha']) if opts.get('grid_alpha') is not None else self.edge_alpha
        self.grid_width = float(opts['grid_width']) if opts.get('grid_width') is not None else stroke_width
        self.grid_step = max(1, int(opts.get('grid_step', 1)))
        self.lat_step = max(1, int(opts['lat_step'] if opts.get('lat_step') is not None else self.grid_step))
        self.lon_step = max(1, int(opts['lon_step'] if opts.get('lon_step') is not None else self.grid_step))

        self.edge_colors = edge_colors if edge_colors is not None else edge_color
        if is_tuple_col:
            self.edge_color = edge_color
        elif grid_color is not None:
            self.edge_color = grid_color
        else:
            self.edge_color = tuple(min(255, int(c * 1.5)) for c in self.fill_color)

        self.vert_color = opts.get('vert_color') or self.edge_color
        self.show_verts = bool(opts.get('show_verts', False))
        self.vert_radius = float(opts.get('vert_radius', 5.0))
        self.stroke_width = stroke_width
        self.sharp_corners = bool(opts.get('sharp_corners', True))
        self.corner_caps = _normalize_corner_caps(opts.get('corner_caps'), default=False)
        cc_size = opts.get('corner_cap_size')
        self.corner_cap_size = float(cc_size) if cc_size is not None else float(self.stroke_width)
        self.wire_depth_bias = float(opts.get('wire_depth_bias', 0.0))
        wm = opts.get('wire_mode')
        self.wire_mode = str(wm) if wm is not None else ('miter' if (not is_curved and self.sharp_corners) else 'lines')
        er = opts.get('edge_radius')
        self.edge_radius = float(er) if er is not None else None
        self.edge_material = opts.get('edge_material')
        self._cached_tube_mesh: Optional[GL3DMesh] = None
        self._cached_miter_mesh: Optional[GL3DMesh] = None

    def _init_annotations_and_shading(self, opts: dict) -> None:
        """Internal helper to init annotations and shading."""
        sl = opts.get('show_labels')
        self.show_vertex_labels = bool(sl) if sl is not None else bool(opts.get('show_vertex_labels', False))
        self.show_labels = self.show_vertex_labels
        self.show_label_bg = bool(opts.get('show_label_bg', False))
        self._vertex_names = opts.get('vertex_names')
        ls = opts.get('label_size')
        self.label_size = float(ls) if ls is not None else None
        self.label_color = opts.get('label_color')
        self.label_font = opts.get('label_font', 'FiraCode-Bold.ttf')

        self.shading = opts.get('shading', 'flat')
        self.light_dir = _norm3(opts.get('light_dir', (0.5, 1.0, -0.8)))
        self.light_color = tuple(opts.get('light_color', (1.0, 1.0, 1.0)))
        self.ambient = _clamp(opts.get('ambient', 0.24), 0.0, 1.0)
        self.specular_strength = float(opts.get('specular_strength', 0.85))
        self.shininess = float(opts.get('shininess', 32.0))
        self.rim_strength = float(opts.get('rim_strength', 0.35))
        self.rim_color = opts.get('rim_color') or self.edge_color
        self.roughness = float(_clamp(opts.get('roughness', 0.30), 0.0, 1.0))
        self.metallic = float(_clamp(opts.get('metallic', 0.08), 0.0, 1.0))
        self.env_strength = float(opts.get('env_strength', 0.50))
        self.wrap_diffuse = float(opts.get('wrap_diffuse', 0.25))
        material = opts.get('material')
        self.material = material
        self._material_base_opacity: Optional[float] = None
        if material is not None:
            self._material_base_opacity = float(getattr(material, 'base_opacity', getattr(material, 'opacity', 1.0)))
            if not hasattr(material, 'base_opacity'):
                material.base_opacity = self._material_base_opacity
        ug = opts.get('use_gl')
        self.use_gl = True if ug is None else bool(ug)
        self.backface_cull = bool(opts.get('backface_cull', True))

    # ── geometry build ────────────────────────────────────────────────────────

    def _build_geometry(self) -> Tuple[Any, ...]:
        """Override in subclasses. Return (verts, faces, edges) or (verts, faces, edges, normals)."""
        return [], [], []

    def _compute_default_normals(self) -> List[Tuple[float, float, float]]:
        """Computes area-weighted vertex normals from polygon faces."""
        if not self._verts:
            return []
        n_verts = len(self._verts)
        v_normals = np.zeros((n_verts, 3), dtype=np.float64)
        verts_arr = np.array(self._verts, dtype=np.float64)

        for face in self._faces:
            if len(face) < 3:
                continue
            v0 = verts_arr[face[0]]
            for k in range(1, len(face) - 1):
                i1, i2 = face[k], face[k + 1]
                v1 = verts_arr[i1]
                v2 = verts_arr[i2]
                fn = np.cross(v1 - v0, v2 - v0)
                v_normals[face[0]] += fn
                v_normals[i1] += fn
                v_normals[i2] += fn

        norms = np.linalg.norm(v_normals, axis=1, keepdims=True)
        norms[norms < 1e-7] = 1.0
        v_normals /= norms
        return [tuple(v_normals[i]) for i in range(n_verts)]

    def release(self) -> None:
        """Releases any cached ModernGL meshes held by this shape."""
        for attr in ('_cached_gl_mesh', '_cached_tube_mesh', '_cached_miter_mesh'):
            cached = getattr(self, attr, None)
            if cached is not None and hasattr(cached, 'release'):
                cached.release()
            setattr(self, attr, None)

    def _rebuild(self):
        """Internal helper to rebuild."""
        res = self._build_geometry()
        skip_rewind = self._is_curved_solid() or getattr(self, "_preserve_face_winding", False)
        if len(res) == 4:
            self._verts, self._faces, self._edges, self._vertex_normals = res
            if not skip_rewind and self._verts and self._faces:
                self._faces = _ensure_outward_faces(self._verts, self._faces)
        else:
            self._verts, self._faces, self._edges = res
            if not skip_rewind and self._verts and self._faces:
                self._faces = _ensure_outward_faces(self._verts, self._faces)
            self._vertex_normals = self._compute_default_normals()
        self.release()
        self._geometry_dirty = False
        self._gl_dirty = True
        self._tube_dirty = True
        self._miter_dirty = True

    # ── transform helpers ─────────────────────────────────────────────────────

    def set_camera(self, cam: Camera3D):
        """Set camera."""
        self.cam = cam
        return self

    def parent_to(self, parent_obj: Optional[Any]) -> "_Shape3DBase":
        """Sets hierarchical 3D parent (_Shape3DBase or GL3DMesh)."""
        self.parent = parent_obj
        return self

    def set_pos3d(self, x: float, y: float, z: float):
        """Set pos3d."""
        self.pos3d = [float(x), float(y), float(z)]
        return self

    def translate(self, dx: float, dy: float, dz: float):
        """Translate."""
        self.pos3d[0] += dx
        self.pos3d[1] += dy
        self.pos3d[2] += dz
        return self

    def set_quaternion(self, q: Quaternion) -> "_Shape3DBase":
        """Set quaternion."""
        self.quaternion = q.normalized()
        self._rot_mat = self.quaternion.to_matrix3().tolist()
        return self

    def rotate(self, axis: Tuple, angle_deg: float):
        """Accumulate rotation around an arbitrary axis."""
        r = _rot_axis_angle(axis, angle_deg)
        self._rot_mat = _mat_mul(r, self._rot_mat)
        self.quaternion = None
        return self

    def set_rotation(self, rx: float = 0, ry: float = 0, rz: float = 0, order: str = "xyz"):
        """Set absolute Euler rotation (degrees, default X->Y->Z, or custom order e.g. 'yxz')."""
        mx = _rot_x(math.radians(rx))
        my = _rot_y(math.radians(ry))
        mz = _rot_z(math.radians(rz))
        mul = _EULER_MUL_ORDERS.get(order.lower(), _EULER_MUL_ORDERS["xyz"])
        self._rot_mat = mul(mx, my, mz)
        self.quaternion = None
        return self

    def set_scale(self, scale: Union[float, Tuple[float, float, float], List[float]]) -> "_Shape3DBase":
        """Sets the 3D scale (uniform float or (sx, sy, sz) vector)."""
        if isinstance(scale, (tuple, list, np.ndarray)) and len(scale) >= 3:
            self.scale_3d: Optional[Tuple[float, float, float]] = (float(scale[0]), float(scale[1]), float(scale[2]))
            self._scale = sum(self.scale_3d) / 3.0
        else:
            val = float(scale)
            self.scale_3d = None
            self._scale = val
        return self

    # ── Universal Geometry & Bounding Box Accessors ───────────────────────────

    def get_vertices(self, transformed: bool = True) -> List[Tuple[float, float, float]]:
        """
        Returns list of 3D vertices (x, y, z).
        If transformed=True, applies scaling, 3D rotation, and world position translation.
        If transformed=False, returns unscaled local vertices.
        """
        if not self._verts:
            return []
        if not transformed:
            return [(float(v[0]), float(v[1]), float(v[2])) for v in self._verts]

        s = self.scale_3d if self.scale_3d is not None else self.scale
        sx, sy, sz = (float(s), float(s), float(s)) if isinstance(s, (int, float)) else (float(s[0]), float(s[1]), float(s[2]))

        verts_arr = np.array(self._verts, dtype=np.float64)
        if sx != 1.0 or sy != 1.0 or sz != 1.0:
            verts_arr = verts_arr * np.array([sx, sy, sz], dtype=np.float64)

        rot_arr = np.array(self._rot_mat, dtype=np.float64)
        pos_arr = np.array(self.pos3d, dtype=np.float64)
        world_verts = _batch_world_verts_kernel(verts_arr, rot_arr, pos_arr)
        return [(float(w[0]), float(w[1]), float(w[2])) for w in world_verts]

    @property
    def vertices(self) -> List[Tuple[float, float, float]]:
        """World-space coordinates of all vertices."""
        return self.get_vertices(transformed=True)

    def get_faces(self) -> List[List[int]]:
        """Returns polygonal face vertex index lists."""
        return [list(f) for f in self._faces]

    @property
    def faces(self) -> List[List[int]]:
        """Polygonal face vertex index lists."""
        return self.get_faces()

    def get_edges(self) -> List[Tuple[int, int]]:
        """Returns topological edge pairs (v_idx1, v_idx2)."""
        return [tuple(e) for e in self._edges]

    @property
    def edges(self) -> List[Tuple[int, int]]:
        """Topological edge pairs (v_idx1, v_idx2)."""
        return self.get_edges()

    def get_center_3d(self) -> Tuple[float, float, float]:
        """Returns the world-space (x, y, z) geometric centroid."""
        verts = self.get_vertices(transformed=True)
        if verts:
            arr = np.array(verts, dtype=np.float64)
            mean = np.mean(arr, axis=0)
            return (float(mean[0]), float(mean[1]), float(mean[2]))
        return (float(self.pos3d[0]), float(self.pos3d[1]), float(self.pos3d[2]))

    def get_center(self) -> Tuple[float, float, float]:
        """Geometric center accessor returning (x, y, z) in world space."""
        return self.get_center_3d()

    def get_bounding_box_3d(self) -> Tuple[float, float, float, float, float, float]:
        """
        Returns axis-aligned 3D bounding box (min_x, min_y, min_z, max_x, max_y, max_z) in world space.
        """
        verts = self.get_vertices(transformed=True)
        if not verts:
            cx, cy, cz = self.pos3d
            return (cx, cy, cz, cx, cy, cz)
        arr = np.array(verts, dtype=np.float64)
        mins = np.min(arr, axis=0)
        maxs = np.max(arr, axis=0)
        return (float(mins[0]), float(mins[1]), float(mins[2]),
                float(maxs[0]), float(maxs[1]), float(maxs[2]))

    def get_bounding_box(self) -> Tuple[float, float, float, float]:
        """
        Screen/2D projection bounding box (min_x, min_y, max_x, max_y).
        If camera is attached, projects vertices to screen; otherwise returns 3D X/Y bounds.
        """
        if self.cam is not None and self._verts:
            s = self.scale_3d if self.scale_3d is not None else self.scale
            curr_scale = s if isinstance(s, (int, float)) else list(s)
            if isinstance(curr_scale, (int, float)):
                scaled_verts = [(v[0] * curr_scale, v[1] * curr_scale, v[2] * curr_scale) for v in self._verts]
            else:
                scaled_verts = [(v[0] * curr_scale[0], v[1] * curr_scale[1], v[2] * curr_scale[2]) for v in self._verts]
            proj = _project_verts(scaled_verts, self.cam, tuple(self.pos3d), self._rot_mat)
            if proj:
                xs = [p[0] + self.x for p in proj.values()]
                ys = [p[1] + self.y for p in proj.values()]
                return (min(xs), min(ys), max(xs), max(ys))
        b3 = self.get_bounding_box_3d()
        return (b3[0] + self.x, b3[1] + self.y, b3[3] + self.x, b3[4] + self.y)

    def get_width(self) -> float:
        """World-space extent along the X-axis."""
        b3 = self.get_bounding_box_3d()
        return float(b3[3] - b3[0])

    def get_height(self) -> float:
        """World-space extent along the Y-axis."""
        b3 = self.get_bounding_box_3d()
        return float(b3[4] - b3[1])

    def get_depth(self) -> float:
        """World-space extent along the Z-axis."""
        b3 = self.get_bounding_box_3d()
        return float(b3[5] - b3[2])

__all__ = [
    "_Shape3DBase",
    "_ensure_outward_faces",
    "_project_verts",
]
