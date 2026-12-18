"""Segmented anatomical structure entities and physiological system containers."""

import math
import re
from typing import Dict, List, Optional, Tuple, Union
import numpy as np

__all__ = ["AnatomicalPart", "AnatomicalSystem"]

_ROT_PIVOT_TMJ = np.array([0.0, 122.5, 2.0], dtype=np.float32)


def _compute_part_extents(
    base_verts: np.ndarray,
) -> Tuple[np.ndarray, Tuple[np.ndarray, np.ndarray], float, Dict[str, np.ndarray]]:
    """Computes centroid, AABB bounds, bounding radius, and 6 anatomical cardinal poles."""
    if len(base_verts) == 0:
        z = np.zeros(3, dtype=np.float32)
        poles = {
            "superior": z.copy(), "inferior": z.copy(),
            "anterior": z.copy(), "posterior": z.copy(),
            "lateral_left": z.copy(), "lateral_right": z.copy(),
        }
        return z, (z.copy(), z.copy()), 1.0, poles

    centroid = np.mean(base_verts, axis=0)
    bounds = (np.min(base_verts, axis=0), np.max(base_verts, axis=0))
    radius = float(np.max(np.linalg.norm(base_verts - centroid, axis=1)))
    poles = {
        "superior": base_verts[np.argmax(base_verts[:, 1])].copy(),
        "inferior": base_verts[np.argmin(base_verts[:, 1])].copy(),
        "anterior": base_verts[np.argmax(base_verts[:, 2])].copy(),
        "posterior": base_verts[np.argmin(base_verts[:, 2])].copy(),
        "lateral_left": base_verts[np.argmax(base_verts[:, 0])].copy(),
        "lateral_right": base_verts[np.argmin(base_verts[:, 0])].copy(),
    }
    return centroid, bounds, radius, poles


class AnatomicalPart:
    """
    Represents an individual segmented anatomical structure (e.g., Mandible, Stomach,
    Esophagus, Hyoid Bone, C1 Atlas, Left 5th Rib, Heart).
    """

    def __init__(
        self,
        name: str,
        fma: str,
        part_id: int,
        system_name: str,
        vert_indices: np.ndarray,
        base_verts: np.ndarray,
        base_normals: np.ndarray,
        base_colors: np.ndarray,
    ):
        """Initializes anatomical structure metadata, mesh slices, extents, and rig state."""
        self.name = str(name)
        self.clean_id = re.sub(r"[^a-zA-Z0-9_]", "_", name.lower().strip())
        self.fma = str(fma)
        self.part_id = int(part_id)
        self.system_name = str(system_name)

        self.vert_indices = np.ascontiguousarray(vert_indices, dtype=np.int32)
        self.base_verts = np.ascontiguousarray(base_verts, dtype=np.float32)
        self.base_normals = np.ascontiguousarray(base_normals, dtype=np.float32)
        self.base_colors = np.ascontiguousarray(base_colors, dtype=np.float32)
        self.current_verts = self.base_verts.copy()
        self.current_colors = self.base_colors.copy()

        self.centroid, self.bounds, self.radius, poles = _compute_part_extents(self.base_verts)
        self.superior_pole = poles["superior"]
        self.inferior_pole = poles["inferior"]
        self.anterior_pole = poles["anterior"]
        self.posterior_pole = poles["posterior"]
        self.lateral_left_pole = poles["lateral_left"]
        self.lateral_right_pole = poles["lateral_right"]

        self.landmarks: Dict[str, np.ndarray] = {}
        self.visible: bool = True
        self.opacity: float = 1.0
        self.color_override: Optional[Tuple[float, float, float]] = None
        self.highlight_color: Optional[Tuple[float, float, float]] = None
        self.highlight_weight: float = 0.0
        self.translation = np.zeros(3, dtype=np.float32)
        self.rotation_deg = np.zeros(3, dtype=np.float32)
        self.joint_pivot: Optional[np.ndarray] = None
        self.joint_angle_deg: float = 0.0
        self._is_dirty: bool = True

    def hide(self) -> "AnatomicalPart":
        """Hides this anatomical structure from the 3D render."""
        self.visible = False
        self._is_dirty = True
        return self

    def show(self) -> "AnatomicalPart":
        """Shows this anatomical structure."""
        self.visible = True
        self._is_dirty = True
        return self

    def set_visible(self, visible: bool) -> "AnatomicalPart":
        """Sets explicit visibility flag and marks GPU buffer dirty."""
        self.visible = bool(visible)
        self._is_dirty = True
        return self

    def ghost(self, opacity: float = 0.15) -> "AnatomicalPart":
        """Renders this structure with surgical translucency so internal anatomy remains visible."""
        self.visible = True
        self.opacity = max(0.0, min(1.0, float(opacity)))
        self._is_dirty = True
        return self

    def set_opacity(self, opacity: float) -> "AnatomicalPart":
        """Sets per-structure opacity in [0.0, 1.0] and marks GPU buffer dirty."""
        self.opacity = max(0.0, min(1.0, float(opacity)))
        self._is_dirty = True
        return self

    @staticmethod
    def _normalize_rgb_01(color: Tuple[Union[int, float], ...]) -> Tuple[float, float, float]:
        """Normalizes int or float [0..255] or [0..1] RGB triplets into [0.0..1.0]."""
        vals = [float(c) for c in color[:3]]
        scale = 255.0 if max(vals, default=0.0) > 1.0 else 1.0
        return (vals[0] / scale, vals[1] / scale, vals[2] / scale)

    def highlight(self, color: Tuple[int, int, int] = (74, 222, 128), weight: float = 1.0) -> "AnatomicalPart":
        """Highlights this organ with an active clinical attention color."""
        self.highlight_color = self._normalize_rgb_01(color)
        self.highlight_weight = max(0.0, min(1.0, float(weight)))
        self._is_dirty = True
        return self

    def clear_highlight(self) -> "AnatomicalPart":
        """Clears clinical attention highlight."""
        self.highlight_color = None
        self.highlight_weight = 0.0
        self._is_dirty = True
        return self

    def set_color(self, color: Tuple[float, float, float]) -> "AnatomicalPart":
        """Overrides the base diffuse color of this organ."""
        self.color_override = self._normalize_rgb_01(color)
        self._is_dirty = True
        return self

    def translate(self, dx: float = 0.0, dy: float = 0.0, dz: float = 0.0) -> "AnatomicalPart":
        """Translates the structure in patient millimeter coordinates."""
        self.translation += np.array([dx, dy, dz], dtype=np.float32)
        self._is_dirty = True
        return self

    def set_position(self, x: float, y: float, z: float) -> "AnatomicalPart":
        """Moves the structure's centroid to target coordinate ``(x, y, z)``."""
        self.translation = np.array([x, y, z], dtype=np.float32) - self.centroid
        self._is_dirty = True
        return self

    def reset_transform(self) -> "AnatomicalPart":
        """Resets all transforms, joint angles, and deformations to anatomical baseline."""
        self.translation = np.zeros(3, dtype=np.float32)
        self.rotation_deg = np.zeros(3, dtype=np.float32)
        self.joint_angle_deg = 0.0
        self.current_verts[:] = self.base_verts
        self._is_dirty = True
        return self

    def reset(self) -> "AnatomicalPart":
        """Full reset of visibility, opacity, transforms, and highlights."""
        self.visible = True
        self.opacity = 1.0
        self.color_override = None
        self.highlight_color = None
        self.highlight_weight = 0.0
        return self.reset_transform()

    def set_landmark(self, name: str, pos: Union[np.ndarray, Tuple[float, float, float], List[float]]) -> "AnatomicalPart":
        """Attaches a named anatomical landmark pointer (fiducial coordinate in mm) to this part."""
        self.landmarks[name.lower().strip()] = np.ascontiguousarray(pos, dtype=np.float32)
        return self

    def get_landmark(self, name: str) -> np.ndarray:
        """Retrieves a named landmark or anatomical cardinal pole on this structure."""
        k = name.lower().strip()
        if k in self.landmarks:
            return self.landmarks[k]
        pole_map = {
            "superior": self.superior_pole, "sup": self.superior_pole, "top": self.superior_pole, "superior_pole": self.superior_pole,
            "inferior": self.inferior_pole, "inf": self.inferior_pole, "bottom": self.inferior_pole, "inferior_pole": self.inferior_pole,
            "anterior": self.anterior_pole, "ant": self.anterior_pole, "front": self.anterior_pole, "anterior_pole": self.anterior_pole,
            "posterior": self.posterior_pole, "post": self.posterior_pole, "back": self.posterior_pole, "posterior_pole": self.posterior_pole,
            "left": self.lateral_left_pole, "lateral_left": self.lateral_left_pole, "lateral_left_pole": self.lateral_left_pole,
            "right": self.lateral_right_pole, "lateral_right": self.lateral_right_pole, "lateral_right_pole": self.lateral_right_pole,
            "center": self.centroid, "centroid": self.centroid,
        }
        if k in pole_map:
            return pole_map[k]
        raise KeyError(f"Landmark '{name}' not found on {self.name}. Available: {list(self.landmarks.keys())}")

    def open(self, degrees: float = 15.0) -> "AnatomicalPart":
        """Rotates the mandible around the bilateral TMJ condylar axis."""
        rad = math.radians(float(degrees))
        cos_a, sin_a = math.cos(rad), math.sin(rad)
        rel = self.base_verts - _ROT_PIVOT_TMJ
        rot_v = rel.copy()
        rot_v[:, 1] = rel[:, 1] * cos_a - rel[:, 2] * sin_a
        rot_v[:, 2] = rel[:, 1] * sin_a + rel[:, 2] * cos_a
        self.current_verts[:] = rot_v + _ROT_PIVOT_TMJ
        self.joint_angle_deg = float(degrees)
        self._is_dirty = True
        return self

    def elevate(self, mm: float = 8.0) -> "AnatomicalPart":
        """Articulates superior anatomical elevation (e.g. hyoid bone and larynx during swallowing)."""
        self.translation = np.array([0.0, float(mm), 0.0], dtype=np.float32)
        self.current_verts[:] = self.base_verts
        self._is_dirty = True
        return self

    def invert(self, degrees: float = -85.0) -> "AnatomicalPart":
        """Articulates epiglottic inversion downwards over the laryngeal glottis."""
        pivot = self.centroid.copy()
        pivot[1] -= 2.0
        rad = math.radians(float(degrees))
        cos_a, sin_a = math.cos(rad), math.sin(rad)
        rel = self.base_verts - pivot
        rot_v = rel.copy()
        rot_v[:, 1] = rel[:, 1] * cos_a - rel[:, 2] * sin_a
        rot_v[:, 2] = rel[:, 1] * sin_a + rel[:, 2] * cos_a
        self.current_verts[:] = rot_v + pivot
        self._is_dirty = True
        return self

    def peristalsis(
        self,
        progress: float = 0.5,
        velocity_cm_s: float = 3.6,
        pinch_factor: float = 0.60,
    ) -> "AnatomicalPart":
        """Deforms the esophageal muscular lumen with a traveling constriction wave."""
        _ = velocity_cm_s
        b_min, b_max = self.bounds
        y_top, y_bot = b_max[1], b_min[1]
        y_wave = y_top - max(0.0, min(1.0, float(progress))) * (y_top - y_bot)
        v = self.base_verts.copy()
        dy = v[:, 1] - y_wave
        pinch_env = np.exp(-0.5 * (dy / (12.0 * 0.45)) ** 2)
        relax_env = np.exp(-0.5 * ((dy + 14.0) / 8.0) ** 2)
        scale_factor = (1.0 - (float(pinch_factor) * pinch_env)) * (1.0 + (0.15 * relax_env))
        c_x, c_z = self.centroid[0], self.centroid[2]
        v[:, 0] = c_x + (v[:, 0] - c_x) * scale_factor
        v[:, 2] = c_z + (v[:, 2] - c_z) * scale_factor
        self.current_verts[:] = v
        self._is_dirty = True
        return self

    def relax(self, factor: float = 0.25) -> "AnatomicalPart":
        """Models smooth muscular receptive relaxation (e.g. stomach fundus expansion)."""
        v = self.base_verts.copy()
        c = self.centroid
        v[:, 0] = c[0] + (v[:, 0] - c[0]) * (1.0 + factor * 0.12)
        v[:, 1] = c[1] + (v[:, 1] - c[1]) * (1.0 + factor * 0.08)
        v[:, 2] = c[2] + (v[:, 2] - c[2]) * (1.0 + factor * 0.15)
        self.current_verts[:] = v
        self._is_dirty = True
        return self

    def pulse(self, phase: float = 0.0, bpm: float = 72.0) -> "AnatomicalPart":
        """Models cardiac cycle Wiggers biomechanical contraction synchronized to QRS (0.28..0.62)."""
        _ = bpm
        p = phase % 1.0
        contraction, twist_deg = 0.0, 0.0
        if 0.28 <= p < 0.50:
            prog = (p - 0.28) / 0.22
            s = math.sin(prog * math.pi * 0.5)
            contraction = -0.075 * (s ** 1.6)
            twist_deg = 8.5 * s
        elif 0.50 <= p < 0.62:
            prog = 1.0 - (p - 0.50) / 0.12
            contraction = -0.075 * prog
            twist_deg = 8.5 * prog

        v = self.base_verts.copy()
        y_min, y_max = float(self.bounds[0][1]), float(self.bounds[1][1])
        y_weights = np.clip((y_max - v[:, 1]) / max(1.0, y_max - y_min), 0.0, 1.0)
        radial_factor = 1.0 + contraction * y_weights
        v[:, 0] = self.centroid[0] + (v[:, 0] - self.centroid[0]) * radial_factor
        v[:, 2] = self.centroid[2] + (v[:, 2] - self.centroid[2]) * radial_factor
        if abs(twist_deg) > 0.01:
            rad = math.radians(twist_deg) * y_weights
            cos_r, sin_r = np.cos(rad), np.sin(rad)
            rel_x, rel_z = v[:, 0] - self.centroid[0], v[:, 2] - self.centroid[2]
            v[:, 0] = self.centroid[0] + rel_x * cos_r - rel_z * sin_r
            v[:, 2] = self.centroid[2] + rel_x * sin_r + rel_z * cos_r
        self.current_verts[:] = v
        self._is_dirty = True
        return self

    def sync_buffers(self, out_verts: np.ndarray, out_colors: np.ndarray) -> None:
        """Flushes current transformed vertices and shaded colors into the master mesh buffer."""
        if not self._is_dirty:
            return
        idxs = self.vert_indices
        out_verts[idxs] = self.current_verts + self.translation
        c = self.base_colors.copy()
        if self.color_override is not None:
            c[:, :3] = self.color_override
        if self.highlight_color is not None and self.highlight_weight > 0.0:
            w = self.highlight_weight
            h_col = np.array(self.highlight_color, dtype=np.float32)
            c[:, :3] = (1.0 - w) * c[:, :3] + w * h_col
        c[:, 3] = self.base_colors[:, 3] * (self.opacity if self.visible else 0.0)
        out_colors[idxs] = c
        self._is_dirty = False


class AnatomicalSystem:
    """
    Represents a physiological organ system or skeletal sub-group (e.g. skeletal,
    digestive, cardiovascular, ribcage, spine, skull).
    Operations applied to the system propagate cleanly to all member parts.
    """

    def __init__(self, name: str, parts: List[AnatomicalPart]):
        """Initializes system name, part list, and direct attribute shortcuts for each part."""
        self.name = str(name)
        self.parts = list(parts)
        self._part_map: Dict[str, AnatomicalPart] = {}
        for p in self.parts:
            self._part_map[p.clean_id] = p
            setattr(self, p.clean_id, p)

    def __iter__(self):
        """Iterates over member ``AnatomicalPart`` objects."""
        return iter(self.parts)

    def __len__(self) -> int:
        """Returns the number of member parts in this system."""
        return len(self.parts)

    def __getitem__(self, key: Union[str, int]) -> AnatomicalPart:
        """Looks up a member part by integer index, exact clean ID, or substring."""
        if isinstance(key, int):
            return self.parts[key]
        clean = re.sub(r"[^a-zA-Z0-9_]", "_", str(key).lower().strip())
        if clean in self._part_map:
            return self._part_map[clean]
        for p in self.parts:
            if clean in p.clean_id or clean in p.name.lower():
                return p
        raise KeyError(f"Part '{key}' not found in system '{self.name}'")

    def hide(self) -> "AnatomicalSystem":
        """Hides all parts in this system."""
        for p in self.parts:
            p.hide()
        return self

    def show(self) -> "AnatomicalSystem":
        """Shows all parts in this system."""
        for p in self.parts:
            p.show()
        return self

    def ghost(self, opacity: float = 0.15) -> "AnatomicalSystem":
        """Sets translucent surgical glass ghosting across all parts in this system."""
        for p in self.parts:
            p.ghost(opacity)
        return self

    def highlight(self, color: Tuple[int, int, int] = (74, 222, 128), weight: float = 1.0) -> "AnatomicalSystem":
        """Highlights all parts in this system."""
        for p in self.parts:
            p.highlight(color, weight)
        return self

    def clear_highlight(self) -> "AnatomicalSystem":
        """Clears highlight tint on every part in this system."""
        for p in self.parts:
            p.clear_highlight()
        return self

    def reset(self) -> "AnatomicalSystem":
        """Resets visibility, opacity, transforms, and highlights across the system."""
        for p in self.parts:
            p.reset()
        return self

    @property
    def centroid(self) -> np.ndarray:
        """Mean 3D centroid of all non-empty parts in this system."""
        centroids = [p.centroid for p in self.parts if len(p.base_verts) > 0]
        return np.mean(centroids, axis=0) if centroids else np.zeros(3, dtype=np.float32)

    @property
    def radius(self) -> float:
        """Conservative spherical bounding radius enclosing every part in this system."""
        c = self.centroid
        max_dist = 0.0
        for p in self.parts:
            if len(p.base_verts) > 0:
                max_dist = max(max_dist, float(np.linalg.norm(p.centroid - c) + p.radius))
        return float(max_dist)
