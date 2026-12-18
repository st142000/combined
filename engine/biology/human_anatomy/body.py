"""
Articulated Human Anatomy Scene Graph & Callable Body Part Rigging Subsystem
Canonical location: engine.biology.human_anatomy.body

Provides a studio- and hospital-grade object-oriented anatomical scene graph where
every bone, organ, vessel, and muscle in the 220-structure patient CT/MRI atlas
is an individually addressable, callable, and animatable entity.
"""

import math
import os
import re
from typing import Any, Dict, List, Optional, Set, Tuple, Union
import numpy as np

from engine.biology.human_anatomy.builder import get_full_anatomy_structure_specs
from engine.biology.human_anatomy.tools.mpr_slicer import mpr_slice_clip_color, mpr_slice_to_clip_plane
from engine.core.surface import Surface
from engine.geometry.three_d import GL3DCamera, GL3DMaterial, GL3DMesh, get_shared_gl3d_renderer
from ._body_landmarks import attach_deglutition_trajectory, populate_atlas_landmarks
from ._body_parts import AnatomicalPart, AnatomicalSystem

__all__ = ["AnatomicalPart", "AnatomicalSystem", "HumanBodyAtlas"]

_SYSTEM_KEYWORDS: Tuple[Tuple[str, Tuple[str, ...]], ...] = (
    ("skeletal", (
        "bone", "rib", "vertebra", "mandible", "maxilla", "cranium", "sacrum", "patella",
        "phalanx", "metacarpal", "metatarsal", "sternum", "clavicle", "scapula", "tarsal",
        "carpal", "humerus", "radius", "ulna", "femur", "tibia", "fibula", "atlas", "axis",
        "cartilage",
        "scaphoid", "lunate", "triquetral", "pisiform", "trapezium", "trapezoid", "capitate", "hamate",
        "talus", "calcaneus", "navicular", "cuboid", "cuneiform",
    )),
    ("digestive", (
        "esophagus", "stomach", "liver", "gallbladder", "pancreas", "duodenum", "colon",
        "rectum", "pharynx", "tongue",
    )),
    ("cardiovascular", ("heart", "aorta")),
    ("respiratory", ("trachea", "lung", "bronchi")),
    ("nervous", ("cerebr", "brain")),
    ("urinary", ("kidney", "ureter", "bladder")),
)

_CLINICAL_SHORTCUTS = {
    "mandible": "mandible",
    "hyoid": "hyoid_bone",
    "esophagus": "esophagus",
    "stomach": "stomach",
    "liver": "liver",
    "heart": "heart__myocardium_",
    "trachea": "trachea",
    "gallbladder": "gallbladder",
    "spleen": "spleen",
    "pancreas": "pancreas",
    "duodenum": "duodenum",
    "colon": "colon",
}


def _infer_system_name(part_name: str) -> str:
    """Infers physiological organ system label from an anatomical structure name."""
    s_lower = part_name.lower()
    for sys_name, keywords in _SYSTEM_KEYWORDS:
        if any(k in s_lower for k in keywords):
            return sys_name
    return "general"


class HumanBodyAtlas:
    """
    Master hospital- and studio-grade 3D Human Anatomy Scene Graph.
    Coordinates all 220 segmented patient structures and manages dynamic GPU buffers.
    """

    def __init__(self):
        """Loads compiled full-body CT atlas data, builds part scene graph, and initializes GPU mesh."""
        full_npz = os.path.join(os.path.dirname(__file__), "assets", "full_body.npz")
        if not os.path.isfile(full_npz):
            raise FileNotFoundError(f"Master full body CT atlas not found at: {full_npz}")

        with np.load(full_npz) as data:
            self._master_verts = np.ascontiguousarray(data["verts"], dtype=np.float32)
            self._master_normals = np.ascontiguousarray(data["normals"], dtype=np.float32)
            self._master_faces = np.ascontiguousarray(data["faces"], dtype=np.uint32)
            self._master_colors = np.ascontiguousarray(data["colors"], dtype=np.float32)
            self._master_part_ids = np.ascontiguousarray(data["part_ids"], dtype=np.int32)
            self.mm_per_unit: float = float(data["mm_per_unit"]) if "mm_per_unit" in data else (1635.0 / 290.0)
            self.attribution: str = (
                str(data["attribution"].item())
                if "attribution" in data
                else "BodyParts3D, © The Database Center for Life Science licensed under CC Attribution 4.0 International"
            )

        self.verts = self._master_verts.copy()
        self.colors = self._master_colors.copy()
        self.normals = self._master_normals.copy()
        self.faces = self._master_faces.copy()

        self._parts_by_id: Dict[int, AnatomicalPart] = {}
        self._parts_by_name: Dict[str, AnatomicalPart] = {}
        self._parts_by_fma: Dict[str, AnatomicalPart] = {}
        self._parts_list: List[AnatomicalPart] = []

        self._populate_parts()
        self._assemble_systems()
        self._attach_clinical_shortcuts()
        self._setup_anatomical_landmarks()
        self._mesh = GL3DMesh(
            verts=self.verts, normals=self.normals, colors=self.colors,
            indices=self.faces.flatten(), material=GL3DMaterial.realistic(),
        )
        self._mesh._anatomy_attribution = self.attribution
        self.mpr_slice: Optional[Dict[str, Any]] = None

    def release(self) -> None:
        """Releases underlying OpenGL buffers held by the full-body atlas mesh."""
        if self._mesh is not None:
            self._mesh.release()

    def _populate_parts(self) -> None:
        """Instantiates ``AnatomicalPart`` objects for every part ID in ``full_body.npz``."""
        _, full_specs = get_full_anatomy_structure_specs()
        spec_dict = {s["part_id"]: s for s in full_specs}
        for pid in np.unique(self._master_part_ids):
            spec = spec_dict.get(int(pid), {"name": f"Structure_{pid}", "fma": f"FMA_{pid}"})
            name, raw_fma = spec["name"], spec["fma"]
            fma_list = [str(raw_fma)] if isinstance(raw_fma, str) else [str(x) for x in raw_fma]
            fma_label = ",".join(fma_list)
            vert_indices = np.where(self._master_part_ids == pid)[0]
            part = AnatomicalPart(
                name=name, fma=fma_label, part_id=int(pid), system_name=_infer_system_name(name),
                vert_indices=vert_indices,
                base_verts=self._master_verts[vert_indices].copy(),
                base_normals=self._master_normals[vert_indices].copy(),
                base_colors=self._master_colors[vert_indices].copy(),
            )
            self._parts_by_id[int(pid)] = part
            self._parts_by_name[part.clean_id] = part
            for f_id in fma_list:
                self._parts_by_fma[f_id.lower()] = part
            self._parts_by_fma[fma_label.lower()] = part
            self._parts_list.append(part)
            setattr(self, part.clean_id, part)

    def _assemble_systems(self) -> None:
        """Groups individual parts into physiological systems and sub-groups."""
        systems_dict: Dict[str, List[AnatomicalPart]] = {k: [] for k, _ in _SYSTEM_KEYWORDS}
        subgroups: Dict[str, List[AnatomicalPart]] = {
            "ribcage": [], "cervical": [], "thoracic": [], "lumbar": [],
            "spine": [], "skull": [], "hands": [], "feet": [],
        }
        skull_keys = ("bone", "mandible", "maxilla", "nasal", "sphenoid", "temporal", "parietal", "frontal", "occipital", "zygomatic")
        hand_keys = (
            "finger", "carpal", "metacarpal",
            "scaphoid", "lunate", "triquetral", "pisiform", "trapezium", "trapezoid", "capitate", "hamate",
        )
        foot_keys = (
            "toe", "tarsal", "metatarsal",
            "talus", "calcaneus", "navicular", "cuboid", "cuneiform",
        )
        for p in self._parts_list:
            systems_dict.setdefault(p.system_name, []).append(p)
            nl = p.name.lower()
            if any(k in nl for k in ("rib", "costal", "sternum")):
                subgroups["ribcage"].append(p)
            if any(f"c{i}" in nl for i in range(1, 8)):
                subgroups["cervical"].append(p)
            if any(f"t{i} " in nl or f"t{i}_" in nl for i in range(1, 13)):
                subgroups["thoracic"].append(p)
            if any(f"l{i} " in nl or f"l{i}_" in nl for i in range(1, 6)):
                subgroups["lumbar"].append(p)
            if any(k in nl for k in ("vertebra", "sacrum", "atlas", "axis")):
                subgroups["spine"].append(p)
            if any(k in nl for k in skull_keys) and p.centroid[1] > 105.0:
                subgroups["skull"].append(p)
            if any(k in nl for k in hand_keys) or ("phalanx" in nl and -50.0 < p.centroid[1] < 10.0):
                subgroups["hands"].append(p)
            if any(k in nl for k in foot_keys) or ("phalanx" in nl and p.centroid[1] < -100.0):
                subgroups["feet"].append(p)

        for key in ("skeletal", "digestive", "cardiovascular", "respiratory", "nervous", "urinary"):
            setattr(self, key, AnatomicalSystem(key, systems_dict[key]))
        self.ribcage = AnatomicalSystem("ribcage", subgroups["ribcage"])
        self.cervical_spine = AnatomicalSystem("cervical_spine", subgroups["cervical"])
        self.thoracic_spine = AnatomicalSystem("thoracic_spine", subgroups["thoracic"])
        self.lumbar_spine = AnatomicalSystem("lumbar_spine", subgroups["lumbar"])
        self.spine = AnatomicalSystem("spine", subgroups["spine"])
        self.skull = AnatomicalSystem("skull", subgroups["skull"])
        self.hands = AnatomicalSystem("hands", subgroups["hands"])
        self.feet = AnatomicalSystem("feet", subgroups["feet"])

    def _attach_clinical_shortcuts(self) -> None:
        """Exposes standard clinical organ accessors directly on self."""
        for alias, target in _CLINICAL_SHORTCUTS.items():
            if hasattr(self, target):
                setattr(self, alias, getattr(self, target))

    def _setup_anatomical_landmarks(self) -> None:
        """Populates canonical fiducial landmarks and continuous deglutition spline trajectory."""
        populate_atlas_landmarks(self)

    def _init_deglutition_trajectory(self) -> None:
        """Precomputes the C1-smooth cubic spline swallowing trajectory."""
        attach_deglutition_trajectory(self)

    def get_landmark(self, name: str) -> np.ndarray:
        """Retrieves an authoritative patient landmark by name or alias."""
        clean = name.lower().strip()
        if clean in self.landmarks:
            return self.landmarks[clean]
        for k, v in self.landmarks.items():
            if clean in k:
                return v
        raise KeyError(f"Landmark '{name}' not found. Available: {sorted(self.landmarks.keys())}")

    def get_deglutition_trajectory(self, progress: float) -> Tuple[float, float, float]:
        """Returns 3D bolus position ``(x, y, z)`` mm along the swallowing path."""
        idx = int(max(0.0, min(1.0, float(progress))) * 1999.0)
        pos = self._dense_traj_pos[idx]
        return (float(pos[0]), float(pos[1]), float(pos[2]))

    def get_deglutition_trajectory_derivative(self, progress: float) -> Tuple[float, float, float]:
        """Returns 3D bolus velocity vector ``(dx/dt, dy/dt, dz/dt)`` along the swallowing path."""
        idx = int(max(0.0, min(1.0, float(progress))) * 1999.0)
        vel = self._dense_traj_vel[idx]
        return (float(vel[0]), float(vel[1]), float(vel[2]))

    def __getitem__(self, key: Union[str, int]) -> AnatomicalPart:
        """Looks up a body structure by part ID, clean ID, FMA ID, or name substring."""
        if isinstance(key, int):
            return self._parts_by_id[key]
        clean = re.sub(r"[^a-zA-Z0-9_]", "_", str(key).lower().strip())
        if clean in self._parts_by_name:
            return self._parts_by_name[clean]
        k_lower = str(key).lower().strip()
        if k_lower in self._parts_by_fma:
            return self._parts_by_fma[k_lower]
        for p in self._parts_list:
            if clean in p.clean_id or clean in p.name.lower():
                return p
        raise KeyError(f"Anatomical structure '{key}' not found in 220-part human atlas.")

    def find(self, query: str) -> List[AnatomicalPart]:
        """Searches all 220 structures by substring or wildcard pattern."""
        pat = re.compile(query.lower().replace("*", ".*"))
        return [p for p in self._parts_list if pat.search(p.name.lower()) or pat.search(p.fma.lower())]

    def isolate(
        self,
        targets: Union[AnatomicalPart, List[Union[AnatomicalPart, AnatomicalSystem]]],
        ghost_others: bool = True,
        other_opacity: float = 0.08,
    ) -> "HumanBodyAtlas":
        """Isolates target anatomical structures, hiding or ghosting the rest of the body."""
        target_parts: Set[AnatomicalPart] = set()
        seq = [targets] if not isinstance(targets, (list, tuple)) else targets
        for item in seq:
            if isinstance(item, AnatomicalSystem):
                target_parts.update(item.parts)
            elif isinstance(item, AnatomicalPart):
                target_parts.add(item)
        for p in self._parts_list:
            if p in target_parts:
                p.show().set_opacity(1.0)
            elif ghost_others:
                p.ghost(other_opacity)
            else:
                p.hide()
        return self

    def ghost_all_except(self, kept: List[Union[AnatomicalPart, AnatomicalSystem]], opacity: float = 0.12) -> "HumanBodyAtlas":
        """Renders all non-kept structures with translucent surgical ghosting."""
        return self.isolate(kept, ghost_others=True, other_opacity=opacity)

    def reset_all(self) -> "HumanBodyAtlas":
        """Resets all 220 structures back to anatomical baseline."""
        for p in self._parts_list:
            p.reset()
        self.mpr_slice = None
        return self

    def focus_on(
        self,
        targets: Union[AnatomicalPart, AnatomicalSystem, List[AnatomicalPart]],
        zoom: float = 1.0,
    ) -> Tuple[Tuple[float, float, float], float]:
        """Computes optimal ``(target_xyz, camera_distance)`` to frame target structure(s)."""
        if isinstance(targets, (AnatomicalPart, AnatomicalSystem)):
            c, r = targets.centroid, targets.radius
        else:
            non_empty = [p for p in targets if len(p.base_verts) > 0]
            c = np.mean([p.centroid for p in non_empty], axis=0) if non_empty else np.zeros(3, dtype=np.float32)
            r = max((float(np.linalg.norm(p.centroid - c) + p.radius) for p in non_empty), default=50.0)
        return (float(c[0]), float(c[1]), float(c[2])), float(max(140.0, min(500.0, (r * 2.8) / max(0.1, zoom))))

    def set_mpr_slice(self, plane: str = "sagittal", offset: float = 0.0) -> "HumanBodyAtlas":
        """Applies a Multi-Planar Reconstruction (MPR) cutting plane to cleanly slice open the 3D body."""
        self.mpr_slice = {"plane": plane.lower(), "offset": float(offset)}
        return self

    def _sync_mesh_buffers(self) -> None:
        """Flushes dirty part transforms and updates GPU MPR clip-plane state without EBO churn."""
        any_dirty = False
        for p in self._parts_list:
            if p._is_dirty:
                p.sync_buffers(self.verts, self.colors)
                any_dirty = True

        clip_plane = mpr_slice_to_clip_plane(self.mpr_slice)
        self._mesh.clip_plane = clip_plane
        if clip_plane is not None:
            self._mesh.clip_rim_color = mpr_slice_clip_color(self.mpr_slice)

        if not any_dirty:
            return

        self._mesh.update_geometry(
            verts=self.verts,
            colors=self.colors,
        )

    def render(
        self,
        surface: Surface,
        center: Tuple[float, float] = (960.0, 540.0),
        size: float = 680.0,
        camera_distance: float = 380.0,
        target_pos: Tuple[float, float, float] = (0.0, 0.0, 0.0),
        yaw: float = 0.0,
        pitch: float = 0.0,
        roll: float = 0.0,
        fov: float = 45.0,
        alpha: float = 1.0,
        show_attribution: bool = True,
    ) -> None:
        """Flushes modified part buffers and renders the depth-buffered anatomy figure onto ``surface``."""
        if alpha <= 0.001:
            return
        self._sync_mesh_buffers()
        if not getattr(self._mesh, "_has_opaque_verts", True) and not getattr(self._mesh, "_has_translucent_verts", False):
            return
        self._mesh.set_pos(-target_pos[0], -target_pos[1], -target_pos[2])
        self._mesh.set_rotation(rx=pitch, ry=yaw, rz=roll)
        self._mesh.set_scale(1.0)

        req_dim = max(64.0, size * 1.5)
        vp_dim = ((int(math.ceil(req_dim)) + 63) // 64) * 64
        eff_fov = min(160.0, math.degrees(2.0 * math.atan(math.tan(math.radians(fov) * 0.5) * (vp_dim / req_dim))))
        renderer = get_shared_gl3d_renderer(vp_dim, vp_dim, require=True)
        if renderer is None:
            return
        camera = GL3DCamera(pos=(0.0, 0.0, camera_distance), look_at=(0.0, 0.0, 0.0), up=(0.0, 1.0, 0.0), fov=eff_fov)
        gl_surf = renderer.render([self._mesh], camera, light_dir=(0.5, 0.8, 1.0), light_color=(1.0, 1.0, 1.0), clear=True, auto_attribution=False)
        if gl_surf is not None:
            surface.blit(gl_surf, (int(center[0] - vp_dim * 0.5), int(center[1] - vp_dim * 0.5)), alpha=alpha)
        if show_attribution:
            from engine.biology.human_anatomy.tools.attribution import draw_anatomy_attribution
            draw_anatomy_attribution(
                surface,
                organ="full_body",
                alpha=alpha,
                attribution_override=self.attribution,
            )
