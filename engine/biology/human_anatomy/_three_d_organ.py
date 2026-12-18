"""ModernGL clinical 3D organ mesh node with cardiac pulsation and diagnostic HUD overlays."""

import math
from typing import Any, Callable, Dict, Optional, Sequence, Tuple, Union
import numpy as np

from engine.biology.human_anatomy.loader import load_clinical_asset, resolve_organ_key
from engine.biology.human_anatomy.systems.cardiovascular import compute_cardiac_phase
from engine.biology.human_anatomy.tools import (
    CLINICAL_LANDMARKS,
    apply_mpr_clipping,
    draw_anatomy_attribution,
    draw_calipers_3d,
    draw_clinical_landmarks,
    draw_dicom_graticule,
    draw_icu_telemetry_hud,
    draw_mpr_slice_plane_indicator,
    draw_orientation_compass,
    mpr_slice_clip_color,
    mpr_slice_to_clip_plane,
)
from engine.core.surface import Surface
from engine.geometry.three_d import GL3DCamera, GL3DMesh, get_shared_gl3d_renderer
from engine.nodes import Node
from engine.utils.opts import expose_opts_signature, split_opts

__all__ = ["AnatomicalOrgan3D"]

_ORGAN_OPT_DEFAULTS: Dict[str, Any] = {
    "camera_distance": 460.0,
    "fov": 45.0,
    "light_dir": (0.5, 0.8, 1.0),
    "material": None,
    "view_mode": "solid",
    "mpr_slice": None,
    "show_compass": True,
    "show_graticule": True,
    "show_callouts": True,
    "show_calipers": False,
    "caliper_points": None,
    "bpm": 72.0,
    "show_telemetry": False,
    "telemetry_rect": None,
    "show_attribution": True,
    "alpha": 1.0,
    "target_pos": (0.0, 0.0, 0.0),
    "logical": True,
}

_TRANSLUCENT_MODES: Dict[str, Tuple[Callable[[np.ndarray], np.ndarray], float]] = {
    "heart": (lambda pids: pids == 1, 0.38),
    "brain": (lambda pids: pids == 1, 0.35),
    "lungs": (lambda pids: (pids >= 1) & (pids <= 5), 0.32),
    "pulmonary": (lambda pids: (pids >= 1) & (pids <= 5), 0.32),
    "abdomen": (lambda pids: (pids == 1) | (pids == 3) | (pids == 7), 0.40),
    "digestive": (lambda pids: (pids == 1) | (pids == 3) | (pids == 7), 0.40),
    "kidneys": (lambda pids: slice(None), 0.65),
    "renal": (lambda pids: slice(None), 0.65),
    "skeleton": (lambda pids: slice(None), 0.50),
    "full_body": (lambda pids: pids < 50, 0.38),
}


_HRA_SHELL_KEYWORDS: Dict[str, Tuple[str, ...]] = {
    "eye": ("conjunctiva", "eyelid", "cornea", "sclera", "vitreous", "eyeball"),
    "uterus": ("uterus", "wall", "serosa", "perimetrium", "myometrium"),
    "placenta": ("placenta", "chorion", "amnion", "membrane"),
    "breast": ("mammary", "gland", "skin", "adipose"),
    "male_reproductive": ("prostate", "capsule"),
    "skin_layers": ("skin", "epiderm", "adipose"),
    "spinal_cord": ("disk", "disc", "annulus", "dura"),
    "knee": ("capsule", "femur", "tibia", "patella"),
    "small_intestine": ("serosa", "intestine"),
    "mouth_larynx": ("mucosa", "palate", "cartilage", "thyroid", "mouth"),
    "vasculature_hra": ("vein", "venous"),
    "glomerulus": ("capsule", "bowman"),
}


def _apply_translucent_styling(
    organ: str,
    pids: np.ndarray,
    colors: np.ndarray,
    part_map: Optional[Dict[int, Dict[str, str]]] = None,
) -> None:
    """Applies organ-specific translucent alpha overrides via lookup table or HRA outer-shell keywords."""
    entry = _TRANSLUCENT_MODES.get(organ)
    if entry is not None:
        mask_fn, alpha_val = entry
        colors[mask_fn(pids), 3] = alpha_val
        return
    shell_keys = _HRA_SHELL_KEYWORDS.get(organ)
    if shell_keys and part_map:
        matched_pids = [
            pid for pid, info in part_map.items()
            if any(kw in str(info.get("name", "")).lower() for kw in shell_keys)
        ]
        if matched_pids and len(matched_pids) < len(part_map):
            colors[np.isin(pids, matched_pids), 3] = 0.24
            return
    if organ in _HRA_SHELL_KEYWORDS:
        colors[pids == 1, 3] = 0.28 if len(np.unique(pids)) > 1 else 0.38


class AnatomicalOrgan3D(Node):
    """
    Hospital-grade ModernGL 3D anatomical visualization component.
    Renders genuine patient CT/MRI segmentations with physical depth buffering,
    biological PBR shaders, dynamic pulsation, MPR slicing, and HUD diagnostics.
    """

    def __init__(
        self,
        organ: str = "heart",
        center: Tuple[float, float] = (960.0, 540.0),
        size: float = 380.0,
        yaw: float = 0.0,
        pitch: float = 0.0,
        roll: float = 0.0,
        **kwargs: Any,
    ):
        """Initializes anatomical organ target, camera pose, styling mode, and diagnostic HUD flags."""
        st, node_kw = split_opts(
            kwargs, _ORGAN_OPT_DEFAULTS, passthrough_keys=("x", "y", "pos", "opacity", "scale", "rotation")
        )
        init_x = float(node_kw.pop("x", center[0]))
        init_y = float(node_kw.pop("y", center[1]))
        super().__init__(x=init_x, y=init_y, **node_kw)
        self.organ = resolve_organ_key(organ)
        self.center = [float(self.x), float(self.y)]
        self._synced_center = (float(self.x), float(self.y))
        self.size, self.yaw, self.pitch, self.roll = float(size), float(yaw), float(pitch), float(roll)
        self.camera_distance = float(st["camera_distance"])
        self.fov = float(st["fov"])
        self.light_dir = list(st["light_dir"])
        self.material_override = st["material"]
        self.view_mode = str(st["view_mode"]).lower()
        self.mpr_slice = dict(st["mpr_slice"]) if st["mpr_slice"] else None
        self.show_compass = bool(st["show_compass"])
        self.show_graticule = bool(st["show_graticule"])
        self.show_callouts = bool(st["show_callouts"])
        self.show_calipers = bool(st["show_calipers"])
        self.caliper_points = st["caliper_points"]
        self.bpm = float(st["bpm"])
        self.show_telemetry = bool(st["show_telemetry"])
        self.telemetry_rect = st["telemetry_rect"]
        self.show_attribution = bool(st["show_attribution"])
        self.alpha = float(st["alpha"])
        self.target_pos = list(st["target_pos"])
        self.logical = bool(st["logical"])

        self._mesh: Optional[GL3DMesh] = None
        self._cached_base_verts: Optional[np.ndarray] = None
        self._cached_base_colors: Optional[np.ndarray] = None
        self._isolated_queries: Optional[Tuple[str, ...]] = None
        self._isolated_ghost_opacity: float = 0.14
        self._camera = GL3DCamera(pos=(0.0, 0.0, self.camera_distance), look_at=(0.0, 0.0, 0.0), up=(0.0, 1.0, 0.0), fov=self.fov)

    def release(self) -> None:
        """Releases underlying OpenGL buffers held by the anatomical mesh."""
        if self._mesh is not None:
            self._mesh.release()
            self._mesh = None

    def _ensure_mesh(self) -> GL3DMesh:
        """Loads and prepares the clinical GL3DMesh with multi-part transparency/angiography styling."""
        if self._mesh is not None:
            return self._mesh
        self._mesh = load_clinical_asset(self.organ, material=self.material_override)
        self.organ = getattr(self._mesh, "_anatomy_organ_key", self.organ)
        self._cached_base_verts = self._mesh.verts.copy()
        self._cached_base_colors = self._mesh.colors.copy()
        pids = getattr(self._mesh, "_anatomy_part_ids", None)
        if pids is None:
            return self._mesh
        if self.view_mode == "translucent":
            _apply_translucent_styling(self.organ, pids, self._mesh.colors, getattr(self._mesh, "_anatomy_part_map", None))
        elif self.view_mode == "angiography" and self.organ == "heart":
            is_vessel = (pids >= 2) & (pids <= 13)
            self._mesh.colors[is_vessel, :3] = np.clip(self._mesh.colors[is_vessel, :3] * 1.35, 0.0, 1.0)
            is_myo = (pids == 1)
            self._mesh.colors[is_myo, :3] *= 0.40
            self._mesh.colors[is_myo, 3] = 0.50
        self._mesh.refresh_alpha_flags()
        if self._isolated_queries is not None:
            self._apply_isolation_on_loaded_mesh(self._isolated_queries, self._isolated_ghost_opacity)
        return self._mesh

    def _apply_isolation_on_loaded_mesh(self, queries: Sequence[str], ghost_opacity: float) -> None:
        """Applies per-part highlight/ghosting alpha mask on ``self._mesh`` and refreshes GPU flags."""
        if self._mesh is None or self._cached_base_colors is None:
            return
        pids = getattr(self._mesh, "_anatomy_part_ids", None)
        part_map = getattr(self._mesh, "_anatomy_part_map", {}) or {}
        cols = self._cached_base_colors.copy()
        if pids is not None and part_map:
            norm_queries = [re_q.strip().lower().replace("_", " ") for re_q in queries if str(re_q).strip()]
            keep_pids = []
            for pid, info in part_map.items():
                name_n = str(info.get("name", "")).lower().replace("_", " ")
                ont_n = str(info.get("ontology_id", "")).lower().replace("_", " ")
                if any(q in name_n or q in ont_n or (q == "optic nerve" and "optic" in name_n) for q in norm_queries):
                    keep_pids.append(int(pid))
            keep_mask = np.isin(pids, keep_pids) if keep_pids else np.zeros(len(pids), dtype=bool)
            cols[keep_mask, 3] = 1.0
            cols[~keep_mask, 3] = max(0.0, min(1.0, float(ghost_opacity)))
        self._mesh.update_geometry(colors=cols)

    def isolate_parts(
        self,
        queries: Union[str, Sequence[str]],
        ghost_opacity: float = 0.14,
    ) -> "AnatomicalOrgan3D":
        """Isolates named/ontology-matched sub-structures at full opacity and ghosts all others."""
        seq = (queries,) if isinstance(queries, str) else tuple(str(q) for q in queries)
        self._isolated_queries = seq
        self._isolated_ghost_opacity = max(0.0, min(1.0, float(ghost_opacity)))
        if self._mesh is not None:
            self._apply_isolation_on_loaded_mesh(seq, self._isolated_ghost_opacity)
        return self

    def clear_isolation(self) -> "AnatomicalOrgan3D":
        """Restores original per-part colors and view-mode translucent styling."""
        self._isolated_queries = None
        if self._mesh is not None and self._cached_base_colors is not None:
            cols = self._cached_base_colors.copy()
            pids = getattr(self._mesh, "_anatomy_part_ids", None)
            if pids is not None:
                if self.view_mode == "translucent":
                    _apply_translucent_styling(self.organ, pids, cols, getattr(self._mesh, "_anatomy_part_map", None))
                elif self.view_mode == "angiography" and self.organ == "heart":
                    is_vessel = (pids >= 2) & (pids <= 13)
                    cols[is_vessel, :3] = np.clip(cols[is_vessel, :3] * 1.35, 0.0, 1.0)
                    is_myo = (pids == 1)
                    cols[is_myo, :3] *= 0.40
                    cols[is_myo, 3] = 0.50
            self._mesh.update_geometry(colors=cols)
        return self

    def set_orientation(self, yaw: float, pitch: float = 0.0, roll: float = 0.0) -> "AnatomicalOrgan3D":
        """Sets 3D Euler orientation angles in degrees."""
        self.yaw, self.pitch, self.roll = float(yaw), float(pitch), float(roll)
        return self

    def set_mpr_slice(self, plane: str = "axial", offset: float = 0.0, show_cutline: bool = True) -> "AnatomicalOrgan3D":
        """Configures Multi-Planar Reconstruction (MPR) cutting plane."""
        self.mpr_slice = {"plane": plane.lower(), "offset": float(offset), "show_cutline": bool(show_cutline)}
        return self

    def _apply_cardiac_pulsation(self, mesh: GL3DMesh, time_sec: float) -> None:
        """Applies Wiggers cardiac cycle biomechanics phase-locked to ``compute_cardiac_phase``."""
        if self.organ != "heart" or self._cached_base_verts is None:
            return
        cardiac = compute_cardiac_phase(time_sec, self.bpm)
        phase = cardiac["phase"]
        v_contract = cardiac["ventricular_contraction"]
        a_contract = cardiac["atrial_contraction"]
        contraction = -0.075 * v_contract + 0.032 * a_contract
        twist_deg = 8.5 * v_contract
        if 0.62 <= phase < 0.90:
            # Passive rapid/diastasis ventricular filling expansion
            contraction += 0.018 * math.sin(((phase - 0.62) / 0.28) * math.pi)

        base_v = self._cached_base_verts
        pulsed_v = base_v.copy()
        pids = getattr(mesh, "_anatomy_part_ids", None)
        myo_v = base_v[pids == 1] if (pids is not None and np.any(pids == 1)) else base_v
        y_min, y_max = float(np.min(myo_v[:, 1])), float(np.max(myo_v[:, 1]))
        cx_m, cz_m = float(np.mean(myo_v[:, 0])), float(np.mean(myo_v[:, 2]))
        y_weights = np.clip((y_max - base_v[:, 1]) / max(1.0, y_max - y_min), 0.0, 1.0)
        radial_factor = 1.0 + contraction * y_weights
        pulsed_v[:, 0] = cx_m + (pulsed_v[:, 0] - cx_m) * radial_factor
        pulsed_v[:, 2] = cz_m + (pulsed_v[:, 2] - cz_m) * radial_factor
        if abs(twist_deg) > 0.01:
            rad = math.radians(twist_deg) * y_weights
            cos_r, sin_r = np.cos(rad), np.sin(rad)
            dx, dz = pulsed_v[:, 0] - cx_m, pulsed_v[:, 2] - cz_m
            pulsed_v[:, 0] = cx_m + dx * cos_r - dz * sin_r
            pulsed_v[:, 2] = cz_m + dx * sin_r + dz * cos_r
        mesh.update_geometry(verts=pulsed_v)

    def _apply_mpr_clipping(self, mesh: GL3DMesh) -> Optional[np.ndarray]:
        """Filters triangle indices according to the active MPR slicing plane."""
        if not self.mpr_slice:
            return None
        return apply_mpr_clipping(mesh.verts, getattr(mesh, "_anatomy_faces", None), self.mpr_slice)

    def _sync_mesh_and_indices(self, mesh: GL3DMesh, t_sec: float) -> None:
        """Applies world transform, pulsation, and GPU MPR clip plane uniforms on ``mesh``."""
        mesh.set_pos(-self.target_pos[0], -self.target_pos[1], -self.target_pos[2])
        mesh.set_rotation(rx=self.pitch, ry=self.yaw, rz=self.roll)
        mesh.set_scale(1.0)
        if self.organ == "heart":
            self._apply_cardiac_pulsation(mesh, t_sec)
        clip_plane = mpr_slice_to_clip_plane(self.mpr_slice)
        mesh.clip_plane = clip_plane
        if clip_plane is not None:
            mesh.clip_rim_color = mpr_slice_clip_color(self.mpr_slice)

    @staticmethod
    def _compute_graticule_calibration(proj_mat: np.ndarray, camera_distance: float, vp_dim: int, mm_per_unit: float, sc: float) -> Tuple[float, float]:
        """Computes projection-calibrated ``(length_px, calibrated_mm)`` at the organ's camera depth."""
        px_per_unit = (abs(float(proj_mat[1, 1])) / max(1e-3, float(camera_distance))) * (float(vp_dim) * 0.5)
        px_per_mm = px_per_unit / max(1e-6, float(mm_per_unit))
        target_px = 140.0 * sc
        raw_mm = target_px / max(1e-6, px_per_mm)
        nice_steps = (
            0.01, 0.02, 0.05, 0.1, 0.2, 0.5,
            1.0, 2.0, 5.0, 10.0, 20.0, 25.0, 50.0, 100.0, 150.0, 200.0, 250.0, 500.0, 1000.0,
        )
        calibrated_mm = min(nice_steps, key=lambda s: abs(s - raw_mm))
        length_px = max(40.0 * sc, min(260.0 * sc, calibrated_mm * px_per_mm))
        return float(length_px), float(calibrated_mm)

    def _draw_hud_overlays(
        self,
        surface: Surface,
        mesh: GL3DMesh,
        vp_dim: int,
        cx: float,
        cy: float,
        eff_size: float,
        sc: float,
        t_sec: float,
        eff_alpha: float = 1.0,
    ) -> None:
        """Renders anatomical callouts, calibrated 3D calipers, projection-synced DICOM graticule, compass, and ICU HUD."""
        model_mat = mesh.get_model_matrix()
        view_mat = self._camera.get_view_matrix()
        proj_mat = self._camera.get_projection_matrix(vp_dim, vp_dim)
        mm_per_unit = float(getattr(mesh, "_anatomy_mm_per_unit", 1.0))
        if self.show_callouts:
            draw_clinical_landmarks(surface, CLINICAL_LANDMARKS.get(self.organ, []), model_mat, view_mat, proj_mat, vp_dim, (cx, cy), alpha=eff_alpha)
        if self.show_calipers and self.caliper_points is not None:
            draw_calipers_3d(surface, self.caliper_points[0], self.caliper_points[1], model_mat, view_mat, proj_mat, vp_dim, (cx, cy), alpha=eff_alpha, mm_per_unit=mm_per_unit)
        if self.show_graticule:
            grat_px, grat_mm = self._compute_graticule_calibration(proj_mat, self.camera_distance, vp_dim, mm_per_unit, sc)
            grat_x = cx + (max(eff_size * 0.65, 365.0 * sc) if self.show_callouts else eff_size * 0.55)
            draw_dicom_graticule(surface, (grat_x, cy - eff_size * 0.35), length_px=grat_px, calibrated_mm=grat_mm, alpha=eff_alpha)
        if self.show_compass:
            draw_orientation_compass(surface, (cx - eff_size * 0.60, cy + eff_size * 0.48), model_mat, size=38.0 * sc, alpha=eff_alpha, view_matrix=view_mat)
        if self.mpr_slice and self.mpr_slice.get("show_cutline", True):
            draw_mpr_slice_plane_indicator(
                surface,
                plane=str(self.mpr_slice.get("plane", "axial")),
                offset_mm=float(self.mpr_slice.get("offset", 0.0)),
                center=(cx, cy),
                size=eff_size,
                alpha=eff_alpha,
                mm_per_unit=mm_per_unit,
            )
        if self.show_telemetry:
            if self.telemetry_rect is not None:
                rx, ry, rw, rh = self.telemetry_rect
                t_rect = (cx + (rx - self.center[0]) * sc, cy + (ry - self.center[1]) * sc, rw * sc, rh * sc)
            else:
                t_rect = (cx - 380.0 * sc, cy + eff_size * 0.45, 760.0 * sc, 260.0 * sc)
            draw_icu_telemetry_hud(surface, t_rect, time_sec=t_sec, bpm=self.bpm, alpha=eff_alpha)
        if self.show_attribution:
            draw_anatomy_attribution(
                surface,
                organ=self.organ,
                alpha=eff_alpha,
                attribution_override=getattr(mesh, "_anatomy_attribution", None),
            )

    def draw(self, surface: Surface, camera=None) -> None:
        """Renders the 3D clinical organ and diagnostics onto the Skia canvas."""
        eff_alpha = float(self.alpha) * (max(0.0, min(255.0, float(getattr(self, "opacity", 255.0)))) / 255.0)
        if not self.visible or eff_alpha <= 0.001:
            return
        if tuple(self.center) != self._synced_center:
            self.x, self.y = float(self.center[0]), float(self.center[1])
            self._synced_center = (self.x, self.y)
        cx, cy, sc = self.resolve_screen_transform(surface, camera) if self.logical else (float(self.x), float(self.y), 1.0)
        eff_size = self.size * sc
        mesh = self._ensure_mesh()
        t_sec = float(getattr(surface, "_last_time_sec", 0.0))
        self._sync_mesh_and_indices(mesh, t_sec)

        req_dim = max(64.0, eff_size * 1.5)
        vp_dim = ((int(math.ceil(req_dim)) + 63) // 64) * 64
        eff_fov = min(160.0, math.degrees(2.0 * math.atan(math.tan(math.radians(self.fov) * 0.5) * (vp_dim / req_dim))))
        renderer = get_shared_gl3d_renderer(vp_dim, vp_dim, require=True)
        if renderer is None:
            return
        self._camera.pos = [0.0, 0.0, self.camera_distance]
        self._camera.look_at = [0.0, 0.0, 0.0]
        self._camera.fov = eff_fov
        gl_surf = renderer.render([mesh], self._camera, light_dir=tuple(self.light_dir), light_color=(1.0, 1.0, 1.0), clear=True, auto_attribution=False)
        if gl_surf is not None:
            surface.blit(gl_surf, (int(round(cx - vp_dim * 0.5)), int(round(cy - vp_dim * 0.5))), alpha=eff_alpha)
        self._draw_hud_overlays(surface, mesh, vp_dim, cx, cy, eff_size, sc, t_sec, eff_alpha=eff_alpha)


expose_opts_signature(AnatomicalOrgan3D.__init__, _ORGAN_OPT_DEFAULTS)
