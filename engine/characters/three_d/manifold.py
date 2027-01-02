"""
Procedural Watertight 3D Subdivision Humanoid Manifold Builder.

Builds a single closed, welded all-quad Y-branched humanoid control cage
(head -> neck -> chest -> shoulders -> arms -> hands -> 4 articulated digits;
waist -> pelvis -> hips -> legs -> shoes), refines it via Catmull-Clark
subdivision, and prepares bone weights, XPBD soft-tissue compliance, and UV maps.
"""

from dataclasses import dataclass
import math
from typing import Any, Dict, List, Optional, Sequence, Tuple
import numpy as np

from .._geom_math import _eval_face_shape_mod
from .._anatomy_specs import _get_shoulder_specs
from ..palettes import derive_skin_triad
from ..config import resolve_body_sex
from ..types import BodyType, FaceShape, ShirtStyle

# Canonical 60-bone locomotion skeleton shared across `three_d` (indices 0..52 preserved for compatibility)
BONE_NAMES: Tuple[str, ...] = (
    "pelvis",              # 0
    "spine_lower",         # 1
    "spine_chest",         # 2
    "neck",                # 3
    "head",                # 4
    "clavicle_L",          # 5
    "upper_arm_L",         # 6
    "lower_arm_L",         # 7
    "hand_L",              # 8
    "thumb_L",             # 9 (Thumb MCP)
    "index_L",             # 10 (Index MCP)
    "middle_L",            # 11 (Middle MCP)
    "ring_L",              # 12 (Ring MCP)
    "pinky_L",             # 13 (Pinky MCP)
    "clavicle_R",          # 14
    "upper_arm_R",         # 15
    "lower_arm_R",         # 16
    "hand_R",              # 17
    "thumb_R",             # 18 (Thumb MCP)
    "index_R",             # 19 (Index MCP)
    "middle_R",            # 20 (Middle MCP)
    "ring_R",              # 21 (Ring MCP)
    "pinky_R",             # 22 (Pinky MCP)
    "thigh_L",             # 23
    "shin_L",              # 24
    "foot_L",              # 25
    "thigh_R",             # 26
    "shin_R",              # 27
    "foot_R",              # 28
    "thumb_tip_L",         # 29 (Thumb IP)
    "index_tip_L",         # 30 (Index DIP)
    "middle_tip_L",        # 31 (Middle DIP)
    "ring_tip_L",          # 32 (Ring DIP)
    "pinky_tip_L",         # 33 (Pinky DIP)
    "thumb_tip_R",         # 34 (Thumb IP)
    "index_tip_R",         # 35 (Index DIP)
    "middle_tip_R",        # 36 (Middle DIP)
    "ring_tip_R",          # 37 (Ring DIP)
    "pinky_tip_R",         # 38 (Pinky DIP)
    "forearm_twist_L",     # 39
    "forearm_twist_R",     # 40
    "metacarpal_ulnar_L",  # 41
    "metacarpal_ulnar_R",  # 42
    "thumb_cmc_L",         # 43
    "thumb_cmc_R",         # 44
    "index_pip_L",         # 45
    "middle_pip_L",        # 46
    "ring_pip_L",          # 47
    "pinky_pip_L",         # 48
    "index_pip_R",         # 49
    "middle_pip_R",        # 50
    "ring_pip_R",          # 51
    "pinky_pip_R",         # 52
    "root",                # 53 (World floor locomotion root)
    "toe_L",               # 54 (Left ball-of-foot / MTP hinge)
    "toe_R",               # 55 (Right ball-of-foot / MTP hinge)
    "thigh_twist_L",       # 56 (Left upper-femur Rigify-style twist bone)
    "thigh_twist_R",       # 57 (Right upper-femur Rigify-style twist bone)
    "upper_arm_twist_L",   # 58 (Left upper-humerus 50% twist bone)
    "upper_arm_twist_R",   # 59 (Right upper-humerus 50% twist bone)
    # Phase 101: Spline Spine/Neck (60..63) + 3-Segment Limb Twist Ramps (64..75) + Half-Angle Helper Joints (76..87)
    "spine_lumbar_low",        # 60 (Lower lumbar spline station between pelvis & spine_lower)
    "spine_thoracic_mid",      # 61 (Mid thoracic spline station between spine_lower & spine_chest)
    "neck_lower",              # 62 (Lower cervical C7/T1 spline station between spine_chest & neck)
    "neck_upper",              # 63 (Upper cervical C2/C3 spline station between neck & head)
    "upper_arm_twist_prox_L",  # 64 (Left upper-arm 20% proximal twist ramp)
    "upper_arm_twist_dist_L",  # 65 (Left upper-arm 80% distal twist ramp)
    "upper_arm_twist_prox_R",  # 66 (Right upper-arm 20% proximal twist ramp)
    "upper_arm_twist_dist_R",  # 67 (Right upper-arm 80% distal twist ramp)
    "forearm_twist_prox_L",    # 68 (Left forearm 20% proximal pronation ramp)
    "forearm_twist_dist_L",    # 69 (Left forearm 80% distal pronation ramp)
    "forearm_twist_prox_R",    # 70 (Right forearm 20% proximal pronation ramp)
    "forearm_twist_dist_R",    # 71 (Right forearm 80% distal pronation ramp)
    "thigh_twist_prox_L",      # 72 (Left thigh 20% proximal twist ramp)
    "thigh_twist_dist_L",      # 73 (Left thigh 80% distal twist ramp)
    "thigh_twist_prox_R",      # 74 (Right thigh 20% proximal twist ramp)
    "thigh_twist_dist_R",      # 75 (Right thigh 80% distal twist ramp)
    "deltoid_helper_L",        # 76 (Left half-angle deltoid cap volume helper)
    "deltoid_helper_R",        # 77 (Right half-angle deltoid cap volume helper)
    "pec_helper_L",            # 78 (Left pectoral-shoulder sweep helper)
    "pec_helper_R",            # 79 (Right pectoral-shoulder sweep helper)
    "elbow_helper_L",          # 80 (Left half-angle olecranon elbow helper)
    "elbow_helper_R",          # 81 (Right half-angle olecranon elbow helper)
    "glute_helper_L",          # 82 (Left half-angle gluteus maximus volume helper)
    "glute_helper_R",          # 83 (Right half-angle gluteus maximus volume helper)
    "hip_flesh_helper_L",      # 84 (Left half-angle trochanter/inguinal bridge helper)
    "hip_flesh_helper_R",      # 85 (Right half-angle trochanter/inguinal bridge helper)
    "knee_helper_L",           # 86 (Left half-angle patella knee helper)
    "knee_helper_R",           # 87 (Right half-angle patella knee helper)
)
BONE_INDEX: Dict[str, int] = {name: i for i, name in enumerate(BONE_NAMES)}
NUM_BONES = len(BONE_NAMES)

# Explicit kinematic parent map for full 3D FK, 3D IK, and Rigify/Mixamo/BVH retargeting
BONE_PARENTS: Dict[str, Optional[str]] = {
    "root": None,
    "pelvis": "root",
    "spine_lower": "pelvis",
    "spine_chest": "spine_lower",
    "neck": "spine_chest",
    "head": "neck",
    # Left arm & hand
    "clavicle_L": "spine_chest",
    "upper_arm_L": "clavicle_L",
    "upper_arm_twist_L": "upper_arm_L",
    "lower_arm_L": "upper_arm_L",
    "forearm_twist_L": "lower_arm_L",
    "hand_L": "lower_arm_L",
    "metacarpal_ulnar_L": "hand_L",
    "thumb_cmc_L": "hand_L",
    "thumb_L": "thumb_cmc_L",
    "thumb_tip_L": "thumb_L",
    "index_L": "hand_L",
    "index_pip_L": "index_L",
    "index_tip_L": "index_pip_L",
    "middle_L": "hand_L",
    "middle_pip_L": "middle_L",
    "middle_tip_L": "middle_pip_L",
    "ring_L": "metacarpal_ulnar_L",
    "ring_pip_L": "ring_L",
    "ring_tip_L": "ring_pip_L",
    "pinky_L": "metacarpal_ulnar_L",
    "pinky_pip_L": "pinky_L",
    "pinky_tip_L": "pinky_pip_L",
    # Right arm & hand
    "clavicle_R": "spine_chest",
    "upper_arm_R": "clavicle_R",
    "upper_arm_twist_R": "upper_arm_R",
    "lower_arm_R": "upper_arm_R",
    "forearm_twist_R": "lower_arm_R",
    "hand_R": "lower_arm_R",
    "metacarpal_ulnar_R": "hand_R",
    "thumb_cmc_R": "hand_R",
    "thumb_R": "thumb_cmc_R",
    "thumb_tip_R": "thumb_R",
    "index_R": "hand_R",
    "index_pip_R": "index_R",
    "index_tip_R": "index_pip_R",
    "middle_R": "hand_R",
    "middle_pip_R": "middle_R",
    "middle_tip_R": "middle_pip_R",
    "ring_R": "metacarpal_ulnar_R",
    "ring_pip_R": "ring_R",
    "ring_tip_R": "ring_pip_R",
    "pinky_R": "metacarpal_ulnar_R",
    "pinky_pip_R": "pinky_R",
    "pinky_tip_R": "pinky_pip_R",
    # Left & Right legs & feet
    "thigh_L": "pelvis",
    "thigh_twist_L": "thigh_L",
    "shin_L": "thigh_L",
    "foot_L": "shin_L",
    "toe_L": "foot_L",
    "thigh_R": "pelvis",
    "thigh_twist_R": "thigh_R",
    "shin_R": "thigh_R",
    "foot_R": "shin_R",
    "toe_R": "foot_R",
    # Phase 101 auxiliary spline, 3-segment twist ramp, and half-angle helper joints
    "spine_lumbar_low": "pelvis",
    "spine_thoracic_mid": "spine_lower",
    "neck_lower": "spine_chest",
    "neck_upper": "neck",
    "upper_arm_twist_prox_L": "upper_arm_L",
    "upper_arm_twist_dist_L": "upper_arm_L",
    "upper_arm_twist_prox_R": "upper_arm_R",
    "upper_arm_twist_dist_R": "upper_arm_R",
    "forearm_twist_prox_L": "lower_arm_L",
    "forearm_twist_dist_L": "lower_arm_L",
    "forearm_twist_prox_R": "lower_arm_R",
    "forearm_twist_dist_R": "lower_arm_R",
    "thigh_twist_prox_L": "thigh_L",
    "thigh_twist_dist_L": "thigh_L",
    "thigh_twist_prox_R": "thigh_R",
    "thigh_twist_dist_R": "thigh_R",
    "deltoid_helper_L": "clavicle_L",
    "deltoid_helper_R": "clavicle_R",
    "pec_helper_L": "spine_chest",
    "pec_helper_R": "spine_chest",
    "elbow_helper_L": "upper_arm_L",
    "elbow_helper_R": "upper_arm_R",
    "glute_helper_L": "pelvis",
    "glute_helper_R": "pelvis",
    "hip_flesh_helper_L": "pelvis",
    "hip_flesh_helper_R": "pelvis",
    "knee_helper_L": "thigh_L",
    "knee_helper_R": "thigh_R",
}
BONE_PARENT_IDS: Tuple[int, ...] = tuple(
    -1 if BONE_PARENTS[name] is None else BONE_INDEX[BONE_PARENTS[name]]
    for name in BONE_NAMES
)


def _compute_bone_topo_order() -> Tuple[int, ...]:
    order: List[int] = []
    visited = set()

    def _visit(bi: int) -> None:
        if bi in visited:
            return
        pi = BONE_PARENT_IDS[bi]
        if pi >= 0:
            _visit(pi)
        visited.add(bi)
        order.append(bi)

    for bi in range(NUM_BONES):
        _visit(bi)
    return tuple(order)


BONE_TOPO_ORDER: Tuple[int, ...] = _compute_bone_topo_order()

# Clean disjoint UV islands on the 1024x1024 character albedo atlas:
# [0.00..0.50, 0.00..0.50] = Face front (eyes, brows, nose highlights, lips)
# [0.50..1.00, 0.00..0.50] = Torso front shirt/jacket/tie/buttons
# [0.00..0.50, 0.50..1.00] = Torso back cloth
# [0.50..1.00, 0.50..1.00] = Solid material tiles (4x2 sub-grid)
UV_FACE_BOX = (0.04, 0.04, 0.46, 0.46)
UV_TORSO_FRONT_BOX = (0.54, 0.04, 0.96, 0.46)
UV_TORSO_BACK_BOX = (0.04, 0.54, 0.46, 0.96)

# Disjoint UV quadrants on the 1024x1024 Hybrid 2.5D + Connected Torso/Arms atlas:
UV_HYB_TORSO_F = (0.04, 0.04, 0.46, 0.46)
UV_HYB_TORSO_B = (0.54, 0.04, 0.96, 0.46)
UV_HYB_ARM_L = (0.04, 0.54, 0.46, 0.96)
UV_HYB_ARM_R = (0.54, 0.54, 0.96, 0.96)

# Flat color tile centers inside [0.50..1.00, 0.50..1.00]
TILE_UVS: Dict[str, Tuple[float, float]] = {
    "head_skin": (0.56, 0.56),
    "neck_skin": (0.68, 0.56),
    "limb_skin": (0.80, 0.56),
    "sleeve": (0.92, 0.56),
    "torso_shirt": (0.56, 0.68),
    "pants": (0.68, 0.68),
    "shoe": (0.80, 0.68),
    "shoe_sole": (0.92, 0.68),
    "hair_crown": (0.56, 0.80),
}

# Phase 111: Natural tucked thumb orientation & 34-deg pronated opposition cant
# Phase 117/119: Studio 1st-metacarpal abduction (~35 deg) & 50-deg pronation (distal thumb curves gracefully inward!)
_THUMB_REST_DIR_COEFFS: Tuple[float, float, float] = (0.825, 0.455, 0.235)
_THUMB_REST_CANT_DEG: float = 50.0


@dataclass(slots=True)
class SkeletonRestPose:
    """Rest joint coordinates `(x, y, z)` in Y-UP character units plus rig scale."""
    scale_factor: float
    torso_w: float
    torso_h: float
    head_w: float
    head_h: float
    uarm_len: float
    larm_len: float
    uleg_len: float
    lleg_len: float
    arm_r: float
    leg_r: float
    a_pose_deg: float
    bone_heads: np.ndarray  # (NUM_BONES, 3) float32 Y-UP
    bone_dirs: np.ndarray   # (NUM_BONES, 3) float32 unit aim axes at rest
    larm_len_raw: float = 0.0
    hand_scale: float = 1.0


@dataclass
class WatertightHumanoidData:
    """Subdivided watertight 3D humanoid mesh and precomputed DQS/XPBD arrays."""
    rest_pose: SkeletonRestPose
    sim_verts: np.ndarray          # (N_sim, 3) float32 Y-UP
    sim_normals: np.ndarray        # (N_sim, 3) float32
    sim_quads: np.ndarray          # (Q, 4) int32
    sim_tris: np.ndarray           # (T, 3) int32
    edge_pairs: np.ndarray         # (E, 2) int32
    edge_rest_len: np.ndarray      # (E,) float32
    edge_compliance: np.ndarray    # (E,) float32 (low = stiff/inextensible, high = soft fold)
    bone_ids: np.ndarray           # (N_sim, 4) int32
    bone_weights: np.ndarray       # (N_sim, 4) float32
    tether_stiffness: np.ndarray   # (N_sim,) float32 [0..1] (lower = more free XPBD motion)
    bulge_weights: np.ndarray      # (N_sim, 4) float32 [sh_L, sh_R, elb_L, elb_R]
    render_sim_idx: np.ndarray     # (N_ren,) int32 map from GPU render vert to sim vert
    render_uvs: np.ndarray         # (N_ren, 2) float32
    render_colors: np.ndarray      # (N_ren, 4) float32 vertex tint/AO
    render_tris: np.ndarray        # (T_ren, 3) uint32 CW winding for GL3DRenderer
    boundary_edges: int
    non_manifold_edges: int


@dataclass
class ConnectedTorsoArmsData:
    """Watertight DQS/XPBD torso + both-arms manifold matching 2.5D silhouette & wrist cuff anchors."""
    mesh: WatertightHumanoidData
    torso_w_2d: float
    torso_h_2d: float
    arm_end_dist: float
    arm_uv_span_frac: float
    arm_uv_sh_frac: float
    wrist_idx_L: np.ndarray
    forearm_idx_L: np.ndarray
    wrist_idx_R: np.ndarray
    forearm_idx_R: np.ndarray
    tri_mask_base: np.ndarray      # All tris minus lower forearms for Pass 1 behind head
    tri_mask_larm_low: np.ndarray  # Only Left lower-arm tris for Pass 2 over head
    tri_mask_rarm_low: np.ndarray  # Only Right lower-arm tris for Pass 2 over head
    nbr_offsets: np.ndarray        # CSR offsets for structural quad neighbor fairing
    nbr_indices: np.ndarray        # CSR vertex neighbor indices for Taubin smoothing
    smooth_weights: np.ndarray     # Per-vertex smoothing factor [0..1] preserving collar/wrist anchors
    arm_vol_idx: np.ndarray        # Upper-arm sim vertex indices protected against DQS hourglass crush
    arm_vol_side: np.ndarray       # Side per arm_vol_idx (0=Left, 1=Right)
    arm_vol_r: np.ndarray          # Rest radial thickness from shoulder->elbow bone axis
    sh_arch_idx: np.ndarray        # Upper shoulder/deltoid bridge vertices for crease-free overhead arch
    sh_arch_side: np.ndarray       # Side per sh_arch_idx (0=Left, 1=Right)
    sh_arch_t: np.ndarray          # Normalized [0..1] parameter from collarbone to upper arm
    n_uarm_vol: int                # Number of upper-arm entries before forearm entries in arm_vol_*
    psd_knuckle_idx: np.ndarray    # Dorsal MCP/PIP knuckle vertices for pose-space bone prominence
    psd_knuckle_parent: np.ndarray # Parent bone ID per dorsal knuckle vertex (joint bisector)
    psd_knuckle_bone: np.ndarray   # Driving digit bone ID per dorsal knuckle vertex
    psd_knuckle_dir: np.ndarray    # Rest-space dorsal normal per knuckle vertex
    psd_knuckle_w: np.ndarray      # Corrective amplitude (scaled to finger radius)
    psd_crease_idx: np.ndarray     # Palmar MCP/PIP/DIP crease vertices tucked on flexion
    psd_crease_parent: np.ndarray  # Parent bone ID per palmar crease vertex (joint bisector)
    psd_crease_bone: np.ndarray    # Driving digit bone ID per palmar crease vertex
    psd_crease_dir: np.ndarray     # Rest-space inward bisector direction per crease vertex
    psd_crease_w: np.ndarray       # Corrective amplitude (scaled to finger radius)
    psd_thenar_idx: np.ndarray     # Thenar eminence vertices compressed during thumb opposition
    psd_thenar_side: np.ndarray    # Side per thenar vertex (0=L, 1=R)
    psd_thenar_dir: np.ndarray     # Rest-space outward palmar normal per thenar vertex
    psd_thenar_w: np.ndarray       # Corrective amplitude (scaled to palm thickness)
    elb_idx: np.ndarray            # Elbow hinge-band sim vertex indices for posed-space olecranon sculpting
    elb_side: np.ndarray           # Side per elb_idx (0=Left, 1=Right)
    elb_s_rel: np.ndarray          # Normalized axial position [-1..+1] across elb_band
    elb_r: np.ndarray              # Rest perpendicular distance from elbow bone axis
    arm_mus_idx: np.ndarray        # Upper-arm & proximal-forearm sim verts for pose-driven muscle PSD
    arm_mus_side: np.ndarray       # Side per arm_mus_idx (0=Left, 1=Right)
    arm_mus_part: np.ndarray       # Segment per arm_mus_idx (0=upper arm, 1=forearm)
    arm_mus_t: np.ndarray          # Normalized axial param t in [0..1] along segment
    arm_mus_r: np.ndarray          # Rest radial thickness from bone axis
    arm_muscle_scale: float        # Archetype + clothing-damped muscle PSD strength
    arm_fair_weights: np.ndarray   # Post-sculpt arm shaft fairing weights (0 on collar/cuff/hand)
    arm_elbow_scale: float = 1.0   # Clothing-damped outer olecranon & inner crease intensity
    tri_mask_skin: Optional[np.ndarray] = None  # Exposed skin triangles (bare forearm + wrist + 3D hands)
    hand_fair_weights: Optional[np.ndarray] = None
    hand_ao_vert_idx: Optional[np.ndarray] = None
    hand_ao_side: Optional[np.ndarray] = None
    hand_ao_digit: Optional[np.ndarray] = None
    hand_ao_base: Optional[np.ndarray] = None
    hand_ao_flex_bone: Optional[np.ndarray] = None
    hand_ao_flex_w: Optional[np.ndarray] = None
    sh_arch_w: Optional[np.ndarray] = None
    armpit_fair_idx: Optional[np.ndarray] = None
    armpit_fair_side: Optional[np.ndarray] = None
    armpit_fair_pit_w: Optional[np.ndarray] = None
    armpit_fair_top_w: Optional[np.ndarray] = None
    ax_arch_idx: Optional[np.ndarray] = None
    ax_arch_side: Optional[np.ndarray] = None
    ax_arch_t: Optional[np.ndarray] = None
    ax_arch_w: Optional[np.ndarray] = None


class _QuadCageBuilder:
    """Incremental welded all-quad manifold mesh builder with corner UVs and bone weights."""

    def __init__(self) -> None:
        """Initialize empty vertex and quad tables."""
        self.verts: List[List[float]] = []
        self.weights: List[Dict[int, float]] = []
        self.tethers: List[float] = []
        self.bulges: List[List[float]] = []
        self.ao: List[float] = []
        self.quads: List[Tuple[int, int, int, int]] = []
        self.quad_uvs: List[List[Tuple[float, float]]] = []
        self.quad_zones: List[str] = []
        self.quad_skin: List[bool] = []

    def add_vert(
        self,
        pos: Sequence[float],
        weights: Dict[int, float],
        tether: float = 0.72,
        bulge: Tuple[float, float, float, float] = (0.0, 0.0, 0.0, 0.0),
        ao: float = 1.0,
    ) -> int:
        """Appends a vertex with normalized bone weights and XPBD tissue properties."""
        idx = len(self.verts)
        self.verts.append([float(pos[0]), float(pos[1]), float(pos[2])])
        tot = sum(max(0.0, float(v)) for v in weights.values())
        if tot <= 1e-8:
            norm_w = {0: 1.0}
        else:
            norm_w = {int(k): max(0.0, float(v)) / tot for k, v in weights.items() if v > 1e-6}
        self.weights.append(norm_w)
        self.tethers.append(float(max(0.04, min(1.0, tether))))
        self.bulges.append([float(bulge[0]), float(bulge[1]), float(bulge[2]), float(bulge[3])])
        self.ao.append(float(ao))
        return idx

    def add_quad(
        self,
        v0: int,
        v1: int,
        v2: int,
        v3: int,
        zone: str = "torso_shirt",
        uvs: Optional[Sequence[Tuple[float, float]]] = None,
        is_skin: bool = False,
    ) -> None:
        """Appends an outward-CCW quad with explicit corner UVs or zone swatch tile."""
        self.quads.append((int(v0), int(v1), int(v2), int(v3)))
        self.quad_zones.append(zone)
        self.quad_skin.append(bool(is_skin))
        if uvs is not None:
            self.quad_uvs.append([(float(u), float(v)) for u, v in uvs])
        else:
            tu, tv = TILE_UVS.get(zone, TILE_UVS["torso_shirt"])
            self.quad_uvs.append([(tu, tv), (tu, tv), (tu, tv), (tu, tv)])

    def bridge_rings(
        self,
        ring_a: Sequence[int],
        ring_b: Sequence[int],
        zone: str,
        uvs_grid: Optional[List[List[Tuple[float, float]]]] = None,
    ) -> None:
        """Bridges two closed rings `ring_a -> ring_b` of equal length with outward CCW quads."""
        n = len(ring_a)
        for i in range(n):
            j = (i + 1) % n
            q_uv = None
            if uvs_grid is not None:
                q_uv = [uvs_grid[0][i], uvs_grid[0][j], uvs_grid[1][j], uvs_grid[1][i]]
            self.add_quad(ring_a[i], ring_a[j], ring_b[j], ring_b[i], zone=zone, uvs=q_uv)

    def count_topology_errors(self) -> Tuple[int, int]:
        """Returns `(boundary_edges, non_manifold_edges)` for manifold verification."""
        return _check_quad_manifold(self.quads)


def _check_quad_manifold(quads: Sequence[Tuple[int, int, int, int]]) -> Tuple[int, int]:
    """Counts undirected edges whose incident quad count != 2."""
    edge_counts: Dict[Tuple[int, int], int] = {}
    for q in quads:
        for i in range(4):
            a, b = int(q[i]), int(q[(i + 1) % 4])
            key = (a, b) if a < b else (b, a)
            edge_counts[key] = edge_counts.get(key, 0) + 1
    boundary = sum(1 for c in edge_counts.values() if c == 1)
    non_man = sum(1 for c in edge_counts.values() if c > 2)
    return boundary, non_man


def _blend_weight_dicts(dicts: Sequence[Dict[int, float]]) -> Dict[int, float]:
    """Averages sparse bone weight dictionaries evenly and normalizes."""
    acc: Dict[int, float] = {}
    inv_n = 1.0 / max(1, len(dicts))
    for d in dicts:
        for k, v in d.items():
            acc[k] = acc.get(k, 0.0) + v * inv_n
    tot = sum(acc.values())
    if tot <= 1e-8:
        return {0: 1.0}
    return {k: v / tot for k, v in acc.items() if v > 1e-6}


def _subdivide_catmull_clark(
    builder: _QuadCageBuilder,
    smooth_interior_uvs: bool = False,
) -> _QuadCageBuilder:
    """Performs one exact Catmull-Clark quad subdivision preserving UVs & bone weights."""
    n_v = len(builder.verts)
    n_f = len(builder.quads)
    verts_np = np.asarray(builder.verts, dtype=np.float64)

    face_pts = np.zeros((n_f, 3), dtype=np.float64)
    edge_faces: Dict[Tuple[int, int], List[int]] = {}
    vert_faces: List[List[int]] = [[] for _ in range(n_v)]
    vert_edges: List[List[Tuple[int, int]]] = [[] for _ in range(n_v)]
    vert_corner_uvs: List[List[Tuple[float, float]]] = [[] for _ in range(n_v)]
    vert_zones: List[set] = [set() for _ in range(n_v)]
    face_uv_centers: List[Tuple[float, float]] = []
    face_uv_map: List[Dict[int, Tuple[float, float]]] = []

    for fi, q in enumerate(builder.quads):
        face_pts[fi] = verts_np[list(q)].mean(axis=0)
        uvs_q = builder.quad_uvs[fi]
        fzn = builder.quad_zones[fi]
        face_uv_centers.append((
            0.25 * (uvs_q[0][0] + uvs_q[1][0] + uvs_q[2][0] + uvs_q[3][0]),
            0.25 * (uvs_q[0][1] + uvs_q[1][1] + uvs_q[2][1] + uvs_q[3][1]),
        ))
        fmap: Dict[int, Tuple[float, float]] = {}
        for i in range(4):
            a, b = q[i], q[(i + 1) % 4]
            vert_faces[a].append(fi)
            vert_corner_uvs[a].append(uvs_q[i])
            vert_zones[a].add(fzn)
            fmap[a] = uvs_q[i]
            key = (a, b) if a < b else (b, a)
            lst = edge_faces.setdefault(key, [])
            if not lst:
                vert_edges[a].append(key)
                vert_edges[b].append(key)
            lst.append(fi)
        face_uv_map.append(fmap)

    smooth_v_uv: Optional[List[Optional[Tuple[float, float]]]] = None
    smooth_e_uv: Optional[Dict[Tuple[int, int], Tuple[float, float]]] = None
    if smooth_interior_uvs:
        smooth_v_uv = [None] * n_v
        for vi in range(n_v):
            c_uvs = vert_corner_uvs[vi]
            if not c_uvs or len(vert_zones[vi]) != 1 or len(vert_edges[vi]) != len(vert_faces[vi]):
                continue
            keys_uv = {(round(u * 16384.0), round(v * 16384.0)) for u, v in c_uvs}
            if len(keys_uv) != 1:
                continue
            flist = vert_faces[vi]
            n = float(len(flist))
            fu = sum(face_uv_centers[fi][0] for fi in flist) / n
            fv = sum(face_uv_centers[fi][1] for fi in flist) / n
            ru_sum, rv_sum = 0.0, 0.0
            ok_e = True
            for ka, kb in vert_edges[vi]:
                other = kb if ka == vi else ka
                # Use consistent corner UV on edge's first shared face
                fi0 = edge_faces[(ka, kb)][0]
                if vi not in face_uv_map[fi0] or other not in face_uv_map[fi0]:
                    ok_e = False
                    break
                ua_e, va_e = face_uv_map[fi0][vi]
                ub_e, vb_e = face_uv_map[fi0][other]
                ru_sum += 0.5 * (ua_e + ub_e)
                rv_sum += 0.5 * (va_e + vb_e)
            if ok_e:
                u0_v, v0_v = c_uvs[0]
                smooth_v_uv[vi] = (
                    (fu + 2.0 * (ru_sum / n) + (n - 3.0) * u0_v) / n,
                    (fv + 2.0 * (rv_sum / n) + (n - 3.0) * v0_v) / n,
                )
        smooth_e_uv = {}
        for key, flist in edge_faces.items():
            if len(flist) != 2:
                continue
            f0, f1 = flist
            if builder.quad_zones[f0] != builder.quad_zones[f1]:
                continue
            a, b = key
            ua0, va0 = face_uv_map[f0][a]
            ub0, vb0 = face_uv_map[f0][b]
            ua1, va1 = face_uv_map[f1][a]
            ub1, vb1 = face_uv_map[f1][b]
            if abs(ua0 - ua1) < 1e-4 and abs(va0 - va1) < 1e-4 and abs(ub0 - ub1) < 1e-4 and abs(vb0 - vb1) < 1e-4:
                smooth_e_uv[key] = (
                    0.25 * (ua0 + ub0 + face_uv_centers[f0][0] + face_uv_centers[f1][0]),
                    0.25 * (va0 + vb0 + face_uv_centers[f0][1] + face_uv_centers[f1][1]),
                )

    out = _QuadCageBuilder()
    # 1. Face vertices [0 .. n_f)
    for fi, q in enumerate(builder.quads):
        fw = _blend_weight_dicts([builder.weights[v] for v in q])
        ft = sum(builder.tethers[v] for v in q) * 0.25
        fb = tuple(sum(builder.bulges[v][c] for v in q) * 0.25 for c in range(4))
        fao = sum(builder.ao[v] for v in q) * 0.25
        out.add_vert(face_pts[fi], fw, ft, fb, fao)

    # 2. Edge vertices [n_f .. n_f + n_e)
    edge_v_map: Dict[Tuple[int, int], int] = {}
    for key, flist in edge_faces.items():
        a, b = key
        if len(flist) == 2:
            epos = 0.25 * (verts_np[a] + verts_np[b] + face_pts[flist[0]] + face_pts[flist[1]])
        else:
            epos = 0.5 * (verts_np[a] + verts_np[b])
        ew = _blend_weight_dicts([builder.weights[a], builder.weights[b]])
        et = 0.5 * (builder.tethers[a] + builder.tethers[b])
        eb = tuple(0.5 * (builder.bulges[a][c] + builder.bulges[b][c]) for c in range(4))
        eao = 0.5 * (builder.ao[a] + builder.ao[b])
        edge_v_map[key] = out.add_vert(epos, ew, et, eb, eao)

    # 3. Updated original vertices [n_f + n_e .. n_f + n_e + n_v)
    orig_v_map: List[int] = []
    for vi in range(n_v):
        flist = vert_faces[vi]
        elist = vert_edges[vi]
        n = len(flist)
        if n == 0 or len(elist) != n:
            pos = verts_np[vi]
        else:
            f_avg = face_pts[flist].mean(axis=0)
            e_mids = np.array([0.5 * (verts_np[k[0]] + verts_np[k[1]]) for k in elist], dtype=np.float64)
            r_avg = e_mids.mean(axis=0)
            pos = (f_avg + 2.0 * r_avg + (n - 3.0) * verts_np[vi]) / float(n)
        orig_v_map.append(
            out.add_vert(pos, builder.weights[vi], builder.tethers[vi], tuple(builder.bulges[vi]), builder.ao[vi])
        )

    # 4. Split each quad into 4 child quads preserving exact per-corner UV islands
    for fi, q in enumerate(builder.quads):
        v0, v1, v2, v3 = q
        k01 = (v0, v1) if v0 < v1 else (v1, v0)
        k12 = (v1, v2) if v1 < v2 else (v2, v1)
        k23 = (v2, v3) if v2 < v3 else (v3, v2)
        k30 = (v3, v0) if v3 < v0 else (v0, v3)
        fc = fi
        e01 = edge_v_map[k01]
        e12 = edge_v_map[k12]
        e23 = edge_v_map[k23]
        e30 = edge_v_map[k30]

        uv0, uv1, uv2, uv3 = builder.quad_uvs[fi]
        if smooth_v_uv is not None:
            uv0 = smooth_v_uv[v0] or uv0
            uv1 = smooth_v_uv[v1] or uv1
            uv2 = smooth_v_uv[v2] or uv2
            uv3 = smooth_v_uv[v3] or uv3
        uvc = face_uv_centers[fi]
        uv01 = (smooth_e_uv.get(k01) if smooth_e_uv is not None else None) or (0.5 * (builder.quad_uvs[fi][0][0] + builder.quad_uvs[fi][1][0]), 0.5 * (builder.quad_uvs[fi][0][1] + builder.quad_uvs[fi][1][1]))
        uv12 = (smooth_e_uv.get(k12) if smooth_e_uv is not None else None) or (0.5 * (builder.quad_uvs[fi][1][0] + builder.quad_uvs[fi][2][0]), 0.5 * (builder.quad_uvs[fi][1][1] + builder.quad_uvs[fi][2][1]))
        uv23 = (smooth_e_uv.get(k23) if smooth_e_uv is not None else None) or (0.5 * (builder.quad_uvs[fi][2][0] + builder.quad_uvs[fi][3][0]), 0.5 * (builder.quad_uvs[fi][2][1] + builder.quad_uvs[fi][3][1]))
        uv30 = (smooth_e_uv.get(k30) if smooth_e_uv is not None else None) or (0.5 * (builder.quad_uvs[fi][3][0] + builder.quad_uvs[fi][0][0]), 0.5 * (builder.quad_uvs[fi][3][1] + builder.quad_uvs[fi][0][1]))
        zone = builder.quad_zones[fi]
        is_skin_q = builder.quad_skin[fi] if fi < len(builder.quad_skin) else False

        out.add_quad(orig_v_map[v0], e01, fc, e30, zone=zone, uvs=[uv0, uv01, uvc, uv30], is_skin=is_skin_q)
        out.add_quad(e01, orig_v_map[v1], e12, fc, zone=zone, uvs=[uv01, uv1, uv12, uvc], is_skin=is_skin_q)
        out.add_quad(fc, e12, orig_v_map[v2], e23, zone=zone, uvs=[uvc, uv12, uv2, uv23], is_skin=is_skin_q)
        out.add_quad(e30, fc, e23, orig_v_map[v3], zone=zone, uvs=[uv30, uvc, uv23, uv3], is_skin=is_skin_q)

    return out


def compute_head_center_y(rest: SkeletonRestPose) -> float:
    """Computes canonical Y-UP head center matching anatomical cervical proportions."""
    vis_neck = max(0.044 * rest.scale_factor, 0.064 * rest.head_h)
    chin_y = rest.torso_h * 0.485 + vis_neck
    return chin_y + rest.head_h * 0.50


def _compute_hand_width_wp(larm_len: float, arm_r_ref: float, hand_scale: float = 1.0) -> float:
    """Computes single rendered palm-width anchor W_p locked to wrist width and forearm length."""
    w_wrist_ren = (float(arm_r_ref) * 0.420) * 2.0 * 0.902
    return float((0.65 * (1.68 * w_wrist_ren) + 0.35 * (0.382 * float(larm_len))) * float(hand_scale))


def _compute_hand_ref_radius(rest: "SkeletonRestPose", raw_arm_r: float) -> float:
    """Computes single arm-locked rendered palm-width anchor W_p from wrist thickness & forearm length."""
    ll_raw = float(rest.larm_len_raw) if float(rest.larm_len_raw) > 0.0 else float(rest.larm_len)
    h_sc = float(getattr(rest, "hand_scale", 1.0))
    return _compute_hand_width_wp(ll_raw, float(raw_arm_r), hand_scale=h_sc)


def _resolve_3d_arm_muscle(config: Any) -> float:
    """Returns archetype-calibrated [0.40..1.20] anatomical arm muscle definition."""
    if config is None:
        return 0.88
    cid = getattr(config, "character_id", "")
    btype = getattr(config, "body_type", BodyType.AVERAGE)
    arm_mul = float(getattr(config, "arm_thickness", 1.0))
    if cid == "child" or btype == BodyType.CHILD:
        base = 0.20
    elif cid == "athlete" or btype == BodyType.STOCKY:
        base = 0.56
    elif cid == "woman_leader" or btype == BodyType.SLIM:
        base = 0.30
    elif btype == BodyType.TALL:
        base = 0.38
    else:
        base = 0.42
    res = max(0.18, min(0.70, base * (0.75 + 0.25 * arm_mul)))
    musc = max(0.0, min(1.0, float(getattr(config, "muscle_definition", 0.0))))
    if musc > 1e-5:
        res = res + (0.78 - res) * musc
    return res


def compute_torso_depth_base(
    tw_2d: float,
    sh_x_2d: float,
    th: float,
    config: Optional[Any] = None,
) -> float:
    """Computes unified anatomical sagittal torso depth (`td_base`) shared across body, garment, legs, and head."""
    body_type = getattr(config, "body_type", None) if config is not None else None
    cid = str(getattr(config, "character_id", "") or "").lower() if config is not None else ""
    bt_val = str(getattr(body_type, "value", body_type or "")).lower()
    is_child = (body_type == BodyType.CHILD) or (cid == "child") or (bt_val == "child")
    is_slim = (body_type == BodyType.SLIM and cid != "punk") or (bt_val == "slim" and cid != "punk")
    is_ath = (cid == "athlete") or (bt_val in ("stocky", "athletic", "muscular"))
    ratio = 0.47 if is_child else (0.48 if is_slim else (0.52 if is_ath else 0.50))
    return max(min(float(tw_2d) * ratio, float(sh_x_2d) * 1.15, float(th) * 0.46), float(th) * 0.31)


def compute_neck_z_center(tw_2d: float, config: Optional[Any] = None) -> float:
    """Returns anatomically plumb-aligned cervical C1 Z-center relative to the thoracic spine."""
    del config
    return float(tw_2d) * 0.022


def compute_foot_dimensions(
    leg_r: float,
    leg_h: float,
    is_dress: bool = False,
    is_female: bool = False,
) -> Tuple[float, float, float, float]:
    """Returns unified `(ankle_h, toe_z, ball_z, heel_z)` (~14.5-16.2% stature, 25/75 heel-toe split)."""
    lr = float(leg_r)
    lh = max(lr * 4.0, float(leg_h))
    ankle_h = lr * (0.95 if is_female else 0.94)
    if is_female and not is_dress:
        # Phase 140: Realistic female bare-foot 20/80 malleolar split (compact calcaneus heel ~26% ankle depth past Achilles!)
        toe_z = max(lr * 2.44, lh * 0.228)
        heel_z = -max(lr * 0.72, lh * 0.062)
    else:
        toe_z = max(lr * (2.55 if is_dress else 2.40), lh * (0.268 if is_dress else 0.252))
        heel_z = -max(lr * (0.88 if is_dress else 0.86), lh * (0.092 if is_dress else 0.090))
    ball_z = toe_z * 0.58
    return ankle_h, toe_z, ball_z, heel_z


def _compute_rest_skeleton(sf: float, config: Any, a_pose_deg: float = 42.0) -> SkeletonRestPose:
    """Computes anatomical Y-UP rest bone anchors matching `PuppetCharacter` dimensions."""
    bp = config.get_body_params() if hasattr(config, "get_body_params") else {
        "torso_w": 1.0, "torso_h": 1.0, "head_scale": 1.0, "arm_len": 1.0, "leg_len": 1.0, "limb_thick": 1.0,
    }
    tw = 0.62 * sf * float(bp.get("torso_w", 1.0))
    th = 0.76 * sf * float(bp.get("torso_h", 1.0))
    hw = 0.60 * sf * float(bp.get("head_scale", 1.0)) * float(getattr(config, "face_width", 1.0))
    hh = 0.67 * sf * float(bp.get("head_scale", 1.0)) * float(getattr(config, "face_height", 1.0))

    limb_thick = 0.172 * sf * float(getattr(config, "limb_thickness", 1.0)) * float(bp.get("limb_thick", 1.0))
    is_child = getattr(config, "character_id", "") == "child" or getattr(config, "body_type", BodyType.AVERAGE) == BodyType.CHILD
    is_fem = (resolve_body_sex(config) == "female") and (not is_child)
    if is_fem:
        # Phase 135: Pixar adult female vertical proportion canon (trimmer torso, longer legs -> hip at ~50% stature!)
        th *= 0.885
    arm_mul = float(getattr(config, "arm_thickness", 1.0))
    leg_mul = float(getattr(config, "leg_thickness", 1.0))
    if is_child and arm_mul == 1.0:
        arm_mul = 0.84
    if is_child and leg_mul == 1.0:
        leg_mul = 0.80
    arm_r = limb_thick * (0.90 if is_fem else 1.02) * arm_mul * 0.5
    leg_r = limb_thick * (1.09 if is_fem else 1.14) * leg_mul * 0.5

    # Phase 117 / Phase 135: Anatomical arm & leg segment lengths (graceful female arm reach & longer female legs)
    uarm_len = (0.332 if is_fem else 0.365) * sf * float(bp.get("arm_len", 1.0))
    larm_len_raw = (0.302 if is_fem else 0.335) * sf * float(bp.get("arm_len", 1.0))
    # Phase 137: Keep female hand scale expressive (~9.4% stature) despite sleeker female wrist & forearm!
    hand_scale_eff = 1.105 if is_fem else 1.0
    # Shift wrist boundary cleanly into proximal thumb heel (+delta_wri on forearm, -delta_wri on palm) keeping reach unchanged
    W_p_raw = _compute_hand_width_wp(larm_len_raw, arm_r * 1.03, hand_scale=hand_scale_eff)
    palm_len_raw = 0.980 * W_p_raw
    delta_wri = 0.16 * palm_len_raw
    larm_len = larm_len_raw + delta_wri
    palm_len = palm_len_raw - delta_wri
    uleg_len = (0.562 if is_fem else 0.500) * sf * float(bp.get("leg_len", 1.0))
    lleg_len = (0.548 if is_fem else 0.480) * sf * float(bp.get("leg_len", 1.0))

    bone_heads = np.zeros((NUM_BONES, 3), dtype=np.float32)
    bone_dirs = np.zeros((NUM_BONES, 3), dtype=np.float32)

    # Spine chain in Y-UP (torso center at (0, 0, 0))
    pelvis_y = -th * 0.40
    waist_y = -th * 0.10
    chest_y = th * 0.14
    neck_y = th * 0.515
    neck_l_mul = max(0.75, min(1.35, float(getattr(config, "neck_length", 1.0))))
    vis_neck = max(0.044 * sf, 0.064 * hh) * neck_l_mul
    chin_y = th * 0.485 + vis_neck
    head_y = chin_y + hh * 0.12

    bone_heads[BONE_INDEX["pelvis"]] = (0.0, pelvis_y, 0.0)
    bone_dirs[BONE_INDEX["pelvis"]] = (0.0, 1.0, 0.0)
    bone_heads[BONE_INDEX["spine_lower"]] = (0.0, waist_y, 0.0)
    bone_dirs[BONE_INDEX["spine_lower"]] = (0.0, 1.0, 0.0)
    bone_heads[BONE_INDEX["spine_chest"]] = (0.0, chest_y, 0.0)
    bone_dirs[BONE_INDEX["spine_chest"]] = (0.0, 1.0, 0.0)
    bone_heads[BONE_INDEX["neck"]] = (0.0, neck_y, -hw * 0.06)
    bone_dirs[BONE_INDEX["neck"]] = (0.0, 1.0, 0.0)
    bone_heads[BONE_INDEX["head"]] = (0.0, head_y, -hw * 0.07)
    bone_dirs[BONE_INDEX["head"]] = (0.0, 1.0, 0.0)

    # Clavicle + Arm chains in high balanced A-pose (16 deg below horizontal minimizes swing distortion in both 0..170 deg!)
    sh_x = tw * 0.48
    sh_y = th * 0.34
    clav_x = tw * 0.14
    clav_y = th * 0.38
    a_rad = math.radians(a_pose_deg)
    ca, sa = math.cos(a_rad), math.sin(a_rad)

    for is_l, c_k, u_k, l_k, h_k in (
        (True, "clavicle_L", "upper_arm_L", "lower_arm_L", "hand_L"),
        (False, "clavicle_R", "upper_arm_R", "lower_arm_R", "hand_R"),
    ):
        sx = -1.0 if is_l else 1.0  # Rig L = screen-left (-X), Rig R = screen-right (+X)
        sh_p = np.array([sx * sh_x, sh_y, 0.0], dtype=np.float32)
        clav_p = np.array([sx * clav_x, clav_y, 0.0], dtype=np.float32)
        c_dir = sh_p - clav_p
        c_dir /= max(1e-5, float(np.linalg.norm(c_dir)))

        arm_dir = np.array([sx * ca, -sa, 0.0], dtype=np.float32)
        elb_p = sh_p + arm_dir * uarm_len
        wri_p = elb_p + arm_dir * larm_len

        u_tw_k = "upper_arm_twist_L" if is_l else "upper_arm_twist_R"
        tw_k = "forearm_twist_L" if is_l else "forearm_twist_R"
        ul_cup_k = "metacarpal_ulnar_L" if is_l else "metacarpal_ulnar_R"
        bone_heads[BONE_INDEX[c_k]] = clav_p
        bone_dirs[BONE_INDEX[c_k]] = c_dir
        bone_heads[BONE_INDEX[u_k]] = sh_p
        bone_dirs[BONE_INDEX[u_k]] = arm_dir
        bone_heads[BONE_INDEX[u_tw_k]] = sh_p + arm_dir * (0.50 * uarm_len)
        bone_dirs[BONE_INDEX[u_tw_k]] = arm_dir
        bone_heads[BONE_INDEX[l_k]] = elb_p
        bone_dirs[BONE_INDEX[l_k]] = arm_dir
        bone_heads[BONE_INDEX[tw_k]] = elb_p
        bone_dirs[BONE_INDEX[tw_k]] = arm_dir
        bone_heads[BONE_INDEX[h_k]] = wri_p
        bone_dirs[BONE_INDEX[h_k]] = arm_dir

        W_p = W_p_raw
        palm_w_r = 0.540 * W_p
        palm_t_r = 0.205 * W_p
        palm_tip = wri_p + arm_dir * palm_len
        # Phase 141: Pixar Mid-Pronated Bind Pose (radial thumb side `up_n = +Z`, palmar normal `fwd_n = -up_arm`)
        _, _uh_d, _fh_d = _hand_ring_frame(arm_dir.astype(np.float64), is_l)
        up_n = _uh_d.astype(np.float32)
        fwd_n = _fh_d.astype(np.float32)
        bone_heads[BONE_INDEX[ul_cup_k]] = wri_p + arm_dir * (palm_len * 0.08) - up_n * (palm_w_r * 0.02)
        bone_dirs[BONE_INDEX[ul_cup_k]] = arm_dir

        # 3-bone Thumb (CMC -> MCP -> IP) + 3-bone Fingers (MCP -> PIP -> DIP with 0.46:0.31:0.23 ratios)
        t_cmc_k = "thumb_cmc_L" if is_l else "thumb_cmc_R"
        t_key, i_key, m_key, r_key, p_key = (
            ("thumb_L", "index_L", "middle_L", "ring_L", "pinky_L") if is_l else ("thumb_R", "index_R", "middle_R", "ring_R", "pinky_R")
        )
        t_pip_keys = (
            ("index_pip_L", "middle_pip_L", "ring_pip_L", "pinky_pip_L")
            if is_l else ("index_pip_R", "middle_pip_R", "ring_pip_R", "pinky_pip_R")
        )
        c_ax, c_up, c_fw = _THUMB_REST_DIR_COEFFS
        t_dir = arm_dir * c_ax + up_n * c_up + fwd_n * c_fw
        t_dir /= max(1e-5, float(np.linalg.norm(t_dir)))
        th_len_r = 0.78 * W_p
        th_rad_r = 0.142 * W_p
        tf0 = fwd_n - t_dir * float(np.dot(fwd_n, t_dir))
        tf0 /= max(1e-6, float(np.linalg.norm(tf0)))
        tu0 = -up_n + t_dir * float(np.dot(up_n, t_dir))
        tu0 /= max(1e-6, float(np.linalg.norm(tu0)))
        cant_r = math.radians(_THUMB_REST_CANT_DEG)
        t_fwd_r = tf0 * math.cos(cant_r) + tu0 * math.sin(cant_r)
        t_fwd_r /= max(1e-6, float(np.linalg.norm(t_fwd_r)))
        t_cmc_pos = wri_p + arm_dir * (palm_len * 0.03) + up_n * (palm_w_r * 0.42) + fwd_n * (palm_t_r * 0.34)
        th_base_est = wri_p + arm_dir * (palm_len * 0.14) + up_n * (palm_w_r * 0.78) + fwd_n * (palm_t_r * 0.28)
        t_mcp_pos = th_base_est + t_dir * (0.04 * th_len_r) + t_fwd_r * (0.20 * th_rad_r)
        t_ip_pos = th_base_est + t_dir * (0.52 * th_len_r) + t_fwd_r * (0.20 * th_rad_r)
        cmc_axis = t_mcp_pos - t_cmc_pos
        cmc_axis /= max(1e-6, float(np.linalg.norm(cmc_axis)))
        bone_heads[BONE_INDEX[t_cmc_k]] = t_cmc_pos
        bone_dirs[BONE_INDEX[t_cmc_k]] = cmc_axis
        bone_heads[BONE_INDEX[t_key]] = t_mcp_pos
        bone_dirs[BONE_INDEX[t_key]] = t_dir
        rest_f_specs = (
            (i_key, t_pip_keys[0], "index_tip_L" if is_l else "index_tip_R", 0.758, 0.03, 0.95 * W_p, 0.224),
            (m_key, t_pip_keys[1], "middle_tip_L" if is_l else "middle_tip_R", 0.223, 0.06, 1.04 * W_p, 0.232),
            (r_key, t_pip_keys[2], "ring_tip_L" if is_l else "ring_tip_R", -0.308, -0.015, 0.985 * W_p, 0.220),
            (p_key, t_pip_keys[3], "pinky_tip_L" if is_l else "pinky_tip_R", -0.794, -0.105, 0.835 * W_p, 0.192),
        )
        t_tip_k = "thumb_tip_L" if is_l else "thumb_tip_R"
        bone_heads[BONE_INDEX[t_tip_k]] = t_ip_pos
        bone_dirs[BONE_INDEX[t_tip_k]] = t_dir
        z_piv = fwd_n
        for d_key, d_pip_k, d_tip_k, uc_f, ax_off, f_len, r_u_f in rest_f_specs:
            r_z_piv = 1.04 * r_u_f * palm_w_r
            mcp_p = palm_tip + arm_dir * (palm_len_raw * ax_off) + up_n * (uc_f * palm_w_r)
            bone_heads[BONE_INDEX[d_key]] = mcp_p + z_piv * (0.14 * r_z_piv)
            bone_dirs[BONE_INDEX[d_key]] = arm_dir
            bone_heads[BONE_INDEX[d_pip_k]] = mcp_p + arm_dir * (f_len * 0.46) + z_piv * (0.14 * r_z_piv)
            bone_dirs[BONE_INDEX[d_pip_k]] = arm_dir
            bone_heads[BONE_INDEX[d_tip_k]] = mcp_p + arm_dir * (f_len * 0.77) + z_piv * (0.12 * r_z_piv)
            bone_dirs[BONE_INDEX[d_tip_k]] = arm_dir

    # Hip + Leg + Toe + Floor Root chains straight down in -Y
    # Exact shoulder-matched hip spacing (identical to `legs.py:build_connected_legs`) so body & legs
    # share bit-identical rest pelvis/hip/knee/ankle/toe/root bone coordinates for unified 60-bone DQS!
    tw_2d_r = 0.58 * float(sf) * float(bp.get("torso_w", 1.0))
    _, _, sh_x_2d_r, _, _, _, _, _ = _get_shoulder_specs(tw_2d_r, th, 0.0, config)
    td_base_r = compute_torso_depth_base(tw_2d_r, sh_x_2d_r, th, config)
    _, _, _, hw_hem_r, hem_turn_r, _, _, _, _, _, _, _ = _compute_torso_profile_envelope(
        config, sh_x_2d_r, td_base_r, cc_t=1.055,
    )
    hip_x = (hw_hem_r * hem_turn_r * 0.945) * (0.502 if is_child else (0.440 if is_fem else 0.495))
    hip_y = -th * 0.44
    ap_y_est = hip_y - uleg_len - lleg_len
    shirt_s_r = getattr(config, "shirt_style", ShirtStyle.T_SHIRT) if config is not None else ShirtStyle.T_SHIRT
    is_dress_r = shirt_s_r in (ShirtStyle.SUIT, ShirtStyle.DRESS_SHIRT)
    leg_h_est = max(leg_r * 4.0, uleg_len + lleg_len)
    ankle_h_est, toe_z_est, ball_z_est, _ = compute_foot_dimensions(
        leg_r, leg_h_est, is_dress=is_dress_r, is_female=is_fem,
    )
    sole_y_est = ap_y_est - ankle_h_est

    bone_heads[BONE_INDEX["root"]] = (0.0, sole_y_est, 0.0)
    bone_dirs[BONE_INDEX["root"]] = (0.0, 1.0, 0.0)
    for is_l, t_k, tw_k, s_k, f_k, toe_k in (
        (True, "thigh_L", "thigh_twist_L", "shin_L", "foot_L", "toe_L"),
        (False, "thigh_R", "thigh_twist_R", "shin_R", "foot_R", "toe_R"),
    ):
        sx = -1.0 if is_l else 1.0
        hp = np.array([sx * hip_x, hip_y, 0.0], dtype=np.float32)
        kp = hp + np.array([0.0, -uleg_len, 0.0], dtype=np.float32)
        ap = kp + np.array([0.0, -lleg_len, 0.0], dtype=np.float32)
        bone_heads[BONE_INDEX[t_k]] = hp
        bone_dirs[BONE_INDEX[t_k]] = (0.0, -1.0, 0.0)
        bone_heads[BONE_INDEX[tw_k]] = 0.5 * (hp + kp)
        bone_dirs[BONE_INDEX[tw_k]] = (0.0, -1.0, 0.0)
        bone_heads[BONE_INDEX[s_k]] = kp
        bone_dirs[BONE_INDEX[s_k]] = (0.0, -1.0, 0.0)
        bone_heads[BONE_INDEX[f_k]] = ap
        bone_dirs[BONE_INDEX[f_k]] = (0.0, 0.0, 1.0)
        bone_heads[BONE_INDEX[toe_k]] = np.array([sx * hip_x, sole_y_est + leg_r * 0.18, ball_z_est], dtype=np.float32)
        bone_dirs[BONE_INDEX[toe_k]] = (0.0, 0.0, 1.0)

    rest_out = SkeletonRestPose(
        scale_factor=sf, torso_w=tw, torso_h=th, head_w=hw, head_h=hh,
        uarm_len=uarm_len, larm_len=larm_len, uleg_len=uleg_len, lleg_len=lleg_len,
        arm_r=arm_r, leg_r=leg_r, a_pose_deg=a_pose_deg,
        bone_heads=bone_heads, bone_dirs=bone_dirs,
        larm_len_raw=larm_len_raw,
        hand_scale=hand_scale_eff,
    )
    sync_auxiliary_rest_bones(rest_out)
    return rest_out


def sync_auxiliary_rest_bones(rest: SkeletonRestPose) -> None:
    """
    Phase 101: Synchronizes rest pivot positions & directions of all 28 auxiliary deformation bones
    (spline spine/neck, 3-segment limb twist ramps, half-angle helper joints) from primary joints.
    """
    bh = rest.bone_heads
    bd = rest.bone_dirs
    ar = float(rest.arm_r)
    lr = float(rest.leg_r)

    # 1. Spline Spine & Cervical Neck stations
    p_pel = bh[BONE_INDEX["pelvis"]]
    p_sl = bh[BONE_INDEX["spine_lower"]]
    p_sc = bh[BONE_INDEX["spine_chest"]]
    p_nk = bh[BONE_INDEX["neck"]]
    p_hd = bh[BONE_INDEX["head"]]

    bh[BONE_INDEX["spine_lumbar_low"]] = (0.50 * p_pel + 0.50 * p_sl).astype(np.float32)
    bd[BONE_INDEX["spine_lumbar_low"]] = np.array([0.0, 1.0, 0.0], dtype=np.float32)
    bh[BONE_INDEX["spine_thoracic_mid"]] = (0.50 * p_sl + 0.50 * p_sc).astype(np.float32)
    bd[BONE_INDEX["spine_thoracic_mid"]] = np.array([0.0, 1.0, 0.0], dtype=np.float32)
    # Phase 107A: Place `neck_lower` at the true C7 cervicothoracic base (~86% up chest->neck),
    # NOT mid-sternum (38%), eliminating the 18u sternum lever arm that accordioned the neck on 60 deg yaw!
    bh[BONE_INDEX["neck_lower"]] = (0.14 * p_sc + 0.86 * p_nk).astype(np.float32)
    bd[BONE_INDEX["neck_lower"]] = np.array([0.0, 1.0, 0.0], dtype=np.float32)
    bh[BONE_INDEX["neck_upper"]] = (0.48 * p_nk + 0.52 * p_hd).astype(np.float32)
    bd[BONE_INDEX["neck_upper"]] = np.array([0.0, 1.0, 0.0], dtype=np.float32)

    # 2. Arms: 3-segment upper-arm & forearm twist ramps + deltoid/pec/elbow helpers
    for is_l, sfx in ((True, "L"), (False, "R")):
        sx = -1.0 if is_l else 1.0
        p_cl = bh[BONE_INDEX[f"clavicle_{sfx}"]]
        p_ua = bh[BONE_INDEX[f"upper_arm_{sfx}"]]
        p_la = bh[BONE_INDEX[f"lower_arm_{sfx}"]]
        p_hd_a = bh[BONE_INDEX[f"hand_{sfx}"]]
        ax_u = p_la - p_ua
        lu = max(1e-5, float(np.linalg.norm(ax_u)))
        ax_u = (ax_u / lu).astype(np.float32)
        ax_f = p_hd_a - p_la
        lf = max(1e-5, float(np.linalg.norm(ax_f)))
        ax_f = (ax_f / lf).astype(np.float32)

        bh[BONE_INDEX[f"upper_arm_twist_prox_{sfx}"]] = (p_ua + ax_u * (0.20 * lu)).astype(np.float32)
        bd[BONE_INDEX[f"upper_arm_twist_prox_{sfx}"]] = ax_u
        bh[BONE_INDEX[f"upper_arm_twist_{sfx}"]] = (p_ua + ax_u * (0.50 * lu)).astype(np.float32)
        bd[BONE_INDEX[f"upper_arm_twist_{sfx}"]] = ax_u
        bh[BONE_INDEX[f"upper_arm_twist_dist_{sfx}"]] = (p_ua + ax_u * (0.80 * lu)).astype(np.float32)
        bd[BONE_INDEX[f"upper_arm_twist_dist_{sfx}"]] = ax_u

        bh[BONE_INDEX[f"forearm_twist_prox_{sfx}"]] = (p_la + ax_f * (0.20 * lf)).astype(np.float32)
        bd[BONE_INDEX[f"forearm_twist_prox_{sfx}"]] = ax_f
        bh[BONE_INDEX[f"forearm_twist_dist_{sfx}"]] = (p_la + ax_f * (0.80 * lf)).astype(np.float32)
        bd[BONE_INDEX[f"forearm_twist_dist_{sfx}"]] = ax_f

        up_a = np.array([-sx * float(ax_u[1]), sx * float(ax_u[0]), 0.0], dtype=np.float32)
        up_n = float(np.linalg.norm(up_a))
        up_a = (up_a / up_n) if up_n > 1e-5 else np.array([0.0, 1.0, 0.0], dtype=np.float32)
        if up_a[1] < 0.0:
            up_a = -up_a
        bh[BONE_INDEX[f"deltoid_helper_{sfx}"]] = (p_ua + up_a * (0.45 * ar) + ax_u * (0.12 * lu)).astype(np.float32)
        bd[BONE_INDEX[f"deltoid_helper_{sfx}"]] = ax_u
        bh[BONE_INDEX[f"pec_helper_{sfx}"]] = (
            0.48 * p_cl + 0.52 * p_ua + np.array([0.0, -0.42 * ar, 0.78 * ar], dtype=np.float32)
        ).astype(np.float32)
        bd[BONE_INDEX[f"pec_helper_{sfx}"]] = ax_u
        bh[BONE_INDEX[f"elbow_helper_{sfx}"]] = (p_la + np.array([0.0, 0.0, -0.58 * ar], dtype=np.float32)).astype(np.float32)
        bd[BONE_INDEX[f"elbow_helper_{sfx}"]] = ax_u

    # 3. Legs: 3-segment thigh twist ramp + glute/hip-flesh/knee helpers
    for is_l, sfx in ((True, "L"), (False, "R")):
        sx = -1.0 if is_l else 1.0
        p_th = bh[BONE_INDEX[f"thigh_{sfx}"]]
        p_sh = bh[BONE_INDEX[f"shin_{sfx}"]]
        ax_t = p_sh - p_th
        lt = max(1e-5, float(np.linalg.norm(ax_t)))
        ax_t = (ax_t / lt).astype(np.float32)

        bh[BONE_INDEX[f"thigh_twist_prox_{sfx}"]] = (p_th + ax_t * (0.20 * lt)).astype(np.float32)
        bd[BONE_INDEX[f"thigh_twist_prox_{sfx}"]] = ax_t
        bh[BONE_INDEX[f"thigh_twist_{sfx}"]] = (p_th + ax_t * (0.50 * lt)).astype(np.float32)
        bd[BONE_INDEX[f"thigh_twist_{sfx}"]] = ax_t
        bh[BONE_INDEX[f"thigh_twist_dist_{sfx}"]] = (p_th + ax_t * (0.80 * lt)).astype(np.float32)
        bd[BONE_INDEX[f"thigh_twist_dist_{sfx}"]] = ax_t

        bh[BONE_INDEX[f"glute_helper_{sfx}"]] = (
            p_th + np.array([sx * 0.12 * lr, -0.20 * lr, -0.82 * lr], dtype=np.float32)
        ).astype(np.float32)
        bd[BONE_INDEX[f"glute_helper_{sfx}"]] = ax_t
        bh[BONE_INDEX[f"hip_flesh_helper_{sfx}"]] = (
            p_th + np.array([sx * 0.52 * lr, 0.15 * lr, 0.45 * lr], dtype=np.float32)
        ).astype(np.float32)
        bd[BONE_INDEX[f"hip_flesh_helper_{sfx}"]] = ax_t
        bh[BONE_INDEX[f"knee_helper_{sfx}"]] = (
            p_sh + np.array([0.0, 0.05 * lr, 0.62 * lr], dtype=np.float32)
        ).astype(np.float32)
        bd[BONE_INDEX[f"knee_helper_{sfx}"]] = ax_t


def _torso_ring_coords(
    y: float, hw_x: float, td_front: float, td_back: float, pec: float = 0.0, shoulder_bulge: float = 0.0,
) -> List[Tuple[float, float, float]]:
    """Returns 12-vertex CCW ring (0..11) for one torso cross-section in Y-UP space."""
    x2 = hw_x * 0.88
    x1 = hw_x * 0.44
    x_side = hw_x * (1.0 + shoulder_bulge)
    zf0 = td_front * (0.98 + pec * 0.08)
    zf1 = td_front * (1.0 + pec * 0.14)
    zf2 = td_front * 0.72
    zb0 = td_back * 0.96
    zb1 = td_back * 1.00
    zb2 = td_back * 0.72
    return [
        (-x2, y, zf2),     # 0 Front-Right corner
        (-x1, y, zf1),     # 1 Front-Mid-Right
        (0.0, y, zf0),     # 2 Front-Center
        (x1, y, zf1),      # 3 Front-Mid-Left
        (x2, y, zf2),      # 4 Front-Left corner
        (x_side, y, 0.0),  # 5 Left-Side Mid
        (x2, y, -zb2),     # 6 Back-Left corner
        (x1, y, -zb1),     # 7 Back-Mid-Left
        (0.0, y, -zb0),    # 8 Back-Center
        (-x1, y, -zb1),    # 9 Back-Mid-Right
        (-x2, y, -zb2),    # 10 Back-Right corner
        (-x_side, y, 0.0), # 11 Right-Side Mid
    ]


def _torso_weights_at_y(y_norm: float) -> Dict[int, float]:
    """Phase 101: 5-station C2 spline spine blending weights across torso height `y_norm` in [0..1]."""
    u = max(0.0, min(1.0, float(y_norm)))
    # 5 monotonic spine stations: pelvis (0.04), spine_lumbar_low (0.22), spine_lower (0.42),
    # spine_thoracic_mid (0.62), spine_chest (0.82) with C2 quintic partition-of-unity transitions
    def _qstep(x0: float, x1: float) -> float:
        t = max(0.0, min(1.0, (u - x0) / max(1e-5, x1 - x0)))
        return t * t * t * (10.0 + t * (-15.0 + 6.0 * t))

    s1 = _qstep(0.02, 0.28)
    s2 = _qstep(0.18, 0.48)
    s3 = _qstep(0.36, 0.66)
    s4 = _qstep(0.54, 0.84)
    raw = (
        (BONE_INDEX["pelvis"], max(0.0, 1.0 - s1)),
        (BONE_INDEX["spine_lumbar_low"], max(0.0, s1 - s2)),
        (BONE_INDEX["spine_lower"], max(0.0, s2 - s3)),
        (BONE_INDEX["spine_thoracic_mid"], max(0.0, s3 - s4)),
        (BONE_INDEX["spine_chest"], max(0.0, s4)),
    )
    out = {bid: w for bid, w in raw if w > 1e-6}
    tot = sum(out.values())
    if tot <= 1e-8:
        return {BONE_INDEX["pelvis"]: 1.0}
    return {bid: w / tot for bid, w in out.items()}


def _arm_ring_frame(dir_v: np.ndarray, is_left: bool) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Builds `(axis, in_plane_up, fwd_z)` orthonormal frame for an 8-gon arm tube."""
    ax = dir_v / max(1e-6, float(np.linalg.norm(dir_v)))
    fwd = np.array([0.0, 0.0, 1.0], dtype=np.float64)
    # Rig L is on -X (screen left), Rig R is on +X (screen right); cross keeps up_v pointing +Y
    sx = -1.0 if is_left else 1.0
    up_v = np.cross(fwd, ax) * sx
    if float(np.linalg.norm(up_v)) < 1e-6:
        up_v = np.array([0.0, 1.0, 0.0], dtype=np.float64)
    else:
        up_v /= float(np.linalg.norm(up_v))
    return ax, up_v, fwd


def _forearm_pronation_frame(
    dir_v: np.ndarray,
    is_left: bool,
    pron_frac: float = 1.0,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Phase 141 Pixar Mid-Pronated Bind-Pose Frame (`pron_frac in [0, 1]`):
      - `0.0`: supinated elbow frame (`up_v` up-outward in XY, `fwd = +Z`).
      - `1.0`: neutral mid-pronated wrist/hand frame (`up_h = +Z` thumb forward, `fwd_h = -up_v` palm inward/downward).
    Exact proper rigid rotation around `ax` (`det = +1`, zero quad winding flips!).
    """
    ax, up_v, fwd = _arm_ring_frame(dir_v, is_left)
    p = max(0.0, min(1.0, float(pron_frac)))
    if p <= 1e-6:
        return ax, up_v, fwd
    th = p * (0.5 * math.pi)
    ct, st = math.cos(th), math.sin(th)
    up_p = up_v * ct + fwd * st
    fwd_p = fwd * ct - up_v * st
    return ax, up_p, fwd_p


def _hand_ring_frame(dir_v: np.ndarray, is_left: bool) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Returns mid-pronated rest hand basis `(ax, radial_up=+Z, palmar_fwd=-up_v)`."""
    return _forearm_pronation_frame(dir_v, is_left, 1.0)


def _bridge_edge_1_to_3(
    builder: _QuadCageBuilder,
    a: int, b: int,
    c0: int, c1: int, c2: int, c3: int,
    m1: int, m2: int,
    zone: str,
    uv_fn: Any = None,
    is_skin: bool = False,
    force_palmar: Optional[bool] = None,
) -> None:
    """All-quad `1->3` manifold split replacing `(a, b, c3, c0)` with `(a->b)` bridging `(c0->c1->c2->c3)`."""
    def _uvs(v0: int, v1: int, v2: int, v3: int) -> Any:
        if uv_fn is None:
            return None
        if force_palmar is None:
            pts_q = [np.asarray(builder.verts[vi], dtype=np.float64) for vi in (v0, v1, v2, v3)]
            z_avg = sum(float(p[2]) for p in pts_q) * 0.25
            is_palm = z_avg >= 0.0
        else:
            is_palm = force_palmar
        try:
            return [uv_fn(v0, is_palm), uv_fn(v1, is_palm), uv_fn(v2, is_palm), uv_fn(v3, is_palm)]
        except TypeError:
            return [uv_fn(v0), uv_fn(v1), uv_fn(v2), uv_fn(v3)]

    builder.add_quad(a, m1, c1, c0, zone=zone, uvs=_uvs(a, m1, c1, c0), is_skin=is_skin)
    builder.add_quad(a, b, m2, m1, zone=zone, uvs=_uvs(a, b, m2, m1), is_skin=is_skin)
    builder.add_quad(m1, m2, c2, c1, zone=zone, uvs=_uvs(m1, m2, c2, c1), is_skin=is_skin)
    builder.add_quad(m2, b, c3, c2, zone=zone, uvs=_uvs(m2, b, c3, c2), is_skin=is_skin)


def _bridge_ring_8_to_10(
    builder: _QuadCageBuilder,
    p: Sequence[int],
    b: Sequence[int],
    w_mid_fn: Any,
    zone: str,
    uv_fn: Any = None,
    is_skin: bool = False,
) -> None:
    """All-quad symmetric `8 -> 10` ring transition expanding dorsal (`2->3`) & palmar (`2->3`) across radial flank."""
    def _uvs(v0: int, v1: int, v2: int, v3: int) -> Any:
        if uv_fn is None:
            return None
        pts_q = [np.asarray(builder.verts[vi], dtype=np.float64) for vi in (v0, v1, v2, v3)]
        z_avg = sum(float(p[2]) for p in pts_q) * 0.25
        is_palm = z_avg >= 0.0
        try:
            return [uv_fn(v0, is_palm), uv_fn(v1, is_palm), uv_fn(v2, is_palm), uv_fn(v3, is_palm)]
        except TypeError:
            return [uv_fn(v0), uv_fn(v1), uv_fn(v2), uv_fn(v3)]

    def _q(v0: int, v1: int, v2: int, v3: int) -> None:
        ep0 = np.asarray(builder.verts[v0], dtype=np.float64)
        ep1 = np.asarray(builder.verts[v1], dtype=np.float64)
        ep2 = np.asarray(builder.verts[v2], dtype=np.float64)
        ep3 = np.asarray(builder.verts[v3], dtype=np.float64)
        ed_ac = float(np.dot(np.cross(ep1 - ep0, ep2 - ep0), np.cross(ep2 - ep0, ep3 - ep0)))
        if ed_ac < 0.0:
            ed_bd = float(np.dot(np.cross(ep2 - ep1, ep3 - ep1), np.cross(ep3 - ep1, ep0 - ep1)))
            if ed_bd > ed_ac:
                v0, v1, v2, v3 = v1, v2, v3, v0
        builder.add_quad(v0, v1, v2, v3, zone=zone, uvs=_uvs(v0, v1, v2, v3), is_skin=is_skin)

    vp = [np.asarray(builder.verts[v], dtype=np.float64) for v in p]
    vb = [np.asarray(builder.verts[v], dtype=np.float64) for v in b]
    c_mid = 0.50 * (np.mean(vp, axis=0) + np.mean(vb, axis=0))

    def _radial_push(pos: np.ndarray, scale: float) -> np.ndarray:
        return c_mid + (pos - c_mid) * scale

    w_bridge = w_mid_fn(None) if w_mid_fn is not None else _blend_weight_dicts(
        [builder.weights[v] for v in (p[4], p[5], b[5], b[6])]
    )
    # Phase 125: Gentle Catmull-Clark extraordinary-pole outward radial compensation on `m_d`, `m_r`, `m_p`
    # prevents the 8->10 carpal bridge from dimpling inward on the radial wrist-to-thumb border!
    p_md_raw = 0.52 * (0.42 * vp[3] + 0.58 * vp[4]) + 0.48 * (0.50 * vb[4] + 0.50 * vb[5])
    p_mr_raw = 0.48 * vp[5] + 0.52 * vb[6]
    p_mp_raw = 0.52 * (0.58 * vp[6] + 0.42 * vp[7]) + 0.48 * (0.50 * vb[7] + 0.50 * vb[8])
    m_d = builder.add_vert(_radial_push(p_md_raw, 1.035), w_bridge, tether=1.0, ao=1.0)
    m_r = builder.add_vert(_radial_push(p_mr_raw, 1.055), w_bridge, tether=1.0, ao=1.0)
    m_p = builder.add_vert(_radial_push(p_mp_raw, 1.035), w_bridge, tether=1.0, ao=1.0)

    # Ulnar flank 1:1 (edges 0->1->2)
    _q(p[0], p[1], b[1], b[0])
    _q(p[1], p[2], b[2], b[1])
    # Side A (2->3->4 -> b2->b3->b4->b5) + Radial upper
    _q(p[2], p[3], b[3], b[2])
    _q(p[3], p[4], m_d, b[3])
    _q(m_d, b[5], b[4], b[3])
    _q(m_d, p[4], p[5], m_r)
    _q(m_d, m_r, b[6], b[5])
    # Radial lower + Side B (6->7->0 -> b7->b8->b9->b0)
    _q(m_r, p[5], p[6], m_p)
    _q(m_r, m_p, b[7], b[6])
    _q(m_p, b[9], b[8], b[7])
    _q(m_p, p[6], p[7], b[9])
    _q(p[7], p[0], b[0], b[9])


def _append_sculpted_3d_hand(
    builder: _QuadCageBuilder,
    prev_ring: List[int],
    wri_pos: np.ndarray,
    ax: np.ndarray,
    up_v: np.ndarray,
    fwd_z: np.ndarray,
    ar: float,
    is_l: bool,
    oct_angles: List[Tuple[float, float]],
    arm_low_zone: str,
    uv_hand_fn: Any,
    rest: SkeletonRestPose,
    hand_ar: Optional[float] = None,
    hand_entry_pos: Optional[np.ndarray] = None,
    is_skin: bool = False,
) -> Tuple[List[int], List[int]]:
    """
    Phase 127: Full Studio 8-gon Digits + Concentric-Thenar Hand Architecture.
      - Pure all-quad manifold (`0` boundary, `0` non-manifold, regular valence-4 grid caps on all 5 tips).
      - 2x2 radial palm portal (`base_ring -> th_mid_ring -> mid_ring`) with 3 concentric 8-gon thenar-mask
        rings + smooth life-line weight feathering (eliminates `179 deg` opposition folds & `30 deg` CMC hook!).
      - 10-gon -> 14-gon flat-island palm expansion into 4x 8-gon sculpted fingers (`Index..Pinky`) with
        dedicated dorsal knuckle/nail-pocket centerlines, plump palmar pads, & non-crossing U-webs.
    """
    twist_b = BONE_INDEX["forearm_twist_L" if is_l else "forearm_twist_R"]
    hand_b = BONE_INDEX["hand_L" if is_l else "hand_R"]
    ulnar_b = BONE_INDEX["metacarpal_ulnar_L" if is_l else "metacarpal_ulnar_R"]
    t_cmc_b = BONE_INDEX["thumb_cmc_L" if is_l else "thumb_cmc_R"]
    t_b = BONE_INDEX["thumb_L" if is_l else "thumb_R"]
    t_tip_b = BONE_INDEX["thumb_tip_L" if is_l else "thumb_tip_R"]
    i_b = BONE_INDEX["index_L" if is_l else "index_R"]
    m_b = BONE_INDEX["middle_L" if is_l else "middle_R"]
    r_b = BONE_INDEX["ring_L" if is_l else "ring_R"]
    p_b = BONE_INDEX["pinky_L" if is_l else "pinky_R"]
    i_pip_b = BONE_INDEX["index_pip_L" if is_l else "index_pip_R"]
    m_pip_b = BONE_INDEX["middle_pip_L" if is_l else "middle_pip_R"]
    r_pip_b = BONE_INDEX["ring_pip_L" if is_l else "ring_pip_R"]
    p_pip_b = BONE_INDEX["pinky_pip_L" if is_l else "pinky_pip_R"]
    i_tip_b = BONE_INDEX["index_tip_L" if is_l else "index_tip_R"]
    m_tip_b = BONE_INDEX["middle_tip_L" if is_l else "middle_tip_R"]
    r_tip_b = BONE_INDEX["ring_tip_L" if is_l else "ring_tip_R"]
    p_tip_b = BONE_INDEX["pinky_tip_L" if is_l else "pinky_tip_R"]

    W_p = float(hand_ar) if hand_ar is not None else _compute_hand_ref_radius(rest, float(ar))
    palm_len_raw = 0.980 * W_p
    palm_len = 0.84 * palm_len_raw
    palm_w = 0.532 * W_p
    palm_t = 0.212 * W_p
    entry_ref = wri_pos if hand_entry_pos is None else hand_entry_pos
    entry_dx = max(0.0, float(np.dot(entry_ref - wri_pos, ax)))
    palm_base_p = wri_pos + ax * max(palm_len * 0.110, entry_dx + palm_len * 0.095)
    palm_th_mid_p = wri_pos + ax * (palm_len * 0.305)
    palm_mid_p = wri_pos + ax * (palm_len * 0.500)
    palm_web_p = wri_pos + ax * (palm_len * 0.725)
    palm_end_p = wri_pos + ax * palm_len
    w_hand = {hand_b: 1.0}

    is_plus_x = (not is_l)
    if is_plus_x:
        dec_angles = [
            (-0.78, +0.72), (-1.00, 0.00), (-0.78, -0.72),
            (-0.28, -0.96), (+0.28, -0.96),
            (+0.78, -0.72), (+1.00, 0.00), (+0.78, +0.72),
            (+0.28, +0.96), (-0.28, +0.96),
        ]
        tet_angles = [
            (-0.82, +0.68), (-1.00, 0.00), (-0.82, -0.68),
            (-0.54, -0.92), (-0.18, -0.99), (+0.18, -0.99), (+0.54, -0.92),
            (+0.82, -0.68), (+1.00, 0.00), (+0.82, +0.68),
            (+0.54, +0.92), (+0.18, +0.99), (-0.18, +0.99), (-0.54, +0.92),
        ]
    else:
        dec_angles = [
            (-0.78, -0.72), (-1.00, 0.00), (-0.78, +0.72),
            (-0.28, +0.96), (+0.28, +0.96),
            (+0.78, +0.72), (+1.00, 0.00), (+0.78, -0.72),
            (+0.28, -0.96), (-0.28, -0.96),
        ]
        tet_angles = [
            (-0.82, -0.68), (-1.00, 0.00), (-0.82, +0.68),
            (-0.54, +0.92), (-0.18, +0.99), (+0.18, +0.99), (+0.54, +0.92),
            (+0.82, +0.68), (+1.00, 0.00), (+0.82, -0.68),
            (+0.54, -0.92), (+0.18, -0.99), (-0.18, -0.99), (-0.54, -0.92),
        ]

    def _add_q(v0: int, v1: int, v2: int, v3: int, force_palmar: Optional[bool] = None) -> None:
        if force_palmar is None:
            z_avg = 0.25 * sum(
                float(np.dot(np.asarray(builder.verts[vi], dtype=np.float64) - wri_pos, fwd_z))
                for vi in (v0, v1, v2, v3)
            )
            is_palm = (z_avg >= 0.0)
        else:
            is_palm = force_palmar
        try:
            uvs_q = [
                uv_hand_fn(v0, is_palm), uv_hand_fn(v1, is_palm),
                uv_hand_fn(v2, is_palm), uv_hand_fn(v3, is_palm),
            ]
        except TypeError:
            uvs_q = [uv_hand_fn(v0), uv_hand_fn(v1), uv_hand_fn(v2), uv_hand_fn(v3)]
        # Phase 151 Pass A: Choose the strictly convex diagonal cycle when a curved wrist/web quad warps -> 0 L0 bowties!
        ep0 = np.asarray(builder.verts[v0], dtype=np.float64)
        ep1 = np.asarray(builder.verts[v1], dtype=np.float64)
        ep2 = np.asarray(builder.verts[v2], dtype=np.float64)
        ep3 = np.asarray(builder.verts[v3], dtype=np.float64)
        ed_ac = float(np.dot(np.cross(ep1 - ep0, ep2 - ep0), np.cross(ep2 - ep0, ep3 - ep0)))
        if ed_ac < 0.0:
            ed_bd = float(np.dot(np.cross(ep2 - ep1, ep3 - ep1), np.cross(ep3 - ep1, ep0 - ep1)))
            if ed_bd > ed_ac:
                v0, v1, v2, v3 = v1, v2, v3, v0
                uvs_q = [uvs_q[1], uvs_q[2], uvs_q[3], uvs_q[0]]
        builder.add_quad(v0, v1, v2, v3, zone=arm_low_zone, uvs=uvs_q, is_skin=is_skin)

    def _make_palm_ring_n(
        angles_n: Sequence[Tuple[float, float]],
        rad_idxs: Tuple[int, int, int],
        c_pt: np.ndarray, s_u: float, s_z: float, w_d: Dict[int, float],
        thenar_flare: float = 0.08, thenar_cmc_blend: float = 0.0, ulnar_cup_blend: float = 0.0,
        ao_palmar: float = 0.97, dorsal_arch: float = 0.0, hollow_cup: float = 0.03,
        rad_dorsal_su: Optional[float] = None, ao_rad_web: float = 1.0,
        rad_boost: float = 1.00,
        ulnar_styloid: float = 0.0, ulnar_trim: float = 1.00,
        ax_rad_shift: float = 0.0,
        lifeline_cmc_feather: float = 0.0,
    ) -> List[int]:
        pts: List[int] = []
        r_mid_i = rad_idxs[1]
        for r_idx, (ku, kz) in enumerate(angles_n):
            palmar_bias = max(0.45, min(1.0, 0.60 + 0.56 * kz))
            is_rad_port = r_idx in rad_idxs
            is_thenar = is_rad_port or (ku > 0.25 and kz >= -0.10)
            thenar_u = (thenar_flare * palmar_bias * palm_w) if is_thenar else 0.0
            su_v = s_u
            if rad_dorsal_su is not None and ku > 0.35 and kz <= 0.15:
                w_rd = min(1.0, (ku - 0.35) / 0.55) * max(0.0, min(1.0, (0.15 - kz) / 0.35))
                su_v = s_u * (1.0 - w_rd) + float(rad_dorsal_su) * w_rd
            rad_mul = float(rad_boost) if ku > 0.25 else 1.00
            thenar_z = (
                0.34 * palm_t if (ku > 0.55 and kz > 0.20)
                else (
                    0.22 * palm_t if (ku > 0.16 and kz > 0.20)
                    else (0.12 * palm_t if (ku > 0.80 and kz >= -0.08) else (0.17 * palm_t if (ku < -0.32 and kz > 0.22) else 0.0))
                )
            )
            z_cup = -hollow_cup * palm_t * (0.35 if ku > 0.15 else 1.0) if (kz > 0.50 and abs(ku) < 0.45) else 0.0
            mc_arch_mul = (1.16 if ku > -0.05 else (0.86 if ku > -0.55 else 0.56))
            dorsal_z = -dorsal_arch * palm_t * mc_arch_mul * (1.0 if kz < -0.5 else (0.58 if kz < -0.1 else 0.0))
            styloid_z = (-ulnar_styloid * palm_t) if (ulnar_styloid > 0.0 and ku < -0.58 and kz < -0.15) else 0.0
            styloid_u = (-0.022 * ulnar_styloid * palm_w) if (ulnar_styloid > 0.0 and ku < -0.72 and kz <= 0.10) else 0.0
            uln_mul = float(ulnar_trim) if ku < -0.45 else 1.00
            ax_pull = 0.0
            if ax_rad_shift != 0.0:
                if is_rad_port:
                    slope_k = 1.02 if kz > 0.20 else (0.94 if r_idx == r_mid_i else 0.88)
                    ax_pull += float(ax_rad_shift) * slope_k
                elif ku > 0.20:
                    ax_pull += float(ax_rad_shift) * 0.42
            pt = (
                c_pt
                + ax * ax_pull
                + up_v * ((ku * palm_w * su_v * uln_mul + thenar_u) * rad_mul + styloid_u)
                + fwd_z * (kz * palm_t * s_z + thenar_z + z_cup + dorsal_z + styloid_z)
            )
            v_ao = ao_palmar if (kz > 0.5 and abs(ku) < 0.55) else 1.0
            if ao_rad_web < 0.999 and is_rad_port:
                v_ao = min(v_ao, float(ao_rad_web))
            w_vert = dict(w_d)
            if thenar_cmc_blend > 0.0 and is_thenar:
                if is_rad_port:
                    dorsal_fac = 0.78 if kz < -0.2 else (0.86 if abs(kz) <= 0.2 else 0.92)
                    w_th_eff = min(0.46, thenar_cmc_blend * dorsal_fac)
                else:
                    f_ln = lifeline_cmc_feather if kz > 0.2 else (lifeline_cmc_feather * 0.65)
                    w_th_eff = min(0.28, thenar_cmc_blend * f_ln)
                if w_th_eff > 1e-4:
                    w_scale = 1.0 - w_th_eff
                    w_vert = {k: v * w_scale for k, v in w_vert.items()}
                    w_vert[t_cmc_b] = w_vert.get(t_cmc_b, 0.0) + w_th_eff
            if ulnar_cup_blend > 0.0 and ku < -0.10:
                u_fac = ulnar_cup_blend * min(1.0, (-ku - 0.10) / 0.65)
                if u_fac > 0.01:
                    w_scale = 1.0 - u_fac
                    w_vert = {k: v * w_scale for k, v in w_vert.items()}
                    w_vert[ulnar_b] = w_vert.get(ulnar_b, 0.0) + u_fac
            pts.append(builder.add_vert(pt, w_vert, tether=1.0, ao=v_ao))
        return pts

    heel_ru_est = min(ar * 0.565, max(ar * 0.515, palm_w * 0.775))
    wri_rz_est = ar * 0.370
    heel_rz_est = max(palm_t * 1.08, min(ar * 0.365, (wri_rz_est + palm_t * 1.10) * 0.50))
    base_su = max(0.82, min(0.92, (heel_ru_est * 1.08) / max(1e-5, palm_w)))
    base_sz = max(1.02, min(1.18, heel_rz_est / max(1e-5, palm_t)))

    # 3 proximal/mid 10-gon palm rings forming a 2x2 (8-gon!) concentric-thenar portal on the radial flank
    base_ring = _make_palm_ring_n(
        dec_angles, (5, 6, 7), palm_base_p, max(0.81, base_su * 0.95), base_sz, w_hand,
        thenar_flare=0.048, thenar_cmc_blend=0.34, ulnar_cup_blend=0.12,
        ao_palmar=0.96, dorsal_arch=0.05, hollow_cup=0.07,
        rad_boost=1.06, ulnar_styloid=0.085, ulnar_trim=0.97,
        lifeline_cmc_feather=0.45,
    )
    th_mid_ring = _make_palm_ring_n(
        dec_angles, (5, 6, 7), palm_th_mid_p, 0.92, 1.03, w_hand,
        thenar_flare=0.046, thenar_cmc_blend=0.40, ulnar_cup_blend=0.28,
        ao_palmar=0.97, dorsal_arch=0.085, hollow_cup=0.14,
        rad_dorsal_su=0.93, ao_rad_web=0.995,
        rad_boost=1.00, ulnar_trim=0.96,
        ax_rad_shift=0.080 * palm_len,
        lifeline_cmc_feather=0.52,
    )
    mid_ring = _make_palm_ring_n(
        dec_angles, (5, 6, 7), palm_mid_p, 0.95, 1.00, w_hand,
        thenar_flare=0.022, thenar_cmc_blend=0.22, ulnar_cup_blend=0.46,
        ao_palmar=0.97, dorsal_arch=0.105, hollow_cup=0.18,
        rad_dorsal_su=0.92, ao_rad_web=0.995,
        rad_boost=0.95, ulnar_trim=0.955,
        ax_rad_shift=0.142 * palm_len,
        lifeline_cmc_feather=0.52,
    )
    web_ring = _make_palm_ring_n(
        tet_angles, (7, 8, 9), palm_web_p, 0.97, 0.98, w_hand,
        thenar_flare=0.008, thenar_cmc_blend=0.10, ulnar_cup_blend=0.74,
        ao_palmar=0.97, dorsal_arch=0.095, hollow_cup=0.11,
        ao_rad_web=0.995,
        rad_boost=0.92, ulnar_trim=0.965,
        ax_rad_shift=0.080 * palm_len,
        lifeline_cmc_feather=0.38,
    )

    w_wrist_mid = _blend_weight_dicts([builder.weights[prev_ring[5]], builder.weights[base_ring[6]]])
    _bridge_ring_8_to_10(
        builder, prev_ring, base_ring,
        w_mid_fn=lambda _: dict(w_wrist_mid),
        zone=arm_low_zone, uv_fn=uv_hand_fn, is_skin=is_skin,
    )

    for ra, rb in ((base_ring, th_mid_ring), (th_mid_ring, mid_ring)):
        for i in range(10):
            j = (i + 1) % 10
            if i in (5, 6):
                continue
            _add_q(ra[i], ra[j], rb[j], rb[i])

    # All-quad `10 -> 14` expansion (`mid_ring -> web_ring`) parking poles strictly in flat mid-dorsal & mid-palm islands!
    def _add_mids_palm(va: int, vb: int, vc0: int, vc3: int, is_palmar_m: bool) -> Tuple[int, int]:
        pa, pb = np.asarray(builder.verts[va], dtype=np.float64), np.asarray(builder.verts[vb], dtype=np.float64)
        pc0, pc3 = np.asarray(builder.verts[vc0], dtype=np.float64), np.asarray(builder.verts[vc3], dtype=np.float64)
        z_proj = fwd_z * ((0.032 if is_palmar_m else -0.028) * palm_t)
        w_m = _blend_weight_dicts([builder.weights[va], builder.weights[vb], builder.weights[vc0], builder.weights[vc3]])
        m1 = builder.add_vert(0.48 * (0.68 * pa + 0.32 * pb) + 0.52 * (0.68 * pc0 + 0.32 * pc3) + z_proj, w_m, tether=1.0, ao=0.96)
        m2 = builder.add_vert(0.48 * (0.32 * pa + 0.68 * pb) + 0.52 * (0.32 * pc0 + 0.68 * pc3) + z_proj, w_m, tether=1.0, ao=0.96)
        return m1, m2

    _add_q(mid_ring[0], mid_ring[1], web_ring[1], web_ring[0], force_palmar=is_plus_x)
    _add_q(mid_ring[1], mid_ring[2], web_ring[2], web_ring[1], force_palmar=(not is_plus_x))
    side_a_palm = (not is_plus_x)
    _add_q(mid_ring[2], mid_ring[3], web_ring[3], web_ring[2], force_palmar=side_a_palm)
    ma1, ma2 = _add_mids_palm(mid_ring[3], mid_ring[4], web_ring[3], web_ring[6], side_a_palm)
    _bridge_edge_1_to_3(builder, mid_ring[3], mid_ring[4], web_ring[3], web_ring[4], web_ring[5], web_ring[6], ma1, ma2, arm_low_zone, uv_fn=uv_hand_fn, is_skin=is_skin, force_palmar=side_a_palm)
    _add_q(mid_ring[4], mid_ring[5], web_ring[7], web_ring[6], force_palmar=side_a_palm)
    _add_q(mid_ring[5], mid_ring[6], web_ring[8], web_ring[7], force_palmar=side_a_palm)
    _add_q(mid_ring[6], mid_ring[7], web_ring[9], web_ring[8], force_palmar=(not side_a_palm))
    side_b_palm = is_plus_x
    _add_q(mid_ring[7], mid_ring[8], web_ring[10], web_ring[9], force_palmar=side_b_palm)
    mb1, mb2 = _add_mids_palm(mid_ring[8], mid_ring[9], web_ring[10], web_ring[13], side_b_palm)
    _bridge_edge_1_to_3(builder, mid_ring[8], mid_ring[9], web_ring[10], web_ring[11], web_ring[12], web_ring[13], mb1, mb2, arm_low_zone, uv_fn=uv_hand_fn, is_skin=is_skin, force_palmar=side_b_palm)
    _add_q(mid_ring[9], mid_ring[0], web_ring[0], web_ring[13], force_palmar=side_b_palm)

    # ── 8-GON CONCENTRIC-THENAR STUDIO THUMB (3-bone CMC -> MCP -> IP, regular valence-4 grid cap!) ──
    th_loop = [
        base_ring[5], base_ring[6], base_ring[7], th_mid_ring[7],
        mid_ring[7], mid_ring[6], mid_ring[5], th_mid_ring[5],
    ]
    p_th0 = [np.asarray(builder.verts[v], dtype=np.float64) for v in th_loop]
    th_portal_c = np.mean(p_th0, axis=0)
    c_ax, c_up, c_fw = _THUMB_REST_DIR_COEFFS
    th_dir = ax * c_ax + up_v * c_up + fwd_z * c_fw
    th_dir /= max(1e-6, float(np.linalg.norm(th_dir)))
    th_fwd_0 = fwd_z - th_dir * float(np.dot(fwd_z, th_dir))
    th_fwd_0 /= max(1e-6, float(np.linalg.norm(th_fwd_0)))
    th_uln_0 = -up_v + th_dir * float(np.dot(up_v, th_dir))
    th_uln_0 /= max(1e-6, float(np.linalg.norm(th_uln_0)))
    th_side_0 = np.cross(th_dir, th_fwd_0)
    th_side_0 /= max(1e-6, float(np.linalg.norm(th_side_0)))
    cant_rad = math.radians(_THUMB_REST_CANT_DEG)
    th_fwd = th_fwd_0 * math.cos(cant_rad) + th_uln_0 * math.sin(cant_rad)
    th_fwd /= max(1e-6, float(np.linalg.norm(th_fwd)))
    th_side = np.cross(th_dir, th_fwd)
    th_side /= max(1e-6, float(np.linalg.norm(th_side)))

    sign_s = 1.0 if float(np.dot(ax, th_side_0)) >= 0.0 else -1.0
    sign_f5 = 1.0 if float(np.dot(p_th0[0] - th_portal_c, th_fwd_0)) >= 0.0 else -1.0
    d_oct = 0.725
    th_oct_dirs = [
        (-d_oct * sign_s, +d_oct * sign_f5),
        (-1.000 * sign_s,  0.000),
        (-d_oct * sign_s, -d_oct * sign_f5),
        ( 0.000,          -1.000 * sign_f5),
        (+d_oct * sign_s, -d_oct * sign_f5),
        (+1.000 * sign_s,  0.000),
        (+d_oct * sign_s, +d_oct * sign_f5),
        ( 0.000,          +1.000 * sign_f5),
    ]

    idx_palm_base = 0 if is_l else 2
    idx_dors_base = 2 if is_l else 0
    idx_palm_ctr  = 7 if is_l else 3
    idx_dors_ctr  = 3 if is_l else 7
    idx_palm_web  = 6 if is_l else 4
    idx_dors_web  = 4 if is_l else 6
    idx_outer_rad = 1
    idx_inner_web = 5

    # Phase 127: Anatomical trapezium CMC saddle pivot (~1.74x metacarpal/proximal ratio, sleek ~22-deg CMC->MCP curve!)
    th_cmc_pos = wri_pos + ax * (palm_len * 0.11) + up_v * (palm_w * 0.62) + fwd_z * (palm_t * 0.28)
    max_saddle_proj = max(float(np.dot(pv - th_portal_c, th_dir)) for pv in p_th0)
    th_base_c = (
        th_portal_c
        + th_dir * (max_saddle_proj * 0.13)
        + up_v * (0.132 * W_p)
        - fwd_z * (0.020 * palm_t)
    )
    th_len = 0.728 * W_p
    th_rad_base = 0.146 * W_p

    def _th_center(f_v: float) -> np.ndarray:
        t_in = max(0.0, (f_v - 0.30) / 0.72)
        inward_c = 0.190 * th_len * (t_in ** 1.55)
        palmar_sweep = 0.048 * th_len * (max(0.0, f_v - 0.16) / 0.86) ** 1.25
        prox_arc = 0.015 * th_len * math.sin(math.pi * max(0.0, min(1.0, f_v / 0.64)))
        recurve_d = -0.026 * th_len * (max(0.0, f_v - 0.62) / 0.40) ** 1.4
        return (
            th_base_c
            + th_dir * (f_v * th_len)
            + th_uln_0 * inward_c
            + th_fwd * (palmar_sweep + prox_arc + recurve_d)
        )

    def _th_frame(f_v: float) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        eps = 0.012
        t_vec = _th_center(min(1.04, f_v + eps)) - _th_center(max(0.0, f_v - eps))
        loc_dir = t_vec / max(1e-6, float(np.linalg.norm(t_vec)))
        cant_w = max(0.0, min(1.0, (f_v - 0.18) / 0.42))
        cant_w = cant_w * cant_w * (3.0 - 2.0 * cant_w)
        loc_fwd = th_fwd_0 * (1.0 - cant_w) + th_fwd * cant_w
        loc_fwd = loc_fwd - loc_dir * float(np.dot(loc_fwd, loc_dir))
        loc_fwd /= max(1e-6, float(np.linalg.norm(loc_fwd)))
        loc_side = np.cross(loc_dir, loc_fwd)
        loc_side /= max(1e-6, float(np.linalg.norm(loc_side)))
        if float(np.dot(loc_side, th_side_0)) < 0.0:
            loc_side = -loc_side
        return loc_dir, loc_fwd, loc_side

    _, fwd_mcp_b, _ = _th_frame(0.25)
    _, fwd_ip_b, _ = _th_frame(0.635)
    _, fwd_tip_b, _ = _th_frame(0.98)
    th_mcp_pos = _th_center(0.25) + fwd_mcp_b * (0.12 * th_rad_base)
    th_ip_pos = _th_center(0.635) + fwd_ip_b * (0.13 * th_rad_base)
    th_tip_end = _th_center(1.00) + fwd_tip_b * (0.08 * th_rad_base)
    cmc_axis = th_mcp_pos - th_cmc_pos
    cmc_axis /= max(1e-6, float(np.linalg.norm(cmc_axis)))
    mcp_axis = th_ip_pos - th_mcp_pos
    mcp_axis /= max(1e-6, float(np.linalg.norm(mcp_axis)))
    ip_axis = th_tip_end - th_ip_pos
    ip_axis /= max(1e-6, float(np.linalg.norm(ip_axis)))

    rest.bone_heads[hand_b] = wri_pos.astype(np.float32)
    rest.bone_dirs[hand_b] = ax.astype(np.float32)
    rest.bone_heads[ulnar_b] = (wri_pos + ax * (palm_len * 0.08) - up_v * (palm_w * 0.02)).astype(np.float32)
    rest.bone_dirs[ulnar_b] = ax.astype(np.float32)
    rest.bone_heads[t_cmc_b] = th_cmc_pos.astype(np.float32)
    rest.bone_dirs[t_cmc_b] = cmc_axis.astype(np.float32)
    rest.bone_heads[t_b] = th_mcp_pos.astype(np.float32)
    rest.bone_dirs[t_b] = mcp_axis.astype(np.float32)
    rest.bone_heads[t_tip_b] = th_ip_pos.astype(np.float32)
    rest.bone_dirs[t_tip_b] = ip_axis.astype(np.float32)

    def _th_pt(
        c_s: float, c_f: float, frac_d: float, frac_p: float,
        r_sm: float, r_fm: float, d_flat: float, p_pad: float, nail_pocket: float = 0.0,
    ) -> np.ndarray:
        frac_v = 0.5 * (frac_d + frac_p) + 0.5 * (frac_p - frac_d) * c_f
        _, loc_fwd, loc_side = _th_frame(frac_v)
        g_mcp = math.exp(-0.5 * (((frac_v - 0.28) / 0.09) ** 2))
        s_knu = 1.0 + 0.028 * g_mcp * max(0.0, -c_s * sign_s)
        d_eff = d_flat
        if c_f < -0.2:
            if abs(c_s) < 0.25 and nail_pocket > 0.0:
                d_eff = d_flat * (1.0 - nail_pocket)
            elif abs(c_s) > 0.50 and nail_pocket > 0.0:
                d_eff = d_flat * (1.0 + 0.28 * nail_pocket)
        z_mod = c_f * (th_rad_base * r_fm) * (d_eff if c_f < -0.2 else 1.0) + p_pad * th_len * max(0.0, c_f)
        return _th_center(frac_v) + loc_side * (c_s * th_rad_base * r_sm * s_knu) + loc_fwd * z_mod

    def _add_thumb_q(v0: int, v1: int, v2: int, v3: int) -> None:
        z_th = 0.25 * sum(
            float(np.dot(np.asarray(builder.verts[vi], dtype=np.float64) - th_base_c, th_fwd))
            for vi in (v0, v1, v2, v3)
        )
        _add_q(v0, v1, v2, v3, force_palmar=(z_th >= 0.0))

    def _bridge_uv_thumb(ra: Sequence[int], rb: Sequence[int]) -> None:
        n = len(ra)
        for ii in range(n):
            jj = (ii + 1) % n
            _add_thumb_q(ra[ii], ra[jj], rb[jj], rb[ii])

    # 3 Concentric 8-gon Thenar-Mask Hermite Rings (`th_loop -> tmask_0 -> tmask_1 -> tmask_2 -> MCP neck`)
    th_loop_ws = [dict(builder.weights[v]) for v in th_loop]
    neck_frac_d, neck_frac_p = 0.28, 0.365
    th_ref_pts = [_th_pt(c_s, c_f, neck_frac_d, neck_frac_p, 1.10, 1.01, 0.90, 0.014) for (c_s, c_f) in th_oct_dirs]
    th_ref_pts[idx_inner_web] = th_ref_pts[idx_inner_web] - ax * (0.020 * W_p) + fwd_z * (0.010 * W_p)
    neck_dir, _, _ = _th_frame(0.31)

    palm_in_base = np.asarray(builder.verts[base_ring[4 if is_l else 8]], dtype=np.float64)
    palm_in_thmid = np.asarray(builder.verts[th_mid_ring[4 if is_l else 8]], dtype=np.float64)
    palm_in_mid = np.asarray(builder.verts[mid_ring[4 if is_l else 8]], dtype=np.float64)
    dors_in_base = np.asarray(builder.verts[base_ring[8 if is_l else 4]], dtype=np.float64)
    dors_in_thmid = np.asarray(builder.verts[th_mid_ring[8 if is_l else 4]], dtype=np.float64)
    dors_in_mid = np.asarray(builder.verts[mid_ring[8 if is_l else 4]], dtype=np.float64)

    def _unit(v_in: np.ndarray, fb: np.ndarray) -> np.ndarray:
        n_v = float(np.linalg.norm(v_in))
        return (v_in / n_v) if n_v > 1e-6 else fb

    m0_dirs: List[np.ndarray] = []
    m0_scales: List[float] = []
    for idx_h in range(8):
        pv = p_th0[idx_h]
        ch_u = _unit(th_ref_pts[idx_h] - pv, th_dir)
        if idx_h == idx_palm_base:
            t_palm = _unit(pv - palm_in_base, up_v)
            m0_d = _unit(t_palm * 0.66 + ax * 0.22 + ch_u * 0.22, ch_u)
            m0_scales.append(0.92)
        elif idx_h == idx_palm_ctr:
            t_th = _unit(pv - palm_in_thmid, up_v)
            m0_d = _unit(t_th * 0.68 + ax * 0.16 + ch_u * 0.24, ch_u)
            m0_scales.append(0.95)
        elif idx_h == idx_palm_web:
            t_out = _unit(pv - palm_in_mid, up_v)
            m0_d = _unit(t_out * 0.64 + ax * 0.16 + ch_u * 0.30, ch_u)
            m0_scales.append(0.90)
        elif idx_h == idx_inner_web:
            m0_d = _unit(up_v * 0.90 - ax * 0.04 + ch_u * 0.18, ch_u)
            m0_scales.append(1.02)
        elif idx_h == idx_dors_web:
            t_dors = _unit(pv - dors_in_mid, up_v)
            m0_d = _unit(t_dors * 0.72 + ax * 0.12 + ch_u * 0.24, ch_u)
            m0_scales.append(0.94)
        elif idx_h == idx_dors_ctr:
            t_dm = _unit(pv - dors_in_thmid, up_v)
            m0_d = _unit(t_dm * 0.66 + ax * 0.16 + ch_u * 0.24, ch_u)
            m0_scales.append(0.94)
        elif idx_h == idx_dors_base:
            t_dors = _unit(pv - dors_in_base, up_v)
            m0_d = _unit(t_dors * 0.56 + ax * 0.24 + ch_u * 0.28, ch_u)
            m0_scales.append(0.88)
        else:  # idx_outer_rad
            t_wri_rad = _unit(pv - np.asarray(builder.verts[prev_ring[5]], dtype=np.float64), ax)
            m0_d = _unit(t_wri_rad * 0.60 + ax * 0.18 + ch_u * 0.24, ch_u)
            m0_scales.append(0.92)
        m0_dirs.append(m0_d)

    prev_th = th_loop
    for s_m, w_hand_keep, w_tgt, ao_base_m, ao_web_m in (
        (0.30, 0.72, {t_cmc_b: 0.96, t_b: 0.04}, 0.992, 0.986),
        (0.58, 0.42, {t_cmc_b: 0.84, t_b: 0.16}, 0.995, 0.990),
        (0.82, 0.14, {t_cmc_b: 0.60, t_b: 0.40}, 0.996, 0.993),
    ):
        r_m_t: List[int] = []
        s2 = s_m * s_m
        s3 = s2 * s_m
        h00 = 2.0 * s3 - 3.0 * s2 + 1.0
        h10 = s3 - 2.0 * s2 + s_m
        h01 = -2.0 * s3 + 3.0 * s2
        h11 = s3 - s2
        w_sling = math.sin(math.pi * s_m)
        for idx_h, (pv, rp_t, pw, m0_d, m0_sc) in enumerate(zip(p_th0, th_ref_pts, th_loop_ws, m0_dirs, m0_scales)):
            chord_len = max(1e-5, float(np.linalg.norm(rp_t - pv)))
            pt = h00 * pv + h10 * (m0_d * (chord_len * m0_sc)) + h01 * rp_t + h11 * (neck_dir * (chord_len * 0.85))
            if idx_h == idx_palm_base:
                pt = pt + fwd_z * (0.042 * th_rad_base * w_sling)
            elif idx_h == idx_palm_ctr:
                pt = pt + fwd_z * (0.082 * th_rad_base * w_sling)
            elif idx_h == idx_palm_web:
                pt = pt + fwd_z * (0.016 * th_rad_base * w_sling) + up_v * (0.014 * th_rad_base * w_sling) + ax * (0.022 * th_rad_base * w_sling)
            elif idx_h == idx_inner_web:
                pt = pt + up_v * (0.045 * th_rad_base * w_sling) + fwd_z * (0.018 * th_rad_base * w_sling)
            elif idx_h == idx_dors_web:
                pt = pt - fwd_z * (0.036 * th_rad_base * w_sling)
            ao_v = ao_web_m if idx_h == idx_inner_web else ao_base_m
            w_m: Dict[int, float] = {}
            for kb, vb in pw.items():
                w_m[kb] = w_m.get(kb, 0.0) + vb * w_hand_keep
            for kb, vb in w_tgt.items():
                w_m[kb] = w_m.get(kb, 0.0) + vb * (1.0 - w_hand_keep)
            r_m_t.append(builder.add_vert(pt, w_m, tether=1.0, ao=ao_v))
        _bridge_uv_thumb(prev_th, r_m_t)
        prev_th = r_m_t

    for frac_d, frac_p, r_side_m, r_fwd_m, d_flat, p_pad, nail_pk, w_th, ao_t in (
        (0.28,  0.365, 1.10, 1.01, 0.90, 0.014, 0.000, {t_cmc_b: 0.34, t_b: 0.66}, 0.995),
        (0.36,  0.42,  1.04, 0.95, 0.89, 0.011, 0.000, {t_cmc_b: 0.08, t_b: 0.92}, 0.995),
        (0.50,  0.52,  0.94, 0.86, 0.88, 0.007, 0.000, {t_b: 0.86, t_tip_b: 0.14}, 0.995),
        (0.630, 0.640, 0.99, 0.89, 0.87, 0.006, 0.000, {t_b: 0.50, t_tip_b: 0.50}, 0.995),
        (0.715, 0.715, 0.93, 0.83, 0.82, 0.015, 0.045, {t_b: 0.16, t_tip_b: 0.84}, 0.995),
        (0.795, 0.795, 0.91, 0.79, 0.75, 0.028, 0.075, {t_b: 0.02, t_tip_b: 0.98}, 1.000),
        (0.875, 0.875, 0.86, 0.73, 0.70, 0.034, 0.075, {t_tip_b: 1.0},             1.000),
        (0.935, 0.935, 0.76, 0.63, 0.72, 0.024, 0.040, {t_tip_b: 1.0},             1.000),
        (0.982, 0.982, 0.57, 0.46, 0.80, 0.010, 0.000, {t_tip_b: 1.0},             1.000),
        (1.010, 1.010, 0.32, 0.26, 0.88, 0.003, 0.000, {t_tip_b: 1.0},             1.000),
    ):
        ring_t: List[int] = []
        for idx_h, (c_s, c_f) in enumerate(th_oct_dirs):
            ao_v = min(ao_t, 0.985) if (idx_h == idx_inner_web and frac_d <= 0.38) else ao_t
            pt_r = _th_pt(c_s, c_f, frac_d, frac_p, r_side_m, r_fwd_m, d_flat, p_pad, nail_pocket=nail_pk)
            if idx_h == idx_inner_web and frac_d <= 0.38:
                t_web_fade = 1.0 if frac_d <= 0.29 else 0.42
                pt_r = pt_r - ax * (0.020 * W_p * t_web_fade) + fwd_z * (0.010 * W_p * t_web_fade)
            ring_t.append(builder.add_vert(pt_r, w_th, tether=1.0, ao=ao_v))
        _bridge_uv_thumb(prev_th, ring_t)
        prev_th = ring_t

    c_th_tip = builder.add_vert(_th_center(1.022), {t_tip_b: 1.0}, tether=1.0, ao=1.0)
    _add_thumb_q(c_th_tip, prev_th[7], prev_th[0], prev_th[1])
    _add_thumb_q(c_th_tip, prev_th[1], prev_th[2], prev_th[3])
    _add_thumb_q(c_th_tip, prev_th[3], prev_th[4], prev_th[5])
    _add_thumb_q(c_th_tip, prev_th[5], prev_th[6], prev_th[7])

    # ── 4x 8-GON STUDIO FINGERS (Index, Middle, Ring, Pinky) WITH DORSAL KNUCKLE DOMES & RECESSED NAIL POCKETS ──
    u_centers = (0.678, 0.214, -0.242, -0.658)
    r_u_fracs = (0.232, 0.238, 0.228, 0.200)
    knu_ax_offs = (0.026, 0.062, -0.012, -0.088)
    f_lens = (0.995 * W_p, 1.095 * W_p, 1.020 * W_p, 0.825 * W_p)

    knu_fr: List[int] = []
    knu_bk: List[int] = []
    f_bones_4 = (i_b, m_b, r_b, p_b)
    for k_f, (uc, ruf) in enumerate(zip(u_centers, r_u_fracs)):
        r_u_k = ruf * palm_w
        r_z_k = 1.03 * r_u_k
        arch_x = palm_len_raw * knu_ax_offs[k_f]
        mcp_dome_k = (1.18, 1.22, 1.16, 1.09)[k_f]
        w_base_k = dict(w_hand)
        if k_f >= 2:
            u_fac = 0.90 if k_f == 3 else 0.65
            w_base_k = {hand_b: 1.0 - u_fac, ulnar_b: u_fac}
        fb_k = f_bones_4[k_f]
        w_knu_bk = {k: v * 0.90 for k, v in w_base_k.items()}
        w_knu_bk[fb_k] = w_knu_bk.get(fb_k, 0.0) + 0.10
        w_knu_fr = {k: v * 0.82 for k, v in w_base_k.items()}
        w_knu_fr[fb_k] = w_knu_fr.get(fb_k, 0.0) + 0.18

        # Phase 151 Pass A: Harmonize interdigital finger-web axial depth across adjacent knuckles so web quads
        # face cleanly forward (+ax) instead of hairpin-folding 165 deg sideways on ring/pinky webs!
        arch_rad_web = min(arch_x, palm_len_raw * knu_ax_offs[k_f - 1]) if k_f > 0 else arch_x
        arch_uln_web = min(arch_x, palm_len_raw * knu_ax_offs[k_f + 1]) if k_f < 3 else arch_x
        for ci, (ku_rel, kz_sh, dome_mul) in enumerate(((+0.68, 0.78, 0.82), (0.00, 1.00, 1.04), (-0.68, 0.78, 0.82))):
            uf = uc + ku_rel * ruf
            z_arch = 0.16 * palm_t * (uf * uf)
            is_rad_w = (ci == 0 and k_f > 0)
            is_uln_w = (ci == 2 and k_f < 3)
            is_web_edge = is_rad_w or is_uln_w
            arch_c = (0.45 * arch_x + 0.55 * arch_rad_web) if is_rad_w else ((0.45 * arch_x + 0.55 * arch_uln_web) if is_uln_w else arch_x)
            ax_fr_c = arch_c + (0.054 if is_web_edge else 0.048) * palm_len_raw
            ax_bk_c = arch_c - (0.014 if is_web_edge else 0.008) * palm_len_raw
            f_pt = palm_end_p + ax * ax_fr_c + up_v * (uf * palm_w) + fwd_z * (1.00 * r_z_k * kz_sh + z_arch)
            b_pt = palm_end_p + ax * ax_bk_c + up_v * (uf * palm_w) + fwd_z * (-mcp_dome_k * r_z_k * dome_mul + z_arch)
            knu_ao = 0.985 if is_web_edge else 0.996
            knu_fr.append(builder.add_vert(f_pt, w_knu_fr, tether=1.0, ao=knu_ao))
            knu_bk.append(builder.add_vert(b_pt, w_knu_bk, tether=1.0, ao=knu_ao))

    l_rad: List[int] = []
    l_uln: List[int] = []
    for k_f, (uc, ruf) in enumerate(zip(u_centers, r_u_fracs)):
        idx_rad = 3 * k_f
        idx_uln = 3 * k_f + 2
        r_z_k = 1.03 * ruf * palm_w
        p_fr_r = np.asarray(builder.verts[knu_fr[idx_rad]], dtype=np.float64)
        p_bk_r = np.asarray(builder.verts[knu_bk[idx_rad]], dtype=np.float64)
        p_fr_u = np.asarray(builder.verts[knu_fr[idx_uln]], dtype=np.float64)
        p_bk_u = np.asarray(builder.verts[knu_bk[idx_uln]], dtype=np.float64)
        ax_mid_r = float(np.dot(0.60 * (p_fr_r - palm_end_p) + 0.40 * (p_bk_r - palm_end_p), ax))
        ax_mid_u = float(np.dot(0.60 * (p_fr_u - palm_end_p) + 0.40 * (p_bk_u - palm_end_p), ax))
        if k_f > 0:
            ax_prev_u = float(np.dot(0.60 * (np.asarray(builder.verts[knu_fr[idx_rad - 1]], dtype=np.float64) - palm_end_p) + 0.40 * (np.asarray(builder.verts[knu_bk[idx_rad - 1]], dtype=np.float64) - palm_end_p), ax))
            ax_mid_r = min(ax_mid_r, 0.25 * ax_mid_r + 0.75 * ax_prev_u)
        if k_f < 3:
            ax_next_r = float(np.dot(0.60 * (np.asarray(builder.verts[knu_fr[idx_uln + 1]], dtype=np.float64) - palm_end_p) + 0.40 * (np.asarray(builder.verts[knu_bk[idx_uln + 1]], dtype=np.float64) - palm_end_p), ax))
            ax_mid_u = min(ax_mid_u, 0.25 * ax_mid_u + 0.75 * ax_next_r)
        z_mid = 0.25 * float(np.dot((p_fr_r - palm_end_p) + (p_bk_r - palm_end_p) + (p_fr_u - palm_end_p) + (p_bk_u - palm_end_p), fwd_z)) + 0.08 * r_z_k
        rad_k = 1.00 if k_f == 0 else 0.85
        uln_k = 1.00 if k_f == 3 else 0.85
        mid_r = palm_end_p + ax * ax_mid_r + up_v * ((uc + rad_k * ruf) * palm_w) + fwd_z * z_mid
        mid_u = palm_end_p + ax * ax_mid_u + up_v * ((uc - uln_k * ruf) * palm_w) + fwd_z * z_mid
        w_lat_base = dict(w_hand)
        if k_f >= 2:
            u_fac = 0.90 if k_f == 3 else 0.65
            w_lat_base = {hand_b: 1.0 - u_fac, ulnar_b: u_fac}
        fb_k = f_bones_4[k_f]
        w_lat = {k: v * 0.86 for k, v in w_lat_base.items()}
        w_lat[fb_k] = w_lat.get(fb_k, 0.0) + 0.14
        l_rad.append(builder.add_vert(mid_r, w_lat, tether=1.0, ao=0.995 if k_f == 0 else 0.985))
        l_uln.append(builder.add_vert(mid_u, w_lat, tether=1.0, ao=0.995 if k_f == 3 else 0.985))

    def _add_mids(va: int, vb: int, vc0: int, vc3: int) -> Tuple[int, int]:
        pa, pb = np.asarray(builder.verts[va], dtype=np.float64), np.asarray(builder.verts[vb], dtype=np.float64)
        pc0, pc3 = np.asarray(builder.verts[vc0], dtype=np.float64), np.asarray(builder.verts[vc3], dtype=np.float64)
        is_palmar_m = float(np.dot(0.25 * (pa + pb + pc0 + pc3) - palm_end_p, fwd_z)) >= 0.0
        z_proj = fwd_z * ((0.042 if is_palmar_m else -0.036) * palm_t)
        w_m = _blend_weight_dicts([builder.weights[va], builder.weights[vb], builder.weights[vc0], builder.weights[vc3]])
        m1 = builder.add_vert(0.48 * (0.68 * pa + 0.32 * pb) + 0.52 * (0.68 * pc0 + 0.32 * pc3) + z_proj, w_m, tether=1.0, ao=0.96)
        m2 = builder.add_vert(0.48 * (0.32 * pa + 0.68 * pb) + 0.52 * (0.32 * pc0 + 0.68 * pc3) + z_proj, w_m, tether=1.0, ao=0.96)
        return m1, m2

    if is_plus_x:
        m_f01, m_f02 = _add_mids(web_ring[9], web_ring[10], knu_fr[0], knu_fr[3])
        _bridge_edge_1_to_3(builder, web_ring[9], web_ring[10], knu_fr[0], knu_fr[1], knu_fr[2], knu_fr[3], m_f01, m_f02, arm_low_zone, uv_fn=uv_hand_fn, is_skin=is_skin, force_palmar=True)
        _add_q(web_ring[10], web_ring[11], knu_fr[4], knu_fr[3], force_palmar=True)
        m_f11, m_f12 = _add_mids(web_ring[11], web_ring[12], knu_fr[4], knu_fr[7])
        _bridge_edge_1_to_3(builder, web_ring[11], web_ring[12], knu_fr[4], knu_fr[5], knu_fr[6], knu_fr[7], m_f11, m_f12, arm_low_zone, uv_fn=uv_hand_fn, is_skin=is_skin, force_palmar=True)
        _add_q(web_ring[12], web_ring[13], knu_fr[8], knu_fr[7], force_palmar=True)
        m_f21, m_f22 = _add_mids(web_ring[13], web_ring[0], knu_fr[8], knu_fr[11])
        _bridge_edge_1_to_3(builder, web_ring[13], web_ring[0], knu_fr[8], knu_fr[9], knu_fr[10], knu_fr[11], m_f21, m_f22, arm_low_zone, uv_fn=uv_hand_fn, is_skin=is_skin, force_palmar=True)

        _add_q(web_ring[0], web_ring[1], l_uln[3], knu_fr[11], force_palmar=True)
        _add_q(web_ring[1], web_ring[2], knu_bk[11], l_uln[3], force_palmar=False)

        m_b21, m_b22 = _add_mids(web_ring[2], web_ring[3], knu_bk[11], knu_bk[8])
        _bridge_edge_1_to_3(builder, web_ring[2], web_ring[3], knu_bk[11], knu_bk[10], knu_bk[9], knu_bk[8], m_b21, m_b22, arm_low_zone, uv_fn=uv_hand_fn, is_skin=is_skin, force_palmar=False)
        _add_q(web_ring[3], web_ring[4], knu_bk[7], knu_bk[8], force_palmar=False)
        m_b11, m_b12 = _add_mids(web_ring[4], web_ring[5], knu_bk[7], knu_bk[4])
        _bridge_edge_1_to_3(builder, web_ring[4], web_ring[5], knu_bk[7], knu_bk[6], knu_bk[5], knu_bk[4], m_b11, m_b12, arm_low_zone, uv_fn=uv_hand_fn, is_skin=is_skin, force_palmar=False)
        _add_q(web_ring[5], web_ring[6], knu_bk[3], knu_bk[4], force_palmar=False)
        m_b01, m_b02 = _add_mids(web_ring[6], web_ring[7], knu_bk[3], knu_bk[0])
        _bridge_edge_1_to_3(builder, web_ring[6], web_ring[7], knu_bk[3], knu_bk[2], knu_bk[1], knu_bk[0], m_b01, m_b02, arm_low_zone, uv_fn=uv_hand_fn, is_skin=is_skin, force_palmar=False)

        _add_q(web_ring[7], web_ring[8], l_rad[0], knu_bk[0], force_palmar=False)
        _add_q(web_ring[8], web_ring[9], knu_fr[0], l_rad[0], force_palmar=True)

        finger_specs = (
            ([knu_fr[0], knu_fr[1], knu_fr[2],  l_uln[0], knu_bk[2],  knu_bk[1],  knu_bk[0], l_rad[0]], i_b, i_pip_b, i_tip_b, f_lens[0], -0.006, hand_b,  r_u_fracs[0] * palm_w),
            ([knu_fr[3], knu_fr[4], knu_fr[5],  l_uln[1], knu_bk[5],  knu_bk[4],  knu_bk[3], l_rad[1]], m_b, m_pip_b, m_tip_b, f_lens[1],  0.000, hand_b,  r_u_fracs[1] * palm_w),
            ([knu_fr[6], knu_fr[7], knu_fr[8],  l_uln[2], knu_bk[8],  knu_bk[7],  knu_bk[6], l_rad[2]], r_b, r_pip_b, r_tip_b, f_lens[2],  0.005, ulnar_b, r_u_fracs[2] * palm_w),
            ([knu_fr[9], knu_fr[10], knu_fr[11], l_uln[3], knu_bk[11], knu_bk[10], knu_bk[9], l_rad[3]], p_b, p_pip_b, p_tip_b, f_lens[3],  0.009, ulnar_b, r_u_fracs[3] * palm_w),
        )
        for fk, w_c in enumerate((2, 5, 8)):
            _add_q(knu_fr[w_c], knu_fr[w_c + 1], l_rad[fk + 1], l_uln[fk], force_palmar=True)
            _add_q(l_uln[fk], l_rad[fk + 1], knu_bk[w_c + 1], knu_bk[w_c], force_palmar=False)
    else:
        m_b01, m_b02 = _add_mids(web_ring[9], web_ring[10], knu_bk[0], knu_bk[3])
        _bridge_edge_1_to_3(builder, web_ring[9], web_ring[10], knu_bk[0], knu_bk[1], knu_bk[2], knu_bk[3], m_b01, m_b02, arm_low_zone, uv_fn=uv_hand_fn, is_skin=is_skin, force_palmar=False)
        _add_q(web_ring[10], web_ring[11], knu_bk[4], knu_bk[3], force_palmar=False)
        m_b11, m_b12 = _add_mids(web_ring[11], web_ring[12], knu_bk[4], knu_bk[7])
        _bridge_edge_1_to_3(builder, web_ring[11], web_ring[12], knu_bk[4], knu_bk[5], knu_bk[6], knu_bk[7], m_b11, m_b12, arm_low_zone, uv_fn=uv_hand_fn, is_skin=is_skin, force_palmar=False)
        _add_q(web_ring[12], web_ring[13], knu_bk[8], knu_bk[7], force_palmar=False)
        m_b21, m_b22 = _add_mids(web_ring[13], web_ring[0], knu_bk[8], knu_bk[11])
        _bridge_edge_1_to_3(builder, web_ring[13], web_ring[0], knu_bk[8], knu_bk[9], knu_bk[10], knu_bk[11], m_b21, m_b22, arm_low_zone, uv_fn=uv_hand_fn, is_skin=is_skin, force_palmar=False)

        _add_q(web_ring[0], web_ring[1], l_uln[3], knu_bk[11], force_palmar=False)
        _add_q(web_ring[1], web_ring[2], knu_fr[11], l_uln[3], force_palmar=True)

        m_f21, m_f22 = _add_mids(web_ring[2], web_ring[3], knu_fr[11], knu_fr[8])
        _bridge_edge_1_to_3(builder, web_ring[2], web_ring[3], knu_fr[11], knu_fr[10], knu_fr[9], knu_fr[8], m_f21, m_f22, arm_low_zone, uv_fn=uv_hand_fn, is_skin=is_skin, force_palmar=True)
        _add_q(web_ring[3], web_ring[4], knu_fr[7], knu_fr[8], force_palmar=True)
        m_f11, m_f12 = _add_mids(web_ring[4], web_ring[5], knu_fr[7], knu_fr[4])
        _bridge_edge_1_to_3(builder, web_ring[4], web_ring[5], knu_fr[7], knu_fr[6], knu_fr[5], knu_fr[4], m_f11, m_f12, arm_low_zone, uv_fn=uv_hand_fn, is_skin=is_skin, force_palmar=True)
        _add_q(web_ring[5], web_ring[6], knu_fr[3], knu_fr[4], force_palmar=True)
        m_f01, m_f02 = _add_mids(web_ring[6], web_ring[7], knu_fr[3], knu_fr[0])
        _bridge_edge_1_to_3(builder, web_ring[6], web_ring[7], knu_fr[3], knu_fr[2], knu_fr[1], knu_fr[0], m_f01, m_f02, arm_low_zone, uv_fn=uv_hand_fn, is_skin=is_skin, force_palmar=True)

        _add_q(web_ring[7], web_ring[8], l_rad[0], knu_fr[0], force_palmar=True)
        _add_q(web_ring[8], web_ring[9], knu_bk[0], l_rad[0], force_palmar=False)

        finger_specs = (
            ([knu_bk[0], knu_bk[1], knu_bk[2],  l_uln[0], knu_fr[2],  knu_fr[1],  knu_fr[0], l_rad[0]], i_b, i_pip_b, i_tip_b, f_lens[0], -0.006, hand_b,  r_u_fracs[0] * palm_w),
            ([knu_bk[3], knu_bk[4], knu_bk[5],  l_uln[1], knu_fr[5],  knu_fr[4],  knu_fr[3], l_rad[1]], m_b, m_pip_b, m_tip_b, f_lens[1],  0.000, hand_b,  r_u_fracs[1] * palm_w),
            ([knu_bk[6], knu_bk[7], knu_bk[8],  l_uln[2], knu_fr[8],  knu_fr[7],  knu_fr[6], l_rad[2]], r_b, r_pip_b, r_tip_b, f_lens[2],  0.005, ulnar_b, r_u_fracs[2] * palm_w),
            ([knu_bk[9], knu_bk[10], knu_bk[11], l_uln[3], knu_fr[11], knu_fr[10], knu_fr[9], l_rad[3]], p_b, p_pip_b, p_tip_b, f_lens[3],  0.009, ulnar_b, r_u_fracs[3] * palm_w),
        )
        for fk, w_c in enumerate((2, 5, 8)):
            _add_q(knu_bk[w_c], knu_bk[w_c + 1], l_rad[fk + 1], l_uln[fk], force_palmar=False)
            _add_q(l_uln[fk], l_rad[fk + 1], knu_fr[w_c + 1], knu_fr[w_c], force_palmar=True)

    for f_idx, (loop, f_bone, f_pip_bone, f_tip_bone, f_len, u_drift, palm_parent_b, r_base_u) in enumerate(finger_specs):
        pts_l = [np.asarray(builder.verts[v], dtype=np.float64) for v in loop]
        f_base = np.mean(pts_l, axis=0)
        f_dir = ax + up_v * u_drift
        f_dir /= max(1e-6, float(np.linalg.norm(f_dir)))
        f_u = up_v - f_dir * float(np.dot(up_v, f_dir))
        f_u /= max(1e-6, float(np.linalg.norm(f_u)))
        f_z = fwd_z - f_dir * float(np.dot(fwd_z, f_dir))
        f_z /= max(1e-6, float(np.linalg.norm(f_z)))
        r_z_piv = 1.03 * float(r_base_u)
        rest.bone_heads[f_bone] = (f_base + f_z * (0.14 * r_z_piv)).astype(np.float32)
        rest.bone_dirs[f_bone] = f_dir.astype(np.float32)
        rest.bone_heads[f_pip_bone] = (f_base + f_dir * (0.46 * f_len) + f_z * (0.14 * r_z_piv)).astype(np.float32)
        rest.bone_dirs[f_pip_bone] = f_dir.astype(np.float32)
        rest.bone_heads[f_tip_bone] = (f_base + f_dir * (0.77 * f_len) + f_z * (0.12 * r_z_piv)).astype(np.float32)
        rest.bone_dirs[f_tip_bone] = f_dir.astype(np.float32)
        r_u = float(r_base_u)
        r_z = float(1.03 * r_base_u)

        if is_plus_x:
            oct_f_coords = (
                (+0.71, +0.74), (0.00, +1.00), (-0.71, +0.74), (-1.00, +0.02),
                (-0.71, -0.74), (0.00, -1.00), (+0.71, -0.74), (+1.00, +0.02),
            )
        else:
            oct_f_coords = (
                (+0.71, -0.74), (0.00, -1.00), (-0.71, -0.74), (-1.00, +0.02),
                (-0.71, +0.74), (0.00, +1.00), (+0.71, +0.74), (+1.00, +0.02),
            )

        def _ring_pt(
            ku: float, kz: float, frac_d: float, frac_p: float,
            r_um: float, r_zm: float, z_arc: float, d_flat: float, p_pad: float, nail_pocket: float = 0.0,
        ) -> np.ndarray:
            frac_v = 0.5 * (frac_d + frac_p) + 0.5 * (frac_p - frac_d) * kz
            z_d_scale = d_flat if kz < -0.2 else 1.0
            if kz < -0.2 and nail_pocket > 0.0:
                if abs(ku) < 0.25:
                    z_d_scale *= (1.0 - nail_pocket)
                elif abs(ku) > 0.50:
                    z_d_scale *= (1.0 + 0.26 * nail_pocket)
            z_local = kz * r_z * r_zm * z_d_scale + p_pad * f_len * max(0.0, kz)
            return f_base + f_dir * (frac_v * f_len) + f_u * (ku * r_u * r_um) + f_z * (z_arc * f_len + z_local)

        def _bridge_uv_finger(ra: Sequence[int], rb: Sequence[int]) -> None:
            for ii in range(8):
                jj = (ii + 1) % 8
                is_palm_q = (ii in (0, 1, 2, 7)) if is_plus_x else (ii in (3, 4, 5, 6))
                _add_q(ra[ii], ra[jj], rb[jj], rb[ii], force_palmar=is_palm_q)

        ref_pts = [_ring_pt(ku, kz, 0.16, 0.16, 1.00, 0.99, 0.004, 0.96, 0.003) for (ku, kz) in oct_f_coords]
        prev_f = loop
        for s_m, w_m, ao_m in (
            (0.42, {palm_parent_b: 0.48, f_bone: 0.52}, 0.975),
            (0.78, {palm_parent_b: 0.18, f_bone: 0.82}, 0.985),
        ):
            r_m: List[int] = []
            for idx_v, (pv, rp_v) in enumerate(zip(pts_l, ref_pts)):
                pt = pv + (rp_v - pv) * s_m
                ku_v = oct_f_coords[idx_v][0]
                inner_wall = (ku_v < -0.85 and f_idx < 3) or (ku_v > 0.85 and f_idx > 0)
                ao_v = (0.96 + 0.03 * s_m) if inner_wall else ao_m
                r_m.append(builder.add_vert(pt, w_m, tether=1.0, ao=ao_v))
            _bridge_uv_finger(prev_f, r_m)
            prev_f = r_m

        for frac_d, frac_p, r_um, r_zm, z_arc, d_flat, p_pad, nail_pk, w_f, ao_f in (
            (0.160, 0.160, 0.98,  0.94, 0.006, 0.95, 0.008, 0.000, {palm_parent_b: 0.05, f_bone: 0.95}, 0.985),
            (0.280, 0.280, 0.93,  0.89, 0.014, 0.93, 0.018, 0.000, {f_bone: 0.98, f_pip_bone: 0.02},    0.992),
            (0.385, 0.385, 0.86,  0.83, 0.022, 0.91, 0.004, 0.000, {f_bone: 0.84, f_pip_bone: 0.16},    0.992),
            (0.460, 0.460, 0.925, 0.88, 0.027, 0.93, 0.000, 0.000, {f_bone: 0.50, f_pip_bone: 0.50},    0.995),
            (0.535, 0.535, 0.835, 0.80, 0.033, 0.90, 0.007, 0.000, {f_bone: 0.16, f_pip_bone: 0.84},    0.995),
            (0.625, 0.625, 0.82,  0.78, 0.040, 0.88, 0.015, 0.000, {f_pip_bone: 0.96, f_tip_bone: 0.04}, 0.995),
            (0.715, 0.715, 0.775, 0.73, 0.046, 0.85, 0.003, 0.000, {f_pip_bone: 0.82, f_tip_bone: 0.18}, 0.995),
            (0.770, 0.770, 0.820, 0.765, 0.050, 0.87, 0.000, 0.000, {f_pip_bone: 0.50, f_tip_bone: 0.50}, 1.000),
            (0.825, 0.825, 0.745, 0.69, 0.053, 0.78, 0.012, 0.045, {f_pip_bone: 0.18, f_tip_bone: 0.82}, 1.000),
            (0.880, 0.880, 0.735, 0.67, 0.054, 0.67, 0.036, 0.080, {f_tip_bone: 1.0},                    1.000),
            (0.942, 0.942, 0.675, 0.60, 0.048, 0.70, 0.028, 0.065, {f_tip_bone: 1.0},                    1.000),
            (0.985, 0.985, 0.51,  0.44, 0.038, 0.80, 0.010, 0.000, {f_tip_bone: 1.0},                    1.000),
            (1.010, 1.010, 0.27,  0.22, 0.028, 0.89, 0.002, 0.000, {f_tip_bone: 1.0},                    1.000),
        ):
            r_out: List[int] = []
            for (ku, kz) in oct_f_coords:
                inner_wall = (ku < -0.85 and f_idx < 3) or (ku > 0.85 and f_idx > 0)
                if inner_wall:
                    wall_ao = 0.96 + 0.035 * min(1.0, max(0.0, (frac_d - 0.16) / 0.82))
                    ao_v = min(ao_f, wall_ao)
                else:
                    ao_v = ao_f
                r_out.append(builder.add_vert(_ring_pt(ku, kz, frac_d, frac_p, r_um, r_zm, z_arc, d_flat, p_pad, nail_pocket=nail_pk), w_f, tether=1.0, ao=ao_v))
            _bridge_uv_finger(prev_f, r_out)
            prev_f = r_out

        p_f_tip = f_base + f_dir * (1.020 * f_len) + f_z * (0.024 * f_len)
        c_f_tip = builder.add_vert(p_f_tip, {f_tip_bone: 1.0}, tether=1.0, ao=1.0)
        _add_q(c_f_tip, prev_f[7], prev_f[0], prev_f[1], force_palmar=is_plus_x)
        _add_q(c_f_tip, prev_f[1], prev_f[2], prev_f[3], force_palmar=is_plus_x)
        _add_q(c_f_tip, prev_f[3], prev_f[4], prev_f[5], force_palmar=(not is_plus_x))
        _add_q(c_f_tip, prev_f[5], prev_f[6], prev_f[7], force_palmar=(not is_plus_x))

    return base_ring, mid_ring


def _build_arm_and_hand(
    builder: _QuadCageBuilder,
    portal_ring: List[int],
    is_left: bool,
    rest: SkeletonRestPose,
    shirt_style: ShirtStyle,
) -> None:
    """Extrudes watertight deltoid -> bicep -> elbow -> forearm -> wrist -> palm -> 5 sculpted digits."""
    clav_b = BONE_INDEX["clavicle_L" if is_left else "clavicle_R"]
    uarm_b = BONE_INDEX["upper_arm_L" if is_left else "upper_arm_R"]
    larm_b = BONE_INDEX["lower_arm_L" if is_left else "lower_arm_R"]
    hand_b = BONE_INDEX["hand_L" if is_left else "hand_R"]
    t_b = BONE_INDEX["thumb_L" if is_left else "thumb_R"]
    i_b = BONE_INDEX["index_L" if is_left else "index_R"]
    m_b = BONE_INDEX["middle_L" if is_left else "middle_R"]
    r_b = BONE_INDEX["ring_L" if is_left else "ring_R"]
    p_b = BONE_INDEX["pinky_L" if is_left else "pinky_R"]

    sh_pos = rest.bone_heads[uarm_b].astype(np.float64)
    ax, up_v, fwd_z = _arm_ring_frame(rest.bone_dirs[uarm_b], is_left)
    ar = rest.arm_r
    ul = rest.uarm_len
    ll = rest.larm_len

    long_sleeve = shirt_style in (ShirtStyle.SUIT, ShirtStyle.DRESS_SHIRT, ShirtStyle.HOODIE)
    short_sleeve = (shirt_style == ShirtStyle.T_SHIRT)
    is_plus_x = (not is_left)  # Torso +X portal holds Rig R; torso -X portal holds Rig L

    oct_angles = [
        (-0.78, +0.72), (-1.00, 0.00), (-0.78, -0.72), (0.00, -1.00),
        (+0.78, -0.72), (+1.00, 0.00), (+0.78, +0.72), (0.00, +1.00),
    ]
    if not is_plus_x:
        oct_angles = [
            (-0.78, -0.72), (-1.00, 0.00), (-0.78, +0.72), (0.00, +1.00),
            (+0.78, +0.72), (+1.00, 0.00), (+0.78, -0.72), (0.00, -1.00),
        ]

    # Sturdy anatomical arm & sleeve silhouette compensating 8-gon Catmull-Clark shrinkage (~1.10x)
    elb_pos = sh_pos + ax * ul
    wri_pos = elb_pos + ax * ll
    if short_sleeve:
        arm_stations = [
            # Shoulder cap -> extended short-sleeve fabric cuff flare -> under-cuff bicep tuck -> bare arm
            (sh_pos + ax * (ul * 0.08), ar * 1.22, ar * 1.18, {uarm_b: 0.58, clav_b: 0.36, BONE_INDEX["spine_chest"]: 0.06}, 0.36, 0.52, 0.0, "sleeve", 1.0),
            (sh_pos + ax * (ul * 0.34), ar * 1.24, ar * 1.20, {uarm_b: 0.94, clav_b: 0.06}, 0.74, 0.28, 0.0, "sleeve", 1.0),
            (sh_pos + ax * (ul * 0.36), ar * 1.06, ar * 1.04, {uarm_b: 0.96, clav_b: 0.04}, 0.80, 0.14, 0.0, "limb_skin", 0.76),
            (sh_pos + ax * (ul * 0.66), ar * 1.07, ar * 1.05, {uarm_b: 0.97, larm_b: 0.03}, 0.86, 0.0, 0.25, "limb_skin", 1.0),
            (elb_pos, ar * 1.04, ar * 1.04, {uarm_b: 0.48, larm_b: 0.52}, 0.74, 0.0, 0.0, "limb_skin", 1.0),
            (elb_pos + ax * (ll * 0.32), ar * 1.03, ar * 1.01, {larm_b: 0.95, uarm_b: 0.05}, 0.84, 0.0, 0.14, "limb_skin", 1.0),
            (elb_pos + ax * (ll * 0.78), ar * 0.87, ar * 0.86, {larm_b: 0.92, hand_b: 0.08}, 0.88, 0.0, 0.0, "limb_skin", 1.0),
            (wri_pos, ar * 0.70, ar * 0.72, {larm_b: 0.35, hand_b: 0.65}, 0.86, 0.0, 0.0, "limb_skin", 1.0),
        ]
    elif long_sleeve:
        arm_stations = [
            # Full tailored coat/hoodie/shirt sleeve with flared wrist cuff + shadow tuck onto wrist
            (sh_pos + ax * (ul * 0.08), ar * 1.22, ar * 1.18, {uarm_b: 0.58, clav_b: 0.36, BONE_INDEX["spine_chest"]: 0.06}, 0.36, 0.52, 0.0, "sleeve", 1.0),
            (sh_pos + ax * (ul * 0.32), ar * 1.14, ar * 1.12, {uarm_b: 0.94, clav_b: 0.06}, 0.74, 0.24, 0.0, "sleeve", 1.0),
            (sh_pos + ax * (ul * 0.64), ar * 1.09, ar * 1.07, {uarm_b: 0.97, larm_b: 0.03}, 0.86, 0.0, 0.22, "sleeve", 1.0),
            (elb_pos, ar * 1.05, ar * 1.05, {uarm_b: 0.48, larm_b: 0.52}, 0.74, 0.0, 0.0, "sleeve", 1.0),
            (elb_pos + ax * (ll * 0.34), ar * 1.04, ar * 1.02, {larm_b: 0.95, uarm_b: 0.05}, 0.84, 0.0, 0.14, "sleeve", 1.0),
            (elb_pos + ax * (ll * 0.84), ar * 0.94, ar * 0.92, {larm_b: 0.92, hand_b: 0.08}, 0.88, 0.0, 0.0, "sleeve", 1.0),
            (elb_pos + ax * (ll * 0.87), ar * 0.75, ar * 0.76, {larm_b: 0.80, hand_b: 0.20}, 0.88, 0.0, 0.0, "limb_skin", 0.76),
            (wri_pos, ar * 0.68, ar * 0.72, {larm_b: 0.35, hand_b: 0.65}, 0.86, 0.0, 0.0, "limb_skin", 1.0),
        ]
    else:
        arm_stations = [
            # Bare sleeveless arm matching sturdy 2D arm silhouette
            (sh_pos + ax * (ul * 0.08), ar * 1.18, ar * 1.16, {uarm_b: 0.58, clav_b: 0.36, BONE_INDEX["spine_chest"]: 0.06}, 0.36, 0.50, 0.0, "limb_skin", 1.0),
            (sh_pos + ax * (ul * 0.30), ar * 1.10, ar * 1.08, {uarm_b: 0.94, clav_b: 0.06}, 0.74, 0.26, 0.0, "limb_skin", 1.0),
            (sh_pos + ax * (ul * 0.64), ar * 1.07, ar * 1.05, {uarm_b: 0.97, larm_b: 0.03}, 0.86, 0.0, 0.25, "limb_skin", 1.0),
            (elb_pos, ar * 1.04, ar * 1.04, {uarm_b: 0.48, larm_b: 0.52}, 0.74, 0.0, 0.0, "limb_skin", 1.0),
            (elb_pos + ax * (ll * 0.32), ar * 1.03, ar * 1.01, {larm_b: 0.95, uarm_b: 0.05}, 0.84, 0.0, 0.14, "limb_skin", 1.0),
            (elb_pos + ax * (ll * 0.78), ar * 0.86, ar * 0.85, {larm_b: 0.92, hand_b: 0.08}, 0.88, 0.0, 0.0, "limb_skin", 1.0),
            (wri_pos, ar * 0.69, ar * 0.72, {larm_b: 0.35, hand_b: 0.65}, 0.86, 0.0, 0.0, "limb_skin", 1.0),
        ]

    prev_ring = portal_ring
    b_sh_slot = 0 if is_left else 1
    b_el_slot = 2 if is_left else 3

    for idx_s, (c_pt, r_u, r_z, b_mix, teth, sh_b_w, el_b_w, zone, ao_base) in enumerate(arm_stations):
        ring: List[int] = []
        for (ku, kz) in oct_angles:
            pt = c_pt + up_v * (ku * r_u) + fwd_z * (kz * r_z)
            axilla_soft = 0.65 if (idx_s <= 1 and ku < -0.3) else 1.0
            el_b = el_b_w if (el_b_w > 0.0 and ku > 0.15) else 0.0
            b_vec = [0.0, 0.0, 0.0, 0.0]
            if sh_b_w > 0.0:
                b_vec[b_sh_slot] = sh_b_w * (0.72 if ku > -0.1 else 0.28)
            if el_b > 0.0:
                b_vec[b_el_slot] = el_b
            ao = min(ao_base, 0.93 if (idx_s == 0 and ku < -0.2) else 1.0)
            ring.append(builder.add_vert(pt, b_mix, tether=teth * axilla_soft, bulge=tuple(b_vec), ao=ao))
        builder.bridge_rings(prev_ring, ring, zone=zone)
        prev_ring = ring

    # ── Proportioned 5-Finger Watertight Hand (Palm -> Thumb + Index + Middle + Ring + Pinky) ──
    palm_len = ar * 0.96
    palm_w = ar * 0.72
    palm_t = ar * 0.29
    palm_base_p = wri_pos + ax * (palm_len * 0.24)
    palm_mid_p = wri_pos + ax * (palm_len * 0.64)
    palm_end_p = wri_pos + ax * palm_len
    w_hand = {hand_b: 1.0}

    def _make_palm_ring(c_pt: np.ndarray, s_u: float, s_z: float) -> List[int]:
        pts: List[int] = []
        for (ku, kz) in oct_angles:
            # Soft palmar hollow: inner +Z center indented subtly, knuckles arched gently
            z_cup = (0.04 * palm_t) if (kz > 0.5 and abs(ku) < 0.5) else 0.0
            pt = c_pt + up_v * (ku * palm_w * s_u) + fwd_z * (kz * palm_t * s_z + z_cup)
            pts.append(builder.add_vert(pt, w_hand, tether=0.92))
        return pts

    base_ring = _make_palm_ring(palm_base_p, 0.88, 1.05)
    mid_ring = _make_palm_ring(palm_mid_p, 1.02, 1.00)

    # Thumb socket on thenar radial wall (`base_ring -> mid_ring`)
    thumb_e_a = 5 if is_plus_x else 4
    thumb_e_b = 6 if is_plus_x else 5

    builder.bridge_rings(prev_ring, base_ring, zone="limb_skin")
    for i in range(8):
        j = (i + 1) % 8
        if i == thumb_e_a and j == thumb_e_b:
            continue
        builder.add_quad(base_ring[i], base_ring[j], mid_ring[j], mid_ring[i], zone="limb_skin")

    # Extrude 3-segment sculpted Thumb from thenar portal
    th_loop = [base_ring[thumb_e_a], base_ring[thumb_e_b], mid_ring[thumb_e_b], mid_ring[thumb_e_a]]
    th_base_c = np.mean([np.array(builder.verts[v]) for v in th_loop], axis=0)
    th_dir = rest.bone_dirs[t_b].astype(np.float64)
    th_len = ar * 0.72
    p_th0 = [np.array(builder.verts[v], dtype=np.float64) for v in th_loop]
    prev_th = th_loop
    for frac, rad_m, w_th in (
        (0.45, 0.86, {hand_b: 0.45, t_b: 0.55}),
        (0.84, 0.68, {t_b: 1.0}),
        (1.00, 0.46, {t_b: 1.0}),
    ):
        ring_t: List[int] = []
        for pv in p_th0:
            off = pv - th_base_c
            pt = th_base_c + th_dir * (frac * th_len) + off * (rad_m * 0.78)
            ring_t.append(builder.add_vert(pt, w_th, tether=0.92))
        builder.bridge_rings(prev_th, ring_t, zone="limb_skin")
        prev_th = ring_t
    builder.add_quad(prev_th[0], prev_th[1], prev_th[2], prev_th[3], zone="limb_skin")

    # Build 7x1 Distal Knuckle Arch (16 perimeter verts: 8 Front/RowA, 8 Back/RowB -> 4 finger portals + 3 thin webs!)
    # Positions across palm width u_frac (+1.0 radial index -> -1.0 ulnar pinky):
    u_cols = (0.94, 0.54, 0.44, 0.04, -0.06, -0.44, -0.54, -0.92)
    knu_fr: List[int] = []
    knu_bk: List[int] = []
    for k_c, uf in enumerate(u_cols):
        # Curved anatomical knuckle arch (middle sits slightly further distally + arched dorsally)
        arch_x = 0.08 * palm_len * (1.0 - uf * uf)
        z_t = palm_t * (0.92 if abs(uf) < 0.7 else 0.78)
        f_pt = palm_end_p + ax * arch_x + up_v * (uf * palm_w) + fwd_z * z_t
        b_pt = palm_end_p + ax * arch_x + up_v * (uf * palm_w) - fwd_z * z_t
        knu_fr.append(builder.add_vert(f_pt, w_hand, tether=0.92))
        knu_bk.append(builder.add_vert(b_pt, w_hand, tether=0.92))

    # Build helper interior vertices `(m1, m2)` inside `(mid_ring -> knu_ring)` for each `1->3` quad expansion
    def _add_mids(va: int, vb: int, vc0: int, vc3: int) -> Tuple[int, int]:
        pa, pb = np.array(builder.verts[va]), np.array(builder.verts[vb])
        pc0, pc3 = np.array(builder.verts[vc0]), np.array(builder.verts[vc3])
        m1 = builder.add_vert(0.45 * (0.68 * pa + 0.32 * pb) + 0.55 * (0.68 * pc0 + 0.32 * pc3), w_hand, tether=0.92)
        m2 = builder.add_vert(0.45 * (0.32 * pa + 0.68 * pb) + 0.55 * (0.32 * pc0 + 0.68 * pc3), w_hand, tether=0.92)
        return m1, m2

    if is_plus_x:
        # +X portal mid_ring consecutive order: [5(top), 6(top-fr), 7(mid-fr), 0(bot-fr), 1(bot), 2(bot-bk), 3(mid-bk), 4(top-bk)]
        m_f01, m_f02 = _add_mids(mid_ring[5], mid_ring[6], knu_fr[0], knu_fr[3])
        _bridge_edge_1_to_3(builder, mid_ring[5], mid_ring[6], knu_fr[0], knu_fr[1], knu_fr[2], knu_fr[3], m_f01, m_f02, "limb_skin")
        builder.add_quad(mid_ring[6], mid_ring[7], knu_fr[4], knu_fr[3], zone="limb_skin")
        m_f11, m_f12 = _add_mids(mid_ring[7], mid_ring[0], knu_fr[4], knu_fr[7])
        _bridge_edge_1_to_3(builder, mid_ring[7], mid_ring[0], knu_fr[4], knu_fr[5], knu_fr[6], knu_fr[7], m_f11, m_f12, "limb_skin")
        builder.add_quad(mid_ring[0], mid_ring[1], knu_bk[7], knu_fr[7], zone="limb_skin")
        m_b11, m_b12 = _add_mids(mid_ring[1], mid_ring[2], knu_bk[7], knu_bk[4])
        _bridge_edge_1_to_3(builder, mid_ring[1], mid_ring[2], knu_bk[7], knu_bk[6], knu_bk[5], knu_bk[4], m_b11, m_b12, "limb_skin")
        builder.add_quad(mid_ring[2], mid_ring[3], knu_bk[3], knu_bk[4], zone="limb_skin")
        m_b01, m_b02 = _add_mids(mid_ring[3], mid_ring[4], knu_bk[3], knu_bk[0])
        _bridge_edge_1_to_3(builder, mid_ring[3], mid_ring[4], knu_bk[3], knu_bk[2], knu_bk[1], knu_bk[0], m_b01, m_b02, "limb_skin")
        builder.add_quad(mid_ring[4], mid_ring[5], knu_fr[0], knu_bk[0], zone="limb_skin")

        finger_specs = (
            ([knu_fr[0], knu_fr[1], knu_bk[1], knu_bk[0]], i_b, ar * 0.84, 0.02),
            ([knu_fr[2], knu_fr[3], knu_bk[3], knu_bk[2]], m_b, ar * 0.92, 0.00),
            ([knu_fr[4], knu_fr[5], knu_bk[5], knu_bk[4]], r_b, ar * 0.85, -0.01),
            ([knu_fr[6], knu_fr[7], knu_bk[7], knu_bk[6]], p_b, ar * 0.68, -0.03),
        )
        for w_c in (1, 3, 5):
            builder.add_quad(knu_fr[w_c], knu_fr[w_c + 1], knu_bk[w_c + 1], knu_bk[w_c], zone="limb_skin")
    else:
        # Right mid_ring consecutive order: [5(top), 6(top-bk), 7(mid-bk), 0(bot-bk), 1(bot), 2(bot-fr), 3(mid-fr), 4(top-fr)]
        m_b01, m_b02 = _add_mids(mid_ring[5], mid_ring[6], knu_bk[0], knu_bk[3])
        _bridge_edge_1_to_3(builder, mid_ring[5], mid_ring[6], knu_bk[0], knu_bk[1], knu_bk[2], knu_bk[3], m_b01, m_b02, "limb_skin")
        builder.add_quad(mid_ring[6], mid_ring[7], knu_bk[4], knu_bk[3], zone="limb_skin")
        m_b11, m_b12 = _add_mids(mid_ring[7], mid_ring[0], knu_bk[4], knu_bk[7])
        _bridge_edge_1_to_3(builder, mid_ring[7], mid_ring[0], knu_bk[4], knu_bk[5], knu_bk[6], knu_bk[7], m_b11, m_b12, "limb_skin")
        builder.add_quad(mid_ring[0], mid_ring[1], knu_fr[7], knu_bk[7], zone="limb_skin")
        m_f11, m_f12 = _add_mids(mid_ring[1], mid_ring[2], knu_fr[7], knu_fr[4])
        _bridge_edge_1_to_3(builder, mid_ring[1], mid_ring[2], knu_fr[7], knu_fr[6], knu_fr[5], knu_fr[4], m_f11, m_f12, "limb_skin")
        builder.add_quad(mid_ring[2], mid_ring[3], knu_fr[3], knu_fr[4], zone="limb_skin")
        m_f01, m_f02 = _add_mids(mid_ring[3], mid_ring[4], knu_fr[3], knu_fr[0])
        _bridge_edge_1_to_3(builder, mid_ring[3], mid_ring[4], knu_fr[3], knu_fr[2], knu_fr[1], knu_fr[0], m_f01, m_f02, "limb_skin")
        builder.add_quad(mid_ring[4], mid_ring[5], knu_bk[0], knu_fr[0], zone="limb_skin")

        finger_specs = (
            ([knu_bk[0], knu_bk[1], knu_fr[1], knu_fr[0]], i_b, ar * 0.84, 0.02),
            ([knu_bk[2], knu_bk[3], knu_fr[3], knu_fr[2]], m_b, ar * 0.92, 0.00),
            ([knu_bk[4], knu_bk[5], knu_fr[5], knu_fr[4]], r_b, ar * 0.85, -0.01),
            ([knu_bk[6], knu_bk[7], knu_fr[7], knu_fr[6]], p_b, ar * 0.68, -0.03),
        )
        for w_c in (1, 3, 5):
            builder.add_quad(knu_bk[w_c], knu_bk[w_c + 1], knu_fr[w_c + 1], knu_fr[w_c], zone="limb_skin")

    # Extrude all 4 articulated digits (3 rings -> smoothly rounded fingertip cap!)
    for loop, f_bone, f_len, u_drift in finger_specs:
        pts_l = [np.array(builder.verts[v], dtype=np.float64) for v in loop]
        f_base = np.mean(pts_l, axis=0)
        prev_f = loop
        for frac, rad_m, w_f in (
            (0.42, 0.90, {hand_b: 0.25, f_bone: 0.75}),
            (0.84, 0.74, {f_bone: 1.0}),
            (1.00, 0.50, {f_bone: 1.0}),
        ):
            r_out: List[int] = []
            for pv in pts_l:
                off = pv - f_base
                pt = f_base + ax * (frac * f_len) + off * rad_m + up_v * (u_drift * frac * f_len)
                r_out.append(builder.add_vert(pt, w_f, tether=0.94))
            builder.bridge_rings(prev_f, r_out, zone="limb_skin")
            prev_f = r_out
        builder.add_quad(prev_f[0], prev_f[1], prev_f[2], prev_f[3], zone="limb_skin")


def _build_leg_and_foot(
    builder: _QuadCageBuilder,
    portal_ring: List[int],
    is_left: bool,
    rest: SkeletonRestPose,
) -> None:
    """Extrudes watertight 6-gon thigh -> knee -> calf -> ankle -> sculpted shoe -> flat sole cap."""
    t_b = BONE_INDEX["thigh_L" if is_left else "thigh_R"]
    s_b = BONE_INDEX["shin_L" if is_left else "shin_R"]
    f_b = BONE_INDEX["foot_L" if is_left else "foot_R"]
    pel_b = BONE_INDEX["pelvis"]

    hp = rest.bone_heads[t_b].astype(np.float64)
    lr = rest.leg_r
    ul = rest.uleg_len
    ll = rest.lleg_len

    # Reconstruct 6 angles from actual portal vertex XY/XZ offsets so bridging never twists!
    hp_c = np.mean([np.array(builder.verts[v], dtype=np.float64) for v in portal_ring], axis=0)
    ang_pts = [np.array(builder.verts[v], dtype=np.float64) - hp_c for v in portal_ring]
    hex_uv = []
    for dp in ang_pts:
        ln = max(1e-5, math.hypot(dp[0], dp[2]))
        hex_uv.append((dp[0] / ln, dp[2] / ln))

    kp = hp + np.array([0.0, -ul, 0.0], dtype=np.float64)
    ap = kp + np.array([0.0, -ll, 0.0], dtype=np.float64)

    stations = [
        (hp + np.array([0.0, -ul * 0.14, 0.0]), lr * 1.28, lr * 1.26, {t_b: 0.72, pel_b: 0.28}, 0.34, "pants", 1.0),
        (hp + np.array([0.0, -ul * 0.56, 0.0]), lr * 1.12, lr * 1.12, {t_b: 0.95, s_b: 0.05}, 0.78, "pants", 1.0),
        (kp, lr * 1.02, lr * 1.02, {t_b: 0.50, s_b: 0.50}, 0.45, "pants", 1.0),
        (kp + np.array([0.0, -ll * 0.34, 0.0]), lr * 1.06, lr * 1.08, {s_b: 0.94, t_b: 0.06}, 0.80, "pants", 1.0),
        (kp + np.array([0.0, -ll * 0.82, 0.0]), lr * 0.94, lr * 0.94, {s_b: 0.92, f_b: 0.08}, 0.86, "pants", 1.0),
        (kp + np.array([0.0, -ll * 0.85, 0.0]), lr * 0.78, lr * 0.80, {s_b: 0.75, f_b: 0.25}, 0.88, "shoe", 0.78),
        (ap, lr * 0.76, lr * 0.84, {s_b: 0.40, f_b: 0.60}, 0.88, "shoe", 1.0),
    ]

    prev_ring = portal_ring
    for c_pt, rx, rz, w_mix, teth, zone, ao_l in stations:
        ring: List[int] = []
        for (ux, uz) in hex_uv:
            pt = c_pt + np.array([ux * rx, 0.0, uz * rz], dtype=np.float64)
            ring.append(builder.add_vert(pt, w_mix, tether=teth, ao=ao_l))
        builder.bridge_rings(prev_ring, ring, zone=zone)
        prev_ring = ring

    # Extrude Shoe downward then forward into toe box, preserving exact hex vertex loop!
    sole_y = ap[1] - lr * 0.92
    # Instep ring just above sole (flares forward in +Z)
    instep_ring: List[int] = []
    toe_ring: List[int] = []
    w_f = {f_b: 1.0}
    for (ux, uz) in hex_uv:
        zf = uz * (lr * (1.85 if uz > 0 else 0.95)) + lr * 0.55
        instep_ring.append(builder.add_vert([ap[0] + ux * (lr * 0.76), sole_y + lr * 0.42, zf], w_f, tether=0.95))
        zf_t = uz * (lr * (2.55 if uz > 0 else 0.95)) + lr * 0.78
        toe_ring.append(builder.add_vert([ap[0] + ux * (lr * 0.72), sole_y, zf_t], w_f, tether=0.96))

    builder.bridge_rings(prev_ring, instep_ring, zone="shoe")
    builder.bridge_rings(instep_ring, toe_ring, zone="shoe_sole")
    # Flat watertight sole cap (6-gon -> 2 quads `[0,1,2,3]` and `[3,4,5,0]`!)
    builder.add_quad(toe_ring[0], toe_ring[1], toe_ring[2], toe_ring[3], zone="shoe_sole")
    builder.add_quad(toe_ring[3], toe_ring[4], toe_ring[5], toe_ring[0], zone="shoe_sole")


def _build_neck_and_head(
    builder: _QuadCageBuilder,
    neck_loop: List[int],
    rest: SkeletonRestPose,
    config: Any,
) -> None:
    """Extrudes an anatomical trapezius-to-submental neck smoothly into a 3D FaceShape cranium."""
    sc_b = BONE_INDEX["spine_chest"]
    nk_b = BONE_INDEX["neck"]
    hd_b = BONE_INDEX["head"]

    tw, th = rest.torso_w, rest.torso_h
    hw, hh = rest.head_w, rest.head_h
    head_cy = compute_head_center_y(rest)
    chin_y = head_cy - hh * 0.50
    nose_scale = float(getattr(config, "nose_scale", 1.0))
    fshape = getattr(config, "face_shape", FaceShape.OVAL)
    shape_name = fshape.value if hasattr(fshape, "value") else str(fshape).lower()

    oct_angles = [
        (-1.00, 0.00), (-0.72, 0.72), (0.00, 1.00), (0.72, 0.72),
        (1.00, 0.00), (0.72, -0.72), (0.00, -1.00), (-0.72, -0.72),
    ]

    # Cervical column radii sloping cleanly from trapezius flare up into a smooth submental/occipital cradle
    nx_col = max(tw * 0.185, hw * 0.192)
    nx_mid = max(tw * 0.136, hw * 0.144)
    nx_sub = max(tw * 0.150, hw * 0.158)
    hx_r = hw * 0.485
    hz_r = hw * 0.430

    iso_span = min(0.84, 0.90 * hw / max(1e-4, hh))

    def _face_uv(vx: float, vy: float) -> Tuple[float, float]:
        fu0, fv0, fu1, fv1 = UV_FACE_BOX
        fu_c, fv_c = 0.5 * (fu0 + fu1), 0.5 * (fv0 + fv1)
        u = fu_c + (vx / max(1e-4, hw)) * (fu1 - fu0) * iso_span
        v = fv_c + ((head_cy - vy) / max(1e-4, hw)) * (fv1 - fv0) * iso_span
        return (max(fu0 + 0.004, min(fu1 - 0.004, u)), max(fv0 + 0.004, min(fv1 - 0.004, v)))

    # Neck & submental rings use high tether & smooth C1 spacing to bend cleanly during head tilt/yaw without folding
    neck_rings_spec = [
        # (front_y, nape_y, rx, rz, z_shift, bone_mix, tether)
        (th * 0.490, th * 0.522, nx_col, nx_col * 0.88, -hz_r * 0.10, {sc_b: 0.45, nk_b: 0.50, hd_b: 0.05}, 0.88),
        (chin_y - hh * 0.058, chin_y - hh * 0.012, nx_mid, nx_mid * 0.93, -hz_r * 0.14, {nk_b: 0.62, hd_b: 0.26, sc_b: 0.12}, 0.90),
        (chin_y - hh * 0.020, chin_y + hh * 0.045, nx_sub, nx_sub * 0.98, -hz_r * 0.06, {nk_b: 0.34, hd_b: 0.66}, 0.94),
    ]

    prev_ring = neck_loop
    for front_y, nape_y, rx_n, rz_n, z_sh, w_mix, teth in neck_rings_spec:
        ring: List[int] = []
        for ux, uz in oct_angles:
            back_t = 0.5 * (1.0 - uz)  # 0 at front throat (+1), 1 at back nape (-1)
            y_pos = front_y + (nape_y - front_y) * back_t
            ring.append(builder.add_vert((ux * rx_n, y_pos, uz * rz_n + z_sh), w_mix, tether=teth))
        builder.bridge_rings(prev_ring, ring, zone="neck_skin")
        prev_ring = ring

    # Cranial stations parameterized via st in [-1 crown .. +1 chin]: natural rounded mandible, sculpted zygoma, balanced temples
    head_rings_spec = [
        # (st, y_floor, jaw_up, ct_floor, rx_sc, rzf_sc, rzb_sc, z_sh, bone_mix, tether, nose_bump)
        (0.84, chin_y + hh * 0.010, hh * 0.066, 0.65, 1.02, 0.88, 1.02, hz_r * 0.02, {hd_b: 0.90, nk_b: 0.10}, 0.96, 0.0),
        (0.54, None, hh * 0.032, 0.89, 0.97, 0.90, 1.04, hz_r * 0.01, {hd_b: 0.98, nk_b: 0.02}, 0.98, 0.018 * nose_scale),
        (0.12, None, 0.0, 0.98, 0.98, 0.90, 1.07, 0.0, {hd_b: 1.0}, 0.98, 0.105 * nose_scale),
        (-0.34, None, 0.0, 0.92, 0.94, 0.92, 1.05, -hz_r * 0.02, {hd_b: 1.0}, 0.98, 0.022 * nose_scale),
        (-0.76, None, 0.0, 0.64, 0.91, 0.94, 1.02, -hz_r * 0.04, {hd_b: 1.0}, 0.98, 0.0),
    ]

    prev_uvs: Optional[List[Tuple[float, float]]] = None
    for st_v, y_floor, jaw_up, ct_floor, rx_sc, rzf_sc, rzb_sc, z_sh, w_mix, teth, nose_b in head_rings_spec:
        ring = []
        ring_uvs: List[Tuple[float, float]] = []
        ct_geom = math.sqrt(max(0.10, 1.0 - float(st_v) * float(st_v)))
        ct_ring = max(ct_floor, ct_geom)
        mod, y_term = _eval_face_shape_mod(shape_name, st_v, ct_ring)
        for idx_k, (ux, uz) in enumerate(oct_angles):
            y_pos = head_cy - y_term * (hh * 0.50)
            if y_floor is not None:
                y_pos = max(float(y_floor), y_pos)
            y_pos += jaw_up * (1.0 - max(0.0, uz)) * 0.72

            jaw_lat = 1.0 + (0.08 * abs(ux) if st_v > 0.65 else 0.0)
            pt_x = ux * ct_ring * hx_r * mod * rx_sc * jaw_lat
            rz_dir = rzf_sc if uz >= 0.0 else rzb_sc
            pt_z = uz * ct_ring * hz_r * (0.76 + 0.24 * mod) * rz_dir + z_sh + (nose_b * hw * 0.16 if idx_k == 2 else 0.0)
            ring.append(builder.add_vert((pt_x, y_pos, pt_z), w_mix, tether=teth))
            ring_uvs.append(_face_uv(pt_x, y_pos))

        if prev_uvs is not None:
            for i in range(8):
                j = (i + 1) % 8
                if i in (0, 1, 2, 3):
                    q_uv = [prev_uvs[i], prev_uvs[j], ring_uvs[j], ring_uvs[i]]
                    builder.add_quad(prev_ring[i], prev_ring[j], ring[j], ring[i], zone="face", uvs=q_uv)
                else:
                    builder.add_quad(prev_ring[i], prev_ring[j], ring[j], ring[i], zone="head_skin")
        else:
            # First cranial ring above neck blends submental underside smoothly into head skin
            for i in range(8):
                j = (i + 1) % 8
                builder.add_quad(prev_ring[i], prev_ring[j], ring[j], ring[i], zone="head_skin")

        prev_ring = ring
        prev_uvs = ring_uvs

    # Closed Crown Cap positioned slightly aft of midline matching parietal/occipital skull volume
    crown_y = head_cy + hh * 0.50
    crown_c = builder.add_vert((0.0, crown_y, -hz_r * 0.06), {hd_b: 1.0}, tether=0.98)
    for k0 in (0, 2, 4, 6):
        k1 = (k0 + 1) % 8
        k2 = (k0 + 2) % 8
        builder.add_quad(prev_ring[k0], prev_ring[k1], prev_ring[k2], crown_c, zone="head_skin")


def _compile_quad_manifold_data(
    builder: _QuadCageBuilder,
    rest: SkeletonRestPose,
    subdiv_levels: int = 2,
    smooth_interior_uvs: bool = False,
) -> WatertightHumanoidData:
    """Refines `builder` via Catmull-Clark and compiles DQS/XPBD physics & GPU render arrays."""
    sub = builder
    for _ in range(max(0, min(3, int(subdiv_levels)))):
        sub = _subdivide_catmull_clark(sub, smooth_interior_uvs=smooth_interior_uvs)

    b_err, nm_err = sub.count_topology_errors()
    sim_verts = np.asarray(sub.verts, dtype=np.float32)
    n_sim = len(sim_verts)
    sim_quads = np.asarray(sub.quads, dtype=np.int32)

    # Convert quads -> sim triangles & extract unique welded structural + diagonal shear edges for XPBD
    sim_tris_list: List[Tuple[int, int, int]] = []
    edge_dict: Dict[Tuple[int, int], float] = {}
    teth_arr = np.asarray(sub.tethers, dtype=np.float32)

    def _reg_edge(a: int, b: int, stiffness_mul: float = 1.0) -> None:
        key = (a, b) if a < b else (b, a)
        comp_base = 0.0005 + 0.012 * (1.0 - min(teth_arr[a], teth_arr[b]))
        val = comp_base / max(0.1, stiffness_mul)
        if key not in edge_dict or val < edge_dict[key]:
            edge_dict[key] = val

    for a, b, c, d in sim_quads:
        sim_tris_list.append((a, b, c))
        sim_tris_list.append((a, c, d))
        _reg_edge(a, b, 1.0)
        _reg_edge(b, c, 1.0)
        _reg_edge(c, d, 1.0)
        _reg_edge(d, a, 1.0)
        _reg_edge(a, c, 0.35)
        _reg_edge(b, d, 0.35)

    sim_tris = np.asarray(sim_tris_list, dtype=np.int32)
    edges_list = sorted(edge_dict.keys())
    edge_pairs = np.asarray(edges_list, dtype=np.int32)
    d_vecs = sim_verts[edge_pairs[:, 0]] - sim_verts[edge_pairs[:, 1]]
    edge_rest_len = np.linalg.norm(d_vecs, axis=1).astype(np.float32)
    edge_compliance = np.asarray([edge_dict[k] for k in edges_list], dtype=np.float32)

    # Top-4 normalized bone weights per vertex
    bone_ids = np.zeros((n_sim, 4), dtype=np.int32)
    bone_weights = np.zeros((n_sim, 4), dtype=np.float32)
    for vi, wdict in enumerate(sub.weights):
        items = sorted(wdict.items(), key=lambda kv: -kv[1])[:4]
        tot = sum(w for _, w in items) or 1.0
        for slot, (bi, bw) in enumerate(items):
            bone_ids[vi, slot] = bi
            bone_weights[vi, slot] = bw / tot

    # Build render vertex table splitting ONLY across UV seams while emitting CW winding for GL3DRenderer
    ren_map: Dict[Tuple[int, int, int], int] = {}
    ren_sim_idx: List[int] = []
    ren_uvs: List[Tuple[float, float]] = []
    ren_cols: List[Tuple[float, float, float, float]] = []
    ren_tris: List[Tuple[int, int, int]] = []
    ao_arr = np.asarray(sub.ao, dtype=np.float32)

    for fi, (a, b, c, d) in enumerate(sub.quads):
        uvs_f = sub.quad_uvs[fi]
        is_sk = bool(sub.quad_skin[fi])
        r_idx = []
        for sim_v, (u, v) in zip((a, b, c, d), uvs_f):
            key = (int(sim_v), int(round(u * 4096.0)), int(round(v * 4096.0)))
            rv = ren_map.get(key)
            if rv is None:
                rv = len(ren_sim_idx)
                ren_map[key] = rv
                ren_sim_idx.append(int(sim_v))
                ren_uvs.append((float(u), float(v)))
                ao_c = float(ao_arr[sim_v])
                if is_sk:
                    occ = max(0.0, 1.0 - ao_c)
                    ren_cols.append((1.0 - occ * 0.62, 1.0 - occ * 0.86, 1.0 - occ * 0.96, 1.0))
                else:
                    ren_cols.append((ao_c, ao_c, ao_c, 1.0))
            r_idx.append(rv)
        r0, r1, r2, r3 = r_idx
        ren_tris.append((r0, r2, r1))
        ren_tris.append((r0, r3, r2))

    sim_normals = _compute_vertex_normals_np(sim_verts, sim_tris)
    bulge_arr = np.asarray(sub.bulges, dtype=np.float32)

    return WatertightHumanoidData(
        rest_pose=rest,
        sim_verts=sim_verts,
        sim_normals=sim_normals,
        sim_quads=sim_quads,
        sim_tris=sim_tris,
        edge_pairs=edge_pairs,
        edge_rest_len=edge_rest_len,
        edge_compliance=edge_compliance,
        bone_ids=bone_ids,
        bone_weights=bone_weights,
        tether_stiffness=teth_arr,
        bulge_weights=bulge_arr,
        render_sim_idx=np.asarray(ren_sim_idx, dtype=np.int32),
        render_uvs=np.asarray(ren_uvs, dtype=np.float32),
        render_colors=np.asarray(ren_cols, dtype=np.float32),
        render_tris=np.asarray(ren_tris, dtype=np.uint32),
        boundary_edges=b_err,
        non_manifold_edges=nm_err,
    )


def _resolve_effective_shirt_style(config: Any) -> ShirtStyle:
    """Resolves compositional `outer_layer` / `sleeve_length` into an effective `ShirtStyle` for 3D topology."""
    if config is None:
        return ShirtStyle.T_SHIRT
    base = config.effective_shirt_style() if hasattr(config, "effective_shirt_style") else getattr(config, "shirt_style", ShirtStyle.T_SHIRT)
    slv = str(getattr(config, "sleeve_length", "auto") or "auto").strip().lower()
    if slv == "auto":
        return base
    if slv == "sleeveless":
        return ShirtStyle.TANK_TOP
    if slv in ("cap", "short"):
        return ShirtStyle.T_SHIRT
    if slv in ("three_quarter", "long", "rolled"):
        return base if base in (ShirtStyle.SUIT, ShirtStyle.DRESS_SHIRT, ShirtStyle.HOODIE) else ShirtStyle.DRESS_SHIRT
    return base


def _compute_hybrid_sleeve_and_wrist_dist(rest: SkeletonRestPose, shirt_style: ShirtStyle) -> Tuple[float, float]:
    """Computes `(sleeve_end_dist, wrist_dist)` using the exact bare-arm wrist pivot so hands/IK match 1:1."""
    ul, ll, ar = rest.uarm_len, rest.larm_len, rest.arm_r
    ll_raw = float(rest.larm_len_raw) if float(rest.larm_len_raw) > 0.0 else ll
    delta_wri = ll - ll_raw
    long_sleeve = shirt_style in (ShirtStyle.SUIT, ShirtStyle.DRESS_SHIRT, ShirtStyle.HOODIE)
    bare_ar = (ar / 1.03 * 0.98) if long_sleeve else ar
    bare_sh = bare_ar * 2.0
    setback = min(ll_raw * 0.25, max(bare_sh * 0.47 * 1.05, bare_sh * 0.56))
    wri_dist = max(ul + ll * 0.45, ul + ll_raw - setback + delta_wri)
    if shirt_style == ShirtStyle.SUIT:
        # Tailored suit jacket ends at the wrist bone; peeking white dress-shirt cuff (+0.165r) reaches right to wrist crease!
        sleeve_dist = max(ul + ar * 2.0, wri_dist - ar * 0.095)
        return sleeve_dist, wri_dist
    if long_sleeve:
        # Dress shirt & hoodie sleeves reach cleanly right to the wrist crease (zero bare wrist strip, zero palm crush)
        sleeve_dist = max(ul + ar * 2.0, wri_dist + ar * 0.065)
        return sleeve_dist, wri_dist
    return wri_dist, wri_dist


def _compute_hybrid_arm_end_dist(rest: SkeletonRestPose, shirt_style: ShirtStyle) -> float:
    """Computes rest arm end distance from shoulder aligning 3D sleeve termination cleanly inside 2.5D cuff/wrist."""
    return _compute_hybrid_sleeve_and_wrist_dist(rest, shirt_style)[0]


def _eval_long_sleeve_radii(
    s: float,
    shirt_style: ShirtStyle,
    m_arm: float = 0.88,
) -> Tuple[float, float, float, float]:
    """C2-smooth anatomically contoured sleeve `(r_top, r_bot, r_z, z_shift)` locked to portal (0) and cuff (1)."""
    s = max(0.0, min(1.0, float(s)))
    ss = s * s * (3.0 - 2.0 * s)

    if shirt_style == ShirtStyle.SUIT:
        r_top0, r_bot0, r_z0 = 0.935, 0.900, 0.905
        r_end, z_end = 0.695, 0.640
    elif shirt_style == ShirtStyle.DRESS_SHIRT:
        r_top0, r_bot0, r_z0 = 0.915, 0.880, 0.885
        r_end, z_end = 0.610, 0.560
    else:  # HOODIE
        r_top0, r_bot0, r_z0 = 0.940, 0.905, 0.910
        r_end, z_end = 0.630, 0.575

    # Clean straight tailored cloth taper (zero bicep/tricep bumps, zero deltoid dent, zero elbow pinch)
    tc = 0.72 * s + 0.28 * ss
    r_top = r_top0 - (r_top0 - r_end) * tc
    r_bot = r_bot0 - (r_bot0 - r_end) * tc
    r_z = r_z0 - (r_z0 - z_end) * tc
    z_shift = 0.0

    if shirt_style == ShirtStyle.HOODIE and s > 0.78:
        u_g = (s - 0.78) / 0.22
        g = 0.018 * (u_g * u_g * (3.0 - 2.0 * u_g))
        r_top -= g
        r_bot -= g
        r_z -= g * 0.92

    return r_top, r_bot, r_z, z_shift


def _compute_torso_profile_envelope(
    config: Any,
    sh_x_2d: float,
    td_base: float,
    cc_t: float = 1.055,
) -> Tuple[float, float, float, float, float, float, float, float, float, float, float, float]:
    """Computes garment- and body-aware 3D torso half-widths and Z-depths (chest, waist, hip, hem, bottom-turn).

    Shared between `build_connected_torso_arms` and `build_connected_legs` so trousers always nest
    cleanly inside the garment hem without flared skirt silhouettes or cloth-through-trouser clipping.
    """
    shirt_style = getattr(config, "shirt_style", ShirtStyle.T_SHIRT)
    body_type = getattr(config, "body_type", None)
    cid = getattr(config, "character_id", "")
    is_slim = (body_type == BodyType.SLIM and cid != "punk")
    is_child = (body_type == BodyType.CHILD or cid == "child")
    is_fem = (resolve_body_sex(config) == "female")
    is_hoodie = (shirt_style == ShirtStyle.HOODIE)
    is_tank = (shirt_style == ShirtStyle.TANK_TOP)
    is_tailored = shirt_style in (ShirtStyle.SUIT, ShirtStyle.DRESS_SHIRT)

    if is_tank:
        # Full human athletic torso (Chest/BiDeltoid ~0.72-0.76, sculpted waist, solid hips)
        r_chest = 0.905 if is_slim else (0.915 if is_child else 0.925)
        r_waist = 0.800 if is_slim else (0.875 if is_child else 0.845)
        r_hip = 0.890 if is_slim else (0.895 if is_child else 0.885)
        r_hem = 0.895 if is_slim else (0.898 if is_child else 0.890)
        hem_turn = 0.978
        zf_w, zb_w = 0.408, 0.378
        zf_h, zb_h = 0.436, 0.484
        zf_b, zb_b = 0.438, 0.486
    elif is_hoodie:
        # Relaxed pullover with full ribcage and clean ribbed-waistband cinch
        r_chest = 0.950
        r_waist = 0.910
        r_hip = 0.915
        r_hem = 0.885
        hem_turn = 0.975
        zf_w, zb_w = 0.456, 0.436
        zf_h, zb_h = 0.464, 0.492
        zf_b, zb_b = 0.450, 0.478
    elif is_tailored:
        # Tailored jacket/shirt: full structured chest -> clean waist taper -> grounded hip drape
        r_chest = 0.924 if is_slim else (0.930 if is_child else 0.945)
        r_waist = 0.812 if is_slim else (0.895 if is_child else 0.870)
        r_hip = 0.934 if is_slim else (0.925 if is_child else 0.935)
        r_hem = 0.938 if is_slim else (0.930 if is_child else 0.942)
        hem_turn = 0.982
        zf_w, zb_w = 0.436, 0.406
        zf_h, zb_h = 0.448, 0.488
        zf_b, zb_b = 0.452, 0.492
    else:
        # Everyday casual T-shirt: natural human chest, subtle waist, grounded hips
        r_chest = 0.910 if is_slim else (0.925 if is_child else 0.935)
        r_waist = 0.818 if is_slim else (0.895 if is_child else 0.865)
        r_hip = 0.910 if is_slim else (0.915 if is_child else 0.915)
        r_hem = 0.915 if is_slim else (0.918 if is_child else 0.918)
        hem_turn = 0.980
        zf_w, zb_w = 0.426, 0.394
        zf_h, zb_h = 0.442, 0.482
        zf_b, zb_b = 0.446, 0.486

    # Phase 134 / 135 / 138: Pixar female high-waist hourglass silhouette (natural ribcage + cinched waist + smooth hip sweep)
    if is_fem and not is_child:
        r_chest *= 0.985
        r_waist *= 0.905
        r_hip *= 1.080
        r_hem *= 1.068

    # Apply independent Phase 2 torso proportion ratios relative to shoulder_width (already baked into sh_x_2d)
    sh_mul = max(0.75, min(1.35, float(getattr(config, "shoulder_width", 1.0))))
    ch_mul = max(0.75, min(1.35, float(getattr(config, "chest_width", 1.0))))
    wa_mul = max(0.70, min(1.35, float(getattr(config, "waist_width", 1.0))))
    hi_mul = max(0.75, min(1.35, float(getattr(config, "hip_width", 1.0))))
    # Keep chest/waist/hip strictly within fold-free anatomical bounds relative to shoulder portal width
    # (100% identity when ch_mul == wa_mul == hi_mul == sh_mul == 1.0; prevents ribcage-to-axilla shelf folds)
    ch_lo = 0.84 if is_fem else (0.86 if is_tank else 0.85)
    ch_hi = 0.965
    r_ch_eff = max(ch_lo, min(ch_hi, r_chest * (ch_mul / sh_mul)))
    r_wa_eff = max(0.65 if is_fem else 0.72, min(1.06, r_waist * (wa_mul / sh_mul)))
    r_hi_eff = max(0.74, min(1.19 if is_fem else 1.15, r_hip * (hi_mul / sh_mul)))
    r_he_eff = max(0.74, min(1.18 if is_fem else 1.15, r_hem * (hi_mul / sh_mul)))
    hw_chest = sh_x_2d * r_ch_eff * cc_t
    hw_waist = sh_x_2d * r_wa_eff * cc_t
    hw_hip = sh_x_2d * r_hi_eff * cc_t
    hw_hem = sh_x_2d * r_he_eff * cc_t
    return (
        hw_chest, hw_waist, hw_hip, hw_hem, hem_turn,
        td_base * zf_w, td_base * zb_w,
        td_base * zf_h, td_base * zb_h,
        td_base * zf_b, td_base * zb_b,
        0.515 * td_base,
    )


def build_connected_torso_arms(
    config: Any, scale_factor: float = 100.0, subdiv_levels: int = 2,
) -> ConnectedTorsoArmsData:
    """Builds a closed watertight connected torso+arms manifold matching exact 2.5D silhouettes and cuffs."""
    rest = _compute_rest_skeleton(scale_factor, config, a_pose_deg=42.0)
    bp = config.get_body_params() if hasattr(config, "get_body_params") else {
        "torso_w": 1.0, "torso_h": 1.0, "head_scale": 1.0, "arm_len": 1.0, "leg_len": 1.0, "limb_thick": 1.0,
    }
    tw_2d = 0.58 * float(scale_factor) * float(bp.get("torso_w", 1.0))
    th = rest.torso_h
    shirt_style = _resolve_effective_shirt_style(config)
    is_hoodie = (shirt_style == ShirtStyle.HOODIE)
    slope_drop, neck_half, sh_x_2d, waist_ratio, hem_ratio, _, _, _ = _get_shoulder_specs(tw_2d, th, 0.0, config)
    hem_x = sh_x_2d * (max(hem_ratio, 0.96) * 0.984 if is_hoodie else hem_ratio)
    waist_x = sh_x_2d * (max(waist_ratio, 0.945) if is_hoodie else waist_ratio)

    # Anatomically proportioned arm radius (thighs ~1.30-1.50x arm width across all builds) & grounded shoulder pivot
    long_sleeve = shirt_style in (ShirtStyle.SUIT, ShirtStyle.DRESS_SHIRT, ShirtStyle.HOODIE)
    is_tank_pre = (shirt_style == ShirtStyle.TANK_TOP)
    arm_r_scale = 0.92 if long_sleeve else 0.90
    td_base_pre = max(min(tw_2d * 0.34, sh_x_2d * 0.86, th * 0.375), th * 0.23)
    # Anatomical manifold guards (strict no-op on all presets/EXT builds where ar/ul <= 0.432 and td/ar <= 4.233):
    # prevent extreme AI DNA combos (tiny arms on wide chests or thick arms on short arms) from inverting bridge quads
    ar_raw = float(rest.arm_r) * arm_r_scale
    ar_lo = td_base_pre / 4.26
    ar_hi = float(rest.uarm_len) * 0.438
    rest.arm_r = max(min(ar_lo, ar_hi), min(ar_hi, ar_raw))
    sh_x_hyb = float(sh_x_2d) * (0.955 if is_tank_pre else 0.985)
    sh_y_hyb = float(th) * (0.340 if is_tank_pre else 0.330)
    for is_l_s, ck, uk, lk, hk, d_keys in (
        (
            True, "clavicle_L", "upper_arm_L", "lower_arm_L", "hand_L",
            (
                "forearm_twist_L", "metacarpal_ulnar_L", "thumb_cmc_L",
                "thumb_L", "index_L", "middle_L", "ring_L", "pinky_L",
                "index_pip_L", "middle_pip_L", "ring_pip_L", "pinky_pip_L",
                "thumb_tip_L", "index_tip_L", "middle_tip_L", "ring_tip_L", "pinky_tip_L",
            ),
        ),
        (
            False, "clavicle_R", "upper_arm_R", "lower_arm_R", "hand_R",
            (
                "forearm_twist_R", "metacarpal_ulnar_R", "thumb_cmc_R",
                "thumb_R", "index_R", "middle_R", "ring_R", "pinky_R",
                "index_pip_R", "middle_pip_R", "ring_pip_R", "pinky_pip_R",
                "thumb_tip_R", "index_tip_R", "middle_tip_R", "ring_tip_R", "pinky_tip_R",
            ),
        ),
    ):
        sx_s = -1.0 if is_l_s else 1.0
        old_sh = rest.bone_heads[BONE_INDEX[uk]].copy()
        new_sh = np.array([sx_s * sh_x_hyb, sh_y_hyb, 0.0], dtype=np.float32)
        d_shift = new_sh - old_sh
        for bk in (uk, lk, hk) + d_keys:
            rest.bone_heads[BONE_INDEX[bk]] = rest.bone_heads[BONE_INDEX[bk]] + d_shift
        cd = new_sh - rest.bone_heads[BONE_INDEX[ck]]
        rest.bone_dirs[BONE_INDEX[ck]] = cd / max(1e-5, float(np.linalg.norm(cd)))

    # Compensate 12-gon Catmull-Clark + Taubin smoothing shrinkage (~1.055x) so torso waist/hips stay full over thighs
    cc_t = 1.055
    td_base = max(min(tw_2d * 0.34, sh_x_2d * 0.86, th * 0.375), th * 0.23)
    m_arm = _resolve_3d_arm_muscle(config)
    if long_sleeve:
        p_top0, p_bot0, p_z0, _ = _eval_long_sleeve_radii(0.0, shirt_style, m_arm)
    else:
        p_top0, p_bot0, p_z0 = (0.92, 0.82, 0.86)
    # Natural 12-15 deg human trapezius shoulder slope on sleeved outfits; preserve circular tank armhole rim height
    _flat_col_lim = th * (0.502 if is_tank_pre else 0.480)
    y_sh_2d = min(
        _flat_col_lim - th * (0.012 if is_tank_pre else 0.018),
        max(th * 0.405, sh_y_hyb + float(rest.arm_r) * (p_top0 * 0.92 if long_sleeve else 0.86)),
    )
    axilla_drop = (p_bot0 * 0.96) if long_sleeve else (p_bot0 if is_tank_pre else 0.92)
    axilla_y = max(th * 0.12, sh_y_hyb - float(rest.arm_r) * axilla_drop)
    # Anatomically proportioned garment-aware lower torso (clean athletic/straight drape, zero A-line flare)
    hem_bevel_y = th * (0.028 if is_hoodie else 0.020)
    y_hem = -th * 0.50
    (
        hw_chest, hw_waist, hw_hip, hw_hem, hem_turn,
        waist_td_f, waist_td_b,
        hip_td_f, hip_td_b,
        hem_td_f, hem_td_b,
        chest_td_f,
    ) = _compute_torso_profile_envelope(config, sh_x_2d, td_base, cc_t=cc_t)
    torso_levels = [
        (y_hem,               hw_hem * hem_turn,  hem_td_f * hem_turn,  hem_td_b * hem_turn,  0.0, 0.00, 0.00),
        (y_hem + hem_bevel_y, hw_hem,             hem_td_f,             hem_td_b,             0.0, 0.00, 0.04),
        (-th * 0.34,          hw_hip,             hip_td_f,             hip_td_b,             0.0, 0.00, 0.20),
        (-th * 0.16,          hw_waist,           waist_td_f,           waist_td_b,           0.0, 0.00, 0.42),
        (th * 0.08,           hw_chest,           chest_td_f,           td_base * 0.465,      0.36, 0.00, 0.64),
        (axilla_y,            sh_x_2d * 0.92 * cc_t, td_base * 0.48,    td_base * 0.48,       0.42, 0.01, 0.79),
        (sh_y_hyb,            sh_x_2d * 0.91 * cc_t, td_base * 0.46,    td_base * 0.46,       0.28, 0.01, 0.90),
        (
            y_sh_2d,
            sh_x_2d * 0.91 * cc_t,
            td_base * (0.39 if shirt_style in (ShirtStyle.SUIT, ShirtStyle.DRESS_SHIRT) else 0.40),
            td_base * (0.42 if shirt_style in (ShirtStyle.SUIT, ShirtStyle.DRESS_SHIRT) else 0.40),
            0.0, 0.00, 1.00,
        ),
    ]

    is_tank = (shirt_style == ShirtStyle.TANK_TOP)
    is_slim_tank = is_tank and (
        getattr(config, "body_type", None) == BodyType.SLIM
        or (tw_2d / max(1e-4, th)) < 0.76
    )
    builder = _QuadCageBuilder()
    rings: List[List[int]] = []
    skip_set = {(6, 5), (6, 11)}
    hem_curve_amp = th * (0.004 if is_hoodie else 0.008)
    for r_i, (y_v, hw_x, tdf, tdb, pec, sh_b, yn) in enumerate(torso_levels):
        coords = _torso_ring_coords(y_v, hw_x, tdf, tdb, pec=pec, shoulder_bulge=sh_b)
        if r_i in (0, 1):
            # Subtle natural shirt-tail drape: center front/back dips softly while side seams lift slightly (zero boxy corners)
            w_hc = 1.0 if r_i == 0 else 0.55
            coords = [
                (
                    px,
                    py + w_hc * hem_curve_amp * (
                        -0.65 if ci in (2, 8)
                        else (-0.35 if ci in (1, 3, 7, 9)
                              else (0.30 if ci in (0, 4, 6, 10) else 0.85))
                    ),
                    pz,
                )
                for ci, (px, py, pz) in enumerate(coords)
            ]
        if r_i == 5:
            # Round shoulder portal bottom corners in Z and contour a clean circular armpit scoop for sleeveless TANK_TOP vests
            z_diag = float(rest.arm_r) * (0.76 if is_tank else (p_z0 * 0.742 if long_sleeve else 0.64))
            tank_y5_side = min(y_v, th * 0.226)
            tank_y5_fb = min(y_v, th * 0.240)
            tank_x5_fb = sh_x_2d * (0.765 if is_slim_tank else 0.745) * cc_t
            tank_x5_side = sh_x_2d * (0.805 if is_slim_tank else 0.785) * cc_t
            coords = [
                (
                    (math.copysign(tank_x5_side, px) if ci in (5, 11) else math.copysign(tank_x5_fb, px))
                    if (is_tank and ci in (4, 5, 6, 10, 11, 0))
                    else px,
                    (tank_y5_side if ci in (5, 11) else tank_y5_fb)
                    if (is_tank and ci in (4, 5, 6, 10, 11, 0))
                    else py,
                    (z_diag if pz >= 0.0 else -z_diag) if ci in (4, 6, 10, 0) and abs(pz) < z_diag else pz,
                )
                for ci, (px, py, pz) in enumerate(coords)
            ]
        elif r_i == 6:
            z_mid = float(rest.arm_r) * (p_z0 if long_sleeve else 0.86)
            tank_x6 = sh_x_2d * (0.66 if is_slim_tank else 0.64) * cc_t
            is_dress_col6 = shirt_style in (ShirtStyle.SUIT, ShirtStyle.DRESS_SHIRT)
            # True convex cylindrical sternum curvature below collar so collar tips & tie knot foreshorten cleanly
            z_st_c6 = td_base * 0.55
            z_st_s6 = td_base * 0.45
            coords = [
                (
                    math.copysign(tank_x6, px) if (is_tank and ci in (4, 6, 10, 0)) else px,
                    py,
                    (z_st_c6 if ci == 2 else (z_st_s6 if ci in (1, 3) else pz))
                    if (is_dress_col6 and ci in (1, 2, 3))
                    else ((z_mid if pz >= 0.0 else -z_mid) if ci in (4, 6, 10, 0) and abs(pz) < z_mid else pz),
                )
                for ci, (px, py, pz) in enumerate(coords)
            ]
        elif r_i == 7:
            # Smooth continuous collarbone contour matching neck base & trapezius arch without rest-pose valley
            is_dress_col7 = shirt_style in (ShirtStyle.SUIT, ShirtStyle.DRESS_SHIRT)
            top_c_y = th * 0.502
            col_side_y7 = th * (0.498 if is_dress_col7 else 0.494)
            sh_cap_y = min(top_c_y - th * (0.015 if is_tank else 0.038), sh_y_hyb + float(rest.arm_r) * (p_top0 * (1.00 if is_tank else 0.94)))
            sh_fb_y = min(sh_cap_y - th * (0.004 if is_tank else 0.006), sh_y_hyb + float(rest.arm_r) * (p_top0 * 0.78 if long_sleeve else 0.72))
            z_top_diag = float(rest.arm_r) * (p_z0 * 0.742 if long_sleeve else 0.64)
            tank_x7 = sh_x_2d * (0.64 if is_slim_tank else 0.62) * cc_t
            tank_x7_side = tank_x7
            # True convex cylindrical collar curvature across ALL shirt styles: front center (ci==2) stays proud at full
            # chest depth while lateral collarbones (ci in 1,3) curve back around the neck cylinder so near_wing > far_wing!
            z_col_front_c = td_base * (0.60 if is_dress_col7 else 0.54)
            z_col_front_s = td_base * (0.39 if is_dress_col7 else 0.40)
            coords = [
                (
                    (math.copysign(tank_x7_side, px) if ci in (5, 11) else math.copysign(tank_x7, px))
                    if (is_tank and ci in (4, 5, 6, 10, 11, 0))
                    else px,
                    top_c_y if ci in (2, 8)
                    else (col_side_y7 if ci in (1, 3, 7, 9)
                          else ((th * 0.480 if ci in (5, 11) else th * 0.478) if (is_tank and ci in (4, 5, 6, 10, 11, 0))
                                else (max(py, sh_cap_y) if ci in (5, 11)
                                      else (max(py, sh_fb_y) if ci in (4, 6, 10, 0) else py)))),
                    (z_col_front_c if ci == 2 else (z_col_front_s if ci in (1, 3) else pz))
                    if ci in (1, 2, 3)
                    else ((z_top_diag if pz >= 0.0 else -z_top_diag) if ci in (4, 6, 10, 0) and abs(pz) < z_top_diag else pz),
                )
                for ci, (px, py, pz) in enumerate(coords)
            ]
        w_base = _torso_weights_at_y(yn)
        ring: List[int] = []
        for c_i, pt in enumerate(coords):
            if (r_i, c_i) in skip_set:
                ring.append(-1)
                continue
            w_v = dict(w_base)
            teth = 1.00 if r_i in (0, 1) else (0.68 if r_i in (2, 3, 5, 7) else 0.80)
            b_vec = [0.0, 0.0, 0.0, 0.0]
            if r_i >= 5:
                if c_i in (3, 4, 5, 6, 7):
                    if is_tank and r_i == 7 and c_i in (4, 5, 6):
                        w_v = {BONE_INDEX["spine_chest"]: 0.56, BONE_INDEX["clavicle_R"]: 0.34, BONE_INDEX["upper_arm_R"]: 0.10}
                    elif is_tank and r_i == 5 and c_i in (4, 5, 6):
                        w_v = {BONE_INDEX["spine_chest"]: 0.86, BONE_INDEX["clavicle_R"]: 0.11, BONE_INDEX["upper_arm_R"]: 0.03}
                    else:
                        if r_i == 7 and c_i in (4, 5, 6):
                            # Soften spine_chest anchor on acromion cap so sh_posed never crashes upward into collar skin
                            w_v = {k: v * 0.45 for k, v in w_v.items()}
                        clav_w = (0.62 if r_i == 7 else (0.42 if r_i == 6 else 0.22)) if c_i in (4, 5, 6) else 0.16
                        w_v[BONE_INDEX["clavicle_R"]] = w_v.get(BONE_INDEX["clavicle_R"], 0.0) + clav_w
                        if c_i in (4, 5, 6):
                            ua_w = (0.34 if c_i == 5 else 0.28) if r_i == 7 else (0.20 if r_i == 6 else 0.12)
                            w_v[BONE_INDEX["upper_arm_R"]] = w_v.get(BONE_INDEX["upper_arm_R"], 0.0) + ua_w
                            b_vec[1] = 0.0 if long_sleeve else (0.14 if (r_i == 7 and c_i in (4, 6)) else 0.0)
                if c_i in (9, 10, 11, 0, 1):
                    if is_tank and r_i == 7 and c_i in (10, 11, 0):
                        w_v = {BONE_INDEX["spine_chest"]: 0.56, BONE_INDEX["clavicle_L"]: 0.34, BONE_INDEX["upper_arm_L"]: 0.10}
                    elif is_tank and r_i == 5 and c_i in (10, 11, 0):
                        w_v = {BONE_INDEX["spine_chest"]: 0.86, BONE_INDEX["clavicle_L"]: 0.11, BONE_INDEX["upper_arm_L"]: 0.03}
                    else:
                        if r_i == 7 and c_i in (10, 11, 0):
                            w_v = {k: v * 0.45 for k, v in w_v.items()}
                        clav_w = (0.62 if r_i == 7 else (0.42 if r_i == 6 else 0.22)) if c_i in (10, 11, 0) else 0.16
                        w_v[BONE_INDEX["clavicle_L"]] = w_v.get(BONE_INDEX["clavicle_L"], 0.0) + clav_w
                        if c_i in (10, 11, 0):
                            ua_w = (0.34 if c_i == 11 else 0.28) if r_i == 7 else (0.20 if r_i == 6 else 0.12)
                            w_v[BONE_INDEX["upper_arm_L"]] = w_v.get(BONE_INDEX["upper_arm_L"], 0.0) + ua_w
                            b_vec[0] = 0.0 if long_sleeve else (0.14 if (r_i == 7 and c_i in (10, 0)) else 0.0)
                if r_i >= 5 and c_i in (4, 5, 6, 10, 11, 0):
                    if long_sleeve:
                        teth = 0.98 if r_i == 7 else (0.96 if r_i == 6 else 0.92)
                    else:
                        teth = 0.68 if r_i == 7 else (0.64 if r_i == 6 else 0.72)
            ring.append(builder.add_vert(pt, w_v, tether=teth, bulge=tuple(b_vec), ao=1.0))
        rings.append(ring)

    # Isotropic planar front & back UVs aligned 1:1 to PuppetTorso (max(tw_2d, th) square reference)
    uf0, vf0, uf1, vf1 = UV_HYB_TORSO_F
    ub0, vb0, ub1, vb1 = UV_HYB_TORSO_B
    u_fc, v_fc = 0.5 * (uf0 + uf1), 0.5 * (vf0 + vf1)
    u_bc, v_bc = 0.5 * (ub0 + ub1), 0.5 * (vb0 + vb1)
    tor_uv_span = 0.84
    tor_uv_ref = max(1e-4, max(tw_2d, th))

    def _tor_uv(vid: int, is_front: bool) -> Tuple[float, float]:
        vx, vy, _ = builder.verts[vid]
        vy_uv = min(th * 0.499, vy) if is_front else vy
        if is_front:
            u = u_fc + (vx / tor_uv_ref) * (uf1 - uf0) * tor_uv_span
            v = v_fc - (vy_uv / tor_uv_ref) * (vf1 - vf0) * tor_uv_span
            return (max(uf0 - 0.02, min(uf1 + 0.02, u)), max(vf0 - 0.02, min(vf1 + 0.02, v)))
        u = u_bc - (vx / tor_uv_ref) * (ub1 - ub0) * tor_uv_span
        v = v_bc - (vy_uv / tor_uv_ref) * (vb1 - vb0) * tor_uv_span
        return (max(ub0 - 0.02, min(ub1 + 0.02, u)), max(vb0 - 0.02, min(vb1 + 0.02, v)))

    n_t_rings = len(torso_levels) - 1
    for r_i in range(n_t_rings):
        ra, rb = rings[r_i], rings[r_i + 1]
        for i in range(12):
            j = (i + 1) % 12
            if r_i in (5, 6) and i in (4, 5, 10, 11):
                continue
            if i in (0, 1, 2, 3, 4, 11):
                uvs = [_tor_uv(ra[i], True), _tor_uv(ra[j], True), _tor_uv(rb[j], True), _tor_uv(rb[i], True)]
                builder.add_quad(ra[i], ra[j], rb[j], rb[i], zone="hyb_torso_front", uvs=uvs)
            else:
                uvs = [_tor_uv(ra[i], False), _tor_uv(ra[j], False), _tor_uv(rb[j], False), _tor_uv(rb[i], False)]
                builder.add_quad(ra[i], ra[j], rb[j], rb[i], zone="hyb_torso_back", uvs=uvs)

    # Top Collar Symmetric 8-Quad Cap -> Watertight Closed Trapezius Collar preserving mirror-symmetric collar/lapel UVs
    r_top = rings[-1]
    is_collared_shirt = shirt_style in (ShirtStyle.SUIT, ShirtStyle.DRESS_SHIRT)
    # Lock ALL shirt collar caps rigidly to spine_chest / clavicles so EVERY garment collar rotates at the exact
    # same 3D yaw angle as the torso, sleeves, and legs (zero neck-bone counter-pull on ANY outfit!)
    sc_w = {BONE_INDEX["spine_chest"]: 1.00}
    w_sh_l = {BONE_INDEX["spine_chest"]: 0.64, BONE_INDEX["clavicle_L"]: 0.36}
    w_sh_r = {BONE_INDEX["spine_chest"]: 0.64, BONE_INDEX["clavicle_R"]: 0.36}
    nx_inner = neck_half * 0.68
    sh_y_top = th * 0.506 if shirt_style in (ShirtStyle.HOODIE, ShirtStyle.SUIT) else th * 0.508
    col_bdg = 0.0 if long_sleeve else 0.45
    col_teth = 0.98 if long_sleeve else 0.84
    col_cap_z_c = td_base * (0.46 if is_collared_shirt else 0.38)
    col_cap_z_s = td_base * (0.18 if is_collared_shirt else 0.16)
    n7_in = builder.add_vert((-nx_inner, sh_y_top, col_cap_z_s), w_sh_l, tether=col_teth, bulge=(col_bdg, 0.0, 0.0, 0.0))
    nc_in = builder.add_vert((0.0, sh_y_top, col_cap_z_c), sc_w, tether=col_teth, bulge=(0.0, 0.0, 0.0, 0.0))
    n3_in = builder.add_vert((nx_inner, sh_y_top, col_cap_z_s), w_sh_r, tether=col_teth, bulge=(0.0, col_bdg, 0.0, 0.0))
    for qa in (
        (r_top[11], r_top[0], r_top[1], n7_in),
        (n7_in, r_top[1], r_top[2], nc_in),
        (nc_in, r_top[2], r_top[3], n3_in),
        (n3_in, r_top[3], r_top[4], r_top[5]),
    ):
        builder.add_quad(*qa, zone="hyb_torso_front", uvs=[_tor_uv(v, True) for v in qa])
    for qa in (
        (r_top[5], r_top[6], r_top[7], n3_in),
        (n3_in, r_top[7], r_top[8], nc_in),
        (nc_in, r_top[8], r_top[9], n7_in),
        (n7_in, r_top[9], r_top[10], r_top[11]),
    ):
        builder.add_quad(*qa, zone="hyb_torso_back", uvs=[_tor_uv(v, False) for v in qa])

    # Bottom Hem Tight Holding Loops + Recessed Shadowed Underside Cap -> Clean Overhang Clearance
    r_bot = rings[0]
    w_bot = _torso_weights_at_y(0.0)
    ring_hem_tuck: List[int] = [
        builder.add_vert(pt, w_bot, tether=1.00, ao=0.58)
        for pt in _torso_ring_coords(
            y_hem + th * 0.004, hw_hem * 0.93, hem_td_f * 0.93, hem_td_b * 0.93,
            pec=0.0, shoulder_bulge=0.0,
        )
    ]
    y_cap = y_hem + th * 0.024
    ring_hem_cap: List[int] = [
        builder.add_vert(pt, w_bot, tether=1.00, ao=0.58)
        for pt in _torso_ring_coords(
            y_cap, hw_hem * 0.70, hem_td_f * 0.70, hem_td_b * 0.70,
            pec=0.0, shoulder_bulge=0.0,
        )
    ]
    for ra, rb in ((r_bot, ring_hem_tuck), (ring_hem_tuck, ring_hem_cap)):
        for i in range(12):
            j = (i + 1) % 12
            if i in (0, 1, 2, 3, 4, 11):
                uvs_h = [_tor_uv(v, True) for v in (ra[j], ra[i], rb[i], rb[j])]
                builder.add_quad(ra[j], ra[i], rb[i], rb[j], zone="hyb_torso_front", uvs=uvs_h)
            else:
                uvs_h = [_tor_uv(v, False) for v in (ra[j], ra[i], rb[i], rb[j])]
                builder.add_quad(ra[j], ra[i], rb[i], rb[j], zone="hyb_solid", uvs=uvs_h)

    bx_1 = hw_hem * 0.70 * 0.44
    b_l = builder.add_vert((-bx_1, y_cap, 0.0), w_bot, tether=1.00, ao=0.58)
    b_mid = builder.add_vert((0.0, y_cap, 0.0), w_bot, tether=1.00, ao=0.58)
    b_r = builder.add_vert((bx_1, y_cap, 0.0), w_bot, tether=1.00, ao=0.58)
    for bq in (
        (ring_hem_cap[1], ring_hem_cap[0], ring_hem_cap[11], b_l),
        (ring_hem_cap[2], ring_hem_cap[1], b_l, b_mid),
        (ring_hem_cap[3], ring_hem_cap[2], b_mid, b_r),
        (ring_hem_cap[4], ring_hem_cap[3], b_r, ring_hem_cap[5]),
    ):
        builder.add_quad(*bq, zone="hyb_torso_front", uvs=[_tor_uv(v, True) for v in bq])
    for bq in (
        (b_l, ring_hem_cap[11], ring_hem_cap[10], ring_hem_cap[9]),
        (b_mid, b_l, ring_hem_cap[9], ring_hem_cap[8]),
        (b_r, b_mid, ring_hem_cap[8], ring_hem_cap[7]),
        (ring_hem_cap[5], b_r, ring_hem_cap[7], ring_hem_cap[6]),
    ):
        builder.add_quad(*bq, zone="hyb_solid", uvs=[_tor_uv(v, False) for v in bq])

    # ── Welded Left (-X) & Right (+X) Arms + Stepped Cuff + Watertight 3D Sculpted Hands ──
    arm_end_dist, wrist_dist = _compute_hybrid_sleeve_and_wrist_dist(rest, shirt_style)
    arm_uv_span_frac = 0.54
    arm_uv_sh_frac = 0.10

    portal_r_plus_x = [rings[-3][4], rings[-3][5], rings[-3][6], rings[-2][6], rings[-1][6], rings[-1][5], rings[-1][4], rings[-2][4]]
    portal_l_minus_x = [rings[-3][10], rings[-3][11], rings[-3][0], rings[-2][0], rings[-1][0], rings[-1][11], rings[-1][10], rings[-2][10]]

    long_sleeve = shirt_style in (ShirtStyle.SUIT, ShirtStyle.DRESS_SHIRT, ShirtStyle.HOODIE)
    short_sleeve = (shirt_style == ShirtStyle.T_SHIRT)
    # Keep hand_ar_ref scaled proportionally to arm_r so wrist-to-palm transition stays plain across all builds
    hand_ar_ref = _compute_hand_ref_radius(rest, float(rest.arm_r) * (1.01 if long_sleeve else 1.04))
    for is_l, portal_ring in ((True, portal_l_minus_x), (False, portal_r_plus_x)):
        clav_b = BONE_INDEX["clavicle_L" if is_l else "clavicle_R"]
        uarm_b = BONE_INDEX["upper_arm_L" if is_l else "upper_arm_R"]
        larm_b = BONE_INDEX["lower_arm_L" if is_l else "lower_arm_R"]
        twist_b = BONE_INDEX["forearm_twist_L" if is_l else "forearm_twist_R"]
        hand_b = BONE_INDEX["hand_L" if is_l else "hand_R"]

        def _fore_mix(s: float) -> Dict[int, float]:
            sc = max(0.0, min(1.0, float(s)))
            wt = 0.45 * sc + 0.55 * (sc * sc * (3.0 - 2.0 * sc))
            return {larm_b: 1.0 - wt, twist_b: wt}
        sh_pos = rest.bone_heads[uarm_b].astype(np.float64)
        ax, up_v, fwd_z = _arm_ring_frame(rest.bone_dirs[uarm_b], is_l)
        _, up_h, fwd_h = _hand_ring_frame(rest.bone_dirs[uarm_b], is_l)
        ar = rest.arm_r
        if long_sleeve:
            wri_ru = min(ar * 0.545, max(ar * 0.505, (0.540 * hand_ar_ref) * 0.72))
            wri_rz = ar * 0.375
            heel_ru = min(ar * 0.620, max(wri_ru * 1.10, (0.540 * hand_ar_ref) * 0.82))
            heel_rz = max(ar * 0.335, min(ar * 0.365, (wri_rz + (0.205 * hand_ar_ref) * 1.15) * 0.50))
        else:
            # Plain, monotonic bare-arm wrist contour (zero hourglass V-pinch at the forearm-to-hand join)
            heel_ru = min(ar * 0.618, max(ar * 0.578, (0.540 * hand_ar_ref) * 0.825))
            wri_ru = min(heel_ru * 0.985, max(ar * 0.565, (0.540 * hand_ar_ref) * 0.805))
            wri_rz = ar * 0.420
            heel_rz = max(ar * 0.365, min(ar * 0.400, (wri_rz + (0.205 * hand_ar_ref) * 1.15) * 0.52))
        is_suit = (shirt_style == ShirtStyle.SUIT)
        ul = rest.uarm_len
        ll_eff = max(ar * 2.0, arm_end_dist - ul)
        ll_wri = max(ar * 2.0, wrist_dist - ul) if long_sleeve else ll_eff
        elb_pos = sh_pos + ax * ul
        end_pos = sh_pos + ax * arm_end_dist
        wri_pos_uv = (elb_pos + ax * ll_wri) if long_sleeve else end_pos

        is_plus_x = (not is_l)
        oct_angles = [
            (-0.78, +0.72), (-1.00, 0.00), (-0.78, -0.72), (0.00, -1.00),
            (+0.78, -0.72), (+1.00, 0.00), (+0.78, +0.72), (0.00, +1.00),
        ]
        if not is_plus_x:
            oct_angles = [
                (-0.78, -0.72), (-1.00, 0.00), (-0.78, +0.72), (0.00, +1.00),
                (+0.78, +0.72), (+1.00, 0.00), (+0.78, -0.72), (0.00, -1.00),
            ]

        au0, av0, au1, av1 = UV_HYB_ARM_L if is_l else UV_HYB_ARM_R
        u_sh = (au1 - (au1 - au0) * arm_uv_sh_frac) if is_l else (au0 + (au1 - au0) * arm_uv_sh_frac)
        u_len_uv = (au1 - au0) * arm_uv_span_frac
        v_c_arm = 0.5 * (av0 + av1)
        iso_arm_uv = u_len_uv / max(1e-4, arm_end_dist)
        u_cuff = (u_sh - u_len_uv) if is_l else (u_sh + u_len_uv)
        u_hand_start = (u_cuff - 0.015) if is_l else (u_cuff + 0.015)

        u_ss_split = (
            (u_sh - (0.43 * ul / max(1e-4, arm_end_dist)) * u_len_uv)
            if is_l
            else (u_sh + (0.43 * ul / max(1e-4, arm_end_dist)) * u_len_uv)
        )

        def _arm_uv_sleeve(vid: int, ss_side: int = 0) -> Tuple[float, float]:
            """Maps arm vertex UV; `ss_side`: 0=unclamped, +1=strictly short-sleeve cloth, -1=strictly bare skin."""
            pt = np.asarray(builder.verts[vid], dtype=np.float64) - sh_pos
            min_d = (ar * 0.04) if is_tank else (-ar * 0.45)
            d_al = max(min_d, min(arm_end_dist, float(np.dot(pt, ax))))
            v_up = float(np.dot(pt, up_v))
            du = (d_al / max(1e-4, arm_end_dist)) * u_len_uv
            u_pt = (u_sh - du) if is_l else (u_sh + du)
            if is_l:
                u_max = (u_sh - 0.004) if is_tank else (au1 - 0.004)
                u_pt = max(u_cuff + 0.0025, min(u_max, u_pt))
                if ss_side > 0:
                    u_pt = max(u_ss_split + 0.0020, u_pt)
                elif ss_side < 0:
                    u_pt = min(u_ss_split - 0.0020, u_pt)
            else:
                u_min = (u_sh + 0.004) if is_tank else (au0 + 0.004)
                u_pt = min(u_cuff - 0.0025, max(u_min, u_pt))
                if ss_side > 0:
                    u_pt = min(u_ss_split - 0.0020, u_pt)
                elif ss_side < 0:
                    u_pt = max(u_ss_split + 0.0020, u_pt)
            v_pt = v_c_arm - v_up * iso_arm_uv
            return (float(u_pt), max(av0 + 0.004, min(av1 - 0.004, v_pt)))

        def _arm_uv_fixed(vid: int, u_fixed: float) -> Tuple[float, float]:
            pt = np.asarray(builder.verts[vid], dtype=np.float64) - sh_pos
            v_up = float(np.dot(pt, up_v))
            v_pt = v_c_arm - v_up * iso_arm_uv
            return (float(u_fixed), max(av0 + 0.004, min(av1 - 0.004, v_pt)))

        def _arm_uv_hand(vid: int, is_palmar: Optional[bool] = None) -> Tuple[float, float]:
            v_xyz = np.asarray(builder.verts[vid], dtype=np.float64)
            pt = v_xyz - sh_pos
            if is_palmar is None:
                d_cuff = max(0.0, float(np.dot(pt, ax)) - arm_end_dist)
                t_c = max(0.0, min(1.0, d_cuff / max(1e-5, ar * 0.14)))
                u_pt = (u_cuff - 0.002 - t_c * 0.013) if is_l else (u_cuff + 0.002 + t_c * 0.013)
                v_up = float(np.dot(pt, up_h))
                v_pt = v_c_arm - v_up * iso_arm_uv
                return (float(u_pt), max(av0 + 0.004, min(av1 - 0.004, v_pt)))
            # Clean Dorsal / Palmar split starting strictly at u_cuff +/- 0.015 measured from wri_pos
            d_hand = max(0.0, float(np.dot(v_xyz - wri_pos_uv, ax)))
            hand_len_max = max(1e-4, 2.08 * hand_ar_ref)
            frac_u = max(0.0, min(1.0, d_hand / hand_len_max))
            u_span_h = (u_hand_start - (au0 + 0.010)) if is_l else ((au1 - 0.010) - u_hand_start)
            u_pt = (u_hand_start - frac_u * max(0.01, u_span_h)) if is_l else (u_hand_start + frac_u * max(0.01, u_span_h))
            v_h = av1 - av0
            v_mid_h = (av0 + 0.25 * v_h) if is_palmar else (av0 + 0.75 * v_h)
            v_up = float(np.dot(v_xyz - wri_pos_uv, up_h))
            v_pt = v_mid_h - (v_up / max(1e-4, hand_ar_ref * 0.90)) * (0.175 * v_h)
            if is_palmar:
                v_pt = max(av0 + 0.012, min(v_c_arm - 0.012, v_pt))
            else:
                v_pt = max(v_c_arm + 0.012, min(av1 - 0.012, v_pt))
            return (float(u_pt), float(v_pt))
        rest.bone_heads[larm_b] = elb_pos.astype(np.float32)
        rest.bone_dirs[larm_b] = ax.astype(np.float32)
        rest.bone_heads[twist_b] = elb_pos.astype(np.float32)
        rest.bone_dirs[twist_b] = ax.astype(np.float32)
        suit_sleeve = (shirt_style == ShirtStyle.SUIT)
        dress_sleeve = (shirt_style == ShirtStyle.DRESS_SHIRT)

        def _bare_arm_stations(delt_origin: np.ndarray, has_short_sleeve: bool) -> List[Any]:
            """Sculpted anatomical upper-arm + smooth elbow bridge + brachioradialis forearm stations."""
            if has_short_sleeve:
                d_br_ss = float(np.dot(delt_origin - sh_pos, ax))
                d0_ss = min(ul * 0.58, max(ul * 0.30, d_br_ss + max(ul * 0.07, min(ul * 0.11, ar * 0.22))))
                d1_ss = min(ul * 0.65, max(ul * 0.42, d0_ss + max(ul * 0.07, min(ul * 0.11, ar * 0.22))))
                d2_ss = min(ul * 0.74, max(ul * 0.50, d1_ss + max(ul * 0.07, ar * 0.18)))
                # Natural gravity-draped 3D short-sleeve cloth shell (stations 0..2: gentle deltoid-to-hem taper, zero outward flare!)
                # cleanly overhanging the bare bicep emerging from inside (station 3+)
                top_stations = [
                    (delt_origin,         ar * (0.938 + 0.020 * m_arm), ar * 0.892, ar * 0.916, {uarm_b: 0.72, clav_b: 0.22, BONE_INDEX["spine_chest"]: 0.06}, 0.95, 0.00, 0.00, 0.00, False),
                    (sh_pos + ax * d0_ss, ar * (0.932 + 0.020 * m_arm), ar * 0.888, ar * 0.910, {uarm_b: 0.90, clav_b: 0.10}, 0.97, 0.00, 0.00, ar * 0.01, False),
                    (sh_pos + ax * d1_ss, ar * (0.926 + 0.020 * m_arm), ar * 0.884, ar * 0.906, {uarm_b: 1.00}, 0.99, 0.00, 0.00, ar * 0.012, False),
                    (sh_pos + ax * d2_ss, ar * (0.874 + 0.020 * m_arm), ar * (0.836 + 0.010 * m_arm), ar * (0.854 + 0.015 * m_arm), {uarm_b: 1.00}, 1.00, 0.00, 0.00, ar * 0.015 * m_arm, False),
                ]
            else:
                top_stations = [
                    (delt_origin,               ar * (0.98 + 0.03 * m_arm), ar * 0.90,                   ar * (0.92 + 0.02 * m_arm), {uarm_b: 0.78, clav_b: 0.22}, 0.88, 0.00, 0.00, ar * 0.01 * m_arm, False),
                    (sh_pos + ax * (ul * 0.18), ar * (0.97 + 0.03 * m_arm), ar * (0.88 + 0.01 * m_arm),  ar * (0.91 + 0.02 * m_arm), {uarm_b: 0.92, clav_b: 0.08}, 0.94, 0.00, 0.00, ar * 0.02 * m_arm, False),
                    (sh_pos + ax * (ul * 0.35), ar * (0.93 + 0.025 * m_arm), ar * (0.86 + 0.015 * m_arm), ar * (0.87 + 0.02 * m_arm), {uarm_b: 0.98, clav_b: 0.02}, 0.96, 0.00, 0.00, ar * 0.02 * m_arm, False),
                ]
            return top_stations + [
                # Smooth deltoid-to-bicep sweep -> crisp compact two-segment elbow hinge matching full-sleeve join!
                (sh_pos + ax * (min(ul * 0.785, max(ul * 0.62, d2_ss + ul * 0.07)) if has_short_sleeve else ul * 0.58), ar * (0.865 + 0.020 * m_arm) if has_short_sleeve else ar * (0.905 + 0.025 * m_arm),  ar * (0.824 + 0.012 * m_arm), ar * (0.835 + 0.022 * m_arm),  {uarm_b: 1.00},                0.99, 0.00, 0.00, ar * 0.022 * m_arm,  False),
                (sh_pos + ax * (ul * 0.81),        ar * (0.85 + 0.02 * m_arm),  ar * (0.80 + 0.01 * m_arm),  ar * (0.78 + 0.01 * m_arm),  {uarm_b: 0.96, larm_b: 0.04},  1.00, 0.00, 0.00, ar * 0.01 * m_arm,  False),
                (sh_pos + ax * (ul * 0.91),        ar * (0.82 + 0.015 * m_arm), ar * (0.780 + 0.008 * m_arm), ar * 0.750,                 {uarm_b: 0.78, larm_b: 0.22},  1.00, 0.00, 0.00, 0.00,               False),
                (elb_pos,                          ar * (0.805 + 0.015 * m_arm), ar * (0.770 + 0.008 * m_arm), ar * 0.735,                {uarm_b: 0.50, larm_b: 0.50},  1.00, 0.00, 0.00, -ar * 0.01,         True),
                (elb_pos + ax * (ll_eff * 0.090),  ar * (0.810 + 0.020 * m_arm), ar * (0.766 + 0.010 * m_arm), ar * (0.73 + 0.015 * m_arm), {uarm_b: 0.22, larm_b: 0.78},  1.00, 0.00, 0.00, ar * 0.015 * m_arm, True),
                (elb_pos + ax * (ll_eff * 0.190),  ar * (0.805 + 0.025 * m_arm), ar * (0.752 + 0.012 * m_arm), ar * (0.72 + 0.02 * m_arm),  {uarm_b: 0.04, larm_b: 0.88, twist_b: 0.08}, 1.00, 0.00, 0.00, ar * 0.02 * m_arm, True),
                (elb_pos + ax * (ll_eff * 0.420),  ar * (0.715 + 0.018 * m_arm), ar * (0.672 + 0.012 * m_arm), ar * (0.62 + 0.015 * m_arm), _fore_mix(0.42),               1.00, 0.00, 0.00, ar * 0.01 * m_arm,  True),
                (elb_pos + ax * (ll_eff * 0.640),  max(ar * (0.615 + 0.01 * m_arm), wri_ru * 1.04), max(ar * (0.600 + 0.01 * m_arm), wri_ru * 1.03), ar * 0.505, _fore_mix(0.66), 1.00, 0.00, 0.00, 0.00, True),
                (elb_pos + ax * (ll_eff * 0.785),  max(ar * 0.585, wri_ru * 1.015), max(ar * 0.580, wri_ru * 1.010), ar * 0.455, _fore_mix(0.84), 1.00, 0.00, 0.00, 0.00, True),
                (elb_pos + ax * (ll_eff * 0.885),  wri_ru,                      wri_ru,                      wri_rz,                      {twist_b: 0.80, hand_b: 0.20}, 1.00, 0.00, 0.00, 0.00,               True),
                (end_pos,                          heel_ru,                     heel_ru,                     heel_rz,                     {twist_b: 0.50, hand_b: 0.50}, 1.00, 0.00, 0.00, 0.00,               True),
            ]

        # Tuple: (center, r_top(+ku), r_bot(-ku), r_z, b_mix, tether, sh_b_w, el_b_w, z_fwd_off, is_low)
        prev_ring = portal_ring
        portal_pts_ax = np.asarray([builder.verts[v] for v in portal_ring], dtype=np.float64)
        if short_sleeve or long_sleeve:
            # Constant-curvature Quarter-Torus Meridian Fillet (turns 132 deg in 3 equal ~44-deg bends):
            # - Bottom armpit (idx_p=0,1,2): leaves vertical torso flank cleanly through +38 deg -> -4 deg -> -42 deg
            #   with STRICTLY MONOTONIC outward X (zero backward dive, zero tall inverted-U keyhole notch in Hands-on-Hips!)
            # - Front/Back flanks (idx_p=3,7): smooth convex Z-taper (zero sunken anterior pit in Crossed Arms!)
            # - Top deltoid (idx_p=4,5,6): smooth cubic Hermite trapezius-to-deltoid crown curve!
            sx_arm = -1.0 if is_l else 1.0
            out_x_v = np.array([sx_arm, 0.0, 0.0], dtype=np.float64)
            p_bot_x_abs = abs(float(portal_pts_ax[1][0]))
            sh_x_abs = abs(float(sh_pos[0]))

            raw_portal_max = max(float(np.dot(pt - sh_pos, ax)) for pt in portal_pts_ax)
            ca_a = max(0.35, abs(float(ax[0])))
            sa_a = abs(float(ax[1]))
            rb_est = ar * (0.88 if short_sleeve else 0.90)
            # Compact socket-centered bridge: keeps bottom vertex strictly outward of portal_ring[1]
            # WITHOUT pushing the bridge so far out that hanging Idle opens an armpit hole!
            d_min_mono = (p_bot_x_abs - sh_x_abs + rb_est * sa_a + ar * 0.28) / ca_a
            d_br_target = max(
                ul * 0.23,
                min(ul * 0.48, max(d_min_mono, raw_portal_max + max(ar * 0.39, ul * 0.08))),
            )
            if short_sleeve:
                r_top_t, r_bot_t, r_z_t, z_sh_t = (
                    ar * (0.938 + 0.020 * m_arm), ar * 0.892, ar * 0.916, 0.0,
                )
            else:
                L_slv_pre = max(1e-4, ul + ll_eff)
                rt_p, rb_p, rz_p, zsh_p = _eval_long_sleeve_radii(d_br_target / L_slv_pre, shirt_style, m_arm)
                r_top_t, r_bot_t, r_z_t, z_sh_t = ar * rt_p, ar * rb_p, ar * rz_p, ar * zsh_p
            c_br_t = sh_pos + ax * d_br_target
            target_br_pts = [
                c_br_t
                + up_v * (ku * (r_top_t if ku >= 0.0 else r_bot_t))
                + fwd_z * (kz * r_z_t + z_sh_t * max(0.0, ku + 0.4) * 0.5)
                for (ku, kz) in oct_angles
            ]

            slv_ring_1: List[int] = []
            slv_ring_2: List[int] = []
            p_bot_xyz = portal_pts_ax[1]
            t_bot_xyz = target_br_pts[1]
            # Smooth relaxed quarter-torus armpit transition (keeps child & adult Idle <= 84 deg + smooth Hips arch!)
            dx_tot_b = max(ar * 0.22, abs(float(t_bot_xyz[0] - p_bot_xyz[0])))
            r1_b_x = float(p_bot_xyz[0]) + sx_arm * min(ar * 0.12, dx_tot_b * 0.26)
            r1_b_y = float(p_bot_xyz[1]) + min(ar * 0.062, dx_tot_b * 0.14)
            r2_b_x = float(p_bot_xyz[0]) + sx_arm * (dx_tot_b * 0.57)
            r2_b_y = max(float(t_bot_xyz[1]) + ar * 0.09, 0.47 * r1_b_y + 0.53 * float(t_bot_xyz[1]) + ar * 0.03)

            for idx_p, (p_vid, p_xyz, t_xyz) in enumerate(zip(portal_ring, portal_pts_ax, target_br_pts)):
                z_ov = max(0.0, min(1.0, (abs(float(p_xyz[2])) / max(1e-4, float(ar)) - 1.12) / 0.32))
                if idx_p == 1:
                    p1_xyz = np.array([r1_b_x, r1_b_y, 0.0], dtype=np.float64)
                    p2_xyz = np.array([r2_b_x, r2_b_y, 0.0], dtype=np.float64)
                elif idx_p in (0, 2):
                    zb1 = 0.28 + 0.18 * z_ov
                    z1_val = float(p_xyz[2]) * (1.0 - zb1) + float(t_xyz[2]) * zb1
                    z2_val = float(p_xyz[2]) * 0.34 + float(t_xyz[2]) * 0.66
                    dx_c = max(ar * 0.22, abs(float(t_xyz[0] - p_xyz[0])))
                    x1_raw = float(p_xyz[0]) + sx_arm * min(ar * 0.12, dx_c * 0.26)
                    x1_lim = r1_b_x - sx_arm * (ar * 0.03)
                    x1_c = min(x1_raw, x1_lim) if sx_arm > 0.0 else max(x1_raw, x1_lim)
                    dx_diag = abs(r1_b_x - float(p_xyz[0]))
                    if dx_diag > 1e-4 and abs(float(p_xyz[2])) > 1e-4:
                        frac_x = max(0.0, min(0.92, abs(x1_c - float(p_xyz[0])) / dx_diag))
                        z_min_cvx = abs(float(p_xyz[2])) * (1.0 - frac_x) * 1.06
                        if abs(z1_val) < z_min_cvx:
                            z1_val = math.copysign(z_min_cvx, float(p_xyz[2]))
                    y1_c = float(p_xyz[1]) + min(ar * 0.060, dx_c * 0.14)
                    x2_c = float(p_xyz[0]) * 0.41 + float(t_xyz[0]) * 0.59
                    y2_c = 0.47 * y1_c + 0.53 * float(t_xyz[1]) + ar * 0.025
                    p1_xyz = np.array([x1_c, y1_c, z1_val], dtype=np.float64)
                    p2_xyz = np.array([x2_c, y2_c, z2_val], dtype=np.float64)
                elif idx_p in (3, 7):
                    zb1 = 0.26 + 0.18 * z_ov
                    p1_xyz = p_xyz * 0.68 + t_xyz * 0.32
                    p1_xyz[2] = float(p_xyz[2]) * (1.0 - zb1) + float(t_xyz[2]) * zb1
                    p2_xyz = p_xyz * 0.34 + t_xyz * 0.66
                else:
                    chord = t_xyz - p_xyz
                    clen = max(1e-4, float(np.linalg.norm(chord)))
                    t0_d = out_x_v * 0.96 + np.array([0.0, -0.28, 0.0], dtype=np.float64)
                    t0_d /= max(1e-6, float(np.linalg.norm(t0_d)))
                    m0 = t0_d * (clen * 0.88)
                    m1 = ax * (clen * 0.88)
                    u1, u2 = 0.34, 0.68
                    p1_xyz = (2*u1**3 - 3*u1**2 + 1)*p_xyz + (u1**3 - 2*u1**2 + u1)*m0 + (-2*u1**3 + 3*u1**2)*t_xyz + (u1**3 - u1**2)*m1
                    p2_xyz = (2*u2**3 - 3*u2**2 + 1)*p_xyz + (u2**3 - 2*u2**2 + u2)*m0 + (-2*u2**3 + 3*u2**2)*t_xyz + (u2**3 - u2**2)*m1

                w_p_s = dict(builder.weights[p_vid])
                # Fast socket-centered skinning convergence (keeps Idle sealed against ribcage AND
                # rotates sleeve underside cleanly up with Pointing/Waving -> zero 2-unit hem step!)
                w_s1 = _blend_weight_dicts([
                    w_p_s,
                    {
                        BONE_INDEX["spine_chest"]: 0.44,
                        clav_b: 0.30,
                        uarm_b: 0.26,
                    },
                ])
                w_s2 = _blend_weight_dicts([
                    w_s1,
                    {
                        BONE_INDEX["spine_chest"]: 0.18,
                        clav_b: 0.30,
                        uarm_b: 0.52,
                    },
                ])
                slv_ring_1.append(builder.add_vert(p1_xyz, w_s1, tether=0.90, ao=1.0))
                slv_ring_2.append(builder.add_vert(p2_xyz, w_s2, tether=0.94, ao=1.0))
            ss_br = 1 if short_sleeve else 0
            for i in range(8):
                j = (i + 1) % 8
                builder.add_quad(
                    portal_ring[i], portal_ring[j], slv_ring_1[j], slv_ring_1[i],
                    zone="hyb_arm",
                    uvs=[_arm_uv_sleeve(portal_ring[i], ss_br), _arm_uv_sleeve(portal_ring[j], ss_br), _arm_uv_sleeve(slv_ring_1[j], ss_br), _arm_uv_sleeve(slv_ring_1[i], ss_br)],
                )
                builder.add_quad(
                    slv_ring_1[i], slv_ring_1[j], slv_ring_2[j], slv_ring_2[i],
                    zone="hyb_arm",
                    uvs=[_arm_uv_sleeve(slv_ring_1[i], ss_br), _arm_uv_sleeve(slv_ring_1[j], ss_br), _arm_uv_sleeve(slv_ring_2[j], ss_br), _arm_uv_sleeve(slv_ring_2[i], ss_br)],
                )
            prev_ring = slv_ring_2
            portal_pts_ax = np.asarray([builder.verts[v] for v in prev_ring], dtype=np.float64)
        max_portal_proj = max(float(np.dot(pt - sh_pos, ax)) for pt in portal_pts_ax)
        if short_sleeve:
            d0_ss_safe = min(ul * 0.56, max(d_br_target, max_portal_proj + max(ar * 0.14, ul * 0.04)))
            arm_stations = _bare_arm_stations(sh_pos + ax * d0_ss_safe, True)
        elif long_sleeve:
            L_slv = max(1e-4, ul + ll_eff)
            arm_stations = []
            u_br_safe = min(
                0.56,
                max(
                    d_br_target / max(1e-4, ul),
                    (max_portal_proj + max(ar * 0.14, ul * 0.04)) / max(1e-4, ul),
                ),
            )
            u0_safe = min(0.64, max(0.28, u_br_safe + max(0.08, min(0.14, (ar * 0.18) / max(1e-4, ul)))))
            u1_safe = min(0.70, max(u0_safe + 0.06, 0.40))
            u2_safe = min(0.76, max(u1_safe + 0.05, 0.51))
            u_specs = (
                (u_br_safe, {uarm_b: 0.72, clav_b: 0.22, BONE_INDEX["spine_chest"]: 0.06}, 0.96),
                (u0_safe,   {uarm_b: 0.90, clav_b: 0.10}, 0.98),
                (u1_safe,   {uarm_b: 0.98, clav_b: 0.02}, 0.99),
                (u2_safe,   {uarm_b: 1.00},               1.00),
                (min(0.785, max(0.64, u2_safe + 0.05)), {uarm_b: 1.00}, 1.00),
                (0.81, {uarm_b: 0.96, larm_b: 0.04}, 1.00),
                (0.91, {uarm_b: 0.78, larm_b: 0.22}, 1.00),
                (1.00, {uarm_b: 0.50, larm_b: 0.50}, 1.00),
            )
            for uf, w_u, teth_u in u_specs:
                rt, rb, rz, zsh = _eval_long_sleeve_radii((uf * ul) / L_slv, shirt_style, m_arm)
                arm_stations.append((
                    sh_pos + ax * (ul * uf), ar * rt, ar * rb * ((1.06 if uf == u_br_safe else (1.03 if uf == u0_safe else 1.0)) if (is_hoodie or dress_sleeve) else 1.0), ar * rz,
                    w_u, teth_u, 0.00, 0.00, ar * zsh, (uf >= 0.999),
                ))
            f_specs = (
                (0.09, {uarm_b: 0.22, larm_b: 0.78}),
                (0.18, {uarm_b: 0.04, larm_b: 0.90, twist_b: 0.06}),
                (0.33, _fore_mix(0.28)),
                (0.50, _fore_mix(0.50)),
                (0.68, _fore_mix(0.74)),
                (0.85,  {twist_b: 1.00}),
                (0.965, {twist_b: 1.00}),
                (1.00,  {twist_b: 1.00}),
            )
            for ff, w_f in f_specs:
                rt, rb, rz, zsh = _eval_long_sleeve_radii((ul + ff * ll_eff) / L_slv, shirt_style, m_arm)
                arm_stations.append((
                    elb_pos + ax * (ll_eff * ff), ar * rt, ar * rb, ar * rz,
                    w_f, 1.00, 0.00, 0.00, ar * zsh, True,
                ))
        elif is_tank:
            # Build slim 360-deg 3D ribbed armhole trim ring wrapping comfortably around the armhole without pinching or shadows
            box_u_w = au1 - au0
            u_trim_in = (au1 - box_u_w * 0.014) if is_l else (au0 + box_u_w * 0.014)
            u_trim_mid = (au1 - box_u_w * 0.068) if is_l else (au0 + box_u_w * 0.068)
            u_trim_edge = (au1 - box_u_w * 0.088) if is_l else (au0 + box_u_w * 0.088)
            u_skin_in = (au1 - box_u_w * 0.106) if is_l else (au0 + box_u_w * 0.106)

            def _arm_uv_band(vid: int, u_fixed: float) -> Tuple[float, float]:
                pt = np.asarray(builder.verts[vid], dtype=np.float64) - sh_pos
                v_up = float(np.dot(pt, up_v))
                v_pt = v_c_arm - v_up * iso_arm_uv
                return (float(u_fixed), max(av0 + 0.006, min(av1 - 0.006, v_pt)))

            p_pts = np.asarray([builder.verts[v] for v in portal_ring], dtype=np.float64)
            c_hole = p_pts.mean(axis=0)
            out_dir = np.array([-1.0 if is_l else 1.0, 0.03, 0.0], dtype=np.float64)
            out_dir /= max(1e-6, float(np.linalg.norm(out_dir)))

            trim_outer_ring: List[int] = []
            skin_tuck_ring: List[int] = []
            for p_vid, p_xyz in zip(portal_ring, p_pts):
                r_rad = p_xyz - c_hole
                rad_norm = max(1e-5, float(np.linalg.norm(r_rad)))
                in_rad = -r_rad / rad_norm
                under_t = max(0.0, min(1.0, (float(c_hole[1]) - float(p_xyz[1])) / max(1e-5, float(ar))))
                ax_mix_t = 0.460 * under_t
                in_mix_t = 0.20 + 0.550 * under_t
                trim_dir = in_rad * in_mix_t + out_dir * (0.98 - ax_mix_t) + ax * ax_mix_t
                trim_dir /= max(1e-5, float(np.linalg.norm(trim_dir)))
                w_p = dict(builder.weights[p_vid])
                # Weight steps strictly proportional to ring spacing (delta_d > R*theta*delta_w -> 0% fold on overhead lift!)
                w_trim = _blend_weight_dicts([
                    w_p,
                    {
                        BONE_INDEX["spine_chest"]: 0.52 + 0.25 * under_t,
                        clav_b: 0.34 - 0.18 * under_t,
                        uarm_b: 0.14 - 0.07 * under_t,
                    },
                ])
                w_skin = _blend_weight_dicts([
                    w_trim,
                    {
                        BONE_INDEX["spine_chest"]: 0.38 - (0.000) * under_t,
                        clav_b: 0.34 - 0.10 * under_t,
                        uarm_b: 0.28 + (0.100) * under_t,
                    },
                ])
                trim_ext = ar * (0.085 - 0.012 * under_t)
                skin_ext = ar * (0.220 - 0.016 * under_t)
                t_xyz = p_xyz + trim_dir * trim_ext
                s_xyz = p_xyz + trim_dir * skin_ext
                trim_outer_ring.append(builder.add_vert(t_xyz, w_trim, tether=0.84, ao=1.0))
                skin_tuck_ring.append(builder.add_vert(s_xyz, w_skin, tether=0.88, ao=1.0))

            for i in range(8):
                j = (i + 1) % 8
                builder.add_quad(
                    portal_ring[i], portal_ring[j], trim_outer_ring[j], trim_outer_ring[i],
                    zone="hyb_arm",
                    uvs=[
                        _arm_uv_band(portal_ring[i], u_trim_in),
                        _arm_uv_band(portal_ring[j], u_trim_in),
                        _arm_uv_band(trim_outer_ring[j], u_trim_mid),
                        _arm_uv_band(trim_outer_ring[i], u_trim_mid),
                    ],
                )
                builder.add_quad(
                    trim_outer_ring[i], trim_outer_ring[j], skin_tuck_ring[j], skin_tuck_ring[i],
                    zone="hyb_arm",
                    uvs=[
                        _arm_uv_band(trim_outer_ring[i], u_trim_edge),
                        _arm_uv_band(trim_outer_ring[j], u_trim_edge),
                        _arm_uv_band(skin_tuck_ring[j], u_skin_in),
                        _arm_uv_band(skin_tuck_ring[i], u_skin_in),
                    ],
                    is_skin=True,
                )

            # Place delt_pt strictly past outermost skin_tuck_ring with a smooth deltoid bridge (eliminates x=33.5 bump & Idle shelf!)
            s_tuck_pts = np.asarray([builder.verts[v] for v in skin_tuck_ring], dtype=np.float64)
            max_tuck_proj = max(float(np.dot(pt - sh_pos, ax)) for pt in s_tuck_pts)
            delt_ax_d = max(ul * 0.10, max_tuck_proj + ar * 0.285)
            delt_pt = sh_pos + ax * delt_ax_d
            arm_stations = _bare_arm_stations(delt_pt, False)
            # Smooth gradual deltoid cap radii & weights (0.22 -> 0.62 -> 0.88 -> 0.98) so tank shoulders flatten smoothly
            st0 = list(arm_stations[0])
            st0[1] = ar * (0.91 + 0.02 * m_arm)
            st0[2] = ar * 0.88
            st0[3] = ar * (0.90 + 0.015 * m_arm)
            st0[4] = {uarm_b: 0.62, clav_b: 0.28, BONE_INDEX["spine_chest"]: 0.10}
            st0[5] = 0.92
            arm_stations[0] = tuple(st0)
            d1_t = min(ul * 0.56, max(ul * 0.23, delt_ax_d + min(ar * 0.36, ul * 0.16)))
            d2_t = min(ul * 0.68, max(ul * 0.38, max(d1_t + ul * 0.08, delt_ax_d + min(ar * 0.74, ul * 0.32))))
            st1 = list(arm_stations[1])
            st1[0] = sh_pos + ax * d1_t
            st1[1] = ar * (0.92 + 0.02 * m_arm)
            st1[4] = {uarm_b: 0.88, clav_b: 0.12}
            st1[5] = 0.96
            arm_stations[1] = tuple(st1)
            st2 = list(arm_stations[2])
            st2[0] = sh_pos + ax * d2_t
            st2[1] = ar * (0.91 + 0.02 * m_arm)
            st2[4] = {uarm_b: 0.98, clav_b: 0.02}
            arm_stations[2] = tuple(st2)
            if d2_t > ul * 0.52 and len(arm_stations) > 3:
                st3 = list(arm_stations[3])
                st3[0] = sh_pos + ax * min(ul * 0.76, max(ul * 0.58, d2_t + ul * 0.07))
                arm_stations[3] = tuple(st3)
            prev_ring = skin_tuck_ring
        else:
            arm_stations = _bare_arm_stations(sh_pos + ax * (ul * 0.08), False)
        b_sh_slot = 0 if is_l else 1
        b_el_slot = 2 if is_l else 3
        arm_low_zone = "arm_L_lower" if is_l else "arm_R_lower"
        for idx_s, (c_pt, r_top, r_bot, r_z, b_mix, teth, sh_b_w, el_b_w, z_fwd_off, is_low) in enumerate(arm_stations):
            s_fa_m = float(np.dot(c_pt - elb_pos, ax))
            u_pr_m = max(0.0, min(1.0, s_fa_m / max(1e-4, 0.86 * ll_eff)))
            p_pr_m = u_pr_m * u_pr_m * (3.0 - 2.0 * u_pr_m)
            _, up_s, fwd_s = _forearm_pronation_frame(ax, is_l, p_pr_m)
            ring = []
            for (ku, kz) in oct_angles:
                r_u_eff = r_top if ku >= 0.0 else r_bot
                bare_wri_flare = 1.00
                pt = c_pt + up_s * (ku * r_u_eff * bare_wri_flare) + fwd_s * (kz * r_z + z_fwd_off * max(0.0, ku + 0.4) * 0.5)
                if b_mix is None:
                    if ku >= 0.2:
                        w_v = {clav_b: 0.18, uarm_b: 0.82}
                    elif ku >= -0.2:
                        w_v = {clav_b: 0.22, uarm_b: 0.78}
                    else:
                        w_v = {clav_b: 0.24, uarm_b: 0.66, BONE_INDEX["spine_chest"]: 0.10}
                else:
                    w_v = dict(b_mix)
                # Jacobian-safe asymmetric axilla weight grading on underside (ku < 0) of proximal upper-arm stations:
                # satisfies delta_s > R * theta_max * delta_w across ALL bending angles -> zero armpit foldover!
                if idx_s in (0, 1, 2, 3) and ku < 0.0 and uarm_b in w_v:
                    pit_t = max(0.0, min(1.0, -ku))
                    pit_s = pit_t ** 0.72
                    if is_tank:
                        sh_f = (0.06 if idx_s == 0 else (0.03 if idx_s == 1 else (0.00 if idx_s == 2 else 0.0))) * pit_s
                    else:
                        sh_f = (0.10 if idx_s == 0 else (0.05 if idx_s == 1 else (0.02 if idx_s == 2 else 0.00))) * pit_s
                    du_w = w_v[uarm_b] * sh_f
                    if du_w > 1e-4:
                        w_v[uarm_b] = w_v[uarm_b] - du_w
                        clav_share = 0.38 if idx_s == 0 else (0.50 if idx_s == 1 else (0.64 if idx_s == 2 else 0.76))
                        w_v[clav_b] = w_v.get(clav_b, 0.0) + du_w * clav_share
                        sc_b = BONE_INDEX["spine_chest"]
                        w_v[sc_b] = w_v.get(sc_b, 0.0) + du_w * (1.0 - clav_share)
                el_b = el_b_w if (el_b_w > 0.0 and ku > 0.15) else 0.0
                b_vec = [0.0, 0.0, 0.0, 0.0]
                if sh_b_w > 0.0:
                    b_vec[b_sh_slot] = sh_b_w * (0.70 if ku > -0.1 else 0.20)
                if el_b > 0.0:
                    b_vec[b_el_slot] = el_b
                v_ao = 0.86 if (short_sleeve and idx_s == 3) else 1.0
                ring.append(builder.add_vert(pt, w_v, tether=teth, bulge=tuple(b_vec), ao=v_ao))
            zone_seg = arm_low_zone if is_low else "hyb_arm"
            is_seg_skin = (
                (short_sleeve and idx_s >= 3)
                or ((not short_sleeve) and (not long_sleeve))
            )
            ss_side_q = (1 if (short_sleeve and idx_s <= 2) else (-1 if (short_sleeve and idx_s >= 3) else 0))
            for i in range(8):
                j = (i + 1) % 8
                if short_sleeve and idx_s == 2:
                    # Pin outer hem ring UV right at the cloth side of the short-sleeve split (zero bleed!)
                    u_hem_c = (u_ss_split + 0.0020) if is_l else (u_ss_split - 0.0020)
                    uvs_q = [
                        _arm_uv_sleeve(prev_ring[i], 1),
                        _arm_uv_sleeve(prev_ring[j], 1),
                        _arm_uv_fixed(ring[j], u_hem_c),
                        _arm_uv_fixed(ring[i], u_hem_c),
                    ]
                elif short_sleeve and idx_s == 3:
                    # Bare arm emerging from inside the open 3D short-sleeve cavity (starts strictly in cast-shadow skin UV!)
                    u_skin_0 = (u_ss_split - 0.0022) if is_l else (u_ss_split + 0.0022)
                    u_skin_1 = (u_ss_split - 0.0110) if is_l else (u_ss_split + 0.0110)
                    uvs_q = [
                        _arm_uv_fixed(prev_ring[i], u_skin_0),
                        _arm_uv_fixed(prev_ring[j], u_skin_0),
                        _arm_uv_fixed(ring[j], u_skin_1),
                        _arm_uv_fixed(ring[i], u_skin_1),
                    ]
                else:
                    uvs_q = [
                        _arm_uv_sleeve(prev_ring[i], ss_side_q),
                        _arm_uv_sleeve(prev_ring[j], ss_side_q),
                        _arm_uv_sleeve(ring[j], ss_side_q),
                        _arm_uv_sleeve(ring[i], ss_side_q),
                    ]
                builder.add_quad(prev_ring[i], prev_ring[j], ring[j], ring[i], zone=zone_seg, uvs=uvs_q, is_skin=is_seg_skin)
            prev_ring = ring

            # Watertight 3-step beveled coaxial short-sleeve cuff overhang (0 boundary edges, every rest dihedral <= 62 deg!)
            # Gives T-shirt/Polo sleeves a real physical 3D open cuff thickness, dark inner lining cavity, and bare arm emerging inside!
            if short_sleeve and idx_s == 2:
                ss_cuff_w = {uarm_b: 1.00}
                u_ss_lip = (u_ss_split + 0.0022) if is_l else (u_ss_split - 0.0022)
                u_ss_in  = (u_ss_split + 0.0055) if is_l else (u_ss_split - 0.0055)
                u_ss_sk0 = (u_ss_split - 0.0022) if is_l else (u_ss_split + 0.0022)

                def _make_ss_ring(ax_off: float, rt_s: float, rb_s: float, rz_s: float, ao_v: float, teth_r: float = 1.00) -> List[int]:
                    c_r = c_pt + ax * ax_off
                    return [
                        builder.add_vert(
                            c_r + up_v * (ku * (rt_s if ku >= 0.0 else rb_s)) + fwd_z * (kz * rz_s + z_fwd_off * max(0.0, ku + 0.4) * 0.45),
                            ss_cuff_w, tether=teth_r, ao=ao_v,
                        )
                        for (ku, kz) in oct_angles
                    ]

                # 6 coaxial beveled rings (every dihedral <= 68 deg):
                # outer rounded cotton hem (tether=0.990 rides with outer sleeve) -> buried inner cavity (tether=1.00)
                ss_bev  = _make_ss_ring(ar * 0.036,  r_top * 0.972, r_bot * 0.972, r_z * 0.972, 0.90, teth_r=0.990)
                ss_lip  = _make_ss_ring(ar * 0.016,  r_top * 0.922, r_bot * 0.922, r_z * 0.922, 0.60)
                ss_in   = _make_ss_ring(-ar * 0.140, ar * 0.880,    ar * 0.846,    ar * 0.865,  0.24)
                ss_trn1 = _make_ss_ring(-ar * 0.176, ar * 0.864,    ar * 0.830,    ar * 0.849,  0.26)
                ss_trn2 = _make_ss_ring(-ar * 0.172, ar * 0.836,    ar * 0.804,    ar * 0.822,  0.30)
                ss_emg  = _make_ss_ring(-ar * 0.118, ar * 0.846,    ar * 0.812,    ar * 0.830,  0.46)

                for r_a, r_b, u_a, u_b_uv, sk_flag in (
                    (prev_ring, ss_bev,  u_ss_lip, u_ss_lip, False),
                    (ss_bev,    ss_lip,  u_ss_lip, u_ss_lip, False),
                    (ss_lip,    ss_in,   u_ss_lip, u_ss_in,  False),
                    (ss_in,     ss_trn1, u_ss_in,  u_ss_in,  False),
                    (ss_trn1,   ss_trn2, u_ss_in,  u_ss_in,  False),
                    (ss_trn2,   ss_emg,  u_ss_sk0, u_ss_sk0, True),
                ):
                    for i in range(8):
                        j = (i + 1) % 8
                        builder.add_quad(
                            r_a[i], r_a[j], r_b[j], r_b[i],
                            zone=zone_seg,
                            uvs=[
                                _arm_uv_fixed(r_a[i], u_a),
                                _arm_uv_fixed(r_a[j], u_a),
                                _arm_uv_fixed(r_b[j], u_b_uv),
                                _arm_uv_fixed(r_b[i], u_b_uv),
                            ],
                            is_skin=sk_flag,
                        )
                prev_ring = ss_emg

        # Straight flat barrel cuff (100% twist_b) -> flush rigid skin transition -> 3-ring pure-skin wrist hinge
        if long_sleeve:
            def _cuff_uv_at(vid: int, u_fixed: float) -> Tuple[float, float]:
                pt = np.asarray(builder.verts[vid], dtype=np.float64) - sh_pos
                v_up = float(np.dot(pt, up_h))
                v_pt = v_c_arm - v_up * iso_arm_uv
                return (float(u_fixed), max(av0 + 0.004, min(av1 - 0.004, v_pt)))

            wri_pos = elb_pos + ax * ll_wri
            skin_ru = min(ar * 0.540, max(ar * 0.505, heel_ru * 0.91))
            skin_rz = heel_rz

            # 1) Keep jacket hem / outer cuff straight and 100% rigid on twist_b (no rolled donut curl)
            cuff_outer_w = {twist_b: 1.00}
            if is_suit:
                # True 3D nested coaxial sleeves: hollow navy jacket hem with crisp cloth thickness & deep interior
                # pocket (-0.24r) -> completely separate inner white dress-shirt cuff emerging from inside (-0.21r)!
                rt_jkt, _, rz_jkt, _ = _eval_long_sleeve_radii(1.0, shirt_style, m_arm)
                jkt_ru, jkt_rz = ar * rt_jkt, ar * rz_jkt
                sc_ru = min(ar * 0.575, max(ar * 0.545, heel_ru * 0.95))
                sc_rz = max(ar * 0.455, min(ar * 0.485, heel_rz * 1.15))

                u_jkt_rim = (u_cuff + 0.0022) if is_l else (u_cuff - 0.0022)
                u_jkt_in  = (u_cuff + 0.0038) if is_l else (u_cuff - 0.0038)
                # 1a) Squared-off navy jacket hem thickness lip (turned sharply inward)
                jkt_lip_pos = end_pos - ax * (ar * 0.022)
                jkt_lip_ring: List[int] = [
                    builder.add_vert(
                        jkt_lip_pos + up_h * (ku * jkt_ru * 0.915) + fwd_h * (kz * jkt_rz * 0.915),
                        cuff_outer_w, tether=1.00, ao=0.66,
                    )
                    for (ku, kz) in oct_angles
                ]
                for i in range(8):
                    j = (i + 1) % 8
                    uvs_q = [
                        _cuff_uv_at(prev_ring[i], u_jkt_rim),
                        _cuff_uv_at(prev_ring[j], u_jkt_rim),
                        _cuff_uv_at(jkt_lip_ring[j], u_jkt_rim),
                        _cuff_uv_at(jkt_lip_ring[i], u_jkt_rim),
                    ]
                    builder.add_quad(prev_ring[i], prev_ring[j], jkt_lip_ring[j], jkt_lip_ring[i], zone=arm_low_zone, uvs=uvs_q)

                # 1b) Deep hollow navy interior jacket lining (-0.24r inside the sleeve!)
                jkt_in_pos = end_pos - ax * (ar * 0.240)
                jkt_in_ru = max(sc_ru * 1.03, jkt_ru * 0.875)
                jkt_in_rz = max(sc_rz * 1.05, jkt_rz * 0.875)
                jkt_in_ring: List[int] = [
                    builder.add_vert(
                        jkt_in_pos + up_h * (ku * jkt_in_ru) + fwd_h * (kz * jkt_in_rz),
                        cuff_outer_w, tether=1.00, ao=0.28,
                    )
                    for (ku, kz) in oct_angles
                ]
                for i in range(8):
                    j = (i + 1) % 8
                    uvs_q = [
                        _cuff_uv_at(jkt_lip_ring[i], u_jkt_rim),
                        _cuff_uv_at(jkt_lip_ring[j], u_jkt_rim),
                        _cuff_uv_at(jkt_in_ring[j], u_jkt_in),
                        _cuff_uv_at(jkt_in_ring[i], u_jkt_in),
                    ]
                    builder.add_quad(jkt_lip_ring[i], jkt_lip_ring[j], jkt_in_ring[j], jkt_in_ring[i], zone=arm_low_zone, uvs=uvs_q)

                # 1c) Watertight buried bridge deep inside hollow jacket cavity (-0.22r, invisible from outside)
                shirt_base_pos = end_pos - ax * (ar * 0.215)
                shirt_base_ring: List[int] = [
                    builder.add_vert(
                        shirt_base_pos + up_h * (ku * sc_ru * 0.96) + fwd_h * (kz * sc_rz * 0.96),
                        cuff_outer_w, tether=1.00, ao=0.42,
                    )
                    for (ku, kz) in oct_angles
                ]
                for i in range(8):
                    j = (i + 1) % 8
                    uvs_q = [
                        _cuff_uv_at(jkt_in_ring[i], u_jkt_in),
                        _cuff_uv_at(jkt_in_ring[j], u_jkt_in),
                        _cuff_uv_at(shirt_base_ring[j], u_jkt_in),
                        _cuff_uv_at(shirt_base_ring[i], u_jkt_in),
                    ]
                    builder.add_quad(jkt_in_ring[i], jkt_in_ring[j], shirt_base_ring[j], shirt_base_ring[i], zone=arm_low_zone, uvs=uvs_q)

                # 1d) Separate white dress-shirt cylinder emerging cleanly out of the hollow jacket opening!
                prev_ring = shirt_base_ring
                u_prev = (u_cuff - 0.0005) if is_l else (u_cuff + 0.0005)
                u_sc_exit = (u_cuff - 0.0022) if is_l else (u_cuff + 0.0022)
                u_sc_mid  = (u_cuff - 0.0068) if is_l else (u_cuff + 0.0068)
                u_sc      = (u_cuff - 0.0108) if is_l else (u_cuff + 0.0108)
                suit_cuff_show = ar * 0.165
                cuff_outer_pos = end_pos + ax * suit_cuff_show
                for sc_pos, u_sc_step, ao_sc in (
                    (end_pos - ax * (ar * 0.015),            u_sc_exit, 0.72),
                    (end_pos + ax * (suit_cuff_show * 0.48), u_sc_mid,  0.97),
                    (cuff_outer_pos,                         u_sc,      0.99),
                ):
                    shirt_cuff_ring: List[int] = [
                        builder.add_vert(
                            sc_pos + up_h * (ku * sc_ru) + fwd_h * (kz * sc_rz),
                            cuff_outer_w, tether=1.00, ao=ao_sc,
                        )
                        for (ku, kz) in oct_angles
                    ]
                    for i in range(8):
                        j = (i + 1) % 8
                        uvs_q = [
                            _cuff_uv_at(prev_ring[i], u_prev),
                            _cuff_uv_at(prev_ring[j], u_prev),
                            _cuff_uv_at(shirt_cuff_ring[j], u_sc_step),
                            _cuff_uv_at(shirt_cuff_ring[i], u_sc_step),
                        ]
                        builder.add_quad(prev_ring[i], prev_ring[j], shirt_cuff_ring[j], shirt_cuff_ring[i], zone=arm_low_zone, uvs=uvs_q)
                    prev_ring = shirt_cuff_ring
                    u_prev = u_sc_step
                u_skin = (u_cuff - 0.0124) if is_l else (u_cuff + 0.0124)
                u_skin_exit = (u_cuff - 0.0138) if is_l else (u_cuff + 0.0138)
            else:
                rt_end, _, rz_end, _ = _eval_long_sleeve_radii(1.0, shirt_style, m_arm)
                sc_ru, sc_rz = ar * rt_end, ar * rz_end
                u_sc = (u_cuff + 0.0006) if is_l else (u_cuff - 0.0006)
                u_skin = (u_cuff - 0.0025) if is_l else (u_cuff + 0.0025)
                u_skin_exit = (u_cuff - 0.0085) if is_l else (u_cuff + 0.0085)
                cuff_outer_pos = end_pos
                u_prev = u_sc

            # 2) Rigid hidden inner cuff wall + deep buried skin anchor (both 100% twist_b -> zero UV stretch)
            cuff_lip_pos = cuff_outer_pos - ax * (ar * 0.025)
            cuff_lip_ring: List[int] = [
                builder.add_vert(
                    cuff_lip_pos + up_h * (ku * sc_ru * 0.90) + fwd_h * (kz * sc_rz * 0.90),
                    cuff_outer_w, tether=1.00, ao=0.82,
                )
                for (ku, kz) in oct_angles
            ]
            for i in range(8):
                j = (i + 1) % 8
                uvs_q = [
                    _cuff_uv_at(prev_ring[i], u_prev),
                    _cuff_uv_at(prev_ring[j], u_prev),
                    _cuff_uv_at(cuff_lip_ring[j], u_prev),
                    _cuff_uv_at(cuff_lip_ring[i], u_prev),
                ]
                builder.add_quad(prev_ring[i], prev_ring[j], cuff_lip_ring[j], cuff_lip_ring[i], zone=arm_low_zone, uvs=uvs_q)

            skin_in_pos = cuff_outer_pos - ax * (ar * 0.165)
            skin_in_ring: List[int] = [
                builder.add_vert(
                    skin_in_pos + up_h * (ku * skin_ru * 0.88) + fwd_h * (kz * skin_rz * 0.88),
                    cuff_outer_w, tether=1.00, ao=0.92,
                )
                for (ku, kz) in oct_angles
            ]
            for i in range(8):
                j = (i + 1) % 8
                uvs_q = [
                    _cuff_uv_at(cuff_lip_ring[i], u_prev),
                    _cuff_uv_at(cuff_lip_ring[j], u_prev),
                    _cuff_uv_at(skin_in_ring[j], u_skin),
                    _cuff_uv_at(skin_in_ring[i], u_skin),
                ]
                builder.add_quad(cuff_lip_ring[i], cuff_lip_ring[j], skin_in_ring[j], skin_in_ring[i], zone=arm_low_zone, uvs=uvs_q)

            # 3) Strictly monotonic pure-skin wrist hinge recessed cleanly inside the wrist-length cuff
            skin_mid_pos = wri_pos - ax * (ar * 0.015)
            skin_mid_ring: List[int] = [
                builder.add_vert(
                    skin_mid_pos + up_h * (ku * skin_ru * 0.94) + fwd_h * (kz * skin_rz * 0.94),
                    {twist_b: 0.88, hand_b: 0.12}, tether=1.00, ao=0.98,
                )
                for (ku, kz) in oct_angles
            ]
            for i in range(8):
                j = (i + 1) % 8
                uvs_q = [
                    _cuff_uv_at(skin_in_ring[i], u_skin),
                    _cuff_uv_at(skin_in_ring[j], u_skin),
                    _cuff_uv_at(skin_mid_ring[j], u_skin),
                    _cuff_uv_at(skin_mid_ring[i], u_skin),
                ]
                builder.add_quad(skin_in_ring[i], skin_in_ring[j], skin_mid_ring[j], skin_mid_ring[i], zone=arm_low_zone, uvs=uvs_q, is_skin=True)

            skin_exit_pos = wri_pos + ax * (ar * 0.045)
            skin_exit_ring: List[int] = [
                builder.add_vert(
                    skin_exit_pos + up_h * (ku * skin_ru * (1.015 if ku > 0.25 else 0.98)) + fwd_h * (kz * skin_rz * 0.98),
                    {twist_b: 0.56, hand_b: 0.44}, tether=1.00, ao=0.99,
                )
                for (ku, kz) in oct_angles
            ]
            for i in range(8):
                j = (i + 1) % 8
                uvs_q = [
                    _cuff_uv_at(skin_mid_ring[i], u_skin),
                    _cuff_uv_at(skin_mid_ring[j], u_skin),
                    _cuff_uv_at(skin_exit_ring[j], u_skin_exit),
                    _cuff_uv_at(skin_exit_ring[i], u_skin_exit),
                ]
                builder.add_quad(skin_mid_ring[i], skin_mid_ring[j], skin_exit_ring[j], skin_exit_ring[i], zone=arm_low_zone, uvs=uvs_q, is_skin=True)

            skin_entry_pos = wri_pos + ax * (ar * 0.115)
            skin_wrist_ring: List[int] = [
                builder.add_vert(
                    skin_entry_pos + up_h * (ku * skin_ru * (1.07 if ku > 0.25 else 1.00)) + fwd_h * (kz * skin_rz),
                    {twist_b: 0.15, hand_b: 0.85}, tether=1.00, ao=1.00,
                )
                for (ku, kz) in oct_angles
            ]
            for i in range(8):
                j = (i + 1) % 8
                uvs_q = [
                    _cuff_uv_at(skin_exit_ring[i], u_skin_exit),
                    _cuff_uv_at(skin_exit_ring[j], u_skin_exit),
                    _cuff_uv_at(skin_wrist_ring[j], u_hand_start),
                    _cuff_uv_at(skin_wrist_ring[i], u_hand_start),
                ]
                builder.add_quad(skin_exit_ring[i], skin_exit_ring[j], skin_wrist_ring[j], skin_wrist_ring[i], zone=arm_low_zone, uvs=uvs_q, is_skin=True)
            hand_entry_ring = skin_wrist_ring
        else:
            wri_pos = end_pos
            skin_entry_pos = wri_pos
            hand_entry_ring = prev_ring

        _append_sculpted_3d_hand(
            builder,
            hand_entry_ring,
            wri_pos,
            ax,
            up_h,
            fwd_h,
            ar,
            is_l,
            oct_angles,
            arm_low_zone,
            _arm_uv_hand,
            rest,
            hand_ar=hand_ar_ref,
            hand_entry_pos=skin_entry_pos,
            is_skin=True,
        )

    # Clean Catmull-Clark & propagate lower-arm quad zones through subdiv so Pass 2 splits cleanly
    sub = builder
    for _ in range(max(0, min(3, int(subdiv_levels)))):
        sub = _subdivide_catmull_clark(sub)
    if shirt_style in (ShirtStyle.SUIT, ShirtStyle.DRESS_SHIRT, ShirtStyle.HOODIE, ShirtStyle.TANK_TOP):
        # Assign planar orthographic UVs from final post-subdiv (vx, vy) on front torso (and back for tank tops) so straps/lapels match 2D geometry
        for fi, zn in enumerate(sub.quad_zones):
            if zn == "hyb_torso_front" or (shirt_style == ShirtStyle.TANK_TOP and zn == "hyb_torso_back"):
                is_f_q = (zn == "hyb_torso_front")
                u0_b, v0_b, u1_b, v1_b = (uf0, vf0, uf1, vf1) if is_f_q else (ub0, vb0, ub1, vb1)
                uc_b, vc_b = (u_fc, v_fc) if is_f_q else (u_bc, v_bc)
                sx_b = 1.0 if is_f_q else -1.0
                qa, qb, qc, qd = sub.quads[fi]
                new_uvs = []
                for sv_i in (qa, qb, qc, qd):
                    vx, vy, _ = sub.verts[sv_i]
                    vy_uv = min(th * 0.494, vy)
                    u_p = max(u0_b - 0.02, min(u1_b + 0.02, uc_b + sx_b * (vx / tor_uv_ref) * (u1_b - u0_b) * tor_uv_span))
                    v_p = max(v0_b - 0.02, min(v1_b + 0.02, vc_b - (vy_uv / tor_uv_ref) * (v1_b - v0_b) * tor_uv_span))
                    new_uvs.append((float(u_p), float(v_p)))
                sub.quad_uvs[fi] = new_uvs
    mesh = _compile_quad_manifold_data(sub, rest, subdiv_levels=0)

    # Identify per-triangle masks cleanly from subdivided quad zones (2 tris per quad)
    n_q = len(sub.quad_zones)
    is_l_low = np.zeros(n_q * 2, dtype=bool)
    is_r_low = np.zeros(n_q * 2, dtype=bool)
    is_skin_tri = np.zeros(n_q * 2, dtype=bool)
    for fi, zn in enumerate(sub.quad_zones):
        if zn == "arm_L_lower":
            is_l_low[fi * 2] = True
            is_l_low[fi * 2 + 1] = True
        elif zn == "arm_R_lower":
            is_r_low[fi * 2] = True
            is_r_low[fi * 2 + 1] = True
        if fi < len(sub.quad_skin) and sub.quad_skin[fi]:
            is_skin_tri[fi * 2] = True
            is_skin_tri[fi * 2 + 1] = True
    tri_mask_base = ~(is_l_low | is_r_low)

    # Identify wrist & distal-forearm simulation vertex rings on Left & Right arms for 2.5D hand attachment
    def _ring_indices(is_left_s: bool) -> Tuple[np.ndarray, np.ndarray]:
        u_b = BONE_INDEX["upper_arm_L" if is_left_s else "upper_arm_R"]
        l_b = BONE_INDEX["lower_arm_L" if is_left_s else "lower_arm_R"]
        tw_b = BONE_INDEX["forearm_twist_L" if is_left_s else "forearm_twist_R"]
        h_b = BONE_INDEX["hand_L" if is_left_s else "hand_R"]
        sh_p = rest.bone_heads[u_b]
        ax_r = rest.bone_dirs[u_b]
        sv = mesh.sim_verts
        b0 = mesh.bone_ids[:, 0]
        on_arm = (b0 == h_b) | (b0 == l_b) | (b0 == tw_b)
        d_al = (sv - sh_p) @ ax_r
        wri_dist = float(np.linalg.norm(rest.bone_heads[h_b] - sh_p))
        elb_dist = float(np.linalg.norm(rest.bone_heads[l_b] - sh_p))
        eff_larm_len = max(rest.arm_r * 2.0, wri_dist - elb_dist)
        w_idx = np.nonzero(on_arm & (d_al >= wri_dist - rest.arm_r * 0.14) & (d_al <= wri_dist + rest.arm_r * 0.05))[0].astype(np.int32)
        f_idx = np.nonzero(on_arm & (d_al >= wri_dist - eff_larm_len * 0.35) & (d_al <= wri_dist - eff_larm_len * 0.14))[0].astype(np.int32)
        return w_idx, f_idx

    w_l, f_l = _ring_indices(True)
    w_r, f_r = _ring_indices(False)

    # Structural quad-edge CSR adjacency for O(V) Numba Taubin curvature fairing
    n_sv = mesh.sim_verts.shape[0]
    q_arr = mesh.sim_quads
    e_raw = np.vstack([q_arr[:, [0, 1]], q_arr[:, [1, 2]], q_arr[:, [2, 3]], q_arr[:, [3, 0]]])
    e_sym = np.vstack([e_raw, e_raw[:, [1, 0]]])
    e_uniq = np.unique(e_sym, axis=0)
    nbr_offsets = np.zeros(n_sv + 1, dtype=np.int32)
    np.add.at(nbr_offsets[1:], e_uniq[:, 0], 1)
    np.cumsum(nbr_offsets, out=nbr_offsets)
    nbr_indices = e_uniq[:, 1].astype(np.int32)
    smooth_weights = np.ones(n_sv, dtype=np.float32)
    smooth_weights[w_l] = 0.0
    smooth_weights[w_r] = 0.0
    # Smooth C1 ramp out of collar/torso into outer arm cylinders so Taubin fairs deltoid without a hard wall
    ax_abs = np.abs(mesh.sim_verts[:, 0])
    x_s0 = float(sh_x_hyb) + float(rest.uarm_len) * 0.0481
    x_s1 = float(sh_x_hyb) + float(rest.uarm_len) * 0.3527
    t_arm = np.clip((ax_abs - x_s0) / max(1e-4, x_s1 - x_s0), 0.0, 1.0)
    smooth_weights *= (1.0 - t_arm * t_arm * (3.0 - 2.0 * t_arm)).astype(np.float32)
    inner_collar = (ax_abs < neck_half * 0.92) & (mesh.sim_verts[:, 1] > th * 0.485)
    smooth_weights[inner_collar] = 0.0
    # Smooth C1 hem lock ramp from -0.34*th -> -0.465*th (eliminates abrupt Taubin skirt kink near hem!)
    t_hem = np.clip((mesh.sim_verts[:, 1] - (-th * 0.465)) / max(1e-4, th * 0.125), 0.0, 1.0)
    smooth_weights *= (t_hem * t_hem * (3.0 - 2.0 * t_hem)).astype(np.float32)
    elb_band = float(rest.uarm_len) * 0.38
    elb_idx_l: List[np.ndarray] = []
    elb_side_l: List[np.ndarray] = []
    elb_srel_l: List[np.ndarray] = []
    elb_r_l: List[np.ndarray] = []
    for s_id, (u_b_e, l_b_e) in enumerate((
        (BONE_INDEX["upper_arm_L"], BONE_INDEX["lower_arm_L"]),
        (BONE_INDEX["upper_arm_R"], BONE_INDEX["lower_arm_R"]),
    )):
        el_p = rest.bone_heads[l_b_e]
        ax_e = rest.bone_dirs[u_b_e]
        on_elb = np.isin(mesh.bone_ids[:, 0], (u_b_e, l_b_e))
        rel_e = mesh.sim_verts - el_p
        d_ax_e = rel_e @ ax_e
        in_band = on_elb & (np.abs(d_ax_e) < elb_band)
        if np.any(in_band):
            w_el = 0.10 * 0.5 * (1.0 + np.cos(np.pi * np.abs(d_ax_e[in_band]) / elb_band))
            smooth_weights[in_band] = np.maximum(smooth_weights[in_band], w_el.astype(np.float32))
            sel_e = np.nonzero(in_band)[0].astype(np.int32)
            perp_e = rel_e[sel_e] - np.outer(d_ax_e[sel_e], ax_e)
            r_e = np.linalg.norm(perp_e, axis=1).astype(np.float32)
            elb_idx_l.append(sel_e)
            elb_side_l.append(np.full(sel_e.shape[0], s_id, dtype=np.int32))
            elb_srel_l.append((d_ax_e[sel_e] / elb_band).astype(np.float32))
            elb_r_l.append(r_e)
    is_short_slv_pre = (not long_sleeve) and (not is_tank_pre)
    for u_b_s in (BONE_INDEX["upper_arm_L"], BONE_INDEX["upper_arm_R"]):
        sh_p_s = rest.bone_heads[u_b_s]
        ax_s = rest.bone_dirs[u_b_s]
        on_u = (mesh.bone_ids[:, 0] == u_b_s)
        ts_u = ((mesh.sim_verts - sh_p_s) @ ax_s) / max(1e-4, float(rest.uarm_len))
        mid_u = on_u & (ts_u >= 0.10) & (ts_u <= 0.92)
        if is_short_slv_pre:
            # Keep the rigid 3D beveled short-sleeve cuff overhang crisp (never collapse inner cuff cavity!)
            mid_u = mid_u & (mesh.tether_stiffness < 0.995)
        if np.any(mid_u):
            fade_u = np.clip((0.92 - ts_u[mid_u]) / 0.14, 0.0, 1.0)
            s_floor = np.float32(0.18) * (fade_u * fade_u * (3.0 - 2.0 * fade_u)).astype(np.float32)
            smooth_weights[mid_u] = np.maximum(smooth_weights[mid_u], s_floor)
        if is_short_slv_pre:
            ss_cuff_mask = on_u & (ts_u >= 0.28) & (ts_u <= 0.72) & (mesh.tether_stiffness >= 0.995)
            smooth_weights[ss_cuff_mask] = 0.0
    if not long_sleeve:
        wri_band = float(rest.arm_r) * 0.65
        for tw_b_w, h_b_w in (
            (BONE_INDEX["forearm_twist_L"], BONE_INDEX["hand_L"]),
            (BONE_INDEX["forearm_twist_R"], BONE_INDEX["hand_R"]),
        ):
            wr_p_s = rest.bone_heads[h_b_w]
            ax_w_s = rest.bone_dirs[h_b_w]
            on_wri = (mesh.bone_ids[:, 0] == tw_b_w) | (mesh.bone_ids[:, 0] == h_b_w)
            rel_w = mesh.sim_verts - wr_p_s
            d_ax_w = rel_w @ ax_w_s
            perp_w = np.linalg.norm(rel_w - np.outer(d_ax_w, ax_w_s), axis=1)
            in_w = on_wri & (np.abs(d_ax_w) < wri_band) & (perp_w <= float(rest.arm_r) * 0.95)
            if np.any(in_w):
                w_wri = 0.14 * 0.5 * (1.0 + np.cos(np.pi * np.abs(d_ax_w[in_w]) / wri_band))
                smooth_weights[in_w] = np.maximum(smooth_weights[in_w], w_wri.astype(np.float32))
    else:
        wri_skin_band = float(rest.arm_r) * 0.55
        for tw_b_w, h_b_w in (
            (BONE_INDEX["forearm_twist_L"], BONE_INDEX["hand_L"]),
            (BONE_INDEX["forearm_twist_R"], BONE_INDEX["hand_R"]),
        ):
            wr_p_s = rest.bone_heads[h_b_w]
            ax_w_s = rest.bone_dirs[h_b_w]
            on_wri = (mesh.bone_ids[:, 0] == tw_b_w) | (mesh.bone_ids[:, 0] == h_b_w)
            rel_w = mesh.sim_verts - wr_p_s
            d_ax_w = rel_w @ ax_w_s
            perp_w = np.linalg.norm(rel_w - np.outer(d_ax_w, ax_w_s), axis=1)
            in_w = on_wri & (d_ax_w > float(rest.arm_r) * 0.02) & (d_ax_w < wri_skin_band) & (perp_w <= float(rest.arm_r) * 0.95)
            if np.any(in_w):
                t_w = (d_ax_w[in_w] - float(rest.arm_r) * 0.02) / max(1e-4, wri_skin_band - float(rest.arm_r) * 0.02)
                w_wri = 0.38 * np.sin(np.pi * t_w)
                smooth_weights[in_w] = np.maximum(smooth_weights[in_w], w_wri.astype(np.float32))
    # Smooth Taubin fairing across thumb CMC/MCP saddle so opposing thumb rolls gradually without a root crease
    saddle_band = float(rest.arm_r) * 0.44
    for sfx_th in ("L", "R"):
        h_th = BONE_INDEX[f"hand_{sfx_th}"]
        tc_th = BONE_INDEX[f"thumb_cmc_{sfx_th}"]
        tm_th = BONE_INDEX[f"thumb_{sfx_th}"]
        saddle_c = 0.35 * rest.bone_heads[tc_th] + 0.65 * rest.bone_heads[tm_th]
        on_th = np.isin(mesh.bone_ids[:, 0], (h_th, tc_th, tm_th))
        d_sad = np.linalg.norm(mesh.sim_verts - saddle_c, axis=1)
        in_sad = on_th & (d_sad < saddle_band)
        if np.any(in_sad):
            w_sad = 0.38 * 0.5 * (1.0 + np.cos(np.pi * d_sad[in_sad] / saddle_band))
            smooth_weights[in_sad] = np.maximum(smooth_weights[in_sad], w_sad.astype(np.float32))

    # Dedicated post-sculpt shaft & shoulder-cap fairing weights (0 on collar/cuff/hand)
    arm_fair_weights = np.zeros(n_sv, dtype=np.float32)
    for cl_b_f, u_b_f, l_b_f, tw_b_f, h_b_f in (
        (BONE_INDEX["clavicle_L"], BONE_INDEX["upper_arm_L"], BONE_INDEX["lower_arm_L"], BONE_INDEX["forearm_twist_L"], BONE_INDEX["hand_L"]),
        (BONE_INDEX["clavicle_R"], BONE_INDEX["upper_arm_R"], BONE_INDEX["lower_arm_R"], BONE_INDEX["forearm_twist_R"], BONE_INDEX["hand_R"]),
    ):
        sh_p_f, el_p_f = rest.bone_heads[u_b_f], rest.bone_heads[l_b_f]
        ax_f = rest.bone_dirs[u_b_f]
        d_al = (mesh.sim_verts - sh_p_f) @ ax_f
        u_len_f = max(1e-4, float(np.linalg.norm(el_p_f - sh_p_f)))
        end_lim = float(arm_end_dist - rest.arm_r * (0.28 if long_sleeve else 0.18))

        cap_lo = -u_len_f * (0.18 if long_sleeve else 0.06)
        cap_hi = u_len_f * (0.36 if long_sleeve else 0.24)
        on_cap = (
            np.isin(mesh.bone_ids[:, 0], (u_b_f, cl_b_f, BONE_INDEX["spine_chest"]))
            & (mesh.sim_verts[:, 1] < th * 0.475)
            & (np.abs(mesh.sim_verts[:, 0]) > neck_half * 1.05)
            & (d_al >= cap_lo)
            & (d_al <= cap_hi)
        )
        if np.any(on_cap):
            dc = d_al[on_cap]
            rads_c = np.linalg.norm(mesh.sim_verts[on_cap] - (sh_p_f + np.outer(dc, ax_f)), axis=1)
            keep_c = rads_c <= float(rest.arm_r) * 1.45
            if np.any(keep_c):
                sel_c = np.nonzero(on_cap)[0][keep_c]
                dsc = dc[keep_c]
                wc_in = np.clip((dsc - cap_lo) / max(1e-4, u_len_f * 0.14), 0.0, 1.0)
                wc_out = np.clip((cap_hi - dsc) / max(1e-4, u_len_f * 0.12), 0.0, 1.0)
                wc_in = wc_in * wc_in * (3.0 - 2.0 * wc_in)
                wc_out = wc_out * wc_out * (3.0 - 2.0 * wc_out)
                arm_fair_weights[sel_c] = np.maximum(
                    arm_fair_weights[sel_c],
                    ((0.82 if long_sleeve else 0.45) * wc_in * wc_out).astype(np.float32),
                )

        on_arm = np.isin(mesh.bone_ids[:, 0], (u_b_f, l_b_f, tw_b_f))
        in_shaft = on_arm & (d_al >= u_len_f * 0.06) & (d_al <= end_lim)
        if np.any(in_shaft):
            ds = d_al[in_shaft]
            w_in = np.clip((ds - u_len_f * 0.06) / max(1e-4, u_len_f * 0.14), 0.0, 1.0)
            w_out = np.clip((end_lim - ds) / max(1e-4, rest.arm_r * 0.55), 0.0, 1.0)
            w_in = w_in * w_in * (3.0 - 2.0 * w_in)
            w_out = w_out * w_out * (3.0 - 2.0 * w_out)
            # Smooth C1 studio elbow arc fairing across BOTH full-sleeve and bare/short-sleeve arms (zero origami crimp!)
            d_elb = np.abs(ds - u_len_f) / max(1e-4, u_len_f * 0.24)
            elb_mod = (0.60 + 0.40 * np.clip(d_elb, 0.0, 1.0)) if long_sleeve else (0.64 + 0.36 * np.clip(d_elb, 0.0, 1.0))
            fair_amp = 0.65 if long_sleeve else 0.68
            arm_fair_weights[in_shaft] = np.maximum(
                arm_fair_weights[in_shaft],
                (fair_amp * w_in * w_out * elb_mod).astype(np.float32),
            )

    # Precompute upper-arm AND forearm rest radial thickness around bone axes for full-arm volume guard
    vol_idx_list: List[np.ndarray] = []
    vol_side_list: List[np.ndarray] = []
    vol_r_list: List[np.ndarray] = []
    b0_arr = mesh.bone_ids[:, 0]
    for s_id, (u_b, c_b) in ((0, (BONE_INDEX["upper_arm_L"], BONE_INDEX["clavicle_L"])), (1, (BONE_INDEX["upper_arm_R"], BONE_INDEX["clavicle_R"]))):
        sh_p = rest.bone_heads[u_b]
        el_p = rest.bone_heads[BONE_INDEX["lower_arm_L" if s_id == 0 else "lower_arm_R"]]
        ax_b = el_p - sh_p
        ax_l2 = max(1e-5, float(np.dot(ax_b, ax_b)))
        cand = np.nonzero((b0_arr == u_b) | (b0_arr == c_b))[0]
        if cand.size > 0:
            vecs = mesh.sim_verts[cand] - sh_p
            ts = (vecs @ ax_b) / ax_l2
            proj_all = sh_p + np.outer(ts, ax_b)
            rads_all = np.linalg.norm(mesh.sim_verts[cand] - proj_all, axis=1)
            keep = (ts >= 0.06) & (ts <= 0.84) & (rads_all <= float(rest.arm_r) * 1.28)
            _, up_v_vol, _ = _arm_ring_frame(rest.bone_dirs[u_b], is_left=(s_id == 0))
            up_dot_vol = (mesh.sim_verts[cand] - proj_all) @ up_v_vol
            # Exclude proximal underside armpit pocket from shaft radial expansion across ALL garments so
            # volume enforcement never slams lowered armpit fabric/skin back into the ribcage wall!
            keep = keep & ~((ts < 0.38) & (up_dot_vol < float(rest.arm_r) * 0.06))
            sel = cand[keep].astype(np.int32)
            if sel.size > 0:
                rads = rads_all[keep].astype(np.float32)
                vol_idx_list.append(sel)
                vol_side_list.append(np.full(sel.shape[0], s_id, dtype=np.int32))
                vol_r_list.append(rads)
    n_uarm_vol = sum(len(x) for x in vol_idx_list)

    for s_id, (l_b, tw_b, h_b) in (
        (0, (BONE_INDEX["lower_arm_L"], BONE_INDEX["forearm_twist_L"], BONE_INDEX["hand_L"])),
        (1, (BONE_INDEX["lower_arm_R"], BONE_INDEX["forearm_twist_R"], BONE_INDEX["hand_R"])),
    ):
        el_p = rest.bone_heads[l_b]
        wr_p = rest.bone_heads[h_b]
        ax_b = wr_p - el_p
        ax_l2 = max(1e-5, float(np.dot(ax_b, ax_b)))
        cand = np.nonzero((b0_arr == l_b) | (b0_arr == tw_b))[0]
        if cand.size > 0:
            vecs = mesh.sim_verts[cand] - el_p
            ts = (vecs @ ax_b) / ax_l2
            keep = (ts >= 0.15) & (ts <= 0.88)
            sel = cand[keep].astype(np.int32)
            if sel.size > 0:
                proj = el_p + np.outer(ts[keep], ax_b)
                rads = np.linalg.norm(mesh.sim_verts[sel] - proj, axis=1).astype(np.float32)
                vol_idx_list.append(sel)
                vol_side_list.append(np.full(sel.shape[0], s_id, dtype=np.int32))
                vol_r_list.append(rads)

    arm_vol_idx = np.concatenate(vol_idx_list) if vol_idx_list else np.zeros(0, dtype=np.int32)
    arm_vol_side = np.concatenate(vol_side_list) if vol_side_list else np.zeros(0, dtype=np.int32)
    arm_vol_r = np.concatenate(vol_r_list) if vol_r_list else np.zeros(0, dtype=np.float32)

    mus_idx_l, mus_side_l, mus_part_l, mus_t_l, mus_r_l = [], [], [], [], []
    for s_id, (u_b, l_b, tw_b, h_b) in (
        (0, (BONE_INDEX["upper_arm_L"], BONE_INDEX["lower_arm_L"], BONE_INDEX["forearm_twist_L"], BONE_INDEX["hand_L"])),
        (1, (BONE_INDEX["upper_arm_R"], BONE_INDEX["lower_arm_R"], BONE_INDEX["forearm_twist_R"], BONE_INDEX["hand_R"])),
    ):
        sh_p, el_p, wr_p = rest.bone_heads[u_b], rest.bone_heads[l_b], rest.bone_heads[h_b]
        for part_id, p_a, p_b, valid_b, t_lo, t_hi in (
            (0, sh_p, el_p, (u_b, l_b), 0.20, 0.88),
            (1, el_p, wr_p, (l_b, tw_b), 0.05, 0.54),
        ):
            ax_b = p_b - p_a
            ax_l2 = max(1e-5, float(np.dot(ax_b, ax_b)))
            cand = np.nonzero(np.isin(b0_arr, valid_b))[0]
            if cand.size > 0:
                vecs = mesh.sim_verts[cand] - p_a
                ts = (vecs @ ax_b) / ax_l2
                proj = p_a + np.outer(ts, ax_b)
                rads = np.linalg.norm(mesh.sim_verts[cand] - proj, axis=1)
                keep = (ts >= t_lo) & (ts <= t_hi) & (rads <= float(rest.arm_r) * 1.25)
                sel = cand[keep].astype(np.int32)
                if sel.size > 0:
                    mus_idx_l.append(sel)
                    mus_side_l.append(np.full(sel.shape[0], s_id, dtype=np.int32))
                    mus_part_l.append(np.full(sel.shape[0], part_id, dtype=np.int32))
                    mus_t_l.append(ts[keep].astype(np.float32))
                    mus_r_l.append(rads[keep].astype(np.float32))
    cloth_damp = 0.00 if long_sleeve else 1.0
    arm_muscle_scale = float(_resolve_3d_arm_muscle(config) * cloth_damp)
    # Crisp tailored cylindrical elbow corner (0.52..0.58 enters tailored cloth branch < 0.60 with full miter corner)
    arm_elbow_scale = (
        0.54 if shirt_style == ShirtStyle.SUIT
        else (0.52 if shirt_style == ShirtStyle.DRESS_SHIRT else (0.56 if shirt_style == ShirtStyle.HOODIE else 1.0))
    )

    # Precompute upper shoulder-to-deltoid bridge vertices with C2 vertical & Z falloff (zero lateral crease cliffs!)
    arch_idx_l: List[np.ndarray] = []
    arch_side_l: List[np.ndarray] = []
    arch_t_l: List[np.ndarray] = []
    arch_w_l: List[np.ndarray] = []
    x_in_a = float(neck_half) * 0.92
    x_out_a = float(sh_x_hyb) + float(rest.uarm_len) * 0.5400
    x_span_a = max(1e-4, x_out_a - x_in_a)
    sv = mesh.sim_verts
    ar_f = max(1e-4, float(rest.arm_r))
    for s_id, sx_s, u_b_k, valid_b in (
        (0, -1.0, BONE_INDEX["upper_arm_L"], (BONE_INDEX["spine_chest"], BONE_INDEX["clavicle_L"], BONE_INDEX["upper_arm_L"])),
        (1, 1.0, BONE_INDEX["upper_arm_R"], (BONE_INDEX["spine_chest"], BONE_INDEX["clavicle_R"], BONE_INDEX["upper_arm_R"])),
    ):
        ax_side = rest.bone_dirs[u_b_k]
        slope_y = float(ax_side[1] / max(1e-4, abs(float(ax_side[0]))))
        dx_arm = np.maximum(0.0, (sv[:, 0] * sx_s) - float(sh_x_hyb))
        arm_cl_y = float(sh_y_hyb) + dx_arm * slope_y
        y_lo_f = arm_cl_y + ar_f * (0.02 if is_tank_pre else 0.06)
        on_side = np.isin(b0_arr, valid_b) & ((sv[:, 0] * sx_s) >= x_in_a) & ((sv[:, 0] * sx_s) <= x_out_a) & (sv[:, 1] > y_lo_f)
        if is_short_slv_pre:
            # Never push buried rigid short-sleeve inner-cuff rings through the outer sleeve wall on Waving/Overhead!
            on_side = on_side & (mesh.tether_stiffness < 0.995)
        sel = np.nonzero(on_side)[0].astype(np.int32)
        if sel.size > 0:
            t_vals = np.clip(((sv[sel, 0] * sx_s) - x_in_a) / x_span_a, 0.0, 1.0).astype(np.float32)
            uy = np.clip((sv[sel, 1] - y_lo_f[sel]) / max(1e-4, ar_f * 0.60), 0.0, 1.0)
            wy = uy * uy * (3.0 - 2.0 * uy)
            uz = np.clip((ar_f * 1.10 - np.abs(sv[sel, 2])) / max(1e-4, ar_f * 0.72), 0.0, 1.0)
            wz = uz * uz * (3.0 - 2.0 * uz)
            w_vals = (wy * wz).astype(np.float32)
            keep_w = w_vals > 1e-3
            if np.any(keep_w):
                sel_k = sel[keep_w]
                arch_idx_l.append(sel_k)
                arch_side_l.append(np.full(sel_k.shape[0], s_id, dtype=np.int32))
                arch_t_l.append(t_vals[keep_w])
                arch_w_l.append(w_vals[keep_w])
                arm_fair_weights[sel_k] = np.maximum(arm_fair_weights[sel_k], (0.52 * w_vals[keep_w]).astype(np.float32))
    sh_arch_idx = np.concatenate(arch_idx_l) if arch_idx_l else np.zeros(0, dtype=np.int32)
    sh_arch_side = np.concatenate(arch_side_l) if arch_side_l else np.zeros(0, dtype=np.int32)
    sh_arch_t = np.concatenate(arch_t_l) if arch_t_l else np.zeros(0, dtype=np.float32)
    sh_arch_w = np.concatenate(arch_w_l) if arch_w_l else np.zeros(0, dtype=np.float32)

    # Precompute rest-parameterized underside axillary arch indices (mirror of sh_arch_* on armpit bottom!)
    # Enables exact C2 tangent-continuous raised-arm armpit fairing (eliminates boxy Pointing/Waving underarm sag!)
    ax_idx_l: List[np.ndarray] = []
    ax_side_l: List[np.ndarray] = []
    ax_t_l: List[np.ndarray] = []
    ax_w_l: List[np.ndarray] = []
    for s_id, sx_s, u_b, c_b in (
        (0, -1.0, BONE_INDEX["upper_arm_L"], BONE_INDEX["clavicle_L"]),
        (1,  1.0, BONE_INDEX["upper_arm_R"], BONE_INDEX["clavicle_R"]),
    ):
        sh_p_ax = rest.bone_heads[u_b]
        ax_v_ax = rest.bone_dirs[u_b]
        _, up_v_ax, _ = _arm_ring_frame(ax_v_ax, is_left=(s_id == 0))
        rel_ax = sv - sh_p_ax[None, :]
        s_proj = rel_ax @ ax_v_ax
        u_proj = rel_ax @ up_v_ax
        z_abs = np.abs(sv[:, 2])
        # Compute total arm weight (upper_arm + clavicle) so lower ribcage vertices are strictly excluded
        w_ua_ax = np.sum(np.where(mesh.bone_ids == u_b, mesh.bone_weights, 0.0), axis=1)
        w_cl_ax = np.sum(np.where(mesh.bone_ids == c_b, mesh.bone_weights, 0.0), axis=1)
        s_lo_ax = ar_f * 0.12
        s_hi_ax = float(rest.uarm_len) * (0.34 if is_short_slv_pre else 0.44)
        cand_ax = (
            (w_ua_ax > 0.10)
            & ((w_ua_ax + w_cl_ax) > 0.26)
            & ((sv[:, 0] * sx_s) >= float(sh_x_hyb) * 0.86)
            & (s_proj >= s_lo_ax)
            & (s_proj <= s_hi_ax)
            & (u_proj < -ar_f * 0.15)
            & (z_abs < ar_f * 1.02)
            & (mesh.tether_stiffness < 0.995)
        )
        sel_ax = np.nonzero(cand_ax)[0].astype(np.int32)
        if sel_ax.size > 0:
            t_ax_v = np.clip((s_proj[sel_ax] - s_lo_ax) / max(1e-4, s_hi_ax - s_lo_ax), 0.0, 1.0)
            # Smooth circumferential weight: 1.0 at bottom armpit meridian (z=0), smoothly 0.0 at front/back flanks
            z_norm = np.clip(z_abs[sel_ax] / max(1e-4, ar_f * 0.96), 0.0, 1.0)
            wz_ax = np.sqrt(np.maximum(0.0, 1.0 - z_norm * z_norm))
            u_bot = np.clip((-u_proj[sel_ax] - ar_f * 0.15) / max(1e-4, ar_f * 0.55), 0.0, 1.0)
            wb_ax = u_bot * u_bot * (3.0 - 2.0 * u_bot)
            w_ax_v = (wz_ax * wb_ax).astype(np.float32)
            ax_idx_l.append(sel_ax)
            ax_side_l.append(np.full(sel_ax.shape[0], s_id, dtype=np.int32))
            ax_t_l.append(t_ax_v.astype(np.float32))
            ax_w_l.append(w_ax_v)
    ax_arch_idx = np.concatenate(ax_idx_l) if ax_idx_l else np.zeros(0, dtype=np.int32)
    ax_arch_side = np.concatenate(ax_side_l) if ax_side_l else np.zeros(0, dtype=np.int32)
    ax_arch_t = np.concatenate(ax_t_l) if ax_t_l else np.zeros(0, dtype=np.float32)
    ax_arch_w = np.concatenate(ax_w_l) if ax_w_l else np.zeros(0, dtype=np.float32)

    # Precompute lightweight Pose-Space Deformation (PSD) vertex masks on knuckles, palmar creases & thenar pad
    psd_kn_idx_l: List[int] = []
    psd_kn_par_l: List[int] = []
    psd_kn_bone_l: List[int] = []
    psd_kn_dir_l: List[Tuple[float, float, float]] = []
    psd_kn_w_l: List[float] = []
    psd_cr_idx_l: List[int] = []
    psd_cr_par_l: List[int] = []
    psd_cr_bone_l: List[int] = []
    psd_cr_dir_l: List[Tuple[float, float, float]] = []
    psd_cr_w_l: List[float] = []
    psd_th_idx_l: List[int] = []
    psd_th_side_l: List[int] = []
    psd_th_dir_l: List[Tuple[float, float, float]] = []
    psd_th_w_l: List[float] = []

    fwd_world = np.array([0.0, 0.0, 1.0], dtype=np.float32)
    r_u_fracs_psd = (0.224, 0.232, 0.220, 0.192)
    hand_fair_weights = np.zeros(n_sv, dtype=np.float32)
    flex_bone_arr = np.full(n_sv, -1, dtype=np.int32)
    flex_w_arr = np.zeros(n_sv, dtype=np.float32)
    hand_ao_idx_l: List[int] = []
    hand_ao_side_l: List[int] = []
    hand_ao_digit_l: List[int] = []
    hand_ao_base_l: List[float] = []
    hand_ao_fb_l: List[int] = []
    hand_ao_fw_l: List[float] = []

    for is_l_p in (True, False):
        sfx = "L" if is_l_p else "R"
        side_i = 0 if is_l_p else 1
        hand_p_b = BONE_INDEX[f"hand_{sfx}"]
        _, up_h_psd, fwd_h_psd_d = _hand_ring_frame(rest.bone_dirs[BONE_INDEX[f"upper_arm_{sfx}"]], is_l_p)
        fwd_h_psd = fwd_h_psd_d.astype(np.float32)
        uln_p_b = BONE_INDEX[f"metacarpal_ulnar_{sfx}"]
        t_cmc_p_b = BONE_INDEX[f"thumb_cmc_{sfx}"]
        th_mcp_p_b = BONE_INDEX[f"thumb_{sfx}"]
        th_ip_p_b = BONE_INDEX[f"thumb_tip_{sfx}"]
        palm_w_p = 0.540 * float(hand_ar_ref)
        r_f_est = 0.118 * float(hand_ar_ref)

        for (d_name, palm_p_b), r_u_frac in zip(
            (("index", hand_p_b), ("middle", hand_p_b), ("ring", uln_p_b), ("pinky", uln_p_b)),
            r_u_fracs_psd,
        ):
            b_mcp = BONE_INDEX[f"{d_name}_{sfx}"]
            b_pip = BONE_INDEX[f"{d_name}_pip_{sfx}"]
            b_dip = BONE_INDEX[f"{d_name}_tip_{sfx}"]
            f_dir = rest.bone_dirs[b_mcp]
            # Derive exact finger length directly from rest skeleton (never stale hardcoded multipliers)
            f_len_n = max(1e-4, abs(float(np.dot(rest.bone_heads[b_pip] - rest.bone_heads[b_mcp], f_dir))) / 0.46)
            f_z = fwd_h_psd - f_dir * float(np.dot(fwd_h_psd, f_dir))
            f_z /= max(1e-5, float(np.linalg.norm(f_z)))
            f_u = np.cross(f_z, f_dir)
            f_u /= max(1e-5, float(np.linalg.norm(f_u)))
            r_u_max = 0.85 * r_u_frac * palm_w_p
            digit_mask = np.isin(mesh.bone_ids[:, 0], (palm_p_b, hand_p_b, b_mcp, b_pip, b_dip))
            cand_v = np.nonzero(digit_mask)[0]
            if cand_v.size == 0:
                continue
            for par_b, j_b, band_len, is_knuckle_joint, lat_clip in (
                (palm_p_b, b_mcp, f_len_n * 0.13, True, True),
                (b_mcp, b_pip, f_len_n * 0.11, True, False),
                (b_pip, b_dip, f_len_n * 0.085, False, False),
            ):
                j_pos = rest.bone_heads[j_b]
                rel = sv[cand_v] - j_pos
                d_ax = rel @ f_dir
                d_u = rel @ f_u
                d_z = rel @ f_z
                d_perp = np.linalg.norm(rel - np.outer(d_ax, f_dir), axis=1)
                near = (np.abs(d_ax) <= band_len) & (d_perp <= r_f_est * 1.65)
                if lat_clip:
                    near = near & (np.abs(d_u) <= r_u_max)
                for ci in np.nonzero(near)[0]:
                    vi = int(cand_v[ci])
                    bell = 0.5 * (1.0 + math.cos(math.pi * float(d_ax[ci]) / max(1e-5, band_len)))
                    z_norm = float(d_z[ci]) / max(1e-5, float(d_perp[ci]))
                    # Light joint-band fairing irons out faceted DQS bends while keeping tips/nails crisp
                    if mesh.bone_ids[vi, 0] != b_dip:
                        hand_fair_weights[vi] = max(hand_fair_weights[vi], float(0.30 * bell))
                    if is_knuckle_joint and z_norm < -0.15:
                        w_d = min(1.0, (-z_norm - 0.15) / 0.70)
                        psd_kn_idx_l.append(vi)
                        psd_kn_par_l.append(par_b)
                        psd_kn_bone_l.append(j_b)
                        psd_kn_dir_l.append((float(-f_z[0]), float(-f_z[1]), float(-f_z[2])))
                        psd_kn_w_l.append(0.065 * r_f_est * bell * w_d)
                    elif z_norm > 0.25:
                        w_p = min(1.0, (z_norm - 0.25) / 0.55)
                        psd_cr_idx_l.append(vi)
                        psd_cr_par_l.append(par_b)
                        psd_cr_bone_l.append(j_b)
                        psd_cr_dir_l.append((float(-f_z[0]), float(-f_z[1]), float(-f_z[2])))
                        psd_cr_w_l.append(0.045 * r_f_est * bell * w_p)
                        fw_c = float(bell * w_p)
                        if fw_c > flex_w_arr[vi]:
                            flex_bone_arr[vi] = j_b
                            flex_w_arr[vi] = fw_c

        # Soft palm bridge fairing across extraordinary web poles + smooth wrist-curl hinge band & PSD
        wri_p_r = rest.bone_heads[hand_p_b]
        ax_p_r = rest.bone_dirs[hand_p_b]
        palm_len_p = 0.84 * 1.030 * float(hand_ar_ref)
        palm_cands = np.nonzero(np.isin(mesh.bone_ids[:, 0], (hand_p_b, uln_p_b)))[0]
        if palm_cands.size > 0:
            d_palm = (sv[palm_cands] - wri_p_r) @ ax_p_r
            in_bridge = (d_palm >= 0.42 * palm_len_p) & (d_palm <= 1.02 * palm_len_p)
            for vi in palm_cands[in_bridge]:
                hand_fair_weights[int(vi)] = max(hand_fair_weights[int(vi)], 0.16)

        twist_p_b = BONE_INDEX[f"forearm_twist_{sfx}"]
        wri_band_len = 0.24 * palm_len_p
        wri_cands = np.nonzero(np.isin(mesh.bone_ids[:, 0], (twist_p_b, hand_p_b)))[0]
        if wri_cands.size > 0:
            rel_w = sv[wri_cands] - wri_p_r
            d_ax_w = rel_w @ ax_p_r
            d_z_w = rel_w @ fwd_h_psd
            d_perp_w = np.linalg.norm(rel_w - np.outer(d_ax_w, ax_p_r), axis=1)
            # Only apply wrist-curl PSD/fairing on bare skin wrist vertices (avoid disturbing stiff suit cuffs)
            is_skin_w = np.abs(d_ax_w) <= wri_band_len
            if long_sleeve:
                is_skin_w = is_skin_w & (d_ax_w >= 0.04 * palm_len_p)
            for ci in np.nonzero(is_skin_w)[0]:
                vi = int(wri_cands[ci])
                bell_w = 0.5 * (1.0 + math.cos(math.pi * float(d_ax_w[ci]) / max(1e-5, wri_band_len)))
                hand_fair_weights[vi] = max(hand_fair_weights[vi], float(0.20 * bell_w))
                z_norm_w = float(d_z_w[ci]) / max(1e-5, float(d_perp_w[ci]))
                if z_norm_w < -0.25:
                    w_dw = min(1.0, (-z_norm_w - 0.25) / 0.65)
                    psd_kn_idx_l.append(vi)
                    psd_kn_par_l.append(twist_p_b)
                    psd_kn_bone_l.append(hand_p_b)
                    psd_kn_dir_l.append((float(-fwd_h_psd[0]), float(-fwd_h_psd[1]), float(-fwd_h_psd[2])))
                    psd_kn_w_l.append(0.085 * 0.205 * float(hand_ar_ref) * bell_w * w_dw)
                elif z_norm_w > 0.30:
                    w_pw = min(1.0, (z_norm_w - 0.30) / 0.55)
                    psd_cr_idx_l.append(vi)
                    psd_cr_par_l.append(twist_p_b)
                    psd_cr_bone_l.append(hand_p_b)
                    psd_cr_dir_l.append((float(-fwd_h_psd[0]), float(-fwd_h_psd[1]), float(-fwd_h_psd[2])))
                    psd_cr_w_l.append(0.055 * 0.205 * float(hand_ar_ref) * bell_w * w_pw)
                    fw_w = float(bell_w * w_pw * 0.85)
                    if fw_w > flex_w_arr[vi]:
                        flex_bone_arr[vi] = hand_p_b
                        flex_w_arr[vi] = fw_w

        # Smooth thenar pad fullness + palmar thumb IP crease tracking
        has_cmc = np.any(mesh.bone_ids == t_cmc_p_b, axis=1)
        th_cands = np.nonzero(has_cmc)[0]
        th_mcp_r = rest.bone_heads[th_mcp_p_b]
        th_dir_r = rest.bone_dirs[th_mcp_p_b]
        th_len_r = 0.68 * float(hand_ar_ref)
        palm_t_r = 0.205 * float(hand_ar_ref)
        if th_cands.size > 0:
            for vi in th_cands:
                cmc_slot = np.nonzero(mesh.bone_ids[vi] == t_cmc_p_b)[0]
                cmc_w = float(mesh.bone_weights[vi, cmc_slot[0]]) if cmc_slot.size > 0 else 0.0
                z_p = float(np.dot(sv[vi] - wri_p_r, fwd_h_psd))
                z_w = max(0.0, min(1.0, (z_p / max(1e-4, palm_t_r) + 0.15) / 0.85))
                w_c = max(0.0, min(1.0, (cmc_w - 0.10) / 0.45))
                ax_t = float(np.dot(sv[vi] - th_mcp_r, th_dir_r))
                base_fade = 1.0 - max(0.0, min(1.0, ax_t / max(1e-4, 0.22 * th_len_r)))
                w_th_psd = z_w * w_c * base_fade
                if w_th_psd > 0.02:
                    psd_th_idx_l.append(int(vi))
                    psd_th_side_l.append(side_i)
                    psd_th_dir_l.append((float(fwd_h_psd[0]), float(fwd_h_psd[1]), float(fwd_h_psd[2])))
                    psd_th_w_l.append(0.10 * palm_t_r * w_th_psd)

        # Thumb MCP & IP joint-band PSD + dynamic palmar crease flexion tracking along canted th_fwd
        up_p_r = up_h_psd
        th_dir_u = th_dir_r.astype(np.float64)
        th_dir_u /= max(1e-6, float(np.linalg.norm(th_dir_u)))
        th_f0 = fwd_h_psd_d - th_dir_u * float(np.dot(fwd_h_psd_d, th_dir_u))
        th_f0 /= max(1e-6, float(np.linalg.norm(th_f0)))
        th_u0 = -up_p_r + th_dir_u * float(np.dot(up_p_r, th_dir_u))
        th_u0 /= max(1e-6, float(np.linalg.norm(th_u0)))
        cant_p_r = math.radians(_THUMB_REST_CANT_DEG)
        th_fwd_p = th_f0 * math.cos(cant_p_r) + th_u0 * math.sin(cant_p_r)
        th_fwd_p /= max(1e-6, float(np.linalg.norm(th_fwd_p)))
        th_cand_v = np.nonzero(np.isin(mesh.bone_ids[:, 0], (t_cmc_p_b, th_mcp_p_b, th_ip_p_b)))[0]
        r_th_est = 0.138 * float(hand_ar_ref)
        if th_cand_v.size > 0:
            d_th_shaft = ((sv[th_cand_v] - th_mcp_r) @ th_dir_u) / max(1e-5, th_len_r)
            in_th_sh = (d_th_shaft >= -0.30) & (d_th_shaft <= 0.66)
            for ci_th_sh in np.nonzero(in_th_sh)[0]:
                vi_th_sh = int(th_cand_v[ci_th_sh])
                u_th_sh = (float(d_th_shaft[ci_th_sh]) + 0.30) / 0.96
                w_th_sh = 0.34 * math.sin(math.pi * max(0.0, min(1.0, u_th_sh)))
                hand_fair_weights[vi_th_sh] = max(hand_fair_weights[vi_th_sh], float(w_th_sh))
            for par_tb, j_tb, band_tl, is_kn_tb in (
                (t_cmc_p_b, th_mcp_p_b, th_len_r * 0.16, True),
                (th_mcp_p_b, th_ip_p_b, th_len_r * 0.14, False),
            ):
                j_tp = rest.bone_heads[j_tb]
                rel_t = sv[th_cand_v] - j_tp
                d_ax_t = rel_t @ th_dir_u
                d_z_t = rel_t @ th_fwd_p
                d_perp_t = np.linalg.norm(rel_t - np.outer(d_ax_t, th_dir_u), axis=1)
                near_t = (np.abs(d_ax_t) <= band_tl) & (d_perp_t <= r_th_est * 1.65)
                for ci in np.nonzero(near_t)[0]:
                    vi = int(th_cand_v[ci])
                    bell_t = 0.5 * (1.0 + math.cos(math.pi * float(d_ax_t[ci]) / max(1e-5, band_tl)))
                    # Smooth post-PSD fairing along thumb CMC/MCP/IP bends (keeps nail/tip dome crisp)
                    hand_fair_weights[vi] = max(hand_fair_weights[vi], float((0.40 if is_kn_tb else 0.28) * bell_t))
                    z_norm_t = float(d_z_t[ci]) / max(1e-5, float(d_perp_t[ci]))
                    if is_kn_tb and z_norm_t < -0.20:
                        w_dt = min(1.0, (-z_norm_t - 0.20) / 0.65)
                        psd_kn_idx_l.append(vi)
                        psd_kn_par_l.append(par_tb)
                        psd_kn_bone_l.append(j_tb)
                        psd_kn_dir_l.append((float(-th_fwd_p[0]), float(-th_fwd_p[1]), float(-th_fwd_p[2])))
                        psd_kn_w_l.append(0.024 * r_th_est * bell_t * w_dt)
                    elif z_norm_t > 0.25:
                        w_pt = min(1.0, (z_norm_t - 0.25) / 0.55)
                        psd_cr_idx_l.append(vi)
                        psd_cr_par_l.append(par_tb)
                        psd_cr_bone_l.append(j_tb)
                        psd_cr_dir_l.append((float(-th_fwd_p[0]), float(-th_fwd_p[1]), float(-th_fwd_p[2])))
                        psd_cr_w_l.append(0.042 * r_th_est * bell_t * w_pt)
                        fw_tc = float(bell_t * w_pt)
                        if fw_tc > flex_w_arr[vi]:
                            flex_bone_arr[vi] = j_tb
                            flex_w_arr[vi] = fw_tc

        # Register all hand/digit sim vertices for real-time pose-aware inter-finger & palm contact AO
        digit_bone_groups = (
            (0, (hand_p_b, uln_p_b)),
            (1, (t_cmc_p_b, th_mcp_p_b, th_ip_p_b)),
            (2, (BONE_INDEX[f"index_{sfx}"], BONE_INDEX[f"index_pip_{sfx}"], BONE_INDEX[f"index_tip_{sfx}"])),
            (3, (BONE_INDEX[f"middle_{sfx}"], BONE_INDEX[f"middle_pip_{sfx}"], BONE_INDEX[f"middle_tip_{sfx}"])),
            (4, (BONE_INDEX[f"ring_{sfx}"], BONE_INDEX[f"ring_pip_{sfx}"], BONE_INDEX[f"ring_tip_{sfx}"])),
            (5, (BONE_INDEX[f"pinky_{sfx}"], BONE_INDEX[f"pinky_pip_{sfx}"], BONE_INDEX[f"pinky_tip_{sfx}"])),
        )
        for d_id, b_grp in digit_bone_groups:
            sel_ao = np.nonzero(np.isin(mesh.bone_ids[:, 0], b_grp))[0]
            for vi in sel_ao:
                vi_i = int(vi)
                if d_id == 0 and float(np.dot(sv[vi_i] - wri_p_r, ax_p_r)) < 0.08 * palm_len_p:
                    continue
                hand_ao_idx_l.append(vi_i)
                hand_ao_side_l.append(side_i)
                hand_ao_digit_l.append(d_id)
                hand_ao_base_l.append(float(sub.ao[vi_i]))
                hand_ao_fb_l.append(int(flex_bone_arr[vi_i]))
                hand_ao_fw_l.append(float(flex_w_arr[vi_i]))

    # Precompute compact sparse pose-adaptive armpit & upper-shoulder fairing weights (0 on collar/hem/cuff/hand)
    ar_f = float(rest.arm_r)
    pit_idx_l: List[np.ndarray] = []
    pit_side_l: List[np.ndarray] = []
    pit_pw_l: List[np.ndarray] = []
    pit_tw_l: List[np.ndarray] = []
    for s_id, u_b_p in ((0, BONE_INDEX["upper_arm_L"]), (1, BONE_INDEX["upper_arm_R"])):
        sh_p = rest.bone_heads[u_b_p]
        side_m = (mesh.sim_verts[:, 0] < 0.0) if s_id == 0 else (mesh.sim_verts[:, 0] > 0.0)
        d_sh = np.linalg.norm(mesh.sim_verts - sh_p[None, :], axis=1)
        dy_sh = mesh.sim_verts[:, 1] - sh_p[1]
        cand_m = side_m & (d_sh < ar_f * 1.92) & (mesh.sim_verts[:, 1] > -th * 0.42)
        if np.any(cand_m):
            c_idx = np.nonzero(cand_m)[0]
            wr = np.clip((ar_f * 1.90 - d_sh[c_idx]) / max(1e-4, ar_f * 0.85), 0.0, 1.0)
            wr = wr * wr * (3.0 - 2.0 * wr)
            wy_p = np.clip((ar_f * 0.20 - dy_sh[c_idx]) / max(1e-4, ar_f * 0.65), 0.0, 1.0)
            wy_p = wy_p * wy_p * (3.0 - 2.0 * wy_p)
            pw = (wr * wy_p).astype(np.float32)
            wy_t = np.clip((dy_sh[c_idx] + ar_f * 0.12) / max(1e-4, ar_f * 0.65), 0.0, 1.0)
            wy_t = wy_t * wy_t * (3.0 - 2.0 * wy_t)
            w_col = np.clip((th * 0.465 - mesh.sim_verts[c_idx, 1]) / max(1e-4, ar_f * 0.50), 0.0, 1.0)
            tw = (wr * wy_t * w_col).astype(np.float32)
            act_m = (pw > 1e-4) | (tw > 1e-4)
            if np.any(act_m):
                pit_idx_l.append(c_idx[act_m].astype(np.int32))
                pit_side_l.append(np.full(int(np.sum(act_m)), s_id, dtype=np.int32))
                pit_pw_l.append(pw[act_m])
                pit_tw_l.append(tw[act_m])
    armpit_fair_idx = np.concatenate(pit_idx_l) if pit_idx_l else np.zeros(0, dtype=np.int32)
    armpit_fair_side = np.concatenate(pit_side_l) if pit_side_l else np.zeros(0, dtype=np.int32)
    armpit_fair_pit_w = np.concatenate(pit_pw_l) if pit_pw_l else np.zeros(0, dtype=np.float32)
    armpit_fair_top_w = np.concatenate(pit_tw_l) if pit_tw_l else np.zeros(0, dtype=np.float32)

    return ConnectedTorsoArmsData(
        mesh=mesh,
        torso_w_2d=tw_2d,
        torso_h_2d=th,
        arm_end_dist=arm_end_dist,
        arm_uv_span_frac=arm_uv_span_frac,
        arm_uv_sh_frac=arm_uv_sh_frac,
        wrist_idx_L=w_l,
        forearm_idx_L=f_l,
        wrist_idx_R=w_r,
        forearm_idx_R=f_r,
        tri_mask_base=tri_mask_base,
        tri_mask_larm_low=is_l_low,
        tri_mask_rarm_low=is_r_low,
        nbr_offsets=nbr_offsets,
        nbr_indices=nbr_indices,
        smooth_weights=smooth_weights,
        arm_vol_idx=arm_vol_idx,
        arm_vol_side=arm_vol_side,
        arm_vol_r=arm_vol_r,
        sh_arch_idx=sh_arch_idx,
        sh_arch_side=sh_arch_side,
        sh_arch_t=sh_arch_t,
        n_uarm_vol=int(n_uarm_vol),
        psd_knuckle_idx=np.asarray(psd_kn_idx_l, dtype=np.int32),
        psd_knuckle_parent=np.asarray(psd_kn_par_l, dtype=np.int32),
        psd_knuckle_bone=np.asarray(psd_kn_bone_l, dtype=np.int32),
        psd_knuckle_dir=np.asarray(psd_kn_dir_l, dtype=np.float32) if psd_kn_dir_l else np.zeros((0, 3), dtype=np.float32),
        psd_knuckle_w=np.asarray(psd_kn_w_l, dtype=np.float32),
        psd_crease_idx=np.asarray(psd_cr_idx_l, dtype=np.int32),
        psd_crease_parent=np.asarray(psd_cr_par_l, dtype=np.int32),
        psd_crease_bone=np.asarray(psd_cr_bone_l, dtype=np.int32),
        psd_crease_dir=np.asarray(psd_cr_dir_l, dtype=np.float32) if psd_cr_dir_l else np.zeros((0, 3), dtype=np.float32),
        psd_crease_w=np.asarray(psd_cr_w_l, dtype=np.float32),
        psd_thenar_idx=np.asarray(psd_th_idx_l, dtype=np.int32),
        psd_thenar_side=np.asarray(psd_th_side_l, dtype=np.int32),
        psd_thenar_dir=np.asarray(psd_th_dir_l, dtype=np.float32) if psd_th_dir_l else np.zeros((0, 3), dtype=np.float32),
        psd_thenar_w=np.asarray(psd_th_w_l, dtype=np.float32),
        elb_idx=np.concatenate(elb_idx_l) if elb_idx_l else np.zeros(0, dtype=np.int32),
        elb_side=np.concatenate(elb_side_l) if elb_side_l else np.zeros(0, dtype=np.int32),
        elb_s_rel=np.concatenate(elb_srel_l) if elb_srel_l else np.zeros(0, dtype=np.float32),
        elb_r=np.concatenate(elb_r_l) if elb_r_l else np.zeros(0, dtype=np.float32),
        arm_mus_idx=np.concatenate(mus_idx_l) if mus_idx_l else np.zeros(0, dtype=np.int32),
        arm_mus_side=np.concatenate(mus_side_l) if mus_side_l else np.zeros(0, dtype=np.int32),
        arm_mus_part=np.concatenate(mus_part_l) if mus_part_l else np.zeros(0, dtype=np.int32),
        arm_mus_t=np.concatenate(mus_t_l) if mus_t_l else np.zeros(0, dtype=np.float32),
        arm_mus_r=np.concatenate(mus_r_l) if mus_r_l else np.zeros(0, dtype=np.float32),
        arm_muscle_scale=arm_muscle_scale,
        arm_fair_weights=arm_fair_weights,
        arm_elbow_scale=arm_elbow_scale,
        tri_mask_skin=is_skin_tri,
        hand_fair_weights=hand_fair_weights,
        hand_ao_vert_idx=np.asarray(hand_ao_idx_l, dtype=np.int32),
        hand_ao_side=np.asarray(hand_ao_side_l, dtype=np.int32),
        hand_ao_digit=np.asarray(hand_ao_digit_l, dtype=np.int32),
        hand_ao_base=np.asarray(hand_ao_base_l, dtype=np.float32),
        hand_ao_flex_bone=np.asarray(hand_ao_fb_l, dtype=np.int32),
        hand_ao_flex_w=np.asarray(hand_ao_fw_l, dtype=np.float32),
        sh_arch_w=sh_arch_w,
        armpit_fair_idx=armpit_fair_idx,
        armpit_fair_side=armpit_fair_side,
        armpit_fair_pit_w=armpit_fair_pit_w,
        armpit_fair_top_w=armpit_fair_top_w,
        ax_arch_idx=ax_arch_idx,
        ax_arch_side=ax_arch_side,
        ax_arch_t=ax_arch_t,
        ax_arch_w=ax_arch_w,
    )


def _compute_vertex_normals_np(verts: np.ndarray, tris: np.ndarray) -> np.ndarray:
    """Computes smooth area-weighted unit vertex normals using NumPy."""
    normals = np.zeros_like(verts, dtype=np.float32)
    v0 = verts[tris[:, 0]]
    v1 = verts[tris[:, 1]]
    v2 = verts[tris[:, 2]]
    fn = np.cross(v1 - v0, v2 - v0)
    np.add.at(normals, tris[:, 0], fn)
    np.add.at(normals, tris[:, 1], fn)
    np.add.at(normals, tris[:, 2], fn)
    lens = np.linalg.norm(normals, axis=1, keepdims=True)
    normals /= np.maximum(lens, 1e-6)
    return normals


__all__ = [
    "BONE_INDEX",
    "BONE_NAMES",
    "BONE_PARENTS",
    "BONE_PARENT_IDS",
    "BONE_TOPO_ORDER",
    "ConnectedTorsoArmsData",
    "NUM_BONES",
    "SkeletonRestPose",
    "TILE_UVS",
    "UV_FACE_BOX",
    "UV_HYB_ARM_L",
    "UV_HYB_ARM_R",
    "UV_HYB_TORSO_B",
    "UV_HYB_TORSO_F",
    "UV_TORSO_BACK_BOX",
    "UV_TORSO_FRONT_BOX",
    "WatertightHumanoidData",
    "build_connected_torso_arms",
]
