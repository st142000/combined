"""
Watertight 3D Deformable Legs, Stepped Ankle Cuffs, and Sculpted 3D Footwear.

Builds closed, Catmull-Clark subdivided all-quad trousers + shoes (dress shoes
for suits/dress shirts, court sneakers for casual/hoodie/athletic rigs), bakes
a crisp 1024x1024 lower-body albedo atlas, and applies DQS + leg volume guards.
"""

from dataclasses import dataclass
import math
from typing import Callable, Any, Dict, List, Optional, Sequence, Tuple
import numpy as np
import skia

from engine.core.surface import Surface, _parse_color
from .anatomy_tissue import (
    LegsTissueData,
    TissueDynamicsState,
    apply_fascia_skin_slide_numba,
    precompute_legs_tissue_data,
    step_soft_tissue_dynamics_numba,
)
from .cor_skinning import (
    apply_csr_stencil_numba,
    apply_leg_anatomy_numba,
    build_catmull_clark_limit_stencil_csr,
    build_manifold_cc_stencil_csr,
    compose_csr_stencils,
    precompute_cor_pivots,
    skin_cor_numba,
)
from .delta_mush import (
    DeltaMushData,
    _laplacian_smooth_sparse_numba,
    apply_delta_mush_numba,
    build_legs_delta_mush_weights,
    precompute_delta_mush,
    relax_sharp_joint_creases_numba,
)
from .anatomy_profile import (
    AnatomicalProfileSpline,
    eval_posterior_glute_relief,
)
from .bone_colliders import (
    BoneColliderData,
    apply_bone_collider_sliding_and_xpbd_skin_numba,
    build_legs_bone_colliders,
    evaluate_live_bone_colliders,
)
from .rbf_psd import (
    RBFPoseSpaceData,
    apply_rbf_psd_rest_numba,
    build_legs_rbf_psd_data,
)
from .volumetric_flesh import (
    VolumetricFleshData,
    apply_volumetric_flesh_and_self_collision_numba,
    build_legs_volumetric_flesh,
    evaluate_live_volumetric_flesh_anchors,
)
from .manifold import (
    BONE_INDEX,
    SkeletonRestPose,
    WatertightHumanoidData,
    _QuadCageBuilder,
    _compile_quad_manifold_data,
    _compute_torso_profile_envelope,
    _subdivide_catmull_clark,
    _compute_rest_skeleton,
    compute_foot_dimensions,
    compute_torso_depth_base,
    sync_auxiliary_rest_bones,
)
from .._opts import clamp_u8, rgb_luminance, shade_rgb
from .._anatomy_specs import _get_shoulder_specs
from ..config import resolve_body_sex
from ..types import BodyType, ShirtStyle

_LEGS_ATLAS_SIZE = 1024

UV_LEGS_PANTS_F = (0.04, 0.04, 0.46, 0.46)
UV_LEGS_PANTS_B = (0.54, 0.04, 0.96, 0.46)
UV_LEGS_SHOE = (0.04, 0.54, 0.46, 0.96)
UV_LEGS_SOLE = (0.54, 0.54, 0.96, 0.96)

# Seamless annular UV constants shared between 3D mesh builders & 2D texture baker
_SHOE_UV_R0 = 0.10
_SHOE_UV_RS = 0.31
_SHOE_UV_VC = 0.28


def _shoe_uv_norm(lat_ux: float, uz: float, s_prof: float) -> Tuple[float, float]:
    """Maps continuous shoe angle `(lat_ux, uz)` & profile `s_prof` onto seamless oval UV `[0..1]^2`."""
    r_base = _SHOE_UV_R0 + _SHOE_UV_RS * max(-0.15, min(1.05, s_prof))
    t_fwd = 0.5 * (1.0 + uz)
    u_n = 0.50 + lat_ux * (r_base * 0.96)
    v_n = _SHOE_UV_VC + uz * (r_base * (0.56 + 1.08 * t_fwd))
    return u_n, v_n


@dataclass
class ConnectedLegsData:
    """Watertight analytical-kinematics legs + sculpted 3D shoes aligned 1:1 to character hip & ankle rig."""
    mesh: WatertightHumanoidData
    hip_x: float
    hip_y: float
    hem_raise: float
    is_dress_shoe: bool
    thigh_vol_idx: np.ndarray
    thigh_vol_side: np.ndarray
    thigh_vol_r: np.ndarray
    shin_vol_idx: np.ndarray
    shin_vol_side: np.ndarray
    shin_vol_r: np.ndarray
    side_vidx_l: Optional[np.ndarray] = None
    side_vidx_r: Optional[np.ndarray] = None
    nbr_offsets: Optional[np.ndarray] = None
    nbr_indices: Optional[np.ndarray] = None
    hip_smooth_weights: Optional[np.ndarray] = None
    psd_hip_flex_l: Optional[np.ndarray] = None
    psd_hip_flex_r: Optional[np.ndarray] = None
    cor_pivots: Optional[np.ndarray] = None
    has_cor: Optional[np.ndarray] = None
    delta_mush: Optional[DeltaMushData] = None
    tissue_data: Optional[LegsTissueData] = None
    bare_mode: bool = False
    osd_cage: Optional["ConnectedLegsData"] = None
    osd_cage_rest: Optional[np.ndarray] = None
    osd_indptr: Optional[np.ndarray] = None
    osd_indices: Optional[np.ndarray] = None
    osd_data: Optional[np.ndarray] = None
    rbf_psd: Optional[RBFPoseSpaceData] = None
    bone_colliders: Optional[BoneColliderData] = None
    volumetric_flesh: Optional[VolumetricFleshData] = None


def _cap_12gon_quads(
    builder: _QuadCageBuilder,
    ring: Sequence[int],
    zone: str,
    uvs_fn: Any,
    upward: bool = True,
    is_skin: bool = True,
) -> None:
    """Caps a CCW-around-+Y 12-gon ring cleanly with 5 all-quad strips (`upward=+Y` or `downward=-Y` outward)."""
    strips = (
        (11, 0, 1, 2),
        (11, 2, 3, 10),
        (10, 3, 4, 9),
        (9, 4, 5, 8),
        (8, 5, 6, 7),
    )
    for a, b, c, d in strips:
        qa = (ring[a], ring[b], ring[c], ring[d]) if upward else (ring[d], ring[c], ring[b], ring[a])
        builder.add_quad(*qa, zone=zone, uvs=[uvs_fn(v) for v in qa], is_skin=is_skin)


def _cap_16gon_quads(
    builder: _QuadCageBuilder,
    ring: Sequence[int],
    zone: str,
    uvs_fn: Any,
    upward: bool = True,
    is_skin: bool = False,
) -> None:
    """Caps a 16-gon ring cleanly with 7 all-quad strips (`upward=+Y` or `downward=-Y` outward)."""
    strips = (
        (15, 0, 1, 2),
        (15, 2, 3, 14),
        (14, 3, 4, 13),
        (13, 4, 5, 12),
        (12, 5, 6, 11),
        (11, 6, 7, 10),
        (10, 7, 8, 9),
    )
    for a, b, c, d in strips:
        qa = (ring[d], ring[c], ring[b], ring[a]) if upward else (ring[a], ring[b], ring[c], ring[d])
        builder.add_quad(*qa, zone=zone, uvs=[uvs_fn(v) for v in qa], is_skin=is_skin)




def _append_studio_5toe_bare_foot(
    builder: _QuadCageBuilder,
    ankle_ring_canon_12: Sequence[int],
    *,
    is_left: bool,
    hx: float,
    sole_y: float,
    ap_y: float,
    lr: float,
    toe_z: float,
    ball_z: float,
    heel_z: float,
    s_b: int,
    f_b: int,
    toe_b: int,
    uv_fn: Callable[[int], Tuple[float, float]],
    zone_front: str = "bare_leg_front",
    zone_back: str = "bare_leg_back",
    vert_meta: Optional[Dict[int, Tuple[float, float, float]]] = None,
    is_female: bool = False,
) -> None:
    """
    Phase 110 Studio-Grade 5-Toe Welded Anatomical Bare Foot (100% Watertight All-Quad Manifold).

    Accepts a canonical 12-gon ankle perimeter `ankle_ring_canon_12[0..11]` where:
      - index `0` = anterior front (`+Z`), `3` = lateral (pinky side), `6` = posterior (`-Z`), `9` = medial (hallux side),
      - traversing `0 -> 3 -> 6 -> 9` matches the `+u_lat` right-hand frame `(hx + m_lat * u_lat, y, z)`.
    Constructs:
      1. Smooth 90-deg ankle -> malleoli & Achilles -> calcaneus heel cup -> medial longitudinal arch
         -> broad metatarsal ball loft (strictly monotonic anterior crease, zero pinch lip!).
      2. Parity-exact 12-gon -> 5-toe forefoot portal (`3 + 3 + 3 + 1 = 10` dorsal/plantar all-quad bridge)
         with recessed interdigital web saddles (`ao = 0.72`).
      3. 5 individual sculpted toes: broad 8-gon Hallux + four 6-gon lesser toes (2nd..5th) with natural
         oblique cascade, resting proximal arch, fleshy distal toe pads flush with `sole_y`, subtle dorsal
         toenail beds, and rounded all-quad distal tip caps.
      4. Smooth oblique MTP ball-of-foot skinning (`foot -> toe`) & ankle (`shin -> foot`) transitions.
    """
    m_lat = -1.0 if is_left else 1.0

    def _pt(u_lat: float, y: float, z: float) -> Tuple[float, float, float]:
        return (hx + m_lat * u_lat, y, z)

    def _w_foot_z(z: float, u_lat: float, w_shin: float = 0.0) -> Dict[int, float]:
        if w_shin > 1e-4:
            return {s_b: w_shin, f_b: 1.0 - w_shin}
        bz_eff = ball_z * (1.06 - 0.14 * max(-1.0, min(1.0, u_lat / max(1e-4, lr * 0.58))))
        if z > bz_eff * 0.86:
            t_tb = max(0.0, min(1.0, (z - bz_eff * 0.86) / max(1e-4, bz_eff * 0.34)))
            wt = t_tb * t_tb * (3.0 - 2.0 * t_tb)
            if wt > 1e-4:
                return {f_b: 1.0 - wt, toe_b: wt}
        return {f_b: 1.0}

    def _add_v(u_lat: float, y: float, z: float, w_shin: float = 0.0, ao: float = 1.0, s_prof: float = 0.6) -> int:
        vid = builder.add_vert(_pt(u_lat, y, z), _w_foot_z(z, u_lat, w_shin), tether=0.95, ao=ao)
        if vert_meta is not None:
            lat_n = max(-1.0, min(1.0, u_lat / max(1e-4, lr * 0.60)))
            uz_n = max(-1.0, min(1.0, z / max(1e-4, toe_z)))
            vert_meta[vid] = (lat_n, uz_n, s_prof)
        return vid

    def _emit_q(v0: int, v1: int, v2: int, v3: int) -> None:
        zc = 0.25 * (builder.verts[v0][2] + builder.verts[v1][2] + builder.verts[v2][2] + builder.verts[v3][2])
        zn = zone_front if zc >= 0.0 else zone_back
        if m_lat > 0.0:
            builder.add_quad(v0, v1, v2, v3, zone=zn, uvs=[uv_fn(v0), uv_fn(v1), uv_fn(v2), uv_fn(v3)], is_skin=True)
        else:
            builder.add_quad(v0, v3, v2, v1, zone=zn, uvs=[uv_fn(v0), uv_fn(v3), uv_fn(v2), uv_fn(v1)], is_skin=True)

    def _emit_1_to_3(a0: int, a1: int, b0: int, b1: int, b2: int, b3: int, m1: int, m2: int) -> None:
        _emit_q(b0, b1, m1, a0)
        _emit_q(m1, m2, a1, a0)
        _emit_q(b1, b2, m2, m1)
        _emit_q(b2, b3, a1, m2)

    z_heel_back = heel_z * (0.94 if is_female else 0.93)
    z_toe_max = toe_z * 0.96
    z_ball_web = z_toe_max * 0.725
    # Phase 139 / 140: Realistic Human Female Bean/Teardrop Footprint:
    # - Compact rounded calcaneus heel cushion (`w_heel`) -> sculpted concave medial arch waist (`w_mid_med`)
    #   & softly convex lateral 5th-metatarsal border (`w_mid_lat`) -> balanced forefoot ball (`W/L ~ 0.34-0.36`)!
    if is_female:
        w_heel = lr * 0.388
        w_mid_med = lr * 0.278
        w_mid_lat = lr * 0.515
        w_ball_med = lr * 0.580
        w_ball_lat = lr * 0.658
    else:
        w_heel = lr * 0.415
        w_mid_med = lr * 0.335
        w_mid_lat = lr * 0.505
        w_ball_med = lr * 0.555
        w_ball_lat = lr * 0.625

    def _add_foot_ring(
        y_top: float, z_top: float,
        y_mid: float, z_mid: float,
        y_bot: float, z_bot: float,
        rx_med: float, rx_lat: float,
        w_shin: float = 0.0,
        arch_lift: float = 0.0,
        flat_sole: float = 0.0,
        dorsal_crown: float = 0.12,
        lat_slope: float = 0.0,
        lat_oblique: float = 0.0,
        malleoli: float = 0.0,
        achilles_pinch: float = 0.0,
        s_prof: float = 0.5,
        ao_sole: float = 0.94,
    ) -> List[int]:
        ring: List[int] = []
        for k in range(12):
            th_k = 2.0 * math.pi * k / 12.0
            su = math.sin(th_k)
            cu = math.cos(th_k)
            rx = rx_lat if su >= 0.0 else rx_med
            if cu < 0.0 and flat_sole > 0.0:
                ab_s, ab_c = abs(su), abs(cu)
                # Phase 139: True superellipse flattening (`p < 1.0` pulls plantar flanks DOWN onto `sole_y`,
                # eliminating the inverted V-keel egg-heel and floating outer sole under L2 OpenSubdiv!)
                su_eff = math.copysign(ab_s ** (1.0 - 0.32 * flat_sole), su)
                cu_eff = -((ab_c) ** (1.0 - 0.68 * flat_sole))
            else:
                su_eff, cu_eff = su, cu
            u_lat = su_eff * rx
            dy_mal, dz_mal = 0.0, 0.0
            if malleoli > 1e-4:
                if k == 9:
                    # Medial malleolus: higher, slightly forward, crisp bony landmark below slender ankle neck
                    u_lat -= lr * 0.096 * malleoli
                    dy_mal += lr * 0.090 * malleoli
                    dz_mal += lr * 0.040 * malleoli
                elif k == 3:
                    # Lateral malleolus: slightly lower & posterior bony landmark
                    u_lat += lr * 0.098 * malleoli
                    dy_mal -= lr * 0.058 * malleoli
                    dz_mal -= lr * 0.046 * malleoli
                elif k in (5, 7) and achilles_pinch > 1e-4:
                    # Concave retromalleolar hollows flanking the Achilles tendon
                    u_lat *= (1.0 - 0.20 * achilles_pinch)
                    dz_mal += lr * 0.028 * achilles_pinch
                elif k == 6 and achilles_pinch > 1e-4:
                    # Crisp posterior Achilles tendon cord flowing down into calcaneus heel
                    dz_mal -= lr * 0.068 * achilles_pinch
            # Phase 116: True anatomical medial-high -> lateral-low transverse wedge ("doorstop twist")
            # + oblique metatarsal parabola sweep so the MTP ring sits evenly behind ALL 5 toes with ZERO cliff!
            if lat_slope > 1e-4:
                t_ml = 0.5 * (1.0 + su)
                h_scale_ml = 1.0 + lat_slope * (0.34 - 0.86 * (t_ml ** 0.85))
                y_top_eff = sole_y + (y_top - sole_y) * h_scale_ml
                y_mid_eff = sole_y + (y_mid - sole_y) * (1.0 + lat_slope * (0.20 - 0.52 * (t_ml ** 0.85)))
            else:
                y_top_eff = y_top
                y_mid_eff = y_mid
            dz_obliq = -lr * lat_oblique * (max(0.0, su) ** 1.25) if lat_oblique > 1e-4 else 0.0
            if cu_eff >= 0.0:
                py = y_mid_eff + (y_top_eff - y_mid_eff) * cu_eff
                pz = z_mid + (z_top - z_mid) * cu_eff + dz_obliq
                if dorsal_crown > 0.0:
                    # Medial instep ridge peaking over 1st/2nd cuneiform (`su ~ -0.40`)
                    py += lr * dorsal_crown * (cu_eff ** 0.85) * (0.14 - 0.34 * su)
            else:
                t_b = -cu_eff
                py = y_mid_eff + (y_bot - y_mid_eff) * t_b
                pz = z_mid + (z_bot - z_mid) * t_b + dz_obliq * 0.72
            if arch_lift > 1e-4 and su < 0.20 and cu < 0.15:
                w_m = max(0.0, min(1.0, (0.20 - su) / 1.20)) ** 1.30
                w_p = max(0.0, min(1.0, (0.15 - cu) / 1.15)) ** 0.82
                py += arch_lift * w_m * w_p
            py += dy_mal
            pz += dz_mal
            if py < sole_y:
                py = sole_y
            ao_v = ao_sole if (cu < -0.55 and py <= sole_y + 0.35) else 1.0
            ring.append(_add_v(u_lat, py, pz, w_shin=w_shin, ao=ao_v, s_prof=s_prof))
        return ring

    z_a0 = max(lr * 0.42, float(builder.verts[ankle_ring_canon_12[0]][2]))
    rx_mal_m = lr * (0.352 if is_female else 0.402)
    rx_mal_l = lr * (0.362 if is_female else 0.412)
    rx_tal_m = lr * (0.342 if is_female else 0.388)
    rx_tal_l = lr * (0.366 if is_female else 0.415)
    instep_boost = 1.07 if is_female else 1.02
    arch_peak = lr * (0.35 if is_female else 0.28)
    foot_rings = [
        # Phase 140: Realistic malleolar collar & smooth vertical Achilles-to-calcaneus flow (zero protruding heel hook!)
        _add_foot_ring(
            y_top=sole_y + lr * 0.95, z_top=z_a0 + lr * 0.04,
            y_mid=sole_y + lr * 0.90, z_mid=-lr * 0.04,
            y_bot=sole_y + lr * 0.84, z_bot=z_heel_back * (0.60 if is_female else 0.52),
            rx_med=rx_mal_m, rx_lat=rx_mal_l, w_shin=0.58,
            dorsal_crown=0.03, malleoli=1.12, achilles_pinch=1.05, s_prof=0.08,
        ),
        # Concave anterior talar flexure + smooth gentle Achilles insertion (no sharp backward kink!)
        _add_foot_ring(
            y_top=sole_y + lr * (0.71 * instep_boost), z_top=max(z_a0 + lr * 0.14, z_ball_web * 0.24),
            y_mid=sole_y + lr * 0.58, z_mid=z_heel_back * 0.12,
            y_bot=sole_y + lr * 0.45, z_bot=z_heel_back * (0.81 if is_female else 0.74),
            rx_med=rx_tal_m, rx_lat=rx_tal_l, w_shin=0.28,
            dorsal_crown=0.07, lat_slope=0.08, malleoli=0.22, achilles_pinch=0.52, s_prof=0.22,
        ),
        # Compact, naturally rounded posterior calcaneus apex (`y_bot=+0.10*lr`, `z_bot=0.99*z_heel_back`)
        _add_foot_ring(
            y_top=sole_y + lr * (0.67 * instep_boost), z_top=max(z_a0 + lr * 0.34, z_ball_web * 0.38),
            y_mid=sole_y + lr * 0.37, z_mid=z_heel_back * 0.26,
            y_bot=sole_y + lr * (0.095 if is_female else 0.060), z_bot=z_heel_back * (0.99 if is_female else 1.03),
            rx_med=w_heel * 1.03, rx_lat=w_heel * 1.07, w_shin=0.08,
            dorsal_crown=0.12, lat_slope=0.14, flat_sole=0.80, s_prof=0.32,
        ),
        # Coplanar calcaneus plantar contact support loop #1 (rounds smoothly from back of heel onto `sole_y`!)
        _add_foot_ring(
            y_top=sole_y + lr * (0.65 * instep_boost), z_top=max(z_a0 + lr * 0.48, z_ball_web * 0.47),
            y_mid=sole_y + lr * 0.31, z_mid=z_heel_back * 0.14,
            y_bot=sole_y,             z_bot=z_heel_back * 0.76,
            rx_med=w_heel * 1.02, rx_lat=w_heel * 1.06, w_shin=0.02,
            dorsal_crown=0.15, lat_slope=0.19, flat_sole=0.95, s_prof=0.42,
        ),
        # Coplanar calcaneus plantar contact support loop #2 + convex cuneiform instep dome!
        _add_foot_ring(
            y_top=sole_y + lr * (0.62 * instep_boost), z_top=max(z_a0 + lr * 0.62, z_ball_web * 0.57),
            y_mid=sole_y + lr * 0.28, z_mid=z_heel_back * 0.02,
            y_bot=sole_y,             z_bot=z_heel_back * 0.34,
            rx_med=w_heel * 0.98, rx_lat=w_heel * 1.05, w_shin=0.0,
            dorsal_crown=0.17, lat_slope=0.25, flat_sole=0.96, arch_lift=lr * 0.04, s_prof=0.52,
        ),
        # Concave medial longitudinal arch waist + softly convex grounded lateral 5th-metatarsal border!
        _add_foot_ring(
            y_top=sole_y + lr * (0.545 * instep_boost), z_top=z_ball_web * 0.70,
            y_mid=sole_y + lr * 0.275, z_mid=z_ball_web * 0.38,
            y_bot=sole_y,              z_bot=z_ball_web * 0.16,
            rx_med=w_mid_med, rx_lat=w_mid_lat, w_shin=0.0,
            dorsal_crown=0.17, lat_slope=0.38, lat_oblique=0.06, flat_sole=0.94, arch_lift=arch_peak, s_prof=0.64,
        ),
        # Rounded transverse metatarsal arch fanning into the full weight-bearing forefoot ball
        _add_foot_ring(
            y_top=sole_y + lr * (0.395 * instep_boost), z_top=z_ball_web * 0.86,
            y_mid=sole_y + lr * 0.208, z_mid=z_ball_web * 0.67,
            y_bot=sole_y,              z_bot=z_ball_web * 0.54,
            rx_med=w_mid_med * 0.32 + w_ball_med * 0.68, rx_lat=w_mid_lat * 0.26 + w_ball_lat * 0.74, w_shin=0.0,
            dorsal_crown=0.11, lat_slope=0.49, lat_oblique=0.16, flat_sole=0.95, arch_lift=arch_peak * 0.54, s_prof=0.78,
        ),
        # Zero-cliff oblique MTP ball ring: tracks metatarsal parabola smoothly into all 5 toes!
        _add_foot_ring(
            y_top=sole_y + lr * (0.305 if is_female else 0.296), z_top=z_ball_web * 0.99,
            y_mid=sole_y + lr * 0.170, z_mid=z_ball_web * 0.92,
            y_bot=sole_y,              z_bot=z_ball_web * 0.85,
            rx_med=w_ball_med, rx_lat=w_ball_lat, w_shin=0.0,
            dorsal_crown=0.060, lat_slope=0.54, lat_oblique=0.25, flat_sole=0.96, arch_lift=lr * 0.015, s_prof=0.90,
        ),
    ]

    prev_f = list(ankle_ring_canon_12)
    for r_f in foot_rings:
        for i in range(12):
            j = (i + 1) % 12
            _emit_q(r_f[i], r_f[j], prev_f[j], prev_f[i])
        prev_f = r_f

    # Phase 111/115: Studio Egyptian 5-Toe Cascade:
    #   - Strictly descending widths (`Hallux > 2 > 3 > 4 > 5`) & plump natural cross-sections (`H/W ~ 0.88-1.08`)
    #   - Smooth parabolic metatarsal web line & monotonic tip arc (`Hallux longest -> smooth sweep to snug 5th pinky`)!
    w_tot = w_ball_med + w_ball_lat
    toe_w_fracs = (0.346, 0.190, 0.168, 0.154, 0.142)
    toe_gap_f = 0.0035 if is_female else 0.0050
    cur_u = -w_ball_med
    toe_centers: List[float] = []
    toe_r_u: List[float] = []
    for wf in toe_w_fracs:
        rw = 0.5 * wf * w_tot
        toe_centers.append(cur_u + rw)
        toe_r_u.append(rw)
        cur_u += 2.0 * rw + toe_gap_f * w_tot

    toe_base_z = (
        z_ball_web + lr * 0.220,
        z_ball_web + lr * 0.208,
        z_ball_web + lr * 0.148,
        z_ball_web + lr * 0.048,
        z_ball_web - lr * 0.090,
    )
    tlen_sc = 0.87 if is_female else 0.98
    toe_lengths = (
        lr * 0.435 * tlen_sc,
        lr * 0.372 * tlen_sc,
        lr * 0.315 * tlen_sc,
        lr * 0.256 * tlen_sc,
        lr * 0.200 * tlen_sc,
    )
    # Phase 139: Plump, rounded Pixar toe heights harmonized with the oblique MTP forefoot ring
    th_sc = 1.00
    toe_h_rad = (
        lr * 0.162 * th_sc,
        lr * 0.118 * th_sc,
        lr * 0.108 * th_sc,
        lr * 0.098 * th_sc,
        lr * 0.085 * th_sc,
    )

    top_p: List[int] = []
    bot_p: List[int] = []
    s_med: List[int] = []
    s_lat: List[int] = []
    for d_i in range(5):
        uc, ru, rh, zb = toe_centers[d_i], toe_r_u[d_i], toe_h_rad[d_i], toe_base_z[d_i]
        # Smooth MTP knuckle height bridge from the full-volume forefoot ball into each grounded toe shaft
        y_bot_d = sole_y + lr * 0.008
        y_top_d = sole_y + 2.02 * rh + lr * (0.022 if d_i == 0 else 0.024)
        y_mid_d = 0.5 * (y_bot_d + y_top_d)
        if d_i == 0:
            cols_d = (uc - 0.68 * ru, uc, uc + 0.68 * ru)
            z_off_d = (-0.03 * lr, 0.02 * lr, -0.02 * lr)
            y_crown_d = (0.95, 1.04, 0.95)
        else:
            cols_d = (uc - 0.58 * ru, uc + 0.58 * ru)
            z_off_d = (0.0, 0.0)
            y_crown_d = (0.98, 0.98)
        # Phase 151 Pass A: Harmonize interdigital toe-web saddle Z across each adjacent toe pair so web quads
        # face cleanly forward (+Z) instead of hairpin-folding 175 deg sideways over staggered toes 3-5!
        zb_med_web = min(zb, toe_base_z[d_i - 1]) if d_i > 0 else zb
        zb_lat_web = min(zb, toe_base_z[d_i + 1]) if d_i < 4 else zb
        for ci, (ux_c, zo_c, yc_c) in enumerate(zip(cols_d, z_off_d, y_crown_d)):
            is_med_w = (d_i > 0 and ci == 0)
            is_lat_w = (d_i < 4 and ci == len(cols_d) - 1)
            is_web = is_med_w or is_lat_w
            zb_col = (0.24 * zb + 0.76 * zb_med_web) if is_med_w else ((0.24 * zb + 0.76 * zb_lat_web) if is_lat_w else zb)
            zt_c = zb_col + zo_c - (0.022 * lr if is_web else 0.0)
            zp_c = zb_col + zo_c + 0.020 * lr - (0.022 * lr if is_web else 0.0)
            top_p.append(_add_v(ux_c, sole_y + (y_top_d - sole_y) * yc_c, zt_c, ao=0.93 if is_web else 0.99, s_prof=0.94))
            bot_p.append(_add_v(ux_c, y_bot_d, zp_c, ao=0.90 if is_web else 0.96, s_prof=1.02))
        zm_s = (0.10 * zb + 0.90 * zb_med_web) - (0.034 * lr if d_i > 0 else 0.022 * lr)
        zl_s = (0.10 * zb + 0.90 * zb_lat_web) - (0.034 * lr if d_i < 4 else 0.022 * lr)
        s_med.append(_add_v(uc - 0.955 * ru, y_mid_d, zm_s, ao=0.86 if d_i > 0 else 0.99, s_prof=0.96))
        s_lat.append(_add_v(uc + 0.955 * ru, y_mid_d, zl_s, ao=0.86 if d_i < 4 else 0.99, s_prof=0.96))

    def _add_mid2(va: int, vb: int, vc0: int, vc3: int, is_top: bool) -> Tuple[int, int]:
        pa = np.array(builder.verts[va], dtype=np.float64)
        pb = np.array(builder.verts[vb], dtype=np.float64)
        pc0 = np.array(builder.verts[vc0], dtype=np.float64)
        pc3 = np.array(builder.verts[vc3], dtype=np.float64)
        p1 = 0.48 * (0.68 * pa + 0.32 * pb) + 0.52 * (0.68 * pc0 + 0.32 * pc3)
        p2 = 0.48 * (0.32 * pa + 0.68 * pb) + 0.52 * (0.32 * pc0 + 0.68 * pc3)
        if is_top:
            # Phase 116: Keep dorsal MTP-to-toe bridge flush (zero puffy ledge behind toes 2-5!)
            p1[1] += lr * 0.004
            p2[1] += lr * 0.004
        else:
            p1[1] = max(sole_y, float(p1[1]))
            p2[1] = max(sole_y, float(p2[1]))
        m1 = _add_v((float(p1[0]) - hx) * m_lat, float(p1[1]), float(p1[2]), ao=0.97 if is_top else 0.93, s_prof=0.92 if is_top else 1.02)
        m2 = _add_v((float(p2[0]) - hx) * m_lat, float(p2[1]), float(p2[2]), ao=0.97 if is_top else 0.93, s_prof=0.92 if is_top else 1.02)
        return m1, m2

    d_in = [prev_f[10], prev_f[11], prev_f[0], prev_f[1], prev_f[2]]
    m_d0a, m_d0b = _add_mid2(d_in[0], d_in[1], top_p[0], top_p[3], True)
    _emit_1_to_3(d_in[0], d_in[1], top_p[0], top_p[1], top_p[2], top_p[3], m_d0a, m_d0b)
    m_d1a, m_d1b = _add_mid2(d_in[1], d_in[2], top_p[3], top_p[6], True)
    _emit_1_to_3(d_in[1], d_in[2], top_p[3], top_p[4], top_p[5], top_p[6], m_d1a, m_d1b)
    m_d2a, m_d2b = _add_mid2(d_in[2], d_in[3], top_p[6], top_p[9], True)
    _emit_1_to_3(d_in[2], d_in[3], top_p[6], top_p[7], top_p[8], top_p[9], m_d2a, m_d2b)
    _emit_q(top_p[9], top_p[10], d_in[4], d_in[3])

    _emit_q(top_p[10], s_lat[4], prev_f[3], prev_f[2])
    _emit_q(s_lat[4], bot_p[10], prev_f[4], prev_f[3])

    p_in = [prev_f[4], prev_f[5], prev_f[6], prev_f[7], prev_f[8]]
    _emit_q(bot_p[10], bot_p[9], p_in[1], p_in[0])
    m_p2a, m_p2b = _add_mid2(p_in[1], p_in[2], bot_p[9], bot_p[6], False)
    _emit_1_to_3(p_in[1], p_in[2], bot_p[9], bot_p[8], bot_p[7], bot_p[6], m_p2a, m_p2b)
    m_p1a, m_p1b = _add_mid2(p_in[2], p_in[3], bot_p[6], bot_p[3], False)
    _emit_1_to_3(p_in[2], p_in[3], bot_p[6], bot_p[5], bot_p[4], bot_p[3], m_p1a, m_p1b)
    m_p0a, m_p0b = _add_mid2(p_in[3], p_in[4], bot_p[3], bot_p[0], False)
    _emit_1_to_3(p_in[3], p_in[4], bot_p[3], bot_p[2], bot_p[1], bot_p[0], m_p0a, m_p0b)

    _emit_q(bot_p[0], s_med[0], prev_f[9], prev_f[8])
    _emit_q(s_med[0], top_p[0], prev_f[10], prev_f[9])

    for d_w, (wm, wl) in enumerate(((2, 3), (4, 5), (6, 7), (8, 9))):
        _emit_q(s_lat[d_w], s_med[d_w + 1], top_p[wl], top_p[wm])
        _emit_q(bot_p[wm], bot_p[wl], s_med[d_w + 1], s_lat[d_w])

    toe_root_loops = (
        [top_p[0], top_p[1], top_p[2], s_lat[0], bot_p[2], bot_p[1], bot_p[0], s_med[0]],
        [top_p[3], top_p[4], s_lat[1], bot_p[4], bot_p[3], s_med[1]],
        [top_p[5], top_p[6], s_lat[2], bot_p[6], bot_p[5], s_med[2]],
        [top_p[7], top_p[8], s_lat[3], bot_p[8], bot_p[7], s_med[3]],
        [top_p[9], top_p[10], s_lat[4], bot_p[10], bot_p[9], s_med[4]],
    )
    hex_u_y = ((-0.58, +0.96), (+0.58, +0.96), (+1.00, +0.02), (+0.58, -0.96), (-0.58, -0.96), (-1.00, +0.02))
    oct_u_y = ((-0.68, +0.94), (0.00, +1.04), (+0.68, +0.94), (+1.00, +0.02), (+0.68, -0.96), (0.00, -1.00), (-0.68, -0.96), (-1.00, +0.02))

    for d_i, root_loop in enumerate(toe_root_loops):
        n_t = len(root_loop)
        coords_t = oct_u_y if n_t == 8 else hex_u_y
        uc = toe_centers[d_i]
        # Phase 115: Strictly monotonic Catmull-Clark toe radii + natural resting toe arch & subtle 5th-toe roll!
        # Phase 139: Plump, softly rounded Pixar distal toe bulbs (NOT flattened spatula wedges!)
        # with cohesive side-by-side nesting & subtle natural Hallux-toward-Toe-2 curve
        ru = toe_r_u[d_i] * ((1.068, 1.062, 1.052, 1.036, 1.005)[d_i] if is_female else (1.048, 1.048, 1.038, 1.022, 0.988)[d_i])
        rh = toe_h_rad[d_i]
        zb = toe_base_z[d_i]
        tlen = toe_lengths[d_i]
        u_drift = ((0.05, 0.04, -0.07, -0.12, -0.19)[d_i] if is_female else (0.05, -0.02, -0.07, -0.12, -0.17)[d_i]) * ru
        arch_m = 0.28 if d_i == 0 else (0.65 if d_i < 4 else 0.42)
        stations_t = (
            (0.24, 0.99, 0.95, +0.05 * rh * arch_m, 0.00, 0.04),
            (0.50, 0.98, 0.94, +0.07 * rh * arch_m, 0.03, 0.10),
            (0.76, 1.05, 0.93, -0.06 * rh,          0.11, 0.28),
            (0.92, 0.92, 0.83, -0.13 * rh,          0.13, 0.24),
            (1.00, 0.62, 0.56, -0.18 * rh,          0.08, 0.12),
        )
        # Subtle outward axial roll (~12 deg) on the 5th pinky toe so it nestles organically against Toe 4
        roll_rad = math.radians(12.0) if d_i == 4 else (math.radians(5.0) if d_i == 3 else 0.0)
        cr_t, sr_t = math.cos(roll_rad), math.sin(roll_rad)
        prev_t = root_loop
        for st_i, (zf, rum, rhm, yoff, nflat, pbulg) in enumerate(stations_t):
            ring_t: List[int] = []
            z_cur = zb + zf * tlen
            u_cur = uc + zf * u_drift
            y_ctr = sole_y + rh * 0.96 + yoff
            for (ku, ky) in coords_t:
                du_loc = ku * ru * rum
                if ky > 0.5:
                    dy_loc = ky * rh * rhm * (1.0 - nflat)
                elif ky < -0.5:
                    dy_loc = ky * rh * rhm * (1.0 + pbulg)
                else:
                    dy_loc = ky * rh * rhm
                if roll_rad > 1e-4:
                    du_r = du_loc * cr_t + dy_loc * sr_t
                    dy_r = -du_loc * sr_t + dy_loc * cr_t
                else:
                    du_r, dy_r = du_loc, dy_loc
                px_u = u_cur + du_r
                if ky < -0.5:
                    py_c = max(sole_y, y_ctr + dy_r)
                elif ky > 0.5:
                    py_c = max(sole_y + rh * 0.36, y_ctr + dy_r)
                else:
                    py_c = max(sole_y + rh * 0.14, y_ctr + dy_r)
                # Asymmetric rounded Hallux tip (slightly fuller medially, smoothly bevelled laterally)
                z_asym = (-0.06 * tlen * max(0.0, ku)) if (d_i == 0 and st_i >= 3) else 0.0
                pz_c = z_cur + z_asym + (0.045 * tlen if (st_i >= 3 and abs(ku) < 0.75) else 0.0)
                ao_t = 0.92 if (st_i == 0 and abs(ku) > 0.8) else 1.0
                ring_t.append(_add_v(px_u, py_c, pz_c, ao=ao_t, s_prof=0.96 if ky >= 0.0 else 1.04))
            for i in range(n_t):
                j = (i + 1) % n_t
                _emit_q(ring_t[i], ring_t[j], prev_t[j], prev_t[i])
            prev_t = ring_t

        if n_t == 8:
            _emit_q(prev_t[7], prev_t[6], prev_t[1], prev_t[0])
            _emit_q(prev_t[6], prev_t[5], prev_t[2], prev_t[1])
            _emit_q(prev_t[5], prev_t[4], prev_t[3], prev_t[2])
        else:
            _emit_q(prev_t[5], prev_t[4], prev_t[1], prev_t[0])
            _emit_q(prev_t[4], prev_t[3], prev_t[2], prev_t[1])


def _cap_26gon_quads(
    builder: _QuadCageBuilder,
    ring: Sequence[int],
    zone: str,
    uvs_fn: Any,
    upward: bool = True,
    is_skin: bool = False,
) -> None:
    """Caps a 26-gon ring cleanly with 12 all-quad strips (`upward=+Y` or `downward=-Y` outward)."""
    strips = (
        (25, 0, 1, 2),
        (25, 2, 3, 24),
        (24, 3, 4, 23),
        (23, 4, 5, 22),
        (22, 5, 6, 21),
        (21, 6, 7, 20),
        (20, 7, 8, 19),
        (19, 8, 9, 18),
        (18, 9, 10, 17),
        (17, 10, 11, 16),
        (16, 11, 12, 15),
        (15, 12, 13, 14),
    )
    for a, b, c, d in strips:
        qa = (ring[d], ring[c], ring[b], ring[a]) if upward else (ring[a], ring[b], ring[c], ring[d])
        builder.add_quad(*qa, zone=zone, uvs=[uvs_fn(v) for v in qa], is_skin=is_skin)


def _pants_uv_for_vert(
    builder: _QuadCageBuilder,
    vid: int,
    center_x: float,
    x_span: float,
    uv_top_y: float,
    uv_y_span: float,
    hem_y: float,
    ap_y: float,
    lr: float,
    is_front: bool,
    in_recess: bool = False,
) -> Tuple[float, float]:
    """Maps trouser world/cage vertex onto front/back solid trouser UV quadrants."""
    vx, vy, _ = builder.verts[vid]
    nx = (vx - center_x) / max(1e-4, x_span) + 0.5
    if in_recess:
        nv = 0.94 + 0.04 * max(0.0, min(1.0, (vy - (ap_y + lr * 0.12)) / max(1e-4, hem_y - (ap_y + lr * 0.12))))
    else:
        nv = 0.05 + 0.82 * max(0.0, min(1.0, (uv_top_y - vy) / max(1e-4, uv_y_span)))
    pf0, pfv0, pf1, pfv1 = UV_LEGS_PANTS_F
    pb0, pbv0, pb1, pbv1 = UV_LEGS_PANTS_B
    u0_b, v0_b, u1_b, v1_b = (pf0, pfv0, pf1, pfv1) if is_front else (pb0, pbv0, pb1, pbv1)
    return (
        max(u0_b + 0.004, min(u1_b - 0.004, u0_b + (u1_b - u0_b) * max(0.0, min(1.0, nx)))),
        max(v0_b + 0.004, min(v1_b - 0.004, v0_b + (v1_b - v0_b) * nv)),
    )


def _build_pelvis_and_leg_portals(
    builder: _QuadCageBuilder,
    rest: SkeletonRestPose,
    hip_x: float,
    hw_hem_env: float,
    tdf_hem_env: float,
    tdb_hem_env: float,
    hem_y_bot: float,
    ap_y: float,
    pel_z_shift: float = 0.0,
    hw_waist_env: Optional[float] = None,
    tdf_waist_env: Optional[float] = None,
    tdb_waist_env: Optional[float] = None,
    td_base: float = 28.0,
    fit_contour: float = 0.65,
    bare_mode: bool = False,
) -> Tuple[List[int], List[int], List[Tuple[float, float]], List[Tuple[float, float]]]:
    """
    Builds a single closed 26-gon anatomical trouser waist -> iliac crest -> sculpted bilateral glutes
    pelvis nested cleanly inside the torso/garment waist & hem, branching into exact L/R 16-gon leg portals.
    """
    th = float(rest.torso_h)
    lr = float(rest.leg_r)
    sp_l = BONE_INDEX["spine_lower"]
    pel_b = BONE_INDEX["pelvis"]
    t_l = BONE_INDEX["thigh_L"]
    t_r = BONE_INDEX["thigh_R"]
    cc_c = 1.016

    # Solid, weight-bearing anatomical pelvis starting at the natural waist (`-0.19 * th`) and flaring over iliac & glutes
    y_hem = -th * 0.50
    x_hip_straight = hw_hem_env * 0.945
    x_mid = max(x_hip_straight * 0.026, min(hip_x * 0.075, x_hip_straight * 0.042))
    zf_hip_straight = min(lr * 1.48 * cc_c, tdf_hem_env * 0.915)
    zb_hip_straight = min(lr * 1.56 * cc_c, tdb_hem_env * 0.925)

    hw_w_ref = hw_waist_env if hw_waist_env is not None else (x_hip_straight * 0.92)
    zf_w_ref = tdf_waist_env if tdf_waist_env is not None else (zf_hip_straight * 0.94)
    zb_w_ref = tdb_waist_env if tdb_waist_env is not None else (zb_hip_straight * 0.92)
    x_waist_top = min(x_hip_straight * 0.925, hw_w_ref * 0.935)
    zf_waist_top = min(zf_hip_straight * 0.945, zf_w_ref * 0.925)
    zb_waist_top = min(zb_hip_straight * 0.925, zb_w_ref * 0.915)

    uv_top_y = -th * 0.440
    uv_y_span = max(1e-4, uv_top_y - (hem_y_bot - lr * 0.04))
    pel_x_span = max(1e-4, x_hip_straight * 2.15)

    def _p_uv(vid: int, is_f: bool) -> Tuple[float, float]:
        return _pants_uv_for_vert(builder, vid, 0.0, pel_x_span, uv_top_y, uv_y_span, hem_y_bot, ap_y, lr, is_f, False)

    def _pelvis_ring_pts(
        rx_out: float,
        rzf: float,
        rzb: float,
        z_sh: float,
        glute_amp: float = 0.0,
        cleft_amp: float = 0.0,
    ) -> List[Tuple[float, float, int, float]]:
        """Returns 26 `(x, z, side_flag, ao_mul)` CW-around-+Y coordinates (`side_flag`: -1=L, 0=center, +1=R)."""
        pts: List[Tuple[float, float, int, float]] = []

        def _back_relief(c_val: float, s_abs: float) -> Tuple[float, float]:
            if c_val >= 0.0 or (glute_amp <= 1e-5 and cleft_amp <= 1e-5):
                return 0.0, 1.0
            back_w = (-c_val) ** 1.18
            w_lobe = math.exp(-(((s_abs - 0.54) / 0.34) ** 2)) * back_w
            w_cleft = math.exp(-((s_abs / 0.23) ** 2)) * ((-c_val) ** 1.35)
            dz = -rzb * glute_amp * w_lobe + rzb * cleft_amp * w_cleft
            ao_m = 1.0 - min(0.06, cleft_amp * 0.42 * w_cleft)
            return dz, ao_m

        # 0..12: Left outer arc from front-center (-x_mid, +rzf) around (-rx_out, 0) to back-center (-x_mid, -rzb)
        for step in range(13):
            u = float(step) / 12.0
            phi = u * math.pi
            c_p, s_p = math.cos(phi), math.sin(phi)
            px = -x_mid * (1.0 - s_p) - rx_out * s_p
            dz_g, ao_g = _back_relief(c_p, abs(s_p))
            pz = (rzf if c_p >= 0.0 else rzb) * c_p + dz_g + z_sh
            side_tag = 0 if step in (0, 12) else -1
            pts.append((px, pz, side_tag, ao_g))
        # 13..25: Right outer arc from back-center (+x_mid, -rzb) around (+rx_out, 0) to front-center (+x_mid, +rzf)
        for step in range(13):
            u = float(step) / 12.0
            phi = math.pi + u * math.pi
            c_p, s_p = math.cos(phi), math.sin(phi)
            px = x_mid * (1.0 + s_p) - rx_out * s_p
            dz_g, ao_g = _back_relief(c_p, abs(s_p))
            pz = (rzf if c_p >= 0.0 else rzb) * c_p + dz_g + z_sh
            side_tag = 0 if step in (0, 12) else 1
            pts.append((px, pz, side_tag, ao_g))
        return pts

    # 5-station anatomical waist -> iliac crest -> upper pelvis -> trochanter -> sculpted bilateral gluteal peak
    fc = max(0.35, min(1.10, float(fit_contour)))
    if bare_mode:
        # Seamless anatomical waist-to-pelvis blend matching `body.py` lumbar S-curve & warm skin AO (1.00)
        pel_stations = [
            (-th * 0.215, x_waist_top * 0.90,      zf_waist_top * 0.88,      zb_waist_top * 0.87,                   td_base * 0.042, 0.000,      0.000,      0.24, 0.00, 0.90, 0.99),
            (-th * 0.315, x_waist_top * 0.965,     zf_waist_top * 0.935,     zb_waist_top * 0.935,                  td_base * 0.004, 0.000,      0.000,      0.08, 0.00, 0.88, 0.99),
            (-th * 0.405, x_hip_straight * 0.955,  zf_hip_straight * 0.945,  zb_hip_straight * 0.958,               pel_z_shift,     0.000,      0.016 * fc, 0.00, 0.00, 0.86, 0.99),
            (-th * 0.485, x_hip_straight * 0.984,  zf_hip_straight * 0.968,  zb_hip_straight * 0.985,               pel_z_shift,     0.022 * fc, 0.048 * fc, 0.00, 0.08, 0.82, 0.99),
            (-th * 0.542, x_hip_straight * 0.998,  zf_hip_straight * 0.970,  zb_hip_straight * (1.055 + 0.052 * fc), pel_z_shift,    0.078 * fc, 0.095 * fc, 0.00, 0.25, 0.74, 0.98),
        ]
    else:
        pel_stations = [
            (-th * 0.190, x_waist_top * 0.94,      zf_waist_top * 0.93,      zb_waist_top * 0.92,                   td_base * 0.036, 0.000,      0.000,      0.26, 0.00, 0.90, 0.93),
            (-th * 0.295, x_waist_top * 0.99,      zf_waist_top * 0.97,      zb_waist_top * 0.97,                   td_base * 0.008, 0.000,      0.000,      0.08, 0.00, 0.88, 0.94),
            (-th * 0.405, x_hip_straight * 0.960,  zf_hip_straight * 0.950,  zb_hip_straight * 0.960,               pel_z_shift,     0.000,      0.014 * fc, 0.00, 0.00, 0.86, 0.94),
            (-th * 0.485, x_hip_straight * 0.986,  zf_hip_straight * 0.970,  zb_hip_straight * 0.985,               pel_z_shift,     0.018 * fc, 0.042 * fc, 0.00, 0.08, 0.82, 0.95),
            (-th * 0.542, x_hip_straight * 1.002,  zf_hip_straight * 0.972,  zb_hip_straight * (1.055 + 0.048 * fc), pel_z_shift,    0.072 * fc, 0.088 * fc, 0.00, 0.25, 0.74, 0.96),
        ]
    pel_rings: List[List[int]] = []
    for y_v, rx_o, rzf_v, rzb_v, z_sh_v, g_amp, c_amp, sp_mix, t_mix, teth_p, ao_p in pel_stations:
        ring: List[int] = []
        for step_i, (px, pz, side_tag, ao_g) in enumerate(_pelvis_ring_pts(rx_o, rzf_v, rzb_v, z_sh_v, g_amp, c_amp)):
            if sp_mix > 1e-5:
                w_m = {pel_b: 1.0 - sp_mix, sp_l: sp_mix}
            elif t_mix <= 1e-5:
                w_m = {pel_b: 1.0}
            elif side_tag < 0:
                w_m = {pel_b: 1.0 - t_mix, t_l: t_mix}
            elif side_tag > 0:
                w_m = {pel_b: 1.0 - t_mix, t_r: t_mix}
            else:
                t_c = t_mix * 0.50
                leg_b = t_l if step_i <= 12 else t_r
                w_m = {pel_b: 1.0 - t_c, leg_b: t_c}
            ring.append(builder.add_vert((px, y_v, pz), w_m, tether=teth_p, ao=ao_p * ao_g))
        pel_rings.append(ring)

    _cap_26gon_quads(builder, pel_rings[0], "pants_back", lambda vid: _p_uv(vid, False), upward=True, is_skin=bare_mode)
    for r_idx in range(len(pel_rings) - 1):
        ra, rb = pel_rings[r_idx], pel_rings[r_idx + 1]
        for i in range(26):
            j = (i + 1) % 26
            is_f = i in (20, 21, 22, 23, 24, 25, 0, 1, 2, 3, 4, 5)
            zn = "pants_front" if is_f else "pants_back"
            builder.add_quad(
                ra[i], ra[j], rb[j], rb[i],
                zone=zn,
                uvs=[_p_uv(ra[i], is_f), _p_uv(ra[j], is_f), _p_uv(rb[j], is_f), _p_uv(rb[i], is_f)],
                is_skin=bare_mode,
            )

    # 4-Quad Crotch Saddle Strip bridging front edge (r_bot[25], r_bot[0]) to back edge (r_bot[12], r_bot[13]) below seat
    r_bot = pel_rings[-1]
    x_sad_end = x_mid * 0.72
    x_sad_mid = x_mid * 0.52
    saddle_rows: List[Tuple[int, int]] = [(r_bot[0], r_bot[25])]
    for z_s, y_s, xs, t_leg, ao_s in (
        (zf_hip_straight * 0.45 + pel_z_shift,  y_hem - th * 0.072, x_sad_end, 0.26, 0.92),
        (pel_z_shift,                           y_hem - th * 0.102, x_sad_mid, 0.22, 0.88),
        (-zb_hip_straight * 0.48 + pel_z_shift, y_hem - th * 0.074, x_sad_end, 0.26, 0.90),
    ):
        vl = builder.add_vert((-xs, y_s, z_s), {pel_b: 1.0 - t_leg, t_l: t_leg}, tether=0.66, ao=ao_s)
        vr = builder.add_vert((xs, y_s, z_s),  {pel_b: 1.0 - t_leg, t_r: t_leg}, tether=0.66, ao=ao_s)
        saddle_rows.append((vl, vr))
    saddle_rows.append((r_bot[12], r_bot[13]))

    for k in range(4):
        l0, r0 = saddle_rows[k]
        l1, r1 = saddle_rows[k + 1]
        is_f = (k < 2)
        zn = "pants_front" if is_f else "pants_back"
        builder.add_quad(
            r0, l0, l1, r1,
            zone=zn,
            uvs=[_p_uv(r0, is_f), _p_uv(l0, is_f), _p_uv(l1, is_f), _p_uv(r1, is_f)],
            is_skin=bare_mode,
        )

    # Exact CW-around-+Y 16-gon portals for Left (-X) & Right (+X) legs
    portal_l = list(r_bot[0:13]) + [saddle_rows[3][0], saddle_rows[2][0], saddle_rows[1][0]]
    portal_r = [r_bot[25], saddle_rows[1][1], saddle_rows[2][1], saddle_rows[3][1]] + list(r_bot[13:25])

    def _portal_angles(portal: Sequence[int], hx: float) -> List[Tuple[float, float]]:
        angs: List[Tuple[float, float]] = []
        for vid in portal:
            vx, _, vz = builder.verts[vid]
            dx = vx - hx
            nrm = math.hypot(dx, vz)
            if nrm <= 1e-6:
                angs.append((0.0, 1.0))
            else:
                angs.append((dx / nrm, vz / nrm))
        return angs

    ang_l = _portal_angles(portal_l, -hip_x)
    ang_r = _portal_angles(portal_r, hip_x)
    return portal_l, portal_r, ang_l, ang_r


def _build_single_leg_and_shoe(
    builder: _QuadCageBuilder,
    rest: SkeletonRestPose,
    is_left: bool,
    is_dress: bool,
    portal_ring: Sequence[int],
    ang_16: Sequence[Tuple[float, float]],
    fit_contour: float = 0.65,
    bare_mode: bool = False,
    is_female: bool = False,
) -> None:
    """Extends a shared 16-gon pelvis leg portal into trouser thigh/knee/calf, cuff, sculpted shoe, and flat outsole."""
    t_b = BONE_INDEX["thigh_L" if is_left else "thigh_R"]
    tw_b = BONE_INDEX["thigh_twist_L" if is_left else "thigh_twist_R"]
    s_b = BONE_INDEX["shin_L" if is_left else "shin_R"]
    f_b = BONE_INDEX["foot_L" if is_left else "foot_R"]
    toe_b = BONE_INDEX["toe_L" if is_left else "toe_R"]
    pel_b = BONE_INDEX["pelvis"]

    hp = rest.bone_heads[t_b].astype(np.float64)
    lr = float(rest.leg_r)
    ul = float(rest.uleg_len)
    ll = float(rest.lleg_len)
    th = float(rest.torso_h)

    kp_y = float(hp[1]) - ul
    ap_y = kp_y - ll
    leg_h = max(lr * 4.0, ul + ll)
    ankle_h, toe_z, ball_z_foot, heel_z = compute_foot_dimensions(
        lr, leg_h, is_dress=is_dress, is_female=is_female,
    )
    hem_raise = min(ll * 0.15, lr * 0.38)
    hem_y = ap_y + hem_raise
    sole_y = ap_y - ankle_h

    # Compensate ~1.6% 16-gon Catmull-Clark shrinkage so front silhouette matches 2.5D width
    cc_c = 1.016
    # m_lat = -1 for L (-X is outer lateral), +1 for R (+X is outer lateral)
    m_lat = -1.0 if is_left else 1.0

    su0, sv0, su1, sv1 = UV_LEGS_SHOE
    mu0, mv0, mu1, mv1 = UV_LEGS_SOLE

    uv_top_y = -th * 0.440
    uv_y_span = max(1e-4, uv_top_y - (hem_y - lr * 0.04))
    uv_x_span = max(1e-4, lr * 2.4)

    def _pants_uv(vid: int, is_front: bool, in_recess: bool = False) -> Tuple[float, float]:
        return _pants_uv_for_vert(builder, vid, float(hp[0]), uv_x_span, uv_top_y, uv_y_span, hem_y, ap_y, lr, is_front, in_recess)

    lng_span = max(1e-4, toe_z - heel_z + lr * 0.06)
    vert_shoe_meta: Dict[int, Tuple[float, float, float]] = {}

    def _shoe_uv(vid: int) -> Tuple[float, float]:
        lat_ux, uz, s_prof = vert_shoe_meta.get(vid, (0.0, 1.0, 0.5))
        u_n, v_n = _shoe_uv_norm(lat_ux, uz, s_prof)
        return (
            max(su0 + 0.004, min(su1 - 0.004, su0 + (su1 - su0) * u_n)),
            max(sv0 + 0.004, min(sv1 - 0.004, sv0 + (sv1 - sv0) * v_n)),
        )

    def _sole_uv(vid: int, band_v: float) -> Tuple[float, float]:
        _, _, vz = builder.verts[vid]
        lng = (vz - heel_z + lr * 0.05) / (lng_span + lr * 0.06)
        return (
            max(mu0 + 0.004, min(mu1 - 0.004, mu0 + (mu1 - mu0) * max(0.0, min(1.0, lng)))),
            max(mv0 + 0.004, min(mv1 - 0.004, mv0 + (mv1 - mv0) * max(0.0, min(1.0, band_v)))),
        )

    def _bridge_pants(ra: Sequence[int], rb: Sequence[int], in_recess: bool = False) -> None:
        for i in range(16):
            j = (i + 1) % 16
            za = builder.verts[ra[i]][2] + builder.verts[ra[j]][2]
            zb = builder.verts[rb[i]][2] + builder.verts[rb[j]][2]
            is_f = (za + zb) >= 0.0
            zn = "pants_front" if is_f else "pants_back"
            uvs = [
                _pants_uv(ra[i], is_f, in_recess),
                _pants_uv(ra[j], is_f, in_recess),
                _pants_uv(rb[j], is_f, in_recess),
                _pants_uv(rb[i], is_f, in_recess),
            ]
            builder.add_quad(ra[i], ra[j], rb[j], rb[i], zone=zn, uvs=uvs, is_skin=bare_mode)

    def _bridge_shoe(ra: Sequence[int], rb: Sequence[int]) -> None:
        for i in range(16):
            j = (i + 1) % 16
            builder.add_quad(
                ra[i], ra[j], rb[j], rb[i],
                zone="shoe_upper",
                uvs=[_shoe_uv(ra[i]), _shoe_uv(ra[j]), _shoe_uv(rb[j]), _shoe_uv(rb[i])],
                is_skin=bare_mode,
            )

    def _bridge_sole(ra: Sequence[int], va: float, rb: Sequence[int], vb: float) -> None:
        for i in range(16):
            j = (i + 1) % 16
            builder.add_quad(
                ra[i], ra[j], rb[j], rb[i],
                zone="shoe_sole",
                uvs=[_sole_uv(ra[i], va), _sole_uv(ra[j], va), _sole_uv(rb[j], vb), _sole_uv(rb[i], vb)],
                is_skin=bare_mode,
            )

    # 1. Anatomically proportional Hip -> Thigh -> Knee -> Calf -> Ankle silhouette anchored directly to pelvis portal
    hip_abs = abs(float(hp[0]))
    p_outer_x = max(abs(float(builder.verts[v][0])) for v in portal_ring)
    p_outer_zf = max(float(builder.verts[v][2]) for v in portal_ring)
    p_outer_zb = max(-float(builder.verts[v][2]) for v in portal_ring)
    # Reference thigh radius derived directly from pelvis half-width so legs ALWAYS match shoulder & torso proportions!
    rx_lat_hip = max(hip_abs * 0.85, p_outer_x - hip_abs)
    r_leg_ref = 0.5 * (rx_lat_hip + hip_abs)
    gap_half_top = max(r_leg_ref * 0.055, hip_abs * 0.060)
    max_med_safe = max(hip_abs * 0.45, (hip_abs - gap_half_top) / cc_c)
    fc = max(0.35, min(1.10, float(fit_contour)))
    # Anatomical lower-limb proportions (Phase 70):
    #   glute tuck -> convex quadriceps -> 3-ring knee (patella + popliteal hollow) ->
    #   plumb anterior shin + asymmetric gastrocnemius calf -> narrow Achilles -> angled trouser break
    rx_med_top = min(max_med_safe, rx_lat_hip * 0.915)
    rx_med_mid = min(max_med_safe * 0.89, rx_lat_hip * 0.845)
    rx_med_low = min(max_med_safe * 0.81, rx_lat_hip * 0.765)
    rx_med_ksup = min(max_med_safe * 0.76, rx_lat_hip * 0.725)
    rx_med_knee = min(max_med_safe * 0.74, rx_lat_hip * 0.708)
    rx_med_kinf = min(max_med_safe * 0.73, rx_lat_hip * 0.695)
    rx_med_calfu = min(max_med_safe * 0.75, rx_lat_hip * 0.722)
    rx_med_calfl = min(max_med_safe * 0.76, rx_lat_hip * (0.728 + 0.012 * fc))
    rx_med_shin = min(max_med_safe * 0.67, rx_lat_hip * (0.520 if bare_mode else 0.635))
    rx_med_ank_n = min(max_med_safe * 0.64, rx_lat_hip * (0.395 if bare_mode else (0.615 if is_dress else 0.590)))
    rx_med_ank = min(max_med_safe * 0.66, rx_lat_hip * (0.388 if bare_mode else (0.635 if is_dress else 0.602)))

    upper_thigh_y = min(-th * 0.625, hp[1] - ul * 0.22)
    rx_lat_top = rx_lat_hip * 0.985
    rx_lat_mid = rx_lat_hip * 0.915
    rx_lat_low = rx_lat_hip * 0.825
    rx_lat_ksup = rx_lat_hip * 0.772
    rx_lat_knee = rx_lat_hip * 0.748
    rx_lat_kinf = rx_lat_hip * 0.732
    rx_lat_calfu = rx_lat_hip * (0.750 + 0.018 * fc)
    rx_lat_calfl = rx_lat_hip * 0.730
    rx_lat_shin = rx_lat_hip * (0.530 if bare_mode else 0.660)
    rx_lat_ank_n = rx_lat_hip * (0.405 if bare_mode else (0.635 if is_dress else 0.610))
    rx_lat_ank = rx_lat_hip * (0.396 if bare_mode else (0.660 if is_dress else 0.622))

    zb_base = p_outer_zb / (1.055 + 0.095 * fc)
    zf_base = p_outer_zf

    # Joint-calibrated sagittal radii: calf stays trimmer than posterior thigh so deep knee flexion
    # (sit 90 deg / crouch 115 deg / run) rotates cleanly around `shin_L/R` with zero popliteal pinch!
    rz_f_top = zf_base * 0.960
    rz_b_top = zb_base * (0.915 - 0.030 * fc)
    rz_f_mid = zf_base * (0.935 + 0.028 * fc)
    rz_b_mid = zb_base * 0.855
    rz_f_low = zf_base * 0.805
    rz_b_low = zb_base * 0.735
    rz_f_ksup = zf_base * 0.740
    rz_b_ksup = zb_base * 0.680
    rz_f_knee = zf_base * 0.730
    rz_b_knee = zb_base * (0.655 - 0.020 * fc)
    rz_f_kinf = zf_base * 0.675
    rz_b_kinf = zb_base * 0.668
    rz_f_calfu = zf_base * 0.642
    rz_b_calfu = zb_base * (0.715 + 0.048 * fc)
    rz_f_calfl = zf_base * 0.612
    rz_b_calfl = zb_base * (0.688 + 0.038 * fc)
    rz_f_shin = zf_base * 0.558
    rz_b_shin = zb_base * (0.555 - 0.018 * fc)
    rz_f_ank_n = zf_base * (0.445 if bare_mode else (0.532 if is_dress else 0.495))
    rz_b_ank_n = zb_base * (0.440 if bare_mode else (0.522 if is_dress else 0.485))
    rz_f_ank = zf_base * (0.455 if bare_mode else (0.552 if is_dress else 0.510))
    rz_b_ank = zb_base * (0.455 if bare_mode else (0.552 if is_dress else 0.510))
    r_cuff_in = min(rx_lat_ank, rx_med_ank) * (0.96 if bare_mode else 0.78)

    break_dy_f = 0.0 if bare_mode else lr * (0.045 if is_dress else 0.020)
    break_dy_b = 0.0 if bare_mode else -lr * (0.125 if is_dress else 0.045)

    # Smooth symmetric knee skinning ramp (0.92 -> 0.74 -> 0.50 -> 0.26 -> 0.07) across wider joint span
    # (`+0.13*ul .. -0.14*ll`) so the knee folds smoothly without sharp popliteal creases at 90-115 deg!
    trouser_stations = [
        (upper_thigh_y,      rx_lat_top,       rx_med_top * cc_c,   rz_f_top,    rz_b_top,    0.0,       0.0,                 "glute_tuck",   {t_b: 0.24, tw_b: 0.56, pel_b: 0.20}, 0.74, 0.96, False),
        (hp[1] - ul * 0.44,  rx_lat_mid,       rx_med_mid * cc_c,   rz_f_mid,    rz_b_mid,    lr * 0.07, -m_lat * lr * 0.015, "",             {t_b: 0.68, tw_b: 0.32},              0.84, 0.99, False),
        (hp[1] - ul * 0.72,  rx_lat_low,       rx_med_low * cc_c,   rz_f_low,    rz_b_low,    lr * 0.03, -m_lat * lr * 0.024, "",             {t_b: 0.92, tw_b: 0.08},              0.82, 1.00, False),
        (kp_y + ul * 0.14,   rx_lat_ksup,      rx_med_ksup * cc_c,  rz_f_ksup,   rz_b_ksup,   lr * 0.02, -m_lat * lr * 0.025, "",             {t_b: 0.84, s_b: 0.16},               0.74, 1.00, False),
        (kp_y + ul * 0.062,  0.52 * rx_lat_ksup + 0.48 * rx_lat_knee, (0.52 * rx_med_ksup + 0.48 * rx_med_knee) * cc_c, 0.50 * rz_f_ksup + 0.50 * rz_f_knee, 0.50 * rz_b_ksup + 0.50 * rz_b_knee, lr * 0.018, -m_lat * lr * 0.024, "", {t_b: 0.67, s_b: 0.33}, 0.64, 1.00, False),
        (kp_y,               rx_lat_knee,      rx_med_knee * cc_c,  rz_f_knee,   rz_b_knee,   lr * 0.015, -m_lat * lr * 0.024, "knee_patella",{t_b: 0.50, s_b: 0.50},               0.58, 1.00, False),
        (kp_y - ll * 0.065,  0.50 * rx_lat_knee + 0.50 * rx_lat_kinf, (0.50 * rx_med_knee + 0.50 * rx_med_kinf) * cc_c, 0.50 * rz_f_knee + 0.50 * rz_f_kinf, 0.50 * rz_b_knee + 0.50 * rz_b_kinf, lr * 0.008, -m_lat * lr * 0.022, "", {t_b: 0.33, s_b: 0.67}, 0.64, 1.00, False),
        (kp_y - ll * 0.145,  rx_lat_kinf,      rx_med_kinf * cc_c,  rz_f_kinf,   rz_b_kinf,   0.0,       -m_lat * lr * 0.020, "",             {t_b: 0.16, s_b: 0.84},               0.74, 1.00, False),
        (kp_y - ll * 0.29,   rx_lat_calfu,     rx_med_calfu * cc_c, rz_f_calfu,  rz_b_calfu,  0.0,       -m_lat * lr * 0.012, "calf_up",      {s_b: 1.00},                          0.84, 1.00, False),
        (kp_y - ll * 0.44,   rx_lat_calfl,     rx_med_calfl * cc_c, rz_f_calfl,  rz_b_calfl,  0.0,       -m_lat * lr * 0.008, "",             {s_b: 1.00},                          0.86, 1.00, False),
        (kp_y - ll * 0.68,   rx_lat_shin,      rx_med_shin * cc_c,  rz_f_shin,   rz_b_shin,   0.0,       -m_lat * lr * 0.004, "",             {s_b: 1.00},                          0.88, 1.00, False),
        (kp_y - ll * 0.84,   rx_lat_ank_n,     rx_med_ank_n * cc_c, rz_f_ank_n,  rz_b_ank_n,  0.0,       0.0,                 "",             {s_b: 0.95, f_b: 0.05},               0.90, 0.99, False),
        (hem_y,              rx_lat_ank,       rx_med_ank * cc_c,   rz_f_ank,    rz_b_ank,    0.0,       0.0,                 "" if bare_mode else "cuff", {s_b: 0.92, f_b: 0.08}, 0.92, 0.99 if bare_mode else 0.98, False),
        (ap_y + lr * 0.16 if bare_mode else (hem_y - lr * 0.028), rx_lat_ank * (0.96 if bare_mode else 0.98), rx_med_ank * (0.96 if bare_mode else 0.98) * cc_c, rz_f_ank * (0.96 if bare_mode else 0.98), rz_b_ank * (0.96 if bare_mode else 0.98), 0.0, 0.0, "" if bare_mode else "cuff", {s_b: 0.86 if bare_mode else 0.90, f_b: 0.14 if bare_mode else 0.10}, 0.92, 0.98 if bare_mode else 0.94, False),
        (ap_y + lr * 0.04 if bare_mode else (hem_y + lr * 0.02), r_cuff_in, r_cuff_in, rz_f_ank * (0.96 if bare_mode else 0.78), rz_b_ank * (0.96 if bare_mode else 0.78), 0.0, 0.0, "" if bare_mode else "cuff", {s_b: 0.76 if bare_mode else 0.82, f_b: 0.24 if bare_mode else 0.18}, 0.92, 0.97 if bare_mode else 0.72, False if bare_mode else True),
    ]

    leg_rings: List[Tuple[List[int], bool]] = [(list(portal_ring), False)]
    k_front = 2 if is_left else 14
    uni_ang = [
        (
            -math.sin(2.0 * math.pi * ((k - k_front) % 16) / 16.0),
            math.cos(2.0 * math.pi * ((k - k_front) % 16) / 16.0),
        )
        for k in range(16)
    ]

    def _station_angles(blend_u: float) -> List[Tuple[float, float]]:
        if blend_u >= 0.999:
            return uni_ang
        out: List[Tuple[float, float]] = []
        for (px_u, pz_u), (ux_u, uz_u) in zip(ang_16, uni_ang):
            th_p = math.atan2(-px_u, pz_u)
            th_u = math.atan2(-ux_u, uz_u)
            d_th = ((th_u - th_p + math.pi) % (2.0 * math.pi)) - math.pi
            th = th_p + blend_u * d_th
            out.append((-math.sin(th), math.cos(th)))
        return out

    # Phase 103B: Asymmetric Knee Fan Loops around `kp_y` (stations 3, 4 proximal & 6, 7 distal):
    # Widens anterior patella stretch quads (`uz > 0`) while aligning posterior popliteal fold loops (`uz < 0`)!
    _kn_fan_map_t = {
        3: +min(lr * 0.14, ul * 0.062 * 0.30),
        4: +min(lr * 0.20, ul * 0.062 * 0.34),
        6: -min(lr * 0.20, ll * 0.065 * 0.34),
        7: -min(lr * 0.14, ll * 0.065 * 0.30),
    }
    ang_blend = (0.38, 0.74, 1.0)
    for st_i, (y_v, rx_lat, rx_med, rz_f, rz_b, z_off, x_sh, tag, w_mix, teth, ao_l, is_rec) in enumerate(trouser_stations):
        ring: List[int] = []
        st_angs = _station_angles(ang_blend[st_i] if st_i < len(ang_blend) else 1.0)
        kn_fan_t = _kn_fan_map_t.get(st_i, 0.0)
        for ux, uz in st_angs:
            lat_ux = ux * m_lat
            t_lat = 0.5 * (1.0 + math.sin(0.5 * math.pi * max(-1.0, min(1.0, lat_ux))))
            rx_eff = rx_med + (rx_lat - rx_med) * t_lat
            rz_eff = rz_f if uz >= 0.0 else rz_b
            dz_local = 0.0
            dy_local = kn_fan_t * uz
            ao_mod = 1.0
            if tag == "glute_tuck" and uz < -0.25:
                w_ig = ((-uz - 0.25) / 0.75) ** 1.4
                dz_local += lr * 0.055 * fc * w_ig
                ao_mod *= 1.0 - 0.045 * fc * w_ig
            elif tag == "knee_patella":
                if uz > 0.45:
                    w_pat = ((uz - 0.45) / 0.55) ** 1.4
                    dz_local += lr * 0.055 * fc * w_pat
                elif uz < -0.35:
                    w_pop = ((-uz - 0.35) / 0.65) ** 1.4
                    dz_local += lr * 0.045 * fc * w_pop
                    ao_mod *= 1.0 - 0.035 * fc * w_pop
            elif tag == "calf_up" and uz < -0.20:
                w_cf = ((-uz - 0.20) / 0.80) ** 1.25
                dz_local -= lr * 0.022 * fc * w_cf
            elif tag == "cuff":
                dy_local = break_dy_f * max(0.0, uz) + break_dy_b * max(0.0, -uz)
            ao_v = ao_l * ao_mod * (0.84 if (st_i == 0 and lat_ux < -0.35) else (0.92 if (st_i == 1 and lat_ux < -0.35) else 1.0))
            pt = np.array([hp[0] + x_sh + ux * rx_eff, y_v + dy_local, uz * rz_eff + z_off + dz_local], dtype=np.float64)
            # Phase 92 Asymmetric Inner/Outer Knee Skinning Weights:
            # Keeps broad patellar stretch on the front (`uz > 0`) while tightening the posterior
            # popliteal fold (`uz < 0`) so thigh & calf stay plump and rounded right up to the crease!
            if (t_b in w_mix) and (s_b in w_mix) and len(w_mix) == 2:
                w_s_out = float(w_mix[s_b])
                u_in_z = max(0.0, min(1.0, (0.20 - uz) / 0.75))
                t_in_z = u_in_z * u_in_z * (3.0 - 2.0 * u_in_z)
                if w_s_out < 0.499:
                    u_k = (0.50 - w_s_out) / 0.50
                    w_s_in = 0.50 * (max(0.0, 1.0 - min(1.0, u_k * 1.22)) ** 1.15)
                elif w_s_out > 0.501:
                    u_k = (w_s_out - 0.50) / 0.50
                    w_s_in = 1.0 - 0.50 * (max(0.0, 1.0 - min(1.0, u_k * 1.22)) ** 1.15)
                else:
                    w_s_in = 0.50
                w_s_eff = (1.0 - t_in_z) * w_s_out + t_in_z * w_s_in
                w_mix_v: Dict[int, float] = {}
                if 1.0 - w_s_eff > 1e-4:
                    w_mix_v[t_b] = 1.0 - w_s_eff
                if w_s_eff > 1e-4:
                    w_mix_v[s_b] = w_s_eff
            else:
                w_mix_v = w_mix
            vid = builder.add_vert(pt, w_mix_v, tether=teth, ao=ao_v)
            if st_i == len(trouser_stations) - 1:
                vert_shoe_meta[vid] = (ux * m_lat, uz, -0.14)
            ring.append(vid)
        leg_rings.append((ring, is_rec))

    for idx in range(len(leg_rings) - 1):
        ra, _ = leg_rings[idx]
        rb, rec_b = leg_rings[idx + 1]
        _bridge_pants(ra, rb, in_recess=rec_b)

    # 2. Sculpted 3D Footwear (Shoe Collar -> Instep -> Mid-Vamp -> Toe Dome -> Outsole)
    w_shoe_col = {s_b: 0.62, f_b: 0.38}
    w_shoe_mid = {s_b: 0.18, f_b: 0.82}
    w_foot = {f_b: 1.0}

    def _shoe_ring(
        y_top_col: float,
        y_toe: float,
        y_heel: float,
        z_f: float,
        z_b: float,
        rx_lat: float,
        rx_med: float,
        toe_taper: float,
        heel_taper: float,
        w_mix: Dict[int, float],
        s_prof: float,
        ao_s: float = 1.0,
    ) -> List[int]:
        ring_out: List[int] = []
        for ux, uz in uni_ang:
            lat_ux = ux * m_lat
            t_lat = 0.5 * (1.0 + math.sin(0.5 * math.pi * max(-1.0, min(1.0, lat_ux))))
            rx_base = rx_med + (rx_lat - rx_med) * t_lat
            f_t = max(0.0, min(1.0, (uz - 0.05) / 0.95))
            s_toe = f_t * f_t * (3.0 - 2.0 * f_t)
            b_t = max(0.0, min(1.0, (-uz - 0.10) / 0.90))
            s_heel = b_t * b_t * (3.0 - 2.0 * b_t)
            w_taper = 1.0 - (1.0 - toe_taper) * (s_toe ** 1.15) - (1.0 - heel_taper) * (s_heel ** 1.10)
            mid_env = math.exp(-((uz - 0.12) / 0.44) ** 2)
            arch_ball = 1.0 + mid_env * (0.04 * max(0.0, lat_ux) - 0.075 * max(0.0, -lat_ux))
            w_mul = w_taper * arch_ball
            px = float(hp[0]) + ux * rx_base * w_mul
            pz = uz * z_f if uz >= 0.0 else (-uz) * z_b
            yf_t = max(0.0, min(1.0, (uz + 0.08) / 1.08))
            s_yf = yf_t * yf_t * (3.0 - 2.0 * yf_t)
            yb_t = max(0.0, min(1.0, (-uz - 0.08) / 0.92))
            s_yb = yb_t * yb_t * (3.0 - 2.0 * yb_t)
            py = y_top_col + (y_toe - y_top_col) * s_yf + (y_heel - y_top_col) * s_yb
            w_eff = w_mix
            if f_b in w_mix and w_mix.get(f_b, 0.0) >= 0.95:
                ball_z = ball_z_foot
                if pz > ball_z * 0.80:
                    t_tb = max(0.0, min(1.0, (pz - ball_z * 0.80) / max(1e-4, ball_z * 1.16 - ball_z * 0.80)))
                    w_toe = t_tb * t_tb * (3.0 - 2.0 * t_tb)
                    if w_toe > 1e-4:
                        w_eff = {f_b: 1.0 - w_toe, toe_b: w_toe}
            vid = builder.add_vert((px, py, pz), w_eff, tether=0.95, ao=ao_s)
            vert_shoe_meta[vid] = (lat_ux, uz, s_prof)
            ring_out.append(vid)
        return ring_out

    if bare_mode:
        # Phase 110: Studio-Grade 5-Toe Welded Anatomical Bare Foot (exact symmetric 16->12 quad ankle collar!)
        ank16_raw = leg_rings[-1][0]
        ank16_rot = ank16_raw[k_front:] + ank16_raw[:k_front]
        ank16_can = ank16_rot if is_left else [ank16_rot[(-k) % 16] for k in range(16)]

        ank12_can: List[int] = []
        y_a12 = sole_y + lr * 0.96
        rx_a12 = lr * 0.384
        rz_a12 = lr * 0.430
        for k12 in range(12):
            th12 = 2.0 * math.pi * k12 / 12.0
            su12, cu12 = math.sin(th12), math.cos(th12)
            vid12 = builder.add_vert(
                (float(hp[0]) + m_lat * su12 * rx_a12, y_a12, cu12 * rz_a12),
                {s_b: 0.72, f_b: 0.28}, tether=0.94, ao=0.99,
            )
            vert_shoe_meta[vid12] = (su12, cu12, 0.02)
            ank12_can.append(vid12)

        def _emit_a16_q(v0: int, v1: int, v2: int, v3: int) -> None:
            if m_lat > 0.0:
                builder.add_quad(v0, v1, v2, v3, zone="shoe_upper", uvs=[_shoe_uv(v0), _shoe_uv(v1), _shoe_uv(v2), _shoe_uv(v3)], is_skin=True)
            else:
                builder.add_quad(v0, v3, v2, v1, zone="shoe_upper", uvs=[_shoe_uv(v0), _shoe_uv(v3), _shoe_uv(v2), _shoe_uv(v1)], is_skin=True)

        def _add_mid_a(va: int, vb: int, vc: int, vd: int) -> Tuple[int, int]:
            pa, pb = np.array(builder.verts[va]), np.array(builder.verts[vb])
            pc, pd = np.array(builder.verts[vc]), np.array(builder.verts[vd])
            p1 = 0.50 * (0.68 * pa + 0.32 * pb) + 0.50 * (0.68 * pc + 0.32 * pd)
            p2 = 0.50 * (0.32 * pa + 0.68 * pb) + 0.50 * (0.32 * pc + 0.68 * pd)
            w_m = {s_b: 0.74, f_b: 0.26}
            m1 = builder.add_vert(tuple(p1), w_m, tether=0.94, ao=0.99)
            m2 = builder.add_vert(tuple(p2), w_m, tether=0.94, ao=0.99)
            vert_shoe_meta[m1] = (0.0, 0.0, 0.01)
            vert_shoe_meta[m2] = (0.0, 0.0, 0.01)
            return m1, m2

        for a_i, b_i in ((0, 0), (1, 1), (5, 3), (6, 4), (7, 5), (8, 6), (9, 7), (10, 8), (14, 10), (15, 11)):
            _emit_a16_q(ank12_can[b_i], ank12_can[(b_i + 1) % 12], ank16_can[(a_i + 1) % 16], ank16_can[a_i])
        ml1, ml2 = _add_mid_a(ank12_can[2], ank12_can[3], ank16_can[2], ank16_can[5])
        _emit_a16_q(ank12_can[2], ml1, ank16_can[3], ank16_can[2])
        _emit_a16_q(ank12_can[2], ank12_can[3], ml2, ml1)
        _emit_a16_q(ml1, ml2, ank16_can[4], ank16_can[3])
        _emit_a16_q(ml2, ank12_can[3], ank16_can[5], ank16_can[4])
        mm1, mm2 = _add_mid_a(ank12_can[9], ank12_can[10], ank16_can[11], ank16_can[14])
        _emit_a16_q(ank12_can[9], mm1, ank16_can[12], ank16_can[11])
        _emit_a16_q(ank12_can[9], ank12_can[10], mm2, mm1)
        _emit_a16_q(mm1, mm2, ank16_can[13], ank16_can[12])
        _emit_a16_q(mm2, ank12_can[10], ank16_can[14], ank16_can[13])

        _append_studio_5toe_bare_foot(
            builder, ank12_can,
            is_left=is_left, hx=float(hp[0]), sole_y=sole_y, ap_y=ap_y, lr=lr,
            toe_z=toe_z, ball_z=ball_z_foot, heel_z=heel_z,
            s_b=s_b, f_b=f_b, toe_b=toe_b,
            uv_fn=_shoe_uv, zone_front="shoe_upper", zone_back="shoe_upper",
            vert_meta=vert_shoe_meta,
            is_female=is_female,
        )
    else:
        sole_top_y = sole_y + lr * (0.19 if is_dress else 0.23)
        # Proportion shoe width cleanly to the tapered ankle cuff with a true 3D anatomical shoe last
        lr_sh = min(lr, max(r_leg_ref * 0.88, rx_lat_ank * 1.38))
        collar_r = _shoe_ring(
            y_top_col=ap_y + lr * 0.08, y_toe=ap_y - lr * 0.04, y_heel=ap_y + lr * 0.12,
            z_f=max(lr_sh * 0.74, toe_z * 0.28), z_b=heel_z * 0.84,
            rx_lat=lr_sh * 0.59, rx_med=lr_sh * 0.56, toe_taper=0.92, heel_taper=0.90,
            w_mix=w_shoe_col, s_prof=0.00, ao_s=0.80,
        )
        instep_r = _shoe_ring(
            y_top_col=ap_y - lr * 0.20, y_toe=sole_top_y + lr * 0.46, y_heel=ap_y - lr * 0.18,
            z_f=toe_z * 0.54, z_b=heel_z * 0.97,
            rx_lat=lr_sh * 0.65, rx_med=lr_sh * 0.59, toe_taper=0.82, heel_taper=0.88,
            w_mix=w_shoe_mid, s_prof=0.32, ao_s=0.95,
        )
        vamp_hi_r = _shoe_ring(
            y_top_col=sole_top_y + lr * 0.44, y_toe=sole_top_y + lr * 0.34, y_heel=sole_top_y + lr * 0.46,
            z_f=toe_z * 0.84, z_b=heel_z * 1.00,
            rx_lat=lr_sh * 0.68, rx_med=lr_sh * 0.61, toe_taper=0.68 if is_dress else 0.75, heel_taper=0.86,
            w_mix=w_foot, s_prof=0.64, ao_s=0.99,
        )
        vamp_lo_r = _shoe_ring(
            y_top_col=sole_top_y + lr * 0.24, y_toe=sole_top_y + lr * 0.21, y_heel=sole_top_y + lr * 0.24,
            z_f=toe_z * 0.985, z_b=heel_z * 1.01,
            rx_lat=lr_sh * 0.69, rx_med=lr_sh * 0.62, toe_taper=0.58 if is_dress else 0.70, heel_taper=0.84,
            w_mix=w_foot, s_prof=0.86, ao_s=0.99,
        )
        upper_bot_r = _shoe_ring(
            y_top_col=sole_top_y, y_toe=sole_top_y, y_heel=sole_top_y,
            z_f=toe_z, z_b=heel_z,
            rx_lat=lr_sh * 0.69, rx_med=lr_sh * 0.62, toe_taper=0.52 if is_dress else 0.66, heel_taper=0.82,
            w_mix=w_foot, s_prof=1.00, ao_s=0.96,
        )

        _bridge_shoe(leg_rings[-1][0], collar_r)
        _bridge_shoe(collar_r, instep_r)
        _bridge_shoe(instep_r, vamp_hi_r)
        _bridge_shoe(vamp_hi_r, vamp_lo_r)
        _bridge_shoe(vamp_lo_r, upper_bot_r)

        # 3. Welded Contrast Sole / Welt & Flat Tread Outsole
        welt_out = lr_sh * (0.036 if is_dress else 0.028)
        sole_rim_r = _shoe_ring(
            y_top_col=sole_top_y - lr * 0.02, y_toe=sole_top_y - lr * 0.02, y_heel=sole_top_y - lr * 0.02,
            z_f=toe_z + welt_out, z_b=heel_z - welt_out * 0.8,
            rx_lat=lr_sh * 0.69 + welt_out, rx_med=lr_sh * 0.62 + welt_out * 0.75,
            toe_taper=0.46 if is_dress else 0.64, heel_taper=0.82,
            w_mix=w_foot, s_prof=1.02, ao_s=0.94,
        )
        sole_mid_r = _shoe_ring(
            y_top_col=sole_y + lr * 0.06, y_toe=sole_y + lr * 0.06, y_heel=sole_y + lr * 0.05,
            z_f=toe_z + welt_out * 0.9, z_b=heel_z - welt_out * 0.8,
            rx_lat=lr_sh * 0.69 + welt_out * 0.9, rx_med=lr_sh * 0.62 + welt_out * 0.7,
            toe_taper=0.46 if is_dress else 0.64, heel_taper=0.82,
            w_mix=w_foot, s_prof=1.04, ao_s=0.90,
        )
        sole_bot_r = _shoe_ring(
            y_top_col=sole_y, y_toe=sole_y, y_heel=sole_y,
            z_f=toe_z + welt_out * 0.6, z_b=heel_z - welt_out * 0.6,
            rx_lat=lr_sh * 0.67, rx_med=lr_sh * 0.60,
            toe_taper=0.44 if is_dress else 0.62, heel_taper=0.80,
            w_mix=w_foot, s_prof=1.05, ao_s=0.84,
        )

        _bridge_sole(upper_bot_r, 0.08, sole_rim_r, 0.24)
        _bridge_sole(sole_rim_r, 0.24, sole_mid_r, 0.56)
        _bridge_sole(sole_mid_r, 0.56, sole_bot_r, 0.90)
        sole_bot_rot = sole_bot_r[k_front:] + sole_bot_r[:k_front]
        _cap_16gon_quads(builder, sole_bot_rot, "shoe_sole", lambda vid: _sole_uv(vid, 0.90), upward=False, is_skin=False)


def draw_legs_3d_atlas(atlas: Surface, cfg: Any, *, bare_mode: bool = False) -> None:
    """Bakes tailored trousers+shoes (or continuous bare anatomical skin when `bare_mode=True`) onto 1024x1024 UV quadrants."""
    canvas = atlas.canvas
    canvas.clear(skia.ColorSetARGB(0, 0, 0, 0))
    if bare_mode:
        limb_skin = cfg.get_limb_skin_color() if (cfg and hasattr(cfg, "get_limb_skin_color")) else (240, 204, 174)
        sole_skin = shade_rgb(limb_skin, 0.94)
        S = float(_LEGS_ATLAS_SIZE)
        canvas.drawRect(skia.Rect(0.0, 0.0, S, S), skia.Paint(Color=skia.ColorSetARGB(255, *limb_skin)))
        mu0, mv0, mu1, mv1 = UV_LEGS_SOLE
        m_rect = skia.Rect(max(0.0, mu0 * S - 32.0), max(0.0, mv0 * S - 32.0), min(S, mu1 * S + 32.0), min(S, mv1 * S + 32.0))
        canvas.drawRect(m_rect, skia.Paint(Color=skia.ColorSetARGB(255, *sole_skin)))
        return

    shirt_style = (cfg.effective_shirt_style() if hasattr(cfg, "effective_shirt_style") else getattr(cfg, "shirt_style", ShirtStyle.T_SHIRT)) if cfg else ShirtStyle.T_SHIRT
    bottom_style = str(getattr(cfg, "bottom_style", "trousers") or "trousers").strip().lower() if cfg else "trousers"
    shoe_style = str(getattr(cfg, "shoe_style", "default") or "default").strip().lower() if cfg else "default"
    is_dress = (shirt_style in (ShirtStyle.SUIT, ShirtStyle.DRESS_SHIRT)) and bottom_style == "trousers"
    is_dress_shoe = (
        shoe_style in ("dress_shoe", "heel", "boot")
        if shoe_style != "default"
        else shirt_style in (ShirtStyle.SUIT, ShirtStyle.DRESS_SHIRT)
    )
    pants_rgb = tuple(int(c) for c in getattr(cfg, "pants_color", (34, 42, 62))[:3]) if cfg else (34, 42, 62)
    shoe_rgb = tuple(int(c) for c in getattr(cfg, "shoes_color", (30, 30, 35))[:3]) if cfg else (30, 30, 35)
    limb_skin = cfg.get_limb_skin_color() if (cfg and hasattr(cfg, "get_limb_skin_color")) else (240, 204, 174)
    S = float(_LEGS_ATLAS_SIZE)

    # ── 1 & 2. Front & Back Trouser Quadrants ──
    for is_front_p, box in ((True, UV_LEGS_PANTS_F), (False, UV_LEGS_PANTS_B)):
        u0, v0, u1, v1 = box
        qx0, qy0 = max(0.0, u0 * S - 36.0), max(0.0, v0 * S - 36.0)
        qx1, qy1 = min(S, u1 * S + 36.0), min(S, v1 * S + 36.0)
        rect = skia.Rect(qx0, qy0, qx1, qy1)
        canvas.save()
        canvas.clipRect(rect)
        canvas.drawRect(rect, skia.Paint(Color=skia.ColorSetARGB(255, *pants_rgb)))

        # Tailored vertical leg shading & sharp center crease for dress trousers (confined strictly to pants atlas)
        y_rec = (v0 + (v1 - v0) * 0.925) * S
        u_px0, u_px1 = u0 * S, u1 * S
        uw_px = u_px1 - u_px0
        u_mid = 0.5 * (u_px0 + u_px1)
        if is_dress:
            # Start lateral vignettes & crease below the pelvis-to-thigh portal (nv ~ 0.16) so shared pelvis/thigh UVs stay seamless
            y_sg0 = (v0 + (v1 - v0) * 0.205) * S
            y_sg1 = (v0 + (v1 - v0) * 0.305) * S
            sg_rect = skia.Rect(qx0, y_sg0, qx1, y_rec)
            canvas.saveLayer(sg_rect, None)
            # Soft cylindrical inner/outer thigh side vignette preserving crisp center drape
            for p_a, p_b, alp in (
                (skia.Point(u_px0, 0.0), skia.Point(u_px0 + uw_px * 0.24, 0.0), 34),
                (skia.Point(u_px1, 0.0), skia.Point(u_px1 - uw_px * 0.24, 0.0), 34),
            ):
                side_g = skia.GradientShader.MakeLinear(
                    points=[p_a, p_b],
                    colors=[_parse_color((6, 8, 16, alp)), _parse_color((6, 8, 16, 0))],
                    positions=[0.0, 1.0],
                )
                canvas.drawRect(sg_rect, skia.Paint(Shader=side_g, AntiAlias=True))
            sg_fade = skia.GradientShader.MakeLinear(
                points=[skia.Point(0.0, y_sg0), skia.Point(0.0, y_sg1)],
                colors=[_parse_color((255, 255, 255, 0)), _parse_color((255, 255, 255, 255))],
                positions=[0.0, 1.0],
            )
            canvas.drawRect(sg_rect, skia.Paint(Shader=sg_fade, BlendMode=skia.BlendMode.kDstIn, AntiAlias=True))
            canvas.restore()

        # Ultra-subtle waistband shading strictly above the hip pivot (0..7.5% UV); live 3D hem shadows
        # are cast dynamically in world space (`compute_hem_cast_shadow_on_legs_numba`) so sitting never
        # drags a dark baked horizontal bar vertically down across the seated buttock!
        y_hem0 = (v0 + (v1 - v0) * 0.035) * S
        y_hem1 = (v0 + (v1 - v0) * 0.082) * S
        hem_sh = skia.GradientShader.MakeLinear(
            points=[skia.Point(0.0, y_hem0), skia.Point(0.0, y_hem1)],
            colors=[_parse_color((6, 8, 16, 26)), _parse_color((6, 8, 16, 0))],
            positions=[0.0, 1.0],
        )
        canvas.drawRect(skia.Rect(qx0, qy0, qx1, y_hem1), skia.Paint(Shader=hem_sh, AntiAlias=True))

        # Studio denim jeans tailoring (applies to explicit bottom_style="jeans" AND casual blue denim trousers)
        is_denim = (bottom_style == "jeans") or (
            (not is_dress) and bottom_style == "trousers" and (pants_rgb[2] > pants_rgb[0] + 12)
        )
        if is_denim:
            # Soft cylindrical thigh shading + subtle front-thigh denim wash highlight below pelvis seam (nv >= 0.20)
            y_dg0 = (v0 + (v1 - v0) * 0.200) * S
            y_dg1 = (v0 + (v1 - v0) * 0.300) * S
            dg_rect = skia.Rect(qx0, y_dg0, qx1, y_rec)
            canvas.saveLayer(dg_rect, None)
            for p_a, p_b, alp in (
                (skia.Point(u_px0, 0.0), skia.Point(u_px0 + uw_px * 0.26, 0.0), 42),
                (skia.Point(u_px1, 0.0), skia.Point(u_px1 - uw_px * 0.26, 0.0), 42),
            ):
                side_g = skia.GradientShader.MakeLinear(
                    points=[p_a, p_b],
                    colors=[_parse_color((8, 12, 24, alp)), _parse_color((8, 12, 24, 0))],
                    positions=[0.0, 1.0],
                )
                canvas.drawRect(dg_rect, skia.Paint(Shader=side_g, AntiAlias=True))
            if is_front_p:
                # Subtle lighter denim front-thigh wash
                wash_r = min(255, pants_rgb[0] + 28)
                wash_g = min(255, pants_rgb[1] + 34)
                wash_b = min(255, pants_rgb[2] + 44)
                wash_g_sh = skia.GradientShader.MakeLinear(
                    points=[skia.Point(u_px0 + uw_px * 0.25, 0.0), skia.Point(u_px1 - uw_px * 0.25, 0.0)],
                    colors=[
                        skia.ColorSetARGB(0, wash_r, wash_g, wash_b),
                        skia.ColorSetARGB(28, wash_r, wash_g, wash_b),
                        skia.ColorSetARGB(0, wash_r, wash_g, wash_b),
                    ],
                    positions=[0.0, 0.50, 1.0],
                )
                canvas.drawRect(dg_rect, skia.Paint(Shader=wash_g_sh, AntiAlias=True))
            dg_fade = skia.GradientShader.MakeLinear(
                points=[skia.Point(0.0, y_dg0), skia.Point(0.0, y_dg1)],
                colors=[_parse_color((255, 255, 255, 0)), _parse_color((255, 255, 255, 255))],
                positions=[0.0, 1.0],
            )
            canvas.drawRect(dg_rect, skia.Paint(Shader=dg_fade, BlendMode=skia.BlendMode.kDstIn, AntiAlias=True))
            canvas.restore()
        elif bottom_style in ("shorts", "skirt_short", "skirt_midi"):
            hem_frac = 0.46 if bottom_style in ("shorts", "skirt_short") else 0.72
            y_cut = (v0 + (v1 - v0) * hem_frac) * S
            canvas.drawRect(skia.Rect(qx0, y_cut, qx1, qy1), skia.Paint(Color=skia.ColorSetARGB(255, *limb_skin)))
            hem_sh_b = skia.GradientShader.MakeLinear(
                points=[skia.Point(0.0, y_cut), skia.Point(0.0, y_cut + 14.0)],
                colors=[_parse_color((20, 12, 10, 62)), _parse_color((20, 12, 10, 0))],
                positions=[0.0, 1.0],
            )
            canvas.drawRect(skia.Rect(qx0, y_cut, qx1, y_cut + 14.0), skia.Paint(Shader=hem_sh_b, AntiAlias=True))

        # Dark under-cuff recess strictly inside the tucked cuff underside
        c_dark = shade_rgb(limb_skin if bottom_style in ("shorts", "skirt_short", "skirt_midi") else pants_rgb, 0.42)
        canvas.drawRect(skia.Rect(qx0, y_rec, qx1, qy1), skia.Paint(Color=skia.ColorSetARGB(255, *c_dark)))
        canvas.restore()

    # ── 3. Sculpted Shoe Upper UV Quadrant ([0.04..0.46, 0.54..0.96]) ──
    su0, sv0, su1, sv1 = UV_LEGS_SHOE
    qx0, qy0 = max(0.0, su0 * S - 36.0), max(0.0, sv0 * S - 36.0)
    qx1, qy1 = min(S, su1 * S + 36.0), min(S, sv1 * S + 36.0)
    s_rect = skia.Rect(qx0, qy0, qx1, qy1)
    canvas.save()
    canvas.clipRect(s_rect)
    canvas.drawRect(s_rect, skia.Paint(Color=skia.ColorSetARGB(255, *shoe_rgb)))
    lum_s = rgb_luminance(shoe_rgb)

    sx0, sy0 = su0 * S, sv0 * S
    sw, sh = (su1 - su0) * S, (sv1 - sv0) * S

    def _uv_pt(theta_deg: float, s_prof: float) -> Tuple[float, float]:
        th_r = math.radians(theta_deg)
        u_n, v_n = _shoe_uv_norm(math.sin(th_r), math.cos(th_r), s_prof)
        return (sx0 + sw * u_n, sy0 + sh * v_n)

    def _uv_path(samples: Sequence[Tuple[float, float]], close: bool = False) -> skia.Path:
        pts = [_uv_pt(th, sp_v) for th, sp_v in samples]
        path = skia.Path()
        path.moveTo(pts[0][0], pts[0][1])
        for px, py in pts[1:]:
            path.lineTo(px, py)
        if close:
            path.close()
        return path

    if is_dress_shoe:
        # Executive dress shoe / boot / heel: burnished leather sheen, recessed throat, metallic eyelets, crisp laces
        is_brown = (shoe_rgb[0] > shoe_rgb[2] + 12)

        heel_c = _uv_pt(180.0, 0.55)
        heel_g = skia.GradientShader.MakeRadial(
            center=skia.Point(*heel_c), radius=sw * 0.24,
            colors=[_parse_color((255, 246, 236, 28)), _parse_color((0, 0, 0, 0))],
            positions=[0.0, 1.0],
        )
        canvas.drawCircle(heel_c[0], heel_c[1], sw * 0.24, skia.Paint(Shader=heel_g, AntiAlias=True))

        toe_c = _uv_pt(0.0, 0.90)
        toe_g = skia.GradientShader.MakeRadial(
            center=skia.Point(*toe_c), radius=sw * 0.34,
            colors=[_parse_color((255, 248, 238, 46 if lum_s < 80 else 52)), _parse_color((255, 250, 242, 0))],
            positions=[0.0, 1.0],
        )
        canvas.drawCircle(toe_c[0], toe_c[1], sw * 0.34, skia.Paint(Shader=toe_g, AntiAlias=True))

        # Soft recessed Oxford throat + 4 metallic eyelet pairs + 4 gently arched instep laces
        t_pts = [(-22.0 + 44.0 * (i / 12.0), 0.08 - 0.030 * (1.0 - (i / 6.0 - 1.0) ** 2)) for i in range(13)]
        t_pts += [(22.0 - 2.0 * (i / 6.0), 0.08 + 0.44 * (i / 6.0)) for i in range(1, 7)]
        t_pts += [(20.0 - 40.0 * (i / 12.0), 0.52 - 0.032 * (1.0 - (i / 6.0 - 1.0) ** 2)) for i in range(1, 13)]
        t_pts += [(-20.0 - 2.0 * (i / 6.0), 0.52 - 0.44 * (i / 6.0)) for i in range(1, 6)]
        canvas.drawPath(_uv_path(t_pts, close=True), skia.Paint(Color=_parse_color((6, 8, 14, 115)), AntiAlias=True))

        lace_col = (212, 174, 132, 235) if is_brown else (196, 204, 218, 230)
        eyelet_col = (205, 176, 128, 220) if is_brown else (188, 196, 210, 210)
        lace_sh_p = skia.Paint(Color=_parse_color((4, 6, 12, 95)), Style=skia.Paint.kStroke_Style, StrokeWidth=6.2, StrokeCap=skia.Paint.kRound_Cap, StrokeJoin=skia.Paint.kRound_Join, AntiAlias=True)
        lace_p = skia.Paint(Color=_parse_color(lace_col), Style=skia.Paint.kStroke_Style, StrokeWidth=4.4, StrokeCap=skia.Paint.kRound_Cap, StrokeJoin=skia.Paint.kRound_Join, AntiAlias=True)
        eyelet_p = skia.Paint(Color=_parse_color(eyelet_col), AntiAlias=True)
        for s_row in (0.14, 0.24, 0.34, 0.44):
            for sgn_s in (-1.0, 1.0):
                ex, ey = _uv_pt(sgn_s * 24.5, s_row)
                canvas.drawCircle(ex, ey, 3.8, eyelet_p)
            l_samples = [
                (22.5 * (i / 8.0 - 1.0), s_row - 0.026 * (1.0 - (i / 8.0 - 1.0) ** 2))
                for i in range(17)
            ]
            lp = _uv_path(l_samples)
            canvas.drawPath(lp, lace_sh_p)
            canvas.drawPath(lp, lace_p)
    else:
        # Authentic court sneaker: smoothly swept dual sidewall stripes + tongue + 4 level laces (no thin vamp lines)
        shirt_rgb = tuple(int(c) for c in getattr(cfg, "shirt_color", (50, 100, 200))[:3]) if cfg else (50, 100, 200)
        dr = math.hypot(shirt_rgb[0] - shoe_rgb[0], math.hypot(shirt_rgb[1] - shoe_rgb[1], shirt_rgb[2] - shoe_rgb[2]))
        if lum_s > 135:
            stripe_main = (28, 34, 48, 255)
            stripe_sec = (*shirt_rgb, 255) if (dr > 85.0 and rgb_luminance(shirt_rgb) < 160) else (28, 34, 48, 255)
            stripe_edge = (255, 255, 255, 130)
        else:
            stripe_main = (248, 250, 254, 255)
            stripe_sec = (*shirt_rgb, 255) if (dr > 85.0 and rgb_luminance(shirt_rgb) > 65) else (248, 250, 254, 255)
            stripe_edge = (14, 18, 28, 90)
        for sgn_s in (-1.0, 1.0):
            for th0, th1, th2, sp0, sp1, sp2, str_w, sc_col in (
                (122.0, 96.0, 70.0, 0.28, 0.56, 0.87, 9.0, stripe_main),
                (116.0, 90.0, 66.0, 0.41, 0.69, 0.94, 7.6, stripe_sec),
            ):
                s_samples = []
                for i in range(25):
                    t = i / 24.0
                    th = sgn_s * ((1 - t) * (1 - t) * th0 + 2 * (1 - t) * t * th1 + t * t * th2)
                    sp_v = (1 - t) * (1 - t) * sp0 + 2 * (1 - t) * t * sp1 + t * t * sp2
                    s_samples.append((th, sp_v))
                sp = _uv_path(s_samples)
                canvas.drawPath(sp, skia.Paint(Color=_parse_color(stripe_edge), Style=skia.Paint.kStroke_Style, StrokeWidth=str_w + 2.6, StrokeCap=skia.Paint.kRound_Cap, StrokeJoin=skia.Paint.kRound_Join, AntiAlias=True))
                canvas.drawPath(sp, skia.Paint(Color=_parse_color(sc_col), Style=skia.Paint.kStroke_Style, StrokeWidth=str_w, StrokeCap=skia.Paint.kRound_Cap, StrokeJoin=skia.Paint.kRound_Join, AntiAlias=True))

        # Recessed tongue / eyestay + 4 gently arched athletic laces
        t_pts = [(-24.0 + 48.0 * (i / 12.0), 0.08 - 0.030 * (1.0 - (i / 6.0 - 1.0) ** 2)) for i in range(13)]
        t_pts += [(24.0 - 2.0 * (i / 6.0), 0.08 + 0.44 * (i / 6.0)) for i in range(1, 7)]
        t_pts += [(22.0 - 44.0 * (i / 12.0), 0.52 - 0.032 * (1.0 - (i / 6.0 - 1.0) ** 2)) for i in range(1, 13)]
        t_pts += [(-22.0 - 2.0 * (i / 6.0), 0.52 - 0.44 * (i / 6.0)) for i in range(1, 6)]
        tongue_fill = (20, 24, 34, 85) if lum_s > 135 else (10, 12, 18, 76)
        canvas.drawPath(_uv_path(t_pts, close=True), skia.Paint(Color=_parse_color(tongue_fill), AntiAlias=True))

        lace_c = (242, 245, 250, 255)
        lace_sh = (12, 16, 26, 85)
        lace_sh_p = skia.Paint(Color=_parse_color(lace_sh), Style=skia.Paint.kStroke_Style, StrokeWidth=7.0, StrokeCap=skia.Paint.kRound_Cap, StrokeJoin=skia.Paint.kRound_Join, AntiAlias=True)
        lace_p = skia.Paint(Color=_parse_color(lace_c), Style=skia.Paint.kStroke_Style, StrokeWidth=5.0, StrokeCap=skia.Paint.kRound_Cap, StrokeJoin=skia.Paint.kRound_Join, AntiAlias=True)
        for s_row in (0.14, 0.24, 0.34, 0.44):
            l_samples = [
                (23.5 * (i / 8.0 - 1.0), s_row - 0.026 * (1.0 - (i / 8.0 - 1.0) ** 2))
                for i in range(17)
            ]
            lp = _uv_path(l_samples)
            canvas.drawPath(lp, lace_sh_p)
            canvas.drawPath(lp, lace_p)
    canvas.restore()

    # ── 4. Sole & Welt UV Quadrant ([0.54..0.96, 0.54..0.96]) ──
    mu0, mv0, mu1, mv1 = UV_LEGS_SOLE
    qx0, qy0 = max(0.0, mu0 * S - 36.0), max(0.0, mv0 * S - 36.0)
    qx1, qy1 = min(S, mu1 * S + 36.0), min(S, mv1 * S + 36.0)
    m_rect = skia.Rect(qx0, qy0, qx1, qy1)
    canvas.save()
    canvas.clipRect(m_rect)
    my0, mh = mv0 * S, (mv1 - mv0) * S
    if is_dress:
        # Stacked Chestnut/Cognac Goodyear welt & dark outsole with crisp welt stitching
        is_brown = (shoe_rgb[0] > shoe_rgb[2] + 12)
        welt_c = (132, 86, 52) if is_brown else (106, 74, 52)
        tread_c = (20, 22, 30)
        canvas.drawRect(m_rect, skia.Paint(Color=skia.ColorSetARGB(255, *welt_c)))
        welt_st_col = (236, 198, 152) if is_brown else (222, 194, 158)
        canvas.drawLine(
            qx0, my0 + mh * 0.36, qx1, my0 + mh * 0.36,
            skia.Paint(
                Color=skia.ColorSetARGB(215, *welt_st_col),
                Style=skia.Paint.kStroke_Style,
                StrokeWidth=4.2,
                PathEffect=skia.DashPathEffect.Make([14.0, 10.0], 0.0),
                AntiAlias=True,
            ),
        )
        canvas.drawLine(
            qx0, my0 + mh * 0.56, qx1, my0 + mh * 0.56,
            skia.Paint(Color=skia.ColorSetARGB(155, 28, 18, 12), Style=skia.Paint.kStroke_Style, StrokeWidth=3.5, AntiAlias=True),
        )
        canvas.drawRect(skia.Rect(qx0, my0 + mh * 0.60, qx1, qy1), skia.Paint(Color=skia.ColorSetARGB(255, *tread_c)))
    else:
        # Crisp off-white athletic midsole sidewall + dark racing groove stripe + dark tread base
        mid_c = (238, 241, 247) if lum_s < 175 else (216, 220, 228)
        tread_c = (40, 44, 54)
        canvas.drawRect(m_rect, skia.Paint(Color=skia.ColorSetARGB(255, *mid_c)))
        canvas.drawLine(
            qx0, my0 + mh * 0.30, qx1, my0 + mh * 0.30,
            skia.Paint(Color=skia.ColorSetARGB(150, 44, 50, 64), Style=skia.Paint.kStroke_Style, StrokeWidth=4.5, AntiAlias=True),
        )
        canvas.drawRect(skia.Rect(qx0, my0 + mh * 0.68, qx1, qy1), skia.Paint(Color=skia.ColorSetARGB(255, *tread_c)))
    canvas.restore()


def _solve_harmonic_hip_weights(
    verts: np.ndarray,
    nbr_offsets: np.ndarray,
    nbr_indices: np.ndarray,
    bone_ids: np.ndarray,
    bone_weights: np.ndarray,
    rest: SkeletonRestPose,
    n_iters: int = 120,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Exact discrete Laplacian harmonic weight smoothing across the hip/pelvis/groin socket
    (1:1 parity with `_solve_harmonic_shoulder_weights` in `body.py`).

    Eliminates single-ring weight cliffs between the pelvis front fly and upper thigh so
    90-115 deg sitting, crouching, and high kicks fold smoothly without anterior groin inversion.
    """
    n_v = len(verts)
    th = float(rest.torso_h)
    ul = float(rest.uleg_len)
    pel_b = BONE_INDEX["pelvis"]
    sll_b = BONE_INDEX["spine_lumbar_low"]
    sl_b = BONE_INDEX["spine_lower"]
    tl_b, twl_b = BONE_INDEX["thigh_L"], BONE_INDEX["thigh_twist_L"]
    twpl_b, twdl_b = BONE_INDEX["thigh_twist_prox_L"], BONE_INDEX["thigh_twist_dist_L"]
    tr_b, twr_b = BONE_INDEX["thigh_R"], BONE_INDEX["thigh_twist_R"]
    twpr_b, twdr_b = BONE_INDEX["thigh_twist_prox_R"], BONE_INDEX["thigh_twist_dist_R"]
    hip_y = float(rest.bone_heads[tl_b, 1])

    w_sll = np.sum(np.where(bone_ids == sll_b, bone_weights, 0.0), axis=1).astype(np.float64)
    w_sl = np.sum(np.where(bone_ids == sl_b, bone_weights, 0.0), axis=1).astype(np.float64)
    w_pel = np.sum(np.where(bone_ids == pel_b, bone_weights, 0.0), axis=1).astype(np.float64)
    w_l_th = np.sum(np.where(bone_ids == tl_b, bone_weights, 0.0), axis=1).astype(np.float64)
    w_l_tw = np.sum(
        np.where((bone_ids == twl_b) | (bone_ids == twpl_b) | (bone_ids == twdl_b), bone_weights, 0.0),
        axis=1,
    ).astype(np.float64)
    w_r_th = np.sum(np.where(bone_ids == tr_b, bone_weights, 0.0), axis=1).astype(np.float64)
    w_r_tw = np.sum(
        np.where((bone_ids == twr_b) | (bone_ids == twpr_b) | (bone_ids == twdr_b), bone_weights, 0.0),
        axis=1,
    ).astype(np.float64)
    w_l = w_l_th + w_l_tw
    w_r = w_r_th + w_r_tw
    w_waist = w_sll + w_sl
    w_other = np.maximum(0.0, 1.0 - (w_waist + w_pel + w_l + w_r))

    vy = verts[:, 1].astype(np.float64)
    vz = verts[:, 2].astype(np.float64)
    vx_abs = np.abs(verts[:, 0].astype(np.float64))
    lr = max(1.0, float(rest.leg_r))
    # Phase 106 Global C2 Biharmonic Hip/Pelvis/Waist Solver:
    #   1. Removes the `vx_abs > 0.25` midline freeze wall (eliminates 3.81x crotch/glute tear seam!).
    #   2. Includes `spine_lumbar_low` + `spine_lower` inside the solve so hip flexion/abduction spreads
    #      smoothly upward across the iliac crest & lower obliques (`-0.24*th`) instead of hitting a wall at `-30.6`!
    #   3. Keeps broad muscular gluteal spread behind (`-0.46*ul`) and smooth anterior inguinal blend (`-0.30*ul`).
    u_ant = np.clip((vz - lr * 0.05) / max(1e-4, lr * 0.50), 0.0, 1.0)
    w_ant = u_ant * u_ant * (3.0 - 2.0 * u_ant)
    lat_n = np.clip((vx_abs - lr * 0.45) / max(1e-4, lr * 1.15), 0.0, 1.0)
    y_hi_v = -th * (0.22 - 0.03 * lat_n + 0.03 * w_ant * (1.0 - 0.5 * lat_n))
    y_lo_v = hip_y - ul * (0.46 - 0.16 * w_ant * (0.35 + 0.65 * lat_n))
    free = (w_other < 1e-4) & (vy < y_hi_v) & (vy > y_lo_v) & ((w_waist + w_pel + w_l + w_r) > 0.999)
    free_idx = np.nonzero(free)[0]
    if free_idx.size == 0:
        return bone_ids, bone_weights

    # 4-channel global diffusion `[w_waist, w_pel, w_l, w_r]` across the entire waist-pelvis-crotch-thigh graph!
    W = np.column_stack([w_waist, w_pel, w_l, w_r])
    deg = np.maximum(1, nbr_offsets[1:] - nbr_offsets[:-1]).astype(np.float64)
    row_rep = np.repeat(np.arange(n_v, dtype=np.int32), nbr_offsets[1:] - nbr_offsets[:-1])
    free_edge = free[row_rep]
    e_row = row_rep[free_edge]
    e_col = nbr_indices[free_edge]
    inv_deg_free = (1.0 / deg[free_idx])[:, None]

    # Pass 1: Exact discrete harmonic diffusion (C1 interior)
    for _ in range(int(max(120, n_iters))):
        acc = np.zeros_like(W)
        np.add.at(acc, e_row, W[e_col])
        W[free_idx] = acc[free_idx] * inv_deg_free

    # Pass 2: Bounded Biharmonic (C2) curvature smoothing so weight slopes fade smoothly to zero at boundaries!
    inv_deg_all = (1.0 / deg)[:, None]
    for _ in range(18):
        avg1 = np.zeros_like(W)
        np.add.at(avg1, row_rep, W[nbr_indices])
        avg1 *= inv_deg_all
        lap1 = avg1 - W
        avg2 = np.zeros_like(W)
        np.add.at(avg2, row_rep, lap1[nbr_indices])
        avg2 *= inv_deg_all
        lap2 = avg2 - lap1
        W_upd = np.clip(W[free_idx] + 0.28 * lap1[free_idx] - 0.14 * lap2[free_idx], 0.0, 1.0)
        W_sum = np.maximum(1e-8, np.sum(W_upd, axis=1, keepdims=True))
        W[free_idx] = W_upd / W_sum

    new_ids = bone_ids.copy()
    new_wts = bone_weights.copy()
    sll_frac = np.where(w_waist > 1e-4, w_sll / np.maximum(1e-4, w_waist), np.clip((-vy - th * 0.18) / max(1e-4, th * 0.14), 0.0, 1.0))

    for vi in free_idx:
        ww, wp, wl, wr = float(W[vi, 0]), float(W[vi, 1]), float(W[vi, 2]), float(W[vi, 3])
        vx = float(verts[vi, 0])
        avx = abs(vx)
        # Smooth C1 contralateral fade (`0.0` at `x=0` -> `1.0` at `|x| >= 0.42*lr`): ZERO midline step jump!
        u_lat_c = max(0.0, min(1.0, (avx - lr * 0.06) / max(1e-4, lr * 0.36)))
        t_lat_c = u_lat_c * u_lat_c * (3.0 - 2.0 * u_lat_c)
        if vx < -1e-4:
            drop = wr * t_lat_c
            wr -= drop
            wp += drop * 0.45
            wl += drop * 0.55
        elif vx > 1e-4:
            drop = wl * t_lat_c
            wl -= drop
            wp += drop * 0.45
            wr += drop * 0.55
        else:
            w_sym = 0.5 * (wl + wr)
            wl = w_sym
            wr = w_sym
        # Phase 129: Smooth C1 High-Waist Anterior Barrier — eliminates reverse-lever thigh bleed on the
        # front abdomen/waist (`vy > hip_y + 0.75*lr`) while keeping the entire inguinal crease band
        # (`y = -38..-27`) broad and smooth (zero High-Knee 95-deg triangle pinch!)
        vz_i = float(verts[vi, 2])
        vy_i = float(verts[vi, 1])
        if vz_i > lr * 0.10 and (wl > 1e-5 or wr > 1e-5):
            u_za = min(1.0, (vz_i - lr * 0.10) / max(1e-4, lr * 0.42))
            w_za = u_za * u_za * (3.0 - 2.0 * u_za)
            lat_i = max(0.0, min(1.0, (avx - lr * 0.45) / max(1e-4, lr * 1.15)))
            y_waist_bar = hip_y + lr * (0.82 + 0.22 * lat_i)
            if vy_i > y_waist_bar:
                u_ig = min(1.0, (vy_i - y_waist_bar) / max(1e-4, lr * 0.65))
                cut_ig = w_za * (u_ig * u_ig * (3.0 - 2.0 * u_ig))
                if cut_ig > 1e-4:
                    dl_ig = wl * cut_ig
                    dr_ig = wr * cut_ig
                    wl -= dl_ig
                    wr -= dr_ig
                    d_tot = dl_ig + dr_ig
                    f_w_tr = max(0.0, min(1.0, (vy_i - (hip_y + lr * 0.55)) / max(1e-4, lr * 0.85)))
                    ww += d_tot * (0.45 + 0.40 * f_w_tr)
                    wp += d_tot * (0.55 - 0.40 * f_w_tr)
        tot = max(1e-8, ww + wp + wl + wr)
        ww, wp, wl, wr = ww / tot, wp / tot, wl / tot, wr / tot
        entries: List[Tuple[int, float]] = []
        if ww > 1e-4:
            f_sll = float(sll_frac[vi])
            if ww * f_sll > 1e-4:
                entries.append((sll_b, ww * f_sll))
            if ww * (1.0 - f_sll) > 1e-4:
                entries.append((sl_b, ww * (1.0 - f_sll)))
        if wp > 1e-5:
            entries.append((pel_b, wp))
        if avx <= lr * 0.16:
            # Smooth symmetric perineal/pubic midline: uses proximal twist bones so 4 slots hold `pelvis + L + R` cleanly!
            if wl > 1e-5:
                entries.append((twpl_b, wl))
            if wr > 1e-5:
                entries.append((twpr_b, wr))
        else:
            # Phase 101: Smooth 3-segment femoral twist ramp (prox 20% -> mid 50% -> dist 80% -> thigh 100%)
            u_th = max(0.0, min(1.0, (hip_y - float(verts[vi, 1])) / max(1e-4, ul * 0.86)))
            for w_side, b_th, b_px, b_md, b_ds in (
                (wl, tl_b, twpl_b, twl_b, twdl_b),
                (wr, tr_b, twpr_b, twr_b, twdr_b),
            ):
                if w_side <= 1e-5:
                    continue
                if u_th <= 0.30:
                    s_t = u_th / 0.30
                    w_px, w_md = w_side * (1.0 - s_t), w_side * s_t
                    if w_px > 1e-5:
                        entries.append((b_px, w_px))
                    if w_md > 1e-5:
                        entries.append((b_md, w_md))
                elif u_th <= 0.64:
                    s_t = (u_th - 0.30) / 0.34
                    w_md, w_ds = w_side * (1.0 - s_t), w_side * s_t
                    if w_md > 1e-5:
                        entries.append((b_md, w_md))
                    if w_ds > 1e-5:
                        entries.append((b_ds, w_ds))
                else:
                    s_t = (u_th - 0.64) / 0.36
                    w_ds, w_th = w_side * (1.0 - s_t), w_side * s_t
                    if w_ds > 1e-5:
                        entries.append((b_ds, w_ds))
                    if w_th > 1e-5:
                        entries.append((b_th, w_th))
        entries.sort(key=lambda kv: kv[1], reverse=True)
        entries = entries[:4]
        s_e = sum(v for _, v in entries) or 1.0
        new_ids[vi, :] = 0
        new_wts[vi, :] = 0.0
        for slot, (bid, bw) in enumerate(entries):
            new_ids[vi, slot] = bid
            new_wts[vi, slot] = bw / s_e

    # Also apply smooth 3-segment femoral twist ramp across the mid-thigh shaft below `free_idx`
    # so there is zero twist discontinuity from hip to knee!
    non_free = ~free
    for is_l_s, b_th, b_px, b_md, b_ds in (
        (True, tl_b, twpl_b, twl_b, twdl_b),
        (False, tr_b, twpr_b, twr_b, twdr_b),
    ):
        w_th_tot = np.sum(
            np.where((new_ids == b_th) | (new_ids == b_md) | (new_ids == b_px) | (new_ids == b_ds), new_wts, 0.0),
            axis=1,
        )
        shaft_idx = np.nonzero(non_free & (w_th_tot > 0.25) & (vy < hip_y - ul * 0.10) & (vy > hip_y - ul * 0.88))[0]
        for vi in shaft_idx:
            u_th = max(0.0, min(1.0, (hip_y - float(verts[vi, 1])) / max(1e-4, ul * 0.86)))
            if u_th >= 0.995:
                continue
            rem_entries: List[Tuple[int, float]] = []
            w_side = 0.0
            for slot in range(4):
                bid_s = int(new_ids[vi, slot])
                bw_s = float(new_wts[vi, slot])
                if bw_s <= 1e-6:
                    continue
                if bid_s in (b_th, b_px, b_md, b_ds):
                    w_side += bw_s
                else:
                    rem_entries.append((bid_s, bw_s))
            if w_side <= 1e-5:
                continue
            if u_th <= 0.30:
                s_t = u_th / 0.30
                rem_entries.append((b_px, w_side * (1.0 - s_t)))
                rem_entries.append((b_md, w_side * s_t))
            elif u_th <= 0.64:
                s_t = (u_th - 0.30) / 0.34
                rem_entries.append((b_md, w_side * (1.0 - s_t)))
                rem_entries.append((b_ds, w_side * s_t))
            else:
                s_t = (u_th - 0.64) / 0.36
                rem_entries.append((b_ds, w_side * (1.0 - s_t)))
                rem_entries.append((b_th, w_side * s_t))
            rem_entries = [(b, w) for b, w in rem_entries if w > 1e-5]
            rem_entries.sort(key=lambda kv: kv[1], reverse=True)
            rem_entries = rem_entries[:4]
            s_e = sum(w for _, w in rem_entries) or 1.0
            new_ids[vi, :] = 0
            new_wts[vi, :] = 0.0
            for slot, (bid, bw) in enumerate(rem_entries):
                new_ids[vi, slot] = bid
                new_wts[vi, slot] = bw / s_e

    return new_ids, new_wts


def apply_lower_body_helper_weights(
    verts: np.ndarray,
    bone_ids: np.ndarray,
    bone_weights: np.ndarray,
    rest: SkeletonRestPose,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Phase 101: Smoothly blends half-angle volume helper joints (`glute_helper_L/R`,
    `hip_flesh_helper_L/R`, `knee_helper_L/R`) into lower-body skinning weights with
    exact top-4 partition-of-unity normalization (0.000000u drift at Rest!).
    """
    out_ids = bone_ids.copy()
    out_wts = bone_weights.copy()
    lr = max(1.0, float(rest.leg_r))
    ul = max(1.0, float(rest.uleg_len))
    b_pel = BONE_INDEX["pelvis"]

    def _blend_in(vi: int, helper_b: int, w_add: float) -> None:
        if w_add <= 1e-4:
            return
        w_add = min(0.42, w_add)
        scale_rem = 1.0 - w_add
        entries: Dict[int, float] = {helper_b: w_add}
        for slot in range(4):
            bw = float(out_wts[vi, slot])
            if bw > 1e-6:
                bid = int(out_ids[vi, slot])
                entries[bid] = entries.get(bid, 0.0) + bw * scale_rem
        top = sorted(entries.items(), key=lambda kv: kv[1], reverse=True)[:4]
        s_t = sum(w for _, w in top) or 1.0
        out_ids[vi, :] = 0
        out_wts[vi, :] = 0.0
        for slot, (bid, bw) in enumerate(top):
            out_ids[vi, slot] = bid
            out_wts[vi, slot] = np.float32(bw / s_t)

    for is_l, sfx in ((True, "L"), (False, "R")):
        sx = -1.0 if is_l else 1.0
        b_th = BONE_INDEX[f"thigh_{sfx}"]
        b_tw = BONE_INDEX[f"thigh_twist_{sfx}"]
        b_twp = BONE_INDEX[f"thigh_twist_prox_{sfx}"]
        b_twd = BONE_INDEX[f"thigh_twist_dist_{sfx}"]
        b_sh = BONE_INDEX[f"shin_{sfx}"]
        b_gh = BONE_INDEX[f"glute_helper_{sfx}"]
        b_hf = BONE_INDEX[f"hip_flesh_helper_{sfx}"]
        b_kh = BONE_INDEX[f"knee_helper_{sfx}"]

        hp = rest.bone_heads[b_th].astype(np.float64)
        kp = rest.bone_heads[b_sh].astype(np.float64)

        w_hip_pair = np.sum(
            np.where((out_ids == b_pel) | (out_ids == b_th) | (out_ids == b_tw) | (out_ids == b_twp), out_wts, 0.0),
            axis=1,
        )
        w_kn_pair = np.sum(
            np.where((out_ids == b_th) | (out_ids == b_twd) | (out_ids == b_sh), out_wts, 0.0),
            axis=1,
        )

        # 1. Glute cheek helper (`glute_helper`): smooth C1 lateral ramp from midline (ZERO step jump at x=0.25!)
        cand_gl = np.nonzero(
            (w_hip_pair > 0.65)
            & (sx * verts[:, 0] > 0.05)
            & (verts[:, 2] < -lr * 0.20)
            & (verts[:, 1] > hp[1] - ul * 0.36)
            & (verts[:, 1] < hp[1] + lr * 1.15)
        )[0]
        for vi in cand_gl:
            vx, vy, vz = float(verts[vi, 0]), float(verts[vi, 1]), float(verts[vi, 2])
            u_x = max(0.0, min(1.0, (sx * vx) / max(1e-4, 0.65 * lr)))
            w_x = u_x * u_x * (3.0 - 2.0 * u_x)
            dy_g = (vy - (hp[1] - 0.14 * lr)) / max(1e-4, 0.98 * lr)
            dx_g = (vx - (hp[0] + sx * 0.08 * lr)) / max(1e-4, 0.98 * lr)
            u_z = max(0.0, min(1.0, (-vz - 0.20 * lr) / max(1e-4, 0.72 * lr)))
            w_g = 0.34 * w_x * math.exp(-0.5 * (dy_g * dy_g + dx_g * dx_g)) * (u_z * u_z * (3.0 - 2.0 * u_z))
            _blend_in(int(vi), b_gh, w_g)

        # 2. Phase 129: Trochanter-anchored hip-flesh helper (`hip_flesh_helper`):
        #    Strictly centered over the lateral greater trochanter & lower hip socket, fading smoothly to 0.0
        #    above the iliac line (`hp[1] + 0.28*lr` anteriorly) so 50%-swing rotation NEVER pulls anterolateral
        #    waist/belly skin backward into a dent on forward leg lifts while still cushioning lateral side lifts!
        cand_hf = np.nonzero(
            (w_hip_pair > 0.45)
            & (sx * verts[:, 0] > lr * 0.35)
            & (verts[:, 2] > -lr * 0.60)
            & (verts[:, 1] > hp[1] - ul * 0.30)
            & (verts[:, 1] < hp[1] + lr * 0.92)
        )[0]
        for vi in cand_hf:
            vx, vy, vz = float(verts[vi, 0]), float(verts[vi, 1]), float(verts[vi, 2])
            u_xh = max(0.0, min(1.0, (sx * vx - 0.35 * lr) / max(1e-4, 0.55 * lr)))
            w_xh = u_xh * u_xh * (3.0 - 2.0 * u_xh)
            u_ant_hf = max(0.0, min(1.0, (vz - 0.02 * lr) / max(1e-4, 0.35 * lr)))
            w_ant_hf = u_ant_hf * u_ant_hf * (3.0 - 2.0 * u_ant_hf)
            y_ceil_hf = hp[1] + lr * (0.82 - 0.58 * w_ant_hf)
            if vy >= y_ceil_hf:
                continue
            u_ceil = max(0.0, min(1.0, (y_ceil_hf - vy) / max(1e-4, 0.48 * lr)))
            w_ceil = u_ceil * u_ceil * (3.0 - 2.0 * u_ceil)
            dy_f = (vy - (hp[1] - 0.06 * lr)) / max(1e-4, 0.88 * lr)
            dx_f = (sx * (vx - hp[0]) - 0.58 * lr) / max(1e-4, 0.78 * lr)
            dz_f = (vz - 0.04 * lr) / max(1e-4, 0.88 * lr)
            w_f = 0.30 * w_xh * w_ceil * math.exp(-0.5 * (dy_f * dy_f + 0.45 * dx_f * dx_f + 0.50 * dz_f * dz_f))
            _blend_in(int(vi), b_hf, w_f)

        # 3. Patella knee helper (`knee_helper`): anterior kneecap strictly over flexed knee joint
        cand_kn = np.nonzero(
            (w_kn_pair > 0.85)
            & (sx * verts[:, 0] > 0.25)
            & (verts[:, 2] > lr * 0.22)
            & (np.abs(verts[:, 1] - kp[1]) < lr * 0.95)
        )[0]
        for vi in cand_kn:
            vx, vy, vz = float(verts[vi, 0]), float(verts[vi, 1]), float(verts[vi, 2])
            dy_k = (vy - kp[1]) / max(1e-4, 0.48 * lr)
            dx_k = (vx - kp[0]) / max(1e-4, 0.65 * lr)
            u_zk = max(0.0, min(1.0, (vz - 0.22 * lr) / max(1e-4, 0.48 * lr)))
            w_k = 0.36 * math.exp(-0.5 * (dy_k * dy_k + dx_k * dx_k)) * (u_zk * u_zk * (3.0 - 2.0 * u_zk))
            _blend_in(int(vi), b_kh, w_k)

    return out_ids, out_wts


def _build_hip_flex_psd_deltas(
    verts: np.ndarray,
    bone_ids: np.ndarray,
    bone_weights: np.ndarray,
    rest: SkeletonRestPose,
    is_left: bool,
) -> np.ndarray:
    """
    Precomputes volume-conserving rest-space Pose-Space Deformation (PSD) corrective deltas
    for 90-deg forward hip flexion on `thigh_L` or `thigh_R`.

    Biomechanical seated buttock conservation (applied in rest space BEFORE DQS):
      - Rest pose (`alpha_fwd == 0`): exact `0.00000u` drift.
      - Upper/mid gluteal cheek (`y_r ~ -33..-44`, `z < 0`): preserves FULL rounded posterior
        glute volume (`-Z`) while gently expanding downward & slightly laterally (`+sx`) so
        the seated butt forms a natural, full, flat-bottomed chair silhouette (ZERO diagonal wedge!).
      - Infragluteal / proximal hamstring junction (`y_r ~ -44..-53`, `z < 0`): softly lifts the
        diagonal lever-arm droop flush onto the horizontal thigh underside with zero crease.
      - Anterior inguinal crease (`z > 0`): gentle cushion with zero mid-thigh shaft drift (`s < 0.37*L1`).
    """
    n_v = len(verts)
    deltas = np.zeros((n_v, 3), dtype=np.float32)
    th = float(rest.torso_h)
    lr = float(rest.leg_r)
    ul = float(rest.uleg_len)
    t_b = BONE_INDEX["thigh_L" if is_left else "thigh_R"]
    tw_b = BONE_INDEX["thigh_twist_L" if is_left else "thigh_twist_R"]
    H0 = rest.bone_heads[t_b].astype(np.float64)
    sx = -1.0 if is_left else 1.0

    w_prox = np.sum(np.where((bone_ids == t_b) | (bone_ids == tw_b), bone_weights, 0.0), axis=1).astype(np.float64)
    s_lim_p = ul * 0.37
    s_span_p = max(1e-4, ul * 0.10)
    s_lim_a = ul * 0.27
    s_span_a = max(1e-4, ul * 0.15)
    for vi in range(n_v):
        wp = float(w_prox[vi])
        if wp <= 0.02 or wp >= 0.97:
            continue
        x0, y0, z0 = float(verts[vi, 0]), float(verts[vi, 1]), float(verts[vi, 2])
        ux = (sx * x0 + lr * 0.30) / (lr * 0.55)
        if ux <= 0.0:
            continue
        if ux > 1.0:
            ux = 1.0
        w_side = ux * ux * (3.0 - 2.0 * ux)

        ry = y0 - float(H0[1])
        rz = z0 - float(H0[2])
        s_fem = -ry
        if s_fem >= s_lim_p:
            continue
        r_yz = math.hypot(ry, rz)
        if r_yz < lr * 0.65:
            continue

        if rz < 0.0:
            u_sf = (s_lim_p - s_fem) / s_span_p
            w_sf = 1.0 if u_sf >= 1.0 else u_sf * u_sf * (3.0 - 2.0 * u_sf)
            w_ang = min(1.0, (-rz) / r_yz) ** 0.90
            a_eff = wp * math.radians(82.0)
            ca, sa = math.cos(a_eff), math.sin(a_eff)
            y_rot = ry * ca + rz * sa
            z_rot = -ry * sa + rz * ca

            dy_posed = 0.0
            dz_posed = 0.0
            y_floor = -lr * 0.915
            if y_rot < y_floor:
                dy_posed = (y_floor - y_rot) * 0.96
            elif z_rot < -lr * 0.60 and s_fem > -lr * 0.20:
                u_bk = min(1.0, (-z_rot - lr * 0.60) / (lr * 0.70))
                w_bk = u_bk * u_bk * (3.0 - 2.0 * u_bk)
                w_cheek = math.exp(-(((s_fem - lr * 0.55) / (lr * 0.58)) ** 2))
                gap_to_seat = max(0.0, y_rot - (y_floor + lr * 0.14))
                dy_posed = -min(gap_to_seat * 0.72, lr * 0.40) * w_bk * w_cheek
                dz_posed = -lr * 0.22 * w_bk * w_cheek

            w_env = w_sf * w_ang * w_side * min(1.0, wp / 0.14)
            d_ry = (dy_posed * ca - dz_posed * sa) * w_env
            d_rz = (dy_posed * sa + dz_posed * ca) * w_env

            w_sp_lat = math.sin(math.pi * wp) * w_sf * w_ang * w_side
            x_rel = sx * x0 - abs(float(H0[0]))
            w_out = max(0.0, min(1.0, (x_rel + lr * 0.50) / (lr * 1.40)))
            d_rx = sx * lr * 0.065 * w_sp_lat * w_out

            deltas[vi, 0] = float(d_rx)
            deltas[vi, 1] = float(d_ry)
            deltas[vi, 2] = float(d_rz)
        elif s_fem < s_lim_a:
            u_sa = (s_lim_a - s_fem) / s_span_a
            w_sa = 1.0 if u_sa >= 1.0 else u_sa * u_sa * (3.0 - 2.0 * u_sa)
            w_wt = math.sin(math.pi * wp) * w_sa
            y_ctr_a = -th * 0.09
            wy_a = math.exp(-(((ry - y_ctr_a) / (th * 0.12)) ** 2))
            w_ang_a = min(1.0, rz / r_yz) ** 1.5
            excess_a = max(0.0, r_yz - lr * 0.96)
            mag_a = min(excess_a * 0.20, lr * 0.12) * w_wt * wy_a * w_ang_a * w_side
            deltas[vi, 1] = float(-mag_a * (ry / r_yz))
            deltas[vi, 2] = float(-mag_a * (rz / r_yz))
    return deltas


def build_connected_legs(
    config: Any, scale_factor: float = 100.0, subdiv_levels: int = 2, *, bare_mode: bool = False,
) -> ConnectedLegsData:
    """Builds closed watertight 3D legs + sculpted shoes (or bare anatomical legs/feet when `bare_mode=True`)."""
    rest = _compute_rest_skeleton(scale_factor, config, a_pose_deg=42.0)
    bp = config.get_body_params() if hasattr(config, "get_body_params") else {
        "torso_w": 1.0, "torso_h": 1.0, "head_scale": 1.0, "arm_len": 1.0, "leg_len": 1.0, "limb_thick": 1.0,
    }
    tw_2d = 0.58 * float(scale_factor) * float(bp.get("torso_w", 1.0))
    th = float(rest.torso_h)
    is_child = getattr(config, "character_id", "") == "child" or getattr(config, "body_type", BodyType.AVERAGE) == BodyType.CHILD
    shirt_style = getattr(config, "shirt_style", ShirtStyle.T_SHIRT)
    is_dress = False if bare_mode else (shirt_style in (ShirtStyle.SUIT, ShirtStyle.DRESS_SHIRT))
    _, _, sh_x_2d, _, _, _, _, _ = _get_shoulder_specs(tw_2d, th, 0.0, config)
    td_base = compute_torso_depth_base(tw_2d, sh_x_2d, th, config)
    _, hw_waist_e, _, hw_hem_e, hem_turn_e, tdf_waist_e, tdb_waist_e, _, _, tdf_hem_e, tdb_hem_e, _ = _compute_torso_profile_envelope(
        config, sh_x_2d, td_base, cc_t=1.055,
    )
    is_hoodie = (shirt_style == ShirtStyle.HOODIE)
    fit_contour = 1.00 if bare_mode else (0.60 if is_dress else (0.78 if is_hoodie else 0.96))
    # Mathematically couple femur hip spacing `hip_x` directly to shoulder-matched pelvis width so
    # legs always align realistically underneath the hips with a natural V-inseam (never splayed stovepipes!)
    is_fem_cl = (resolve_body_sex(config) == "female") and (not is_child)
    hw_hem_eff = hw_hem_e * hem_turn_e
    hw_pelvis_ref = hw_hem_eff * 0.945
    hip_x = hw_pelvis_ref * (0.502 if is_child else (0.440 if is_fem_cl else 0.495))
    hip_y = -th * 0.44

    ap_y_root = hip_y - float(rest.uleg_len) - float(rest.lleg_len)
    leg_h_root = max(float(rest.leg_r) * 4.0, float(rest.uleg_len) + float(rest.lleg_len))
    ankle_h_root, toe_z_root, ball_z_root, _ = compute_foot_dimensions(
        float(rest.leg_r), leg_h_root, is_dress=is_dress, is_female=is_fem_cl,
    )
    sole_y_root = ap_y_root - ankle_h_root
    rest.bone_heads[BONE_INDEX["root"]] = (0.0, sole_y_root, 0.0)
    rest.bone_dirs[BONE_INDEX["root"]] = (0.0, 1.0, 0.0)
    for is_l, t_k, tw_k, s_k, f_k, toe_k in (
        (True, "thigh_L", "thigh_twist_L", "shin_L", "foot_L", "toe_L"),
        (False, "thigh_R", "thigh_twist_R", "shin_R", "foot_R", "toe_R"),
    ):
        sx = -1.0 if is_l else 1.0
        hp = np.array([sx * hip_x, hip_y, 0.0], dtype=np.float32)
        kp = hp + np.array([0.0, -rest.uleg_len, 0.0], dtype=np.float32)
        ap = kp + np.array([0.0, -rest.lleg_len, 0.0], dtype=np.float32)
        rest.bone_heads[BONE_INDEX[t_k]] = hp
        rest.bone_dirs[BONE_INDEX[t_k]] = (0.0, -1.0, 0.0)
        rest.bone_heads[BONE_INDEX[tw_k]] = 0.5 * (hp + kp)
        rest.bone_dirs[BONE_INDEX[tw_k]] = (0.0, -1.0, 0.0)
        rest.bone_heads[BONE_INDEX[s_k]] = kp
        rest.bone_dirs[BONE_INDEX[s_k]] = (0.0, -1.0, 0.0)
        rest.bone_heads[BONE_INDEX[f_k]] = ap
        rest.bone_dirs[BONE_INDEX[f_k]] = (0.0, 0.0, 1.0)
        rest.bone_heads[BONE_INDEX[toe_k]] = np.array([sx * hip_x, sole_y_root + float(rest.leg_r) * 0.18, ball_z_root], dtype=np.float32)
        rest.bone_dirs[BONE_INDEX[toe_k]] = (0.0, 0.0, 1.0)
    sync_auxiliary_rest_bones(rest)

    builder = _QuadCageBuilder()
    hem_raise = min(float(rest.lleg_len) * 0.15, float(rest.leg_r) * 0.38)
    ap_y_l = float(rest.bone_heads[BONE_INDEX["foot_L"]][1])
    hem_y_bot = ap_y_l + hem_raise

    portal_l, portal_r, ang_l, ang_r = _build_pelvis_and_leg_portals(
        builder, rest, hip_x=hip_x,
        hw_hem_env=hw_hem_e * hem_turn_e,
        tdf_hem_env=tdf_hem_e * hem_turn_e,
        tdb_hem_env=tdb_hem_e * hem_turn_e,
        hem_y_bot=hem_y_bot, ap_y=ap_y_l,
        pel_z_shift=-td_base * 0.020,
        hw_waist_env=hw_waist_e,
        tdf_waist_env=tdf_waist_e,
        tdb_waist_env=tdb_waist_e,
        td_base=td_base,
        fit_contour=fit_contour,
        bare_mode=bare_mode,
    )
    _build_single_leg_and_shoe(builder, rest, is_left=True, is_dress=is_dress, portal_ring=portal_l, ang_16=ang_l, fit_contour=fit_contour, bare_mode=bare_mode, is_female=is_fem_cl)
    _build_single_leg_and_shoe(builder, rest, is_left=False, is_dress=is_dress, portal_ring=portal_r, ang_16=ang_r, fit_contour=fit_contour, bare_mode=bare_mode, is_female=is_fem_cl)
    def _finalize_legs_level(
        sub_b: _QuadCageBuilder,
        lvl_i: int,
        *,
        compute_deform_state: bool = True,
        apply_limit_proj: bool = False,
    ) -> ConnectedLegsData:
        mesh = _compile_quad_manifold_data(sub_b, rest, subdiv_levels=0, smooth_interior_uvs=False)

        sv_lg = mesh.sim_verts
        for f_k, toe_k in (("foot_L", "toe_L"), ("foot_R", "toe_R")):
            fb_i, toeb_i = BONE_INDEX[f_k], BONE_INDEX[toe_k]
            w_f_tot = np.sum(np.where((mesh.bone_ids == fb_i) | (mesh.bone_ids == toeb_i), mesh.bone_weights, 0.0), axis=1)
            pure_ft = w_f_tot > 0.98
            if not np.any(pure_ft):
                continue
            p_idx = np.nonzero(pure_ft)[0]
            pz_v = sv_lg[p_idx, 2]
            z0_b = ball_z_root * 0.86
            z1_b = ball_z_root * 1.06
            t_b = np.clip((pz_v - z0_b) / max(1e-4, z1_b - z0_b), 0.0, 1.0)
            w_t = (t_b * t_b * (3.0 - 2.0 * t_b)).astype(np.float32)
            w_f = (1.0 - w_t).astype(np.float32)
            mesh.bone_ids[p_idx, :] = 0
            mesh.bone_weights[p_idx, :] = 0.0
            dom_toe = w_t > w_f
            p_toe = p_idx[dom_toe]
            p_foot = p_idx[~dom_toe]
            if p_toe.size > 0:
                mesh.bone_ids[p_toe, 0] = toeb_i
                mesh.bone_weights[p_toe, 0] = w_t[dom_toe]
                mesh.bone_ids[p_toe, 1] = fb_i
                mesh.bone_weights[p_toe, 1] = w_f[dom_toe]
            if p_foot.size > 0:
                mesh.bone_ids[p_foot, 0] = fb_i
                mesh.bone_weights[p_foot, 0] = w_f[~dom_toe]
                mesh.bone_ids[p_foot, 1] = toeb_i
                mesh.bone_weights[p_foot, 1] = w_t[~dom_toe]

        empty_i32 = np.zeros(0, dtype=np.int32)
        empty_f32 = np.zeros(0, dtype=np.float32)
        if not compute_deform_state:
            return ConnectedLegsData(
                mesh=mesh,
                hip_x=float(hip_x),
                hip_y=float(hip_y),
                hem_raise=float(hem_raise),
                is_dress_shoe=bool(is_dress),
                thigh_vol_idx=empty_i32,
                thigh_vol_side=empty_i32,
                thigh_vol_r=empty_f32,
                shin_vol_idx=empty_i32,
                shin_vol_side=empty_i32,
                shin_vol_r=empty_f32,
                bare_mode=bool(bare_mode),
            )

        b0_arr = mesh.bone_ids[:, 0]
        t_idx_l, t_side_l, t_r_l = [], [], []
        s_idx_l, s_side_l, s_r_l = [], [], []
        for s_id, (t_b, s_b, f_b) in (
            (0, (BONE_INDEX["thigh_L"], BONE_INDEX["shin_L"], BONE_INDEX["foot_L"])),
            (1, (BONE_INDEX["thigh_R"], BONE_INDEX["shin_R"], BONE_INDEX["foot_R"])),
        ):
            hp_s = rest.bone_heads[t_b]
            kp_s = rest.bone_heads[s_b]
            ap_s = rest.bone_heads[f_b]

            ax_t = kp_s - hp_s
            l2_t = max(1e-5, float(np.dot(ax_t, ax_t)))
            cand_t = np.nonzero(b0_arr == t_b)[0]
            if cand_t.size > 0:
                vecs = mesh.sim_verts[cand_t] - hp_s
                ts = (vecs @ ax_t) / l2_t
                keep = (ts >= 0.15) & (ts <= 0.90)
                sel = cand_t[keep].astype(np.int32)
                if sel.size > 0:
                    proj = hp_s + np.outer(ts[keep], ax_t)
                    rads = np.linalg.norm(mesh.sim_verts[sel] - proj, axis=1).astype(np.float32)
                    t_idx_l.append(sel)
                    t_side_l.append(np.full(sel.shape[0], s_id, dtype=np.int32))
                    t_r_l.append(rads)

            ax_s = ap_s - kp_s
            l2_s = max(1e-5, float(np.dot(ax_s, ax_s)))
            max_ts = max(0.2, 1.0 - hem_raise / max(1e-4, float(rest.lleg_len)) - 0.04)
            cand_s = np.nonzero(b0_arr == s_b)[0]
            if cand_s.size > 0:
                vecs = mesh.sim_verts[cand_s] - kp_s
                ts = (vecs @ ax_s) / l2_s
                keep = (ts >= 0.08) & (ts <= max_ts)
                sel = cand_s[keep].astype(np.int32)
                if sel.size > 0:
                    proj = kp_s + np.outer(ts[keep], ax_s)
                    rads = np.linalg.norm(mesh.sim_verts[sel] - proj, axis=1).astype(np.float32)
                    s_idx_l.append(sel)
                    s_side_l.append(np.full(sel.shape[0], s_id, dtype=np.int32))
                    s_r_l.append(rads)

        n_sv = len(mesh.sim_verts)
        adj_sets: List[set] = [set() for _ in range(n_sv)]
        for a, b, c, d in mesh.sim_quads:
            ai, bi, ci, di = int(a), int(b), int(c), int(d)
            adj_sets[ai].add(bi); adj_sets[ai].add(di)
            adj_sets[bi].add(ai); adj_sets[bi].add(ci)
            adj_sets[ci].add(bi); adj_sets[ci].add(di)
            adj_sets[di].add(ci); adj_sets[di].add(ai)
        nbr_offsets = np.zeros(n_sv + 1, dtype=np.int32)
        nbr_flat: List[int] = []
        for vi, s_nb in enumerate(adj_sets):
            nbr_offsets[vi] = len(nbr_flat)
            nbr_flat.extend(sorted(s_nb))
        nbr_offsets[n_sv] = len(nbr_flat)
        nbr_indices = np.asarray(nbr_flat, dtype=np.int32)

        if lvl_i >= 1:
            h_ids, h_wts = _solve_harmonic_hip_weights(
                mesh.sim_verts, nbr_offsets, nbr_indices,
                mesh.bone_ids, mesh.bone_weights, rest, n_iters=120,
            )
            h_ids, h_wts = apply_lower_body_helper_weights(mesh.sim_verts, h_ids, h_wts, rest)
            mesh.bone_ids = h_ids
            mesh.bone_weights = h_wts

        b_ids_lg = mesh.bone_ids
        b_wts_lg = mesh.bone_weights
        side_vidx_pair: List[np.ndarray] = []
        hip_sm_w = np.zeros(n_sv, dtype=np.float32)
        for sfx, t_k, tw_k, s_k in (
            ("L", "thigh_L", "thigh_twist_L", "shin_L"),
            ("R", "thigh_R", "thigh_twist_R", "shin_R"),
        ):
            tb_i, twb_i, sb_i = BONE_INDEX[t_k], BONE_INDEX[tw_k], BONE_INDEX[s_k]
            twp_i = BONE_INDEX[f"thigh_twist_prox_{sfx}"]
            twd_i = BONE_INDEX[f"thigh_twist_dist_{sfx}"]
            kh_i = BONE_INDEX[f"knee_helper_{sfx}"]
            w_prox = np.sum(
                np.where(
                    (b_ids_lg == tb_i) | (b_ids_lg == twb_i) | (b_ids_lg == twp_i) | (b_ids_lg == twd_i) | (b_ids_lg == kh_i),
                    b_wts_lg, 0.0,
                ),
                axis=1,
            )
            w_sh = np.sum(np.where(b_ids_lg == sb_i, b_wts_lg, 0.0), axis=1)
            w_tot = w_prox + w_sh
            side_vidx_pair.append(np.nonzero(w_tot > 0.14)[0].astype(np.int32))
            vy_v = mesh.sim_verts[:, 1]
            band = (w_sh < 0.02) & (vy_v < -th * 0.28) & (vy_v > hip_y - float(rest.uleg_len) * 0.375) & ((np.abs(mesh.sim_verts[:, 0]) > 0.35) | (mesh.sim_verts[:, 2] > 2.0))
            if np.any(band):
                u_b = np.clip(((-th * 0.28) - vy_v[band]) / max(1e-4, (-th * 0.28) - (hip_y - float(rest.uleg_len) * 0.44)), 0.0, 1.0)
                w_bell = np.sin(math.pi * u_b)
                hip_sm_w[band] = np.maximum(hip_sm_w[band], (0.72 * w_bell).astype(np.float32))

        cor_pivots, has_cor = _precompute_legs_cor_pivots(
            mesh.sim_verts, mesh.sim_tris, mesh.bone_ids, mesh.bone_weights,
            n_bones=len(rest.bone_heads),
            rest_pose=rest,
        )
        dm_w_lg = build_legs_delta_mush_weights(
            mesh.sim_verts, mesh.bone_ids, mesh.bone_weights, nbr_offsets, nbr_indices, rest, n_diffuse=2,
        )
        delta_mush_lg = precompute_delta_mush(
            mesh.sim_verts, mesh.sim_tris, nbr_offsets, nbr_indices, dm_w_lg,
            n_iters=6, lam=0.45, crease_vert_mask=(dm_w_lg > 0.08) & (np.abs(mesh.sim_verts[:, 1] - float(rest.bone_heads[BONE_INDEX['shin_L'], 1])) < float(rest.uleg_len) * 0.28),
        )
        legs_tissue = precompute_legs_tissue_data(
            mesh.sim_verts, mesh.bone_ids, mesh.bone_weights, nbr_offsets, nbr_indices, rest,
            body_type=getattr(config, "body_type", None) if config is not None else None,
        )
        legs_rbf_psd = build_legs_rbf_psd_data(
            mesh.sim_verts, mesh.sim_normals, mesh.bone_ids, mesh.bone_weights, rest,
        )
        legs_bone_col = build_legs_bone_colliders(
            mesh.sim_verts, mesh.bone_ids, mesh.bone_weights, nbr_offsets, nbr_indices, rest,
        )
        legs_vol_flesh = build_legs_volumetric_flesh(
            mesh.sim_verts, mesh.sim_tris, mesh.bone_ids, mesh.bone_weights, rest,
        )

        osd_cage_rest_l: Optional[np.ndarray] = None
        osd_ip_l: Optional[np.ndarray] = None
        osd_ix_l: Optional[np.ndarray] = None
        osd_dt_l: Optional[np.ndarray] = None
        if apply_limit_proj and lvl_i >= 1:
            from .skinning import compute_normals_numba as _cn_lim

            osd_cage_rest_l = mesh.sim_verts.copy()
            sole_lock = osd_cage_rest_l[:, 1] <= (sole_y_root + 0.08)
            osd_ip_l, osd_ix_l, osd_dt_l = build_catmull_clark_limit_stencil_csr(
                len(osd_cage_rest_l), mesh.sim_quads, lock_mask=sole_lock,
            )
            mesh.sim_verts = apply_csr_stencil_numba(osd_ip_l, osd_ix_l, osd_dt_l, osd_cage_rest_l)
            mesh.sim_normals = _cn_lim(mesh.sim_verts, mesh.sim_tris)

        return ConnectedLegsData(
            mesh=mesh,
            hip_x=float(hip_x),
            hip_y=float(hip_y),
            hem_raise=float(hem_raise),
            is_dress_shoe=bool(is_dress),
            thigh_vol_idx=np.concatenate(t_idx_l) if t_idx_l else empty_i32,
            thigh_vol_side=np.concatenate(t_side_l) if t_side_l else empty_i32,
            thigh_vol_r=np.concatenate(t_r_l) if t_r_l else empty_f32,
            shin_vol_idx=np.concatenate(s_idx_l) if s_idx_l else empty_i32,
            shin_vol_side=np.concatenate(s_side_l) if s_side_l else empty_i32,
            shin_vol_r=np.concatenate(s_r_l) if s_r_l else empty_f32,
            side_vidx_l=side_vidx_pair[0],
            side_vidx_r=side_vidx_pair[1],
            nbr_offsets=nbr_offsets,
            nbr_indices=nbr_indices,
            hip_smooth_weights=hip_sm_w,
            psd_hip_flex_l=_build_hip_flex_psd_deltas(mesh.sim_verts, mesh.bone_ids, mesh.bone_weights, rest, True),
            psd_hip_flex_r=_build_hip_flex_psd_deltas(mesh.sim_verts, mesh.bone_ids, mesh.bone_weights, rest, False),
            cor_pivots=cor_pivots,
            has_cor=has_cor,
            delta_mush=delta_mush_lg,
            tissue_data=legs_tissue,
            bare_mode=bool(bare_mode),
            osd_cage_rest=osd_cage_rest_l,
            osd_indptr=osd_ip_l,
            osd_indices=osd_ix_l,
            osd_data=osd_dt_l,
            rbf_psd=legs_rbf_psd,
            bone_colliders=legs_bone_col,
            volumetric_flesh=legs_vol_flesh,
        )

    eff_lvl = max(0, min(3, int(subdiv_levels)))
    if eff_lvl <= 1:
        sub_c = _subdivide_catmull_clark(builder, smooth_interior_uvs=True) if eff_lvl == 1 else builder
        return _finalize_legs_level(sub_c, eff_lvl, compute_deform_state=True, apply_limit_proj=(eff_lvl == 1))

    # Phase 100: Pixar Cage-Deform (L1) + OpenSubdiv CSR Limit Surface (L2+)
    sub_cage = _subdivide_catmull_clark(builder, smooth_interior_uvs=True)
    sub_fine = sub_cage
    s_ip, s_ix, s_dt = None, None, None
    for _ in range(eff_lvl - 1):
        st_ip, st_ix, st_dt = build_manifold_cc_stencil_csr(len(sub_fine.verts), sub_fine.quads)
        if s_ip is None:
            s_ip, s_ix, s_dt = st_ip, st_ix, st_dt
        else:
            s_ip, s_ix, s_dt = compose_csr_stencils(st_ip, st_ix, st_dt, s_ip, s_ix, s_dt)
        sub_fine = _subdivide_catmull_clark(sub_fine, smooth_interior_uvs=True)

    osd_cage_lg = _finalize_legs_level(sub_cage, 1, compute_deform_state=True, apply_limit_proj=False)
    fine_lg = _finalize_legs_level(sub_fine, eff_lvl, compute_deform_state=False, apply_limit_proj=False)

    assert s_ip is not None and s_ix is not None and s_dt is not None
    sole_lock_f = fine_lg.mesh.sim_verts[:, 1] <= (sole_y_root + 0.08)
    l_ip, l_ix, l_dt = build_catmull_clark_limit_stencil_csr(
        len(fine_lg.mesh.sim_verts), fine_lg.mesh.sim_quads, lock_mask=sole_lock_f,
    )
    osd_ip, osd_ix, osd_dt = compose_csr_stencils(l_ip, l_ix, l_dt, s_ip, s_ix, s_dt)
    from .skinning import compute_normals_numba as _cn_lim_f

    fine_lg.mesh.sim_verts = apply_csr_stencil_numba(osd_ip, osd_ix, osd_dt, osd_cage_lg.mesh.sim_verts)
    fine_lg.mesh.sim_normals = _cn_lim_f(fine_lg.mesh.sim_verts, fine_lg.mesh.sim_tris)
    fine_lg.osd_cage = osd_cage_lg
    fine_lg.osd_indptr = osd_ip
    fine_lg.osd_indices = osd_ix
    fine_lg.osd_data = osd_dt
    fine_lg.cor_pivots = osd_cage_lg.cor_pivots
    fine_lg.has_cor = osd_cage_lg.has_cor
    fine_lg.delta_mush = osd_cage_lg.delta_mush
    fine_lg.tissue_data = osd_cage_lg.tissue_data
    fine_lg.rbf_psd = osd_cage_lg.rbf_psd
    fine_lg.bone_colliders = osd_cage_lg.bone_colliders
    fine_lg.volumetric_flesh = osd_cage_lg.volumetric_flesh
    return fine_lg


def _precompute_legs_cor_pivots(
    rest_verts: np.ndarray,
    sim_tris: np.ndarray,
    bone_ids: np.ndarray,
    bone_weights: np.ndarray,
    n_bones: int,
    rest_pose: Optional[SkeletonRestPose] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Precomputes Le & Hodgins CoR pivots for `ConnectedLegsData`, merging co-axial
    `thigh_twist_L/R` weights into `thigh_L/R` and anchoring hip-socket pivots smoothly
    toward the true femoral head (`thigh_L/R`) for clean high kicks & side splits.
    """
    bids_m = bone_ids.copy()
    t_l, t_r = BONE_INDEX["thigh_L"], BONE_INDEX["thigh_R"]
    pel_m = BONE_INDEX["pelvis"]
    for _bk in ("thigh_twist_L", "thigh_twist_prox_L", "thigh_twist_dist_L", "knee_helper_L"):
        bids_m[bids_m == BONE_INDEX[_bk]] = t_l
    for _bk in ("thigh_twist_R", "thigh_twist_prox_R", "thigh_twist_dist_R", "knee_helper_R"):
        bids_m[bids_m == BONE_INDEX[_bk]] = t_r
    for _bk in ("glute_helper_L", "glute_helper_R", "hip_flesh_helper_L", "hip_flesh_helper_R"):
        bids_m[bids_m == BONE_INDEX[_bk]] = pel_m
    socket_anchors = None
    if rest_pose is not None:
        pel_b = BONE_INDEX["pelvis"]
        sll_b = BONE_INDEX["spine_lumbar_low"]
        sl_b = BONE_INDEX["spine_lower"]
        f_l, f_r = BONE_INDEX["foot_L"], BONE_INDEX["foot_R"]
        s_l, s_r = BONE_INDEX["shin_L"], BONE_INDEX["shin_R"]
        socket_anchors = (
            (t_l, (pel_b, sll_b, sl_b), rest_pose.bone_heads[t_l], 0.88),
            (t_r, (pel_b, sll_b, sl_b), rest_pose.bone_heads[t_r], 0.88),
            (f_l, (s_l,), rest_pose.bone_heads[f_l], 0.85),
            (f_r, (s_r,), rest_pose.bone_heads[f_r], 0.85),
        )
    return precompute_cor_pivots(
        rest_verts, sim_tris, bids_m, bone_weights, n_bones=n_bones, sigma=0.10,
        socket_anchors=socket_anchors,
    )


def deform_connected_legs(
    legs_data: ConnectedLegsData,
    rig: Any,
    *,
    dq_r: Optional[np.ndarray] = None,
    dq_d: Optional[np.ndarray] = None,
    posed_quats: Optional[np.ndarray] = None,
    dt: float = 0.0,
    tissue_state: Optional[TissueDynamicsState] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Unified Pixar/Disney Lower-Body Deformer (Phase 86):
      1. Center-of-Rotation (CoR) Skinning (`skin_cor_numba`) across pelvis, thighs, knees, and shoes.
      2. Compression-Aware Tangent-Space Delta Mush (`apply_delta_mush_numba`) on hips, glutes, groin,
         and knees while strictly locking shoes and rigid mid-thigh/mid-shin shafts (`< 1.5%` drift).
      3. Anatomical Knee Bisector Cushion + Patella + Seated Weight-Bearing Glute Support (`apply_leg_anatomy_numba`).
      4. Pose-gated knee/hip Taubin fairing & dihedral crease opener (`0.0000u` at Rest).
    """
    from .skinning import (
        _quat_rotate_vec,
        compute_normals_numba,
        evaluate_pose_dq_3d_ex,
        skin_dqs_numba,
        taubin_smooth_numba,
    )

    m_data = legs_data.mesh
    rp = m_data.rest_pose
    if dq_r is None or dq_d is None:
        dq_r, dq_d, _, _, _, posed_quats, _, _ = evaluate_pose_dq_3d_ex(rig, rp, tilt_wrist_bone=False)
    elif posed_quats is None:
        posed_quats = dq_r

    # Phase 100 Fast Path: Deform L1 Control Cage -> Single OpenSubdiv CSR Limit Surface Evaluation (L2+)
    if legs_data.osd_cage is not None and legs_data.osd_indptr is not None:
        cage = legs_data.osd_cage
        cage_ren_v, _ = deform_connected_legs(
            cage, rig, dq_r=dq_r, dq_d=dq_d, posed_quats=posed_quats,
            dt=dt, tissue_state=tissue_state,
        )
        cage_sim_v = np.empty_like(cage.mesh.sim_verts)
        cage_sim_v[cage.mesh.render_sim_idx] = cage_ren_v
        s_verts = apply_csr_stencil_numba(
            legs_data.osd_indptr, legs_data.osd_indices, legs_data.osd_data, cage_sim_v,
        )
        s_norms = compute_normals_numba(s_verts, m_data.sim_tris)
        ren_idx = m_data.render_sim_idx
        return s_verts[ren_idx], s_norms[ren_idx]

    v_rest_in = legs_data.osd_cage_rest if legs_data.osd_cage_rest is not None else m_data.sim_verts

    cor_pivots = legs_data.cor_pivots
    has_cor = legs_data.has_cor
    if cor_pivots is None or has_cor is None or len(cor_pivots) != len(v_rest_in):
        cor_pivots, has_cor = _precompute_legs_cor_pivots(
            v_rest_in, m_data.sim_tris, m_data.bone_ids, m_data.bone_weights,
            n_bones=len(rp.bone_heads),
            rest_pose=rp,
        )
        legs_data.cor_pivots = cor_pivots
        legs_data.has_cor = has_cor
    dm_data = legs_data.delta_mush
    if (
        (dm_data is None or len(dm_data.weights) != len(v_rest_in))
        and legs_data.nbr_offsets is not None
        and legs_data.nbr_indices is not None
    ):
        dm_w = build_legs_delta_mush_weights(
            v_rest_in, m_data.bone_ids, m_data.bone_weights,
            legs_data.nbr_offsets, legs_data.nbr_indices, rp, n_diffuse=2,
        )
        dm_data = precompute_delta_mush(
            v_rest_in, m_data.sim_tris, legs_data.nbr_offsets, legs_data.nbr_indices,
            dm_w, n_iters=6, lam=0.45, crease_vert_mask=(dm_w > 0.08) & (np.abs(v_rest_in[:, 1] - float(rp.bone_heads[BONE_INDEX['shin_L'], 1])) < float(rp.uleg_len) * 0.28),
        )
        legs_data.delta_mush = dm_data

    # Stage 0 (Phase 102): Unified SO(3) Quaternion RBF Pose-Space Deformer in Rest Space BEFORE skinning!
    v_skin_in = v_rest_in
    rbf_lg = legs_data.rbf_psd
    if rbf_lg is not None and len(rbf_lg.delta_vidx) > 0:
        v_skin_in = apply_rbf_psd_rest_numba(
            v_skin_in,
            posed_quats,
            rbf_lg.drv_parent,
            rbf_lg.drv_child,
            rbf_lg.drv_key_off,
            rbf_lg.drv_gram_off,
            rbf_lg.all_key_quats,
            rbf_lg.all_sigmas,
            rbf_lg.all_inv_gram,
            rbf_lg.delta_offsets,
            rbf_lg.delta_vidx,
            rbf_lg.delta_vecs,
        )

    s_verts = skin_cor_numba(
        v_skin_in, m_data.bone_ids, m_data.bone_weights, dq_r, dq_d, cor_pivots, has_cor,
    )

    if (
        dm_data is not None
        and len(dm_data.active_idx) > 0
        and legs_data.nbr_offsets is not None
        and legs_data.nbr_indices is not None
    ):
        s_verts = apply_delta_mush_numba(
            s_verts,
            m_data.sim_tris,
            legs_data.nbr_offsets,
            legs_data.nbr_indices,
            dm_data.active_idx,
            dm_data.weights,
            dm_data.ref_nbr,
            dm_data.deltas,
            dm_data.n_iters,
            dm_data.lam,
            dm_data.rest_edge_len,
        )

    anchors = np.array([
        rp.bone_heads[BONE_INDEX["thigh_L"]],
        rp.bone_heads[BONE_INDEX["shin_L"]],
        rp.bone_heads[BONE_INDEX["foot_L"]],
        rp.bone_heads[BONE_INDEX["thigh_R"]],
        rp.bone_heads[BONE_INDEX["shin_R"]],
        rp.bone_heads[BONE_INDEX["foot_R"]],
    ], dtype=np.float32)
    a_bids = np.array([
        [BONE_INDEX["thigh_L"], 0, 0, 0],
        [BONE_INDEX["shin_L"], 0, 0, 0],
        [BONE_INDEX["foot_L"], 0, 0, 0],
        [BONE_INDEX["thigh_R"], 0, 0, 0],
        [BONE_INDEX["shin_R"], 0, 0, 0],
        [BONE_INDEX["foot_R"], 0, 0, 0],
    ], dtype=np.int32)
    a_bw = np.zeros((6, 4), dtype=np.float32)
    a_bw[:, 0] = 1.0
    posed_pts = skin_dqs_numba(anchors, a_bids, a_bw, dq_r, dq_d)

    pel_b = BONE_INDEX["pelvis"]
    q_pel = posed_quats[pel_b].astype(np.float32)
    pel_down = _quat_rotate_vec(q_pel, np.array([0.0, -1.0, 0.0], dtype=np.float32)).astype(np.float64)
    pel_back = _quat_rotate_vec(q_pel, np.array([0.0, 0.0, -1.0], dtype=np.float32)).astype(np.float64)
    pel_fwd = -pel_back

    leg_frames = np.zeros((2, 11, 3), dtype=np.float32)
    leg_bone_cfg = np.array([
        BONE_INDEX["thigh_L"], BONE_INDEX["thigh_twist_L"], BONE_INDEX["shin_L"], BONE_INDEX["foot_L"],
        BONE_INDEX["thigh_R"], BONE_INDEX["thigh_twist_R"], BONE_INDEX["shin_R"], BONE_INDEX["foot_R"],
    ], dtype=np.int32)

    for sd, t_k, s_k, f_k, hi_i, ki_i, ai_i in (
        (0, "thigh_L", "shin_L", "foot_L", 0, 1, 2),
        (1, "thigh_R", "shin_R", "foot_R", 3, 4, 5),
    ):
        t_b, s_b, f_b = BONE_INDEX[t_k], BONE_INDEX[s_k], BONE_INDEX[f_k]
        H0 = rp.bone_heads[t_b].astype(np.float64)
        K0 = rp.bone_heads[s_b].astype(np.float64)
        A0 = rp.bone_heads[f_b].astype(np.float64)
        ax0 = K0 - H0
        L1 = max(1e-5, float(np.linalg.norm(ax0)))
        ax0 /= L1
        L2 = max(1e-5, float(np.linalg.norm(A0 - K0)))

        H = posed_pts[hi_i].astype(np.float64)
        K = posed_pts[ki_i].astype(np.float64)
        A = posed_pts[ai_i].astype(np.float64)
        t1 = K - H
        t1 /= max(1e-5, float(np.linalg.norm(t1)))
        t2 = A - K
        t2 /= max(1e-5, float(np.linalg.norm(t2)))

        hip_flex_fwd = max(0.0, math.atan2(float(np.dot(t1, pel_fwd)), float(np.dot(t1, pel_down))))
        theta_k = math.acos(float(np.clip(np.dot(t1, t2), -0.99, 1.0)))

        hv = np.cross(t1, t2)
        hn = float(np.linalg.norm(hv))
        knee_act = 0.0
        b_out = np.array([0.0, 0.0, 1.0], dtype=np.float64)
        n_bis = np.array([0.0, -1.0, 0.0], dtype=np.float64)
        h_ax = np.array([1.0, 0.0, 0.0], dtype=np.float64)
        if hn > 1e-4 and theta_k > 0.25:
            h_ax = hv / hn
            b_out = t1 - t2
            b_out /= max(1e-8, float(np.linalg.norm(b_out)))
            n_bis = t1 + t2
            n_bis /= max(1e-8, float(np.linalg.norm(n_bis)))
            knee_act = 1.0

        seat_act = 0.0
        o_ht = pel_down - float(np.dot(pel_down, t1)) * t1
        o_ht_n = float(np.linalg.norm(o_ht))
        if hip_flex_fwd > 0.14 and o_ht_n > 1e-4:
            o_ht /= o_ht_n
            seat_act = 1.0
        else:
            o_ht = np.array([0.0, -1.0, 0.0], dtype=np.float64)

        leg_frames[sd, 0] = H0
        leg_frames[sd, 1] = ax0
        leg_frames[sd, 2] = H
        leg_frames[sd, 3] = K
        leg_frames[sd, 4] = b_out
        leg_frames[sd, 5] = n_bis
        leg_frames[sd, 6] = h_ax
        leg_frames[sd, 7] = o_ht
        leg_frames[sd, 8] = (L1, L2, theta_k)
        leg_frames[sd, 9] = (hip_flex_fwd, knee_act, seat_act)
        leg_frames[sd, 10] = A

    s_verts = apply_leg_anatomy_numba(
        s_verts,
        v_rest_in,
        m_data.bone_ids,
        m_data.bone_weights,
        leg_frames,
        pel_down.astype(np.float32),
        pel_back.astype(np.float32),
        leg_bone_cfg,
        float(rp.torso_h),
        float(rp.leg_r),
        1 if bool(getattr(legs_data, "bare_mode", False)) else 0,
    )

    # Stage 4: Pose-gated knee/hip fairing & dihedral crease opener (strictly 0.0000u at Rest & on rigid shafts!)
    max_kn_th = max(float(leg_frames[0, 8, 2]), float(leg_frames[1, 8, 2]))
    max_hip_fl = max(float(leg_frames[0, 9, 0]), float(leg_frames[1, 9, 0]))
    # Phase 93: Fair ONLY the outer patella & lateral dimple flanks (`p_out > -0.05 * lr`),
    # NEVER smoothing or prying open the closed inner popliteal Y-fold contact seam!
    kn_outer_w = np.zeros(len(s_verts), dtype=np.float32)
    if (
        max_kn_th > 0.35
        and legs_data.nbr_offsets is not None
        and legs_data.nbr_indices is not None
    ):
        lr_k = max(1.0, float(rp.leg_r))
        kp_y_f = float(rp.bone_heads[BONE_INDEX["shin_L"], 1])
        kn_span = float(rp.uleg_len) * 0.22
        dy_k = np.abs(v_rest_in[:, 1] - kp_y_f)
        u_kn = np.clip(1.0 - dy_k / max(1e-4, kn_span), 0.0, 1.0)
        w_dy_k = u_kn * u_kn * (3.0 - 2.0 * u_kn)
        for sd_k in range(2):
            if leg_frames[sd_k, 9, 1] < 0.5 or float(leg_frames[sd_k, 8, 2]) <= 0.35:
                continue
            sx_k = -1.0 if sd_k == 0 else 1.0
            m_sd = (sx_k * v_rest_in[:, 0] > -lr_k * 0.25) & (w_dy_k > 1e-3)
            if not np.any(m_sd):
                continue
            idx_k = np.nonzero(m_sd)[0]
            K_sd = leg_frames[sd_k, 3].astype(np.float64)
            bo_sd = leg_frames[sd_k, 4].astype(np.float64)
            po_sd = (s_verts[idx_k].astype(np.float64) - K_sd[None, :]) @ bo_sd
            u_out_k = np.clip((po_sd + 0.08 * lr_k) / max(1e-4, 0.40 * lr_k), 0.0, 1.0)
            w_out_k = u_out_k * u_out_k * (3.0 - 2.0 * u_out_k)
            kn_outer_w[idx_k] = np.maximum(kn_outer_w[idx_k], (0.65 * w_dy_k[idx_k] * w_out_k).astype(np.float32))
        if float(kn_outer_w.max()) > 1e-3:
            s_verts = taubin_smooth_numba(
                s_verts, legs_data.nbr_offsets, legs_data.nbr_indices, kn_outer_w, 4, 0.36, -0.34,
            )

    if (
        max_hip_fl > 0.14
        and legs_data.nbr_offsets is not None
        and legs_data.nbr_indices is not None
        and legs_data.hip_smooth_weights is not None
    ):
        # Phase 98: Volume-preserving Taubin fairing + tangential (zero-shrinkage) anterior groin triangle equalization
        n_hip_sm = 10 if max_hip_fl > 0.55 else 4
        s_verts = taubin_smooth_numba(
            s_verts, legs_data.nbr_offsets, legs_data.nbr_indices,
            legs_data.hip_smooth_weights, n_hip_sm, 0.34, -0.354,
        )
        if max_hip_fl > 0.45:
            u_fg = min(1.0, (max_hip_fl - 0.45) / 0.55)
            w_fg_act = u_fg * u_fg * (3.0 - 2.0 * u_fg)
            lr_f = float(rp.leg_r)
            hy_f = float(rp.bone_heads[BONE_INDEX["thigh_L"], 1])
            y_lo_fg = hy_f - float(rp.uleg_len) * 0.34
            y_hi_fg = -float(rp.torso_h) * 0.40
            if y_hi_fg > y_lo_fg + 1.0:
                m_fg = (v_rest_in[:, 2] > lr_f * 0.25) & (v_rest_in[:, 1] > y_lo_fg) & (v_rest_in[:, 1] < y_hi_fg)
                if np.any(m_fg):
                    uz_fg = np.clip((v_rest_in[:, 2] - lr_f * 0.25) / max(1e-4, lr_f * 0.35), 0.0, 1.0)
                    uy_fg = np.clip((v_rest_in[:, 1] - y_lo_fg) / (y_hi_fg - y_lo_fg), 0.0, 1.0)
                    w_fg = np.where(m_fg, uz_fg * np.sin(math.pi * uy_fg) * w_fg_act, 0.0).astype(np.float32)
                    act_fg = np.nonzero(w_fg > 1e-3)[0].astype(np.int32)
                    if act_fg.size > 0:
                        # Tangential-only Laplacian relaxation: equalizes compressed groin triangles with ZERO inward crater!
                        n_fg_cur = compute_normals_numba(s_verts, m_data.sim_tris)
                        s_lap = _laplacian_smooth_sparse_numba(
                            s_verts, legs_data.nbr_offsets, legs_data.nbr_indices,
                            act_fg, w_fg, 6, 0.42,
                        )
                        dv = s_lap[act_fg] - s_verts[act_fg]
                        n_a = n_fg_cur[act_fg]
                        dn = np.sum(dv * n_a, axis=1, keepdims=True)
                        dv_tang = dv - np.minimum(0.0, dn) * n_a
                        s_verts = s_verts.copy()
                        s_verts[act_fg] = s_verts[act_fg] + dv_tang

    if dm_data is not None and len(dm_data.crease_edges) > 0 and max_kn_th > 0.35 and float(kn_outer_w.max()) > 1e-3:
        ce_k = dm_data.crease_edges
        out_ce_m = (kn_outer_w[ce_k[:, 0]] > 0.15) & (kn_outer_w[ce_k[:, 1]] > 0.15)
        if np.any(out_ce_m):
            s_verts = relax_sharp_joint_creases_numba(s_verts, ce_k[out_ce_m], 0.7660, 6, 0.30)

    # Stage 4a-flesh (Phase 107B): Lower-Body Volumetric Tetrahedral Flesh + Bilateral Thigh/Calf Self-Collision
    lvf = legs_data.volumetric_flesh
    if lvf is not None and (len(lvf.tet_tris) > 0 or len(lvf.sc_vidx) > 0):
        lvf_h, lvf_c0, lvf_c1 = evaluate_live_volumetric_flesh_anchors(
            lvf, posed_quats, rp, dq_r, dq_d,
        )
        s_verts = apply_volumetric_flesh_and_self_collision_numba(
            s_verts,
            lvf_h,
            posed_quats,
            lvf.tet_tris,
            lvf.tet_bone,
            lvf.tet_core_local,
            lvf.tet_rest_vol,
            lvf.tet_rest_area,
            lvf.tet_stiff,
            lvf.vert_inv_mass,
            lvf_c0,
            lvf_c1,
            lvf.cap_rad_a,
            lvf.cap_rad_b,
            lvf.sc_vidx,
            lvf.sc_cidx,
            lvf.sc_min_scale,
            lvf.sc_stiff,
            4,
            0.25,
        )

    # Stage 4a-bone (Phase 103A/106): Pelvic Iliac & Bilateral Patella Bone-Collider Sliding + XPBD + Strain Limiter
    lbc = legs_data.bone_colliders
    if lbc is not None and len(lbc.pair_vidx) > 0:
        lbc_n = compute_normals_numba(s_verts, m_data.sim_tris)
        lbc_c, lbc_ax = evaluate_live_bone_colliders(
            lbc, None, posed_quats, rp, dq_r=dq_r, dq_d=dq_d,
        )
        s_verts = apply_bone_collider_sliding_and_xpbd_skin_numba(
            s_verts,
            lbc_n,
            lbc_c,
            lbc_ax,
            lbc.col_radii,
            lbc.pair_vidx,
            lbc.pair_cidx,
            lbc.pair_min_rho,
            lbc.pair_stiff,
            lbc.xpbd_active_idx,
            lbc.xpbd_inv_mass,
            lbc.xpbd_edge_u,
            lbc.xpbd_edge_v,
            lbc.xpbd_rest_len,
            3,
            0.08,
        )

    # Stage 4b (Phase 89): Hip/Glute Tangent-Plane Fascia Skin Slide (0.0 on shoes & rigid shafts, 0.0000u at Rest!)
    lt_data = legs_data.tissue_data
    if (
        lt_data is None
        and legs_data.nbr_offsets is not None
        and legs_data.nbr_indices is not None
    ):
        lt_data = precompute_legs_tissue_data(
            v_rest_in, m_data.bone_ids, m_data.bone_weights,
            legs_data.nbr_offsets, legs_data.nbr_indices, rp,
        )
        legs_data.tissue_data = lt_data

    if (
        lt_data is not None
        and len(lt_data.fascia_active_idx) > 0
        and len(lt_data.fascia_rest_edge_len) > 0
        and legs_data.nbr_offsets is not None
        and legs_data.nbr_indices is not None
    ):
        pre_ln = compute_normals_numba(s_verts, m_data.sim_tris)
        n_fascia_it = 5 if max_hip_fl > 0.45 else 2
        s_verts = apply_fascia_skin_slide_numba(
            s_verts,
            pre_ln,
            legs_data.nbr_offsets,
            legs_data.nbr_indices,
            lt_data.fascia_rest_edge_len,
            lt_data.fascia_active_idx,
            lt_data.fascia_mobility,
            n_fascia_it,
            0.26 if max_hip_fl > 0.45 else 0.22,
        )

    # Stage 4c (Phase 89): Critically-Damped Gluteal/Thigh Soft-Tissue Dynamics (active ONLY when dt > 0.0!)
    if (
        dt > 1e-6
        and tissue_state is not None
        and lt_data is not None
        and len(lt_data.soft_active_idx) > 0
    ):
        n_lv = len(s_verts)
        if (
            tissue_state.prev_kin_verts is None
            or tissue_state.prev_kin_verts.shape != s_verts.shape
            or tissue_state.disp is None
            or tissue_state.vel is None
        ):
            tissue_state.prev_kin_verts = s_verts.copy()
            tissue_state.disp = np.zeros((n_lv, 3), dtype=np.float32)
            tissue_state.vel = np.zeros((n_lv, 3), dtype=np.float32)
        else:
            kin_lsnap = s_verts.copy()
            dyn_ln = compute_normals_numba(s_verts, m_data.sim_tris)
            s_verts = step_soft_tissue_dynamics_numba(
                s_verts,
                dyn_ln,
                tissue_state.prev_kin_verts,
                tissue_state.disp,
                tissue_state.vel,
                lt_data.soft_active_idx,
                lt_data.soft_tissue_mass,
                float(dt),
                float(float(rp.leg_r) * 0.11),
                4.0,
                0.74,
                0.30,
            )
            tissue_state.prev_kin_verts = kin_lsnap

    # Phase 100: Exact C2 Catmull-Clark Limit Surface projection at L1 (exact 0.000u identity at Rest!)
    if legs_data.osd_indptr is not None and legs_data.osd_cage is None:
        s_verts = apply_csr_stencil_numba(
            legs_data.osd_indptr, legs_data.osd_indices, legs_data.osd_data, s_verts,
        )

    s_norms = compute_normals_numba(s_verts, m_data.sim_tris)
    ren_idx = m_data.render_sim_idx
    return s_verts[ren_idx], s_norms[ren_idx]

def append_welded_bare_legs_and_feet_l0(
    builder: _QuadCageBuilder,
    waist_ring_16: Sequence[int],
    rest: SkeletonRestPose,
    config: Any,
    hw_jeans: float,
    z_jeans_f: float,
    z_jeans_b: float,
    td_base: float,
    uv_fn: Any,
    profile_spline: Optional[AnatomicalProfileSpline] = None,
) -> float:
    """
    Phase 99: Welds an all-quad bare anatomical pelvis, bilateral rounded glutes, crotch saddle,
    12-gon legs, and sculpted bare feet directly onto `body.py`'s bottom 16-gon torso ring (`waist_ring_16`).

    Topology: 16-gon waist -> (exact 2->4 front/back split) -> 20-gon pelvis -> 20-gon gluteal peak
    -> 8-quad perineal saddle -> L/R 12-gon thighs/knees/calves/ankles -> sculpted bare feet + 5-quad sole cap.
    Zero boundary edges, zero non-manifold edges, 100% consistent outward CCW normals!
    Returns exact `sole_y` world floor height.
    """
    th = float(rest.torso_h)
    lr = float(rest.leg_r)
    ul = float(rest.uleg_len)
    ll = float(rest.lleg_len)
    is_child = getattr(config, "character_id", "") == "child" or getattr(config, "body_type", BodyType.AVERAGE) == BodyType.CHILD
    is_fem = (resolve_body_sex(config) == "female") and (not is_child)
    pel_b = BONE_INDEX["pelvis"]
    tl_b, twl_b, sl_b, fl_b, toel_b = BONE_INDEX["thigh_L"], BONE_INDEX["thigh_twist_L"], BONE_INDEX["shin_L"], BONE_INDEX["foot_L"], BONE_INDEX["toe_L"]
    tr_b, twr_b, sr_b, fr_b, toer_b = BONE_INDEX["thigh_R"], BONE_INDEX["thigh_twist_R"], BONE_INDEX["shin_R"], BONE_INDEX["foot_R"], BONE_INDEX["toe_R"]

    # Phase 135: Closer anatomical female femoral spacing relative to fuller outer hip curve
    # (eliminates the wide parallel 'inverted-U' mannequin thigh gap while amplifying outer hip curvature!)
    hip_x = hw_jeans * (0.502 if is_child else (0.440 if is_fem else 0.495))
    hip_y = -th * 0.44
    ap_y_root = hip_y - ul - ll
    leg_h_root = max(lr * 4.0, ul + ll)
    ankle_h_root, toe_z_root, ball_z_root, heel_z_root = compute_foot_dimensions(
        lr, leg_h_root, is_dress=False, is_female=is_fem,
    )
    sole_y = ap_y_root - ankle_h_root
    rest.bone_heads[BONE_INDEX["root"]] = np.array([0.0, sole_y, 0.0], dtype=np.float32)
    rest.bone_dirs[BONE_INDEX["root"]] = np.array([0.0, 1.0, 0.0], dtype=np.float32)
    for is_l, t_k, tw_k, s_k, f_k, toe_k in (
        (True, "thigh_L", "thigh_twist_L", "shin_L", "foot_L", "toe_L"),
        (False, "thigh_R", "thigh_twist_R", "shin_R", "foot_R", "toe_R"),
    ):
        sx = -1.0 if is_l else 1.0
        hp = np.array([sx * hip_x, hip_y, 0.0], dtype=np.float32)
        kp = hp + np.array([0.0, -ul, 0.0], dtype=np.float32)
        ap = kp + np.array([0.0, -ll, 0.0], dtype=np.float32)
        rest.bone_heads[BONE_INDEX[t_k]] = hp
        rest.bone_dirs[BONE_INDEX[t_k]] = np.array([0.0, -1.0, 0.0], dtype=np.float32)
        rest.bone_heads[BONE_INDEX[tw_k]] = 0.5 * (hp + kp)
        rest.bone_dirs[BONE_INDEX[tw_k]] = np.array([0.0, -1.0, 0.0], dtype=np.float32)
        rest.bone_heads[BONE_INDEX[s_k]] = kp
        rest.bone_dirs[BONE_INDEX[s_k]] = np.array([0.0, -1.0, 0.0], dtype=np.float32)
        rest.bone_heads[BONE_INDEX[f_k]] = ap
        rest.bone_dirs[BONE_INDEX[f_k]] = np.array([0.0, 0.0, 1.0], dtype=np.float32)
        rest.bone_heads[BONE_INDEX[toe_k]] = np.array([sx * hip_x, sole_y + lr * 0.16, ball_z_root], dtype=np.float32)
        rest.bone_dirs[BONE_INDEX[toe_k]] = np.array([0.0, 0.0, 1.0], dtype=np.float32)
    sync_auxiliary_rest_bones(rest)

    pel_z_shift = -td_base * 0.020
    cc_c = 1.028
    # Phase 104: Exact waist-to-pelvis cross-section parity (`exp_p = 2.14` matching `body.py:_torso_ring_16_coords`)
    # + 3-ring D-shaped studio gluteus maximus dome + curved U-shaped perineal arch!
    inv_p_pel = 2.0 / 2.14
    x_hip = hw_jeans * (1.062 if is_fem else 1.010)
    x_mid = max(x_hip * (0.072 if is_fem else 0.095), min(hip_x * (0.19 if is_fem else 0.24), x_hip * (0.095 if is_fem else 0.14)))
    zf_hip = z_jeans_f * 0.968
    zb_hip = z_jeans_b * 1.018

    def _add_pel20(
        y_v: float, rx_o: float, rzf_v: float, rzb_v: float, xm: float, z_sh: float,
        glute_amp: float, cleft_amp: float, t_mix: float, ing_slant: float = 0.0,
        pubic_tuck: float = 0.0,
    ) -> List[int]:
        def _back_relief(c_val: float, s_abs: float) -> float:
            return eval_posterior_glute_relief(c_val, s_abs, rzb_v, glute_amp, cleft_amp)

        def _flow_dy(c_val: float, s_abs: float) -> float:
            if ing_slant <= 1e-6:
                return 0.0
            if c_val >= 0.0:
                return ing_slant * (1.10 * s_abs - 0.48) * (c_val ** 1.10)
            lobe_w = math.exp(-(((s_abs - 0.54) / 0.36) ** 2))
            return ing_slant * (0.38 * (s_abs ** 1.35) - 0.30 * lobe_w) * ((-c_val) ** 1.10)

        coords: List[Tuple[float, float, float]] = [(0.0, 0.0, 0.0)] * 20
        weights: List[Dict[int, float]] = [{}] * 20
        s_mid = min(0.35, xm / max(1e-4, rx_o))
        coords[0] = (0.0, y_v - th * 0.008 + _flow_dy(1.0, 0.0), rzf_v * (0.96 - pubic_tuck) + z_sh)
        weights[0] = {pel_b: 1.0}
        coords[1] = (xm, y_v + _flow_dy(0.98, s_mid), rzf_v * (0.985 - 0.85 * pubic_tuck) + z_sh)
        weights[1] = {pel_b: 1.0 - t_mix * 0.5, tr_b: t_mix * 0.5} if t_mix > 1e-4 else {pel_b: 1.0}
        coords[19] = (-xm, y_v + _flow_dy(0.98, s_mid), rzf_v * (0.985 - 0.85 * pubic_tuck) + z_sh)
        weights[19] = {pel_b: 1.0 - t_mix * 0.5, tl_b: t_mix * 0.5} if t_mix > 1e-4 else {pel_b: 1.0}
        coords[10] = (0.0, y_v + _flow_dy(-1.0, 0.0), -rzb_v * (1.0 - cleft_amp * 0.80) + z_sh)
        weights[10] = {pel_b: 1.0}
        coords[9] = (xm, y_v + _flow_dy(-0.98, s_mid), -rzb_v * (1.0 + glute_amp * 0.10) + z_sh)
        weights[9] = {pel_b: 1.0 - t_mix * 0.5, tr_b: t_mix * 0.5} if t_mix > 1e-4 else {pel_b: 1.0}
        coords[11] = (-xm, y_v + _flow_dy(-0.98, s_mid), -rzb_v * (1.0 + glute_amp * 0.10) + z_sh)
        weights[11] = {pel_b: 1.0 - t_mix * 0.5, tl_b: t_mix * 0.5} if t_mix > 1e-4 else {pel_b: 1.0}
        for k_r0, k_p, side_b in (
            (1, 2, tr_b), (2, 3, tr_b), (3, 4, tr_b), (4, 5, tr_b), (5, 6, tr_b), (6, 7, tr_b), (7, 8, tr_b),
            (9, 12, tl_b), (10, 13, tl_b), (11, 14, tl_b), (12, 15, tl_b), (13, 16, tl_b), (14, 17, tl_b), (15, 18, tl_b),
        ):
            phi = k_r0 * (2.0 * math.pi / 16.0)
            s_p, c_p = math.sin(phi), math.cos(phi)
            px = rx_o * math.copysign(abs(s_p) ** inv_p_pel, s_p)
            dz_g = _back_relief(c_p, abs(s_p))
            pz = (rzf_v if c_p >= 0.0 else rzb_v) * math.copysign(abs(c_p) ** inv_p_pel, c_p) + dz_g + z_sh
            coords[k_p] = (px, y_v + _flow_dy(c_p, abs(s_p)), pz)
            weights[k_p] = {pel_b: 1.0 - t_mix, side_b: t_mix} if t_mix > 1e-4 else {pel_b: 1.0}
        return [builder.add_vert(pt, wm, tether=0.84, ao=1.0) for pt, wm in zip(coords, weights)]

    def _add_q(a: int, b: int, c: int, d: int, is_front: bool) -> None:
        zn = "bare_leg_front" if is_front else "bare_leg_back"
        builder.add_quad(a, b, c, d, zone=zn, uvs=[uv_fn(v) for v in (a, b, c, d)], is_skin=True)

    # Phase 105: Evaluate all 3 pelvis/glute 20-gon rings from the unified C2 PCHIP `profile_spline`
    # when provided, guaranteeing exact C2 continuity across `waist_ring_16` -> `r_pel_hi` -> `r_gl_mid` -> `r_gl`!
    r0 = list(waist_ring_16)
    if profile_spline is not None:
        s_hi = profile_spline.eval_at_y(-th * 0.480)
        s_mid = profile_spline.eval_at_y(-th * 0.518)
        s_lo = profile_spline.eval_at_y(-th * 0.556)
        r_pel_hi = _add_pel20(s_hi.y, s_hi.rx, s_hi.z_front, s_hi.z_back, x_mid, s_hi.z_shift, glute_amp=s_hi.glute_amp, cleft_amp=s_hi.cleft_amp, t_mix=0.04, ing_slant=th * 0.008)
        r_gl_mid_args = (s_mid.y, s_mid.rx, s_mid.z_front, s_mid.z_back, x_mid * 0.96, s_mid.z_shift, s_mid.glute_amp, s_mid.cleft_amp, 0.12, th * 0.015)
        r_gl_lo_args = (s_lo.y, s_lo.rx, s_lo.z_front, s_lo.z_back, x_mid * 0.92, s_lo.z_shift, s_lo.glute_amp, s_lo.cleft_amp, 0.24, th * 0.018, 0.095)
    else:
        r_pel_hi = _add_pel20(-th * 0.478, x_hip * 0.992, zf_hip * 0.995, zb_hip * 1.008, x_mid, pel_z_shift, glute_amp=0.044, cleft_amp=0.038, t_mix=0.04, ing_slant=th * 0.008)
        r_gl_mid_args = (-th * 0.518, x_hip * 1.012, zf_hip * 0.980, zb_hip * 1.048, x_mid * 0.96, pel_z_shift, 0.072, 0.068, 0.12, th * 0.015)
        r_gl_lo_args = (-th * 0.556, x_hip * 1.012, zf_hip * 0.895, zb_hip * 1.036, x_mid * 0.92, pel_z_shift, 0.066, 0.076, 0.24, th * 0.018)
    _add_q(r_pel_hi[18], r_pel_hi[19], r0[0], r0[15], True)
    # Phase 151 Pass A: Align anterior & posterior midline dart diagonals sagittally (`0<->r0[0]`, `10<->r0[8]`)
    # -> eliminates the `dot=-10.46` gluteal cleft L0 bowtie while preserving exact topology & outward winding!
    _add_q(r_pel_hi[0], r_pel_hi[1], r0[0], r_pel_hi[19], True)
    _add_q(r_pel_hi[1], r_pel_hi[2], r0[1], r0[0], True)
    for k in range(6):
        _add_q(r_pel_hi[2 + k], r_pel_hi[3 + k], r0[2 + k], r0[1 + k], k < 2)
    _add_q(r_pel_hi[8], r_pel_hi[9], r0[8], r0[7], False)
    _add_q(r_pel_hi[10], r_pel_hi[11], r0[8], r_pel_hi[9], False)
    _add_q(r_pel_hi[11], r_pel_hi[12], r0[9], r0[8], False)
    for k in range(6):
        _add_q(r_pel_hi[12 + k], r_pel_hi[13 + k], r0[10 + k], r0[9 + k], k >= 4)

    # Ring 2 (broad rounded upper-mid gluteus maximus dome)
    r_gl_mid = _add_pel20(*r_gl_mid_args)
    for i in range(20):
        j = (i + 1) % 20
        is_f = i in (16, 17, 18, 19, 0, 1, 2, 3)
        _add_q(r_gl_mid[i], r_gl_mid[j], r_pel_hi[j], r_pel_hi[i], is_f)

    # Ring 3 (full rounded lower glute cheek / pubic arch — smooth D-shaped buttock arc!)
    r_gl = _add_pel20(*r_gl_lo_args)
    for i in range(20):
        j = (i + 1) % 20
        is_f = i in (16, 17, 18, 19, 0, 1, 2, 3)
        _add_q(r_gl[i], r_gl[j], r_gl_mid[j], r_gl_mid[i], is_f)

    # Phase 104 / 135: Smooth monotonic perineal bridge (sleeker, closer medial thigh arch on female builds)
    xs_sad = x_mid * (0.44 if is_fem else 0.54)
    saddle_rows: List[Tuple[int, int, int]] = [(r_gl[19], r_gl[0], r_gl[1])]
    for z_s, y_s, t_leg in (
        (zf_hip * 0.66 + pel_z_shift, -th * 0.579, 0.22),
        (pel_z_shift,                 -th * 0.591, 0.20),
        (-zb_hip * 0.58 + pel_z_shift,-th * 0.578, 0.22),
    ):
        vl = builder.add_vert((-xs_sad, y_s, z_s), {pel_b: 1.0 - t_leg, tl_b: t_leg}, tether=0.72, ao=1.0)
        vc = builder.add_vert((0.0, y_s + th * 0.004, z_s), {pel_b: 1.0}, tether=0.78, ao=1.0)
        vr = builder.add_vert((xs_sad, y_s, z_s), {pel_b: 1.0 - t_leg, tr_b: t_leg}, tether=0.72, ao=1.0)
        saddle_rows.append((vl, vc, vr))
    saddle_rows.append((r_gl[11], r_gl[10], r_gl[9]))
    for k in range(4):
        for c in range(2):
            _add_q(saddle_rows[k][c], saddle_rows[k + 1][c], saddle_rows[k + 1][c + 1], saddle_rows[k][c + 1], k < 2)

    portal_r = [r_gl[1], r_gl[2], r_gl[3], r_gl[4], r_gl[5], r_gl[6], r_gl[7], r_gl[8], r_gl[9], saddle_rows[3][2], saddle_rows[2][2], saddle_rows[1][2]]
    portal_l = [saddle_rows[1][0], saddle_rows[2][0], saddle_rows[3][0], r_gl[11], r_gl[12], r_gl[13], r_gl[14], r_gl[15], r_gl[16], r_gl[17], r_gl[18], r_gl[19]]

    for is_left, portal, t_b, tw_b, s_b, f_b, toe_b in (
        (False, portal_r, tr_b, twr_b, sr_b, fr_b, toer_b),
        (True,  portal_l, tl_b, twl_b, sl_b, fl_b, toel_b),
    ):
        hp = rest.bone_heads[t_b].astype(np.float64)
        kp_y = float(hp[1]) - ul
        ap_y = kp_y - ll
        m_lat = -1.0 if is_left else 1.0
        hip_abs = abs(float(hp[0]))
        p_outer_x = max(abs(float(builder.verts[v][0])) for v in portal)
        rx_lat_hip = max(hip_abs * 0.85, p_outer_x - hip_abs)
        r_leg_ref = 0.5 * (rx_lat_hip + hip_abs)
        gap_half_top = max(r_leg_ref * (0.026 if is_fem else 0.055), hip_abs * (0.030 if is_fem else 0.060))
        max_med_safe = max(hip_abs * 0.45, (hip_abs - gap_half_top) / cc_c)
        zf_base = zf_hip * 0.96
        zb_base = zb_hip * 0.92

        uni_12: List[Tuple[float, float]] = [
            (math.sin(2.0 * math.pi * k / 12.0), math.cos(2.0 * math.pi * k / 12.0))
            for k in range(12)
        ]
        p_angs: List[Tuple[float, float]] = []
        for vid in portal:
            vx, _, vz = builder.verts[vid]
            dx = vx - float(hp[0])
            dn = max(1e-6, math.hypot(dx, vz))
            p_angs.append((dx / dn, vz / dn))

        best_sh = min(range(12), key=lambda k: -(p_angs[k][1]))
        uni_rot = uni_12[-best_sh:] + uni_12[:-best_sh]

        def _leg_angs(blend_u: float) -> List[Tuple[float, float]]:
            if blend_u >= 0.999:
                return uni_rot
            out_a: List[Tuple[float, float]] = []
            for (px_u, pz_u), (ux_u, uz_u) in zip(p_angs, uni_rot):
                th_p = math.atan2(px_u, pz_u)
                th_u = math.atan2(ux_u, uz_u)
                d_th = ((th_u - th_p + math.pi) % (2.0 * math.pi)) - math.pi
                th_m = th_p + blend_u * d_th
                out_a.append((math.sin(th_m), math.cos(th_m)))
            return out_a

        # Phase 104: Sub-gluteal & inner-thigh adductor collar ring (`-0.594*th`) eases the glute-to-hamstring
        # & crotch-to-thigh curve smoothly without any 4.4u cliff drop!
        # Ensure sub-gluteal inner thigh sits strictly outward of `xs_sad` so crotch curves smoothly down & out!
        rx_med_sub = min(max_med_safe * (0.96 if is_fem else 0.90), max(hip_abs * (0.64 if is_fem else 0.55), hip_abs - xs_sad - lr * (0.04 if is_fem else 0.07)))
        if profile_spline is not None:
            s_sub = profile_spline.eval_at_y(-th * 0.614)
            s_gt = profile_spline.eval_at_y(min(-th * 0.660, hp[1] - ul * 0.26))
            zf_sub, zb_sub = s_sub.z_front * 0.97, s_sub.z_back * 0.98
            zf_gt, zb_gt = s_gt.z_front * 0.98, s_gt.z_back * 0.99
        else:
            zf_sub, zb_sub = zf_base * 0.93, zb_base * 0.99
            zf_gt, zb_gt = zf_base * 0.93, zb_base * 0.92
        if is_fem:
            # Phase 135: Pixar Female Rhythmic Leg Proportions:
            #   - Soft medial adductor fullness (narrow natural upper-thigh teardrop gap, zero inverted-U!)
            #   - Lush outer hip/thigh sweep + subtle anterior quad curve -> sleek tapered knee (~0.56x)
            #   - Graceful asymmetric gastrocnemius calf flare (~0.66x) -> ultra-slender ankle neck (~0.32x)
            leg_stations = [
                (-th * 0.614,                        rx_lat_hip * 0.995, rx_med_sub,                                    zf_sub,         zb_sub,         -lr * 0.01, {t_b: 0.20, tw_b: 0.46, pel_b: 0.34}, "sub_glute"),
                (min(-th * 0.660, hp[1] - ul * 0.26),rx_lat_hip * 0.955, min(max_med_safe * 0.95, rx_lat_hip * 0.86),   zf_gt * 1.02,   zb_gt,          lr * 0.02,  {t_b: 0.32, tw_b: 0.56, pel_b: 0.12}, "glute_tuck"),
                (hp[1] - ul * 0.44,                  rx_lat_hip * 0.845, min(max_med_safe * 0.86, rx_lat_hip * 0.740),  zf_base * 0.97, zb_base * 0.86, lr * 0.07,  {t_b: 0.68, tw_b: 0.32}, ""),
                (hp[1] - ul * 0.72,                  rx_lat_hip * 0.695, min(max_med_safe * 0.74, rx_lat_hip * 0.635),  zf_base * 0.81, zb_base * 0.71, lr * 0.04,  {t_b: 0.92, tw_b: 0.08}, "dist_thigh"),
                (kp_y + ul * 0.14,                   rx_lat_hip * 0.605, min(max_med_safe * 0.66, rx_lat_hip * 0.575),  zf_base * 0.73, zb_base * 0.65, lr * 0.025, {t_b: 0.84, s_b: 0.16}, ""),
                (kp_y + ul * 0.062,                  rx_lat_hip * 0.580, min(max_med_safe * 0.64, rx_lat_hip * 0.558),  zf_base * 0.71, zb_base * 0.63, lr * 0.02,  {t_b: 0.67, s_b: 0.33}, ""),
                (kp_y,                               rx_lat_hip * 0.570, min(max_med_safe * 0.63, rx_lat_hip * 0.548),  zf_base * 0.70, zb_base * 0.615,lr * 0.015, {t_b: 0.50, s_b: 0.50}, "knee"),
                (kp_y - ll * 0.065,                  rx_lat_hip * 0.562, min(max_med_safe * 0.62, rx_lat_hip * 0.540),  zf_base * 0.665,zb_base * 0.630,lr * 0.01,  {t_b: 0.33, s_b: 0.67}, ""),
                (kp_y - ll * 0.145,                  rx_lat_hip * 0.585, min(max_med_safe * 0.63, rx_lat_hip * 0.552),  zf_base * 0.640,zb_base * 0.670,0.0,        {t_b: 0.16, s_b: 0.84}, ""),
                (kp_y - ll * 0.27,                   rx_lat_hip * 0.675, min(max_med_safe * 0.68, rx_lat_hip * 0.610),  zf_base * 0.595,zb_base * 0.785,0.0,        {s_b: 1.00}, "calf_up"),
                (kp_y - ll * 0.42,                   rx_lat_hip * 0.585, min(max_med_safe * 0.69, rx_lat_hip * 0.645),  zf_base * 0.555,zb_base * 0.725,0.0,        {s_b: 1.00}, "calf_lo"),
                (kp_y - ll * 0.67,                   rx_lat_hip * 0.435, min(max_med_safe * 0.50, rx_lat_hip * 0.425),  zf_base * 0.480,zb_base * 0.500,0.0,        {s_b: 1.00}, "shin_low"),
                (kp_y - ll * 0.84,                   rx_lat_hip * 0.332, min(max_med_safe * 0.39, rx_lat_hip * 0.324),  zf_base * 0.388,zb_base * 0.408,0.0,        {s_b: 0.94, f_b: 0.06}, "ankle_waist"),
                (ap_y + lr * 0.14,                   rx_lat_hip * 0.326, min(max_med_safe * 0.38, rx_lat_hip * 0.318),  zf_base * 0.394,zb_base * 0.412,0.0,        {s_b: 0.82, f_b: 0.18}, "ankle_neck"),
            ]
        else:
            # Phase 114: Studio-Grade Rhythmic Leg Proportions:
            leg_stations = [
                (-th * 0.614,                        rx_lat_hip * 0.985, rx_med_sub,                           zf_sub, zb_sub, -lr * 0.02, {t_b: 0.20, tw_b: 0.46, pel_b: 0.34}, "sub_glute"),
                (min(-th * 0.660, hp[1] - ul * 0.26),rx_lat_hip * 0.955, min(max_med_safe * 0.92, rx_lat_hip * 0.88), zf_gt,  zb_gt,  0.0,        {t_b: 0.32, tw_b: 0.56, pel_b: 0.12}, "glute_tuck"),
                (hp[1] - ul * 0.44,                  rx_lat_hip * 0.885, min(max_med_safe * 0.86, rx_lat_hip * 0.820), zf_base * 0.92, zb_base * 0.86, lr * 0.05, {t_b: 0.68, tw_b: 0.32}, ""),
                (hp[1] - ul * 0.72,                  rx_lat_hip * 0.775, min(max_med_safe * 0.77, rx_lat_hip * 0.730), zf_base * 0.80, zb_base * 0.73, lr * 0.03, {t_b: 0.92, tw_b: 0.08}, "dist_thigh"),
                (kp_y + ul * 0.14,                   rx_lat_hip * 0.695, min(max_med_safe * 0.71, rx_lat_hip * 0.670), zf_base * 0.74, zb_base * 0.68, lr * 0.02, {t_b: 0.84, s_b: 0.16}, ""),
                (kp_y + ul * 0.062,                  rx_lat_hip * 0.675, min(max_med_safe * 0.69, rx_lat_hip * 0.655), zf_base * 0.73, zb_base * 0.66, lr * 0.02, {t_b: 0.67, s_b: 0.33}, ""),
                (kp_y,                               rx_lat_hip * 0.665, min(max_med_safe * 0.68, rx_lat_hip * 0.645), zf_base * 0.725, zb_base * 0.645, lr * 0.015, {t_b: 0.50, s_b: 0.50}, "knee"),
                (kp_y - ll * 0.065,                  rx_lat_hip * 0.655, min(max_med_safe * 0.67, rx_lat_hip * 0.635), zf_base * 0.695, zb_base * 0.655, lr * 0.01,  {t_b: 0.33, s_b: 0.67}, ""),
                (kp_y - ll * 0.145,                  rx_lat_hip * 0.670, min(max_med_safe * 0.67, rx_lat_hip * 0.640), zf_base * 0.670, zb_base * 0.675, 0.0,        {t_b: 0.16, s_b: 0.84}, ""),
                (kp_y - ll * 0.27,                   rx_lat_hip * 0.750, min(max_med_safe * 0.72, rx_lat_hip * 0.685), zf_base * 0.630, zb_base * 0.755, 0.0,        {s_b: 1.00}, "calf_up"),
                (kp_y - ll * 0.42,                   rx_lat_hip * 0.665, min(max_med_safe * 0.73, rx_lat_hip * 0.715), zf_base * 0.590, zb_base * 0.705, 0.0,        {s_b: 1.00}, "calf_lo"),
                (kp_y - ll * 0.67,                   rx_lat_hip * 0.515, min(max_med_safe * 0.56, rx_lat_hip * 0.505), zf_base * 0.520, zb_base * 0.525, 0.0,        {s_b: 1.00}, "shin_low"),
                (kp_y - ll * 0.84,                   rx_lat_hip * 0.392, min(max_med_safe * 0.44, rx_lat_hip * 0.382), zf_base * 0.415, zb_base * 0.432, 0.0,        {s_b: 0.94, f_b: 0.06}, "ankle_waist"),
                (ap_y + lr * 0.14,                   rx_lat_hip * 0.384, min(max_med_safe * 0.43, rx_lat_hip * 0.376), zf_base * 0.422, zb_base * 0.435, 0.0,        {s_b: 0.82, f_b: 0.18}, "ankle_neck"),
            ]
        # Phase 103B/104: Asymmetric Knee Fan Loops (stations 4, 5 proximal & 7, 8 distal around `kp_y` at idx 6)
        _kn_fan_map_b = {
            4: +min(lr * 0.14, ul * 0.062 * 0.30),
            5: +min(lr * 0.20, ul * 0.062 * 0.34),
            7: -min(lr * 0.20, ll * 0.065 * 0.34),
            8: -min(lr * 0.14, ll * 0.065 * 0.30),
        }
        prev_r = list(portal)
        ang_blends = (0.24, 0.58, 0.88, 1.0)
        for st_i, (y_v, rx_l, rx_m, rz_f, rz_b, z_off, w_mix, tag) in enumerate(leg_stations):
            st_a = _leg_angs(ang_blends[st_i] if st_i < len(ang_blends) else 1.0)
            kn_fan_b = _kn_fan_map_b.get(st_i, 0.0)
            ring: List[int] = []
            for ux, uz in st_a:
                lat_ux = ux * m_lat
                t_lat = 0.5 * (1.0 + math.sin(0.5 * math.pi * max(-1.0, min(1.0, lat_ux))))
                rx_eff = rx_m + (rx_l - rx_m) * t_lat
                rz_eff = rz_f if uz >= 0.0 else rz_b
                dz_loc = 0.0
                dy_loc = kn_fan_b * uz
                if tag == "sub_glute":
                    # Smooth diagonal inguinal flow + gentle rounded sub-gluteal under-curve
                    dy_loc += th * 0.014 * lat_ux * max(0.0, uz)
                    if uz < -0.15:
                        dz_loc -= lr * 0.065 * (((-uz - 0.15) / 0.85) ** 1.25)
                elif tag == "glute_tuck":
                    dy_loc += th * 0.008 * lat_ux * max(0.0, uz)
                    if uz < -0.25:
                        dz_loc += lr * 0.025 * (((-uz - 0.25) / 0.75) ** 1.4)
                elif tag == "dist_thigh":
                    # Subtle vastus medialis teardrop fullness just above inner knee
                    if lat_ux < -0.20 and uz > 0.10:
                        dz_loc += lr * 0.026 * max(0.0, -lat_ux) * uz
                elif tag == "knee":
                    if uz > 0.45:
                        dz_loc += lr * 0.062 * (((uz - 0.45) / 0.55) ** 1.4)
                    elif uz < -0.35:
                        dz_loc += lr * 0.046 * (((-uz - 0.35) / 0.65) ** 1.4)
                elif tag == "calf_up":
                    if uz < -0.20:
                        dz_loc -= lr * 0.032 * (((-uz - 0.20) / 0.80) ** 1.25)
                    elif uz > 0.65:
                        # Subtle anterior tibial crest ridge
                        dz_loc += lr * 0.024 * (((uz - 0.65) / 0.35) ** 1.3)
                elif tag == "calf_lo":
                    if uz < -0.25:
                        dz_loc -= lr * 0.026 * (((-uz - 0.25) / 0.75) ** 1.25)
                    elif uz > 0.65:
                        dz_loc += lr * 0.022 * (((uz - 0.65) / 0.35) ** 1.3)
                elif tag in ("shin_low", "ankle_waist", "ankle_neck"):
                    # Phase 114: Tapered anterior shin crest + crisp posterior Achilles tendon cord & retromalleolar hollows!
                    a_str = 0.45 if tag == "shin_low" else (0.95 if tag == "ankle_waist" else 1.00)
                    if uz < -0.78:
                        dz_loc -= lr * 0.052 * a_str * (((-uz - 0.78) / 0.22) ** 1.2)
                    elif uz < -0.22 and abs(ux) > 0.35:
                        # Concave lateral/medial Achilles hollows right in front of the tendon
                        w_hl = max(0.0, min(1.0, (abs(ux) - 0.35) / 0.55)) * max(0.0, min(1.0, (-uz - 0.22) / 0.55))
                        rx_eff *= (1.0 - 0.14 * a_str * w_hl)
                        dz_loc += lr * 0.022 * a_str * w_hl
                    elif uz > 0.72:
                        dz_loc += lr * 0.020 * a_str * (((uz - 0.72) / 0.28) ** 1.3)
                if (t_b in w_mix) and (s_b in w_mix) and len(w_mix) == 2:
                    w_s_out = float(w_mix[s_b])
                    u_in_z = max(0.0, min(1.0, (0.20 - uz) / 0.75))
                    t_in_z = u_in_z * u_in_z * (3.0 - 2.0 * u_in_z)
                    if w_s_out < 0.499:
                        w_s_in = 0.50 * (max(0.0, 1.0 - min(1.0, ((0.50 - w_s_out) / 0.50) * 1.22)) ** 1.15)
                    elif w_s_out > 0.501:
                        w_s_in = 1.0 - 0.50 * (max(0.0, 1.0 - min(1.0, ((w_s_out - 0.50) / 0.50) * 1.22)) ** 1.15)
                    else:
                        w_s_in = 0.50
                    w_se = (1.0 - t_in_z) * w_s_out + t_in_z * w_s_in
                    w_mv: Dict[int, float] = {}
                    if 1.0 - w_se > 1e-4:
                        w_mv[t_b] = 1.0 - w_se
                    if w_se > 1e-4:
                        w_mv[s_b] = w_se
                else:
                    w_mv = w_mix
                ring.append(builder.add_vert((float(hp[0]) + ux * rx_eff, y_v + dy_loc, uz * rz_eff + z_off + dz_loc), w_mv, tether=0.88, ao=1.0))
            for i in range(12):
                j = (i + 1) % 12
                is_f = (builder.verts[prev_r[i]][2] + builder.verts[ring[j]][2]) >= 0.0
                _add_q(ring[i], ring[j], prev_r[j], prev_r[i], is_f)
            prev_r = ring

        # Phase 110: Studio-Grade 5-Toe Welded Anatomical Bare Foot directly welded to the 12-gon shin!
        ank_rot = prev_r[best_sh:] + prev_r[:best_sh]
        ank_canon = [ank_rot[(-k) % 12] for k in range(12)] if is_left else ank_rot
        _append_studio_5toe_bare_foot(
            builder, ank_canon,
            is_left=is_left, hx=float(hp[0]), sole_y=sole_y, ap_y=ap_y, lr=lr,
            toe_z=toe_z_root, ball_z=ball_z_root, heel_z=heel_z_root,
            s_b=s_b, f_b=f_b, toe_b=toe_b,
            uv_fn=uv_fn, zone_front="bare_leg_front", zone_back="bare_leg_back",
            is_female=is_fem,
        )

    return float(sole_y)


__all__ = [
    "ConnectedLegsData",
    "UV_LEGS_PANTS_B",
    "UV_LEGS_PANTS_F",
    "UV_LEGS_SHOE",
    "UV_LEGS_SOLE",
    "append_welded_bare_legs_and_feet_l0",
    "apply_lower_body_helper_weights",
    "build_connected_legs",
    "deform_connected_legs",
    "draw_legs_3d_atlas",
]
