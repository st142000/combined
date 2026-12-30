"""
Standalone ModernGL Studio Renderer for `Character3D` (`studio_renderer.py`).

Pure 3D hardware-accelerated renderer decoupled from legacy 2D `PuppetCharacter`
and `engine.characters.two_d`:
  - `make_character_studio_camera`: automatic perspective or orthographic framing
    (`full_body`, `head_closeup`, `three_quarter`, `side_profile`) tracking live
    deformed 3D bounds & head pose across arbitrary locomotion, turns, and sitting.
  - `make_character_studio_lights`: balanced 3-point studio beauty-dish lighting.
  - `Character3DRenderer`: builds and caches all 11+ studio PBR `GL3DMesh` layers
    (bare body skin, layered garment cloth, connected trousers/shoes, welded head
    skin + normal/roughness maps, ears, glossy clearcoat eyeballs with live dynamic
    lid-shadow colors, matte keratin eyelashes, wet caruncle/meniscus, alpha-feathered
    brows, 3D teeth/oral interior, and Kajiya-Kay 3D hair), updates them in one pass
    via `sync_meshes()`, and renders to any `Surface` via `render_to_surface()`.
"""

import math
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import skia

from engine.core.surface import Surface
from engine.geometry.three_d import (
    GL3DCamera,
    GL3DLight,
    GL3DMaterial,
    GL3DMesh,
    get_shared_gl3d_renderer,
)
from engine.geometry.three_d.gl_buffers import shared_gl_context

from .._opts import rgb_luminance
from ..types import ShirtStyle
from .garment import compute_body_occlusion_tri_mask
from .cor_skinning import compute_joint_crease_contact_ao_numba
from .cloth_solver import (
    compute_garment_dynamic_ao_numba,
    compute_hem_cast_shadow_on_legs_numba,
)
from .facial import compute_mouth_interior_colors, resolve_facial_state_3d
from .hair import (
    _HAIR_ATLAS_SIZE,
    _HAIR_NORM_SIZE,
    build_hair_3d_normal_map,
    build_hair_3d_strand_data_map,
    draw_hair_3d_atlas,
)
from .head import (
    _BROW_ATLAS_H,
    _BROW_ATLAS_W,
    _LASH_ATLAS_H,
    _LASH_ATLAS_W,
    _EYE_ATLAS_SIZE,
    _HEAD_ATLAS_SIZE,
    _HEAD_NORM_SIZE,
    _HEAD_ROUGH_SIZE,
    build_head_3d_normal_map,
    build_head_3d_roughness_map,
    draw_eyeball_3d_atlas,
    draw_eyelash_3d_atlas,
    draw_eyebrow_3d_atlas,
    draw_head_3d_atlas,
)
from .legs import _LEGS_ATLAS_SIZE, draw_legs_3d_atlas
from .manifold import BONE_INDEX
from .pose import quat_rotate_vec
from .renderer import bake_character_3d_atlases, build_body_3d_normal_map, build_body_3d_roughness_map
from .skinning import skin_dqs_numba


def _rotate_dir_y(
    direction: Tuple[float, float, float],
    azimuth_deg: float,
) -> Tuple[float, float, float]:
    """Rotates a 3D light direction vector around the world `+Y` axis by `azimuth_deg`."""
    if abs(float(azimuth_deg)) < 1e-6:
        return direction
    rad = math.radians(float(azimuth_deg))
    c, s = math.cos(rad), math.sin(rad)
    x, y, z = float(direction[0]), float(direction[1]), float(direction[2])
    return (x * c + z * s, y, -x * s + z * c)


def make_character_studio_lights(
    light_angle_deg: float = -42.0,
    azimuth_deg: float = 0.0,
) -> List[GL3DLight]:
    """Builds a balanced 3-point studio beauty-dish lighting rig for `Character3D`."""
    l_rad = math.radians(float(light_angle_deg))
    key_dir = _rotate_dir_y(
        (math.cos(l_rad) * 0.28, max(0.36, -math.sin(l_rad) * 0.64), 0.90),
        azimuth_deg,
    )
    fill_dir = _rotate_dir_y((-0.34, 0.14, 0.92), azimuth_deg)
    rim_dir = _rotate_dir_y((0.30, 0.45, -0.84), azimuth_deg)
    return [
        # Overhead warm beauty-dish key light
        GL3DLight(
            kind="directional",
            direction=key_dir,
            color=(1.0, 0.985, 0.965),
            intensity=0.68,
        ),
        # Opposing soft eye-level cool fill light
        GL3DLight(
            kind="directional",
            direction=fill_dir,
            color=(0.95, 0.97, 1.0),
            intensity=0.38,
        ),
        # Subtle studio edge/rim separation light
        GL3DLight(
            kind="directional",
            direction=rim_dir,
            color=(0.98, 0.97, 1.0),
            intensity=0.18,
        ),
    ]


def _deformed_bounds_for_mode(
    deformed: Any,
    *,
    mode: str = "full_body",
    head_specs: Optional[Any] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """Computes tight `(b_min, b_max)` world-space bounds for `"full_body"` or `"head_closeup"`."""
    mode_l = str(mode or "full_body").strip().lower()
    if mode_l in ("eyes", "eye_closeup", "eye"):
        if deformed.head_eye_verts is not None and len(deformed.head_eye_verts) > 0:
            eye_c = np.mean(deformed.head_eye_verts.astype(np.float64), axis=0)
            b_h = BONE_INDEX["head"]
            q_h = deformed.posed_quats[b_h].astype(np.float32)
            h_up = quat_rotate_vec(q_h, np.array([0.0, 1.0, 0.0], dtype=np.float32)).astype(np.float64)
            rx = float(head_specs.rx) if head_specs is not None else 13.8
            ry = float(head_specs.ry) if head_specs is not None else 18.6
            ctr = eye_c + h_up * (ry * 0.05)
            span = np.array([rx * 0.78, ry * 0.34, rx * 0.48], dtype=np.float64)
            return ctr - span, ctr + span
    if mode_l in ("hand", "hand_closeup", "hand_r", "hand_l"):
        sfx_hc = "L" if mode_l == "hand_l" else "R"
        p_wr = deformed.posed_heads[BONE_INDEX[f"hand_{sfx_hc}"]].astype(np.float64)
        p_mid = deformed.posed_heads[BONE_INDEX[f"middle_{sfx_hc}"]].astype(np.float64)
        p_tip = deformed.posed_heads[BONE_INDEX[f"middle_tip_{sfx_hc}"]].astype(np.float64)
        ctr = 0.25 * p_wr + 0.50 * p_mid + 0.25 * p_tip
        h_rad = max(8.5, float(np.linalg.norm(p_tip - p_wr)) * 0.78)
        span = np.array([h_rad, h_rad, h_rad], dtype=np.float64)
        return ctr - span, ctr + span
    if mode_l in ("head", "head_closeup", "portrait", "face"):
        b_h = BONE_INDEX["head"]
        h_pos = deformed.posed_heads[b_h].astype(np.float64)
        q_h = deformed.posed_quats[b_h].astype(np.float32)
        if head_specs is not None:
            ry = float(head_specs.ry)
            rx = float(head_specs.rx)
            head_up = quat_rotate_vec(q_h, np.array([0.0, 1.0, 0.0], dtype=np.float32)).astype(np.float64)
            ctr = h_pos + head_up * (ry * 0.66)
            span = np.array([rx * 1.35, ry * 1.28, rx * 1.35], dtype=np.float64)
            return ctr - span, ctr + span
        if deformed.head_eye_verts is not None and len(deformed.head_eye_verts) > 0:
            eye_c = np.mean(deformed.head_eye_verts.astype(np.float64), axis=0)
            span = np.array([18.0, 23.0, 18.0], dtype=np.float64)
            return eye_c - span, eye_c + span

    clouds = [deformed.body_verts]
    if deformed.legs_verts is not None and len(deformed.legs_verts) > 0:
        clouds.append(deformed.legs_verts)
    if deformed.garment_verts is not None and len(deformed.garment_verts) > 0:
        clouds.append(deformed.garment_verts)
    if deformed.hair_cap_verts is not None and len(deformed.hair_cap_verts) > 0:
        clouds.append(deformed.hair_cap_verts)
    if deformed.hair_cards_verts is not None and len(deformed.hair_cards_verts) > 0:
        clouds.append(deformed.hair_cards_verts)

    b_min = np.min([np.min(c, axis=0) for c in clouds], axis=0).astype(np.float64)
    b_max = np.max([np.max(c, axis=0) for c in clouds], axis=0).astype(np.float64)
    return b_min, b_max


def make_character_studio_camera(
    deformed: Any,
    aspect: float = 0.667,
    *,
    mode: str = "full_body",
    azimuth_deg: Optional[float] = None,
    elevation_deg: Optional[float] = None,
    fov_deg: float = 26.0,
    ortho: bool = False,
    margin: float = 1.18,
    head_specs: Optional[Any] = None,
    target_offset: Tuple[float, float, float] = (0.0, 0.0, 0.0),
    distance_scale: float = 1.0,
) -> GL3DCamera:
    """
    Constructs a cleanly framed studio `GL3DCamera` centered on `deformed`.

    Supported `mode` presets:
      - `"full_body"`: front full-body framing (default `azimuth=0, elevation=6`)
      - `"three_quarter"`: dynamic 3/4 studio framing (`azimuth=32, elevation=10`)
      - `"side_profile"`: clean 90-deg side view (`azimuth=88, elevation=6`)
      - `"head_closeup"`: eye-level portrait framing locked onto the live posed 3D head (`azimuth=0, elevation=0`)
    """
    mode_l = str(mode or "full_body").strip().lower()
    if azimuth_deg is None:
        if mode_l in ("three_quarter", "3/4", "quarter"):
            az_d = 32.0
        elif mode_l in ("side", "side_profile", "profile"):
            az_d = 88.0
        else:
            az_d = 0.0
    else:
        az_d = float(azimuth_deg)

    if elevation_deg is None:
        el_d = 0.0 if mode_l in ("eyes", "eye_closeup", "eye", "head", "head_closeup", "portrait", "face", "hand", "hand_closeup", "hand_r", "hand_l") else (10.0 if mode_l in ("three_quarter", "3/4", "quarter") else 6.0)
    else:
        el_d = float(elevation_deg)

    b_min, b_max = _deformed_bounds_for_mode(deformed, mode=mode_l, head_specs=head_specs)
    ctr = 0.5 * (b_min + b_max) + np.asarray(target_offset, dtype=np.float64)
    ext = np.maximum(1.0, b_max - b_min)
    span_y = float(ext[1]) * float(margin)
    span_xz = max(float(ext[0]), float(ext[2])) * float(margin)
    asp = max(0.2, float(aspect))
    req_h = max(span_y, span_xz / asp)
    d_scale = max(0.20, min(4.0, float(distance_scale)))

    az = math.radians(az_d)
    el = math.radians(el_d)
    view_dir = np.array(
        [math.cos(el) * math.sin(az), math.sin(el), math.cos(el) * math.cos(az)],
        dtype=np.float64,
    )
    view_dir /= max(1e-6, float(np.linalg.norm(view_dir)))

    if ortho:
        ortho_h = float(req_h) * d_scale
        dist = max(220.0, ortho_h * 2.5)
        pos = ctr + view_dir * dist
        return GL3DCamera(
            pos=(float(pos[0]), float(pos[1]), float(pos[2])),
            look_at=(float(ctr[0]), float(ctr[1]), float(ctr[2])),
            up=(0.0, 1.0, 0.0),
            fov=float(fov_deg),
            near=5.0,
            far=dist * 4.0,
            ortho_height=ortho_h,
        )

    fov_rad = math.radians(max(10.0, min(75.0, float(fov_deg))))
    base_dist = max(
        req_h * 1.15,
        (0.5 * req_h) / max(1e-4, math.tan(0.5 * fov_rad)) + 0.5 * float(max(ext[0], ext[2])),
    )
    dist = max(12.0, base_dist * d_scale)
    pos = ctr + view_dir * dist
    return GL3DCamera(
        pos=(float(pos[0]), float(pos[1]), float(pos[2])),
        look_at=(float(ctr[0]), float(ctr[1]), float(ctr[2])),
        up=(0.0, 1.0, 0.0),
        fov=float(fov_deg),
        near=max(0.5, dist * 0.04),
        far=max(dist * 6.0, 1000.0),
    )


def build_studio_cloth_material_params(
    cfg: Any,
    *,
    is_legs: bool = False,
) -> Dict[str, Any]:
    """
    Resolves physically calibrated `shading_mode="studio_cloth"` PBR + Charlie sheen +
    procedural weave micro-normal parameters for a character's garment or trousers/shoes.
    """
    shirt_style = getattr(cfg, "shirt_style", ShirtStyle.T_SHIRT)
    if is_legs:
        pants_rgb = tuple(int(c) for c in getattr(cfg, "pants_color", (28, 32, 44))[:3])
        dark_pants = rgb_luminance(pants_rgb) < 85.0
        is_dress_shoe = shirt_style in (ShirtStyle.SUIT, ShirtStyle.DRESS_SHIRT)
        return dict(
            shading_mode="studio_cloth",
            cull_backfaces=False,
            roughness=0.74 if dark_pants else 0.80,
            metallic=0.0,
            ambient=0.24 if dark_pants else 0.26,
            wrap_diffuse=0.44 if dark_pants else 0.48,
            sss_strength=0.025,
            specular_strength=0.14 if dark_pants else 0.09,
            rim_strength=0.13 if dark_pants else 0.09,
            rim_color=(0.64, 0.70, 0.82) if dark_pants else (1.0, 0.98, 0.95),
            env_strength=0.12,
            sheen_strength=0.34 if dark_pants else 0.26,
            sheen_roughness=0.52 if is_dress_shoe else 0.58,
            sheen_tint=(0.82, 0.86, 0.94) if dark_pants else (1.0, 0.985, 0.965),
            weave_scale=115.0,
            weave_strength=0.13,
            weave_type=3,
            clearcoat=0.44 if is_dress_shoe else 0.06,
            clearcoat_roughness=0.22 if is_dress_shoe else 0.45,
        )

    shirt_rgb = tuple(int(c) for c in getattr(cfg, "shirt_color", (65, 105, 225))[:3])
    dark_cloth = rgb_luminance(shirt_rgb) < 95.0
    if shirt_style == ShirtStyle.SUIT:
        return dict(
            shading_mode="studio_cloth",
            cull_backfaces=False,
            roughness=0.72 if dark_cloth else 0.78,
            metallic=0.0,
            ambient=0.22 if dark_cloth else 0.20,
            wrap_diffuse=0.46,
            sss_strength=0.03,
            specular_strength=0.16 if dark_cloth else 0.10,
            rim_strength=0.12,
            rim_color=(0.66, 0.72, 0.84) if dark_cloth else (1.0, 0.98, 0.96),
            env_strength=0.12,
            sheen_strength=0.36 if dark_cloth else 0.28,
            sheen_roughness=0.50,
            sheen_tint=(0.84, 0.88, 0.96) if dark_cloth else (1.0, 0.99, 0.97),
            weave_scale=112.0,
            weave_strength=0.14,
            weave_type=1,
        )
    if shirt_style == ShirtStyle.DRESS_SHIRT:
        return dict(
            shading_mode="studio_cloth",
            cull_backfaces=False,
            roughness=0.74,
            metallic=0.0,
            ambient=0.20,
            wrap_diffuse=0.44,
            sss_strength=0.04,
            specular_strength=0.12,
            rim_strength=0.10,
            rim_color=(0.88, 0.92, 0.98) if dark_cloth else (1.0, 0.99, 0.97),
            env_strength=0.10,
            sheen_strength=0.24,
            sheen_roughness=0.46,
            sheen_tint=(0.94, 0.96, 1.0),
            weave_scale=148.0,
            weave_strength=0.09,
            weave_type=0,
        )
    if shirt_style == ShirtStyle.HOODIE:
        return dict(
            shading_mode="studio_cloth",
            cull_backfaces=False,
            roughness=0.88,
            metallic=0.0,
            ambient=0.22,
            wrap_diffuse=0.50,
            sss_strength=0.04,
            specular_strength=0.06,
            rim_strength=0.11,
            rim_color=(0.74, 0.78, 0.88) if dark_cloth else (1.0, 0.98, 0.96),
            env_strength=0.10,
            sheen_strength=0.44,
            sheen_roughness=0.68,
            sheen_tint=(0.90, 0.92, 0.98) if dark_cloth else (1.0, 0.985, 0.965),
            weave_scale=92.0,
            weave_strength=0.18,
            weave_type=2,
        )
    # T_SHIRT / TANK_TOP: combed cotton athletic jersey
    return dict(
        shading_mode="studio_cloth",
        cull_backfaces=False,
        roughness=0.82,
        metallic=0.0,
        ambient=0.20,
        wrap_diffuse=0.46,
        sss_strength=0.055,
        specular_strength=0.08,
        rim_strength=0.10,
        rim_color=(0.76, 0.80, 0.90) if dark_cloth else (1.0, 0.98, 0.96),
        env_strength=0.10,
        sheen_strength=0.34,
        sheen_roughness=0.60,
        sheen_tint=(0.92, 0.94, 0.99) if dark_cloth else (1.0, 0.985, 0.965),
        weave_scale=126.0,
        weave_strength=0.12,
        weave_type=0,
    )


_SHADING_AUDIT_MODES: Tuple[str, ...] = ("skin", "clay", "clay_wire", "silhouette")


def _extract_quad_wire_indices(
    render_tris: np.ndarray,
    tri_mask: Optional[np.ndarray] = None,
    orig_to_compact: Optional[np.ndarray] = None,
) -> Optional[np.ndarray]:
    """Extracts deduplicated quad-boundary line indices (skipping internal quad diagonals) for wireframe audit."""
    tris = np.asarray(render_tris, dtype=np.int64)
    n_t = len(tris)
    if n_t == 0:
        return None
    edges: List[Tuple[int, int]] = []
    seen = set()

    def _add_edge(a: int, b: int) -> None:
        if orig_to_compact is not None:
            a = int(orig_to_compact[a])
            b = int(orig_to_compact[b])
            if a < 0 or b < 0:
                return
        if a == b:
            return
        ek = (a, b) if a < b else (b, a)
        if ek not in seen:
            seen.add(ek)
            edges.append(ek)

    i = 0
    while i < n_t:
        m0 = True if tri_mask is None else bool(tri_mask[i])
        if (
            i + 1 < n_t
            and m0
            and (True if tri_mask is None else bool(tri_mask[i + 1]))
            and int(tris[i, 0]) == int(tris[i + 1, 0])
            and int(tris[i, 1]) == int(tris[i + 1, 2])
        ):
            r0, r2, r1 = int(tris[i, 0]), int(tris[i, 1]), int(tris[i, 2])
            r3 = int(tris[i + 1, 1])
            _add_edge(r0, r1)
            _add_edge(r1, r2)
            _add_edge(r2, r3)
            _add_edge(r3, r0)
            i += 2
            continue
        if m0:
            a, b, c = int(tris[i, 0]), int(tris[i, 1]), int(tris[i, 2])
            _add_edge(a, b)
            _add_edge(b, c)
            _add_edge(c, a)
        i += 1
    if not edges:
        return None
    return np.asarray(edges, dtype=np.uint32).reshape(-1)


def _build_compacted_submesh_data(
    ren_v: np.ndarray,
    ren_n: np.ndarray,
    ren_c: np.ndarray,
    ren_uv: np.ndarray,
    render_tris: np.ndarray,
    tri_mask: np.ndarray,
    material: GL3DMaterial,
) -> Tuple[Optional[GL3DMesh], np.ndarray]:
    """Builds a compacted GPU `GL3DMesh` for a boolean triangle subset and returns `(mesh, v_idx)`."""
    if tri_mask is None or not np.any(tri_mask):
        return None, np.zeros((0,), dtype=np.int32)
    sub_tris = render_tris[tri_mask][:, [0, 2, 1]]
    if len(sub_tris) == 0:
        return None, np.zeros((0,), dtype=np.int32)
    v_idx, inv = np.unique(sub_tris, return_inverse=True)
    v_idx = v_idx.astype(np.int32)
    remapped = inv.reshape(sub_tris.shape).astype(np.uint32)
    orig_to_compact = np.full(len(ren_v), -1, dtype=np.int32)
    orig_to_compact[v_idx] = np.arange(len(v_idx), dtype=np.int32)
    wire_idx = _extract_quad_wire_indices(render_tris, tri_mask=tri_mask, orig_to_compact=orig_to_compact)
    mesh = GL3DMesh(
        ren_v[v_idx], ren_n[v_idx], ren_c[v_idx], remapped,
        uvs=ren_uv[v_idx], material=material, wire_indices=wire_idx,
    )
    return mesh, v_idx


def _build_joint_crease_ao_frames(
    rp: Any,
    posed_heads: np.ndarray,
    is_legs: bool = False,
) -> np.ndarray:
    """Builds `(2, 7, 3)` joint-crease AO frames for both elbows (`is_legs=False`) or knees (`is_legs=True`)."""
    frames = np.zeros((2, 7, 3), dtype=np.float32)
    pairs = (
        ((0, "thigh_L", "shin_L", "foot_L"), (1, "thigh_R", "shin_R", "foot_R"))
        if is_legs
        else ((0, "upper_arm_L", "lower_arm_L", "hand_L"), (1, "upper_arm_R", "lower_arm_R", "hand_R"))
    )
    for sd, p_k, j_k, c_k in pairs:
        pb, jb, cb = BONE_INDEX[p_k], BONE_INDEX[j_k], BONE_INDEX[c_k]
        P0 = rp.bone_heads[pb].astype(np.float64)
        J0 = rp.bone_heads[jb].astype(np.float64)
        ax0 = J0 - P0
        L1 = max(1e-5, float(np.linalg.norm(ax0)))
        ax0 /= L1
        P = posed_heads[pb].astype(np.float64)
        J = posed_heads[jb].astype(np.float64)
        C = posed_heads[cb].astype(np.float64)
        t1 = J - P
        t1 /= max(1e-5, float(np.linalg.norm(t1)))
        t2 = C - J
        t2 /= max(1e-5, float(np.linalg.norm(t2)))
        theta = math.acos(float(np.clip(np.dot(t1, t2), -0.99, 1.0)))
        hv = np.cross(t1, t2)
        hn = float(np.linalg.norm(hv))
        if hn > 1e-4 and theta > 0.65:
            h_ax = hv / hn
            b_out = t1 - t2
            b_out /= max(1e-8, float(np.linalg.norm(b_out)))
            n_bis = t1 + t2
            n_bis /= max(1e-8, float(np.linalg.norm(n_bis)))
            frames[sd, 0] = P0
            frames[sd, 1] = ax0
            frames[sd, 2] = J
            frames[sd, 3] = b_out
            frames[sd, 4] = n_bis
            frames[sd, 5] = h_ax
            frames[sd, 6] = (L1, theta, 1.0)
    return frames


def _build_ball_socket_crease_ao_frames(
    rp: Any,
    posed_heads: np.ndarray,
    posed_quats: np.ndarray,
    is_hip: bool = False,
) -> np.ndarray:
    """Builds `(2, 7, 3)` joint-crease AO frames for flexed shoulders (`is_hip=False`) or hips (`is_hip=True`)."""
    frames = np.zeros((2, 7, 3), dtype=np.float32)
    par_b = BONE_INDEX["pelvis" if is_hip else "spine_chest"]
    q_par = posed_quats[par_b].astype(np.float32)
    pairs = (
        ((0, "thigh_L", "shin_L"), (1, "thigh_R", "shin_R"))
        if is_hip
        else ((0, "upper_arm_L", "lower_arm_L"), (1, "upper_arm_R", "lower_arm_R"))
    )
    for sd, j_k, c_k in pairs:
        jb, cb = BONE_INDEX[j_k], BONE_INDEX[c_k]
        J0 = rp.bone_heads[jb].astype(np.float64)
        C0 = rp.bone_heads[cb].astype(np.float64)
        ax0 = C0 - J0
        L1 = max(1e-5, float(np.linalg.norm(ax0)))
        ax0 /= L1
        t0_p = quat_rotate_vec(q_par, ax0.astype(np.float32)).astype(np.float64)
        t0_p /= max(1e-8, float(np.linalg.norm(t0_p)))
        J = posed_heads[jb].astype(np.float64)
        C = posed_heads[cb].astype(np.float64)
        t1 = C - J
        t1 /= max(1e-5, float(np.linalg.norm(t1)))
        theta = math.acos(float(np.clip(np.dot(t0_p, t1), -0.99, 1.0)))
        hv = np.cross(t0_p, t1)
        hn = float(np.linalg.norm(hv))
        if hn > 1e-4 and theta > 0.72:
            h_ax = hv / hn
            b_out = t0_p - t1
            b_out /= max(1e-8, float(np.linalg.norm(b_out)))
            n_bis = t0_p + t1
            n_bis /= max(1e-8, float(np.linalg.norm(n_bis)))
            frames[sd, 0] = J0 - ax0 * L1
            frames[sd, 1] = ax0
            frames[sd, 2] = J
            frames[sd, 3] = b_out
            frames[sd, 4] = n_bis
            frames[sd, 5] = h_ax
            frames[sd, 6] = (L1, theta, 1.0)
    return frames


class Character3DRenderer:
    """
    Standalone studio PBR ModernGL renderer & GPU cache for a `Character3D` instance.

    Handles lazy atlas baking, PBR material construction, live per-frame vertex/normal/color
    synchronization (including Phase 42 dynamic eyelid cast shadows & garment/hem AO), and
    offscreen rendering to Skia `Surface`s with zero dependency on `two_d`.
    """

    def __init__(self, character: Any) -> None:
        self._character = character
        self._state: Optional[Dict[str, Any]] = None
        self._cached_meshes: Optional[List[GL3DMesh]] = None
        self._cached_deformed: Optional[Any] = None
        self._cached_deformed_id: Optional[int] = None
        self._shading_audit: str = "skin"

    @property
    def shading_audit(self) -> str:
        return self._shading_audit

    def set_shading_audit(self, mode: str) -> str:
        norm = str(mode or "skin").strip().lower()
        if norm not in _SHADING_AUDIT_MODES:
            norm = "skin"
        self._shading_audit = norm
        return norm

    def invalidate_geometry_cache(self) -> None:
        """Marks cached GPU vertex buffers stale so the next render re-deforms & re-uploads."""
        self._cached_meshes = None
        self._cached_deformed = None
        self._cached_deformed_id = None

    def _ensure_gpu_state(self) -> Dict[str, Any]:
        if self._state is not None:
            return self._state

        ch = self._character
        ch.build_assets()
        cfg = ch.config
        body = ch.body
        head = ch.head
        legs = ch.legs
        garment = ch.garment if ch.include_garment else None
        hair = ch.hair if ch.include_hair else None

        body_atlas, garment_atlas = bake_character_3d_atlases(body, garment, cfg)
        body_norm_map = build_body_3d_normal_map(body, cfg)
        body_rough_map = build_body_3d_roughness_map(body, cfg)

        m_data = body.mesh
        ren_v0 = m_data.sim_verts[m_data.render_sim_idx]
        ren_n0 = m_data.sim_normals[m_data.render_sim_idx]
        shirt_rgb = tuple(int(c) for c in getattr(cfg, "shirt_color", (65, 105, 225))[:3])
        dark_cloth = (
            getattr(cfg, "shirt_style", ShirtStyle.T_SHIRT) in (ShirtStyle.SUIT, ShirtStyle.HOODIE, ShirtStyle.DRESS_SHIRT)
            and rgb_luminance(shirt_rgb) < 95.0
        )

        mat_skin = GL3DMaterial(
            color=(1.0, 1.0, 1.0, 1.0),
            albedo_texture=body_atlas,
            normal_texture=body_norm_map,
            normal_scale=0.45,
            roughness_texture=body_rough_map,
            shading_mode="studio_skin",
            cull_backfaces=False,
            roughness=1.0,
            metallic=0.0,
            ambient=0.22,
            wrap_diffuse=0.46,
            sss_strength=0.34,
            specular_strength=0.24,
            rim_strength=0.095,
            rim_color=(1.0, 0.96, 0.92),
            env_strength=0.04,
        )
        is_bare = bool(getattr(ch, "bare_body", False))
        has_welded_legs = bool(getattr(body, "has_welded_legs", False))
        body_tri_mask = (body.tri_mask_base | body.tri_mask_larm_low | body.tri_mask_rarm_low) & (
            ~compute_body_occlusion_tri_mask(body, garment=garment, has_legs=(not has_welded_legs), bare_legs=is_bare)
        )
        mesh_body_skin, body_skin_v_idx = _build_compacted_submesh_data(
            ren_v0, ren_n0, m_data.render_colors, m_data.render_uvs,
            m_data.render_tris, body_tri_mask, mat_skin,
        )

        # Phase 112: Dedicated 3D Sculpted Clearcoat Living-Keratin Fingernails & Toenails (all 20 digits)
        mesh_nails: Optional[GL3DMesh] = None
        nd_body = getattr(body, "nails_data", None)
        if nd_body is not None and len(nd_body.tris) > 0:
            mat_nails = GL3DMaterial(
                color=(1.0, 1.0, 1.0, 1.0),
                shading_mode="studio_skin",
                cull_backfaces=False,
                roughness=0.22,
                metallic=0.0,
                ambient=0.22,
                wrap_diffuse=0.40,
                sss_strength=0.24,
                specular_strength=0.48,
                clearcoat=0.82,
                clearcoat_roughness=0.085,
                rim_strength=0.16,
                rim_color=(1.0, 0.98, 0.95),
                env_strength=0.14,
                cast_shadows=False,
                receive_shadows=False,
            )
            mesh_nails = GL3DMesh(
                nd_body.rest_verts, nd_body.rest_norms, nd_body.colors,
                nd_body.tris[:, [0, 2, 1]], material=mat_nails,
            )

        # Layered garment mesh
        mesh_garment: Optional[GL3DMesh] = None
        if garment is not None and garment_atlas is not None:
            gm = garment.mesh
            gv0 = gm.sim_verts[gm.render_sim_idx]
            gn0 = gm.sim_normals[gm.render_sim_idx]
            mat_garment = GL3DMaterial(
                color=(1.0, 1.0, 1.0, 1.0),
                albedo_texture=garment_atlas,
                **build_studio_cloth_material_params(cfg, is_legs=False),
            )
            mesh_garment = GL3DMesh(
                gv0, gn0, gm.render_colors, gm.render_tris[:, [0, 2, 1]],
                uvs=gm.render_uvs, material=mat_garment,
                wire_indices=_extract_quad_wire_indices(gm.render_tris),
            )

        # Connected legs & sculpted 3D shoes (skipped when Phase 99 welded full-body bare manifold owns legs+feet!)
        legs_atlas: Optional[Surface] = None
        mesh_legs: Optional[GL3DMesh] = None
        if not has_welded_legs:
            legs_atlas = Surface(_LEGS_ATLAS_SIZE, _LEGS_ATLAS_SIZE)
            draw_legs_3d_atlas(legs_atlas, cfg, bare_mode=is_bare)
            lm = legs.mesh
            lv0 = lm.sim_verts[lm.render_sim_idx]
            ln0 = lm.sim_normals[lm.render_sim_idx]
            if is_bare:
                mat_legs = GL3DMaterial(
                    color=(1.0, 1.0, 1.0, 1.0),
                    albedo_texture=legs_atlas,
                    shading_mode="studio_skin",
                    cull_backfaces=False,
                    roughness=0.64,
                    metallic=0.0,
                    ambient=0.22,
                    wrap_diffuse=0.46,
                    sss_strength=0.34,
                    specular_strength=0.24,
                    rim_strength=0.095,
                    rim_color=(1.0, 0.96, 0.92),
                    env_strength=0.04,
                )
            else:
                mat_legs = GL3DMaterial(
                    color=(1.0, 1.0, 1.0, 1.0),
                    albedo_texture=legs_atlas,
                    **build_studio_cloth_material_params(cfg, is_legs=True),
                )
            mesh_legs = GL3DMesh(
                lv0, ln0, lm.render_colors, lm.render_tris[:, [0, 2, 1]],
                uvs=lm.render_uvs, material=mat_legs,
                wire_indices=_extract_quad_wire_indices(lm.render_tris),
            )

        # Studio 3D Head skin, ears, eyeballs, eyelashes, wet junctions, brows, mouth
        head_atlas = Surface(_HEAD_ATLAS_SIZE, _HEAD_ATLAS_SIZE)
        draw_head_3d_atlas(head_atlas, head, cfg)
        eye_atlas = Surface(_EYE_ATLAS_SIZE, _EYE_ATLAS_SIZE)
        draw_eyeball_3d_atlas(eye_atlas, cfg)
        brow_atlas = Surface(_BROW_ATLAS_W, _BROW_ATLAS_H)
        draw_eyebrow_3d_atlas(brow_atlas, head, cfg)
        lash_atlas = Surface(_LASH_ATLAS_W, _LASH_ATLAS_H)
        draw_eyelash_3d_atlas(lash_atlas, cfg)
        head_norm_map = build_head_3d_normal_map(head, cfg, size=_HEAD_NORM_SIZE)
        head_rough_map = build_head_3d_roughness_map(head, cfg, size=_HEAD_ROUGH_SIZE)

        mat_head_skin = GL3DMaterial(
            color=(1.0, 1.0, 1.0, 1.0),
            albedo_texture=head_atlas,
            normal_texture=head_norm_map,
            normal_scale=0.52,
            roughness_texture=head_rough_map,
            shading_mode="studio_skin",
            cull_backfaces=False,
            roughness=1.0,
            metallic=0.0,
            ambient=0.22,
            wrap_diffuse=0.46,
            sss_strength=0.34,
            specular_strength=0.24,
            rim_strength=0.095,
            rim_color=(1.0, 0.96, 0.92),
            env_strength=0.04,
        )
        mesh_head_skin: Optional[GL3DMesh] = None
        head_skin_v_idx = np.zeros((0,), dtype=np.int32)
        mesh_head_ears: Optional[GL3DMesh] = None
        is_welded = bool(getattr(head, "is_welded", False)) and getattr(body, "tri_mask_head", None) is not None
        if is_welded:
            mesh_head_skin, head_skin_v_idx = _build_compacted_submesh_data(
                ren_v0, ren_n0, m_data.render_colors, m_data.render_uvs,
                m_data.render_tris, body.tri_mask_head, mat_head_skin,
            )
            if head.ear_mesh is not None:
                em = head.ear_mesh
                mesh_head_ears = GL3DMesh(
                    em.sim_verts[em.render_sim_idx], em.sim_normals[em.render_sim_idx],
                    em.render_colors, em.render_tris[:, [0, 2, 1]],
                    uvs=em.render_uvs, material=mat_head_skin,
                    wire_indices=_extract_quad_wire_indices(em.render_tris),
                )
        else:
            hm = head.skin_mesh
            mesh_head_skin = GL3DMesh(
                hm.sim_verts[hm.render_sim_idx], hm.sim_normals[hm.render_sim_idx],
                hm.render_colors, hm.render_tris[:, [0, 2, 1]],
                uvs=hm.render_uvs, material=mat_head_skin,
                wire_indices=_extract_quad_wire_indices(hm.render_tris),
            )

        n_el = len(head.eye_verts_l)
        ev0 = np.vstack([head.eye_verts_l, head.eye_verts_r])
        en0 = np.vstack([head.eye_norms_l, head.eye_norms_r])
        euv0 = np.vstack([head.eye_uvs_l, head.eye_uvs_r])
        ec0 = np.vstack([head.eye_colors_l, head.eye_colors_r])
        et0 = np.vstack([head.eye_tris_l, head.eye_tris_r + np.uint32(n_el)])
        mat_eye = GL3DMaterial(
            color=(1.0, 1.0, 1.0, 1.0),
            albedo_texture=eye_atlas,
            shading_mode="studio_skin",
            cull_backfaces=False,
            roughness=0.030,
            metallic=0.0,
            ambient=0.42,
            wrap_diffuse=0.48,
            sss_strength=0.0,
            specular_strength=0.95,
            clearcoat=1.0,
            clearcoat_roughness=0.052,
            rim_strength=0.08,
            env_strength=0.34,
            cast_shadows=False,
            receive_shadows=False,
        )
        mesh_head_eyes = GL3DMesh(ev0, en0, ec0, et0[:, [0, 2, 1]], uvs=euv0, material=mat_eye)

        mesh_head_eyelids: Optional[GL3DMesh] = None
        mesh_head_eyelashes: Optional[GL3DMesh] = None
        mesh_head_eye_wet: Optional[GL3DMesh] = None
        if is_welded and head.eyelash_verts is not None and head.eyelash_tris is not None and len(head.eyelash_verts) > 0:
            mat_eyelash = GL3DMaterial(
                color=(1.0, 1.0, 1.0, 1.0),
                opacity=0.96,
                albedo_texture=lash_atlas,
                shading_mode="studio_skin",
                cull_backfaces=False,
                roughness=0.52,
                metallic=0.0,
                ambient=0.24,
                wrap_diffuse=0.42,
                sss_strength=0.0,
                specular_strength=0.04,
                rim_strength=0.0,
                env_strength=0.0,
                cast_shadows=False,
                receive_shadows=False,
            )
            mesh_head_eyelashes = GL3DMesh(
                head.eyelash_verts, head.eyelash_norms, head.eyelash_colors,
                head.eyelash_tris[:, [0, 2, 1]], uvs=head.eyelash_uvs, material=mat_eyelash,
            )
            if head.eye_wet_verts is not None and head.eye_wet_tris is not None and len(head.eye_wet_verts) > 0:
                mat_eye_wet = GL3DMaterial(
                    color=(1.0, 1.0, 1.0, 1.0),
                    opacity=0.88,
                    shading_mode="studio_skin",
                    cull_backfaces=False,
                    roughness=0.05,
                    metallic=0.0,
                    ambient=0.32,
                    wrap_diffuse=0.45,
                    sss_strength=0.0,
                    specular_strength=0.90,
                    clearcoat=1.0,
                    clearcoat_roughness=0.025,
                    rim_strength=0.08,
                    env_strength=0.30,
                    cast_shadows=False,
                    receive_shadows=False,
                )
                mesh_head_eye_wet = GL3DMesh(
                    head.eye_wet_verts, head.eye_wet_norms, head.eye_wet_colors,
                    head.eye_wet_tris[:, [0, 2, 1]], material=mat_eye_wet,
                )
        elif len(head.eyelid_verts) > 0:
            mat_eyelid = GL3DMaterial(
                color=(1.0, 1.0, 1.0, 1.0),
                shading_mode="studio_skin",
                cull_backfaces=False,
                roughness=0.66,
                metallic=0.0,
                ambient=0.22,
                wrap_diffuse=0.46,
                sss_strength=0.34,
                specular_strength=0.22,
                rim_strength=0.095,
                rim_color=(1.0, 0.96, 0.92),
                env_strength=0.04,
                cast_shadows=False,
                receive_shadows=False,
            )
            mesh_head_eyelids = GL3DMesh(
                head.eyelid_verts, head.eyelid_norms, head.eyelid_colors,
                head.eyelid_tris[:, [0, 2, 1]], material=mat_eyelid,
            )

        mat_brow = GL3DMaterial(
            color=(1.0, 1.0, 1.0, 1.0),
            albedo_texture=brow_atlas,
            shading_mode="studio_skin",
            cull_backfaces=False,
            opacity=0.96,
            roughness=0.52,
            metallic=0.0,
            ambient=0.24,
            wrap_diffuse=0.48,
            sss_strength=0.0,
            specular_strength=0.04,
            rim_strength=0.0,
            env_strength=0.0,
            cast_shadows=False,
            receive_shadows=False,
        )
        mesh_head_brows = GL3DMesh(
            head.brow_verts, head.brow_norms, head.brow_colors,
            head.brow_tris[:, [0, 2, 1]], uvs=head.brow_uvs, material=mat_brow,
        )

        mat_mouth = GL3DMaterial(
            color=(1.0, 1.0, 1.0, 1.0),
            shading_mode="studio_skin",
            cull_backfaces=False,
            roughness=0.22,
            metallic=0.0,
            ambient=0.26,
            wrap_diffuse=0.46,
            sss_strength=0.08,
            specular_strength=0.34,
            clearcoat=0.16,
            clearcoat_roughness=0.18,
            rim_strength=0.0,
            env_strength=0.06,
            cast_shadows=False,
            receive_shadows=False,
        )
        mesh_head_mouth = GL3DMesh(
            head.mouth_verts, head.mouth_norms, head.mouth_colors,
            head.mouth_tris[:, [0, 2, 1]], material=mat_mouth,
        )

        # Studio 3D Hair
        hair_atlas: Optional[Surface] = None
        hair_norm_map: Optional[np.ndarray] = None
        hair_strand_map: Optional[np.ndarray] = None
        mesh_hair_cap: Optional[GL3DMesh] = None
        mesh_hair_cards: Optional[GL3DMesh] = None
        if hair is not None:
            hair_atlas = Surface(_HAIR_ATLAS_SIZE, _HAIR_ATLAS_SIZE)
            draw_hair_3d_atlas(hair_atlas, cfg)
            hair_norm_map = build_hair_3d_normal_map(size=_HAIR_NORM_SIZE)
            hair_strand_map = build_hair_3d_strand_data_map(size=_HAIR_NORM_SIZE)
            mat_hair_cap = GL3DMaterial(
                color=(1.0, 1.0, 1.0, 1.0),
                albedo_texture=hair_atlas,
                normal_texture=hair_norm_map,
                normal_scale=0.46,
                roughness_texture=hair_strand_map,
                shading_mode="studio_hair",
                cull_backfaces=False,
                opacity=1.0,
                roughness=0.44,
                metallic=0.0,
                ambient=0.22,
                specular_strength=0.72,
                rim_strength=0.125,
                rim_color=(1.0, 0.97, 0.93),
                env_strength=0.05,
                cast_shadows=False,
                receive_shadows=False,
            )
            mesh_hair_cap = GL3DMesh(
                hair.cap_verts, hair.cap_norms, hair.cap_colors,
                hair.cap_tris[:, [0, 2, 1]], uvs=hair.cap_uvs, material=mat_hair_cap,
            )
            if len(hair.card_tris) > 0:
                mat_hair_cards = GL3DMaterial(
                    color=(1.0, 1.0, 1.0, 1.0),
                    albedo_texture=hair_atlas,
                    normal_texture=hair_norm_map,
                    normal_scale=0.36,
                    roughness_texture=hair_strand_map,
                    shading_mode="studio_hair",
                    cull_backfaces=False,
                    opacity=1.0,
                    roughness=0.38,
                    metallic=0.0,
                    ambient=0.22,
                    specular_strength=0.82,
                    rim_strength=0.105,
                    rim_color=(1.0, 0.97, 0.93),
                    env_strength=0.05,
                    cast_shadows=False,
                    receive_shadows=False,
                )
                mesh_hair_cards = GL3DMesh(
                    hair.card_verts, hair.card_norms, hair.card_colors,
                    hair.card_tris[:, [0, 2, 1]], uvs=hair.card_uvs, material=mat_hair_cards,
                )

        clay_tex = np.full((4, 4, 4), (172, 178, 188, 255), dtype=np.uint8)
        silh_tex = np.full((4, 4, 4), (0, 0, 0, 255), dtype=np.uint8)
        mat_audit_clay = GL3DMaterial(
            color=(1.0, 1.0, 1.0, 1.0),
            albedo_texture=clay_tex,
            shading_mode="pbr",
            cull_backfaces=False,
            roughness=0.72,
            metallic=0.0,
            ambient=0.18,
            wrap_diffuse=0.30,
            sss_strength=0.0,
            specular_strength=0.14,
            rim_strength=0.16,
            rim_color=(0.94, 0.96, 1.0),
            env_strength=0.08,
            show_wireframe=False,
        )
        mat_audit_clay_wire = GL3DMaterial(
            color=(1.0, 1.0, 1.0, 1.0),
            albedo_texture=clay_tex,
            shading_mode="pbr",
            cull_backfaces=False,
            roughness=0.72,
            metallic=0.0,
            ambient=0.18,
            wrap_diffuse=0.30,
            sss_strength=0.0,
            specular_strength=0.14,
            rim_strength=0.16,
            rim_color=(0.94, 0.96, 1.0),
            env_strength=0.08,
            show_wireframe=True,
            show_back_wireframe=False,
            wire_color=(0.08, 0.12, 0.20, 0.62),
            wire_width=1.0,
            corner_caps=False,
        )
        mat_audit_silhouette = GL3DMaterial(
            color=(1.0, 1.0, 1.0, 1.0),
            albedo_texture=silh_tex,
            shading_mode="pbr",
            cull_backfaces=False,
            roughness=1.0,
            metallic=0.0,
            ambient=0.0,
            wrap_diffuse=0.0,
            sss_strength=0.0,
            specular_strength=0.0,
            rim_strength=0.0,
            env_strength=0.0,
            show_wireframe=False,
            cast_shadows=False,
            receive_shadows=False,
        )
        orig_materials: Dict[str, GL3DMaterial] = {}
        for _mk, _mobj in (
            ("mesh_body_skin", mesh_body_skin),
            ("mesh_nails", mesh_nails),
            ("mesh_garment", mesh_garment),
            ("mesh_legs", mesh_legs),
            ("mesh_head_skin", mesh_head_skin),
            ("mesh_head_ears", mesh_head_ears),
            ("mesh_head_eyes", mesh_head_eyes),
            ("mesh_head_eyelids", mesh_head_eyelids),
            ("mesh_head_eyelashes", mesh_head_eyelashes),
            ("mesh_head_eye_wet", mesh_head_eye_wet),
            ("mesh_head_brows", mesh_head_brows),
            ("mesh_head_mouth", mesh_head_mouth),
            ("mesh_hair_cap", mesh_hair_cap),
            ("mesh_hair_cards", mesh_hair_cards),
        ):
            if _mobj is not None:
                orig_materials[_mk] = _mobj.material

        self._state = {
            "body_atlas": body_atlas,
            "body_norm_map": body_norm_map,
            "body_rough_map": body_rough_map,
            "garment_atlas": garment_atlas,
            "legs_atlas": legs_atlas,
            "head_atlas": head_atlas,
            "eye_atlas": eye_atlas,
            "brow_atlas": brow_atlas,
            "lash_atlas": lash_atlas,
            "head_norm_map": head_norm_map,
            "head_rough_map": head_rough_map,
            "hair_atlas": hair_atlas,
            "hair_norm_map": hair_norm_map,
            "hair_strand_map": hair_strand_map,
            "is_welded": is_welded,
            "mesh_body_skin": mesh_body_skin,
            "body_skin_v_idx": body_skin_v_idx,
            "mesh_nails": mesh_nails,
            "mesh_garment": mesh_garment,
            "mesh_legs": mesh_legs,
            "mesh_head_skin": mesh_head_skin,
            "head_skin_v_idx": head_skin_v_idx,
            "mesh_head_ears": mesh_head_ears,
            "mesh_head_eyes": mesh_head_eyes,
            "mesh_head_eyelids": mesh_head_eyelids,
            "mesh_head_eyelashes": mesh_head_eyelashes,
            "mesh_head_eye_wet": mesh_head_eye_wet,
            "mesh_head_brows": mesh_head_brows,
            "mesh_head_mouth": mesh_head_mouth,
            "mesh_hair_cap": mesh_hair_cap,
            "mesh_hair_cards": mesh_hair_cards,
            "orig_materials": orig_materials,
            "mat_audit_clay": mat_audit_clay,
            "mat_audit_clay_wire": mat_audit_clay_wire,
            "mat_audit_silhouette": mat_audit_silhouette,
        }
        return self._state

    def _apply_shading_audit_to_meshes(self, st: Dict[str, Any], audit_mode: str) -> List[GL3DMesh]:
        """Applies the active lookdev audit shading (`skin`, `clay`, `clay_wire`, `silhouette`) cleanly."""
        mode = str(audit_mode or "skin").strip().lower()
        if mode not in _SHADING_AUDIT_MODES:
            mode = "skin"
        orig_mats: Dict[str, GL3DMaterial] = st["orig_materials"]
        all_keys = (
            "mesh_body_skin",
            "mesh_nails",
            "mesh_garment",
            "mesh_legs",
            "mesh_head_skin",
            "mesh_head_ears",
            "mesh_head_eyes",
            "mesh_head_eyelids",
            "mesh_head_eyelashes",
            "mesh_head_eye_wet",
            "mesh_head_brows",
            "mesh_head_mouth",
            "mesh_hair_cap",
            "mesh_hair_cards",
        )
        alpha_card_keys = ("mesh_head_eyelashes", "mesh_head_eye_wet", "mesh_head_brows", "mesh_hair_cards")
        audit_mat: Optional[GL3DMaterial] = None
        if mode == "clay":
            audit_mat = st["mat_audit_clay"]
        elif mode == "clay_wire":
            audit_mat = st["mat_audit_clay_wire"]
        elif mode == "silhouette":
            audit_mat = st["mat_audit_silhouette"]

        out_meshes: List[GL3DMesh] = []
        for k in all_keys:
            m = st.get(k)
            if m is None:
                continue
            if audit_mat is None:
                if k in orig_mats:
                    m.material = orig_mats[k]
                out_meshes.append(m)
            else:
                if k in alpha_card_keys:
                    continue
                m.material = audit_mat
                out_meshes.append(m)
        return out_meshes

    def sync_meshes(
        self,
        deformed: Optional[Any] = None,
        *,
        n_xpbd_iters: int = 4,
        force: bool = True,
        dt: float = 0.0,
    ) -> Tuple[List[GL3DMesh], Any]:
        """
        Deforms (if `deformed` is None) and uploads every live 3D submesh onto GPU `GL3DMesh` objects.
        When `force=False` and GPU meshes are already synchronized, reuses cached GPU buffers for
        zero-upload camera/light orbit frames. Returns `(ordered_meshes, deformed_character_3d)`.
        """
        if (
            not force
            and self._state is not None
            and self._cached_meshes is not None
            and self._cached_deformed is not None
            and (deformed is None or id(deformed) == self._cached_deformed_id)
        ):
            return self._cached_meshes, self._cached_deformed
        st = self._ensure_gpu_state()
        ch = self._character
        d = deformed if deformed is not None else ch.deform(n_xpbd_iters=int(n_xpbd_iters), dt=float(dt))

        body = ch.body
        garment = ch.garment if ch.include_garment else None
        has_welded_legs = bool(getattr(body, "has_welded_legs", False))
        legs = None if has_welded_legs else ch.legs
        rp = body.mesh.rest_pose
        pel_b = BONE_INDEX["pelvis"]
        p_up = quat_rotate_vec(d.posed_quats[pel_b], np.array([0.0, 1.0, 0.0], dtype=np.float32))
        p_org = skin_dqs_numba(
            np.zeros((1, 3), dtype=np.float32),
            np.array([[pel_b, 0, 0, 0]], dtype=np.int32),
            np.array([[1.0, 0.0, 0.0, 0.0]], dtype=np.float32),
            d.dq_r, d.dq_d,
        )[0]

        dyn_leg_cols = legs.mesh.render_colors if legs is not None else None
        dyn_grm_cols = garment.mesh.render_colors if garment is not None else None
        if garment is not None:
            if legs is not None and dyn_leg_cols is not None and len(d.legs_verts) > 0:
                dyn_leg_cols = compute_hem_cast_shadow_on_legs_numba(
                    d.legs_verts, dyn_leg_cols, p_org, p_up, float(rp.torso_h), float(rp.arm_r), float(rp.torso_w),
                )
            if d.garment_verts is not None and d.garment_norms is not None:
                gm = garment.mesh
                try:
                    dyn_grm_cols = compute_garment_dynamic_ao_numba(
                        gm.sim_verts,
                        d.body_verts,
                        d.garment_norms,
                        gm.render_sim_idx,
                        gm.render_colors,
                        float(rp.arm_r),
                    )
                except Exception:
                    dyn_grm_cols = gm.render_colors

        f_state = resolve_facial_state_3d(ch)
        body_ren_cols = body.mesh.render_colors
        # Phase 93: Warm Pixar skin-on-skin contact shadow in flexed elbow creases & neutral AO in flexed knees
        if d.posed_heads is not None:
            elb_ao_f = _build_joint_crease_ao_frames(rp, d.posed_heads, is_legs=False)
            if elb_ao_f[0, 6, 2] > 0.5 or elb_ao_f[1, 6, 2] > 0.5:
                body_ren_cols = compute_joint_crease_contact_ao_numba(
                    d.body_verts,
                    body.mesh.sim_verts[body.mesh.render_sim_idx],
                    body_ren_cols,
                    elb_ao_f,
                    float(rp.arm_r),
                    body.body_region_id[body.mesh.render_sim_idx],
                    1,
                    0.84, 0.75, 0.70,
                )
            is_bare_ao = bool(getattr(ch, "bare_body", False))
            body_rest_r = body.mesh.sim_verts[body.mesh.render_sim_idx]
            body_reg_r = body.body_region_id[body.mesh.render_sim_idx]
            leg_ao_reg_b = (
                np.where(
                    (body_reg_r == 6) | (body_reg_r == 7),
                    body_reg_r,
                    np.where((body_reg_r == 0) & (body_rest_r[:, 1] < -float(rp.torso_h) * 0.25), np.where(body_rest_r[:, 0] < 0.0, 6, 7), 0),
                ).astype(np.int8)
                if has_welded_legs
                else None
            )
            kn_ao_f = _build_joint_crease_ao_frames(rp, d.posed_heads, is_legs=True)
            if kn_ao_f[0, 6, 2] > 0.5 or kn_ao_f[1, 6, 2] > 0.5:
                kn_r, kn_g, kn_b = (0.84, 0.75, 0.70) if is_bare_ao else (0.76, 0.76, 0.79)
                if has_welded_legs and leg_ao_reg_b is not None:
                    body_ren_cols = compute_joint_crease_contact_ao_numba(
                        d.body_verts, body_rest_r, body_ren_cols, kn_ao_f, float(rp.leg_r),
                        leg_ao_reg_b, 2, kn_r, kn_g, kn_b,
                    )
                elif legs is not None and dyn_leg_cols is not None:
                    dyn_leg_cols = compute_joint_crease_contact_ao_numba(
                        d.legs_verts,
                        legs.mesh.sim_verts[legs.mesh.render_sim_idx],
                        dyn_leg_cols,
                        kn_ao_f,
                        float(rp.leg_r),
                        np.zeros(len(d.legs_verts), dtype=np.int32),
                        0,
                        kn_r, kn_g, kn_b,
                    )
            if d.posed_quats is not None:
                sh_ao_f = _build_ball_socket_crease_ao_frames(rp, d.posed_heads, d.posed_quats, is_hip=False)
                if sh_ao_f[0, 6, 2] > 0.5 or sh_ao_f[1, 6, 2] > 0.5:
                    body_ren_cols = compute_joint_crease_contact_ao_numba(
                        d.body_verts, body_rest_r, body_ren_cols, sh_ao_f, float(rp.arm_r),
                        body_reg_r, 1, 0.89, 0.82, 0.78,
                    )
                hip_ao_f = _build_ball_socket_crease_ao_frames(rp, d.posed_heads, d.posed_quats, is_hip=True)
                if hip_ao_f[0, 6, 2] > 0.5 or hip_ao_f[1, 6, 2] > 0.5:
                    hp_r, hp_g, hp_b = (0.89, 0.82, 0.78) if is_bare_ao else (0.82, 0.82, 0.85)
                    if has_welded_legs and leg_ao_reg_b is not None:
                        body_ren_cols = compute_joint_crease_contact_ao_numba(
                            d.body_verts, body_rest_r, body_ren_cols, hip_ao_f, float(rp.leg_r),
                            leg_ao_reg_b, 2, hp_r, hp_g, hp_b,
                        )
                    elif legs is not None and dyn_leg_cols is not None:
                        dyn_leg_cols = compute_joint_crease_contact_ao_numba(
                            d.legs_verts,
                            legs.mesh.sim_verts[legs.mesh.render_sim_idx],
                            dyn_leg_cols,
                            hip_ao_f,
                            float(rp.leg_r),
                            np.zeros(len(d.legs_verts), dtype=np.int32),
                            0,
                            hp_r, hp_g, hp_b,
                        )

        with shared_gl_context():
            m_body = st["mesh_body_skin"]
            if m_body is not None and len(st["body_skin_v_idx"]) > 0:
                idx = st["body_skin_v_idx"]
                m_body.update_geometry(
                    verts=d.body_verts[idx],
                    normals=d.body_norms[idx],
                    colors=body_ren_cols[idx],
                )

            m_grm = st["mesh_garment"]
            if m_grm is not None and d.garment_verts is not None and d.garment_norms is not None:
                m_grm.update_geometry(
                    verts=d.garment_verts,
                    normals=d.garment_norms,
                    colors=dyn_grm_cols if dyn_grm_cols is not None else garment.mesh.render_colors,
                )

            m_legs = st["mesh_legs"]
            if m_legs is not None and len(d.legs_verts) > 0:
                m_legs.update_geometry(verts=d.legs_verts, normals=d.legs_norms, colors=dyn_leg_cols)

            m_hskin = st["mesh_head_skin"]
            if m_hskin is not None:
                if st["is_welded"] and len(st["head_skin_v_idx"]) > 0:
                    hidx = st["head_skin_v_idx"]
                    m_hskin.update_geometry(
                        verts=d.body_verts[hidx],
                        normals=d.body_norms[hidx],
                        colors=body_ren_cols[hidx],
                    )
                elif d.head_skin_verts is not None and d.head_skin_norms is not None:
                    m_hskin.update_geometry(verts=d.head_skin_verts, normals=d.head_skin_norms)

            if st["mesh_head_ears"] is not None and d.head_ear_verts is not None:
                st["mesh_head_ears"].update_geometry(verts=d.head_ear_verts, normals=d.head_ear_norms)
            if st["mesh_head_eyes"] is not None and d.head_eye_verts is not None:
                st["mesh_head_eyes"].update_geometry(
                    verts=d.head_eye_verts, normals=d.head_eye_norms, colors=d.head_eye_colors,
                )
            if st["mesh_head_eyelids"] is not None and d.head_eyelid_verts is not None:
                st["mesh_head_eyelids"].update_geometry(verts=d.head_eyelid_verts, normals=d.head_eyelid_norms)
            if st["mesh_head_eyelashes"] is not None and d.head_eyelash_verts is not None:
                st["mesh_head_eyelashes"].update_geometry(verts=d.head_eyelash_verts, normals=d.head_eyelash_norms)
            if st["mesh_head_eye_wet"] is not None and d.head_eye_wet_verts is not None:
                st["mesh_head_eye_wet"].update_geometry(verts=d.head_eye_wet_verts, normals=d.head_eye_wet_norms)
            if st["mesh_head_brows"] is not None and d.head_brow_verts is not None:
                st["mesh_head_brows"].update_geometry(verts=d.head_brow_verts, normals=d.head_brow_norms)
            if st["mesh_head_mouth"] is not None and d.head_mouth_verts is not None:
                m_cols = (
                    compute_mouth_interior_colors(
                        ch.head.mouth_colors, f_state, part_ranges=ch.head.mouth_part_ranges,
                        mouth_verts=getattr(ch.head, "_dyn_mouth_rest_verts", ch.head.mouth_verts),
                        sp=ch.head.specs,
                    )
                    if ch.head is not None
                    else None
                )
                st["mesh_head_mouth"].update_geometry(
                    verts=d.head_mouth_verts, normals=d.head_mouth_norms, colors=m_cols,
                )
            if st["mesh_hair_cap"] is not None and d.hair_cap_verts is not None:
                st["mesh_hair_cap"].update_geometry(verts=d.hair_cap_verts, normals=d.hair_cap_norms)
            if st["mesh_hair_cards"] is not None and d.hair_cards_verts is not None:
                st["mesh_hair_cards"].update_geometry(verts=d.hair_cards_verts, normals=d.hair_cards_norms)
            if st.get("mesh_nails") is not None and getattr(d, "nails_verts", None) is not None:
                st["mesh_nails"].update_geometry(verts=d.nails_verts, normals=d.nails_norms)

        meshes = self._apply_shading_audit_to_meshes(st, self._shading_audit)
        self._cached_meshes = meshes
        self._cached_deformed = d
        self._cached_deformed_id = id(d)
        return meshes, d

    def render_to_surface(
        self,
        width: int = 640,
        height: int = 960,
        *,
        deformed: Optional[Any] = None,
        camera: Optional[GL3DCamera] = None,
        mode: str = "full_body",
        azimuth_deg: Optional[float] = None,
        elevation_deg: Optional[float] = None,
        fov_deg: float = 26.0,
        ortho: bool = False,
        margin: float = 1.18,
        lights: Optional[List[GL3DLight]] = None,
        bg_color: Optional[Tuple[int, int, int, int]] = None,
        shadows: bool = False,
        n_xpbd_iters: int = 4,
        sync_geometry: bool = True,
        dt: float = 0.0,
        target_offset: Tuple[float, float, float] = (0.0, 0.0, 0.0),
        distance_scale: float = 1.0,
        light_azimuth_deg: float = 0.0,
        shading_audit: Optional[str] = None,
        out_surface: Optional[Surface] = None,
    ) -> Optional[Surface]:
        """Renders the character cleanly to an offscreen `Surface` `(width, height)`."""
        w = max(64, int(width))
        h = max(64, int(height))
        audit_changed = False
        if shading_audit is not None:
            self.set_shading_audit(shading_audit)
            audit_changed = True
        meshes, d = self.sync_meshes(
            deformed=deformed,
            n_xpbd_iters=n_xpbd_iters,
            force=bool(sync_geometry),
            dt=float(dt),
        )
        if audit_changed and self._state is not None:
            meshes = self._apply_shading_audit_to_meshes(self._state, self._shading_audit)
            self._cached_meshes = meshes
        if not meshes:
            return None

        renderer = get_shared_gl3d_renderer(w, h, require=False)
        if renderer is None or not getattr(renderer, "is_active", False):
            return None

        gl_cam = camera if camera is not None else make_character_studio_camera(
            d,
            aspect=float(w) / float(h),
            mode=mode,
            azimuth_deg=azimuth_deg,
            elevation_deg=elevation_deg,
            fov_deg=fov_deg,
            ortho=ortho,
            margin=margin,
            head_specs=self._character.head.specs,
            target_offset=target_offset,
            distance_scale=distance_scale,
        )
        gl_lights = lights if lights is not None else make_character_studio_lights(
            float(getattr(self._character.config, "light_angle", -42.0)),
            azimuth_deg=light_azimuth_deg,
        )
        gl_surf = renderer.render(
            meshes,
            gl_cam,
            lights=gl_lights,
            shadows=bool(shadows),
            shadow_map_size=2048 if shadows else 1024,
            shadow_bias=0.0022,
        )
        if gl_surf is None:
            return None

        if bg_color is None:
            return gl_surf

        out = (
            out_surface
            if (out_surface is not None and out_surface.get_size() == (w, h))
            else Surface(w, h)
        )
        r, g, b = int(bg_color[0]), int(bg_color[1]), int(bg_color[2])
        a = int(bg_color[3]) if len(bg_color) >= 4 else 255
        out.canvas.clear(skia.ColorSetARGB(a, r, g, b))
        img = getattr(gl_surf, "image", None)
        if img is not None:
            out.canvas.drawImageRect(
                img,
                skia.Rect.MakeWH(float(w), float(h)),
                skia.SamplingOptions(skia.FilterMode.kLinear, skia.MipmapMode.kNone),
                skia.Paint(AntiAlias=True),
            )
        return out

    def release(self) -> None:
        """Releases all cached GPU VBOs and textures owned by this renderer."""
        self.invalidate_geometry_cache()
        if self._state is None:
            return
        for key, val in self._state.items():
            if (key.startswith("mesh_") or key.startswith("mat_audit_")) and val is not None and hasattr(val, "release"):
                try:
                    val.release()
                except Exception:
                    pass
        for orig_mat in self._state.get("orig_materials", {}).values():
            if orig_mat is not None and hasattr(orig_mat, "release"):
                try:
                    orig_mat.release()
                except Exception:
                    pass
        self._state = None


def render_character_3d(
    character: Any,
    width: int = 640,
    height: int = 960,
    **kwargs: Any,
) -> Optional[Surface]:
    """Convenience one-call studio render helper reusing `character`'s cached `Character3DRenderer`."""
    return character.render_to_surface(width=width, height=height, **kwargs)


__all__ = [
    "Character3DRenderer",
    "build_studio_cloth_material_params",
    "make_character_studio_camera",
    "make_character_studio_lights",
    "render_character_3d",
]
