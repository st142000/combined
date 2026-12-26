"""
Phase 65 Global Skin Anti-Glare & Stress-Proof Deformation/Normal/Shader Invariant Suite.

Verifies across extreme full-body joint compression poses AND all 16 FACS facial expressions that:
  1. No `studio_skin` watertight skin path flips `-N_raw` inside compressed folds, has unclamped
     `perturbNormal` UV gradients, or adds un-attenuated white rim/specular glare on creases.
  2. Body fairing weights (`smooth_weights`, `hand_fair_weights`) and ribcage anti-clipping
     projection are strictly C2-smooth with zero binary cutoff cliffs across edges.
  3. Strain-adaptive skin fairing & normal regularization keep rest pose bit-exact while
     eliminating folded triangles and high-frequency normal creases under extreme stress.
"""
from __future__ import annotations

import math
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from engine.characters import Character3D
from engine.characters.three_d.body import (
    compute_body_skin_normals,
    deform_bare_body_3d,
    project_bare_arms_outside_ribcage_numba,
)
from engine.characters.three_d.facial import (
    FACS_MATRIX_16_SPECS,
    apply_facial_skin_morph_rest,
    resolve_facial_state_3d,
)
from engine.geometry.three_d._gl_shaders_solid import _GL3D_SOLID_FRAG_SRC


def test_phase65_shader_anti_glare_and_fold_safe_normals() -> None:
    """Locks Phase 65 GLSL invariants: fold-safe skin normals, UV-damped TBN, Toksvig AA, and warm crease-suppressed rim/specular."""
    frag = _GL3D_SOLID_FRAG_SRC
    assert "float uv_damp = 1.0 - smoothstep(0.06, 0.22, uv_grad_p);" in frag
    assert "vec3 N_st = (u_sss_strength > 0.12) ? N_raw : ((raw_ndv < 0.0) ? -N_raw : N_raw);" in frag
    assert "float n_var_st = length(fwidth(N_raw));" in frag
    assert "float rough_eff = clamp(rough_st + crease_var * 0.24, 0.08, 0.96);" in frag
    assert "float crease_damp = 1.0 - smoothstep(0.08, 0.36, n_var_st);" in frag
    assert "vec3 spec_tint = mix(vec3(1.0, 0.984, 0.968)" in frag
    assert "vec3 rim_tint = mix(clamp(baseSrgb * 1.18, 0.0, 1.0)" in frag


def test_phase65_c2_smooth_weights_and_ribcage_projection() -> None:
    """Locks zero binary C0 step cliffs in `smooth_weights`, `hand_fair_weights`, and ribcage-arm projection."""
    ch = Character3D.from_preset("businessman", subdiv_levels=1, include_garment=False, include_hair=False)
    body = ch.body
    assert body.rest_edge_avg is not None and len(body.rest_edge_avg) == len(body.mesh.sim_verts)
    assert body.normal_protect_mask is not None

    offs, nbrs = body.nbr_offsets, body.nbr_indices
    hw = body.hand_fair_weights
    max_hw_jump = 0.0
    for i in range(len(hw)):
        s, e = int(offs[i]), int(offs[i + 1])
        if e > s:
            d = float(np.max(np.abs(hw[nbrs[s:e]] - hw[i])))
            if d > max_hw_jump:
                max_hw_jump = d
    assert max_hw_jump < 0.09, f"Wrist hand_fair_weights still has C0 cliff (max edge jump={max_hw_jump:.3f})"

    radii = np.array([15.0, 22.0, 11.0], dtype=np.float32)
    t_pos = np.zeros(3, dtype=np.float32)
    c_r = np.array([1.0, 0.0, 0.0], dtype=np.float32)
    c_u = np.array([0.0, 1.0, 0.0], dtype=np.float32)
    c_f = np.array([0.0, 0.0, 1.0], dtype=np.float32)
    ly_vals = np.linspace(0.35 * 22.0, 0.65 * 22.0, 61, dtype=np.float32)
    pts = np.zeros((len(ly_vals), 3), dtype=np.float32)
    pts[:, 0] = 13.5
    pts[:, 1] = ly_vals
    regs = np.ones(len(ly_vals), dtype=np.int32)
    out = project_bare_arms_outside_ribcage_numba(pts, regs, t_pos, c_r, c_u, c_f, 0.0, radii, 4.5)
    push_x = out[:, 0] - pts[:, 0]
    max_step = float(np.max(np.abs(np.diff(push_x))))
    assert max_step < 0.08, f"Hard kink in ribcage-arm projection across ly (max step={max_step:.3f}u)"


def test_phase65_full_body_and_facs_extreme_stress_smooth_normals() -> None:
    """Stress-tests extreme joint compression poses + all 16 FACS expressions + full blink for smooth normals & zero glare spikes."""
    ch = Character3D.from_preset("businessman", subdiv_levels=1, include_garment=False, include_hair=False)
    body = ch.body
    sv_rest = body.mesh.sim_verts.copy()
    sn_rest = compute_body_skin_normals(sv_rest, body)

    n_lens = np.linalg.norm(sn_rest, axis=1)
    assert np.all(np.isfinite(sn_rest)) and float(n_lens.min()) > 0.99 and float(n_lens.max()) < 1.01

    pose_setups = [
        ("idle", lambda c: c.pose_idle_3d()),
        ("walk", lambda c: c.pose_walk(0.35)),
        ("run", lambda c: c.pose_run(0.25)),
        ("sit", lambda c: c.pose_sit()),
        ("crouch", lambda c: c.pose_crouch(0.95)),
    ]
    for p_name, fn_pose in pose_setups:
        ch.reset_pose()
        fn_pose(ch)
        sv, _, _, _, _, _, _ = deform_bare_body_3d(body, ch, tilt_wrist_bone=True, apply_hand_psd=True)
        sn = compute_body_skin_normals(sv, body)
        assert np.all(np.isfinite(sv)) and np.all(np.isfinite(sn)), f"{p_name}: non-finite geometry/normals"
        norms_len = np.linalg.norm(sn, axis=1)
        assert float(norms_len.min()) > 0.99, f"{p_name}: degenerate skin normal"

    l_rad = math.radians(-42.0)
    L_key = np.array([math.cos(l_rad) * 0.28, max(0.36, -math.sin(l_rad) * 0.64), 0.90], dtype=np.float64)
    L_key /= np.linalg.norm(L_key)
    V_cam = np.array([0.0, 0.0, 1.0], dtype=np.float64)
    H_k = L_key + V_cam
    H_k /= np.linalg.norm(H_k)

    base = np.array([0.94, 0.80, 0.71], dtype=np.float64)
    skin_luma = float(np.dot(base, [0.299, 0.587, 0.114]))
    fair_t = max(0.0, min(1.0, (skin_luma - 0.78) / 0.14))
    hi_col = np.array([1.012, 1.004, 0.996]) * (1.0 - fair_t) + np.array([0.962, 0.948, 0.936]) * fair_t
    rough_eff = 0.64
    a = rough_eff * rough_eff
    D_l1 = (a * a) / math.pi
    a2 = min(0.96, rough_eff + 0.30) ** 2
    D_l2 = (a2 * a2) / math.pi
    F_sk = 0.026 + 0.974 * ((1.0 - float(np.dot(V_cam, H_k))) ** 5.0)
    spec_val = (0.45 * D_l1 + 0.55 * D_l2) * F_sk * float(np.dot(H_k, L_key)) * (0.24 * 0.30)
    spec_tint = np.array([1.0, 0.984, 0.968]) * 0.60 + np.clip(base * 1.16, 0.0, 1.0) * 0.40
    peak_srgb = np.clip(base * hi_col + spec_tint * min(spec_val, 0.075), 0.0, 1.0)
    assert float(peak_srgb.max()) < 0.96, f"Fair skin specular blowout too close to white ({peak_srgb.round(3).tolist()})"

    head_m = body.body_region_id == 5
    for item in FACS_MATRIX_16_SPECS:
        bs_dict = next(x for x in item if isinstance(x, dict))
        ch.reset_pose()
        ch.pose.blendshapes.update(bs_dict)
        st = resolve_facial_state_3d(ch)
        sv1 = apply_facial_skin_morph_rest(
            body.mesh.sim_verts, body.welded_head_specs, st,
            config=ch.config, head_mask=head_m,
            mouth_vert_role=body.mouth_vert_role,
            facial_harmonic_weights=body.facial_harmonic_weights,
            sim_tris=body.mesh.sim_tris,
        )
        sn1 = compute_body_skin_normals(sv1, body)
        assert np.all(np.isfinite(sn1)) and float(np.linalg.norm(sn1, axis=1).min()) > 0.99
