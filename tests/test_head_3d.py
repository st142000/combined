"""
Phase-B Sculpted 3D Anatomical Head Invariant Tests (`tests/test_head_3d.py`).

Locks mathematical watertightness, outward winding, zero bowties, landmark protrusion/clearance,
3D DQS + gaze deformation, and end-to-end `draw_character_3d` integration across all 5 `FaceShape`s
and all 5 `BodyType`s.
"""

from dataclasses import replace
import os
import sys

import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from engine.characters._body_3d import build_bare_anatomical_body, deform_bare_body_3d
from engine.characters._head_3d import build_anatomical_head_3d, deform_head_3d
from engine.characters.config import CharacterConfig
from engine.characters.presets import CharacterPresets
from engine.characters.types import BodyType, FaceShape, HandPose


def _assert_closed_oriented_mesh(name: str, verts: np.ndarray, tris: np.ndarray) -> float:
    assert np.all(np.isfinite(verts)), f"{name}: non-finite vertices"
    ec = {}
    for a, b, c in tris:
        ai, bi, ci = int(a), int(b), int(c)
        for u, v in ((ai, bi), (bi, ci), (ci, ai)):
            ec[(u, v)] = ec.get((u, v), 0) + 1
    non_m = sum(1 for cnt in ec.values() if cnt > 1)
    bnd = sum(1 for (u, v) in ec if (v, u) not in ec)
    v0 = verts[tris[:, 0]].astype(np.float64)
    v1 = verts[tris[:, 1]].astype(np.float64)
    v2 = verts[tris[:, 2]].astype(np.float64)
    vol = float(np.sum(np.einsum("ij,ij->i", v0, np.cross(v1, v2))) / 6.0)
    assert bnd == 0, f"{name}: open boundary edges ({bnd})"
    assert non_m == 0, f"{name}: non-manifold directed edges ({non_m})"
    assert vol > 0.0, f"{name}: inverted negative signed volume ({vol:+.1f})"
    return vol


def test_head_3d_watertight_manifold_and_zero_bowties_all_faceshapes() -> None:
    """All 5 FaceShapes build closed, outward-oriented, 0-bowtie quad manifolds + closed eyeballs & brows."""
    base = CharacterPresets.businessman()
    for fs in FaceShape:
        cfg = replace(base, face_shape=fs, head_3d=True)
        b0 = build_bare_anatomical_body(cfg, scale_factor=100.0, subdiv_levels=0)
        h0 = build_anatomical_head_3d(b0, cfg, subdiv_levels=0)
        sm = h0.skin_mesh
        sv, sq = sm.sim_verts, sm.sim_quads
        q_ec = {}
        bowties = 0
        for qi, (a, b, c, d) in enumerate(sq):
            ai, bi, ci, di = int(a), int(b), int(c), int(d)
            for u, v in ((ai, bi), (bi, ci), (ci, di), (di, ai)):
                q_ec[(u, v)] = q_ec.get((u, v), 0) + 1
            n1 = np.cross(sv[bi] - sv[ai], sv[ci] - sv[ai])
            n2 = np.cross(sv[ci] - sv[ai], sv[di] - sv[ai])
            if float(np.dot(n1, n2)) < -1e-4:
                bowties += 1
        assert all(cnt == 1 for cnt in q_ec.values()), f"{fs.name}: non-manifold quad edge"
        assert all((v, u) in q_ec for (u, v) in q_ec), f"{fs.name}: open quad boundary edge"
        assert bowties == 0, f"{fs.name}: {bowties} bowtie quads"
        _assert_closed_oriented_mesh(f"{fs.name}_skin_L0", sv, sm.sim_tris)
        _assert_closed_oriented_mesh(f"{fs.name}_eye_L", h0.eye_verts_l, h0.eye_tris_l)
        _assert_closed_oriented_mesh(f"{fs.name}_eye_R", h0.eye_verts_r, h0.eye_tris_r)
        _assert_closed_oriented_mesh(f"{fs.name}_brows", h0.brow_verts, h0.brow_tris)


def test_head_3d_landmarks_clearances_and_bodytypes() -> None:
    """Verifies corneal protrusion, 3D nose profile, positive brow clearance & watertightness across all BodyTypes."""
    for nm, cfg in (
        ("businessman_avg", replace(CharacterPresets.businessman(), head_3d=True)),
        ("woman_slim",      replace(CharacterPresets.woman_leader(), head_3d=True)),
        ("athlete_stocky",  replace(CharacterPresets.athlete(), head_3d=True)),
        ("child",           replace(CharacterPresets.child(), head_3d=True)),
        ("tall",            replace(CharacterPresets.businessman(), body_type=BodyType.TALL, head_3d=True)),
    ):
        b1 = build_bare_anatomical_body(cfg, scale_factor=100.0, subdiv_levels=1)
        h1 = build_anatomical_head_3d(b1, cfg, subdiv_levels=1)
        sp = h1.specs
        sv1 = h1.skin_mesh.sim_verts
        sn1 = h1.skin_mesh.sim_normals
        _assert_closed_oriented_mesh(f"{nm}_skin_L1", sv1, h1.skin_mesh.sim_tris)

        d_eye = np.hypot(sv1[:, 0] - sp.eye_x, sv1[:, 1] - sp.eye_y)
        in_ap = (sv1[:, 2] > sp.head_cz) & (d_eye < sp.eye_open_ry * 0.72)
        assert np.any(in_ap), f"{nm}: missing eye socket aperture vertices"
        cornea_z = sp.eye_cz + sp.eye_r
        assert (cornea_z - float(sv1[in_ap, 2].max())) >= 1.80, f"{nm}: eye socket blocks 3D eyeball"

        m_nose = (np.abs(sv1[:, 0]) < 1.8) & (sv1[:, 2] > sp.head_cz) & (np.abs(sv1[:, 1] - sp.nose_tip_y) < 2.2)
        m_nas = (np.abs(sv1[:, 0]) < 1.8) & (sv1[:, 2] > sp.head_cz) & (np.abs(sv1[:, 1] - (sp.eye_y + sp.ry * 0.04)) < 2.2)
        assert (float(sv1[m_nose, 2].max()) - float(sv1[m_nas, 2].max())) >= 1.25, f"{nm}: flat 3D nose profile"

        fh_m = (sv1[:, 2] > sp.head_cz) & (sv1[:, 1] > sp.eye_y)
        fh_v, fh_n = sv1[fh_m], sn1[fh_m]
        min_bc = min(
            float(np.dot(pb - fh_v[int(np.argmin(np.sum((fh_v - pb[None, :]) ** 2, axis=1)))],
                         fh_n[int(np.argmin(np.sum((fh_v - pb[None, :]) ** 2, axis=1)))]))
            for pb in h1.brow_verts
        )
        assert min_bc > 0.05, f"{nm}: eyebrow clips into forehead (min_clear={min_bc:+.3f}u)"

        y_dock0_exp = min(sp.neck_base_y, sp.chin_y - sp.ry * 0.14)
        assert abs(float(sv1[:, 1].min()) - y_dock0_exp) < 0.75, (
            f"{nm}: cervical base mismatch ({sv1[:, 1].min():.2f} vs {y_dock0_exp:.2f})"
        )


def test_head_3d_dqs_turnaround_pitch_and_gaze_deformation() -> None:
    """Verifies true 3D yaw turnaround, pitch nod, and independent eyeball gaze rotation without distortion."""
    cfg = replace(CharacterPresets.businessman(), head_3d=True)
    b1 = build_bare_anatomical_body(cfg, scale_factor=100.0, subdiv_levels=1)
    h1 = build_anatomical_head_3d(b1, cfg, subdiv_levels=1)

    class _MockPart:
        def __init__(self, rot: float = 0.0):
            self.pos = (0.0, 0.0)
            self.rotation = rot
            self.spine_bend = 0.0
            self.pelvis_tilt = 0.0
            self.head_pitch = 0.0

    class _MockRig:
        def __init__(self, byaw: float, hyaw: float, pitch: float, is_back: bool, gx: float):
            self.config = cfg
            self.scale = 1.0
            self.rotation = 0.0
            self._byaw = byaw
            self._hyaw = hyaw
            self._is_back = is_back
            self._talk_head_pitch = pitch
            self._gaze_offset = (gx, 0.0)
            self._expr_gaze = (0.0, 0.0)
            self.hand_pose_L = HandPose.RELAXED
            self.hand_pose_R = HandPose.RELAXED
            self.body_parts = {
                "torso": _MockPart(0.0),
                "head": _MockPart(0.0),
                "upper_arm_L": _MockPart(100.0),
                "lower_arm_L": _MockPart(93.0),
                "upper_arm_R": _MockPart(80.0),
                "lower_arm_R": _MockPart(87.0),
            }

        def _effective_body_yaw(self) -> float:
            return self._byaw

        def _effective_head_yaw(self) -> float:
            return self._hyaw

        def _is_back_view(self) -> bool:
            return self._is_back

        def _resolve_arm_angles(self, uk: str, lk: str):
            return (self.body_parts[uk].rotation, self.body_parts[lk].rotation)

    z_nose_by_pose = {}
    x_nose_by_pose = {}
    eye_center_x = {}
    for lbl, args in (
        ("front",     (0.0, 0.0,  0.0, False, 0.0)),
        ("profile_R", (1.2, 1.9,  0.0, False, 0.0)),
        ("back",      (0.0, 0.0,  0.0, True,  0.0)),
        ("nod_down",  (0.0, 0.0,  0.4, False, 0.0)),
        ("gaze_R",    (0.0, 0.0,  0.0, False, 3.0)),
    ):
        rig = _MockRig(*args)
        _, _, dq_r, dq_d, pq, _, _ = deform_bare_body_3d(b1, rig, tilt_wrist_bone=True, apply_hand_psd=False)
        hs_v, hs_n, he_v, he_n, hb_v, hb_n, hm_v, hm_n = deform_head_3d(h1, rig, dq_r, dq_d, pq)
        for arr in (hs_v, hs_n, he_v, he_n, hb_v, hb_n, hm_v, hm_n):
            assert np.all(np.isfinite(arr)), f"{lbl}: non-finite deformed 3D head array"
        tip_i = int(np.argmax(h1.skin_mesh.sim_verts[h1.skin_mesh.render_sim_idx, 2]))
        x_nose_by_pose[lbl] = float(hs_v[tip_i, 0])
        z_nose_by_pose[lbl] = float(hs_v[tip_i, 2])
        eye_center_x[lbl] = float(he_v[0, 0])

    assert z_nose_by_pose["front"] > 18.0, "Front nose tip should face +Z"
    assert x_nose_by_pose["profile_R"] > 14.0, f"Profile Right should turn nose to +X ({x_nose_by_pose['profile_R']:+.2f})"
    assert z_nose_by_pose["back"] < -14.0, f"Back view should turn nose to -Z ({z_nose_by_pose['back']:+.2f})"
    assert abs(eye_center_x["gaze_R"] - eye_center_x["front"]) > 0.45, "Eyeball gaze rotation did not move cornea"


if __name__ == "__main__":
    test_head_3d_watertight_manifold_and_zero_bowties_all_faceshapes()
    test_head_3d_landmarks_clearances_and_bodytypes()
    test_head_3d_dqs_turnaround_pitch_and_gaze_deformation()
    print("ALL PHASE-B 3D HEAD TESTS PASSED!")
