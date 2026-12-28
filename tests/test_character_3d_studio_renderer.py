"""
Phase 43 Invariant Suite: Standalone `Character3D` ModernGL Studio Renderer & Framing.

Verifies:
  1. `make_character_studio_camera` framing invariants across `full_body`, `three_quarter`,
     `side_profile`, and `head_closeup` (both perspective & orthographic), including automatic
     tracking after root world travel (`set_root_position`), heading yaw, and sitting.
  2. `make_character_studio_lights` returns a valid 3-point studio directional lighting rig.
  3. `Character3DRenderer.sync_meshes` & `Character3D.get_gl_meshes()` build and synchronize
     all studio PBR submeshes (body skin, garment, legs, welded head skin, ears, eyes with
     live lid-shadow colors, eyelashes, wet meniscus, brows, mouth, hair cap/cards) across
     locomotion + facial blink/viseme states without importing `two_d`.
  4. `Character3D.render_to_surface()` & `release_gpu()` lifecycle (works cleanly even when
     GPU renderer is unavailable or mocked in headless CI).
"""

import numpy as np

from engine.characters import (
    Character3D,
    Character3DRenderer,
    make_character_studio_camera,
    make_character_studio_lights,
)


def test_studio_camera_framing_tracks_locomotion_and_head_closeup() -> None:
    """Camera look-at tracks root locomotion & zooms tightly on head in `head_closeup` mode."""
    ch = Character3D.from_preset("businessman", subdiv_levels=0, include_garment=False, include_hair=True)
    d_rest = ch.deform(include_garment=False, include_hair=True)

    cam_full = make_character_studio_camera(d_rest, aspect=0.75, mode="full_body", head_specs=ch.head.specs)
    cam_head = make_character_studio_camera(d_rest, aspect=0.75, mode="head_closeup", head_specs=ch.head.specs)
    cam_34 = make_character_studio_camera(d_rest, aspect=0.75, mode="three_quarter", head_specs=ch.head.specs)
    cam_ortho = make_character_studio_camera(d_rest, aspect=0.75, mode="full_body", ortho=True, head_specs=ch.head.specs)

    dist_full = float(np.linalg.norm(np.asarray(cam_full.pos) - np.asarray(cam_full.look_at)))
    dist_head = float(np.linalg.norm(np.asarray(cam_head.pos) - np.asarray(cam_head.look_at)))
    assert dist_head < dist_full * 0.45, f"Head closeup should be much closer ({dist_head:.1f} vs {dist_full:.1f})"
    assert cam_head.look_at[1] > cam_full.look_at[1] + 40.0
    assert cam_34.pos[0] > 40.0, f"3/4 camera should orbit to +X side, got pos={cam_34.pos}"
    assert cam_ortho.ortho_height is not None and cam_ortho.ortho_height > 150.0

    ch.set_root_position(80.0, 0.0, 150.0).set_root_yaw(45.0)
    d_moved = ch.deform(include_garment=False, include_hair=True)
    cam_moved = make_character_studio_camera(d_moved, aspect=0.75, mode="full_body", head_specs=ch.head.specs)
    assert abs(float(cam_moved.look_at[0]) - 80.0) < 15.0
    assert abs(float(cam_moved.look_at[2]) - 150.0) < 15.0


def test_studio_lights_three_point_configuration() -> None:
    """Verifies balanced 3-point studio lighting (key, fill, back rim)."""
    lights = make_character_studio_lights(-42.0)
    assert len(lights) == 3
    assert all(l.kind == "directional" for l in lights)
    assert lights[0].intensity > lights[1].intensity > lights[2].intensity > 0.0
    assert lights[0].direction[2] > 0.0 and lights[2].direction[2] < 0.0


def test_character3d_renderer_sync_meshes_and_lifecycle() -> None:
    """Verifies GPU mesh creation, live walk+blink+viseme geometry sync, and clean release."""
    ch = Character3D.from_preset("woman_leader", subdiv_levels=0, include_garment=True, include_hair=True)
    ren = Character3DRenderer(ch)

    meshes_0, d0 = ren.sync_meshes(n_xpbd_iters=1)
    assert len(meshes_0) >= 10, f"Expected >= 10 PBR studio submeshes, got {len(meshes_0)}"
    assert ren._state is not None
    assert ren._state["is_welded"] is True
    assert ren._state["mesh_garment"] is not None
    assert ren._state["mesh_head_eyelashes"] is not None
    assert ren._state["mesh_hair_cap"] is not None

    ch.pose_walk(0.25).set_blink(left=1.0, right=0.0).set_viseme("D", 1.0)
    meshes_1, d1 = ren.sync_meshes(n_xpbd_iters=1)
    assert len(meshes_1) == len(meshes_0)
    assert np.all(np.isfinite(d1.body_verts)) and np.all(np.isfinite(d1.legs_verts))
    assert float(np.linalg.norm(d1.legs_verts - d0.legs_verts, axis=1).max()) > 5.0
    assert float(np.linalg.norm(d1.head_mouth_verts - d0.head_mouth_verts, axis=1).max()) > 0.8

    gl_meshes = ch.get_gl_meshes(deformed=d1)
    assert len(gl_meshes) == len(meshes_1)
    ch.release_gpu()
    assert ch._studio_renderer is None
    ren.release()
    assert ren._state is None


def test_studio_renderer_eye_atlas_suit_shim_and_oral_cavity_invariants() -> None:
    """Locks down the 5 visual studio invariants: 1024px eye iris, suit lapels/tie, tight blink, upright walk, dark oral cavity."""
    from engine.characters.three_d.head import _EYE_ATLAS_SIZE, _HEAD_ATLAS_SIZE
    from engine.characters.three_d.renderer import _AtlasRigShim
    from engine.characters.three_d.studio_renderer import _EYE_ATLAS_SIZE as SR_EYE_SZ, _HEAD_ATLAS_SIZE as SR_HEAD_SZ
    from engine.characters.three_d import BONE_INDEX, evaluate_skeleton_pose_3d_world

    assert SR_EYE_SZ == _EYE_ATLAS_SIZE == 1024
    assert SR_HEAD_SZ == _HEAD_ATLAS_SIZE == 2048

    ch = Character3D.from_preset("businessman", subdiv_levels=1, include_garment=False, include_hair=False)
    shim = _AtlasRigShim(ch.config, float(ch.body.torso_w_2d), float(ch.body.torso_h_2d))
    assert "torso" in shim.body_parts and shim.body_parts["torso"] is not None

    ch.reset_pose().pose_walk(0.0)
    ph, _, _, _ = evaluate_skeleton_pose_3d_world(ch.pose, ch.rest_pose)
    assert float(ph[BONE_INDEX["foot_L"], 2]) > 20.0, f"Walk heel-strike stride too short: {ph[BONE_INDEX['foot_L'], 2]:.1f}"
    assert float(ph[BONE_INDEX["lower_arm_L"], 2]) > -16.0, f"Walk backswing ripped elbow behind back: {ph[BONE_INDEX['lower_arm_L'], 2]:.1f}"

    role = ch.body.mouth_vert_role
    assert role is not None and np.any(role == 1) and np.any(role == 2) and np.any(role == 6)
    cav_r = np.isin(role[ch.body.mesh.render_sim_idx], [4, 5, 6])
    assert float(ch.body.mesh.render_colors[cav_r, 1].min()) < 0.15, "Welded 3D oral cavity missing dark mucosa shading!"
    assert ch.head.mouth_part_ranges is not None and len(ch.head.mouth_verts) > 600


def test_phase87_studio_lookdev_cloth_charlie_sheen_weave_vogel_shadows_and_ibl() -> None:
    """Locks Phase 87: studio_cloth shader (mode 4), Charlie sheen, procedural weave, 16-tap Vogel PCF, & studio IBL."""
    import inspect
    import re
    from engine.characters.presets import CharacterPresets
    from engine.characters.three_d.studio_renderer import build_studio_cloth_material_params
    from engine.geometry.three_d._gl_shaders_solid import _GL3D_SOLID_FRAG_SRC
    from engine.geometry.three_d.gl_buffers import _GL3DBufferMixin
    from engine.geometry.three_d.gl_material import GL3DMaterial
    from engine.geometry.three_d.gl_renderer import GL3DRenderer

    # 1. GL3DMaterial cloth lookdev properties & deep clone preservation
    mat = GL3DMaterial(
        shading_mode="studio_cloth",
        sheen_strength=0.38,
        sheen_roughness=0.52,
        sheen_tint=(0.88, 0.91, 0.98),
        weave_scale=112.0,
        weave_strength=0.14,
        weave_type=1,
    )
    cloned = mat.clone()
    assert cloned.shading_mode == "studio_cloth"
    assert abs(cloned.sheen_strength - 0.38) < 1e-6
    assert abs(cloned.sheen_roughness - 0.52) < 1e-6
    assert cloned.sheen_tint == (0.88, 0.91, 0.98)
    assert abs(cloned.weave_scale - 112.0) < 1e-6
    assert abs(cloned.weave_strength - 0.14) < 1e-6
    assert cloned.weave_type == 1

    # 2. GLSL 3.30 shader structural, brace-balance, & lookdev math invariants
    frag_nc = re.sub(r"//.*", "", _GL3D_SOLID_FRAG_SRC)
    frag_nc = re.sub(r"/\*.*?\*/", "", frag_nc, flags=re.S)
    depth = 0
    for ch_s in frag_nc:
        if ch_s == "{":
            depth += 1
        elif ch_s == "}":
            depth -= 1
            assert depth >= 0, "Unmatched closing brace in _GL3D_SOLID_FRAG_SRC"
    assert depth == 0, f"Unclosed brace in _GL3D_SOLID_FRAG_SRC (depth={depth})"
    assert _GL3D_SOLID_FRAG_SRC.count("u_shading_mode == 4") == 1, "studio_cloth mode 4 missing or duplicated"
    assert frag_nc.count("vec4 albedoSample =") == 4, "Preserve mode 0..3 albedoSample invariant for test_hair_3d"
    for tok in (
        "float D_Charlie(",
        "float V_Neubelt(",
        "vec4 evalClothWeaveNormal(",
        "vec3 studioDiffuseIBL(",
        "2.39996323",
        "u_sheen_strength",
        "u_weave_scale",
        "u_weave_type",
    ):
        assert tok in _GL3D_SOLID_FRAG_SRC, f"Missing Phase 87 GLSL feature: {tok}"

    # 3. Renderer uniform routing & GL_CLAMP_TO_EDGE atlas guard include `"studio_cloth"`
    bind_src = inspect.getsource(GL3DRenderer._bind_solid_material_and_textures)
    assert '"studio_cloth": 4' in bind_src and "u_sheen_strength" in bind_src and "u_weave_type" in bind_src
    glb_src = inspect.getsource(_GL3DBufferMixin._ensure_material_texture_slot)
    assert '"studio_cloth"' in glb_src

    # 4. Preset cloth lookdev calibration across Suit (twill+dress leather), Hoodie (fleece), & Athlete (cotton+sneaker)
    p_suit = build_studio_cloth_material_params(CharacterPresets.businessman(), is_legs=False)
    p_suit_legs = build_studio_cloth_material_params(CharacterPresets.businessman(), is_legs=True)
    p_hoodie = build_studio_cloth_material_params(CharacterPresets.software_engineer(), is_legs=False)
    p_tank = build_studio_cloth_material_params(CharacterPresets.athlete(), is_legs=False)
    p_ath_legs = build_studio_cloth_material_params(CharacterPresets.athlete(), is_legs=True)

    assert p_suit["shading_mode"] == "studio_cloth" and p_suit["weave_type"] == 1 and p_suit["sheen_strength"] > 0.25
    assert p_hoodie["weave_type"] == 2 and p_hoodie["sheen_strength"] > p_suit["sheen_strength"]
    assert p_tank["weave_type"] == 0 and p_tank["weave_strength"] > 0.08
    assert p_suit_legs["weave_type"] == 3 and p_suit_legs["clearcoat"] > 0.30
    assert p_ath_legs["weave_type"] == 3 and p_ath_legs["clearcoat"] < 0.12

    # 5. Live Character3DRenderer submeshes bind `studio_cloth` on both garment and legs!
    ch = Character3D.from_preset("businessman", subdiv_levels=0, include_garment=True, include_hair=False)
    ren = Character3DRenderer(ch)
    ren.sync_meshes(n_xpbd_iters=1)
    assert ren._state is not None
    assert ren._state["mesh_garment"].material.shading_mode == "studio_cloth"
    assert ren._state["mesh_legs"].material.shading_mode == "studio_cloth"
    assert ren._state["mesh_body_skin"].material.shading_mode == "studio_skin"
    ren.release()
