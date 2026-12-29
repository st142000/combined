"""
Phase 68 Invariant Suite: Interactive 360-Degree Studio 3D Character Viewer.

Verifies:
  1. `OrbitCameraState` 360-degree wrap-around, elevation clamping, pan/zoom bounds,
     turntable stepping, view presets (`1..7`), and camera-follow vs world-locked lighting.
  2. `make_character_studio_lights` Y-axis azimuth rotation & `make_character_studio_camera`
     `target_offset` / `distance_scale` framing math.
  3. `Character3DRenderer.sync_meshes(force=False)` camera-only fast path reuses cached
     GPU meshes without re-deforming, and `invalidate_geometry_cache()` forces fresh upload.
  4. `resolve_character_target` handles `Character3D`, `CharacterConfig`, `CharacterDNA`,
     built-in presets, DNA JSON files, and `client:name` descriptors with watch metadata.
  5. `CharacterViewer3D.handle_event` drives orbit, pan, zoom, light drag, hotkeys, and
     dirty-flag state transitions cleanly in headless CI without opening a GLFW window.
  6. `engine.cli.build_parser()` registers `python -m engine character` with all flags.
"""

from pathlib import Path
from types import SimpleNamespace

import numpy as np

from engine.characters import (
    Character3D,
    CharacterDNA,
    CharacterPresets,
    CharacterViewer3D,
    CharacterViewerConfig,
    OrbitCameraState,
    make_character_studio_camera,
    make_character_studio_lights,
    resolve_character_target,
)
from engine.characters.three_d.studio_renderer import Character3DRenderer


class _DummyWin:
    """Minimal headless constant shim mirroring `engine.core.window` event/key codes."""

    QUIT = 256
    KEYDOWN = 768
    KEYUP = 769
    MOUSEMOTION = 1024
    MOUSEBUTTONDOWN = 1025
    MOUSEBUTTONUP = 1026
    MOUSEWHEEL = 1027
    VIDEORESIZE = 16
    KMOD_SHIFT = 1
    K_ESCAPE = 27
    K_SPACE = 32
    K_LEFT = 1073741904
    K_RIGHT = 1073741903
    K_LEFTBRACKET = 91
    K_RIGHTBRACKET = 93
    K_F2 = 1073741883
    K_F5 = 1073741886
    K_PAGEUP = 1073741899
    K_PAGEDOWN = 1073741902
    K_1, K_2, K_3, K_4, K_5, K_6, K_7 = ord("1"), ord("2"), ord("3"), ord("4"), ord("5"), ord("6"), ord("7")
    K_b, K_c, K_e, K_g, K_h, K_i, K_k, K_l = ord("b"), ord("c"), ord("e"), ord("g"), ord("h"), ord("i"), ord("k"), ord("l")
    K_o, K_p, K_q, K_r, K_s, K_t, K_v, K_w = ord("o"), ord("p"), ord("q"), ord("r"), ord("s"), ord("t"), ord("v"), ord("w")

    class _Mgr:
        @staticmethod
        def get_mods() -> int:
            return 0

    window_manager = _Mgr()


def test_orbit_camera_state_360_math_and_presets() -> None:
    """Verifies continuous 360-degree wrap, elevation clamping, pan/zoom, and lighting modes."""
    cam = OrbitCameraState()
    cam.orbit(dx_px=-240.0, dy_px=120.0, viewport_w=960, viewport_h=960)
    assert abs(cam.azimuth_deg - 90.0) < 1e-4
    assert abs(cam.elevation_deg - 28.5) < 1e-4

    # Elevation must clamp strictly to [-85, +85] (no gimbal flip)
    cam.orbit(dx_px=0.0, dy_px=5000.0, viewport_w=960, viewport_h=960)
    assert cam.elevation_deg == 85.0
    cam.orbit(dx_px=0.0, dy_px=-5000.0, viewport_w=960, viewport_h=960)
    assert cam.elevation_deg == -85.0

    # 360-degree wrap-around via step and turntable
    cam.azimuth_deg = 350.0
    cam.step_angle(25.0)
    assert abs(cam.azimuth_deg - 15.0) < 1e-6

    cam.turntable_active = True
    cam.turntable_dps = 90.0
    assert cam.step_turntable(0.5) is True
    assert abs(cam.azimuth_deg - 60.0) < 1e-6

    # Camera-follow vs world-locked studio lighting
    cam.light_follow_camera = True
    cam.light_azimuth_deg = 15.0
    assert abs(cam.effective_light_azimuth_deg() - 75.0) < 1e-6
    cam.light_follow_camera = False
    assert abs(cam.effective_light_azimuth_deg() - 15.0) < 1e-6

    # Zoom & pan
    cam.zoom(2.0)
    assert 0.22 <= cam.distance_scale < 1.0
    cam.pan(dx_px=40.0, dy_px=80.0, viewport_h=960)
    assert cam.pan_offset[1] > 0.0

    # Presets & reset
    cam.apply_preset("back")
    assert cam.azimuth_deg == 180.0 and cam.pan_offset == (0.0, 0.0, 0.0)
    cam.apply_preset("head")
    assert cam.mode == "head_closeup"
    cam.reset()
    assert cam.mode == "full_body" and cam.azimuth_deg == 0.0 and cam.turntable_active is False


def test_studio_lights_azimuth_and_camera_zoom_pan() -> None:
    """Verifies studio light Y-rotation and camera target_offset/distance_scale."""
    lights_0 = make_character_studio_lights(-42.0, azimuth_deg=0.0)
    lights_180 = make_character_studio_lights(-42.0, azimuth_deg=180.0)
    assert lights_0[0].direction[2] > 0.0
    assert lights_180[0].direction[2] < 0.0
    assert abs(lights_0[0].direction[1] - lights_180[0].direction[1]) < 1e-6

    ch = Character3D.from_preset("businessman", subdiv_levels=0, include_garment=False, include_hair=False)
    d = ch.deform(include_garment=False, include_hair=False)

    cam_base = make_character_studio_camera(d, aspect=1.0, mode="full_body", head_specs=ch.head.specs)
    cam_zoom = make_character_studio_camera(
        d, aspect=1.0, mode="full_body", head_specs=ch.head.specs, distance_scale=0.5,
    )
    cam_pan = make_character_studio_camera(
        d, aspect=1.0, mode="full_body", head_specs=ch.head.specs, target_offset=(0.0, 25.0, 0.0),
    )

    dist_base = float(np.linalg.norm(np.asarray(cam_base.pos) - np.asarray(cam_base.look_at)))
    dist_zoom = float(np.linalg.norm(np.asarray(cam_zoom.pos) - np.asarray(cam_zoom.look_at)))
    assert abs(dist_zoom - dist_base * 0.5) < 1e-3
    assert abs((cam_pan.look_at[1] - cam_base.look_at[1]) - 25.0) < 1e-4


def test_renderer_camera_only_cache_fast_path() -> None:
    """Verifies `sync_meshes(force=False)` skips redundant deformation & GPU uploads."""
    ch = Character3D.from_preset("businessman", subdiv_levels=0, include_garment=False, include_hair=False)
    ren = Character3DRenderer(ch)

    deform_calls = {"n": 0}
    orig_deform = ch.deform

    def _counted_deform(*args, **kwargs):
        deform_calls["n"] += 1
        return orig_deform(*args, **kwargs)

    ch.deform = _counted_deform  # type: ignore[method-assign]
    meshes_0, d0 = ren.sync_meshes(n_xpbd_iters=1, force=True)
    assert deform_calls["n"] == 1

    # Camera-only orbit frame: force=False must reuse cached meshes without calling deform()
    meshes_1, d1 = ren.sync_meshes(n_xpbd_iters=1, force=False)
    assert deform_calls["n"] == 1
    assert meshes_1 is meshes_0 and d1 is d0

    # Invalidating cache forces fresh deformation on next sync
    ren.invalidate_geometry_cache()
    _, _ = ren.sync_meshes(n_xpbd_iters=1, force=False)
    assert deform_calls["n"] == 2
    ren.release()


def test_resolve_target_and_viewer_event_handling(tmp_path: Path) -> None:
    """Verifies target resolution (preset, DNA JSON, client) and headless event handling."""
    dna_path = tmp_path / "hero_test.json"
    CharacterDNA.from_config(CharacterPresets.scientist()).save_json(str(dna_path))

    r_preset = resolve_character_target("businessman", subdiv_levels=0, include_garment=False, include_hair=False)
    assert isinstance(r_preset.character, Character3D) and r_preset.label == "businessman"

    r_dna = resolve_character_target(str(dna_path), subdiv_levels=0, include_garment=False, include_hair=False)
    assert r_dna.watch_path is not None and Path(r_dna.watch_path).resolve() == dna_path.resolve()
    assert callable(r_dna.reloader)

    r_client = resolve_character_target("flavia:flavia", subdiv_levels=0, include_garment=False, include_hair=False)
    assert r_client.watch_path is not None and r_client.watch_path.endswith("characters.py")

    viewer = CharacterViewer3D(
        "businessman",
        config=CharacterViewerConfig(subdiv_levels=0, n_xpbd_iters=1),
        include_garment=False,
        include_hair=False,
    )
    viewer._geometry_dirty = False
    viewer._frame_dirty = False

    # Simulate mouse drag orbit -> marks only _frame_dirty, NOT _geometry_dirty
    assert viewer.handle_event(SimpleNamespace(type=_DummyWin.MOUSEBUTTONDOWN, button=1), 960, 960, win_mod=_DummyWin, mods_override=0)
    assert viewer.handle_event(SimpleNamespace(type=_DummyWin.MOUSEMOTION, rel=(120, -40)), 960, 960, win_mod=_DummyWin)
    assert viewer.handle_event(SimpleNamespace(type=_DummyWin.MOUSEBUTTONUP, button=1), 960, 960, win_mod=_DummyWin)
    assert viewer._frame_dirty is True
    assert viewer._geometry_dirty is False
    assert viewer.camera.azimuth_deg != 0.0

    # Preset 4 -> back view (180 deg)
    assert viewer.handle_event(SimpleNamespace(type=_DummyWin.KEYDOWN, key=_DummyWin.K_4, mod=0, unicode="4"), 960, 960, win_mod=_DummyWin)
    assert viewer.camera.azimuth_deg == 180.0

    # Pose cycle -> marks _geometry_dirty
    assert viewer.handle_event(SimpleNamespace(type=_DummyWin.KEYDOWN, key=_DummyWin.K_p, mod=0, unicode="p"), 960, 960, win_mod=_DummyWin)
    assert viewer._geometry_dirty is True

    # Escape -> returns False to close viewer
    assert viewer.handle_event(SimpleNamespace(type=_DummyWin.KEYDOWN, key=_DummyWin.K_ESCAPE, mod=0, unicode=""), 960, 960, win_mod=_DummyWin) is False


def test_cli_character_subcommand_parser() -> None:
    """Verifies `python -m engine character` parser options."""
    from engine.cli import build_parser

    parser = build_parser()
    args = parser.parse_args(["character", "flavia:flavia", "--mode", "head_closeup", "--watch", "--spin", "--shadows"])
    assert args.subcommand == "character"
    assert args.target == "flavia:flavia"
    assert args.mode == "head_closeup"
    assert args.watch is True
    assert args.spin is True
    assert args.shadows is True


def test_joint_inspector_anatomical_bends_mirror_sweep_and_panel_ui() -> None:
    """Verifies JointInspectorState anatomical axes, ROM clamps, L/R mirror, auto-sweep, and clickable panel UI."""
    from engine.characters import JointInspectorState
    from engine.characters.three_d.manifold import BONE_INDEX

    ch = Character3D.from_preset("businessman", subdiv_levels=0, include_garment=False, include_hair=False)
    rp = ch.rest_pose

    ji = JointInspectorState(panel_visible=True)
    ji.select_joint("thigh_L")
    assert ji.set_angle("thigh_L", 0, 200.0) == 135.0
    assert ji.set_angle("thigh_L", 0, 90.0) == 90.0
    ji.select_joint("shin_L")
    assert ji.set_angle("shin_L", 0, -25.0) == 0.0
    assert ji.set_angle("shin_L", 0, 90.0) == 90.0

    ch.reset_pose()
    ji.apply_to_pose(ch.pose, rp)
    d = ch.deform(include_garment=False, include_hair=False)
    assert float(d.posed_heads[BONE_INDEX["shin_L"], 2] - d.posed_heads[BONE_INDEX["thigh_L"], 2]) > 35.0
    assert float(d.posed_heads[BONE_INDEX["foot_L"], 1]) < float(d.posed_heads[BONE_INDEX["shin_L"], 1]) - 30.0

    ji.reset_all()
    ji.mirror_lr = True
    ji.select_joint("lower_arm_L")
    ji.set_angle("lower_arm_L", 0, 90.0)
    ch.reset_pose()
    ji.apply_to_pose(ch.pose, rp)
    d_arm = ch.deform(include_garment=False, include_hair=False)
    assert float(d_arm.posed_heads[BONE_INDEX["hand_L"], 2] - d_arm.posed_heads[BONE_INDEX["lower_arm_L"], 2]) > 20.0
    assert float(d_arm.posed_heads[BONE_INDEX["hand_R"], 2] - d_arm.posed_heads[BONE_INDEX["lower_arm_R"], 2]) > 20.0

    ji.reset_all()
    ji.mirror_lr = True
    ji.select_joint("thigh_L")
    ji.set_angle("thigh_L", 0, 65.0)
    assert abs(ji.get_angles("thigh_R")[0] - 65.0) < 1e-5
    assert ji.has_bone_override("thigh_L") and ji.has_bone_override("thigh_R")

    ji.auto_sweep = True
    assert ji.step_sweep(0.25) is True
    assert -32.0 <= ji.get_angles("thigh_L")[0] <= 135.0
    ji.reset_all()
    assert not ji.has_any_override() and ji.auto_sweep is False

    viewer = CharacterViewer3D(
        "businessman",
        config=CharacterViewerConfig(subdiv_levels=0, n_xpbd_iters=1, pose="sit", show_joints=True),
        include_garment=False,
        include_hair=False,
    )
    assert viewer.joints.panel_visible is True
    assert viewer._pose_idx == 6

    assert viewer.handle_event(SimpleNamespace(type=_DummyWin.KEYDOWN, key=ord("8"), mod=0, unicode="8"), 960, 960, win_mod=_DummyWin)
    assert viewer.camera.pan_offset[1] < 0.0 and viewer.camera.distance_scale < 0.6
    assert viewer.handle_event(SimpleNamespace(type=_DummyWin.KEYDOWN, key=ord("9"), mod=0, unicode="9"), 960, 960, win_mod=_DummyWin)
    assert viewer.camera.pan_offset[1] < -30.0

    viewer._geometry_dirty = False
    viewer.joints.select_joint("pelvis")
    assert viewer.handle_event(SimpleNamespace(type=_DummyWin.KEYDOWN, key=1073741906, mod=0, unicode=""), 960, 960, win_mod=_DummyWin)
    assert viewer._geometry_dirty is True
    assert abs(viewer.joints.get_angles("pelvis")[0] - 5.0) < 1e-4

    viewer._rebuild_panel_hit_zones(960, 960)
    sx0, sy0, sx1, sy1 = viewer._slider_rects[0]
    click_x, click_y = sx0 + 0.75 * (sx1 - sx0), 0.5 * (sy0 + sy1)
    az_before = viewer.camera.azimuth_deg
    assert viewer.handle_event(SimpleNamespace(type=_DummyWin.MOUSEBUTTONDOWN, button=1, pos=(click_x, click_y)), 960, 960, win_mod=_DummyWin, mods_override=0)
    assert viewer._dragging_orbit is False
    assert viewer._dragging_slider_axis == 0
    assert viewer.handle_event(SimpleNamespace(type=_DummyWin.MOUSEMOTION, rel=(20, 0), pos=(sx1, click_y)), 960, 960, win_mod=_DummyWin)
    assert viewer.camera.azimuth_deg == az_before
    assert abs(viewer.joints.get_angles("pelvis")[0] - 45.0) < 1e-3
    assert viewer.handle_event(SimpleNamespace(type=_DummyWin.MOUSEBUTTONUP, button=1, pos=(sx1, click_y)), 960, 960, win_mod=_DummyWin)
    assert viewer._dragging_slider_axis is None

    assert viewer.handle_event(SimpleNamespace(type=_DummyWin.KEYDOWN, key=ord("f"), mod=0, unicode="f"), 960, 960, win_mod=_DummyWin)
    assert viewer._anim_paused is True
    ph0 = viewer._anim_phase
    assert viewer.handle_event(SimpleNamespace(type=_DummyWin.KEYDOWN, key=ord("."), mod=0, unicode="."), 960, 960, win_mod=_DummyWin)
    assert abs(((viewer._anim_phase - ph0) % 1.0) - 0.04) < 1e-5

    from engine.cli import build_parser

    args = build_parser().parse_args(["character", "businessman", "--pose", "sit", "--joints"])
    assert args.pose == "sit" and args.joints is True


def test_viewer_slide_pan_modes_toolbar_keyboard_and_wheel() -> None:
    """Verifies screen-space sliding math, Slide/Orbit drag toggle, toolbar buttons, Ctrl+Arrows, & Shift/Alt+Scroll."""
    # 1. Exact screen-space pan math at non-zero elevation (orthogonal to view direction) & reset_pan()
    cam = OrbitCameraState(azimuth_deg=35.0, elevation_deg=40.0, distance_scale=0.6)
    cam.pan(dx_px=100.0, dy_px=80.0, viewport_h=960, ref_span=165.0)
    az, el = np.radians(cam.azimuth_deg), np.radians(cam.elevation_deg)
    view_dir = np.array([np.cos(el) * np.sin(az), np.sin(el), np.cos(el) * np.cos(az)], dtype=np.float64)
    pan_vec = np.asarray(cam.pan_offset, dtype=np.float64)
    assert float(np.linalg.norm(pan_vec)) > 5.0
    assert abs(float(np.dot(pan_vec, view_dir))) < 1e-6, "Screen-space slide drifted along view depth axis"
    cam.reset_pan()
    assert cam.pan_offset == (0.0, 0.0, 0.0) and cam.azimuth_deg == 35.0 and cam.distance_scale == 0.6

    viewer = CharacterViewer3D(
        "businessman",
        config=CharacterViewerConfig(subdiv_levels=0, n_xpbd_iters=1),
        include_garment=False,
        include_hair=False,
    )

    # 2. D key toggles Left-Drag into Slide/Pan mode (Left-Drag slides character without orbiting!)
    assert viewer.camera.drag_mode == "orbit"
    assert viewer.handle_event(SimpleNamespace(type=_DummyWin.KEYDOWN, key=ord("d"), mod=0, unicode="d"), 960, 960, win_mod=_DummyWin)
    assert viewer.camera.drag_mode == "pan"
    az0, el0 = viewer.camera.azimuth_deg, viewer.camera.elevation_deg
    assert viewer.handle_event(SimpleNamespace(type=_DummyWin.MOUSEBUTTONDOWN, button=1, pos=(480, 480), mod=0), 960, 960, win_mod=_DummyWin)
    assert viewer._dragging_pan is True and viewer._dragging_orbit is False
    assert viewer.handle_event(SimpleNamespace(type=_DummyWin.MOUSEMOTION, rel=(90, -60), pos=(570, 420)), 960, 960, win_mod=_DummyWin)
    assert viewer.handle_event(SimpleNamespace(type=_DummyWin.MOUSEBUTTONUP, button=1, pos=(570, 420), mod=0), 960, 960, win_mod=_DummyWin)
    assert viewer.camera.azimuth_deg == az0 and viewer.camera.elevation_deg == el0
    assert viewer.camera.pan_offset[0] < -5.0 and viewer.camera.pan_offset[1] < -5.0

    # 3. 0 key re-centers slide offset cleanly without resetting angle/zoom
    viewer.camera.azimuth_deg = 45.0
    viewer.camera.zoom(2.0)
    z_keep = viewer.camera.distance_scale
    assert viewer.handle_event(SimpleNamespace(type=_DummyWin.KEYDOWN, key=ord("0"), mod=0, unicode="0"), 960, 960, win_mod=_DummyWin)
    assert viewer.camera.pan_offset == (0.0, 0.0, 0.0)
    assert viewer.camera.azimuth_deg == 45.0 and viewer.camera.distance_scale == z_keep

    # 4. Event-embedded Shift modifier (from fixed window.py _on_mouse_button) slides even in Orbit mode!
    assert viewer.handle_event(SimpleNamespace(type=_DummyWin.KEYDOWN, key=ord("d"), mod=0, unicode="d"), 960, 960, win_mod=_DummyWin)
    assert viewer.camera.drag_mode == "orbit"
    assert viewer.handle_event(SimpleNamespace(type=_DummyWin.MOUSEBUTTONDOWN, button=1, pos=(480, 480), mod=_DummyWin.KMOD_SHIFT), 960, 960, win_mod=_DummyWin)
    assert viewer._dragging_pan is True and viewer._dragging_orbit is False
    assert viewer.handle_event(SimpleNamespace(type=_DummyWin.MOUSEMOTION, rel=(60, 40), pos=(540, 520)), 960, 960, win_mod=_DummyWin)
    assert viewer.handle_event(SimpleNamespace(type=_DummyWin.MOUSEBUTTONUP, button=1, pos=(540, 520), mod=_DummyWin.KMOD_SHIFT), 960, 960, win_mod=_DummyWin)
    assert viewer.camera.pan_offset != (0.0, 0.0, 0.0)

    # 5. Ctrl+Arrows keyboard sliding + Shift+Scroll & horizontal scroll sliding + keyboard -/= zoom
    viewer.camera.reset()
    assert viewer.handle_event(SimpleNamespace(type=_DummyWin.KEYDOWN, key=_DummyWin.K_RIGHT, mod=64, unicode=""), 960, 960, win_mod=_DummyWin)
    assert viewer.camera.azimuth_deg == 0.0 and viewer.camera.pan_offset[0] < -1.0
    assert viewer.handle_event(SimpleNamespace(type=_DummyWin.KEYDOWN, key=1073741906, mod=64, unicode=""), 960, 960, win_mod=_DummyWin)
    assert viewer.camera.pan_offset[1] < -1.0
    y_before_wheel = viewer.camera.pan_offset[1]
    assert viewer.handle_event(SimpleNamespace(type=_DummyWin.MOUSEWHEEL, x=0, y=1, mod=_DummyWin.KMOD_SHIFT), 960, 960, win_mod=_DummyWin)
    assert viewer.camera.pan_offset[1] > y_before_wheel
    d0 = viewer.camera.distance_scale
    assert viewer.handle_event(SimpleNamespace(type=_DummyWin.KEYDOWN, key=ord("="), mod=0, unicode="="), 960, 960, win_mod=_DummyWin)
    assert viewer.camera.distance_scale < d0

    # 6. Clickable top-left Orbit / Slide toolbar buttons (headless hit-zone click)
    viewer._rebuild_toolbar_hit_zones(960, 960)
    btn_map = {act: rect for rect, act, _lbl in viewer._toolbar_hit_zones}
    for act_name in ("mode_pan", "slide_right", "slide_up", "reset_pan", "mode_orbit"):
        x0, y0, x1, y1 = btn_map[act_name]
        cx, cy = 0.5 * (x0 + x1), 0.5 * (y0 + y1)
        assert viewer.handle_event(SimpleNamespace(type=_DummyWin.MOUSEBUTTONDOWN, button=1, pos=(cx, cy), mod=0), 960, 960, win_mod=_DummyWin)
        assert viewer._dragging_orbit is False and viewer._dragging_pan is False
        if act_name == "mode_pan":
            assert viewer.camera.drag_mode == "pan"
        elif act_name == "reset_pan":
            assert viewer.camera.pan_offset == (0.0, 0.0, 0.0)
        elif act_name == "mode_orbit":
            assert viewer.camera.drag_mode == "orbit"


def test_bare_body_mode_studio_audit_roster_cycling_and_rom_calisthenics() -> None:
    """Verifies Phase 97 bare_body geometry, quad wireframe extraction, 3-state G cloth cycle, F2 audit, PgUp/PgDn roster, & ROM loop."""
    from engine.characters.three_d.studio_renderer import _extract_quad_wire_indices
    from engine.cli import build_parser

    # 1. Full bare-body Character3D construction & toggling uses Phase 99 welded watertight full-body manifold
    ch_clothed = Character3D.from_preset("businessman", subdiv_levels=0, include_garment=True, include_hair=False)
    ch_bare = Character3D.from_preset("businessman", subdiv_levels=0, bare_body=True, include_hair=False)
    assert ch_bare.bare_body is True and ch_bare.include_garment is False
    assert ch_bare.body.has_welded_legs is True and ch_clothed.body.has_welded_legs is False
    assert ch_bare.body.mesh.boundary_edges == 0 and ch_bare.body.mesh.non_manifold_edges == 0
    sole_clothed = float(ch_clothed.legs.mesh.sim_verts[:, 1].min())
    sole_bare = float(ch_bare.body.mesh.sim_verts[:, 1].min())
    assert abs(sole_bare - sole_clothed) < 1.5, f"Welded bare foot floor level drifted: {sole_bare} vs {sole_clothed}"

    ch_clothed.set_bare_body(True)
    assert ch_clothed.bare_body is True and ch_clothed.include_garment is False and ch_clothed.body.has_welded_legs is True
    ch_clothed.set_bare_body(False)
    assert ch_clothed.bare_body is False and ch_clothed.body.has_welded_legs is False and ch_clothed.legs.bare_mode is False

    # 2. Quad wireframe extraction omits internal quad diagonals (1 quad = 2 tris -> exactly 4 unique boundary edges = 8 indices)
    quad_tris = np.array([[0, 2, 1], [0, 3, 2]], dtype=np.uint32)
    w_idx = _extract_quad_wire_indices(quad_tris)
    assert w_idx is not None and len(w_idx) == 8
    edge_set = {(min(int(w_idx[k]), int(w_idx[k + 1])), max(int(w_idx[k]), int(w_idx[k + 1]))) for k in range(0, len(w_idx), 2)}
    assert edge_set == {(0, 1), (1, 2), (2, 3), (0, 3)}

    # 3. Interactive viewer: 3-state G cloth toggle, F2 audit shader cycle, PgUp/PgDn roster switch preserving state, & ROM calisthenics
    viewer = CharacterViewer3D(
        "businessman",
        config=CharacterViewerConfig(subdiv_levels=0, n_xpbd_iters=1, pose="rom_calisthenics"),
        include_garment=True,
        include_hair=False,
    )
    assert viewer.cloth_mode_label == "FULL"
    assert viewer.shading_audit_mode == "skin"

    # G cycles FULL -> BARE (first press switches to welded bare full-body manifold!) -> NO-TOP -> FULL
    assert viewer.handle_event(SimpleNamespace(type=_DummyWin.KEYDOWN, key=_DummyWin.K_g, mod=0, unicode="g"), 960, 960, win_mod=_DummyWin)
    assert viewer.cloth_mode_label == "BARE" and viewer.character.bare_body is True and viewer.character.body.has_welded_legs is True
    assert viewer.handle_event(SimpleNamespace(type=_DummyWin.KEYDOWN, key=_DummyWin.K_g, mod=0, unicode="g"), 960, 960, win_mod=_DummyWin)
    assert viewer.cloth_mode_label == "NO-TOP" and viewer.character.include_garment is False and viewer.character.bare_body is False
    assert viewer.handle_event(SimpleNamespace(type=_DummyWin.KEYDOWN, key=_DummyWin.K_g, mod=0, unicode="g"), 960, 960, win_mod=_DummyWin)
    assert viewer.cloth_mode_label == "FULL"
    assert viewer.handle_event(SimpleNamespace(type=_DummyWin.KEYDOWN, key=_DummyWin.K_g, mod=0, unicode="g"), 960, 960, win_mod=_DummyWin)
    assert viewer.cloth_mode_label == "BARE" and viewer.character.bare_body is True

    # F2 cycles Skin -> Clay -> Clay+Wire -> Silhouette -> Skin
    assert viewer.handle_event(SimpleNamespace(type=_DummyWin.KEYDOWN, key=_DummyWin.K_F2, mod=0, unicode=""), 960, 960, win_mod=_DummyWin)
    assert viewer.shading_audit_mode == "clay"
    assert viewer.handle_event(SimpleNamespace(type=_DummyWin.KEYDOWN, key=_DummyWin.K_F2, mod=0, unicode=""), 960, 960, win_mod=_DummyWin)
    assert viewer.shading_audit_mode == "clay_wire"

    # Set custom orbit + joint bend, then PgDn to next preset and verify all inspection state persists
    viewer.camera.azimuth_deg = 125.0
    viewer.joints.select_joint("lower_arm_L")
    viewer.joints.set_angle("lower_arm_L", 0, 95.0)
    lbl_before = viewer._resolved.label
    assert viewer.handle_event(SimpleNamespace(type=_DummyWin.KEYDOWN, key=_DummyWin.K_PAGEDOWN, mod=0, unicode=""), 960, 960, win_mod=_DummyWin)
    assert viewer._resolved.label != lbl_before
    assert viewer.character.bare_body is True
    assert viewer.shading_audit_mode == "clay_wire"
    assert abs(viewer.camera.azimuth_deg - 125.0) < 1e-6
    assert abs(viewer.joints.get_angles("lower_arm_L")[0] - 95.0) < 1e-5

    # Verify ROM calisthenics evaluates cleanly across all 5 stages
    viewer.joints.reset_all()
    for ph in (0.11, 0.32, 0.46, 0.70, 0.90):
        viewer._anim_phase = ph
        viewer._apply_current_pose_and_face()
        d_rom = viewer.character.deform(include_garment=False, include_hair=False)
        assert np.all(np.isfinite(d_rom.body_verts)) and len(d_rom.legs_verts) == 0

    # 4. CLI flags --bare and --audit
    args = build_parser().parse_args(["character", "businessman", "--bare", "--audit", "clay_wire", "--pose", "rom_calisthenics", "--joints"])
    assert args.bare is True and args.audit == "clay_wire" and args.pose == "rom_calisthenics" and args.joints is True
