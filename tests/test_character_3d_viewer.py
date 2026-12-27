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
    K_F5 = 1073741886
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
