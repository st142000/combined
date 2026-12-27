"""
Interactive 360-Degree Native GLFW + ModernGL Studio Viewer (`engine.characters.three_d.viewer`).

Zero-dependency real-time turnaround inspector for `Character3D`, `CharacterConfig`,
`CharacterDNA`, client characters, and built-in presets. Renders directly through
`Character3DRenderer` (exact studio PBR shaders, normal/roughness maps, and 3-point
lighting) with zero imports from `engine.characters.two_d`.
"""

from __future__ import annotations

from dataclasses import dataclass
import gc
import importlib
import math
import os
from pathlib import Path
import sys
import time
from typing import Any, Callable, Dict, Optional, Tuple, Union

try:
    import skia
except (ImportError, OSError):
    skia = None  # type: ignore[assignment]

from ..config import CharacterConfig
from ..dna import CharacterDNA
from ..presets import CharacterPresets
from ..registry import resolve_character_config
from .character import Character3D
from .facial import EXPRESSION_PRESETS_3D, VISEME_BLENDSHAPES
from .locomotion import WalkCycleConfig


_BG_PRESETS: Tuple[Tuple[str, Tuple[int, int, int, int]], ...] = (
    ("Studio Charcoal", (24, 28, 36, 255)),
    ("Neutral Gray", (72, 76, 84, 255)),
    ("Daylight Cyclorama", (236, 240, 246, 255)),
    ("Deep Obsidian", (10, 12, 18, 255)),
)

_VIEW_PRESETS: Dict[str, Tuple[str, float, float, float]] = {
    "front": ("full_body", 0.0, 6.0, 1.0),
    "three_quarter": ("three_quarter", 35.0, 10.0, 1.0),
    "right": ("side_profile", 90.0, 6.0, 1.0),
    "back": ("full_body", 180.0, 6.0, 1.0),
    "left": ("side_profile", -90.0, 6.0, 1.0),
    "head": ("head_closeup", 0.0, 0.0, 1.0),
    "eyes": ("eyes", 0.0, 0.0, 1.0),
}

_POSE_CYCLE: Tuple[str, ...] = ("rest", "idle", "walk_loop", "walk_stride", "sit", "crouch")
_EXPR_CYCLE: Tuple[str, ...] = tuple(
    k for k in (
        "neutral", "happy", "smiling", "thinking", "surprised",
        "angry", "sad", "skeptical", "determined", "wink",
    )
    if k in EXPRESSION_PRESETS_3D
) or ("neutral",)
_VISEME_CYCLE: Tuple[str, ...] = tuple(VISEME_BLENDSHAPES.keys())


@dataclass
class CharacterViewerConfig:
    """Window and initial inspection parameters for `CharacterViewer3D`."""

    width: int = 960
    height: int = 960
    title: Optional[str] = None
    mode: str = "full_body"
    azimuth_deg: float = 0.0
    elevation_deg: float = 6.0
    distance_scale: float = 1.0
    fov_deg: float = 26.0
    ortho: bool = False
    shadows: bool = False
    light_follow_camera: bool = True
    light_azimuth_deg: float = 0.0
    turntable_active: bool = False
    turntable_dps: float = 36.0
    bg_index: int = 0
    show_hud: bool = True
    subdiv_levels: int = 2
    n_xpbd_iters: int = 4
    fps_cap: int = 60
    watch: bool = False
    watch_interval_s: float = 0.30
    snapshot_dir: str = "."


@dataclass
class OrbitCameraState:
    """Pure mathematical 360-degree camera & studio lighting orbit controller."""

    mode: str = "full_body"
    azimuth_deg: float = 0.0
    elevation_deg: float = 6.0
    distance_scale: float = 1.0
    pan_offset: Tuple[float, float, float] = (0.0, 0.0, 0.0)
    fov_deg: float = 26.0
    ortho: bool = False
    shadows: bool = False
    light_follow_camera: bool = True
    light_azimuth_deg: float = 0.0
    turntable_active: bool = False
    turntable_dps: float = 36.0
    bg_index: int = 0
    show_hud: bool = True
    show_help: bool = False

    def effective_light_azimuth_deg(self) -> float:
        """Returns world-space `+Y` rotation (degrees) of the 3-point studio light rig."""
        base = self.azimuth_deg if self.light_follow_camera else 0.0
        return (base + self.light_azimuth_deg) % 360.0

    def orbit(self, dx_px: float, dy_px: float, viewport_w: int = 960, viewport_h: int = 960) -> None:
        """Orbits camera 360 deg horizontally and [-85, +85] deg vertically from mouse drag."""
        scale_x = 360.0 / max(240.0, float(viewport_w))
        scale_y = 180.0 / max(240.0, float(viewport_h))
        self.azimuth_deg = (self.azimuth_deg - float(dx_px) * scale_x) % 360.0
        self.elevation_deg = max(-85.0, min(85.0, self.elevation_deg + float(dy_px) * scale_y))

    def pan(self, dx_px: float, dy_px: float, viewport_h: int = 960, ref_span: float = 160.0) -> None:
        """Pans camera look-at target along view-right and world-up axes."""
        px_to_world = (float(ref_span) * self.distance_scale) / max(200.0, float(viewport_h))
        az = math.radians(self.azimuth_deg)
        right_x, right_z = math.cos(az), -math.sin(az)
        ox, oy, oz = self.pan_offset
        ox -= float(dx_px) * px_to_world * right_x
        oz -= float(dx_px) * px_to_world * right_z
        oy += float(dy_px) * px_to_world
        self.pan_offset = (ox, oy, oz)

    def zoom(self, wheel_y: float) -> None:
        """Zooms smoothly toward/away from target on mouse scroll wheel."""
        factor = 0.88 ** float(wheel_y)
        self.distance_scale = max(0.22, min(3.5, self.distance_scale * factor))

    def orbit_light(self, dx_px: float, viewport_w: int = 960) -> None:
        """Rotates the 3-point studio lighting rig around the character."""
        delta = float(dx_px) * (360.0 / max(240.0, float(viewport_w)))
        self.light_azimuth_deg = (self.light_azimuth_deg + delta) % 360.0

    def step_angle(self, delta_deg: float) -> None:
        """Steps azimuth by an exact increment (e.g. +/-15 or +/-45 deg)."""
        self.azimuth_deg = (self.azimuth_deg + float(delta_deg)) % 360.0

    def step_turntable(self, dt_s: float) -> bool:
        """Advances auto-turntable spin by `dt_s`; returns True if azimuth changed."""
        if not self.turntable_active or dt_s <= 0.0:
            return False
        self.azimuth_deg = (self.azimuth_deg + self.turntable_dps * float(dt_s)) % 360.0
        return True

    def apply_preset(self, preset_key: str) -> None:
        """Jumps cleanly to a named inspection framing preset."""
        mode, az, el, d_scale = _VIEW_PRESETS[preset_key]
        self.mode = mode
        self.azimuth_deg = az % 360.0
        self.elevation_deg = el
        self.distance_scale = d_scale
        self.pan_offset = (0.0, 0.0, 0.0)

    def reset(self) -> None:
        """Resets camera framing, pan, zoom, and light offset to front full-body defaults."""
        self.apply_preset("front")
        self.ortho = False
        self.light_azimuth_deg = 0.0
        self.turntable_active = False


@dataclass
class ResolvedCharacterTarget:
    """Resolved `Character3D` plus label and optional live `--watch` hot-reload metadata."""

    character: Character3D
    label: str
    watch_path: Optional[str] = None
    reloader: Optional[Callable[[], CharacterConfig]] = None


def _client_characters_file(client_name: str) -> Optional[str]:
    clean = str(client_name or "").strip()
    if not clean or "/" in clean or "\\" in clean or ".." in clean:
        return None
    repo_root = Path(__file__).resolve().parents[3]
    for candidate in (
        repo_root / "clients" / clean / "_brand" / "characters.py",
        repo_root / "clients" / clean / "characters.py",
    ):
        if candidate.is_file():
            return str(candidate)
    return None


def _reload_client_config(client_name: str, char_name: Optional[str]) -> CharacterConfig:
    for mod_name in (
        f"clients.{client_name}._brand.characters",
        f"clients.{client_name}.characters",
    ):
        sys.modules.pop(mod_name, None)
    importlib.invalidate_caches()
    return resolve_character_config(client_name, char_name)


def resolve_character_target(
    target: Union[str, Character3D, CharacterConfig, CharacterDNA, Any],
    *,
    client: Optional[str] = None,
    scale_factor: float = 100.0,
    subdiv_levels: int = 2,
    include_garment: bool = True,
    include_hair: bool = True,
) -> ResolvedCharacterTarget:
    """
    Resolves any character source into a standalone `Character3D` + optional hot-reload metadata.

    Accepts:
      - `Character3D` instance
      - `CharacterConfig` or `CharacterDNA`
      - Duck-typed legacy character rig (copies `config` & pose without importing `two_d`)
      - Path to a `.json` `CharacterDNA` file
      - `"client:name"` (e.g. `"flavia:flavia"`, `"gridnum:host"`) or client directory slug
      - Built-in `CharacterPresets` name (e.g. `"businessman"`, `"woman_leader"`)
    """
    if isinstance(target, Character3D):
        return ResolvedCharacterTarget(
            character=target,
            label=getattr(target.config, "name", None) or "Character3D",
        )

    if isinstance(target, CharacterDNA):
        cfg = target.to_config()
        ch = Character3D(
            cfg,
            scale_factor=scale_factor,
            subdiv_levels=subdiv_levels,
            include_garment=include_garment,
            include_hair=include_hair,
        )
        return ResolvedCharacterTarget(
            character=ch,
            label=getattr(target, "name", None) or "CharacterDNA",
        )

    if isinstance(target, CharacterConfig):
        ch = Character3D(
            target,
            scale_factor=scale_factor,
            subdiv_levels=subdiv_levels,
            include_garment=include_garment,
            include_hair=include_hair,
        )
        return ResolvedCharacterTarget(character=ch, label="CharacterConfig")

    # Duck-typed legacy rig support with zero imports from `engine.characters.two_d`
    if hasattr(target, "config") and hasattr(target, "body_parts"):
        ch = Character3D(
            target.config,
            scale_factor=scale_factor,
            subdiv_levels=subdiv_levels,
            include_garment=include_garment,
            include_hair=include_hair,
        )
        ch.copy_pose_from_rig(target)
        return ResolvedCharacterTarget(character=ch, label=type(target).__name__)

    spec = str(target or "businessman").strip()

    # 1. Explicit CharacterDNA JSON file
    if spec.lower().endswith(".json") or os.path.isfile(spec):
        p = str(Path(spec).resolve())
        if not os.path.isfile(p):
            raise FileNotFoundError(f"Character DNA JSON not found: {p}")
        dna = CharacterDNA.load_json(p)
        ch = Character3D(
            dna.to_config(),
            scale_factor=scale_factor,
            subdiv_levels=subdiv_levels,
            include_garment=include_garment,
            include_hair=include_hair,
        )
        return ResolvedCharacterTarget(
            character=ch,
            label=Path(p).stem,
            watch_path=p,
            reloader=lambda path=p: CharacterDNA.load_json(path).to_config(),
        )

    # 2. Explicit "client:name" or `--client` option
    client_slug = client
    char_key: Optional[str] = None
    if ":" in spec:
        client_slug, raw_key = spec.split(":", 1)
        client_slug = client_slug.strip()
        char_key = raw_key.strip() or None
    elif client_slug:
        char_key = spec or None

    if client_slug:
        cfg = resolve_character_config(client_slug, char_key)
        watch_f = _client_characters_file(client_slug)
        lbl = f"{client_slug}:{char_key}" if char_key else f"{client_slug} (default)"
        ch = Character3D(
            cfg,
            scale_factor=scale_factor,
            subdiv_levels=subdiv_levels,
            include_garment=include_garment,
            include_hair=include_hair,
        )
        return ResolvedCharacterTarget(
            character=ch,
            label=lbl,
            watch_path=watch_f,
            reloader=lambda c=client_slug, n=char_key: _reload_client_config(c, n),
        )

    # 3. Built-in CharacterPresets name
    norm_key = spec.lower().replace("-", "_").replace(" ", "_")
    if norm_key in set(CharacterPresets.list_names()):
        cfg = CharacterPresets.get(norm_key)
        ch = Character3D(
            cfg,
            scale_factor=scale_factor,
            subdiv_levels=subdiv_levels,
            include_garment=include_garment,
            include_hair=include_hair,
        )
        return ResolvedCharacterTarget(character=ch, label=norm_key)

    # 4. Bare client directory slug (e.g. "flavia", "gridnum")
    watch_f = _client_characters_file(spec)
    if watch_f is not None:
        cfg = resolve_character_config(spec, None)
        ch = Character3D(
            cfg,
            scale_factor=scale_factor,
            subdiv_levels=subdiv_levels,
            include_garment=include_garment,
            include_hair=include_hair,
        )
        return ResolvedCharacterTarget(
            character=ch,
            label=f"{spec} (default)",
            watch_path=watch_f,
            reloader=lambda c=spec: _reload_client_config(c, None),
        )

    # 5. Let CharacterPresets.get raise a clear list of supported presets
    cfg = CharacterPresets.get(spec)
    ch = Character3D(
        cfg,
        scale_factor=scale_factor,
        subdiv_levels=subdiv_levels,
        include_garment=include_garment,
        include_hair=include_hair,
    )
    return ResolvedCharacterTarget(character=ch, label=spec)


class CharacterViewer3D:
    """Native GLFW + ModernGL 360-degree interactive studio character inspection viewport."""

    def __init__(
        self,
        target: Union[str, Character3D, CharacterConfig, CharacterDNA, Any],
        *,
        client: Optional[str] = None,
        config: Optional[CharacterViewerConfig] = None,
        scale_factor: float = 100.0,
        include_garment: bool = True,
        include_hair: bool = True,
    ) -> None:
        self.cfg = config if config is not None else CharacterViewerConfig()
        self.scale_factor = float(scale_factor)
        self._resolved = resolve_character_target(
            target,
            client=client,
            scale_factor=self.scale_factor,
            subdiv_levels=int(self.cfg.subdiv_levels),
            include_garment=include_garment,
            include_hair=include_hair,
        )
        self.character: Character3D = self._resolved.character
        self.camera = OrbitCameraState(
            mode=self.cfg.mode,
            azimuth_deg=self.cfg.azimuth_deg % 360.0,
            elevation_deg=max(-85.0, min(85.0, float(self.cfg.elevation_deg))),
            distance_scale=max(0.22, min(3.5, float(self.cfg.distance_scale))),
            fov_deg=float(self.cfg.fov_deg),
            ortho=bool(self.cfg.ortho),
            shadows=bool(self.cfg.shadows),
            light_follow_camera=bool(self.cfg.light_follow_camera),
            light_azimuth_deg=float(self.cfg.light_azimuth_deg),
            turntable_active=bool(self.cfg.turntable_active),
            turntable_dps=float(self.cfg.turntable_dps),
            bg_index=int(self.cfg.bg_index) % len(_BG_PRESETS),
            show_hud=bool(self.cfg.show_hud),
        )

        self._pose_idx = 0
        self._expr_idx = 0
        self._viseme_idx = 0
        self._anim_phase = 0.0
        self._geometry_dirty = True
        self._frame_dirty = True
        self._dragging_orbit = False
        self._dragging_pan = False
        self._light_drag_held = False
        self._last_fps = 0.0
        self._status_toast = ""
        self._status_toast_until = 0.0
        self._watch_mtime = self._read_watch_mtime()
        self._last_watch_check = time.perf_counter()
        self._reuse_surface: Optional[Any] = None
        self._hud_font: Optional[Any] = None
        self._hud_font_bold: Optional[Any] = None

    def _read_watch_mtime(self) -> Optional[float]:
        wp = self._resolved.watch_path
        if wp and os.path.isfile(wp):
            try:
                return os.path.getmtime(wp)
            except OSError:
                return None
        return None

    def _set_toast(self, msg: str, duration_s: float = 2.4) -> None:
        self._status_toast = str(msg)
        self._status_toast_until = time.perf_counter() + float(duration_s)
        self._frame_dirty = True

    def _apply_current_pose_and_face(self) -> None:
        pose_name = _POSE_CYCLE[self._pose_idx]
        self.character.reset_pose()
        if pose_name == "idle":
            self.character.pose_idle_3d(phase=self._anim_phase)
        elif pose_name == "walk_loop":
            self.character.pose_walk(self._anim_phase, config=WalkCycleConfig(apply_root_motion=False))
        elif pose_name == "walk_stride":
            self.character.pose_walk(0.25, config=WalkCycleConfig(apply_root_motion=False))
        elif pose_name == "sit":
            self.character.pose_sit(progress=1.0)
        elif pose_name == "crouch":
            self.character.pose_crouch(depth=0.50)

        expr_name = _EXPR_CYCLE[self._expr_idx]
        if expr_name != "neutral":
            self.character.apply_expression_preset(expr_name, include_head_attitude=True)
        viseme = _VISEME_CYCLE[self._viseme_idx]
        if viseme != "X":
            self.character.set_viseme(viseme, 1.0)
        self._geometry_dirty = True
        self._frame_dirty = True

    def reload_character(self) -> bool:
        """Hot-reloads the character from disk while preserving camera & inspection state."""
        if self._resolved.reloader is None:
            self._set_toast("No reloadable source file attached")
            return False
        try:
            new_cfg = self._resolved.reloader()
            old_char = self.character
            new_char = Character3D(
                new_cfg,
                scale_factor=self.scale_factor,
                subdiv_levels=int(self.cfg.subdiv_levels),
                include_garment=old_char.include_garment,
                include_hair=old_char.include_hair,
            )
            old_char.release_gpu()
            self.character = new_char
            self._apply_current_pose_and_face()
            self._watch_mtime = self._read_watch_mtime()
            self._set_toast(f"Reloaded {self._resolved.label}")
            return True
        except Exception as exc:
            self._set_toast(f"Reload error: {exc}", duration_s=4.0)
            return False

    def _poll_watch_file(self, now: float) -> None:
        if not self.cfg.watch or self._resolved.watch_path is None:
            return
        if (now - self._last_watch_check) < self.cfg.watch_interval_s:
            return
        self._last_watch_check = now
        mtime = self._read_watch_mtime()
        if mtime is not None and self._watch_mtime is not None and mtime > self._watch_mtime + 1e-6:
            self.reload_character()

    def _save_snapshot(self, width: int, height: int) -> Optional[str]:
        surf = self.render_frame(width, height, with_hud=False)
        if surf is None:
            return None
        os.makedirs(self.cfg.snapshot_dir, exist_ok=True)
        safe = "".join(c if c.isalnum() or c in ("_", "-") else "_" for c in self._resolved.label).strip("_") or "character"
        fname = f"snapshot_{safe}_az{int(round(self.camera.azimuth_deg))}_el{int(round(self.camera.elevation_deg))}.png"
        out_path = os.path.join(self.cfg.snapshot_dir, fname)
        surf.save(out_path, "png")
        self._set_toast(f"Saved {fname}")
        return out_path

    def _save_turnaround_sheet(self, tile_w: int = 480, tile_h: int = 720) -> Optional[str]:
        if skia is None:
            return None
        from engine.core.surface import Surface

        angles = (0.0, 45.0, 90.0, 180.0)
        sheet = Surface(tile_w * len(angles), tile_h)
        bg = _BG_PRESETS[self.camera.bg_index][1]
        sheet.canvas.clear(skia.ColorSetARGB(bg[3], bg[0], bg[1], bg[2]))
        saved_az = self.camera.azimuth_deg
        try:
            for idx, az in enumerate(angles):
                self.camera.azimuth_deg = az
                tile = self.render_frame(tile_w, tile_h, with_hud=False)
                if tile is not None:
                    sheet.canvas.drawImage(tile.image, float(idx * tile_w), 0.0)
        finally:
            self.camera.azimuth_deg = saved_az
        os.makedirs(self.cfg.snapshot_dir, exist_ok=True)
        safe = "".join(c if c.isalnum() or c in ("_", "-") else "_" for c in self._resolved.label).strip("_") or "character"
        out_path = os.path.join(self.cfg.snapshot_dir, f"turnaround_{safe}.png")
        sheet.save(out_path, "png")
        self._set_toast(f"Saved turnaround_{safe}.png (0/45/90/180)")
        return out_path

    def _draw_hud(self, surf: Any) -> None:
        if not self.camera.show_hud or skia is None:
            return
        from engine.core.font import get_font

        w, h = surf.get_size()
        if self._hud_font is None:
            self._hud_font = get_font("Inter", 13)
            self._hud_font_bold = get_font("Inter", 14, bold=True)
        c = surf.canvas
        bg_pill = skia.Paint(Color=skia.ColorSetARGB(185, 14, 18, 28), AntiAlias=True)
        border = skia.Paint(
            Color=skia.ColorSetARGB(95, 110, 145, 200),
            Style=skia.Paint.kStroke_Style,
            StrokeWidth=1.0,
            AntiAlias=True,
        )
        txt_main = skia.Paint(Color=skia.ColorSetARGB(245, 236, 242, 250), AntiAlias=True)
        txt_dim = skia.Paint(Color=skia.ColorSetARGB(205, 162, 180, 206), AntiAlias=True)
        txt_accent = skia.Paint(Color=skia.ColorSetARGB(255, 86, 214, 255), AntiAlias=True)

        top_r = skia.RRect.MakeRectXY(skia.Rect.MakeXYWH(14.0, 14.0, min(520.0, w - 28.0), 54.0), 10.0, 10.0)
        c.drawRRect(top_r, bg_pill)
        c.drawRRect(top_r, border)
        proj = "ORTHO" if self.camera.ortho else "PERSP"
        lmode = "CAM-LOCK" if self.camera.light_follow_camera else "WORLD"
        watch_tag = "  [WATCH]" if (self.cfg.watch and self._resolved.watch_path) else ""
        line1 = f"{self._resolved.label}  |  {self.camera.mode.upper()}  ({proj}){watch_tag}"
        line2 = (
            f"AZ {self.camera.azimuth_deg:5.1f} deg   EL {self.camera.elevation_deg:+5.1f} deg   "
            f"ZOOM {1.0 / self.camera.distance_scale:4.2f}x   LIGHT {self.camera.light_azimuth_deg:3.0f} ({lmode})"
        )
        c.drawString(line1, 26.0, 35.0, self._hud_font_bold.skia_font, txt_main)
        c.drawString(line2, 26.0, 56.0, self._hud_font.skia_font, txt_accent)

        bot_r = skia.RRect.MakeRectXY(skia.Rect.MakeXYWH(14.0, float(h - 46), float(w - 28), 32.0), 8.0, 8.0)
        c.drawRRect(bot_r, bg_pill)
        c.drawRRect(bot_r, border)
        status = (
            f"Pose: {_POSE_CYCLE[self._pose_idx]}   Expr: {_EXPR_CYCLE[self._expr_idx]}   "
            f"Viseme: {_VISEME_CYCLE[self._viseme_idx]}   "
            f"Garment: {'ON' if self.character.include_garment else 'OFF'}   "
            f"Hair: {'ON' if self.character.include_hair else 'OFF'}   "
            f"Shadows: {'ON' if self.camera.shadows else 'OFF'}"
        )
        c.drawString(status, 24.0, float(h - 25), self._hud_font.skia_font, txt_dim)

        if self._status_toast and time.perf_counter() < self._status_toast_until:
            tr = skia.RRect.MakeRectXY(skia.Rect.MakeXYWH(float(w - 310), 14.0, 296.0, 32.0), 8.0, 8.0)
            c.drawRRect(tr, bg_pill)
            c.drawRRect(tr, border)
            c.drawString(self._status_toast, float(w - 298), 35.0, self._hud_font.skia_font, txt_accent)

        if self.camera.show_help:
            hw, hh = min(560.0, w - 40.0), 310.0
            hx, hy = (w - hw) * 0.5, (h - hh) * 0.5
            hr = skia.RRect.MakeRectXY(skia.Rect.MakeXYWH(hx, hy, hw, hh), 12.0, 12.0)
            c.drawRRect(hr, skia.Paint(Color=skia.ColorSetARGB(228, 12, 16, 24), AntiAlias=True))
            c.drawRRect(hr, border)
            help_lines = (
                "360-DEGREE STUDIO VIEWER CONTROLS",
                "Left Drag: Orbit 360 deg   |  Right / Shift+Left Drag: Pan",
                "Scroll Wheel: Zoom         |  L + Drag (or [ / ]): Orbit Light",
                "1..7: Front / 3/4 / Right / Back / Left / Head / Eyes",
                "Left/Right Arrows: Step +/-15 deg (Shift: +/-45 deg)",
                "Space: Auto-Turntable      |  O: Persp / Ortho   |  K: Light Lock",
                "P: Cycle Pose   |  E: Cycle Expression   |  V: Cycle Viseme",
                "G: Toggle Garment  |  H: Toggle Hair  |  T: Shadows  |  B: Backdrop",
                "S: Save Clean PNG  |  C: 4-Angle Turnaround Sheet  |  F5: Hot-Reload",
                "I: Toggle HUD   |  R: Reset View   |  ?: Close Help   |  Esc: Quit",
            )
            for idx, ln in enumerate(help_lines):
                paint = txt_accent if idx == 0 else txt_main
                fnt = self._hud_font_bold.skia_font if idx == 0 else self._hud_font.skia_font
                c.drawString(ln, hx + 20.0, hy + 30.0 + idx * 28.0, fnt, paint)

    def render_frame(self, width: int, height: int, *, with_hud: bool = True) -> Optional[Any]:
        """Renders the character at the current orbit state; skips geometry sync on camera-only moves."""
        from engine.core.surface import Surface

        w, h = max(128, int(width)), max(128, int(height))
        if self._reuse_surface is None or self._reuse_surface.get_size() != (w, h):
            self._reuse_surface = Surface(w, h)
        bg = _BG_PRESETS[self.camera.bg_index][1]
        out = self.character.render_to_surface(
            width=w,
            height=h,
            mode=self.camera.mode,
            azimuth_deg=self.camera.azimuth_deg,
            elevation_deg=self.camera.elevation_deg,
            fov_deg=self.camera.fov_deg,
            ortho=self.camera.ortho,
            shadows=self.camera.shadows,
            n_xpbd_iters=int(self.cfg.n_xpbd_iters),
            bg_color=bg,
            sync_geometry=self._geometry_dirty,
            target_offset=self.camera.pan_offset,
            distance_scale=self.camera.distance_scale,
            light_azimuth_deg=self.camera.effective_light_azimuth_deg(),
            out_surface=self._reuse_surface if with_hud else None,
        )
        if out is None:
            return None
        self._geometry_dirty = False
        self._frame_dirty = False
        if with_hud:
            self._draw_hud(out)
        return out

    def handle_event(
        self,
        event: Any,
        width: int,
        height: int,
        *,
        win_mod: Optional[Any] = None,
        mods_override: Optional[int] = None,
    ) -> bool:
        """Processes a single `WindowManager` event; returns False to exit viewer."""
        if win_mod is None:
            import engine.core.window as win_mod

        etype = getattr(event, "type", None)
        if etype == win_mod.QUIT:
            return False

        if etype == win_mod.VIDEORESIZE:
            self._frame_dirty = True
            return True

        if etype == win_mod.MOUSEBUTTONDOWN:
            btn = getattr(event, "button", 1)
            mods = mods_override if mods_override is not None else win_mod.window_manager.get_mods()
            if btn == 1 and not (mods & win_mod.KMOD_SHIFT):
                self._dragging_orbit = True
            elif btn in (2, 3) or (btn == 1 and (mods & win_mod.KMOD_SHIFT)):
                self._dragging_pan = True
            return True

        if etype == win_mod.MOUSEBUTTONUP:
            btn = getattr(event, "button", 1)
            if btn == 1:
                self._dragging_orbit = False
                self._dragging_pan = False
            elif btn in (2, 3):
                self._dragging_pan = False
            return True

        if etype == win_mod.MOUSEMOTION:
            dx, dy = getattr(event, "rel", (0, 0))
            if dx == 0 and dy == 0:
                return True
            if self._dragging_orbit:
                if self._light_drag_held:
                    self.camera.orbit_light(dx, viewport_w=width)
                else:
                    self.camera.orbit(dx, dy, viewport_w=width, viewport_h=height)
                self._frame_dirty = True
            elif self._dragging_pan:
                ref = 42.0 if self.camera.mode in ("head_closeup", "eyes") else 165.0
                self.camera.pan(dx, dy, viewport_h=height, ref_span=ref)
                self._frame_dirty = True
            return True

        if etype == win_mod.MOUSEWHEEL:
            wy = getattr(event, "y", 0)
            if wy != 0:
                self.camera.zoom(wy)
                self._frame_dirty = True
            return True

        if etype == win_mod.KEYUP:
            if getattr(event, "key", None) == win_mod.K_l:
                self._light_drag_held = False
            return True

        if etype == win_mod.KEYDOWN:
            key = getattr(event, "key", None)
            mods = getattr(event, "mod", 0)
            shift = bool(mods & win_mod.KMOD_SHIFT)
            uni = getattr(event, "unicode", "")
            if key == win_mod.K_ESCAPE:
                return False
            if key == win_mod.K_l:
                self._light_drag_held = True
                return True
            if uni == "?" or (key == ord("/") and shift):
                self.camera.show_help = not self.camera.show_help
                self._frame_dirty = True
                return True

            preset_keys = {
                win_mod.K_1: "front",
                win_mod.K_2: "three_quarter",
                win_mod.K_3: "right",
                win_mod.K_4: "back",
                win_mod.K_5: "left",
                win_mod.K_6: "head",
                win_mod.K_7: "eyes",
            }
            if key in preset_keys:
                self.camera.apply_preset(preset_keys[key])
                self._frame_dirty = True
            elif key == win_mod.K_SPACE:
                self.camera.turntable_active = not self.camera.turntable_active
                self._frame_dirty = True
            elif key in (win_mod.K_LEFT, win_mod.K_q):
                self.camera.step_angle(-(45.0 if shift else 15.0))
                self._frame_dirty = True
            elif key in (win_mod.K_RIGHT, win_mod.K_w):
                self.camera.step_angle(45.0 if shift else 15.0)
                self._frame_dirty = True
            elif key == win_mod.K_LEFTBRACKET:
                self.camera.light_azimuth_deg = (self.camera.light_azimuth_deg - 15.0) % 360.0
                self._frame_dirty = True
            elif key == win_mod.K_RIGHTBRACKET:
                self.camera.light_azimuth_deg = (self.camera.light_azimuth_deg + 15.0) % 360.0
                self._frame_dirty = True
            elif key == win_mod.K_o:
                self.camera.ortho = not self.camera.ortho
                self._frame_dirty = True
            elif key == win_mod.K_k:
                self.camera.light_follow_camera = not self.camera.light_follow_camera
                self._set_toast(
                    "Lighting: Camera-Follow" if self.camera.light_follow_camera else "Lighting: World-Locked"
                )
            elif key == win_mod.K_t:
                self.camera.shadows = not self.camera.shadows
                self._frame_dirty = True
            elif key == win_mod.K_b:
                self.camera.bg_index = (self.camera.bg_index + 1) % len(_BG_PRESETS)
                self._set_toast(f"Backdrop: {_BG_PRESETS[self.camera.bg_index][0]}")
            elif key == win_mod.K_i:
                self.camera.show_hud = not self.camera.show_hud
                self._frame_dirty = True
            elif key == win_mod.K_r:
                self.camera.reset()
                self._frame_dirty = True
            elif key == win_mod.K_g:
                self.character.include_garment = not self.character.include_garment
                self.character.release_gpu()
                self._geometry_dirty = True
                self._frame_dirty = True
            elif key == win_mod.K_h:
                self.character.include_hair = not self.character.include_hair
                self.character.release_gpu()
                self._geometry_dirty = True
                self._frame_dirty = True
            elif key == win_mod.K_p:
                self._pose_idx = (self._pose_idx + (-1 if shift else 1)) % len(_POSE_CYCLE)
                self._apply_current_pose_and_face()
            elif key == win_mod.K_e:
                self._expr_idx = (self._expr_idx + (-1 if shift else 1)) % len(_EXPR_CYCLE)
                self._apply_current_pose_and_face()
            elif key == win_mod.K_v:
                self._viseme_idx = (self._viseme_idx + (-1 if shift else 1)) % len(_VISEME_CYCLE)
                self._apply_current_pose_and_face()
            elif key == win_mod.K_s:
                self._save_snapshot(width, height)
            elif key == win_mod.K_c:
                self._save_turnaround_sheet()
            elif key == win_mod.K_F5:
                self.reload_character()
            return True

        return True

    def run(self) -> None:
        """Opens the native GLFW studio window and runs the zero-idle 360-degree event loop."""
        import engine.core.window as win

        os.environ.pop("SDL_VIDEODRIVER", None)
        mgr = win.window_manager
        mgr.quit()
        mgr.init()
        title = self.cfg.title or f"3D Character Studio Viewer — {self._resolved.label}"
        mgr.set_title(title)
        mgr.open((int(self.cfg.width), int(self.cfg.height)), resizable=True)

        print(
            f"[3D Viewer] Inspecting '{self._resolved.label}' | "
            "Drag: Orbit 360 | Scroll: Zoom | 1-7: Views | Space: Spin | ?: Help | Esc: Quit"
        )
        clock = win.FrameClock()
        last_t = time.perf_counter()
        running = True

        try:
            while running:
                now = time.perf_counter()
                dt = min(0.1, max(0.0, now - last_t))
                last_t = now

                w, h = max(128, int(mgr.width)), max(128, int(mgr.height))
                for event in mgr.poll_events():
                    if not self.handle_event(event, w, h, win_mod=win):
                        running = False
                        break
                if not running:
                    break

                self._poll_watch_file(now)

                if self.camera.step_turntable(dt):
                    self._frame_dirty = True

                if _POSE_CYCLE[self._pose_idx] in ("walk_loop", "idle"):
                    rate = 0.95 if _POSE_CYCLE[self._pose_idx] == "walk_loop" else 0.35
                    self._anim_phase = (self._anim_phase + dt * rate) % 1.0
                    self._apply_current_pose_and_face()

                if self._frame_dirty or self._geometry_dirty:
                    surf = self.render_frame(w, h, with_hud=True)
                    if surf is not None:
                        mgr.present(surf)
                    clock.tick(max(15, int(self.cfg.fps_cap)))
                    self._last_fps = clock.get_fps()
                else:
                    time.sleep(0.008)
        finally:
            self.character.release_gpu()
            win.quit()
            gc.collect()


def preview_character_3d(
    target: Union[str, Character3D, CharacterConfig, CharacterDNA, Any] = "businessman",
    *,
    client: Optional[str] = None,
    width: int = 960,
    height: int = 960,
    mode: str = "full_body",
    azimuth_deg: float = 0.0,
    elevation_deg: float = 6.0,
    ortho: bool = False,
    shadows: bool = False,
    turntable: bool = False,
    subdiv_levels: int = 2,
    watch: bool = False,
    include_garment: bool = True,
    include_hair: bool = True,
    scale_factor: float = 100.0,
) -> None:
    """One-call launcher for the interactive 360-degree 3D character studio viewer."""
    vcfg = CharacterViewerConfig(
        width=width,
        height=height,
        mode=mode,
        azimuth_deg=azimuth_deg,
        elevation_deg=elevation_deg,
        ortho=ortho,
        shadows=shadows,
        turntable_active=turntable,
        subdiv_levels=subdiv_levels,
        watch=watch,
    )
    viewer = CharacterViewer3D(
        target,
        client=client,
        config=vcfg,
        scale_factor=scale_factor,
        include_garment=include_garment,
        include_hair=include_hair,
    )
    viewer.run()


__all__ = [
    "CharacterViewer3D",
    "CharacterViewerConfig",
    "OrbitCameraState",
    "ResolvedCharacterTarget",
    "preview_character_3d",
    "resolve_character_target",
]
