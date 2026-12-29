"""
All Characters Showcase Exporter (PNG / PDF)
Renders all 13 built-in `CharacterPresets` into a high-resolution static PNG or PDF sheet.

Usage:
    python character.py                 # Exports all_characters_showcase.png (1920x1080)
    python character.py --pdf           # Exports all_characters_showcase.pdf (1920x1080)
    python character.py -o roster.png   # Exports to a custom PNG, JPG, WEBP, or PDF path
"""

import argparse
import os
import sys
from dataclasses import replace
from typing import Callable, Dict, List, Optional, Tuple

import skia

ROOT_DIR = os.path.dirname(os.path.abspath(__file__))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

from engine import Camera2D
from engine.characters import (
    CharacterConfig,
    CharacterPresets,
    Expression,
    PuppetCharacter,
    list_client_characters,
    resolve_character_config,
    validate_client_characters,
)
from engine.graphics import GraphicCanvas

_SHOWCASE_ROWS: Tuple[Tuple[float, float, Tuple[Tuple[str, Callable[[], CharacterConfig]], ...]], ...] = (
    (
        -18.0,
        260.0,
        (
            ("software_engineer", CharacterPresets.software_engineer),
            ("businessman", CharacterPresets.businessman),
            ("scientist", CharacterPresets.scientist),
            ("woman_leader", CharacterPresets.woman_leader),
            ("gentleman", CharacterPresets.gentleman),
            ("student", CharacterPresets.student),
            ("aviator", CharacterPresets.aviator),
        ),
    ),
    (
        488.0,
        290.0,
        (
            ("casual", CharacterPresets.casual),
            ("classic_man", CharacterPresets.classic_man),
            ("athlete", CharacterPresets.athlete),
            ("punk", CharacterPresets.punk),
            ("child", CharacterPresets.child),
            ("default", CharacterPresets.default),
        ),
    ),
)


def _rows_for_client(client_name: Optional[str]) -> Tuple[Tuple[float, float, Tuple[Tuple[str, Callable[[], CharacterConfig]], ...]], ...]:
    """Builds showcase layout rows either for a named client roster or all 13 built-in presets."""
    if not client_name:
        return _SHOWCASE_ROWS
    client_chars: Dict[str, CharacterConfig] = list_client_characters(client_name)
    if not client_chars:
        raise ValueError(f"No characters found for client {client_name!r} under clients/{client_name}/_brand/characters.py")
    entries = tuple((name, (lambda c=cfg: c)) for name, cfg in client_chars.items())
    if len(entries) <= 7:
        dx = min(320.0, 1680.0 / max(1, len(entries)))
        return ((235.0, dx, entries),)
    split = (len(entries) + 1) // 2
    row1, row2 = entries[:split], entries[split:]
    return (
        (-18.0, min(290.0, 1680.0 / max(1, len(row1))), row1),
        (488.0, min(290.0, 1680.0 / max(1, len(row2))), row2),
    )


def _make_3d_rig(cfg: CharacterConfig, scale: float, pos: Tuple[float, float]) -> PuppetCharacter:
    """Instantiates a `PuppetCharacter` with 3D body, 3D head, 2.5D shading, and OpenGL enabled."""
    cfg_3d = replace(
        cfg,
        use_gl=True,
        enable_3d_body=True,
        enable_25d=True,
        head_3d=True,
        drop_shadow=True,
    )
    return PuppetCharacter(scale_factor=scale, pos=pos, config=cfg_3d, use_gl=True)


def build_showcase_canvas(
    width: int = 1920,
    height: int = 1080,
    client_name: Optional[str] = None,
    yaw: float = 0.0,
) -> GraphicCanvas:
    """Renders all character presets (or a client's roster) in 3D onto a static `GraphicCanvas`."""
    graphic = GraphicCanvas(width=width, height=height, bg_color=(244, 246, 250))
    cam = Camera2D()
    font_path = os.path.join(ROOT_DIR, "engine", "fonts", "Inter_24pt-Bold.ttf")
    typeface = skia.Typeface.MakeFromFile(font_path) if os.path.exists(font_path) else skia.Typeface("Segoe UI", skia.FontStyle.Bold())
    font = skia.Font(typeface, 19.0)
    label_paint = skia.Paint(Color=skia.ColorSetARGB(255, 38, 44, 58), AntiAlias=True)
    canvas = graphic.canvas

    for floor_y, dx, entries in _rows_for_client(client_name):
        start_x = -0.5 * (len(entries) - 1) * dx
        for idx, (name, factory) in enumerate(entries):
            px = start_x + idx * dx
            rig = _make_3d_rig(factory(), scale=205.0, pos=(px, 0.0))
            foot_y_local = max(rig.body_parts["foot_L"].pos[1], rig.body_parts["foot_R"].pos[1])
            foot_r = rig.body_parts["upper_leg_L"].thickness * 0.50
            rig.pos = (px, floor_y - (foot_y_local + foot_r))
            if yaw != 0.0:
                rig.set_yaw(head_yaw=yaw, body_yaw=yaw)
            rig.update_pose()
            rig.draw(graphic.surface, cam)

            sx_c, sy_floor = rig.resolve_point(px, floor_y, graphic.surface, cam)
            label_y = sy_floor + 32.0
            tw = font.measureText(name)
            canvas.drawString(name, float(sx_c - tw * 0.5), float(label_y), font, label_paint)

    return graphic


def build_poses_canvas(client_name: Optional[str] = None, character_name: Optional[str] = None, width: int = 1920, height: int = 1080) -> GraphicCanvas:
    """Renders 5 check poses (Neutral, Happy, Thinking, Talking, 3/4 Turn) for a character onto a `GraphicCanvas`."""
    graphic = GraphicCanvas(width=width, height=height, bg_color=(244, 246, 250))
    cam = Camera2D()
    font_path = os.path.join(ROOT_DIR, "engine", "fonts", "Inter_24pt-Bold.ttf")
    typeface = skia.Typeface.MakeFromFile(font_path) if os.path.exists(font_path) else skia.Typeface("Segoe UI", skia.FontStyle.Bold())
    font = skia.Font(typeface, 20.0)
    label_paint = skia.Paint(Color=skia.ColorSetARGB(255, 38, 44, 58), AntiAlias=True)
    canvas = graphic.canvas

    poses = (
        ("neutral", Expression.NEUTRAL, 0.0, 0.0, None, False),
        ("happy", Expression.HAPPY, 0.0, 0.0, None, False),
        ("thinking", Expression.THINKING, 0.0, 0.0, None, True),
        ("speaking", Expression.HAPPY, 0.12, 0.05, 0.72, False),
        ("turn_3_4", Expression.NEUTRAL, 0.45, 0.25, None, False),
    )
    floor_y, dx = 285.0, 340.0
    start_x = -0.5 * (len(poses) - 1) * dx
    for idx, (label, expr, h_yaw, b_yaw, mouth_op, use_think_pose) in enumerate(poses):
        px = start_x + idx * dx
        cfg = resolve_character_config(client_name, character_name)
        rig = _make_3d_rig(cfg, scale=255.0, pos=(px, 0.0))
        foot_y_local = max(rig.body_parts["foot_L"].pos[1], rig.body_parts["foot_R"].pos[1])
        foot_r = rig.body_parts["upper_leg_L"].thickness * 0.50
        rig.pos = (px, floor_y - (foot_y_local + foot_r))
        if use_think_pose:
            rig.pose_thinking()
            rig.update(0.0)
        else:
            rig.set_expression(expr, weight=0.0)
            rig.set_yaw(head_yaw=h_yaw, body_yaw=b_yaw)
            if mouth_op is not None:
                rig.set_talk_state(openness=mouth_op, width=1.12, smile=0.22)
            rig.update_pose()
        rig.draw(graphic.surface, cam)

        sx_c, sy_floor = rig.resolve_point(px, floor_y, graphic.surface, cam)
        tw = font.measureText(label)
        canvas.drawString(label, float(sx_c - tw * 0.5), float(sy_floor + 36.0), font, label_paint)

    return graphic


def export_showcase(
    output_path: str = "all_characters_showcase.png",
    as_pdf: bool = False,
    client_name: Optional[str] = None,
    poses_for: Optional[str] = None,
    yaw: float = 0.0,
) -> str:
    """Exports the rendered 3D character sheet (or pose check sheet) to PNG/JPG/WEBP or PDF."""
    if poses_for is not None:
        graphic = build_poses_canvas(client_name=client_name, character_name=(poses_for or None), width=1920, height=1080)
    else:
        graphic = build_showcase_canvas(width=1920, height=1080, client_name=client_name, yaw=yaw)
    ext = os.path.splitext(output_path)[1].lower()
    if as_pdf or ext == ".pdf":
        target = output_path if ext == ".pdf" else os.path.splitext(output_path)[0] + ".pdf"
        out_dir = os.path.dirname(os.path.abspath(target))
        if out_dir:
            os.makedirs(out_dir, exist_ok=True)
        stream = skia.FILEWStream(target)
        doc = skia.PDF.MakeDocument(stream)
        page = doc.beginPage(float(graphic.width), float(graphic.height))
        snap = graphic.surface.surface.makeImageSnapshot()
        page.drawImage(snap, 0.0, 0.0)
        doc.endPage()
        doc.close()
        print(f"[+] Showcase PDF exported: {target} ({graphic.width}x{graphic.height})")
        return target
    return graphic.export(output_path)


def run_client_check_cli(client_name: str, out_dir: Optional[str] = None) -> None:
    """Shared CLI entry point for `clients/<client>/_brand/check_characters.py`."""
    parser = argparse.ArgumentParser(description=f"Validate and export character check sheets for client '{client_name}'.")
    parser.add_argument("--test", action="store_true", help="Run headless validation only (no image/PDF export).")
    parser.add_argument("--view", nargs="?", const="", default=None, help="Open interactive 360-degree 3D studio viewer for default or named client character.")
    parser.add_argument("--watch", action="store_true", help="Auto-reload character on save when used with --view.")
    parser.add_argument("--bare", action="store_true", help="Inspect full bare anatomical 3D body without clothing when used with --view.")
    parser.add_argument("--audit", default="skin", choices=["skin", "clay", "clay_wire", "silhouette"], help="Lookdev audit shader when used with --view.")
    parser.add_argument("--pdf", action="store_true", help="Export check sheet as PDF instead of PNG.")
    parser.add_argument("--poses", nargs="?", const="", default=None, help="Export 5-pose expression/turn sheet for default or named character.")
    parser.add_argument("-o", "--output", default=None, help="Custom output path (.png or .pdf).")
    args = parser.parse_args()

    if args.view is not None:
        from engine.characters.three_d.viewer import preview_character_3d

        target = f"{client_name}:{args.view}" if args.view else client_name
        preview_character_3d(target, watch=bool(args.watch), bare_body=bool(args.bare), shading_audit=str(args.audit))
        return

    validated = validate_client_characters(client_name, render_smoke=True)
    print(f"[✓] Validated {len(validated)} character(s) for '{client_name}': {', '.join(validated)}")
    if args.test:
        return

    base_dir = out_dir or os.getcwd()
    ext = ".pdf" if args.pdf else ".png"
    stem = f"{client_name}_{args.poses or 'default'}_poses" if args.poses is not None else f"{client_name}_characters_check"
    target = args.output or os.path.join(base_dir, f"{stem}{ext}")
    export_showcase(target, as_pdf=args.pdf, client_name=client_name, poses_for=args.poses)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Export all 13 characters (or a client's roster) to a static PNG or PDF, or inspect in 360-degree 3D.")
    parser.add_argument("--view", nargs="?", const="businessman", default=None, help="Launch interactive 360-degree 3D viewer for a preset, client:name, or DNA JSON.")
    parser.add_argument("--watch", action="store_true", help="Hot-reload watched character file on save when using --view.")
    parser.add_argument("--bare", action="store_true", help="Inspect full bare anatomical 3D body without clothing when used with --view.")
    parser.add_argument("--audit", default="skin", choices=["skin", "clay", "clay_wire", "silhouette"], help="Lookdev audit shader when used with --view.")
    parser.add_argument("--pdf", action="store_true", help="Export showcase as a PDF instead of PNG.")
    parser.add_argument("--client", default=None, help="Client slug under clients/<client>/_brand/characters.py.")
    parser.add_argument("--poses", nargs="?", const="", default=None, help="Export 5-pose check sheet for default or named character.")
    parser.add_argument("--yaw", type=float, default=0.0, help="3D yaw rotation in radians for the showcase roster (e.g. 0.45 for 3/4 view).")
    parser.add_argument("-o", "--output", default=None, help="Output file path (.png or .pdf).")
    args = parser.parse_args()

    if args.view is not None:
        from engine.characters.three_d.viewer import preview_character_3d

        target = args.view
        if args.client and ":" not in str(target):
            target = f"{args.client}:{target}" if target != "businessman" else args.client
        preview_character_3d(target, watch=bool(args.watch), bare_body=bool(args.bare), shading_audit=str(args.audit))
        sys.exit(0)

    if args.poses is not None:
        stem = f"{args.client or 'default'}_{args.poses or 'character'}_poses"
    else:
        stem = f"{args.client}_characters_showcase" if args.client else "all_characters_showcase"
    default_out = f"{stem}.pdf" if args.pdf else f"{stem}.png"
    export_showcase(args.output or default_out, as_pdf=args.pdf, client_name=args.client, poses_for=args.poses, yaw=args.yaw)
