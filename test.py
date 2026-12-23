"""
Render comprehensive 3D character hand-pose and turnaround inspection sheets (PNG & PDF).

Usage examples:
    python test.py
    python test.py --character athlete --format both
    python test.py --character punk --format both
    python test.py --character gridnum --outfit suit --format both
    python test.py --character casual --format png
    python test.py --character woman_leader --format pdf --out-dir hand_checks
"""

import argparse
import os
import sys
from dataclasses import replace
from typing import Callable, List, Optional, Sequence, Tuple

import skia

ROOT = os.path.dirname(os.path.abspath(__file__))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from clients.gridnum._brand.characters import host as gridnum_host
from engine import Surface
from engine.characters import CharacterConfig, CharacterPresets, HandPose, PuppetCharacter


DEFAULT_CHARACTER = "casual"

# (label, setup_fn, scale, x_frac, y_frac)
PanelSpec = Tuple[str, Callable[[PuppetCharacter], None], float, float, float]


def resolve_character(name: str = DEFAULT_CHARACTER, outfit: str = "suit") -> Tuple[str, CharacterConfig]:
    """Resolves a client character or built-in preset name to `(slug, CharacterConfig)`."""
    key = (name or DEFAULT_CHARACTER).strip().lower().replace("-", "_").replace(" ", "_")
    if key in ("gridnum", "gridnum_host", "gridnum_suit", "host"):
        eff_outfit = "suit" if key == "gridnum_suit" else outfit
        cfg = gridnum_host(outfit=eff_outfit)
        return f"gridnum_{eff_outfit}", replace(cfg, enable_3d_body=True, enable_25d=True)
    if key in ("gridnum_casual", "engineer"):
        cfg = gridnum_host(outfit="casual")
        return "gridnum_casual", replace(cfg, enable_3d_body=True, enable_25d=True)
    if key in ("vest", "tank", "tank_top"):
        cfg = CharacterPresets.get("athlete")
        return "athlete", replace(cfg, enable_3d_body=True, enable_25d=True)
    cfg = CharacterPresets.get(key)
    return key, replace(cfg, enable_3d_body=True, enable_25d=True)


def _apply_pose_mode(mode: str, yaw: float = 0.0) -> Callable[[PuppetCharacter], None]:
    """Returns a callback that configures a `PuppetCharacter` into the requested pose and yaw."""
    def _setup(ch: PuppetCharacter) -> None:
        if mode == "idle":
            ch.animate_idle(0.0)
        elif mode == "explaining":
            ch.pose_explaining()
        elif mode == "point_R":
            ch.pose_pointing("right")
        elif mode == "point_L":
            ch.pose_pointing("left")
        elif mode == "hips":
            ch.pose_hands_on_hips()
        elif mode == "thinking":
            ch.pose_thinking()
        elif mode == "waving":
            ch.pose_waving("right")
        elif mode == "crossed":
            ch.pose_crossed_arms()
        elif mode == "fist_hang":
            ch.animate_idle(0.0)
            ch.hand_pose_L = HandPose.FIST
            ch.hand_pose_R = HandPose.FIST
        ch.update_pose()
        if yaw != 0.0:
            ch.body_yaw = yaw
    return _setup


def _make_char(cfg: CharacterConfig, scale: float, x: float, y: float) -> PuppetCharacter:
    """Instantiates a 3D-enabled `PuppetCharacter` at screen `(x, y)`."""
    ch = PuppetCharacter(scale_factor=scale, config=cfg, use_gl=True)
    ch.x = x
    ch.y = y
    return ch


def _draw_text(
    canvas: skia.Canvas,
    text: str,
    x: float,
    y: float,
    size: float = 20.0,
    color: Tuple[int, int, int] = (28, 38, 58),
    bold: bool = True,
) -> None:
    """Draws crisp anti-aliased text on a Skia canvas."""
    style = skia.FontStyle.Bold() if bold else skia.FontStyle.Normal()
    font = skia.Font(skia.Typeface("Arial", style), size)
    paint = skia.Paint(Color=skia.Color(*color), AntiAlias=True)
    canvas.drawString(text, x, y, font, paint)


def _render_sheet(
    title: str,
    subtitle: str,
    cfg: CharacterConfig,
    panels: Sequence[PanelSpec],
    start_idx: int = 1,
    res_scale: float = 1.0,
) -> Surface:
    """Renders a 4x2 grid sheet at `1920*res_scale x 1080*res_scale` so 3D GL coordinates stay 1:1."""
    s = float(res_scale)
    sheet_w, sheet_h = int(round(1920 * s)), int(round(1080 * s))
    header_h = 74.0 * s
    cols, rows = 4, 2
    surf = Surface(sheet_w, sheet_h, transparent=False)
    canvas = surf.canvas
    canvas.clear(skia.Color(235, 240, 247))

    hdr_paint = skia.Paint(Color=skia.Color(24, 34, 54), AntiAlias=True)
    canvas.drawRect(skia.Rect.MakeXYWH(0, 0, sheet_w, header_h), hdr_paint)
    _draw_text(canvas, title, 28.0 * s, 34.0 * s, size=24.0 * s, color=(244, 248, 255), bold=True)
    _draw_text(canvas, subtitle, 28.0 * s, 60.0 * s, size=15.0 * s, color=(175, 195, 224), bold=False)

    pad = 14.0 * s
    pill_h = 38.0 * s
    cw = (sheet_w - pad * (cols + 1)) / cols
    ch_h = (sheet_h - header_h - pad * (rows + 1)) / rows

    card_bg = skia.Paint(Color=skia.Color(246, 249, 253), AntiAlias=True)
    card_border = skia.Paint(
        Color=skia.Color(200, 210, 226),
        Style=skia.Paint.kStroke_Style,
        StrokeWidth=2.0 * s,
        AntiAlias=True,
    )
    pill_bg = skia.Paint(Color=skia.Color(226, 234, 245), AntiAlias=True)

    for idx, (label, setup_fn, scale, x_frac, y_frac) in enumerate(panels):
        c, r = idx % cols, idx // cols
        px0 = pad + c * (cw + pad)
        py0 = header_h + pad + r * (ch_h + pad)
        rect = skia.Rect.MakeXYWH(px0, py0, cw, ch_h)
        rrect = skia.RRect.MakeRectXY(rect, 12.0 * s, 12.0 * s)

        canvas.drawRRect(rrect, card_bg)
        canvas.save()
        canvas.clipRRect(rrect, doAntiAlias=True)

        eff_scale = scale * s
        cx = px0 + cw * 0.5 + x_frac * eff_scale
        cy = py0 + pill_h + (ch_h - pill_h) * 0.5 + y_frac * eff_scale
        ch = _make_char(cfg, scale=eff_scale, x=cx, y=cy)
        setup_fn(ch)
        ch.draw(surf)

        canvas.drawRect(skia.Rect.MakeXYWH(px0, py0, cw, pill_h), pill_bg)
        _draw_text(canvas, f"{start_idx + idx:02d}. {label}", px0 + 14.0 * s, py0 + 25.0 * s, size=16.0 * s, color=(28, 38, 58), bold=True)
        canvas.restore()
        canvas.drawRRect(rrect, card_border)

    return surf


def _build_page1_panels() -> List[PanelSpec]:
    """Page 1: 8 core full-body poses & yaw turnarounds."""
    return [
        ("Idle — Front", _apply_pose_mode("idle", 0.0), 265.0, 0.0, 0.05),
        ("Idle — 3/4 (yaw=0.55)", _apply_pose_mode("idle", 0.55), 265.0, 0.0, 0.05),
        ("Idle — Side (yaw=1.20)", _apply_pose_mode("idle", 1.20), 265.0, 0.0, 0.05),
        ("Explaining (OPEN)", _apply_pose_mode("explaining", 0.0), 265.0, 0.0, 0.05),
        ("Pointing Right (POINT)", _apply_pose_mode("point_R", 0.0), 235.0, -0.25, 0.05),
        ("Pointing Left (POINT)", _apply_pose_mode("point_L", 0.0), 235.0, +0.25, 0.05),
        ("Hands on Hips (FIST)", _apply_pose_mode("hips", 0.0), 265.0, 0.0, 0.05),
        ("Thinking (THINKING)", _apply_pose_mode("thinking", 0.0), 265.0, 0.0, 0.05),
    ]


def _build_page2_panels() -> List[PanelSpec]:
    """Page 2: Action poses + zoomed idle & open hands."""
    z = 620.0
    return [
        ("Waving Right (OPEN)", _apply_pose_mode("waving", 0.0), 255.0, -0.07, 0.12),
        ("Crossed Arms (RELAXED)", _apply_pose_mode("crossed", 0.0), 265.0, 0.0, 0.05),
        ("Hanging Fist — Front", _apply_pose_mode("fist_hang", 0.0), 265.0, 0.0, 0.05),
        ("Hanging Fist — 3/4", _apply_pose_mode("fist_hang", 0.55), 265.0, 0.0, 0.05),
        ("Idle Sideways — Front (Zoom)", _apply_pose_mode("idle", 0.0), z, 0.0, -0.28),
        ("Idle Sideways — 3/4 (Zoom)", _apply_pose_mode("idle", 0.55), z, 0.0, -0.28),
        ("Idle Sideways — Side (Zoom)", _apply_pose_mode("idle", 1.20), z, 0.0, -0.28),
        ("Explaining Hands (Zoom)", _apply_pose_mode("explaining", 0.0), 550.0, 0.0, -0.28),
    ]


def _build_page3_panels() -> List[PanelSpec]:
    """Page 3: Zoomed gesture hands, thumbs & closed fists."""
    z = 620.0
    return [
        ("Pointing Right Hand (Zoom)", _apply_pose_mode("point_R", 0.0), z, -0.74, +0.19),
        ("Pointing Left Hand (Zoom)", _apply_pose_mode("point_L", 0.0), z, +0.74, +0.19),
        ("Waving Hand (Zoom)", _apply_pose_mode("waving", 0.0), 535.0, -0.28, +0.57),
        ("Thinking Chin Fist (Zoom)", _apply_pose_mode("thinking", 0.0), z, +0.02, +0.24),
        ("Hips Closed Fists (Zoom)", _apply_pose_mode("hips", 0.0), z, 0.0, -0.18),
        ("Hanging Fist Front (Zoom)", _apply_pose_mode("fist_hang", 0.0), z, 0.0, -0.27),
        ("Hanging Fist 3/4 (Zoom)", _apply_pose_mode("fist_hang", 0.55), z, 0.0, -0.27),
        ("Crossed Arms Hands (Zoom)", _apply_pose_mode("crossed", 0.0), 590.0, 0.0, -0.02),
    ]


def export_pdf(pages: Sequence[Surface], out_pdf_path: str) -> None:
    """Writes rendered `Surface` pages into a multi-page landscape Skia PDF document."""
    stream = skia.FILEWStream(out_pdf_path)
    doc = skia.PDF.MakeDocument(stream)
    for surf in pages:
        w, h = float(surf.width), float(surf.height)
        pdf_canvas = doc.beginPage(w, h)
        img = surf.skia_surface.makeImageSnapshot()
        pdf_canvas.drawImageRect(
            img,
            skia.Rect.MakeWH(w, h),
            skia.SamplingOptions(skia.FilterMode.kLinear, skia.MipmapMode.kLinear),
        )
        doc.endPage()
    doc.close()


def _build_head_3d_turnaround_panels() -> List[PanelSpec]:
    """Page 1 for `--head-3d`: 8-angle 360-deg sculpted 3D head turnaround + Thinking chin Z-buffer."""
    def _yaw_setup(byaw: float, hyaw: float, is_back: bool = False, mode: str = "idle"):
        def _fn(ch: PuppetCharacter) -> None:
            _apply_pose_mode(mode, 0.0)(ch)
            ch.config = replace(ch.config, direction_back=is_back)
            ch._body_yaw = byaw
            ch._head_yaw = hyaw
        return _fn

    z = 560.0
    return [
        ("Front (0 deg)",       _yaw_setup(0.0,   0.00), z, 0.0, 0.76),
        ("1/4 Left (-22 deg)",  _yaw_setup(-0.45, -0.50), z, 0.0, 0.76),
        ("3/4 Left (-45 deg)",  _yaw_setup(-0.90, -1.00), z, 0.0, 0.76),
        ("Profile Left (-88)",  _yaw_setup(-1.70, -1.96), z, 0.0, 0.76),
        ("Back View (180 deg)", _yaw_setup(0.0,   0.00, is_back=True), z, 0.0, 0.76),
        ("Profile Right (+88)", _yaw_setup(+1.70, +1.96), z, 0.0, 0.76),
        ("3/4 Right (+45 deg)", _yaw_setup(+0.90, +1.00), z, 0.0, 0.76),
        ("Thinking 3D Z-Buf",   _yaw_setup(+0.08, +0.12, mode="thinking"), 440.0, 0.0, 0.45),
    ]


def _render_head_3d_archetype_sheet(
    title: str,
    subtitle: str,
    base_cfg: CharacterConfig,
    res_scale: float = 1.0,
) -> Surface:
    """Page 2 for `--head-3d`: all 5 FaceShapes + Woman Leader, Athlete, and Child close-ups."""
    from engine.characters.types import FaceShape

    s = float(res_scale)
    sheet_w, sheet_h = int(round(1920 * s)), int(round(1080 * s))
    surf = Surface(sheet_w, sheet_h)
    canvas = surf.canvas
    canvas.clear(skia.Color(255, 255, 255))

    header_h = 74.0 * s
    canvas.drawRect(skia.Rect.MakeWH(sheet_w, header_h), skia.Paint(Color=skia.Color(15, 23, 42)))
    _draw_text(canvas, title, 28.0 * s, 34.0 * s, size=24.0 * s, color=(255, 255, 255), bold=True)
    _draw_text(canvas, subtitle, 28.0 * s, 58.0 * s, size=14.0 * s, color=(180, 198, 224), bold=False)

    cards = [
        ("09. FaceShape: OVAL",    replace(base_cfg, face_shape=FaceShape.OVAL, head_3d=True),    0.0),
        ("10. FaceShape: ROUND",   replace(base_cfg, face_shape=FaceShape.ROUND, head_3d=True),   0.0),
        ("11. FaceShape: SQUARE",  replace(base_cfg, face_shape=FaceShape.SQUARE, head_3d=True),  0.0),
        ("12. FaceShape: DIAMOND", replace(base_cfg, face_shape=FaceShape.DIAMOND, head_3d=True), 0.0),
        ("13. FaceShape: HEART",   replace(base_cfg, face_shape=FaceShape.HEART, head_3d=True),   0.0),
        ("14. Woman Leader 3/4",   replace(CharacterPresets.woman_leader(), head_3d=True),        0.65),
        ("15. Athlete Stocky 3/4", replace(CharacterPresets.athlete(), head_3d=True),             0.65),
        ("16. Child Proportions",  replace(CharacterPresets.child(), head_3d=True),               0.0),
    ]

    pad = 14.0 * s
    pill_h = 38.0 * s
    cols, rows = 4, 2
    cw = (sheet_w - pad * (cols + 1)) / cols
    ch_h = (sheet_h - header_h - pad * (rows + 1)) / rows
    card_bg = skia.Paint(Color=skia.Color(246, 249, 253), AntiAlias=True)
    card_border = skia.Paint(Color=skia.Color(200, 210, 226), Style=skia.Paint.kStroke_Style, StrokeWidth=2.0 * s, AntiAlias=True)
    pill_bg = skia.Paint(Color=skia.Color(226, 234, 245), AntiAlias=True)

    for idx, (lbl, c_cfg, hy_v) in enumerate(cards):
        c, r = idx % cols, idx // cols
        px0 = pad + c * (cw + pad)
        py0 = header_h + pad + r * (ch_h + pad)
        rect = skia.Rect.MakeXYWH(px0, py0, cw, ch_h)
        rrect = skia.RRect.MakeRectXY(rect, 12.0 * s, 12.0 * s)
        canvas.drawRRect(rrect, card_bg)
        canvas.save()
        canvas.clipRRect(rrect, doAntiAlias=True)
        sc = (560.0 if idx < 7 else 660.0) * s
        cx = px0 + cw * 0.5
        y_off_sc = 0.54 if idx == 7 else 0.76
        cy = py0 + pill_h + (ch_h - pill_h) * 0.5 + y_off_sc * sc
        ch = _make_char(c_cfg, scale=sc, x=cx, y=cy)
        _apply_pose_mode("idle", 0.0)(ch)
        ch._body_yaw = hy_v * 0.75
        ch._head_yaw = hy_v
        ch.draw(surf)
        canvas.drawRect(skia.Rect.MakeXYWH(px0, py0, cw, pill_h), pill_bg)
        _draw_text(canvas, lbl, px0 + 14.0 * s, py0 + 25.0 * s, size=16.0 * s, color=(28, 38, 58), bold=True)
        canvas.restore()
        canvas.drawRRect(rrect, card_border)
    return surf


def generate_hand_pose_report(
    character: str = DEFAULT_CHARACTER,
    outfit: str = "suit",
    fmt: str = "both",
    out_dir: str = "hand_checks",
    bare_body: bool = False,
    layered: bool = True,
    sleeve_length: str = "auto",
    head_3d: bool = False,
    is_4k: bool = False,
) -> List[str]:
    """Generates PNG and/or PDF hand-pose inspection sheets for the given character."""
    res_scale = 2.0 if is_4k else 1.0
    res_label = f"{int(round(1920 * res_scale))}x{int(round(1080 * res_scale))}"
    slug, cfg = resolve_character(character, outfit=outfit)
    if sleeve_length and sleeve_length != "auto":
        cfg = replace(cfg, sleeve_length=sleeve_length)
        slug = f"{slug}_{sleeve_length}"
    if bare_body:
        cfg = replace(cfg, bare_body_preview=True, layered_garments=False, head_3d=bool(head_3d))
    else:
        cfg = replace(cfg, layered_garments=bool(layered), head_3d=bool(head_3d))
    out_abs = os.path.abspath(os.path.join(ROOT, out_dir) if not os.path.isabs(out_dir) else out_dir)
    os.makedirs(out_abs, exist_ok=True)
    if head_3d:
        file_tag = f"{slug}_head_3d_turnaround"
        p1 = _render_sheet(
            title=f"Phase-B Bare 3D Head Turnaround — {slug} (Page 1/2: 360-deg Angles & Z-Buffer)",
            subtitle=f"Sculpted 3D Head + Ears + Glossy Eyeballs + Conformal Brows | {res_label} | shared ModernGL depth buffer",
            cfg=cfg,
            panels=_build_head_3d_turnaround_panels(),
            start_idx=1,
            res_scale=res_scale,
        )
        p2 = _render_head_3d_archetype_sheet(
            title=f"Phase-B Bare 3D Head Archetypes — {slug} (Page 2/2: All 5 FaceShapes & BodyTypes)",
            subtitle=f"OVAL, ROUND, SQUARE, DIAMOND, HEART + Woman Leader, Athlete & Child 3D heads | {res_label}",
            base_cfg=cfg,
            res_scale=res_scale,
        )
        written: List[str] = []
        if fmt in ("png", "both"):
            for idx, surf in enumerate((p1, p2), start=1):
                png_path = os.path.join(out_abs, f"{file_tag}_p{idx}.png")
                surf.skia_surface.makeImageSnapshot().save(png_path, skia.kPNG)
                written.append(png_path)
        if fmt in ("pdf", "both"):
            pdf_path = os.path.join(out_abs, f"{file_tag}.pdf")
            export_pdf([p1, p2], pdf_path)
            written.append(pdf_path)
        return written
    if bare_body:
        mode_lbl = "bare_body_phase1 (16-gon/12-gon harmonic)"
        file_tag = f"{slug}_bare_body_poses"
    elif layered:
        slv_tag = f", sleeve={sleeve_length}" if sleeve_length != "auto" else ""
        mode_lbl = f"layered_3d (open-hem {cfg.shirt_style.value}{slv_tag} + XPBD clearance)"
        file_tag = f"{slug}_layered_poses"
    else:
        mode_lbl = f"legacy_monolithic shirt_style={cfg.shirt_style.value}"
        file_tag = f"{slug}_hand_poses"

    p1 = _render_sheet(
        title=f"3D Hand & Pose Sheet — {slug} (Page 1/3: Idle & Core Poses)",
        subtitle=f"{mode_lbl} | {res_label} | full-body turnarounds & key poses",
        cfg=cfg,
        panels=_build_page1_panels(),
        start_idx=1,
        res_scale=res_scale,
    )
    p2 = _render_sheet(
        title=f"3D Hand & Pose Sheet — {slug} (Page 2/3: Action Poses & Idle Hand Zooms)",
        subtitle=f"{mode_lbl} | {res_label} | waving, crossed, fist hang & sideways idle close-ups",
        cfg=cfg,
        panels=_build_page2_panels(),
        start_idx=9,
        res_scale=res_scale,
    )
    p3 = _render_sheet(
        title=f"3D Hand & Pose Sheet — {slug} (Page 3/3: Gesture, Thumb & Fist Close-Ups)",
        subtitle=f"{mode_lbl} | {res_label} | zoomed pointing, waving, thinking, hips & fists",
        cfg=cfg,
        panels=_build_page3_panels(),
        start_idx=17,
        res_scale=res_scale,
    )

    written: List[str] = []
    if fmt in ("png", "both"):
        for idx, surf in enumerate((p1, p2, p3), start=1):
            png_path = os.path.join(out_abs, f"{file_tag}_p{idx}.png")
            surf.skia_surface.makeImageSnapshot().save(png_path, skia.kPNG)
            written.append(png_path)

    if fmt in ("pdf", "both"):
        pdf_path = os.path.join(out_abs, f"{file_tag}.pdf")
        export_pdf([p1, p2, p3], pdf_path)
        written.append(pdf_path)

    return written


def main(argv: Optional[Sequence[str]] = None) -> None:
    parser = argparse.ArgumentParser(description="Render 3D hand-pose & turnaround inspection PNG/PDF sheets.")
    parser.add_argument(
        "--character",
        default=DEFAULT_CHARACTER,
        help=f"Character key ('gridnum', 'gridnum_casual', 'athlete'/'vest', 'punk', or preset: {', '.join(CharacterPresets.list_names())})",
    )
    parser.add_argument("--outfit", default="suit", choices=("suit", "casual"), help="Wardrobe when character is 'gridnum'.")
    parser.add_argument("--format", default="both", choices=("both", "png", "pdf"), help="Output file format.")
    parser.add_argument("--out-dir", default="hand_checks", help="Output directory relative to repo root.")
    parser.add_argument("--bare-body", action="store_true", help="Render Phase-1 bare anatomical 3D body without upper-body clothing.")
    parser.add_argument("--layered", action="store_true", default=True, help="Render layered 3D garment shell over bare body (default).")
    parser.add_argument(
        "--sleeve-length",
        default="auto",
        choices=("auto", "sleeveless", "cap", "short", "three_quarter", "rolled", "long"),
        help="Override decoupled 3D sleeve length on any character/torso style.",
    )
    parser.add_argument(
        "--head-3d",
        action="store_true",
        help="Render Phase-B 2-page 360-deg sculpted bare 3D head turnaround & 5-FaceShape inspection sheet.",
    )
    parser.add_argument(
        "--4k",
        dest="is_4k",
        action="store_true",
        help="Render 4K (3840x2160) sheets instead of 1080p (1920x1080).",
    )
    args = parser.parse_args(argv)

    paths = generate_hand_pose_report(
        character=args.character,
        outfit=args.outfit,
        fmt=args.format,
        out_dir=args.out_dir,
        bare_body=args.bare_body,
        layered=args.layered,
        sleeve_length=args.sleeve_length,
        head_3d=args.head_3d,
        is_4k=args.is_4k,
    )
    for p in paths:
        print("Saved:", p)


if __name__ == "__main__":
    main()
