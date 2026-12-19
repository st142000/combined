"""
Character Yaw & Pose Showcase Tool (`character_pose_test.py`).

Renders zoomed face crops of any character (built-in `CharacterPresets` or client
characters under `clients/<client>/_brand/characters.py`) across multiple head
yaw angles to inspect 2.5D projection, nose/lip/eye alignment, hair, glasses,
and shadow fidelity—or exports the original 13-character thinking-pose sheet.

Usage:
    python character_pose_test.py                                  # Flávia face zoom across 7 yaws -> face_yaw_showcase.png
    python character_pose_test.py -c businessman                   # Inspect any built-in preset (e.g. businessman, woman_leader, child)
    python character_pose_test.py -c flavia,businessman,child      # Multi-row comparison sheet
    python character_pose_test.py -c all                           # Render every discovered character & preset
    python character_pose_test.py -c flavia --zoom 1.45 --open 0.2 --viseme C
    python character_pose_test.py -c flavia --yaws -0.9,-0.45,0,0.45,0.9 --preview
    python character_pose_test.py --thinking                       # Original 13-preset thinking-pose sheet
"""

import argparse
import math
import os
import sys
from typing import Callable, List, Optional, Sequence, Tuple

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
)
from engine.graphics import GraphicCanvas

_DEFAULT_YAWS: Tuple[float, ...] = (-0.95, -0.60, -0.30, 0.00, 0.30, 0.60, 0.95)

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

_PRESET_NAMES: Tuple[str, ...] = (
    "software_engineer", "businessman", "scientist", "woman_leader", "gentleman",
    "student", "aviator", "casual", "classic_man", "athlete", "punk", "child", "default",
)


def _discover_clients() -> List[str]:
    """Lists client folder names under `clients/` that contain `_brand/characters.py`."""
    clients_dir = os.path.join(ROOT_DIR, "clients")
    if not os.path.isdir(clients_dir):
        return []
    found: List[str] = []
    for entry in sorted(os.listdir(clients_dir)):
        if os.path.isfile(os.path.join(clients_dir, entry, "_brand", "characters.py")):
            found.append(entry)
    return found


def resolve_any_character(spec: str) -> Tuple[str, CharacterConfig]:
    """
    Resolves a single character name or `client:variant` spec into `(label, CharacterConfig)`.

    Supports built-in `CharacterPresets`, `clients/<client>/_brand/characters.py` defaults
    (e.g. `flavia`), or explicit `client:character` pairs (e.g. `flavia:keynote`).
    """
    raw = str(spec or "").strip()
    if not raw:
        raw = "flavia"

    if raw.lower().endswith(".json") and os.path.isfile(raw):
        from engine.characters.dna import CharacterDNA

        dna = CharacterDNA.load_json(raw)
        lbl = dna.display_name or dna.character_id or os.path.basename(raw)
        return lbl, dna.to_config(clamp=True)

    if ":" in raw and not os.path.isfile(raw):
        cl_name, ch_name = raw.split(":", 1)
        return raw, resolve_character_config(client_name=cl_name.strip(), character_name=ch_name.strip())

    low = raw.lower()
    if low in _PRESET_NAMES:
        return low, CharacterPresets.get(low)

    clients = _discover_clients()
    if low in clients:
        return low, resolve_character_config(client_name=low)

    for cl_name in clients:
        try:
            avail = [str(n).lower() for n in list_client_characters(cl_name)]
        except Exception:
            avail = []
        if low in avail:
            return f"{cl_name}:{low}", resolve_character_config(client_name=cl_name, character_name=low)

    all_opts = list(_PRESET_NAMES) + clients
    raise ValueError(f"Unknown character '{raw}'. Available presets/clients: {', '.join(all_opts)}")


def expand_character_specs(spec_str: str) -> List[Tuple[str, CharacterConfig]]:
    """Parses comma-separated character specs or `'all'` into resolved `(label, CharacterConfig)` pairs."""
    raw = (spec_str or "flavia").strip()
    if raw.lower() == "all":
        entries: List[Tuple[str, CharacterConfig]] = []
        for cl_name in _discover_clients():
            try:
                for ch_name in list_client_characters(cl_name):
                    lbl = cl_name if str(ch_name).lower() == cl_name else f"{cl_name}:{ch_name}"
                    entries.append((lbl, resolve_character_config(client_name=cl_name, character_name=ch_name)))
            except Exception:
                pass
        for pname in _PRESET_NAMES:
            entries.append((pname, CharacterPresets.get(pname)))
        return entries

    parts = [p.strip() for p in raw.split(",") if p.strip()]
    return [resolve_any_character(p) for p in (parts or ["flavia"])]


def _load_font(size: float, bold: bool = True) -> skia.Font:
    """Loads the workspace Inter font or falls back cleanly to system UI typography."""
    fname = "Inter_24pt-Bold.ttf" if bold else "Inter_24pt-Regular.ttf"
    fpath = os.path.join(ROOT_DIR, "engine", "fonts", fname)
    tf = skia.Typeface.MakeFromFile(fpath) if os.path.exists(fpath) else skia.Typeface(
        "Segoe UI", skia.FontStyle.Bold() if bold else skia.FontStyle.Normal()
    )
    return skia.Font(tf, float(size))


def _resolve_expression(expr_name: str) -> Expression:
    """Maps a case-insensitive expression string onto the `Expression` enum."""
    key = (expr_name or "neutral").strip().upper()
    if hasattr(Expression, key):
        return getattr(Expression, key)
    valid = ", ".join(e.name.lower() for e in Expression)
    raise ValueError(f"Unknown expression '{expr_name}'. Choose from: {valid}")


def build_face_yaw_showcase_canvas(
    characters: Sequence[Tuple[str, CharacterConfig]],
    yaws: Sequence[float] = _DEFAULT_YAWS,
    zoom: float = 1.0,
    expression: Expression = Expression.NEUTRAL,
    mouth_open: Optional[float] = None,
    viseme: Optional[str] = None,
    enable_25d: bool = True,
) -> GraphicCanvas:
    """
    Renders a zoomed multi-yaw face sheet across one or more characters.

    Each card renders the rigged character in high-res offscreen space and crops
    cleanly around the head/face centered dynamically on the transformed skull.
    """
    n_rows = max(1, len(characters))
    n_cols = max(1, len(yaws))
    zoom_eff = max(0.55, min(3.2, float(zoom)))

    pad_x, pad_y, gap_x, gap_y = 32, 26, 16, 18
    header_h = 68
    row_lbl_h = 28
    card_w, card_h = 240, 272
    total_w = pad_x * 2 + n_cols * card_w + max(0, n_cols - 1) * gap_x
    total_h = header_h + pad_y + n_rows * (row_lbl_h + card_h + gap_y) + 12

    graphic = GraphicCanvas(width=total_w, height=total_h, bg_color=(16, 20, 28))
    canvas = graphic.canvas
    font_title = _load_font(22.0, bold=True)
    font_row = _load_font(16.0, bold=True)
    font_yaw = _load_font(14.0, bold=True)
    font_sub = _load_font(13.0, bold=False)

    p_title = skia.Paint(Color=skia.ColorSetARGB(255, 240, 244, 252), AntiAlias=True)
    p_sub = skia.Paint(Color=skia.ColorSetARGB(255, 152, 166, 192), AntiAlias=True)
    p_card_bg = skia.Paint(Color=skia.ColorSetARGB(255, 26, 31, 44), AntiAlias=True)
    p_card_border = skia.Paint(
        Color=skia.ColorSetARGB(255, 58, 70, 96),
        Style=skia.Paint.kStroke_Style,
        StrokeWidth=1.2,
        AntiAlias=True,
    )

    char_summary = ", ".join(lbl for lbl, _ in characters[:4]) + ("..." if len(characters) > 4 else "")
    title_txt = f"Face Yaw Zoom Audit — {char_summary}"
    sub_txt = (
        f"yaws={len(yaws)} ({yaws[0]:+.2f}..{yaws[-1]:+.2f}) | zoom={zoom_eff:.2f}x | "
        f"expr={expression.name.lower()}"
        + (f" | viseme={viseme.upper()}" if viseme else "")
        + (f" | open={mouth_open:.2f}" if mouth_open is not None else "")
    )
    canvas.drawString(title_txt, float(pad_x), 34.0, font_title, p_title)
    canvas.drawString(sub_txt, float(pad_x), 56.0, font_sub, p_sub)

    cam = Camera2D()
    off_canvas = GraphicCanvas(width=1920, height=1080, bg_color=(26, 31, 44))
    y_cursor = float(header_h + 6)

    for cname, orig_cfg in characters:
        cfg = CharacterConfig.from_dict({}, base=orig_cfg)
        cfg.enable_25d = bool(enable_25d)
        rig = PuppetCharacter(scale_factor=760.0, pos=(0.0, 0.0), config=cfg)
        rig.pos = (0.0, -float(rig.body_parts["head"].pos[1]))
        rig.update(0.0)

        meta = f"{cname}   (face={cfg.face_shape.value}, nose={cfg.nose_style}, hair={cfg.hair_style.value})"
        canvas.drawString(meta, float(pad_x), y_cursor + 18.0, font_row, p_title)
        y_cursor += row_lbl_h

        for c_idx, y_raw in enumerate(yaws):
            yv = max(-1.0, min(1.0, float(y_raw)))
            off_canvas.surface.clear((26, 31, 44))
            rig.reset_pose()
            rig.set_expression(expression, force=True)
            rig.set_yaw(head_yaw=yv, body_yaw=0.0)
            if mouth_open is not None or viseme is not None:
                v_code = viseme.upper()[:1] if viseme else "C"
                op_val = float(mouth_open) if mouth_open is not None else 0.22
                rig.set_talk_state(
                    openness=op_val,
                    width=1.0,
                    smile=0.20,
                    viseme_from=v_code,
                    viseme_to=v_code,
                    viseme_blend=0.0,
                )
            rig.update(0.0)
            rig.draw(off_canvas.surface, cam)

            head_part = rig.body_parts["head"]
            hx, hy, sc = head_part.resolve_screen_transform(off_canvas.surface, cam)
            hw_px = rig._head_w * sc
            hh_px = rig._head_h * sc
            # Shift crop focus gently down into mid-face (eyes/nose/mouth) as zoom rises above 1.0x
            midface_bias = hh_px * 0.08 * max(0.0, min(1.0, zoom_eff - 1.0))
            crop_w = max(24.0, (hw_px * 1.48) / zoom_eff)
            crop_h = crop_w * (float(card_h - 32) / float(card_w))
            src = skia.Rect.MakeXYWH(
                float(hx - crop_w * 0.50),
                float(hy + midface_bias - crop_h * 0.48),
                float(crop_w),
                float(crop_h),
            )

            card_x = float(pad_x + c_idx * (card_w + gap_x))
            card_y = float(y_cursor)
            rrect = skia.RRect.MakeRectXY(skia.Rect.MakeXYWH(card_x, card_y, float(card_w), float(card_h)), 12.0, 12.0)
            canvas.drawRRect(rrect, p_card_bg)

            canvas.save()
            canvas.clipRRect(rrect, doAntiAlias=True)
            snap = off_canvas.surface.surface.makeImageSnapshot()
            dst = skia.Rect.MakeXYWH(card_x, card_y, float(card_w), float(card_h - 30))
            canvas.drawImageRect(snap, src, dst, skia.SamplingOptions(skia.FilterMode.kLinear))
            # Subtle bottom label footer bar inside card
            canvas.drawRect(
                skia.Rect.MakeXYWH(card_x, card_y + card_h - 30.0, float(card_w), 30.0),
                skia.Paint(Color=skia.ColorSetARGB(235, 14, 18, 26), AntiAlias=True),
            )
            deg_est = math.degrees(yv * 0.48)
            lbl_yaw = f"yaw {yv:+.2f}  ({deg_est:+.1f}°)"
            tw = font_yaw.measureText(lbl_yaw)
            canvas.drawString(lbl_yaw, card_x + (card_w - tw) * 0.5, card_y + card_h - 10.0, font_yaw, p_title)
            canvas.restore()
            canvas.drawRRect(rrect, p_card_border)

        y_cursor += card_h + gap_y

    return graphic


def _preview_graphic_window(graphic: GraphicCanvas, title: str = "Antigravity Face Yaw Zoom") -> None:
    """Displays a rendered `GraphicCanvas` interactively in a GLFW/ModernGL window until Escape or Q."""
    import engine.core.window as win

    mgr = win.window_manager
    mgr.init()
    try:
        info = mgr.get_display_info()
        mon_w, mon_h = info.current_w, info.current_h
    except (RuntimeError, AttributeError, OSError):
        mon_w, mon_h = 1920, 1080
    fit = min(1.0, max(480, mon_w - 80) / float(graphic.width), max(320, mon_h - 120) / float(graphic.height))
    win_w, win_h = max(480, int(round(graphic.width * fit))), max(270, int(round(graphic.height * fit)))
    mgr.open((win_w, win_h), resizable=True)
    mgr.set_title(title)
    clock = win.FrameClock()
    running = True
    while running:
        clock.tick(60)
        for ev in mgr.poll_events():
            if ev.type == win.QUIT or (ev.type == win.KEYDOWN and ev.key in (win.K_ESCAPE, win.K_q)):
                running = False
                break
        mgr.present(graphic.surface)
    mgr.quit()


def _export_canvas(graphic: GraphicCanvas, output_path: str, as_pdf: bool = False) -> str:
    """Exports a rendered `GraphicCanvas` cleanly to PNG/JPG/WEBP or PDF."""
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


def build_thinking_showcase_canvas(width: int = 1920, height: int = 1080) -> GraphicCanvas:
    """Renders all 13 character presets in thinking pose onto a static `GraphicCanvas`."""
    graphic = GraphicCanvas(width=width, height=height, bg_color=(244, 246, 250))
    cam = Camera2D()
    font = _load_font(19.0, bold=True)
    label_paint = skia.Paint(Color=skia.ColorSetARGB(255, 38, 44, 58), AntiAlias=True)
    canvas = graphic.canvas

    for floor_y, dx, entries in _SHOWCASE_ROWS:
        start_x = -0.5 * (len(entries) - 1) * dx
        for idx, (name, factory) in enumerate(entries):
            px = start_x + idx * dx
            cfg = factory()
            cfg.drop_shadow = True
            rig = PuppetCharacter(scale_factor=205.0, pos=(px, 0.0), config=cfg)
            foot_y_local = max(rig.body_parts["foot_L"].pos[1], rig.body_parts["foot_R"].pos[1])
            foot_r = rig.body_parts["upper_leg_L"].thickness * 0.50
            rig.pos = (px, floor_y - (foot_y_local + foot_r))
            rig.pose_thinking()
            rig.update(0.0)
            rig.draw(graphic.surface, cam)

            sx_c, sy_floor = rig.resolve_point(px, floor_y, graphic.surface, cam)
            label_y = sy_floor + 32.0
            tw = font.measureText(name)
            canvas.drawString(name, float(sx_c - tw * 0.5), float(label_y), font, label_paint)

    return graphic


def export_thinking_showcase(output_path: str = "thinking_pose_showcase.png", as_pdf: bool = False) -> str:
    """Exports the rendered thinking-pose sheet to PNG/JPG/WEBP or PDF."""
    graphic = build_thinking_showcase_canvas(width=1920, height=1080)
    return _export_canvas(graphic, output_path, as_pdf=as_pdf)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Render zoomed multi-yaw face grids for any character/preset, or export thinking poses."
    )
    parser.add_argument(
        "-c", "--character", default="flavia",
        help="Character preset, client name (e.g. 'flavia', 'businessman', 'flavia:casual'), comma list, or 'all'.",
    )
    parser.add_argument(
        "--yaws", default="-0.95,-0.60,-0.30,0.00,0.30,0.60,0.95",
        help="Comma-separated yaw angles in [-1.0, 1.0].",
    )
    parser.add_argument("--zoom", type=float, default=1.0, help="Face crop zoom multiplier (1.0=full head, 1.5+=mid-face zoom).")
    parser.add_argument("--expression", default="neutral", help="Facial expression (neutral, happy, surprised, thinking, sad, angry).")
    parser.add_argument("--open", dest="mouth_open", type=float, default=None, help="Optional mouth openness [0..1].")
    parser.add_argument("--viseme", default=None, help="Optional Preston-Blair viseme code (X, A..H) for open mouth inspection.")
    parser.add_argument("--no-25d", action="store_true", help="Disable 2.5D spherical shading.")
    parser.add_argument("--thinking", action="store_true", help="Export the original 13-character thinking-pose sheet instead.")
    parser.add_argument("--preview", action="store_true", help="Display the rendered showcase in an interactive GLFW preview window.")
    parser.add_argument("--pdf", action="store_true", help="Export showcase as a PDF instead of PNG.")
    parser.add_argument("-o", "--output", default=None, help="Output file path (.png, .jpg, .webp, or .pdf).")
    args = parser.parse_args()

    if args.thinking:
        default_out = "thinking_pose_showcase.pdf" if args.pdf else "thinking_pose_showcase.png"
        out = args.output or default_out
        if args.preview:
            g = build_thinking_showcase_canvas(width=1920, height=1080)
            _preview_graphic_window(g, title="Thinking Pose Showcase")
        else:
            export_thinking_showcase(out, as_pdf=args.pdf)
    else:
        entries = expand_character_specs(args.character)
        yaw_vals = [float(v.strip()) for v in args.yaws.split(",") if v.strip()] or list(_DEFAULT_YAWS)
        expr_val = _resolve_expression(args.expression)
        graphic = build_face_yaw_showcase_canvas(
            characters=entries,
            yaws=yaw_vals,
            zoom=args.zoom,
            expression=expr_val,
            mouth_open=args.mouth_open,
            viseme=args.viseme,
            enable_25d=not args.no_25d,
        )
        if args.preview:
            _preview_graphic_window(graphic)
        else:
            default_out = "face_yaw_showcase.pdf" if args.pdf else "face_yaw_showcase.png"
            _export_canvas(graphic, args.output or default_out, as_pdf=args.pdf)
