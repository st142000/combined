"""
Standalone 3D Locomotion & Facial Animation Studio Contact Sheet Exporter (`tools/render_character_3d_sheet.py`).

Renders a high-resolution 1920x1080 PNG contact sheet exercising Phases 39B–43 purely on
`Character3D` (zero 2D `PuppetCharacter` dependency):
  - Top row (Full-Body Locomotion, 3/4 perspective): Idle, Walk 0.0, Walk 0.25, Run 0.15, Sit, Crouch, Turn 90°
  - Bottom row (3D Facial Close-Ups): Neutral, Blink, Wink L, Squint+Gaze, Viseme D (AA), Viseme F (OO), Smile+Brow

Usage:
    python tools/render_character_3d_sheet.py
    python tools/render_character_3d_sheet.py --preset woman_leader -o woman_3d_sheet.png
    python tools/render_character_3d_sheet.py --preset athlete --subdiv 2 -o athlete_3d_sheet.png
"""

from __future__ import annotations

import argparse
from pathlib import Path
import sys
from typing import Callable, List, Tuple

ROOT_DIR = str(Path(__file__).resolve().parents[1])
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

import skia

from engine.characters import Character3D, EXPRESSION_PRESETS_3D, FACS_MATRIX_16_SPECS, WalkCycleConfig
from engine.core.surface import Surface


def _build_sheet_poses() -> Tuple[
    List[Tuple[str, Callable[[Character3D], None], str, float]],
    List[Tuple[str, Callable[[Character3D], None], str, float]],
]:
    """Returns `(locomotion_row, facial_row)` tuples of `(label, apply_fn, cam_mode, azimuth_deg)`."""
    loco_row: List[Tuple[str, Callable[[Character3D], None], str, float]] = [
        ("Idle",        lambda c: c.reset_pose().pose_idle_3d(),                                              "three_quarter", 26.0),
        ("Walk 0.0",    lambda c: c.reset_pose().pose_walk(0.00, WalkCycleConfig(apply_root_motion=False)),   "three_quarter", 42.0),
        ("Walk 0.25",   lambda c: c.reset_pose().pose_walk(0.25, WalkCycleConfig(apply_root_motion=False)),   "three_quarter", 42.0),
        ("Run 0.15",    lambda c: c.reset_pose().pose_run(0.15, apply_root_motion=False),                     "three_quarter", 48.0),
        ("Sit",         lambda c: c.reset_pose().pose_sit(progress=1.0),                                      "three_quarter", 42.0),
        ("Crouch",      lambda c: c.reset_pose().pose_crouch(depth=0.42),                                     "three_quarter", 36.0),
        ("Turn 90°",    lambda c: c.reset_pose().pose_turn_in_place(progress=1.0, angle_deg=90.0),            "three_quarter", 26.0),
    ]
    face_row: List[Tuple[str, Callable[[Character3D], None], str, float]] = [
        ("Neutral",     lambda c: c.reset_pose().pose_idle_3d(),                                              "head_closeup",   0.0),
        ("Blink 1.0",   lambda c: c.reset_pose().pose_idle_3d().set_blink(1.0),                               "head_closeup",   0.0),
        ("Wink L",      lambda c: c.reset_pose().pose_idle_3d().set_blink(left=1.0, right=0.0),               "head_closeup",   0.0),
        ("Squint+Gaze", lambda c: c.reset_pose().pose_idle_3d().set_squint(0.75).set_gaze(3.5, 0.5),          "head_closeup",  12.0),
        ("Viseme D AA", lambda c: c.reset_pose().pose_idle_3d().set_viseme("D", 1.0),                         "head_closeup",  10.0),
        ("Viseme F OO", lambda c: c.reset_pose().pose_idle_3d().set_viseme("F", 1.0),                         "head_closeup",  14.0),
        ("Warm Smile",  lambda c: c.reset_pose().pose_idle_3d().apply_expression_preset("03_smiling", include_head_attitude=False), "head_closeup", 0.0),
    ]
    return loco_row, face_row


def _build_mouth_sheet_poses() -> Tuple[
    List[Tuple[str, Callable[[Character3D], None], str, float]],
    List[Tuple[str, Callable[[Character3D], None], str, float]],
]:
    """Returns a 2x7 close-up sheet covering every Rhubarb viseme (X, A-H) and expression mouth shape."""
    row1: List[Tuple[str, Callable[[Character3D], None], str, float]] = [
        ("Neutral X",   lambda c: c.reset_pose().pose_idle_3d(),                                               "head_closeup",  0.0),
        ("A (M/B/P)",   lambda c: c.reset_pose().pose_idle_3d().set_viseme("A", 1.0),                          "head_closeup",  6.0),
        ("B (EE)",      lambda c: c.reset_pose().pose_idle_3d().set_viseme("B", 1.0),                          "head_closeup",  6.0),
        ("C (EH)",      lambda c: c.reset_pose().pose_idle_3d().set_viseme("C", 1.0),                          "head_closeup",  8.0),
        ("D (AA)",      lambda c: c.reset_pose().pose_idle_3d().set_viseme("D", 1.0),                          "head_closeup", 10.0),
        ("E (O)",       lambda c: c.reset_pose().pose_idle_3d().set_viseme("E", 1.0),                          "head_closeup", 12.0),
        ("F (OO)",      lambda c: c.reset_pose().pose_idle_3d().set_viseme("F", 1.0),                          "head_closeup", 14.0),
    ]
    row2: List[Tuple[str, Callable[[Character3D], None], str, float]] = [
        ("G (F/V)",     lambda c: c.reset_pose().pose_idle_3d().set_viseme("G", 1.0),                          "head_closeup", 10.0),
        ("H (L/TH)",    lambda c: c.reset_pose().pose_idle_3d().set_viseme("H", 1.0),                          "head_closeup", 10.0),
        ("Smile Close", lambda c: c.reset_pose().pose_idle_3d().set_facial_blendshapes({"mouth_smile": 0.42}), "head_closeup",  0.0),
        ("Smile Open",  lambda c: c.reset_pose().pose_idle_3d().set_facial_blendshapes({"mouth_smile": 0.92}), "head_closeup",  0.0),
        ("Frown",       lambda c: c.reset_pose().pose_idle_3d().set_facial_blendshapes({"mouth_frown": 0.90}), "head_closeup",  0.0),
        ("Wide",        lambda c: c.reset_pose().pose_idle_3d().set_facial_blendshapes({"mouth_wide": 1.00}),  "head_closeup",  0.0),
        ("Lip Press",   lambda c: c.reset_pose().pose_idle_3d().set_facial_blendshapes({"mouth_press": 1.00}), "head_closeup",  8.0),
    ]
    return row1, row2


def _build_expression_sheet_poses() -> Tuple[
    List[Tuple[str, Callable[[Character3D], None], str, float]],
    List[Tuple[str, Callable[[Character3D], None], str, float]],
]:
    """Returns a 2x7 close-up sheet showcasing full-face Phase 53 biomechanical FACS 3D expressions."""
    def _p(name: str) -> Callable[[Character3D], None]:
        return lambda c, nm=name: c.reset_pose().pose_idle_3d().apply_expression_preset(nm, include_head_attitude=True)

    row1: List[Tuple[str, Callable[[Character3D], None], str, float]] = [
        ("Neutral",        _p("neutral"),        "head_closeup",  0.0),
        ("Polite Smile",   _p("polite_smile"),   "head_closeup",  0.0),
        ("Duchenne Grin",  _p("duchenne_smile"), "head_closeup",  0.0),
        ("Laugh",          _p("laugh"),          "head_closeup",  0.0),
        ("Sad",            _p("sad"),            "head_closeup",  0.0),
        ("Angry",          _p("angry"),          "head_closeup",  0.0),
        ("Surprised",      _p("surprised"),      "head_closeup",  0.0),
    ]
    row2: List[Tuple[str, Callable[[Character3D], None], str, float]] = [
        ("Thinking",       _p("thinking"),       "head_closeup",  8.0),
        ("Wink Smile",     _p("wink_smile"),     "head_closeup",  0.0),
        ("Skeptical",      _p("skeptical"),      "head_closeup",  8.0),
        ("Grin 3/4",       _p("duchenne_smile"), "head_closeup", 28.0),
        ("Laugh 3/4",      _p("laugh"),          "head_closeup", 28.0),
        ("Viseme D AA",    lambda c: c.reset_pose().pose_idle_3d().set_viseme("D", 1.0), "head_closeup", 10.0),
        ("Viseme F OO",    lambda c: c.reset_pose().pose_idle_3d().set_viseme("F", 1.0), "head_closeup", 14.0),
    ]
    return row1, row2


def render_character_3d_sheet(
    preset_name: str = "businessman",
    output_path: str = "character_3d_sheet.png",
    *,
    width: int = 1920,
    height: int = 1080,
    subdiv_levels: int = 2,
    mode: str = "studio",
) -> Path:
    """Renders a studio contact sheet PNG (`studio`, `mouth`, `expression`, or 4x4 `facs_matrix`) using pure `Character3D`."""
    ch = Character3D.from_preset(preset_name, scale_factor=100.0, subdiv_levels=int(subdiv_levels))
    _mode_k = str(mode).strip().lower()
    is_matrix = (_mode_k == "facs_matrix")
    if is_matrix:
        rows_data: List[List[Tuple[str, Callable[[Character3D], None], str, float]]] = []
        for r_i in range(4):
            r_cells = []
            for c_i in range(4):
                key_s, title_s, au_s, _bs_w = FACS_MATRIX_16_SPECS[r_i * 4 + c_i]
                r_cells.append((
                    f"{title_s}  ({au_s})",
                    lambda c, k=key_s: c.reset_pose().pose_idle_3d().apply_expression_preset(k, include_head_attitude=True),
                    "head_closeup",
                    0.0,
                ))
            rows_data.append(r_cells)
    elif _mode_k == "eyes":
        eye_r1 = [
            ("Neutral Straight",    lambda c: c.reset_pose().pose_idle_3d(),                                               "eye_closeup",  0.0),
            ("Look Left (-24°)",    lambda c: c.reset_pose().pose_idle_3d().set_gaze_angles(-24.0, 0.0),                   "eye_closeup",  0.0),
            ("Look Right (+24°)",   lambda c: c.reset_pose().pose_idle_3d().set_gaze_angles(+24.0, 0.0),                   "eye_closeup",  0.0),
            ("Look Up (+18°)",      lambda c: c.reset_pose().pose_idle_3d().set_gaze_angles(0.0, +18.0),                   "eye_closeup",  0.0),
        ]
        eye_r2 = [
            ("Look Down (-18°)",    lambda c: c.reset_pose().pose_idle_3d().set_gaze_angles(0.0, -18.0),                   "eye_closeup",  0.0),
            ("Converge Near",       lambda c: c.reset_pose().pose_idle_3d().look_at((0.0, 58.8, 42.0)),                    "eye_closeup",  0.0),
            ("Half Blink (0.5)",    lambda c: c.reset_pose().pose_idle_3d().set_blink(0.5),                                "eye_closeup",  0.0),
            ("Full Blink (1.0)",    lambda c: c.reset_pose().pose_idle_3d().set_blink(1.0),                                "eye_closeup",  0.0),
        ]
        rows_data = [eye_r1, eye_r2]
    elif _mode_k == "mouth":
        r1, r2 = _build_mouth_sheet_poses()
        rows_data = [r1, r2]
    elif _mode_k == "expression":
        r1, r2 = _build_expression_sheet_poses()
        rows_data = [r1, r2]
    elif _mode_k == "hand_audit":
        from engine.characters.three_d.pose import _thumb_joint_basis, axis_angle_to_quat
        def _opp_hand(c: Character3D) -> None:
            c.reset_pose()
            rp_h = c.rest_pose
            _, _, e_ab_c = _thumb_joint_basis(rp_h, "thumb_cmc_R", False)
            _, e_fl_t, _ = _thumb_joint_basis(rp_h, "thumb_R", False)
            _, e_fl_i, _ = _thumb_joint_basis(rp_h, "thumb_tip_R", False)
            c.pose.set_bone_quat("thumb_cmc_R", axis_angle_to_quat(e_ab_c, 36.0))
            c.pose.set_bone_quat("thumb_R", axis_angle_to_quat(e_fl_t, 28.0))
            c.pose.set_bone_quat("thumb_tip_R", axis_angle_to_quat(e_fl_i, 36.0))
            c.pose.clamp_thumb_rom(rp_h)
        hand_r1 = [
            ("Palmar (0°)",          lambda c: c.reset_pose(), "hand_closeup",   0.0),
            ("Palmar 3/4 (+38°)",    lambda c: c.reset_pose(), "hand_closeup",  38.0),
            ("Radial Profile (+90°)",lambda c: c.reset_pose(), "hand_closeup",  90.0),
            ("Dorsal 3/4 (+142°)",   lambda c: c.reset_pose(), "hand_closeup", 142.0),
        ]
        hand_r2 = [
            ("Dorsal (180°)",        lambda c: c.reset_pose(), "hand_closeup", 180.0),
            ("Ulnar Profile (-90°)", lambda c: c.reset_pose(), "hand_closeup", -90.0),
            ("Opposition (0°)",      _opp_hand,                "hand_closeup",   0.0),
            ("Opposition (+45°)",    _opp_hand,                "hand_closeup",  45.0),
        ]
        rows_data = [hand_r1, hand_r2]
    else:
        r1, r2 = _build_sheet_poses()
        rows_data = [r1, r2]

    out = Surface(width, height)
    canvas = out.canvas
    canvas.clear(skia.ColorSetARGB(255, 240, 243, 248))

    pad_x, pad_top, pad_bot = 24, 56, 20
    gap_x, gap_y = 14, 14 if is_matrix else 18
    cols = len(rows_data[0])
    n_rows = len(rows_data)
    cell_w = (width - 2 * pad_x - (cols - 1) * gap_x) // cols
    avail_h = height - pad_top - pad_bot - (n_rows - 1) * gap_y
    if is_matrix or _mode_k in ("eyes", "hand_audit"):
        row_heights = [avail_h // n_rows] * n_rows
    else:
        rh_top = int(avail_h * 0.56)
        row_heights = [rh_top, avail_h - rh_top]

    tf_bold = skia.Typeface("Segoe UI", skia.FontStyle.Bold())
    font_title = skia.Font(tf_bold, 24.0)
    font_lbl = skia.Font(tf_bold, 13.5 if is_matrix else 15.0)
    p_title = skia.Paint(Color=skia.ColorSetARGB(255, 28, 36, 50), AntiAlias=True)
    p_card = skia.Paint(Color=skia.ColorSetARGB(255, 252, 253, 255), AntiAlias=True)
    p_border = skia.Paint(Color=skia.ColorSetARGB(255, 212, 220, 232), Style=skia.Paint.kStroke_Style, StrokeWidth=1.5, AntiAlias=True)
    p_lbl = skia.Paint(Color=skia.ColorSetARGB(255, 42, 52, 68), AntiAlias=True)

    sheet_title = (
        f"3D Character Facial Expression Matrix (16 FACS Calibration)  —  Preset: {preset_name}"
        if is_matrix
        else f"Character3D Locomotion & Facial Animation Studio Sheet  —  Preset: {preset_name}"
    )
    canvas.drawString(sheet_title, float(pad_x), 36.0, font_title, p_title)

    row_layout = []
    cur_y = pad_top
    for r_specs, rh in zip(rows_data, row_heights):
        row_layout.append((r_specs, cur_y, rh))
        cur_y += rh + gap_y

    try:
        for row_specs, ry, rh in row_layout:
            label_h = 28
            ren_h = max(64, rh - label_h)
            for col_i, (lbl, apply_fn, mode, az) in enumerate(row_specs):
                cx = pad_x + col_i * (cell_w + gap_x)
                rect = skia.Rect.MakeXYWH(float(cx), float(ry), float(cell_w), float(rh))
                rrect = skia.RRect.MakeRectXY(rect, 10.0, 10.0)
                canvas.drawRRect(rrect, p_card)

                apply_fn(ch)
                tile = ch.render_to_surface(
                    cell_w, ren_h,
                    mode=mode,
                    azimuth_deg=az,
                    bg_color=(248, 250, 253, 255),
                    n_xpbd_iters=4,
                )
                if tile is not None and getattr(tile, "image", None) is not None:
                    canvas.save()
                    canvas.clipRRect(rrect, doAntiAlias=True)
                    canvas.drawImageRect(
                        tile.image,
                        skia.Rect.MakeXYWH(float(cx), float(ry), float(cell_w), float(ren_h)),
                        skia.SamplingOptions(skia.FilterMode.kLinear, skia.MipmapMode.kNone),
                        skia.Paint(AntiAlias=True),
                    )
                    canvas.restore()

                canvas.drawRRect(rrect, p_border)
                tw_lbl = font_lbl.measureText(lbl)
                canvas.drawString(lbl, float(cx + 0.5 * (cell_w - tw_lbl)), float(ry + rh - 9), font_lbl, p_lbl)
    finally:
        ch.release_gpu()

    out_p = Path(output_path)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out.save(str(out_p))
    return out_p


def main() -> None:
    parser = argparse.ArgumentParser(description="Render Character3D locomotion & facial studio contact sheet.")
    parser.add_argument("--preset", default="businessman", help="CharacterPresets factory name.")
    parser.add_argument("-o", "--output", default="character_3d_sheet.png", help="Destination PNG path.")
    parser.add_argument("--subdiv", type=int, default=2, help="Catmull-Clark subdivision level (0..2).")
    parser.add_argument("--mode", default="studio", choices=("studio", "mouth", "expression", "facs_matrix", "eyes", "hand_audit"), help="Sheet layout: studio (default), mouth (14 mouth shapes), expression (14 expressions), or facs_matrix (4x4 16-expression FACS matrix).")
    args = parser.parse_args()
    out_file = render_character_3d_sheet(args.preset, args.output, subdiv_levels=args.subdiv, mode=args.mode)
    print(f"Saved Character3D studio sheet -> {out_file}")


if __name__ == "__main__":
    main()
