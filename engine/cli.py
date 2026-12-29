"""
Google Skia Universal Multi-Deliverable CLI Command Center.
Provides clean, powerful commands for AI agents and users to synthesize:
- Presentations: python -m engine deck "Topic" [--open]
- Whitepapers:   python -m engine doc "Title" [--open]
- Carousels:     python -m engine carousel "Headline" [--open]
- Graphics:      python -m engine graphic "HEADLINE" [--open]
- Animations:    python -m engine lottie "Name" [--open]
- Motion Videos: python -m engine video "Topic" [--preview]
- 3D Characters: python -m engine character <preset|client:name|dna.json> [--watch]
- Declarative:   python -m engine compile spec.json [-o output]
"""

from __future__ import annotations

import argparse
import math
import os
import re
import sys
import webbrowser
from pathlib import Path
from typing import Callable, Dict

from engine._scaffold import cmd_clean, cmd_new
from engine.agents.spec_compiler import compile_spec, parse_spec_data
from engine.agents.validator import validate_and_compile, validate_spec
from engine.documents import CAROUSEL_THEMES, DOC_THEMES, create_carousel, create_whitepaper
from engine.graphics.factory import create_marketing_graphic
from engine.lottie.templates import create_ui_animation
from engine.presentation.factory import create_deck
from engine.scene.factory import create_motion_explainer

__all__ = [
    "build_parser",
    "main",
    "run_carousel_cli",
    "run_character_cli",
    "run_compile_cli",
    "run_deck_cli",
    "run_doc_cli",
    "run_graphic_cli",
    "run_lottie_cli",
    "run_validate_cli",
    "run_video_cli",
]


def _slugify_filename(text: str, fallback: str) -> str:
    """Sanitizes arbitrary titles into a safe cross-platform filename stem."""
    return re.sub(r"[^a-z0-9]+", "_", str(text or "").lower()).strip("_") or fallback


def _positive_int(value: str) -> int:
    """Argparse type validator requiring a strictly positive integer."""
    try:
        parsed = int(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(f"invalid int value: {value!r}") from exc
    if parsed <= 0:
        raise argparse.ArgumentTypeError(f"must be greater than 0 (got {parsed})")
    return parsed


def _positive_float(value: str) -> float:
    """Argparse type validator requiring a finite strictly positive float."""
    try:
        parsed = float(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(f"invalid float value: {value!r}") from exc
    if not math.isfinite(parsed) or parsed <= 0.0:
        raise argparse.ArgumentTypeError(f"must be finite and greater than 0 (got {value!r})")
    return parsed


def _open_file(path: str):
    """Opens a file in the default operating system viewer."""
    target = os.path.abspath(path)
    print(f"[*] Launching: {target}")
    if sys.platform == "win32":
        try:
            os.startfile(target)
            return
        except OSError:
            pass
    webbrowser.open(Path(target).as_uri())


def run_deck_cli(args):
    """CLI handler for presentation decks."""
    default_ext = ".pdf" if args.pdf else ".pptx"
    output_path = args.output or f"{_slugify_filename(args.topic, 'presentation')}{default_ext}"
    print(f"[*] Synthesizing presentation deck for: '{args.topic}'...")
    deck = create_deck(
        topic=args.topic,
        subtitle=args.subtitle,
        theme=args.theme,
        presenter=args.presenter,
        template=args.template,
    )
    if output_path.lower().endswith(".pdf") or args.pdf:
        out_file = output_path if output_path.lower().endswith(".pdf") else f"{os.path.splitext(output_path)[0]}.pdf"
        deck.export_pdf(out_file)
    else:
        out_file = deck.export_pptx(output_path)

    print(f"[✓] Presentation ready: {out_file}")
    if args.open:
        _open_file(out_file)


def run_doc_cli(args):
    """CLI handler for technical documents and whitepapers."""
    output_path = args.output or f"{_slugify_filename(args.title, 'document')}.pdf"
    print(f"[*] Synthesizing technical whitepaper for: '{args.title}'...")
    doc = create_whitepaper(
        title=args.title,
        subtitle=args.subtitle,
        author=args.author,
        theme=args.theme,
        paper=args.paper,
    )
    out_file = doc.save(output_path)
    print(f"[✓] Whitepaper PDF ready: {out_file}")
    if args.open:
        _open_file(out_file)


def run_carousel_cli(args):
    """CLI handler for social media carousels."""
    output_path = args.output or f"{_slugify_filename(args.brand, 'brand')}_carousel.pdf"
    print(f"[*] Synthesizing social document carousel for: '{args.headline}'...")
    car = create_carousel(
        brand_tag=args.brand,
        headline=args.headline,
        author_name=args.author,
        handle=args.handle,
        theme=args.theme,
    )
    out_file = car.save(output_path)
    print(f"[✓] Carousel PDF ready: {out_file}")
    if args.open:
        _open_file(out_file)


def run_graphic_cli(args):
    """CLI handler for marketing graphics and thumbnails."""
    output_path = args.output or f"{_slugify_filename(args.headline, 'graphic')}.png"
    print(f"[*] Synthesizing marketing graphic for: '{args.headline}'...")
    canvas = create_marketing_graphic(
        headline=args.headline,
        subtitle=args.subtitle,
        badge=args.badge,
        preset=args.preset,
        theme=args.theme,
    )
    out_file = canvas.save(output_path)
    print(f"[✓] Graphic asset ready: {out_file}")
    if args.open:
        _open_file(out_file)


def run_lottie_cli(args):
    """CLI handler for vector micro-animations."""
    default_ext = ".json" if args.json else ".lottie"
    output_path = args.output or f"{_slugify_filename(args.name, 'animation')}{default_ext}"
    if args.json and not output_path.lower().endswith(".json"):
        output_path = f"{os.path.splitext(output_path)[0]}.json"
    print(f"[*] Synthesizing Lottie vector micro-animation for: '{args.name}'...")
    anim = create_ui_animation(
        animation_type=args.template,
        size=args.size,
    )
    if output_path.lower().endswith(".json") or args.json:
        out_file = anim.save(output_path)
    else:
        out_file = anim.save_dotlottie(output_path)

    print(f"[✓] Lottie micro-animation ready: {out_file}")
    if args.open:
        anim.preview()


def run_video_cli(args):
    """CLI handler for motion graphics scenes."""
    print(f"[*] Scaffolding motion graphics explainer for: '{args.title}'...")
    scene_cls = create_motion_explainer(
        title=args.title,
        subtitle=args.subtitle,
        duration_sec=args.duration,
        fps=args.fps,
        theme=args.theme,
    )
    if args.render:
        out_mp4 = args.output or f"{_slugify_filename(args.title, 'video')}.mp4"
        print(f"[*] Rendering to MP4: {out_mp4}...")
        scene_cls.render_video(out_mp4)
    else:
        print("[*] Launching interactive ModernGL preview player...")
        scene_cls.run()


def run_compile_cli(args):
    """Universal declarative spec compiler."""
    print(f"[*] Compiling declarative spec: '{args.spec}'...")
    res = compile_spec(args.spec, output_path=args.output)
    print(f"[✓] Compiled asset: {res}")
    if args.open:
        _open_file(res)


def run_character_cli(args):
    """Launch the interactive 360-degree ModernGL studio 3D character viewer."""
    from engine.characters.presets import CharacterPresets
    from engine.characters.three_d.viewer import preview_character_3d

    if args.list:
        print("Built-in 3D character presets:", ", ".join(CharacterPresets.list_names()))
        return
    preview_character_3d(
        args.target,
        client=args.client,
        width=args.width,
        height=args.height,
        mode=args.mode,
        azimuth_deg=args.azimuth,
        elevation_deg=args.elevation,
        ortho=args.ortho,
        shadows=args.shadows,
        turntable=args.spin,
        pose=args.pose,
        show_joints=args.joints,
        subdiv_levels=args.subdiv,
        watch=args.watch,
        include_garment=not (args.no_garment or args.bare),
        include_hair=not args.no_hair,
        bare_body=bool(args.bare or args.no_garment),
        shading_audit=str(args.audit),
    )


def run_validate_cli(args):
    """Pre-flight headless spec validator and self-healing advisor."""
    print(f"[*] Validating declarative spec: '{args.spec}'...")
    spec_data = parse_spec_data(args.spec)
    val = validate_spec(spec_data)
    print(val.format_markdown())
    if not val.is_valid:
        comp_res = validate_and_compile(spec_data)
        print("\n" + comp_res.format_feedback())
        sys.exit(1)
    else:
        print("[✓] Specification is 100% valid and ready for zero-defect compilation.")
        sys.exit(0)


def _add_asset_parsers(sub: argparse._SubParsersAction) -> None:
    """Register deliverable synthesis subcommands (deck, doc, carousel, graphic, lottie, video)."""
    p_deck = sub.add_parser("deck", allow_abbrev=False, help="Synthesize presentation slide deck (PPTX / 16:9 PDF)")
    p_deck.add_argument("topic", help="Topic or title of the presentation")
    p_deck.add_argument("--subtitle", "-s", default=None, help="Optional presentation subtitle")
    p_deck.add_argument("--theme", default="midnight", help="Color theme (midnight, aurora, corporate, obsidian)")
    p_deck.add_argument("--presenter", default="Antigravity AI Agent", help="Presenter name")
    p_deck.add_argument("--template", default=None, help="Path to company master .pptx template")
    p_deck.add_argument("--pdf", action="store_true", help="Compile as 16:9 vector PDF instead of PPTX")
    p_deck.add_argument("-o", "--output", default=None, help="Output file path")
    p_deck.add_argument("--open", action="store_true", help="Open in default viewer after compilation")

    doc_themes = list(DOC_THEMES.keys())
    p_doc = sub.add_parser("doc", allow_abbrev=False, help="Synthesize technical document / whitepaper (A4 PDF)")
    p_doc.add_argument("title", help="Document title")
    p_doc.add_argument("--subtitle", "-s", default=None, help="Document subtitle")
    p_doc.add_argument("--author", default="Antigravity Research Group", help="Author name")
    p_doc.add_argument("--theme", default="corporate", choices=doc_themes, help=f"Color theme ({', '.join(doc_themes)})")
    p_doc.add_argument("--paper", default="a4", choices=["a4", "letter"], help="Paper format")
    p_doc.add_argument("-o", "--output", default=None, help="Output file path")
    p_doc.add_argument("--open", action="store_true", help="Open in default PDF viewer after compilation")

    car_themes = list(CAROUSEL_THEMES.keys())
    p_car = sub.add_parser("carousel", allow_abbrev=False, help="Synthesize 4:5 swipeable social document carousel")
    p_car.add_argument("headline", help="Hook cover headline")
    p_car.add_argument("--brand", default="ENGINEERING", help="Category brand tag (e.g. AI ARCHITECTURE)")
    p_car.add_argument("--author", default="Antigravity AI", help="Author name")
    p_car.add_argument("--handle", default="@antigravity", help="Social handle")
    p_car.add_argument("--theme", default="dark", choices=car_themes, help=f"Carousel theme ({', '.join(car_themes)})")
    p_car.add_argument("-o", "--output", default=None, help="Output PDF file path")
    p_car.add_argument("--open", action="store_true", help="Open in default PDF viewer after compilation")

    p_gfx = sub.add_parser("graphic", allow_abbrev=False, help="Synthesize marketing graphic / YouTube thumbnail")
    p_gfx.add_argument("headline", help="Bold high-CTR headline")
    p_gfx.add_argument("--subtitle", "-s", default=None, help="Subtitle")
    p_gfx.add_argument("--badge", default="ENGINE 2026", help="Category pill badge")
    p_gfx.add_argument("--preset", default="youtube_thumbnail", help="Graphic preset (youtube_thumbnail, twitter_header, etc.)")
    p_gfx.add_argument("--theme", default="midnight", help="Color theme (midnight, aurora, obsidian)")
    p_gfx.add_argument("-o", "--output", default=None, help="Output PNG file path")
    p_gfx.add_argument("--open", action="store_true", help="Open in default image viewer after compilation")


def _add_motion_and_workflow_parsers(sub: argparse._SubParsersAction) -> None:
    """Register motion, spec-compiler, scene scaffolding, and maintenance subcommands."""
    p_lot = sub.add_parser("lottie", allow_abbrev=False, help="Synthesize pure vector micro-animation (.lottie / .json)")
    p_lot.add_argument("name", help="Animation name")
    p_lot.add_argument("--template", default="success_checkmark", choices=["success_checkmark", "loading_spinner", "pulse_ring_badge", "warning_attention"], help="Animation template")
    p_lot.add_argument("--size", type=_positive_int, default=300, help="Canvas size in px")
    p_lot.add_argument("--json", action="store_true", help="Export as raw JSON instead of .lottie")
    p_lot.add_argument("-o", "--output", default=None, help="Output file path")
    p_lot.add_argument("--open", action="store_true", help="Open in interactive browser preview")

    p_vid = sub.add_parser("video", allow_abbrev=False, help="Scaffold, preview, or render motion graphics explainer")
    p_vid.add_argument("title", help="Explainer video title")
    p_vid.add_argument("--subtitle", "-s", default=None, help="Subtitle")
    p_vid.add_argument("--duration", "-d", type=_positive_float, default=10.0, help="Duration in seconds")
    p_vid.add_argument("--fps", type=_positive_int, default=30, help="Frames per second")
    p_vid.add_argument("--theme", default="midnight", help="Theme palette")
    vid_mode_grp = p_vid.add_mutually_exclusive_group()
    vid_mode_grp.add_argument("--preview", action="store_true", help="Launch interactive ModernGL preview player")
    vid_mode_grp.add_argument("--render", action="store_true", help="Render to MP4 file directly")
    p_vid.add_argument("-o", "--output", default=None, help="Output MP4 file path")

    p_comp = sub.add_parser("compile", allow_abbrev=False, help="Compile any declarative JSON or YAML asset specification")
    p_comp.add_argument("spec", help="Path to JSON or YAML spec file")
    p_comp.add_argument("-o", "--output", default=None, help="Optional output deliverable path")
    p_comp.add_argument("--open", action="store_true", help="Open deliverable in default viewer")

    p_val = sub.add_parser("validate", allow_abbrev=False, help="Pre-flight validation and self-healing repair advice for specs")
    p_val.add_argument("spec", help="Path to JSON or YAML spec file")

    p_new = sub.add_parser("new", allow_abbrev=False, help="Scaffold a new professional video scene")
    p_new.add_argument("path", help="Target python file path (e.g. videos/math/scene_1.py)")
    new_fmt_grp = p_new.add_mutually_exclusive_group()
    new_fmt_grp.add_argument("--shorts", "--vertical", action="store_true", help="Scaffold 9:16 vertical Shorts scene")
    new_fmt_grp.add_argument("--landscape", action="store_true", help="Scaffold 16:9 landscape scene (default)")
    p_new.add_argument("--duration", "-d", type=_positive_float, default=12.0, help="Duration in seconds (default: 12.0)")
    p_new.add_argument("--title", "-t", type=str, default=None, help="Scene title")
    p_new.add_argument("--force", "-f", action="store_true", help="Overwrite existing file")

    p_char = sub.add_parser(
        "character",
        allow_abbrev=False,
        help="Launch interactive 360-degree studio 3D character viewer",
    )
    p_char.add_argument(
        "target",
        nargs="?",
        default="businessman",
        help="Preset name, 'client:name' (e.g. flavia:flavia), client slug, or CharacterDNA .json path",
    )
    p_char.add_argument("--client", default=None, help="Client slug under clients/<client>/_brand/characters.py")
    p_char.add_argument("--mode", default="full_body", choices=["full_body", "three_quarter", "side_profile", "head_closeup", "eyes"], help="Initial camera framing preset")
    p_char.add_argument("--azimuth", type=float, default=0.0, help="Initial camera azimuth in degrees")
    p_char.add_argument("--elevation", type=float, default=6.0, help="Initial camera elevation in degrees")
    p_char.add_argument("--width", type=_positive_int, default=960, help="Initial viewport width in pixels")
    p_char.add_argument("--height", type=_positive_int, default=960, help="Initial viewport height in pixels")
    p_char.add_argument("--subdiv", type=int, default=2, choices=[0, 1, 2], help="Catmull-Clark subdivision level (default: 2)")
    p_char.add_argument("--ortho", action="store_true", help="Start in orthographic projection")
    p_char.add_argument("--shadows", action="store_true", help="Enable real-time shadow mapping")
    p_char.add_argument("--spin", action="store_true", help="Start with continuous 360-degree turntable spin")
    p_char.add_argument("--pose", default="rest", help="Initial pose preset (rest, idle, walk_loop, walk_stride, run_loop, run_stride, sit, crouch, deep_crouch, turn_90, high_kick, abduct_split, rom_calisthenics)")
    p_char.add_argument("--joints", action="store_true", help="Open interactive Pose & Joint Bending Inspector panel on launch")
    p_char.add_argument("--watch", action="store_true", help="Hot-reload on save when inspecting a client or DNA JSON file")
    p_char.add_argument("--no-garment", action="store_true", help="Alias for --bare: inspect full bare anatomical 3D body (no shirt, trousers, or shoes)")
    p_char.add_argument("--bare", action="store_true", help="Inspect full bare anatomical 3D character without upper/lower clothing or shoes")
    p_char.add_argument("--audit", default="skin", choices=["skin", "clay", "clay_wire", "silhouette"], help="Initial lookdev deformation audit shading mode (default: skin)")
    p_char.add_argument("--no-hair", action="store_true", help="Hide 3D hair manifold")
    p_char.add_argument("--list", action="store_true", help="List all built-in character preset names and exit")

    sub.add_parser("clean", allow_abbrev=False, help="Flush typesetting and SVG caches")


def build_parser() -> argparse.ArgumentParser:
    """Build and return the top-level ``python -m engine`` CLI argument parser."""
    parser = argparse.ArgumentParser(
        prog="python -m engine",
        description="Google Skia & ModernGL Autonomous Asset Generation Factory",
        allow_abbrev=False,
    )
    sub = parser.add_subparsers(dest="subcommand", help="Deliverable workflow command")
    _add_asset_parsers(sub)
    _add_motion_and_workflow_parsers(sub)
    return parser


_CLI_HANDLERS: Dict[str, Callable] = {
    "deck": run_deck_cli,
    "doc": run_doc_cli,
    "carousel": run_carousel_cli,
    "graphic": run_graphic_cli,
    "lottie": run_lottie_cli,
    "video": run_video_cli,
    "character": run_character_cli,
    "compile": run_compile_cli,
    "validate": run_validate_cli,
    "new": cmd_new,
    "clean": cmd_clean,
}


def main():
    """Parse CLI arguments and dispatch the selected engine subcommand."""
    parser = build_parser()
    args = parser.parse_args()
    handler = _CLI_HANDLERS.get(args.subcommand)
    if handler is None:
        parser.print_help()
        return
    handler(args)


if __name__ == "__main__":
    main()
