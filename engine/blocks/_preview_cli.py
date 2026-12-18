"""
engine/blocks/_preview_cli.py
Block Preview CLI — Phase 2.

Usage:
    python -m engine.blocks preview <BlockName> [--client gridnum] [--frames 90] [--fps 30]

Renders a 480p preview of the block to scratch/block_preview_<BlockName>.mp4

This is a development tool. Delete previews from scratch/ after verification
(Section 14 of API_REFERENCE.md).
"""
from __future__ import annotations

import argparse
import importlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).parent.parent.parent  # combined/


def _load_client_palette(client_name: str) -> dict:
    """Load CLIENT_PALETTE from clients/<client>/._brand/palette.py."""
    try:
        mod = importlib.import_module(f"clients.{client_name}._brand.palette")
        return getattr(mod, "CLIENT_PALETTE", {})
    except Exception:
        # Fallback: minimal default palette
        return {
            "BG":        (5, 8, 18),
            "SURFACE":   (9, 13, 26),
            "CARD":      (12, 18, 34),
            "BORDER":    (28, 40, 68),
            "ACCENT":    (0, 229, 255),
            "SECONDARY": (56, 102, 255),
            "TERTIARY":  (160, 85, 255),
            "GOLD":      (255, 204, 51),
            "WHITE":     (255, 255, 255),
            "TEXT_MAIN": (240, 246, 255),
            "TEXT_BODY": (212, 224, 244),
            "MUTED":     (138, 160, 194),
        }


def _default_text_for_block(block_name: str) -> dict:
    """Return sensible demo text for each block."""
    defaults = {
        "KineticHookTakeover":  {"headline": "What if data could think for itself?",
                                  "subline": "The future of intelligent automation."},
        "SplitPresenterCard":   {"left_value": "98%", "left_label": "Accuracy",
                                  "headline": "Precision at scale.", "body": "Powered by real-time ML inference."},
        "StatCounterReveal":    {"label": "Decisions per second", "prefix": "", "suffix": ""},
        "QuoteCallout":         {"quote": "The best design is invisible.",
                                  "speaker": "Dieter Rams, Industrial Designer"},
        "ThreeStepCascade":     {"title": "How It Works",
                                  "step1_head": "Ingest", "step1_body": "Connect your data sources in minutes.",
                                  "step2_head": "Process", "step2_body": "AI cleans and transforms at scale.",
                                  "step3_head": "Deliver", "step3_body": "Results streamed to your dashboard."},
        "ListBulletCascade":    {"title": "Key Benefits",
                                  "item1": "10x faster than manual review",
                                  "item2": "98.4% accuracy on benchmark sets",
                                  "item3": "Integrates with your existing stack",
                                  "item4": "SOC-2 certified, GDPR compliant"},
        "TimelineProgressBar":  {"title": "Product Roadmap",
                                  "m1_label": "Alpha", "m1_year": "Q1 2024",
                                  "m2_label": "Beta", "m2_year": "Q3 2024",
                                  "m3_label": "GA", "m3_year": "Q1 2025"},
        "SectionMarker":        {"chapter": "Chapter 2", "title": "The Architecture",
                                  "cta": "Let's build it together."},
        "CodeDiffWalkthrough":  {"title": "Before → After", "lang": "Python",
                                  "code": "- for item in items:\n-     process(item)\n+ items.map(process)"},
        "TerminalTypingScene":  {"title": "bash", "session": "$ pip install engine\nInstalling...\n✓ Done in 1.2s\n$ python main.py\n🚀 Server running on :8080"},
        "SystemArchDiagram":    {"title": "System Architecture",
                                  "node1_label": "Client", "node2_label": "API Gateway",
                                  "node3_label": "ML Engine", "node4_label": "Database",
                                  "edge1": "1→2", "edge2": "2→3", "edge3": "3→4"},
        "FormulaDerivationStage": {"title": "Chain Rule Derivation",
                                    "step1": r"$\frac{d}{dx}[f(g(x))]$",
                                    "step1_label": "Composite function",
                                    "step2": r"$= f'(g(x)) \cdot g'(x)$",
                                    "step2_label": "Chain Rule applied"},
        "AnimatedBarRace":      {"title": "Market Share 2024",
                                  "label1": "Product A", "label2": "Product B",
                                  "label3": "Product C", "label4": "Product D"},
        "AnimatedPieReveal":    {"title": "Revenue Split",
                                  "label1": "Enterprise", "label2": "SMB",
                                  "label3": "Consumer", "label4": "Other"},
        "DataTableReveal":      {"title": "Performance Metrics",
                                  "col1_header": "Model", "col2_header": "Accuracy", "col3_header": "Latency",
                                  "r1_c1": "GPT-4o", "r1_c2": "98.2%", "r1_c3": "120ms",
                                  "r2_c1": "Claude 3", "r2_c2": "97.8%", "r2_c3": "140ms",
                                  "r3_c1": "Gemini 2", "r3_c2": "98.6%", "r3_c3": "95ms"},
        "PuppetPresenterBeat":  {"headline": "Welcome to the platform.", "body": "Built for teams that move fast."},
        "VoxMapCallout":        {"title": "Global Headquarters", "location": "San Francisco, CA"},
        "PhysicsDemo":          {"title": "Newton's Laws in Action", "caption": "F = ma · g = 9.8 m/s²"},
        "UIZoomSpotlight":      {"title": "One-click export", "ui_label": "Analytics Dashboard",
                                  "caption": "Export any report in under 2 seconds."},
        "UIScreenCard":         {"title": "Live Product Walkthrough", "subtitle": "Automated cursor spotlight",
                                  "url_bar": "app.gridnum.ai/studio", "caption": "Real footage composited in Skia"},
        "AnatomyLayerReveal":   {"title": "Human Body Systems",
                                  "layer1_name": "Skeletal System",
                                  "layer2_name": "Cardiovascular System",
                                  "layer3_name": "Nervous System",
                                  "layer4_name": "Muscular System"},
    }
    return defaults.get(block_name, {"headline": f"{block_name} Preview"})


def _default_extras_for_block(block_name: str) -> dict:
    """Return sensible demo extras for each block."""
    extras = {
        "StatCounterReveal":  {"count_from": 0, "count_to": 142000, "count_frames": 50},
        "AnimatedBarRace":    {"values": [78, 61, 44, 29], "bar_count": 4},
        "AnimatedPieReveal":  {"values": [45, 25, 20, 10], "seg_count": 4,
                               "donut": True, "center_text": "100%"},
        "DataTableReveal":    {"col_count": 3, "row_count": 3, "highlight_col": 3},
        "SystemArchDiagram":  {"node_count": 4, "layout": "row"},
        "FormulaDerivationStage": {"step_count": 2, "font_size": 56},
        "TimelineProgressBar": {"milestone_count": 3, "fill_frames": 50},
        "CodeDiffWalkthrough": {"diff_mode": True},
        "WhipCutTransition":  {"direction": "right"},
        "FadeBlackTransition": {"hold_frames": 4},
        "SplitWipeTransition": {"reveal": True},
    }
    return extras.get(block_name, {})


def preview(args):
    """Render a single block preview to scratch/."""
    block_name  = args.block
    client_name = args.client
    n_frames    = args.frames
    fps         = args.fps

    # Load registry
    registry_path = Path(__file__).parent / "registry.json"
    with open(registry_path, "r", encoding="utf-8") as fh:
        registry = json.load(fh)
    block_entries = {b["name"]: b for b in registry["blocks"]}

    if block_name not in block_entries:
        print(f"❌ Unknown block: {block_name}")
        print(f"Available: {', '.join(sorted(block_entries.keys()))}")
        sys.exit(1)

    # Import and get class
    from engine.blocks import get_block
    BlockClass = get_block(block_name)

    # Build spec
    from engine.blocks import BlockSpec
    palette = _load_client_palette(client_name)
    text    = _default_text_for_block(block_name)
    extras  = _default_extras_for_block(block_name)
    spec    = BlockSpec(
        palette=palette,
        text=text,
        timing={"total_frames": n_frames, "fps": fps},
        extras=extras,
    )

    # Output path
    scratch_dir = ROOT / "scratch"
    scratch_dir.mkdir(exist_ok=True)
    out_path = str(scratch_dir / f"block_preview_{block_name}.mp4")

    print(f"[Preview] Rendering {block_name} → {out_path}")
    print(f"          client={client_name}, frames={n_frames}, fps={fps}")

    # render_scene() takes a *class* (not an instance) and reads flags from
    # sys.argv.  We build a thin subclass that bakes the spec into __init__
    # so the runner can call SceneClass() with no args, then inject argv flags
    # to request a headless MP4 render at 480p.
    from engine.scene._scene_runner import render_scene

    # Build spec-baked subclass
    _spec_ref = spec

    class _BakedScene(BlockClass):  # type: ignore[valid-type]
        def __init__(self, **kwargs):  # absorb runner kwargs (width, height, fps, preset, etc.)
            inst = BlockClass.from_spec(_spec_ref, **kwargs)
            # Copy all state from the from_spec instance into self
            self.__dict__.update(inst.__dict__)
            self.__class__ = type(self)

    _BakedScene.__name__ = block_name
    _BakedScene.__qualname__ = block_name

    # Patch argv for the duration of this call
    _orig_argv = sys.argv[:]
    duration_s = float(n_frames) / float(max(1, fps))
    sys.argv = [
        sys.argv[0],
        "--render",          # render-to-file mode (no GUI)
        "--sd",              # 480p dev preset
        "--fps", str(max(1, fps)),
        "--end", f"{duration_s:.6f}",
        "-o", out_path,
        "--preset", "fast",
    ]
    try:
        render_scene(_BakedScene)
    finally:
        sys.argv = _orig_argv

    print(f"[Preview] ✓ Done → {out_path}")
    print(f"          Delete with: del scratch\\block_preview_{block_name}.mp4")


def list_blocks_cmd(args):
    """List all registered blocks."""
    from engine.blocks import list_blocks
    blocks = list_blocks()
    print(f"{'Name':<30} {'Category':<14} Description")
    print("─" * 90)
    for b in blocks:
        mod   = b["module"]
        cat   = mod.split(".")[-2] if "." in mod else ""
        print(f"{b['name']:<30} {cat:<14} {b['doc'][:48]}")
    print(f"\n{len(blocks)} blocks registered.")


def main():
    parser = argparse.ArgumentParser(
        prog="python -m engine.blocks",
        description="Block Registry CLI — Phase 2 (AI Video Production)",
    )
    sub = parser.add_subparsers(dest="command")

    # preview
    p_prev = sub.add_parser("preview", help="Render a 480p preview of a block")
    p_prev.add_argument("block",   help="Block class name (e.g. KineticHookTakeover)")
    p_prev.add_argument("--client",  default="gridnum", help="Client palette to use")
    p_prev.add_argument("--frames",  type=int, default=90, help="Total frames to render")
    p_prev.add_argument("--fps",     type=int, default=30, help="Frame rate")

    # list
    sub.add_parser("list", help="List all registered blocks")

    args = parser.parse_args()
    if args.command == "preview":
        preview(args)
    elif args.command == "list":
        list_blocks_cmd(args)
    else:
        parser.print_help()


if __name__ == "__main__":
    main()
