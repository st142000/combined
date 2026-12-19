"""
Create a ready-to-animate `CharacterDNA` (.dna.json) + turnaround sheet from any reference image.

Usage examples:
    python create_character_from_image.py portrait.jpg --id elena --name "Elena Vance"
    python create_character_from_image.py portrait.jpg --client flavia --id host_v2 --passes 2
    python create_character_from_image.py portrait.jpg --no-vlm                     # Offline MediaPipe + color sampling only
    python create_character_from_image.py portrait.jpg --dump-prompt prompt.txt     # Export prompt + priors for manual LLM use
    python create_character_from_image.py portrait.jpg --no-vlm --apply-delta delta.json
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys

ROOT_DIR = os.path.dirname(os.path.abspath(__file__))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

from engine.characters.from_reference import (
    build_initial_dna_prompt,
    create_character_from_reference,
    extract_reference_priors,
    render_dna_verification_sheet,
)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Convert a reference portrait/photo into a validated CharacterDNA JSON and verification sheet.",
    )
    parser.add_argument("image", help="Path to the reference portrait or full-body photo (JPG/PNG/WEBP).")
    parser.add_argument("--id", dest="character_id", default="", help="Character identifier (defaults to image filename stem).")
    parser.add_argument("--name", dest="display_name", default="", help="Human-readable display name.")
    parser.add_argument("--out-dir", default="", help="Output directory for .dna.json and verification sheet.")
    parser.add_argument("--client", default="", help="Save directly into clients/<client>/_brand/ for automatic discovery.")
    parser.add_argument("--model", default="gemini-2.5-flash", help="Multimodal Gemini model name (default: gemini-2.5-flash).")
    parser.add_argument("--passes", type=int, default=1, help="Number of visual critique delta refinement passes (default: 1).")
    parser.add_argument("--no-vlm", action="store_true", help="Skip VLM calls; generate deterministic MediaPipe + color DNA offline.")
    parser.add_argument("--no-render", action="store_true", help="Skip rendering the 3-panel verification sheet PNG.")
    parser.add_argument("--no-gl", action="store_true", help="Render verification sheet using pure 2.5D CPU fallback instead of ModernGL.")
    parser.add_argument("--save-priors", action="store_true", help="Also write extracted landmark measurements & colors JSON.")
    parser.add_argument("--dump-prompt", default="", help="Write the full VLM prompt + priors to a text file and exit.")
    parser.add_argument("--apply-delta", default="", help="Optional JSON delta file to apply on top of the generated DNA.")
    args = parser.parse_args()

    img_p = Path(args.image)
    if args.dump_prompt:
        priors = extract_reference_priors(img_p, character_id=args.character_id, display_name=args.display_name)
        prompt_text = build_initial_dna_prompt(priors)
        out_prompt = Path(args.dump_prompt)
        out_prompt.parent.mkdir(parents=True, exist_ok=True)
        out_prompt.write_text(prompt_text, encoding="utf-8")
        print(f"Wrote VLM prompt + deterministic priors to: {out_prompt}")
        print(f"  face_detected={priors.face_detected}, pose_detected={priors.pose_detected}, shape={priors.inferred_face_shape}")
        return

    if args.client:
        out_dir = Path(ROOT_DIR) / "clients" / args.client.strip() / "_brand"
    elif args.out_dir:
        out_dir = Path(args.out_dir)
    else:
        out_dir = img_p.parent

    res = create_character_from_reference(
        img_p,
        out_dir=out_dir,
        character_id=args.character_id,
        display_name=args.display_name,
        use_vlm=not args.no_vlm,
        model=args.model,
        critique_passes=max(0, int(args.passes)),
        render_sheet=not args.no_render,
        save_priors=args.save_priors,
        use_gl=not args.no_gl,
    )

    dna = res.dna
    if args.apply_delta:
        delta = json.loads(Path(args.apply_delta).read_text(encoding="utf-8"))
        dna = dna.apply_delta(delta, clamp=True)
        if res.dna_path is not None:
            dna.save_json(res.dna_path)
        if not args.no_render and res.sheet_path is not None:
            render_dna_verification_sheet(dna, res.sheet_path, reference_image_path=img_p, use_gl=not args.no_gl)

    print(f"Saved CharacterDNA:      {res.dna_path}")
    if res.sheet_path:
        print(f"Saved Verification Sheet: {res.sheet_path}")
    if res.priors_path:
        print(f"Saved Landmark Priors:    {res.priors_path}")
    print(
        f"Summary: face_detected={res.priors.face_detected}, pose_detected={res.priors.pose_detected}, "
        f"critique_passes={res.passes_completed}, clamped_adjustments={len(res.clamping_adjustments)}"
    )
    if res.priors.warnings:
        for w in res.priors.warnings:
            print(f"  [WARN] {w}")


if __name__ == "__main__":
    main()
