"""
Clinical 3D Complete Human Anatomy Atlas Compiler CLI
Executes multi-system assembly from NBDC BodyParts3D Release 4.0 (CC BY 4.0) OBJ archives:
  - 6 standalone clinical organs (heart, brain, skull, lungs, abdomen, kidneys)
  - Skeleton (193 structures, head-to-toe continuous osteological frame with 10 fingers & 10 toes)
  - Full Body (220 structures, continuous skeleton + neurocranium + heart + lungs + viscera + urology)

Usage:
  python build_full_anatomy.py
"""

import time
from engine.biology.human_anatomy.builder import (
    build_all_clinical_assets,
    get_full_anatomy_structure_specs,
)


def main():
    print("=" * 72)
    print(" CLINICAL 3D HUMAN ANATOMY COMPILER (NBDC BP3D 4.0 / CC BY 4.0)")
    print("=" * 72)

    skel_specs, full_specs = get_full_anatomy_structure_specs()
    print(f"[*] Defined {len(skel_specs)} continuous skeletal structures")
    print(f"[*] Defined {len(full_specs)} multi-system full-body anatomical structures")

    t0 = time.time()
    built = build_all_clinical_assets()
    for key, path in built.items():
        print(f"    -> Built {key:10s}: {path}")

    elapsed = time.time() - t0
    print("\n" + "=" * 72)
    print(f" SUCCESS: Compiled {len(built)} clinical .npz assets in {elapsed:.1f}s.")
    print("=" * 72)


if __name__ == "__main__":
    main()
