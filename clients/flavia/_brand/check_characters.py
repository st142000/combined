"""
Client Character Verification & Check Sheet Generator.

Usage:
    python clients/flavia/_brand/check_characters.py --test     # Headless validation (pose, expression, yaw, talk, layers)
    python clients/flavia/_brand/check_characters.py            # Validate & export all client characters PNG
    python clients/flavia/_brand/check_characters.py --poses    # Validate & export 5-pose check sheet (neutral, happy, thinking, speaking, 3/4)
    python clients/flavia/_brand/check_characters.py --pdf      # Export as PDF instead of PNG
"""

import os
import sys

_BRAND_DIR = os.path.dirname(os.path.abspath(__file__))
_CLIENT_NAME = os.path.basename(os.path.dirname(_BRAND_DIR))
_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(_BRAND_DIR)))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

from character import run_client_check_cli


if __name__ == "__main__":
    run_client_check_cli(_CLIENT_NAME, out_dir=_BRAND_DIR)
