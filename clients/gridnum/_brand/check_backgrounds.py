"""
Gridnum Background Verification & Preview Sheet Generator.

Usage:
    python check_backgrounds.py --test   # Headless validation
    python check_backgrounds.py          # Validate & export check sheet PNG
"""

import os
import sys

_BRAND_DIR = os.path.dirname(os.path.abspath(__file__))
_CLIENT_NAME = os.path.basename(os.path.dirname(_BRAND_DIR))
_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(_BRAND_DIR)))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

from engine.environment import run_client_background_check_cli


if __name__ == "__main__":
    run_client_background_check_cli(_CLIENT_NAME, out_dir=_BRAND_DIR)
