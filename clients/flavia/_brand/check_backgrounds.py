"""
Client Background Verification & Preview Sheet Generator.

Usage:
    python clients/flavia/_brand/check_backgrounds.py --test   # Headless 9:16 & 16:9 smoke validation
    python clients/flavia/_brand/check_backgrounds.py          # Validate & export backgrounds check sheet PNG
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
