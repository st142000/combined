"""
Backward-compatibility stub for client presentation slides.
The dedicated workflow is located in clients/_template/presentations/create_deck.py.
"""

import os
import sys

_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

from clients._template.presentations.create_deck import build_slides

if __name__ == "__main__":
    build_slides()
