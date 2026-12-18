"""
Master VideoProject Orchestrator — [Video Slug]
Stitches all scenes inside ``scenes/`` into ``renders/master.mp4``.
"""

import os
import sys

# Auto-discover engine repository root
_root = os.path.abspath(__file__)
while _root != os.path.dirname(_root):
    _root = os.path.dirname(_root)
    if os.path.isdir(os.path.join(_root, "engine")):
        if _root not in sys.path:
            sys.path.insert(0, _root)
        break

from engine import VideoProject
from scenes.scene_1 import Scene1

PROJECT_DIR = os.path.dirname(os.path.abspath(__file__))

project = VideoProject(
    title="Client Explainer Video",
    scenes=[Scene1],
    output_file=os.path.join(PROJECT_DIR, "renders", "master.mp4"),
    audio_track=None,  # Add e.g. os.path.join(PROJECT_DIR, "audio", "audio_master.aac") in Phase 4 when requested
)

if __name__ == "__main__":
    project.run()
