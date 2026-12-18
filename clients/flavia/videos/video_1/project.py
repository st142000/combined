"""
Master VideoProject Orchestrator — [Project Name]
Stitches all scenes into a continuous master presentation.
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

project = VideoProject(
    title="Client Explainer Video",
    scenes=[Scene1],
    output_file="renders/master_video.mp4",
    audio_track=None  # e.g., "assets/voiceover_full.mp3"
)

if __name__ == "__main__":
    project.run()

