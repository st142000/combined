"""
engine.editor
~~~~~~~~~~~~~
Integrated visual editor, layout director, inspector gizmos, and video players.
"""

from .layout import SceneLayout
from .director import run_director
from .gizmo import SelectionGizmo
from .scrubber import TimelineScrubber
from .widgets import FloatingInspector
from .inspector import CursorInspector
from .player import VideoPlayer, run_video_player

try:
    from .qt_player import run_qt_player
except ImportError:
    run_qt_player = None

__all__ = [
    "SceneLayout",
    "run_director",
    "SelectionGizmo",
    "TimelineScrubber",
    "FloatingInspector",
    "CursorInspector",
    "VideoPlayer",
    "run_video_player",
    "run_qt_player",
]
