"""
Engine Environment & Studio Backdrops Subsystem
Provides pure Google Skia vector environments, mathematical grids,
vignetted lighting stages, neural synaptic fabrics, and particle starfields.
"""

from ._bg_atmosphere import LayeredAtmosphere
from ._bg_base import AnimatedBackground, STUDIO_THEMES, _bake_dithered_backdrop
from ._bg_fields import GradientBackground, NeuralNetworkBackground, ParticleField, StarField
from ._bg_grid import MathGridBackground
from ._bg_paper import PAPER_PRESETS, PaperBackground
from ._bg_room import STUDIO_ROOM_PRESETS, StudioRoomBackdrop
from ._bg_studio import ARCHITECTURAL_STUDIO_STYLES, ArchitecturalStudioBackdrop
from .registry import (
    list_client_background_names,
    list_client_backgrounds,
    load_client_backgrounds,
    resolve_background,
    run_client_background_check_cli,
    validate_client_backgrounds,
)

__all__ = [
    "AnimatedBackground",
    "ARCHITECTURAL_STUDIO_STYLES",
    "ArchitecturalStudioBackdrop",
    "LayeredAtmosphere",
    "MathGridBackground",
    "GradientBackground",
    "NeuralNetworkBackground",
    "ParticleField",
    "StarField",
    "PaperBackground",
    "PAPER_PRESETS",
    "STUDIO_THEMES",
    "StudioRoomBackdrop",
    "STUDIO_ROOM_PRESETS",
    "list_client_background_names",
    "list_client_backgrounds",
    "load_client_backgrounds",
    "resolve_background",
    "run_client_background_check_cli",
    "validate_client_backgrounds",
]
