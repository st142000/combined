"""
Physiological Signals & Electrophysiology Subsystem.
Canonical location: engine.biology.human_anatomy.systems
"""

from .cardiovascular import (
    compute_cardiac_phase,
    draw_ecg_strip,
)

from .neurology import (
    draw_action_potential_curve,
)

__all__ = [
    "compute_cardiac_phase",
    "draw_ecg_strip",
    "draw_action_potential_curve",
]
