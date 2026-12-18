"""
Character-specific eyebrow baseline, sizing, and expression tuning profiles.
"""

from typing import Any, Dict

from .types import Expression


_DEFAULT_EXPR_BROWS: Dict[Expression, Dict[str, float]] = {
    Expression.NEUTRAL:   {"rot_L": -2.5, "rot_R": 2.5,  "lift_L": -0.0025, "lift_R": -0.0025},
    Expression.HAPPY:     {"rot_L": -4.0, "rot_R": 4.0,  "lift_L": -0.006,  "lift_R": -0.006},
    Expression.SAD:       {"rot_L": 9,   "rot_R": -9,  "lift_L": -0.003, "lift_R": -0.003},
    Expression.SURPRISED: {"rot_L": -2,  "rot_R": 2,   "lift_L": -0.012, "lift_R": -0.012},
    Expression.ANGRY:     {"rot_L": -14, "rot_R": 14,  "lift_L": 0.001,  "lift_R": 0.001},
    Expression.THINKING:  {"rot_L": -3.0, "rot_R": -1.5, "lift_L": -0.0020, "lift_R": -0.0045},
}


def _make_brow_profile(
    base_gap: float = 0.006,
    width_factor: float = 1.0,
    height_factor: float = 1.0,
    spacing_mul: float = 1.0,
    overrides: Dict[Expression, Dict[str, float]] = None,
) -> Dict[str, Any]:
    """Builds an eyebrow profile dictionary merged atop canonical expression defaults."""
    expressions = {expr: dict(vals) for expr, vals in _DEFAULT_EXPR_BROWS.items()}
    if overrides:
        for expr, delta in overrides.items():
            expressions[expr].update(delta)
    return {
        "base_gap": base_gap,
        "width_factor": width_factor,
        "height_factor": height_factor,
        "spacing_mul": spacing_mul,
        "expressions": expressions,
    }


CHARACTER_EYEBROW_PROFILES: Dict[str, Dict[str, Any]] = {
    "athlete": _make_brow_profile(width_factor=1.04, height_factor=1.06),
    "child": _make_brow_profile(
        base_gap=0.0065,
        width_factor=1.04,
        height_factor=0.88,
        overrides={
            Expression.HAPPY: {"rot_L": -4, "rot_R": 4, "lift_L": -0.006, "lift_R": -0.006},
            Expression.SURPRISED: {"lift_L": -0.013, "lift_R": -0.013},
            Expression.ANGRY: {"rot_L": -12, "rot_R": 12},
            Expression.THINKING: {"rot_L": -4, "rot_R": -4},
        },
    ),
    "punk": _make_brow_profile(
        height_factor=0.94,
        overrides={Expression.ANGRY: {"rot_L": -15, "rot_R": 15}},
    ),
    "software_engineer": _make_brow_profile(
        overrides={Expression.ANGRY: {"rot_L": -13, "rot_R": 13}},
    ),
    "scientist": _make_brow_profile(
        overrides={Expression.ANGRY: {"rot_L": -12, "rot_R": 12}},
    ),
    "businessman": _make_brow_profile(
        width_factor=1.02,
        overrides={Expression.ANGRY: {"rot_L": -13, "rot_R": 13}},
    ),
    "aviator": _make_brow_profile(
        width_factor=1.02,
        overrides={Expression.ANGRY: {"rot_L": -13, "rot_R": 13}},
    ),
    "gentleman": _make_brow_profile(),
    "student": _make_brow_profile(
        width_factor=1.02,
        height_factor=0.96,
        overrides={
            Expression.HAPPY: {"rot_L": -4, "rot_R": 4},
            Expression.ANGRY: {"rot_L": -13, "rot_R": 13},
        },
    ),
    "casual": _make_brow_profile(
        width_factor=1.03,
        overrides={Expression.HAPPY: {"rot_L": -4, "rot_R": 4}},
    ),
    "woman_leader": _make_brow_profile(
        base_gap=0.0115,
        width_factor=0.98,
        height_factor=0.88,
        overrides={
            Expression.HAPPY: {"rot_L": -4, "rot_R": 4},
            Expression.SAD: {"rot_L": 10, "rot_R": -10},
            Expression.ANGRY: {"rot_L": -13, "rot_R": 13, "lift_L": 0.000, "lift_R": 0.000},
        },
    ),
    "classic_man": _make_brow_profile(width_factor=1.02, height_factor=1.02),
    "default": _make_brow_profile(),
}


def get_eyebrow_profile(config: Any) -> Dict[str, Any]:
    """Resolves the eyebrow tuning profile dictionary for a character config."""
    cid = getattr(config, "character_id", "") or (
        "aviator" if getattr(config, "glasses_style", "") == "aviator" else "default"
    )
    return CHARACTER_EYEBROW_PROFILES.get(cid, CHARACTER_EYEBROW_PROFILES["default"])


__all__ = ["CHARACTER_EYEBROW_PROFILES", "get_eyebrow_profile"]
