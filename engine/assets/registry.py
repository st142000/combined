"""
Engine Assets - Registry & Presets Module
Maintains the centralized metadata catalog, physical selection boundaries,
anchors, and factory mappings for all custom procedural assets.
"""

from typing import Any, Dict, List

from engine.assets.classroom import Blackboard, PerspectiveStage, draw_blackboard, draw_perspective_stage
from engine.assets.electronics import Monitor, draw_monitor
from engine.assets._car_wheels import Car, draw_car
from engine.assets._rocket import Rocket, draw_rocket


ASSET_REGISTRY: Dict[str, Dict[str, Any]] = {
    "rocket": {
        "class": Rocket,
        "draw_func": draw_rocket,
        "size": (72.0, 226.0),
        "size_flame": (72.0, 318.0),
        "offset": (0.0, -25.0),
        "offset_flame": (0.0, 21.0),
        "anchor": "center",
        "description": "High-fidelity aerospace rocket with supersonic plume and shock diamonds",
    },
    "car": {
        "class": Car,
        "draw_func": draw_car,
        "size": (136.0, 50.0),
        "offset": (0.0, 0.0),
        "anchor": "center",
        "description": "Aerodynamic sports coupe with fastback roofline, metallic chassis, and rotating 12-spoke diamond mesh BBS alloy wheels",
    },
    "monitor": {
        "class": Monitor,
        "draw_func": draw_monitor,
        "size": (344.0, 283.4),
        "offset": (0.0, 31.7),
        "anchor": "center",
        "description": "Workstation monitor display (screen, stand, and base)",
    },
    "blackboard": {
        "class": Blackboard,
        "draw_func": draw_blackboard,
        "size": (740.0, 760.0),
        "offset": (0.0, 0.0),
        "anchor": "top_left",
        "description": "Academic blackboard lecture frame",
    },
    "stage": {
        "class": PerspectiveStage,
        "draw_func": draw_perspective_stage,
        "size": (1920.0, 1080.0),
        "offset": (0.0, 0.0),
        "anchor": "center",
        "description": "3D Neon perspective stage with depth grid",
    },
    "cube": {
        "class": None,
        "draw_func": None,
        "size": (120.0, 120.0),
        "offset": (0.0, 0.0),
        "anchor": "center",
        "description": "3D Perspective Rotating Cube",
    },
    "star": {
        "class": None,
        "draw_func": None,
        "size": (54.0, 54.0),
        "offset": (0.0, 0.0),
        "anchor": "center",
        "description": "2D Vector Star Emblem",
    },
    "probe": {
        "class": None,
        "draw_func": None,
        "size": (48.0, 48.0),
        "offset": (0.0, 0.0),
        "anchor": "center",
        "description": "Interactive Coordinate Tangent Probe",
    },
    "character": {
        "class": None,
        "draw_func": None,
        "size": (115.0, 245.0),
        "offset": (0.0, 10.0),
        "anchor": "center",
        "description": "Rigged puppet character with FK skeletal rig",
    },
}


def get_asset_bounds(asset_type: str, show_flame: bool = False) -> Dict[str, Any]:
    """Returns bounding box dimensions (size, offset, anchor) for a registered asset identifier."""
    if not isinstance(asset_type, str):
        raise TypeError(f"Expected str for asset_type, got {type(asset_type).__name__}")
    key = asset_type.strip().lower()
    if key not in ASSET_REGISTRY:
        raise ValueError(f"Unknown asset type: {asset_type!r}; expected one of: {', '.join(sorted(ASSET_REGISTRY))}")
    item = ASSET_REGISTRY[key]
    use_flame = key == "rocket" and show_flame
    return {
        "size": item.get("size_flame", item["size"]) if use_flame else item["size"],
        "offset": item.get("offset_flame", item["offset"]) if use_flame else item["offset"],
        "anchor": item["anchor"],
    }


def list_available_assets() -> List[str]:
    """Returns a list of all registered asset identifiers."""
    return list(ASSET_REGISTRY.keys())


__all__ = ["ASSET_REGISTRY", "get_asset_bounds", "list_available_assets"]
