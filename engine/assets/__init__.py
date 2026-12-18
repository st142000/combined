"""
Engine Assets Package
Modular, high-fidelity visual assets and environment props for mathematical,
educational, and narrative animations.
"""

from .base import (
    AssetBase,
    AssetBounds,
    fillet_polyline,
    get_asset_surface_cache,
    cache_asset_picture,
    clear_all_asset_caches,
    ensure_straight_alpha,
    resolve_asset_space,
)

from ._car_wheels import Car, draw_car
from ._rocket import Rocket, draw_rocket

from .classroom import (
    Blackboard,
    draw_blackboard,
    PerspectiveStage,
    draw_perspective_stage,
)

from .electronics import (
    Monitor,
    draw_monitor,
)

from .registry import (
    ASSET_REGISTRY,
    get_asset_bounds,
    list_available_assets,
)

from .renderer import AssetRenderer

__all__ = [
    # Core Base & Infrastructure
    "AssetBase",
    "AssetBounds",
    "fillet_polyline",
    "get_asset_surface_cache",
    "cache_asset_picture",
    "clear_all_asset_caches",
    "ensure_straight_alpha",
    "resolve_asset_space",
    # Vehicles
    "Rocket",
    "draw_rocket",
    "Car",
    "draw_car",
    # Classroom & Environment
    "Blackboard",
    "draw_blackboard",
    "PerspectiveStage",
    "draw_perspective_stage",
    # Electronics & Hardware
    "Monitor",
    "draw_monitor",
    # Registry & Metadata
    "ASSET_REGISTRY",
    "get_asset_bounds",
    "list_available_assets",
    # Unified Procedural Renderer
    "AssetRenderer",
]
