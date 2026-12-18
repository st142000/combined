"""
Engine Assets - Unified Renderer Module
Provides `AssetRenderer` acting as the procedural asset hub for scenes,
video pipelines, and interactive editor tools.
"""

from typing import Any, Dict, Optional

from engine.assets._opts import mirror_opts_signature
from engine.assets.base import clear_all_asset_caches
from engine.assets.classroom import draw_blackboard, draw_perspective_stage
from engine.assets.electronics import draw_monitor
from engine.assets.registry import get_asset_bounds as _registry_get_bounds
from engine.assets._car_wheels import draw_car
from engine.assets._rocket import draw_rocket
from engine.core.rect import Rect
from engine.core.surface import Surface


class AssetRenderer:
    """Unified multi-asset procedural renderer attached to scenes via `self.assets`."""

    def __init__(self, scene: Any):
        """Initialize instance state."""
        self.scene = scene

    def clear_cache(self) -> None:
        """Clears all pre-rendered asset surface caches."""
        clear_all_asset_caches()

    @classmethod
    def get_asset_bounds(cls, asset_type: str, show_flame: bool = False) -> Dict[str, Any]:
        """Returns physical bounding box dimensions (size, offset, anchor) for a registered asset."""
        return _registry_get_bounds(asset_type, show_flame=show_flame)

    def draw_blackboard(
        self, x: float, y: float, w: float, h: float, alpha: int = 255,
        surface: Optional[Surface] = None, camera: Optional[Any] = None,
        scale: float = 1.0, **kwargs,
    ) -> Rect:
        """Renders an academic blackboard asset and returns its inner writing Rect."""
        return draw_blackboard(
            x=x, y=y, w=w, h=h, alpha=alpha, surface=surface, camera=camera,
            scale=scale, scene=self.scene, **kwargs,
        )

    def draw_perspective_stage(
        self, w: Optional[int] = None, h: Optional[int] = None, camera: Optional[Any] = None,
        surface: Optional[Surface] = None, scale: Optional[float] = None,
        alpha: int = 255, **kwargs,
    ) -> None:
        """Renders a 3D perspective stage with a neon depth grid."""
        draw_perspective_stage(
            w=w, h=h, camera=camera, surface=surface, scene=self.scene,
            scale=scale, alpha=alpha, **kwargs,
        )

    def draw_monitor(
        self, x: float, y: float, w: float = 320.0, h: float = 220.0, alpha: int = 255,
        surface: Optional[Surface] = None, camera: Optional[Any] = None,
        scale: float = 1.0, **kwargs,
    ) -> Rect:
        """Renders a workstation monitor asset and returns its inner screen Rect."""
        return draw_monitor(
            x=x, y=y, w=w, h=h, alpha=alpha, surface=surface, camera=camera,
            scale=scale, scene=self.scene, **kwargs,
        )

    def draw_rocket(
        self, x: float, y: float, scale: float = 1.0, frame: int = 0, alpha: int = 255,
        surface: Optional[Surface] = None, camera: Optional[Any] = None,
        show_flame: bool = True, **kwargs,
    ) -> None:
        """Renders an aerospace rocket asset with supersonic flame plume and shock diamonds."""
        draw_rocket(
            x=x, y=y, scale=scale, frame=frame, alpha=alpha, surface=surface,
            camera=camera, show_flame=show_flame, scene=self.scene, **kwargs,
        )

    def draw_car(
        self, x: float, y: float, scale: float = 1.0, frame: int = 0, alpha: int = 255,
        surface: Optional[Surface] = None, camera: Optional[Any] = None, **kwargs,
    ) -> None:
        """Renders an aerodynamic sports coupe asset with rotating alloy wheels."""
        draw_car(
            x=x, y=y, scale=scale, frame=frame, alpha=alpha, surface=surface,
            camera=camera, scene=self.scene, **kwargs,
        )


mirror_opts_signature(AssetRenderer.draw_blackboard, draw_blackboard)
mirror_opts_signature(AssetRenderer.draw_perspective_stage, draw_perspective_stage)
mirror_opts_signature(AssetRenderer.draw_monitor, draw_monitor)
mirror_opts_signature(AssetRenderer.draw_rocket, draw_rocket)
mirror_opts_signature(AssetRenderer.draw_car, draw_car)

__all__ = ["AssetRenderer"]
