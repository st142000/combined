"""Organ-specific 3D clinical render helper wrappers."""

from typing import Any, Dict, Tuple

from engine.core.surface import Surface
from engine.utils.opts import expose_opts_signature, extract_opts
from ._three_d_organ import AnatomicalOrgan3D

__all__ = [
    "draw_3d_anatomical_abdomen",
    "draw_3d_anatomical_brain",
    "draw_3d_anatomical_full_body",
    "draw_3d_anatomical_heart",
    "draw_3d_anatomical_kidneys",
    "draw_3d_anatomical_lungs",
    "draw_3d_anatomical_organ",
    "draw_3d_anatomical_skeleton",
    "draw_3d_anatomical_skull",
]

_ORGAN_NODE_CACHE: Dict[Tuple[Any, ...], Any] = {}

_ORGAN_CALL_DEFAULTS: Dict[str, Any] = {
    "camera_distance": 460.0,
    "fov": 45.0,
    "light_dir": (0.5, 0.8, 1.0),
    "material": None,
    "view_mode": "solid",
    "mpr_slice": None,
    "show_compass": True,
    "show_graticule": True,
    "show_callouts": True,
    "show_calipers": False,
    "caliper_points": None,
    "bpm": 72.0,
    "show_telemetry": False,
    "telemetry_rect": None,
    "show_attribution": True,
    "alpha": 1.0,
    "target_pos": (0.0, 0.0, 0.0),
    "logical": True,
}

_HEART_DEFAULTS = {k: v for k, v in _ORGAN_CALL_DEFAULTS.items() if k in (
    "camera_distance", "bpm", "view_mode", "mpr_slice", "show_compass", "show_graticule",
    "show_callouts", "show_telemetry", "telemetry_rect", "show_attribution", "alpha",
)}
_CALIPER_ORGAN_DEFAULTS = {k: v for k, v in _ORGAN_CALL_DEFAULTS.items() if k in (
    "camera_distance", "view_mode", "mpr_slice", "show_compass", "show_graticule",
    "show_callouts", "show_calipers", "caliper_points", "show_attribution", "alpha",
)}
_BASIC_ORGAN_DEFAULTS = {k: v for k, v in _ORGAN_CALL_DEFAULTS.items() if k in (
    "camera_distance", "view_mode", "mpr_slice", "show_compass", "show_graticule", "show_callouts", "show_attribution", "alpha",
)}


def draw_3d_anatomical_organ(
    surface: Surface,
    organ: str = "heart",
    center: Tuple[float, float] = (960.0, 540.0),
    size: float = 380.0,
    yaw: float = 0.0,
    pitch: float = 0.0,
    roll: float = 0.0,
    **opts: Any,
) -> None:
    """Renders a clinical 3D medical anatomy scan directly onto a Surface using cached GPU buffers."""
    st = extract_opts(opts, _ORGAN_CALL_DEFAULTS, "draw_3d_anatomical_organ")
    material = st["material"]
    view_mode = st["view_mode"]
    cache_key = (organ.strip().lower(), view_mode.lower(), id(material) if material is not None else None)
    node = _ORGAN_NODE_CACHE.get(cache_key)
    if node is None:
        if len(_ORGAN_NODE_CACHE) >= 16:
            _ORGAN_NODE_CACHE.pop(next(iter(_ORGAN_NODE_CACHE))).release()
        node = AnatomicalOrgan3D(organ=organ, material=material, view_mode=view_mode)
        _ORGAN_NODE_CACHE[cache_key] = node

    node.x, node.y = float(center[0]), float(center[1])
    node.center = [float(center[0]), float(center[1])]
    node._synced_center = (float(center[0]), float(center[1]))
    node.size = float(size)
    node.yaw, node.pitch, node.roll = float(yaw), float(pitch), float(roll)
    node.camera_distance = float(st["camera_distance"])
    node.fov = float(st["fov"])
    node.light_dir = list(st["light_dir"])
    node.mpr_slice = dict(st["mpr_slice"]) if st["mpr_slice"] else None
    node.show_compass = bool(st["show_compass"])
    node.show_graticule = bool(st["show_graticule"])
    node.show_callouts = bool(st["show_callouts"])
    node.show_calipers = bool(st["show_calipers"])
    node.caliper_points = st["caliper_points"]
    node.bpm = float(st["bpm"])
    node.show_telemetry = bool(st["show_telemetry"])
    node.telemetry_rect = st["telemetry_rect"]
    node.show_attribution = bool(st["show_attribution"])
    node.alpha = float(st["alpha"])
    node.target_pos = list(st["target_pos"])
    node.logical = bool(st["logical"])
    node.draw(surface)


def draw_3d_anatomical_heart(
    surface: Surface, center: Tuple[float, float] = (960.0, 540.0), size: float = 380.0,
    yaw: float = 0.0, pitch: float = 0.0, roll: float = 0.0, **opts: Any,
) -> None:
    """Renders a clinical 3D patient heart with living myocardium PBR, coronary vessels, and Wiggers pulsation."""
    draw_3d_anatomical_organ(surface, organ="heart", center=center, size=size, yaw=yaw, pitch=pitch, roll=roll, **extract_opts(opts, _HEART_DEFAULTS, "draw_3d_anatomical_heart"))


def draw_3d_anatomical_brain(
    surface: Surface, center: Tuple[float, float] = (960.0, 540.0), size: float = 380.0,
    yaw: float = 0.0, pitch: float = 0.0, roll: float = 0.0, **opts: Any,
) -> None:
    """Renders a clinical 3D MRI brain with cerebral cortex PBR, ventricles, folia, and sulcal callouts."""
    draw_3d_anatomical_organ(surface, organ="brain", center=center, size=size, yaw=yaw, pitch=pitch, roll=roll, **extract_opts(opts, _BASIC_ORGAN_DEFAULTS, "draw_3d_anatomical_brain"))


def draw_3d_anatomical_skull(
    surface: Surface, center: Tuple[float, float] = (960.0, 540.0), size: float = 380.0,
    yaw: float = 0.0, pitch: float = 0.0, roll: float = 0.0, **opts: Any,
) -> None:
    """Renders a clinical 3D helical CT human skull, craniofacial skeleton & cervical spine (C1-C7)."""
    draw_3d_anatomical_organ(surface, organ="skull", center=center, size=size, yaw=yaw, pitch=pitch, roll=roll, **extract_opts(opts, _BASIC_ORGAN_DEFAULTS, "draw_3d_anatomical_skull"))


def draw_3d_anatomical_skeleton(
    surface: Surface, center: Tuple[float, float] = (960.0, 540.0), size: float = 380.0,
    yaw: float = 0.0, pitch: float = 0.0, roll: float = 0.0, **opts: Any,
) -> None:
    """Renders a clinical 3D helical CT human skeleton & cervical/thoracic/lumbar spine with cortical bone PBR."""
    draw_3d_anatomical_organ(surface, organ="skeleton", center=center, size=size, yaw=yaw, pitch=pitch, roll=roll, **extract_opts(opts, _BASIC_ORGAN_DEFAULTS, "draw_3d_anatomical_skeleton"))


def draw_3d_anatomical_lungs(
    surface: Surface, center: Tuple[float, float] = (960.0, 540.0), size: float = 380.0,
    yaw: float = 0.0, pitch: float = 0.0, roll: float = 0.0, **opts: Any,
) -> None:
    """Renders clinical 3D pulmonary lungs, trachea, and bronchial tree with respiratory PBR."""
    draw_3d_anatomical_organ(surface, organ="lungs", center=center, size=size, yaw=yaw, pitch=pitch, roll=roll, **extract_opts(opts, _CALIPER_ORGAN_DEFAULTS, "draw_3d_anatomical_lungs"))


def draw_3d_anatomical_abdomen(
    surface: Surface, center: Tuple[float, float] = (960.0, 540.0), size: float = 380.0,
    yaw: float = 0.0, pitch: float = 0.0, roll: float = 0.0, **opts: Any,
) -> None:
    """Renders clinical 3D abdominal viscera (liver, gallbladder, stomach, spleen, pancreas, colon)."""
    draw_3d_anatomical_organ(surface, organ="abdomen", center=center, size=size, yaw=yaw, pitch=pitch, roll=roll, **extract_opts(opts, _CALIPER_ORGAN_DEFAULTS, "draw_3d_anatomical_abdomen"))


def draw_3d_anatomical_kidneys(
    surface: Surface, center: Tuple[float, float] = (960.0, 540.0), size: float = 380.0,
    yaw: float = 0.0, pitch: float = 0.0, roll: float = 0.0, **opts: Any,
) -> None:
    """Renders clinical 3D renal & urinary system (bilateral kidneys, ureters, urinary bladder)."""
    draw_3d_anatomical_organ(surface, organ="kidneys", center=center, size=size, yaw=yaw, pitch=pitch, roll=roll, **extract_opts(opts, _CALIPER_ORGAN_DEFAULTS, "draw_3d_anatomical_kidneys"))


def draw_3d_anatomical_full_body(
    surface: Surface, center: Tuple[float, float] = (960.0, 540.0), size: float = 380.0,
    yaw: float = 0.0, pitch: float = 0.0, roll: float = 0.0, **opts: Any,
) -> None:
    """Renders integrated multi-system complete human body 3D atlas with physical depth buffering."""
    draw_3d_anatomical_organ(surface, organ="full_body", center=center, size=size, yaw=yaw, pitch=pitch, roll=roll, **extract_opts(opts, _CALIPER_ORGAN_DEFAULTS, "draw_3d_anatomical_full_body"))


expose_opts_signature(draw_3d_anatomical_organ, _ORGAN_CALL_DEFAULTS)
expose_opts_signature(draw_3d_anatomical_heart, _HEART_DEFAULTS)
expose_opts_signature(draw_3d_anatomical_brain, _BASIC_ORGAN_DEFAULTS)
expose_opts_signature(draw_3d_anatomical_skull, _BASIC_ORGAN_DEFAULTS)
expose_opts_signature(draw_3d_anatomical_skeleton, _BASIC_ORGAN_DEFAULTS)
expose_opts_signature(draw_3d_anatomical_lungs, _CALIPER_ORGAN_DEFAULTS)
expose_opts_signature(draw_3d_anatomical_abdomen, _CALIPER_ORGAN_DEFAULTS)
expose_opts_signature(draw_3d_anatomical_kidneys, _CALIPER_ORGAN_DEFAULTS)
expose_opts_signature(draw_3d_anatomical_full_body, _CALIPER_ORGAN_DEFAULTS)
