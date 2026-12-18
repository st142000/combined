"""
Engine Camera Subsystem
Provides professional 2D and 3D camera systems:
  - camera_2d: 2D orthographic camera with coordinate projection and auto-zoom (Camera2D)
  - camera_3d: 6-DOF 3D perspective camera with spherical orbiting and matrix generation (Camera3D, Quaternion)
  - gl_camera: Hardware OpenGL 3D camera and matrix projection (GL3DCamera)
"""

from .camera_2d import Camera2D
from .camera_3d import Camera3D, Quaternion
from .gl_camera import GL3DCamera
from .tabletop import TabletopCamera
from .drift import (
    CameraDrift,
    DriftSample,
    DRIFT_PRESETS,
    orbit_around_target,
    resolve_camera_drift_sample,
)

__all__ = [
    "Camera2D",
    "Camera3D",
    "GL3DCamera",
    "Quaternion",
    "TabletopCamera",
    "CameraDrift",
    "DriftSample",
    "DRIFT_PRESETS",
    "orbit_around_target",
    "resolve_camera_drift_sample",
]
