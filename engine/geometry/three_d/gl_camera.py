"""
3D Lighting, Matrix Transformation Mathematics, and Hardware GL3DCamera.
"""

from dataclasses import dataclass
import math
from typing import List, Tuple, Union
import numpy as np

from engine.camera.gl_camera import GL3DCamera, _look_at_matrix


@dataclass
class GL3DLight:
    """3D light source descriptor supporting directional and point lights."""
    kind: str = "directional"  # "directional" or "point"
    direction: Tuple[float, float, float] = (0.5, 1.0, -0.8)
    position: Tuple[float, float, float] = (0.0, 400.0, -400.0)
    color: Tuple[float, float, float] = (1.0, 1.0, 1.0)
    intensity: float = 1.0
    range: float = 2000.0


def _ortho_matrix(left: float, right: float, bottom: float, top: float, near: float, far: float) -> np.ndarray:
    """Constructs a standard OpenGL 4x4 orthographic projection matrix for shadow maps."""
    m = np.zeros((4, 4), dtype=np.float32)
    rl = max(1e-5, float(right - left))
    tb = max(1e-5, float(top - bottom))
    fn = max(1e-5, float(far - near))
    m[0, 0] = 2.0 / rl
    m[1, 1] = 2.0 / tb
    m[2, 2] = -2.0 / fn
    m[0, 3] = -(right + left) / rl
    m[1, 3] = -(top + bottom) / tb
    m[2, 3] = -(far + near) / fn
    m[3, 3] = 1.0
    return m


def _euler_model_matrix(
    pos: Union[Tuple, List, np.ndarray],
    rot_deg: Union[Tuple, List, np.ndarray],
    scale: Union[Tuple, List, np.ndarray],
) -> np.ndarray:
    """Constructs a 4x4 model matrix from Translation, Z*Y*X Euler rotation, and Scale."""
    px, py, pz = pos
    rx, ry, rz = [math.radians(a) for a in rot_deg]
    cx, sx = math.cos(rx), math.sin(rx)
    cy, sy = math.cos(ry), math.sin(ry)
    cz, sz = math.cos(rz), math.sin(rz)

    R = np.array([
        [cz * cy, cz * sy * sx - sz * cx, cz * sy * cx + sz * sx],
        [sz * cy, sz * sy * sx + cz * cx, sz * sy * cx - cz * sx],
        [-sy, cy * sx, cy * cx],
    ], dtype=np.float32)
    M = np.eye(4, dtype=np.float32)
    M[:3, :3] = R @ np.diag(scale).astype(np.float32)
    M[:3, 3] = [px, py, pz]
    return M


__all__ = ["GL3DLight", "GL3DCamera", "_look_at_matrix"]
