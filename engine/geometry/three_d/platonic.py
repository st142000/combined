"""
Engine 3D Geometry: Regular Platonic Solids
Four regular convex Platonic solids (tetrahedron, octahedron, icosahedron, dodecahedron)
sharing a unified edge/radius constructor and symmetrical geometry pipeline.
"""

import math
from typing import Optional

from .base import _Shape3DBase
from ._helpers import _ensure_outward_faces


class _RegularPlatonic3D(_Shape3DBase):
    """Shared edge/size/circumradius initialization and accessors for Platonic solids."""

    _RADIUS_TO_EDGE_FACTOR: float = 1.0

    def __init__(
        self,
        edge: float = 200.0,
        radius: Optional[float] = None,
        **opts,
    ):
        """Initialize instance state."""
        edge_val = float(radius) * self._RADIUS_TO_EDGE_FACTOR if radius is not None else float(edge)
        self.edge = float(edge_val)
        super().__init__(**opts)


class Tetrahedron3D(_RegularPlatonic3D):
    """Animated regular tetrahedron with height, inradius, circumradius, volume, and surface_area."""

    _RADIUS_TO_EDGE_FACTOR = 4.0 / math.sqrt(6)

    def _build_geometry(self):
        """Internal helper to build geometry."""
        a = self.edge
        verts_raw = [(1, 1, 1), (1, -1, -1), (-1, 1, -1), (-1, -1, 1)]
        scale = a / (2 * math.sqrt(2))
        verts = [(x * scale, y * scale, z * scale) for x, y, z in verts_raw]
        faces = [[0, 1, 2], [0, 1, 3], [0, 2, 3], [1, 2, 3]]
        edges = [(0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3)]
        return verts, faces, edges

    @property
    def height(self) -> float:
        """Returns regular tetrahedron height ``edge * sqrt(2/3)``."""
        return self.edge * math.sqrt(2 / 3)

    @property
    def inradius(self) -> float:
        """Inradius."""
        return self.edge / (2 * math.sqrt(6))

    @property
    def circumradius(self) -> float:
        """Circumradius."""
        return self.edge * math.sqrt(6) / 4

    @property
    def volume(self) -> float:
        """Returns regular tetrahedron volume."""
        return (self.edge ** 3) / (6 * math.sqrt(2))

    @property
    def surface_area(self) -> float:
        """Surface area."""
        return math.sqrt(3) * self.edge ** 2


class Octahedron3D(_RegularPlatonic3D):
    """Animated regular octahedron with inradius, circumradius, volume, and surface_area."""

    _RADIUS_TO_EDGE_FACTOR = math.sqrt(2)

    def _build_geometry(self):
        """Internal helper to build geometry."""
        a = self.edge / math.sqrt(2)
        verts = [
            (a, 0, 0), (-a, 0, 0),
            (0, a, 0), (0, -a, 0),
            (0, 0, a), (0, 0, -a),
        ]
        faces = [
            [0, 2, 4], [0, 4, 3], [0, 3, 5], [0, 5, 2],
            [1, 4, 2], [1, 3, 4], [1, 5, 3], [1, 2, 5],
        ]
        edges = [
            (0, 2), (0, 4), (0, 3), (0, 5),
            (1, 2), (1, 4), (1, 3), (1, 5),
            (2, 4), (4, 3), (3, 5), (5, 2),
        ]
        return verts, faces, edges

    @property
    def inradius(self) -> float:
        """Inradius."""
        return self.edge / math.sqrt(6)

    @property
    def circumradius(self) -> float:
        """Circumradius."""
        return self.edge / math.sqrt(2)

    @property
    def volume(self) -> float:
        """Returns regular octahedron volume."""
        return (math.sqrt(2) / 3) * self.edge ** 3

    @property
    def surface_area(self) -> float:
        """Surface area."""
        return 2 * math.sqrt(3) * self.edge ** 2


class Icosahedron3D(_RegularPlatonic3D):
    """Animated regular icosahedron (20 equilateral-triangle faces)."""

    _RADIUS_TO_EDGE_FACTOR = 4.0 / math.sqrt(10 + 2 * math.sqrt(5))

    def _build_geometry(self):
        """Internal helper to build geometry."""
        phi = (1 + math.sqrt(5)) / 2
        scale = self.edge / 2.0
        raw = [
            (0, 1, phi), (0, -1, phi), (0, 1, -phi), (0, -1, -phi),
            (phi, 0, 1), (-phi, 0, 1), (phi, 0, -1), (-phi, 0, -1),
            (1, phi, 0), (-1, phi, 0), (1, -phi, 0), (-1, -phi, 0),
        ]
        verts = [(x * scale, y * scale, z * scale) for x, y, z in raw]
        faces = _ensure_outward_faces(verts, [
            [0, 1, 4], [0, 4, 8], [0, 8, 9], [0, 9, 5], [0, 5, 1],
            [3, 2, 6], [3, 6, 10], [3, 10, 11], [3, 11, 7], [3, 7, 2],
            [1, 10, 4], [4, 6, 8], [8, 2, 9], [9, 7, 5], [5, 11, 1],
            [2, 7, 9], [2, 8, 6], [6, 4, 10], [10, 1, 11], [11, 5, 7],
        ])
        edge_set = {tuple(sorted((f[i], f[(i + 1) % len(f)]))) for f in faces for i in range(len(f))}
        return verts, faces, list(edge_set)

    @property
    def inradius(self) -> float:
        """Inradius."""
        phi = (1 + math.sqrt(5)) / 2
        return self.edge * phi ** 2 / (2 * math.sqrt(3))

    @property
    def circumradius(self) -> float:
        """Circumradius."""
        return self.edge * math.sqrt(10 + 2 * math.sqrt(5)) / 4

    @property
    def volume(self) -> float:
        """Returns regular icosahedron volume."""
        return (5 * self.edge ** 3 * (3 + math.sqrt(5))) / 12

    @property
    def surface_area(self) -> float:
        """Surface area."""
        return 5 * math.sqrt(3) * self.edge ** 2


class Dodecahedron3D(_RegularPlatonic3D):
    """Animated regular dodecahedron (12 pentagonal faces)."""

    _RADIUS_TO_EDGE_FACTOR = 2.0 / (math.sqrt(3) * ((1 + math.sqrt(5)) / 2))

    def __init__(self, edge: float = 120.0, radius: Optional[float] = None, **opts):
        """Initialize instance state."""
        super().__init__(edge=edge, radius=radius, **opts)

    def _build_geometry(self):
        """Internal helper to build geometry."""
        phi = (1 + math.sqrt(5)) / 2
        inv_phi = 1 / phi
        scale = self.edge / (2.0 / phi)
        raw = [
            (1, 1, 1), (1, 1, -1), (1, -1, 1), (1, -1, -1),
            (-1, 1, 1), (-1, 1, -1), (-1, -1, 1), (-1, -1, -1),
            (0, inv_phi, phi), (0, -inv_phi, phi), (0, inv_phi, -phi), (0, -inv_phi, -phi),
            (phi, 0, inv_phi), (-phi, 0, inv_phi), (phi, 0, -inv_phi), (-phi, 0, -inv_phi),
            (inv_phi, phi, 0), (-inv_phi, phi, 0), (inv_phi, -phi, 0), (-inv_phi, -phi, 0),
        ]
        verts = [(x * scale, y * scale, z * scale) for x, y, z in raw]
        faces = [
            [16, 17, 4, 8, 0], [0, 8, 9, 2, 12], [0, 12, 14, 1, 16],
            [1, 10, 5, 17, 16], [14, 3, 11, 10, 1], [2, 9, 6, 19, 18],
            [18, 3, 14, 12, 2], [18, 19, 7, 11, 3], [13, 6, 9, 8, 4],
            [17, 5, 15, 13, 4], [5, 10, 11, 7, 15], [6, 13, 15, 7, 19],
        ]
        edge_set = {tuple(sorted((f[i], f[(i + 1) % len(f)]))) for f in faces for i in range(len(f))}
        return verts, faces, list(edge_set)

    @property
    def inradius(self) -> float:
        """Inradius."""
        phi = (1 + math.sqrt(5)) / 2
        return self.edge * phi ** 2 / (2 * math.sqrt(3 - 1 / phi ** 2))

    @property
    def circumradius(self) -> float:
        """Circumradius."""
        phi = (1 + math.sqrt(5)) / 2
        return self.edge * math.sqrt(3) * phi / 2

    @property
    def volume(self) -> float:
        """Returns regular dodecahedron volume."""
        return self.edge ** 3 * (15 + 7 * math.sqrt(5)) / 4

    @property
    def surface_area(self) -> float:
        """Surface area."""
        return 3 * self.edge ** 2 * math.sqrt(25 + 10 * math.sqrt(5))


__all__ = [
    "Tetrahedron3D",
    "Octahedron3D",
    "Icosahedron3D",
    "Dodecahedron3D",
]
