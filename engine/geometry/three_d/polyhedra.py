"""
Engine 3D Geometry: Polyhedra and Platonic Solids
Procedural 3D polyhedral geometry featuring regular Platonic solids,
prisms, and pyramids with exact dihedral symmetries and outward face normals.
"""

import math
from typing import Tuple, List, Optional, Union

from .base import _Shape3DBase

class Cube3D(_Shape3DBase):
    """
    Animated 3D cube (regular hexahedron).

    Mathematical parameters
    ─────────────────────────
    size         : Side length in logical pixels.

    Derived properties
    ───────────────────
    volume, surface_area, face_diagonal, space_diagonal.

    Pedagogical features
    ─────────────────────
    show_labels  : Draw vertex labels (A–H) as billboard text.
    vertex_names : Override the default A–H labels.
    """

    def __init__(self, size: float = 200.0, **opts):
        """Initialize instance state."""
        for alias_key in ("side", "side_length"):
            if alias_key in opts:
                alt = opts.pop(alias_key)
                if alt is not None:
                    size = alt
        self.size = float(size)
        opts.setdefault("vertex_names", list("ABCDEFGH"))
        opts.setdefault("label_size", 22.0)
        opts.setdefault("label_font", "FiraCode-Bold.ttf")
        super().__init__(**opts)

    def _build_geometry(self):
        """Internal helper to build geometry."""
        h = self.size / 2
        verts = [
            (-h, -h, -h), ( h, -h, -h), ( h,  h, -h), (-h,  h, -h),  # back  0-3
            (-h, -h,  h), ( h, -h,  h), ( h,  h,  h), (-h,  h,  h),  # front 4-7
        ]
        faces = [
            [0, 3, 2, 1],  # back
            [4, 5, 6, 7],  # front
            [0, 1, 5, 4],  # bottom
            [2, 3, 7, 6],  # top
            [0, 4, 7, 3],  # left
            [1, 2, 6, 5],  # right
        ]
        edges = [
            (0,1),(1,2),(2,3),(3,0),
            (4,5),(5,6),(6,7),(7,4),
            (0,4),(1,5),(2,6),(3,7),
        ]
        return verts, faces, edges

    @property
    def volume(self) -> float:
        """Returns cube volume ``size**3``."""
        return self.size ** 3

    @property
    def surface_area(self) -> float:
        """Surface area."""
        return 6 * self.size ** 2

    @property
    def face_diagonal(self) -> float:
        """Face diagonal."""
        return self.size * math.sqrt(2)

    @property
    def space_diagonal(self) -> float:
        """Space diagonal."""
        return self.size * math.sqrt(3)


# ─────────────────────────────────────────────────────────────────────────────
# Cuboid3D
# ─────────────────────────────────────────────────────────────────────────────


class Cuboid3D(_Shape3DBase):
    """
    Animated 3D cuboid (rectangular box).

    Mathematical parameters
    ─────────────────────────
    width  : x-extent (logical px)
    height : y-extent (logical px)
    depth  : z-extent (logical px)

    Derived properties
    ───────────────────
    volume, surface_area, space_diagonal.
    """

    def __init__(
        self,
        width: float = 300.0,
        height: float = 200.0,
        depth: float = 200.0,
        dimensions: Optional[Union[Tuple[float, float, float], List[float]]] = None,
        **kwargs,
    ):
        """Initialize instance state."""
        if dimensions is not None and len(dimensions) >= 3:
            width, height, depth = dimensions[0], dimensions[1], dimensions[2]
        self.width = float(width)
        self.height = float(height)
        self.depth = float(depth)
        super().__init__(**kwargs)

    def _build_geometry(self):
        """Internal helper to build geometry."""
        hw, hh, hd = self.width/2, self.height/2, self.depth/2
        verts = [
            (-hw, -hh, -hd), ( hw, -hh, -hd), ( hw,  hh, -hd), (-hw,  hh, -hd),
            (-hw, -hh,  hd), ( hw, -hh,  hd), ( hw,  hh,  hd), (-hw,  hh,  hd),
        ]
        faces = [
            [0,3,2,1],[4,5,6,7],[0,1,5,4],
            [2,3,7,6],[0,4,7,3],[1,2,6,5],
        ]
        edges = [
            (0,1),(1,2),(2,3),(3,0),
            (4,5),(5,6),(6,7),(7,4),
            (0,4),(1,5),(2,6),(3,7),
        ]
        return verts, faces, edges

    @property
    def volume(self) -> float:
        """Returns cuboid volume ``width * height * depth``."""
        return self.width * self.height * self.depth

    @property
    def surface_area(self) -> float:
        """Surface area."""
        return 2 * (self.width*self.height + self.height*self.depth + self.width*self.depth)

    @property
    def space_diagonal(self) -> float:
        """Space diagonal."""
        return math.hypot(math.hypot(self.width, self.height), self.depth)


# ─────────────────────────────────────────────────────────────────────────────
# Sphere3D
# ─────────────────────────────────────────────────────────────────────────────


class Pyramid3D(_Shape3DBase):
    """
    Animated square-base pyramid.

    Mathematical parameters
    ─────────────────────────
    base    : Side length of the square base (logical px).
    height  : Pyramid height above the base centre (logical px).

    Derived properties
    ───────────────────
    slant_height, volume, lateral_area, base_area, total_surface_area.
    """

    def __init__(
        self,
        base: float = 200.0,
        height: float = 250.0,
        **kwargs,
    ):
        """Initialize instance state."""
        self.base = float(base)
        self.height = float(height)
        super().__init__(**kwargs)

    def _build_geometry(self):
        """Internal helper to build geometry."""
        h2 = self.base / 2
        hy = self.height / 2.0
        verts = [
            (-h2, -hy, -h2), ( h2, -hy, -h2),
            ( h2, -hy,  h2), (-h2, -hy,  h2),
            (  0,  hy,   0),
        ]
        apex = 4
        faces = [
            [0, 1, 2, 3],
            [0, 1, apex],
            [1, 2, apex],
            [2, 3, apex],
            [3, 0, apex],
        ]
        edges = [
            (0,1),(1,2),(2,3),(3,0),
            (0,apex),(1,apex),(2,apex),(3,apex),
        ]
        return verts, faces, edges

    @property
    def slant_height(self) -> float:
        """Slant height."""
        return math.hypot(self.base / 2, self.height)

    @property
    def volume(self) -> float:
        """Returns square pyramid volume ``(1/3) * base**2 * height``."""
        return (1/3) * self.base**2 * self.height

    @property
    def base_area(self) -> float:
        """Base area."""
        return self.base**2

    @property
    def lateral_area(self) -> float:
        """Lateral area."""
        return 2 * self.base * self.slant_height

    @property
    def total_surface_area(self) -> float:
        """Total surface area."""
        return self.base_area + self.lateral_area

    @property
    def surface_area(self) -> float:
        """Surface area."""
        return self.total_surface_area


# ─────────────────────────────────────────────────────────────────────────────
# Prism3D
# ─────────────────────────────────────────────────────────────────────────────


class Prism3D(_Shape3DBase):
    """
    Animated regular polygonal prism (e.g. triangular prism, hexagonal prism).

    Mathematical parameters
    ─────────────────────────
    base_radius : Circumradius of regular n-gon base (logical px).
    height      : Height between bottom and top polygonal bases (logical px).
    sides       : Number of sides of the base polygon (3 = triangular, 6 = hexagonal).

    Derived properties
    ───────────────────
    volume, surface_area, base_area, lateral_area, side_length.
    """

    def __init__(
        self,
        base_radius: float = 120.0,
        height: float = 200.0,
        sides: int = 3,
        **kwargs,
    ):
        """Initialize instance state."""
        radius = kwargs.pop("radius", None)
        if radius is not None:
            base_radius = radius
        n_sides = kwargs.pop("n_sides", None)
        if n_sides is not None:
            sides = n_sides
        self.base_radius = float(base_radius)
        self.height = float(height)
        self.sides = max(3, int(sides))
        super().__init__(**kwargs)

    def _build_geometry(self):
        """Internal helper to build geometry."""
        verts, faces, edges = [], [], []
        r, h, n = self.base_radius, self.height, self.sides
        h2 = h / 2.0

        # Bottom n-gon vertices (y = -h2)
        for i in range(n):
            ang = 2.0 * math.pi * i / n
            verts.append((r * math.cos(ang), -h2, r * math.sin(ang)))

        # Top n-gon vertices (y = h2)
        for i in range(n):
            ang = 2.0 * math.pi * i / n
            verts.append((r * math.cos(ang), h2, r * math.sin(ang)))

        # Bottom face: reversed for outward normal (downward)
        faces.append([i for i in reversed(range(n))])
        # Top face: counter-clockwise for outward normal (upward)
        faces.append([n + i for i in range(n)])

        # Lateral rectangular faces
        for i in range(n):
            ni = (i + 1) % n
            faces.append([i, ni, n + ni, n + i])
            edges.extend([(i, ni), (n + i, n + ni), (i, n + i)])

        return verts, faces, edges

    @property
    def side_length(self) -> float:
        """Side length."""
        return 2.0 * self.base_radius * math.sin(math.pi / self.sides)

    @property
    def base_area(self) -> float:
        """Base area."""
        return 0.5 * self.sides * (self.base_radius ** 2) * math.sin(2.0 * math.pi / self.sides)

    @property
    def lateral_area(self) -> float:
        """Lateral area."""
        return self.sides * self.side_length * self.height

    @property
    def volume(self) -> float:
        """Returns prism volume ``base_area * height``."""
        return self.base_area * self.height

    @property
    def surface_area(self) -> float:
        """Surface area."""
        return 2.0 * self.base_area + self.lateral_area


__all__ = [
    "Cube3D",
    "Cuboid3D",
    "Prism3D",
    "Pyramid3D",
]
