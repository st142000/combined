"""
Engine 3D Geometry and ModernGL Subsystem
Modular, production-grade 3D procedural shapes, meshes, coordinate systems, and hardware renderers:
  - polyhedra: Platonic solids, prisms, and pyramids
  - quadrics: Spherical and spherocylindrical quadric manifolds (Sphere, Hemisphere, Capsule)
  - conics: Ruled solids of revolution (Cylinder, Cone, Frustum)
  - surfaces: Toroidal manifolds, parametric surfaces, and Surface3D
  - mesh: CPU & GPU polygon meshes (Mesh3D), procedural wireframes (Wireframe), RotatingObject
  - axes: 3D coordinate frames, tick marks, and billboard labels (Axes3D)
  - text: 3D billboard text pinned in world space (Text3D)
  - gl_camera / gl_material / gl_mesh / gl_renderer / gl_scene: ModernGL 3D pipeline (GL3DRenderer, GL3DMesh, GL3DCamera, GL3DMaterial, GL3DScene)
  - base: Base infrastructure, PBR materials, and ModernGL compilation
"""

from engine.camera import Camera3D, Quaternion
from engine.shaders import is_moderngl_available

from .base import _Shape3DBase
from ._helpers import (
    _get_shape_font,
    _ensure_outward_faces,
    _project_verts,
)

from .mesh import Mesh3D
from .wireframe import Wireframe, RotatingObject

from .axes import (
    Axes3D,
)

from .text import (
    Text3D,
)

from .surfaces import (
    Torus3D,
    ParametricSurface3D,
    Surface3D,
)

from .polyhedra import (
    Cube3D,
    Cuboid3D,
    Prism3D,
    Pyramid3D,
)
from .platonic import (
    Tetrahedron3D,
    Octahedron3D,
    Icosahedron3D,
    Dodecahedron3D,
)

from .quadrics import (
    Sphere3D,
    Hemisphere3D,
    Capsule3D,
)

from .conics import (
    Cylinder3D,
    Cone3D,
    Frustum3D,
)

from .gl_camera import GL3DLight, GL3DCamera
from .gl_material import GL3DMaterial
from .gl_mesh import GL3DMesh
from .gl_renderer import GL3DRenderer, get_shared_gl3d_renderer
from .gl_scene import GL3DScene

from .loaders import (
    load_obj,
    load_stl,
    load_gltf,
    load_mesh,
)

from .animations import (
    Group3D,
    Rotate3D,
    Orient3D,
    Move3D,
    Scale3D,
    OrbitCamera3D,
    FlyCamera3D,
    SplineCamera3D,
    WhipPanCamera3D,
    MaterialPulse3D,
)
from .bridge import (
    ExtrudedShape3D,
    SolidOfRevolution3D,
    SurfaceOfRevolution3D,
    TransitionCamera2Dto3D,
    match_2d_camera,
)

__all__ = [
    # Base
    "_Shape3DBase",
    "_get_shape_font",
    "_ensure_outward_faces",
    "_project_verts",
    # Meshes & Wireframes
    "Mesh3D",
    "Wireframe",
    "RotatingObject",
    # Axes & Text
    "Axes3D",
    "Text3D",
    # Polyhedra & Platonic Solids
    "Cube3D",
    "Cuboid3D",
    "Prism3D",
    "Pyramid3D",
    "Tetrahedron3D",
    "Octahedron3D",
    "Icosahedron3D",
    "Dodecahedron3D",
    # Curved Solids & Revolution Manifolds
    "Sphere3D",
    "Cylinder3D",
    "Cone3D",
    "Capsule3D",
    "Hemisphere3D",
    "Frustum3D",
    # Toroidal & Parametric Surfaces
    "Torus3D",
    "ParametricSurface3D",
    "Surface3D",
    # ModernGL 3D Hardware Subsystem
    "Camera3D",
    "Quaternion",
    "GL3DLight",
    "GL3DCamera",
    "GL3DMaterial",
    "GL3DMesh",
    "GL3DRenderer",
    "get_shared_gl3d_renderer",
    "GL3DScene",
    "is_moderngl_available",
    # 3D Asset Importers
    "load_obj",
    "load_stl",
    "load_gltf",
    "load_mesh",
    # 3D Hierarchy & Animations
    "Group3D",
    "Rotate3D",
    "Orient3D",
    "Move3D",
    "Scale3D",
    "OrbitCamera3D",
    "FlyCamera3D",
    "SplineCamera3D",
    "WhipPanCamera3D",
    "MaterialPulse3D",
    # 2D-to-3D Pedagogical Bridge
    "ExtrudedShape3D",
    "SolidOfRevolution3D",
    "SurfaceOfRevolution3D",
    "TransitionCamera2Dto3D",
    "match_2d_camera",
]
