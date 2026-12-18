"""
Google Skia Lottie Engine — Vector Shape Layers.
Represents native Bodymovin vector shape layers with animatable transforms and modifiers.
"""

from typing import List, Tuple, Optional, Dict, Any, Union
from engine.lottie.easing import (
    build_scalar_keyframes,
    build_vector_keyframes,
)
from engine.lottie.shapes import (
    LottieFill,
    LottieStroke,
    LottieTransform,
    LottieRect,
    LottieEllipse,
    LottiePath,
    LottieTrimPath,
    LottieRepeater,
    LottieRoundedCorners,
    LottieShapeItem,
)
from engine.lottie.svg_parser import svg_path_to_lottie_paths

__all__ = ["LottieShapeLayer"]


def _serialize_shape_node(node: Any) -> Any:
    """Recursively serializes live ``LottieShapeItem`` instances and group containers."""
    if isinstance(node, LottieShapeItem) or hasattr(node, "to_dict"):
        return node.to_dict()
    if isinstance(node, dict):
        if "it" in node and isinstance(node["it"], list):
            return {**node, "it": [_serialize_shape_node(sub) for sub in node["it"]]}
        return dict(node)
    return node


class LottieShapeLayer:
    """
    Represents a vector shape layer ('ty': 4) in a Lottie animation.
    Houses vector geometry, strokes, fills, trim paths, and transform keyframes.
    """

    def __init__(self, index: int, name: str, in_frame: float, out_frame: float):
        """Initializes shape layer identity, active frame span, and default transforms."""
        self.index = index
        self.name = name
        self.in_frame = float(in_frame)
        self.out_frame = float(out_frame)

        # Transform properties
        self.pos_keyframes: Optional[List[Dict[str, Any]]] = None
        self.scale_keyframes: Optional[List[Dict[str, Any]]] = None
        self.rot_keyframes: Optional[List[Dict[str, Any]]] = None
        self.opacity_keyframes: Optional[List[Dict[str, Any]]] = None

        self.static_pos: List[float] = [0.0, 0.0, 0.0]
        self.static_scale: List[float] = [100.0, 100.0, 100.0]
        self.static_rot: float = 0.0
        self.static_opacity: float = 100.0

        self.shapes: List[Any] = []

    # ── Static Transforms ──────────────────────────────────────────────────────

    def set_position(self, x: float, y: float) -> "LottieShapeLayer":
        """Sets the layer's static 2D anchor position, clearing any position keyframes."""
        self.static_pos = [float(x), float(y), 0.0]
        self.pos_keyframes = None
        return self

    def set_scale(self, sx_pct: float, sy_pct: float) -> "LottieShapeLayer":
        """Sets static X/Y scale percentages (100 = 100%), clearing any scale keyframes."""
        self.static_scale = [float(sx_pct), float(sy_pct), 100.0]
        self.scale_keyframes = None
        return self

    def set_rotation(self, deg: float) -> "LottieShapeLayer":
        """Sets static clockwise rotation in degrees, clearing any rotation keyframes."""
        self.static_rot = float(deg)
        self.rot_keyframes = None
        return self

    def set_opacity(self, pct: float) -> "LottieShapeLayer":
        """Sets static opacity percentage (0-100), clearing any opacity keyframes."""
        self.static_opacity = float(pct)
        self.opacity_keyframes = None
        return self

    # ── Keyframe Animations ───────────────────────────────────────────────────

    def animate_position(
        self,
        keyframes: List[Tuple[float, Tuple[float, float]]],
        ease: Union[str, Dict[str, Any]] = "easeInOut",
    ) -> "LottieShapeLayer":
        """keyframes: [(frame, (x, y)), ...]"""
        if len(keyframes) == 1:
            v = keyframes[0][1]
            return self.set_position(v[0], v[1])
        self.pos_keyframes = build_vector_keyframes(keyframes, ease=ease, dimension=3, default_z=0.0, spatial=True)
        return self

    def animate_scale(
        self,
        keyframes: List[Tuple[float, Tuple[float, float]]],
        ease: Union[str, Dict[str, Any]] = "easeInOut",
    ) -> "LottieShapeLayer":
        """keyframes: [(frame, (sx_pct, sy_pct)), ...]"""
        if len(keyframes) == 1:
            v = keyframes[0][1]
            return self.set_scale(v[0], v[1])
        self.scale_keyframes = build_vector_keyframes(keyframes, ease=ease, dimension=3, default_z=100.0, spatial=False)
        return self

    def animate_rotation(
        self,
        keyframes: List[Tuple[float, float]],
        ease: Union[str, Dict[str, Any]] = "easeInOut",
    ) -> "LottieShapeLayer":
        """keyframes: [(frame, deg), ...]"""
        if len(keyframes) == 1:
            return self.set_rotation(keyframes[0][1])
        self.rot_keyframes = build_scalar_keyframes(keyframes, ease=ease)
        return self

    def animate_opacity(
        self,
        keyframes: List[Tuple[float, float]],
        ease: Union[str, Dict[str, Any]] = "easeInOut",
    ) -> "LottieShapeLayer":
        """keyframes: [(frame, pct_0_to_100), ...]"""
        if len(keyframes) == 1:
            return self.set_opacity(keyframes[0][1])
        self.opacity_keyframes = build_scalar_keyframes(keyframes, ease=ease)
        return self

    # ── Vector Primitives ─────────────────────────────────────────────────────

    @staticmethod
    def _build_paint_items(
        name: str,
        fill_color: Optional[Union[str, Tuple[int, int, int], List[int]]],
        stroke_color: Optional[Union[str, Tuple[int, int, int], List[int]]],
        stroke_width: float,
        opacity: float,
        fill_rule: int = 1,
    ) -> List[LottieShapeItem]:
        """Appends Stroke before Fill (AE reverse-painter order) and trailing Transform."""
        items: List[LottieShapeItem] = []
        if stroke_color and stroke_width > 0:
            items.append(LottieStroke(color=stroke_color, width=stroke_width, opacity=opacity, name=f"{name}Stroke"))
        if fill_color:
            items.append(LottieFill(color=fill_color, opacity=opacity, name=f"{name}Fill", fill_rule=fill_rule))
        items.append(LottieTransform())
        return items

    def add_circle(
        self,
        cx: float = 0.0,
        cy: float = 0.0,
        radius: float = 50.0,
        fill_color: Optional[Union[str, Tuple[int, int, int]]] = (0, 229, 255),
        stroke_color: Optional[Union[str, Tuple[int, int, int]]] = None,
        stroke_width: float = 0.0,
        opacity: float = 100.0,
        name: str = "Circle",
    ) -> "LottieShapeLayer":
        """Adds a vector circle shape."""
        group_items: List[Any] = [
            LottieEllipse(cx=cx, cy=cy, rx=radius, ry=radius, name=name),
            *self._build_paint_items(name, fill_color, stroke_color, stroke_width, opacity),
        ]
        self.shapes.append({"ty": "gr", "nm": f"{name}Group", "it": group_items})
        return self

    def add_ellipse(
        self,
        cx: float = 0.0,
        cy: float = 0.0,
        rx: float = 50.0,
        ry: Optional[float] = None,
        fill_color: Optional[Union[str, Tuple[int, int, int]]] = (0, 229, 255),
        stroke_color: Optional[Union[str, Tuple[int, int, int]]] = None,
        stroke_width: float = 0.0,
        opacity: float = 100.0,
        name: str = "Ellipse",
    ) -> "LottieShapeLayer":
        """Adds a vector ellipse shape."""
        ry_val = ry if ry is not None else rx
        group_items: List[Any] = [
            LottieEllipse(cx=cx, cy=cy, rx=rx, ry=ry_val, name=name),
            *self._build_paint_items(name, fill_color, stroke_color, stroke_width, opacity),
        ]
        self.shapes.append({"ty": "gr", "nm": f"{name}Group", "it": group_items})
        return self

    def add_rect(
        self,
        x: float = 0.0,
        y: float = 0.0,
        width: float = 100.0,
        height: float = 100.0,
        roundness: float = 0.0,
        fill_color: Optional[Union[str, Tuple[int, int, int]]] = (255, 215, 64),
        stroke_color: Optional[Union[str, Tuple[int, int, int]]] = None,
        stroke_width: float = 0.0,
        opacity: float = 100.0,
        name: str = "Rectangle",
    ) -> "LottieShapeLayer":
        """Adds a vector rectangle shape."""
        group_items: List[Any] = [
            LottieRect(x=x, y=y, width=width, height=height, roundness=roundness, name=name),
            *self._build_paint_items(name, fill_color, stroke_color, stroke_width, opacity),
        ]
        self.shapes.append({"ty": "gr", "nm": f"{name}Group", "it": group_items})
        return self

    def add_path(
        self,
        vertices: List[Tuple[float, float]],
        in_tangents: Optional[List[Tuple[float, float]]] = None,
        out_tangents: Optional[List[Tuple[float, float]]] = None,
        closed: bool = True,
        fill_color: Optional[Union[str, Tuple[int, int, int]]] = None,
        stroke_color: Optional[Union[str, Tuple[int, int, int]]] = (255, 255, 255),
        stroke_width: float = 2.0,
        opacity: float = 100.0,
        name: str = "Path",
        fill_rule: int = 1,
    ) -> "LottieShapeLayer":
        """Adds a custom vector Bézier path shape."""
        lp = LottiePath(vertices=vertices, in_tangents=in_tangents, out_tangents=out_tangents, closed=closed, name=name)
        return self.add_paths([lp], fill_color=fill_color, stroke_color=stroke_color, stroke_width=stroke_width, opacity=opacity, name=name, fill_rule=fill_rule)

    def add_paths(
        self,
        paths: List[LottiePath],
        fill_color: Optional[Union[str, Tuple[int, int, int]]] = None,
        stroke_color: Optional[Union[str, Tuple[int, int, int]]] = (255, 255, 255),
        stroke_width: float = 2.0,
        opacity: float = 100.0,
        name: str = "Paths",
        fill_rule: int = 1,
    ) -> "LottieShapeLayer":
        """Adds multiple compound subpaths inside a single shared group (preserving compound holes)."""
        if not paths:
            return self
        group_items: List[Any] = [
            *paths,
            *self._build_paint_items(name, fill_color, stroke_color, stroke_width, opacity, fill_rule=fill_rule),
        ]
        self.shapes.append({"ty": "gr", "nm": f"{name}Group", "it": group_items})
        return self

    def add_svg_path(
        self,
        d_str: str,
        fill_color: Optional[Union[str, Tuple[int, int, int]]] = None,
        stroke_color: Optional[Union[str, Tuple[int, int, int]]] = (255, 255, 255),
        stroke_width: float = 2.0,
        opacity: float = 100.0,
        normalize_size: Optional[float] = None,
        center: bool = False,
        name: str = "SVGPath",
        fill_rule: int = 1,
    ) -> "LottieShapeLayer":
        """Parses an SVG path string ('d=...') and inserts it as vector Bézier shape(s)."""
        lottie_paths = svg_path_to_lottie_paths(
            d_str_or_path=d_str,
            normalize_size=normalize_size,
            center=center,
            name=name,
        )
        return self.add_paths(
            lottie_paths,
            fill_color=fill_color,
            stroke_color=stroke_color,
            stroke_width=stroke_width,
            opacity=opacity,
            name=name,
            fill_rule=fill_rule,
        )

    # ── Modifiers ─────────────────────────────────────────────────────────────

    def _insert_modifier(self, modifier: LottieShapeItem) -> None:
        """Appends a live modifier instance inside the active shape group before Transform."""
        if self.shapes and isinstance(self.shapes[-1], dict) and self.shapes[-1].get("ty") == "gr":
            items = self.shapes[-1]["it"]
            last = items[-1] if items else None
            is_tr = isinstance(last, LottieTransform) or (isinstance(last, dict) and last.get("ty") == "tr")
            if is_tr:
                items.insert(-1, modifier)
            else:
                items.append(modifier)
        else:
            self.shapes.append(modifier)

    def add_trim_path(
        self,
        start: float = 0.0,
        end: float = 100.0,
        offset: float = 0.0,
        mode: int = 1,
        name: str = "TrimPath",
    ) -> LottieTrimPath:
        """
        Adds a Trim Paths modifier. Animates stroke reveal, tracing, and progress.
        Returns the LottieTrimPath object to chain .animate_start(), .animate_end(), or .animate_offset().
        """
        trim = LottieTrimPath(start=start, end=end, offset=offset, mode=mode, name=name)
        self._insert_modifier(trim)
        return trim

    def add_repeater(
        self,
        copies: int = 3,
        offset: float = 0.0,
        position_offset: Tuple[float, float] = (0.0, 0.0),
        rotation_offset: float = 0.0,
        scale_offset: Tuple[float, float] = (100.0, 100.0),
        start_opacity: float = 100.0,
        end_opacity: float = 100.0,
        name: str = "Repeater",
    ) -> LottieRepeater:
        """Adds a Repeater modifier for radial and matrix arrays."""
        repeater = LottieRepeater(
            copies=copies,
            offset=offset,
            position_offset=position_offset,
            rotation_offset=rotation_offset,
            scale_offset=scale_offset,
            start_opacity=start_opacity,
            end_opacity=end_opacity,
            name=name,
        )
        self._insert_modifier(repeater)
        return repeater

    def add_rounded_corners(self, radius: float = 10.0, name: str = "RoundCorners") -> "LottieShapeLayer":
        """Adds a Rounded Corners modifier."""
        self._insert_modifier(LottieRoundedCorners(radius=radius, name=name))
        return self

    # ── Serialization ─────────────────────────────────────────────────────────

    def to_dict(self) -> Dict[str, Any]:
        """Converts layer into compliant Lottie layer dictionary."""
        ks: Dict[str, Any] = {
            "a": {"a": 0, "k": [0.0, 0.0, 0.0]},
        }
        # Position
        if self.pos_keyframes:
            ks["p"] = {"a": 1, "k": self.pos_keyframes}
        else:
            ks["p"] = {"a": 0, "k": self.static_pos}

        # Scale
        if self.scale_keyframes:
            ks["s"] = {"a": 1, "k": self.scale_keyframes}
        else:
            ks["s"] = {"a": 0, "k": self.static_scale}

        # Rotation
        if self.rot_keyframes:
            ks["r"] = {"a": 1, "k": self.rot_keyframes}
        else:
            ks["r"] = {"a": 0, "k": self.static_rot}

        # Opacity
        if self.opacity_keyframes:
            ks["o"] = {"a": 1, "k": self.opacity_keyframes}
        else:
            ks["o"] = {"a": 0, "k": self.static_opacity}

        return {
            "ddd": 0,
            "ind": self.index,
            "ty": 4,  # Shape layer
            "nm": self.name,
            "sr": 1,
            "ks": ks,
            "shapes": [_serialize_shape_node(s) for s in self.shapes],
            "ip": float(self.in_frame),
            "op": float(self.out_frame),
            "st": 0.0,
            "bm": 0,
        }

