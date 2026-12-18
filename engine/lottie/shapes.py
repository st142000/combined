"""
Google Skia Lottie Engine — Vector Shape Primitives and Modifiers.
Implements the official Bodymovin / Lottie shape schema specification.
"""

from typing import List, Tuple, Optional, Dict, Any, Union
from engine.lottie.easing import build_scalar_keyframes

__all__ = [
    "LottieEllipse",
    "LottieFill",
    "LottiePath",
    "LottieRect",
    "LottieRepeater",
    "LottieRoundedCorners",
    "LottieShapeItem",
    "LottieStroke",
    "LottieTransform",
    "LottieTrimPath",
]


def _norm_color(c: Union[str, Tuple[int, ...], List[int]]) -> List[float]:
    """Converts a 0-255 RGB tuple/list or hex string to a 0.0-1.0 float list for Lottie."""
    if isinstance(c, str):
        h = c.strip().lstrip("#")
        if len(h) == 3:
            h = "".join(ch * 2 for ch in h)
        if len(h) >= 6:
            try:
                rgb = (int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16))
            except ValueError:
                rgb = (255, 255, 255)
        else:
            rgb = (255, 255, 255)
    elif isinstance(c, (tuple, list)) and len(c) >= 3:
        rgb = (int(round(c[0])), int(round(c[1])), int(round(c[2])))
    else:
        rgb = (255, 255, 255)
    return [
        round(max(0, min(255, rgb[0])) / 255.0, 4),
        round(max(0, min(255, rgb[1])) / 255.0, 4),
        round(max(0, min(255, rgb[2])) / 255.0, 4),
        1.0,
    ]


class LottieShapeItem:
    """Base class for any item appearing inside a Lottie shape group or shape layer."""

    def to_dict(self) -> Dict[str, Any]:
        """Serializes this shape item to its Bodymovin JSON dictionary representation."""
        raise NotImplementedError


class LottieFill(LottieShapeItem):
    """Vector fill element ('ty': 'fl')."""

    def __init__(
        self,
        color: Union[str, Tuple[int, int, int], List[int]] = (255, 255, 255),
        opacity: float = 100.0,
        name: str = "Fill",
        fill_rule: int = 1,
    ):
        """Initializes fill RGB/hex color, opacity percentage, winding rule (1=nonzero, 2=evenodd), and name."""
        self.color = color
        self.opacity = float(opacity)
        self.name = name
        self.fill_rule = 2 if int(fill_rule) == 2 else 1

    def to_dict(self) -> Dict[str, Any]:
        """Serializes fill parameters into a Bodymovin ``fl`` dictionary."""
        return {
            "ty": "fl",
            "nm": self.name,
            "c": {"a": 0, "k": _norm_color(self.color)},
            "o": {"a": 0, "k": float(self.opacity)},
            "r": self.fill_rule,
        }


class LottieStroke(LottieShapeItem):
    """Vector stroke element ('ty': 'st')."""

    def __init__(
        self,
        color: Union[str, Tuple[int, int, int], List[int]] = (255, 255, 255),
        width: float = 2.0,
        opacity: float = 100.0,
        cap: str = "round",
        join: str = "round",
        name: str = "Stroke",
    ):
        """Initializes stroke color, width, opacity, line cap, line join, and name."""
        self.color = color
        self.width = float(width)
        self.opacity = float(opacity)
        self.name = name
        cap_map = {"butt": 1, "round": 2, "square": 3}
        join_map = {"miter": 1, "round": 2, "bevel": 3}
        self.lc = cap_map.get(cap.lower(), 2)
        self.lj = join_map.get(join.lower(), 2)

    def to_dict(self) -> Dict[str, Any]:
        """Serializes stroke parameters into a Bodymovin ``st`` dictionary."""
        return {
            "ty": "st",
            "nm": self.name,
            "c": {"a": 0, "k": _norm_color(self.color)},
            "o": {"a": 0, "k": float(self.opacity)},
            "w": {"a": 0, "k": float(self.width)},
            "lc": self.lc,
            "lj": self.lj,
        }


class LottieTransform(LottieShapeItem):
    """Shape-level transform ('ty': 'tr')."""

    def __init__(
        self,
        pos: Tuple[float, float] = (0.0, 0.0),
        anchor: Tuple[float, float] = (0.0, 0.0),
        scale: Tuple[float, float] = (100.0, 100.0),
        rotation: float = 0.0,
        opacity: float = 100.0,
        name: str = "Transform",
    ):
        """Initializes position, anchor, scale, rotation, opacity, and transform group name."""
        self.pos = pos
        self.anchor = anchor
        self.scale = scale
        self.rotation = float(rotation)
        self.opacity = float(opacity)
        self.name = name

    def to_dict(self) -> Dict[str, Any]:
        """Serializes transform parameters into a Bodymovin ``tr`` dictionary."""
        return {
            "ty": "tr",
            "nm": self.name,
            "p": {"a": 0, "k": [float(self.pos[0]), float(self.pos[1])]},
            "a": {"a": 0, "k": [float(self.anchor[0]), float(self.anchor[1])]},
            "s": {"a": 0, "k": [float(self.scale[0]), float(self.scale[1])]},
            "r": {"a": 0, "k": float(self.rotation)},
            "o": {"a": 0, "k": float(self.opacity)},
        }


class LottieRect(LottieShapeItem):
    """Vector rectangle element ('ty': 'rc')."""

    def __init__(
        self,
        x: float = 0.0,
        y: float = 0.0,
        width: float = 100.0,
        height: float = 100.0,
        roundness: float = 0.0,
        name: str = "Rectangle",
    ):
        """Initializes center coordinates, dimensions, corner radius, and shape name."""
        self.x = float(x)
        self.y = float(y)
        self.width = float(width)
        self.height = float(height)
        self.roundness = float(roundness)
        self.name = name

    def to_dict(self) -> Dict[str, Any]:
        """Serializes rectangle parameters into a Bodymovin ``rc`` dictionary."""
        return {
            "ty": "rc",
            "nm": self.name,
            "d": 1,
            "p": {"a": 0, "k": [self.x, self.y]},
            "s": {"a": 0, "k": [self.width, self.height]},
            "r": {"a": 0, "k": self.roundness},
        }


class LottieEllipse(LottieShapeItem):
    """Vector ellipse/circle element ('ty': 'el')."""

    def __init__(
        self,
        cx: float = 0.0,
        cy: float = 0.0,
        rx: float = 50.0,
        ry: Optional[float] = None,
        name: str = "Ellipse",
    ):
        """Initializes ellipse center, semi-axes ``rx``/``ry``, and shape name."""
        self.cx = float(cx)
        self.cy = float(cy)
        self.rx = float(rx)
        self.ry = float(ry if ry is not None else rx)
        self.name = name

    def to_dict(self) -> Dict[str, Any]:
        """Serializes ellipse parameters into a Bodymovin ``el`` dictionary."""
        return {
            "ty": "el",
            "nm": self.name,
            "d": 1,
            "p": {"a": 0, "k": [self.cx, self.cy]},
            "s": {"a": 0, "k": [self.rx * 2.0, self.ry * 2.0]},
        }


class LottiePath(LottieShapeItem):
    """Vector Bézier path element ('ty': 'sh')."""

    def __init__(
        self,
        vertices: List[Tuple[float, float]],
        in_tangents: Optional[List[Tuple[float, float]]] = None,
        out_tangents: Optional[List[Tuple[float, float]]] = None,
        closed: bool = True,
        name: str = "Path",
    ):
        """Initializes path vertices, relative Bézier handles, closure flag, and name."""
        self.vertices = [[round(float(p[0]), 4), round(float(p[1]), 4)] for p in vertices]
        n = len(self.vertices)
        in_raw = [[round(float(p[0]), 4), round(float(p[1]), 4)] for p in in_tangents] if in_tangents else []
        out_raw = [[round(float(p[0]), 4), round(float(p[1]), 4)] for p in out_tangents] if out_tangents else []
        self.in_tangents = in_raw[:n] + [[0.0, 0.0] for _ in range(max(0, n - len(in_raw)))]
        self.out_tangents = out_raw[:n] + [[0.0, 0.0] for _ in range(max(0, n - len(out_raw)))]
        self.closed = bool(closed)
        self.name = name

    def to_dict(self) -> Dict[str, Any]:
        """Serializes Bézier vertices and tangents into a Bodymovin ``sh`` dictionary."""
        return {
            "ty": "sh",
            "nm": self.name,
            "d": 1,
            "ks": {
                "a": 0,
                "k": {
                    "v": self.vertices,
                    "i": self.in_tangents,
                    "o": self.out_tangents,
                    "c": self.closed,
                },
            },
        }


class LottieTrimPath(LottieShapeItem):
    """
    Trim Paths Modifier ('ty': 'tm').
    Allows animating the start, end, and offset of strokes for drawing/tracing effects.
    """

    def __init__(
        self,
        start: float = 0.0,
        end: float = 100.0,
        offset: float = 0.0,
        mode: int = 1,
        name: str = "TrimPaths",
    ):
        """Initializes trim percentages, degree offset, trim mode, and modifier name."""
        self.start = float(start)
        self.end = float(end)
        self.offset = float(offset)
        self.mode = mode
        self.name = name
        self.start_keyframes: Optional[List[Dict[str, Any]]] = None
        self.end_keyframes: Optional[List[Dict[str, Any]]] = None
        self.offset_keyframes: Optional[List[Dict[str, Any]]] = None

    def animate_start(self, keyframes: List[Tuple[float, float]], ease: Union[str, Dict[str, Any]] = "easeInOut") -> "LottieTrimPath":
        """Sets keyframes for trim start percentage [(frame, pct_0_to_100), ...]."""
        if len(keyframes) == 1:
            self.start = float(keyframes[0][1])
            self.start_keyframes = None
        else:
            self.start_keyframes = build_scalar_keyframes(keyframes, ease=ease)
        return self

    def animate_end(self, keyframes: List[Tuple[float, float]], ease: Union[str, Dict[str, Any]] = "easeInOut") -> "LottieTrimPath":
        """Sets keyframes for trim end percentage [(frame, pct_0_to_100), ...]."""
        if len(keyframes) == 1:
            self.end = float(keyframes[0][1])
            self.end_keyframes = None
        else:
            self.end_keyframes = build_scalar_keyframes(keyframes, ease=ease)
        return self

    def animate_offset(self, keyframes: List[Tuple[float, float]], ease: Union[str, Dict[str, Any]] = "easeInOut") -> "LottieTrimPath":
        """Sets keyframes for trim degree offset [(frame, deg_offset), ...]."""
        if len(keyframes) == 1:
            self.offset = float(keyframes[0][1])
            self.offset_keyframes = None
        else:
            self.offset_keyframes = build_scalar_keyframes(keyframes, ease=ease)
        return self

    def to_dict(self) -> Dict[str, Any]:
        """Serializes trim path keyframes and static properties into a Bodymovin ``tm`` dictionary."""
        s_dict = {"a": 1, "k": self.start_keyframes} if self.start_keyframes else {"a": 0, "k": self.start}
        e_dict = {"a": 1, "k": self.end_keyframes} if self.end_keyframes else {"a": 0, "k": self.end}
        o_dict = {"a": 1, "k": self.offset_keyframes} if self.offset_keyframes else {"a": 0, "k": self.offset}
        return {"ty": "tm", "nm": self.name, "s": s_dict, "e": e_dict, "o": o_dict, "m": self.mode}


class LottieRepeater(LottieShapeItem):
    """Repeater Modifier ('ty': 'rp') for radial and grid arrays."""

    def __init__(
        self,
        copies: int = 3,
        offset: float = 0.0,
        position_offset: Tuple[float, float] = (0.0, 0.0),
        rotation_offset: float = 0.0,
        scale_offset: Tuple[float, float] = (100.0, 100.0),
        start_opacity: float = 100.0,
        end_opacity: float = 100.0,
        name: str = "Repeater",
    ):
        """Initializes copy count, transform step offsets, opacity ramp, and modifier name."""
        self.copies = max(1, int(copies))
        self.offset = float(offset)
        self.pos_offset = (float(position_offset[0]), float(position_offset[1]))
        self.rot_offset = float(rotation_offset)
        self.scale_offset = (float(scale_offset[0]), float(scale_offset[1]))
        self.start_opacity = float(start_opacity)
        self.end_opacity = float(end_opacity)
        self.name = name

    def to_dict(self) -> Dict[str, Any]:
        """Serializes repeater copies and per-copy transform into a Bodymovin ``rp`` dictionary."""
        return {
            "ty": "rp",
            "nm": self.name,
            "c": {"a": 0, "k": self.copies},
            "o": {"a": 0, "k": self.offset},
            "m": 1,
            "tr": {
                "ty": "tr",
                "p": {"a": 0, "k": [self.pos_offset[0], self.pos_offset[1]]},
                "a": {"a": 0, "k": [0, 0]},
                "s": {"a": 0, "k": [self.scale_offset[0], self.scale_offset[1]]},
                "r": {"a": 0, "k": self.rot_offset},
                "so": {"a": 0, "k": self.start_opacity},
                "eo": {"a": 0, "k": self.end_opacity},
            },
        }


class LottieRoundedCorners(LottieShapeItem):
    """Rounded Corners Modifier ('ty': 'rd')."""

    def __init__(self, radius: float = 10.0, name: str = "RoundCorners"):
        """Initializes corner rounding radius in pixels and modifier name."""
        self.radius = float(radius)
        self.name = name

    def to_dict(self) -> Dict[str, Any]:
        """Serializes corner radius into a Bodymovin ``rd`` dictionary."""
        return {"ty": "rd", "nm": self.name, "r": {"a": 0, "k": self.radius}}
