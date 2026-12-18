"""
Google Skia Media Engine — Native Animated SVG Generator.
Produces 100% W3C-compliant standalone Animated SVG files using SMIL and CSS3 animations.
Plays natively in all web browsers (Chrome, Safari, Firefox, Edge, iOS, Android) without JavaScript.
"""

from __future__ import annotations

import os
from typing import Any, Dict, List, Optional, Tuple, Union

from engine.utils.opts import expose_opts_signature, extract_opts

__all__ = ["AnimatedSVG"]

_RECT_OPT_DEFAULTS: Dict[str, Any] = {
    "fill": (255, 215, 64),
    "stroke": None,
    "stroke_width": 0.0,
    "opacity": 1.0,
    "elem_id": None,
}


def _rgb_hex(rgb: Tuple[int, int, int]) -> str:
    """Converts (r, g, b) tuple to hex string #rrggbb."""
    return f"#{int(rgb[0]):02x}{int(rgb[1]):02x}{int(rgb[2]):02x}"


class AnimatedSVG:
    """
    High-level programmatic builder for standalone Animated SVG vector files.
    Supports SMIL vector animations, transform sequences, and embedded CSS keyframes.
    """

    def __init__(
        self,
        width: int = 1920,
        height: int = 1080,
        duration: float = 3.0,
        loop: bool = True,
        bg_color: Optional[Tuple[int, int, int]] = None,
    ):
        """Initializes SVG canvas dimensions, animation timeline duration, loop mode, and background."""
        self.width = width
        self.height = height
        self.duration = float(duration)
        self.loop = loop
        self.bg_color = bg_color
        self._elements: List[str] = []
        self._animations: List[str] = []
        self._styles: List[str] = []
        self._elem_counter = 1

    def _next_id(self, prefix: str = "elem") -> str:
        """Allocates a deterministic unique element identifier with the given prefix."""
        eid = f"{prefix}_{self._elem_counter}"
        self._elem_counter += 1
        return eid

    def add_circle(
        self,
        cx: float,
        cy: float,
        r: float,
        fill: Optional[Tuple[int, int, int]] = (0, 229, 255),
        stroke: Optional[Tuple[int, int, int]] = None,
        stroke_width: float = 0.0,
        opacity: float = 1.0,
        elem_id: Optional[str] = None,
    ) -> str:
        """Adds an SVG circle element. Returns its element ID."""
        eid = elem_id or self._next_id("circle")
        fill_str = _rgb_hex(fill) if fill else "none"
        stroke_str = f'stroke="{_rgb_hex(stroke)}" stroke-width="{stroke_width}"' if stroke and stroke_width > 0 else ""
        op_str = f'opacity="{opacity}"' if opacity < 1.0 else ""
        self._elements.append(f'<circle id="{eid}" cx="{cx}" cy="{cy}" r="{r}" fill="{fill_str}" {stroke_str} {op_str} />')
        return eid

    def add_rect(
        self,
        x: float,
        y: float,
        width: float,
        height: float,
        rx: float = 0.0,
        ry: float = 0.0,
        **opts: Any,
    ) -> str:
        """Adds an SVG rectangle element. Returns its element ID."""
        st = extract_opts(opts, _RECT_OPT_DEFAULTS, "AnimatedSVG.add_rect")
        eid = st["elem_id"] or self._next_id("rect")
        fill = st["fill"]
        stroke = st["stroke"]
        sw = st["stroke_width"]
        opacity = st["opacity"]
        fill_str = _rgb_hex(fill) if fill else "none"
        stroke_str = f'stroke="{_rgb_hex(stroke)}" stroke-width="{sw}"' if stroke and sw > 0 else ""
        rx_str = f'rx="{rx}" ry="{ry or rx}"' if rx > 0 else ""
        op_str = f'opacity="{opacity}"' if opacity < 1.0 else ""
        self._elements.append(
            f'<rect id="{eid}" x="{x}" y="{y}" width="{width}" height="{height}" '
            f'{rx_str} fill="{fill_str}" {stroke_str} {op_str} />'
        )
        return eid

    def add_line(
        self,
        x1: float,
        y1: float,
        x2: float,
        y2: float,
        stroke: Tuple[int, int, int] = (255, 255, 255),
        stroke_width: float = 2.0,
        elem_id: Optional[str] = None,
    ) -> str:
        """Adds an SVG line element. Returns its element ID."""
        eid = elem_id or self._next_id("line")
        self._elements.append(
            f'<line id="{eid}" x1="{x1}" y1="{y1}" x2="{x2}" y2="{y2}" '
            f'stroke="{_rgb_hex(stroke)}" stroke-width="{stroke_width}" />'
        )
        return eid

    def add_path(
        self,
        d: str,
        fill: Optional[Tuple[int, int, int]] = None,
        stroke: Optional[Tuple[int, int, int]] = (255, 255, 255),
        stroke_width: float = 2.0,
        elem_id: Optional[str] = None,
    ) -> str:
        """Adds an SVG path element. Returns its element ID."""
        eid = elem_id or self._next_id("path")
        fill_str = _rgb_hex(fill) if fill else "none"
        stroke_str = f'stroke="{_rgb_hex(stroke)}" stroke-width="{stroke_width}"' if stroke and stroke_width > 0 else ""
        self._elements.append(f'<path id="{eid}" d="{d}" fill="{fill_str}" {stroke_str} />')
        return eid

    def add_text(
        self,
        text: str,
        x: float,
        y: float,
        font_size: int = 24,
        fill: Tuple[int, int, int] = (255, 255, 255),
        font_family: str = "Inter",
        anchor: str = "start",
        elem_id: Optional[str] = None,
    ) -> str:
        """Adds an SVG text element. Returns its element ID."""
        eid = elem_id or self._next_id("text")
        clean_text = text.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
        self._elements.append(
            f'<text id="{eid}" x="{x}" y="{y}" font-size="{font_size}" '
            f'font-family="{font_family}" fill="{_rgb_hex(fill)}" text-anchor="{anchor}">{clean_text}</text>'
        )
        return eid

    def animate_transform(
        self,
        target_id: str,
        transform_type: str,
        values: List[str],
        dur: Optional[float] = None,
        key_times: Optional[List[float]] = None,
        repeat_count: str = "indefinite",
    ) -> "AnimatedSVG":
        """Adds a SMIL <animateTransform> tag ('rotate', 'translate', 'scale', 'skewX', 'skewY')."""
        duration = dur if dur is not None else self.duration
        val_str = "; ".join(values)
        repeat = repeat_count if self.loop else "1"
        kt_str = f'keyTimes="{"; ".join(str(round(k, 3)) for k in key_times)}"' if key_times else ""
        self._animations.append(
            f'<animateTransform xlink:href="#{target_id}" attributeName="transform" type="{transform_type}" '
            f'values="{val_str}" {kt_str} dur="{duration}s" repeatCount="{repeat}" />'
        )
        return self

    def animate_attribute(
        self,
        target_id: str,
        attribute_name: str,
        values: List[Union[str, float, int]],
        dur: Optional[float] = None,
        key_times: Optional[List[float]] = None,
        repeat_count: str = "indefinite",
    ) -> "AnimatedSVG":
        """Adds a SMIL <animate> tag for scalar or path attributes."""
        duration = dur if dur is not None else self.duration
        val_str = "; ".join(str(v) for v in values)
        repeat = repeat_count if self.loop else "1"
        kt_str = f'keyTimes="{"; ".join(str(round(k, 3)) for k in key_times)}"' if key_times else ""
        self._animations.append(
            f'<animate xlink:href="#{target_id}" attributeName="{attribute_name}" '
            f'values="{val_str}" {kt_str} dur="{duration}s" repeatCount="{repeat}" />'
        )
        return self

    def to_svg(self) -> str:
        """Assembles and returns the complete W3C-compliant Animated SVG XML."""
        xml = [
            '<?xml version="1.0" encoding="utf-8"?>',
            f'<svg xmlns="http://www.w3.org/2000/svg" xmlns:xlink="http://www.w3.org/1999/xlink" '
            f'viewBox="0 0 {self.width} {self.height}" width="{self.width}" height="{self.height}">',
        ]
        if self._styles:
            xml.append("  <style>")
            xml.extend(f"    {s}" for s in self._styles)
            xml.append("  </style>")
        if self.bg_color:
            xml.append(f'  <rect width="100%" height="100%" fill="{_rgb_hex(self.bg_color)}" />')
        xml.append("  <!-- Vector Elements -->")
        xml.extend(f"  {elem}" for elem in self._elements)
        if self._animations:
            xml.append("  <!-- SMIL Vector Animations -->")
            xml.extend(f"  {anim}" for anim in self._animations)
        xml.append("</svg>")
        return "\n".join(xml)

    def save(self, output_path: str) -> str:
        """Writes the Animated SVG file to disk."""
        os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)
        with open(output_path, "w", encoding="utf-8") as f:
            f.write(self.to_svg())
        size_kb = os.path.getsize(output_path) / 1024.0
        print(f"[+] Animated SVG exported: {output_path} ({self.width}x{self.height}, {self.duration}s, {size_kb:.1f} KB)")
        return output_path


expose_opts_signature(AnimatedSVG.add_rect, _RECT_OPT_DEFAULTS)
