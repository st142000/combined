"""High-level primitive convenience methods (bar, circle, glow dot, pie sector) for GL2DRenderer."""

import math
from typing import List, Optional, Tuple, Union
import numpy as np

from engine.core import Surface

__all__ = ["_GL2DShapesMixin"]


def _extract_pie_colors(
    colors: Optional[Union[List[Tuple[int, int, int]], Tuple]],
    color: Optional[Tuple[int, int, int]],
    color2: Optional[Tuple[int, int, int]],
) -> Tuple[Tuple[int, int, int], Tuple[int, int, int]]:
    """Normalizes color inputs for ``render_pie_sector``."""
    if colors is not None and isinstance(colors, (list, tuple)):
        if len(colors) >= 2 and isinstance(colors[0], (list, tuple)):
            color, color2 = colors[0], colors[-1]
        elif len(colors) >= 1 and isinstance(colors[0], (list, tuple)):
            color, color2 = colors[0], None
        elif len(colors) >= 3 and isinstance(colors[0], (int, float)):
            color, color2 = colors, None
    c1 = color if color is not None else (255, 100, 50)
    c2 = color2 if color2 is not None else c1
    return c1, c2


class _GL2DShapesMixin:
    """High-level convenience shape builders backed by GL2DRenderer SDF/MSAA passes."""

    def render_bar(
        self,
        width: int,
        height: int,
        corner_radius: float = 0.0,
        colors: Union[Tuple[int, int, int], List[Tuple[int, int, int]]] = (0, 200, 255),
        fill_alpha: float = 1.0,
    ) -> Optional[Surface]:
        """Renders a bar with subpixel rounded corners and vertical linear gradient via SDF."""
        if width <= 0 or height <= 0:
            return None
        cr = max(0.0, min(float(corner_radius), width * 0.5, height * 0.5))
        is_seq = isinstance(colors, (list, tuple))
        if is_seq and len(colors) >= 2 and isinstance(colors[0], (list, tuple)):
            grad, fc = (colors[0][:3], colors[-1][:3]), None
        elif is_seq and len(colors) >= 1 and isinstance(colors[0], (list, tuple)):
            grad, fc = None, colors[0][:3]
        elif is_seq and len(colors) >= 3 and isinstance(colors[0], (int, float)):
            grad, fc = None, colors[:3]
        else:
            grad, fc = None, (0, 200, 255)
        return self.render_sdf(
            width=width, height=height, shape_type=1, geom_params=(float(width), float(height), cr, 0.0),
            fill_color=fc, fill_alpha=fill_alpha, gradient=grad, gradient_angle=90.0,
        )

    def render_circle(
        self,
        radius: float,
        fill_color: Optional[Tuple[int, int, int]] = None,
        fill_alpha: float = 1.0,
        stroke_color: Optional[Tuple[int, int, int]] = None,
        stroke_width: float = 0.0,
        stroke_alpha: float = 1.0,
    ) -> Optional[Surface]:
        """Renders an analytic circle via SDF with subpixel anti-aliasing."""
        if radius <= 0:
            return None
        size = int(math.ceil((radius + int(math.ceil(stroke_width)) + 4) * 2.0))
        return self.render_sdf(
            width=size, height=size, shape_type=0, geom_params=(float(radius), 0.0, 0.0, 0.0),
            fill_color=fill_color[:3] if fill_color else None, fill_alpha=fill_alpha,
            stroke_color=stroke_color[:3] if stroke_color else None, stroke_width=stroke_width, stroke_alpha=stroke_alpha,
        )

    def render_glow_dot(
        self,
        radius: float,
        color: Tuple[int, int, int],
        alpha: float = 1.0,
        halo_factor: float = 2.4,
    ) -> Optional[Surface]:
        """Renders a glowing data point dot with an analytic optical halo and white core."""
        if radius <= 0:
            return None
        r_core = float(radius)
        r_halo = float(radius * max(1.4, halo_factor))
        canvas_size = int(math.ceil((r_halo + 6.0) * 2.0))
        return self.render_sdf(
            width=canvas_size, height=canvas_size, shape_type=5, geom_params=(r_core, r_halo, 0.0, 0.0),
            fill_color=(255, 255, 255), fill_alpha=alpha, stroke_color=color[:3], stroke_width=1.0, stroke_alpha=alpha,
        )

    def render_pie_sector(
        self,
        radius: float,
        inner_radius: float = 0.0,
        start_angle: float = 0.0,
        sweep_angle: float = 60.0,
        color: Optional[Tuple[int, int, int]] = (255, 100, 50),
        color2: Optional[Tuple[int, int, int]] = None,
        colors: Optional[Union[List[Tuple[int, int, int]], Tuple]] = None,
        alpha: float = 1.0,
        seam_pad: float = 0.5,
    ) -> Optional[Surface]:
        """Renders a subpixel-accurate pie wedge or donut sector using 16x MSAA triangle meshes."""
        if radius <= 0 or abs(sweep_angle) < 1e-4:
            return None
        c1, c2 = _extract_pie_colors(colors, color, color2)
        canvas_size = int(math.ceil(radius + 4)) * 2
        actual_ir = inner_radius * radius if 0.0 < inner_radius < 1.0 else inner_radius
        r_in, r_out = float(actual_ir), float(radius)
        abs_sw = abs(sweep_angle)
        sw_padded = sweep_angle + (1.0 if sweep_angle >= 0.0 else -1.0) * (seam_pad if abs_sw < 359.9 else 0.0)
        steps = max(16, int(abs_sw * 1.5))
        t0, t_sw = math.radians(start_angle), math.radians(sw_padded)
        alpha_c = max(0.0, min(1.0, float(alpha)))
        col1 = (c1[0] / 255.0, c1[1] / 255.0, c1[2] / 255.0, alpha_c)
        col2 = (c2[0] / 255.0, c2[1] / 255.0, c2[2] / 255.0, alpha_c)

        tris: list = []
        v0 = [0.0, 0.0, *col1]
        for i in range(steps):
            a1, a2 = t0 + t_sw * (i / steps), t0 + t_sw * ((i + 1) / steps)
            ca1, sa1, ca2, sa2 = math.cos(a1), math.sin(a1), math.cos(a2), math.sin(a2)
            p1, p2 = [r_out * ca1, -r_out * sa1, *col2], [r_out * ca2, -r_out * sa2, *col2]
            if actual_ir > 1.0:
                q1, q2 = [r_in * ca1, -r_in * sa1, *col1], [r_in * ca2, -r_in * sa2, *col1]
                tris.extend([q1, p1, q2, p1, p2, q2])
            else:
                tris.extend([v0, p1, p2])
        if not tris:
            return Surface(canvas_size, canvas_size, transparent=True)
        return self.render_mesh_triangles(canvas_size, canvas_size, np.array(tris, dtype=np.float32))
