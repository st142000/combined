import math

from typing import Tuple, Dict, Any, Union

from engine import MObject, Animation, Rect


# ═══════════════════════════════════════════════════════════════════════
# CONSTANTS & PRESETS
# ═══════════════════════════════════════════════════════════════════════

# mouth_y_offset: shifts mouth up (-) or down (+) relative to cy + r*0.45
# positive = lower on face, negative = higher on face

EXPRESSIONS = {
    "neutral": {
        "brow_angle":     0.0,
        "eye_height":     1.0,
        "mouth_curve":    0.0,
        "mouth_open":     0.0,
        "mouth_y_offset": 0.0,
    },
    "happy": {
        "brow_angle":     -10.0,
        "eye_height":      1.0,
        "mouth_curve":    -0.8,
        "mouth_open":      0.1,
        "mouth_y_offset":  0.0,
    },
    "laugh": {
        "brow_angle":     -15.0,
        "eye_height":      0.8,
        "mouth_curve":     1.0,
        "mouth_open":      0.8,
        "mouth_y_offset": -0.13,   # ← moved up more (was -0.08)
    },
    "angry": {
        "brow_angle":     30.0,
        "eye_height":      0.9,
        "mouth_curve":     0.8,
        "mouth_open":      0.4,
        "mouth_y_offset":  0.0,
    },
    "sad": {
        "brow_angle":     -20.0,
        "eye_height":      0.9,
        "mouth_curve":     0.6,    # ← flipped sign (was -0.6), now U-shaped / upside-down frown
        "mouth_open":      0.0,
        "mouth_y_offset":  0.0,
    },
    "shock": {
        "brow_angle":     -25.0,
        "eye_height":      1.2,
        "mouth_curve":     0.0,
        "mouth_open":      0.8,
        "mouth_y_offset":  0.0,
    },
    "suspicious": {
        "brow_angle":     10.0,
        "eye_height":      0.6,
        "mouth_curve":     0.0,
        "mouth_open":      0.0,
        "mouth_y_offset":  0.0,
    }
}


DEFAULT_COLORS = [
    (255, 100, 100), (100, 255, 100), (100, 100, 255),
    (255, 255, 100), (255, 100, 255), (100, 255, 255)
]


# ═══════════════════════════════════════════════════════════════════════
# EMOJI HEAD CLASS
# ═══════════════════════════════════════════════════════════════════════

class EmojiHead(MObject):
    """
    A circular character head with morphable facial features.
    """
    def __init__(self, radius: float = 50, color_idx: int = 0,
                 expression: str = "neutral", **kwargs):
        super().__init__(**kwargs)
        self.radius = radius
        if "color" not in kwargs:
            self.color = DEFAULT_COLORS[color_idx % len(DEFAULT_COLORS)]
        self.params = EXPRESSIONS.get(expression, EXPRESSIONS["neutral"]).copy()

    def set_expression(self, name: str):
        """Instantly snap to a named expression."""
        if name in EXPRESSIONS:
            self.params = EXPRESSIONS[name].copy()

    def morph_to(self, name: str, duration: float = 1.0) -> 'MorphExpression':
        """Return an animation to morph to a named expression."""
        return MorphExpression(self, name, duration)

    def draw(self, surface: Surface, camera=None):
        if not self.visible:
            return

        cx, cy = int(self.x), int(self.y)
        r = int(self.radius * self.scale)
        if r < 1:
            return

        surface.draw_circle(self.color, (cx, cy), r)
        self._draw_eyes(surface, cx, cy, r)
        self._draw_brows(surface, cx, cy, r)
        self._draw_mouth(surface, cx, cy, r)

    def _draw_eyes(self, surface, cx, cy, r):
        eye_offset_x = r * 0.28
        eye_offset_y = r * 0.15
        eye_radius_w = r * 0.18
        h_scale = self.params["eye_height"]
        eye_radius_h = max(1, eye_radius_w * h_scale)

        eye_w = int(eye_radius_w * 2)
        eye_h = int(eye_radius_h * 2)

        lx = int(cx - eye_offset_x - eye_w / 2)
        ly = int(cy - eye_offset_y - eye_h / 2)
        surface.draw_ellipse((0, 0, 0), (lx, ly, max(1, eye_w), max(1, eye_h)))

        rx = int(cx + eye_offset_x - eye_w / 2)
        ry = int(cy - eye_offset_y - eye_h / 2)
        surface.draw_ellipse((0, 0, 0), (rx, ry, max(1, eye_w), max(1, eye_h)))

    def _draw_brows(self, surface, cx, cy, r):
        angle_deg = self.params["brow_angle"]
        brow_len  = r * 0.42
        brow_y    = cy - r * 0.38
        stroke    = max(3, int(r * 0.07))

        def get_line_points(center_x, center_y, length, angle_d, is_left):
            eff_angle = angle_d if is_left else -angle_d
            rad = math.radians(eff_angle)
            dx = (length / 2) * math.cos(rad)
            dy = (length / 2) * math.sin(rad)
            return (center_x - dx, center_y - dy), (center_x + dx, center_y + dy)

        lb_cx = cx - r * 0.28
        l_p1, l_p2 = get_line_points(lb_cx, brow_y, brow_len, angle_deg, True)
        surface.draw_line((0, 0, 0),
                         (int(l_p1[0]), int(l_p1[1])),
                         (int(l_p2[0]), int(l_p2[1])), stroke)

        rb_cx = cx + r * 0.28
        r_p1, r_p2 = get_line_points(rb_cx, brow_y, brow_len, angle_deg, False)
        surface.draw_line((0, 0, 0),
                         (int(r_p1[0]), int(r_p1[1])),
                         (int(r_p2[0]), int(r_p2[1])), stroke)

    def _draw_mouth(self, surface, cx, cy, r):
        curve    = self.params["mouth_curve"]
        openness = self.params["mouth_open"]

        # mouth_y_offset shifts mouth up/down per expression
        y_offset = self.params.get("mouth_y_offset", 0.0)
        mouth_y  = cy + r * (0.45 + y_offset)   # e.g. laugh uses -0.08 → 0.37

        mouth_w  = r * 0.55
        stroke   = max(3, int(r * 0.07))

        # ── Closed / barely-open ───────────────────────────────────
        if openness < 0.25:
            if abs(curve) < 0.05:
                surface.draw_line((0, 0, 0),
                                 (int(cx - mouth_w / 2), int(mouth_y)),
                                 (int(cx + mouth_w / 2), int(mouth_y)), stroke)
                return

            arc_h = max(r * 0.20, r * 0.50 * abs(curve))
            arc_w = mouth_w

            if curve > 0:
                # Smile arc (U shape): rect top = mouth_y
                rect = Rect(
                    int(cx - arc_w / 2),
                    int(mouth_y),
                    int(arc_w),
                    int(arc_h)
                )
                surface.draw_arc((0, 0, 0), rect, 0, math.pi, stroke)

            else:
                # Frown arc (∩ shape): rect bottom = mouth_y
                rect = Rect(
                    int(cx - arc_w / 2),
                    int(mouth_y - arc_h),
                    int(arc_w),
                    int(arc_h)
                )
                surface.draw_arc((0, 0, 0), rect,
                                math.pi, 2 * math.pi, stroke)

        # ── Open mouth ─────────────────────────────────────────────
        else:
            open_h = max(r * 0.15, r * 0.55 * openness)
            open_w = mouth_w * (0.5 + 0.5 * abs(curve))

            if abs(curve) < 0.25:
                # "O" mouth (shock)
                rect = Rect(
                    int(cx - open_w * 0.5),
                    int(mouth_y - open_h * 0.5),
                    int(open_w),
                    int(open_h)
                )
                surface.draw_ellipse((0, 0, 0), rect)

            elif curve > 0:
                # Open smile / bared-teeth (D shape): filled ellipse, mask top
                rect = Rect(
                    int(cx - open_w / 2),
                    int(mouth_y - open_h * 0.15),
                    int(open_w),
                    int(open_h)
                )
                surface.draw_ellipse((0, 0, 0), rect)
                # Mask top half → D shape (teeth visible on bottom)
                mask = Rect(rect.left - 2, rect.top - 2,
                                   rect.width + 4, rect.height // 2 + 2)
                surface.draw_rect(self.color, mask)

            else:
                # Open frown / gritted (inverted D): filled ellipse, mask bottom
                rect = Rect(
                    int(cx - open_w / 2),
                    int(mouth_y - open_h * 0.85),
                    int(open_w),
                    int(open_h)
                )
                surface.draw_ellipse((0, 0, 0), rect)
                # Mask bottom half → inverted D (teeth visible on top)
                mask = Rect(rect.left - 2,
                                   rect.top + rect.height // 2,
                                   rect.width + 4, rect.height // 2 + 2)
                surface.draw_rect(self.color, mask)


# ═══════════════════════════════════════════════════════════════════════
# ANIMATION
# ═══════════════════════════════════════════════════════════════════════

class MorphExpression(Animation):
    """
    Smoothly interpolates EmojiHead parameters to a target expression.
    """
    def __init__(self, target: EmojiHead, target_expression: str,
                 duration: float = 1.0, **kwargs):
        super().__init__(target, duration, **kwargs)
        self.target_name  = target_expression
        self.start_params: Dict = {}
        self.end_params:   Dict = {}

    def start(self):
        self.start_params = self.target.params.copy()
        self.end_params   = EXPRESSIONS.get(self.target_name, self.start_params).copy()

    def interpolate(self, t: float):
        for key in self.start_params:
            s = self.start_params.get(key, 0.0)
            e = self.end_params.get(key, s)
            self.target.params[key] = s + (e - s) * t
