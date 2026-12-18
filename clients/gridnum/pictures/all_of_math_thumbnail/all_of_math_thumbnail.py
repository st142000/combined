from engine import Surface, get_font, SkiaFont

"""

combined/thumbnails/all_of_math_thumbnail.py

Run:  python thumbnails/all_of_math_thumbnail.py

Out:  all-of-math-thumbnail.png  (2560 × 1440)

"""



import sys

import os

import math

import random



# ══════════════════════════════════════════════════════════

#  CANVAS SIZE

# ══════════════════════════════════════════════════════════

W, H = 2560, 1440



# ══════════════════════════════════════════════════════════

# ══════════════════════════════════════════════════════════

#  SCENE-1 HARMONIZED BLUEPRINT & GOLDEN PALETTE

# ══════════════════════════════════════════════════════════

# Colors directly harmonized with scene_1.py:

BG_DEEP        = ( 12,  18,  32)   # Deep Midnight Sapphire Blueprint Base

BG_MID         = ( 18,  28,  48)   # Rich Midnight Navy

GRID_MINOR     = ( 25,  48,  88)   # Luminous Technical Minor Grid

GRID_MAJOR     = ( 38,  95, 175)   # Vivid Blueprint Major Grid

GRID_CROSS     = (  0, 210, 255)   # Technical Cyan Pulse



# Unified Radiant Solar Gold / Amber Yellow Palette (High-Contrast Professional Vibrancy)

GOLD           = (255, 216,  64)   # Brilliant Solar Gold

GOLD_WARM      = (255, 232, 105)   # Luminous Warm Amber

GOLD_DIM       = (225, 180,  55)   # Rich Amber Gold

MUTED          = (115, 150, 200)   # Clean Slate Blue for Graph/Coord Axes

WHITE          = (255, 255, 255)   # Pure Brilliant Starlight White

DIVIDER        = ( 25,  48,  88)   # Technical Divider



# ══════════════════════════════════════════════════════════

#  FONT SYSTEM

# ══════════════════════════════════════════════════════════

_ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

if _ROOT_DIR not in sys.path:

    sys.path.insert(0, _ROOT_DIR)

from engine.constants import FONTS_DIR
_FONT_DIR = FONTS_DIR

_fc: dict = {}



def F(size: int, bold: bool = False, font_name: str = None) -> SkiaFont:

    k = (size, bold, font_name)

    if k not in _fc:

        if font_name:

            name = font_name

        else:

            name = "JetBrainsMono-Bold.ttf" if bold else "JetBrainsMono-Regular.ttf"

        path = os.path.join(_FONT_DIR, name)

        try:

            ft = get_font(path, size)

        except Exception:

            ft = get_font("monospace", size)

        ft.antialiased = True

        ft.pad = True

        _fc[k] = ft

    return _fc[k]



def txt(surf, text, x, y, size, color, bold=False, font_name=None, anchor="left", alpha=255):

    if not text: return 0

    font = F(size, bold, font_name)

    ts, rect = font.render(text, fgcolor=(*color, max(0, min(255, alpha))))

    if anchor == "center":   x -= rect.width // 2

    elif anchor == "right":  x -= rect.width

    surf.blit(ts, (int(x), int(y)))

    return rect.width



def _S(w, h):

    return Surface(max(1, w), max(1, h), transparent=True)



# ══════════════════════════════════════════════════════════

#  GRAPH HELPERS (FROM SCENES IN VIDEOS/ALL_OF_MATHS)

# ══════════════════════════════════════════════════════════

def draw_integration_graph(surf, cx, cy, w=230, h=150):

    """

    Calculus Riemann Area Integration graph matching scene_5.py:

    - Speed function: y = 0.3x + 0.6*cos(1.2x) + 1.5

    - Thick coordinate axes with bold arrowheads

    - Clean shaded integral area under the curve with vertical Riemann slice lines

    - Luminous chalk speed curve

    """

    ox = cx - w // 2 + 18

    oy = cy + h // 2 - 16

    gw = w - 38

    gh = h - 34



    # Thick Coordinate Axes (extended on negative side)

    neg_ext_x = 26

    neg_ext_y = 24

    pos_ext_x = 24

    pos_ext_y = 24

    surf.draw_line(MUTED, (ox - neg_ext_x, oy), (ox + gw + pos_ext_x, oy), 4)

    surf.draw_line(MUTED, (ox, oy + neg_ext_y), (ox, oy - gh - pos_ext_y), 4)

    # Bold Arrowheads

    surf.draw_polygon(MUTED, [(ox + gw + pos_ext_x + 6, oy), (ox + gw + pos_ext_x - 10, oy - 7), (ox + gw + pos_ext_x - 10, oy + 7)])

    surf.draw_polygon(MUTED, [(ox, oy - gh - pos_ext_y - 6), (ox - 7, oy - gh - pos_ext_y + 10), (ox + 7, oy - gh - pos_ext_y + 10)])



    # Speed function from scene_5

    def f_speed(x):

        return 0.3 * x + 0.6 * math.cos(x * 1.2) + 1.5



    # 1. Shaded smooth area under curve (Integration area from scene_5)

    s_area = _S(W, H)

    pts_curve = []

    fill_curve = [(ox, oy)]

    for i in range(51):

        t = i / 50.0

        xm = t * 4.0

        ym = f_speed(xm)

        px = ox + t * gw

        py = oy - (ym / 3.6) * gh

        pts_curve.append((px, py))

        fill_curve.append((px, py))

    fill_curve.append((ox + gw, oy))

    s_area.draw_polygon((*GOLD, 40), fill_curve)



    # 2. Vertical Riemann slice lines under curve

    n_slices = 8

    for i in range(1, n_slices):

        t = i / float(n_slices)

        xm = t * 4.0

        ym = f_speed(xm)

        px = ox + t * gw

        py = oy - (ym / 3.6) * gh

        s_area.draw_line((*GOLD, 75), (px, oy), (px, py), 1)



    # Right boundary line

    s_area.draw_line((*GOLD, 120), (ox + gw, oy), (ox + gw, pts_curve[-1][1]), 2)

    surf.blit(s_area, (0, 0))



    # 3. Clean Radiant Gold Curve Line

    surf.draw_lines(GOLD, False, pts_curve, 3)



def draw_isometric_cube(surf, cx, cy, size=40, color=GOLD):

    """Clean 2D isometric cube with shaded faces and wireframe."""

    dx = size * math.cos(math.pi / 6)

    dy = size * math.sin(math.pi / 6)

    h = size

    

    top = [(cx, cy - h - dy), (cx + dx, cy - h), (cx, cy - h + dy), (cx - dx, cy - h)]

    left = [(cx - dx, cy - h), (cx, cy - h + dy), (cx, cy + dy), (cx - dx, cy)]

    right = [(cx, cy - h + dy), (cx + dx, cy - h), (cx + dx, cy), (cx, cy + dy)]

    

    s = _S(W, H)

    c_rgb = color[:3] if len(color) >= 3 else color

    s.draw_polygon((*c_rgb, 70), top)

    s.draw_polygon((*c_rgb, 40), left)

    s.draw_polygon((*c_rgb, 90), right)

    

    s.draw_polygon((*c_rgb, 220), top, 2)

    s.draw_polygon((*c_rgb, 220), left, 2)

    s.draw_polygon((*c_rgb, 220), right, 2)

    surf.blit(s, (0, 0))



# ══════════════════════════════════════════════════════════

#  LAYER 1: 3D MATHEMATICAL GEOMETRY BACKDROP (shapes3d.py)

# ══════════════════════════════════════════════════════════

def draw_3d_shapes_layer(surf):

    """

    Renders iconic 3D mathematical Toruses and Spheres from shapes3d.py

    in perspective space just behind the formula tapestry, with vibrant radial lighting glows.

    """

    from engine.camera import Camera3D

    from engine.geometry.three_d import Sphere3D, Torus3D

    

    cam = Camera3D(fov=60, screen_w=W, screen_h=H, near=1, far=10000)

    cam.set_pos(0, 0, 1400)

    cam.set_look_at(0, 0, 0)

    

    # 1. Vibrant Atmospheric Radial Lighting behind each Torus & Sphere (Balanced atmospheric depth)

    draw_radial_glow(surf, 600, 210, 440, (0, 180, 255), 38)      # Top-Left Cyan Sphere Glow

    draw_radial_glow(surf, 1880, 210, 440, (255, 200, 50), 34)    # Top-Right Solar Gold Torus Glow

    draw_radial_glow(surf, 630, 1280, 360, (255, 180, 45), 34)    # Bottom-Left Amber Torus Glow

    draw_radial_glow(surf, 1930, 1280, 360, (0, 180, 255), 38)    # Bottom-Right Cyan Sphere Glow

    draw_radial_glow(surf, 100, 720, 300, (220, 60, 200), 32)     # Mid-Left Magenta/Pink Torus Glow

    draw_radial_glow(surf, 2460, 780, 300, (30, 220, 170), 35)    # Mid-Right Radiant Emerald Sphere Glow



    # 2. 3D Toruses & Spheres Models in Diverse Colorways (Balanced Opacity)

    # (1) Top-Left: Electric Cyan Sphere (Moved Left & Scaled Up)

    sp_tl = Sphere3D(

        radius=230,

        lat_div=16,

        lon_div=22,

        show_equator=False,

        color=(0, 190, 255),

        fill_color=(10, 45, 95),

        edge_color=(0, 220, 255),

        face_alpha=40,

        edge_alpha=140,

        stroke_width=2.6,

        cam=cam,

        pos3d=(-680, 510, 0),

        rot_x_deg=25,

        rot_y_deg=35,

        rot_z_deg=-45,

    )



    # (2) Top-Right: Radiant Solar Gold Torus (Moved Left, Scaled Up & Rotated Clockwise)

    to_tr = Torus3D(

        R=215,

        r=62,

        major_div=28,

        minor_div=14,

        color=(255, 195, 50),

        fill_color=(65, 48, 15),

        edge_color=(255, 215, 60),

        face_alpha=38,

        edge_alpha=135,

        stroke_width=2.5,

        cam=cam,

        pos3d=(600, 510, 0),

        rot_x_deg=55,

        rot_y_deg=20,

        rot_z_deg=-15,

    )



    # (3) Bottom-Left: Warm Amber Gold Torus (Moved Down & Closer)

    to_bl = Torus3D(

        R=160,

        r=48,

        major_div=24,

        minor_div=12,

        color=(255, 185, 45),

        fill_color=(55, 38, 12),

        edge_color=(255, 200, 55),

        face_alpha=38,

        edge_alpha=135,

        stroke_width=2.5,

        cam=cam,

        pos3d=(-650, -560, 0),

        rot_x_deg=-45,

        rot_y_deg=35,

        rot_z_deg=20,

    )



    # (4) Bottom-Right: Blueprint Cyan Sphere (Moved Down & Closer)

    sp_br = Sphere3D(

        radius=175,

        lat_div=14,

        lon_div=20,

        show_equator=False,

        color=(0, 170, 255),

        fill_color=(12, 45, 90),

        edge_color=(0, 210, 255),

        face_alpha=36,

        edge_alpha=130,

        stroke_width=2.5,

        cam=cam,

        pos3d=(660, -560, 0),

        rot_x_deg=-20,

        rot_y_deg=30,

        rot_z_deg=15,

    )



    # (5) Mid-Left: Vibrant Magenta/Pink Torus

    to_ml = Torus3D(

        R=135,

        r=42,

        major_div=22,

        minor_div=11,

        color=(240, 80, 220),

        fill_color=(55, 15, 60),

        edge_color=(255, 100, 235),

        face_alpha=38,

        edge_alpha=135,

        stroke_width=2.6,

        cam=cam,

        pos3d=(-1180, 0, 0),

        rot_x_deg=65,

        rot_y_deg=15,

        rot_z_deg=45,

    )



    # (6) Mid-Right: Radiant Emerald / Mint Green Sphere

    sp_mr = Sphere3D(

        radius=145,

        lat_div=12,

        lon_div=18,

        show_equator=False,

        color=(30, 230, 175),

        fill_color=(8, 48, 40),

        edge_color=(50, 255, 195),

        face_alpha=40,

        edge_alpha=140,

        stroke_width=2.6,

        cam=cam,

        pos3d=(1180, -60, 0),

        rot_x_deg=35,

        rot_y_deg=-40,

        rot_z_deg=20,

    )



    shapes_3d = [sp_tl, to_tr, to_bl, sp_br, to_ml, sp_mr]

    for s in shapes_3d:

        s.draw(surf)



# ══════════════════════════════════════════════════════════

#  DECORATIVE DATA FLOW & AMBIENT MATH MATRIX

# ══════════════════════════════════════════════════════════

def draw_data_streams(surf):

    rng = random.Random(42)

    symbols = [

        "0", "1", "2", "3", "7", "8", "9",

        "λ", "μ", "σ", "π", "∫", "∂", "∑", "α", "β", "γ", "θ", "φ", "ψ", "Ω", "Δ", "∇", "∞", "∈", "⊂", "≈", "≠", "±"

    ]

    

    for col in range(8, W, 28):

        y_offset = rng.randint(0, 500)

        for row in range(0, H, 26):

            val = rng.choice(symbols)

            alpha = rng.randint(22, 50)

            txt(surf, val, col + 6, (row + y_offset) % H, 14, GOLD_DIM, alpha=alpha)



def draw_ambient_math_and_data(surf):

    # Coordinate tick marks along edges

    for x in range(100, W - 100, 100):

        surf.draw_line(DIVIDER, (x, 0), (x, 15), 1)

        surf.draw_line(DIVIDER, (x, H - 15), (x, H), 1)

        if x % 200 == 0:

            txt(surf, f"{x:04d}", x, 20, 11, MUTED, anchor="center", alpha=110)

            txt(surf, f"{x:04d}", x, H - 28, 11, MUTED, anchor="center", alpha=110)

            

    for y in range(100, H - 100, 100):

        surf.draw_line(DIVIDER, (0, y), (15, y), 1)

        surf.draw_line(DIVIDER, (W - 15, y), (W, y), 1)

        if y % 200 == 0:

            txt(surf, f"{y:04d}", 18, y - 6, 11, MUTED, alpha=110)

            txt(surf, f"{y:04d}", W - 42, y - 6, 11, MUTED, alpha=110)





# ══════════════════════════════════════════════════════════

#  HIGH-VISIBILITY LARGE-FONT FORMULA TAPESTRY (MATHEMATICAL LAYOUT)

# ══════════════════════════════════════════════════════════



def draw_professional_layout(surf):

    from engine.typesetting import Formula

    from engine.geometry.two_d import Circle2D, RegularPolygon2D, RightTriangle2D

    



    # ── Item Builders ──

    def item_formula(latex, size, color=GOLD, y_offset=0):

        f = Formula(latex, font_size=size, color=color)

        w = f.get_width()

        h = f.get_height()

        def draw_fn(left_x, center_x, cy):

            f.x = left_x

            f.y = int(cy - h / 2 + y_offset)

            f.draw(surf)

        return (w, draw_fn)



    def item_venn(circle_y_offset=-21):

        w = 155

        def draw_fn(left_x, center_x, cy):

            c1 = Circle2D(radius=46, color=GOLD, x=left_x + 46, y=cy + circle_y_offset)

            c1.draw(surf)

            c2 = Circle2D(radius=46, color=GOLD, x=left_x + 46 + 55, y=cy + circle_y_offset)

            c2.draw(surf)

            f = Formula(r"$A \cup B \subset C$", font_size=38, color=GOLD)

            f.x = int(center_x - f.get_width() / 2)

            f.y = cy + 55

            f.draw(surf)

        return (w, draw_fn)



    def item_integration_graph(y_offset=-16):

        w = 250

        def draw_fn(left_x, center_x, cy):

            draw_integration_graph(surf, int(center_x), cy + y_offset, w=230, h=150)

        return (w, draw_fn)



    def item_delta_triangle():

        w = 120

        def draw_fn(left_x, center_x, cy):

            tri = RegularPolygon2D(sides=3, circumradius=68, stroke_width=4, color=GOLD, x=int(center_x), y=cy, start_angle=-90)

            tri.draw(surf)

        return (w, draw_fn)



    def item_right_triangle():

        w = 260

        def draw_fn(left_x, center_x, cy):

            tr = RightTriangle2D(

                base=220,

                height=220,

                show_right_angle=True,

                right_angle_size=32,

                show_theta=True,

                theta_radius=60,

                theta_label=r"$\theta$",

                side_names=(r"$p$", r"$b$", r"$h$"),

                stroke_width=4,

                color=GOLD,

                x=int(center_x + 15),

                y=cy

            )

            tr.draw(surf)

        return (w, draw_fn)



    def item_hexagon():

        w = 175

        def draw_fn(left_x, center_x, cy):

            hx = RegularPolygon2D(sides=6, circumradius=92, stroke_width=4, color=GOLD, x=int(center_x), y=cy)

            hx.draw(surf)

        return (w, draw_fn)



    def item_coordinate_circle(y_offset=40):

        w = 250

        def draw_fn(left_x, center_x, cy):

            uc_x = int(center_x)

            uc_y = cy + y_offset

            ax_len = 110

            pg.draw.line(surf, MUTED, (uc_x - ax_len, uc_y), (uc_x + ax_len, uc_y), 4)

            pg.draw.line(surf, MUTED, (uc_x, uc_y + ax_len), (uc_x, uc_y - ax_len), 4)

            pg.draw.polygon(surf, MUTED, [(uc_x + ax_len + 14, uc_y), (uc_x + ax_len, uc_y - 7), (uc_x + ax_len, uc_y + 7)])

            pg.draw.polygon(surf, MUTED, [(uc_x - ax_len - 14, uc_y), (uc_x - ax_len, uc_y - 7), (uc_x - ax_len, uc_y + 7)])

            pg.draw.polygon(surf, MUTED, [(uc_x, uc_y - ax_len - 14), (uc_x - 7, uc_y - ax_len), (uc_x + 7, uc_y - ax_len)])

            pg.draw.polygon(surf, MUTED, [(uc_x, uc_y + ax_len + 14), (uc_x - 7, uc_y + ax_len), (uc_x + 7, uc_y + ax_len)])

            for tx in [-82, 82]:

                pg.draw.line(surf, MUTED, (uc_x + tx, uc_y - 7), (uc_x + tx, uc_y + 7), 4)

            for ty in [-82, 82]:

                pg.draw.line(surf, MUTED, (uc_x - 7, uc_y + ty), (uc_x + 7, uc_y + ty), 4)

            cc = Circle2D(

                radius=82,

                color=GOLD,

                show_radius=True,

                radius_name=r"$r$",

                radius_angle=55.0,

                radius_label_offset=14.0,

                stroke_width=5,

                x=uc_x,

                y=uc_y

            )

            cc.draw(surf)

        return (w, draw_fn)



    # ── Mathematical Row Distributor ──

    def draw_layout_row(cy, items, x_min=80, x_max=2480):

        total_w = sum(w for w, _ in items)

        n = len(items)

        gap = ((x_max - x_min) - total_w) / (n - 1) if n > 1 else 0

        cur_x = x_min

        for w, draw_fn in items:

            draw_fn(cur_x, cur_x + w / 2, cy)

            cur_x += w + gap



    # ─── ROW 1 (Y ≈ 100) ───

    draw_layout_row(100, [

        item_formula(r"$x = \frac{-b \pm \sqrt{b^2 - 4ac}}{2a}$", 44, GOLD),

        item_formula(r"$\lim_{x \to 0} \frac{\sin x}{x} = 1$", 46, GOLD),

        item_formula(r"$\oint \mathbf{F} \cdot d\mathbf{l} = 0$", 46, GOLD, y_offset=-10),

        item_formula(r"$\phi = \frac{1+\sqrt{5}}{2}$", 46, GOLD),

        item_formula(r"$\chi = V - E + F = 2$", 42, GOLD),

    ])



    # ─── ROW 2 (Y ≈ 300) ───

    draw_layout_row(300, [

        item_venn(),

        item_formula(r"$2, 3, 5, 7, 11, 13\dots$", 44, GOLD),

        item_formula(r"$e^{i\pi} + 1 = 0$", 52, GOLD),

        item_integration_graph(),

        item_formula(r"$B=\begin{bmatrix} 0 & 1 \\ 2 & 2 \end{bmatrix}$", 44, GOLD),

        item_formula(r"$ax^2+bx+c=0$", 46, GOLD),

        item_formula(r"$\phi^2 = \phi + 1$", 48, GOLD),

    ])



    # ─── ROW 3 (Y ≈ 500) ───

    draw_layout_row(500, [

        item_delta_triangle(),

        item_formula(r"$\frac{d}{dx} e^x = e^x$", 48, GOLD),

        item_formula(r"$A=\begin{bmatrix} 1 & 2 & 3 \\ 4 & 5 & 6 \\ 7 & 8 & 9 \end{bmatrix}$", 44, GOLD),

        item_formula(r"$\hat{f}(\xi) = \int_{-\infty}^{\infty} f(x)e^{-2\pi i x \xi}dx$", 42, GOLD),

        item_formula(r"$\det \begin{vmatrix} a & b \\ c & d \end{vmatrix} = ad-bc$", 42, GOLD),

        item_right_triangle(),

    ])



    # ─── ROW 4 (Y ≈ 700..730) — FLOWS BEHIND "MATHEMATICS" ───

    draw_layout_row(700, [

        item_formula(r"$E = mc^2$", 56, GOLD, y_offset=25),

        item_formula(r"$\nabla^2 \phi = \rho$", 46, GOLD),

        item_formula(r"$G_{\mu\nu} = 8\pi G T_{\mu\nu}$", 46, GOLD),

        item_formula(r"$H = -\sum p_i \log_2 p_i$", 44, GOLD),

        item_formula(r"$\hat{y} = \beta_0 + \beta_1 x$", 46, GOLD),

        item_formula(r"$\nabla \times \mathbf{B} = \mu_0 \mathbf{J}$", 46, GOLD, y_offset=25),

        item_formula(r"$\zeta(2) = \frac{\pi^2}{6}$", 46, GOLD, y_offset=30),

    ])



    # ─── ROW 5 (Y ≈ 925) ───

    draw_layout_row(925, [

        item_formula(r"$a^2 + b^2 = c^2$", 54, GOLD),

        item_formula(r"$f(x) = \sum_{n=0}^\infty \frac{f^{(n)}(a)}{n!}(x-a)^n$", 40, GOLD),

        item_formula(r"$\binom{n}{k} = \frac{n!}{k!(n-k)!}$", 46, GOLD, y_offset=6),

        item_formula(r"$f(z_0) = \frac{1}{2\pi i} \oint_C \frac{f(z)}{z - z_0} dz$", 40, GOLD, y_offset=6),

        item_formula(r"$\int_a^b f'(x)dx = f(b) - f(a)$", 40, GOLD),

    ])



    # ─── ROW 6 (Y ≈ 1110) ───

    draw_layout_row(1110, [

        item_hexagon(),

        item_formula(r"$L = -\sum y_i \log \hat{y}_i$", 44, GOLD, y_offset=-14),

        item_formula(r"$A = U \Sigma V^T$", 48, GOLD, y_offset=18),

        item_formula(r"$\frac{d}{dt}\left(\frac{\partial \mathcal{L}}{\partial \dot{q}}\right) = \frac{\partial \mathcal{L}}{\partial q}$", 42, GOLD, y_offset=-12),

        item_formula(r"$|z| = \sqrt{x^2 + y^2}$", 46, GOLD, y_offset=20),

        item_formula(r"$e^{i\theta} = \cos\theta + i\sin\theta$", 42, GOLD, y_offset=-14),

        item_coordinate_circle(y_offset=6),

    ])



    # ─── ROW 7 (Y ≈ 1320) ───

    draw_layout_row(1320, [

        item_formula(r"$P(A|B) = \frac{P(B|A)P(A)}{P(B)}$", 38, GOLD),

        item_formula(r"$\frac{\partial^2 u}{\partial t^2} = c^2 \nabla^2 u$", 42, GOLD, y_offset=22),

        item_formula(r"$\hat{H}\Psi = i\hbar \frac{\partial}{\partial t}\Psi$", 44, GOLD),

        item_formula(r"$\int_{-\infty}^\infty e^{-x^2} dx = \sqrt{\pi}$", 44, GOLD, y_offset=28),

        item_formula(r"$\sqrt{2} \notin \mathbb{Q}$", 46, GOLD),

        item_formula(r"$\Gamma(n+1) = n!$", 44, GOLD, y_offset=24),

    ])



def draw_smooth_ellipse_glow(surf, cx, cy, rx, ry, color, max_alpha, power=1.6):

    """Draw a perfectly seamless, smooth elliptical gradient glow with 0 alpha at boundaries."""

    s = _S(rx * 2, ry * 2)

    step = 3

    for r in range(rx, 0, -step):

        t = r / float(rx)

        cur_ry = int(ry * t)

        if cur_ry <= 0: break

        a = int(max_alpha * ((1.0 - t) ** power))

        if a > 0:

            s.draw_ellipse((*color, min(255, a)), (rx - r, ry - cur_ry, r * 2, cur_ry * 2))

    surf.blit(s, (cx - rx, cy - ry))



# ══════════════════════════════════════════════════════════

#  CINEMATIC BOKEH & MATHEMATICAL LIGHT PARTICLES

# ══════════════════════════════════════════════════════════

def draw_cinematic_bokeh(surf):

    """Draws multi-layered 3D floating light bokeh and mathematical spark dust."""

    rng = random.Random(777)

    

    # 1. Large Soft Atmospheric Bokeh Orbs (Cyan & Warm Gold)

    for _ in range(22):

        bx = rng.randint(40, W - 40)

        by = rng.randint(40, H - 40)

        # Avoid cluttering the immediate center text

        if abs(bx - W // 2) < 480 and abs(by - H // 2) < 220:

            continue

        rad = rng.randint(22, 60)

        c = rng.choice([(0, 180, 255), (255, 210, 60), (30, 110, 220)])

        alpha = rng.randint(18, 42)

        draw_radial_glow(surf, bx, by, rad, c, alpha)

        

    # 2. Crisp Floating Sparkle Dust & Math Star Accents

    for _ in range(40):

        bx = rng.randint(60, W - 60)

        by = rng.randint(60, H - 60)

        if abs(bx - W // 2) < 550 and abs(by - H // 2) < 260:

            continue

        rad = rng.randint(2, 5)

        c = rng.choice([(255, 255, 255), (255, 225, 120), (120, 220, 255)])

        alpha = rng.randint(140, 240)

        draw_radial_glow(surf, bx, by, rad * 3, c, alpha // 2)

        surf.draw_circle((*c, min(255, alpha)), (bx, by), rad)



# ══════════════════════════════════════════════════════════

#  PROCEDURAL PAINT BRUSH STROKE BANNERS

# ══════════════════════════════════════════════════════════

def create_brush_stroke_surface(w, h, color, seed=42, angle_tilt=0.0):

    """

    Creates a highly detailed, realistic acrylic paint brush stroke surface with:

    - Bristle start and feathered drag ends

    - Layered paint body with realistic dry-brush streaks

    - Ultra-sleek top-bottom padding hugging the typography

    """

    pad_x = 90

    pad_y = 15

    sw = int(w + pad_x * 2)

    sh = int(h + pad_y * 2)

    s = _S(sw, sh)

    

    rng = random.Random(seed)

    cx = sw // 2

    cy = sh // 2

    

    # 1. Base solid core with organic jagged polygon

    pts_top = []

    pts_bot = []

    n_seg = 32

    for i in range(n_seg + 1):

        t = i / float(n_seg)

        x = pad_x + t * w

        y_top = cy - h // 2 + rng.uniform(-1, 1)

        y_bot = cy + h // 2 + rng.uniform(-1, 1)

        pts_top.append((x, y_top))

        pts_bot.append((x, y_bot))

        

    poly = pts_top + pts_bot[::-1]

    c_rgb = color[:3]

    s.draw_polygon((*c_rgb, 255), poly)

    

    # 2. Left side bristle start trails (dry brush start)

    for _ in range(45):

        by = cy + rng.uniform(-h*0.42, h*0.42)

        bx_start = pad_x - rng.uniform(15, 65)

        bx_end = pad_x + rng.uniform(25, 120)

        th = rng.randint(2, 4)

        alpha = rng.randint(160, 255)

        s.draw_line((*c_rgb, alpha), (bx_start, by + rng.uniform(-1, 1)), (bx_end, by), th)

        

    # 3. Right side dry brush drag streaks (feathered edge)

    for _ in range(65):

        by = cy + rng.uniform(-h*0.42, h*0.42)

        bx_start = pad_x + w - rng.uniform(40, 160)

        bx_end = pad_x + w + rng.uniform(30, 85)

        th = rng.randint(2, 4)

        alpha = rng.randint(140, 255)

        s.draw_line((*c_rgb, alpha), (bx_start, by), (bx_end, by + rng.uniform(-1, 1)), th)

        

    # 4. Dense horizontal bristle strokes across the entire length

    for _ in range(100):

        by = cy + rng.uniform(-h*0.46, h*0.46)

        x1 = pad_x - rng.uniform(10, 40)

        x2 = pad_x + w + rng.uniform(10, 55)

        th = rng.randint(1, 3)

        alpha = rng.randint(180, 255)

        s.draw_line((*c_rgb, alpha), (x1, by), (x2, by), th)

        

    # 5. Top & bottom subtle bristle fringes

    for i in range(int(w)):

        if rng.random() < 0.3:

            bx = pad_x + i

            top_len = rng.uniform(1, 3)

            s.draw_line((*c_rgb, rng.randint(200, 255)), (bx, cy - h//2), (bx, cy - h//2 - top_len), 1)

        if rng.random() < 0.3:

            bx = pad_x + i

            bot_len = rng.uniform(1, 3)

            s.draw_line((*c_rgb, rng.randint(200, 255)), (bx, cy + h//2), (bx, cy + h//2 + bot_len), 1)

            

    # 6. Paint texture highlights (warm ivory/gold streaks)

    for _ in range(18):

        rx = pad_x + rng.uniform(w*0.06, w*0.94)

        ry = cy + rng.uniform(-h*0.28, h*0.28)

        rw = rng.uniform(25, 95)

        rh = rng.uniform(2, 4)

        c_light = tuple(min(255, int(c * 1.18 + 20)) for c in c_rgb)

        s.draw_ellipse((*c_light, 210), (rx, ry, rw, rh))

        

    if angle_tilt != 0:

        s = s.rotate(angle_tilt)

        

    return s



def draw_paint_strip_banner(surf, text, cx, cy, font_size=82, color=(255, 216, 64), text_color=(10, 14, 24), angle=0.0, font_name="Oswald-Bold.ttf", seed=42, pad_x=140, pad_y=28):

    font = F(font_size, bold=True, font_name=font_name)

    

    # 1. Render text to measure exact visual glyph bounding box for sub-pixel centering

    raw_text_surf, _ = font.render(text, text_color)

    b_rect = raw_text_surf.get_bounding_rect()

    glyph_w = b_rect.w if b_rect.w > 0 else raw_text_surf.get_width()

    glyph_h = b_rect.h if b_rect.h > 0 else raw_text_surf.get_height()

    glyph_cx = b_rect.centerx

    glyph_cy = b_rect.centery

    

    banner_w = glyph_w + pad_x

    banner_h = max(20, int(glyph_h + pad_y))

    

    # 2. Warm Solar Glow Halo behind the brush banner

    draw_smooth_ellipse_glow(surf, cx, cy, int(banner_w * 0.75), int(banner_h * 1.8), (255, 195, 45), 75, power=1.3)

    

    # 3. 3D Drop shadow behind brush stroke

    shadow_s = create_brush_stroke_surface(banner_w, banner_h, (0, 0, 0), seed=seed, angle_tilt=0.0)

    shadow_s.set_alpha(190)

    sw, sh = shadow_s.get_size()

    surf.blit(shadow_s, (cx - sw // 2 + 5, cy - sh // 2 + 7))

    

    # 4. Main Paint Brush Stroke Banner

    brush_s = create_brush_stroke_surface(banner_w, banner_h, color, seed=seed, angle_tilt=0.0)

    bw, bh = brush_s.get_size()

    surf.blit(brush_s, (cx - bw // 2, cy - bh // 2))

    

    # 5. Bold Text on top of brush stroke with exact visual center & crisp letterpress shadow

    shadow_text_surf, _ = font.render(text, (0, 0, 0, 120))

    surf.blit(shadow_text_surf, (cx - int(glyph_cx) + 2, cy - int(glyph_cy) + 2))

    surf.blit(raw_text_surf, (cx - int(glyph_cx), cy - int(glyph_cy)))



def create_fire_gradient_text(text, font_size, gradient_stops, font_name="Oswald-Bold.ttf"):

    """

    Creates a high-impact, smooth multi-stop vertical gradient text surface.

    gradient_stops: list of tuples (position_0_to_1, (R, G, B))

    """

    font = F(font_size, bold=True, font_name=font_name)

    base_surf, rect = font.render(text, (255, 255, 255))

    tw, th = base_surf.get_size()

    

    # 1. Generate vertical gradient

    grad_surf = Surface(tw, th, transparent=True)

    for y in range(th):

        t = y / float(th - 1) if th > 1 else 0

        c_rgb = (255, 255, 255)

        for i in range(len(gradient_stops) - 1):

            t0, c0 = gradient_stops[i]

            t1, c1 = gradient_stops[i+1]

            if t0 <= t <= t1:

                local_t = (t - t0) / float(t1 - t0) if t1 > t0 else 0

                smooth_t = 0.5 * (1.0 - math.cos(local_t * math.pi))

                r = int(c0[0] + (c1[0] - c0[0]) * smooth_t)

                g = int(c0[1] + (c1[1] - c0[1]) * smooth_t)

                b = int(c0[2] + (c1[2] - c0[2]) * smooth_t)

                c_rgb = (r, g, b)

                break

        grad_surf.draw_line((*c_rgb, 255), (0, y), (tw, y))

        

    # 2. Mask gradient to font

    final_surf = Surface(tw, th, transparent=True)

    final_surf.blit(base_surf, (0, 0))

    final_surf.blit(grad_surf, (0, 0), blend_mode="modulate")

    

    return final_surf, rect



# ══════════════════════════════════════════════════════════

#  CENTRAL TITLE (CINEMATIC FOCAL HIERARCHY & DEPTH)

# ══════════════════════════════════════════════════════════

def draw_main_title(surf, cx, cy):

    font_size = 325

    font = F(font_size, bold=True, font_name="Oswald-Bold.ttf")

    _, rect = font.render("MATHEMATICS")

    cy_adj = cy - rect.height // 2 - 12



    # 1. Dark Occlusion Aura behind MATHEMATICS and Banners (ensures total legibility)

    draw_smooth_ellipse_glow(surf, cx, cy, 1420, 580, (4, 7, 14), 255, power=1.4)

    draw_smooth_ellipse_glow(surf, cx, cy, 1120, 420, (4, 7, 14), 255, power=1.2)



    # 2. Fire & Electric Sapphire Backlight Volumetric Bloom (Hero Pop)

    draw_smooth_ellipse_glow(surf, cx, cy, 1200, 460, (255, 140, 30), 75, power=1.5)

    draw_smooth_ellipse_glow(surf, cx, cy, 840, 320, (255, 65, 15), 90, power=1.2)

    draw_smooth_ellipse_glow(surf, cx, cy, 500, 190, (255, 200, 40), 55, power=1.1)



    # 3. Multi-tier deep 3D drop shadow cascade

    txt(surf, "MATHEMATICS", cx + 5, cy_adj + 5, font_size, (0, 0, 0), bold=True, font_name="Oswald-Bold.ttf", anchor="center", alpha=255)

    txt(surf, "MATHEMATICS", cx + 14, cy_adj + 14, font_size, (0, 0, 0), bold=True, font_name="Oswald-Bold.ttf", anchor="center", alpha=220)

    txt(surf, "MATHEMATICS", cx + 26, cy_adj + 26, font_size, (0, 0, 0), bold=True, font_name="Oswald-Bold.ttf", anchor="center", alpha=160)

    txt(surf, "MATHEMATICS", cx + 40, cy_adj + 40, font_size, (0, 0, 0), bold=True, font_name="Oswald-Bold.ttf", anchor="center", alpha=100)



    # 4. Razor-Sharp Midnight Outline around Title for Maximum Punch

    for ox, oy in [(-2, 0), (2, 0), (0, -2), (0, 2), (-1, -1), (1, 1), (-1, 1), (1, -1)]:

        txt(surf, "MATHEMATICS", cx + ox, cy_adj + oy, font_size, (5, 9, 18), bold=True, font_name="Oswald-Bold.ttf", anchor="center", alpha=220)



    # 5. Fire Gradient Text (Style 3: Starlight White -> Molten Fire Gold Base)

    stops_style3 = [

        (0.00, (255, 255, 255)),

        (0.50, (255, 255, 255)),

        (0.75, (255, 200, 40)),

        (1.00, (255, 90, 15))

    ]

    grad_surf, g_rect = create_fire_gradient_text("MATHEMATICS", font_size, stops_style3)

    surf.blit(grad_surf, (int(cx - g_rect.width // 2), int(cy_adj)))



    # 6. Top Paint Brush Strip: "ALL OF" (Larger font, comfortable top/bottom padding, exact center)

    draw_paint_strip_banner(surf, "ALL OF", cx, cy - 272, font_size=148, color=GOLD, text_color=(10, 14, 24), angle=0.0, seed=101, pad_x=140, pad_y=54)



    # 7. Bottom Paint Brush Strip: "IN JUST 14 MINUTES" (comfortable top/bottom padding, exact center)

    draw_paint_strip_banner(surf, "IN JUST 14 MINUTES", cx, cy + 278, font_size=110, color=GOLD, text_color=(10, 14, 24), angle=0.0, seed=202, pad_x=140, pad_y=50)





def draw_radial_glow(surf, cx, cy, max_r, color, max_alpha):

    """Draw a truly seamless, smooth radial gradient glow with 0 alpha at boundaries."""

    s = _S(max_r * 2, max_r * 2)

    step = 4

    for r in range(max_r, 0, -step):

        t = r / float(max_r)

        a = int(max_alpha * (1.0 - t ** 1.6))

        if a > 0:

            s.draw_circle((*color, min(255, a)), (max_r, max_r), r)

    surf.blit(s, (cx - max_r, cy - max_r))



def draw_vignette_and_bg(surf):

    # 1. Deep midnight sapphire blueprint base

    surf.fill(BG_DEEP)

    

    # 2. Rich Multi-Tier Atmospheric Lighting for professional cinematic depth

    cx, cy = W // 2, H // 2 - 30

    draw_radial_glow(surf, cx, cy, 1200, (22, 45, 90), 120)

    draw_radial_glow(surf, cx, cy, 800, (30, 80, 160), 90)

    draw_radial_glow(surf, cx, cy, 480, (0, 175, 245), 50)



    # 3. Precision Blueprint Math Grid

    s_grid = _S(W, H)

    step_minor = 25

    step_major = 100

    

    # Minor grid lines

    for x in range(step_minor, W, step_minor):

        if x % step_major != 0:

            s_grid.draw_line((*GRID_MINOR, 75), (x, 0), (x, H), 1)

    for y in range(step_minor, H, step_minor):

        if y % step_major != 0:

            s_grid.draw_line((*GRID_MINOR, 75), (0, y), (W, y), 1)

            

    # Major grid lines

    for x in range(step_major, W, step_major):

        s_grid.draw_line((*GRID_MAJOR, 120), (x, 0), (x, H), 1)

    for y in range(step_major, H, step_major):

        s_grid.draw_line((*GRID_MAJOR, 120), (0, y), (W, y), 1)

            

    surf.blit(s_grid, (0, 0))



def apply_vignette(surf):

    """Cinematic edge-only lens falloff without muddying the center formula tapestry."""

    vig = _S(W, H)

    cx, cy = W // 2, H // 2

    max_r = int(math.hypot(cx, cy))

    inner_r = int(max_r * 0.55)

    for r in range(max_r, inner_r, -6):

        t = (r - inner_r) / float(max_r - inner_r)

        a = int(120 * (t ** 1.8))

        if a > 0:

            vig.draw_circle((4, 8, 18, min(a, 255)), (cx, cy), r)

    surf.blit(vig, (0, 0))



def draw_glass_overlay(surf):

    """Adds a pristine, crystal specular glassmorphic sheen with zero dark mud."""

    glass = _S(W, H)

    

    # Smooth, continuous top-down frosted sheen (cosine falloff)

    s_sheen = _S(W, H)

    sheen_h = int(H * 0.55)

    for y in range(sheen_h):

        t = y / float(sheen_h)

        a = int(24 * (0.5 * (1.0 + math.cos(math.pi * t))))

        if a > 0:

            s_sheen.draw_line((220, 242, 255, a), (0, y), (W, y))

    glass.blit(s_sheen, (0, 0))

    

    surf.blit(glass, (0, 0))



# ══════════════════════════════════════════════════════════

#  MAIN

# ══════════════════════════════════════════════════════════

def main():



    surf = Surface(W, H, transparent=True)



    draw_vignette_and_bg(surf)

    apply_vignette(surf)

    

    # Layer 1: 3D Mathematical Geometry Layer (models from shapes3d.py behind formulas)

    draw_3d_shapes_layer(surf)

    

    draw_data_streams(surf)

    draw_ambient_math_and_data(surf)

    

    # Draw decorated math tapestry onto a dedicated layer with rich professional clarity

    tapestry_surf = _S(W, H)

    draw_professional_layout(tapestry_surf)

    tapestry_surf.set_alpha(195)  # Brilliant, crisp golden mathematical tapestry

    surf.blit(tapestry_surf, (0, 0))

    

    # Apply modern frosted glassmorphic overlay across the tapestry

    draw_glass_overlay(surf)

    

    # Render 3D spatial bokeh and floating luminous math particles

    draw_cinematic_bokeh(surf)

    

    # Draw central "MATHEMATICS" title and paint banners with maximum focal hierarchy

    cx, cy = W // 2, H // 2

    draw_main_title(surf, cx, cy)



    out = os.path.join(os.path.dirname(os.path.abspath(__file__)), "all-of-math-thumbnail.png")

    surf.save(out)

    try:

        print(f"\n✅ Saved Thumbnail → {out}\n")

    except UnicodeEncodeError:

        print(f"\n[SUCCESS] Saved Thumbnail -> {out}\n")



if __name__ == "__main__":

    main()