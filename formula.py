"""
Renders LaTeX equations by compiling to SVG and parsing bezier paths for stroke-by-stroke animation.
"""

import pygame
import os
import math
import subprocess
import hashlib
from typing import List, Tuple
from engine.mobject.mobject import MObject
import svgelements

CACHE_DIR = os.path.join(os.path.dirname(__file__), ".svg_cache")
os.makedirs(CACHE_DIR, exist_ok=True)

def compile_to_svg(latex_str: str, preamble: str = "") -> str:
    """Compiles LaTeX to SVG using dvisvgm and returns the path to the SVG file."""
    
    global_preamble = r"""
\everymath{\displaystyle}
"""
    full_preamble = global_preamble + "\n" + preamble
    
    h = hashlib.md5((latex_str + full_preamble).encode()).hexdigest()
    svg_path = os.path.join(CACHE_DIR, f"{h}.svg")
    
    if os.path.exists(svg_path):
        return svg_path
        
    tex_path = os.path.join(CACHE_DIR, f"{h}.tex")
    dvi_path = os.path.join(CACHE_DIR, f"{h}.dvi")
    
    # Write tex
    tex_content = r"""\documentclass[preview]{standalone}
\usepackage{amsmath}
\usepackage{amssymb}
\usepackage{bm}
""" + full_preamble + r"""
\begin{document}
""" + (latex_str.replace("$", "$\displaystyle ", 1) if latex_str.startswith("$") and latex_str.endswith("$") else latex_str) + r"""
\end{document}
"""
    with open(tex_path, "w", encoding="utf-8") as f:
        f.write(tex_content)
        
    cwd = CACHE_DIR
    # Compile to DVI
    res = subprocess.run(
        ["latex", "-interaction=nonstopmode", "-halt-on-error", f"{h}.tex"],
        cwd=cwd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True
    )
    if res.returncode != 0:
        print("LaTeX Error:", res.stdout)
        raise RuntimeError(f"LaTeX compilation failed for: {latex_str}")
        
    # Convert DVI to SVG with raw path geometry (no-fonts)
    res = subprocess.run(
        ["dvisvgm", "--no-fonts", "--bbox=preview", f"{h}.dvi", "-o", f"{h}.svg"],
        cwd=cwd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True
    )
    if res.returncode != 0:
        print("DVISVGM Error:", res.stderr)
        raise RuntimeError(f"dvisvgm failed for: {latex_str}")
        
    return svg_path

class MFormula(MObject):
    """
    A LaTeX renderer that parses raw SVG bezier paths for true stroke-by-stroke animation.
    This class allows for Manim-style progressive drawing.
    """
    def __init__(self, latex: str, font_size: int = 48, preamble: str = "", color: Tuple = (255, 255, 255), 
                 animation_style: str = "blur", animation_speed: float = 1.0, **kwargs):
        scale = kwargs.get('scale', 1.0)
        if 'x' in kwargs: kwargs['x'] *= scale
        if 'y' in kwargs: kwargs['y'] *= scale
        super().__init__(**kwargs)
        self._latex = ""
        self._font_size = font_size
        self._preamble = preamble
        self._color = tuple(color)
        self.animation_style = animation_style
        self.animation_speed = animation_speed
        
        self.symbol_progress = 1.0  # 0.0 to 1.0 (reveals symbol by symbol)
        self._symbols = []
        self._bounding_box = (0, 0, 0, 0)
        
        self.latex = latex
            
    # ── properties (for MLatex parity) ────────────────────────────────────────
    @property
    def latex(self) -> str:
        return self._latex

    @latex.setter
    def latex(self, value: str):
        if value == self._latex:
            return
        self._latex = value
        self._load_svg() if value else self._symbols.clear()

    @property
    def color(self) -> tuple:
        return self._color

    @color.setter
    def color(self, value):
        self._color = tuple(value)
        # Vector color is applied at draw time, so no need to reload SVG!

    @property
    def font_size(self): return self._font_size

    @font_size.setter
    def font_size(self, value):
        self._font_size = value
        if self._latex:
            self._load_svg()

    @property
    def preamble(self): return self._preamble

    @preamble.setter
    def preamble(self, value: str):
        self._preamble = value
        if self._latex:
            self._load_svg()

    def refresh(self):
        if self._latex:
            self._load_svg()

    def get_width(self, zoom: float = 1.0) -> int:
        if not self._symbols: return 0
        return int(self._bounding_box[2] * self.scale * zoom)

    def get_height(self, zoom: float = 1.0) -> int:
        if not self._symbols: return 0
        return int(self._bounding_box[3] * self.scale * zoom)

    def _load_svg(self):
        try:
            svg_path = compile_to_svg(self.latex, self.preamble)
            svg = svgelements.SVG.parse(svg_path)
            
            all_symbols = []
            
            for element in svg.elements():
                if isinstance(element, svgelements.Shape):
                    # Convert Rect, Circle, Line etc into a Path
                    try:
                        path_obj = svgelements.Path(element)
                    except Exception:
                        continue
                        
                    if path_obj.d == "":
                        continue
                        
                    subpaths = []
                    current = []
                    
                    for seg in path_obj:
                        if isinstance(seg, svgelements.Move):
                            if current:
                                subpaths.append(current)
                                current = []
                        elif isinstance(seg, svgelements.Close):
                            if current:
                                current.append((seg.end.x, seg.end.y))
                                subpaths.append(current)
                                current = []
                        elif isinstance(seg, (svgelements.Line, svgelements.QuadraticBezier, svgelements.CubicBezier, svgelements.Arc)):
                            length = seg.length()
                            # Dynamic sampling based on length, font size, and object scale
                            scale_factor = (self.font_size * getattr(self, 'scale', 1.0)) / 10.0
                            samples = max(3, int((length * scale_factor) / 2.0))
                            for i in range(samples + 1):
                                if i == 0 and current:
                                    continue
                                pt = seg.point(i / samples)
                                current.append((pt.x, pt.y))
                                
                    if current:
                        subpaths.append(current)
                        
                    if subpaths:
                        col = None
                        if hasattr(element, 'fill') and element.fill is not None and str(element.fill) != "None":
                            try: col = element.fill.hex
                            except: pass
                        if not col and hasattr(element, 'stroke') and element.stroke is not None and str(element.stroke) != "None":
                            try: col = element.stroke.hex
                            except: pass
                        all_symbols.append((subpaths, col))
                        
            if not all_symbols:
                return
                
            # --- FRACTION CENTERING HEURISTIC ---
            # Automatically balance vertical spacing for numerators and denominators
            frac_bars = []
            for i, (sym, col) in enumerate(all_symbols):
                pts = [pt for sub in sym for pt in sub]
                if not pts: continue
                min_x = min(p[0] for p in pts)
                max_x = max(p[0] for p in pts)
                min_y = min(p[1] for p in pts)
                max_y = max(p[1] for p in pts)
                if (max_x - min_x) > (max_y - min_y) * 10 and (max_x - min_x) > 2.0:
                    frac_bars.append((i, max_x - min_x))
                    
            # Process smaller fraction bars first to handle nested fractions cleanly
            frac_bars.sort(key=lambda x: x[1])
            
            for f_idx, _ in frac_bars:
                f_sym = all_symbols[f_idx][0]
                f_pts = [pt for sub in f_sym for pt in sub]
                f_min_x = min(p[0] for p in f_pts)
                f_max_x = max(p[0] for p in f_pts)
                f_min_y = min(p[1] for p in f_pts)
                f_max_y = max(p[1] for p in f_pts)
                
                above_idx = []
                below_idx = []
                
                for j, (o_sym, o_col) in enumerate(all_symbols):
                    if f_idx == j: continue
                    o_pts = [pt for sub in o_sym for pt in sub]
                    if not o_pts: continue
                    o_min_x = min(p[0] for p in o_pts)
                    o_max_x = max(p[0] for p in o_pts)
                    o_min_y = min(p[1] for p in o_pts)
                    o_max_y = max(p[1] for p in o_pts)
                    
                    if o_max_x >= f_min_x - 1.0 and o_min_x <= f_max_x + 1.0:
                        if o_max_y <= f_min_y:
                            above_idx.append((j, o_min_y, o_max_y))
                        elif o_min_y >= f_max_y:
                            below_idx.append((j, o_min_y, o_max_y))
                            
                if above_idx and below_idx:
                    bottom_of_above = max(a[2] for a in above_idx)
                    top_of_below = min(b[1] for b in below_idx)
                    
                    gap_above = f_min_y - bottom_of_above
                    gap_below = top_of_below - f_max_y
                    
                    avg_gap = (gap_above + gap_below) / 2.0
                    shift_above = gap_above - avg_gap
                    shift_below = -(gap_below - avg_gap)
                    
                    for j, _, _ in above_idx:
                        for sub in all_symbols[j][0]:
                            for k in range(len(sub)):
                                sub[k] = (sub[k][0], sub[k][1] + shift_above)
                    for j, _, _ in below_idx:
                        for sub in all_symbols[j][0]:
                            for k in range(len(sub)):
                                sub[k] = (sub[k][0], sub[k][1] + shift_below)
            # --- END HEURISTIC ---
                
            # Flatten to find total bounding box
            flat_pts = [pt for sym, col in all_symbols for sub in sym for pt in sub]
            if not flat_pts:
                w, h = 0, 0
                min_x, min_y = 0, 0
            else:
                min_x = min(p[0] for p in flat_pts)
                max_x = max(p[0] for p in flat_pts)
                min_y = min(p[1] for p in flat_pts)
                max_y = max(p[1] for p in flat_pts)
                
                w = max_x - min_x
                h = max_y - min_y
            
            # SVG from dvisvgm is in pt. A standard LaTeX font has a nominal line height of ~11.5pt.
            # Using a fixed divisor ensures that strings with/without descenders scale identically,
            # keeping their relative sizes and baselines perfectly aligned.
            scale = self.font_size / 11.5
            
            # Sort symbols so they animate roughly top-to-bottom, then left-to-right.
            # We cluster them into lines using a relative threshold to avoid arbitrary boundary splits.
            centers = []
            for sym, col in all_symbols:
                pts_x = [p[0] for sub in sym for p in sub]
                pts_y = [p[1] for sub in sym for p in sub]
                centers.append({
                    "cx": sum(pts_x)/len(pts_x),
                    "cy": sum(pts_y)/len(pts_y),
                    "sym": sym,
                    "col": col
                })
            
            # Sort initially by Y coordinate
            centers.sort(key=lambda c: c["cy"])
            
            lines = []
            if centers:
                cur_line = [centers[0]]
                cur_y = centers[0]["cy"]
                for c in centers[1:]:
                    if abs(c["cy"] - cur_y) < 20:  # Threshold for same line
                        cur_line.append(c)
                        cur_y = sum(item["cy"] for item in cur_line)/len(cur_line)
                    else:
                        lines.append(cur_line)
                        cur_line = [c]
                        cur_y = c["cy"]
                lines.append(cur_line)
            
            all_symbols = []
            all_colors = []
            for line in lines:
                line.sort(key=lambda c: c["cx"])
                for c in line:
                    all_symbols.append(c["sym"])
                    all_colors.append(c["col"])
            
            self._symbols = []
            self._symbol_colors = []
            for i, sym in enumerate(all_symbols):
                normalized_sym = []
                for sub in sym:
                    normalized_sub = []
                    for (x, y) in sub:
                        nx = (x - min_x) * scale
                        ny = (y - min_y) * scale
                        normalized_sub.append((nx, ny))
                    normalized_sym.append(normalized_sub)
                self._symbols.append(normalized_sym)
                self._symbol_colors.append(all_colors[i])
                
            self._bounding_box = (0, 0, w*scale, h*scale)
            
        except Exception as e:
            import traceback
            traceback.print_exc()
            print(f"MFormula Error: {e}")
            self._symbols = []

    def get_bounds_of_color(self, hex_color: str) -> Tuple[int, int, int, int]:
        """Returns the local bounding box (x, y, w, h) of all symbols matching the given color."""
        if not hasattr(self, '_symbol_colors'):
            return None
        min_x = min_y = float('inf')
        max_x = max_y = float('-inf')
        found = False
        target = str(hex_color).upper()
        for i, sym in enumerate(self._symbols):
            col = self._symbol_colors[i]
            if col and str(col).upper() == target:
                for sub in sym:
                    for px, py in sub:
                        min_x = min(min_x, px)
                        max_x = max(max_x, px)
                        min_y = min(min_y, py)
                        max_y = max(max_y, py)
                found = True
        if not found:
            return None
        return (min_x, min_y, max_x - min_x, max_y - min_y)

    def write(self, surface: pygame.Surface, frame: int, start_frame: int, duration_frames: int, camera=None, animation_style="spark_trace"):
        if frame < start_frame: return
        prog = min(1.0, (frame - start_frame) / max(1, duration_frames))
        self.symbol_progress = prog
        self.animation_style = animation_style
        self.draw(surface, camera)

    def draw(self, surface: pygame.Surface, camera=None):
        if not self.visible or self.opacity <= 0 or not self._symbols:
            return
            
        cx, cy = self.x, self.y
        sc = self.scale
        if camera:
            cx, cy = camera.transform(cx, cy)
            sc *= camera.zoom
            
        total_syms = len(self._symbols)
        target_syms = total_syms * self.symbol_progress
        
        if not hasattr(self, '_symbol_cache') or getattr(self, '_last_color', None) != self.color or getattr(self, '_last_scale', None) != self.scale:
            self._symbol_cache = []
            self._last_color = self.color
            self._last_scale = self.scale
            
            for sym in self._symbols:
                bboxes = []
                for sub in sym:
                    xs = [p[0] for p in sub]
                    ys = [p[1] for p in sub]
                    bboxes.append((min(xs), min(ys), max(xs), max(ys)))
                    
                areas = [(bb[2]-bb[0])*(bb[3]-bb[1]) for bb in bboxes]
                sorted_indices = sorted(range(len(sym)), key=lambda idx: areas[idx], reverse=True)
                
                groupings = []
                for j in sorted_indices:
                    min_x, min_y, max_x, max_y = bboxes[j]
                    placed = False
                    for group in groupings:
                        g_min_x, g_min_y, g_max_x, g_max_y = group['bbox']
                        if (min_x >= g_min_x and max_x <= g_max_x and 
                            min_y >= g_min_y and max_y <= g_max_y):
                            group['subs'].append(j)
                            placed = True
                            break
                    if not placed:
                        groupings.append({'bbox': (min_x, min_y, max_x, max_y), 'subs': [j]})
                        
                if not groupings:
                    self._symbol_cache.append(None)
                    continue
                    
                sym_min_x = min(g['bbox'][0] for g in groupings)
                sym_min_y = min(g['bbox'][1] for g in groupings)
                sym_max_x = max(g['bbox'][2] for g in groupings)
                sym_max_y = max(g['bbox'][3] for g in groupings)
                
                cache_sc = self.scale
                sw = (sym_max_x - sym_min_x) * cache_sc
                sh = (sym_max_y - sym_min_y) * cache_sc
                pad_scaled = 15 * cache_sc
                
                if sw <= 0 or sh <= 0:
                    self._symbol_cache.append(None)
                    continue
                    
                ss = 2
                temp_ss = pygame.Surface(((int(sw) + int(pad_scaled)*2) * ss, (int(sh) + int(pad_scaled)*2) * ss), pygame.SRCALPHA)
                
                for group in groupings:
                    outer_idx = group['subs'][0]
                    shift_outer = [(int((x - sym_min_x)*cache_sc*ss) + int(pad_scaled)*ss, int((y - sym_min_y)*cache_sc*ss) + int(pad_scaled)*ss) for x, y in sym[outer_idx]]
                    if len(shift_outer) > 2:
                        pygame.draw.polygon(temp_ss, (*self.color[:3], 255), shift_outer)
                    
                    for idx in group['subs'][1:]:
                        shift_hole = [(int((x - sym_min_x)*cache_sc*ss) + int(pad_scaled)*ss, int((y - sym_min_y)*cache_sc*ss) + int(pad_scaled)*ss) for x, y in sym[idx]]
                        if len(shift_hole) > 2:
                            hole_mask = pygame.Surface((temp_ss.get_width(), temp_ss.get_height()), pygame.SRCALPHA)
                            hole_mask.fill((255, 255, 255, 255))
                            pygame.draw.polygon(hole_mask, (255, 255, 255, 0), shift_hole)
                            temp_ss.blit(hole_mask, (0, 0), special_flags=pygame.BLEND_RGBA_MIN)
                        
                temp = pygame.transform.smoothscale(temp_ss, (int(sw) + int(pad_scaled)*2, int(sh) + int(pad_scaled)*2))
                self._symbol_cache.append((temp, sym_min_x, sym_min_y, 15))

        total_syms = len(self._symbols)
        overlap = max(0.1, 15.0 / self.animation_speed)
        target = self.symbol_progress * (total_syms + overlap)

        for i, sym in enumerate(self._symbols):
            if i >= target:
                break
                
            local_prog = (target - i) / overlap
            if local_prog > 1.0:
                local_prog = 1.0
                
            if local_prog <= 0:
                continue
                
            cache_entry = self._symbol_cache[i]
            if cache_entry:
                base_surf, min_x, min_y, pad = cache_entry
                
                surf_alpha = int(self.opacity)
                render_sc = (sc / self.scale) if self.scale != 0 else 1.0
                off_y = 0
                blur_radius = 0
                
                if local_prog < 1.0:
                    if self.animation_style == "draw":
                        pass
                    elif self.animation_style == "blur":
                        surf_alpha = int(self.opacity * local_prog)
                        render_sc = ((sc / self.scale) if self.scale != 0 else 1.0) * (1.0 + (1.0 - local_prog)*0.3)
                        blur_radius = int(8 * (1.0 - local_prog))
                    elif self.animation_style == "pop":
                        t = local_prog
                        elastic = (2**(-10 * t) * math.sin((t * 10 - 0.75) * (2 * math.pi) / 3) + 1) if t < 1 else 1.0
                        render_sc = ((sc / self.scale) if self.scale != 0 else 1.0) * max(0.01, elastic)
                        surf_alpha = int(self.opacity * min(1.0, local_prog * 2))
                    elif self.animation_style in ("cinematic", "cinematic_draw", "spark_trace"):
                        surf_alpha = int(self.opacity * local_prog)
                        render_sc = ((sc / self.scale) if self.scale != 0 else 1.0) * (1.0 + (1.0 - local_prog)*0.2)
                        blur_radius = int(6 * (1.0 - local_prog))
                        off_y = int((1.0 - local_prog) * 15 * sc)
                    elif self.animation_style == "drift":
                        surf_alpha = int(self.opacity * local_prog)
                        off_y = int((1.0 - local_prog) * 30 * sc)
                        
                if local_prog < 1.0 and self.animation_style in ("draw", "cinematic_draw", "spark_trace"):
                    total_pts = sum(len(sub) for sub in sym)
                    
                    if self.animation_style == "spark_trace":
                        trail_len = max(5, int(total_pts * 0.25))
                        target_pts = int((total_pts + trail_len) * local_prog)
                        start_pts = max(0, target_pts - trail_len)
                    else:
                        target_pts = int(total_pts * local_prog)
                        start_pts = 0
                        
                    current_pts = 0
                    for sub in sym:
                        sub_len = len(sub)
                        if current_pts + sub_len > start_pts and current_pts < target_pts:
                            s_idx = max(0, start_pts - current_pts)
                            e_idx = min(sub_len, target_pts - current_pts)
                            pts_to_draw = sub[s_idx:e_idx]
                            
                            if len(pts_to_draw) >= 2:
                                screen_pts = [(int(cx + x * sc), int(cy + y * sc) + off_y) for (x, y) in pts_to_draw]
                                if self.animation_style == "spark_trace":
                                    spark_col = (min(255, self.color[0] + 150), min(255, self.color[1] + 150), min(255, self.color[2] + 150))
                                    pygame.draw.lines(surface, (*spark_col, surf_alpha), False, screen_pts, max(2, int(2.5 * sc)))
                                else:
                                    stroke_alpha = surf_alpha if self.animation_style == "cinematic_draw" else int(self.opacity)
                                    pygame.draw.lines(surface, (*self.color[:3], stroke_alpha), False, screen_pts, max(1, int(1.5 * sc)))
                        
                        current_pts += sub_len
                        if current_pts >= target_pts: break
                    
                    if True:
                        fill_alpha = int(surf_alpha * local_prog)
                        if fill_alpha > 0:
                            if render_sc != 1.0:
                                w, h = max(1, int(base_surf.get_width()*render_sc)), max(1, int(base_surf.get_height()*render_sc))
                                scaled = pygame.transform.smoothscale(base_surf, (w, h))
                            else:
                                scaled = base_surf.copy()
                            scaled.set_alpha(fill_alpha)
                            w_diff = scaled.get_width() - base_surf.get_width() * render_sc
                            h_diff = scaled.get_height() - base_surf.get_height() * render_sc
                            screen_x = int(cx + min_x * sc - pad * sc - w_diff/2)
                            screen_y = int(cy + min_y * sc - pad * sc - h_diff/2) + off_y
                            surface.blit(scaled, (screen_x, screen_y))
                else:
                    if render_sc != 1.0:
                        w, h = max(1, int(base_surf.get_width()*render_sc)), max(1, int(base_surf.get_height()*render_sc))
                        scaled = pygame.transform.smoothscale(base_surf, (w, h))
                    else:
                        scaled = base_surf.copy()
                        
                    if blur_radius > 0:
                        try:
                            scaled = pygame.transform.box_blur(scaled, blur_radius)
                        except AttributeError:
                            # Fallback for standard pygame
                            factor = max(2, blur_radius)
                            w, h = max(1, scaled.get_width() // factor), max(1, scaled.get_height() // factor)
                            temp_blur = pygame.transform.smoothscale(scaled, (w, h))
                            scaled = pygame.transform.smoothscale(temp_blur, (scaled.get_width(), scaled.get_height()))
                        
                    if surf_alpha < 255:
                        scaled.set_alpha(surf_alpha)
                        
                    w_diff = scaled.get_width() - base_surf.get_width() * render_sc
                    h_diff = scaled.get_height() - base_surf.get_height() * render_sc
                    
                    screen_x = int(cx + min_x * sc - pad * sc - w_diff/2)
                    screen_y = int(cy + min_y * sc - pad * sc - h_diff/2) + off_y
                    surface.blit(scaled, (screen_x, screen_y))

class MFormulaHighlight(MObject):
    def __init__(self, target: 'MFormula',
                 pixel_rect: Tuple[int, int, int, int] = None,
                 target_color: str = None,
                 color: Tuple = (255, 200, 50),
                 fill_alpha: int = 55,
                 border: int = 2,
                 border_radius: int = 6,
                 padding: int = 6,
                 **kwargs):
        scale = kwargs.get('scale', 1.0)
        if 'x' in kwargs: kwargs['x'] *= scale
        if 'y' in kwargs: kwargs['y'] *= scale
        super().__init__(**kwargs)
        self._target      = target
        self.pixel_rect   = pixel_rect
        self.target_color = target_color
        self.color        = color
        self.fill_alpha   = fill_alpha
        self.border       = border
        self.border_radius = border_radius
        self.padding      = padding

    def draw(self, surface: pygame.Surface, camera=None):
        if not self.visible or self.opacity <= 0:
            return

        t = self._target
        if not t._symbols:
            return

        sc     = t.scale
        cx, cy = t.x, t.y
        if camera:
            cx, cy = camera.transform(cx, cy)
            sc    *= camera.zoom

        fw = t._bounding_box[2] * sc
        fh = t._bounding_box[3] * sc
        fx = cx - fw / 2
        fy = cy - fh / 2

        if self.pixel_rect is not None:
            rx, ry, rw, rh = self.pixel_rect
        elif self.target_color is not None:
            bounds = t.get_bounds_of_color(self.target_color)
            if bounds is None:
                return
            rx, ry, rw, rh = bounds
        else:
            return
            
        pad = int(self.padding * sc)

        sx = int(fx + rx * sc) - pad
        sy = int(fy + ry * sc) - pad
        sw = int(rw * sc) + pad * 2
        sh = int(rh * sc) + pad * 2

        op = self.opacity / 255

        if self.fill_alpha > 0:
            fill_surf = pygame.Surface((max(1, sw), max(1, sh)), pygame.SRCALPHA)
            fill_surf.fill((*self.color[:3], int(self.fill_alpha * op)))
            surface.blit(fill_surf, (sx, sy))

        if self.border > 0 and sw > 0 and sh > 0:
            pygame.draw.rect(
                surface,
                (*self.color[:3], min(255, int(220 * op))),
                pygame.Rect(sx, sy, sw, sh),
                max(1, int(self.border * sc)),
                border_radius=self.border_radius
            )

