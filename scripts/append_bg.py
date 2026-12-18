from engine import Surface
import sys, os

bg_code = """
# ════════════════════════════════════════════════════════════════════════
# 9. PROFESSIONAL CITY BACKGROUND
# ════════════════════════════════════════════════════════════════════════

class ProfessionalCityBackground(AnimatedBackground):
    \"\"\"
    A premium, high-fidelity procedural cityscape featuring:
    - Architectural variety (stepped roofs, spires, angled glass)
    - Atmospheric perspective (fog/depth color shifting)
    - Glass reflection gradients
    - Twinkling window grids and glowing aerial beacons
    \"\"\"

    def __init__(self, width: int, height: int):
        super().__init__(width, height)
        import math, random
        rng = random.Random(101)  # Fixed seed for consistent beautiful skyline
        
        # Deep cinematic night colors
        self.sky_top = (8, 10, 25)
        self.sky_bot = (30, 45, 75)
        self.fog_color = (40, 55, 90)
        
        # 1) Pre-bake Sky
        self._sky = _make_gradient_surface(width, height, self.sky_top, self.sky_bot, step=4)
        
        # 2) Pre-bake Starry backdrop
        self._star_surf = Surface((width, height), transparent=True)
        for _ in range(150):
            sx = rng.randint(0, width)
            sy = rng.randint(0, int(height * 0.7))
            radius = rng.choice([1, 1, 1, 2])
            alpha = rng.randint(40, 180)
            self._star_surf.draw_circle((220, 230, 255, alpha), (sx, sy), radius)
            
        # 3) Generate Buildings
        # We will render all static buildings onto one surface
        self._buildings_surf = Surface((width, height), transparent=True)
        
        # We also collect interactive lights: windows & beacons
        self._windows = []
        self._beacons = []
        
        # 4 layers of depth
        num_layers = 4
        for layer_i in range(num_layers):
            depth_factor = (layer_i + 1) / num_layers  # 0.25 (back) to 1.0 (front)
            
            # Atmospheric blending (further back = closer to fog color)
            blend_amt = 1.0 - depth_factor
            base_r = int(12 + (self.fog_color[0] - 12) * blend_amt)
            base_g = int(15 + (self.fog_color[1] - 15) * blend_amt)
            base_b = int(25 + (self.fog_color[2] - 25) * blend_amt)
            layer_base_color = (base_r, base_g, base_b)
            
            x = -100
            while x < width + 100:
                # Building dimensions
                bw = rng.randint(int(80 * depth_factor), int(300 * depth_factor))
                bh = rng.randint(int(200 * depth_factor), int(height * 0.85 * depth_factor))
                
                # Spires and feature buildings in the mid/back layers
                is_hero = rng.random() > 0.8 and layer_i in [1, 2]
                if is_hero:
                    bh = int(bh * rng.uniform(1.3, 1.8))
                    
                by = height - bh
                
                # Draw the building body
                b_surf = Surface((bw, bh), transparent=True)
                
                # Glass reflection gradient (diagonal or vertical lighter streak)
                streak_c = (base_r + 10, base_g + 20, base_b + 30)
                for gy in range(bh):
                    t = gy / max(1, bh)
                    # subtle darkening towards bottom
                    r = int(base_r * (0.6 + 0.4*(1-t)))
                    g = int(base_g * (0.6 + 0.4*(1-t)))
                    b = int(base_b * (0.6 + 0.4*(1-t)))
                    b_surf.draw_rect((r, g, b, 255), (0, gy, bw, 2))
                    
                # Add architectual features (roof geometry)
                roof_type = rng.choice(["flat", "stepped", "angled", "spire"])
                if is_hero: roof_type = "spire"
                
                if roof_type == "stepped":
                    step_w = int(bw * 0.2)
                    b_surf.draw_rect((0, 0, 0, 0), (0, 0, step_w, int(bh*0.1))) # cut left
                    b_surf.draw_rect((0, 0, 0, 0), (bw-step_w, 0, step_w, int(bh*0.1))) # cut right
                elif roof_type == "angled":
                    b_surf.draw_polygon((0,0,0,0), [(0,0), (bw,0), (bw, int(bh*0.15))])
                elif roof_type == "spire":
                    # Draw a spire on top
                    b_surf.draw_rect((0,0,0,0), (0, 0, int(bw*0.4), int(bh*0.15)))
                    b_surf.draw_rect((0,0,0,0), (int(bw*0.6), 0, int(bw*0.4), int(bh*0.15)))
                    self._buildings_surf.draw_line(layer_base_color, (x+bw//2, by), (x+bw//2, by-int(bh*0.3)), max(2, int(4*depth_factor)))
                    # Add beacon
                    self._beacons.append({"x": x+bw//2, "y": by-int(bh*0.3), "phase": rng.uniform(0, 5)})
                
                # Add windows to this building
                has_windows = rng.random() > 0.3
                if has_windows:
                    win_w = max(2, int(8 * depth_factor))
                    win_h = max(2, int(14 * depth_factor))
                    gap_x = max(2, int(6 * depth_factor))
                    gap_y = max(3, int(10 * depth_factor))
                    
                    # Some buildings have banded windows (continuous horizontal lines)
                    banded = rng.random() > 0.7
                    
                    for wy in range(int(bh * 0.15), bh, win_h + gap_y):
                        # skip some floors completely
                        if rng.random() > 0.85: continue
                        
                        for wx in range(gap_x, bw - win_w, win_w + gap_x):
                            # In banded buildings, fewer horizontal gaps
                            if not banded and rng.random() > 0.6: continue
                                
                            # Most windows are pre-baked (static), but a small % are animated
                            is_animated = rng.random() > 0.9
                            win_color = rng.choice([(255, 240, 200), (220, 240, 255), (180, 220, 255), (255, 210, 150)])
                            
                            if is_animated:
                                self._windows.append({
                                    "x": x + wx, "y": by + wy, 
                                    "w": win_w, "h": win_h,
                                    "color": win_color,
                                    "phase": rng.uniform(0, math.tau),
                                    "speed": rng.uniform(0.5, 2.0)
                                })
                            else:
                                # pre-bake static window with fixed transparency
                                alpha = rng.choice([100, 150, 200, 255])
                                b_surf.draw_rect((*win_color, alpha), (wx, wy, win_w, win_h))
                
                # Paste building mask onto master surface
                self._buildings_surf.blit(b_surf, (x, by))
                x += bw + rng.randint(10, max(20, int(width * 0.05)))

        # 4) Dynamic scratchpads
        self._anim_surf = Surface((width, height), transparent=True)
        self._glow_surf = Surface((width, height), transparent=True)
        
        # 5) Volumetric ground bloom
        self.bloom_y = height - int(height * 0.15)
        for gy in range(int(height * 0.15)):
            alpha = int(60 * (1 - (gy / (height * 0.15))))
            self._glow_surf.draw_line((40, 180, 255, alpha), (0, height - gy), (width, height - gy))
            

    def draw(self, surface: Surface, frame: int):
        t = frame * 0.05
        
        # Base layers
        surface.blit(self._sky, (0, 0))
        surface.blit(self._star_surf, (0, 0))
        surface.blit(self._buildings_surf, (0, 0))
        
        self._anim_surf.fill((0, 0, 0, 0))
        
        # Animated windows (flickering subtly)
        for w in self._windows:
            flicker = 0.5 + 0.5 * math.sin(t * w["speed"] + w["phase"])
            if flicker > 0.3:
                alpha = int(255 * flicker)
                self._anim_surf.draw_rect((*w["color"], alpha), (w["x"], w["y"], w["w"], w["h"]))
                
        # Aviation Beacons (pulsing red/white lights at tops of tall buildings)
        for b in self._beacons:
            pulse = math.sin(t * 3.0 + b["phase"])
            if pulse > 0.8:
                self._anim_surf.draw_circle((255, 50, 50, 255), (b["x"], b["y"]), 3)
                self._anim_surf.draw_circle((255, 100, 100, 100), (b["x"], b["y"]), 8)
                
        surface.blit(self._anim_surf, (0, 0))
        
        # Volumetric bloom/mist over rendering
        surface.blit(self._glow_surf, (0, 0), special_flags=1)

"""

with open("/home/priyanshu/Animation/combined/background_scene.py", "a") as f:
    f.write("\n" + bg_code)
